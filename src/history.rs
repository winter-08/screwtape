//! Real SQLite3 + FTS5 BM25 history store via direct `extern "C"` FFI to system `libsqlite3`.
//! Zero third-party crates, zero bundled C amalgamation.

use crate::error::{Error, Result};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs;
use std::marker::PhantomData;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::time::{SystemTime, UNIX_EPOCH};

#[repr(C)]
struct Sqlite3 {
    _unused: [u8; 0],
}
#[repr(C)]
struct Sqlite3Stmt {
    _unused: [u8; 0],
}

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_OPEN_READONLY: c_int = 1;
const SQLITE_OPEN_READWRITE: c_int = 2;
const SQLITE_OPEN_CREATE: c_int = 4;
const BUSY_TIMEOUT_MS: c_int = 5_000;
const fn sqlite_transient() -> *const c_void {
    -1isize as *const c_void
}

#[link(name = "sqlite3")]
unsafe extern "C" {
    fn sqlite3_open_v2(filename: *const c_char, pp_db: *mut *mut Sqlite3, flags: c_int, z_vfs: *const c_char) -> c_int;
    fn sqlite3_busy_timeout(db: *mut Sqlite3, ms: c_int) -> c_int;
    fn sqlite3_close_v2(db: *mut Sqlite3) -> c_int;
    fn sqlite3_errmsg(db: *mut Sqlite3) -> *const c_char;
    fn sqlite3_exec(
        db: *mut Sqlite3,
        sql: *const c_char,
        cb: Option<unsafe extern "C" fn(*mut c_void, c_int, *mut *mut c_char, *mut *mut c_char) -> c_int>,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_free(ptr: *mut c_void);
    fn sqlite3_prepare_v2(
        db: *mut Sqlite3,
        z_sql: *const c_char,
        n_byte: c_int,
        pp_stmt: *mut *mut Sqlite3Stmt,
        pz_tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_bind_int64(stmt: *mut Sqlite3Stmt, idx: c_int, val: i64) -> c_int;
    fn sqlite3_bind_text(
        stmt: *mut Sqlite3Stmt,
        idx: c_int,
        val: *const c_char,
        n_bytes: c_int,
        destructor: *const c_void,
    ) -> c_int;
    fn sqlite3_step(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_reset(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_clear_bindings(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_finalize(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_column_int64(stmt: *mut Sqlite3Stmt, col: c_int) -> i64;
    fn sqlite3_column_double(stmt: *mut Sqlite3Stmt, col: c_int) -> f64;
    fn sqlite3_column_text(stmt: *mut Sqlite3Stmt, col: c_int) -> *const u8;
    fn sqlite3_column_bytes(stmt: *mut Sqlite3Stmt, col: c_int) -> c_int;
    fn sqlite3_last_insert_rowid(db: *mut Sqlite3) -> i64;
}

const SCHEMA_SQL: &CStr = c"
PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA temp_store = MEMORY;
CREATE TABLE IF NOT EXISTS entries (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at INTEGER NOT NULL, duration_ms INTEGER NOT NULL, model TEXT NOT NULL, text TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(text, content='entries', content_rowid='id', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN INSERT INTO entries_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN INSERT INTO entries_fts(entries_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN INSERT INTO entries_fts(entries_fts, rowid, text) VALUES ('delete', old.id, old.text); INSERT INTO entries_fts(rowid, text) VALUES (new.id, new.text); END;
";
const INSERT_SQL: &CStr = c"INSERT INTO entries (created_at, duration_ms, model, text) VALUES (?1, ?2, ?3, ?4)";
const COUNT_SQL: &CStr = c"SELECT COUNT(*) FROM entries";
const LIST_SQL: &CStr = c"SELECT id, created_at, duration_ms, model, text FROM entries ORDER BY id DESC LIMIT ?1";
const SEARCH_SQL: &CStr = c"SELECT e.id, e.created_at, e.duration_ms, e.model, e.text, snippet(entries_fts, 0, '[', ']', '...', 12), bm25(entries_fts) AS rank FROM entries_fts JOIN entries e ON e.id = entries_fts.rowid WHERE entries_fts MATCH ?1 ORDER BY rank ASC LIMIT ?2";

#[derive(Debug, Clone)]
pub struct HistoryEntry {
    pub id: i64,
    #[cfg_attr(not(test), expect(dead_code))]
    pub created_at: i64,
    #[cfg_attr(not(test), expect(dead_code))]
    pub duration_ms: i64,
    pub model: String,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub entry: HistoryEntry,
    pub snippet: String,
    pub bm25_score: f64,
}

struct Stmt<'a> {
    raw: NonNull<Sqlite3Stmt>,
    _db: PhantomData<&'a HistoryStore>,
}
impl Drop for Stmt<'_> {
    fn drop(&mut self) {
        unsafe { sqlite3_finalize(self.raw.as_ptr()) };
    }
}

pub struct HistoryStore {
    db: Option<NonNull<Sqlite3>>,
    readonly: bool,
}

impl HistoryStore {
    pub fn open(path: &Path) -> Result<Self> {
        if path != Path::new(":memory:")
            && let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| Error::io(format!("failed to create db dir {}", parent.display()), e))?;
        }
        let store = Self {
            db: Some(open_sqlite_raw(path, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE)?),
            readonly: false,
        };
        store.exec(SCHEMA_SQL)?;
        Ok(store)
    }

    pub fn open_readonly(path: &Path) -> Result<Self> {
        if path != Path::new(":memory:") && !path.exists() {
            return Ok(Self {
                db: None,
                readonly: true,
            });
        }
        Ok(Self {
            db: Some(open_sqlite_raw(path, SQLITE_OPEN_READONLY)?),
            readonly: true,
        })
    }

    pub fn open_in_memory() -> Result<Self> {
        Self::open(Path::new(":memory:"))
    }
    #[cfg(test)]
    pub fn is_readonly(&self) -> bool {
        self.readonly
    }

    fn exec(&self, sql: &CStr) -> Result<()> {
        let db = self
            .db
            .ok_or_else(|| Error::sqlite(0, "history store has no backing database"))?;
        let mut errmsg: *mut c_char = ptr::null_mut();
        let rc = unsafe { sqlite3_exec(db.as_ptr(), sql.as_ptr(), None, ptr::null_mut(), &mut errmsg) };
        if rc != SQLITE_OK {
            let msg = if !errmsg.is_null() {
                let s = unsafe { CStr::from_ptr(errmsg) }.to_string_lossy().into_owned();
                unsafe { sqlite3_free(errmsg.cast()) };
                s
            } else {
                self.last_error()
            };
            return Err(Error::sqlite(rc, format!("sqlite exec error ({rc}): {msg}")));
        }
        Ok(())
    }

    fn prepare(&self, sql: &CStr) -> Result<Stmt<'_>> {
        let db = self
            .db
            .ok_or_else(|| Error::sqlite(0, "history store has no backing database"))?;
        let mut raw: *mut Sqlite3Stmt = ptr::null_mut();
        let rc = unsafe { sqlite3_prepare_v2(db.as_ptr(), sql.as_ptr(), -1, &mut raw, ptr::null_mut()) };
        if rc != SQLITE_OK {
            return Err(Error::sqlite(
                rc,
                format!("sqlite prepare error ({rc}): {}", self.last_error()),
            ));
        }
        Ok(Stmt {
            raw: NonNull::new(raw).ok_or_else(|| Error::sqlite(rc, "sqlite3_prepare_v2 returned null"))?,
            _db: PhantomData,
        })
    }

    fn prepare_readonly_opt(&self, sql: &CStr) -> Result<Option<Stmt<'_>>> {
        match self.prepare(sql) {
            Ok(s) => Ok(Some(s)),
            Err(e) if self.readonly && e.is_sqlite_missing_table() => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn last_error(&self) -> String {
        self.db.map_or_else(
            || "unbacked read-only history store".into(),
            |db| {
                unsafe { CStr::from_ptr(sqlite3_errmsg(db.as_ptr())) }
                    .to_string_lossy()
                    .into_owned()
            },
        )
    }

    fn query_rows<T>(
        &self,
        sql: &CStr,
        bind: impl FnOnce(&Stmt<'_>) -> Result<()>,
        mut map: impl FnMut(&Stmt<'_>) -> T,
    ) -> Result<Vec<T>> {
        if self.db.is_none() {
            return Ok(Vec::new());
        }
        let Some(stmt) = self.prepare_readonly_opt(sql)? else {
            return Ok(Vec::new());
        };
        bind(&stmt)?;
        let mut out = Vec::new();
        loop {
            match unsafe { sqlite3_step(stmt.raw.as_ptr()) } {
                SQLITE_ROW => out.push(map(&stmt)),
                SQLITE_DONE => return Ok(out),
                rc => {
                    return Err(Error::sqlite(
                        rc,
                        format!("sqlite query failed ({rc}): {}", self.last_error()),
                    ));
                }
            }
        }
    }

    pub fn insert(&self, text: &str, model: &str, duration_ms: i64) -> Result<i64> {
        let db = self
            .db
            .filter(|_| !self.readonly)
            .ok_or_else(|| Error::sqlite(0, "cannot insert into read-only store"))?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|d| i64::try_from(d.as_secs()).ok())
            .unwrap_or(0);
        let stmt = self.prepare(INSERT_SQL)?;
        bind_i64(&stmt, 1, now)?;
        bind_i64(&stmt, 2, duration_ms)?;
        bind_text(&stmt, 3, model)?;
        bind_text(&stmt, 4, text)?;
        let rc = unsafe { sqlite3_step(stmt.raw.as_ptr()) };
        if rc != SQLITE_DONE {
            return Err(Error::sqlite(
                rc,
                format!("sqlite insert failed ({rc}): {}", self.last_error()),
            ));
        }
        Ok(unsafe { sqlite3_last_insert_rowid(db.as_ptr()) })
    }

    pub fn insert_bulk(&self, rows: &[(i64, i64, &str, &str)]) -> Result<()> {
        if self.readonly || self.db.is_none() {
            return Err(Error::sqlite(0, "cannot bulk-insert into read-only store"));
        }
        self.exec(c"BEGIN IMMEDIATE TRANSACTION;")?;
        let res: Result<()> = try {
            let stmt = self.prepare(INSERT_SQL)?;
            for &(created_at, duration_ms, model, text) in rows {
                bind_i64(&stmt, 1, created_at)?;
                bind_i64(&stmt, 2, duration_ms)?;
                bind_text(&stmt, 3, model)?;
                bind_text(&stmt, 4, text)?;
                let rc = unsafe { sqlite3_step(stmt.raw.as_ptr()) };
                if rc != SQLITE_DONE {
                    Err(Error::sqlite(
                        rc,
                        format!("sqlite bulk insert failed ({rc}): {}", self.last_error()),
                    ))?;
                }
                unsafe {
                    sqlite3_reset(stmt.raw.as_ptr());
                    sqlite3_clear_bindings(stmt.raw.as_ptr());
                }
            }
        };
        match res {
            Ok(()) => self.exec(c"COMMIT;").inspect_err(|_| {
                let _ = self.exec(c"ROLLBACK;");
            }),
            Err(e) => {
                let _ = self.exec(c"ROLLBACK;");
                Err(e)
            }
        }
    }

    pub fn count(&self) -> Result<i64> {
        let rows = self.query_rows(
            COUNT_SQL,
            |_| Ok(()),
            |s| unsafe { sqlite3_column_int64(s.raw.as_ptr(), 0) },
        )?;
        Ok(rows.into_iter().next().unwrap_or(0))
    }

    pub fn list(&self, limit: usize) -> Result<Vec<HistoryEntry>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        self.query_rows(
            LIST_SQL,
            |s| bind_i64(s, 1, i64::try_from(limit).unwrap_or(i64::MAX)),
            row_to_entry,
        )
    }

    pub fn search_bm25(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>> {
        if limit == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        self.query_rows(
            SEARCH_SQL,
            |s| {
                bind_text(s, 1, query)?;
                bind_i64(s, 2, i64::try_from(limit).unwrap_or(i64::MAX))
            },
            |s| SearchHit {
                entry: row_to_entry(s),
                snippet: col_string(s, 5),
                bm25_score: unsafe { sqlite3_column_double(s.raw.as_ptr(), 6) },
            },
        )
    }

    pub fn search_raw(&self, raw_query: &str, limit: usize) -> Result<Vec<SearchHit>> {
        let q = sanitize_fts5_query(raw_query);
        if q.is_empty() {
            Ok(Vec::new())
        } else {
            self.search_bm25(&q, limit)
        }
    }
}

impl Drop for HistoryStore {
    fn drop(&mut self) {
        if let Some(db) = self.db.take() {
            unsafe { sqlite3_close_v2(db.as_ptr()) };
        }
    }
}

fn open_sqlite_raw(path: &Path, flags: c_int) -> Result<NonNull<Sqlite3>> {
    let c_path =
        CString::new(path.as_os_str().as_bytes()).map_err(|_| Error::sqlite(0, "invalid NUL byte in sqlite path"))?;
    let mut db: *mut Sqlite3 = ptr::null_mut();
    let fail = |db: *mut Sqlite3, rc: c_int, label: &str| {
        let msg = if !db.is_null() {
            let s = unsafe { CStr::from_ptr(sqlite3_errmsg(db)) }
                .to_string_lossy()
                .into_owned();
            unsafe { sqlite3_close_v2(db) };
            s
        } else {
            format!("{label} failed ({rc})")
        };
        Error::sqlite(rc, format!("{label} ({rc}): {msg}"))
    };
    let rc = unsafe { sqlite3_open_v2(c_path.as_ptr(), &mut db, flags, ptr::null()) };
    if rc != SQLITE_OK {
        return Err(fail(db, rc, "sqlite3_open_v2"));
    }
    let handle = NonNull::new(db).ok_or_else(|| Error::sqlite(rc, "sqlite3_open_v2 returned null handle"))?;
    let trc = unsafe { sqlite3_busy_timeout(handle.as_ptr(), BUSY_TIMEOUT_MS) };
    if trc != SQLITE_OK {
        return Err(fail(handle.as_ptr(), trc, "sqlite3_busy_timeout"));
    }
    Ok(handle)
}

pub fn sanitize_fts5_query(raw: &str) -> String {
    raw.split_whitespace()
        .filter(|tok| tok.chars().any(char::is_alphanumeric))
        .map(|tok| format!("\"{}\"", tok.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" ")
}

fn row_to_entry(stmt: &Stmt<'_>) -> HistoryEntry {
    let raw = stmt.raw.as_ptr();
    HistoryEntry {
        id: unsafe { sqlite3_column_int64(raw, 0) },
        created_at: unsafe { sqlite3_column_int64(raw, 1) },
        duration_ms: unsafe { sqlite3_column_int64(raw, 2) },
        model: col_string(stmt, 3),
        text: col_string(stmt, 4),
    }
}
fn bind_i64(stmt: &Stmt<'_>, idx: c_int, val: i64) -> Result<()> {
    let rc = unsafe { sqlite3_bind_int64(stmt.raw.as_ptr(), idx, val) };
    if rc != SQLITE_OK {
        return Err(Error::sqlite(rc, format!("sqlite3_bind_int64 failed ({rc})")));
    }
    Ok(())
}
fn bind_text(stmt: &Stmt<'_>, idx: c_int, val: &str) -> Result<()> {
    let len = c_int::try_from(val.len()).map_err(|_| Error::sqlite(0, "SQLite text binding exceeds c_int::MAX"))?;
    let rc = unsafe { sqlite3_bind_text(stmt.raw.as_ptr(), idx, val.as_ptr().cast(), len, sqlite_transient()) };
    if rc != SQLITE_OK {
        return Err(Error::sqlite(rc, format!("sqlite3_bind_text failed ({rc})")));
    }
    Ok(())
}
fn col_string(stmt: &Stmt<'_>, col: c_int) -> String {
    let (ptr, len) = unsafe {
        (
            sqlite3_column_text(stmt.raw.as_ptr(), col),
            sqlite3_column_bytes(stmt.raw.as_ptr(), col),
        )
    };
    if ptr.is_null() || len <= 0 {
        return String::new();
    }
    String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(ptr, len as usize) }).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tmp_db(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("screwtape-history-{}-{tag}.sqlite3", std::process::id()))
    }

    #[test]
    fn sanitize_empty_whitespace_and_punctuation() {
        assert_eq!(sanitize_fts5_query(""), "");
        assert_eq!(sanitize_fts5_query("    \t\n  "), "");
        assert_eq!(sanitize_fts5_query("--- !!! ??? \"\"\""), "");
        assert_eq!(sanitize_fts5_query("Parakeet Metal"), "\"Parakeet\" \"Metal\"");
        assert_eq!(sanitize_fts5_query("say \"hello\" !!!"), "\"say\" \"\"\"hello\"\"\"");
    }

    #[test]
    fn empty_and_punctuation_search_never_errors() {
        let store = HistoryStore::open_in_memory().unwrap();
        store
            .insert("Parakeet FastConformer inference", "parakeet", 500)
            .unwrap();
        for q in ["", "   "] {
            assert!(store.search_bm25(q, 10).unwrap().is_empty());
        }
        for q in ["   ", "... --- !!!"] {
            assert!(store.search_raw(q, 10).unwrap().is_empty());
        }
        assert_eq!(store.search_raw("Parakeet", 10).unwrap().len(), 1);
    }

    #[test]
    fn open_readonly_nonexistent_and_existing() {
        let path = tmp_db("readonly");
        for s in ["", "-wal", "-shm"] {
            let _ = fs::remove_file(format!("{}{s}", path.display()));
        }

        let ro_missing = HistoryStore::open_readonly(&path).unwrap();
        assert!(ro_missing.is_readonly() && !path.exists());
        assert_eq!(ro_missing.count().unwrap(), 0);
        assert!(ro_missing.list(10).unwrap().is_empty() && ro_missing.search_raw("hello", 10).unwrap().is_empty());
        assert!(ro_missing.insert("nope", "m", 0).is_err());

        {
            HistoryStore::open(&path)
                .unwrap()
                .insert("Voice dictation with SQLite FTS5", "parakeet", 420)
                .unwrap();
        }
        let ro = HistoryStore::open_readonly(&path).unwrap();
        assert_eq!(ro.count().unwrap(), 1);
        let rows = ro.list(10).unwrap();
        assert_eq!(rows[0].duration_ms, 420);
        assert!(rows[0].created_at > 0);
        assert_eq!(ro.search_raw("SQLite", 10).unwrap().len(), 1);
        assert!(ro.insert("blocked", "m", 0).is_err());

        for s in ["", "-wal", "-shm"] {
            let _ = fs::remove_file(format!("{}{s}", path.display()));
        }
    }
}
