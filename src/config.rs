//! Zero-dependency live-reloaded TOML/KV configuration loader (`~/.config/screwtape/config.toml`).
//! No settings window — edit `config.toml` and changes reload automatically on mtime/size change.

use crate::accel::BackendKind;
use crate::error::{Error, Result};
use crate::platform::HudPosition;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriggerMode {
    Both,
    Hold,
    Toggle,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub model_path: Option<PathBuf>,
    pub db_path: PathBuf,
    pub socket_path: PathBuf,
    pub backend: BackendKind,
    pub threads: usize,
    pub hotkey: String,
    pub trigger_mode: TriggerMode,
    pub tap_threshold_ms: u64,
    pub audio_device: Option<String>,
    pub auto_paste: bool,
    pub restore_clipboard: bool,
    pub show_hud: bool,
    pub hud_position: HudPosition,
    pub show_tray: bool,
    pub replacements: Vec<(String, String)>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_path: None,
            db_path: default_data_dir().join("history.sqlite3"),
            socket_path: default_socket_path(),
            backend: BackendKind::default(),
            threads: std::thread::available_parallelism().map(usize::from).unwrap_or(4),
            hotkey: "RightOption".into(),
            trigger_mode: TriggerMode::Both,
            tap_threshold_ms: 300,
            audio_device: None,
            auto_paste: true,
            restore_clipboard: true,
            show_hud: true,
            hud_position: HudPosition::Top,
            show_tray: true,
            replacements: Vec::new(),
        }
    }
}

impl Config {
    pub fn default_path() -> PathBuf {
        default_config_dir().join("config.toml")
    }
    pub fn load_default() -> Self {
        fs::read_to_string(Self::default_path()).map_or_else(|_| Self::default(), |t| Self::parse_toml(&t))
    }

    pub fn starter_toml() -> String {
        let default_backend = BackendKind::default().as_str();
        format!(
            "\
# screwtape configuration — edits reload automatically while the daemon is running.
# Run `screwtape download parakeet-unified-en-0.6b-q8` to fetch a verified Parakeet GGUF model.

[engine]
# model = \"~/.local/share/screwtape/models/parakeet-unified-en-0.6b-Q8_0.gguf\"
backend = \"{default_backend}\" # metal | cpu | auto
# threads = 8

[audio]
# device = \"\" # empty = system default input device

[input]
hotkey = \"RightOption\"
trigger_mode = \"both\" # both | hold | toggle
tap_threshold_ms = 300
auto_paste = true
restore_clipboard = true

[ui]
show_hud = true
hud_position = \"top\" # top | bottom
show_tray = true

[replacements]
\"screw tape\" = \"screwtape\"
\"fast conformer\" = \"FastConformer\"
"
        )
    }

    pub fn write_starter_config(path: &Path, force: bool) -> Result<PathBuf> {
        if path.exists() && !force {
            return Err(Error::Other(format!(
                "config already exists at {} (pass --force to overwrite)",
                path.display()
            )));
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| Error::io(format!("failed to create config dir {}", parent.display()), e))?;
        }
        fs::write(path, Self::starter_toml())
            .map_err(|e| Error::io(format!("failed to write {}", path.display()), e))?;
        Ok(path.to_path_buf())
    }

    /// Fault-tolerant TOML/KV parser: never panics on malformed input, keeping valid defaults.
    pub fn parse_toml(src: &str) -> Self {
        let (mut cfg, mut section) = (Self::default(), String::new());
        for raw_line in src.lines() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') && line.len() >= 2 {
                section = line[1..line.len() - 1].trim().to_string();
                continue;
            }
            let Some((raw_k, raw_v)) = split_key_value(line) else {
                continue;
            };
            let (k, v, uq) = (unquote(raw_k.trim()), raw_v.trim(), unquote(raw_v.trim()));
            if section == "replacements" {
                if !k.is_empty() {
                    if let Some(e) = cfg
                        .replacements
                        .iter_mut()
                        .find(|(from, _)| from.eq_ignore_ascii_case(&k))
                    {
                        e.1 = uq;
                    } else {
                        cfg.replacements.push((k, uq));
                    }
                }
                continue;
            }
            let full_key = if section.is_empty() {
                k
            } else {
                format!("{section}.{k}")
            };
            match full_key.as_str() {
                "model" | "model_path" | "engine.model" if !uq.is_empty() => cfg.model_path = Some(expand_tilde(&uq)),
                "db_path" | "history.db_path" if !uq.is_empty() => cfg.db_path = expand_tilde(&uq),
                "socket_path" | "ipc.socket_path" if !uq.is_empty() => cfg.socket_path = expand_tilde(&uq),
                "backend" | "engine.backend" => {
                    if let Ok(b) = uq.parse() {
                        cfg.backend = b;
                    }
                }
                "threads" | "engine.threads" => {
                    if let Ok(n) = v.parse()
                        && n > 0
                    {
                        cfg.threads = n;
                    }
                }
                "device" | "audio_device" | "audio.device" => cfg.audio_device = (!uq.is_empty()).then_some(uq),
                "hotkey" | "input.hotkey" if !uq.is_empty() => cfg.hotkey = uq,
                "trigger_mode" | "input.trigger_mode" => {
                    cfg.trigger_mode = match uq.to_ascii_lowercase().as_str() {
                        "hold" => TriggerMode::Hold,
                        "toggle" => TriggerMode::Toggle,
                        _ => TriggerMode::Both,
                    }
                }
                "tap_threshold_ms" | "input.tap_threshold_ms" => {
                    if let Ok(ms) = v.parse() {
                        cfg.tap_threshold_ms = ms;
                    }
                }
                "auto_paste" | "input.auto_paste" => {
                    if let Some(b) = parse_bool(v) {
                        cfg.auto_paste = b;
                    }
                }
                "restore_clipboard" | "input.restore_clipboard" => {
                    if let Some(b) = parse_bool(v) {
                        cfg.restore_clipboard = b;
                    }
                }
                "show_hud" | "ui.show_hud" => {
                    if let Some(b) = parse_bool(v) {
                        cfg.show_hud = b;
                    }
                }
                "hud_position" | "ui.hud_position" => {
                    cfg.hud_position = if uq.eq_ignore_ascii_case("bottom") {
                        HudPosition::Bottom
                    } else {
                        HudPosition::Top
                    }
                }
                "show_tray" | "ui.show_tray" => {
                    if let Some(b) = parse_bool(v) {
                        cfg.show_tray = b;
                    }
                }
                _ => {}
            }
        }
        // Pre-sort longest phrase first (stable on ties) so `apply_replacements` never sorts.
        cfg.replacements.sort_by_key(|a| std::cmp::Reverse(a.0.chars().count()));
        cfg
    }

    pub fn apply_replacements(&self, text: &str) -> String {
        if self.replacements.is_empty() || text.is_empty() {
            return text.to_string();
        }
        self.replacements
            .iter()
            .filter(|(f, _)| !f.is_empty())
            .fold(text.to_string(), |acc, (f, t)| replace_whole_word_ci(&acc, f, t))
    }
}

pub struct ConfigWatcher {
    path: PathBuf,
    last_stamp: Option<(SystemTime, u64)>,
}
impl ConfigWatcher {
    pub fn new(path: PathBuf) -> Self {
        let last_stamp = file_stamp(&path);
        Self { path, last_stamp }
    }
    pub fn poll_reload(&mut self) -> Option<Config> {
        let stamp = file_stamp(&self.path)?;
        if self.last_stamp == Some(stamp) {
            return None;
        }
        let text = fs::read_to_string(&self.path).ok()?;
        self.last_stamp = Some(stamp);
        Some(Config::parse_toml(&text))
    }
}

fn file_stamp(path: &Path) -> Option<(SystemTime, u64)> {
    let m = fs::metadata(path).ok()?;
    Some((m.modified().ok()?, m.len()))
}
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}
fn chars_eq_ci(a: char, b: char) -> bool {
    if a.is_ascii() && b.is_ascii() {
        a.eq_ignore_ascii_case(&b)
    } else {
        a.to_lowercase().eq(b.to_lowercase())
    }
}

fn replace_whole_word_ci(haystack: &str, needle: &str, replacement: &str) -> String {
    let nc: Vec<char> = needle.chars().collect();
    if nc.is_empty() {
        return haystack.to_string();
    }
    let (need_l, need_r) = (is_word_char(nc[0]), is_word_char(*nc.last().unwrap()));
    let (mut out, mut pos, mut prev) = (String::with_capacity(haystack.len()), 0usize, None::<char>);
    while pos < haystack.len() {
        let rest = &haystack[pos..];
        let mut matched = None;
        if !need_l || !prev.is_some_and(is_word_char) {
            let (mut it, mut ok, mut end_rel, mut last) = (rest.char_indices(), true, 0usize, '\0');
            for &c in &nc {
                if let Some((rel, hc)) = it.next()
                    && chars_eq_ci(hc, c)
                {
                    (end_rel, last) = (rel + hc.len_utf8(), hc);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && (!need_r || !it.next().is_some_and(|(_, c)| is_word_char(c))) {
                matched = Some((pos + end_rel, last));
            }
        }
        if let Some((np, last)) = matched {
            out.push_str(replacement);
            (pos, prev) = (np, Some(last));
        } else if let Some(ch) = rest.chars().next() {
            out.push(ch);
            pos += ch.len_utf8();
            prev = Some(ch);
        } else {
            break;
        }
    }
    out
}

fn find_unquoted(line: &str, target: char) -> Option<usize> {
    let (mut in_q, mut esc) = (None::<char>, false);
    for (idx, ch) in line.char_indices() {
        if let Some(q) = in_q {
            if esc {
                esc = false;
            } else if ch == '\\' && q == '"' {
                esc = true;
            } else if ch == q {
                in_q = None;
            }
        } else if ch == '"' || ch == '\'' {
            in_q = Some(ch);
        } else if ch == target {
            return Some(idx);
        }
    }
    None
}
fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let i = find_unquoted(line, '=')?;
    Some((&line[..i], &line[i + 1..]))
}
fn strip_comment(line: &str) -> &str {
    find_unquoted(line, '#').map_or(line, |i| &line[..i])
}

fn unquote(v: &str) -> String {
    let t = v.trim();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        let (inner, mut out) = (&t[1..t.len() - 1], String::with_capacity(t.len() - 2));
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some(o) => {
                        out.push('\\');
                        out.push(o);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        out
    } else if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn parse_bool(v: &str) -> Option<bool> {
    match v.trim() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

pub fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/")
        && let Ok(home) = env::var("HOME")
    {
        return Path::new(&home).join(rest);
    }
    PathBuf::from(path)
}
fn xdg_dir(env_key: &str, home_rel: &str) -> PathBuf {
    if let Ok(xdg) = env::var(env_key)
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("screwtape");
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home).join(home_rel).join("screwtape");
    }
    PathBuf::from(".screwtape")
}
pub fn default_config_dir() -> PathBuf {
    xdg_dir("XDG_CONFIG_HOME", ".config")
}
pub fn default_data_dir() -> PathBuf {
    xdg_dir("XDG_DATA_HOME", ".local/share")
}
pub fn default_models_dir() -> PathBuf {
    if let Ok(d) = env::var("SCREWTAPE_MODELS_DIR")
        && !d.is_empty()
    {
        return PathBuf::from(d);
    }
    default_data_dir().join("models")
}
pub fn default_socket_path() -> PathBuf {
    if let Ok(rt) = env::var("XDG_RUNTIME_DIR")
        && !rt.is_empty()
    {
        return PathBuf::from(rt).join("screwtape.sock");
    }
    PathBuf::from(format!(
        "/tmp/screwtape-{}.sock",
        env::var("USER").unwrap_or_else(|_| "user".into())
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacements_case_insensitive_whole_word_and_phrase() {
        let cfg = Config::parse_toml(
            "[replacements]\n\"ai\" = \"AI\"\n\"screw tape\" = \"screwtape\"\n\"open ai\" = \"OpenAI\"\n",
        );
        assert_eq!(
            cfg.apply_replacements("I said wait for Screw Tape and Open AI api."),
            "I said wait for screwtape and OpenAI api."
        );
        assert_eq!(
            cfg.apply_replacements("AI models and ai, not said or wait."),
            "AI models and AI, not said or wait."
        );
        assert_eq!(
            cfg.apply_replacements("unscrew taper stays intact"),
            "unscrew taper stays intact"
        );
    }

    #[test]
    fn starter_config_round_trips_and_watcher_detects_len_change() {
        let parsed = Config::parse_toml(&Config::starter_toml());
        assert_eq!(parsed.trigger_mode, TriggerMode::Both);
        assert_eq!(parsed.hud_position, HudPosition::Top);
        assert_eq!(
            parsed.apply_replacements("Fast Conformer in Screw Tape"),
            "FastConformer in screwtape"
        );

        let bottom = Config::parse_toml("[ui]\nhud_position = \"bottom\"\n[engine]\nbackend = \"cpu\"\n");
        assert_eq!(
            (bottom.hud_position, bottom.backend),
            (HudPosition::Bottom, BackendKind::Cpu)
        );

        let path = std::env::temp_dir().join(format!("screwtape-cfg-watch-{}.toml", std::process::id()));
        let _ = fs::remove_file(&path);
        Config::write_starter_config(&path, false).unwrap();
        assert!(Config::write_starter_config(&path, false).is_err());

        let mut watcher = ConfigWatcher::new(path.clone());
        assert!(watcher.poll_reload().is_none());
        fs::write(&path, "[engine]\nthreads = 3\n# extra padding\n").unwrap();
        assert_eq!(watcher.poll_reload().unwrap().threads, 3);
        assert!(watcher.poll_reload().is_none());
        let _ = fs::remove_file(&path);
    }
}
