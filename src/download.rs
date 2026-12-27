//! Zero-dependency Parakeet GGUF model catalog, pure-Rust FIPS 180-4 SHA-256 hasher,
//! and verified atomic downloader via system `curl` with mirror fallback.

use crate::config::default_models_dir;
use crate::error::{Error, Result};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Pinned GGUF model metadata verified against exact byte size & SHA-256.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelSpec {
    pub id: &'static str,
    pub aliases: &'static [&'static str],
    pub display_name: &'static str,
    pub filename: &'static str,
    pub urls: &'static [&'static str],
    pub sha256: &'static str,
    pub size_bytes: u64,
    pub languages: &'static str,
    pub license: &'static str,
}

pub const MODEL_CATALOG: &[ModelSpec] = &[
    ModelSpec {
        id: "parakeet-unified-en-0.6b-q8",
        aliases: &["parakeet-unified-en-0.6b", "unified", "en", "default"],
        display_name: "Parakeet Unified EN 0.6B (Q8_0)",
        filename: "parakeet-unified-en-0.6b-Q8_0.gguf",
        urls: &[
            "https://github.com/winter-08/screwtape/releases/download/models-v1/parakeet-unified-en-0.6b-Q8_0.gguf",
            "https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf/resolve/843b1b175ace04f5a89d379c79e2518c0d065b25/parakeet-unified-en-0.6b-Q8_0.gguf",
        ],
        sha256: "4b50b6dd862bf6e346929aaf4f5eaacec003bfa3f56462d6c874b41ef2f38795",
        size_bytes: 731_357_568,
        languages: "en",
        license: "NVIDIA Open Model License",
    },
    ModelSpec {
        id: "parakeet-tdt-0.6b-v3-q8",
        aliases: &["parakeet-tdt-0.6b-v3", "tdt", "multilingual"],
        display_name: "Parakeet TDT 0.6B v3 (Q8_0, 25 languages)",
        filename: "parakeet-tdt-0.6b-v3-Q8_0.gguf",
        urls: &[
            "https://huggingface.co/handy-computer/parakeet-tdt-0.6b-v3-gguf/resolve/d8d8c32cb2017c57e5307767343e97870f8a7f53/parakeet-tdt-0.6b-v3-Q8_0.gguf",
        ],
        sha256: "5859f77944efcd8eafa23a6350731960b2b55b2203df51f319665c807d802cc7",
        size_bytes: 739_508_576,
        languages: "bg,hr,cs,da,nl,en,et,fi,fr,de,el,hu,it,lv,lt,mt,pl,pt,ro,ru,sk,sl,es,sv,uk",
        license: "CC-BY-4.0",
    },
];

/// Pure-Rust streaming SHA-256 hasher (FIPS 180-4).
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

const SHA256_H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];
#[rustfmt::skip]
const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: SHA256_H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        let (blocks, rem) = data.as_chunks::<64>();
        for block in blocks {
            compress(&mut self.state, block);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        compress(&mut self.state, &block);
        let mut out = [0u8; 32];
        let (chunks, _) = out.as_chunks_mut::<4>();
        for (dst, word) in chunks.iter_mut().zip(self.state) {
            *dst = word.to_be_bytes();
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        encode_hex(&self.finalize())
    }
}

fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    let (words, _) = block.as_chunks::<4>();
    for (dst, &src) in w[..16].iter_mut().zip(words) {
        *dst = u32::from_be_bytes(src);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *s = s.wrapping_add(v);
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn sha256_hex(data: &[u8]) -> String {
    encode_hex(&sha256_bytes(data))
}

pub fn sha256_file(path: &Path) -> Result<(String, u64)> {
    let mut file =
        File::open(path).map_err(|e| Error::io(format!("failed to open {} for hashing", path.display()), e))?;
    let (mut hasher, mut buf, mut total) = (Sha256::new(), [0u8; 65_536], 0u64);
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| Error::io(format!("failed reading {} while hashing", path.display()), e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hasher.finalize_hex(), total))
}

pub fn find_model(query: &str) -> Option<&'static ModelSpec> {
    let q = query.trim();
    MODEL_CATALOG.iter().find(|m| {
        m.id.eq_ignore_ascii_case(q)
            || m.filename.eq_ignore_ascii_case(q)
            || m.aliases.iter().any(|a| a.eq_ignore_ascii_case(q))
    })
}

#[optimize(size)]
pub fn format_catalog() -> String {
    let mut out = String::from("Available pinned Parakeet GGUF models:\n");
    for m in MODEL_CATALOG {
        let mib = (m.size_bytes as f64) / (1024.0 * 1024.0);
        let _ = writeln!(
            out,
            "  {:<30} {:>6.1} MiB  {}\n    file   : {}\n    sha256 : {}\n    langs  : {} ({})",
            m.id, mib, m.display_name, m.filename, m.sha256, m.languages, m.license
        );
    }
    out
}

pub fn verify_file(path: &Path, expected_size: u64, expected_sha256: &str) -> Result<()> {
    let meta = fs::metadata(path).map_err(|e| Error::io(format!("failed to stat {}", path.display()), e))?;
    if meta.len() != expected_size {
        return Err(Error::Other(format!(
            "size mismatch for {}: expected {expected_size} bytes, got {} bytes",
            path.display(),
            meta.len()
        )));
    }
    let (actual_sha, hashed_bytes) = sha256_file(path)?;
    if hashed_bytes != expected_size {
        return Err(Error::Other(format!(
            "read length mismatch for {}: expected {expected_size} bytes, read {hashed_bytes} bytes",
            path.display()
        )));
    }
    if !actual_sha.eq_ignore_ascii_case(expected_sha256) {
        return Err(Error::Other(format!(
            "SHA-256 mismatch for {}:\n  expected: {expected_sha256}\n  actual  : {actual_sha}",
            path.display()
        )));
    }
    Ok(())
}

fn curl_executable() -> &'static str {
    if cfg!(target_os = "macos") && Path::new("/usr/bin/curl").exists() {
        "/usr/bin/curl"
    } else {
        "curl"
    }
}

#[optimize(size)]
pub fn download_model(id_or_alias: &str, dest_dir: Option<&Path>, force: bool) -> Result<PathBuf> {
    let spec = find_model(id_or_alias).ok_or_else(|| {
        Error::Cli(format!(
            "unknown model '{id_or_alias}'. Available models: {}",
            MODEL_CATALOG.iter().map(|m| m.id).collect::<Vec<_>>().join(", ")
        ))
    })?;
    let dir = dest_dir.map(Path::to_path_buf).unwrap_or_else(default_models_dir);
    fs::create_dir_all(&dir)
        .map_err(|e| Error::io(format!("failed to create models directory {}", dir.display()), e))?;
    let final_path = dir.join(spec.filename);
    if !force && final_path.exists() {
        match verify_file(&final_path, spec.size_bytes, spec.sha256) {
            Ok(()) => {
                eprintln!(
                    "[screwtape] {} already present and verified at {}",
                    spec.id,
                    final_path.display()
                );
                return Ok(final_path);
            }
            Err(err) => eprintln!("[screwtape] existing file failed verification ({err}); re-downloading..."),
        }
    }
    let part_path = dir.join(format!("{}.part", spec.filename));
    if force || fs::metadata(&part_path).is_ok_and(|m| m.len() > spec.size_bytes) {
        let _ = fs::remove_file(&part_path);
    }
    eprintln!(
        "[screwtape] downloading {} ({:.1} MiB) -> {}",
        spec.id,
        (spec.size_bytes as f64) / (1024.0 * 1024.0),
        final_path.display()
    );

    let curl = curl_executable();
    let is_tty = std::io::stderr().is_terminal();
    let mut last_err = String::from("no download URLs configured");
    let mut downloaded = false;
    for &url in spec.urls {
        let mut cmd = Command::new(curl);
        cmd.args([
            "--fail",
            "--location",
            "--continue-at",
            "-",
            "--retry",
            "2",
            "--retry-delay",
            "1",
        ]);
        if is_tty {
            cmd.arg("--progress-bar");
        } else {
            cmd.args(["--silent", "--show-error"]);
        }
        let status = cmd
            .arg("--output")
            .arg(&part_path)
            .arg(url)
            .status()
            .map_err(|e| Error::io(format!("failed to execute `{curl}`"), e))?;
        if status.success() {
            downloaded = true;
            break;
        }
        last_err = format!("`{curl}` exited with status {status} while downloading {url}");
        let _ = fs::remove_file(&part_path);
    }
    if !downloaded {
        return Err(Error::Other(last_err));
    }

    eprintln!("[screwtape] verifying SHA-256 ({})...", spec.sha256);
    if let Err(err) = verify_file(&part_path, spec.size_bytes, spec.sha256) {
        let _ = fs::remove_file(&part_path);
        return Err(err);
    }
    fs::rename(&part_path, &final_path).map_err(|e| {
        Error::io(
            format!("failed to rename {} -> {}", part_path.display(), final_path.display()),
            e,
        )
    })?;
    eprintln!("[screwtape] verified and installed {}", final_path.display());
    Ok(final_path)
}

pub fn self_test_download_catalog() -> Result<String> {
    let vectors = [
        (
            b"".as_slice(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc".as_slice(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".as_slice(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
    ];
    for (input, expected) in vectors {
        let got = sha256_hex(input);
        if got != expected {
            return Err(Error::Other(format!(
                "SHA-256 mismatch: expected {expected}, got {got}"
            )));
        }
    }
    if find_model("parakeet-unified-en-0.6b-q8").is_none() || find_model("parakeet-tdt-0.6b-v3-q8").is_none() {
        return Err(Error::Other(
            "missing expected pinned Parakeet models in catalog".into(),
        ));
    }
    Ok(format!(
        "FIPS 180-4 SHA-256 vectors + {} pinned models verified",
        MODEL_CATALOG.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut h = Sha256::new();
        for _ in 0..1000 {
            h.update(&[b'a'; 1000]);
        }
        assert_eq!(
            h.finalize_hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn catalog_lookup_and_verify_file() {
        let u = find_model("unified").unwrap();
        assert_eq!(u.size_bytes, 731_357_568);
        assert_eq!(find_model("multilingual").unwrap().sha256.len(), 64);
        let tmp = std::env::temp_dir().join(format!("screwtape-sha256-verify-{}.bin", std::process::id()));
        fs::write(&tmp, b"abc").unwrap();
        verify_file(
            &tmp,
            3,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )
        .unwrap();
        assert!(
            verify_file(
                &tmp,
                4,
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )
            .is_err()
        );
        let _ = fs::remove_file(&tmp);
    }
}
