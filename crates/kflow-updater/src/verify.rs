//! Cryptographic SHA-256 verification against GitHub Release `SHA256SUMS.txt` using `ring`.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use ring::digest::{Context, SHA256};

/// Computes the lowercase hex SHA-256 digest of a file in streaming chunks.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("해시 검증용 파일 열기 실패: {e}"))?;
    let mut ctx = Context::new(&SHA256);
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("해시 계산 중 파일 읽기 실패: {e}"))?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
    }
    let digest = ctx.finish();
    Ok(bytes_to_hex(digest.as_ref()))
}

/// Computes the lowercase hex SHA-256 digest of an in-memory byte slice.
pub fn sha256_bytes(data: &[u8]) -> String {
    let digest = ring::digest::digest(&SHA256, data);
    bytes_to_hex(digest.as_ref())
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Parses a standard `sha256sum` manifest (`<64-hex>  <filename>`) and looks up `asset_name`.
pub fn lookup_sha256_in_manifest(manifest: &str, asset_name: &str) -> Option<String> {
    for raw_line in manifest.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let hash = parts.next()?;
        let name = parts.next()?.trim_start_matches('*');
        if hash.len() == 64 && hash.chars().all(|c| c.is_ascii_hexdigit()) {
            let base = Path::new(name)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(name);
            if base == asset_name || name == asset_name {
                return Some(hash.to_ascii_lowercase());
            }
        }
    }
    None
}

/// Verifies that `path` matches `expected_hex` (case-insensitive 64-char SHA-256).
pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<String, String> {
    let actual = sha256_file(path)?;
    let expected = expected_hex.trim().to_ascii_lowercase();
    if actual != expected {
        return Err(format!(
            "SHA-256 무결성 검증 실패!\n  기대값: {expected}\n  실제값: {actual}"
        ));
    }
    Ok(actual)
}
