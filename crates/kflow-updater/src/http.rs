//! Lightweight, pure-Rust HTTPS/1.1 & HTTP/1.1 streaming client backed by `rustls` + `ring`.
//!
//! Zero OpenSSL/system C dependencies — cross-compiles cleanly for Windows, macOS, Linux, and Android.
//! Supports:
//! - TLS 1.2 / 1.3 via `rustls` (`ring` crypto provider + system root store + Android CA fallback)
//! - Up to 8 HTTP redirects (`301`, `302`, `303`, `307`, `308`) for GitHub Release CDN assets
//! - `Content-Length` and `Transfer-Encoding: chunked`
//! - Streaming download directly to any `Write` sink with live byte progress and cancellation

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use url::Url;

const MAX_REDIRECTS: usize = 8;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const IO_TIMEOUT: Duration = Duration::from_secs(30);

static TLS_CONFIG: OnceLock<Result<Arc<ClientConfig>, String>> = OnceLock::new();

fn tls_config() -> Result<Arc<ClientConfig>, String> {
    TLS_CONFIG
        .get_or_init(|| {
            let mut roots = RootCertStore::empty();
            let native = rustls_native_certs::load_native_certs();
            for cert in native.certs {
                let _ = roots.add(cert);
            }

            // Fallback for Android / minimal Linux containers where native cert discovery may be empty
            if roots.is_empty() {
                load_fallback_pem_dirs(&mut roots);
            }
            if roots.is_empty() {
                return Err("시스템 TLS 루트 인증서(CA)를 찾을 수 없습니다.".into());
            }

            let provider = Arc::new(rustls::crypto::ring::default_provider());
            let cfg = ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .map_err(|e| format!("TLS 프로토콜 초기화 실패: {e}"))?
                .with_root_certificates(roots)
                .with_no_client_auth();
            Ok(Arc::new(cfg))
        })
        .clone()
}

fn load_fallback_pem_dirs(roots: &mut RootCertStore) {
    let candidate_files = [
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/cert.pem",
    ];
    for file in candidate_files {
        if let Ok(bytes) = std::fs::read(file) {
            add_pem_bytes(roots, &bytes);
        }
    }
    if !roots.is_empty() {
        return;
    }
    // Android system CA stores:
    // - Android 14+ (API 34+): APEX Conscrypt module (`/apex/com.android.conscrypt/cacerts`)
    // - Android <= 13: legacy system partition (`/system/etc/security/cacerts`)
    for dir in [
        "/apex/com.android.conscrypt/cacerts",
        "/system/etc/security/cacerts",
    ] {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                if let Ok(bytes) = std::fs::read(entry.path()) {
                    add_pem_bytes(roots, &bytes);
                }
            }
        }
    }
}

fn add_pem_bytes(roots: &mut RootCertStore, bytes: &[u8]) {
    use rustls_pki_types::pem::PemObject;
    use rustls_pki_types::CertificateDer;
    let mut cursor = io::Cursor::new(bytes);
    for cert in CertificateDer::pem_reader_iter(&mut cursor).flatten() {
        let _ = roots.add(cert);
    }
}

enum ConnStream {
    Plain(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl Read for ConnStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for ConnStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

fn connect_url(url: &Url) -> Result<ConnStream, String> {
    let scheme = url.scheme();
    if scheme != "https" && scheme != "http" {
        return Err(format!("지원하지 않는 URL 스킴입니다: {scheme}"));
    }
    let host = url
        .host_str()
        .ok_or_else(|| format!("URL에 호스트가 없습니다: {url}"))?;
    let port = url
        .port_or_known_default()
        .ok_or_else(|| format!("포트를 결정할 수 없습니다: {url}"))?;

    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS 조회 실패 ({host}): {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("호스트 주소를 찾을 수 없습니다: {host}"));
    }

    let mut last_err = None;
    let mut tcp = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT) {
            Ok(s) => {
                tcp = Some(s);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let tcp = tcp.ok_or_else(|| {
        format!(
            "서버 연결 실패 ({host}:{port}): {}",
            last_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "unknown error".into())
        )
    })?;
    let _ = tcp.set_read_timeout(Some(IO_TIMEOUT));
    let _ = tcp.set_write_timeout(Some(IO_TIMEOUT));

    if scheme == "http" {
        Ok(ConnStream::Plain(tcp))
    } else {
        let cfg = tls_config()?;
        let server_name = ServerName::try_from(host.to_string())
            .map_err(|e| format!("잘못된 TLS 서버명 ({host}): {e}"))?;
        let conn = ClientConnection::new(cfg, server_name)
            .map_err(|e| format!("TLS 세션 생성 실패: {e}"))?;
        Ok(ConnStream::Tls(Box::new(StreamOwned::new(conn, tcp))))
    }
}

/// Fetches a small text/JSON resource into memory (following redirects).
pub fn get_text(url_str: &str, accept: &str, user_agent: &str) -> Result<String, String> {
    let mut buf = Vec::new();
    let cancel = AtomicBool::new(false);
    download_to_writer(url_str, accept, user_agent, &mut buf, &cancel, |_, _| {})?;
    String::from_utf8(buf).map_err(|e| format!("UTF-8 응답 디코딩 실패: {e}"))
}

/// Streams a URL body directly into `writer` while reporting `(downloaded_bytes, total_bytes)`.
pub fn download_to_writer(
    url_str: &str,
    accept: &str,
    user_agent: &str,
    writer: &mut impl Write,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> Result<u64, String> {
    let mut current_url =
        Url::parse(url_str).map_err(|e| format!("잘못된 URL ({url_str}): {e}"))?;

    for _hop in 0..=MAX_REDIRECTS {
        if cancel.load(Ordering::Relaxed) {
            return Err("사용자가 업데이트 다운로드를 취소했습니다.".into());
        }

        let mut stream = connect_url(&current_url)?;
        let host = current_url.host_str().unwrap_or_default();
        let host_header = match current_url.port() {
            Some(p) => format!("{host}:{p}"),
            None => host.to_string(),
        };
        let mut path = current_url.path().to_string();
        if path.is_empty() {
            path.push('/');
        }
        if let Some(q) = current_url.query() {
            path.push('?');
            path.push_str(q);
        }

        let req = format!(
            "GET {path} HTTP/1.1\r\n\
             Host: {host_header}\r\n\
             User-Agent: {user_agent}\r\n\
             Accept: {accept}\r\n\
             Accept-Encoding: identity\r\n\
             Connection: close\r\n\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("HTTP 요청 전송 실패: {e}"))?;
        stream
            .flush()
            .map_err(|e| format!("HTTP 요청 플러시 실패: {e}"))?;

        let mut reader = BufReader::with_capacity(32 * 1024, stream);
        let mut status_line = String::new();
        reader
            .read_line(&mut status_line)
            .map_err(|e| format!("HTTP 응답 읽기 실패: {e}"))?;
        let status_code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| format!("잘못된 HTTP 상태 응답: {}", status_line.trim()))?;

        let mut location: Option<String> = None;
        let mut content_length: Option<u64> = None;
        let mut is_chunked = false;

        loop {
            let mut line = String::new();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("HTTP 헤더 읽기 실패: {e}"))?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "location" => location = Some(val.to_string()),
                    "content-length" => content_length = val.parse::<u64>().ok(),
                    "transfer-encoding" if val.to_ascii_lowercase().contains("chunked") => {
                        is_chunked = true;
                    }
                    _ => {}
                }
            }
        }

        if matches!(status_code, 301 | 302 | 303 | 307 | 308) {
            let loc = location.ok_or_else(|| "리다이렉트 Location 헤더가 비어 있습니다.".to_string())?;
            current_url = current_url
                .join(&loc)
                .map_err(|e| format!("리다이렉트 URL 해석 실패 ({loc}): {e}"))?;
            continue;
        }

        if !(200..300).contains(&status_code) {
            let mut snippet = vec![0u8; 512];
            let read_n = reader.read(&mut snippet).unwrap_or(0);
            let msg = String::from_utf8_lossy(&snippet[..read_n]);
            return Err(format!("HTTP {status_code} 오류 ({current_url}): {}", msg.trim()));
        }

        on_progress(0, content_length);
        let mut downloaded = 0u64;

        if is_chunked {
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err("사용자가 업데이트 다운로드를 취소했습니다.".into());
                }
                let mut size_line = String::new();
                let n = reader
                    .read_line(&mut size_line)
                    .map_err(|e| format!("청크 크기 읽기 실패: {e}"))?;
                if n == 0 {
                    break;
                }
                let hex = size_line.split(';').next().unwrap_or("").trim();
                let chunk_len = usize::from_str_radix(hex, 16)
                    .map_err(|e| format!("잘못된 청크 헤더 ({hex}): {e}"))?;
                if chunk_len == 0 {
                    break;
                }
                let mut rem = chunk_len;
                let mut buf = [0u8; 32 * 1024];
                while rem > 0 {
                    if cancel.load(Ordering::Relaxed) {
                        return Err("사용자가 업데이트 다운로드를 취소했습니다.".into());
                    }
                    let want = rem.min(buf.len());
                    let r = reader
                        .read(&mut buf[..want])
                        .map_err(|e| format!("청크 데이터 읽기 실패: {e}"))?;
                    if r == 0 {
                        return Err("예상치 못한 연결 종료(청크 전송 중)".into());
                    }
                    writer
                        .write_all(&buf[..r])
                        .map_err(|e| format!("다운로드 쓰기 실패: {e}"))?;
                    rem -= r;
                    downloaded += r as u64;
                    on_progress(downloaded, content_length);
                }
                let mut crlf = String::new();
                let _ = reader.read_line(&mut crlf);
            }
        } else {
            let mut buf = [0u8; 64 * 1024];
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err("사용자가 업데이트 다운로드를 취소했습니다.".into());
                }
                let r = match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(e)
                        if e.kind() == io::ErrorKind::UnexpectedEof
                            && content_length.map(|cl| downloaded >= cl).unwrap_or(true) =>
                    {
                        break;
                    }
                    Err(e) => return Err(format!("응답 본문 읽기 실패: {e}")),
                };
                writer
                    .write_all(&buf[..r])
                    .map_err(|e| format!("다운로드 쓰기 실패: {e}"))?;
                downloaded += r as u64;
                on_progress(downloaded, content_length);
                if let Some(cl) = content_length {
                    if downloaded >= cl {
                        break;
                    }
                }
            }
            if let Some(cl) = content_length {
                if downloaded < cl {
                    return Err(format!(
                        "다운로드가 불완전합니다 ({downloaded} / {cl} bytes)."
                    ));
                }
            }
        }

        writer
            .flush()
            .map_err(|e| format!("파일 플러시 실패: {e}"))?;
        return Ok(downloaded);
    }

    Err(format!("리다이렉트 횟수({MAX_REDIRECTS})를 초과했습니다."))
}
