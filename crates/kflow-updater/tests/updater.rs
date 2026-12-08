use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use flate2::write::GzEncoder;
use flate2::Compression;
use kflow_updater::{
    check_for_update_from_url, download_and_install_to_exe, lookup_sha256_in_manifest,
    sha256_bytes, InstallOutcome, SemVer, TargetPlatform, UpdateCheck,
};

#[test]
fn test_semver_ordering_and_parsing() {
    let v040 = SemVer::parse("v0.4.0").unwrap();
    let v050 = SemVer::parse("0.5.0").unwrap();
    let v0100 = SemVer::parse("v0.10.0").unwrap();
    let v060_rc = SemVer::parse("v0.6.0-rc.1").unwrap();
    let v060 = SemVer::parse("0.6.0").unwrap();

    assert!(v040 < v050);
    assert!(v050 < v060_rc);
    assert!(v060_rc < v060);
    assert!(v060 < v0100);
    assert_eq!(v050.to_string(), "0.5.0");
}

#[test]
fn test_sha256_manifest_lookup() {
    let h = sha256_bytes(b"hello kflow");
    assert_eq!(h.len(), 64);
    let manifest = format!(
        "0000000000000000000000000000000000000000000000000000000000000000  other.zip\n\
         {h}  kflow-0.6.0-linux-x86_64.tar.gz\n"
    );
    assert_eq!(
        lookup_sha256_in_manifest(&manifest, "kflow-0.6.0-linux-x86_64.tar.gz").as_deref(),
        Some(h.as_str())
    );
    assert!(lookup_sha256_in_manifest(&manifest, "missing.zip").is_none());
}

fn build_tar_gz(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut tar_bytes = Vec::new();
    for (name, data) in files {
        let mut hdr = [0u8; 512];
        let nb = name.as_bytes();
        hdr[..nb.len()].copy_from_slice(nb);
        hdr[100..108].copy_from_slice(b"0000755\0");
        hdr[108..116].copy_from_slice(b"0000000\0");
        hdr[116..124].copy_from_slice(b"0000000\0");
        let sz = format!("{:011o}\0", data.len());
        hdr[124..136].copy_from_slice(sz.as_bytes());
        hdr[136..148].copy_from_slice(b"00000000000\0");
        hdr[148..156].copy_from_slice(b"        ");
        hdr[156] = b'0';
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let cksum: u32 = hdr.iter().map(|&b| b as u32).sum();
        let ck = format!("{cksum:06o}\0 ");
        hdr[148..156].copy_from_slice(ck.as_bytes());
        tar_bytes.extend_from_slice(&hdr);
        tar_bytes.extend_from_slice(data);
        let pad = (512 - (data.len() % 512)) % 512;
        tar_bytes.extend(std::iter::repeat_n(0u8, pad));
    }
    tar_bytes.extend(std::iter::repeat_n(0u8, 1024));

    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&tar_bytes).unwrap();
    enc.finish().unwrap()
}

fn build_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut cursor);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        for (name, data) in files {
            zw.start_file(*name, opts).unwrap();
            zw.write_all(data).unwrap();
        }
        zw.finish().unwrap();
    }
    cursor.into_inner()
}

fn spawn_mock_release_server(
    asset_name: &'static str,
    archive_bytes: Vec<u8>,
    manifest_override: Option<String>,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://127.0.0.1:{}", addr.port());
    let base_for_thread = base.clone();

    let sha = sha256_bytes(&archive_bytes);
    let manifest = manifest_override.unwrap_or_else(|| format!("{sha}  {asset_name}\n"));
    let release_json = format!(
        r#"{{
            "tag_name": "v0.6.0",
            "name": "KFlow v0.6.0 Test Release",
            "body": "Test auto-updater release notes",
            "html_url": "{base_for_thread}/releases/v0.6.0",
            "published_at": "2026-12-03T00:00:00Z",
            "assets": [
                {{
                    "name": "{asset_name}",
                    "browser_download_url": "{base_for_thread}/redirect/{asset_name}",
                    "size": {}
                }},
                {{
                    "name": "SHA256SUMS.txt",
                    "browser_download_url": "{base_for_thread}/files/SHA256SUMS.txt",
                    "size": {}
                }}
            ]
        }}"#,
        archive_bytes.len(),
        manifest.len()
    );

    thread::spawn(move || {
        // Handle up to 6 requests cleanly
        for _ in 0..6 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let path = req
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .unwrap_or("/");

            if path == "/api/latest" {
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    release_json.len(),
                    release_json
                );
                let _ = stream.write_all(resp.as_bytes());
            } else if path.starts_with("/redirect/") {
                let loc = format!("/files/{asset_name}");
                let resp = format!(
                    "HTTP/1.1 302 Found\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(resp.as_bytes());
            } else if path == format!("/files/{asset_name}") {
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    archive_bytes.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&archive_bytes);
            } else if path == "/files/SHA256SUMS.txt" {
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    manifest.len(),
                    manifest
                );
                let _ = stream.write_all(resp.as_bytes());
            } else {
                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
            }
        }
    });

    format!("{base}/api/latest")
}

#[test]
fn test_end_to_end_tar_gz_update_with_redirect_and_sha256() {
    let archive = build_tar_gz(&[
        ("kflow-0.6.0/kflow", b"NEW_KFLOW_LINUX_BINARY_060"),
        ("kflow-0.6.0/kflowc", b"NEW_KFLOWC_LINUX_BINARY_060"),
    ]);
    let api_url = spawn_mock_release_server("kflow-0.6.0-linux-x86_64.tar.gz", archive, None);

    let check = check_for_update_from_url(&api_url, "0.5.0", Some(TargetPlatform::LinuxX64))
        .expect("check release");
    let release = match check {
        UpdateCheck::UpdateAvailable { current, release } => {
            assert_eq!(current.to_string(), "0.5.0");
            assert_eq!(release.version.to_string(), "0.6.0");
            release
        }
        other => panic!("expected UpdateAvailable, got {other:?}"),
    };

    let dir = std::env::temp_dir().join(format!("kflow-test-targz-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let fake_exe = dir.join("kflow");
    let fake_cli = dir.join("kflowc");
    std::fs::write(&fake_exe, b"OLD_KFLOW_050").unwrap();
    std::fs::write(&fake_cli, b"OLD_KFLOWC_050").unwrap();

    let cancel = AtomicBool::new(false);
    let last_bytes = Arc::new(AtomicU64::new(0));
    let last_bytes_cb = last_bytes.clone();
    let outcome = download_and_install_to_exe(&release, &fake_exe, &cancel, move |dl, _tot| {
        last_bytes_cb.store(dl, Ordering::Relaxed);
    })
    .expect("install tar.gz");

    match outcome {
        InstallOutcome::RestartReady { updated_files, .. } => {
            assert!(updated_files.iter().any(|f| f == "kflow"));
            assert!(updated_files.iter().any(|f| f == "kflowc"));
        }
        other => panic!("expected RestartReady, got {other:?}"),
    }
    assert!(last_bytes.load(Ordering::Relaxed) > 0);
    assert_eq!(
        std::fs::read(&fake_exe).unwrap(),
        b"NEW_KFLOW_LINUX_BINARY_060"
    );
    assert_eq!(
        std::fs::read(&fake_cli).unwrap(),
        b"NEW_KFLOWC_LINUX_BINARY_060"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_end_to_end_zip_update_replaces_exe() {
    let archive = build_zip(&[
        ("kflow.exe", b"NEW_WINDOWS_KFLOW_060"),
        ("kflow-mcp.exe", b"NEW_WINDOWS_MCP_060"),
    ]);
    let api_url = spawn_mock_release_server("kflow-0.6.0-windows-x86_64.zip", archive, None);

    let check = check_for_update_from_url(&api_url, "0.5.0", Some(TargetPlatform::WindowsX64))
        .expect("check release");
    let UpdateCheck::UpdateAvailable { release, .. } = check else {
        panic!("expected UpdateAvailable");
    };

    let dir = std::env::temp_dir().join(format!("kflow-test-zip-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let fake_exe = dir.join("kflow.exe");
    std::fs::write(&fake_exe, b"OLD_WINDOWS_KFLOW_050").unwrap();

    let cancel = AtomicBool::new(false);
    let outcome =
        download_and_install_to_exe(&release, &fake_exe, &cancel, |_, _| {}).expect("install zip");
    assert!(matches!(outcome, InstallOutcome::RestartReady { .. }));
    assert_eq!(std::fs::read(&fake_exe).unwrap(), b"NEW_WINDOWS_KFLOW_060");
    assert_eq!(
        std::fs::read(dir.join("kflow-mcp.exe")).unwrap(),
        b"NEW_WINDOWS_MCP_060"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_tampered_sha256_is_rejected_without_touching_binary() {
    let archive = build_tar_gz(&[("kflow-0.6.0/kflow", b"MALICIOUS_PAYLOAD")]);
    let bad_manifest = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff  kflow-0.6.0-linux-x86_64.tar.gz\n".to_string();
    let api_url =
        spawn_mock_release_server("kflow-0.6.0-linux-x86_64.tar.gz", archive, Some(bad_manifest));

    let UpdateCheck::UpdateAvailable { release, .. } =
        check_for_update_from_url(&api_url, "0.5.0", Some(TargetPlatform::LinuxX64)).unwrap()
    else {
        panic!("expected UpdateAvailable");
    };

    let dir = std::env::temp_dir().join(format!("kflow-test-badsha-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let fake_exe = dir.join("kflow");
    std::fs::write(&fake_exe, b"ORIGINAL_SAFE_BINARY").unwrap();

    let cancel = AtomicBool::new(false);
    let err = download_and_install_to_exe(&release, &fake_exe, &cancel, |_, _| {})
        .expect_err("must reject mismatched sha256");
    assert!(err.contains("SHA-256"), "unexpected error: {err}");
    assert_eq!(std::fs::read(&fake_exe).unwrap(), b"ORIGINAL_SAFE_BINARY");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_android_apk_install_trigger_is_atomic_and_validated() {
    let dir = std::env::temp_dir().join(format!("kflow-test-apk-trigger-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let apk = dir.join("kflow-0.8.0-android-arm64.apk");
    std::fs::write(&apk, b"PK\x03\x04FAKE_APK").unwrap();

    kflow_updater::trigger_android_apk_install(&apk).expect("trigger succeeds for valid APK");
    let req = dir.join(".install-request");
    assert_eq!(
        std::fs::read_to_string(&req).unwrap().trim(),
        "kflow-0.8.0-android-arm64.apk"
    );
    assert!(!dir.join(".install-request.tmp").exists());

    let non_apk = dir.join("not_an_apk.txt");
    std::fs::write(&non_apk, b"hello").unwrap();
    assert!(kflow_updater::trigger_android_apk_install(&non_apk).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_updater_prefs_backwards_compatible_auto_install_defaults() {
    let legacy_json = r#"{"auto_check_on_startup":true,"skipped_version":null,"last_checked_unix":1700000000}"#;
    let prefs: kflow_updater::UpdaterPrefs = serde_json::from_str(legacy_json).unwrap();
    assert!(prefs.auto_check_on_startup);
    assert!(prefs.auto_install_updates);
    assert_eq!(prefs.check_interval_hours, 4);
    assert_eq!(prefs.check_interval_secs(), 4 * 3600);
}

#[test]
fn test_dev_build_path_detection() {
    use std::path::Path;
    assert!(kflow_updater::is_dev_build_path(Path::new(
        "/home/dev/KFlow/target/debug/kflow"
    )));
    assert!(kflow_updater::is_dev_build_path(Path::new(
        "C:/src/KFlow/target/release/kflow.exe"
    )));
    assert!(!kflow_updater::is_dev_build_path(Path::new(
        "/opt/kflow/kflow"
    )));
    assert!(!kflow_updater::is_dev_build_path(Path::new(
        "/Applications/KFlow.app/Contents/MacOS/kflow"
    )));
}
