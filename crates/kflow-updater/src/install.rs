//! Pure-Rust archive extraction (`.tar.gz` & `.zip`) and safe atomic self-replacement
//! across Linux, Windows, macOS (`.app` bundle or CLI bin), and Android (`.apk`).

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use flate2::read::GzDecoder;
use zip::ZipArchive;

/// Result of installing a verified release archive.
#[derive(Clone, Debug)]
pub enum InstallOutcome {
    /// Binaries (or macOS `.app` bundle) were replaced in-place; ready to restart.
    RestartReady {
        launch_exe: PathBuf,
        updated_files: Vec<String>,
        sha256: String,
    },
    /// Android APK was downloaded & SHA-256 verified; tap to install via Android Package Installer.
    ApkDownloaded {
        apk_path: PathBuf,
        sha256: String,
    },
    /// Install directory is read-only (e.g. `/usr/bin` or `Program Files`); verified archive saved safely.
    ManualInstallNeeded {
        archive_path: PathBuf,
        reason: String,
        sha256: String,
    },
}

/// Removes leftover `*.old` files created during the previous in-place update (especially on Windows).
pub fn cleanup_previous_update() {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    if let Some(dir) = exe.parent() {
        for base in [
            "kflow",
            "kflow.exe",
            "kflow-mcp",
            "kflow-mcp.exe",
            "kflowc",
            "kflowc.exe",
        ] {
            let old = dir.join(format!("{base}.old"));
            if old.exists() {
                let _ = fs::remove_file(&old);
            }
        }
    }
    if let Some(bundle) = enclosing_macos_app_bundle(&exe) {
        if let Some(parent) = bundle.parent() {
            if let Some(name) = bundle.file_name().and_then(|s| s.to_str()) {
                let old_bundle = parent.join(format!("{name}.old"));
                if old_bundle.exists() {
                    let _ = fs::remove_dir_all(&old_bundle);
                }
            }
        }
    }
}

/// Spawns the newly installed binary detached so the current process can exit cleanly.
pub fn relaunch_binary(launch_exe: &Path) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    if let Some(bundle) = enclosing_macos_app_bundle(launch_exe) {
        Command::new("open")
            .arg("-n")
            .arg(&bundle)
            .spawn()
            .map_err(|e| format!("macOS 앱 재실행 실패: {e}"))?;
        return Ok(());
    }

    Command::new(launch_exe)
        .spawn()
        .map_err(|e| format!("업데이트된 실행 파일 재실행 실패 ({}): {e}", launch_exe.display()))?;
    Ok(())
}

/// Detects whether `exe` resides inside a macOS `*.app/Contents/MacOS/<bin>` bundle.
pub fn enclosing_macos_app_bundle(exe: &Path) -> Option<PathBuf> {
    let macos_dir = exe.parent()?;
    if macos_dir.file_name()?.to_str()? != "MacOS" {
        return None;
    }
    let contents_dir = macos_dir.parent()?;
    if contents_dir.file_name()?.to_str()? != "Contents" {
        return None;
    }
    let app_dir = contents_dir.parent()?;
    if app_dir.extension()?.to_str()? == "app" {
        Some(app_dir.to_path_buf())
    } else {
        None
    }
}

/// Signals Android's `KFlowActivity` (via atomic `.install-request` trigger in `KFlow-Updates`)
/// to open the system PackageInstaller for a SHA-256 verified APK so the app upgrades in-place.
pub fn trigger_android_apk_install(apk_path: &Path) -> Result<(), String> {
    let file_name = apk_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "APK 파일 이름을 확인할 수 없습니다.".to_string())?;
    if !file_name.to_ascii_lowercase().ends_with(".apk")
        || file_name.contains('/')
        || file_name.contains('\\')
        || file_name.contains("..")
    {
        return Err(format!("유효하지 않은 APK 파일 이름입니다: {file_name}"));
    }
    if !apk_path.is_file() {
        return Err(format!(
            "검증된 APK 파일을 찾을 수 없습니다: {}",
            apk_path.display()
        ));
    }
    let dir = apk_path
        .parent()
        .ok_or_else(|| "APK 저장 폴더를 확인할 수 없습니다.".to_string())?;
    let tmp_req = dir.join(".install-request.tmp");
    let req = dir.join(".install-request");
    fs::write(&tmp_req, format!("{file_name}\n"))
        .map_err(|e| format!("안드로이드 설치 요청 생성 실패: {e}"))?;
    fs::rename(&tmp_req, &req)
        .map_err(|e| format!("안드로이드 설치 요청 전달 실패: {e}"))?;
    Ok(())
}

/// Returns `true` when `exe` appears to be a local Cargo development build (`.../target/debug/...`
/// or `.../target/release/...`) so silent background auto-install does not overwrite developer builds.
pub fn is_dev_build_path(exe: &Path) -> bool {
    let comps: Vec<String> = exe
        .components()
        .filter_map(|c| match c {
            Component::Normal(os) => os.to_str().map(|s| s.to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    comps.windows(2).any(|w| {
        w[0] == "target" && (w[1] == "debug" || w[1] == "release")
            || w[0] == "deps" && w[1].starts_with("kflow")
    })
}

/// Installs a verified release archive (`tar.gz`, `zip`, or `apk`) targeting `target_exe`.
pub fn install_verified_archive(
    archive_path: &Path,
    asset_name: &str,
    target_exe: &Path,
    verified_sha256: &str,
) -> Result<InstallOutcome, String> {
    install_verified_archive_with_options(archive_path, asset_name, target_exe, verified_sha256, true)
}

/// Installs a verified release archive with control over whether Android's system PackageInstaller
/// is immediately triggered (`auto_launch_android = false` stages the verified APK quietly for 1-tap install).
pub fn install_verified_archive_with_options(
    archive_path: &Path,
    asset_name: &str,
    target_exe: &Path,
    verified_sha256: &str,
    auto_launch_android: bool,
) -> Result<InstallOutcome, String> {
    let lower = asset_name.to_ascii_lowercase();

    // Android APK flow: keep verified APK in user Documents/KFlow-Updates and hand off to PackageInstaller
    if lower.ends_with(".apk") {
        let dest_dir = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("Documents")
            .join("KFlow-Updates");
        fs::create_dir_all(&dest_dir)
            .map_err(|e| format!("APK 저장 폴더 생성 실패: {e}"))?;
        let dest = dest_dir.join(asset_name);
        fs::copy(archive_path, &dest).map_err(|e| format!("APK 복사 실패: {e}"))?;
        #[cfg(target_os = "android")]
        if auto_launch_android {
            let _ = trigger_android_apk_install(&dest);
        }
        #[cfg(not(target_os = "android"))]
        let _ = auto_launch_android;
        return Ok(InstallOutcome::ApkDownloaded {
            apk_path: dest,
            sha256: verified_sha256.to_string(),
        });
    }

    let install_dir = target_exe
        .parent()
        .ok_or_else(|| "현재 실행 파일의 상위 폴더를 찾을 수 없습니다.".to_string())?;

    // Check write permission before touching anything
    let check_dir = enclosing_macos_app_bundle(target_exe)
        .and_then(|b| b.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| install_dir.to_path_buf());
    if !is_dir_writable(&check_dir) {
        let fallback_dir = std::env::temp_dir().join("kflow-updates");
        let _ = fs::create_dir_all(&fallback_dir);
        let saved = fallback_dir.join(asset_name);
        let _ = fs::copy(archive_path, &saved);
        return Ok(InstallOutcome::ManualInstallNeeded {
            archive_path: saved,
            reason: format!(
                "설치 경로({})에 쓰기 권한이 없어 자동 덮어쓰기를 건너뛰었습니다.",
                check_dir.display()
            ),
            sha256: verified_sha256.to_string(),
        });
    }

    // Create staging directory on the SAME filesystem as target so `fs::rename` is atomic!
    static STAGE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = STAGE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let stage_dir = check_dir.join(format!(".kflow-update-stage-{}-{seq}", std::process::id()));
    if stage_dir.exists() {
        let _ = fs::remove_dir_all(&stage_dir);
    }
    fs::create_dir_all(&stage_dir).map_err(|e| format!("임시 스테이징 폴더 생성 실패: {e}"))?;

    let extract_res = if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        extract_tar_gz(archive_path, &stage_dir)
    } else if lower.ends_with(".zip") {
        extract_zip(archive_path, &stage_dir)
    } else {
        Err(format!("지원하지 않는 아카이브 형식입니다: {asset_name}"))
    };

    if let Err(e) = extract_res {
        let _ = fs::remove_dir_all(&stage_dir);
        return Err(e);
    }

    // Case 1: Running inside a macOS `KFlow.app` bundle AND archive contains `KFlow.app`
    if let Some(current_bundle) = enclosing_macos_app_bundle(target_exe) {
        if let Some(new_bundle) = find_dir_named(&stage_dir, "KFlow.app") {
            let old_bundle = current_bundle.with_extension("app.old");
            if old_bundle.exists() {
                let _ = fs::remove_dir_all(&old_bundle);
            }
            fs::rename(&current_bundle, &old_bundle).map_err(|e| {
                let _ = fs::remove_dir_all(&stage_dir);
                format!("기존 KFlow.app 백업 이동 실패: {e}")
            })?;
            if let Err(e) = fs::rename(&new_bundle, &current_bundle) {
                // Rollback immediately!
                let _ = fs::rename(&old_bundle, &current_bundle);
                let _ = fs::remove_dir_all(&stage_dir);
                return Err(format!("신규 KFlow.app 설치 실패(원복 완료): {e}"));
            }
            let _ = fs::remove_dir_all(&old_bundle);
            let _ = fs::remove_dir_all(&stage_dir);
            return Ok(InstallOutcome::RestartReady {
                launch_exe: target_exe.to_path_buf(),
                updated_files: vec!["KFlow.app".into()],
                sha256: verified_sha256.to_string(),
            });
        }
    }

    // Case 2: Standard flat binary directory (Linux `.tar.gz`, Windows `.zip`, standalone macOS CLI)
    let target_name = target_exe
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("kflow");
    let is_exe_ext = target_name.to_ascii_lowercase().ends_with(".exe");
    let expected_bins: Vec<&str> = if is_exe_ext {
        vec!["kflow.exe", "kflow-mcp.exe", "kflowc.exe"]
    } else {
        vec!["kflow", "kflow-mcp", "kflowc"]
    };

    let mut updated = Vec::new();
    for bin_name in &expected_bins {
        let Some(staged_bin) = find_file_named(&stage_dir, bin_name) else {
            continue;
        };
        let dest = if *bin_name == target_name {
            target_exe.to_path_buf()
        } else {
            let sibling = install_dir.join(bin_name);
            // Update sibling binaries that already exist or install alongside primary binary
            if sibling.exists() || target_name.starts_with("kflow") {
                sibling
            } else {
                continue;
            }
        };
        set_executable_if_unix(&staged_bin);
        atomic_replace_file(&staged_bin, &dest).map_err(|e| {
            let _ = fs::remove_dir_all(&stage_dir);
            format!("{bin_name} 교체 실패: {e}")
        })?;
        updated.push((*bin_name).to_string());
    }

    // Also support custom binary filename (e.g., unit test fake binary name)
    if updated.is_empty() {
        if let Some(staged_primary) = find_file_named(&stage_dir, target_name)
            .or_else(|| find_file_named(&stage_dir, if is_exe_ext { "kflow.exe" } else { "kflow" }))
        {
            set_executable_if_unix(&staged_primary);
            atomic_replace_file(&staged_primary, target_exe).map_err(|e| {
                let _ = fs::remove_dir_all(&stage_dir);
                format!("{target_name} 교체 실패: {e}")
            })?;
            updated.push(target_name.to_string());
        }
    }

    let _ = fs::remove_dir_all(&stage_dir);

    if updated.is_empty() {
        return Err("다운로드된 아카이브 안에서 KFlow 실행 파일을 찾지 못했습니다.".into());
    }

    Ok(InstallOutcome::RestartReady {
        launch_exe: target_exe.to_path_buf(),
        updated_files: updated,
        sha256: verified_sha256.to_string(),
    })
}

fn atomic_replace_file(staged_new: &Path, dest: &Path) -> Result<(), String> {
    let old_backup = PathBuf::from(format!("{}.old", dest.display()));
    if old_backup.exists() {
        let _ = fs::remove_file(&old_backup);
    }

    let had_dest = dest.exists();
    if had_dest {
        fs::rename(dest, &old_backup).map_err(|e| format!("기존 파일 백업 이름 변경 실패: {e}"))?;
    }

    if let Err(e) = fs::rename(staged_new, dest) {
        if had_dest {
            let _ = fs::rename(&old_backup, dest);
        }
        return Err(format!("신규 바이너리 배치 실패(기존 파일 복원됨): {e}"));
    }

    // On Unix we can immediately unlink the `.old` binary even while the old process runs.
    // On Windows a running `.exe` stays locked until process exit; `cleanup_previous_update()` removes it on next boot.
    #[cfg(not(target_os = "windows"))]
    if old_backup.exists() {
        let _ = fs::remove_file(&old_backup);
    }

    Ok(())
}

fn is_dir_writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".kflow-write-probe-{}", std::process::id()));
    match File::create(&probe) {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn set_executable_if_unix(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(path) {
            let mut perms = meta.permissions();
            perms.set_mode(perms.mode() | 0o755);
            let _ = fs::set_permissions(path, perms);
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

fn sanitize_rel_path(raw: &str) -> Option<PathBuf> {
    let clean = raw.trim_start_matches("./").trim_start_matches('/');
    let p = Path::new(clean);
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::Normal(s) => out.push(s),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if out.as_os_str().is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Pure-Rust `.zip` extractor with zip-slip protection and Unix permission preservation.
pub fn extract_zip(archive_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let f = File::open(archive_path).map_err(|e| format!("ZIP 열기 실패: {e}"))?;
    let mut zip = ZipArchive::new(f).map_err(|e| format!("ZIP 파싱 실패: {e}"))?;
    for i in 0..zip.len() {
        let mut entry = zip
            .by_index(i)
            .map_err(|e| format!("ZIP 엔트리 읽기 실패: {e}"))?;
        let Some(rel) = entry.enclosed_name() else {
            continue;
        };
        let out_path = dest_dir.join(rel);
        if entry.is_dir() {
            fs::create_dir_all(&out_path)
                .map_err(|e| format!("ZIP 디렉터리 생성 실패: {e}"))?;
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("ZIP 상위 디렉터리 생성 실패: {e}"))?;
            }
            let mut out = File::create(&out_path)
                .map_err(|e| format!("ZIP 파일 쓰기 생성 실패: {e}"))?;
            io::copy(&mut entry, &mut out)
                .map_err(|e| format!("ZIP 파일 압축 해제 실패: {e}"))?;
            #[cfg(unix)]
            if let Some(mode) = entry.unix_mode() {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&out_path, fs::Permissions::from_mode(mode));
            }
        }
    }
    Ok(())
}

/// Pure-Rust POSIX ustar + GNU LongName `.tar.gz` extractor with path-traversal protection.
pub fn extract_tar_gz(archive_path: &Path, dest_dir: &Path) -> Result<(), String> {
    let f = File::open(archive_path).map_err(|e| format!("tar.gz 열기 실패: {e}"))?;
    let mut gz = GzDecoder::new(f);
    let mut header = [0u8; 512];
    let mut gnu_long_name: Option<String> = None;

    loop {
        if !read_exact_or_eof(&mut gz, &mut header)
            .map_err(|e| format!("tar 헤더 읽기 실패: {e}"))?
        {
            break;
        }
        // Two consecutive zero blocks mark end-of-archive
        if header.iter().all(|&b| b == 0) {
            break;
        }

        let size = parse_tar_octal(&header[124..136])
            .ok_or_else(|| "tar 파일 크기 필드 파싱 실패".to_string())?;
        let mode = parse_tar_octal(&header[100..108]).unwrap_or(0o644) as u32;
        let typeflag = header[156];

        let raw_name = if let Some(long) = gnu_long_name.take() {
            long
        } else {
            let name = cstr_from_slice(&header[0..100]);
            let prefix = cstr_from_slice(&header[345..500]);
            if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            }
        };

        // GNU long filename extension
        if typeflag == b'L' {
            let mut data = vec![0u8; size as usize];
            gz.read_exact(&mut data)
                .map_err(|e| format!("GNU long name 읽기 실패: {e}"))?;
            skip_tar_padding(&mut gz, size)?;
            gnu_long_name = Some(cstr_from_slice(&data));
            continue;
        }

        // Skip PAX extended metadata headers cleanly
        if typeflag == b'x' || typeflag == b'g' {
            let mut sink = io::sink();
            io::copy(&mut Read::by_ref(&mut gz).take(size), &mut sink)
                .map_err(|e| format!("PAX 메타데이터 건너뛰기 실패: {e}"))?;
            skip_tar_padding(&mut gz, size)?;
            continue;
        }

        let Some(rel) = sanitize_rel_path(&raw_name) else {
            let mut sink = io::sink();
            let _ = io::copy(&mut Read::by_ref(&mut gz).take(size), &mut sink);
            skip_tar_padding(&mut gz, size)?;
            continue;
        };
        let out_path = dest_dir.join(rel);

        if typeflag == b'5' {
            fs::create_dir_all(&out_path)
                .map_err(|e| format!("tar 디렉터리 생성 실패: {e}"))?;
            skip_tar_padding(&mut gz, size)?;
        } else if typeflag == 0 || typeflag == b'0' {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("tar 상위 디렉터리 생성 실패: {e}"))?;
            }
            let mut out = File::create(&out_path)
                .map_err(|e| format!("tar 파일 생성 실패: {e}"))?;
            io::copy(&mut Read::by_ref(&mut gz).take(size), &mut out)
                .map_err(|e| format!("tar 파일 해제 실패: {e}"))?;
            out.flush().map_err(|e| format!("tar 플러시 실패: {e}"))?;
            skip_tar_padding(&mut gz, size)?;

            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&out_path, fs::Permissions::from_mode(mode));
            }
            #[cfg(not(unix))]
            let _ = mode;
        } else {
            let mut sink = io::sink();
            let _ = io::copy(&mut Read::by_ref(&mut gz).take(size), &mut sink);
            skip_tar_padding(&mut gz, size)?;
        }
    }
    Ok(())
}

fn read_exact_or_eof(reader: &mut impl Read, buf: &mut [u8]) -> io::Result<bool> {
    let mut off = 0;
    while off < buf.len() {
        let n = reader.read(&mut buf[off..])?;
        if n == 0 {
            return if off == 0 {
                Ok(false)
            } else {
                Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated tar header",
                ))
            };
        }
        off += n;
    }
    Ok(true)
}

fn skip_tar_padding(reader: &mut impl Read, size: u64) -> Result<(), String> {
    let rem = (size % 512) as usize;
    if rem != 0 {
        let mut pad = [0u8; 512];
        reader
            .read_exact(&mut pad[..(512 - rem)])
            .map_err(|e| format!("tar 패딩 읽기 실패: {e}"))?;
    }
    Ok(())
}

fn parse_tar_octal(field: &[u8]) -> Option<u64> {
    let s = std::str::from_utf8(field)
        .ok()?
        .trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
    if s.is_empty() {
        Some(0)
    } else {
        u64::from_str_radix(s, 8).ok()
    }
}

fn cstr_from_slice(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

fn find_file_named(dir: &Path, filename: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            if p.file_name().and_then(|s| s.to_str()) == Some(filename) {
                return Some(p);
            }
        } else if p.is_dir() {
            if let Some(found) = find_file_named(&p, filename) {
                return Some(found);
            }
        }
    }
    None
}

fn find_dir_named(dir: &Path, dirname: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if p.file_name().and_then(|s| s.to_str()) == Some(dirname) {
                return Some(p);
            }
            if let Some(found) = find_dir_named(&p, dirname) {
                return Some(found);
            }
        }
    }
    None
}
