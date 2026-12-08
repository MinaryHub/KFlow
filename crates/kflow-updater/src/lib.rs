//! `kflow-updater`: Zero-OpenSSL, pure-Rust GitHub Releases auto-updater for KFlow.
//!
//! Supports Windows x86_64 (`.zip`), macOS arm64/x86_64 (`.zip` / `KFlow.app`),
//! Linux x86_64 (`.tar.gz`), and Android arm64 (`.apk`) with mandatory SHA-256
//! cryptographic verification against `SHA256SUMS.txt`.

pub mod http;
pub mod install;
pub mod prefs;
pub mod verify;

use std::cmp::Ordering;
use std::fmt;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

pub use install::{
    cleanup_previous_update, install_verified_archive, install_verified_archive_with_options,
    is_dev_build_path, relaunch_binary, trigger_android_apk_install, InstallOutcome,
};
pub use prefs::UpdaterPrefs;
pub use verify::{lookup_sha256_in_manifest, sha256_bytes, sha256_file, verify_file_sha256};

pub const DEFAULT_GITHUB_REPO: &str = "MinaryHub/KFlow";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Semantic version (`major.minor.patch` + optional prerelease tag).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub prerelease: Option<String>,
}

impl SemVer {
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim().trim_start_matches(['v', 'V']);
        let (core, prerelease) = match s.split_once('-') {
            Some((c, p)) => (c, Some(p.to_string())),
            None => (s, None),
        };
        let core = core.split('+').next()?;
        let mut it = core.split('.');
        let major = it.next()?.parse().ok()?;
        let minor = it.next()?.parse().ok()?;
        let patch = it.next().unwrap_or("0").parse().ok()?;
        Some(Self {
            major,
            minor,
            patch,
            prerelease,
        })
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.prerelease {
            Some(pre) => write!(f, "{}.{}.{}-{pre}", self.major, self.minor, self.patch),
            None => write!(f, "{}.{}.{}", self.major, self.minor, self.patch),
        }
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (&self.prerelease, &other.prerelease) {
                (None, None) => Ordering::Equal,
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (Some(a), Some(b)) => a.cmp(b),
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Target platform asset naming matching `.github/workflows/release.yml`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetPlatform {
    WindowsX64,
    MacosArm64,
    MacosX64,
    LinuxX64,
    AndroidArm64,
}

impl TargetPlatform {
    pub fn current() -> Option<Self> {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            Some(Self::WindowsX64)
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            Some(Self::MacosArm64)
        }
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        {
            Some(Self::MacosX64)
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            Some(Self::LinuxX64)
        }
        #[cfg(all(target_os = "android", target_arch = "aarch64"))]
        {
            Some(Self::AndroidArm64)
        }
        #[cfg(not(any(
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64"),
            all(target_os = "macos", target_arch = "x86_64"),
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "android", target_arch = "aarch64"),
        )))]
        {
            None
        }
    }

    /// Expected filename suffix in GitHub Release assets.
    pub fn asset_suffix(self) -> &'static str {
        match self {
            Self::WindowsX64 => "-windows-x86_64.zip",
            Self::MacosArm64 => "-macos-arm64.zip",
            Self::MacosX64 => "-macos-x86_64.zip",
            Self::LinuxX64 => "-linux-x86_64.tar.gz",
            Self::AndroidArm64 => "-android-arm64.apk",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::WindowsX64 => "Windows x86_64",
            Self::MacosArm64 => "macOS Apple Silicon",
            Self::MacosX64 => "macOS Intel x86_64",
            Self::LinuxX64 => "Linux x86_64",
            Self::AndroidArm64 => "Android arm64 (APK)",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReleaseAsset {
    pub name: String,
    pub download_url: String,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReleaseInfo {
    pub tag_name: String,
    pub version: SemVer,
    pub title: String,
    pub notes: String,
    pub html_url: String,
    pub published_at: String,
    pub asset: Option<ReleaseAsset>,
    pub checksums_url: Option<String>,
}

#[derive(Clone, Debug)]
pub enum UpdateCheck {
    UpToDate {
        current: SemVer,
        latest: SemVer,
        html_url: String,
    },
    UpdateAvailable {
        current: SemVer,
        release: ReleaseInfo,
    },
}

#[derive(Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    published_at: Option<String>,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

fn user_agent() -> String {
    format!("KFlow/{CURRENT_VERSION} (https://github.com/{DEFAULT_GITHUB_REPO})")
}

/// Resolves the GitHub Releases API URL (respects `KFLOW_UPDATE_API_URL` and `KFLOW_UPDATE_REPO`).
pub fn release_api_url() -> String {
    if let Ok(override_url) = std::env::var("KFLOW_UPDATE_API_URL") {
        if !override_url.trim().is_empty() {
            return override_url;
        }
    }
    let repo = std::env::var("KFLOW_UPDATE_REPO")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_GITHUB_REPO.to_string());
    format!("https://api.github.com/repos/{repo}/releases/latest")
}

/// Checks GitHub Releases for a newer KFlow version for the current platform.
pub fn check_for_update() -> Result<UpdateCheck, String> {
    let url = release_api_url();
    check_for_update_from_url(&url, CURRENT_VERSION, TargetPlatform::current())
}

/// Checks a specific GitHub Releases API endpoint against an explicit version & platform (also used by tests).
pub fn check_for_update_from_url(
    api_url: &str,
    current_version_str: &str,
    platform: Option<TargetPlatform>,
) -> Result<UpdateCheck, String> {
    let current = SemVer::parse(current_version_str)
        .ok_or_else(|| format!("현재 버전 파싱 실패: {current_version_str}"))?;
    let body = http::get_text(api_url, "application/vnd.github+json", &user_agent())?;
    let gh: GhRelease =
        serde_json::from_str(&body).map_err(|e| format!("GitHub 릴리즈 JSON 파싱 실패: {e}"))?;
    let latest = SemVer::parse(&gh.tag_name)
        .ok_or_else(|| format!("릴리즈 태그 버전 파싱 실패: {}", gh.tag_name))?;

    let asset = platform.and_then(|plat| {
        let suffix = plat.asset_suffix();
        gh.assets
            .iter()
            .find(|a| a.name.ends_with(suffix))
            .map(|a| ReleaseAsset {
                name: a.name.clone(),
                download_url: a.browser_download_url.clone(),
                size_bytes: a.size,
            })
    });

    let checksums_url = gh
        .assets
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("SHA256SUMS.txt"))
        .map(|a| a.browser_download_url.clone());

    let release = ReleaseInfo {
        tag_name: gh.tag_name,
        version: latest.clone(),
        title: gh.name.unwrap_or_else(|| format!("KFlow v{latest}")),
        notes: gh.body.unwrap_or_default(),
        html_url: gh.html_url.clone(),
        published_at: gh.published_at.unwrap_or_default(),
        asset,
        checksums_url,
    };

    // Update last-checked timestamp in prefs best-effort
    let mut p = UpdaterPrefs::load();
    p.last_checked_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    p.save();

    if latest > current {
        Ok(UpdateCheck::UpdateAvailable { current, release })
    } else {
        Ok(UpdateCheck::UpToDate {
            current,
            latest,
            html_url: gh.html_url,
        })
    }
}

/// Returns `true` when the running binary is eligible for silent background auto-installation
/// (i.e. on Android, or on desktop outside a local Cargo `target/debug` / `target/release` directory).
pub fn is_current_exe_auto_install_eligible() -> bool {
    if std::env::var_os("KFLOW_FORCE_AUTO_UPDATE").is_some() {
        return true;
    }
    #[cfg(target_os = "android")]
    {
        true
    }
    #[cfg(not(target_os = "android"))]
    {
        std::env::current_exe()
            .map(|p| !install::is_dev_build_path(&p))
            .unwrap_or(false)
    }
}

/// Downloads the platform archive, verifies SHA-256 against `SHA256SUMS.txt`, and installs it in-place.
pub fn download_and_install_update(
    release: &ReleaseInfo,
    cancel: &AtomicBool,
    on_progress: impl FnMut(u64, Option<u64>),
) -> Result<InstallOutcome, String> {
    download_and_install_update_with_options(release, cancel, true, on_progress)
}

/// Same as [`download_and_install_update`], with control over `auto_launch_android` so silent
/// background updates can stage a verified APK without unexpectedly opening Android's installer.
pub fn download_and_install_update_with_options(
    release: &ReleaseInfo,
    cancel: &AtomicBool,
    auto_launch_android: bool,
    on_progress: impl FnMut(u64, Option<u64>),
) -> Result<InstallOutcome, String> {
    let is_apk = release
        .asset
        .as_ref()
        .is_some_and(|a| a.name.to_ascii_lowercase().ends_with(".apk"));
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(_) if is_apk => std::path::PathBuf::from("kflow"),
        Err(e) => return Err(format!("현재 실행 파일 경로를 확인할 수 없습니다: {e}")),
    };
    download_and_install_to_exe_with_options(
        release,
        &exe,
        cancel,
        auto_launch_android,
        on_progress,
    )
}

/// Same as [`download_and_install_update`], targeting an explicit executable path (great for tests!).
pub fn download_and_install_to_exe(
    release: &ReleaseInfo,
    target_exe: &Path,
    cancel: &AtomicBool,
    on_progress: impl FnMut(u64, Option<u64>),
) -> Result<InstallOutcome, String> {
    download_and_install_to_exe_with_options(release, target_exe, cancel, true, on_progress)
}

/// Same as [`download_and_install_to_exe`], with explicit `auto_launch_android` control.
pub fn download_and_install_to_exe_with_options(
    release: &ReleaseInfo,
    target_exe: &Path,
    cancel: &AtomicBool,
    auto_launch_android: bool,
    on_progress: impl FnMut(u64, Option<u64>),
) -> Result<InstallOutcome, String> {
    let asset = release.asset.as_ref().ok_or_else(|| {
        "현재 운영체제/아키텍처용 릴리즈 바이너리를 찾지 못했습니다. 릴리즈 페이지에서 수동 다운로드해 주세요."
            .to_string()
    })?;

    static DL_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = DL_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join(format!("kflow-dl-{}-{seq}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let archive_path = tmp_dir.join(&asset.name);

    let dl_res = (|| -> Result<InstallOutcome, String> {
        // 1. Stream download archive directly to temp file with live progress
        {
            let mut f = File::create(&archive_path)
                .map_err(|e| format!("임시 다운로드 파일 생성 실패: {e}"))?;
            http::download_to_writer(
                &asset.download_url,
                "application/octet-stream",
                &user_agent(),
                &mut f,
                cancel,
                on_progress,
            )?;
        }

        // 2. Verify SHA-256 against SHA256SUMS.txt (mandatory when manifest exists!)
        let verified_sha256 = if let Some(sum_url) = &release.checksums_url {
            let manifest = http::get_text(sum_url, "text/plain", &user_agent())?;
            let expected = verify::lookup_sha256_in_manifest(&manifest, &asset.name).ok_or_else(
                || format!("SHA256SUMS.txt에서 '{}' 항목을 찾을 수 없습니다.", asset.name),
            )?;
            verify::verify_file_sha256(&archive_path, &expected)?
        } else {
            verify::sha256_file(&archive_path)?
        };

        // 3. Extract & atomically replace binaries (or save verified APK on Android)
        install::install_verified_archive_with_options(
            &archive_path,
            &asset.name,
            target_exe,
            &verified_sha256,
            auto_launch_android,
        )
    })();

    let _ = std::fs::remove_dir_all(&tmp_dir);
    dl_res
}

/// Opens the GitHub Release page (or fallback repo releases URL) in the user's default browser.
pub fn open_release_page(url: Option<&str>) -> Result<(), String> {
    let target = url
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("https://github.com/{DEFAULT_GITHUB_REPO}/releases/latest"));
    webbrowser::open(&target).map_err(|e| format!("브라우저 열기 실패: {e}"))
}
