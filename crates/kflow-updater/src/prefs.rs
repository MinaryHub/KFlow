//! Persisted auto-update preferences (startup auto-check toggle & skipped version tag).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

fn default_check_interval_hours() -> u32 {
    4
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdaterPrefs {
    #[serde(default = "default_true")]
    pub auto_check_on_startup: bool,
    #[serde(default = "default_true")]
    pub auto_install_updates: bool,
    #[serde(default = "default_check_interval_hours")]
    pub check_interval_hours: u32,
    #[serde(default)]
    pub skipped_version: Option<String>,
    #[serde(default)]
    pub last_checked_unix: u64,
}

impl Default for UpdaterPrefs {
    fn default() -> Self {
        Self {
            auto_check_on_startup: true,
            auto_install_updates: true,
            check_interval_hours: default_check_interval_hours(),
            skipped_version: None,
            last_checked_unix: 0,
        }
    }
}

impl UpdaterPrefs {
    /// Clamped periodic background check interval in seconds (1h..=168h).
    pub fn check_interval_secs(&self) -> u64 {
        u64::from(self.check_interval_hours.clamp(1, 168)) * 3600
    }
}

pub fn prefs_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    let base = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("KFlow");

    #[cfg(target_os = "macos")]
    let base = std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join("Library/Application Support/KFlow"))
        .unwrap_or_else(std::env::temp_dir);

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .unwrap_or_else(std::env::temp_dir)
        .join("kflow");

    base.join("updater.json")
}

impl UpdaterPrefs {
    pub fn load() -> Self {
        let p = prefs_path();
        std::fs::read_to_string(&p)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        let p = prefs_path();
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(p, json);
        }
    }
}
