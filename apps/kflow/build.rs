use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../../assets/icons/kflow.ico");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let ico_path = manifest_dir.join("../../assets/icons/kflow.ico");
    let ico_abs = fs::canonicalize(&ico_path).unwrap_or(ico_path);
    if !ico_abs.exists() {
        println!("cargo:warning=KFlow Windows icon not found at {}", ico_abs.display());
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let rc_path = out_dir.join("kflow_icon.rc");
    // Strip Windows extended-length prefix (\\?\) if canonicalize added it, and use forward slashes for rc/windres
    let ico_str = ico_abs
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .replace('\\', "/");
    let rc_content = format!("1 ICON \"{}\"\n", ico_str);
    if fs::write(&rc_path, rc_content).is_err() {
        return;
    }

    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_env == "msvc" {
        let res_path = out_dir.join("kflow_icon.res");
        if let Some(rc_bin) = find_msvc_rc() {
            let status = Command::new(rc_bin)
                .arg("/nologo")
                .arg("/fo")
                .arg(&res_path)
                .arg(&rc_path)
                .status();
            if matches!(status, Ok(s) if s.success()) && res_path.exists() {
                println!("cargo:rustc-link-arg-bin=kflow={}", res_path.display());
            } else {
                println!("cargo:warning=rc.exe failed to compile kflow_icon.rc");
            }
        } else {
            println!("cargo:warning=Windows SDK rc.exe not found; skipping .exe icon resource");
        }
    } else {
        // MinGW / GNU cross-compile or native MSYS2
        let obj_path = out_dir.join("kflow_icon.o");
        let windres = find_windres();
        if let Some(wr) = windres {
            let status = Command::new(wr)
                .arg("-i")
                .arg(&rc_path)
                .arg("-o")
                .arg(&obj_path)
                .arg("-O")
                .arg("coff")
                .status();
            if matches!(status, Ok(s) if s.success()) && obj_path.exists() {
                println!("cargo:rustc-link-arg-bin=kflow={}", obj_path.display());
            } else {
                println!("cargo:warning=windres failed to compile kflow_icon.rc");
            }
        }
    }
}

fn find_windres() -> Option<String> {
    for cand in ["x86_64-w64-mingw32-windres", "windres"] {
        if Command::new(cand).arg("--version").output().is_ok() {
            return Some(cand.to_string());
        }
    }
    None
}

fn find_msvc_rc() -> Option<PathBuf> {
    for cand in ["rc.exe", "rc", "llvm-rc"] {
        if Command::new(cand).arg("/?").output().is_ok() {
            return Some(PathBuf::from(cand));
        }
    }
    // Search standard Windows 10/11 SDK locations on GitHub Actions & MSVC machines
    let kits_root = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = fs::read_dir(kits_root) {
        let mut versions: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        versions.sort();
        for dir in versions.into_iter().rev() {
            let rc = dir.join("x64").join("rc.exe");
            if rc.exists() {
                return Some(rc);
            }
        }
    }
    None
}
