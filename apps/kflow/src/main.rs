//! `kflow`: Native 3D Fluid Dynamics & Conjugate Heat Transfer Simulator for
//! Windows, macOS, Linux, and Android.

#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

use std::path::PathBuf;

use winit::event_loop::EventLoop;

fn main() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .try_init();

    let mut initial_file: Option<PathBuf> = None;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--version" | "-V" => {
                println!("kflow {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--help" | "-h" => {
                println!(
                    "KFlow {} — 3D Fluid Dynamics & Conjugate Heat Transfer Simulator\n\
                     Usage: kflow [project.kflow | scene.kreate | model.step|stl|obj|glb]",
                    env!("CARGO_PKG_VERSION")
                );
                return;
            }
            other => {
                initial_file = Some(PathBuf::from(other));
            }
        }
    }

    let event_loop = EventLoop::<kflow::UserWake>::with_user_event()
        .build()
        .expect("create winit event loop");
    kflow::run_event_loop(event_loop, initial_file);
}
