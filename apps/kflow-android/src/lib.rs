//! KFlow on Android: runs the full native Rust wgpu + egui 3D CFD & CHT simulator
//! directly on Vulkan inside an Android NativeActivity (`libkflow_android.so`).

#![cfg(target_os = "android")]

use winit::event_loop::EventLoop;
use winit::platform::android::activity::AndroidApp;
use winit::platform::android::EventLoopBuilderExtAndroid;

#[no_mangle]
fn android_main(android: AndroidApp) {
    let internal = android.internal_data_path();
    let external = android.external_data_path();
    if let Some(home) = external.clone().or_else(|| internal.clone()) {
        std::env::set_var("HOME", &home);
        let _ = std::fs::create_dir_all(home.join("Documents"));
    }
    if let Some(dir) = internal.or(external) {
        std::env::set_var("XDG_CONFIG_HOME", dir.join("config"));
        std::env::set_var("XDG_CACHE_HOME", dir.join("cache"));
    }

    let event_loop = EventLoop::<kflow::UserWake>::with_user_event()
        .with_android_app(android)
        .build()
        .expect("create android event loop");
    kflow::run_event_loop(event_loop, None);
}
