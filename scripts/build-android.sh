#!/usr/bin/env bash
# Builds KFlow for Android (arm64-v8a Vulkan NativeActivity APK) on Linux/macOS.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SDK="${ANDROID_HOME:-/opt/android-sdk}"
NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-$(ls -d "$SDK"/ndk/* 2>/dev/null | sort -V | tail -1)}}"
if [ ! -d "$NDK" ]; then
  echo "Android NDK not found under $SDK/ndk. Install with: sdkmanager 'ndk;28.2.13676358'" >&2
  exit 1
fi

HOST_TAG="$(ls "$NDK/toolchains/llvm/prebuilt" | head -1)"
BIN="$NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin"

export ANDROID_HOME="$SDK"
export ANDROID_NDK_HOME="$NDK"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$BIN/aarch64-linux-android26-clang"
export CC_aarch64_linux_android="$BIN/aarch64-linux-android26-clang"
export CXX_aarch64_linux_android="$BIN/aarch64-linux-android26-clang++"
export AR_aarch64_linux_android="$BIN/llvm-ar"

echo "==> Building libkflow_android.so (aarch64-linux-android, API 26+)..."
cargo build --release -p kflow-android --target aarch64-linux-android

JNI_DIR="$ROOT/apps/kflow-android/gradle/app/src/main/jniLibs/arm64-v8a"
mkdir -p "$JNI_DIR"
cp "$ROOT/target/aarch64-linux-android/release/libkflow_android.so" "$JNI_DIR/libkflow_android.so"

# Copy libc++_shared.so if needed by any native dependency
LIBCXX="$NDK/toolchains/llvm/prebuilt/$HOST_TAG/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"
if [ -f "$LIBCXX" ]; then
  cp "$LIBCXX" "$JNI_DIR/"
fi

if [ -x "$BIN/llvm-strip" ]; then
  "$BIN/llvm-strip" --strip-unneeded "$JNI_DIR/libkflow_android.so" || true
fi

echo "==> Packaging APK via Gradle..."
cd "$ROOT/apps/kflow-android/gradle"
gradle --no-daemon assembleRelease

mkdir -p "$ROOT/dist"
VER="$(awk '/^\[workspace.package\]/{p=1; next} /^\[/{p=0} p && /^version *=/{gsub(/[" ]/, "", $3); print $3; exit}' "$ROOT/Cargo.toml")"
OUT_APK="$ROOT/dist/kflow-${VER}-android-arm64.apk"
cp app/build/outputs/apk/release/app-release.apk "$OUT_APK"
ls -lh "$OUT_APK"
