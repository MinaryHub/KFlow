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

VER="$(awk '/^\[workspace.package\]/{p=1; next} /^\[/{p=0} p && /^version *=/{gsub(/[" ]/, "", $3); print $3; exit}' "$ROOT/Cargo.toml")"
mkdir -p "$ROOT/dist"
OUT_APK="$ROOT/dist/kflow-${VER}-android-arm64.apk"

if [ "${KFLOW_USE_GRADLE:-0}" = "1" ]; then
  echo "==> Packaging APK via Gradle..."
  cd "$ROOT/apps/kflow-android/gradle"
  gradle --no-daemon assembleRelease
  cp app/build/outputs/apk/release/app-release.apk "$OUT_APK"
else
  echo "==> Packaging & signing APK via official Android SDK tools (aapt2 + d8 + zipalign + apksigner)..."
  BT="$(ls -d "$SDK"/build-tools/34.* "$SDK"/build-tools/35.* "$SDK"/build-tools/36.* 2>/dev/null | sort -V | tail -1)"
  PLAT="$(ls -d "$SDK"/platforms/android-34 "$SDK"/platforms/android-35 "$SDK"/platforms/android-36 2>/dev/null | sort -V | tail -1)"
  if [ ! -d "$BT" ] || [ ! -f "$PLAT/android.jar" ]; then
    echo "Android SDK build-tools or platform jar missing under $SDK" >&2
    exit 1
  fi

  STAGE="$ROOT/target/android-apk-stage"
  rm -rf "$STAGE"
  mkdir -p "$STAGE/classes" "$STAGE/dex" "$STAGE/lib/arm64-v8a"

  # 1. Inject package="com.minaryhub.kflow" into staging manifest for aapt2
  sed 's|<manifest xmlns:android="http://schemas.android.com/apk/res/android">|<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="com.minaryhub.kflow">|' \
    "$ROOT/apps/kflow-android/gradle/app/src/main/AndroidManifest.xml" > "$STAGE/AndroidManifest.xml"

  # 2. Compile KFlowActivity.java -> .class -> classes.dex
  javac --release 17 -cp "$PLAT/android.jar" -d "$STAGE/classes" \
    "$ROOT/apps/kflow-android/gradle/app/src/main/java/com/minaryhub/kflow/KFlowActivity.java"
  "$BT/d8" --min-api 26 --lib "$PLAT/android.jar" --output "$STAGE/dex" \
    "$STAGE/classes/com/minaryhub/kflow/KFlowActivity.class"

  # 3. Link manifest & base APK via aapt2
  "$BT/aapt2" link \
    --manifest "$STAGE/AndroidManifest.xml" \
    -I "$PLAT/android.jar" \
    --min-sdk-version 26 \
    --target-sdk-version 34 \
    --version-code "${KFLOW_VERSION_CODE:-1}" \
    --version-name "${VER}" \
    -o "$STAGE/unaligned.apk"

  # 4. Pack classes.dex (deflated) + native arm64-v8a .so libs (STORED uncompressed for extractNativeLibs=false)
  cp "$JNI_DIR/libkflow_android.so" "$STAGE/lib/arm64-v8a/"
  if [ -f "$JNI_DIR/libc++_shared.so" ]; then
    cp "$JNI_DIR/libc++_shared.so" "$STAGE/lib/arm64-v8a/"
  fi
  python3 - "$STAGE" <<'PY'
import sys, zipfile, pathlib
stage = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(stage / "unaligned.apk", "a") as zf:
    zf.write(stage / "dex/classes.dex", "classes.dex", compress_type=zipfile.ZIP_DEFLATED)
    for so in sorted((stage / "lib/arm64-v8a").glob("*.so")):
        zf.write(so, f"lib/arm64-v8a/{so.name}", compress_type=zipfile.ZIP_STORED)
PY

  # 5. Page-align (4 KB / 16 KB compatible) and sign APK (v1 + v2 + v3)
  "$BT/zipalign" -f -p 4 "$STAGE/unaligned.apk" "$STAGE/aligned.apk"
  KS="$STAGE/kflow-debug.keystore"
  keytool -genkeypair -noprompt -v \
    -keystore "$KS" -storepass android -keypass android \
    -alias kflow -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=KFlow, OU=MinaryHub, O=KFlow, L=Seoul, C=KR" >/dev/null 2>&1
  "$BT/apksigner" sign \
    --ks "$KS" --ks-pass pass:android --key-pass pass:android --ks-key-alias kflow \
    --out "$OUT_APK" "$STAGE/aligned.apk"
  "$BT/apksigner" verify --verbose "$OUT_APK"
fi

ls -lh "$OUT_APK"
