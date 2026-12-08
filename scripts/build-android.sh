#!/usr/bin/env bash
# Builds KFlow for Android (arm64-v8a Vulkan NativeActivity APK) on Linux/macOS.
# Uses a persistent signing keystore (CI secrets or cached local keystore) and
# monotonic versionCode derived from Cargo.toml SemVer so installed APKs upgrade in-place.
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

VER="$(awk '/^\[workspace.package\]/{p=1; next} /^\[/{p=0} p && /^version *=/{gsub(/[" ]/, "", $3); print $3; exit}' "$ROOT/Cargo.toml")"
VER_CORE="${VER%%-*}"
IFS='.' read -r VER_MAJOR VER_MINOR VER_PATCH <<< "$VER_CORE"
VER_MAJOR="${VER_MAJOR:-0}"
VER_MINOR="${VER_MINOR:-0}"
VER_PATCH="${VER_PATCH:-0}"
# Monotonic versionCode: major*10000 + minor*100 + patch (e.g. 0.7.0 -> 700, 0.8.0 -> 800 > legacy 7)
AUTO_VERSION_CODE=$(( 10#${VER_MAJOR} * 10000 + 10#${VER_MINOR} * 100 + 10#${VER_PATCH} ))
VERSION_CODE="${KFLOW_VERSION_CODE:-$AUTO_VERSION_CODE}"

export KFLOW_VERSION_NAME="$VER"
export KFLOW_VERSION_CODE="$VERSION_CODE"

echo "==> Building libkflow_android.so (aarch64-linux-android, API 26+, v${VER} / versionCode=${VERSION_CODE})..."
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

mkdir -p "$ROOT/dist"
OUT_APK="$ROOT/dist/kflow-${VER}-android-arm64.apk"

# Resolve persistent signing keystore (required so Android upgrades existing installs without uninstalling)
TEMP_KS=""
cleanup_keystore() {
  if [ -n "$TEMP_KS" ] && [ -f "$TEMP_KS" ]; then
    rm -f "$TEMP_KS"
  fi
}
trap cleanup_keystore EXIT

if [ -n "${ANDROID_KEYSTORE_B64:-}" ]; then
  TEMP_KS="$(mktemp /tmp/kflow-release-ks-XXXXXX.p12)"
  printf '%s' "$ANDROID_KEYSTORE_B64" | base64 -d > "$TEMP_KS"
  KS="$TEMP_KS"
  KS_PASS="${ANDROID_KEYSTORE_PASSWORD:?ANDROID_KEYSTORE_PASSWORD must be set with ANDROID_KEYSTORE_B64}"
  KEY_ALIAS="${ANDROID_KEY_ALIAS:-kflow-release}"
  KEY_PASS="${ANDROID_KEY_PASSWORD:-$KS_PASS}"
  echo "==> Signing Android APK with persistent CI release keystore (alias=${KEY_ALIAS})..."
elif [ -n "${KFLOW_ANDROID_KEYSTORE:-}" ] && [ -f "${KFLOW_ANDROID_KEYSTORE}" ]; then
  KS="$KFLOW_ANDROID_KEYSTORE"
  KS_PASS="${ANDROID_KEYSTORE_PASSWORD:-android}"
  KEY_ALIAS="${ANDROID_KEY_ALIAS:-kflow-release}"
  KEY_PASS="${ANDROID_KEY_PASSWORD:-$KS_PASS}"
  echo "==> Signing Android APK with configured keystore: $KS (alias=${KEY_ALIAS})..."
else
  if [ "${GITHUB_ACTIONS:-false}" = "true" ] && [[ "${GITHUB_REF:-}" == refs/tags/v* ]]; then
    echo "ERROR: ANDROID_KEYSTORE_B64 secret is required for tagged Android releases so APKs can upgrade in-place." >&2
    exit 1
  fi
  mkdir -p "${HOME}/.kflow"
  KS="${HOME}/.kflow/android-dev.keystore"
  KS_PASS="android"
  KEY_ALIAS="kflow"
  KEY_PASS="android"
  if [ ! -f "$KS" ]; then
    echo "==> Generating persistent local developer keystore at $KS (reused across rebuilds)..."
    keytool -genkeypair -noprompt -storetype PKCS12 \
      -keystore "$KS" -storepass "$KS_PASS" -keypass "$KEY_PASS" \
      -alias "$KEY_ALIAS" -keyalg RSA -keysize 2048 -validity 10000 \
      -dname "CN=KFlow Local Dev, OU=MinaryHub, O=KFlow, L=Seoul, C=KR" >/dev/null 2>&1
  else
    echo "==> Reusing persistent local developer keystore: $KS"
  fi
fi

export ANDROID_KEYSTORE_PATH="$KS"
export ANDROID_KEYSTORE_PASSWORD="$KS_PASS"
export ANDROID_KEY_ALIAS="$KEY_ALIAS"
export ANDROID_KEY_PASSWORD="$KEY_PASS"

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

  APP_MAIN="$ROOT/apps/kflow-android/gradle/app/src/main"

  # 1. Inject package="com.minaryhub.kflow" into staging manifest for aapt2
  sed 's|<manifest xmlns:android="http://schemas.android.com/apk/res/android">|<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="com.minaryhub.kflow">|' \
    "$APP_MAIN/AndroidManifest.xml" > "$STAGE/AndroidManifest.xml"

  # 2. Compile Android resources (adaptive + legacy launcher icons, values)
  RES_ARGS=()
  if [ -d "$APP_MAIN/res" ]; then
    "$BT/aapt2" compile --dir "$APP_MAIN/res" -o "$STAGE/res.zip"
    RES_ARGS+=(--auto-add-overlay "$STAGE/res.zip")
  fi

  # 3. Compile all Java sources (KFlowActivity + KFlowApkProvider + inner classes) -> classes.dex
  JAVA_SRCS=()
  while IFS= read -r jf; do
    JAVA_SRCS+=("$jf")
  done < <(find "$APP_MAIN/java" -name '*.java' | sort)
  javac --release 17 -cp "$PLAT/android.jar" -d "$STAGE/classes" "${JAVA_SRCS[@]}"

  CLASS_FILES=()
  while IFS= read -r cf; do
    CLASS_FILES+=("$cf")
  done < <(find "$STAGE/classes" -name '*.class' | sort)
  "$BT/d8" --min-api 26 --lib "$PLAT/android.jar" --output "$STAGE/dex" "${CLASS_FILES[@]}"

  # 4. Link manifest & resources into base APK via aapt2
  "$BT/aapt2" link \
    --manifest "$STAGE/AndroidManifest.xml" \
    -I "$PLAT/android.jar" \
    --min-sdk-version 26 \
    --target-sdk-version 34 \
    --version-code "${VERSION_CODE}" \
    --version-name "${VER}" \
    -o "$STAGE/unaligned.apk" \
    "${RES_ARGS[@]}"

  # 5. Pack classes.dex (deflated) + native arm64-v8a .so libs (STORED uncompressed for extractNativeLibs=false)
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

  # 6. Page-align (4 KB / 16 KB compatible) and sign APK (v1 + v2 + v3) with persistent key
  "$BT/zipalign" -f -p 4 "$STAGE/unaligned.apk" "$STAGE/aligned.apk"
  "$BT/apksigner" sign \
    --ks "$KS" \
    --ks-pass "pass:${KS_PASS}" \
    --key-pass "pass:${KEY_PASS}" \
    --ks-key-alias "$KEY_ALIAS" \
    --out "$OUT_APK" \
    "$STAGE/aligned.apk"
  "$BT/apksigner" verify --verbose --print-certs "$OUT_APK"
fi

ls -lh "$OUT_APK"
