#!/usr/bin/env bash
# Builds and packages KFlow release artifacts for Linux x86_64, Windows x86_64, and Android arm64-v8a,
# then generates dist/SHA256SUMS.txt.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

VER="$(awk '/^\[workspace.package\]/{p=1; next} /^\[/{p=0} p && /^version *=/{gsub(/[" ]/, "", $3); print $3; exit}' Cargo.toml)"
mkdir -p dist

echo "==> [1/3] Linux x86_64 release"
cargo build --release -p kflow -p kflow-mcp -p kflowc
mkdir -p dist/linux-x86_64
cp target/release/kflow target/release/kflow-mcp target/release/kflowc README.md dist/linux-x86_64/
cp assets/icons/kflow-icon-256.png dist/linux-x86_64/kflow.png
cp assets/icons/kflow.desktop dist/linux-x86_64/kflow.desktop
tar -czf "dist/kflow-${VER}-linux-x86_64.tar.gz" -C dist/linux-x86_64 .

echo "==> [2/3] Windows x86_64 release (mingw-w64)"
cargo build --release --target x86_64-pc-windows-gnu -p kflowc
cargo build --release --target x86_64-pc-windows-gnu -p kflow-mcp
cargo build --release --target x86_64-pc-windows-gnu -p kflow
mkdir -p dist/windows-x86_64
cp target/x86_64-pc-windows-gnu/release/kflow.exe \
   target/x86_64-pc-windows-gnu/release/kflow-mcp.exe \
   target/x86_64-pc-windows-gnu/release/kflowc.exe \
   assets/icons/kflow.ico \
   README.md dist/windows-x86_64/
python3 - "$VER" <<'PY'
import sys, zipfile, pathlib
ver = sys.argv[1]
root = pathlib.Path("dist/windows-x86_64")
with zipfile.ZipFile(f"dist/kflow-{ver}-windows-x86_64.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(root.iterdir()):
        zf.write(p, p.name)
PY

echo "==> [3/3] Android arm64-v8a APK release"
bash scripts/build-android.sh

cd dist
sha256sum \
  "kflow-${VER}-linux-x86_64.tar.gz" \
  "kflow-${VER}-windows-x86_64.zip" \
  "kflow-${VER}-android-arm64.apk" > SHA256SUMS.txt
ls -lh "kflow-${VER}-"* SHA256SUMS.txt
