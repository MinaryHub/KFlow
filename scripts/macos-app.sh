#!/usr/bin/env bash
# Packages KFlow.app bundle on macOS (arm64 or x86_64).
set -euo pipefail

TARGET="${1:?usage: macos-app.sh <target-triple> <version>}"
VERSION="${2:?usage: macos-app.sh <target-triple> <version>}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/dist/KFlow.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$ROOT/target/$TARGET/release/kflow" "$APP/Contents/MacOS/kflow"
cp "$ROOT/target/$TARGET/release/kflow-mcp" "$APP/Contents/MacOS/kflow-mcp"
cp "$ROOT/target/$TARGET/release/kflowc" "$APP/Contents/MacOS/kflowc"
if [ -f "$ROOT/assets/icons/KFlow.icns" ]; then
  cp "$ROOT/assets/icons/KFlow.icns" "$APP/Contents/Resources/KFlow.icns"
fi

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>kflow</string>
  <key>CFBundleIdentifier</key><string>com.minaryhub.kflow</string>
  <key>CFBundleName</key><string>KFlow</string>
  <key>CFBundleDisplayName</key><string>KFlow</string>
  <key>CFBundleIconFile</key><string>KFlow</string>
  <key>CFBundleShortVersionString</key><string>${VERSION}</string>
  <key>CFBundleVersion</key><string>${VERSION}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF

codesign --force --deep --sign - "$APP" || true
echo "Packaged $APP"
