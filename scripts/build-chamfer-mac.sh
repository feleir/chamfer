#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="$ROOT_DIR/apps/chamfer-mac"
BUNDLE_DIR="$APP_DIR/.build/ChamferAgent.app"
CONTENTS_DIR="$BUNDLE_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"

echo "[1/3] Building chamfer-agentd (release)..."
cargo build --release --manifest-path "$ROOT_DIR/Cargo.toml" --bin chamfer-agentd

echo "[2/3] Building ChamferAgentApp SwiftUI macOS binary (release)..."
swift build --package-path "$APP_DIR" -c release --product ChamferAgentApp

echo "[3/3] Packaging $BUNDLE_DIR..."
rm -rf "$BUNDLE_DIR"
mkdir -p "$MACOS_DIR"

cp "$APP_DIR/.build/release/ChamferAgentApp" "$MACOS_DIR/ChamferAgentApp"
cp "$ROOT_DIR/target/release/chamfer-agentd" "$MACOS_DIR/chamfer-agentd"
chmod +x "$MACOS_DIR/ChamferAgentApp" "$MACOS_DIR/chamfer-agentd"

cat > "$CONTENTS_DIR/Info.plist" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleExecutable</key>
  <string>ChamferAgentApp</string>
  <key>CFBundleIdentifier</key>
  <string>dev.chamfer.agent</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Chamfer Agent</string>
  <key>CFBundleDisplayName</key>
  <string>Chamfer Agent</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.7.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

echo "Built macOS bundle: $BUNDLE_DIR"
echo "Run daemon:  $MACOS_DIR/chamfer-agentd serve --demo"
echo "Launch app:  open $BUNDLE_DIR"
