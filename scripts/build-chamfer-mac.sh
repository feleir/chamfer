#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="$ROOT_DIR/apps/chamfer-mac"
BUNDLE_DIR="$APP_DIR/.build/ChamferAgent.app"
CONTENTS_DIR="$BUNDLE_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"

echo "[1/3] Building embedded Rust static library libchamfer_agentd.a (release)..."
MACOSX_DEPLOYMENT_TARGET=14.0 cargo build --release --manifest-path "$ROOT_DIR/Cargo.toml" --package chamfer-agentd --lib --bin chamfer-agentd

echo "[2/3] Linking single-executable ChamferAgentApp (SwiftUI + embedded Rust daemon)..."
swift build --package-path "$APP_DIR" -c release --product ChamferAgentApp

echo "[3/3] Packaging single-executable macOS bundle $BUNDLE_DIR..."
rm -rf "$BUNDLE_DIR"
mkdir -p "$MACOS_DIR"

# Only ONE self-contained Mach-O executable lives inside Contents/MacOS/
cp "$APP_DIR/.build/release/ChamferAgentApp" "$MACOS_DIR/ChamferAgentApp"
chmod +x "$MACOS_DIR/ChamferAgentApp"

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

echo "Built single-executable macOS app: $BUNDLE_DIR"
ls -lh "$MACOS_DIR"
echo "Just double-click or run: open $BUNDLE_DIR"
