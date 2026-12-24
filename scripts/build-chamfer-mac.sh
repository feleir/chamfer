#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="$ROOT_DIR/apps/chamfer-mac"
BUNDLE_DIR="$APP_DIR/.build/Chamfer.app"
CONTENTS_DIR="$BUNDLE_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"
ICON_SRC="$APP_DIR/Resources/AppIcon.icns"

INSTALL_TO_APPS=false
for arg in "$@"; do
  if [ "$arg" = "--install" ]; then
    INSTALL_TO_APPS=true
  fi
done

echo "[1/4] Building embedded Rust static library libchamfer_agentd.a (Assistant + Coder engines, release)..."
MACOSX_DEPLOYMENT_TARGET=14.0 cargo build --release --manifest-path "$ROOT_DIR/Cargo.toml" --package chamfer-agentd --lib --bin chamfer-agentd

echo "[2/4] Linking unified single-executable Chamfer (SwiftUI + embedded Rust Assistant & Coder)..."
swift build --package-path "$APP_DIR" -c release --product ChamferAgentApp

echo "[3/4] Packaging & ad-hoc signing unified macOS bundle $BUNDLE_DIR..."
rm -rf "$BUNDLE_DIR"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

# Only ONE self-contained Mach-O executable lives inside Contents/MacOS/
cp "$APP_DIR/.build/release/ChamferAgentApp" "$MACOS_DIR/Chamfer"
chmod +x "$MACOS_DIR/Chamfer"

if [ -f "$ICON_SRC" ]; then
  cp "$ICON_SRC" "$RESOURCES_DIR/AppIcon.icns"
fi

cat > "$CONTENTS_DIR/Info.plist" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleExecutable</key>
  <string>Chamfer</string>
  <key>CFBundleIdentifier</key>
  <string>dev.chamfer.app</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Chamfer</string>
  <key>CFBundleDisplayName</key>
  <string>Chamfer</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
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

codesign --force --deep --sign - "$BUNDLE_DIR"

if [ "$INSTALL_TO_APPS" = true ]; then
  echo "[4/4] Installing to /Applications/Chamfer.app..."
  rm -rf /Applications/Chamfer.app
  cp -R "$BUNDLE_DIR" /Applications/Chamfer.app
  codesign --force --deep --sign - /Applications/Chamfer.app
  touch /Applications/Chamfer.app
  echo "Installed: /Applications/Chamfer.app"
else
  echo "[4/4] Built unified single-executable macOS app: $BUNDLE_DIR"
  echo "To install into /Applications, run: ./scripts/build-chamfer-mac.sh --install"
fi

ls -lh "$MACOS_DIR"
echo "Launch via Spotlight ('Chamfer'), Finder, or terminal: chamfer app ."
