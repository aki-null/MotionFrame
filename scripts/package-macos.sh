#!/usr/bin/env bash
# Build a universal (arm64 + x86_64) macOS .app bundle and wrap it in a .dmg.
#
# The release workflow sets SIGN_IDENTITY to sign the app and the dmg with a
# Developer ID, then notarize and staple both. That also needs an App Store
# Connect API key: NOTARY_KEY (path to the .p8), NOTARY_KEY_ID, and
# NOTARY_ISSUER_ID. Without SIGN_IDENTITY the bundle is unsigned, for local use.
#
# Usage:
#   scripts/package-macos.sh            # build both targets, bundle, dmg
#   SKIP_BUILD=1 scripts/package-macos.sh   # reuse existing target/ binaries
#
# Outputs (in repo root): MotionFrame.app/ and motionframe-macos-universal.dmg
set -euo pipefail

APP_NAME="MotionFrame"
BIN_NAME="motionframe"
IDENTIFIER="net.aki-null.motionframe"
CRATE_MANIFEST="crates/motionframe-desktop/Cargo.toml"
DMG_NAME="motionframe-macos-universal.dmg"
MIN_MACOS="11.0"
DOCS=(README.md LICENSE THIRD-PARTY-LICENSES.md)

SIGN_IDENTITY="${SIGN_IDENTITY:-}"
if [[ -n "$SIGN_IDENTITY" ]]; then
  : "${NOTARY_KEY:?}" "${NOTARY_KEY_ID:?}" "${NOTARY_ISSUER_ID:?}"
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Version from the desktop crate's [package] section (first `version = "..."`).
VERSION="$(grep -m1 '^version' "$CRATE_MANIFEST" | sed -E 's/.*"([^"]+)".*/\1/')"
: "${VERSION:?could not parse version from $CRATE_MANIFEST}"

ARM_BIN="target/aarch64-apple-darwin/release/$BIN_NAME"
X86_BIN="target/x86_64-apple-darwin/release/$BIN_NAME"

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  echo ">> building aarch64-apple-darwin"
  cargo build -p motionframe-desktop --release --target aarch64-apple-darwin
  echo ">> building x86_64-apple-darwin"
  cargo build -p motionframe-desktop --release --target x86_64-apple-darwin
fi

for b in "$ARM_BIN" "$X86_BIN"; do
  [[ -f "$b" ]] || { echo "missing binary: $b" >&2; exit 1; }
done

# --- universal binary ---------------------------------------------------------
APP_DIR="$APP_NAME.app"
MACOS_DIR="$APP_DIR/Contents/MacOS"
RES_DIR="$APP_DIR/Contents/Resources"
rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RES_DIR"

echo ">> lipo -> universal binary"
lipo -create -output "$MACOS_DIR/$BIN_NAME" "$ARM_BIN" "$X86_BIN"
chmod +x "$MACOS_DIR/$BIN_NAME"
lipo -info "$MACOS_DIR/$BIN_NAME"

# --- Info.plist (no CFBundleIconFile: no icon asset yet) ----------------------
cat > "$APP_DIR/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleName</key>
	<string>$APP_NAME</string>
	<key>CFBundleDisplayName</key>
	<string>$APP_NAME</string>
	<key>CFBundleExecutable</key>
	<string>$BIN_NAME</string>
	<key>CFBundleIdentifier</key>
	<string>$IDENTIFIER</string>
	<key>CFBundleVersion</key>
	<string>$VERSION</string>
	<key>CFBundleShortVersionString</key>
	<string>$VERSION</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>LSMinimumSystemVersion</key>
	<string>$MIN_MACOS</string>
	<key>LSApplicationCategoryType</key>
	<string>public.app-category.graphics-design</string>
	<key>NSHighResolutionCapable</key>
	<true/>
</dict>
</plist>
PLIST

echo "APPL????" > "$APP_DIR/Contents/PkgInfo"

STAGING="$(mktemp -d)"
NOTARY_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGING" "$NOTARY_DIR"' EXIT

# Submit $1, then staple the ticket to $2. `notarytool submit --wait` can exit 0
# for a rejected submission, but then there is no ticket and stapling fails.
notarize() {
  xcrun notarytool submit "$1" --key "$NOTARY_KEY" --key-id "$NOTARY_KEY_ID" \
    --issuer "$NOTARY_ISSUER_ID" --wait
  xcrun stapler staple "$2"
}

# --- sign and notarize the app ------------------------------------------------
if [[ -n "$SIGN_IDENTITY" ]]; then
  echo ">> signing $APP_DIR"
  codesign --force --options runtime --timestamp --sign "$SIGN_IDENTITY" "$APP_DIR"
  codesign --verify --strict --verbose=2 "$APP_DIR"

  # The app gets its own ticket, so that it opens offline once copied out of the
  # dmg.
  echo ">> notarizing $APP_DIR"
  ditto -c -k --keepParent "$APP_DIR" "$NOTARY_DIR/$APP_NAME.zip"
  notarize "$NOTARY_DIR/$APP_NAME.zip" "$APP_DIR"
fi

# --- dmg ----------------------------------------------------------------------
echo ">> staging dmg"
cp -R "$APP_DIR" "$STAGING/"
ln -s /Applications "$STAGING/Applications"
for d in "${DOCS[@]}"; do
  [[ -f "$d" ]] && cp "$d" "$STAGING/"
done

echo ">> hdiutil create $DMG_NAME"
rm -f "$DMG_NAME"
hdiutil create -volname "$APP_NAME" -srcfolder "$STAGING" -ov -format UDZO "$DMG_NAME" >/dev/null

if [[ -n "$SIGN_IDENTITY" ]]; then
  echo ">> signing $DMG_NAME"
  codesign --force --timestamp --sign "$SIGN_IDENTITY" "$DMG_NAME"
  echo ">> notarizing $DMG_NAME"
  notarize "$DMG_NAME" "$DMG_NAME"
fi

echo ">> done: $APP_DIR and $DMG_NAME (version $VERSION, signed: ${SIGN_IDENTITY:-no})"
