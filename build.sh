#!/bin/bash
# Builds Lucent.app (release, Apple Silicon) next to this script.
set -euo pipefail
cd "$(dirname "$0")"
swift build -c release --arch arm64
APP=Lucent.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS"
cp .build/arm64-apple-macosx/release/Lucent "$APP/Contents/MacOS/Lucent"
cp Resources/Info.plist "$APP/Contents/Info.plist"
mkdir -p "$APP/Contents/Resources"
for m in Resources/*.mlmodelc; do cp -R "$m" "$APP/Contents/Resources/"; done   # AI frame generation (RIFE 4.25 lite, MIT)
codesign --force --sign - "$APP"
echo "Built $(pwd)/$APP"
