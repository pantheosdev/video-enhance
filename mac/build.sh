#!/bin/bash
set -eu
cd "$(dirname "$0")"
app="Video Enhance.app/Contents"
mkdir -p "$app/MacOS"
swiftc -swift-version 5 -parse-as-library Studio.swift Comparison.swift Presets.swift -o "$app/MacOS/VideoEnhance"
cat > "$app/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>VideoEnhance</string>
<key>CFBundleIdentifier</key><string>local.videoenhance.studio</string>
<key>CFBundleName</key><string>Video Enhance</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.17.0</string>
<key>CFBundleVersion</key><string>32</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
codesign --force --sign - "Video Enhance.app"
