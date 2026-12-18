#!/bin/bash
# AppKit test on a private window and pasteboard, no desktop automation.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/main.swift" "$tmp/checks"; rmdir "$tmp"' EXIT
sed '/^@main struct VideoEnhance/,$d' Studio.swift > "$tmp/main.swift"
cat PlayerChecks.swift >> "$tmp/main.swift"
swiftc -swift-version 5 "$tmp/main.swift" Comparison.swift Presets.swift -o "$tmp/checks"
"$tmp/checks" "${1:-$HOME/video-enhance/previews/paris/720.mp4}" "${2:-$HOME/video-enhance/previews/paris/1080.mp4}"
