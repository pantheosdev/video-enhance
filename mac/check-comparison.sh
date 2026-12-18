#!/bin/bash
# Supply a source and a result starting on frame boundaries and at least 0.5 seconds.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/checks"; rmdir "$tmp"' EXIT
swiftc -swift-version 5 Comparison.swift CompareChecks.swift -o "$tmp/checks"
"$tmp/checks" "${1:-$HOME/video-enhance/previews/paris/720.mp4}" "${2:-$HOME/video-enhance/previews/paris/1080.mp4}" "${3:-0}" "${@:4}"
