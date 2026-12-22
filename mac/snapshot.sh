#!/bin/bash
# snapshot.sh OUT_FOLDER [MOVIE RESULT]. Draw the main window in several states, without
# opening the installed app, reading its history or controlling the desktop.
set -eu
out=$(cd "$1" && pwd)
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/main.swift" "$tmp/shots"; rmdir "$tmp"' EXIT
sed '/^@main struct VideoEnhance/,$d' "${STUDIO:-Studio.swift}" > "$tmp/main.swift"
cat >> "$tmp/main.swift" <<'SWIFT'
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let args = CommandLine.arguments
let s = Studio()
let win = NSWindow(contentRect:NSMakeRect(0,0,1060,770),styleMask:[.titled],backing:.buffered,defer:false)
let host = MovieHost(rootView:Workspace(studio:s))
win.contentView = host
win.setContentSize(NSSize(width:1060,height:770))
app.finishLaunching()
win.orderBack(nil)
func shot(_ name:String, dark:Bool = true) {
    win.appearance = NSAppearance(named:dark ? .darkAqua : .aqua)
    let end = Date().addingTimeInterval(1.5)
    while Date() < end { RunLoop.main.run(until:Date().addingTimeInterval(0.04)) }
    let rep = host.bitmapImageRepForCachingDisplay(in:host.bounds)!
    host.cacheDisplay(in:host.bounds,to:rep)
    try! rep.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:args[1]+"/"+name+".png"))
}
shot("empty")
let movie = URL(fileURLWithPath:args[2]), result = URL(fileURLWithPath:args[3])
s.load(movie); s.faces = true; s.stabilize = true
shot("loaded")
s.advanced.slow = 2; s.advanced.prores = true
shot("slow-prores")
s.advanced.slow = nil; s.advanced.prores = nil
s.start = "1234.567"; s.result = result; s.show(result)
shot("result", dark:false)
s.preview = false; s.evidence = true
shot("evidence")
win.setContentSize(NSSize(width:940,height:730)); s.preview = true; s.evidence = false
shot("small")
SWIFT
swiftc -swift-version 5 "$tmp/main.swift" Comparison.swift Presets.swift -o "$tmp/shots"
"$tmp/shots" "$out" "${2:-$HOME/video-enhance/previews/paris/720.mp4}" "${3:-$HOME/video-enhance/previews/paris/1080.mp4}"
