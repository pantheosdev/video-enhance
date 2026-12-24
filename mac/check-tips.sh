#!/bin/bash
# Ask for the hover tip at every point of each window, the same way macOS does. List rows (Queue) are not seen.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
sed '/^@main struct VideoEnhance/,$d' Studio.swift > "$tmp/main.swift"
cat >> "$tmp/main.swift" <<'SWIFT'
let app = NSApplication.shared; app.setActivationPolicy(.accessory)
func scan<V:View>(_ name:String,_ view:V,_ size:NSSize,_ setup:()->Void) -> Set<String> {
    let win = NSWindow(contentRect:NSRect(origin:.zero,size:size),styleMask:[.titled],backing:.buffered,defer:false)
    win.isReleasedWhenClosed = false
    let host = NSHostingView(rootView:view)
    win.contentView = host; win.orderBack(nil); setup()
    let end = Date().addingTimeInterval(1.5)
    while Date() < end { RunLoop.main.run(until:Date().addingTimeInterval(0.04)) }
    let manager = host.perform(Selector(("_dynamicToolTipManager")))!.takeUnretainedValue() as! NSObject
    let ask = Selector(("dynamicToolTipStringAtPoint:trackingRect:"))
    typealias Ask = @convention(c) (AnyObject,Selector,NSPoint,UnsafeMutablePointer<NSRect>) -> NSString?
    let call = unsafeBitCast(manager.method(for:ask),to:Ask.self)
    var tips = Set<String>(), rect = NSRect.zero
    for y in stride(from:4.0,to:size.height,by:8) { for x in stride(from:4.0,to:size.width,by:8) {
        if let t = call(manager,ask,NSPoint(x:x,y:y),&rect) { tips.insert(t as String) }
    } }
    print("\n"+name)
    for t in tips.sorted() { print("  -",t.replacingOccurrences(of:"\n",with:"  |  ")) }
    win.orderOut(nil)
    return tips
}
app.finishLaunching(); setvbuf(stdout,nil,_IONBF,0)
let s = Studio(), movie = URL(fileURLWithPath:CommandLine.arguments[1])
var all = scan("Main window",Workspace(studio:s),NSSize(width:1060,height:760)) { s.load(movie) }
all.formUnion(scan("With a result",Workspace(studio:s),NSSize(width:1060,height:760)) { s.result = movie; s.advanced.faster = true })
let r = Studio(); r.model = "rebuild"
all.formUnion(scan("Rebuild",Workspace(studio:r),NSSize(width:1060,height:760)) { r.load(movie) })
all.formUnion(scan("Advanced",AdvancedSettings(studio:s),NSSize(width:520,height:640)) {})
all.formUnion(scan("Empty window",Workspace(studio:Studio()),NSSize(width:1060,height:760)) {})
let q = Studio(historyURL:URL(fileURLWithPath:CommandLine.arguments[2]).appendingPathComponent("tips.json"))
all.formUnion(scan("Queue",QueueSheet(studio:q),NSSize(width:670,height:490)) { q.load(movie); q.enqueue(); q.exports.recent = [PendingExport(q)!] })
q.presetName = "Night"; q.savePreset()
all.formUnion(scan("Presets",PresetSheet(studio:q),NSSize(width:520,height:420)) { q.presetName = "Other" })
all.formUnion(scan("Compare",ComparisonSheet(request:ComparisonRequest(source:movie,result:movie,offset:0,playing:nil,time:0,length:1)),NSSize(width:980,height:700)) {})
var missing = false
for text in ["Full video can take hours","Where the preview begins","How long the preview","current player position",
             "Size of the finished","in-between frames","Slow motion. The sound","Best for Final Cut","evens out the volume","no AI, for footage","How a small video","Redraws small",
             "Cleans speckles","Brightens dark","detail in nearby frames","Sharpens blurry faces","Steadies shaky","half the time or less","Fine-tune",
             "Line up several","current export","time and space","Start the export","Clear the window","drag one into",
             "favourite settings","unused file name","folder and file name","original video","enhanced video","side by side",
             "AI detail","closer to the original","Makes edges crisper","light texture","original look","faces come out too orange","larger upscaler",
             "keeps more detail","progress is saved","original is never changed","queue is kept",
             "every waiting video","under this name","for the open video","Delete this preset","side by side, or stop",
             "Look closer","another moment","version before","newest version","without changing","for the next export"] {
    if !all.contains(where:{ $0.contains(text) }) { print("MISSING",text); missing = true }
}
precondition(!missing,"Some controls have no tip")
precondition(all.filter { !$0.hasPrefix("/") }.allSatisfy { $0.count <= 130 },"A tip is too long")
print("\nPassed",all.count,"hover tips")
SWIFT
swiftc -swift-version 5 "$tmp/main.swift" Comparison.swift Presets.swift -o "$tmp/checks" 2>&1 | grep "error:" || true
"$tmp/checks" "${1:-$HOME/video-enhance/previews/paris/720.mp4}" "$tmp"
