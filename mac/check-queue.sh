#!/bin/bash
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sed '/^@main struct VideoEnhance/,$d' Studio.swift > "$tmp/main.swift"
cat >> "$tmp/main.swift" <<'SWIFT'
let application = NSApplication.shared
application.setActivationPolicy(.accessory)
application.finishLaunching()
if let path = ProcessInfo.processInfo.environment["ENHANCE_ENGINE"] { Studio.engine = URL(fileURLWithPath:path) }
let folder = URL(fileURLWithPath:CommandLine.arguments[1])
let history = folder.appendingPathComponent("jobs.json")
let source = folder.appendingPathComponent("source.mp4")
let first = Studio(historyURL:history)
first.source = source
first.evidence = true
first.size = "720"
first.start = "0.25"
first.duration = "0.5"
first.enqueue()
first.enqueue()
precondition(first.exports.waiting.count == 1)
first.chooseNextName()
first.preview = false
first.advanced.hevc10 = true
first.enqueue()
precondition(first.exports.waiting.count == 2)
let jobs = first.exports.waiting
// Several files at once, also while an export runs: each gets its own free name and the settings shown
let several = Studio(historyURL:folder.appendingPathComponent("several.json"))
several.source = source; several.preview = false; several.model = "rebuild"; several.faces = true
let extra = ["one.mp4","two.mp4"].map { folder.appendingPathComponent($0) }
for url in extra { try FileManager.default.copyItem(at:source,to:url) }
try Data().write(to:folder.appendingPathComponent("two_enhanced.mp4"))
let board = NSPasteboard(name:NSPasteboard.Name("video-enhance-check")); board.clearContents(); board.writeObjects(extra.map { $0 as NSURL })
precondition(several.acceptDrop(board) && several.source == source)
several.running = true
board.clearContents(); board.writeObjects([extra[0] as NSURL]); precondition(several.acceptDrop(board) && several.source == source)
several.running = false
let names = several.exports.waiting.map { $0.job.label }
precondition(names == ["one_enhanced.mp4","two_enhanced_2.mp4","one_enhanced_2.mp4"],"\(names)")
let sent = several.exports.waiting[0].job.command
precondition(sent.contains("rebuild") && sent.contains("--faces") && sent.last == extra[0].path)
board.clearContents(); board.writeObjects([extra[1] as NSURL]); precondition(several.acceptDrop(board) && several.source?.lastPathComponent == "two.mp4")
print("PASS Several videos join the queue, also during an export")
precondition(jobs[0].job.advanced?.hevc10 == nil && jobs[1].job.advanced?.hevc10 == true)
let reopened = Studio(historyURL:history)
precondition(!reopened.running && reopened.exports.waiting.count == 2)
let missing = folder.appendingPathComponent("missing.mp4")
try FileManager.default.moveItem(at:source,to:missing)
reopened.startQueue()
precondition(!reopened.running && reopened.exports.waiting.count == 2)
try FileManager.default.moveItem(at:missing,to:source)
print("PASS Paused recovery and missing input")
let sentinel = Data("existing".utf8)
let output = URL(fileURLWithPath:jobs[0].id)
try sentinel.write(to:output)
reopened.startQueue()
let check = try Data(contentsOf:output)
precondition(!reopened.running && check == sentinel && reopened.exports.waiting.count == 2)
try FileManager.default.removeItem(at:output)
reopened.startQueue()
precondition(reopened.running)
reopened.removeQueued(jobs[1])
precondition(reopened.exports.waiting.count == 2)
RunLoop.current.run(until:Date().addingTimeInterval(0.25))
reopened.stop()
let interrupted = Date().addingTimeInterval(15)
while reopened.running && Date() < interrupted {
    RunLoop.current.run(until:Date().addingTimeInterval(0.1))
}
precondition(!reopened.running && reopened.stopped && reopened.exports.waiting.count == 2)
let retry = Studio(historyURL:history)
precondition(retry.unfinished.count == 1 && retry.exports.waiting.count == 2)
print("PASS Stop retains both entries for restart")
retry.startQueue()
let limit = Date().addingTimeInterval(90)
while retry.running && Date() < limit {
    RunLoop.current.run(until:Date().addingTimeInterval(0.1))
}
print(retry.status)
print(retry.log.suffix(300))
precondition(!retry.running && retry.exports.waiting.isEmpty)
let saved = Studio(historyURL:history)
precondition(saved.exports.recent.map{$0.id} == jobs.reversed().map{$0.id})
precondition(saved.unfinished.isEmpty)
for job in jobs { precondition(FileManager.default.fileExists(atPath:job.id)) }
saved.clearRecent()
precondition(Studio(historyURL:history).exports.recent.isEmpty)
precondition(FileManager.default.fileExists(atPath:jobs[1].id))
let file = saved.listURL!
try sentinel.write(to:file)
let broken = Studio(historyURL:history)
broken.source = source
broken.enqueue()
let after = try Data(contentsOf:file)
precondition(broken.listLocked && after == sentinel)
let oldList = Data("[{\"input\":\"old.mov\"}]".utf8)
try oldList.write(to:history)
let recovered = Studio(historyURL:history)
precondition(recovered.saveWarning.contains("kept as"))
recovered.source = source
recovered.record(PendingExport(recovered)!,finished:false)
let copies = try FileManager.default.contentsOfDirectory(at:folder,includingPropertiesForKeys:nil)
    .filter { $0.lastPathComponent.hasPrefix("jobs.damaged-") }
let keptList = try Data(contentsOf:copies[0])
precondition(copies.count == 1 && keptList == oldList && Studio(historyURL:history).unfinished.count == 1)
print("PASS Unreadable unfinished list is kept beside the new one")
// Forgetting an export moves exactly its hidden folder to the Trash
func hidden() -> Set<String> {
    Set(try! FileManager.default.contentsOfDirectory(atPath:folder.path).filter { $0.hasPrefix(".enhance-") })
}
let idle = Studio(historyURL:folder.appendingPathComponent("forget.json"))
idle.source = source
idle.preview = false
idle.advanced.sharpening = 41
func interrupt(_ name:String) -> PendingExport {
    idle.output = folder.appendingPathComponent(name)
    idle.run()
    let began = Date().addingTimeInterval(20)
    // Not before the job wrote its first state: until then there is nothing to keep, and the engine takes its folder away
    let begun = { hidden().filter { FileManager.default.fileExists(atPath:folder.appendingPathComponent($0 + "/state.json").path) }.count }
    while begun() < idle.unfinished.count && idle.running && Date() < began { RunLoop.current.run(until:Date().addingTimeInterval(0.05)) }
    idle.stop()
    while idle.running { RunLoop.current.run(until:Date().addingTimeInterval(0.05)) }
    return PendingExport(idle)!
}
let keep = interrupt("keep.mp4"), kept = hidden()
let drop = interrupt("drop.mp4"), both = hidden()
precondition(kept.count == 1 && both.count == 2 && idle.unfinished == [drop,keep])
idle.forget(drop)
print(idle.status)
precondition(hidden() == kept && idle.unfinished == [keep] && idle.status.contains("in the Trash"))
let trash = try FileManager.default.url(for:.trashDirectory,in:.userDomainMask,appropriateFor:source,create:false)
let moved = trash.appendingPathComponent(both.subtracting(kept).first!)
if FileManager.default.fileExists(atPath:moved.path) { try FileManager.default.removeItem(at:moved) }
idle.forget(drop)
precondition(hidden() == kept && idle.status.contains("No saved parts"))
print("PASS Forgetting one export leaves the other's parts alone")
print("PASS Two sequential exports, output protection, history and damaged storage")
SWIFT
swiftc -swift-version 5 "$tmp/main.swift" Comparison.swift Presets.swift -o "$tmp/checks"
ffmpeg -v error -f lavfi -i testsrc2=s=320x180:r=10:d=2 -c:v libx264 "$tmp/source.mp4"
"$tmp/checks" "$tmp"
probe_codec() {
    ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,pix_fmt -of csv=p=0 "$1"
}
test "$(probe_codec "$tmp/source_preview.mp4")" = "h264,yuv420p"
test "$(probe_codec "$tmp/source_preview_2.mp4")" = "hevc,yuv420p10le"
echo "PASS H.264 and 10-bit HEVC retained through queue restart"
