#!/bin/bash
# Stop, resume, forget, failed queue entries and a stuck engine, on the real app code and engine.
# ENHANCE_ENGINE=/path/enhance.sh tests another engine than the installed one.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'chmod -R u+w "$tmp"; rm -rf "$tmp"' EXIT
sed '/^@main struct VideoEnhance/,$d' Studio.swift > "$tmp/main.swift"
cat >> "$tmp/main.swift" <<'SWIFT'
setvbuf(stdout,nil,_IONBF,0)
let application = NSApplication.shared
application.setActivationPolicy(.accessory)
let fm = FileManager.default, folder = URL(fileURLWithPath:CommandLine.arguments[1])
if let path = ProcessInfo.processInfo.environment["ENHANCE_ENGINE"] { Studio.engine = URL(fileURLWithPath:path) }
let engine = Studio.engine
func pump(_ seconds:Double) { let end = Date().addingTimeInterval(seconds); while Date() < end { RunLoop.main.run(until:Date().addingTimeInterval(0.02)) } }
func wait(_ s:Studio,_ limit:Double = 60,until:()->Bool = { false }) { let end = Date().addingTimeInterval(limit); while s.running && !until() { precondition(Date() < end,"Too slow: "+s.status); pump(0.03) } }
func hidden() -> Set<String> { Set(try! fm.contentsOfDirectory(atPath:folder.path).filter { $0.hasPrefix(".enhance-") }) }
func movie(_ name:String) -> URL { let u = folder.appendingPathComponent(name); try! fm.copyItem(at:folder.appendingPathComponent("base.mp4"),to:u); return u }
func studio(_ name:String,_ source:URL?) -> Studio {
    let s = Studio(historyURL:folder.appendingPathComponent(name+".json"))
    if let source { s.load(source) }
    s.model = "lanczos"; s.cleanup = "off"; s.shadows = "off"; s.fps = "keep"; s.size = "1080"; s.preview = false; s.advanced.partSeconds = 2
    return s
}
func interrupted(_ name:String) -> (Studio,URL) {
    let u = movie(name+".mp4"), s = studio(name,u); s.run(); wait(s) { s.part.contains("2/") }; s.stop(); wait(s)
    precondition(s.stopped && s.unfinished.count == 1); return (s,u)
}
// Take this test's own folders out of the Trash again
func clean(_ names:Set<String>) {
    let trash = try! fm.url(for:.trashDirectory,in:.userDomainMask,appropriateFor:folder,create:false)
    for n in names { try? fm.removeItem(at:trash.appendingPathComponent(n)) }
}

var before = hidden()
let (touched,a) = interrupted("touched"); var made = hidden().subtracting(before)
try fm.setAttributes([.modificationDate:Date().addingTimeInterval(-500)],ofItemAtPath:a.path)
touched.forget(touched.unfinished[0]); print(touched.status)
precondition(touched.status.contains("in the Trash") && hidden() == before && touched.unfinished.isEmpty); clean(made)
let (gone,b) = interrupted("gone"); made = hidden().subtracting(before)
try fm.removeItem(at:b); gone.forget(gone.unfinished[0]); print(gone.status)
precondition(gone.status.contains("in the Trash") && hidden() == before && gone.unfinished.isEmpty); clean(made)
print("PASS Forgetting works after the original changed or was deleted")

let busyMovie = movie("busy.mp4"), busy = studio("busy",busyMovie); busy.run(); wait(busy) { busy.part.contains("2/") }
let second = studio("busy2",busyMovie); let entry = PendingExport(second)!; second.record(entry,finished:false); second.forget(entry); print(second.status)
precondition(second.status.contains("still running") && second.unfinished == [entry]); busy.stop(); wait(busy)
let offline = studio("offline",movie("offline.mp4")); offline.output = folder.appendingPathComponent("not here/x.mp4")
let lost = PendingExport(offline)!; offline.record(lost,finished:false); offline.forget(lost)
precondition(offline.status.contains("Reconnect") && offline.unfinished == [lost])
print("PASS A running export or missing drive keeps its entry")

busy.preview = true; busy.start = "12"; busy.preview = false
precondition(busy.canResume); busy.run(); wait(busy); print(busy.status)
precondition(busy.status.hasPrefix("Saved") && busy.log.contains("Reused verified"))
let e = studio("evidence",movie("evidence.mp4")); e.evidence = true; let sealed = PendingExport(e)!; e.unfinished = [sealed]; e.cleanup = "full"; e.faces = true; e.model = "real"
precondition(e.canResume); e.audio = "mute"; precondition(!e.canResume)
print("PASS Settings that don't apply never block Resume")

let q = studio("queue",nil), bad = folder.appendingPathComponent("space drive bad.mp4"); try Data("not a video".utf8).write(to:bad)
for u in [bad,movie("good.mp4")] { q.load(u); q.enqueue() }
precondition(q.exports.waiting.count == 2); q.startQueue(); wait(q); while q.running { wait(q) }; print(q.status)
precondition(q.status.contains("1 saved, 1 failed") && q.exports.waiting.map { $0.job.label } == ["space drive bad_enhanced.mp4"] && q.queueFailures.count == 1)
precondition(fm.fileExists(atPath:folder.appendingPathComponent("good_enhanced.mp4").path))
q.failedInQueue(q.exports.waiting[0].job,"❌ x.mp4 · Not enough free disk space."); precondition(!q.running && q.status.contains("paused"))
print("PASS A bad video is skipped, a full disk pauses the queue")

let c = studio("closed",movie("closed.mp4")); c.run(); wait(c); let done = PendingExport(c)!; c.record(done,finished:false)
let again = studio("closed",nil); again.restore(again.unfinished[0]); print(again.status)
precondition(again.status.hasPrefix("Already finished") && again.unfinished.isEmpty && again.result != nil)
print("PASS A movie saved as the app closed is recognised")

let left = hidden(), est = studio("estimate",movie("estimate.mp4")); est.analyze(); wait(est) { hidden() != left }; est.stop(); wait(est)
precondition(hidden() == left); print("PASS A stopped estimate leaves nothing behind")

let locked = folder.appendingPathComponent("locked"); try fm.createDirectory(at:locked,withIntermediateDirectories:true)
let r = studio("readonly",movie("readonly.mp4")); r.output = locked.appendingPathComponent("x.mp4"); try fm.setAttributes([.posixPermissions:0o555],ofItemAtPath:locked.path)
r.run(); wait(r); print(r.status); precondition(r.status.contains("Choose Save As"))
r.receive("❌ x.mp4 · The drive stopped responding."); r.receive("Reconnect it, then retry."); r.receive("• plan ⚠ two sound tracks")
for n in 1...900 { r.receive("upscaler: frame \(n)/900 (3 frames/s)") }
precondition(r.log.contains("two sound tracks") && r.log.contains("900/900") && !r.log.contains(" 899/900"))
r.receive("video upscaler: frame 3/20 (1 frames/s)"); precondition(r.stageTitle == "Upscaling" && r.stageProgress == 0.15)
print("PASS Errors say what to do and Activity keeps its warnings")

let stub = folder.appendingPathComponent("hang.sh"); try "#!/bin/bash\ntrap '' INT\necho 'part 1/2'\nwhile :; do sleep 0.2; done\n".write(to:stub,atomically:true,encoding:.utf8)
try fm.setAttributes([.posixPermissions:0o755],ofItemAtPath:stub.path); Studio.engine = stub
let h = studio("hang",movie("hang.mp4")); h.stopPatience = 1; h.run(); wait(h,20) { h.part.contains("1/2") }; h.stop(); pump(0.5); precondition(h.running && !h.stuck); pump(1); print(h.status)
precondition(h.running && h.stuck); h.stop(); wait(h,5); precondition(!h.running && !h.stuck && h.canResume)
print("PASS A stuck engine can be ended")
SWIFT
swiftc -swift-version 5 "$tmp/main.swift" Comparison.swift Presets.swift -o "$tmp/checks" 2>&1 | grep -A3 "error:" && exit 1
ffmpeg -v error -f lavfi -i testsrc2=s=640x360:r=30:d=8 -c:v libx264 "$tmp/base.mp4"
"$tmp/checks" "$tmp"
