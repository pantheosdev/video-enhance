#!/bin/bash
# Exercise the actual Studio controller without touching the installed app.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/{main.swift,checks,settings.json,history.presets.json}; rmdir "$tmp"' EXIT
sed '/^@main struct VideoEnhance/,$d' Studio.swift > "$tmp/main.swift"
cat >> "$tmp/main.swift" <<'SWIFT'
let legacyData = try JSONEncoder().encode(AdvancedOptions())
precondition(!String(decoding:legacyData,as:UTF8.self).contains("hevc10"))
var format = try JSONDecoder().decode(AdvancedOptions.self,from:legacyData)
precondition(format.hevc10 == nil)
format.hevc10 = true
precondition(format.arguments(evidence:true,faces:false,model:"real") == ["--hevc10"])
precondition(!format.arguments(evidence:false,faces:false,model:"real").contains("--hevc10"))
var quick = AdvancedOptions()
precondition(!quick.arguments(evidence:false,faces:true,model:"auto").contains("--faster"))
quick.faster = true
precondition(quick.arguments(evidence:false,faces:true,model:"auto") == ["--faster"] && !quick.customized)
precondition(quick.arguments(evidence:true,faces:false,model:"auto").isEmpty)
quick.combine = true
precondition(quick.arguments(evidence:false,faces:true,model:"auto") == ["--faster","--combine"] && !quick.customized)
precondition(quick.arguments(evidence:true,faces:false,model:"auto").isEmpty)
var tempo = AdvancedOptions()
tempo.slow = 2; precondition(tempo.arguments(evidence:false,faces:false,model:"auto") == ["--slow","2"] && !tempo.customized)
tempo.prores = true; precondition(tempo.arguments(evidence:false,faces:false,model:"auto") == ["--slow","2","--prores"] && tempo.customized)
precondition(tempo.arguments(evidence:true,faces:false,model:"auto").isEmpty)
var soft = AdvancedOptions(); soft.softer = true
precondition(soft.arguments(evidence:false,faces:false,model:"auto") == ["--softer-colors"] && soft.customized)
precondition(soft.arguments(evidence:true,faces:false,model:"auto").isEmpty)
soft.originalColor = true; precondition(soft.arguments(evidence:false,faces:false,model:"auto") == ["--no-color"])
precondition(!String(decoding:legacyData,as:UTF8.self).contains("softer"))
precondition(!String(decoding:legacyData,as:UTF8.self).contains("slow") && !String(decoding:legacyData,as:UTF8.self).contains("prores"))
// A new window starts with the best value; jobs and presets from before keep Faster off
precondition(Studio().advanced.faster == true && !Studio().advanced.customized && !Studio().faces && Studio().advanced.softer == nil)
let fresh = Studio(); fresh.source = URL(fileURLWithPath:"/bin/ls")
precondition(PendingExport(fresh)!.command.contains("--faster"))
let before = Studio(); before.source = fresh.source; before.advanced = AdvancedOptions()
let older = PendingExport(before)!; precondition(older.advanced == nil && !older.command.contains("--faster"))
fresh.restore(older); precondition(fresh.advanced.faster == nil && PendingExport(fresh)! == older)
for model in ["auto","real","fast","video","anime","rebuild","lanczos"] {
    let p = Studio(); p.model = model; precondition(PictureSettings(p).supported,"A preset can't be saved with "+model)
}
let e = Studio()
e.source = URL(fileURLWithPath:"/tmp/v1.2 clip.mp4"); e.preview = false; e.advanced.prores = true
precondition(e.destination!.lastPathComponent == "v1.2 clip_enhanced.mov")
e.output = URL(fileURLWithPath:"/tmp/my v1.2.mp4"); precondition(e.destination!.lastPathComponent == "my v1.2.mov")
let editing = PendingExport(e)!
precondition(editing.command.contains("--prores") && editing.destination.hasSuffix("my v1.2.mov"))
e.output = URL(fileURLWithPath:editing.destination); precondition(PendingExport(e)! == editing)
e.advanced.prores = nil; precondition(e.destination!.lastPathComponent == "my v1.2.mp4")
e.advanced.prores = true; e.evidence = true; precondition(e.destination!.lastPathComponent == "my v1.2.mp4")
e.evidence = false; e.advanced.prores = nil; e.advanced.slow = 4; e.preview = true; e.start = "3"; e.duration = "2"; e.output = nil
e.completed(PendingExport(e)!,at:URL(fileURLWithPath:"/tmp/slow.mp4"))
precondition(e.resultSlow == 4 && e.resultLength == 8 && e.resultOffset == 3)
let slowed = ComparisonRequest(source:e.source!,result:e.result!,offset:3,playing:e.source!,time:3.5,length:8,slow:4)
precondition(slowed.position == 2)
let s = Studio()
let input = URL(fileURLWithPath:"/tmp/a folder/clip's sample.mov")
s.source = input
precondition(s.destination!.lastPathComponent == "clip's sample_preview.mp4")
s.preview = false
precondition(s.destination!.lastPathComponent == "clip's sample_enhanced.mp4")
s.output = URL(fileURLWithPath:"/tmp/custom file.mp4")
precondition(s.destination == s.output)
s.receive("Reused verified part 1/4 (25% of frames)")
precondition(s.progress == 0.25)
s.receive("2/4 frames (50%) in step 2 · part took 1s")
precondition(s.progress == 0.5)
s.receive("Step 3 of 4")
precondition(s.progress == nil)
let estimatedJob = PendingExport(s)!
s.receive("Suggestion · Keep Automatic shadows.")
s.receive("Suggestion · Keep Automatic shadows.")
s.receive("Suggestion · ")
precondition(s.suggestions.isEmpty)
s.finishEstimate(estimatedJob)
precondition(s.suggestions == ["Keep Automatic shadows."])
precondition(!s.log.contains("Suggestion ·") && PendingExport(s) == estimatedJob)
s.cleanup = "full"
precondition(s.suggestions.isEmpty)
s.cleanup = estimatedJob.cleanup
s.evidence = true
s.finishEstimate(PendingExport(s)!)
precondition(s.suggestions.isEmpty)
s.evidence = false
s.resetEstimate()
s.finishEstimate(estimatedJob)
precondition(s.suggestions.isEmpty)
print("Passed estimate guidance, manual choices and evidence protection")
var cases = [[String]]()
for preview in [false,true] {
    for evidence in [false,true] {
        for audio in ["auto","mute","keep"] {
            s.audio = audio; s.preview = preview; s.evidence = evidence
            s.start = "1.5"; s.duration = "2.5"; s.fps = "25"; s.size = "720"
            s.stabilize = true; s.faces = true; s.shadows = "strong"; s.cleanup = "light"
            cases.append(s.arguments(input,s.destination!))
        }
    }
}
let tmpURL = URL(fileURLWithPath:CommandLine.arguments[1]).deletingLastPathComponent()
let history = tmpURL.appendingPathComponent("history.json")
let app = Studio(historyURL:history)
app.advanced = AdvancedOptions()        // as versions before 1.30 started
app.source = URL(fileURLWithPath:CommandLine.arguments[0])
app.output = tmpURL.appendingPathComponent("test #1.mp4")
app.preview = false; app.size = "1440"; app.audio = "mute"; app.cleanup = "full"
app.model = "real"; app.fps = "60"; app.shadows = "strong"
app.faces = true; app.stabilize = true
let job = PendingExport(app)!
app.record(job, finished:false)
app.record(job, finished:false)
// No advanced key was present in the version 1.2 history.
let oldText = try String(contentsOf:history,encoding:.utf8)
precondition(!oldText.contains("advanced"))
let restored = Studio(historyURL:history)
precondition(restored.unfinished == [job] && !restored.running && restored.source == nil)
restored.restore(job)
precondition(restored.canResume && restored.destination == app.destination)
precondition(PendingExport(restored) == job)
restored.fps = "30"
precondition(!restored.canResume)
restored.record(job,finished:true)
precondition(Studio(historyURL:history).unfinished.isEmpty)
restored.receive("clean-up: frame 5/20 (0.7 frames/s)")
precondition(restored.stageProgress == 0.25 && restored.stageTitle == "Cleanup")
restored.receive("upscaler: frame 10/20 (0.8 frames/s)")
precondition(restored.stageProgress == 0.5)
restored.receive("faces: looking for faces 10/20")
precondition(restored.stageTitle == "Finding faces")
restored.receive("faces: frame 12/20")
precondition(restored.stageProgress == 0.6 && restored.stageTitle == "Repairing faces")
restored.receive("faces: repaired 16 faces in 20 of 20 frames")
precondition(restored.stageProgress == nil)
app.editAdvanced()
app.draft = AdvancedOptions(aiDetail:65, fidelity:90, sharpening:15, filmGrain:2,
    originalColor:true, force4x:true, partSeconds:4, crf:14)
precondition(app.advanced.originalColor == false && app.draft != app.advanced)
app.applyAdvanced()
precondition(!app.showAdvanced && app.advanced == app.draft)
let custom = PendingExport(app)!
app.record(custom,finished:false)
let historyTest = Studio(historyURL:history)
historyTest.restore(historyTest.unfinished[0])
precondition(historyTest.canResume && historyTest.advanced == app.advanced)
precondition(PendingExport(historyTest) == custom)
historyTest.restore(job)
precondition(historyTest.advanced == AdvancedOptions())
for key in ["real","lanczos","evidence"] {
    app.model = key == "lanczos" ? "lanczos" : "real"
    app.evidence = key == "evidence"
    app.faces = key != "lanczos"
    cases.append(app.arguments(input,s.destination!))
}
let presetTest = Studio(historyURL:history)
precondition(!presetTest.presetsReadOnly && presetTest.presets.isEmpty)
presetTest.restore(custom)
presetTest.presetName = "  Dark footage  "
presetTest.savePreset()
precondition(presetTest.presets.count == 1 && presetTest.presets.first!.name == "Dark footage")
let store = presetTest.presetURL!
let saved = try String(contentsOf:store, encoding:.utf8)
precondition(!saved.contains("destination") && !saved.contains("input") && !saved.contains("duration"))
presetTest.presetName = "dark FOOTAGE"
presetTest.savePreset()
precondition(presetTest.presets.count == 1 && presetTest.nameProblem("  ") != nil)
let reopened = Studio(historyURL:history)
reopened.source = input
reopened.output = URL(fileURLWithPath:"/tmp/another-result.mp4")
let target = reopened.output
reopened.preview = true; reopened.start = "76"; reopened.duration = "12"
let selected = reopened.presets.first!
reopened.running = true
reopened.applyPreset(selected)
reopened.removePreset(selected)
precondition(reopened.presets.count == 1 && reopened.size == "1080")
reopened.running = false
reopened.applyPreset(selected)
precondition(PictureSettings(reopened) == selected.settings && reopened.advanced == presetTest.advanced)
precondition(reopened.preview && reopened.start == "76" && reopened.duration == "12")
precondition(reopened.output == target && reopened.source == input && reopened.unfinished.contains(custom))
reopened.removePreset(selected)
precondition(Studio(historyURL:history).presets.isEmpty)
let invalid = Data("broken".utf8)
try invalid.write(to:store)
let broken = Studio(historyURL:history)
broken.presetName = "test"
broken.savePreset()
let unchanged = try Data(contentsOf:store)
precondition(unchanged == invalid && broken.presetsReadOnly && !broken.presetError.isEmpty)
try FileManager.default.removeItem(at:store)
print("Passed preset storage, validation, recall, active-job protection and damaged-file checks")
try FileManager.default.removeItem(at:history)
restored.receive("part 2/20")
precondition(restored.part.contains("2/20"))
restored.receive("40/800 frames (5%) in step 2 · part took 2m 37s · about 50m left in this step")
precondition(restored.timeLeft.contains("50m") && restored.progress == 0.05)
restored.receive("Step 3 of 4")
precondition(restored.timeLeft.isEmpty && restored.part.isEmpty && restored.progress == nil)
print("Passed recovery and time remaining checks")
let names = Studio()
names.source = tmpURL.appendingPathComponent("my.file.mov")
let firstURL = names.destination!
try Data("saved".utf8).write(to:firstURL)
let report = tmpURL.appendingPathComponent("my.file_preview_2.summary.txt")
try Data("report".utf8).write(to:report)
let link = tmpURL.appendingPathComponent("my.file_preview_3.mp4")
try FileManager.default.createSymbolicLink(at:link, withDestinationURL:tmpURL.appendingPathComponent("missing"))
names.chooseNextName()
precondition(names.destination!.lastPathComponent == "my.file_preview_4.mp4")
let movie = PendingExport(names)!
names.unfinished = [movie]
names.size = "720"
names.run()
precondition(!names.running && names.status.contains("unfinished") && names.unfinished == [movie])
names.output = nil
names.chooseNextName()
precondition(names.destination!.lastPathComponent == "my.file_preview_5.mp4")
names.running = true
names.chooseNextName()
precondition(names.destination!.lastPathComponent == "my.file_preview_5.mp4")
let originalBytes = try Data(contentsOf:firstURL)
let reportBytes = try Data(contentsOf:report)
precondition(originalBytes == Data("saved".utf8) && reportBytes == Data("report".utf8))
for path in [link,firstURL,report] { try FileManager.default.removeItem(at:path) }
print("Passed preview naming, report, symlink and unfinished job checks")
try JSONEncoder().encode(cases).write(to: URL(fileURLWithPath:CommandLine.arguments[1]))
SWIFT
swiftc -swift-version 5 "$tmp/main.swift" Comparison.swift Presets.swift -o "$tmp/checks"
"$tmp/checks" "$tmp/settings.json"
cd "$HOME/video-enhance"
venv/bin/python - "$tmp/settings.json" <<'PY'
import enhance, sys, json, itertools
with open(sys.argv[1]) as f:
    cases = json.load(f)
for argv, (preview, evidence, audio) in zip(cases[:12], itertools.product([False,True],[False,True],["auto","mute","keep"]),strict=True):
    a = enhance.parse_args(argv)
    assert a.videos == ["/tmp/a folder/clip's sample.mov"] and a.out == "/tmp/custom file.mp4"
    assert a.res == "720" and a.preview == preview and a.evidence == evidence
    assert a.start == (1.5 if preview else None)
    if preview: assert a.preview_seconds == 2.5
    assert a.no_audio == (audio == "mute")
    if not a.no_audio: assert a.keep_audio == (evidence or audio == "keep")
    assert a.faces == a.stabilize == (not evidence)
    assert a.fps == ("keep" if evidence else "25")
    assert a.cleanup == ("off" if evidence else "light")
    if not evidence: assert a.shadows == "strong"
assert len(cases) == 15
real, plain, evidence = [enhance.parse_args(x) for x in cases[12:]]
for a in [real,plain,evidence]:
    assert a.chunk_seconds == 4 and a.crf == 14
assert real.faces and real.ai_mix == 0.65 and real.face_fidelity == 0.9 and real.ai_4x
assert real.no_color and real.sharpen == 0.15 and real.grain == 2
assert plain.model == "lanczos" and not plain.ai_4x and plain.ai_mix == 1.0 and not plain.faces
assert plain.no_color and plain.face_fidelity == 0.8 and plain.sharpen == 0.15 and plain.grain == 2
assert evidence.evidence and not evidence.faces and not evidence.ai_4x and evidence.ai_mix == 1
assert evidence.face_fidelity == 0.8 and evidence.sharpen == 0 and evidence.grain == 0
print("Passed destination and progress checks and",len(cases),"GUI to CLI combinations")
PY
