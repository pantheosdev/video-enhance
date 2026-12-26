import SwiftUI
import AVKit
import UniformTypeIdentifiers

struct AdvancedOptions: Codable, Equatable {
    var aiDetail = 100.0
    var fidelity = 80.0
    var sharpening = 30.0
    var filmGrain = 0.0
    var originalColor = false
    var force4x = false
    var partSeconds = 10
    var crf = 17
    var hevc10: Bool?
    var faster: Bool?      // nil when off, so older jobs and presets still match
    var combine: Bool?     // the same
    var slow: Int?         // slow motion, 2 or 4 times
    var prores: Bool?
    var softer: Bool?      // softer colours

    // What a new window starts with: the best quality for the time. Older jobs and presets keep what they were saved with
    static var best: AdvancedOptions { var a = AdvancedOptions(); a.faster = true; return a }

    // Faster, Combine frames and Speed have their own controls in the main window
    var customized: Bool {
        var other = self
        other.faster = nil; other.combine = nil; other.slow = nil
        return other != AdvancedOptions()
    }

    func arguments(evidence:Bool, faces:Bool, model:String) -> [String] {
        var flags = [String]()
        if partSeconds != 10 { flags += ["--chunk-seconds", String(partSeconds)] }
        if crf != 17 { flags += ["--crf", String(crf)] }
        if evidence && hevc10 == true { flags.append("--hevc10") }
        guard !evidence else { return flags }
        if model != "lanczos" && aiDetail != 100 {
            flags += ["--ai-mix",String(aiDetail/100)]
        }
        if faces && model != "rebuild" && fidelity != 80 { flags += ["--face-fidelity",String(fidelity/100)] }
        if sharpening != 30 { flags += ["--sharpen",String(sharpening/100)] }
        if filmGrain != 0 { flags += ["--grain",String(filmGrain)] }
        if originalColor { flags.append("--no-color") } else if softer == true { flags.append("--softer-colors") }
        if faster == true { flags.append("--faster") }
        if combine == true { flags.append("--combine") }
        if let slow, slow > 1 { flags += ["--slow", String(slow)] }
        if prores == true { flags.append("--prores") }
        if force4x && ["auto","real"].contains(model) { flags.append("--ai-4x") }
        return flags
    }
}

// Only local file paths and typed UI options are stored. Loading a job never
// launches the encoder. The engine revalidates source, options and each part.
struct PendingExport: Codable, Equatable, Identifiable {
    let input, destination: String
    let preview, faces, stabilize, evidence: Bool
    let start, duration, size, fps, cleanup, shadows, audio, model: String
    // Omitted for defaults, so jobs saved by 1.2 compare equal.
    let advanced: AdvancedOptions?
    var id: String { destination }
    var label: String { URL(fileURLWithPath:destination).lastPathComponent }

    init?(_ s: Studio) {
        guard let src = s.source, let dst = s.destination else { return nil }
        self.init(s,src,dst)
    }
    init(_ s: Studio, _ src: URL, _ dst: URL) {
        input = src.path; destination = dst.path
        advanced = s.advanced == AdvancedOptions() ? nil : s.advanced
        preview = s.preview; faces = s.faces; stabilize = s.stabilize; evidence = s.evidence
        start = s.start; duration = s.duration; size = s.size; fps = s.fps
        cleanup = s.cleanup; shadows = s.shadows; audio = s.audio; model = s.model
    }

    // Settings that don't apply are left out, so changing one never blocks Resume.
    var command: [String] {
        var args = ["--res",size,"--shadows",shadows]      // the engine names evidence jobs by it too
        if evidence { args.append("--evidence") } else {
            args += ["--fps",fps,"--model",model,"--cleanup",cleanup]
            if faces { args.append("--faces") }
            if stabilize { args.append("--stabilize") }
        }
        args += ["--out",destination]
        if preview { args += ["--start",start,"--preview","--preview-seconds",duration] }
        if audio == "mute" { args.append("--no-audio") }
        if audio == "keep" && !evidence { args.append("--keep-audio") }
        return args + (advanced ?? AdvancedOptions()).arguments(evidence:evidence,faces:faces,model:model) + [input]
    }
    static func == (a:PendingExport, b:PendingExport) -> Bool { a.command == b.command }
}

// Capture the published result's warnings once. Activity can later contain
// a different job, an estimate, or a failed attempt at another export.
struct ReviewNote: Identifiable {
    let id = UUID()
    let text: String
    let seconds: Double?
    let label: String

    private init(_ text:String) {
        self.text = text
        let patterns = [("Large brightness change at ", "Brightness"),
                        ("Large colour change at ", "Colour"),
                        ("first at ", "Still picture")]
        for (prefix, kind) in patterns {
            guard let match = text.range(of:prefix),
                  match.lowerBound == text.startIndex || text.hasPrefix("Picture still for at least "),
                  let unit = text.range(of:" s", range:match.upperBound..<text.endIndex) else { continue }
            let token = String(text[match.upperBound..<unit.lowerBound])
            guard token.count <= 20, let value = Double(token), value.isFinite,
                  value >= 0, value < 1e9 else { continue }
            seconds = value
            label = kind + " · " + token + " s"
            return
        }
        seconds = nil
        label = text
    }

    static func from(_ summary:String) -> [ReviewNote] {
        let lines = summary.components(separatedBy:.newlines)
            .map { $0.trimmingCharacters(in:.whitespaces) }
        guard let header = lines.lastIndex(where:{ $0.hasPrefix("Export checks") }) else { return [] }
        return lines.dropFirst(header + 1).prefix(while:{ !$0.hasPrefix("Time taken:") })
            .filter { $0.hasPrefix("⚠ ") }.map { ReviewNote(String($0.dropFirst(2))) }
    }
}

struct ScheduledExport: Codable, Identifiable {
    let job: PendingExport
    let size: Int
    let modified: Date
    var id: String { job.destination }

    init?(_ job:PendingExport) {
        let src = URL(fileURLWithPath:job.input)
        guard let info = try? src.resourceValues(forKeys:[.isRegularFileKey,.fileSizeKey,.contentModificationDateKey]),
              info.isRegularFile == true, let bytes = info.fileSize, let date = info.contentModificationDate,
              FileManager.default.isReadableFile(atPath:job.input) else { return nil }
        self.job = job
        size = bytes
        modified = date
    }

    var available: Bool {
        guard let current = ScheduledExport(job) else { return false }
        return size == current.size && modified == current.modified
    }
}

struct ExportList: Codable {
    var waiting:[ScheduledExport] = []
    var recent:[PendingExport] = []
}

extension Studio {
    var listURL: URL? { historyURL?.deletingPathExtension().appendingPathExtension("queue.json") }

    func loadList() {
        guard let url = listURL, FileManager.default.fileExists(atPath:url.path) else { return }
        do {
            let saved = try JSONDecoder().decode(ExportList.self,from:Data(contentsOf:url))
            guard Set(saved.waiting.map { $0.id.lowercased() }).count == saved.waiting.count else {
                throw CocoaError(.fileReadCorruptFile)
            }
            exports = saved
        } catch {
            listLocked = true
            saveWarning = "The saved queue is unreadable. It has been left untouched."
        }
    }

    private func storeList(_ value:ExportList) -> Bool {
        guard !listLocked, let url = listURL else { return false }
        do {
            try FileManager.default.createDirectory(at:url.deletingLastPathComponent(),withIntermediateDirectories:true,attributes:[.posixPermissions:0o700])
            try JSONEncoder().encode(value).write(to:url,options:.atomic)
            exports = value
            return true
        } catch {
            saveWarning = "Could not save the queue. Processing paused. Check the output before retrying."
            return false
        }
    }

    func enqueue() {
        guard !running, !listLocked, let job = PendingExport(self), let dest = destination else { return }
        guard let item = ScheduledExport(job) else { status = "Choose a readable source video."; return }
        if preview {
            guard let offset = Double(start), offset.isFinite, offset >= 0,
                  let seconds = Double(duration), seconds.isFinite, seconds > 0 else {
                status = "Check the preview start and length."; return
            }
        }
        let report = dest.deletingPathExtension().appendingPathExtension("summary.txt")
        let reserved = unfinished.filter { $0 != job } + exports.waiting.map { $0.job }
        let fm = FileManager.default
        if reserved.contains(where:{ $0.destination.lowercased() == job.destination.lowercased() }) ||
            [dest,report].contains(where:{ fm.fileExists(atPath:$0.path) || (try? fm.destinationOfSymbolicLink(atPath:$0.path)) != nil }) {
            status = "That output name is already used. Choose New Name or Save As."
            return
        }
        var updated = exports
        updated.waiting.append(item)
        if storeList(updated) { status = "Added to queue · " + job.label }
    }

    // Several videos at once, each beside its original under a free name
    func enqueue(_ urls:[URL]) {
        guard !listLocked else { return }
        var updated = exports
        var taken = Set((unfinished + updated.waiting.map { $0.job }).map { $0.destination.lowercased() })
        let fm = FileManager.default
        var added = 0
        for url in urls {
            let stem = url.deletingPathExtension().lastPathComponent + (preview ? "_preview" : "_enhanced")
            let free = (1...1000).lazy.map { url.deletingLastPathComponent().appendingPathComponent(stem + ($0 == 1 ? "" : "_\($0)")).appendingPathExtension(self.format) }
                .first { !taken.contains($0.path.lowercased()) && !fm.fileExists(atPath:$0.path) &&
                         !fm.fileExists(atPath:$0.deletingPathExtension().appendingPathExtension("summary.txt").path) }
            guard let free, let item = ScheduledExport(PendingExport(self,url,free)) else { continue }
            taken.insert(free.path.lowercased())
            updated.waiting.append(item)
            added += 1
        }
        guard added > 0, storeList(updated) else { return }
        let text = "Added \(added) to queue"
        if running { log += (log.isEmpty ? "" : "\n") + text } else { status = text + " · Open Queue to start" }
    }

    func removeQueued(_ entry:ScheduledExport) {
        guard !running else { return }
        var updated = exports
        updated.waiting.removeAll { $0.id == entry.id }
        _ = storeList(updated)
    }

    func clearRecent() {
        guard !running else { return }
        var updated = exports
        updated.recent.removeAll()
        _ = storeList(updated)
    }

    func startQueue() {
        guard !running, !listLocked else { return }
        queueFailures = [:]; queueSaved = 0
        nextInQueue()
    }

    private func nextInQueue() {
        guard let next = exports.waiting.first(where:{ queueFailures[$0.id] == nil }) else {
            let failed = queueFailures.count
            if failed > 0 { status = "Queue finished · \(queueSaved) saved, \(failed) failed. Open Queue to see why." }
            return
        }
        guard next.available else {
            status = "Queue paused. Source missing or changed for " + next.job.label
            return
        }
        restore(next.job)
        guard PendingExport(self) == next.job else { status = "Could not restore the queued settings."; return }
        launch(planOnly:false, queued:true)
    }

    func savedExport(_ job:PendingExport, advance:Bool) {
        var updated = exports
        updated.waiting.removeAll { $0.job == job }
        updated.recent.removeAll { $0.destination == job.destination }
        updated.recent.insert(job,at:0)
        updated.recent = Array(updated.recent.prefix(12))
        guard storeList(updated), advance else { return }
        queueSaved += 1
        if updated.waiting.isEmpty { status = "Queue complete · " + job.label }
        else { nextInQueue() }
    }

    // A full disk or a lost drive would fail every video, so those pause the queue instead.
    func failedInQueue(_ job:PendingExport, _ reason:String) {
        let text = reason.replacingOccurrences(of:URL(fileURLWithPath:job.input).lastPathComponent,with:"").lowercased()
        if ["space","drive","can't save in this folder"].contains(where:text.contains) {
            status = "Queue paused. " + reason
            return
        }
        queueFailures[job.destination] = reason
        nextInQueue()
    }
}

final class Studio: ObservableObject {
    @Published var source: URL?
    @Published var output: URL?
    @Published var result: URL?
    @Published var previousPreview: URL?
    private var lastPreview: (url:URL, start:Double, duration:Double)?
    @Published private(set) var reviewNotes:[ReviewNote] = []
    @Published var comparison: ComparisonRequest?
    @Published var player = AVPlayer()
    @Published var preview = true
    @Published var start = "0"
    @Published var duration = "10"
    @Published var size = "1080"
    @Published var fps = "auto"
    @Published var cleanup = "auto"
    @Published var shadows = "auto"
    @Published var faces = false
    @Published var stabilize = false
    @Published var evidence = false
    @Published var audio = "auto"
    @Published var model = "auto"
    @Published var advanced = AdvancedOptions.best
    @Published var draft = AdvancedOptions.best
    @Published var showAdvanced = false
    @Published var stageProgress: Double?
    @Published var stageTitle = ""
    @Published var running = false
    @Published var stopped = false
    @Published var stuck = false
    var stopPatience = 30.0
    var whenStopped: (() -> Void)?
    @Published var details = false
    @Published var status = "Choose a video to begin"
    @Published var log = ""
    @Published var progress: Double?
    @Published var exports = ExportList()
    @Published var listLocked = false
    @Published var showQueue = false
    @Published var queueFailures = [String:String]()
    var queueSaved = 0
    @Published var unfinished: [PendingExport] = []
    @Published var part = ""
    @Published var timeLeft = ""
    @Published private(set) var adviceFor: PendingExport?
    private var estimateHints = [String]()
    var suggestions: [String] {
        guard let job = adviceFor, !job.evidence, job == PendingExport(self) else { return [] }
        return estimateHints
    }
    func finishEstimate(_ job: PendingExport) {
        adviceFor = job
    }
    func resetEstimate() {
        adviceFor = nil
        estimateHints.removeAll()
        estimate = ""
        disk = ""
    }
    @Published var estimate = ""
    @Published var disk = ""
    @Published var saveWarning = ""
    private var errorMessage = ""
    private var wantsAdvice = false
    private var lastWasCounter = false
    @Published var presets:[VideoPreset] = []
    @Published var showPresets = false
    @Published var presetName = ""
    @Published var presetError = ""
    @Published var removingPreset:VideoPreset?
    var presetsReadOnly = false
    let historyURL: URL?
    init(historyURL: URL? = nil) {
        self.historyURL = historyURL
        loadPresets()
        loadList()
        if let url = historyURL, FileManager.default.fileExists(atPath:url.path) {
            do {
                unfinished = try JSONDecoder().decode([PendingExport].self, from: Data(contentsOf:url))
            } catch {
                // The next export writes a new list, so keep the old one under another name.
                let kept = url.deletingPathExtension().appendingPathExtension("damaged-\(UUID().uuidString.prefix(8)).json")
                do {
                    try FileManager.default.moveItem(at:url,to:kept)
                    saveWarning = "Could not read the unfinished exports list. It was kept as " + kept.lastPathComponent + ". Finished parts remain on disk."
                } catch {
                    saveWarning = "Could not read or keep the unfinished exports list. Finished parts remain on disk."
                }
            }
        }
    }

    func record(_ job: PendingExport, finished: Bool) {
        guard let url = historyURL else { return }
        unfinished.removeAll { $0.destination == job.destination }
        if !finished { unfinished.insert(job,at:0) }
        do {
            try FileManager.default.createDirectory(at:url.deletingLastPathComponent(),
                withIntermediateDirectories:true, attributes:[.posixPermissions:0o700])
            try JSONEncoder().encode(unfinished).write(to:url,options:.atomic)
            saveWarning = ""
        } catch {
            saveWarning = "Could not save export settings for the next launch."
        }
    }
    // The engine finds the hidden folder for these exact settings, also when the source has
    // changed or gone. The Trash keeps it recoverable.
    func forget(_ job: PendingExport) {
        guard !running else { return }
        let folder = URL(fileURLWithPath:job.destination).deletingLastPathComponent()
        guard FileManager.default.fileExists(atPath:folder.path) else {
            status = "The folder with these saved parts is unavailable. Reconnect its drive, then try again."
            return
        }
        let p = Process(), pipe = Pipe()
        p.executableURL = Studio.engine
        p.arguments = ["--work-folder","--overwrite"] + job.command
        p.standardInput = FileHandle.nullDevice
        p.standardOutput = pipe; p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { status = error.localizedDescription; return }
        let text = String(decoding:pipe.fileHandleForReading.readDataToEndOfFile(),as:UTF8.self)
        p.waitUntilExit()
        if p.terminationStatus == 3 {
            status = "This export is still running. Wait for it to end, then try again."
            return
        }
        guard p.terminationStatus == 0 else {
            status = "Could not look for the saved parts. The export was kept in the list."
            return
        }
        let path = text.trimmingCharacters(in:.whitespacesAndNewlines)
        let work = URL(fileURLWithPath:path), name = work.lastPathComponent
        record(job,finished:true)
        guard path.hasPrefix("/"), name.hasPrefix(".enhance-"), name.hasSuffix(".work") else {
            // Parts made before 1.8.3 can't be matched once their source has changed
            let others = unfinished.contains { URL(fileURLWithPath:$0.destination).deletingLastPathComponent().path == folder.path }
            let left = !others && (try? FileManager.default.contentsOfDirectory(atPath:folder.path))?
                .contains { $0.hasPrefix(".enhance-") && $0.hasSuffix(".work") } == true
            status = left ? "Export forgotten. Its folder still has hidden saved parts that couldn't be matched to it."
                          : "Export forgotten. No saved parts were found."
            return
        }
        do {
            try FileManager.default.trashItem(at:work,resultingItemURL:nil)
            status = "Export forgotten. Its saved parts are in the Trash."
        } catch {
            status = "Export forgotten. Its saved parts are still in " + path
        }
    }
    func adopt(_ job: PendingExport) {
        preview = job.preview; faces = job.faces; stabilize = job.stabilize
        evidence = job.evidence; start = job.start; duration = job.duration
        size = job.size; fps = job.fps; cleanup = job.cleanup; shadows = job.shadows
        audio = job.audio; model = job.model
        advanced = job.advanced ?? AdvancedOptions()
    }
    func restore(_ job: PendingExport) {
        guard !running else { return }
        let url = URL(fileURLWithPath:job.input)
        guard FileManager.default.isReadableFile(atPath:url.path) else {
            status = "Source unavailable. Reconnect the drive or restore the original file."
            return
        }
        load(url)
        adopt(job)
        output = URL(fileURLWithPath:job.destination)
        if !alreadyFinished(job) { status = "Settings restored. Resume to reuse verified parts." }
    }
    // The app can be closed between the engine saving the movie and saying so
    func alreadyFinished(_ job: PendingExport) -> Bool {
        let made = URL(fileURLWithPath:job.destination)
        let report = made.deletingPathExtension().appendingPathExtension("summary.txt")
        guard unfinished.contains(job),
              [made,report].allSatisfy({ FileManager.default.fileExists(atPath:$0.path) }) else { return false }
        record(job,finished:true)
        completed(job,at:made)
        status = "Already finished • " + made.lastPathComponent
        return true
    }
    var canResume: Bool {
        guard let job = PendingExport(self) else { return false }
        return unfinished.contains(job)
    }
    static var engine = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("video-enhance/enhance.sh")
    var task: Process?
    var testing = false
    var format: String { advanced.prores == true && !evidence ? "mov" : "mp4" }
    var destination: URL? {
        guard let input = source else { return nil }
        let stem = input.deletingPathExtension().lastPathComponent
        guard let output else {
            return input.deletingLastPathComponent().appendingPathComponent(stem + (preview ? "_preview." : "_enhanced.") + format)
        }
        // A name chosen before ProRes was switched on or off keeps everything but its ending
        let ending = output.pathExtension.lowercased()
        return ending != format && (ending == "mov" || format == "mov")
            ? output.deletingPathExtension().appendingPathExtension(format) : output
    }
    // Pick a free path explicitly. A separate report can survive a moved
    // movie, and pending exports may not have published either file yet.
    func chooseNextName() {
        guard !running, let src = source, let dst = destination else { return }
        let folder = dst.deletingLastPathComponent()
        let stem = src.deletingPathExtension().lastPathComponent + (preview ? "_preview" : "_enhanced")
        let pending = Set((unfinished + exports.waiting.map { $0.job }).map { $0.destination.lowercased() })
        let fm = FileManager.default
        for n in 1...1000 {
            let base = folder.appendingPathComponent(stem + (n == 1 ? "" : "_"+String(n)))
            let url = base.appendingPathExtension(format)
            if url == dst || pending.contains(url.path.lowercased()) { continue }
            let report = base.appendingPathExtension("summary.txt")
            if [url,report].contains(where: { fm.fileExists(atPath:$0.path)
                || (try? fm.destinationOfSymbolicLink(atPath:$0.path)) != nil }) { continue }
            output = url
            status = "Ready"
            return
        }
        status = "Could not find an unused name. Choose Save As."
    }

    func completed(_ job: PendingExport, at url:URL) {
        let offset = job.preview ? (Double(job.start) ?? 0) : 0
        let length = job.preview ? (Double(job.duration) ?? .infinity) : .infinity
        let slow = job.evidence ? 1 : Double(job.advanced?.slow ?? 1)
        previousPreview = nil
        if job.preview {
            if let last = lastPreview, last.start == offset, last.duration == length * slow, resultSlow == slow, last.url != url {
                previousPreview = last.url
            }
            lastPreview = (url,offset,length * slow)
        }
        resultOffset = offset
        resultLength = length * slow
        resultSlow = slow
        reviewNotes = ReviewNote.from(log)
        result = url
        show(url)
    }

    func openReport() {
        guard let result else { return }
        let report = result.deletingPathExtension().appendingPathExtension("summary.txt")
        guard FileManager.default.isReadableFile(atPath:report.path), NSWorkspace.shared.open(report) else {
            status = "Could not open the report. Check its location next to the result."
            return
        }
    }

    func review(_ note:ReviewNote) {
        guard !running, let result, let seconds = note.seconds,
              reviewNotes.contains(where:{ $0.id == note.id }) else { return }
        guard FileManager.default.isReadableFile(atPath:result.path) else {
            status = "Result unavailable. Check its location or reconnect the drive."
            return
        }
        player.pause()
        if (player.currentItem?.asset as? AVURLAsset)?.url != result {
            let muted = player.isMuted, volume = player.volume
            show(result)
            player.isMuted = muted
            player.volume = volume
        }
        // Report times are relative to the output, including preview clips.
        player.seek(to:CMTime(seconds:seconds,preferredTimescale:60000),
                    toleranceBefore:.zero,toleranceAfter:.zero)
        status = note.text
    }

    func comparePreviews() {
        guard !running, let first = previousPreview, let second = result else { return }
        guard FileManager.default.isReadableFile(atPath:first.path) else {
            status = "The earlier preview is unavailable. Check its location."
            return
        }
        player.pause()
        let playing = (player.currentItem?.asset as? AVURLAsset)?.url
        let now = player.currentTime().seconds
        let relative = playing == source ? (now - resultOffset) * resultSlow : now
        comparison = ComparisonRequest(source:first,result:second,offset:0,playing:second,
                                       time:relative,length:resultLength,previews:true)
    }

    // Local movies. Check again at drop time in case an export started.
    func droppedMovies(_ board: NSPasteboard) -> [URL] {
        guard let items = board.pasteboardItems, !items.isEmpty, !listLocked || (!running && items.count == 1) else { return [] }
        let other = ["mkv","avi","vob","mts","m2ts","ts","wmv","flv","webm","y4m","mpg","3gp","mxf","dv","m2v","ogv","asf",
                     "mod","tod","m2t","vro","divx","dav","gif"]
        return items.compactMap { item in
            guard let path = item.string(forType:.fileURL), let url = URL(string:path)?.standardizedFileURL, url.isFileURL,
                  (try? url.resourceValues(forKeys:[.isRegularFileKey]).isRegularFile) == true,
                  FileManager.default.isReadableFile(atPath:url.path) else { return nil }
            let type = UTType(filenameExtension:url.pathExtension)
            return type?.conforms(to:.movie) == true || type?.conforms(to:.video) == true ||
                other.contains(url.pathExtension.lowercased()) ? url : nil
        }
    }
    // One video opens. Several, or any during an export, wait in the queue with the settings shown.
    func acceptDrop(_ board: NSPasteboard) -> Bool {
        let urls = droppedMovies(board)
        guard let first = urls.first else { return false }
        if urls.count == 1 && !running { load(first) } else { enqueue(urls) }
        return true
    }
    func show(_ url: URL) {
        player.pause()
        player = AVPlayer(url:url)
    }
    // Freeze the excerpt boundaries when an export finishes. Editing preview
    // controls afterwards must not move the comparison to a different scene.
    var resultOffset = 0.0
    var resultLength = Double.infinity      // in the result's own time
    var resultSlow = 1.0                    // slow motion: how much longer the result lasts
    func compare(_ url: URL) {
        guard let result, let src = source,
              let current = (player.currentItem?.asset as? AVURLAsset)?.url,
              current != url else { return }
        let position = player.currentTime().seconds
        let now = position.isFinite ? position : 0
        let relative = current == src ? (now - resultOffset) * resultSlow : now
        let target = url == result ? (relative >= resultLength ? 0 : max(0,relative)) : relative / resultSlow + resultOffset
        let playing = player.rate > 0
        let muted = player.isMuted, volume = player.volume
        show(url)
        player.isMuted = muted
        player.volume = volume
        player.seek(to:CMTime(seconds:max(target,0),preferredTimescale:60000),
                    toleranceBefore:.zero,toleranceAfter:.zero)
        if playing { player.play() }
    }
    func inspectFrames() {
        guard !running, let source, let result else { return }
        player.pause()
        comparison = ComparisonRequest(source:source,result:result,offset:resultOffset,
                                       playing:(player.currentItem?.asset as? AVURLAsset)?.url,
                                       time:player.currentTime().seconds,length:resultLength,slow:resultSlow)
    }

    func setPreviewStart() {
        let seconds = player.currentTime().seconds
        guard seconds.isFinite else { status = "Wait for the movie to load."; return }
        let current = (player.currentItem?.asset as? AVURLAsset)?.url
        let inSource = result != nil && current == result ? seconds / resultSlow + resultOffset : seconds
        start = String(format:"%.3f",locale:Locale(identifier:"en_US_POSIX"),max(0,inSource))
    }
    func load(_ url: URL) {
        guard !running, url.isFileURL else { return }
        previousPreview = nil; lastPreview = nil; reviewNotes = []
        source = url; output = nil; result = nil; log = ""; progress = nil; start = "0"
        show(url)
        resetEstimate(); timeLeft = ""; part = ""
        status = "Ready"
        Task { @MainActor [weak self] in
            let plays = try? await AVURLAsset(url:url).load(.isPlayable)
            guard let self, plays != true, self.source == url, self.status == "Ready" else { return }
            self.status = "This Mac can't play this format here, but it can still be enhanced."
        }
    }
    // Return to the empty window. Movies, reports and saved progress stay on disk.
    func closeVideo() {
        guard !running, source != nil else { return }
        player.pause()
        player = AVPlayer()
        previousPreview = nil; lastPreview = nil; reviewNotes = []; comparison = nil
        source = nil; output = nil; result = nil; log = ""; progress = nil; stageProgress = nil
        resultOffset = 0; resultLength = .infinity; resultSlow = 1
        resetEstimate(); timeLeft = ""; part = ""; start = "0"
        status = "Choose a video to begin"
    }
    func choose() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.movie, .video, .data]
        if panel.runModal() == .OK, let url = panel.url { load(url) }
    }
    func saveAs() {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [format == "mov" ? .quickTimeMovie : .mpeg4Movie]
        panel.nameFieldStringValue = destination?.lastPathComponent ?? "Enhanced." + format
        if panel.runModal() == .OK, let url = panel.url {
            output = url
            status = FileManager.default.fileExists(atPath:url.path) ?
                "That file already exists and won't be replaced. Choose New Name or Save As." : "Ready"
        }
    }
    func arguments(_ input: URL, _ dest: URL) -> [String] {
        PendingExport(self,input,dest).command
    }
    func editAdvanced() {
        guard !running else { return }
        draft = advanced
        showAdvanced = true
    }
    func applyAdvanced() {
        advanced = draft
        showAdvanced = false
    }
    // An individual cleanup pass can take minutes before the first complete
    // part. Keep stage progress separate from verified whole-part progress.
    func updateStage(_ line:String) {
        let labels = [("combining: frame ","Combining frames"), ("clean-up: frame ","Cleanup"), ("upscaler: frame ","Upscaling"),
                      ("video upscaler: frame ","Upscaling"), ("motion: frame ","Making in-between frames"),
                      ("faces: looking for faces ","Finding faces"), ("faces: frame ","Repairing faces")]
        for (prefix, title) in labels where line.hasPrefix(prefix) {
            let numbers = line.dropFirst(prefix.count).prefix { $0.isNumber || $0 == "/" }.split(separator:"/")
            guard numbers.count == 2, let done = Double(numbers[0]), let count = Double(numbers[1]),
                  count > 0, done <= count else { return }
            stageTitle = title
            stageProgress = done / count
            return
        }
        if line.hasPrefix("part ") || line.contains(" in step 2") || line.hasPrefix("Step ") ||
            line.contains("frames (mps)") || line.contains("frames (cpu)") || line.hasPrefix("faces: repaired") {
            stageProgress = nil
        }
    }
    func receive(_ line: String) {
        if line.isEmpty { return }
        let hint = "Suggestion · "
        if line.hasPrefix(hint) {
            let text = String(line.dropFirst(hint.count)).trimmingCharacters(in:.whitespacesAndNewlines)
            if !text.isEmpty && text.count <= 250 && estimateHints.count < 3 && !estimateHints.contains(text) {
                estimateHints.append(text)
            }
            return
        }
        // Only the newest frame counter stays, so the plan and warnings aren't pushed out
        let counter = line.contains(": frame ") || line.hasPrefix("faces: looking for faces ")
        if counter && lastWasCounter, let end = log.dropLast().lastIndex(of:"\n") {
            log = String(log[...end])
        } else if counter && lastWasCounter { log = "" }
        lastWasCounter = counter
        log = String((log + line + "\n").suffix(24000))
        if line.hasPrefix("❌") {
            errorMessage = line; wantsAdvice = true
            if line.contains("[Errno 13]"), let folder = destination?.deletingLastPathComponent().path, line.contains("'" + folder) {
                errorMessage = "Can't save in this folder. Choose Save As."; wantsAdvice = false
            }
        } else if wantsAdvice {
            if !line.hasPrefix("Details in") && !line.contains("--") { errorMessage += " " + line }
            wantsAdvice = false
        }
        if line.hasPrefix("Estimated total") { estimate = line }
        if line.hasPrefix("Estimated peak disk") { disk = line }
        if !stopped {
            updateStage(line)
            if line.hasPrefix("part ") { part = line.capitalized }
            if let token = line.components(separatedBy:" · ").last, token.contains("left in this step") {
                timeLeft = token.replacingOccurrences(of:"left in this step",with:"left in frame processing")
            }
            if line.contains("Step 3") || line.contains("Step 4") { part = ""; timeLeft = "" }
            if line.contains("looking for faces") || line.contains("Checking the full export") || line.contains("Step ") || line.contains("frames (") || line.contains("frame ") || line.contains("part ") || line.contains("Estimated total") || line.contains("Measuring") {
                status = line
            }
            if let r = line.range(of: #"[0-9]+(?=% of frames|%\) in step 2)"#, options:.regularExpression),
               let pct = Double(line[r]) { progress = pct / 100 }
            if line.contains("Step 3") { progress = nil }
        }
    }
    func stop() {
        guard let p = task, p.isRunning else { return }
        let pid = p.processIdentifier, group = pid > 1 && getpgid(pid) == pid
        if stuck {
            kill(group ? -pid : pid, SIGKILL)
            return
        }
        stopped = true; status = "Stopping safely…"
        if group { kill(-pid, SIGINT) } else { p.interrupt() }
        DispatchQueue.main.asyncAfter(deadline:.now() + stopPatience) { [weak self] in
            guard let self, self.task === p, p.isRunning else { return }
            self.stuck = true
            self.status = "Still stopping. Force Stop ends it now. Finished parts are kept."
        }
    }
    func run() { launch(planOnly:false) }
    func analyze() { launch(planOnly:true) }
    func launch(planOnly:Bool, queued:Bool = false) {
        guard !running, let input = source, let dest = destination,
              let job = PendingExport(self) else { return }
        let report = dest.deletingPathExtension().appendingPathExtension("summary.txt")
        if !planOnly && !testing && !queued && alreadyFinished(job) { return }
        if !planOnly && [dest,report].contains(where: { FileManager.default.fileExists(atPath:$0.path) }) {
            status = "Output or report exists. Choose New Name or Save As."
            if testing { exit(3) }
            return
        }
        if !planOnly, let entry = exports.waiting.first(where:{ $0.job == job }), !entry.available {
            status = "Queued source changed. Check the file and remove the old queue entry first."
            return
        }
        if !planOnly && (unfinished + exports.waiting.map { $0.job }).contains(where:{
            $0.destination.caseInsensitiveCompare(job.destination) == .orderedSame && $0 != job
        }) {
            status = "An unfinished or queued job uses this name. Restore its settings or choose New Name."
            if testing { exit(3) }
            return
        }
        if preview {
            guard let offset = Double(start), let length = Double(duration),
                  offset.isFinite, offset >= 0, length.isFinite, length > 0 else {
                status = "Enter a nonnegative start and positive length in seconds."
                return
            }
        }
        player.pause(); log = ""; wantsAdvice = false; lastWasCounter = false; progress = nil; stageProgress = nil; stopped = false; stuck = false
        part = ""; timeLeft = ""; resetEstimate(); errorMessage = ""
        if !planOnly && result != nil { compare(input) }
        let p = Process(), pipe = Pipe()
        p.executableURL = Studio.engine
        p.arguments = (planOnly ? ["--dry-run"] : []) + arguments(input,dest)
        p.standardInput = FileHandle.nullDevice
        p.standardOutput = pipe; p.standardError = pipe
        do { try p.run() } catch {
            status = error.localizedDescription
            if testing { exit(2) }
            return
        }
        task = p; running = true
        if !planOnly { record(job,finished:false) }
        status = planOnly ? "Estimating time and storage…" : "Starting…"
        DispatchQueue.global(qos:.userInitiated).async {
            var bytes = Data()
            func emit() {
                let line = String(decoding: bytes, as: UTF8.self).trimmingCharacters(in:.whitespacesAndNewlines)
                bytes.removeAll(keepingCapacity:true)
                DispatchQueue.main.async { self.receive(line) }
            }
            while true {
                let data = pipe.fileHandleForReading.availableData
                if data.isEmpty { break }
                for byte in data {
                    if byte == 10 || byte == 13 { emit() } else { bytes.append(byte) }
                }
            }
            emit()
            p.waitUntilExit()
            DispatchQueue.main.async {
                self.running = false; self.task = nil; self.progress = nil; self.stageProgress = nil
                self.stuck = false
                if planOnly && p.terminationStatus == 0 {
                    self.finishEstimate(job)
                    self.status = "Estimate ready. No export was created."
                    self.details = true
                } else if !planOnly && p.terminationStatus == 0 && FileManager.default.fileExists(atPath:dest.path) {
                    self.record(job,finished:true)
                    self.completed(job,at:dest)
                    self.status = "Saved • " + dest.lastPathComponent
                    self.savedExport(job,advance:queued && !self.stopped)
                } else {
                    if self.stopped {
                        self.status = planOnly ? "Estimate stopped." : "Stopped. Resume to reuse verified parts."
                    } else {
                        self.status = self.errorMessage.isEmpty ? "Could not finish. See Activity for details." : self.errorMessage
                        if queued { self.failedInQueue(job,self.status) }
                    }
                }
                self.whenStopped?()
                // The Dock icon bounces once if another app is in front
                if !self.running && !self.stopped && !self.testing && !planOnly { NSApp.requestUserAttention(.informationalRequest) }
                if self.testing {
                    print(self.log)
                    if self.result != nil {
                        print("Review times", self.reviewNotes.compactMap { $0.seconds })
                    }
                    if self.stopped && self.result == nil { exit(4) }
                    if planOnly {
                        for hint in self.suggestions { print("Suggestion · " + hint) }
                        exit(p.terminationStatus)
                    }
                    exit(self.result == nil ? 1 : 0)
                }
            }
        }
    }
}

// Register both the empty window and the AVKit surface that covers it after loading.
final class MovieHost: NSHostingView<Workspace> {
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        rootView.studio.droppedMovies(sender.draggingPasteboard).isEmpty ? [] : .copy
    }
    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation { draggingEntered(sender) }
    override func prepareForDragOperation(_ sender: NSDraggingInfo) -> Bool {
        !draggingEntered(sender).isEmpty
    }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        rootView.studio.acceptDrop(sender.draggingPasteboard)
    }
}

final class DropPlayer: AVPlayerView {
    weak var studio: Studio?
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        studio?.droppedMovies(sender.draggingPasteboard).isEmpty == false ? .copy : []
    }
    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation { draggingEntered(sender) }
    override func prepareForDragOperation(_ sender: NSDraggingInfo) -> Bool {
        !draggingEntered(sender).isEmpty
    }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        studio?.acceptDrop(sender.draggingPasteboard) ?? false
    }
}

struct CompareButton: NSViewRepresentable {
    let title: String
    let selected: Bool
    let action: () -> Void
    final class Target: NSObject {
        var action: (() -> Void)?
        @objc func selectMovie() { action?() }
    }
    func makeCoordinator() -> Target { Target() }
    func makeNSView(context: Context) -> NSButton {
        NSButton(title:title, target:context.coordinator, action:#selector(Target.selectMovie))
    }
    func updateNSView(_ button: NSButton, context: Context) {
        context.coordinator.action = action
        button.bezelStyle = .rounded
        button.bezelColor = selected ? .controlAccentColor : nil
        button.image = NSImage(systemSymbolName:selected ? "checkmark.circle.fill" : "circle", accessibilityDescription:nil)
        button.imagePosition = .imageLeading
        button.setAccessibilityValue(selected ? "Selected" : "Not selected")
    }
}

// One short line on what a control does, and one on what to watch out for.
extension View {
    func tip(_ text:String, warning:String? = nil) -> some View {
        contentShape(Rectangle()).help(text + (warning.map { "\n⚠︎ " + $0 } ?? ""))
    }
}

struct MovieView: NSViewRepresentable {
    let studio: Studio
    let player: AVPlayer
    func makeNSView(context: Context) -> AVPlayerView {
        let view = DropPlayer()
        view.studio = studio
        view.registerForDraggedTypes([.fileURL])
        view.controlsStyle = .floating
        return view
    }
    func updateNSView(_ view: AVPlayerView, context: Context) {
        if view.player !== player { view.player = player }
    }
}

struct AdvancedSettings: View {
    @ObservedObject var studio: Studio

    func control(_ title:String, _ value:Binding<Double>, max:Double = 100, step:Double = 5,
                 tip:String, warning:String? = nil) -> some View {
        HStack {
            Text(title).frame(width:114,alignment:.leading)
            Slider(value:value,in:0...max,step:step).accessibilityLabel(title)
            Text(String(Int(value.wrappedValue.rounded())) + (max == 100 ? "%" : ""))
                .monospacedDigit().frame(width:48,alignment:.trailing)
        }.tip(tip,warning:warning)
    }

    var body: some View {
        VStack(alignment:.leading, spacing:14) {
            Text("Advanced settings").font(.title2.bold())
            if studio.evidence {
                Toggle("Export 10-bit HEVC", isOn: Binding(
                    get: { studio.draft.hevc10 == true },
                    set: { studio.draft.hevc10 = $0 ? true : nil }))
                    .tip("Smoother colour gradients.",warning:"Slower, and some players cannot open it.")
                Text("Keeps finer gradients from 10-bit sources. HDR is converted to SDR. HEVC can take longer and requires a compatible player.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
            } else {
                control("AI detail", $studio.draft.aiDetail,
                        tip:"How much AI detail is added. Lower stays closer to the original.").disabled(studio.model == "lanczos")
                control("Face fidelity", $studio.draft.fidelity,
                        tip:"Higher keeps faces closer to the original.",
                        warning:"Low values can change how a person looks.").disabled(!studio.faces)
                Text(studio.faces ? "Higher fidelity keeps repaired faces closer to the original." :
                    "Turn on Repair faces to adjust fidelity.").font(.callout).foregroundStyle(.secondary)
                control("Sharpening", $studio.draft.sharpening,
                        tip:"Makes edges crisper. At 30, video that is already sharp is left alone.",warning:"Too much adds halos and noise.")
                control("Film grain", $studio.draft.filmGrain, max:10, step:1,
                        tip:"Adds light texture to very smooth pictures.")
                Toggle("Disable automatic color and brightness changes",isOn:$studio.draft.originalColor)
                    .tip("Keeps the original look.",warning:"Dark areas stay dark.")
                Toggle("Softer colors",isOn:Binding(
                    get:{ studio.draft.softer == true && !studio.draft.originalColor },
                    set:{ studio.draft.softer = $0 ? true : nil }))
                    .tip("For night video where faces come out too orange.",warning:"Other colors get weaker too.")
                    .disabled(studio.draft.originalColor)
                Toggle("Force the 4× AI model for Automatic or Photo detail",isOn:$studio.draft.force4x)
                    .tip("Uses the larger upscaler.",warning:"Much slower, often with little gain.")
                    .disabled(!["auto","real"].contains(studio.model))
                Text("The 4× model can take much longer. Try a short preview first.")
                    .font(.callout).foregroundStyle(.secondary)
            }
            Divider()
            if !studio.evidence {
                Toggle("Save as ProRes for editing",isOn:Binding(
                    get:{ studio.draft.prores == true },
                    set:{ studio.draft.prores = $0 ? true : nil }))
                    .tip("Best for Final Cut and other editing apps.",warning:"Files are often 10 to 30 times larger.")
            }
            Picker("Video quality",selection:$studio.draft.crf) {
                Text("Higher · larger file").tag(14)
                Text("Standard · default").tag(17)
                Text("Smaller file").tag(20)
            }.tip("Higher keeps more detail and makes a larger file.")
                .disabled(studio.draft.prores == true && !studio.evidence)
            Picker("Part length",selection:$studio.draft.partSeconds) {
                ForEach([2,4,10,20],id:\.self) { n in Text(n == 10 ? "10 seconds · default" : "\(n) seconds") }
            }.tip("How often progress is saved. Shorter loses less if interrupted.",
                  warning:"Changing it restarts an unfinished export.")
            Text("Shorter parts use less temporary space and save progress more often. Changing settings can start a new job.")
                .foregroundStyle(.secondary).font(.callout).fixedSize(horizontal:false,vertical:true)
            HStack {
                Button("Reset to Defaults") {
                    let faster = studio.draft.faster, combine = studio.draft.combine, slow = studio.draft.slow
                    studio.draft = AdvancedOptions()
                    studio.draft.faster = faster; studio.draft.combine = combine; studio.draft.slow = slow
                }
                    .tip("Return these settings to normal.")
                Spacer()
                Button("Cancel") { studio.showAdvanced = false }.keyboardShortcut(.cancelAction).tip("Close without changing anything.")
                Button("Apply", action:studio.applyAdvanced).keyboardShortcut(.defaultAction).tip("Use these settings for the next export.")
            }
        }.padding(24).frame(width:510)
    }
}

struct Workspace: View {
    @ObservedObject var studio: Studio

    private var showingResult: Bool {
        guard let result = studio.result else { return false }
        return (studio.player.currentItem?.asset as? AVURLAsset)?.url == result
    }

    private var viewing: URL? {
        showingResult ? studio.result : studio.source
    }

    private var toolbar: some View {
        HStack(spacing:12) {
            Image(systemName:"film.stack.fill").font(.title2).foregroundStyle(Color.accentColor)
            VStack(alignment:.leading, spacing:2) {
                Text(viewing?.lastPathComponent ?? "Video Enhance")
                    .font(.headline).lineLimit(1).truncationMode(.middle)
                    .help(viewing?.path ?? "")
                Text(studio.source == nil ? "Processed locally on this Mac" :
                     showingResult ? "Viewing result" : "Viewing original")
                    .foregroundStyle(.secondary).font(.callout)
            }
            Spacer()
            if !studio.unfinished.isEmpty {
                Menu("Unfinished") {
                    ForEach(studio.unfinished) { job in
                        Menu(job.label + " · " + job.size + "p") {
                            Text(job.destination)
                            Button("Restore Settings") { studio.restore(job) }
                            Button("Forget Export") { studio.forget(job) }
                        }
                    }
                }.fixedSize().disabled(studio.running)
                    .tip("Continue a stopped export where it left off.")
            }

            if studio.previousPreview != nil {
                Button("Compare Previews",action:studio.comparePreviews)
                    .help("Compare your last two previews of the same moment.").disabled(studio.running)
            }
            PresetMenu(studio:studio)
            if studio.source != nil {
                Button("Close Video",action:studio.closeVideo)
                    .help("Clear the window. Your files are kept.")
                    .keyboardShortcut("w").disabled(studio.running)
            }
            Button(action:studio.choose) { Label("Open Video…",systemImage:"folder") }
                .tip("Choose a video, or drag one into the window. Several at once go to the queue.")
                .keyboardShortcut("o").disabled(studio.running)
        }.padding(.horizontal,20).padding(.vertical,12)
    }

    private var viewer: some View {
        VStack(spacing:14) {
            ZStack {
                if studio.source != nil {
                    Color.black
                    MovieView(studio:studio,player:studio.player)
                } else {
                    LinearGradient(colors:[Color(red:0.10,green:0.17,blue:0.22),
                                           Color(red:0.055,green:0.075,blue:0.12)],
                                   startPoint:.topLeading,endPoint:.bottomTrailing)
                    RoundedRectangle(cornerRadius:10)
                        .strokeBorder(.white.opacity(0.22), style:StrokeStyle(lineWidth:1,dash:[6,5]))
                        .padding(14)
                    VStack(spacing:10) {
                        Image(systemName:"film.stack").font(.system(size:52,weight:.light)).foregroundStyle(.mint)
                        Text("Drop a video here").font(.title2.weight(.semibold)).foregroundStyle(.white)
                        Text("Try a short preview before exporting the whole video.")
                            .foregroundStyle(.white.opacity(0.78)).multilineTextAlignment(.center)
                        Button(action:studio.choose) {
                            Label("Choose Video…",systemImage:"folder")
                                .font(.body.weight(.semibold)).padding(.horizontal,16).padding(.vertical,9)
                                .foregroundStyle(Color(red:0.05,green:0.13,blue:0.18))
                                .background(Color.mint,in:Capsule())
                        }.buttonStyle(.plain).padding(.top,8).tip("Pick a video on your Mac. The original is never changed.")
                    }.padding(28)
                }
            }.clipShape(RoundedRectangle(cornerRadius:12))
            if let url = studio.result {
                HStack {
                    CompareButton(title:"Original",selected:!showingResult) {
                        if let src = studio.source { studio.compare(src) }
                    }.fixedSize().help("Show the original video.")
                    CompareButton(title:"Result",selected:showingResult) { studio.compare(url) }.fixedSize()
                        .help("Show the enhanced video.")
                    Button(action:studio.inspectFrames) {
                        Label("Compare",systemImage:"rectangle.split.2x1")
                    }.help("See both versions of this frame side by side.").disabled(studio.running)
                    Spacer()
                    if studio.reviewNotes.isEmpty {
                        Button("Report",action:studio.openReport).tip("Open the quality checks for this export.")
                    } else {
                        Menu {
                            ForEach(studio.reviewNotes) { note in
                                if note.seconds != nil {
                                    Button(note.label) { studio.review(note) }
                                } else {
                                    Text(note.text)
                                }
                            }
                            Divider()
                            Button("Open Report…",action:studio.openReport)
                        } label: {
                            Label("Review (\(studio.reviewNotes.count))",systemImage:"exclamationmark.triangle")
                        }.fixedSize().disabled(studio.running).help("Jump to moments worth checking.")
                    }
                    Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                        .tip("Find the finished file on your Mac.")
                }
            }
            HStack(spacing:10) {
                Image(systemName:"folder").foregroundStyle(.secondary)
                VStack(alignment:.leading,spacing:2) {
                    Text("Save to").font(.caption).foregroundStyle(.secondary)
                    Text(studio.destination?.path ?? "Same folder as the original video")
                        .lineLimit(1).truncationMode(.middle).help(studio.destination?.path ?? "")
                }
                Spacer()
                Button("New Name",action:studio.chooseNextName)
                    .help("Pick an unused file name, so nothing is replaced.")
                    .disabled(studio.running || studio.source == nil)
                Button("Save As…",action:studio.saveAs).tip("Choose the folder and file name.").disabled(studio.running || studio.source == nil)
            }
        }.padding(20)
    }

    private static let column = 136.0
    // Every row is one height, with its control against the same right edge.
    private func setting<Control:View>(_ title:String, @ViewBuilder control:() -> Control) -> some View {
        HStack(spacing:8) {
            Text(title)
            Spacer(minLength:0)
            control().frame(width:Self.column, alignment:.trailing)
        }.frame(minHeight:24)
    }
    private func seconds(_ title:String, _ value:Binding<String>) -> some View {
        HStack(spacing:6) {
            TextField(title,text:value).labelsHidden().textFieldStyle(.roundedBorder)
                .multilineTextAlignment(.trailing).monospacedDigit()
                .accessibilityLabel(title + " in seconds")
            Text("sec").foregroundStyle(.secondary)
        }
    }
    private func option(_ title:String, _ value:Binding<Bool>) -> some View {
        setting(title) {
            Toggle(title,isOn:value).labelsHidden().toggleStyle(.switch).controlSize(.small)
        }
    }
    private func note(_ text:String) -> some View {
        Text(text).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
    }

    private var inspector: some View {
        VStack(alignment:.leading,spacing:12) {
            Picker("Export",selection:Binding(get:{ studio.preview }, set:{ value in
                if studio.preview != value { studio.preview = value; studio.output = nil }
            })) {
                Text("Preview").tag(true)
                Text("Full video").tag(false)
            }.pickerStyle(.segmented).labelsHidden().controlSize(.large).buttonSizing(.flexible)
                .tip("Preview makes a short sample. Full video exports everything.",
                     warning:"Full video can take hours.")
            ScrollView {
                VStack(alignment:.leading,spacing:6) {
                    if studio.preview {
                        HStack(spacing:8) {
                            HStack { Text("Start"); Spacer(minLength:0) }.tip("Where the preview begins.")
                            Button(action:studio.setPreviewStart) { Image(systemName:"scope") }
                                .buttonStyle(.borderless).disabled(studio.source == nil)
                                .help("Use the current player position.")
                                .accessibilityLabel("Start at playhead")
                            seconds("Start",$studio.start).frame(width:Self.column).tip("Where the preview begins.")
                        }.frame(minHeight:24)
                        setting("Length") { seconds("Length",$studio.duration) }
                            .tip("How long the preview lasts. Shorter is faster.")
                        Divider().padding(.vertical,3)
                    }
                    Text("Output").font(.headline)
                    setting("Resolution") {
                        Picker("Resolution",selection:$studio.size) {
                            ForEach(["720","1080","1440","2160"],id:\.self) { Text($0+"p") }
                        }.labelsHidden().buttonSizing(.flexible)
                    }
                        .tip("Size of the finished video. Never smaller than the original.",
                             warning:"Larger sizes take longer and need more space.")
                    setting("Frame rate") {
                        Picker("Frame rate",selection:$studio.fps) {
                            Text("Automatic").tag("auto")
                            Text("Keep original").tag("keep")
                            ForEach(["24","25","30","50","60"],id:\.self) { Text($0+" fps") }
                        }.labelsHidden().buttonSizing(.flexible)
                    }
                        .tip("Automatic may add in-between frames for smoother motion. Never lowered.",
                             warning:"Fast movement can look smeared.").disabled(studio.evidence)
                    setting("Speed") {
                        Picker("Speed",selection:Binding(get:{ studio.evidence ? 1 : studio.advanced.slow ?? 1 },
                                                         set:{ studio.advanced.slow = $0 > 1 ? $0 : nil })) {
                            Text("Normal").tag(1)
                            Text("Half").tag(2)
                            Text("Quarter").tag(4)
                        }.labelsHidden().buttonSizing(.flexible)
                    }
                        .tip("Slow motion. The sound slows down too.",
                             warning:"Fast movement can look smeared, least with 60 fps video.").disabled(studio.evidence)
                    setting("Audio") {
                        Picker("Audio",selection:$studio.audio) {
                            Text(studio.evidence ? "Original" : "Automatic").tag("auto")
                            Text("Keep original").tag("keep")
                            Text("Mute").tag("mute")
                        }.labelsHidden().buttonSizing(.flexible)
                    }
                        .tip("Automatic cleans noise and evens out the volume.")
                    Divider().padding(.vertical,3)
                    Text("Enhancement").font(.headline)
                    option("Evidence mode",$studio.evidence)
                        .tip("Plain copy with no AI, for footage used as proof.",
                             warning:"Turns off every enhancement.")
                    if studio.evidence {
                        note(studio.advanced.hevc10 == true
                             ? "10-bit HEVC · SDR · Original frame rate · AI off"
                             : "AI, stabilization and color adjustments are off. The export keeps the original frame rate.")
                    } else {
                        setting("Upscaling") {
                            Picker("Upscaling",selection:$studio.model) {
                                Text("Automatic").tag("auto")
                                Text("Photo detail").tag("real")
                                Text("Fast preview").tag("fast")
                                Text("Video model").tag("video")
                                Text("Animation").tag("anime")
                                Text("Rebuild").tag("rebuild")
                                Text("Resize only").tag("lanczos")
                            }.labelsHidden().buttonSizing(.flexible)
                        }
                            .tip(studio.model == "rebuild" ? "Redraws small, blurry or damaged video with a large AI."
                                     : "How a small video is enlarged. Resize only uses no AI.",
                                 warning:studio.model == "rebuild" ? "Slow. Invents detail, so faces and text can change."
                                     : "Video model is slow and can smear dark scenes.")
                        setting("Noise removal") {
                            Picker("Noise removal",selection:$studio.cleanup) {
                                Text("Automatic").tag("auto")
                                ForEach(["light","full","off"],id:\.self) { Text($0.capitalized) }
                            }.labelsHidden().buttonSizing(.flexible)
                        }
                            .tip("Cleans speckles, blocks and grain.",
                                 warning:"Full can soften fine texture.")
                        setting("Shadows") {
                            if studio.advanced.originalColor {
                                Text("Off in Advanced").foregroundStyle(.secondary)
                            } else {
                                Picker("Shadows",selection:$studio.shadows) {
                                    Text("Automatic").tag("auto")
                                    Text("Gentle").tag("gentle")
                                    Text("Strong").tag("strong")
                                    Text("Off").tag("off")
                                }.labelsHidden().buttonSizing(.flexible)
                            }
                        }
                            .tip("Brightens dark areas. In uneven light, Automatic does so only for people.",
                                 warning:"Strong can look flat and show more noise.")
                        option("Combine frames",Binding(get:{ studio.advanced.combine == true },
                                                        set:{ studio.advanced.combine = $0 ? true : nil }))
                            .tip("Finds real detail in nearby frames. Very grainy video gets it anyway.",
                                 warning:"Takes a little longer. No effect on clean or 4K video.")
                        option("Repair faces",$studio.faces)
                            .tip("Sharpens blurry faces with AI.",
                                 warning:"Can invent details and slightly change a face.")
                        option("Stabilize",$studio.stabilize)
                            .tip("Steadies shaky hand-held video.",
                                 warning:"Zooms in a little, which trims the edges.")
                        option("Faster",Binding(get:{ studio.advanced.faster == true },
                                                set:{ studio.advanced.faster = $0 ? true : nil }))
                            .tip("Best value: about the same quality in half the time or less.",
                                 warning:"Small details can differ.")
                    }
                }.padding(.horizontal,2).padding(.vertical,2)
            }
            Divider().padding(.horizontal,2)
            HStack {
                Button(action:studio.editAdvanced) { Label("Advanced…",systemImage:"slider.horizontal.3") }
                    .tip("Fine-tune detail, faces, sharpening and quality.")
                Spacer()
                if studio.advanced.customized {
                    Text("Custom settings").font(.caption).foregroundStyle(.secondary)
                }
            }.padding(.horizontal,2)
        }.padding(20).frame(width:336).background(.background).disabled(studio.running)
    }

    private var footer: some View {
        HStack(spacing:14) {
            VStack(alignment:.leading,spacing:5) {
                if studio.running && !studio.part.isEmpty {
                    HStack {
                        Text(studio.part).bold()
                        Spacer()
                        Text(studio.timeLeft).monospacedDigit().foregroundStyle(.secondary)
                    }
                    ProgressView(value:studio.progress ?? 0).accessibilityLabel("Completed parts")
                }
                if studio.running, let fraction = studio.stageProgress {
                    HStack(spacing:8) {
                        Text(studio.stageTitle)
                        ProgressView(value:fraction).frame(maxWidth:110).accessibilityLabel(studio.stageTitle)
                        Text(String(Int(100*fraction)) + "% of this part").monospacedDigit()
                    }.font(.callout).foregroundStyle(.secondary)
                } else {
                    if studio.status == "Ready" && studio.source != nil {
                        Label("\(studio.preview ? "Preview" : "Full video") · \(studio.size)p · \(studio.format == "mov" ? "ProRes" : "MP4")",
                              systemImage:"film")
                    } else {
                        Text(studio.status).lineLimit(2).textSelection(.enabled).help(studio.status)
                    }
                }
            }.frame(maxWidth:.infinity,alignment:.leading)
            Button("Queue (\(studio.exports.waiting.count))") { studio.showQueue = true }
                .help("Line up several videos to run one after another.")
            Button("Activity") { studio.details = true }.tip("See messages from the current export.")
            if studio.running {
                ProgressView().controlSize(.small)
                Button(studio.stuck ? "Force Stop" : "Stop",role:.destructive,action:studio.stop)
                    .tip("Stop safely. Finished parts are kept.").disabled(studio.stopped && !studio.stuck)
            } else {
                Button("Estimate",action:studio.analyze).tip("Check the time and space needed. Nothing is exported.").disabled(studio.source == nil)
                Button(studio.canResume ? "Resume" : (studio.preview ? "Create Preview" : "Enhance Video"),
                       action:studio.run)
                    .buttonStyle(.borderedProminent).controlSize(.large)
                    .keyboardShortcut(.defaultAction).disabled(studio.source == nil)
                    .tip("Start the export. Your original is never changed.")
            }
        }.padding(.horizontal,20).padding(.vertical,14).frame(minHeight:74)
    }

    var body: some View {
        VStack(spacing:0) {
            toolbar
            Divider()
            HStack(spacing:0) { viewer; Divider(); inspector }
            Divider()
            if !studio.saveWarning.isEmpty { Text(studio.saveWarning).foregroundStyle(.orange) }
            footer
        }.frame(minWidth:940,minHeight:730).background(Color(nsColor:.windowBackgroundColor))
        .sheet(isPresented:$studio.showQueue) { QueueSheet(studio:studio) }
        .sheet(isPresented:$studio.showPresets) { PresetSheet(studio:studio) }
        .sheet(item:$studio.comparison) { ComparisonSheet(request:$0) }
        .sheet(isPresented:$studio.showAdvanced) { AdvancedSettings(studio:studio) }
        .sheet(isPresented:$studio.details) {
            VStack {
                if !studio.estimate.isEmpty { Text(studio.estimate).bold() }
                if !studio.disk.isEmpty { Text(studio.disk).foregroundStyle(.secondary) }
                if !studio.suggestions.isEmpty {
                    GroupBox {
                        VStack(alignment:.leading, spacing:7) {
                            ForEach(studio.suggestions, id:\.self) { text in
                                Text(text).fixedSize(horizontal:false,vertical:true).textSelection(.enabled)
                            }
                        }.frame(maxWidth:.infinity,alignment:.leading).padding(6)
                    } label: {
                        Label("Suggestions for this video",systemImage:"lightbulb").font(.headline)
                    }
                }
                ScrollView { Text(studio.log.isEmpty ? "No activity yet" : studio.log).font(.system(.body,design:.monospaced)).textSelection(.enabled).frame(maxWidth:.infinity,alignment:.leading) }
                Button("Done") { studio.details = false }.keyboardShortcut(.defaultAction).tip("Close this window. The export keeps running.")
            }.padding().frame(width:720,height:480)
        }
    }
}

struct QueueSheet: View {
    @ObservedObject var studio:Studio
    @Environment(\.dismiss) private var dismiss
    // In steps: older Swift compilers gave up on this as one expression
    private func details(_ job:PendingExport) -> String {
        var parts:[String] = [URL(fileURLWithPath:job.input).lastPathComponent]
        parts.append(job.preview ? "Preview from \(job.start)s for \(job.duration)s" : "Full video")
        parts.append("\(job.size)p")
        if !job.evidence {
            if let slow = job.advanced?.slow { parts.append(slow == 2 ? "Half speed" : "Quarter speed") }
            if job.advanced?.prores == true { parts.append("ProRes") }
        }
        if job.evidence { parts.append(job.advanced?.hevc10 == true ? "HEVC 10-bit" : "Evidence") }
        return parts.joined(separator:" · ")
    }
    private func description(_ job:PendingExport) -> some View {
        VStack(alignment:.leading,spacing:3) {
            Text(job.label).fontWeight(.medium).lineLimit(1).truncationMode(.middle).help(job.destination)
            Text(details(job)).lineLimit(1).foregroundStyle(.secondary).help(job.input)
        }
    }
    var body:some View {
        VStack(alignment:.leading,spacing:12) {
            HStack {
                Text("Export queue").font(.title2.bold())
                Spacer()
                Button("Add current settings",action:studio.enqueue)
                    .tip("Add the open video with the settings you chose.")
                    .disabled(studio.running || studio.source == nil || studio.listLocked)
            }
            Text("Jobs run one at a time. A video that fails is skipped. Stop pauses the queue; Start queue continues it.")
                .foregroundStyle(.secondary)
            List {
                Section("Waiting and in progress") {
                    if studio.exports.waiting.isEmpty { Text("No queued videos").foregroundStyle(.secondary) }
                    ForEach(studio.exports.waiting) { entry in
                        HStack {
                            VStack(alignment:.leading,spacing:3) {
                                description(entry.job)
                                if let reason = studio.queueFailures[entry.id] {
                                    Text(reason).lineLimit(2).foregroundStyle(.orange).help(reason)
                                }
                            }
                            Spacer()
                            Button("Load") { studio.restore(entry.job); dismiss() }
                                .tip("Open this video with its saved settings.")
                            Button("Remove") { studio.removeQueued(entry) }.help("Take it off the list. Files are kept.")
                        }.disabled(studio.running)
                    }
                }
                Section("Recent exports") {
                    ForEach(studio.exports.recent) { job in
                        HStack {
                            description(job)
                            Spacer()
                            Button("Reuse settings") {
                                studio.restore(job)
                                if PendingExport(studio) == job { studio.chooseNextName() }
                                dismiss()
                            }.tip("Open this video again with the same settings and a new name.").disabled(studio.running)
                            Button("Show") { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath:job.destination)]) }
                                .tip("Find the finished file on your Mac.")
                        }
                    }
                    if !studio.exports.recent.isEmpty {
                        Button("Clear recent list",action:studio.clearRecent)
                            .tip("Empty this list. Your videos are kept.").disabled(studio.running)
                    }
                }
            }.buttonStyle(.bordered)
            Text(studio.saveWarning.isEmpty ? studio.status : studio.saveWarning).lineLimit(2)
            HStack {
                Button("Done") { dismiss() }.tip("Close this window. The queue is kept.")
                Spacer()
                Button("Start queue") { dismiss(); studio.startQueue() }
                    .buttonStyle(.borderedProminent)
                    .tip("Export every waiting video, one after another.")
                    .disabled(studio.running || studio.listLocked || studio.exports.waiting.isEmpty)
            }
        }.padding(20).frame(width:670,height:490)
    }
}

final class Delegate: NSObject, NSApplicationDelegate {
    let studio: Studio = {
        // Test invocations must never affect a user's recovery list.
        let args = CommandLine.arguments
        if args.dropFirst().first?.hasPrefix("--test-") == true {
            let path = ProcessInfo.processInfo.environment["ENHANCE_TEST_HISTORY"]
            return Studio(historyURL:path.map { URL(fileURLWithPath:$0) })
        }
        let folder = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Video Enhance")
        return Studio(historyURL:folder.appendingPathComponent("Unfinished.json"))
    }()
    let window = NSWindow(contentRect:NSRect(x:0,y:0,width:1060,height:720),
                          styleMask:[.titled,.closable,.miniaturizable,.resizable],
                          backing:.buffered, defer:false)
    func applicationShouldHandleReopen(_ sender:NSApplication, hasVisibleWindows flag:Bool) -> Bool {
        window.makeKeyAndOrderFront(nil)
        return true
    }
    func applicationDidFinishLaunching(_ notification: Notification) {
        UserDefaults.standard.register(defaults:["NSInitialToolTipDelay":400])
        let menu = NSMenu()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle:"Quit Video Enhance",action:#selector(NSApplication.terminate(_:)),keyEquivalent:"q")
        let appItem = NSMenuItem(); menu.addItem(appItem); appItem.submenu = appMenu
        let edit = NSMenu(title:"Edit")
        for (title,key,action) in [("Cut","x","cut:"),("Copy","c","copy:"),("Paste","v","paste:"),("Select All","a","selectAll:")] {
            edit.addItem(withTitle:title,action:Selector(action),keyEquivalent:key)
        }
        let editItem = NSMenuItem(); menu.addItem(editItem); editItem.submenu = edit
        NSApp.mainMenu = menu
        window.title = "Video Enhance"
        window.isReleasedWhenClosed = false
        let host = MovieHost(rootView: Workspace(studio:studio))
        host.registerForDraggedTypes([.fileURL])
        window.contentView = host
        window.setContentSize(NSSize(width:1060,height:770))
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps:true)
        let args = CommandLine.arguments
        guard let i = args.firstIndex(where: { ["--test-preview","--test-full","--test-stop","--test-estimate","--test-resume"].contains($0) }), args.count >= i+3 else { return }
        DispatchQueue.main.async {
            let s = self.studio
            s.testing = true
            if args[i] != "--test-resume" {
                s.load(URL(fileURLWithPath:args[i+1]))
                s.output = URL(fileURLWithPath:args[i+2])
                s.duration = "1"; s.size = "720"; s.fps = "keep"; s.cleanup = "light"
                s.preview = args[i] == "--test-preview"
            }
            if args[i] == "--test-resume" {
                guard let job = s.unfinished.first(where: { $0.destination == args[i+2] }) else { exit(5) }
                s.restore(job)
                guard s.canResume && s.source?.path == args[i+1] else { exit(6) }
            }
            if args[i] == "--test-estimate" { s.analyze() } else { s.run() }
            DispatchQueue.main.asyncAfter(deadline:.now()+1) {
                print("Visible windows", NSApp.windows.filter { $0.isVisible }.count)
            }
            if args[i] == "--test-stop" {
                DispatchQueue.main.asyncAfter(deadline:.now()+6) { s.stop() }
            }
        }
    }
    func applicationShouldTerminate(_ sender:NSApplication) -> NSApplication.TerminateReply {
        if studio.running {
            let alert = NSAlert()
            alert.messageText = "An export is running"
            alert.informativeText = "Finished parts are kept. Resume it from Unfinished next time."
            alert.addButton(withTitle:"Stop and Quit")
            alert.addButton(withTitle:"Keep Exporting")
            guard alert.runModal() == .alertFirstButtonReturn else { return .terminateCancel }
            guard studio.running else { return .terminateNow }
            studio.whenStopped = { sender.reply(toApplicationShouldTerminate:true) }
            if !studio.stopped { studio.stop() }
            return .terminateLater
        }
        return .terminateNow
    }
}
@main struct VideoEnhance {
    static func main() {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let delegate = Delegate()
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
    }
}
