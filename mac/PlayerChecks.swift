
// Invoked by check-player.sh with two silent fixtures.
final class MovieDrag: NSObject, NSDraggingInfo {
    let draggingPasteboard = NSPasteboard.withUniqueName()
    var draggingDestinationWindow: NSWindow?
    var draggingSourceOperationMask: NSDragOperation { .copy }
    var draggingLocation = NSPoint(x:220,y:350)
    var draggedImageLocation: NSPoint { draggingLocation }
    var draggedImage: NSImage? { nil }
    var draggingSource: Any? { nil }
    var draggingSequenceNumber = 1
    var draggingFormation: NSDraggingFormation = .none
    var animatesToDestination = false
    var numberOfValidItemsForDrop = 1
    var springLoadingHighlight: NSSpringLoadingHighlight { .none }
    func resetSpringLoading() {}
    func slideDraggedImage(to screenPoint: NSPoint) {}
    func enumerateDraggingItems(options: NSDraggingItemEnumerationOptions = [], for view: NSView?,
        classes: [AnyClass], searchOptions: [NSPasteboard.ReadingOptionKey : Any] = [:],
        using block: (NSDraggingItem, Int, UnsafeMutablePointer<ObjCBool>) -> Void) {}
    func setURLs(_ urls:[URL]) {
        draggingPasteboard.clearContents()
        precondition(draggingPasteboard.writeObjects(urls.map { $0 as NSURL }))
    }
}
func pump(_ time:Double) {
    let end = Date().addingTimeInterval(time)
    while Date() < end { RunLoop.main.run(until:Date().addingTimeInterval(0.04)) }
}
func views(_ root:NSView) -> [NSView] {
    [root] + root.subviews.flatMap(views)
}
func check(_ ok:Bool,_ label:String) {
    if !ok { print("FAIL",label); exit(1) }
    print("PASS",label)
}
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let s = Studio()
let win = NSWindow(contentRect:NSMakeRect(0,0,1060,720),styleMask:[.titled],backing:.buffered,defer:false)
let hosting = MovieHost(rootView:Workspace(studio:s))
hosting.registerForDraggedTypes([.fileURL])
win.contentView = hosting
win.setContentSize(NSSize(width:1060,height:720))
app.finishLaunching()
win.orderBack(nil)
let drag = MovieDrag()
drag.draggingDestinationWindow = win
defer { drag.draggingPasteboard.releaseGlobally() }
let urls = CommandLine.arguments.dropFirst().map { URL(fileURLWithPath:$0).standardizedFileURL }
pump(0.5)
func drop(_ target:NSView,_ url:URL) {
    drag.setURLs([url])
    check(target.registeredDraggedTypes.contains(.fileURL),"file URL drag registration")
    check(target.draggingEntered(drag) == .copy && target.draggingUpdated(drag) == .copy &&
          target.prepareForDragOperation(drag) && target.performDragOperation(drag),"drop accepted")
    target.concludeDragOperation(drag)
    pump(0.6)
    check(s.source?.standardizedFileURL == url && s.output == nil && s.result == nil,"source and destination reset")
}
drag.setURLs(urls)
check(!hosting.performDragOperation(drag),"multiple items rejected")
drag.setURLs([urls[0].deletingLastPathComponent()])
check(!hosting.performDragOperation(drag),"folder rejected")
drop(hosting,urls[0])
s.result = urls[1]
s.show(urls[1])
s.resultOffset = 0.4
s.resultLength = 4
s.start = "12"
s.player.isMuted = true
pump(0.7)
for (name,url) in [("Original",urls[0]),("Result",urls[1])] {
    guard let b = views(hosting).compactMap({$0 as? NSButton}).first(where:{$0.title == name}) else {print("Missing",name);exit(2)}
    check(!b.isHiddenOrHasHiddenAncestor && b.visibleRect.width > 0 && b.isEnabled,name+" button available")
    let expected = s.player.currentTime().seconds + (name == "Original" ? 0.4 : -0.4)
    b.performClick(nil)
    pump(0.5)
    let choices = views(hosting).compactMap { $0 as? NSButton }.filter { ["Original", "Result"].contains($0.title) }
    let selected = choices.filter { $0.bezelColor != nil }
    check(selected.count == 1 && selected.first?.title == name, name+" marked as selected")
    let v = views(hosting).compactMap({$0 as? DropPlayer}).first
    check(v?.player === s.player && (s.player.currentItem?.asset as? AVURLAsset)?.url.standardizedFileURL == url,name+" selected in player")
    check(abs(s.player.currentTime().seconds - expected) < 0.09, name+" aligned preview time")
    check(s.player.isMuted,name+" preserved mute")
    s.setPreviewStart()
    check(abs((Double(s.start) ?? -10) - (expected + (name == "Result" ? 0.4 : 0))) < 0.09,
          name+" playhead maps to original time")
    let before = s.player.currentTime().seconds
    s.player.play()
    pump(1.5)
    s.player.pause()
    check(s.player.currentTime().seconds > before + 0.15,name+" playback advanced")
}
s.inspectFrames()
pump(1.1)
check(win.attachedSheet != nil && s.comparison != nil,"Comparison sheet presented")
check(s.comparison?.offset == 0.4 && s.player.rate == 0,"Comparison uses saved offset and pauses playback")
s.comparison = nil
pump(0.6)
check(win.attachedSheet == nil,"Comparison dismisses")
let warning = "Large brightness change at 0.80 s in the result (+40.0/255). Shadow lifting was active here."
let report = """
  Export checks · 4 item(s) to review
    ✓ Decoded all video frames.
    ⚠ \(warning)
    ⚠ Large colour change at 1.21 s in the result. Review the colour settings.
    ⚠ Picture still for at least 2 s in 1 section(s), first at 0.5 s. This may be intentional.
    ⚠ Old report with no time
  Time taken: 4m 20s
  ⚠ Large brightness change at 3.4 s in the result
"""
check(ReviewNote.from(report).map(\.seconds) == [0.8, 1.21, 0.5, nil], "Recognizes timed and older warning formats")
check(ReviewNote.from("Export checks passed").isEmpty, "No warnings in clean report")
check(ReviewNote.from("Export checks · 2 items\n⚠ Large brightness change at nan s in the result\n⚠ Large colour change at -1 s in the result").allSatisfy { $0.seconds == nil }, "Invalid times are not links")
s.log = report
s.start = "0.4"
s.duration = "4"
s.completed(PendingExport(s)!,at:urls[1])
s.show(urls[0])
s.player.isMuted = true
s.player.volume = 0.35
s.start = "12"
pump(0.45)
check(s.reviewNotes.count == 4,"Completed result owns its warnings")
let note = s.reviewNotes[0]
s.log = ""
s.receive("Estimated total on a recent Mac: about 2 min.")
s.receive("Stopped.")
s.running = true
s.review(note)
check((s.player.currentItem?.asset as? AVURLAsset)?.url == urls[0],"Jump blocked during another job")
s.running = false
s.review(note)
pump(0.7)
check(s.status == warning && (s.player.currentItem?.asset as? AVURLAsset)?.url == urls[1] &&
      s.player.rate == 0 && s.player.isMuted && abs(s.player.volume-0.35) < 0.001 &&
      abs(s.player.currentTime().seconds-0.8) < 0.04, "Jump selects the paused result and keeps volume")
s.compare(urls[0])
pump(0.7)
check(abs(s.player.currentTime().seconds-1.2) < 0.04, "Preview warning maps back to the correct source time")
s.completed(PendingExport(s)!,at:urls[1])
s.status = "New result"
s.review(note)
check(s.reviewNotes.isEmpty && s.status == "New result", "Later results clear stale links")
s.result = urls[1].appendingPathExtension("missing")
s.openReport()
check(s.status.contains("Could not open"),"Missing report handled")
s.log = report
s.completed(PendingExport(s)!,at:urls[1].appendingPathExtension("missing"))
s.review(s.reviewNotes[0])
check(s.status.contains("unavailable"),"Missing result handled")
s.load(urls[0])
check(s.reviewNotes.isEmpty,"New source clears previous warnings")
s.log = ""
s.start = "2"
s.duration = "5"
s.completed(PendingExport(s)!,at:urls[0])
check(s.previousPreview == nil,"First preview has no pair")
s.size = "720"
s.completed(PendingExport(s)!,at:urls[1])
s.player.isMuted = true
pump(0.5)
s.start = "12"
s.comparePreviews()
pump(0.9)
check(s.previousPreview == urls[0] && s.comparison?.source == urls[0] &&
      s.comparison?.result == urls[1] && s.comparison?.offset == 0 &&
      s.comparison?.previews == true && win.attachedSheet != nil, "Same range compares two results")
s.comparison = nil
pump(0.6)
s.completed(PendingExport(s)!,at:urls[0])
check(s.previousPreview == nil,"Different preview starts do not compare")
s.duration = "10"
s.completed(PendingExport(s)!,at:urls[1])
check(s.previousPreview == nil,"Different preview lengths do not compare")
s.showPresets = true
pump(0.6)
check(win.attachedSheet != nil,"Presets sheet presented")
s.showPresets = false
pump(0.6)
check(win.attachedSheet == nil,"Presets sheet dismisses")
guard let surface = views(hosting).compactMap({$0 as? DropPlayer}).first else {exit(2)}
s.running = true
drag.setURLs([urls[1]])
check(surface.draggingEntered(drag).isEmpty && !surface.performDragOperation(drag) && s.source == urls[0],"drop blocked during export")
s.running = false
s.output = urls[0]
drop(surface,urls[1])
s.completed(PendingExport(s)!,at:urls[0])
check(s.previousPreview == nil,"Loading another source resets prior previews")
s.editAdvanced()
pump(0.7)
check(win.attachedSheet != nil, "Advanced sheet presented")
s.draft.fidelity = 95
s.showAdvanced = false
pump(0.6)
check(win.attachedSheet == nil && s.advanced.fidelity == 80, "Cancel keeps current values")
s.editAdvanced()
pump(0.5)
check(s.draft.fidelity == 80, "Reopening discards canceled changes")
s.draft.partSeconds = 4
s.applyAdvanced()
pump(0.6)
check(win.attachedSheet == nil && s.advanced.partSeconds == 4, "Applied settings retained")
s.running = true
s.editAdvanced()
check(!s.showAdvanced, "Cannot change settings during an export")
s.completed(PendingExport(s)!,at:urls[0])
s.player.isMuted = true
let saved = PendingExport(s)!
s.unfinished = [saved]
pump(0.5)
s.closeVideo()
check(s.source == urls[1] && s.result == urls[0], "Cannot close a video during an export")
s.running = false
s.size = "1440"; s.start = "12"
pump(0.5)
s.closeVideo()
pump(0.6)
check(s.source == nil && s.output == nil && s.result == nil && s.destination == nil &&
      s.player.currentItem == nil && s.start == "0" && s.reviewNotes.isEmpty && s.previousPreview == nil,
      "Closing clears the video, result and start time")
check(views(hosting).compactMap { $0 as? DropPlayer }.isEmpty, "Empty window returns after closing")
check(s.size == "1440" && s.advanced.partSeconds == 4 && s.unfinished == [saved],
      "Closing keeps settings and unfinished exports")
check(urls.allSatisfy { FileManager.default.fileExists(atPath:$0.path) }, "Closing keeps the files")
drop(hosting,urls[0])
check(views(hosting).compactMap { $0 as? DropPlayer }.first?.player === s.player, "Another video opens after closing")
