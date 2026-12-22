// steady WIDTH HEIGHT STRENGTH tv|pc REPEATS: Apple's temporal noise filter (macOS 26), for Combine frames.
// Reads raw yuv420p10le frames, writes the same number. REPEATS: a file with a "1" for every frame that only
// repeats the one before it, or "-". steady check WIDTH HEIGHT: can this Mac do it?
// Exit 2: this Mac or this size can't. 3: it stopped working. 4: nobody took the result.
// Scene cuts need no care: the filter sees them, and leaves the two frames around one as they are.
import CoreMedia
import Foundation
import VideoToolbox

func fail(_ code: Int32, _ why: String) -> Never {
    FileHandle.standardError.write((why + "\n").data(using: .utf8)!)
    exit(code)
}
var args = CommandLine.arguments
let check = args.count == 4 && args[1] == "check"
if check { args = [args[0], args[2], args[3], "0.5", "tv", "-"] }
guard args.count == 6, let W = Int(args[1]), let H = Int(args[2]), let strength = Float(args[3]), W > 0, H > 0
else { fail(2, "steady WIDTH HEIGHT STRENGTH tv|pc REPEATS") }
guard #available(macOS 26.0, *) else { fail(2, "needs macOS 26") }
let format = args[4] == "pc" ? kCVPixelFormatType_420YpCbCr10BiPlanarFullRange : kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
guard VTTemporalNoiseFilterConfiguration.isSupported, W % 2 == 0, H % 2 == 0,
      let conf = VTTemporalNoiseFilterConfiguration(frameWidth: W, frameHeight: H, sourcePixelFormat: format)
else { fail(2, "not on this Mac at \(W)x\(H)") }
let before = conf.previousFrameCount ?? 1, after = conf.nextFrameCount ?? 0
func pool(_ wanted: [String: any Sendable], _ format: OSType? = nil) -> CVPixelBufferPool {
    var p: CVPixelBufferPool?, a = wanted as [String: Any]
    if let format { a[kCVPixelBufferPixelFormatTypeKey as String] = format }
    a[kCVPixelBufferWidthKey as String] = W
    a[kCVPixelBufferHeightKey as String] = H
    a[kCVPixelBufferIOSurfacePropertiesKey as String] = [String: Any]()
    CVPixelBufferPoolCreate(nil, nil, a as CFDictionary, &p)
    return p ?? { fail(2, "no memory") }()
}
let inputs = pool(conf.sourcePixelBufferAttributes, format)
// Results come in a packed format of the chip's own (lossless). macOS unpacks them into a plain picture.
let outputs = pool(conf.destinationPixelBufferAttributes), plain = pool([:], format)
var unpacker: VTPixelTransferSession?
VTPixelTransferSessionCreate(allocator: nil, pixelTransferSessionOut: &unpacker)
func unpack(_ b: CVPixelBuffer) -> CVPixelBuffer {
    let p = buffer(plain)
    if VTPixelTransferSessionTransferImage(unpacker!, from: b, to: p) != 0 { fail(3, "can't unpack") }
    return p
}
func buffer(_ p: CVPixelBufferPool) -> CVPixelBuffer {
    var b: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(nil, p, &b)
    return b ?? { fail(3, "no memory") }()
}
// The chip keeps ten bits at the top of sixteen, and U and V side by side
let size = W * H * 3                                    // bytes in a frame
func fill(_ b: CVPixelBuffer, _ d: [UInt16]) {
    CVPixelBufferLockBaseAddress(b, [])
    defer { CVPixelBufferUnlockBaseAddress(b, []) }
    let y = CVPixelBufferGetBaseAddressOfPlane(b, 0)!, c = CVPixelBufferGetBaseAddressOfPlane(b, 1)!
    let sy = CVPixelBufferGetBytesPerRowOfPlane(b, 0), sc = CVPixelBufferGetBytesPerRowOfPlane(b, 1), u = W * H, v = u + u / 4
    d.withUnsafeBufferPointer { d in
        for r in 0..<H { let to = (y + r * sy).assumingMemoryBound(to: UInt16.self); for x in 0..<W { to[x] = d[r * W + x] << 6 } }
        for r in 0..<H / 2 {
            let to = (c + r * sc).assumingMemoryBound(to: UInt16.self)
            for x in 0..<W / 2 { to[2 * x] = d[u + r * W / 2 + x] << 6; to[2 * x + 1] = d[v + r * W / 2 + x] << 6 }
        }
    }
}
func read(_ b: CVPixelBuffer) -> [UInt16] {
    CVPixelBufferLockBaseAddress(b, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(b, .readOnly) }
    let y = CVPixelBufferGetBaseAddressOfPlane(b, 0)!, c = CVPixelBufferGetBaseAddressOfPlane(b, 1)!
    let sy = CVPixelBufferGetBytesPerRowOfPlane(b, 0), sc = CVPixelBufferGetBytesPerRowOfPlane(b, 1), u = W * H, v = u + u / 4
    return [UInt16](unsafeUninitializedCapacity: size / 2) { d, n in
        for r in 0..<H { let p = (y + r * sy).assumingMemoryBound(to: UInt16.self); for x in 0..<W { d[r * W + x] = p[x] >> 6 } }
        for r in 0..<H / 2 {
            let p = (c + r * sc).assumingMemoryBound(to: UInt16.self)
            for x in 0..<W / 2 { d[u + r * W / 2 + x] = p[2 * x] >> 6; d[v + r * W / 2 + x] = p[2 * x + 1] >> 6 }
        }
        n = size / 2
    }
}
signal(SIGPIPE, SIG_IGN)
signal(SIGINT, SIG_IGN)           // Stop reaches it as the end of its input
let source = FileHandle.standardInput, target = FileHandle.standardOutput
var repeats: [UInt8] = []
if args[5] != "-" {
    guard let d = FileManager.default.contents(atPath: args[5]) else { fail(2, "can't read \(args[5])") }
    repeats = [UInt8](d)
}
struct Frame { let number: Int, values: [UInt16], frame: VTFrameProcessorFrame, times: Int }
var next = 0, waiting: [UInt16]?
func values() -> [UInt16]? {
    var d = Data(capacity: size)
    while d.count < size { guard let more = try? source.read(upToCount: size - d.count), !more.isEmpty else { break }; d.append(more) }
    if d.isEmpty { return nil }
    if d.count != size { fail(3, "a part of a frame") }
    return d.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
}
func take() -> Frame? {
    guard let mine = waiting ?? values() else { return nil }
    let number = next
    var times = 1
    next += 1
    waiting = values()
    while waiting != nil, next < repeats.count, repeats[next] == UInt8(ascii: "1") {
        times += 1
        next += 1
        waiting = values()
    }
    let b = buffer(inputs)
    fill(b, mine)
    return Frame(number: number, values: mine,
                 frame: VTFrameProcessorFrame(buffer: b, presentationTimeStamp: CMTime(value: Int64(number), timescale: 30))!, times: times)
}
func filter() -> VTFrameProcessor {
    let p = VTFrameProcessor()
    do { try p.startSession(configuration: conf) } catch { fail(2, "\(error)") }
    return p
}
func clean(_ p: VTFrameProcessor, _ line: [Frame], _ i: Int, _ fresh: Bool) -> [UInt16] {
    let now = line[i], b = buffer(outputs), to = VTFrameProcessorFrame(buffer: b, presentationTimeStamp: now.frame.presentationTimeStamp)!
    let later = line[(i + 1)...].prefix(after), earlier = fresh ? [] : line[..<i].suffix(before)
    guard let job = VTTemporalNoiseFilterParameters(sourceFrame: now.frame, nextFrames: later.map { $0.frame },
                                                    previousFrames: earlier.map { $0.frame }, destinationFrame: to,
                                                    filterStrength: strength, hasDiscontinuity: fresh)
    else { fail(3, "refused frame \(now.number)") }
    let done = DispatchSemaphore(value: 0)
    p.process(parameters: job) { _, problem in
        if let problem { fail(3, "\(problem)") }
        done.signal()
    }
    if done.wait(timeout: .now() + 60) == .timedOut { fail(3, "stopped answering") }
    return read(unpack(b))
}
func alike(_ a: [UInt16], _ b: [UInt16]) -> Bool {      // within one 8-bit level
    a == b || zip(a, b).allSatisfy { abs(Int32($0) - Int32($1)) <= 4 }
}
if check { _ = filter(); exit(0) }
// Like motion.swift: with the graphics chip busy a result can be wrong. Two filters do the same work, and where
// they disagree both start afresh a few frames back (the filter remembers what it saw, so one frame can't be redone).
let memory = 8
var pair = [filter(), filter()], line: [Frame] = [], at = 0
while line.count <= after, let f = take() { line.append(f) }
while at < line.count {
    autoreleasepool {
        var out = line[at].values
        if line.count > 1 {                              // a single frame stays as it is
            var made = pair.map { clean($0, line, at, at == 0) }, tries = 1
            while !alike(made[0], made[1]) {
                tries += 1
                if tries == 7 { fail(3, "never the same twice") }
                pair.forEach { $0.endSession() }
                pair = [filter(), filter()]
                for i in 0...at { made = pair.map { clean($0, line, i, i == 0) } }
            }
            if tries > 1 { FileHandle.standardError.write("frame \(line[at].number + 1): made \(tries) times\n".data(using: .utf8)!) }
            out = made[0]
        }
        out.withUnsafeBytes { d in
            for _ in 0..<line[at].times { do { try target.write(contentsOf: Data(d)) } catch { fail(4, "can't write") } }
        }
        at += 1
        if at > memory { line.removeFirst(); at -= 1 }
        if let f = take() { line.append(f) }
    }
}
pair.forEach { $0.endSession() }
