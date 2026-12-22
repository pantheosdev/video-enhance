// motion IN OUT COUNT: COUNT in-between frames from a folder of PNGs, by Apple's own frame rate
// conversion (macOS 15.4). Like RIFE's -n: output i shows the moment i * (inputs / COUNT).
// motion prepare WIDTH HEIGHT: macOS spends about 20 seconds on a picture size it hasn't seen before.
// Exit 0: all written. 2: this Mac or these pictures can't. 3: it stopped working.
import CoreMedia
import Foundation
import ImageIO
import VideoToolbox
import zlib

func fail(_ code: Int32, _ why: String) -> Never {
    FileHandle.standardError.write((why + "\n").data(using: .utf8)!)
    exit(code)
}
let args = CommandLine.arguments
guard args.count == 4, let count = Int(args[3]), count > 0 else { fail(2, "motion IN OUT COUNT") }
guard #available(macOS 15.4, *) else { fail(2, "needs macOS 15.4") }
if args[1] == "prepare" {
    alarm(180)
    guard let w = Int(args[2]), let c = VTFrameRateConversionConfiguration(
        frameWidth: w, frameHeight: count, usePrecomputedFlow: false, qualityPrioritization: .quality,
        revision: VTFrameRateConversionConfiguration.defaultRevision) else { fail(2, "not this size") }
    let p = VTFrameProcessor()
    do { try p.startSession(configuration: c) } catch { fail(2, "\(error)") }
    p.endSession()
    exit(0)
}
let source = URL(fileURLWithPath: args[1]), target = URL(fileURLWithPath: args[2])
let files = ((try? FileManager.default.contentsOfDirectory(atPath: source.path)) ?? [])
    .filter { $0.hasSuffix(".png") && !$0.hasPrefix(".") }.sorted().map { source.appendingPathComponent($0) }
if files.isEmpty { fail(2, "no pictures") }

struct Picture { let width: Int, height: Int, step: Int, row: Int, data: CFData }
func load(_ url: URL) -> Picture {
    // The bytes as stored: drawing the picture would convert its colours
    guard let s = CGImageSourceCreateWithURL(url as CFURL, nil), let i = CGImageSourceCreateImageAtIndex(s, 0, nil),
          i.bitsPerComponent == 8, i.bitsPerPixel == 24 || i.bitsPerPixel == 32, i.colorSpace?.model == .rgb,
          i.byteOrderInfo == .orderDefault || i.byteOrderInfo == .order32Big,
          i.bitsPerPixel == 24 || i.alphaInfo == .noneSkipLast || i.alphaInfo == .last,
          let d = i.dataProvider?.data else { fail(2, "can't use \(url.lastPathComponent)") }
    return Picture(width: i.width, height: i.height, step: i.bitsPerPixel / 8, row: i.bytesPerRow, data: d)
}
func save(_ b: CVPixelBuffer, _ url: URL) {
    CVPixelBufferLockBaseAddress(b, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(b, .readOnly) }
    let w = CVPixelBufferGetWidth(b), h = CVPixelBufferGetHeight(b), line = 3 * w + 1
    let base = CVPixelBufferGetBaseAddress(b)!, row = CVPixelBufferGetBytesPerRow(b)
    var rgb = [UInt8](repeating: 0, count: 3 * w), raw = [UInt8](repeating: 0, count: line * h)
    for y in 0..<h {
        let p = (base + y * row).assumingMemoryBound(to: Float16.self)
        for x in 0..<w { for c in 0..<3 {
            let v = Float(p[4 * x + c])
            if !v.isFinite { fail(3, "broken numbers in \(url.lastPathComponent) at \(x),\(y)") }
            rgb[3 * x + c] = UInt8(min(max(v, 0), 1) * 255 + 0.5)
        } }
        raw[y * line] = 1                               // each pixel minus the one to its left
        for x in 0..<3 { raw[y * line + 1 + x] = rgb[x] }
        for x in 3..<3 * w { raw[y * line + 1 + x] = rgb[x] &- rgb[x - 3] }
    }
    var size = compressBound(uLong(raw.count)), packed = [UInt8](repeating: 0, count: Int(size))
    guard compress2(&packed, &size, raw, uLong(raw.count), 1) == Z_OK else { fail(3, "can't pack") }
    var png = Data([137, 80, 78, 71, 13, 10, 26, 10])
    func big(_ v: UInt32) -> Data { withUnsafeBytes(of: v.bigEndian) { Data($0) } }
    func chunk(_ name: String, _ body: Data) {
        let all = name.data(using: .ascii)! + body
        png += big(UInt32(body.count)) + all
        png += big(UInt32(all.withUnsafeBytes { crc32(0, $0.bindMemory(to: UInt8.self).baseAddress, uInt(all.count)) }))
    }
    chunk("IHDR", big(UInt32(w)) + big(UInt32(h)) + Data([8, 2, 0, 0, 0]))
    chunk("IDAT", Data(packed[0..<Int(size)]))
    chunk("IEND", Data())
    do { try png.write(to: url) } catch { fail(3, "can't write \(url.lastPathComponent)") }
}

let first = load(files[0]), W = first.width, H = first.height
guard VTFrameRateConversionConfiguration.isSupported,
      let conf = VTFrameRateConversionConfiguration(frameWidth: W, frameHeight: H, usePrecomputedFlow: false,
                                                    qualityPrioritization: .quality,
                                                    revision: VTFrameRateConversionConfiguration.defaultRevision)
else { fail(2, "not on this Mac at \(W)x\(H)") }
func pool(_ wanted: [String: any Sendable]) -> CVPixelBufferPool {
    var p: CVPixelBufferPool?, a = wanted as [String: Any]
    a[kCVPixelBufferPixelFormatTypeKey as String] = kCVPixelFormatType_64RGBAHalf
    a[kCVPixelBufferWidthKey as String] = W
    a[kCVPixelBufferHeightKey as String] = H
    a[kCVPixelBufferIOSurfacePropertiesKey as String] = [String: Any]()
    CVPixelBufferPoolCreate(nil, nil, a as CFDictionary, &p)
    return p ?? { fail(2, "no memory") }()
}
let inputs = pool(conf.sourcePixelBufferAttributes), outputs = pool(conf.destinationPixelBufferAttributes)
func buffer(_ p: CVPixelBufferPool) -> CVPixelBuffer {
    var b: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(nil, p, &b)
    return b ?? { fail(3, "no memory") }()
}
let level = (0...255).map { Float16(Float($0) / 255) }
func frame(_ n: Int, _ p: Picture) -> VTFrameProcessorFrame {
    if p.width != W || p.height != H { fail(2, "pictures differ in size") }
    let b = buffer(inputs), from = CFDataGetBytePtr(p.data)!
    CVPixelBufferLockBaseAddress(b, [])
    let base = CVPixelBufferGetBaseAddress(b)!, row = CVPixelBufferGetBytesPerRow(b)
    for y in 0..<H {
        let to = (base + y * row).assumingMemoryBound(to: Float16.self), line = from + y * p.row
        for x in 0..<W {
            for c in 0..<3 { to[4 * x + c] = level[Int(line[x * p.step + c])] }
            to[4 * x + 3] = 1
        }
    }
    CVPixelBufferUnlockBaseAddress(b, [])
    return VTFrameProcessorFrame(buffer: b, presentationTimeStamp: CMTime(value: Int64(n), timescale: 1))!
}
func same(_ a: Picture, _ b: Picture) -> Bool {
    a.step == b.step && a.row == b.row && CFDataGetLength(a.data) == CFDataGetLength(b.data)
        && memcmp(CFDataGetBytePtr(a.data)!, CFDataGetBytePtr(b.data)!, CFDataGetLength(a.data)) == 0
}
// Which outputs lie between each picture and the next
var wanted = [[(out: Int, part: Float)]](repeating: [], count: files.count)
for i in 0..<count {
    let k = min(i * files.count / count, files.count - 1)
    wanted[k].append((i, k == files.count - 1 ? 0 : Float(i * files.count - k * count) / Float(count)))
}
let processor = VTFrameProcessor()
do { try processor.startSession(configuration: conf) } catch { fail(2, "\(error)") }
let work = DispatchQueue(label: "files", attributes: .concurrent), room = DispatchSemaphore(value: 12), all = DispatchGroup()
func name(_ i: Int) -> URL { target.appendingPathComponent(String(format: "%08d.png", i + 1)) }
func copy(_ k: Int, _ i: Int) {
    if link(files[k].path, name(i).path) != 0 {
        do { try FileManager.default.copyItem(at: files[k], to: name(i)) } catch { fail(3, "can't write \(i)") }
    }
}
func alike(_ a: CVPixelBuffer, _ b: CVPixelBuffer) -> Bool {
    CVPixelBufferLockBaseAddress(a, .readOnly)
    CVPixelBufferLockBaseAddress(b, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(a, .readOnly); CVPixelBufferUnlockBaseAddress(b, .readOnly) }
    let x = CVPixelBufferGetBaseAddress(a)!, y = CVPixelBufferGetBaseAddress(b)!
    let s = CVPixelBufferGetBytesPerRow(a), t = CVPixelBufferGetBytesPerRow(b)
    for row in 0..<H {
        let p = x + row * s, q = y + row * t
        if memcmp(p, q, 8 * W) == 0 { continue }
        let u = p.assumingMemoryBound(to: Float16.self), v = q.assumingMemoryBound(to: Float16.self)
        for i in 0..<4 * W where !(abs(u[i] - v[i]) < 1 / 255) { return false }     // "not less" also catches NaN
    }
    return true
}
func make(_ a: VTFrameProcessorFrame, _ b: VTFrameProcessorFrame, _ k: Int, _ parts: [Float]) -> [VTFrameProcessorFrame] {
    let made = parts.map { VTFrameProcessorFrame(buffer: buffer(outputs), presentationTimeStamp:
        CMTime(seconds: Double(k) + Double($0), preferredTimescale: 90000))! }
    guard let job = VTFrameRateConversionParameters(sourceFrame: a, nextFrame: b, opticalFlow: nil, interpolationPhase: parts,
                                                    submissionMode: .random, destinationFrames: made)
    else { fail(3, "refused") }
    let done = DispatchSemaphore(value: 0)
    processor.process(parameters: job) { _, problem in
        if let problem { fail(3, "\(problem)") }
        done.signal()
    }
    if done.wait(timeout: .now() + 60) == .timedOut { fail(3, "stopped answering") }
    return made
}
// Read ahead: a few pictures at a time, in order
final class Slot: @unchecked Sendable { let ready = DispatchSemaphore(value: 0); var picture: Picture?; var frame: VTFrameProcessorFrame? }
var slots: [Int: Slot] = [:]
func fetch(_ k: Int) -> Slot {
    for j in k..<min(k + 4, files.count) where slots[j] == nil {
        let s = Slot()
        slots[j] = s
        work.async { let p = j == 0 ? first : load(files[j]); s.picture = p; s.frame = frame(j, p); s.ready.signal() }
    }
    let s = slots[k]!
    s.ready.wait()
    s.ready.signal()
    return s
}
for k in 0..<files.count {
    autoreleasepool {
        for (i, part) in wanted[k] where part == 0 { copy(k, i) }
        let between = wanted[k].filter { $0.part > 0 }
        if !between.isEmpty {
            let a = fetch(k), b = fetch(k + 1)
            if same(a.picture!, b.picture!) {
                for (i, _) in between { copy(k, i) }
            } else {
                // With other work on the graphics chip, a frame sometimes came out wrong, a few of them
                // visibly (macOS 27.3). Take one only when it was made twice alike. Good ones differ by
                // up to 0.6 of a brightness level.
                var made = make(a.frame!, b.frame!, k, between.map { $0.part }), tries = 1
                while true {
                    let again = make(a.frame!, b.frame!, k, between.map { $0.part })
                    if zip(made, again).allSatisfy({ alike($0.buffer, $1.buffer) }) { break }
                    tries += 1
                    if tries == 6 { fail(3, "never the same twice") }
                    made = again
                }
                if tries > 1 { FileHandle.standardError.write("picture \(k + 1): made \(tries + 1) times\n".data(using: .utf8)!) }
                for (f, o) in zip(made, between) {
                    room.wait()
                    work.async(group: all) { save(f.buffer, name(o.out)); room.signal() }
                }
            }
        }
        slots[k] = nil
    }
}
all.wait()
processor.endSession()
