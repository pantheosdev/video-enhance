// facecheck A B OUT.csv: compare every face in two matching movies or folders of PNGs.
// Faces are found in A. The same box is used in both, so only the face can differ.
// Uses Apple's Vision framework on this Mac. Nothing is uploaded and nobody is identified.
import AVFoundation
import CoreImage
import Foundation
import ImageIO
import Vision

func buffer(_ path:String) -> CVPixelBuffer {
    let src = CGImageSourceCreateWithURL(URL(fileURLWithPath:path) as CFURL,nil)!
    let img = CGImageSourceCreateImageAtIndex(src,0,nil)!
    var out:CVPixelBuffer?
    CVPixelBufferCreate(nil,img.width,img.height,kCVPixelFormatType_32BGRA,nil,&out)
    CVPixelBufferLockBaseAddress(out!,[])
    // Draw in the picture's own colour space, so stored values are unchanged
    let c = CGContext(data:CVPixelBufferGetBaseAddress(out!),width:img.width,height:img.height,bitsPerComponent:8,
        bytesPerRow:CVPixelBufferGetBytesPerRow(out!),space:img.colorSpace!,
        bitmapInfo:CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
    c.draw(img,in:CGRect(x:0,y:0,width:img.width,height:img.height))
    CVPixelBufferUnlockBaseAddress(out!,[])
    return out!
}
func frames(_ path:String) -> () -> CVPixelBuffer? {
    var dir:ObjCBool = false
    FileManager.default.fileExists(atPath:path,isDirectory:&dir)
    if dir.boolValue {
        var names = try! FileManager.default.contentsOfDirectory(atPath:path).filter { $0.hasSuffix(".png") }.sorted()[...]
        return { names.popFirst().map { buffer(path+"/"+$0) } }
    }
    let asset = AVURLAsset(url:URL(fileURLWithPath:path))
    let reader = try! AVAssetReader(asset:asset)
    let wait = DispatchSemaphore(value:0)
    var track:AVAssetTrack?
    Task { track = try! await asset.loadTracks(withMediaType:.video).first; wait.signal() }
    wait.wait()
    let out = AVAssetReaderTrackOutput(track:track!,outputSettings:[kCVPixelBufferPixelFormatTypeKey as String:kCVPixelFormatType_32BGRA])
    reader.add(out); reader.startReading()
    return { while let s = out.copyNextSampleBuffer() { if let b = CMSampleBufferGetImageBuffer(s) { return b } }; return nil }
}
struct Shape { var points:[CGPoint]; var eye:Double; var mouth:Double; var lids:Double }
func shape(_ b:CVPixelBuffer,_ face:VNFaceObservation) -> Shape? {
    let r = VNDetectFaceLandmarksRequest()
    r.inputFaceObservations = [face]
    try? VNImageRequestHandler(cvPixelBuffer:b).perform([r])
    guard let l = r.results?.first?.landmarks, let all = l.allPoints, let le = l.leftEye, let re = l.rightEye,
          let lips = l.innerLips else { return nil }
    let size = CGSize(width:CVPixelBufferGetWidth(b),height:CVPixelBufferGetHeight(b))
    func px(_ x:VNFaceLandmarkRegion2D) -> [CGPoint] { x.pointsInImage(imageSize:size) }
    func mid(_ p:[CGPoint]) -> CGPoint { CGPoint(x:p.map(\.x).reduce(0,+)/Double(p.count),y:p.map(\.y).reduce(0,+)/Double(p.count)) }
    func tall(_ p:[CGPoint]) -> Double { p.map(\.y).max()! - p.map(\.y).min()! }
    let a = mid(px(le)), c = mid(px(re))
    return Shape(points:px(all),eye:hypot(a.x-c.x,a.y-c.y),mouth:tall(px(lips)),lids:(tall(px(le))+tall(px(re)))/2)
}
let args = CommandLine.arguments
let a = frames(args[1]), b = frames(args[2])
var text = "frame,x,y,w,h,eye,shape,worst,mouth,lids,mae,peak,over32,area\n"
var n = 0
while true {
    let done = autoreleasepool { () -> Bool in
        let p = a(), q = b()
        guard let p, let q else { precondition((p == nil) == (q == nil),"Frame counts differ"); return true }
        let W = CVPixelBufferGetWidth(p), H = CVPixelBufferGetHeight(p)
        precondition(W == CVPixelBufferGetWidth(q) && H >= 1080)
        let find = VNDetectFaceRectanglesRequest()
        try! VNImageRequestHandler(cvPixelBuffer:p).perform([find])
        CVPixelBufferLockBaseAddress(p,.readOnly); CVPixelBufferLockBaseAddress(q,.readOnly)
        defer { CVPixelBufferUnlockBaseAddress(p,.readOnly); CVPixelBufferUnlockBaseAddress(q,.readOnly) }
        let pa = CVPixelBufferGetBaseAddress(p)!.assumingMemoryBound(to:UInt8.self), sa = CVPixelBufferGetBytesPerRow(p)
        let pb = CVPixelBufferGetBaseAddress(q)!.assumingMemoryBound(to:UInt8.self), sb = CVPixelBufferGetBytesPerRow(q)
        for f in find.results ?? [] {
            let r = f.boundingBox
            let x0 = max(0,Int(r.minX*Double(W))), x1 = min(W,Int(r.maxX*Double(W)))
            let y0 = max(0,Int((1-r.maxY)*Double(H))), y1 = min(min(H,1080),Int((1-r.minY)*Double(H)))
            guard x1-x0 >= 40, y1-y0 >= 40, let s = shape(p,f), let t = shape(q,f), s.points.count == t.points.count, s.eye > 8 else { continue }
            var sum = 0, peak = 0, big = 0
            for y in y0..<y1 { for x in x0..<x1 { for k in 0..<3 {
                let d = abs(Int(pa[y*sa+4*x+k]) - Int(pb[y*sb+4*x+k]))
                sum += d; peak = max(peak,d); if d > 32 { big += 1 }
            } } }
            let moves = zip(s.points,t.points).map { hypot($0.x-$1.x,$0.y-$1.y)/s.eye*100 }
            let rms = sqrt(moves.map { $0*$0 }.reduce(0,+)/Double(moves.count))
            let area = (x1-x0)*(y1-y0)*3
            text += String(format:"%d,%d,%d,%d,%d,%.2f,%.3f,%.3f,%.3f,%.3f,%.4f,%d,%d,%d\n",n,x0,y0,x1-x0,y1-y0,s.eye,rms,moves.max()!,
                (t.mouth-s.mouth)/s.eye*100,(t.lids-s.lids)/s.eye*100,Double(sum)/Double(area),peak,big,area)
        }
        n += 1
        return false
    }
    if done { break }
}
try! text.write(toFile:args[3],atomically:true,encoding:.utf8)
print(args[3],"frames",n,"faces",text.split(separator:"\n").count-1)
