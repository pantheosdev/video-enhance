import AVKit
import SwiftUI

@main
struct CompareChecks {
    static func require(_ condition:Bool, _ message:String) {
        guard condition else {
            print("FAIL", message)
            exit(1)
        }
        print("PASS", message)
    }

    @MainActor static func main() async throws {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        app.finishLaunching()
        let args = CommandLine.arguments
        let original = URL(fileURLWithPath:args[1])
        let result = URL(fileURLWithPath:args[2])
        let offset = Double(args[3])!
        func request(_ url:URL, _ time:Double) -> ComparisonRequest {
            ComparisonRequest(source:original,result:result,offset:offset,playing:url,time:time,length:4)
        }
        if args.count > 4 && args[4] == "same" {      // the original again in a format macOS can't open
            let twin = ComparisonRequest(source:URL(fileURLWithPath:args[5]),result:result,offset:offset,playing:nil,time:0,length:4)
            let a = try await ComparisonReader(request(original,offset)), b = try await ComparisonReader(twin)
            require(a.other == nil && b.other != nil,"The other format is read by ffmpeg")
            func small(_ image:CGImage) -> [UInt8] {
                var data = [UInt8](repeating:0,count:64*36)
                let c = CGContext(data:&data,width:64,height:36,bitsPerComponent:8,bytesPerRow:64,space:CGColorSpaceCreateDeviceGray(),bitmapInfo:0)!
                c.interpolationQuality = .high; c.draw(image,in:CGRect(x:0,y:0,width:64,height:36)); return data
            }
            func apart(_ x:CGImage,_ y:CGImage) -> Double { Double(zip(small(x),small(y)).map { abs(Int($0)-Int($1)) }.reduce(0,+)) / 2304 }
            for t in [0,a.frameDuration,7*a.frameDuration,a.last/2,a.last] {
                let x = try await a.read(t).original, y = try await b.read(t).original
                require(x.width == y.width && x.height == y.height && apart(x,y) < 3,"Same picture at \(t), \(String(format:"%.2f",apart(x,y))) levels apart")
            }
            return
        }
        let job = request(original,offset + 0.4)
        require(abs(job.position-0.4) < 0.0001, "Original playhead maps to excerpt")
        require(request(result,0.4).position == 0.4, "Result playhead stays relative")
        require(request(original,offset+5).position == 0, "Position after excerpt resets")
        require(request(original,offset-0.1).position == 0, "Position before excerpt resets")
        let reader = try await ComparisonReader(job)
        let tracks = try await AVURLAsset(url:original).loadTracks(withMediaType:.video)
        let inputFrame = 1.0 / Double(try await tracks[0].load(.nominalFrameRate))
        let first = try await reader.read(0)
        let one = try await reader.read(reader.frameDuration)
        let center = try await reader.read(job.position)
        let last = try await reader.read(reader.last)
        let expected = floor(0.4 / reader.frameDuration + 0.000001) * reader.frameDuration
        require(abs(center.resultTime - expected) < 0.001, "Fractional excerpt time at a frame boundary")
        for n in 0..<min(30, Int(reader.last / reader.frameDuration)) {
            let f = try await reader.read(Double(n) * reader.frameDuration)
            require(abs(f.resultTime - Double(n)*reader.frameDuration) < 0.001, "Step to frame " + String(n))
        }
        let item = try await SplitMovie.make(job,share:0.5)
        let tracksInMovie = try await item.asset.loadTracks(withMediaType:.video)
        require(tracksInMovie.count == 2,"One shared clock for two pictures")
        let audio = try await item.asset.loadTracks(withMediaType:.audio)
        let expectedAudio = try await AVURLAsset(url:result).loadTracks(withMediaType:.audio)
        require(audio.count == min(expectedAudio.count,1),"Only result audio")
        let segments = try await tracksInMovie[0].load(.segments)
        require(abs(segments[0].timeMapping.source.start.seconds-offset)<0.001,"Moving split respects preview offset")
        let sample = AVAssetImageGenerator(asset:item.asset)
        sample.videoComposition = item.videoComposition
        let target = CMTime(seconds:0.4,preferredTimescale:600000)
        let snap = try await sample.image(at:target)
        require(snap.image.width == center.result.width,"Moving split renders at result size")
        func luminance(_ frame: CGImage) -> [UInt8] {
            var samples = [UInt8](repeating:0,count:160*90)
            samples.withUnsafeMutableBytes { raw in
                let ctx = CGContext(data:raw.baseAddress,width:160,height:90,bitsPerComponent:8,bytesPerRow:160,space:CGColorSpaceCreateDeviceGray(),bitmapInfo:CGImageAlphaInfo.none.rawValue)!
                ctx.draw(frame,in:CGRect(x:0,y:0,width:160,height:90))
            }
            return samples
        }
        let half = luminance(snap.image)
        var sides = [[UInt8]]()
        for fraction in [1.0,0.0] {
            let single = try await SplitMovie.make(job,share:fraction)
            let gen = AVAssetImageGenerator(asset:single.asset)
            gen.videoComposition = single.videoComposition
            let still = try await gen.image(at:target)
            sides.append(luminance(still.image))
        }
        let differences = half.indices.filter { abs($0 % 160 - 80) > 1 }
        let error = differences.reduce(0) { total, i in
            total + abs(Int(half[i])-Int(sides[i % 160 < 80 ? 0 : 1][i]))
        }
        require(error < differences.count,"Both halves agree with their full views")
        require(sides[0] != sides[1], "Distinct input and output pictures")
        let player = AVPlayer(playerItem:item)
        player.isMuted = true
        let seeked = await player.seek(to:target,toleranceBefore:.zero,toleranceAfter:.zero)
        require(seeked,"Seek split")
        player.play()
        for _ in 0..<50 {
            try await Task.sleep(nanoseconds:100_000_000)
            if player.currentTime().seconds > 0.55 { break }
        }
        player.pause()
        require(player.currentTime().seconds > 0.55 && player.rate == 0,"Moving split plays and pauses")
        player.replaceCurrentItem(with:nil)
        let previous = try await reader.read(reader.step(from:last.resultTime,by:-1))
        let returned = try await reader.read(reader.step(from:previous.resultTime,by:1))
        require(abs(last.resultTime-previous.resultTime-reader.frameDuration) < 0.001, "Step back from final frame")
        require(returned.resultTime == last.resultTime, "Step forward to final frame")
        require(reader.step(from:0,by:-1) == 0 && reader.step(from:last.resultTime,by:1) == reader.last, "Stay within video track")
        for frame in [first,one,center,last] {
            print("timing",frame.sourceTime,frame.resultTime)
            let delta = frame.resultTime + offset - frame.sourceTime
            require(delta >= -0.001 && delta < inputFrame + 0.001, "Source timestamp aligned")
        }
        require(abs(one.resultTime-first.resultTime-reader.frameDuration) < 0.001, "One-frame step")
        require(abs(last.resultTime + reader.frameDuration - reader.duration) < 0.002, "Final frame accessible")
        require(first.original.width > 0 && first.result.width > 0, "Decoded both files")
        let variants = ComparisonRequest(source:original,result:result,offset:0,playing:result,
                                         time:0,length:4,previews:true)
        let side = try await ComparisonReader(variants)
        let end = try await side.read(side.last)
        require(abs(end.resultTime - end.sourceTime) < inputFrame + 0.001, "Preview pair reaches common end")
        let sheet = NSHostingView(rootView:ComparisonCanvas(pair:center, zoom:2, split:.constant(0.5)))
        sheet.frame = NSRect(x:0,y:0,width:600,height:400)
        sheet.layoutSubtreeIfNeeded()
        require(sheet.fittingSize.width.isFinite && sheet.fittingSize.height.isFinite,"Zoomed canvas layout")
        let invalid = URL(fileURLWithPath:args[2]).appendingPathExtension("missing")
        do {
            let missing = ComparisonRequest(source:original,result:invalid,offset:0,playing:original,time:0,length:1)
            _ = try await ComparisonReader(missing)
            require(false,"Missing result rejected")
        } catch { print("PASS Missing result rejected") }
        if args.count > 4 {
            let win = NSWindow(contentRect:NSMakeRect(0,0,864,628),styleMask:[.titled],backing:.buffered,defer:false)
            let host = NSHostingView(rootView:ComparisonSheet(request:job))
            win.contentView = host
            win.setContentSize(NSSize(width:864,height:628))
            win.orderBack(nil)
            try await Task.sleep(nanoseconds:1_300_000_000)
            host.layoutSubtreeIfNeeded()
            let bitmap = host.bitmapImageRepForCachingDisplay(in:host.bounds)!
            host.cacheDisplay(in:host.bounds,to:bitmap)
            try bitmap.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:args[4]))
        }
    }
}
