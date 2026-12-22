import SwiftUI
import AVFoundation
import AVKit

// Use the property wrapper on command-line SDKs without the SwiftUI macro plugin.
private typealias ViewState<Value> = SwiftUI.State<Value>

struct ComparisonRequest: Identifiable {
    let id = UUID()
    let source, result: URL
    let offset, position: Double
    let previews: Bool
    let slow: Double        // slow motion: one second of the source lasts this long in the result

    // `offset` is in source time, `length` and `position` in result time
    init(source:URL, result:URL, offset:Double, playing:URL?, time:Double, length:Double, previews:Bool = false, slow:Double = 1) {
        self.slow = slow
        self.previews = previews
        self.source = source
        self.result = result
        self.offset = offset
        let relative = playing == source ? (time - offset) * slow : time
        position = relative.isFinite && relative >= 0 && relative < length ? relative : 0
    }
}

struct ComparisonFrames {
    let original, result: CGImage
    let sourceTime, resultTime: Double
}

// macOS can't open MKV, AVI and other files the engine reads. ffmpeg, which the engine needs anyway, takes
// single pictures out of those.
struct OtherFormat {
    let movie: URL
    let half: Double        // half a frame, so rounding never picks the frame after
    static let ffmpeg = ["/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg","/usr/local/opt/ffmpeg-full/bin/ffmpeg","/opt/homebrew/bin/ffmpeg","/usr/local/bin/ffmpeg"]
        .first { FileManager.default.isExecutableFile(atPath:$0) }

    func image(at time:Double) async throws -> CGImage {
        guard let tool = Self.ffmpeg else { throw CocoaError(.fileReadUnknown) }
        return try await Task.detached {
            // At the very end there may be no later frame: step back a little
            for back in [half,half*4,half*20] {
                let p = Process(), pipe = Pipe(), at = max(0,time - back)
                p.executableURL = URL(fileURLWithPath:tool)
                p.arguments = ["-nostdin","-v","error"] + (at > 0 ? ["-ss",String(format:"%.6f",locale:Locale(identifier:"en_US_POSIX"),at)] : []) +
                    ["-i",movie.path,"-map","0:V:0","-frames:v","1","-vf","scale=trunc(iw*max(sar\\,1)/2)*2:trunc(ih*max(1/sar\\,1)/2)*2,setsar=1","-f","image2pipe","-c:v","png","-"]
                p.standardOutput = pipe; p.standardError = FileHandle.nullDevice
                try p.run()
                let data = pipe.fileHandleForReading.readDataToEndOfFile()
                p.waitUntilExit()
                if let source = CGImageSourceCreateWithData(data as CFData,nil), let image = CGImageSourceCreateImageAtIndex(source,0,nil) { return image }
            }
            throw CocoaError(.fileReadCorruptFile)
        }.value
    }
}

struct ComparisonReader {
    let request: ComparisonRequest
    let original, result: AVAssetImageGenerator
    let other: OtherFormat?         // set when macOS can't open the source
    let frameDuration: Double
    let duration: Double

    init(_ request: ComparisonRequest) async throws {
        self.request = request
        let movie = AVURLAsset(url:request.result)
        let tracks = try await movie.loadTracks(withMediaType:.video)
        guard let video = tracks.first else { throw CocoaError(.fileReadCorruptFile) }
        let fps = Double(try await video.load(.nominalFrameRate))
        // Outputs have a fixed frame rate. A Float nominal rate can round
        // repeated 30000/1001 steps back to the current frame after 8 s.
        // Audio can also extend past the last displayed video frame.
        let tick = try await video.load(.minFrameDuration).seconds
        let seconds = try await video.load(.timeRange).duration.seconds
        let interval = tick.isFinite && tick > 0 ? tick : 1 / fps
        guard interval.isFinite, interval > 0, seconds.isFinite, seconds > 0 else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let left = AVURLAsset(url:request.source)
        if request.previews {
            guard let track = try await left.loadTracks(withMediaType:.video).first else {
                throw CocoaError(.fileReadCorruptFile)
            }
            let available = try await track.load(.timeRange).duration.seconds
            guard available.isFinite, available > 0 else { throw CocoaError(.fileReadCorruptFile) }
            // A different output rate may round the end of a clip by a frame.
            duration = min(seconds,ceil(available / interval - 1e-6) * interval)
        } else { duration = seconds }
        frameDuration = interval
        let opens = (try? await left.loadTracks(withMediaType:.video))?.isEmpty == false
        other = opens ? nil : OtherFormat(movie:request.source,half:interval / 2)
        original = AVAssetImageGenerator(asset:left)
        result = AVAssetImageGenerator(asset:movie)
        for reader in [original,result] {
            reader.appliesPreferredTrackTransform = true
            reader.requestedTimeToleranceBefore = .zero
            reader.requestedTimeToleranceAfter = .zero
        }
    }

    var last:Double { max(0, (round(duration / frameDuration) - 1) * frameDuration) }
    func step(from time:Double, by frames:Int) -> Double {
        let next = time.isFinite ? round(time / frameDuration) + Double(frames) : 0
        return min(last, max(0, next * frameDuration))
    }

    func read(_ position:Double) async throws -> ComparisonFrames {
        // Resolve the actual output frame first. The source can have a
        // different frame rate, including variable timing or dropped frames.
        // The encoder emits constant-rate results. Seek inside the frame
        // so a value like 1.4 - 1 cannot round into the preceding frame.
        let index = floor(min(last,max(0,position)) / frameDuration + 0.000001)
        let moment = CMTime(seconds:(index + 0.5) * frameDuration, preferredTimescale:600000)
        let after = try await result.image(at:moment)
        try Task.checkCancellation()
        let offset = CMTime(seconds:request.offset, preferredTimescale:600000)
        let passed = request.slow == 1 ? after.actualTime : CMTimeMultiplyByFloat64(after.actualTime, multiplier:1 / request.slow)
        let sourceMoment = CMTimeAdd(passed, offset)
        if let other {
            let image = try await other.image(at:sourceMoment.seconds)
            // Shown in the same video colours as the result, not as a computer picture's
            let shown = after.image.colorSpace.flatMap { image.copy(colorSpace:$0) } ?? image
            try Task.checkCancellation()
            return ComparisonFrames(original:shown,result:after.image,sourceTime:sourceMoment.seconds,resultTime:after.actualTime.seconds)
        }
        let before = try await original.image(at:sourceMoment)
        try Task.checkCancellation()
        return ComparisonFrames(original:before.image, result:after.image,
                                sourceTime:before.actualTime.seconds, resultTime:after.actualTime.seconds)
    }
}

struct ComparisonCanvas: View {
    let pair: ComparisonFrames
    var previews = false
    let zoom: CGFloat
    @Binding var split:Double
    @ViewState private var pan = CGSize.zero
    @GestureState private var translation = CGSize.zero

    private func bounded(_ offset:CGSize, _ size:CGSize) -> CGSize {
        let x = (zoom-1)*size.width/2, y = (zoom-1)*size.height/2
        return CGSize(width:min(x,max(-x,offset.width)),height:min(y,max(-y,offset.height)))
    }

    private func picture(_ image:CGImage, _ size:CGSize) -> some View {
        let offset = CGSize(width:pan.width + translation.width, height:pan.height + translation.height)
        return Image(decorative:image,scale:1)
            .resizable().interpolation(.high).scaledToFit()
            .frame(width:size.width,height:size.height)
            .background(Color.black)
            .scaleEffect(zoom)
            .offset(bounded(offset,size))
            .clipped()
    }

    private func badge(_ label:String, _ image:CGImage) -> some View {
        Text("\(label)  \(image.width) × \(image.height)")
            .font(.caption.weight(.medium)).foregroundColor(.white).monospacedDigit()
            .padding(.vertical,5).padding(.horizontal,9).background(.black.opacity(0.72),in:Capsule())
    }

    var body: some View {
        GeometryReader { proxy in
            let size = proxy.size
            let edge = CGFloat(split)*size.width
            ZStack(alignment:.topLeading) {
                ZStack {
                    picture(pair.result,size)
                    picture(pair.original,size)
                        .mask(alignment:.leading) { Rectangle().frame(width:edge) }
                }
                .contentShape(Rectangle())
                .gesture(DragGesture().updating($translation) { value, state, _ in
                    state = value.translation
                }.onEnded { value in
                    pan = bounded(CGSize(width:pan.width+value.translation.width,
                                         height:pan.height+value.translation.height),size)
                })
                .onTapGesture(count:2) { pan = .zero }
                HStack {
                    if split > 0.24 { badge(previews ? "Earlier" : "Original",pair.original) }
                    Spacer()
                    if split < 0.76 { badge(previews ? "Latest" : "Result",pair.result) }
                }.padding(12).allowsHitTesting(false)
                ZStack {
                    Rectangle().fill(.white).frame(width:2).shadow(radius:2)
                    Image(systemName:"arrow.left.and.right")
                        .font(.body.bold()).foregroundColor(.black)
                        .frame(width:32,height:32).background(.white,in:Circle()).shadow(radius:3)
                }
                .frame(width:40,height:size.height).contentShape(Rectangle())
                .position(x:edge,y:size.height/2)
                .gesture(DragGesture(minimumDistance:0,coordinateSpace:.named("comparison")).onChanged { event in
                    split = min(1,max(0,Double(event.location.x / max(1,size.width))))
                })
                .accessibilityHidden(true)
            }
            .coordinateSpace(name:"comparison")
        }
        .aspectRatio(CGFloat(pair.result.width)/CGFloat(pair.result.height),contentMode:.fit)
        .clipped()
        .onChange(of:zoom) { _, _ in pan = .zero }
    }
}

// Both video tracks use a single presentation clock. Only the result supplies sound.
struct SplitMovie {
    @MainActor static func make(_ request: ComparisonRequest, share: Double) async throws -> AVPlayerItem {
        let left = AVURLAsset(url:request.source)
        let right = AVURLAsset(url:request.result)
        guard let a = try await left.loadTracks(withMediaType:.video).first,
              let b = try await right.loadTracks(withMediaType:.video).first,
              share.isFinite, request.offset.isFinite, request.offset >= 0 else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let ar = try await a.load(.timeRange)
        let br = try await b.load(.timeRange)
        let start = CMTime(seconds:request.offset, preferredTimescale:600000)
        let remaining = CMTimeSubtract(ar.end,start)
        let length = CMTimeMinimum(br.duration, request.slow == 1 ? remaining : CMTimeMultiplyByFloat64(remaining,multiplier:request.slow))
        guard start >= ar.start, length.isNumeric, length > .zero else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let movie = AVMutableComposition()
        func insert(_ track:AVAssetTrack, _ range:CMTimeRange, _ at:CMTime) throws -> AVMutableCompositionTrack {
            guard let copy = movie.addMutableTrack(withMediaType:track.mediaType,preferredTrackID:kCMPersistentTrackID_Invalid) else {
                throw CocoaError(.fileReadCorruptFile)
            }
            try copy.insertTimeRange(range,of:track,at:at)
            return copy
        }
        let span = CMTimeRange(start:br.start,duration:length)
        let shown = request.slow == 1 ? length : CMTimeMultiplyByFloat64(length,multiplier:1 / request.slow)
        let before = try insert(a,CMTimeRange(start:start,duration:shown),.zero)
        if request.slow != 1 { before.scaleTimeRange(CMTimeRange(start:.zero,duration:shown),toDuration:length) }
        let after = try insert(b,span,.zero)
        if let sound = try await right.loadTracks(withMediaType:.audio).first {
            let audio = CMTimeRangeGetIntersection(span,otherRange:try await sound.load(.timeRange))
            if audio.isValid && !audio.isEmpty {
                _ = try insert(sound,audio,CMTimeSubtract(audio.start,span.start))
            }
        }
        let size = try await b.load(.naturalSize)
        let input = try await a.load(.naturalSize)
        let rotation = try await a.load(.preferredTransform)
        let rect = CGRect(origin:.zero,size:input).applying(rotation)
        let tick = try await b.load(.minFrameDuration)
        guard tick.isNumeric, tick > .zero, min(size.width,size.height,rect.width,rect.height)>0,
              try await b.load(.preferredTransform) == .identity else { throw CocoaError(.fileReadCorruptFile) }
        let base = AVMutableVideoCompositionLayerInstruction(assetTrack:before)
        let origin = CGAffineTransform(translationX:-rect.minX,y:-rect.minY)
        let scale = CGAffineTransform(scaleX:size.width/rect.width,y:size.height/rect.height)
        base.setTransform(rotation.concatenating(origin).concatenating(scale),at:.zero)
        let top = AVMutableVideoCompositionLayerInstruction(assetTrack:after)
        let boundary = min(max(share,0),1)*size.width
        var layers:[AVVideoCompositionLayerInstruction] = [base]
        if boundary < size.width {
            top.setCropRectangle(CGRect(x:boundary,y:0,width:size.width-boundary,height:size.height),at:.zero)
            layers.insert(top,at:0)
        }
        let rule = AVMutableVideoCompositionInstruction()
        rule.timeRange = CMTimeRange(start:.zero,duration:length)
        rule.layerInstructions = layers
        let video = AVMutableVideoComposition()
        video.frameDuration = tick
        video.renderSize = size
        video.instructions = [rule]
        let item = AVPlayerItem(asset:movie)
        item.videoComposition = video
        return item
    }
}


struct ComparisonSheet: View {
    let request: ComparisonRequest
    @Environment(\.dismiss) private var dismiss
    @ViewState private var reader:ComparisonReader?
    @ViewState private var pair:ComparisonFrames?
    @ViewState private var failed = false
    @ViewState private var loading = true
    @ViewState private var split = 0.5
    @ViewState private var zoom:CGFloat = 1
    @ViewState private var position:Double
    @ViewState private var playing = false
    @ViewState private var movie:AVPlayer?
    @ViewState private var movieError = false

    private func freeze() {
        movie?.pause()
        if let t = movie?.currentTime().seconds, t.isFinite, let reader {
            position = max(0,min(reader.last,t))
        }
        movie?.replaceCurrentItem(with:nil)
        movie = nil
        playing = false
    }

    init(request:ComparisonRequest) {
        self.request = request
        _position = ViewState(initialValue:request.position)
    }

    private func step(_ delta:Int) {
        guard let reader else { return }
        position = reader.step(from:pair?.resultTime ?? position, by:delta)
    }

    var body: some View {
        VStack(spacing:14) {
            HStack {
                Label(request.previews ? "Compare previews" : "Compare",systemImage:"rectangle.split.2x1").font(.title3.bold())
                Spacer()
                if playing {
                    Text("Result audio only").foregroundStyle(.secondary)
                } else if let pair {
                    Text(String(format:request.previews ? "Earlier %.3f s    Latest %.3f s" : "Original %.3f s    Result %.3f s",pair.sourceTime,pair.resultTime))
                        .foregroundStyle(.secondary).monospacedDigit()
                }
                Button(playing ? "Inspect frame" : "Play split") {
                    if playing { freeze() }
                    else { movieError = false; playing = true }
                }.help(reader?.other == nil ? "Play both versions side by side, or stop on one frame."
                          : "This Mac can't play the original's format, but you can compare frame by frame.").disabled(!playing && (loading || failed || reader?.other != nil))
                Picker("Zoom",selection:$zoom) {
                    Text("Fit").tag(CGFloat(1))
                    Text("2×").tag(CGFloat(2))
                    Text("4×").tag(CGFloat(4))
                }.pickerStyle(.segmented).labelsHidden().help("Look closer. Drag the picture to move around.").disabled(playing)
            }
            if request.previews {
                HStack {
                    Text(request.source.lastPathComponent).help(request.source.path)
                    Spacer()
                    Text(request.result.lastPathComponent).help(request.result.path)
                }.font(.caption).lineLimit(1).truncationMode(.middle)
            }
            ZStack {
                Color.black
                if playing {
                    if let movie, let item = movie.currentItem {
                        VideoPlayer(player:movie)
                            .onReceive(item.publisher(for: \.status)) { status in
                                if status == .failed && self.movie === movie { movieError = true; freeze() }
                            }
                    } else { ProgressView().colorScheme(.dark) }
                } else if failed {
                    VStack(spacing:8) {
                        Image(systemName:"film").font(.title)
                        Text("Could not read both frames here.").bold()
                        Text("Try another time or check that both files play on this Mac.")
                    }.foregroundColor(.white)
                } else if let pair {
                    ComparisonCanvas(pair:pair,previews:request.previews,zoom:zoom,split:$split)
                }
                if loading { ProgressView().colorScheme(.dark) }
            }.clipShape(RoundedRectangle(cornerRadius:10))
            HStack {
                Button(request.previews ? "Earlier" : "Original") { split = 1 }.help("Show only the version before.")
                Slider(value:$split,in:0...1).accessibilityLabel(request.previews ? "Earlier preview share" : "Original image share")
                    .help("Drag to show more of either version.")
                Button(request.previews ? "Latest" : "Result") { split = 0 }.help("Show only the newest version.")
                Divider().frame(height:18)
                Button("Center") { split = 0.5 }.help("Split the picture evenly.")
            }.disabled(playing)
            HStack {
                Button(action:{ step(-1) }) { Image(systemName:"backward.frame") }
                    .help("Previous frame")
                    .accessibilityLabel("Previous frame").disabled(loading || position <= 0)
                Slider(value:$position,in:0...max(0.001,reader?.last ?? position))
                    .help("Move to another moment.").disabled(reader == nil).accessibilityLabel("Time in result")
                Button(action:{ step(1) }) { Image(systemName:"forward.frame") }
                    .help("Next frame")
                    .accessibilityLabel("Next frame").disabled(loading || position >= (reader?.last ?? 0))
            }.disabled(playing)
            HStack {
                Text(movieError ? "Split playback unavailable. Frame inspection is still available." :
                     playing ? "Use Inspect frame to pause and adjust the divider." :
                     zoom > 1 ? "Drag the image to pan. Double-click to recenter." :
                     "Drag the divider to compare. Zoom to inspect details.")
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.defaultAction).help("Close this window.")
            }
        }.padding(20).frame(width:864,height:628).background(Color(nsColor:.windowBackgroundColor))
        .onDisappear { movie?.pause(); movie = nil; playing = false }
        .task(id:playing) {
            guard playing else { return }
            do {
                let item = try await SplitMovie.make(request,share:split)
                try Task.checkCancellation()
                let player = AVPlayer(playerItem:item)
                let current = pair?.resultTime ?? position
                let time = CMTime(seconds: current >= (reader?.last ?? .infinity) ? 0 : current,preferredTimescale:600000)
                movie = player
                let ready = await player.seek(to:time,toleranceBefore:.zero,toleranceAfter:.zero)
                try Task.checkCancellation()
                if ready && movie === player { player.play() }
            } catch {
                if !Task.isCancelled { movieError = true; freeze() }
            }
        }
        .task(id:position) {
            loading = true
            failed = false
            do {
                if reader == nil {
                    let opened = try await ComparisonReader(request)
                    try Task.checkCancellation()
                    reader = opened
                }
                guard let reader else { return }
                if position > reader.last {
                    position = reader.last
                    return
                }
                try await Task.sleep(nanoseconds:70_000_000)
                let frames = try await reader.read(position)
                try Task.checkCancellation()
                pair = frames
                loading = false
            } catch {
                if !Task.isCancelled { pair = nil; failed = true; loading = false }
            }
        }
    }
}
