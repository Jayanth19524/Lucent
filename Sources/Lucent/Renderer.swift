import Metal
import CoreML
import MetalFX
import CoreVideo
import QuartzCore
import ImageIO

struct EnhanceSettings {
    var upscale = true
    var sharpness: Float = 0.5
    var shadows: Float = 0       // 0…1 shadow detail lift
    var compare = false
    var frameGen = true
    var aiFrameGen = true
    var fps120 = false       // 120 fps output (3 generated frames per 30 fps game frame); needs a 120 Hz screen
}

/// Per-second numbers for the stats overlay. Every value is measured, none estimated.
struct StatsSnapshot {
    var inputSize = (0, 0)
    var outputSize = (0, 0)
    var inputFPS = 0.0
    var presentedFPS = 0.0
    var gpuMs = 0.0          // GPU time of this app's passes per frame (average)
    var latencyMs = 0.0      // capture timestamp → frame on screen (average)
    var upscalerActive = false
    var dropped = 0          // frames skipped because no drawable was free
    var uniqueFPS = 0.0      // new pictures per second (the game's real frame rate)
    var generatedFPS = 0.0   // in-between frames generated per second
    var frameGenActive = false
    var recentDiffs: [Int] = []   // changed sample points per frame (developer aid)
    var aiFrames = 0              // generated frames made by RIFE
    var aiMs = 0.0                // AI motion estimate per generated frame (average)
    var aiAvailable = false
    var pacing = ""
    var mode120Blocked = false
}

/// One frame that reached the screen: time since the previous one, and whether it was generated.
struct PaceSample { var gapMs: Float; var generated: Bool }

private struct YUVParams { var fullRange: UInt32; var bt601: UInt32 }
private struct PresentParams { var rectOrigin: SIMD2<Float>; var rectSize: SIMD2<Float>; var sharpness: Float; var splitX: Float; var shadows: Float; var marker: SIMD4<Float>; var markerKind: SIMD4<Float> }

/// Renders each frame the moment it arrives (no display-link wait) to keep latency low.
final class Renderer {
    let device: MTLDevice
    let layer: CAMetalLayer
    private let queue: MTLCommandQueue
    private let yuvPipeline: MTLComputePipelineState
    private let presentPipeline: MTLComputePipelineState
    private var textureCache: CVMetalTextureCache!

    private let renderLock = NSLock()
    private let renderQueue = DispatchQueue(label: "lucent.render", qos: .userInteractive)
    private var pending: (CVPixelBuffer, Double, Double)?   // buffer, capture time, arrival time
    private var renderScheduled = false
    private var _visible = true
    private var frames: [MTLTexture] = []       // ring of real frames (RGB)
    private var currIdx = -1, prevIdx = -1
    private var lastCapIdx = -1                  // the previous captured frame (new or repeat), for per-frame change
    private var currCaptureTime = 0.0
    private var uniqueHistory: [Bool] = []
    private var diffHistory: [Int] = []
    private var faintHistory: [Int] = []    // faint (block-average) changes per captured frame   // changed sample points per captured frame, newest last
    private var interpTextures: [MTLTexture] = []
    private var showPlan: [Float] = []           // pictures still to show for the current game frame (1 = real)
    private var flowFresh = false                // motion for the current frame pair already estimated
    private var dumpPairTag: String?
    private var aiEstimateFresh = false          // AI halfway motion for the current pair is in RIFE's buffers
    private var framesPerGame = 1                // signal frames per game frame (2 = 30 fps game on 60 Hz)
    private var outputsPerArrival = 1            // pictures shown per signal frame (2 in 120 fps mode)
    private var outputsPerSignal = 1             // same, for the display link (under stateLock)
    private var mode120Blocked = false           // 120 fps mode on, but the screen isn't 120 Hz
    var refreshInterval = 1.0 / 60
    private let diffBuffer: MTLBuffer
    private let copyPipeline: MTLComputePipelineState
    private let diffPipeline: MTLComputePipelineState
    private let interpolator: FrameInterpolator
    private let rife: RIFEGenerator?             // AI frame generation for 60 fps; nil = model unavailable
    private let rife120: RIFEGenerator?          // smaller, faster model for 120 fps (3 frames per game frame)
    private var scaler: MTLFXSpatialScaler?
    private var scalerKey: [Int] = []
    private var scalerUnavailable = false
    private var upscaledTexture: MTLTexture?

    private let stateLock = NSLock()
    private var _settings = EnhanceSettings()
    private var counters = (frames: 0, unique: 0, generated: 0, presented: 0, dropped: 0, gpu: 0.0, latency: 0.0, latencyN: 0, ai: 0, aiTime: 0.0)
    // Frame pacing (what the eye sees): gaps between frames actually reaching the screen.
    private var lastPresented = 0.0
    private var gapBuckets = [0, 0, 0, 0]        // <12 ms, 12–21 ms (one 60 Hz frame), 21–30 ms, >30 ms
    private var aiMax = 0.0
    private var lastArrival = 0.0, lastCapture = 0.0
    private var arrivalBuckets = [0, 0, 0, 0], captureBuckets = [0, 0, 0, 0]
    private var fgActive = false
    private var recentDiffs: [Int] = []
    private var dumpRequested = false
    private var recordBurst: (dir: String, burst: Int, left: Int, frames: [(MTLBuffer, Int, Int)])?

    /// Developer aid for quality testing: saves the next `count` consecutive *real* game frames (PNG).
    func recordConsecutiveFrames(count: Int, burst: Int, to dir: String) {
        stateLock.withLock { if recordBurst == nil { recordBurst = (dir, burst, count, []) } }
    }

    private func recordIfRequested(_ frame: MTLTexture) {
        guard var rec = stateLock.withLock({ recordBurst }) else { return }
        let bpr = frame.width * 4
        guard let buf = device.makeBuffer(length: bpr * frame.height, options: .storageModeShared),
              let cb = queue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else { return }
        blit.copy(from: frame, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(), sourceSize: MTLSize(width: frame.width, height: frame.height, depth: 1),
                  to: buf, destinationOffset: 0, destinationBytesPerRow: bpr, destinationBytesPerImage: bpr * frame.height)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        rec.frames.append((buf, frame.width, frame.height))
        rec.left -= 1
        let finished = rec.left == 0 ? rec : nil
        stateLock.withLock { recordBurst = finished == nil ? rec : nil }
        guard let done = finished else { return }
        DispatchQueue.global(qos: .utility).async {   // encode PNGs off the render path
            for (i, (buf, w, h)) in done.frames.enumerated() {
                let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
                guard let provider = CGDataProvider(data: Data(bytes: buf.contents(), count: buf.length) as CFData),
                      let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                                          space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: info, provider: provider,
                                          decode: nil, shouldInterpolate: false, intent: .defaultIntent),
                      let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: done.dir).appendingPathComponent(String(format: "b%02d-%02d.png", done.burst, i)) as CFURL, "public.png" as CFString, 1, nil)
                else { continue }
                CGImageDestinationAddImage(dest, image, nil)
                CGImageDestinationFinalize(dest)
            }
        }
    }
    private var dumpTag = ""
    private var _lastFrameTime = 0.0

    /// Host time the last frame arrived from the source (0 = never).
    var lastFrameTime: Double { stateLock.withLock { _lastFrameTime } }

    /// Developer aid (needs LUCENT_DUMP_DIR): saves the next generated frame with the two real frames around it.
    func requestFrameGenDump(tag: String = "") { stateLock.withLock { dumpRequested = true; dumpTag = tag } }

    private func dump(_ items: [(String, MTLTexture)], to dir: String, after commandBuffer: MTLCommandBuffer) {
        var buffers: [(String, MTLBuffer, Int, Int)] = []
        guard let blit = commandBuffer.makeBlitCommandEncoder() else { return }
        for (name, tex) in items {
            let bpr = tex.width * 4
            guard let buf = device.makeBuffer(length: bpr * tex.height, options: .storageModeShared) else { continue }
            blit.copy(from: tex, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(), sourceSize: MTLSize(width: tex.width, height: tex.height, depth: 1),
                      to: buf, destinationOffset: 0, destinationBytesPerRow: bpr, destinationBytesPerImage: bpr * tex.height)
            buffers.append((name, buf, tex.width, tex.height))
        }
        blit.endEncoding()
        commandBuffer.addCompletedHandler { _ in
            for (name, buf, w, h) in buffers {
                let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
                guard let provider = CGDataProvider(data: Data(bytes: buf.contents(), count: buf.length) as CFData),
                      let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                                          space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: info, provider: provider,
                                          decode: nil, shouldInterpolate: false, intent: .defaultIntent),
                      let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: dir).appendingPathComponent("\(name).png") as CFURL, "public.png" as CFString, 1, nil)
                else { continue }
                CGImageDestinationAddImage(dest, image, nil)
                CGImageDestinationFinalize(dest)
            }
        }
    }
    private var lastSizes = ((0, 0), (0, 0), false)
    private var lastSnapshotTime = CACurrentMediaTime()
    private var pictureRequest: ((CGImage?) -> Void)?

    /// Captures the next displayed frame as it appears on screen (calls back on a Metal thread).
    func capturePicture(_ handler: @escaping (CGImage?) -> Void) {
        stateLock.withLock { pictureRequest = handler }
    }

    var settings: EnhanceSettings {
        get { stateLock.withLock { _settings } }
        set { stateLock.withLock { _settings = newValue } }
    }

    init(layer: CAMetalLayer) throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw SourceError("No Metal GPU available.")
        }
        self.device = device
        self.queue = queue
        self.layer = layer
        layer.device = device
        layer.pixelFormat = .bgra8Unorm
        layer.framebufferOnly = false        // the final compute pass writes straight into the drawable
        layer.maximumDrawableCount = 2       // fewest queued frames = lowest latency
        layer.allowsNextDrawableTimeout = true

        let library = try device.makeLibrary(source: shaderSource + "\n" + frameGenShaderSource + "\n" + rifeShaderSource, options: nil)
        rife = RIFEGenerator(device: device, queue: queue, library: library, name: "RIFE768")
        rife120 = RIFEGenerator(device: device, queue: queue, library: library, name: "RIFE640")
        copyPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "copy_rgb")!)
        diffPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "frame_diff")!)
        interpolator = try FrameInterpolator(device: device, library: library)
        diffBuffer = device.makeBuffer(length: 16, options: .storageModeShared)!
        yuvPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "yuv_to_rgb")!)
        presentPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "present")!)
        CVMetalTextureCacheCreate(nil, nil, device, nil, &textureCache)
    }

    // MARK: Frame path

    /// Called on the capture thread for every frame. Never blocks: the frame goes into a one-slot
    /// mailbox and the render thread always draws the newest one, so a slow display can't stall capture.
    func submit(_ pixelBuffer: CVPixelBuffer, captureTime: Double) {
        let startRender: Bool = stateLock.withLock {
            counters.frames += 1
            _lastFrameTime = CACurrentMediaTime()
            guard _visible else { return false }       // window hidden: count the frame, skip the GPU work
            let now = CACurrentMediaTime()
            func bucket(_ ms: Double) -> Int { ms < 12 ? 0 : ms < 21 ? 1 : ms < 30 ? 2 : 3 }
            if lastArrival > 0 { arrivalBuckets[bucket((now - lastArrival) * 1000)] += 1 }
            if lastCapture > 0 {
                let gap = captureTime - lastCapture
                captureBuckets[bucket(gap * 1000)] += 1
                if gap > 0.008, gap < 0.05 { signalInterval = signalInterval * 0.95 + gap * 0.05 }
            }
            lastArrival = now; lastCapture = captureTime
            pending = (pixelBuffer, captureTime, now)
            if renderScheduled { return false }
            renderScheduled = true
            return true
        }
        guard startRender else { return }
        renderQueue.async { [weak self] in
            guard let self else { return }
            while let (buffer, time, arrival) = self.stateLock.withLock({ () -> (CVPixelBuffer, Double, Double)? in
                defer { self.pending = nil }
                if self.pending == nil { self.renderScheduled = false }
                return self.pending
            }) {
                self.render(buffer, captureTime: time, arrival: arrival)
            }
        }
    }

    /// Whether the window can be seen; when false no frames are drawn.
    var isVisible: Bool {
        get { stateLock.withLock { _visible } }
        set { stateLock.withLock { _visible = newValue; if !newValue { pending = nil } } }
    }

    private func render(_ pixelBuffer: CVPixelBuffer, captureTime: Double, arrival: Double) {
        renderLock.lock(); defer { renderLock.unlock() }
        let settings = self.settings

        let width = CVPixelBufferGetWidth(pixelBuffer), height = CVPixelBufferGetHeight(pixelBuffer)
        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        var retained: [CVMetalTexture] = []   // keep CoreVideo textures alive until the GPU is done

        // 1. Capture buffer (zero-copy wrap) → RGB into a free slot of our 3-frame ring,
        //    and compare it with the last real frame to find the console's repeated frames.
        if frames.first.map({ $0.width != width || $0.height != height }) ?? true {
            frames = (0..<4).map { _ in
                var slot: MTLTexture?
                return texture(&slot, width: width, height: height, format: .rgba8Unorm, usage: [.shaderRead, .shaderWrite])
            }
            currIdx = -1; prevIdx = -1; lastCapIdx = -1; showPlan = []; uniqueHistory = []; diffHistory = []; faintHistory = []
        }
        let newIdx = (0..<4).first { $0 != currIdx && $0 != prevIdx && $0 != lastCapIdx }!
        let frame = frames[newIdx]
        guard let prepare = queue.makeCommandBuffer(), let encoder = prepare.makeComputeCommandEncoder() else { return }
        switch format {
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
            guard let (yTex, yRef) = wrap(pixelBuffer, plane: 0, format: .r8Unorm),
                  let (uvTex, uvRef) = wrap(pixelBuffer, plane: 1, format: .rg8Unorm) else { encoder.endEncoding(); return }
            retained += [yRef, uvRef]
            let matrix = CVBufferCopyAttachment(pixelBuffer, kCVImageBufferYCbCrMatrixKey, nil) as? String
            let bt601 = matrix.map { $0 == (kCVImageBufferYCbCrMatrix_ITU_R_601_4 as String) } ?? (height < 720)
            var params = YUVParams(fullRange: format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ? 1 : 0, bt601: bt601 ? 1 : 0)
            encoder.setComputePipelineState(yuvPipeline)
            encoder.setTextures([yTex, uvTex, frame], range: 0..<3)
            encoder.setBytes(&params, length: MemoryLayout<YUVParams>.stride, index: 0)
            dispatch(encoder, yuvPipeline, width: width, height: height)
        case kCVPixelFormatType_32BGRA:
            guard let (tex, ref) = wrap(pixelBuffer, plane: -1, format: .bgra8Unorm) else { encoder.endEncoding(); return }
            retained.append(ref)
            encoder.setComputePipelineState(copyPipeline)
            encoder.setTextures([tex, frame], range: 0..<2)
            dispatch(encoder, copyPipeline, width: width, height: height)
        default:
            encoder.endEncoding(); return
        }
        // Two counts: change since the previous captured frame (a repeat shows only capture noise), and
        // change since the last frame taken as new (catches slow fades that change little per frame).
        let diffCounter = diffBuffer.contents().bindMemory(to: UInt32.self, capacity: 4)
        diffCounter[0] = 0; diffCounter[1] = 0; diffCounter[2] = 0; diffCounter[3] = 0
        if currIdx >= 0 {
            encoder.setComputePipelineState(diffPipeline)
            for (ref, offset) in [(lastCapIdx >= 0 ? lastCapIdx : currIdx, 0), (currIdx, 8)] {
                encoder.setTextures([frame, frames[ref]], range: 0..<2)
                encoder.setBuffer(diffBuffer, offset: offset, index: 0)
                dispatch(encoder, diffPipeline, width: (width + 1) / 2, height: (height + 1) / 2)
            }
        }
        encoder.endEncoding()
        prepare.commit()
        prepare.waitUntilCompleted()   // ~0.2 ms; we must know "new or repeat" before choosing what to show
        addGPUTime(prepare)

        // 2. Pace: real new frame → show the generated in-between first, the real one on the next repeat.
        // A repeat differs from the frame before it only by capture noise. Tiny real changes (a slider moving,
        // a digit changing, an in-game TV in a calm scene) must still count as new, or the picture freezes on
        // a stale frame. So the bar follows the measured noise: the low end of the recent per-frame changes
        // is the repeats' noise (at 30 fps on a 60 Hz signal half the frames are repeats).
        let samples = ((width + 1) / 2) * ((height + 1) / 2)
        let step = Int(diffCounter[0]), sinceNew = Int(diffCounter[2])
        let faintStep = Int(diffCounter[1]), faintSinceNew = Int(diffCounter[3])
        diffHistory.append(step)
        if diffHistory.count > 60 { diffHistory.removeFirst() }
        faintHistory.append(faintStep)
        if faintHistory.count > 60 { faintHistory.removeFirst() }
        let noise = diffHistory.count >= 12 ? diffHistory.sorted()[diffHistory.count / 5] : samples / 400
        // Noise is capped so a game running at the full signal rate, where every frame is new, can't push
        // the bar up and get its calm frames taken for repeats.
        let threshold = min(samples / 40, max(samples / 40000, 3 * min(noise, samples / 850) + 12))
        // Faint changes are noisier (the card's ±1-code noise), so they only count when a large area moves:
        // a dark box or a whole dark scene stepping in brightness.
        let faintNoise = faintHistory.count >= 12 ? faintHistory.sorted()[faintHistory.count / 5] : samples / 100
        let faintThreshold = max(3 * faintNoise + samples / 200, samples / 100)
        let isNew = currIdx < 0 || step > threshold || sinceNew > max(threshold * 2, samples / 4000)
            || faintStep > faintThreshold || faintSinceNew > faintThreshold * 2
        lastCapIdx = newIdx
        stateLock.withLock { recentDiffs.append(step); recentDiffs.append(faintStep); if recentDiffs.count > 12 { recentDiffs.removeFirst(2) } }
        uniqueHistory.append(isNew)
        if uniqueHistory.count > 60 { uniqueHistory.removeFirst() }
        let uniqueRatio = Double(uniqueHistory.filter { $0 }.count) / Double(uniqueHistory.count)
        // Generate when the game clearly runs below the signal rate (30 fps on 60 Hz: 1 frame between), or
        // in 120 fps mode on a 120 Hz screen (2 shown per signal frame: 30 → 120 or 60 → 120).
        let screen120 = refreshInterval <= 1.0 / 110
        outputsPerArrival = settings.fps120 && screen120 ? 2 : 1
        framesPerGame = uniqueRatio <= 0.7 ? 2 : 1
        let generating = settings.frameGen && uniqueHistory.count >= 20
            && (framesPerGame == 2 || (outputsPerArrival == 2 && uniqueRatio >= 0.85))
        stateLock.withLock { mode120Blocked = settings.fps120 && !screen120 }
        stateLock.withLock {
            if isNew { counters.unique += 1 }
            fgActive = generating
        }
        if isNew { recordIfRequested(frame) }

        if isNew {
            prevIdx = currIdx; currIdx = newIdx; currCaptureTime = captureTime
            flowFresh = false; aiEstimateFresh = false; dumpPairTag = nil
            cycleAnchor = arrival; cycleIndex = 0
            // What to show for this game frame: in-between times, then the real frame (t = 1).
            let n = generating && prevIdx >= 0 ? framesPerGame * outputsPerArrival : 1
            showPlan = (1..<max(n, 1)).map { Float($0) / Float(n) } + [1]
        } else if showPlan.isEmpty {
            return                               // an exact repeat: nothing new to draw, save the GPU
        }
        let take = generating ? outputsPerArrival : 1
        let items = Array(showPlan.prefix(take))
        showPlan.removeFirst(items.count)
        let outInterval = stateLock.withLock { () -> Double in
            outputsPerSignal = generating ? outputsPerArrival : 1
            return signalInterval / Double(outputsPerSignal)
        }
        // Each picture's place in time: game frame arrival + its position × the output interval. The display
        // link shows it a fixed (self-tuning) delay after that, so pictures stay evenly spaced even though
        // the AI makes some of them back to back.
        func nextSlot() -> Double { defer { cycleIndex += 1 }; return cycleAnchor + Double(cycleIndex) * outInterval }

        for (i, t) in items.enumerated() {
            let commandBuffer = queue.makeCommandBuffer()!
            let isLast = i == items.count - 1
            if t >= 1 {
                emit(frames[currIdx], commandBuffer: commandBuffer, retained: retained, width: width, height: height,
                     settings: settings, shownCaptureTime: currCaptureTime, arrival: arrival, slot: nextSlot())
                continue
            }
            if interpTextures.count != 3 || interpTextures[0].width != width || interpTextures[0].height != height {
                interpTextures = (0..<3).compactMap { _ in
                    var slot: MTLTexture?
                    return texture(&slot, width: width, height: height, format: .rgba8Unorm, usage: [.shaderRead, .shaderWrite])
                }
            }
            let out = interpTextures[i % interpTextures.count]
            let a = frames[prevIdx], b = frames[currIdx]
            let aiStart = CACurrentMediaTime()
            // Default: one AI run (halfway) per game frame; other in-between times reuse its motion.
            // LUCENT_AI_EVERY_FRAME=1: a separate AI run per in-between frame (smaller model; for comparison).
            let perFrameAI = outputsPerArrival > 1 && rife120 != nil && ProcessInfo.processInfo.environment["LUCENT_AI_EVERY_FRAME"] == "1"
            let model = perFrameAI ? rife120 : rife
            let estimateT: Float = perFrameAI ? t : 0.5
            let needEstimate = perFrameAI || !aiEstimateFresh
            var aiOK = false
            if settings.aiFrameGen, let model {
                aiOK = needEstimate ? model.estimate(from: a, to: b, t: estimateT, reuseInputs: flowFresh) : true
                if aiOK {
                    if needEstimate {
                        aiEstimateFresh = true
                        let now = CACurrentMediaTime()
                        stateLock.withLock { counters.ai += 1; counters.aiTime += now - aiStart; aiMax = max(aiMax, now - aiStart) }
                    }
                    model.encodeBlend(commandBuffer, from: a, to: b, into: out, t: t, estimatedT: estimateT)
                }
            }
            if !aiOK {
                interpolator.encode(commandBuffer, from: a, to: b, into: out, t: t, reuseMotion: flowFresh)
            }
            flowFresh = true
            if let dir = ProcessInfo.processInfo.environment["LUCENT_DUMP_DIR"] {
                // Developer aid: save every in-between frame of one frame pair plus both real frames.
                if dumpPairTag == nil, stateLock.withLock({ () -> Bool in defer { dumpRequested = false }; return dumpRequested }) {
                    let tag = stateLock.withLock { dumpTag }
                    dumpPairTag = tag
                    dump([("\(tag)1-real-before", a), ("\(tag)3-real-after", b)], to: dir, after: commandBuffer)
                }
                if let tag = dumpPairTag { dump([("\(tag)2-generated-t\(Int((t * 100).rounded()))", out)], to: dir, after: commandBuffer) }
            }
            stateLock.withLock { counters.generated += 1 }
            emit(out, commandBuffer: commandBuffer, retained: retained, width: width, height: height,
                 settings: settings, shownCaptureTime: nil, arrival: arrival, slot: nextSlot())
            // The AI writes its motion into shared buffers: the blend must finish before the next estimate.
            if !isLast && perFrameAI { commandBuffer.waitUntilCompleted() }
        }
    }

    /// Upscale + sharpen one picture and hand it to the screen (display link queue or a drawable).
    private func emit(_ source: MTLTexture, commandBuffer: MTLCommandBuffer, retained: [CVMetalTexture], width: Int, height: Int,
                      settings: EnhanceSettings, shownCaptureTime: Double?, arrival: Double, slot: Double) {
        // 2. Where the finished picture goes. V-Sync on: an output texture the display link shows on an
        //    exact refresh rhythm (smooth). V-Sync off: straight into a drawable (lowest latency, may tear).
        let paced = isPaced
        var drawable: CAMetalDrawable?
        let target: MTLTexture
        if paced {
            let size = layer.drawableSize
            guard let t = acquireOutputTexture(width: Int(size.width), height: Int(size.height)) else {
                stateLock.withLock { counters.dropped += 1 }
                return
            }
            target = t
        } else {
            guard let d = layer.nextDrawable() else {
                stateLock.withLock { counters.dropped += 1 }
                return
            }
            drawable = d
            target = d.texture
        }
        let outW = target.width, outH = target.height
        let scale = min(Double(outW) / Double(width), Double(outH) / Double(height))
        let rectW = max(1, Int((Double(width) * scale).rounded())), rectH = max(1, Int((Double(height) * scale).rounded()))
        let rectX = (outW - rectW) / 2, rectY = (outH - rectH) / 2

        // 3. MetalFX spatial upscale to exactly the on-screen picture size.
        var enhanced = source
        var upscaled = false
        if settings.upscale, rectW > width, rectH > height,
           let scaler = spatialScaler(inW: width, inH: height, format: source.pixelFormat, outW: rectW, outH: rectH),
           let output = upscaledTexture {
            scaler.colorTexture = source
            scaler.outputTexture = output
            scaler.inputContentWidth = width
            scaler.inputContentHeight = height
            scaler.encode(commandBuffer: commandBuffer)
            enhanced = output
            upscaled = true
        }

        // 4. Sharpen + letterbox + compare split.
        var params = PresentParams(
            rectOrigin: SIMD2(Float(rectX), Float(rectY)), rectSize: SIMD2(Float(rectW), Float(rectH)),
            sharpness: settings.sharpness, splitX: settings.compare ? Float(rectX) + Float(rectW) / 2 : -1,
            shadows: settings.shadows, marker: .zero, markerKind: .zero)
        let isGenerated = shownCaptureTime == nil
        if showMarkers {
            // Frame markers for an outside check (e.g. a phone's slow-motion video): the top block steps
            // through 8 colours, one per frame shown, so a skipped or repeated frame is visible; the
            // bottom block is cyan for AI/generated frames and white for real game frames.
            let palette: [SIMD4<Float>] = [[1, 0, 0, 1], [1, 0.5, 0, 1], [1, 1, 0, 1], [0, 1, 0, 1],
                                           [0, 0.6, 1, 1], [0, 0, 1, 1], [0.6, 0, 1, 1], [1, 0, 1, 1]]
            let serial = stateLock.withLock { () -> Int in frameSerial += 1; return frameSerial }
            params.marker = palette[serial % palette.count]
            params.markerKind = isGenerated ? [0, 1, 1, 1] : [1, 1, 1, 1]
        }
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(presentPipeline)
        encoder.setTextures([enhanced, source, target], range: 0..<3)
        encoder.setBytes(&params, length: MemoryLayout<PresentParams>.stride, index: 0)
        dispatch(encoder, presentPipeline, width: outW, height: outH)
        encoder.endEncoding()

        // Optional: copy the finished picture (without letterbox bars) for "Save Picture".
        var capture: (MTLBuffer, Int, (CGImage?) -> Void)?
        if let handler = stateLock.withLock({ () -> ((CGImage?) -> Void)? in defer { pictureRequest = nil }; return pictureRequest }) {
            let bytesPerRow = rectW * 4
            if let buffer = device.makeBuffer(length: bytesPerRow * rectH, options: .storageModeShared),
               let blit = commandBuffer.makeBlitCommandEncoder() {
                blit.copy(from: target, sourceSlice: 0, sourceLevel: 0,
                          sourceOrigin: MTLOrigin(x: rectX, y: rectY, z: 0), sourceSize: MTLSize(width: rectW, height: rectH, depth: 1),
                          to: buffer, destinationOffset: 0, destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: bytesPerRow * rectH)
                blit.endEncoding()
                capture = (buffer, rectW, handler)
            } else {
                handler(nil)
            }
        }

        stateLock.withLock { lastSizes = ((width, height), (rectW, rectH), upscaled) }
        let entry = OutFrame(texture: target, captureTime: shownCaptureTime, generated: isGenerated)
        entry.arrival = arrival
        entry.slot = slot
        let slotIndex = cycleIndex - 1
        if paced {
            stateLock.withLock { outQueue.append(entry) }
        } else if let drawable {
            drawable.addPresentedHandler { [weak self] d in self?.notePresented(d.presentedTime, captureTime: shownCaptureTime, generated: isGenerated) }
        }
        commandBuffer.addCompletedHandler { [weak self] cb in
            _ = retained
            if let (buffer, w, handler) = capture {
                let h = buffer.length / (w * 4)
                let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
                let data = Data(bytes: buffer.contents(), count: buffer.length)
                let image = CGDataProvider(data: data as CFData).flatMap {
                    CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: info, provider: $0,
                            decode: nil, shouldInterpolate: false, intent: .defaultIntent)
                }
                handler(image)
            }
            guard let self else { return }
            if paced {
                let now = CACurrentMediaTime()
                self.stateLock.withLock {
                    entry.ready = true; entry.readyAt = now
                    // How late after its slot each picture is ready; the 95th percentile sets the delay.
                    self.readyLag.append(now - slot)
                    let k = min(slotIndex, 3)
                    self.lagStats[k].sum += now - slot; self.lagStats[k].n += 1; self.lagStats[k].max = max(self.lagStats[k].max, now - slot)
                    if self.readyLag.count > 120 { self.readyLag.removeFirst() }
                    let sorted = self.readyLag.sorted()
                    self.showDelay = min(0.05, max(0, sorted[min(sorted.count - 1, sorted.count * 95 / 100)] + 0.001))
                }
            }
            self.addGPUTime(cb)
        }
        if let drawable { commandBuffer.present(drawable) }
        commandBuffer.commit()
    }

    // MARK: Display-paced presentation

    /// A finished picture waiting to be shown by the display link.
    private final class OutFrame {
        let texture: MTLTexture
        let captureTime: Double?
        let generated: Bool
        var arrival = 0.0, readyAt = 0.0, slot = 0.0
        var ready = false                     // GPU finished (guarded by stateLock)
        init(texture: MTLTexture, captureTime: Double?, generated: Bool) {
            self.texture = texture; self.captureTime = captureTime; self.generated = generated
        }
    }

    private final class DisplayPacer: NSObject, CAMetalDisplayLinkDelegate {
        let tick: (CAMetalDisplayLink.Update) -> Void
        init(_ tick: @escaping (CAMetalDisplayLink.Update) -> Void) { self.tick = tick }
        func metalDisplayLink(_ link: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) { tick(update) }
    }

    private var outRing: [MTLTexture] = []
    private var outQueue: [OutFrame] = []
    private var onScreenCopy: Set<ObjectIdentifier> = []   // ring textures still being copied to the screen
    private var displayLink: CAMetalDisplayLink?
    private var pacer: DisplayPacer?
    private var lastTickTarget = 0.0, lastShownTarget = 0.0
    private var stage = (0.0, 0.0, 0.0, 0.0, 0.0, n: 0)   // latency breakdown for real frames
    private var tickLead = 0.0, tickLeadN = 0
    private var readyLag: [Double] = [], showDelay = 0.012
    private var diag = (ticks: 0, empty: 0, notReady: 0, early: 0, late: 0, ringFull: 0)
    private var lagStats = Array(repeating: (sum: 0.0, n: 0, max: 0.0), count: 4)
    private var cycleAnchor = 0.0, cycleIndex = 0
    private var frameSerial = 0
    private var paceHistory: [PaceSample] = []
    private var _showMarkers = false

    /// Coloured frame markers in the picture's left edge (for slow-motion video checks).
    var showMarkers: Bool {
        get { stateLock.withLock { _showMarkers } }
        set { stateLock.withLock { _showMarkers = newValue } }
    }

    /// The time between the last (up to) 240 frames that reached the screen, oldest first.
    func pacingHistory() -> [PaceSample] { stateLock.withLock { paceHistory } }
    private var signalInterval = 1.0 / 60                  // source frame interval (from card timestamps)
    private var _paced = false

    /// V-Sync on = frames shown by a display link on an exact refresh rhythm (smooth).
    var isPaced: Bool {
        get { stateLock.withLock { _paced } }
        set {
            stateLock.withLock { _paced = newValue; outQueue.removeAll(); lastShownTarget = 0 }
            if newValue { startDisplayLink() } else { displayLink?.isPaused = true }
        }
    }

    private func startDisplayLink() {
        if let link = displayLink { link.isPaused = false; return }
        let pacer = DisplayPacer { [weak self] update in self?.displayTick(update) }
        self.pacer = pacer
        layer.maximumDrawableCount = 3
        let ready = DispatchSemaphore(value: 0)
        let layer = self.layer
        let thread = Thread { [weak self] in
            let link = CAMetalDisplayLink(metalLayer: layer)
            link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
            link.preferredFrameLatency = Float(ProcessInfo.processInfo.environment["LUCENT_FRAME_LATENCY"] ?? "") ?? 2   // 1–3 measured the same; full screen saves ~17 ms vs a window
            link.delegate = pacer
            link.add(to: .current, forMode: .default)
            self?.displayLink = link
            ready.signal()
            RunLoop.current.run()
        }
        thread.name = "lucent.display"
        thread.qualityOfService = .userInteractive
        thread.start()
        ready.wait()
    }

    /// One display refresh: show the next finished picture once its time slot (plus the self-tuning delay)
    /// has come and one output interval has passed since the last. Keeps gaps even; slips only if late.
    private func displayTick(_ update: CAMetalDisplayLink.Update) {
        let target = update.targetPresentationTimestamp
        let next: OutFrame? = stateLock.withLock {
            let refresh = lastTickTarget > 0 ? min(0.034, max(0.004, target - lastTickTarget)) : 1.0 / 120
            lastTickTarget = target
            let interval = signalInterval / Double(outputsPerSignal)
            let now = CACurrentMediaTime()
            // Fallen behind (after a hitch): drop pictures whose time is long gone, keep latency bounded.
            while outQueue.count > 1, outQueue[0].ready, outQueue[1].ready, now > outQueue[1].slot + showDelay + interval {
                outQueue.removeFirst(); diag.late += 1
            }
            diag.ticks += 1
            guard let first = outQueue.first else { diag.empty += 1; return nil }
            guard first.ready else { diag.notReady += 1; return nil }
            let spaced = lastShownTarget == 0 || target - lastShownTarget >= interval - refresh * 0.5 || target - lastShownTarget > 0.1
            let onTime = now >= first.slot + showDelay - refresh * 0.5
            guard spaced && onTime else { if spaced { diag.early += 1 }; return nil }
            outQueue.removeFirst()
            lastShownTarget = target
            onScreenCopy.insert(ObjectIdentifier(first.texture))
            return first
        }
        guard let frame = next else { return }
        guard let cb = queue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else {
            stateLock.withLock { _ = onScreenCopy.remove(ObjectIdentifier(frame.texture)) }
            return
        }
        let dst = update.drawable.texture
        let w = min(dst.width, frame.texture.width), h = min(dst.height, frame.texture.height)
        blit.copy(from: frame.texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(),
                  sourceSize: MTLSize(width: w, height: h, depth: 1),
                  to: dst, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin())
        blit.endEncoding()
        let captureTime = frame.captureTime, generated = frame.generated
        let now = CACurrentMediaTime()
        stateLock.withLock { tickLead += update.targetTimestamp - now; tickLeadN += 1 }
        if let ct = captureTime, frame.arrival > 0 {
            stateLock.withLock {
                stage.0 += frame.arrival - ct; stage.1 += frame.readyAt - frame.arrival
                stage.2 += now - frame.readyAt; stage.3 += target - now; stage.n += 1
            }
        }
        update.drawable.addPresentedHandler { [weak self] d in
            if captureTime != nil, d.presentedTime > 0 { self?.stateLock.withLock { self?.stage.4 += d.presentedTime - target } }
            self?.notePresented(d.presentedTime, captureTime: captureTime, generated: generated)
        }
        let id = ObjectIdentifier(frame.texture)
        cb.addCompletedHandler { [weak self] _ in
            guard let self else { return }
            self.stateLock.withLock { _ = self.onScreenCopy.remove(id) }
        }
        cb.present(update.drawable)
        cb.commit()
    }

    /// A free output texture at the drawable size (ring of 8); reuses the oldest waiting one if needed.
    private func acquireOutputTexture(width: Int, height: Int) -> MTLTexture? {
        stateLock.withLock {
            if outRing.first.map({ $0.width != width || $0.height != height }) ?? true {
                outRing = (0..<8).compactMap { _ in
                    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: layer.pixelFormat, width: max(1, width), height: max(1, height), mipmapped: false)
                    d.usage = [.shaderRead, .shaderWrite, .renderTarget]
                    d.storageMode = .private
                    return device.makeTexture(descriptor: d)
                }
                outQueue.removeAll()
            }
            let used = Set(outQueue.map { ObjectIdentifier($0.texture) }).union(onScreenCopy)
            if let free = outRing.first(where: { !used.contains(ObjectIdentifier($0)) }) { return free }
            guard let oldest = outQueue.first, oldest.ready else { return nil }
            outQueue.removeFirst(); diag.ringFull += 1   // display fell behind: drop the oldest waiting frame
            return oldest.texture
        }
    }

    private func notePresented(_ time: Double, captureTime: Double?, generated: Bool) {
        guard time > 0 else { return }
        stateLock.withLock {
            if lastPresented > 0 {
                let gap = (time - lastPresented) * 1000
                gapBuckets[gap < 12 ? 0 : gap < 21 ? 1 : gap < 30 ? 2 : 3] += 1
                if gap < 250 {
                    paceHistory.append(PaceSample(gapMs: Float(gap), generated: generated))
                    if paceHistory.count > 240 { paceHistory.removeFirst(paceHistory.count - 240) }
                }
            }
            lastPresented = time
            counters.presented += 1
            if let t = captureTime {
                let latency = time - t
                if latency > 0, latency < 1 { counters.latency += latency; counters.latencyN += 1 }
            }
        }
    }

    private func addGPUTime(_ cb: MTLCommandBuffer) {
        let gpu = cb.gpuEndTime - cb.gpuStartTime
        guard gpu > 0 else { return }
        stateLock.withLock { counters.gpu += gpu }
    }

    /// Returns averages since the last call and resets the counters.
    func takeSnapshot() -> StatsSnapshot {
        stateLock.withLock {
            let now = CACurrentMediaTime()
            let elapsed = max(now - lastSnapshotTime, 1e-3)
            lastSnapshotTime = now
            var s = StatsSnapshot()
            s.inputSize = lastSizes.0
            s.outputSize = lastSizes.1
            s.upscalerActive = lastSizes.2
            s.inputFPS = Double(counters.frames) / elapsed
            s.presentedFPS = Double(counters.presented) / elapsed
            s.gpuMs = counters.presented > 0 ? counters.gpu / Double(counters.presented) * 1000 : 0
            s.uniqueFPS = Double(counters.unique) / elapsed
            s.generatedFPS = Double(counters.generated) / elapsed
            s.frameGenActive = fgActive
            s.recentDiffs = recentDiffs
            s.latencyMs = counters.latencyN > 0 ? counters.latency / Double(counters.latencyN) * 1000 : 0
            s.dropped = counters.dropped
            s.aiFrames = counters.ai
            s.aiMs = counters.ai > 0 ? counters.aiTime / Double(counters.ai) * 1000 : 0
            s.aiAvailable = rife != nil
            s.mode120Blocked = mode120Blocked
            s.pacing = String(format: "gaps <12:%d 16:%d 25:%d 33+:%d · queue %d · show delay %.1f ms · AI max %.1f ms",
                              gapBuckets[0], gapBuckets[1], gapBuckets[2], gapBuckets[3], outQueue.count, showDelay * 1000, aiMax * 1000)
            if stage.n > 0 {
                let k = 1000 / Double(stage.n)
                s.pacing += String(format: " · latency: card→app %.1f, app→ready %.1f, ready→tick %.1f, tick→target %.1f, target→shown %.1f ms",
                                   stage.0 * k, stage.1 * k, stage.2 * k, stage.3 * k, stage.4 * k)
            }
            if tickLeadN > 0 { s.pacing += String(format: " · render deadline in %.1f ms", tickLead / Double(tickLeadN) * 1000) }
            stage = (0, 0, 0, 0, 0, 0); tickLead = 0; tickLeadN = 0
            s.pacing += " · ready lag by position " + lagStats.map { $0.n > 0 ? String(format: "%.0f/%.0f", $0.sum / Double($0.n) * 1000, $0.max * 1000) : "-" }.joined(separator: " ")
            lagStats = Array(repeating: (0, 0, 0), count: 4)
            s.pacing += " · ticks \(diag.ticks) empty \(diag.empty) notReady \(diag.notReady) waitSlot \(diag.early) lateDrop \(diag.late) ringFull \(diag.ringFull) noDrawable \(counters.dropped)"
            diag = (0, 0, 0, 0, 0, 0)
            s.pacing += " · arrival gaps \(arrivalBuckets) · card timestamp gaps \(captureBuckets)"
            gapBuckets = [0, 0, 0, 0]; aiMax = 0; arrivalBuckets = [0, 0, 0, 0]; captureBuckets = [0, 0, 0, 0]
            counters = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            return s
        }
    }

    func clear() {
        renderLock.withLock {
            stateLock.withLock { lastSizes = ((0, 0), (0, 0), false) }
            if isPaced {
                stateLock.withLock { outQueue.removeAll() }
                let size = layer.drawableSize
                guard let t = acquireOutputTexture(width: Int(size.width), height: Int(size.height)),
                      let cb = queue.makeCommandBuffer() else { return }
                let pass = MTLRenderPassDescriptor()
                pass.colorAttachments[0].texture = t
                pass.colorAttachments[0].loadAction = .clear
                pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
                pass.colorAttachments[0].storeAction = .store
                cb.makeRenderCommandEncoder(descriptor: pass)?.endEncoding()
                let entry = OutFrame(texture: t, captureTime: nil, generated: false)
                stateLock.withLock { outQueue.append(entry) }
                cb.addCompletedHandler { [weak self] _ in self?.stateLock.withLock { entry.ready = true } }
                cb.commit()
                return
            }
            guard let drawable = layer.nextDrawable(), let cb = queue.makeCommandBuffer() else { return }
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = drawable.texture
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
            pass.colorAttachments[0].storeAction = .store
            cb.makeRenderCommandEncoder(descriptor: pass)?.endEncoding()
            cb.present(drawable)
            cb.commit()
        }
    }

    // MARK: Helpers

    private func wrap(_ buffer: CVPixelBuffer, plane: Int, format: MTLPixelFormat) -> (MTLTexture, CVMetalTexture)? {
        let p = max(plane, 0)
        let w = plane < 0 ? CVPixelBufferGetWidth(buffer) : CVPixelBufferGetWidthOfPlane(buffer, p)
        let h = plane < 0 ? CVPixelBufferGetHeight(buffer) : CVPixelBufferGetHeightOfPlane(buffer, p)
        var ref: CVMetalTexture?
        guard CVMetalTextureCacheCreateTextureFromImage(nil, textureCache, buffer, nil, format, w, h, p, &ref) == kCVReturnSuccess,
              let ref, let tex = CVMetalTextureGetTexture(ref) else { return nil }
        return (tex, ref)
    }

    private func texture(_ slot: inout MTLTexture?, width: Int, height: Int, format: MTLPixelFormat, usage: MTLTextureUsage) -> MTLTexture {
        if let t = slot, t.width == width, t.height == height, t.pixelFormat == format { return t }
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
        d.usage = usage
        d.storageMode = .private
        let t = device.makeTexture(descriptor: d)!
        slot = t
        return t
    }

    private func spatialScaler(inW: Int, inH: Int, format: MTLPixelFormat, outW: Int, outH: Int) -> MTLFXSpatialScaler? {
        let key = [inW, inH, Int(format.rawValue), outW, outH]
        if key == scalerKey { return scaler }
        scalerKey = key
        scaler = nil
        upscaledTexture = nil
        guard MTLFXSpatialScalerDescriptor.supportsDevice(device) else { scalerUnavailable = true; return nil }
        let desc = MTLFXSpatialScalerDescriptor()
        desc.inputWidth = inW; desc.inputHeight = inH
        desc.outputWidth = outW; desc.outputHeight = outH
        desc.colorTextureFormat = format
        desc.outputTextureFormat = format
        desc.colorProcessingMode = .perceptual   // capture/stream video is gamma-encoded SDR
        guard let s = desc.makeSpatialScaler(device: device) else {
            NSLog("Lucent: MetalFX can't scale \(inW)×\(inH) → \(outW)×\(outH); using bilinear")
            return nil
        }
        var slot: MTLTexture?
        upscaledTexture = texture(&slot, width: outW, height: outH, format: format, usage: s.outputTextureUsage.union(.shaderRead))
        scaler = s
        return s
    }

    private func dispatch(_ encoder: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState, width: Int, height: Int) {
        let w = pipeline.threadExecutionWidth
        let h = max(1, pipeline.maxTotalThreadsPerThreadgroup / w)
        encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
    }
}
