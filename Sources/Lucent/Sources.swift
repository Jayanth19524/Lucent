import AVFoundation
import ScreenCaptureKit
import CoreVideo

/// A live video source. Frames are delivered on the source's own high-priority queue
/// together with the host time (seconds, CACurrentMediaTime base) at which the frame was captured.
protocol FrameSource: AnyObject {
    var displayName: String { get }
    var frameHandler: ((CVPixelBuffer, Double) -> Void)? { get set }
    func start(completion: @escaping (Error?) -> Void)
    func stop()
}

struct SourceError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

// MARK: - Capture card / camera (AVFoundation)

final class CaptureDeviceSource: NSObject, FrameSource, AVCaptureVideoDataOutputSampleBufferDelegate {
    let device: AVCaptureDevice
    var frameHandler: ((CVPixelBuffer, Double) -> Void)?
    var displayName: String { device.localizedName }
    private(set) var modeDescription = ""
    /// Developer aid: capture format and the darkest/brightest luma codes seen (1 frame per second).
    private(set) var signalDescription = ""
    private var probeCount = 0

    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "lucent.capture", qos: .userInteractive)

    init(device: AVCaptureDevice) { self.device = device }

    /// Video devices, real capture hardware first, virtual cameras and built-in cameras last.
    static func videoDevices() -> [AVCaptureDevice] {
        let devices = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.external, .builtInWideAngleCamera], mediaType: .video, position: .unspecified
        ).devices
        func rank(_ d: AVCaptureDevice) -> Int {
            if d.deviceType != .external { return 2 }
            return d.localizedName.localizedCaseInsensitiveContains("virtual") ? 1 : 0
        }
        return devices.sorted { rank($0) < rank($1) }
    }

    /// Prefers 60 fps over resolution (gaming), then the most pixels, then the highest fps.
    private func bestFormat() -> (AVCaptureDevice.Format, AVFrameRateRange)? {
        var best: (AVCaptureDevice.Format, AVFrameRateRange)?
        var bestScore = (0, 0, 0.0)
        for format in device.formats {
            let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            guard dims.width <= 3840, let range = format.videoSupportedFrameRateRanges.max(by: { $0.maxFrameRate < $1.maxFrameRate }) else { continue }
            let subtype = CMFormatDescriptionGetMediaSubType(format.formatDescription)
            let nativeNV12 = subtype == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange || subtype == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            let score = (Int(min(range.maxFrameRate, 60).rounded()), Int(dims.width) * Int(dims.height) * 2 + (nativeNV12 ? 1 : 0), range.maxFrameRate)
            if score > bestScore { bestScore = score; best = (format, range) }
        }
        return best
    }

    /// The capture card's own audio device (USB cards expose one with the same name).
    private func matchingAudioDevice() -> AVCaptureDevice? {
        guard device.deviceType == .external else { return nil }  // never loop the built-in mic
        let audio = AVCaptureDevice.DiscoverySession(deviceTypes: [.microphone, .external], mediaType: .audio, position: .unspecified).devices
        return audio.first { $0.localizedName == device.localizedName }
            ?? audio.first { $0.localizedName.hasPrefix(device.localizedName) || device.localizedName.hasPrefix($0.localizedName) }
    }

    func start(completion: @escaping (Error?) -> Void) {
        AVCaptureDevice.requestAccess(for: .video) { granted in
            guard granted else { return completion(SourceError("Camera access is off. Allow Lucent in System Settings → Privacy & Security → Camera.")) }
            AVCaptureDevice.requestAccess(for: .audio) { audioGranted in
                self.queue.async { completion(self.configureAndRun(withAudio: audioGranted)) }
            }
        }
    }

    private func configureAndRun(withAudio: Bool) -> Error? {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        do {
            let input = try AVCaptureDeviceInput(device: device)
            guard session.canAddInput(input) else { return SourceError("Can't open \(device.localizedName). Close other apps using it.") }
            session.addInput(input)

            let output = AVCaptureVideoDataOutput()
            output.alwaysDiscardsLateVideoFrames = true  // always show the newest frame, never queue
            let wanted: [OSType] = [kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVPixelFormatType_32BGRA]
            let native = CMFormatDescriptionGetMediaSubType((bestFormat()?.0 ?? device.activeFormat).formatDescription)
            let pixelFormat = wanted.contains(native) ? native : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            output.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: pixelFormat,
                kCVPixelBufferMetalCompatibilityKey as String: true,
            ]
            output.setSampleBufferDelegate(self, queue: queue)
            guard session.canAddOutput(output) else { return SourceError("Can't read video from \(device.localizedName).") }
            session.addOutput(output)

            if withAudio, let audioDevice = matchingAudioDevice(),
               let audioInput = try? AVCaptureDeviceInput(device: audioDevice), session.canAddInput(audioInput) {
                session.addInput(audioInput)
                let preview = AVCaptureAudioPreviewOutput()
                preview.volume = 1.0
                if session.canAddOutput(preview) { session.addOutput(preview) }
            }
        } catch {
            return error
        }
        queue.async { self.startWithBestMode() }
        return nil
    }

    /// The session applies its own defaults when it starts (it dropped this card to 20 fps).
    /// Holding the device lock across startRunning keeps our format and frame rate.
    private func startWithBestMode() {
        let best = bestFormat()
        let locked = (try? device.lockForConfiguration()) != nil
        if locked, let (format, range) = best {
            device.activeFormat = format
            device.activeVideoMinFrameDuration = range.minFrameDuration
            device.activeVideoMaxFrameDuration = range.minFrameDuration
        }
        session.startRunning()
        if locked { device.unlockForConfiguration() }
        let d = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        let fps = 1 / max(CMTimeGetSeconds(device.activeVideoMinFrameDuration), 1e-3)
        modeDescription = "\(d.width)×\(d.height) @ \(Int(fps.rounded()))"
    }

    func stop() {
        frameHandler = nil
        queue.async { self.session.stopRunning() }
    }

    private func probeLuma(_ pb: CVPixelBuffer) {
        func fourcc(_ v: OSType) -> String { String((0..<4).map { Character(UnicodeScalar(UInt8((v >> (24 - UInt32($0) * 8)) & 0xff))) }) }
        let code = fourcc(CVPixelBufferGetPixelFormatType(pb))
        let native = fourcc(CMFormatDescriptionGetMediaSubType(device.activeFormat.formatDescription))
        guard CVPixelBufferIsPlanar(pb), CVPixelBufferLockBaseAddress(pb, .readOnly) == kCVReturnSuccess else {
            signalDescription = "card \(native) → \(code)"; return
        }
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0)?.assumingMemoryBound(to: UInt8.self) else { return }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0), row = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        var lo = 255, hi = 0
        var hist = [Int](repeating: 0, count: 32)
        for y in stride(from: 0, to: h, by: 4) { for x in stride(from: 0, to: w, by: 4) {
            let v = Int(base[y * row + x]); lo = min(lo, v); hi = max(hi, v); if v < 32 { hist[v] += 1 }
        } }
        let dark = hist.enumerated().filter { $0.element > 0 }.map { "\($0.offset):\($0.element)" }.joined(separator: " ")
        signalDescription = "card \(native) → \(code) · luma codes \(lo)–\(hi) · dark [\(dark)]"
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        probeCount += 1
        if probeCount % 60 == 1 { probeLuma(pixelBuffer) }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let hostPts = CMSyncConvertTime(pts, from: session.synchronizationClock ?? CMClockGetHostTimeClock(), to: CMClockGetHostTimeClock())
        frameHandler?(pixelBuffer, CMTimeGetSeconds(hostPts))
    }
}

// MARK: - Window capture (ScreenCaptureKit) — for chiaki-ng, Moonlight, emulators…

final class WindowSource: NSObject, FrameSource, SCStreamOutput, SCStreamDelegate {
    let window: SCWindow
    var frameHandler: ((CVPixelBuffer, Double) -> Void)?
    var displayName: String {
        let app = window.owningApplication?.applicationName ?? "Window"
        if let title = window.title, !title.isEmpty, title != app { return "\(app) — \(title)" }
        return app
    }

    private var stream: SCStream?
    private let queue = DispatchQueue(label: "lucent.window", qos: .userInteractive)
    private static let ticksToSeconds: Double = {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        return Double(info.numer) / Double(info.denom) / 1e9
    }()

    init(window: SCWindow) { self.window = window }

    /// On-screen windows worth capturing, excluding Lucent itself.
    static func capturableWindows() async throws -> [SCWindow] {
        let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
        let ownPID = ProcessInfo.processInfo.processIdentifier
        return content.windows
            .filter { $0.windowLayer == 0 && $0.frame.width >= 320 && $0.frame.height >= 200 && $0.owningApplication?.processID != ownPID }
            .sorted { ($0.owningApplication?.applicationName ?? "") < ($1.owningApplication?.applicationName ?? "") }
    }

    func start(completion: @escaping (Error?) -> Void) {
        let filter = SCContentFilter(desktopIndependentWindow: window)
        let config = SCStreamConfiguration()
        let scale = CGFloat(filter.pointPixelScale)
        config.width = max(2, Int(filter.contentRect.width * scale))
        config.height = max(2, Int(filter.contentRect.height * scale))
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.minimumFrameInterval = CMTime(value: 1, timescale: 120)
        config.queueDepth = 3
        config.showsCursor = false
        config.capturesAudio = false  // the streaming app keeps playing its own audio
        let stream = SCStream(filter: filter, configuration: config, delegate: self)
        do {
            try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        } catch {
            return completion(error)
        }
        self.stream = stream
        stream.startCapture { error in completion(error) }
    }

    func stop() {
        frameHandler = nil
        stream?.stopCapture { _ in }
        stream = nil
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen,
              let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]],
              let info = attachments.first,
              let rawStatus = info[.status] as? Int, SCFrameStatus(rawValue: rawStatus) == .complete,
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let displayTicks = (info[.displayTime] as? UInt64) ?? mach_absolute_time()
        frameHandler?(pixelBuffer, Double(displayTicks) * Self.ticksToSeconds)
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        NSLog("Lucent: window capture stopped: \(error.localizedDescription)")
    }
}
