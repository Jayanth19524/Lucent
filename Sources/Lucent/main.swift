import AppKit
import ImageIO
import AVFoundation
import ScreenCaptureKit

// MARK: - Views

/// Layer-hosting view whose backing layer is the CAMetalLayer the renderer draws into.
final class MetalView: NSView {
    let metalLayer = CAMetalLayer()
    override init(frame: NSRect) {
        super.init(frame: frame)
        wantsLayer = true
        metalLayer.backgroundColor = NSColor.black.cgColor
    }
    required init?(coder: NSCoder) { fatalError() }
    override func makeBackingLayer() -> CALayer { metalLayer }
    override var isOpaque: Bool { true }
    override func layout() { super.layout(); updateDrawableSize() }
    override func viewDidChangeBackingProperties() { super.viewDidChangeBackingProperties(); updateDrawableSize() }
    /// Largest picture Lucent renders (nil = the screen's full pixel size). The window still fills the
    /// screen; macOS scales the picture up, which costs nothing. 1080p matches the capture card.
    var maxOutput: CGSize? = CGSize(width: 1920, height: 1080) { didSet { updateDrawableSize() } }
    private func updateDrawableSize() {
        let scale = window?.backingScaleFactor ?? 2
        var w = bounds.width * scale, h = bounds.height * scale
        if let cap = maxOutput, w > 0, h > 0 {
            // Cap the picture (a 16:9 game frame fitted in the view), not the view: letterbox bars are free.
            let pictureW = min(w, h * cap.width / cap.height)
            let f = min(1, cap.width / pictureW)
            w = (w * f).rounded(); h = (h * f).rounded()
        }
        metalLayer.contentsScale = scale
        metalLayer.drawableSize = CGSize(width: max(1, w), height: max(1, h))
    }
}

/// Live frame-time graph: one bar per frame that reached the screen. Even bars = smooth motion.
final class PacingGraphView: NSView {
    var samples: [PaceSample] = [] { didSet { needsDisplay = true } }
    override var isFlipped: Bool { false }

    /// Summary for the graph title and the stats log.
    static func summary(_ samples: [PaceSample]) -> (text: String, even: Double, target: Double)? {
        guard samples.count >= 20 else { return nil }
        let sorted = samples.map { Double($0.gapMs) }.sorted()
        let target = sorted[sorted.count / 2]
        let even = Double(samples.filter { abs(Double($0.gapMs) - target) <= 2 }.count) / Double(samples.count) * 100
        let generated = Double(samples.filter(\.generated).count) / Double(samples.count) * 100
        let worst = sorted.last ?? 0
        let text = String(format: "Frame pacing   %.0f fps · %.1f%% even (±2 ms of %.1f ms) · generated %.0f%% · worst %.1f ms",
                          1000 / max(target, 1), even, target, generated, worst)
        return (text, even, target)
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.black.withAlphaComponent(0.65).setFill()
        NSBezierPath(roundedRect: bounds, xRadius: 6, yRadius: 6).fill()
        let plot = bounds.insetBy(dx: 10, dy: 10).offsetBy(dx: 0, dy: -8)
        let plotRect = NSRect(x: plot.minX, y: plot.minY + 8, width: plot.width, height: plot.height - 18)
        let maxMs: CGFloat = 50
        func y(_ ms: CGFloat) -> CGFloat { plotRect.minY + min(ms, maxMs) / maxMs * plotRect.height }
        let info = Self.summary(samples)
        // Guide lines: 8.3 ms (120 fps), 16.7 ms (60 fps), 33.3 ms (30 fps).
        for (ms, label) in [(8.33, "120"), (16.67, "60"), (33.33, "30")] {
            NSColor.white.withAlphaComponent(0.18).setFill()
            NSRect(x: plotRect.minX, y: y(ms), width: plotRect.width, height: 1).fill()
            (label + " fps" as NSString).draw(at: NSPoint(x: plotRect.maxX - 40, y: y(ms) + 1),
                withAttributes: [.font: NSFont.monospacedSystemFont(ofSize: 9, weight: .regular), .foregroundColor: NSColor.white.withAlphaComponent(0.5)])
        }
        let barW = plotRect.width / 240
        for (i, s) in samples.enumerated() {
            let off = info.map { abs(Double(s.gapMs) - $0.target) > 2 } ?? false
            (off ? NSColor.systemRed : s.generated ? NSColor.systemTeal : NSColor.white).setFill()
            let x = plotRect.maxX - CGFloat(samples.count - i) * barW
            NSRect(x: x, y: plotRect.minY, width: max(1, barW - 0.5), height: y(CGFloat(s.gapMs)) - plotRect.minY).fill()
        }
        let title = info?.text ?? "Frame pacing   waiting for frames…"
        (title as NSString).draw(at: NSPoint(x: bounds.minX + 10, y: bounds.maxY - 18),
            withAttributes: [.font: NSFont.monospacedSystemFont(ofSize: 11, weight: .medium), .foregroundColor: NSColor.white])
        ("white = real game frame · teal = generated · red = off-beat" as NSString).draw(at: NSPoint(x: bounds.minX + 10, y: bounds.minY + 4),
            withAttributes: [.font: NSFont.systemFont(ofSize: 9), .foregroundColor: NSColor.white.withAlphaComponent(0.6)])
    }
}

private func makeLabel(size: CGFloat) -> NSTextField {
    let label = NSTextField(labelWithString: "")
    label.font = .monospacedSystemFont(ofSize: size, weight: .medium)
    label.textColor = .white
    label.wantsLayer = true
    label.layer?.backgroundColor = NSColor.black.withAlphaComponent(0.6).cgColor
    label.layer?.cornerRadius = 6
    label.maximumNumberOfLines = 0
    label.translatesAutoresizingMaskIntoConstraints = false
    return label
}

// MARK: - Modes

/// One-key presets, so players pick a feel instead of juggling switches.
enum PlayMode: Int, CaseIterable {
    case smooth60 = 1, smooth120, fastResponse, original

    var name: String {
        switch self {
        case .smooth60: return "Smooth 60"
        case .smooth120: return "Smooth 120"
        case .fastResponse: return "Fast Response"
        case .original: return "Original"
        }
    }
    var detail: String {
        switch self {
        case .smooth60: return "AI frame gen 30 → 60 fps · sharpest picture"
        case .smooth120: return "AI frame gen 30 → 120 fps · needs a 120 Hz screen"
        case .fastResponse: return "No frame gen · lowest delay · upscale + sharpen"
        case .original: return "Untouched capture · for comparing"
        }
    }
    func apply(_ s: inout EnhanceSettings) {
        s.compare = false
        switch self {
        case .smooth60: s.frameGen = true; s.aiFrameGen = true; s.fps120 = false; s.upscale = true
        case .smooth120: s.frameGen = true; s.aiFrameGen = true; s.fps120 = true; s.upscale = true
        case .fastResponse: s.frameGen = false; s.upscale = true
        case .original: s.frameGen = false; s.upscale = false; s.sharpness = 0; s.shadows = 0
        }
        if self != .original && s.sharpness == 0 { s.sharpness = 0.5 }
    }
    static func current(_ s: EnhanceSettings) -> PlayMode? {
        if !s.upscale && !s.frameGen && s.sharpness == 0 && s.shadows == 0 { return .original }
        if !s.frameGen && s.upscale { return .fastResponse }
        if s.frameGen && s.aiFrameGen && s.upscale { return s.fps120 ? .smooth120 : .smooth60 }
        return nil
    }
}

private func makeToast() -> NSTextField {
    let label = NSTextField(labelWithString: "")
    label.textColor = .white
    label.alignment = .center
    label.maximumNumberOfLines = 0
    label.wantsLayer = true
    label.layer?.backgroundColor = NSColor.black.withAlphaComponent(0.7).cgColor
    label.layer?.cornerRadius = 12
    label.translatesAutoresizingMaskIntoConstraints = false
    label.isHidden = true
    return label
}

// MARK: - App

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate, NSMenuItemValidation, NSWindowDelegate {
    private var window: NSWindow!
    private let metalView = MetalView(frame: NSRect(x: 0, y: 0, width: 1280, height: 720))
    private let statsLabel = makeLabel(size: 12)
    private let pacingGraph = PacingGraphView()
    private var graphTimer: Timer?
    private let messageLabel = makeLabel(size: 15)
    private let toastLabel = makeToast()
    /// Output picture sizes R cycles through. 1080p matches the capture card and is lightest.
    private static let resolutions: [(name: String, size: CGSize?)] = [
        ("1080p", CGSize(width: 1920, height: 1080)), ("1440p", CGSize(width: 2560, height: 1440)),
        ("4K", CGSize(width: 3840, height: 2160)), ("Full screen resolution", nil),
    ]
    private var outputRes = 0
    private var resolutionNote = ""
    private var settingsPanel: NSPanel?
    private var settingsControls: [Int: NSControl] = [:]
    private var modeNote: NSTextField?
    private var resNoteLabel: NSTextField?
    private var toastSerial = 0
    private var renderer: Renderer!
    private var source: FrameSource?
    private var statsTimer: Timer?
    private var startRequestedAt = 0.0
    private var sourceStartedAt = 0.0      // when the current source started successfully (0 = not running)
    private var lastRestart = 0.0
    private var noSignal = false
    private let sourceMenu = NSMenu(title: "Source")
    private let defaults = UserDefaults.standard

    func applicationDidFinishLaunching(_ notification: Notification) {
        do { renderer = try Renderer(layer: metalView.metalLayer) } catch {
            FileHandle.standardError.write("Lucent: startup failed: \(error)\n".data(using: .utf8)!)
            NSAlert(error: error).runModal(); NSApp.terminate(nil); return
        }
        var s = EnhanceSettings()
        if defaults.object(forKey: "upscale") != nil { s.upscale = defaults.bool(forKey: "upscale") }
        if defaults.object(forKey: "sharpness") != nil { s.sharpness = defaults.float(forKey: "sharpness") }
        s.shadows = defaults.float(forKey: "shadows")
        if defaults.object(forKey: "frameGen") != nil { s.frameGen = defaults.bool(forKey: "frameGen") }
        if defaults.object(forKey: "aiFrameGen") != nil { s.aiFrameGen = defaults.bool(forKey: "aiFrameGen") }
        s.fps120 = defaults.bool(forKey: "fps120")
        renderer.settings = s
        metalView.metalLayer.displaySyncEnabled = defaults.object(forKey: "vsync") == nil || defaults.bool(forKey: "vsync")
        renderer.isPaced = metalView.metalLayer.displaySyncEnabled

        buildWindow()
        buildMenus()
        // Play clean: stats, pacing graph and frame markers start hidden every launch (S, T, M show them).
        statsLabel.isHidden = true
        pacingGraph.isHidden = true
        renderer.showMarkers = false
        outputRes = min(max(defaults.integer(forKey: "outputRes"), 0), Self.resolutions.count - 1)
        metalView.maxOutput = Self.resolutions[outputRes].size
        graphTimer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            guard let self, !self.pacingGraph.isHidden else { return }
            self.pacingGraph.samples = self.renderer.pacingHistory()
        }
        let updateRefresh = { [weak self] in
            guard let self, let screen = self.window.screen else { return }
            self.renderer.refreshInterval = max(screen.minimumRefreshInterval, 1.0 / 240)
        }
        updateRefresh()
        NotificationCenter.default.addObserver(forName: NSWindow.didChangeScreenNotification, object: window, queue: .main) { _ in updateRefresh() }
        // Pause drawing only when the window truly can't be seen (minimized, or Lucent hidden). macOS's
        // occlusion signal also fired while a full-screen Lucent was in plain view, freezing the picture.
        let updateVisible = { [weak self] in
            guard let self else { return }
            self.renderer.isVisible = !self.window.isMiniaturized && !NSApp.isHidden
        }
        for name in [NSWindow.didMiniaturizeNotification, NSWindow.didDeminiaturizeNotification] {
            NotificationCenter.default.addObserver(forName: name, object: window, queue: .main) { _ in updateVisible() }
        }
        for name in [NSApplication.didHideNotification, NSApplication.didUnhideNotification] {
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { _ in updateVisible() }
        }
        statsTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in self?.refreshStats(); self?.checkSignal(); self?.autoDump() }

        if let device = CaptureDeviceSource.videoDevices().first(where: { $0.deviceType == .external && !$0.localizedName.localizedCaseInsensitiveContains("virtual") }) {
            switchTo(CaptureDeviceSource(device: device))
        } else {
            showMessage("Choose a source from the Source menu.\nCapture card, or a window such as chiaki-ng or Moonlight.")
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) { source?.stop() }

    private func buildWindow() {
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 720),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        window.title = "Lucent"
        window.titlebarAppearsTransparent = true
        window.backgroundColor = .black
        window.collectionBehavior = [.fullScreenPrimary]
        window.delegate = self
        let container = NSView()
        container.wantsLayer = true
        metalView.translatesAutoresizingMaskIntoConstraints = false
        container.addSubview(metalView)
        container.addSubview(statsLabel)
        container.addSubview(messageLabel)
        pacingGraph.translatesAutoresizingMaskIntoConstraints = false
        container.addSubview(pacingGraph)
        container.addSubview(toastLabel)
        messageLabel.alignment = .center
        messageLabel.isHidden = true
        NSLayoutConstraint.activate([
            metalView.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            metalView.trailingAnchor.constraint(equalTo: container.trailingAnchor),
            metalView.topAnchor.constraint(equalTo: container.topAnchor),
            metalView.bottomAnchor.constraint(equalTo: container.bottomAnchor),
            statsLabel.leadingAnchor.constraint(equalTo: container.leadingAnchor, constant: 14),
            statsLabel.topAnchor.constraint(equalTo: container.topAnchor, constant: 36),
            pacingGraph.leadingAnchor.constraint(equalTo: container.leadingAnchor, constant: 14),
            pacingGraph.bottomAnchor.constraint(equalTo: container.bottomAnchor, constant: -14),
            pacingGraph.widthAnchor.constraint(equalToConstant: 560),
            pacingGraph.heightAnchor.constraint(equalToConstant: 150),
            messageLabel.centerXAnchor.constraint(equalTo: container.centerXAnchor),
            messageLabel.centerYAnchor.constraint(equalTo: container.centerYAnchor),
            toastLabel.centerXAnchor.constraint(equalTo: container.centerXAnchor),
            toastLabel.bottomAnchor.constraint(equalTo: container.bottomAnchor, constant: -40),
        ])
        window.contentView = container
        let gear = NSButton(image: NSImage(systemSymbolName: "gearshape", accessibilityDescription: "Settings")!, target: self, action: #selector(showSettings))
        gear.isBordered = false
        gear.contentTintColor = .white
        gear.toolTip = "Settings"
        gear.frame = NSRect(x: 0, y: 0, width: 36, height: 22)
        let accessory = NSTitlebarAccessoryViewController()
        accessory.view = gear
        accessory.layoutAttribute = .trailing
        window.addTitlebarAccessoryViewController(accessory)
        window.setFrameAutosaveName("LucentMain")
        if !window.setFrameUsingName("LucentMain") { window.center() }
        window.makeKeyAndOrderFront(nil)
    }

    // MARK: Menus

    private func buildMenus() {
        let main = NSMenu()
        func add(_ menu: NSMenu, _ title: String, _ action: Selector?, _ key: String, _ mods: NSEvent.ModifierFlags = []) {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: "")  // settings are properties, not shortcuts
            item.target = action.map { _ in self }
            menu.addItem(item)
        }

        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "About Lucent", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        let settingsItem = NSMenuItem(title: "Settings…", action: #selector(showSettings), keyEquivalent: ",")
        settingsItem.target = self
        appMenu.addItem(settingsItem)
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Hide Lucent", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(withTitle: "Quit Lucent", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        main.addItem(withTitle: "Lucent", action: nil, keyEquivalent: "").submenu = appMenu

        sourceMenu.delegate = self
        main.addItem(withTitle: "Source", action: nil, keyEquivalent: "").submenu = sourceMenu

        let modes = NSMenu(title: "Mode")
        for mode in PlayMode.allCases {
            let item = NSMenuItem(title: "\(mode.name)  —  \(mode.detail)", action: #selector(pickMode(_:)), keyEquivalent: "")
            item.target = self
            item.tag = mode.rawValue
            modes.addItem(item)
        }
        main.addItem(withTitle: "Mode", action: nil, keyEquivalent: "").submenu = modes

        let enhance = NSMenu(title: "Enhance")
        add(enhance, "Upscale (MetalFX)", #selector(toggleUpscale), "u")
        add(enhance, "Sharpen More", #selector(sharpenMore), "]")
        add(enhance, "Sharpen Less", #selector(sharpenLess), "[")
        enhance.addItem(.separator())
        add(enhance, "Frame Generation", #selector(toggleFrameGen), "g")
        add(enhance, "Use AI for Frame Generation (RIFE)", #selector(toggleAIFrameGen), "a")
        add(enhance, "120 fps Output (needs a 120 Hz screen)", #selector(toggle120), "h")
        enhance.addItem(.separator())
        add(enhance, "Compare with Original", #selector(toggleCompare), "c")
        main.addItem(withTitle: "Enhance", action: nil, keyEquivalent: "").submenu = enhance

        let view = NSMenu(title: "View")
        add(view, "Show Stats", #selector(toggleStats), "s")
        add(view, "Frame Pacing Graph", #selector(togglePacingGraph), "t")
        add(view, "Frame Markers (for slow-motion video check)", #selector(toggleMarkers), "m")
        let resMenu = NSMenu(title: "Output Resolution")
        for (i, r) in Self.resolutions.enumerated() {
            let item = NSMenuItem(title: r.name, action: #selector(pickResolution(_:)), keyEquivalent: "")
            item.target = self
            item.tag = i
            resMenu.addItem(item)
        }
        view.addItem(withTitle: "Output Resolution", action: nil, keyEquivalent: "").submenu = resMenu
        add(view, "V-Sync (off = lowest latency, may tear)", #selector(toggleVSync), "v")
        add(view, "Enter Full Screen", #selector(toggleFullScreen), "f")
        view.addItem(.separator())
        add(view, "Save Picture", #selector(savePicture), "p")
        main.addItem(withTitle: "View", action: nil, keyEquivalent: "").submenu = view

        NSApp.mainMenu = main
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        guard menu === sourceMenu else { return }
        menu.removeAllItems()
        menu.addItem(NSMenuItem.sectionHeader(title: "Capture devices"))
        let devices = CaptureDeviceSource.videoDevices()
        for (i, device) in devices.enumerated() {
            let item = NSMenuItem(title: device.localizedName, action: #selector(pickDevice(_:)), keyEquivalent: i < 9 ? "\(i + 1)" : "")
            item.target = self
            item.representedObject = device
            item.state = (source as? CaptureDeviceSource)?.device.uniqueID == device.uniqueID ? .on : .off
            menu.addItem(item)
        }
        if devices.isEmpty { menu.addItem(withTitle: "No capture devices found", action: nil, keyEquivalent: "") }
        menu.addItem(.separator())
        let windowItem = NSMenuItem(title: "Capture a Window…", action: #selector(pickWindow), keyEquivalent: "w")
        windowItem.keyEquivalentModifierMask = [.command, .shift]
        windowItem.target = self
        menu.addItem(windowItem)
        if source != nil {
            let stop = NSMenuItem(title: "Stop", action: #selector(stopSource), keyEquivalent: ".")
            stop.target = self
            menu.addItem(stop)
        }
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        let s = renderer.settings
        switch item.action {
        case #selector(pickMode(_:)): item.state = PlayMode.current(s)?.rawValue == item.tag ? .on : .off
        case #selector(toggleUpscale): item.state = s.upscale ? .on : .off
        case #selector(toggleCompare): item.state = s.compare ? .on : .off
        case #selector(toggleFrameGen): item.state = s.frameGen ? .on : .off
        case #selector(toggleAIFrameGen): item.state = s.aiFrameGen ? .on : .off
        case #selector(toggle120): item.state = s.fps120 ? .on : .off
        case #selector(toggleStats): item.state = statsLabel.isHidden ? .off : .on
        case #selector(togglePacingGraph): item.state = pacingGraph.isHidden ? .off : .on
        case #selector(toggleMarkers): item.state = renderer.showMarkers ? .on : .off
        case #selector(pickResolution(_:)): item.state = item.tag == outputRes ? .on : .off
        case #selector(toggleVSync): item.state = metalView.metalLayer.displaySyncEnabled ? .on : .off
        case #selector(toggleFullScreen): item.title = window.styleMask.contains(.fullScreen) ? "Exit Full Screen" : "Enter Full Screen"
        default: break
        }
        return true
    }

    // MARK: Sources

    private func switchTo(_ newSource: FrameSource, quiet: Bool = false) {
        source?.stop()
        source = newSource
        sourceStartedAt = 0
        startRequestedAt = CACurrentMediaTime()
        if !quiet {
            noSignal = false
            renderer.clear()
            showMessage("Starting \(newSource.displayName)…")
        }
        newSource.frameHandler = { [weak self] buffer, time in self?.renderer.submit(buffer, captureTime: time) }
        newSource.start { [weak self] error in
            DispatchQueue.main.async {
                guard let self, self.source === newSource else { return }
                if let error {
                    self.source = nil
                    self.showMessage("Couldn't start \(newSource.displayName):\n\(error.localizedDescription)")
                } else {
                    self.sourceStartedAt = CACurrentMediaTime()
                    if !quiet { self.showMessage(nil) }
                    self.window.title = "Lucent — \(newSource.displayName)"
                }
            }
        }
    }

    /// Capture cards stop streaming when their HDMI input drops (console off, cable moved, mode change)
    /// and often don't resume by themselves. Say so on screen and keep reopening the card until frames return.
    private func checkSignal() {
        if let current = source as? CaptureDeviceSource, sourceStartedAt == 0, CACurrentMediaTime() - startRequestedAt > 8 {
            // Opening the card never finished: its USB side is stuck (seen after many quick restarts).
            showMessage("\(current.displayName) isn't responding.\nUnplug its USB cable, wait 3 seconds, and plug it back in.\nLucent reconnects by itself.")
            let now = CACurrentMediaTime()
            if now - lastRestart > 8, let device = AVCaptureDevice(uniqueID: current.device.uniqueID) {
                lastRestart = now
                switchTo(CaptureDeviceSource(device: device), quiet: true)
                startRequestedAt = now - 8   // keep the message up while this retry is in flight
            }
            return
        }
        guard let current = source as? CaptureDeviceSource, sourceStartedAt > 0 else { return }
        let now = CACurrentMediaTime()
        let lastFrame = max(renderer.lastFrameTime, sourceStartedAt)
        guard now - lastFrame > 2 else {
            if noSignal { noSignal = false; showMessage(nil) }
            return
        }
        let name = current.displayName
        let device = AVCaptureDevice(uniqueID: current.device.uniqueID)
        if !noSignal {
            noSignal = true
            renderer.clear()
        }
        showMessage(device == nil
            ? "\(name) is unplugged.\nPlug it back in. Lucent reconnects by itself."
            : "No picture from \(name).\nCheck the console is on and plugged into the card's HDMI IN.\nLucent reconnects by itself.")
        if let device, now - lastRestart > 4 {
            lastRestart = now
            switchTo(CaptureDeviceSource(device: device), quiet: true)
            sourceStartedAt = now   // keep watching even while the restart is in flight
        }
    }

    private var autoDumpCount = 0
    private var lastAutoDump = 0.0

    /// Developer aid: with LUCENT_DUMP_DIR and LUCENT_DUMP_EVERY=<seconds>, saves frame-gen samples
    /// (generated frame + both real neighbours) periodically, up to 40.
    private func autoDump() {
        let env = ProcessInfo.processInfo.environment
        if let dir = env["LUCENT_RECORD_DIR"], let every = env["LUCENT_RECORD_EVERY"].flatMap(Double.init),
           autoDumpCount < 12, CACurrentMediaTime() - lastAutoDump >= every {
            lastAutoDump = CACurrentMediaTime()
            autoDumpCount += 1
            renderer.recordConsecutiveFrames(count: 6, burst: autoDumpCount, to: dir)
        }
        guard env["LUCENT_DUMP_DIR"] != nil, let every = env["LUCENT_DUMP_EVERY"].flatMap(Double.init),
              autoDumpCount < 40, CACurrentMediaTime() - lastAutoDump >= every else { return }
        lastAutoDump = CACurrentMediaTime()
        autoDumpCount += 1
        renderer.requestFrameGenDump(tag: String(format: "%02d-", autoDumpCount))
    }

    @objc private func pickDevice(_ item: NSMenuItem) {
        guard let device = item.representedObject as? AVCaptureDevice else { return }
        switchTo(CaptureDeviceSource(device: device))
    }

    @objc private func pickWindow() {
        Task { @MainActor in
            let windows: [SCWindow]
            do { windows = try await WindowSource.capturableWindows() } catch {
                showMessage("Lucent needs Screen Recording permission to capture a window.\nSystem Settings → Privacy & Security → Screen & System Audio Recording.")
                return
            }
            guard !windows.isEmpty else { showMessage("No windows to capture."); return }
            let alert = NSAlert()
            alert.messageText = "Capture which window?"
            alert.informativeText = "Pick your streaming app (chiaki-ng, Moonlight, an emulator…). Keep it unminimized; it can sit behind Lucent."
            let popup = NSPopUpButton(frame: NSRect(x: 0, y: 0, width: 420, height: 26))
            for w in windows { popup.addItem(withTitle: WindowSource(window: w).displayName) }
            alert.accessoryView = popup
            alert.addButton(withTitle: "Capture")
            alert.addButton(withTitle: "Cancel")
            guard alert.runModal() == .alertFirstButtonReturn else { return }
            switchTo(WindowSource(window: windows[popup.indexOfSelectedItem]))
        }
    }

    @objc private func stopSource() {
        source?.stop()
        source = nil
        renderer.clear()
        window.title = "Lucent"
        showMessage("Stopped. Choose a source from the Source menu.")
    }

    private func showMessage(_ text: String?) {
        messageLabel.stringValue = text.map { "  \($0)  " } ?? ""
        messageLabel.isHidden = text == nil
    }

    // MARK: Enhance controls

    private func update(_ change: (inout EnhanceSettings) -> Void) {
        var s = renderer.settings
        change(&s)
        renderer.settings = s
        defer { refreshSettings() }
        defaults.set(s.upscale, forKey: "upscale")
        defaults.set(s.sharpness, forKey: "sharpness")
        defaults.set(s.shadows, forKey: "shadows")
        defaults.set(s.frameGen, forKey: "frameGen")
        defaults.set(s.aiFrameGen, forKey: "aiFrameGen")
        defaults.set(s.fps120, forKey: "fps120")
        refreshStats()
    }

    private func onOff(_ b: Bool) -> String { b ? "on" : "off" }
    @objc private func pickMode(_ item: NSMenuItem) { setMode(PlayMode(rawValue: item.tag) ?? .smooth60) }
    private func setMode(_ mode: PlayMode) {
        update { mode.apply(&$0) }
        var detail = mode.detail
        if mode == .smooth120, let screen = window.screen, screen.maximumFramesPerSecond < 110 {
            detail = "This screen is \(screen.maximumFramesPerSecond) Hz, so it shows 60 fps. Connect a 120 Hz screen."
        }
        if detail != mode.detail { toast(mode.name, detail, seconds: 4) }
    }
    @objc private func toggleUpscale() { update { $0.upscale.toggle() } }
    @objc private func sharpenMore() { update { $0.sharpness = min(1, (($0.sharpness + 0.1) * 10).rounded() / 10) } }
    @objc private func sharpenLess() { update { $0.sharpness = max(0, (($0.sharpness - 0.1) * 10).rounded() / 10) } }
    @objc private func toggleCompare() { update { $0.compare.toggle() } }
    @objc private func toggleFrameGen() { update { $0.frameGen.toggle() } }
    @objc private func toggleAIFrameGen() { update { $0.aiFrameGen.toggle() } }
    @objc private func toggle120() { update { $0.fps120.toggle() } }
    @objc private func togglePacingGraph() { pacingGraph.isHidden.toggle(); refreshSettings() }
    @objc private func toggleMarkers() { renderer.showMarkers.toggle(); refreshSettings() }
    @objc private func pickResolution(_ item: NSMenuItem) { setResolution(item.tag) }
    private func setResolution(_ index: Int) {
        outputRes = index
        metalView.maxOutput = Self.resolutions[index].size
        defaults.set(index, forKey: "outputRes")
        // Report the picture size actually drawn: a cap larger than this screen changes nothing.
        let d = metalView.metalLayer.drawableSize
        let pictureW = Int(min(d.width, d.height * 16 / 9)), pictureH = Int(min(d.height, d.width * 9 / 16))
        resolutionNote = "Drawing \(pictureW)×\(pictureH)" + (pictureW > 1920 ? " · more GPU work" : " · lightest")
        refreshSettings()
    }
    @objc private func toggleStats() { statsLabel.isHidden.toggle(); refreshSettings() }
    @objc private func toggleVSync() {
        metalView.metalLayer.displaySyncEnabled.toggle()
        defaults.set(metalView.metalLayer.displaySyncEnabled, forKey: "vsync")
        renderer.isPaced = metalView.metalLayer.displaySyncEnabled
        refreshSettings()
    }
    @objc private func toggleFullScreen() { window.toggleFullScreen(nil) }

    /// Saves exactly what Lucent shows (enhanced picture, no bars or overlay) to ~/Pictures/Lucent.
    @objc private func savePicture() {
        guard source != nil else { return }
        renderer.requestFrameGenDump()
        renderer.capturePicture { image in
            DispatchQueue.main.async {
                guard let image else { return self.flash("Couldn't save the picture.") }
                let folder = FileManager.default.urls(for: .picturesDirectory, in: .userDomainMask)[0].appendingPathComponent("Lucent")
                try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                let stamp = ISO8601DateFormatter.string(from: Date(), timeZone: .current, formatOptions: [.withFullDate, .withTime])
                let url = folder.appendingPathComponent("Lucent \(stamp).png")
                guard let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else { return }
                CGImageDestinationAddImage(dest, image, nil)
                if CGImageDestinationFinalize(dest) {
                    NSLog("Lucent: saved picture \(url.path)")
                    self.flash("Saved to Pictures/Lucent")
                } else {
                    self.flash("Couldn't save the picture.")
                }
            }
        }
    }

    /// Big, short-lived note at the bottom of the picture: what just changed.
    private func toast(_ title: String, _ detail: String? = nil, seconds: Double = 2) {
        let text = NSMutableAttributedString(string: "  \(title)  ", attributes: [.font: NSFont.systemFont(ofSize: 22, weight: .semibold), .foregroundColor: NSColor.white])
        if let detail {
            text.append(NSAttributedString(string: "\n  \(detail)  ", attributes: [.font: NSFont.systemFont(ofSize: 13, weight: .regular), .foregroundColor: NSColor.white.withAlphaComponent(0.8)]))
        }
        toastLabel.attributedStringValue = text
        toastLabel.isHidden = false
        toastLabel.alphaValue = 1
        toastSerial += 1
        let serial = toastSerial
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { [weak self] in
            guard let self, self.toastSerial == serial else { return }
            NSAnimationContext.runAnimationGroup({ $0.duration = 0.4; self.toastLabel.animator().alphaValue = 0 },
                                                 completionHandler: { if self.toastSerial == serial { self.toastLabel.isHidden = true } })
        }
    }

    private func flash(_ text: String) {
        showMessage(text)
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
            if self?.messageLabel.stringValue.contains(text) == true { self?.showMessage(nil) }
        }
    }

    // MARK: Settings window

    private enum Setting: Int { case mode = 1, resolution, upscale, sharpness, shadows, frameGen, engine, fps120, compare, vsync, stats, graph, markers }

    @objc private func showSettings() {
        if settingsPanel == nil { buildSettings() }
        refreshSettings()
        settingsPanel?.makeKeyAndOrderFront(nil)
    }

    private func buildSettings() {
        func popup(_ tag: Setting, _ items: [String]) -> NSPopUpButton {
            let p = NSPopUpButton(frame: .zero, pullsDown: false)
            p.addItems(withTitles: items)
            p.tag = tag.rawValue; p.target = self; p.action = #selector(settingChanged(_:))
            settingsControls[tag.rawValue] = p
            return p
        }
        func toggle(_ tag: Setting) -> NSSwitch {
            let sw = NSSwitch()
            sw.tag = tag.rawValue; sw.target = self; sw.action = #selector(settingChanged(_:))
            settingsControls[tag.rawValue] = sw
            return sw
        }
        func note() -> NSTextField {
            let t = NSTextField(wrappingLabelWithString: "")
            t.font = .systemFont(ofSize: 11); t.textColor = .secondaryLabelColor
            t.preferredMaxLayoutWidth = 260
            return t
        }
        func header(_ text: String) -> NSTextField {
            let t = NSTextField(labelWithString: text)
            t.font = .systemFont(ofSize: 13, weight: .semibold)
            return t
        }
        let slider = NSSlider(value: 0.5, minValue: 0, maxValue: 1, target: self, action: #selector(settingChanged(_:)))
        slider.tag = Setting.sharpness.rawValue
        slider.isContinuous = true
        slider.widthAnchor.constraint(equalToConstant: 200).isActive = true
        settingsControls[Setting.sharpness.rawValue] = slider
        let shadowSlider = NSSlider(value: 0, minValue: 0, maxValue: 1, target: self, action: #selector(settingChanged(_:)))
        shadowSlider.tag = Setting.shadows.rawValue
        shadowSlider.isContinuous = true
        shadowSlider.widthAnchor.constraint(equalToConstant: 200).isActive = true
        settingsControls[Setting.shadows.rawValue] = shadowSlider
        let shadowNote = NSTextField(wrappingLabelWithString: "Brings out detail in dark scenes. Blacks stay black.")
        shadowNote.font = .systemFont(ofSize: 11); shadowNote.textColor = .secondaryLabelColor
        let mn = note(), rn = note()
        modeNote = mn; resNoteLabel = rn

        let empty = NSGridCell.emptyContentView
        let rows: [[NSView]] = [
            [header("Picture"), empty],
            [NSTextField(labelWithString: "Mode"), popup(.mode, PlayMode.allCases.map(\.name) + ["Custom"])],
            [empty, mn],
            [NSTextField(labelWithString: "Resolution"), popup(.resolution, Self.resolutions.map(\.name))],
            [empty, rn],
            [NSTextField(labelWithString: "Upscale (MetalFX)"), toggle(.upscale)],
            [NSTextField(labelWithString: "Sharpness"), slider],
            [NSTextField(labelWithString: "Shadow detail"), shadowSlider],
            [empty, shadowNote],
            [header("Frame generation"), empty],
            [NSTextField(labelWithString: "Frame generation"), toggle(.frameGen)],
            [NSTextField(labelWithString: "Engine"), popup(.engine, ["AI (RIFE)", "Fast"])],
            [NSTextField(labelWithString: "120 fps output"), toggle(.fps120)],
            [header("Display"), empty],
            [NSTextField(labelWithString: "V-Sync"), toggle(.vsync)],
            [NSTextField(labelWithString: "Compare with original"), toggle(.compare)],
            [header("Overlays"), empty],
            [NSTextField(labelWithString: "Stats"), toggle(.stats)],
            [NSTextField(labelWithString: "Frame pacing graph"), toggle(.graph)],
            [NSTextField(labelWithString: "Frame markers"), toggle(.markers)],
        ]
        let grid = NSGridView(views: rows)
        grid.rowSpacing = 10
        grid.columnSpacing = 16
        grid.column(at: 0).xPlacement = .trailing
        grid.rowAlignment = .firstBaseline
        for (i, row) in rows.enumerated() where row[1] === empty && row[0] !== empty {   // section headers
            grid.row(at: i).topPadding = i == 0 ? 0 : 8
            grid.cell(atColumnIndex: 0, rowIndex: i).xPlacement = .leading
            grid.mergeCells(inHorizontalRange: NSRange(location: 0, length: 2), verticalRange: NSRange(location: i, length: 1))
        }
        let save = NSButton(title: "Save Picture", target: self, action: #selector(savePicture))
        let full = NSButton(title: "Full Screen", target: self, action: #selector(toggleFullScreen))
        let buttons = NSStackView(views: [save, full])
        let stack = NSStackView(views: [grid, buttons])
        stack.orientation = .vertical
        stack.alignment = .centerX
        stack.spacing = 18
        stack.edgeInsets = NSEdgeInsets(top: 20, left: 24, bottom: 20, right: 24)

        let panel = NSPanel(contentRect: .zero, styleMask: [.titled, .closable, .utilityWindow], backing: .buffered, defer: false)
        panel.title = "Lucent Settings"
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        panel.contentView = stack
        panel.setFrameAutosaveName("LucentSettings")
        if !panel.setFrameUsingName("LucentSettings") { panel.center() }
        settingsPanel = panel
    }

    @objc private func settingChanged(_ sender: NSControl) {
        let on = (sender as? NSSwitch)?.state == .on
        switch Setting(rawValue: sender.tag) {
        case .mode:
            if let mode = PlayMode(rawValue: (sender as! NSPopUpButton).indexOfSelectedItem + 1) { setMode(mode) }
        case .resolution: setResolution((sender as! NSPopUpButton).indexOfSelectedItem)
        case .upscale: update { $0.upscale = on }
        case .sharpness: let v = Float((sender as! NSSlider).doubleValue); update { $0.sharpness = (v * 20).rounded() / 20 }
        case .shadows: let v = Float((sender as! NSSlider).doubleValue); update { $0.shadows = (v * 20).rounded() / 20 }
        case .frameGen: update { $0.frameGen = on }
        case .engine: let ai = (sender as! NSPopUpButton).indexOfSelectedItem == 0; update { $0.aiFrameGen = ai }
        case .fps120:
            update { $0.fps120 = on }
            if on, let screen = window.screen, screen.maximumFramesPerSecond < 110 {
                toast("120 fps output", "This screen is \(screen.maximumFramesPerSecond) Hz, so it shows 60 fps. Connect a 120 Hz screen.", seconds: 4)
            }
        case .compare: update { $0.compare = on }
        case .vsync: if on != metalView.metalLayer.displaySyncEnabled { toggleVSync() }
        case .stats: if on == statsLabel.isHidden { toggleStats() }
        case .graph: if on == pacingGraph.isHidden { togglePacingGraph() }
        case .markers: if on != renderer.showMarkers { toggleMarkers() }
        case nil: break
        }
    }

    /// Puts every control in the Settings window in step with the app's current state.
    private func refreshSettings() {
        guard settingsPanel != nil else { return }
        let s = renderer.settings
        func set(_ tag: Setting, _ on: Bool) { (settingsControls[tag.rawValue] as? NSSwitch)?.state = on ? .on : .off }
        let mode = PlayMode.current(s)
        let modePopup = settingsControls[Setting.mode.rawValue] as? NSPopUpButton
        modePopup?.lastItem?.isHidden = mode != nil
        modePopup?.selectItem(at: (mode?.rawValue ?? PlayMode.allCases.count + 1) - 1)
        modeNote?.stringValue = mode?.detail ?? "Your own mix of the settings below."
        (settingsControls[Setting.resolution.rawValue] as? NSPopUpButton)?.selectItem(at: outputRes)
        if resolutionNote.isEmpty {
            let d = metalView.metalLayer.drawableSize
            resolutionNote = "Drawing \(Int(min(d.width, d.height * 16 / 9)))×\(Int(min(d.height, d.width * 9 / 16)))"
        }
        resNoteLabel?.stringValue = resolutionNote
        set(.upscale, s.upscale)
        (settingsControls[Setting.sharpness.rawValue] as? NSSlider)?.doubleValue = Double(s.sharpness)
        (settingsControls[Setting.shadows.rawValue] as? NSSlider)?.doubleValue = Double(s.shadows)
        set(.frameGen, s.frameGen)
        (settingsControls[Setting.engine.rawValue] as? NSPopUpButton)?.selectItem(at: s.aiFrameGen ? 0 : 1)
        settingsControls[Setting.engine.rawValue]?.isEnabled = s.frameGen
        set(.fps120, s.fps120)
        settingsControls[Setting.fps120.rawValue]?.isEnabled = s.frameGen
        set(.compare, s.compare)
        set(.vsync, metalView.metalLayer.displaySyncEnabled)
        set(.stats, !statsLabel.isHidden)
        set(.graph, !pacingGraph.isHidden)
        set(.markers, renderer.showMarkers)
    }

    // MARK: Stats overlay

    private func refreshStats() {
        let st = renderer.takeSnapshot()
        let logStats = ProcessInfo.processInfo.environment["LUCENT_STATS_LOG"] != nil
        guard !statsLabel.isHidden || logStats else { return }
        let s = renderer.settings
        var lines: [String] = []
        if let src = source {
            var name = src.displayName
            if let dev = src as? CaptureDeviceSource, !dev.modeDescription.isEmpty { name += " (\(dev.modeDescription))" }
            if let dev = src as? CaptureDeviceSource, !dev.signalDescription.isEmpty, logStats { name += " · \(dev.signalDescription)" }
            lines.append(name)
        } else {
            lines.append("No source")
        }
        if noSignal { lines.append("No signal: reconnecting every 4 s") }
        if st.inputSize.0 > 0 {
            lines.append(String(format: "In   %d×%d  signal %.0f fps · game %.0f fps", st.inputSize.0, st.inputSize.1, st.inputFPS, st.uniqueFPS))
            if !renderer.isVisible { lines.append("Window hidden: not drawing") }
            lines.append(String(format: "Out  %d×%d  %.0f fps shown", st.outputSize.0, st.outputSize.1, st.presentedFPS))
        }
        let upscaleState = !s.upscale ? "off" : (st.upscalerActive ? "MetalFX" : "on (not needed at this size)")
        lines.append("Upscale  \(upscaleState)")
        let engine = st.aiFrames > 0 ? String(format: "AI (RIFE) %.1f ms", st.aiMs)
            : (s.aiFrameGen && !st.aiAvailable ? "fast (AI model missing)" : (s.aiFrameGen ? "AI (RIFE)" : "fast"))
        let fgState = !s.frameGen ? "off" : (st.frameGenActive ? String(format: "on  +%.0f generated/s · %@", st.generatedFPS, engine) : "on (idle: game already at signal rate)")
        lines.append("Frame gen  \(fgState)" + (s.fps120 ? (st.mode120Blocked ? " · 120 fps mode: this screen isn't 120 Hz" : " · 120 fps mode") : ""))
        lines.append(String(format: "Sharpen  %.1f   %@", s.sharpness, s.compare ? "Compare: left original" : ""))
        lines.append(String(format: "GPU  %.2f ms/frame", st.gpuMs))
        if st.latencyMs > 0 { lines.append(String(format: "Capture → screen  %.1f ms", st.latencyMs)) }
        lines.append("V-Sync \(metalView.metalLayer.displaySyncEnabled ? "on" : "off")" + (st.dropped > 0 ? "   skipped \(st.dropped)" : ""))
        statsLabel.stringValue = lines.map { " \($0) " }.joined(separator: "\n")
        if logStats, let path = ProcessInfo.processInfo.environment["LUCENT_STATS_LOG"] {
            // Developer aid: append measured stats to the given file.
            let pace = PacingGraphView.summary(renderer.pacingHistory())?.text ?? "Frame pacing n/a"
            let line = lines.joined(separator: " | ") + " | \(pace) | \(st.pacing) | diffs \(st.recentDiffs)\n"
            if let h = FileHandle(forWritingAtPath: path) { h.seekToEndOfFile(); h.write(line.data(using: .utf8)!); h.closeFile() }
            else { FileManager.default.createFile(atPath: path, contents: line.data(using: .utf8)) }
        }
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.activate(ignoringOtherApps: true)
app.run()
