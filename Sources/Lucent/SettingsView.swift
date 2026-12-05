import SwiftUI

/// What the user changed in the Settings window. The app applies it, then writes the real state back
/// into `SettingsModel`, so the window always shows what Lucent is actually doing.
enum SettingChange {
    case mode(PlayMode), resolution(Int), upscale(Bool), sharpness(Double), shadows(Double)
    case frameGen(Bool), aiEngine(Bool), fps120(Bool), compare(Bool), vsync(Bool)
    case stats(Bool), graph(Bool), markers(Bool)
    case savePicture, fullScreen
}

final class SettingsModel: ObservableObject {
    @Published var mode: PlayMode? = .smooth60
    @Published var resolutions: [String] = []
    @Published var resolution = 0
    @Published var resolutionNote = ""
    @Published var upscale = true
    @Published var sharpness = 0.5
    @Published var shadows = 0.0
    @Published var frameGen = true
    @Published var aiEngine = true
    @Published var aiAvailable = true
    @Published var fps120 = false
    @Published var screenHz = 60
    @Published var compare = false
    @Published var vsync = true
    @Published var stats = false
    @Published var graph = false
    @Published var markers = false
    @Published var hasSource = false
    // Live status line at the top.
    @Published var sourceName = "No source"
    @Published var live = false
    @Published var statusLine = ""

    var send: (SettingChange) -> Void = { _ in }

    func binding<T>(_ keyPath: KeyPath<SettingsModel, T>, _ change: @escaping (T) -> SettingChange) -> Binding<T> {
        Binding(get: { self[keyPath: keyPath] }, set: { self.send(change($0)) })
    }
}

/// The accent used across the window: a cool, luminous cyan that reads well over a dark game picture.
let lucentAccent = Color(red: 0.38, green: 0.80, blue: 0.93)

struct SettingsView: View {
    @ObservedObject var model: SettingsModel

    var body: some View {
        VStack(spacing: 0) {
            header
            Form {
                modeSection
                pictureSection
                frameGenSection
                displaySection
                overlaySection
            }
            .formStyle(.grouped)
            .scrollContentBackground(.hidden)
            footer
        }
        .frame(width: 460, height: 720)
        .background(.background)
        .tint(lucentAccent)
    }

    // MARK: Header: what Lucent is doing right now

    private var header: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text(model.sourceName)
                    .font(.headline)
                    .lineLimit(1)
                Text(model.statusLine.isEmpty ? " " : model.statusLine)
                    .font(.callout)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .contentTransition(.numericText())
            }
            Spacer(minLength: 8)
            HStack(spacing: 6) {
                Circle()
                    .fill(model.live ? Color.green : Color.secondary.opacity(0.5))
                    .frame(width: 8, height: 8)
                Text(model.live ? "Live" : (model.hasSource ? "No signal" : "Idle"))
                    .font(.callout.weight(.medium))
                    .foregroundStyle(model.live ? .primary : .secondary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(Capsule().fill(.quaternary.opacity(0.6)))
            .accessibilityElement(children: .combine)
        }
        .padding(.horizontal, 24)
        .padding(.top, 4)
        .padding(.bottom, 6)
    }

    // MARK: Sections

    private var modeSection: some View {
        Section {
            Picker("Mode", selection: model.binding(\.modeTag) { .mode(PlayMode(rawValue: $0) ?? .smooth60) }) {
                ForEach(PlayMode.allCases, id: \.self) { Text($0.name).tag($0.rawValue) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            Text(modeDetail)
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        } header: {
            Text("Mode")
        }
    }

    private var modeDetail: String {
        guard let mode = model.mode else { return "Custom: your own mix of the settings below." }
        if mode == .smooth120 && model.screenHz < 110 {
            return "AI frame gen 30 → 120 fps. This screen is \(model.screenHz) Hz, so you'll see 60 fps."
        }
        return mode.detail
    }

    private var pictureSection: some View {
        Section {
            Picker(selection: model.binding(\.resolution) { .resolution($0) }) {
                ForEach(Array(model.resolutions.enumerated()), id: \.offset) { Text($0.element).tag($0.offset) }
            } label: {
                Text("Output resolution")
                if !model.resolutionNote.isEmpty { Text(model.resolutionNote) }
            }
            Toggle(isOn: model.binding(\.upscale) { .upscale($0) }) {
                Text("Upscale")
                Text("MetalFX AI upscaling to the output size")
            }
            sliderRow("Sharpness", value: model.binding(\.sharpness) { .sharpness($0) })
            sliderRow("Shadow detail", value: model.binding(\.shadows) { .shadows($0) },
                      caption: "Brings out detail in dark scenes. Blacks stay black.")
        } header: {
            Text("Picture")
        }
    }

    private var frameGenSection: some View {
        Section {
            Toggle(isOn: model.binding(\.frameGen) { .frameGen($0) }) {
                Text("Generate frames")
                Text("Adds in-between frames for smoother motion")
            }
            Picker("Engine", selection: model.binding(\.aiEngine) { .aiEngine($0) }) {
                Text("AI (RIFE)").tag(true)
                Text("Fast blend").tag(false)
            }
            .pickerStyle(.segmented)
            .fixedSize()
            .disabled(!model.frameGen)
            Toggle(isOn: model.binding(\.fps120) { .fps120($0) }) {
                Text("120 fps output")
                if model.fps120 && model.screenHz < 110 {
                    Text("This screen is \(model.screenHz) Hz, so you'll see 60 fps.")
                        .foregroundStyle(.orange)
                } else {
                    Text("Three AI frames per game frame. Needs a 120 Hz screen.")
                }
            }
            .disabled(!model.frameGen)
        } header: {
            Text("Frame generation")
        } footer: {
            if model.aiEngine && !model.aiAvailable {
                Text("The AI model is missing, so the fast blend is used.").foregroundStyle(.orange)
            }
        }
    }

    private var displaySection: some View {
        Section("Display") {
            Toggle(isOn: model.binding(\.vsync) { .vsync($0) }) {
                Text("V-Sync")
                Text("Even frame pacing, no tearing")
            }
            Toggle(isOn: model.binding(\.compare) { .compare($0) }) {
                Text("Compare with original")
                Text("Left half shows the untouched capture")
            }
        }
    }

    private var overlaySection: some View {
        Section("Overlays") {
            Toggle("Stats", isOn: model.binding(\.stats) { .stats($0) })
            Toggle("Frame pacing graph", isOn: model.binding(\.graph) { .graph($0) })
            Toggle("Frame markers", isOn: model.binding(\.markers) { .markers($0) })
        }
    }

    private func sliderRow(_ title: String, value: Binding<Double>, caption: String? = nil) -> some View {
        LabeledContent {
            HStack(spacing: 10) {
                Slider(value: value, in: 0...1)
                    .frame(width: 170)
                Text("\(Int((value.wrappedValue * 100).rounded()))%")
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    .frame(width: 38, alignment: .trailing)
            }
        } label: {
            Text(title)
            if let caption { Text(caption) }
        }
    }

    // MARK: Footer actions

    private var footer: some View {
        VStack(spacing: 0) {
            Divider()
            HStack {
                Button { model.send(.savePicture) } label: {
                    Label("Save Picture", systemImage: "camera")
                }
                .disabled(!model.hasSource)
                .help("Saves exactly what Lucent shows to Pictures/Lucent")
                Spacer()
                Button { model.send(.fullScreen) } label: {
                    Label("Full Screen", systemImage: "arrow.up.left.and.arrow.down.right")
                }
            }
            .controlSize(.large)
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
        }
    }
}

extension SettingsModel {
    /// The segmented control's selection: a mode's raw value, or 0 for a custom mix (no segment lit).
    var modeTag: Int { mode?.rawValue ?? 0 }
}
