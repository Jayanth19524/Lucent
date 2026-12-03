// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "Lucent",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "Lucent",
            path: "Sources/Lucent",
            linkerSettings: [
                .linkedFramework("Metal"), .linkedFramework("MetalFX"),
                .linkedFramework("AVFoundation"), .linkedFramework("ScreenCaptureKit"),
                .linkedFramework("CoreVideo"), .linkedFramework("QuartzCore"), .linkedFramework("CoreML"),
            ]
        )
    ]
)
