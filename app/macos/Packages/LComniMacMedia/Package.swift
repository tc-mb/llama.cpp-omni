// swift-tools-version: 6.3
import PackageDescription

// macOS-only hardware media layer: AVAudioEngine + VoiceProcessingIO AEC, CoreAudio route monitoring (L3),
// authoritative hardware capture truth (L1), dual-track call recording (I9) with temporary physical bypass (I5),
// and future ScreenCaptureKit / camera pipelines. Zero UI or inference-engine dependencies.
let swiftSettings: [SwiftSetting] = [
    .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("MemberImportVisibility"),
]

let package = Package(
    name: "LComniMacMedia",
    defaultLocalization: "zh-Hans",
    platforms: [.macOS("26.0")],
    products: [
        .library(name: "LComniMacMedia", targets: ["LComniMacMedia"]),
        .executable(name: "mac-media-probe", targets: ["MacMediaProbe"]),
    ],
    dependencies: [
        .package(path: "../LComniDuplexCore"),
    ],
    targets: [
        .target(name: "DefaultOutputListener", linkerSettings: [.linkedFramework("CoreAudio")]),
        .target(
            name: "LComniMacMedia",
            dependencies: ["DefaultOutputListener", .product(name: "LComniDuplexCore", package: "LComniDuplexCore")],
            resources: [.process("Resources")],
            swiftSettings: swiftSettings
        ),
        .executableTarget(
            name: "MacMediaProbe",
            dependencies: ["LComniMacMedia", .product(name: "LComniDuplexCore", package: "LComniDuplexCore")],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "LComniMacMediaTests",
            dependencies: ["LComniMacMedia", .product(name: "LComniDuplexCore", package: "LComniDuplexCore")],
            swiftSettings: swiftSettings
        ),
    ]
)
