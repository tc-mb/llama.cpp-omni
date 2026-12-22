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
    name: "SidelampMacMedia",
    defaultLocalization: "zh-Hans",
    platforms: [.macOS("26.0")],
    products: [
        .library(name: "SidelampMacMedia", targets: ["SidelampMacMedia"]),
        .executable(name: "mac-media-probe", targets: ["MacMediaProbe"]),
    ],
    dependencies: [
        .package(path: "../SidelampDuplexCore"),
    ],
    targets: [
        .target(name: "DefaultOutputListener", linkerSettings: [.linkedFramework("CoreAudio")]),
        .target(
            name: "SidelampMacMedia",
            dependencies: ["DefaultOutputListener", .product(name: "SidelampDuplexCore", package: "SidelampDuplexCore")],
            resources: [.process("Resources")],
            swiftSettings: swiftSettings
        ),
        .executableTarget(
            name: "MacMediaProbe",
            dependencies: ["SidelampMacMedia", .product(name: "SidelampDuplexCore", package: "SidelampDuplexCore")],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "SidelampMacMediaTests",
            dependencies: ["SidelampMacMedia", .product(name: "SidelampDuplexCore", package: "SidelampDuplexCore")],
            swiftSettings: swiftSettings
        ),
    ]
)
