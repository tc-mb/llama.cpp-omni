// swift-tools-version: 6.3
import PackageDescription

// macOS-only design foundation for LComni (LComniDesign): 3 surfaces × 4 model accents, Colors.xcassets,
// BrandMark, LComniMenuBarIcon, DualTrackWaveformView, typography helpers, and core L10n. Zero business logic
// or engine dependencies.
let swiftSettings: [SwiftSetting] = [
    .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("MemberImportVisibility"),
]

let package = Package(
    name: "LComniDesign",
    defaultLocalization: "zh-Hans",
    platforms: [.macOS("26.0")],
    products: [.library(name: "LComniDesign", targets: ["LComniDesign"])],
    targets: [
        .target(
            name: "LComniDesign",
            resources: [.process("Resources")],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "LComniDesignTests",
            dependencies: ["LComniDesign"],
            swiftSettings: swiftSettings
        ),
    ]
)
