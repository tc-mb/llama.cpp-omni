// swift-tools-version: 6.3
import PackageDescription

// macOS-only design foundation for Sidelamp (SidelampDesign): 3 surfaces × 4 model accents, Colors.xcassets,
// BrandMark, SidelampMenuBarIcon, DualTrackWaveformView, typography helpers, and core L10n. Zero business logic
// or engine dependencies.
let swiftSettings: [SwiftSetting] = [
    .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("MemberImportVisibility"),
]

let package = Package(
    name: "SidelampDesign",
    defaultLocalization: "zh-Hans",
    platforms: [.macOS("26.0")],
    products: [.library(name: "SidelampDesign", targets: ["SidelampDesign"])],
    targets: [
        .target(
            name: "SidelampDesign",
            resources: [.process("Resources")],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "SidelampDesignTests",
            dependencies: ["SidelampDesign"],
            swiftSettings: swiftSettings
        ),
    ]
)
