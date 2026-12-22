// swift-tools-version: 6.3
import PackageDescription

// Pure SwiftUI desktop views for Sidelamp macOS: Companion HUD, Live Workspace, Dual-track Replay,
// 4-layer Inspector, Theme Picker, and Markdown renderer. Depends only on SidelampDesign + SidelampDuplexCore.
let swiftSettings: [SwiftSetting] = [
    .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("MemberImportVisibility"),
]

let package = Package(
    name: "SidelampDuplexUI",
    defaultLocalization: "zh-Hans",
    platforms: [.macOS("26.0")],
    products: [.library(name: "SidelampDuplexUI", targets: ["SidelampDuplexUI"])],
    dependencies: [
        .package(path: "../SidelampDesign"),
        .package(path: "../SidelampDuplexCore"),
    ],
    targets: [
        .target(
            name: "SidelampDuplexUI",
            dependencies: [
                .product(name: "SidelampDesign", package: "SidelampDesign"),
                .product(name: "SidelampDuplexCore", package: "SidelampDuplexCore"),
            ],
            resources: [.process("Resources")],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "SidelampDuplexUITests",
            dependencies: [
                "SidelampDuplexUI",
                .product(name: "SidelampDesign", package: "SidelampDesign"),
                .product(name: "SidelampDuplexCore", package: "SidelampDuplexCore"),
            ],
            swiftSettings: swiftSettings
        ),
    ]
)
