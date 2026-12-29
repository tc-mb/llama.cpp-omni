// swift-tools-version: 6.3
import PackageDescription

// Pure SwiftUI desktop views for LComni macOS: Companion HUD, Live Workspace, Dual-track Replay,
// 4-layer Inspector, Theme Picker, and Markdown renderer. Depends only on LComniDesign + LComniDuplexCore.
let swiftSettings: [SwiftSetting] = [
    .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("MemberImportVisibility"),
]

let package = Package(
    name: "LComniDuplexUI",
    defaultLocalization: "zh-Hans",
    platforms: [.macOS("26.0")],
    products: [.library(name: "LComniDuplexUI", targets: ["LComniDuplexUI"])],
    dependencies: [
        .package(path: "../LComniDesign"),
        .package(path: "../LComniDuplexCore"),
    ],
    targets: [
        .target(
            name: "LComniDuplexUI",
            dependencies: [
                .product(name: "LComniDesign", package: "LComniDesign"),
                .product(name: "LComniDuplexCore", package: "LComniDuplexCore"),
            ],
            resources: [.process("Resources")],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "LComniDuplexUITests",
            dependencies: [
                "LComniDuplexUI",
                .product(name: "LComniDesign", package: "LComniDesign"),
                .product(name: "LComniDuplexCore", package: "LComniDuplexCore"),
            ],
            swiftSettings: swiftSettings
        ),
    ]
)
