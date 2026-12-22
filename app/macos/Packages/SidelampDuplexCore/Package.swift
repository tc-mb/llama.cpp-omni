// swift-tools-version: 6.3
import PackageDescription

// Engine-agnostic, UI-free rules and state machines for Sidelamp macOS:
// I1-I10 & L1-L5 invariants, capability intersection gating, abstract AssistantRuntime & MediaHost contracts,
// and deterministic fakes tested with `swift test`.
let swiftSettings: [SwiftSetting] = [
    .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("MemberImportVisibility"),
]

let package = Package(
    name: "SidelampDuplexCore",
    defaultLocalization: "zh-Hans",
    platforms: [.macOS("26.0")],
    products: [.library(name: "SidelampDuplexCore", targets: ["SidelampDuplexCore"])],
    targets: [
        .target(
            name: "SidelampDuplexCore",
            resources: [.process("Resources")],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "SidelampDuplexCoreTests",
            dependencies: ["SidelampDuplexCore"],
            swiftSettings: swiftSettings
        ),
    ]
)
