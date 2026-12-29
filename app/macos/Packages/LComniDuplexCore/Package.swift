// swift-tools-version: 6.3
import PackageDescription

// Engine-agnostic, UI-free rules and state machines for LComni macOS:
// I1-I10 & L1-L5 invariants, capability intersection gating, abstract AssistantRuntime & MediaHost contracts,
// and deterministic fakes tested with `swift test`.
let swiftSettings: [SwiftSetting] = [
    .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
    .enableUpcomingFeature("InferIsolatedConformances"),
    .enableUpcomingFeature("MemberImportVisibility"),
]

let package = Package(
    name: "LComniDuplexCore",
    defaultLocalization: "zh-Hans",
    platforms: [.macOS("26.0")],
    products: [.library(name: "LComniDuplexCore", targets: ["LComniDuplexCore"])],
    targets: [
        .target(
            name: "LComniDuplexCore",
            resources: [.process("Resources")],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "LComniDuplexCoreTests",
            dependencies: ["LComniDuplexCore"],
            swiftSettings: swiftSettings
        ),
    ]
)
