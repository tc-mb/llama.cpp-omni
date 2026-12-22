import Foundation
@testable import SidelampDuplexCore

func withTempDirectory<T>(
    _ prefix: String = "sidelamp-test",
    _ body: (URL) throws -> T
) rethrows -> T {
    let dir = FileManager.default.temporaryDirectory
        .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    return try body(dir)
}

func withTempDirectory<T>(
    _ prefix: String = "sidelamp-test",
    _ body: (URL) async throws -> T
) async rethrows -> T {
    let dir = FileManager.default.temporaryDirectory
        .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    return try await body(dir)
}

/// Polls a `@MainActor` condition with a bounded deadline for external fire-and-forget tasks
/// that expose no completion signal in production code.
@MainActor
@discardableResult
func waitUntil(
    timeout: Duration = .seconds(5),
    pollInterval: Duration = .milliseconds(1),
    _ condition: @MainActor () -> Bool
) async -> Bool {
    if condition() { return true }
    let deadline = ContinuousClock.now + timeout
    while ContinuousClock.now < deadline {
        if condition() { return true }
        try? await Task.sleep(for: pollInterval)
    }
    return condition()
}

@MainActor
func makeLoadedStore(
    runtime: FakeAssistantRuntime = FakeAssistantRuntime(),
    media: FakeMediaHost? = nil,
    initialRoute: AudioOutputRoute = .privateHeadphones,
    model: ModelProfile = ModelCatalog.omni5,
    modelCapabilities: Set<RuntimeCapability>? = nil,
    platformCapabilities: Set<RuntimeCapability>? = nil,
    powerSource: DevicePowerSource? = nil,
    deviceMemoryBytes: UInt64 = 32 * UnifiedMemoryEstimator.bytesPerGiB,
    conversationsDirectory: URL? = nil,
    modelFilename: String = "MiniCPM-o-5-Q3mix-p45-LES.gguf"
) async throws -> (DuplexSessionStore, FakeAssistantRuntime, FakeMediaHost) {
    let mediaHost = media ?? FakeMediaHost(initialRoute: initialRoute)
    let store = DuplexSessionStore(
        runtime: runtime,
        mediaHost: mediaHost,
        modelCapabilities: modelCapabilities,
        platformVerified: platformCapabilities ?? runtime.capabilities,
        selectedModel: model,
        deviceMemoryBytes: deviceMemoryBytes,
        conversationsDirectory: conversationsDirectory
    )
    if let powerSource {
        store.hardwareProfile.powerSource = powerSource
    }
    try await store.loadModel(
        BundleLoadRequest(
            directoryURL: URL(fileURLWithPath: "/tmp/models"),
            modelFilename: modelFilename,
            params: store.params
        )
    )
    return (store, runtime, mediaHost)
}

@MainActor
func makeLiveStore(
    runtime: FakeAssistantRuntime = FakeAssistantRuntime(),
    initialRoute: AudioOutputRoute = .privateHeadphones,
    model: ModelProfile = ModelCatalog.omni5,
    deviceMemoryBytes: UInt64 = 32 * UnifiedMemoryEstimator.bytesPerGiB,
    isTemporary: Bool = false,
    conversationsDirectory: URL? = nil,
    onDiagnosticEvent: (@MainActor (DuplexDiagnosticEvent) -> Void)? = nil
) async throws -> (DuplexSessionStore, FakeAssistantRuntime, FakeMediaHost) {
    let media = FakeMediaHost(initialRoute: initialRoute)
    let store = DuplexSessionStore(
        runtime: runtime,
        mediaHost: media,
        platformVerified: runtime.capabilities,
        deviceMemoryBytes: deviceMemoryBytes,
        conversationsDirectory: conversationsDirectory
    )
    store.isTemporary = isTemporary
    store.onDiagnosticEvent = onDiagnosticEvent
    try await store.switchModel(to: model)
    try await store.startLiveSession()
    return (store, runtime, media)
}

@MainActor
func makeFiveTrackStore(
    runtime: FiveTrackFakeRuntime = FiveTrackFakeRuntime()
) async throws -> (DuplexSessionStore, FiveTrackFakeRuntime, FakeMediaHost) {
    let media = FakeMediaHost()
    let store = DuplexSessionStore(
        runtime: runtime,
        mediaHost: media,
        platformVerified: runtime.capabilities
    )
    try await store.switchModel(to: ModelCatalog.omni5)
    return (store, runtime, media)
}

extension LocalToolRegistry {
    @MainActor
    func registerSlowTool(
        name: String = "slow",
        description: String = "Slow.",
        sleepDuration: Duration = .seconds(10),
        onStart: (@MainActor () -> Void)? = nil,
        onCancel: (@MainActor () -> Void)? = nil,
        outputJSON: String = #"{"late":true}"#
    ) {
        register(LocalToolDescriptor(
            name: name,
            description: description,
            parametersJSONSchema: #"{"type":"object"}"#
        )) { _ in
            onStart?()
            do {
                try await Task.sleep(for: sleepDuration)
                return .succeeded(outputJSON: outputJSON)
            } catch {
                onCancel?()
                throw error
            }
        }
    }
}
