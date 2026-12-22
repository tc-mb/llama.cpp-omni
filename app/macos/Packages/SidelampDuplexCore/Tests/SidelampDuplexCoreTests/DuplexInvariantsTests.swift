import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("Duplex Core Safety Invariants (I1-I10 / L1-L5)")
struct DuplexInvariantsTests {
    @Test("L1: cinnabar capture indicator follows real MediaHost truth, never engine state alone")
    func testL1CaptureTruth() async throws {
        let (store, _, _) = try await makeLoadedStore(
            modelCapabilities: [.liveVoice, .localDirectoryImport],
            platformCapabilities: [.liveVoice, .localDirectoryImport]
        )
        #expect(!store.isActivelyCapturing)

        try await store.startLiveSession()
        #expect(store.isActivelyCapturing)

        // Muting mic with no vision turns off hardware capture truth -> L1 MUST go off while session stays active.
        store.setMicMuted(true)
        #expect(store.lifecycle == .active)
        #expect(!store.isActivelyCapturing)

        store.setMicMuted(false)
        #expect(store.isActivelyCapturing)
    }

    @Test("L2 & L3 & L5: headphone unplug pauses immediately, speaker->headphones does not, manual resume writes gap")
    func testL2L3L5RoutePauseAndGap() async throws {
        let (store, runtime, media) = try await makeLoadedStore(
            initialRoute: .privateHeadphones,
            modelCapabilities: [.liveVoice, .localDirectoryImport],
            platformCapabilities: [.liveVoice, .localDirectoryImport]
        )
        try await store.startLiveSession()
        runtime.emit(.decision(kind: .speak, text: "已开始为你监听。", kv: nil, metrics: nil))
        #expect(store.transcript.count == 1)

        // L3: private -> builtInSpeaker pauses immediately & clears playback.
        media.simulateRouteChange(to: .builtInSpeaker)
        await Task.yield()
        #expect(store.lifecycle == .paused)
        #expect(store.pauseReason == .headphoneUnplugged)
        #expect(!store.isActivelyCapturing)
        #expect(runtime.suspendCount == 1)
        #expect(media.playbackFlushCount >= 1)

        // L2: advancing time alone never auto-resumes; only explicit userResumeFromPause() resumes.
        store.advanceElapsedSecond()
        store.advanceElapsedSecond()
        #expect(store.lifecycle == .paused)

        try await store.userResumeFromPause()
        #expect(store.lifecycle == .active)
        #expect(store.isActivelyCapturing)
        // L5: prior transcript preserved + pause gap marker appended.
        #expect(store.transcript.count == 2)
        if case .gap(let reason, let seconds) = store.transcript[1].kind {
            #expect(reason == .headphoneUnplugged)
            #expect(seconds >= 2)
        } else {
            Issue.record("Expected L5 gap entry after resuming from pause")
        }

        // L3 converse: speaker -> headphones MUST NOT pause.
        media.simulateRouteChange(to: .privateHeadphones)
        await Task.yield()
        #expect(store.lifecycle == .active)
        #expect(runtime.suspendCount == 1)
    }

    @Test("L4: global model switching is rejected while live session is non-ended")
    func testL4BlocksGlobalSwitch() async throws {
        let (store, _, _) = try await makeLoadedStore(
            modelCapabilities: [.liveVoice, .localDirectoryImport],
            platformCapabilities: [.liveVoice, .localDirectoryImport]
        )
        try await store.startLiveSession()

        await #expect(throws: StoreActionRejection.liveSessionBlocksGlobalSwitch) {
            try await store.unloadModel()
        }
        await #expect(throws: StoreActionRejection.liveSessionBlocksGlobalSwitch) {
            try await store.switchModel(to: ModelCatalog.text15B)
        }

        await store.endLiveSession()
        try await store.unloadModel()
        #expect(!store.isModelLoaded)
    }

    @Test("Model load failure transitions bundleState to failed")
    func testLoadFailureTransitionsBundleStateToFailed() async throws {
        struct Boom: Error {}
        let runtime = FakeAssistantRuntime()
        runtime.failNextLoadWith = Boom()
        let media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media)

        await #expect(throws: Boom.self) {
            try await store.loadModel(
                BundleLoadRequest(directoryURL: URL(fileURLWithPath: "/tmp/m"), modelFilename: "x.gguf", params: store.params)
            )
        }
        if case .failed = store.bundleState {
        } else {
            Issue.record("Expected failed bundleState after load failure, got \(store.bundleState)")
        }
    }

    @Test("Quarantined fault blocks reload until helper processReaped arrives")
    func testQuarantinedReapGate() async throws {
        let (store, runtime, _) = try await makeLoadedStore(
            modelCapabilities: [.liveVoice, .localDirectoryImport],
            platformCapabilities: [.liveVoice, .localDirectoryImport]
        )
        try await store.startLiveSession()

        runtime.emit(.faulted(quarantined: true, reason: "gpu_hang"))
        #expect(!store.isActivelyCapturing)
        #expect(!store.canReloadOrStartModel)

        await #expect(throws: StoreActionRejection.waitingForHelperReap) {
            try await store.loadModel(
                BundleLoadRequest(directoryURL: "/tmp/m".isEmpty ? URL(fileURLWithPath: "/") : URL(fileURLWithPath: "/tmp/m"),
                                  modelFilename: "MiniCPM-o-5-Q3mix-p45-LES.gguf", params: store.params)
            )
        }

        runtime.emit(.processReaped)
        #expect(store.canReloadOrStartModel)
    }
}
