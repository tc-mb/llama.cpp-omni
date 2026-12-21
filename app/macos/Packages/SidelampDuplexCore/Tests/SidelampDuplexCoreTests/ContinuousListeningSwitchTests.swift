import Foundation
import Testing
@testable import SidelampDuplexCore

/// The 持续倾听 switch on every surface reads `continuousListeningBlock`; the live toolbar reads the scene snapshot.
@MainActor
@Suite("持续倾听开关与会话场景")
struct ContinuousListeningSwitchTests {
    private func makeStore() async throws -> DuplexSessionStore {
        let (store, _, _) = try await makeLoadedStore(model: ModelCatalog.testFullDuplex, powerSource: .acPower)
        return store
    }

    enum Condition: Sendable, CaseIterable { case appLock, thermal, battery }

    /// Each reason the switch shows must be one `setPresenceMode` really refuses, or the switch would lie.
    @Test("The switch is blocked exactly when turning listening on would be refused", arguments: Condition.allCases)
    func blockMatchesRefusal(condition: Condition) async throws {
        let store = try await makeStore()
        #expect(store.continuousListeningBlock == nil)

        let expected: ContinuousListeningBlock
        switch condition {
        case .appLock:
            await store.setAppLocked(true)
            expected = .locked
        case .thermal:
            store.live.currentPressure = .critical
            expected = .thermalCritical
        case .battery:
            store.hardwareProfile.powerSource = .battery(percent: 4)
            expected = .batteryCritical
        }
        #expect(store.continuousListeningBlock == expected)
        #expect(!RuntimeCopy.continuousListeningBlocked(expected).isEmpty)

        store.setPresenceMode(.continuousAmbient)
        #expect(store.presenceMode != .continuousAmbient)
    }

    @Test("After a hard brake the switch waits for 「继续」, and turning listening off is never blocked")
    func hardBrakeWaitsForResume() async throws {
        let store = try await makeStore()
        store.live.requiresManualPresenceResume = true
        #expect(store.continuousListeningBlock == .awaitingManualResume)

        store.live.requiresManualPresenceResume = false
        store.setPresenceMode(.continuousAmbient)
        store.live.requiresManualPresenceResume = true
        store.live.currentPressure = .critical
        #expect(store.continuousListeningBlock == nil)
    }

    /// A hard brake keeps `presenceMode` on so 「继续」 can restore it; the switch must not read as listening meanwhile.
    @Test("A hard brake while listening shows the switch as paused until 「继续」 or turning it off")
    func hardBrakeWhileOnReadsAsPaused() async throws {
        let store = try await makeStore()
        store.setPresenceMode(.continuousAmbient)
        #expect(store.continuousListeningSuspension == nil)

        await store.handleScreenLocked()
        #expect(store.presenceMode == .continuousAmbient)
        #expect(store.continuousListeningSuspension == .awaitingManualResume)
        store.handleScreenUnlocked()
        #expect(store.continuousListeningSuspension == .awaitingManualResume)
        #expect(store.continuousListeningBlock == nil, "turning it off stays available")
        #expect(!RuntimeCopy.continuousListeningSuspended(.awaitingManualResume).isEmpty)

        try await store.confirmResumePresenceAfterHardBrake()
        #expect(store.presenceMode == .continuousAmbient)
        #expect(store.continuousListeningSuspension == nil)

        store.handleAudioContentionChanged(active: true, sourceName: "Zoom")
        #expect(store.continuousListeningSuspension == .audioContention)
        store.setPresenceMode(.standby)
        #expect(store.continuousListeningSuspension == nil)
    }

    @Test("The live session keeps the scene it started with until it ends")
    func liveSceneSnapshot() async throws {
        let store = try await makeStore()
        store.liveSceneTitle = "日常伴侣"
        try await store.startLiveSession()
        #expect(store.activeLiveSessionSceneTitle == "日常伴侣")

        store.liveSceneTitle = "专注陪伴"
        #expect(store.activeLiveSessionSceneTitle == "日常伴侣")

        await store.endLiveSession()
        #expect(store.activeLiveSessionSceneTitle == nil)

        try await store.startLiveSession(systemPrompt: "Explicit per-call prompt")
        #expect(store.activeLiveSessionSceneTitle == nil)
        await store.endLiveSession()
    }

    @Test("Ending a 持续倾听 session turns the presence off, so no surface keeps showing it on")
    func endingAmbientSessionTurnsPresenceOff() async throws {
        let store = try await makeStore()
        store.setPresenceMode(.continuousAmbient)
        try await store.startAmbientListeningSession()
        #expect(store.isVoiceSession)

        await store.endLiveSession()
        #expect(!store.isLiveNonEnded)
        #expect(store.presenceMode == .standby)
        #expect(store.continuousListeningSuspension == nil)
    }

    @Test("A call ending leaves the presence as it was")
    func endingCallKeepsPresence() async throws {
        let store = try await makeStore()
        try await store.startLiveSession()
        await store.endLiveSession()
        #expect(store.presenceMode == .standby)
    }

    @Test("Without a voice model the switch is blocked instead of showing on while nothing listens")
    func noModelBlocks() async throws {
        let runtime = FakeAssistantRuntime()
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: FakeMediaHost(initialRoute: .privateHeadphones),
            platformVerified: runtime.capabilities,
            selectedModel: ModelCatalog.testFullDuplex,
            deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB
        )
        store.hardwareProfile.powerSource = .acPower
        #expect(store.continuousListeningBlock == .modelNotReady)
        #expect(!RuntimeCopy.continuousListeningBlocked(.modelNotReady).isEmpty)
    }

    @Test("A running call blocks 持续倾听; a typed exchange does not")
    func callBlocksTypedExchangeDoesNot() async throws {
        let store = try await makeStore()
        try await store.startLiveSession(startMuted: true)
        #expect(store.isLiveNonEnded)
        #expect(!store.isVoiceSession, "a session opened by typing is not a call")
        #expect(store.continuousListeningBlock == nil)
        await store.endLiveSession()

        try await store.startLiveSession()
        #expect(store.isVoiceSession)
        #expect(store.continuousListeningBlock == .inCall)
        #expect(!RuntimeCopy.continuousListeningBlocked(.inCall).isEmpty)
        await store.endLiveSession()
    }

    @Test("「开始通话」 turns a typed exchange into a call without ending it, and refuses inside a call")
    func startVoiceCallUpgradesTypedExchange() async throws {
        let store = try await makeStore()
        try await store.startLiveSession(startMuted: true)
        let session = store.activeLiveSessionUUID
        #expect(!store.micOn)

        try await store.startVoiceCall()
        #expect(store.isVoiceSession)
        #expect(store.micOn)
        #expect(store.activeLiveSessionUUID == session)

        await #expect(throws: StoreActionRejection.self) { try await store.startVoiceCall() }
        await store.endLiveSession()
    }

    @Test("A model operation ends a typed exchange; a call still blocks it")
    func modelOperationEndsTypedExchange() async throws {
        let store = try await makeStore()
        try await store.startLiveSession()
        #expect(!store.canModifyLoadedModel)
        await #expect(throws: StoreActionRejection.self) { try await store.unloadModel() }
        #expect(store.isLiveNonEnded)
        await store.endLiveSession()

        try await store.startLiveSession(startMuted: true)
        #expect(store.canModifyLoadedModel)
        try await store.unloadModel()
        #expect(!store.isLiveNonEnded)
        #expect(!store.isModelLoaded)
    }
}
