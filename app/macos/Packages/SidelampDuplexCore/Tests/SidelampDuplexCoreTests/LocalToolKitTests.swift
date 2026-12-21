import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("LocalToolKit Core Contracts", .timeLimit(.minutes(1)))
struct LocalToolKitTests {
    @Test("Tool succeeds with matching session and epoch and records bounded history")
    func testToolSucceedsAndRecordsBoundedHistory() async {
        let registry = LocalToolRegistry()
        let descriptor = LocalToolDescriptor(
            name: "echo",
            description: "Echo a constant payload.",
            parametersJSONSchema: #"{"type":"object","properties":{}}"#
        )
        let jpeg = Data([0xFF, 0xD8, 0x00, 0xFF, 0xD9])
        registry.register(descriptor) { _ in
            .succeeded(outputJSON: #"{"ok":true}"#, imageJPEG: jpeg)
        }
        #expect(registry.descriptors == [descriptor])

        let context = LocalToolExecutionContext(
            currentSessionID: { "sess-1" },
            currentEpoch: { 3 }
        )
        let envelope = LocalToolEnvelope(sessionID: "sess-1", epoch: 3, source: "test")
        let outcome = await registry.execute(LocalToolInvocation(envelope: envelope, name: "echo"), context: context)
        #expect(outcome.status == .succeeded)
        #expect(outcome.outputJSON == #"{"ok":true}"#)
        #expect(outcome.imageJPEG == jpeg)
        #expect(outcome.errorMessage == nil)
        #expect(outcome.durationMs >= 0)

        let missing = await registry.execute(LocalToolInvocation(envelope: envelope, name: "missing"), context: context)
        #expect(missing.status == .notFound)

        // Bound check (max 50 outcomes kept).
        for _ in 0..<(LocalToolRegistry.maxOutcomeHistory + 10) {
            _ = await registry.execute(LocalToolInvocation(envelope: LocalToolEnvelope(source: "test"), name: "echo"), context: context)
        }
        #expect(registry.lastToolOutcomes.count == LocalToolRegistry.maxOutcomeHistory)
    }

    @Test("Stale epoch is rejected pre-flight and late outputs are discarded post-flight")
    func testStaleEpochDiscardedPreAndPostFlight() async {
        let registry = LocalToolRegistry()
        var invoked = 0
        var resumeHandler: CheckedContinuation<Void, Never>?

        registry.register(LocalToolDescriptor(
            name: "slow_probe",
            description: "Wait until resumed then emit JSON and image.",
            parametersJSONSchema: #"{"type":"object"}"#
        )) { _ in
            invoked += 1
            await withCheckedContinuation { continuation in
                resumeHandler = continuation
            }
            return .succeeded(outputJSON: #"{"late":true}"#, imageJPEG: Data([0xFF, 0xD8]))
        }

        @MainActor
        final class SessionClock {
            var sessionID: String? = "sess-1"
            var epoch: UInt64 = 2
        }
        let clock = SessionClock()
        let context = LocalToolExecutionContext(
            currentSessionID: { clock.sessionID },
            currentEpoch: { clock.epoch }
        )

        // Pre-flight mismatch: wrong epoch -> handler NOT called.
        let wrongEpoch = await registry.execute(
            LocalToolInvocation(envelope: LocalToolEnvelope(sessionID: "sess-1", epoch: 1, source: "test"), name: "slow_probe"),
            context: context
        )
        #expect(wrongEpoch.status == .staleEpoch)
        #expect(invoked == 0)

        // Pre-flight mismatch: wrong session -> handler NOT called.
        let wrongSession = await registry.execute(
            LocalToolInvocation(envelope: LocalToolEnvelope(sessionID: "other", epoch: 2, source: "test"), name: "slow_probe"),
            context: context
        )
        #expect(wrongSession.status == .staleEpoch)
        #expect(invoked == 0)

        // Post-flight mismatch: epoch advances while handler is awaiting -> output & image discarded.
        let running = Task {
            await registry.execute(
                LocalToolInvocation(envelope: LocalToolEnvelope(sessionID: "sess-1", epoch: 2, source: "test"), name: "slow_probe"),
                context: context
            )
        }
        #expect(await waitUntil { resumeHandler != nil })
        clock.epoch = 3
        resumeHandler?.resume()
        resumeHandler = nil
        let lateOutcome = await running.value
        #expect(invoked == 1)
        #expect(lateOutcome.status == .staleEpoch)
        #expect(lateOutcome.outputJSON == "{}")
        #expect(lateOutcome.imageJPEG == nil)

        // Post-flight mismatch: session ends while handler is awaiting.
        let running2 = Task {
            await registry.execute(
                LocalToolInvocation(envelope: LocalToolEnvelope(sessionID: "sess-1", epoch: 3, source: "test"), name: "slow_probe"),
                context: context
            )
        }
        #expect(await waitUntil { resumeHandler != nil })
        clock.sessionID = nil
        resumeHandler?.resume()
        let endedOutcome = await running2.value
        #expect(endedOutcome.status == .staleEpoch)
        #expect(endedOutcome.imageJPEG == nil)
    }

    @Test("User-disabled channel or lock/hard-pause rejects immediately without invoking handler")
    func testUserDisabledChannelRejectedWithoutInvokingHandler() async throws {
        let registry = LocalToolRegistry()
        var invoked = 0
        registry.register(LocalToolDescriptor(
            name: "capture_camera",
            description: "Capture a camera frame.",
            parametersJSONSchema: #"{"type":"object"}"#,
            requiredChannel: .camera
        )) { _ in
            invoked += 1
            return .succeeded(outputJSON: #"{"ok":true}"#)
        }

        let disabledContext = LocalToolExecutionContext(
            isChannelEnabled: { $0 != .camera },
            isLockedOrHardPaused: { false }
        )
        let disabledOutcome = await registry.execute(
            LocalToolInvocation(envelope: LocalToolEnvelope(source: "test"), name: "capture_camera"),
            context: disabledContext
        )
        #expect(disabledOutcome.status == .channelDisabledByUser)
        #expect(disabledOutcome.errorMessage?.contains("disabled by the user in Settings") == true)
        #expect(invoked == 0)

        let lockedContext = LocalToolExecutionContext(
            isChannelEnabled: { _ in true },
            isLockedOrHardPaused: { true }
        )
        let lockedOutcome = await registry.execute(
            LocalToolInvocation(envelope: LocalToolEnvelope(source: "test"), name: "capture_camera"),
            context: lockedContext
        )
        #expect(lockedOutcome.status == .channelDisabledByUser)
        #expect(lockedOutcome.errorMessage?.contains("locked or paused") == true)
        #expect(invoked == 0)

        // Verify DuplexSessionStore channel guard wiring too.
        let store = DuplexSessionStore(runtime: FakeAssistantRuntime(), mediaHost: FakeMediaHost())
        #expect(store.isToolChannelEnabled(.camera))
        store.userDisabledToolChannels.insert(.camera)
        #expect(!store.isToolChannelEnabled(.camera))
        store.userDisabledToolChannels.remove(.camera)
        await store.handleScreenLocked(at: .now)
        #expect(store.isToolExecutionLockedOrHardPaused)
        #expect(!store.isToolChannelEnabled(.screen))
        #expect(invoked == 0)
    }

    @Test("Cancellation via cancel(requestID:) and cancelAll() aborts active tools")
    func testCancellationWorks() async {
        let registry = LocalToolRegistry()
        registry.register(LocalToolDescriptor(
            name: "sleepy",
            description: "Sleep until cancelled.",
            parametersJSONSchema: #"{"type":"object"}"#
        )) { _ in
            try await Task.sleep(for: .seconds(30))
            return .succeeded()
        }

        let context = LocalToolExecutionContext()
        let requestID = UUID()
        let task = Task {
            await registry.execute(
                LocalToolInvocation(envelope: LocalToolEnvelope(requestID: requestID, source: "test"), name: "sleepy"),
                context: context
            )
        }
        await Task.yield()
        registry.cancel(requestID: requestID)
        let outcome = await task.value
        #expect(outcome.status == .cancelled)

        let task2 = Task {
            await registry.execute(
                LocalToolInvocation(envelope: LocalToolEnvelope(source: "test"), name: "sleepy"),
                context: context
            )
        }
        await Task.yield()
        registry.cancelAll()
        let outcome2 = await task2.value
        #expect(outcome2.status == .cancelled)
    }

    @Test("autoBargeInEnabled suppresses overlap when false and triggers after 2 ticks above threshold when true")
    func testAutoBargeInToggleAndThreshold() async throws {
        let runtime = FakeAssistantRuntime(capabilities: [.liveVoice, .autoBargeIn])
        let media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities)
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        #expect(runtime.interruptCount == 0)

        // Disabled: consecutive overlap ticks must not trigger interrupt.
        store.autoBargeInEnabled = false
        store.autoBargeInThreshold = 0.08
        for _ in 0..<3 {
            media.onWaveSample?(WaveLevelSample(you: 0.25, model: 0.2, overlap: true))
        }
        await Task.yield()
        #expect(store.live.overlapTicks == 0)
        #expect(runtime.interruptCount == 0)

        // Enabled: below-threshold ticks reset overlapTicks.
        store.autoBargeInEnabled = true
        media.onWaveSample?(WaveLevelSample(you: 0.05, model: 0.2, overlap: true))
        media.onWaveSample?(WaveLevelSample(you: 0.05, model: 0.2, overlap: true))
        await Task.yield()
        #expect(store.live.overlapTicks == 0)
        #expect(runtime.interruptCount == 0)

        // First tick above threshold increments counter without interrupting yet.
        media.onWaveSample?(WaveLevelSample(you: 0.15, model: 0.2, overlap: true))
        await Task.yield()
        #expect(store.live.overlapTicks == 1)
        #expect(runtime.interruptCount == 0)

        // Second consecutive tick above threshold triggers interrupt.
        media.onWaveSample?(WaveLevelSample(you: 0.15, model: 0.2, overlap: true))
        #expect(await waitUntil { runtime.interruptCount == 1 })
        await store.endLiveSession()
    }

    @Test("Camera presence sensing and .camera vision channel are mutually exclusive")
    func testCameraPresenceAndCamera1fpsMutualExclusion() throws {
        let runtime = FakeAssistantRuntime(capabilities: [.liveVoice, .visionStillFrame])
        let media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities)

        try store.setPresenceSensingEnabled(true)
        #expect(store.presenceSensingEnabled)

        try store.setVisionChannel(.camera)
        #expect(store.visionChannel == .camera)
        #expect(!store.presenceSensingEnabled)

        try store.setPresenceSensingEnabled(true)
        #expect(store.presenceSensingEnabled)
        #expect(store.visionChannel == .off)
    }

    @Test("Muted-mic staged image advances with one synthetic silent unit without unmuting or faking speech")
    func testMutedMicStagedImageAdvancesWithSyntheticSilence() async throws {
        let runtime = PairedStillFakeRuntime()
        let media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities)
        var pushedEvents: [(metadata: CapturedAudioMetadata?, isDirectUnit: Bool)] = []
        store.onDiagnosticEvent = { event in
            if case .unitPushed(let metadata, _, _, let isDirectUnit) = event.kind {
                pushedEvents.append((metadata, isDirectUnit))
            }
        }

        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        store.setMicMuted(true)
        #expect(!store.micOn)
        #expect(!media.captureTruth.micCapturing)

        let jpeg = Data([0xFF, 0xD8, 0x11, 0x22, 0xFF, 0xD9])
        try await store.sendHDVisionFrame(jpeg)

        #expect(!store.hasPendingPairedStillFrame)
        #expect(!store.micOn)
        #expect(!media.captureTruth.micCapturing)
        // D32: muted still frame arms the bounded post-event wake window (`>= 3` units) without unmuting.
        #expect(store.live.releasedTurn == .waiting(store.live.effectivePostEventWaitBudget))
        #expect(store.turnState == .listening)
        #expect(runtime.pushedAudio.count == 1)
        #expect(runtime.pushedAudio[0].pcm == Data(count: 32_000))
        #expect(runtime.pushedAudio[0].image == jpeg)
        #expect(runtime.pushedAudio[0].forceListen == false)

        let event = try #require(pushedEvents.first)
        #expect(event.isDirectUnit)
        #expect(event.metadata?.isSyntheticSilence == true)
        #expect(event.metadata?.realFrames == 0)
        #expect(event.metadata?.paddedFrames == 16_000)

        #expect(store.transcript.count == 1)
        if case .userNote(_, _, let hasSnapshot, _) = store.transcript.first?.kind {
            #expect(hasSnapshot)
        } else {
            Issue.record("Expected .userNote live transcript entry with snapshot")
        }

        // Also verify explicit advanceMutedVisionFrame: true works even in PTT standby without unmuting.
        store.setPushToListen(true)
        let jpeg2 = Data([0xFF, 0xD8, 0x33, 0xFF, 0xD9])
        try await store.sendHDVisionFrame(jpeg2, advanceMutedVisionFrame: true)
        #expect(runtime.pushedAudio.count == 2)
        #expect(runtime.pushedAudio[1].image == jpeg2)
        #expect(runtime.pushedAudio[1].pcm == Data(count: 32_000))
        #expect(!store.micOn)

        // Deferred credit: stays staged while no credit is open, then advances as soon as credit arrives.
        store.setPushToListen(false)
        store.setMicMuted(true)
        // Exhaust wake window so the next frame does not trigger a preempting interrupt().
        store.live.releasedTurn = nil
        store.live.activeReplyMode = nil
        runtime.autoGrantNextCredit = false
        let jpeg3 = Data([0xFF, 0xD8, 0x44, 0xFF, 0xD9])
        try await store.sendHDVisionFrame(jpeg3)
        #expect(runtime.pushedAudio.count == 3)
        #expect(!store.hasInputCredit)
        // Wait for wake window to clear so jpeg4 stages without preempting/refilling credit.
        store.live.releasedTurn = nil
        store.live.activeReplyMode = nil
        let jpeg4 = Data([0xFF, 0xD8, 0x55, 0xFF, 0xD9])
        try await store.sendHDVisionFrame(jpeg4)
        #expect(store.hasPendingPairedStillFrame)
        #expect(runtime.pushedAudio.count == 3)
        runtime.onEvent?(.inputCredit(nextUnitSeq: runtime.nextSeq, prefetch: false, epoch: runtime.epoch))
        try await store.live.inputTask?.value
        #expect(!store.hasPendingPairedStillFrame)
        #expect(runtime.pushedAudio.count == 4)
        #expect(runtime.pushedAudio[3].image == jpeg4)
        #expect(!store.micOn)

        await store.endLiveSession()
    }
}
