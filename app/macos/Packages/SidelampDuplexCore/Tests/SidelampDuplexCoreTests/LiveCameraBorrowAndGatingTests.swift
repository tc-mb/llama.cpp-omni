import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("Live Session Camera Borrow, Vision & Channel Gating", .timeLimit(.minutes(1)))
struct LiveCameraBorrowAndGatingTests {
    @Test("Camera borrow keeps presenceDesired, rejects idle lock, and prevents TOCTOU/ABA via channelRevision")
    func cameraBorrowPresenceDesiredIdleLockAndABA() async throws {
        let (store, _, media) = try await makeFiveTrackStore()
        try store.setPresenceSensingEnabled(true)
        #expect(store.presenceDesired)
        #expect(store.isCameraPresenceRunning)
        let rev0 = store.live.channelRevision

        // Borrow stops presence sensor without mutating `presenceDesired`, then release restores it.
        let lease1 = try #require(store.acquireCameraBorrow(requireActiveSession: false))
        #expect(lease1.revision == rev0)
        #expect(store.presenceDesired)
        #expect(store.isCameraBorrowedByTool)
        #expect(!store.isCameraPresenceRunning)
        #expect(!media.captureTruth.cameraSending)
        #expect(store.beginCameraStill(with: lease1))
        store.releaseCameraBorrow(lease1)
        #expect(!store.isCameraBorrowedByTool)
        #expect(store.presenceDesired)
        #expect(store.isCameraPresenceRunning)
        #expect(media.captureTruth.cameraSending)

        // ABA: user toggles camera channel OFF then ON while lease2 is held -> lease2 is invalidated by `channelRevision`.
        let lease2 = try #require(store.acquireCameraBorrow(requireActiveSession: false))
        store.setToolChannelEnabled(.camera, enabled: false)
        #expect(media.cancelCameraStillCount >= 1)
        #expect(!store.isToolChannelUserEnabled(.camera))
        #expect(!store.isCameraBorrowValid(lease2))
        store.setToolChannelEnabled(.camera, enabled: true)
        #expect(store.isToolChannelUserEnabled(.camera))
        #expect(store.live.channelRevision > lease2.revision)
        #expect(!store.isCameraBorrowValid(lease2))
        #expect(!store.beginCameraStill(with: lease2))
        store.releaseCameraBorrow(lease2)

        // Idle lock guard (`CanRunPresence` & `acquireCameraBorrow` while `lifecycle == .idle`).
        #expect(store.lifecycle == .idle)
        await store.handleScreenLocked()
        #expect(!store.isCameraPresenceRunning)
        #expect(store.acquireCameraBorrow(requireActiveSession: false) == nil)
        await store.setAppLocked(true)
        #expect(store.acquireCameraBorrow(requireActiveSession: false) == nil)
    }

    @Test("Active audio contention triggers beginSystemPause(.appInterrupted), cancels tools, and gates all tool channels")
    func activeAudioContentionPausesAndGatesTools() async throws {
        let (store, _, _) = try await makeFiveTrackStore()
        let registry = LocalToolRegistry()
        var started = false
        var cancelled = false
        registry.registerSlowTool(
            name: "wait",
            description: "Wait.",
            onStart: { started = true },
            onCancel: { cancelled = true }
        )
        store.attachToolRegistry(registry)
        try await store.startLiveSession(startMuted: false)
        let running = Task {
            await registry.execute(LocalToolInvocation(envelope: LocalToolEnvelope(sessionID: store.liveSessionID, epoch: store.currentEpoch, source: "test"), name: "wait"),
                                   context: store.makeToolExecutionContext())
        }
        #expect(await waitUntil { started })

        store.handleAudioContentionChanged(active: true, sourceName: "FaceTime")
        #expect(await waitUntil { store.lifecycle == .paused })
        #expect(store.pauseReason == .appInterrupted)
        #expect(!store.isToolChannelEnabled(.camera))
        #expect(!store.isToolChannelEnabled(.screen))
        #expect(!store.isToolChannelEnabled(.microphone))
        #expect(!store.isToolChannelEnabled(.systemAudio))
        _ = await running.value
        #expect(cancelled)
        await store.endLiveSession()
    }

    @Test("Restarting the same source during a timestamp anchor revokes the old frame, not the audio")
    func restartVisionBeforeSubmission() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, media) = try await makeFiveTrackStore(runtime: runtime)
        try await store.startLiveSession(startMuted: true)
        store.setMicMuted(false)
        try store.setVisionChannel(.screen)
        media.simulateVisionCapture(screen: true)
        store.updateVisionFrame(Data([1]), from: .screen)
        runtime.deferPushEvent = { [weak store] event in
            guard event.kind == .timestampAnchor, let store else { return }
            store.stopVisionSharing()
            try store.setVisionChannel(.screen)
            store.updateVisionFrame(Data([2]), from: .screen)
        }
        let audio = Data(repeating: 1, count: 32_000)
        media.simulateCapturedAudioUnit(audio)
        try await store.live.inputTask?.value
        #expect(runtime.pushedUnits.count == 1)
        #expect(runtime.pushedUnits.first?.pcm == audio)
        #expect(runtime.pushedUnits.first?.image == nil)
        #expect(store.live.pendingImageJPEG == Data([2]))
        await store.endLiveSession()
    }

    @Test("Non-live screenSending reports isActivelyCapturing and isAnyCaptureActive")
    func nonLiveScreenSendingTruth() async throws {
        let (store, _, media) = try await makeFiveTrackStore()
        #expect(!store.isActivelyCapturing)
        #expect(!store.isAnyCaptureActive)
        media.simulateVisionCapture(screen: true)
        #expect(store.isActivelyCapturing)
        #expect(store.isAnyCaptureActive)
        media.simulateVisionCapture(screen: false)
        #expect(!store.isActivelyCapturing)
    }

    @Test("Audio-only O5 omits camera/screen tools from qwen3ToolsJSON and disables vision channels")
    func audioOnlyOmitsVisionToolsAndChannels() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.capabilities = [.liveVoice, .duplexTextInject, .autoBargeIn]
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        let registry = LocalToolRegistry()
        registry.register(.init(name: "get_time", description: "时间", parametersJSONSchema: #"{"type":"object"}"#)) { _ in .succeeded() }
        registry.register(.init(name: "capture_screen_still", description: "截屏", parametersJSONSchema: #"{"type":"object"}"#, requiredChannel: .screen)) { _ in .succeeded() }
        registry.register(.init(name: "capture_camera_still", description: "拍照", parametersJSONSchema: #"{"type":"object"}"#, requiredChannel: .camera)) { _ in .succeeded() }
        store.attachToolRegistry(registry)

        #expect(!store.isToolChannelEnabled(.camera))
        #expect(!store.isToolChannelEnabled(.screen))
        try await store.startLiveSession(startMuted: true)
        let toolsJSON = try #require(runtime.startRequests.last?.toolsJSON)
        #expect(toolsJSON.contains("get_time"))
        #expect(!toolsJSON.contains("capture_screen_still"))
        #expect(!toolsJSON.contains("capture_camera_still"))
        await store.endLiveSession()
    }

    @Test("advancePendingMutedVisionFrame preempts active waitingTool/speaking turn")
    func advancePendingMutedVisionFramePreempts() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        store.setPushToListen(true)
        try await store.startLiveSession(startMuted: true)

        let registry = LocalToolRegistry()
        registry.registerSlowTool()
        store.attachToolRegistry(registry)
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1,
                               toolCall: RuntimeToolCall(callID: "m2-call", name: "slow", originUnit: 1, epoch: 1)))
        #expect(await waitUntil { store.isToolRunning })

        let jpeg = Data([0xFF, 0xD8, 0x01, 0x02, 0xFF, 0xD9])
        try await store.sendHDVisionFrame(jpeg) // Staged in PTT standby.
        #expect(store.hasPendingPairedStillFrame)
        #expect(runtime.interruptCount == 0)

        runtime.nextInterruptSurviving = ["m2-call"]
        try await store.advancePendingMutedVisionFrame()
        #expect(await waitUntil { runtime.pushedUnits.last?.image == jpeg })
        #expect(runtime.interruptCount == 1)
        #expect(!store.isToolRunning)
        await store.endLiveSession()
    }

    @Test("beginTermination blocks reconcileCameraPresence from reopening camera on borrow release")
    func beginTerminationBlocksCameraReopen() async throws {
        let (store, _, media) = try await makeFiveTrackStore()
        try store.setPresenceSensingEnabled(true)
        let lease = try #require(store.acquireCameraBorrow())
        let startsBefore = media.selectedCameraDeviceIDs.count
        store.beginTermination()
        store.releaseCameraBorrow(lease)
        #expect(!store.isCameraBorrowValid(lease))
        #expect(media.selectedCameraDeviceIDs.count == startsBefore)
        #expect(!store.live.isCameraPresenceRunning)
        #expect(!store.isToolChannelEnabled(.camera))
    }
}
