import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
struct HeldSpeechTests {
    private let runtime = FakeAssistantRuntime()
    private let media = FakeMediaHost()

    private func start() async throws -> DuplexSessionStore {
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                       deviceMemoryBytes: 32 << 30)
        store.setPushToListen(true)
        store.isTemporary = true
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        #expect(!media.captureTruth.micCapturing)
        try store.beginPushToTalk()
        #expect(media.captureTruth.micCapturing)
        return store
    }
    @Test(arguments: [true, false])
    func changingListeningModePreservesMute(startMuted: Bool) async throws {
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                       deviceMemoryBytes: 32 << 30)
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession(startMuted: startMuted)
        store.setMicMuted(true)
        store.setPushToListen(true)
        store.setPushToListen(false)
        #expect(!store.micOn && !media.captureTruth.micCapturing)
        #expect(media.startAudioCaptureCount == (startMuted ? 0 : 1))
        if startMuted {
            media.audioCaptureError = StoreActionRejection.invalidState
            store.setMicMuted(false)
            #expect(store.lastRuntimeError != nil)
        }
        await store.endLiveSession()
        #expect(store.lastRuntimeError == nil)
    }

    @Test func enablingPushToListenClearsActiveOrInFlightForceListen() async throws {
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                       deviceMemoryBytes: 32 << 30)
        var events: [Bool] = []
        runtime.onForceListen = { events.append($0) }
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()

        // Active force-listen is cleared when entering PTT, keeping mic muted and clock dormant.
        try await store.setForceListen(true)
        #expect(store.forceListen && store.turnState == .forceListen)
        store.setPushToListen(true)
        await store.live.forceListenClearTask?.value
        #expect(!store.forceListen && store.turnState == .listening)
        #expect(!store.micOn && !media.captureTruth.micCapturing)
        #expect(runtime.pushedAudioUnits.isEmpty && events == [true, false])

        // Leaving PTT synchronously cancels the queued clear before it runs.
        store.setPushToListen(false)
        #expect(store.micOn && media.captureTruth.micCapturing)
        try await store.setForceListen(true)
        store.setPushToListen(true)
        let cancelledTask = store.live.forceListenClearTask
        store.setPushToListen(false)
        await cancelledTask?.value
        #expect(store.forceListen && store.micOn && media.captureTruth.micCapturing)
        try await store.setForceListen(false)

        // An in-flight setForceListen(true) finishes, then PTT immediately clears it.
        var entered: CheckedContinuation<Void, Never>?
        var release: CheckedContinuation<Void, Never>?
        runtime.onForceListenAsync = { enabled in
            guard enabled else { return }
            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                release = cont
                entered?.resume()
            }
        }
        let enableTask = Task { try await store.setForceListen(true) }
        await withCheckedContinuation { entered = $0 }
        store.setPushToListen(true)
        release?.resume()
        try await enableTask.value
        await store.live.forceListenClearTask?.value
        #expect(!store.forceListen && store.turnState == .listening && !store.micOn)

        // If runtime rejects clearing force-listen, state and error remain surfaced for the UI escape hatch.
        store.setPushToListen(false)
        runtime.onForceListenAsync = nil
        try await store.setForceListen(true)
        runtime.onForceListenAsync = { enabled in
            if !enabled { throw StoreActionRejection.invalidState }
        }
        store.setPushToListen(true)
        await store.live.forceListenClearTask?.value
        #expect(store.forceListen && store.lastRuntimeError != nil)

        await store.endLiveSession()
        #expect(store.lastRuntimeError == nil)
    }


    @Test func sharingStaysOpenBetweenHoldsButFramesPairOnlyWithHeldSpeech() async throws {
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                       deviceMemoryBytes: 32 << 30)
        store.setPushToListen(true)
        store.isTemporary = true
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        #expect(store.canShareVision && !store.micOn)
        try store.setVisionChannel(.camera)
        #expect(media.startAudioCaptureCount == 1)
        media.simulateVisionCapture(camera: true)
        store.updateVisionFrame(Data([1]), from: .camera)
        #expect(store.live.pendingImageJPEG == nil)

        try store.beginPushToTalk()
        store.updateVisionFrame(Data([2]), from: .camera)
        media.undeliveredMicrophonePCM = [Data(repeating: 1, count: 32_000)]
        store.endPushToTalk()
        #expect(store.visionChannel == .camera && store.live.captured.compactMap(\.image) == [Data([2])])
        store.updateVisionFrame(Data([3]), from: .camera)
        #expect(store.live.pendingImageJPEG == nil)

        try store.beginPushToTalk()
        store.updateVisionFrame(Data([4]), from: .camera)
        store.cancelPushToTalk()
        #expect(store.visionChannel == .camera && store.live.pendingImageJPEG == nil)

        store.setPushToListen(false)
        #expect(store.micOn && store.visionChannel == .camera)
        store.setMicMuted(true)
        #expect(store.visionChannel == .off && !store.canShareVision)
        store.setPushToListen(true)
        #expect(store.canShareVision)
        store.setMicMuted(false)
        try store.setVisionChannel(.camera)
        store.setPushToListen(false)
        #expect(!store.micOn && store.visionChannel == .off)
        await store.endLiveSession()
    }

    @Test func releaseCommitsOnlyAuthorizedAudioInOrderAndCompletesTheReply() async throws {
        let store = try await start()
        let first = Data(repeating: 1, count: 32_000)
        let second = Data(repeating: 2, count: 32_000)
        let tail = Data(repeating: 3, count: 6_400)
        media.simulateCapturedAudioUnit(first) // No credit yet.
        media.undeliveredMicrophonePCM = [second, tail]
        store.endPushToTalk()
        #expect(!media.captureTruth.micCapturing && !store.isActivelyCapturing)
        media.onCapturedAudioUnit?(Data(repeating: 9, count: 32_000)) // Late, after release.
        for seq in 1...3 {
            runtime.emit(.inputCredit(nextUnitSeq: UInt64(seq), prefetch: false, epoch: 0))
            try await store.live.inputTask?.value
        }
        #expect(runtime.pushedAudioUnits == [first, second, tail + Data(count: 25_600)])
        runtime.emit(.inputCredit(nextUnitSeq: 4, prefetch: false, epoch: 0))
        store.advanceElapsedSecond()
        try await store.live.inputTask?.value
        #expect(runtime.pushedAudioUnits.count == 4 && runtime.pushedAudioUnits.last == Data(count: 32_000))
        runtime.emit(.decision(kind: .speak, text: "开始", kv: nil, metrics: nil))
        runtime.emit(.inputCredit(nextUnitSeq: 5, prefetch: false, epoch: 0))
        store.advanceElapsedSecond()
        try await store.live.inputTask?.value
        runtime.emit(.decision(kind: .listenWithTail, text: "结束", kv: nil, metrics: nil))
        runtime.emit(.audioPCM24k(unitSeq: 5, epoch: 0, data: Data(count: 96), final: true))
        runtime.emit(.inputCredit(nextUnitSeq: 6, prefetch: false, epoch: 0))
        media.simulatePlayedFramesAdvanced(unitSeq: 5, epoch: 0, playedFrames: 24)
        await store.live.playbackAckTask?.value
        store.advanceElapsedSecond()
        try await store.live.inputTask?.value
        #expect(store.turnState == .responding && store.nextCreditSeq == 6)
        media.simulatePlayedFramesAdvanced(unitSeq: 5, epoch: 0, playedFrames: 48)
        await store.live.playbackAckTask?.value
        store.advanceElapsedSecond()
        try await store.live.inputTask?.value
        #expect(store.turnState == .listening && !store.micOn)
        #expect(runtime.pushedAudioUnits.count == 5 && store.nextCreditSeq == 6)
        #expect(media.recorderOpenedCount == 0)
        #expect(store.activeLiveModelEntryID == nil)
        #expect(store.transcript.map(\.kind) == [.model(text: "开始结束", interrupted: false)])
        await store.endLiveSession()
        try store.createNewConversation(isTemporary: false)
        #expect(store.transcript.isEmpty)
    }

    @Test func noResponseUsesBoundedTicksWithoutCatchingUpOrInventingSpeech() async throws {
        let store = try await start()
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 0))
        store.endPushToTalk() // No samples.
        store.advanceElapsedSecond()
        try await store.live.inputTask?.value
        #expect(runtime.pushedAudioUnits.isEmpty && !store.micOn)
        try store.beginPushToTalk()
        let whole = Data(repeating: 1, count: 32_000)
        media.simulateCapturedAudioUnit(whole)
        try await store.live.inputTask?.value
        store.endPushToTalk() // Exactly on a unit boundary; nothing left in the tap.
        for _ in 0..<10 { store.advanceElapsedSecond() } // No credit yet.
        #expect(runtime.pushedAudioUnits == [whole])
        for seq in 2...10 {
            runtime.emit(.inputCredit(nextUnitSeq: UInt64(seq), prefetch: false, epoch: 0))
            store.advanceElapsedSecond()
            try await store.live.inputTask?.value
        }
        #expect(runtime.pushedAudioUnits == [whole] + Array(repeating: Data(count: 32_000), count: 8))
        #expect(store.nextCreditSeq == 10 && !store.micOn && store.turnState == .listening)
        await store.endLiveSession()
    }

    @Test func pauseCancelsAPressAndResumeDoesNotReopenTheMic() async throws {
        let store = try await start()
        media.simulateCapturedAudioUnit(Data(count: 32_000))
        await store.pauseForSystemReason(.headphoneUnplugged)
        #expect(!store.pushToTalk.isActive && !store.micOn)
        try await store.userResumeFromPause()
        store.endPushToTalk() // Delayed release from the old surface.
        store.setMicMuted(false) // A menu shortcut is not a press.
        #expect(!media.captureTruth.micCapturing && !store.micOn)
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: store.currentEpoch))
        store.advanceElapsedSecond()
        try await store.live.inputTask?.value
        #expect(runtime.pushedAudioUnits.isEmpty)
        store.setPushToListen(false)
        #expect(media.captureTruth.micCapturing)
        store.setPushToListen(true)
        #expect(!media.captureTruth.micCapturing)
        await store.endLiveSession()
    }

    @Test func correctionReleasedDuringRollbackAdvancesAfterNewCredit() async throws {
        let store = try await start()
        let correction = Data(repeating: 7, count: 1600)
        media.undeliveredMicrophonePCM = [correction]
        runtime.onInterrupt = { store.endPushToTalk() }
        try await store.interruptResponse()
        runtime.onInterrupt = nil
        #expect(store.turnState == .thinking && !store.micOn)
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: store.currentEpoch))
        try await store.live.inputTask?.value
        runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: false, epoch: store.currentEpoch))
        store.advanceElapsedSecond()
        try await store.live.inputTask?.value
        #expect(runtime.pushedAudioUnits == [correction + Data(count: 30_400), Data(count: 32_000)])
        await store.endLiveSession()
    }

    @Test func interruptCancelsFurtherTicksEvenIfThereIsCredit() async throws {
        let store = try await start()
        media.undeliveredMicrophonePCM = [Data(repeating: 1, count: 1600)]
        store.endPushToTalk()
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 0))
        try await store.live.inputTask?.value
        runtime.emit(.decision(kind: .speak, text: "开始", kv: nil, metrics: nil))
        try await store.interruptResponse()
        runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: false, epoch: store.currentEpoch))
        store.advanceElapsedSecond()
        try await store.live.inputTask?.value
        #expect(runtime.pushedAudioUnits.count == 1 && store.nextCreditSeq == 2 && !store.micOn)
        await store.endLiveSession()
    }

    @Test func muteAndLockAreNotSubmissionActions() async throws {
        let store = try await start()
        media.undeliveredMicrophonePCM = [Data(repeating: 1, count: 1600)]
        store.setMicMuted(true)
        store.endPushToTalk()
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 0))
        store.advanceElapsedSecond()
        try await store.live.inputTask?.value
        #expect(runtime.pushedAudioUnits.isEmpty)
        try store.beginPushToTalk()
        await store.handleScreenLocked()
        #expect(!media.captureTruth.micCapturing && store.lifecycle == .paused)
        #expect(runtime.pushedAudioUnits.isEmpty && !media.undeliveredMicrophonePCM.isEmpty)
        await store.endLiveSession()
    }
}
