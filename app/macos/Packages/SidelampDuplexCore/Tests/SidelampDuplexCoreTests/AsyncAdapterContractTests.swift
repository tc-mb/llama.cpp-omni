import Foundation
import Observation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("Async Adapter & Pipeline Contracts", .timeLimit(.minutes(1)))
struct AsyncAdapterContractTests {
    @Test func delayedResumeWaitsForRuntimeBeforeEnablingCapture() async throws {
        let runtime = FakeAssistantRuntime()
        let media = FakeMediaHost(initialRoute: .privateHeadphones)
        var pendingResume: CheckedContinuation<Void, any Error>?
        runtime.onResume = {
            try await withCheckedThrowingContinuation { pendingResume = $0 }
        }
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities)

        try await store.loadModel(.init(directoryURL: URL(fileURLWithPath: "/tmp/m"),
                                        modelFilename: "MiniCPM-o-5-Q3mix-p45-LES.gguf", params: store.params))
        try await store.startLiveSession()
        #expect(media.recorderOpenedCount == 1)

        await store.pauseForSystemReason(.headphoneUnplugged)
        #expect(store.lifecycle == .paused)
        #expect(!store.isActivelyCapturing)

        let resumeTask = Task { try await store.userResumeFromPause() }
        #expect(await waitUntil { pendingResume != nil })
        #expect(store.lifecycle == .paused)
        #expect(!media.captureTruth.micCapturing)

        runtime.emit(.commandRejected(op: "resume", reason: "audio_device_unavailable"))
        let firstCont = pendingResume
        pendingResume = nil
        firstCont?.resume(throwing: StoreActionRejection.invalidState)
        await #expect(throws: StoreActionRejection.self) { try await resumeTask.value }
        #expect(store.lifecycle == .paused)
        #expect(!store.isActivelyCapturing)

        let secondResume = Task { try await store.userResumeFromPause() }
        #expect(await waitUntil { pendingResume != nil })
        runtime.emit(.resumed(kv: nil, helperFootprintBytes: nil, epoch: 1))
        let secondCont = pendingResume
        pendingResume = nil
        secondCont?.resume()
        try await secondResume.value
        #expect(store.lifecycle == .active)
        #expect(store.isActivelyCapturing)
        // Pause + resume must keep the single ordinary recording session without opening a second one.
        #expect(media.recorderOpenedCount == 1)
    }

    @Test func delayedFinishBindsEachSummaryToItsRecordingAndBenchmarks() async throws {
        try await withTempDirectory("sidelamp-finish") { directory in
            let runtime = FakeAssistantRuntime()
            let media = FakeMediaHost()
            var pendingFinish: CheckedContinuation<Void, any Error>?
            var activeSessionID: String?
            let (requests, received) = AsyncStream<Void>.makeStream()
            defer { received.finish() }
            runtime.onFinish = {
                try await withCheckedThrowingContinuation { continuation in
                    pendingFinish = continuation
                    received.yield(())
                }
            }
            let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                           selectedModel: ModelCatalog.omni5,
                                           conversationsDirectory: directory)
            var finishes = requests.makeAsyncIterator()

            @MainActor func resolveFinish(summary: LiveSessionSummary) {
                if let id = activeSessionID {
                    activeSessionID = nil
                    runtime.emit(.closed(sessionID: id, summary: summary, helperFootprintBytes: nil))
                }
                let c = pendingFinish
                pendingFinish = nil
                c?.resume()
            }

            try await store.loadModel(.init(directoryURL: URL(fileURLWithPath: "/tmp/m"),
                                            modelFilename: "MiniCPM-o-5-Q3mix-p45-LES.gguf", params: store.params))
            try await store.startLiveSession()
            let firstID = try #require(store.activeLiveSessionUUID)
            activeSessionID = firstID.uuidString
            runtime.emit(.unitMetrics(.init(msApm: 30, msUnitWall: 310, rtf: 0.31), helperFootprintBytes: nil, unitSeq: 1, epoch: 0))

            let endTask = Task { await store.endLiveSession() }
            _ = await finishes.next()
            #expect(store.isLiveNonEnded)

            let expectedSummary = LiveSessionSummary(firstAudioMs: 420, droppedTurns: 0, kvPeakUsed: 900, totalUnits: 5, speakUnits: 2, listenUnits: 3)
            resolveFinish(summary: expectedSummary)
            await endTask.value

            #expect(store.lifecycle == .ended)
            #expect(store.lastSummary == expectedSummary)
            #expect(store.benchmarks[ModelCatalog.omni5.id]?.firstAudioMs == 420)
            #expect(store.benchmarks[ModelCatalog.omni5.id]?.rtf == 0.31)

            try await store.startLiveSession()
            let secondID = try #require(store.activeLiveSessionUUID)
            activeSessionID = secondID.uuidString
            let secondEnd = Task { await store.endLiveSession() }
            _ = await finishes.next()
            runtime.emit(.closed(sessionID: firstID.uuidString, summary: expectedSummary, helperFootprintBytes: nil))
            #expect(store.isLiveNonEnded && store.activeLiveSessionUUID == secondID)
            let secondSummary = LiveSessionSummary(firstAudioMs: 275, kvPeakUsed: 1_310, unitTotalP50Ms: 310)
            resolveFinish(summary: secondSummary)
            await secondEnd.value

            let id = store.activeConversationID
            let persistence = store.conversation.persistence
            let document = try #require(persistence.loadDocument(id: id))
            #expect(document.recordings.map(\.id) == [firstID, secondID])
            #expect(document.recordings.map(\.summary) == [expectedSummary, secondSummary])
            let cards = document.timeline.compactMap { entry -> DualTrackRecordingRef? in
                if case .liveSessionCard(let ref) = entry { return ref }
                return nil
            }
            #expect(cards == document.recordings)
            for ref in cards {
                let session = try #require(persistence.sessionDirectory(conversationID: id, sessionID: ref.id))
                let file = try Data(contentsOf: session.appendingPathComponent("session.json"))
                #expect(try JSONDecoder().decode(DualTrackRecordingRef.self, from: file).summary == ref.summary)
            }
        }
    }

    @Test func commandRejectedDoesNotTearDownLiveSessionOrLoadedBundle() async throws {
        let (store, runtime, _) = try await makeLiveStore()
        runtime.emit(.commandRejected(op: "set_vision_tier", reason: "vision disabled"))
        #expect(store.lifecycle == .active)
        #expect(store.isModelLoaded)
        #expect(store.lastRuntimeError != nil)
    }

    @Test func rejectedVisionTierUnblocksPendingAudioPush() async throws {
        let (store, runtime, media) = try await makeLiveStore()
        runtime.emit(.visionState(.init(visionLoaded: false, effectiveTier: .audioOnly, effectiveStride: 0), footprintBytes: nil))

        runtime.failVisionTierWith = StoreActionRejection.capabilityUnavailable(.visionStillFrame)
        await #expect(throws: StoreActionRejection.self) {
            try await store.sendHDVisionFrame(Data([0xFF, 0xD8]), maxSliceNums: 4, note: "看图")
        }

        let pcm = Data(repeating: 7, count: 32_000)
        media.simulateCapturedAudioUnit(pcm)
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 0))
        try await store.live.inputTask?.value
        #expect(runtime.pushedAudioUnits == [pcm])
    }

    @Test func pendingSpeechCannotCommitTextOrSurviveInterruptionAndFailure() async throws {
        let (store, runtime, media) = try await makeLiveStore()
        let before = store.timeline
        runtime.emit(.speechPending(unitSeq: 1, epoch: 0))
        #expect(store.turnState == .listening) // no admitted input
        for i in 0...1 {
            let seq = UInt64(i + 1), epoch = UInt64(i)
            media.simulateCapturedAudioUnit(Data(repeating: 0, count: 32_000))
            runtime.emit(.inputCredit(nextUnitSeq: seq, prefetch: false, epoch: epoch))
            try await store.live.inputTask?.value
            runtime.emit(.speechPending(unitSeq: seq, epoch: epoch))
            #expect(store.turnState == .thinking && store.timeline == before && !store.live.hasInputCredit)
            #expect(store.live.thinkingSecondsRemaining == store.live.thinkingTimeoutSeconds)
            if i == 0 {
                runtime.emit(.interrupted(newEpoch: 1))
                runtime.emit(.speechPending(unitSeq: seq, epoch: epoch))
                runtime.emit(.decision(kind: .speak, text: "旧回答", kv: nil, metrics: nil, unitSeq: seq, epoch: epoch))
                #expect(store.turnState == .listening && store.timeline == before)
            }
        }
        runtime.emit(.faulted(quarantined: false, reason: "voice failed"))
        #expect(store.lifecycle == .ended)
        #expect(!store.timeline.contains { if case .liveEntry(let entry) = $0, case .model = entry.kind { true } else { false } })
    }

    @Test func fullWaveHistoryPublishesOncePerTick() {
        @MainActor final class Counter {
            var changes = 0
            func watch(_ store: TelemetryStore) {
                withObservationTracking { _ = store.waveSamples } onChange: { [weak store] in
                    MainActor.assumeIsolated {
                        self.changes += 1
                        if let store { self.watch(store) }
                    }
                }
            }
        }
        let store = TelemetryStore()
        let samples = (0...160).map { WaveLevelSample(you: Double($0) / 160, model: 0) }
        for sample in samples.prefix(160) { store.appendWaveSample(sample) }
        let counter = Counter()
        counter.watch(store)
        store.appendWaveSample(samples[160])
        #expect(counter.changes == 1)
        #expect(store.waveSamples.elementsEqual(samples.dropFirst()))
    }

    @Test func waveSamplesDriveUserSpeakingAndOverlapTurnStates() async throws {
        let (store, runtime, media) = try await makeLiveStore()
        #expect(store.turnState == .listening)

        media.onWaveSample?(WaveLevelSample(you: 0.25, model: 0.0))
        #expect(store.turnState == .userSpeaking)

        runtime.emit(.decision(kind: .speak, text: "回应中", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
        media.onWaveSample?(WaveLevelSample(you: 0.25, model: 0.22, overlap: true))
        #expect(store.turnState == .overlap)

        for _ in 0..<7 {
            media.onWaveSample?(WaveLevelSample(you: 0.0, model: 0.2))
        }
        #expect(store.turnState == .responding)
    }
}
