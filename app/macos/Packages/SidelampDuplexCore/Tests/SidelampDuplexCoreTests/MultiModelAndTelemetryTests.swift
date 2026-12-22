import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite(.timeLimit(.minutes(1)))
struct MultiModelAndTelemetryTests {
    private let attachment = TurnAttachment(filename: "chart.png", kind: .image, byteCount: 4096)

    private func makeLiveStore(isTemporary: Bool = false) async throws -> (DuplexSessionStore, FakeAssistantRuntime, FakeMediaHost) {
        try await SidelampDuplexCoreTests.makeLiveStore(
            runtime: FakeAssistantRuntime(capabilities: ModelCatalog.testFullDuplex.capabilities),
            model: ModelCatalog.testFullDuplex,
            deviceMemoryBytes: 16 * UnifiedMemoryEstimator.bytesPerGiB,
            isTemporary: isTemporary
        )
    }

    @Test func inputCreditPreservesEveryCapturedUnitInOrder() async throws {
        let (store, runtime, media) = try await makeLiveStore()
        let older = Data(repeating: 1, count: 32_000), latest = Data(repeating: 2, count: 32_000)
        let (pushes, pushed) = AsyncStream<Data>.makeStream()
        defer { pushed.finish() }
        runtime.onAudioPush = { pushed.yield($0) }
        media.simulateCapturedAudioUnit(older)
        media.simulateCapturedAudioUnit(latest)
        await Task.yield()
        #expect(runtime.pushedAudioUnits.isEmpty && !store.hasInputCredit)
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 0))
        var received = pushes.makeAsyncIterator()
        #expect(await received.next() == older)
        #expect(!store.hasInputCredit)
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: true, epoch: 0))
        #expect(!store.hasInputCredit)
        runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: true, epoch: 0))
        #expect(await received.next() == latest)
        #expect(runtime.pushedAudioUnits == [older, latest])
        await store.endLiveSession()
    }

    @Test func continuousFramesFollowTheMicWithoutQueuingOrCrossingSources() async throws {
        let (store, _, media) = try await makeLiveStore()
        let pcm = Data(count: 32_000)
        var stops = 0
        store.onVisionStopped = { stops += 1 }
        #expect(store.canShareVision)
        try store.setVisionChannel(.camera)
        media.simulateVisionCapture(camera: true)
        #expect(store.acquireCameraBorrow() == nil)
        store.updateVisionFrame(Data([1]), from: .camera)
        media.simulateCapturedAudioUnit(pcm)
        #expect(store.live.captured.last?.image == Data([1]))
        store.updateVisionFrame(Data([2]), from: .camera)
        store.updateVisionFrame(Data([3]), from: .camera)
        media.simulateCapturedAudioUnit(pcm)
        #expect(store.live.captured.compactMap(\.image) == [Data([3])])
        try store.setVisionChannel(.screen)
        media.simulateVisionCapture(screen: true)
        store.updateVisionFrame(Data([4]), from: .camera)
        #expect(store.live.pendingImageJPEG == nil && store.live.captured.compactMap(\.image).isEmpty)
        store.updateVisionFrame(Data([5]), from: .screen)
        store.setMicMuted(true)
        #expect(stops == 2 && store.visionChannel == .off && store.live.pendingImageJPEG == nil)
        store.setMicMuted(false)
        #expect(store.visionChannel == .off)
        try store.setVisionChannel(.screen)
        await store.endLiveSession()
        #expect(stops == 3 && !store.canShareVision)
    }

    @Test func backlogOverflowPausesInsteadOfReplacingSpeech() async throws {
        let (store, _, media) = try await makeLiveStore()
        for _ in 0..<LiveDuplexController.maxBufferedUnits { media.simulateCapturedAudioUnit(Data(count: 32_000)) }
        #expect(store.lifecycle == .active && store.live.inputDelayed)
        media.simulateCapturedAudioUnit(Data(count: 32_000))
        #expect(store.lifecycle == .paused && !media.captureTruth.micCapturing)
        #expect(store.lastRuntimeError != nil && store.live.captured.isEmpty)
        await store.endLiveSession()
    }

    @Test func interruptionRetainsCorrectionAndRejectsOldOutput() async throws {
        let runtime = FakeAssistantRuntime()
        let media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                       deviceMemoryBytes: 32 << 30)
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        let correction = Data(repeating: 4, count: 32_000)
        let (cuts, interrupted) = AsyncStream<Void>.makeStream()
        let (pushes, pushed) = AsyncStream<Data>.makeStream()
        defer { interrupted.finish(); pushed.finish() }
        runtime.onInterrupt = { interrupted.yield(()) }
        runtime.onAudioPush = { pushed.yield($0) }
        media.emitWave(you: 0.2, model: 0)
        media.onWaveSample?(.init(you: 0.3, model: 0.3, overlap: false))
        media.emitWave(you: 0.3, model: 0.3)
        #expect(runtime.interruptCount == 0)
        media.simulateCapturedAudioUnit(correction)
        media.emitWave(you: 0.3, model: 0.3)
        var cut = cuts.makeAsyncIterator()
        _ = await cut.next()
        #expect(store.currentEpoch == 1 && runtime.interruptCount == 1)
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 0))
        runtime.emit(.decision(kind: .speak, text: "stale", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
        #expect(!store.hasInputCredit && store.transcript.isEmpty)
        runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: false, epoch: 1))
        var audio = pushes.makeAsyncIterator()
        #expect(await audio.next() == correction)
        await store.endLiveSession()
    }

    @Test(arguments: [false, true])
    func duplexTextUsesNextCreditAheadOfAudioAndHonorsTemporaryMode(isTemporary: Bool) async throws {
        let (store, runtime, media) = try await makeLiveStore(isTemporary: isTemporary)
        let pcm = Data(count: 32_000)
        let (units, published) = AsyncStream<LiveUnitMetrics>.makeStream()
        let (audio, captured) = AsyncStream<Data>.makeStream()
        defer { published.finish(); captured.finish() }
        runtime.onAudioPush = { captured.yield($0) }
        let forward = runtime.onEvent
        runtime.onEvent = { event in
            forward?(event)
            if case .unitMetrics(let metrics, _, _, _) = event { published.yield(metrics) }
        }
        media.simulateCapturedAudioUnit(pcm)
        try await store.injectDuplexText("  补充内容\n")
        #expect(store.latestMetrics == nil && runtime.pushedAudioUnits.isEmpty)

        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: true, epoch: 0))
        var received = units.makeAsyncIterator()
        let metrics = try #require(await received.next())
        #expect(metrics.msApm == nil && metrics.msVpm == nil && metrics.visionSlices == nil)
        #expect(!store.hasInputCredit && runtime.pushedAudioUnits.isEmpty)
        let expected: [LiveTranscriptEntry.Kind] = [
            .userNote(label: "文字补充", text: "补充内容", hasSnapshot: false),
            .model(text: "已收到文字补充：补充内容", interrupted: false)
        ]
        #expect(store.transcript.map(\.kind) == expected)
        #expect(media.recorderOpenedCount == (isTemporary ? 0 : 1))

        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 0))
        #expect(!store.hasInputCredit)
        runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: false, epoch: 0))
        var pushed = audio.makeAsyncIterator()
        #expect(await pushed.next() == pcm)
        await store.endLiveSession()
    }

    @Test func prefetchedCreditWaitsForInFlightAudioBeforeSendingText() async throws {
        let (store, runtime, media) = try await makeLiveStore()
        let (audioPushes, audioParked) = AsyncStream<CheckedContinuation<Void, Never>>.makeStream()
        let (directPushes, directPublished) = AsyncStream<LiveUnitMetrics>.makeStream()
        defer { audioParked.finish(); directPublished.finish() }
        runtime.onAudioPush = { _ in await withCheckedContinuation { audioParked.yield($0) } }
        let forward = runtime.onEvent
        runtime.onEvent = { event in
            forward?(event)
            if case .unitMetrics(let metrics, _, _, _) = event { directPublished.yield(metrics) }
        }
        media.simulateCapturedAudioUnit(Data(count: 32_000))
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 0))
        var audio = audioPushes.makeAsyncIterator()
        let release = try #require(await audio.next())
        runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: true, epoch: 0))
        do {
            defer { release.resume() }
            try await store.injectDuplexText("等待当前单元")
            #expect(store.nextCreditSeq == 2 && store.latestMetrics == nil)
        }

        var direct = directPushes.makeAsyncIterator()
        #expect(await direct.next() != nil)
        #expect(!store.hasInputCredit && runtime.pushedAudioUnits.count == 1)
        await store.endLiveSession()
    }

    @Test func hdFrameWaitsForVisionUpgradeAndConsumesExactlyOneCredit() async throws {
        let (store, runtime, media) = try await makeLiveStore()
        runtime.emit(.visionState(.init(visionLoaded: false, effectiveTier: .audioOnly, effectiveStride: 0), footprintBytes: nil))
        let (units, published) = AsyncStream<LiveUnitMetrics>.makeStream()
        let (visionRequests, requested) = AsyncStream<CheckedContinuation<Void, Never>>.makeStream()
        defer { published.finish(); requested.finish() }
        runtime.onVisionTier = { await withCheckedContinuation { requested.yield($0) } }
        let forward = runtime.onEvent
        runtime.onEvent = { event in
            forward?(event)
            if case .unitMetrics(let metrics, _, _, _) = event { published.yield(metrics) }
        }
        let asset = MediaAssetRef(originalFilename: "frame.jpg", storedFilename: "frame.jpg", kind: .image, byteCount: 1)
        async let submitting: Void = store.sendHDVisionFrame(Data([1]), maxSliceNums: 3, note: " 看右上角 ", snapshotAsset: asset)
        var visionRequest = visionRequests.makeAsyncIterator()
        let release = try #require(await visionRequest.next())
        #expect(runtime.visionTiers.map(\.tier) == [.full])
        media.simulateCapturedAudioUnit(Data(count: 32_000))
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: true, epoch: 0))
        runtime.emit(.visionState(.init(visionLoaded: false, effectiveTier: .audioOnly, effectiveStride: 0,
                                        requestedTier: .full, pending: true), footprintBytes: nil))
        release.resume()
        try await submitting
        #expect(store.nextCreditSeq == 1 && store.latestMetrics == nil)
        runtime.emit(.visionState(.init(visionLoaded: true, effectiveTier: .full, effectiveStride: 1), footprintBytes: nil))

        var received = units.makeAsyncIterator()
        let metrics = try #require(await received.next())
        #expect(store.visionState?.effectiveTier == .full && store.l1VisionStatus?.isModelSeeingFrames == true)
        #expect(metrics.msApm == nil && metrics.msVpm != nil && metrics.visionSlices == 3)
        #expect(!store.hasInputCredit && runtime.pushedAudioUnits.isEmpty)
        #expect(store.transcript.first?.kind == .userNote(label: "高清看图", text: "看右上角", hasSnapshot: true, snapshotAsset: asset))
        #expect(store.transcript.first?.sessionID == store.activeLiveSessionUUID)
        await store.endLiveSession()
    }

    @Test func voiceSwitchRequiresIdleLoadedBundleAndClearsWithBundle() async throws {
        let (store, runtime, _) = try await makeLiveStore()
        let voice = VoiceProfileRequest(displayName: "参考音色", referenceAudioURL: URL(fileURLWithPath: "/voices/reference.wav"),
                                        promptCacheURL: URL(fileURLWithPath: "/voices/prompt.gguf"))
        await #expect(throws: StoreActionRejection.liveSessionBlocksGlobalSwitch) { try await store.setVoiceProfile(voice) }
        #expect(store.voiceState == nil)
        await store.endLiveSession()

        store.draftText = "生成中"
        try await store.sendDraftMessage()
        await #expect(throws: StoreActionRejection.invalidState) { try await store.setVoiceProfile(voice) }
        await store.cancelTurnGeneration()

        try await store.setVoiceProfile(voice)
        #expect(store.voiceState == VoiceRuntimeState(displayName: "参考音色", referenceAudioPath: "/voices/reference.wav",
                                                      promptSource: "prompt_cache", lastTransitionMs: 22))
        try await store.setVoiceProfile(voice)
        #expect(store.voiceState?.lastTransitionMs == 0.2)
        try await store.unloadModel()
        #expect(store.voiceState == nil)
        await #expect(throws: StoreActionRejection.invalidState) { try await store.setVoiceProfile(voice) }
        try await store.switchModel(to: ModelCatalog.testFullDuplex)
        try await store.setVoiceProfile(voice)
        runtime.emit(.processReaped)
        #expect(store.voiceState == nil)
    }

    @Test func playbackAcksDeduplicateAndFlushBeforeControlCommands() async throws {
        let (store, runtime, media) = try await makeLiveStore()
        media.onPlaybackFlush = { [unowned media] in media.simulatePlayedFramesAdvanced(unitSeq: 1, epoch: 0, playedFrames: 20) }
        runtime.onForceListen = { [unowned runtime] enabled in
            #expect(enabled && runtime.ackedPlaybacks.map(\.playedFrames) == [20])
        }
        try await store.setForceListen(true)
        try await store.setForceListen(true) // Flush reports the already acknowledged position again.
        #expect(store.forceListen && store.lastPlaybackAck?.playedFrames == 20)
        media.onPlaybackFlush = { [unowned media] in media.simulatePlayedFramesAdvanced(unitSeq: 1, epoch: 0, playedFrames: 30) }
        runtime.onInterrupt = { [unowned runtime] in #expect(runtime.ackedPlaybacks.map(\.playedFrames) == [20, 30]) }
        try await store.interruptResponse()
        #expect(runtime.interruptCount == 1 && store.currentEpoch == 1)
    }

    @Test func criticalPressureNeedsManualResumeEvenAfterRecovery() async throws {
        let (store, runtime, _) = try await makeLiveStore()
        await store.applySystemPressure(.critical)
        #expect(store.lifecycle == .paused && store.pauseReason == .thermalCritical && !store.isActivelyCapturing)
        #expect(runtime.suspendCount == 1)
        await #expect(throws: StoreActionRejection.manualResumeRequired) { try await store.userResumeFromPause() }
        await store.applySystemPressure(.nominal)
        #expect(store.lifecycle == .paused && runtime.resumeCount == 0)
        try await store.userResumeFromPause()
        #expect(store.lifecycle == .active && store.isActivelyCapturing && runtime.resumeCount == 1)
    }

    @Test func visionPreviewIsNotProofOfEncoding() async throws {
        let runtime = SimulationRuntime(deviceMemoryBytes: 16 * UnifiedMemoryEstimator.bytesPerGiB), media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                       deviceMemoryBytes: 16 * UnifiedMemoryEstimator.bytesPerGiB)
        try await store.switchModel(to: ModelCatalog.testFullDuplex)
        try await store.startLiveSession()
        try await store.setVisionTier(.throttled, stride: 2)
        try store.setVisionChannel(.previewOnly)
        #expect(store.l1VisionStatus?.isPreviewActive == true && store.l1VisionStatus?.isModelSeeingFrames == false)
        try store.setVisionChannel(.screen)
        media.simulateVisionCapture(screen: true)
        let pcm = Data(count: 32_000), image = Data([1])
        try await runtime.pushAudioUnit(pcm, imageJPEG: image, forceListen: false)
        #expect(store.latestMetrics?.visionFrame == .skippedThrottled && store.l1VisionStatus?.isModelSeeingFrames == false)
        try await runtime.pushAudioUnit(pcm, imageJPEG: image, forceListen: false)
        #expect(store.l1VisionStatus?.isModelSeeingFrames == true && store.nextCreditSeq == 3)
    }

    @Test func modelSwitchDrainsComputeAndPreservesThreadAndDraft() async throws {
        let (store, runtime, _) = try await makeLiveStore()
        runtime.emit(.decision(kind: .speak, text: "Live note", kv: nil, metrics: nil))
        await #expect(throws: StoreActionRejection.liveSessionBlocksGlobalSwitch) { try await store.switchModel(to: ModelCatalog.text15B) }
        #expect(runtime.selectedProfiles == [ModelCatalog.testFullDuplex])
        await store.endLiveSession()
        let transcript = store.transcript
        try #require(!transcript.isEmpty)
        store.draftText = "Sent"
        try await store.sendDraftMessage()
        let id = try #require(runtime.sentTurnRequests.last?.messageID)
        runtime.emit(.turnTextDelta(messageID: id, delta: "Partial", isThinking: false))
        store.draftText = "Unsent"
        store.attachDraftItemOrPrompt(attachment)
        let (drains, parked) = AsyncStream<CheckedContinuation<Void, Never>>.makeStream()
        runtime.onCancelTurn = { await withCheckedContinuation { parked.yield($0) } }
        async let switching: Void = store.switchModel(to: ModelCatalog.text15B)
        var waiting = drains.makeAsyncIterator()
        let release = try #require(await waiting.next())
        #expect(runtime.selectedProfiles == [ModelCatalog.testFullDuplex] && store.isGeneratingTurn)
        runtime.emit(.turnTextDelta(messageID: id, delta: "Ignored", isThinking: false))
        release.resume()
        try await switching
        #expect(runtime.cancelTurnCount == 1 && !store.isGeneratingTurn)
        #expect(store.messages.map(\.text) == ["Sent", "Partial"] && store.messages.last?.wasCancelled == true)
        #expect(store.transcript == transcript && store.draftText == "Unsent" && store.draftAttachments == [attachment])
        #expect(store.residentModelIDs == [ModelCatalog.text15B.id])
        #expect(store.selectedModel == ModelCatalog.text15B)
    }

    @Test func capabilityGapsRequireConfirmation() async throws {
        let runtime = SimulationRuntime(deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB)
        let store = DuplexSessionStore(runtime: runtime, mediaHost: FakeMediaHost(), platformVerified: runtime.capabilities,
                                       deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB)
        try await store.switchModel(to: ModelCatalog.text15B)
        try await store.requestStartLiveOrPrompt()
        #expect(store.capabilityGapPrompt?.missingCapability == .liveVoice && store.lifecycle == .idle)
        #expect(store.selectedModel == ModelCatalog.text15B)
        try await store.confirmCapabilityGapSwitch()
        #expect(store.selectedModel == ModelCatalog.omni5 && store.lifecycle == .active)
        await store.endLiveSession()
        runtime.deviceMemoryBytes = 16 * UnifiedMemoryEstimator.bytesPerGiB
        store.deviceMemoryBytes = runtime.deviceMemoryBytes

        try await store.switchModel(to: ModelCatalog.text15B)
        store.attachDraftItemOrPrompt(attachment)
        #expect(store.capabilityGapPrompt?.missingCapability == .turnBasedVisionDocs && store.selectedModel == ModelCatalog.text15B)
        try await store.confirmCapabilityGapSwitch()
        #expect(store.selectedModel == ModelCatalog.vision1B)
        #expect(store.draftAttachments == [attachment] && store.capabilityGapPrompt == nil)
    }

    @Test func memoryCapRejectsWithoutChangingProfile() async throws {
        let gib = UnifiedMemoryEstimator.bytesPerGiB
        let profile = ModelCatalog.vision35B, runtime = SimulationRuntime(deviceMemoryBytes: 16 * gib)
        let store = DuplexSessionStore(runtime: runtime, mediaHost: FakeMediaHost(), platformVerified: runtime.capabilities,
                                       deviceMemoryBytes: 16 * gib)
        let rejection = StoreActionRejection.insufficientMemory(.modelTooLarge)
        #expect(UnifiedMemoryEstimator.assess(profile: profile, deviceMemoryBytes: 16 * gib).level == .modelTooLarge)
        #expect(UnifiedMemoryEstimator.assess(profile: profile, deviceMemoryBytes: 32 * gib).level == .tight)
        await #expect(throws: rejection) { try await runtime.selectModelProfile(profile) }
        await #expect(throws: rejection) { try await store.switchModel(to: profile) }
        #expect(store.selectedModel == ModelCatalog.omni5 && runtime.selectedModel == ModelCatalog.omni5)
        runtime.deviceMemoryBytes = 32 * gib
        store.deviceMemoryBytes = 32 * gib
        try await store.switchModel(to: profile)
        runtime.deviceMemoryBytes = 16 * gib
        store.deviceMemoryBytes = 16 * gib
        await #expect(throws: rejection) {
            try await store.loadModel(.init(directoryURL: URL(fileURLWithPath: "/tmp/models"), modelFilename: "35B.gguf", params: store.params))
        }
        #expect(store.selectedModel == profile)
    }

    @Test func turnStreamingCancellationPreservesPartialReplyWithoutUpdatingBenchmarks() async throws {
        let runtime = FakeAssistantRuntime()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: FakeMediaHost(),
                                       platformVerified: runtime.capabilities,
                                       deviceMemoryBytes: 16 * UnifiedMemoryEstimator.bytesPerGiB)
        try await store.switchModel(to: ModelCatalog.text15B)
        #expect(store.benchmarks[ModelCatalog.text15B.id] == nil && store.telemetryHistory.isEmpty)

        store.draftText = "First question"
        try await store.sendDraftMessage()
        let cancelledID = try #require(runtime.sentTurnRequests.last?.messageID)
        runtime.emit(.turnTextDelta(messageID: cancelledID, delta: "Partial ", isThinking: false))
        await store.cancelTurnGeneration()
        #expect(store.messages.last?.wasCancelled == true)
        #expect(store.messages.last?.text == "Partial ")
        #expect(!store.isGeneratingTurn)
        #expect(store.benchmarks[ModelCatalog.text15B.id] == nil && store.telemetryHistory.isEmpty)

        store.draftText = "Second question"
        try await store.sendDraftMessage()
        let completedID = try #require(runtime.sentTurnRequests.last?.messageID)
        let metrics = TurnMetrics(prefillMs: 120, decodeMs: 480, ttftMs: 140, tokensPerSec: 64, outputTokens: 32)
        runtime.emit(.turnTextDelta(messageID: completedID, delta: "Complete answer", isThinking: false))
        runtime.emit(.turnCompleted(messageID: completedID, metrics: metrics, footprintBytes: 1_500_000_000))
        #expect(store.messages.last?.text == "Complete answer" && store.messages.last?.isStreaming == false)
        #expect(store.latestTurnMetrics == metrics && store.telemetryHistory.count == 1)
        #expect(store.benchmarks[ModelCatalog.text15B.id]?.tokensPerSec == 64)
    }

    @Test func timelineInterleavesLiveAndTurnChronologicallyAndTracksTelemetrySource() async throws {
        let runtime = SimulationRuntime(deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB)
        let store = DuplexSessionStore(runtime: runtime, mediaHost: FakeMediaHost(), platformVerified: runtime.capabilities,
                                       deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB)
        try await store.switchModel(to: ModelCatalog.testFullDuplex)
        try await store.startLiveSession()
        runtime.onEvent?(.decision(kind: .speak, text: "第一段语音", kv: nil, metrics: .init(msApm: 22, msUnitWall: 210), unitSeq: 1, epoch: 0))
        #expect(store.lastTelemetrySource == .live)
        await store.endLiveSession()

        try await store.switchModel(to: ModelCatalog.text15B)
        #expect(store.latestKv == nil && store.latestMetrics == nil)
        store.draftText = "写个总结"
        try await store.sendDraftMessage()
        #expect(store.lastTelemetrySource == .turn)

        try await store.switchModel(to: ModelCatalog.testFullDuplex)
        try await store.startLiveSession()
        runtime.onEvent?(.decision(kind: .speak, text: "第二段语音", kv: nil, metrics: .init(msApm: 25, msUnitWall: 220), unitSeq: 1, epoch: 0))
        await store.endLiveSession()

        let first = try #require(store.recordings.first)
        let second = try #require(store.recordings.last)
        let stages = ConversationFlowBuilder.build(from: store.timeline)
        try #require(stages.count == 5)
        #expect(stages[0] == .liveCallBlock(sessionID: first.id, recording: first))
        #expect(stages[2] == .textBlock(store.messages))
        #expect(stages[4] == .liveCallBlock(sessionID: second.id, recording: second))
        #expect(store.transcript.map(\.kind) == [.model(text: "第一段语音", interrupted: false),
                                                 .model(text: "第二段语音", interrupted: false)])
    }

    @Test func idleTimeoutShowsCountdownResetsOnKeepAliveAndPauses() async throws {
        let (store, _, _) = try await makeLiveStore()
        store.idleTimeoutSeconds = 35
        for _ in 0..<5 { store.advanceElapsedSecond() }
        #expect(store.idleCountdownSeconds == 30)

        store.keepLiveSessionAlive()
        #expect(store.idleCountdownSeconds == nil)

        for _ in 0..<35 { store.advanceElapsedSecond() }
        await Task.yield()
        #expect(store.lifecycle == .paused)
        #expect(store.pauseReason == .idleTimeout)
        #expect(store.idleCountdownSeconds == nil)
    }
}
