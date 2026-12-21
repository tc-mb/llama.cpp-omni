import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("Interaction Audit Regressions")
struct InteractionAuditRegressionTests {
    @Test("Temporary live call survives browsing Today, keeps RAM captions + L5 gap, and wipes on leave")
    func testTemporaryLiveSurvivesSwitchAndWipesCleanly() async throws {
        try await withTempDirectory("minicpm-temp-live") { dir in
            let runtime = SimulationRuntime()
            let media = FakeMediaHost()
            let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                           conversationsDirectory: dir)
            try store.createNewConversation(isTemporary: true)
            try await store.switchModel(to: ModelCatalog.omni5)
            try await store.startLiveSession()
            let tempID = store.activeConversationID

            runtime.onEvent?(.decision(kind: .speak, text: "临时第一句", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
            await store.pauseForSystemReason(.userPaused)
            try await store.userResumeFromPause()
            #expect(store.transcript.contains { if case .gap(.userPaused, _) = $0.kind { true } else { false } })

            // Browse Today while temporary live session stays active (L4): returnToLiveConversation must restore it!
            try store.selectAmbientStream()
            #expect(store.isViewingOtherConversationDuringLive)
            #expect(!store.isTemporary)
            runtime.onEvent?(.decision(kind: .speak, text: "后台继续说", kv: nil, metrics: nil, unitSeq: 2, epoch: store.currentEpoch))
            runtime.onEvent?(.decision(kind: .listenWithTail, text: "完毕。", kv: nil, metrics: nil, unitSeq: 3, epoch: store.currentEpoch))

            try store.returnToLiveConversation()
            #expect(store.isTemporary)
            #expect(store.activeConversationID == tempID)
            #expect(store.transcript.count == 3)
            #expect(store.transcript.last?.kind == .model(text: "后台继续说完毕。", interrupted: false))

            // End temporary live while viewing Today -> RAM-only container discarded immediately, zero files on disk.
            try store.selectAmbientStream()
            await store.endLiveSession()
            #expect(!store.isLiveNonEnded)
            #expect(!FileManager.default.fileExists(atPath: dir.path))
            #expect(media.recorderOpenedCount == 0)
        }
    }

    @Test("Paired-still O5 runtime stages frame during PTT standby/mute and logs only when paired with audio")
    func testPairedStillStagesInPTTAndSurvivesMuteAndInterrupt() async throws {
        let runtime = PairedStillFakeRuntime()
        let media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities)
        try await store.switchModel(to: ModelCatalog.omni5)
        store.setPushToListen(true)
        try await store.startLiveSession()
        #expect(!store.micOn)

        let jpeg = Data([0xFF, 0xD8, 0xFF, 0xD9])
        try await store.sendHDVisionFrame(jpeg)
        #expect(store.hasPendingPairedStillFrame)
        // Not paired with audio yet, so no premature timeline claim.
        #expect(store.transcript.isEmpty)

        // Muting or interrupting must not discard the staged still frame.
        store.setMicMuted(true)
        try await store.interruptResponse()
        #expect(store.hasPendingPairedStillFrame)

        // Next captured audio unit pairs with the staged still and logs the note honestly.
        try store.beginPushToTalk()
        media.simulateCapturedAudioUnit(Data(repeating: 1, count: 32_000))
        try await store.live.inputTask?.value
        #expect(!store.hasPendingPairedStillFrame)
        #expect(runtime.pushedAudio.first?.image == jpeg)
        #expect(store.transcript.count == 1)

        // Cancel clears a newly staged frame without logging.
        try await store.sendHDVisionFrame(jpeg)
        #expect(store.hasPendingPairedStillFrame)
        store.cancelPendingStillFrame()
        #expect(!store.hasPendingPairedStillFrame)
        await store.endLiveSession()
    }

    @Test("Declining resume after screen lock hard brake releases banner without resuming capture")
    func testDeclineHardBrakeClearsLockWithoutResuming() async throws {
        let runtime = SimulationRuntime()
        let media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities)
        try await store.switchModel(to: ModelCatalog.omni5)
        store.setPresenceMode(.continuousAmbient)
        let now = Date(timeIntervalSince1970: 1_760_000_000)

        await store.handleScreenLocked(at: now)
        let summary = store.handleScreenUnlocked(at: now.addingTimeInterval(60))
        #expect(summary.requiresManualResume)
        #expect(store.requiresManualPresenceResume)

        store.dismissAwayReturnSummary()
        #expect(store.pendingAwayReturnSummary == nil)
        #expect(!store.requiresManualPresenceResume)
        #expect(store.presenceMode == .standby)
        #expect(!store.isActivelyCapturing)
    }

    @Test("Battery < 5% blocks live start/resume and unexpected audio capture stop pauses active call")
    func testLowBatteryBlocksLiveAndCaptureInterruptPauses() async throws {
        let runtime = SimulationRuntime()
        let media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities)
        try await store.switchModel(to: ModelCatalog.omni5)

        store.hardwareProfile.powerSource = .battery(percent: 4)
        await #expect(throws: StoreActionRejection.invalidState) {
            try await store.startLiveSession()
        }

        store.hardwareProfile.powerSource = .acPower
        try await store.startLiveSession()
        #expect(store.lifecycle == .active)

        // Unexpected hardware capture interruption must pause the live session cleanly.
        media.onCaptureInterrupted?("音频采集已中断，通话已暂停。")
        #expect(store.lifecycle == .paused)

        // Battery dropping below 5% while paused blocks manual resume.
        store.hardwareProfile.powerSource = .battery(percent: 3)
        await #expect(throws: StoreActionRejection.manualResumeRequired) {
            try await store.userResumeFromPause()
        }
        await store.endLiveSession()
    }

    @Test("effectiveContextLength reflects 16,384 before load, actual runtime n_ctx when loaded, and params.nCtx for specialists")
    func testEffectiveContextLengthForOmni5AndSpecialists() async throws {
        let runtime = FakeAssistantRuntime()
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: FakeMediaHost(),
            platformVerified: runtime.capabilities,
            deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB
        )
        #expect(store.selectedModel.id == ModelCatalog.omni5.id)
        #expect(store.params.nCtx == 4096)
        #expect(store.effectiveContextLength == 16_384)

        runtime.onEvent?(.omniRuntimeUpdated(OmniRuntimeTelemetry(
            executor: "llama.cpp-omni",
            contextCells: 4096,
            talkerCapacity: 4096,
            expertSlots: 256,
            prefetchDepth: 8,
            modelFileBytes: 1_000,
            auxiliaryFileBytes: 100,
            visionLoaded: true,
            fiveTrackSupported: false,
            fiveTrackEnabled: false,
            textOutputSupported: true
        )))
        #expect(store.effectiveContextLength == 4096)

        try await store.switchModel(to: ModelCatalog.text15B)
        #expect(store.effectiveContextLength == store.params.nCtx)
    }

    @Test("RuntimeCopy.loadingStage suppresses redundant generic loading suffix in developer mode")
    func testLoadingStageSuppressesGenericLoadingSuffix() {
        CoreL10n.withLocale(Locale(identifier: "zh-Hans")) {
            #expect(RuntimeCopy.loadingStage("loading", technical: true) == "正在加载模型")
            #expect(RuntimeCopy.loadingStage("loading", technical: false) == "正在加载模型")
            #expect(RuntimeCopy.loadingStage("llm", technical: true) == "正在加载语言能力（llm）")
        }
    }

    @Test("PersonaPresetItem.localizedTitle translates built-ins under en locale and preserves custom titles")
    func testPersonaPresetLocalizedTitle() {
        CoreL10n.withLocale(Locale(identifier: "en")) {
            let companion = PersonaPresetItem.defaults.first { $0.id == "companion" }!
            #expect(companion.localizedTitle == "Daily Companion")

            let custom = PersonaPresetItem(
                id: "custom-1",
                title: "我的自定义搭档",
                systemPrompt: "Custom"
            )
            #expect(custom.localizedTitle == "我的自定义搭档")
        }
    }

    @Test("Live model chunks merge per spoken turn across .speak -> .listenWithTail and split cleanly across turns")
    func testLiveModelChunksMergePerTurn() async throws {
        try await withTempDirectory("minicpm-live-merge") { dir in
            let runtime = FakeAssistantRuntime()
            let media = FakeMediaHost()
            let store = DuplexSessionStore(
                runtime: runtime,
                mediaHost: media,
                platformVerified: runtime.capabilities,
                deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB,
                conversationsDirectory: dir
            )
            try await store.switchModel(to: ModelCatalog.omni5)
            try await store.startLiveSession()

            // Turn 1: empty leading speak unit + 3 text chunks ending with .listenWithTail.
            for _ in 0..<19 { store.advanceElapsedSecond() }
            runtime.emit(.decision(kind: .speak, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
            #expect(store.transcript.isEmpty)
            runtime.emit(.decision(kind: .speak, text: "你好，", kv: nil, metrics: nil, unitSeq: 2, epoch: 0))
            let firstID = try #require(store.transcript.first?.id)
            #expect(store.activeLiveModelEntryID == firstID)

            runtime.emit(.decision(kind: .speak, text: "今天想", kv: nil, metrics: nil, unitSeq: 3, epoch: 0))
            store.advanceElapsedSecond()
            runtime.emit(.decision(kind: .listenWithTail, text: "聊点什么呢？", kv: nil, metrics: nil, unitSeq: 4, epoch: 0))
            #expect(store.activeLiveModelEntryID == nil)
            #expect(store.transcript.count == 1)
            #expect(store.transcript[0].id == firstID)
            #expect(store.transcript[0].startSeconds == 19)
            #expect(store.transcript[0].endSeconds == nil)
            #expect(store.transcript[0].kind == .model(text: "你好，今天想聊点什么呢？", interrupted: false))

            // Turn 2: multi-unit reply closed by an empty .listenWithTail boundary unit.
            runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 5, epoch: 0))
            for _ in 0..<19 { store.advanceElapsedSecond() }
            for (offset, chunk) in ["我是面", "壁智能", "助手小钢炮，", "是来", "陪你聊天", "的。"].enumerated() {
                if offset > 0 { store.advanceElapsedSecond() }
                runtime.emit(.decision(kind: .speak, text: chunk, kv: nil, metrics: nil, unitSeq: UInt64(6 + offset), epoch: 0))
            }
            let secondID = try #require(store.activeLiveModelEntryID)
            #expect(secondID != firstID)
            runtime.emit(.decision(kind: .listenWithTail, text: "", kv: nil, metrics: nil, unitSeq: 12, epoch: 0))
            #expect(store.activeLiveModelEntryID == nil)

            // Turn 3: single-unit reply (.listenWithTail directly) does not merge with Turn 2.
            runtime.emit(.decision(kind: .listenWithTail, text: "好的。", kv: nil, metrics: nil, unitSeq: 13, epoch: 0))
            #expect(store.activeLiveModelEntryID == nil)
            #expect(store.transcript.map(\.kind) == [
                .model(text: "你好，今天想聊点什么呢？", interrupted: false),
                .model(text: "我是面壁智能助手小钢炮，是来陪你聊天的。", interrupted: false),
                .model(text: "好的。", interrupted: false)
            ])
            #expect(store.transcript.map(\.startSeconds) == [19, 39, 44])

            // Persistence round-trip preserves the merged turns verbatim.
            await store.endLiveSession()
            let reloaded = DuplexSessionStore(
                runtime: FakeAssistantRuntime(),
                mediaHost: FakeMediaHost(),
                conversationsDirectory: dir
            )
            #expect(reloaded.transcript.map(\.kind) == [
                .model(text: "你好，今天想聊点什么呢？", interrupted: false),
                .model(text: "我是面壁智能助手小钢炮，是来陪你聊天的。", interrupted: false),
                .model(text: "好的。", interrupted: false)
            ])
        }
    }

    @Test("Interruption marks open or tail-playing live reply interrupted; completed playback stays non-interrupted")
    func testLiveTurnInterruptionAndBackgroundStreamingMerge() async throws {
        try await withTempDirectory("minicpm-live-interrupt") { dir in
            let runtime = FakeAssistantRuntime()
            let media = FakeMediaHost()
            let store = DuplexSessionStore(
                runtime: runtime,
                mediaHost: media,
                platformVerified: runtime.capabilities,
                deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB,
                conversationsDirectory: dir
            )
            try await store.switchModel(to: ModelCatalog.omni5)
            try await store.startLiveSession()

            // 1. Mid-turn interruption marks the open turn interrupted and breaks before the next turn.
            runtime.emit(.decision(kind: .speak, text: "先给你讲", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
            runtime.emit(.decision(kind: .speak, text: "第一步", kv: nil, metrics: nil, unitSeq: 2, epoch: 0))
            try await store.interruptResponse()
            #expect(store.activeLiveModelEntryID == nil)
            #expect(store.transcript.map(\.kind) == [.model(text: "先给你讲第一步", interrupted: true)])

            // 2. Tail-playback interruption after .listenWithTail still marks that reply interrupted while audio is playing.
            let epoch1 = store.currentEpoch
            runtime.emit(.decision(kind: .speak, text: "第二段", kv: nil, metrics: nil, unitSeq: 3, epoch: epoch1))
            runtime.emit(.decision(kind: .listenWithTail, text: "尾音。", kv: nil, metrics: nil, unitSeq: 4, epoch: epoch1))
            runtime.emit(.audioPCM24k(unitSeq: 4, epoch: epoch1, data: Data(count: 96), final: true))
            media.simulatePlayedFramesAdvanced(unitSeq: 4, epoch: epoch1, playedFrames: 24)
            await store.live.playbackAckTask?.value
            try await store.interruptResponse()
            #expect(store.transcript.map(\.kind) == [
                .model(text: "先给你讲第一步", interrupted: true),
                .model(text: "第二段尾音。", interrupted: true)
            ])

            // 3. Completed turn whose audio fully drained is NOT marked interrupted by a later force-listen toggle.
            let epoch2 = store.currentEpoch
            runtime.emit(.decision(kind: .listenWithTail, text: "已听完。", kv: nil, metrics: nil, unitSeq: 5, epoch: epoch2))
            runtime.emit(.audioPCM24k(unitSeq: 5, epoch: epoch2, data: Data(count: 96), final: true))
            media.simulatePlayedFramesAdvanced(unitSeq: 5, epoch: epoch2, playedFrames: 48)
            await store.live.playbackAckTask?.value
            try await store.setForceListen(true)
            try await store.setForceListen(false)
            #expect(store.transcript.last?.kind == .model(text: "已听完。", interrupted: false))

            // 4. Streaming chunks while browsing another conversation still merge in the background live conversation.
            try store.createNewConversation()
            #expect(store.isViewingOtherConversationDuringLive)
            let epoch3 = store.currentEpoch
            runtime.emit(.decision(kind: .speak, text: "后台第一块，", kv: nil, metrics: nil, unitSeq: 6, epoch: epoch3))
            runtime.emit(.decision(kind: .listenWithTail, text: "后台第二块。", kv: nil, metrics: nil, unitSeq: 7, epoch: epoch3))
            #expect(store.transcript.isEmpty)

            try store.returnToLiveConversation()
            #expect(store.transcript.map(\.kind) == [
                .model(text: "先给你讲第一步", interrupted: true),
                .model(text: "第二段尾音。", interrupted: true),
                .model(text: "已听完。", interrupted: false),
                .model(text: "后台第一块，后台第二块。", interrupted: false)
            ])

            await store.endLiveSession()
        }
    }
}
