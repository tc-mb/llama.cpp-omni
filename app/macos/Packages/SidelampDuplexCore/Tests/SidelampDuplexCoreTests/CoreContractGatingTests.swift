import Foundation
import Testing
@testable import SidelampDuplexCore

/// Transport with controllable suspension gates in `partialBytes` and `availableDiskBytes`
/// to deterministically test `ModelDownloadCenter.start` re-entrancy and offline/pause races.
private final class GatedDownloadTransport: ModelDownloadTransport, @unchecked Sendable {
    private let lock = NSLock()
    private var partialContinuation: CheckedContinuation<Int64, Never>?
    private var diskContinuation: CheckedContinuation<Int64?, Never>?
    private(set) var partialCalls = 0
    private(set) var diskCalls = 0
    private(set) var downloadCalls = 0
    var gatePartial = false
    var gateDisk = false

    func partialBytes(for manifest: ModelDownloadManifest) async -> Int64 {
        let shouldGate: Bool = lock.withLock {
            partialCalls += 1
            return gatePartial
        }
        guard shouldGate else { return 0 }
        return await withCheckedContinuation { cont in
            lock.withLock { partialContinuation = cont }
        }
    }

    func availableDiskBytes() async -> Int64? {
        let shouldGate: Bool = lock.withLock {
            diskCalls += 1
            return gateDisk
        }
        guard shouldGate else { return 10_000_000 }
        return await withCheckedContinuation { cont in
            lock.withLock { diskContinuation = cont }
        }
    }

    func releasePartial(_ value: Int64) {
        let cont = lock.withLock { () -> CheckedContinuation<Int64, Never>? in
            let c = partialContinuation
            partialContinuation = nil
            return c
        }
        cont?.resume(returning: value)
    }

    func releaseDisk(_ value: Int64?) {
        let cont = lock.withLock { () -> CheckedContinuation<Int64?, Never>? in
            let c = diskContinuation
            diskContinuation = nil
            return c
        }
        cont?.resume(returning: value)
    }

    func hasDiskWaiter() -> Bool { lock.withLock { diskContinuation != nil } }
    func hasPartialWaiter() -> Bool { lock.withLock { partialContinuation != nil } }

    func download(
        _ manifest: ModelDownloadManifest,
        progress: @escaping @Sendable (Int64) -> Void,
        record: @escaping @Sendable (NetworkTransferRecord) -> Void
    ) async throws {
        lock.withLock { downloadCalls += 1 }
        progress(manifest.totalBytes)
    }

    func verify(_ manifest: ModelDownloadManifest) async throws -> Bool { true }
    func install(_ manifest: ModelDownloadManifest) async throws {}
    func removePartial(_ manifest: ModelDownloadManifest) async {}
}

@MainActor
@Suite("Core Contracts, Policies & Races", .timeLimit(.minutes(1)))
struct CoreContractGatingTests {
    @Test("AssistantRuntime defaults match capability-gated baseline")
    func runtimeDefaultCapabilities() {
        let nonFiveTrack = FakeAssistantRuntime()
        nonFiveTrack.supportsFiveTrack = false
        #expect(nonFiveTrack.usesSeparateSpecialistProcess == false)
        #expect(nonFiveTrack.supportsReminders == false)
        #expect(nonFiveTrack.supportsDocumentAttachments == false)
        #expect(nonFiveTrack.o5LoadingPolicy == .optionalMmap)

        let fiveTrack = FakeAssistantRuntime()
        fiveTrack.supportsFiveTrack = true
        #expect(fiveTrack.supportsReminders == true)
    }

    @Test("RuntimeEvent.contextReset sets needsContextReminder for current epoch and clears on reply/session end")
    func contextResetLifecycle() async throws {
        let runtime = FakeAssistantRuntime()
        runtime.supportsCoResidentSpecialists = true
        runtime.defaultEpoch = 1
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: FakeMediaHost(),
            platformVerified: Set(RuntimeCapability.allCases),
            deviceMemoryBytes: 32 << 30
        )
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        #expect(store.live.needsContextReminder == false)

        // Stale epoch is ignored.
        runtime.onEvent?(.contextReset(epoch: 99))
        #expect(store.live.needsContextReminder == false)

        // Matching active epoch raises needsContextReminder.
        runtime.onEvent?(.contextReset(epoch: 1))
        #expect(store.live.needsContextReminder == true)

        // Next spoken/text decision clears the reminder.
        runtime.onEvent?(.decision(kind: .speak, text: "好的", kv: nil, metrics: nil, unitSeq: 1, epoch: 1))
        #expect(store.live.needsContextReminder == false)

        // Raised again, then cleared on session close.
        runtime.onEvent?(.contextReset(epoch: 1))
        #expect(store.live.needsContextReminder == true)
        runtime.onEvent?(.closed(sessionID: store.live.liveSessionID ?? "", summary: nil, helperFootprintBytes: nil))
        #expect(store.live.needsContextReminder == false)
    }

    @Test("ConversationFlowBuilder emits textBlock for pure-text O5 sessions instead of recording-less call block")
    func pureTextO5FlowBuilder() {
        let sessionID = UUID()
        let noteID = UUID()
        let replyID = UUID()
        let pureTextTimeline: [TimelineEntry] = [
            .liveEntry(.init(id: noteID, elapsedSeconds: 0, kind: .userNote(label: "文字补充", text: "今天天气如何？", hasSnapshot: false), sessionID: sessionID)),
            .liveEntry(.init(id: replyID, elapsedSeconds: 1, kind: .model(text: "晴天。", interrupted: false), sessionID: sessionID, outputMode: .text))
        ]
        let stages = ConversationFlowBuilder.build(from: pureTextTimeline)
        #expect(stages.count == 1)
        guard case .textBlock(let messages) = stages.first else {
            Issue.record("Expected pure-text O5 session to produce .textBlock, got \(stages)")
            return
        }
        #expect(messages.map(\.id) == [noteID, replyID])
        #expect(messages.map(\.role) == [.user, .assistant])
        #expect(messages.map(\.text) == ["今天天气如何？", "晴天。"])

        // Once the same session has voice evidence, it becomes a liveCallBlock.
        let mixedTimeline = pureTextTimeline + [
            .liveEntry(.init(elapsedSeconds: 2, kind: .userSpeech(text: "再说说风速"), sessionID: sessionID))
        ]
        let mixedStages = ConversationFlowBuilder.build(from: mixedTimeline)
        #expect(mixedStages == [.liveCallBlock(sessionID: sessionID, recording: nil)])
    }

    @Test("ModelDownloadFile per-file urls support ModelScope query URLs and manifest fallback")
    func perFileCandidateURLs() {
        let hf = URL(string: "https://huggingface.co/openbmb/model/resolve/main/a.gguf")!
        let ms = URL(string: "https://modelscope.cn/api/v1/models/openbmb/model/repo?Revision=master&FilePath=sub/a.gguf")!
        let explicitFile = ModelDownloadFile(path: "sub/a.gguf", bytes: 100, sha256: "abc", urls: [hf, ms])
        let manifest = ModelDownloadManifest(profileID: "test", files: [explicitFile], sources: [])
        #expect(manifest.hasSources == true)
        #expect(manifest.candidateURLs(for: explicitFile) == [hf, ms])

        let base = URL(string: "https://mirror.example/repo")!
        let joinedFile = ModelDownloadFile(path: "token2wav/encoder.gguf", bytes: 200)
        let baseManifest = ModelDownloadManifest(profileID: "test2", files: [joinedFile], sources: [base])
        #expect(baseManifest.candidateURLs(for: joinedFile) == [URL(string: "https://mirror.example/repo/token2wav/encoder.gguf")!])
    }

    @Test("ModelDownloadCenter.start prevents double-await re-entrancy and blocks offline toggle during disk preflight")
    func downloadStartReentrancyAndOfflineRace() async {
        let manifest = ModelDownloadManifest(
            profileID: "minicpm-v-4.7-1b",
            files: [ModelDownloadFile(path: "model.gguf", bytes: 1_000)],
            sources: [URL(string: "https://mirror.example/v47-1b")!]
        )

        // 1. Re-entrancy: second concurrent start while first is suspended in partialBytes is ignored.
        let transport1 = GatedDownloadTransport()
        transport1.gatePartial = true
        let center1 = ModelDownloadCenter(manifests: [manifest], transport: transport1, networkLog: NetworkActivityLog(), isOffline: { false })
        let t1 = Task { await center1.start(manifest.profileID) }
        #expect(await waitUntil { transport1.hasPartialWaiter() })
        let t2 = Task { await center1.start(manifest.profileID) }
        await t2.value
        #expect(transport1.partialCalls == 1)
        transport1.releasePartial(0)
        await t1.value
        #expect(await waitUntil { center1.status(for: manifest.profileID)?.isActive != true })
        #expect(transport1.downloadCalls == 1)
        #expect(center1.status(for: manifest.profileID) == .finished)

        // 2. Offline race: offline flips true while suspended in availableDiskBytes -> must NOT start download.
        @MainActor final class Flag { var value = false }
        let offline = Flag()
        let transport2 = GatedDownloadTransport()
        transport2.gateDisk = true
        let center2 = ModelDownloadCenter(manifests: [manifest], transport: transport2, networkLog: NetworkActivityLog(), isOffline: { offline.value })
        let t3 = Task { await center2.start(manifest.profileID) }
        #expect(await waitUntil { transport2.hasDiskWaiter() })
        offline.value = true
        center2.pauseAll()
        transport2.releaseDisk(10_000_000)
        await t3.value
        #expect(transport2.downloadCalls == 0)
        #expect(center2.status(for: manifest.profileID) == .failed(.offline, received: 0, total: 1_000))
    }

    @Test("Evicting old resident then failing new model load transitions bundleState to .failed instead of leaving phantom .loaded")
    func evictedOldModelThenFailedLoadRecovery() async throws {
        struct MockLoadError: LocalizedError {
            var errorDescription: String? { "broken gguf" }
        }

        let runtime = FakeAssistantRuntime()
        runtime.supportsCoResidentSpecialists = true
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: FakeMediaHost(),
            platformVerified: Set(RuntimeCapability.allCases),
            deviceMemoryBytes: 32 << 30
        )
        try await store.switchModel(to: ModelCatalog.omni5)
        #expect(store.isModelLoaded)
        #expect(store.residentModelIDs == [ModelCatalog.omni5.id])

        // Case A: Router evicts O5 (emitting residentModelReleased), then fails to load replacement.
        runtime.onSelectModelProfile = { _ in
            runtime.onEvent?(.residentModelReleased(id: ModelCatalog.omni5.id))
            throw MockLoadError()
        }
        await #expect(throws: MockLoadError.self) {
            try await store.switchModel(to: ModelCatalog.text15B)
        }
        #expect(!store.isModelLoaded)
        #expect(store.residentModelIDs.isEmpty)
        if case .failed(let reason) = store.bundleState {
            #expect(reason.contains("broken gguf"))
        } else {
            Issue.record("Expected .failed after eviction + load failure, got \(store.bundleState)")
        }

        // Case B: Reload O5, then fail replacement WITHOUT evicting O5 (even after emitting .bundleLoading).
        runtime.onSelectModelProfile = nil
        try await store.switchModel(to: ModelCatalog.omni5)
        #expect(store.isModelLoaded)
        runtime.onSelectModelProfile = { _ in
            runtime.onEvent?(.bundleLoading(stage: "llm", progress: 0.2))
            throw MockLoadError()
        }
        await #expect(throws: MockLoadError.self) {
            try await store.switchModel(to: ModelCatalog.vision1B)
        }
        #expect(store.isModelLoaded)
        #expect(store.residentModelIDs.contains(ModelCatalog.omni5.id))

        // Case C: Idle .residentModelReleased of sole resident clears bundleState to .unloaded.
        runtime.onEvent?(.residentModelReleased(id: ModelCatalog.omni5.id))
        #expect(store.bundleState == .unloaded)
        #expect(store.residentModelIDs.isEmpty)
    }

    @Test("O5LoadingPolicy resolves slots/mmap consistently and OmniRuntimeTelemetry round-trips new fields")
    func o5LoadingPolicyAndTelemetry() throws {
        let mmapPref = O5LoadOptions(token2WavSteps: 5, useMmap: true)
        let opt = O5LoadingPolicy.optionalMmap.resolve(mmapPref, fiveStepAvailable: true)
        #expect(opt.useMmap == true && opt.expertSlots == 0 && opt.token2WavSteps == 5)
        #expect(O5LoadingPolicy.optionalMmap.allowsMmapToggle == true)
        #expect(O5LoadingPolicy.optionalMmap.restrictionNote == nil)

        let req = O5LoadingPolicy.requiredStreaming(slots: 256).resolve(mmapPref, fiveStepAvailable: false)
        #expect(req.useMmap == false && req.expertSlots == 256 && req.token2WavSteps == 10)
        #expect(O5LoadingPolicy.requiredStreaming(slots: 256).allowsMmapToggle == false)
        #expect(O5LoadingPolicy.requiredStreaming(slots: 256).restrictionNote != nil)

        let std = O5LoadingPolicy.standardWeights.resolve(mmapPref, fiveStepAvailable: true)
        #expect(std.useMmap == false && std.expertSlots == 0 && std.token2WavSteps == 5)
        #expect(O5LoadingPolicy.standardWeights.allowsMmapToggle == false)

        let tenStepOnly = O5LoadOptions(token2WavSteps: 10, useMmap: true)
        let optFiveOnly = O5LoadingPolicy.optionalMmap.resolve(tenStepOnly, fiveStepAvailable: true, tenStepAvailable: false)
        #expect(optFiveOnly.token2WavSteps == 5 && optFiveOnly.useMmap == true && optFiveOnly.expertSlots == 0)
        let reqFiveOnly = O5LoadingPolicy.requiredStreaming(slots: 256).resolve(tenStepOnly, fiveStepAvailable: true, tenStepAvailable: false)
        #expect(reqFiveOnly.token2WavSteps == 5 && reqFiveOnly.useMmap == false && reqFiveOnly.expertSlots == 256)
        let stdFiveOnly = O5LoadingPolicy.standardWeights.resolve(tenStepOnly, fiveStepAvailable: true, tenStepAvailable: false)
        #expect(stdFiveOnly.token2WavSteps == 5 && stdFiveOnly.useMmap == false && stdFiveOnly.expertSlots == 0)
        #expect(tenStepOnly.resolved(fiveStepAvailable: true, tenStepAvailable: false) == O5LoadOptions(token2WavSteps: 5, useMmap: true))
        #expect(tenStepOnly.resolved(fiveStepAvailable: true, tenStepAvailable: false, policy: .requiredStreaming(slots: 256)) == reqFiveOnly)
        #expect(mmapPref.resolved(fiveStepAvailable: false, tenStepAvailable: true) == tenStepOnly)

        let telemetry = OmniRuntimeTelemetry(
            executor: "llama.cpp-omni",
            contextCells: 4096,
            expertSlots: 256,
            visionLoaded: true,
            visionCoremlActive: true,
            visionLoadMode: .eager,
            loadingPolicy: .requiredStreaming(slots: 256),
            activeUseMmap: false
        )
        let encoded = try JSONEncoder().encode(telemetry)
        let decoded = try JSONDecoder().decode(OmniRuntimeTelemetry.self, from: encoded)
        #expect(decoded == telemetry)
        #expect(decoded.visionCoremlActive == true)
    }

    @Test("ResolvedModelFootprint.les does not double-multiply n_layer and integrates with UnifiedMemoryEstimator & Store")
    func resolvedModelFootprintAndCoResidency() {
        let gib = UnifiedMemoryEstimator.bytesPerGiB
        // bytesPerSlot already sums across all MoE layers (e.g. 12 MiB/slot * 256 slots = 3 GiB).
        let les35B = ResolvedModelFootprint.les(
            profileID: ModelCatalog.vision35B.id,
            diskBytes: 18 * gib,
            nonExpertResidentBytes: 4 * gib,
            bytesPerSlot: 12 * 1024 * 1024,
            slotBank: 256,
            decodeWindowBytes: 512 * 1024 * 1024,
            visionTowerBytes: 1 * gib,
            visionLoadMode: .eager,
            computeHeadroomBytes: 512 * 1024 * 1024
        )
        #expect(les35B.slotBankBytes == 3 * gib)
        #expect(les35B.residentWeightBytes == 8 * gib)

        // Static profile for vision35B is 22.6 GiB (too large for 16 GiB), while resolved LES fits 32 GiB cleanly.
        let fit32 = UnifiedMemoryEstimator.assess(
            profile: ModelCatalog.vision35B,
            nCtx: 8192,
            deviceMemoryBytes: 32 * gib,
            footprint: les35B
        )
        #expect(fit32.level == .fits)
        #expect(fit32.breakdown.weightsBytes == 8 * gib)
        #expect(fit32.breakdown.diskSizeBytes == 18 * gib)

        let coRes32 = UnifiedMemoryEstimator.assessCoResidency(
            entries: [
                (ModelCatalog.omni5, 16_384, nil),
                (ModelCatalog.vision1B, 8192, nil)
            ],
            deviceMemoryBytes: 32 * gib
        )
        #expect(coRes32.level == .fits)

        let coRes16 = UnifiedMemoryEstimator.assessCoResidency(
            entries: [
                (ModelCatalog.omni5, 16_384, nil),
                (ModelCatalog.vision35B, 8192, les35B)
            ],
            deviceMemoryBytes: 16 * gib
        )
        #expect(coRes16.level == .modelTooLarge)

        // Explicit-footprint co-residency boundary cases (migrated from BridgeCheck).
        let o5FP = ResolvedModelFootprint(
            profileID: ModelCatalog.omni5.id,
            diskBytes: 19 * gib,
            nonExpertResidentBytes: 6 * gib,
            slotBankBytes: 384 * 1024 * 1024,
            decodeWindowBytes: 3 * gib,
            visionTowerBytes: 1 * gib,
            visionLoadMode: .eager,
            computeHeadroomBytes: 1 * gib
        )
        let ocrFP = ResolvedModelFootprint(
            profileID: ModelCatalog.ocr10.id,
            diskBytes: 2 * gib,
            nonExpertResidentBytes: 800 * 1024 * 1024,
            visionTowerBytes: 900 * 1024 * 1024,
            visionLoadMode: .eager,
            computeHeadroomBytes: 512 * 1024 * 1024
        )
        let v35FP = ResolvedModelFootprint(
            profileID: ModelCatalog.vision35B.id,
            diskBytes: 16 * gib,
            nonExpertResidentBytes: 2 * gib,
            slotBankBytes: 350 * 1024 * 1024,
            decodeWindowBytes: 10 * gib,
            visionTowerBytes: 1 * gib,
            visionLoadMode: .eager,
            computeHeadroomBytes: 1 * gib
        )
        let fit32OCR = UnifiedMemoryEstimator.assessCoResidency(
            entries: [(ModelCatalog.omni5, 4096, o5FP), (ModelCatalog.ocr10, 4096, ocrFP)],
            deviceMemoryBytes: 32 * gib
        )
        #expect(fit32OCR.level != .modelTooLarge)

        let fit16OCR = UnifiedMemoryEstimator.assessCoResidency(
            entries: [(ModelCatalog.omni5, 4096, o5FP), (ModelCatalog.ocr10, 4096, ocrFP)],
            deviceMemoryBytes: 16 * gib
        )
        #expect(fit16OCR.level == .modelTooLarge)

        let fit32V35 = UnifiedMemoryEstimator.assessCoResidency(
            entries: [(ModelCatalog.omni5, 4096, o5FP), (ModelCatalog.vision35B, 4096, v35FP)],
            deviceMemoryBytes: 32 * gib
        )
        #expect(fit32V35.level == .modelTooLarge)
    }

    @Test("RuntimeCopy and ModelProfile gate reminder and PDF copy cleanly")
    func reminderAndDocumentCopyGating() {
        #expect(RuntimeCopy.presenceModeSubtitle(.standby, supportsReminders: true).contains("提醒"))
        #expect(!RuntimeCopy.presenceModeSubtitle(.standby, supportsReminders: false).contains("提醒"))
        #expect(!RuntimeCopy.presenceModeSubtitle(.continuousAmbient, supportsReminders: false).contains("提醒"))
        #expect(!RuntimeCopy.stepDownMessage(.onBattery(percent: 45), supportsReminders: false).contains("提醒"))
        #expect(!RuntimeCopy.stepDownMessage(.audioContention(source: "Zoom"), supportsReminders: false).contains("提醒"))

        #expect(ModelCatalog.ocr10.summary(supportsDocumentAttachments: true).contains("PDF"))
        #expect(!ModelCatalog.ocr10.summary(supportsDocumentAttachments: false).contains("PDF"))
        #expect(!ModelFamily.ocrDocs.roleTitle(supportsDocumentAttachments: false).contains("文档"))
        #expect(!ModelFamily.textCode.roleTitle(supportsDocumentAttachments: false).contains("文档"))
    }
}

@MainActor
@Suite("AppLinks Configuration", .serialized)
struct AppLinksConfigurationTests {
    @Test("AppLinks.configure switches cleanly between placeholder, open-source repo, and hidden modes")
    func appLinksConfiguration() {
        defer { AppLinks.resetToDefaults() }
        AppLinks.resetToDefaults()
        #expect(AppLinks.isPlaceholder == true)
        #expect(AppLinks.privacyURL.host == "example.com")

        let repo = URL(string: "https://github.com/tc-mb/llama.cpp-omni")!
        let issues = URL(string: "https://github.com/tc-mb/llama.cpp-omni/issues")!
        let license = URL(string: "https://github.com/tc-mb/llama.cpp-omni/blob/main/LICENSE")!
        AppLinks.configure(.openSourceRepository(home: repo, issues: issues, license: license))
        #expect(AppLinks.isPlaceholder == false)
        #expect(AppLinks.homeURL == repo)
        #expect(AppLinks.issuesURL == issues)
        #expect(AppLinks.licenseURL == license)
        #expect(AppLinks.configuredPrivacyURL == nil)

        AppLinks.configure(.hidden)
        #expect(AppLinks.isPlaceholder == false)
        #expect(AppLinks.homeURL == nil && AppLinks.configuredPrivacyURL == nil && AppLinks.configuredTermsURL == nil)
    }
}
