import Foundation
import SidelampDuplexCore
import SidelampMacMedia

public struct OmniModelDirectoryValidation: Sendable, Equatable {
    public let modelFilename: String
    public let hasVisionWeights: Bool
}

/// I6: a process crash can bypass all Swift cleanup. Never store a model path or conversation here.
struct O5LoadMarker {
    let url: URL
    private var native: NativeLoadMarker { NativeLoadMarker(url: url, tag: ModelCatalog.omni5.id) }

    func begin() throws { try native.begin() }
    func consume() -> Bool { native.consume() }
}

@MainActor
final class OmniDuplexAdapter: AssistantRuntime {
    nonisolated enum AdapterError: LocalizedError {
        case missingReferenceAudio, busy, invalidModelDirectory(String), initialization(String)
        case invalidInput(String), computation, unsupported, staleEpoch

        var errorDescription: String? {
            switch self {
            case .missingReferenceAudio: AppLS("应用缺少默认参考音色文件，请重新安装完整应用。")
            case .busy: AppLS("模型正在载入或释放，请稍后重试。")
            case .invalidModelDirectory(let reason): AppLS("无法导入模型目录：\(reason)")
            case .initialization(let reason): AppLS("MiniCPM-Omni-5 载入失败：\(reason)")
            case .invalidInput(let reason): reason
            case .computation: AppLS("本机推理中断，请重新载入模型。")
            case .unsupported: StoreActionRejection.capabilityUnavailable(.duplexTextInject).errorDescription
            case .staleEpoch: StoreActionRejection.invalidState.errorDescription
            }
        }
    }

    static let callCapabilities: Set<RuntimeCapability> = [
        .localDirectoryImport, .liveVoice, .duplexTextInject, .visionStillFrame, .screenSharing, .autoBargeIn
    ]

    static var loadMarker: O5LoadMarker {
        .init(url: MacDesktopActions.appSupportDirectory().appendingPathComponent("o5-loading"))
    }

    static func isOmniFilename(_ name: String) -> Bool {
        OmniLiveEngine.isOmniMainFilename(name)
    }

    static func validateImport(_ url: URL) throws -> (directory: URL, model: OmniModelDirectoryValidation) {
        guard url.isFileURL else { throw AdapterError.invalidModelDirectory(AppLS("请选择本机模型。")) }
        let isFile = try url.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true
        let directory = (isFile ? url.deletingLastPathComponent() : url).standardizedFileURL
        if !isFile, try !FileManager.default.contentsOfDirectory(atPath: directory.path).contains(where: isOmniFilename),
           let child = firstOmniChildDirectoryName(in: directory) {
            throw AdapterError.invalidModelDirectory(
                AppLS("所选目录是模型总目录，请进入具体的模型文件夹（例如 \(child)）后再导入。")
            )
        }
        let model = try validateOmniDirectory(directory)
        guard !isFile || model.modelFilename == url.lastPathComponent else {
            throw AdapterError.invalidModelDirectory(AppLS("请选择匹配的主模型文件。"))
        }
        return (directory, model)
    }

    private static func firstOmniChildDirectoryName(in directory: URL) -> String? {
        let manager = FileManager.default
        guard let children = try? manager.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: .skipsHiddenFiles
        ) else { return nil }
        for child in children.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            guard (try? child.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
                  let names = try? manager.contentsOfDirectory(atPath: child.path),
                  names.contains(where: OmniLiveEngine.isO5MainFilename) else {
                continue
            }
            return child.lastPathComponent
        }
        return nil
    }

    public static func validateOmniDirectory(_ url: URL) throws -> OmniModelDirectoryValidation {
        do {
            let assets = try OmniLiveEngine.discoverAssets(in: url)
            return OmniModelDirectoryValidation(
                modelFilename: assets.mainFilename,
                hasVisionWeights: assets.hasVisionWeights
            )
        } catch OmniLiveEngine.EngineError.initialization(let reason) {
            throw AdapterError.invalidModelDirectory(reason)
        } catch {
            throw AdapterError.invalidModelDirectory(error.localizedDescription)
        }
    }

    /// Inspects an imported O5 directory to report its `O5LoadingPolicy` and `ResolvedModelFootprint`
    /// even before weights are loaded into memory.
    static func inspectDirectory(_ url: URL, options: O5LoadOptions = .init(), enableVision: Bool = true) -> (policy: O5LoadingPolicy, footprint: ResolvedModelFootprint)? {
        guard let assets = try? OmniLiveEngine.discoverAssets(in: url) else { return nil }
        let (policy, metadata) = OmniLiveEngine.resolveLoadingPolicy(for: assets.mainURL)
        let availability = OmniLiveEngine.token2WavAvailability(in: assets.directoryURL)
        let resolved = policy.resolve(
            options,
            fiveStepAvailable: availability.fiveStep,
            tenStepAvailable: availability.tenStep
        )
        let visionOn = enableVision && assets.hasVisionWeights
        let (footprint, _, _, _) = OmniLiveEngine.resolveFootprint(
            assets: assets,
            metadata: metadata,
            resolvedConfig: resolved,
            enableVision: visionOn
        )
        return (policy, footprint)
    }

    let runtimeProvenance: RuntimeProvenance = .native
    let pairsStillWithAudio = true
    let supportsTextOutput = true
    let usesSeparateSpecialistProcess = false
    let supportsReminders = false
    let supportsDocumentAttachments = false
    var onEvent: (@MainActor (RuntimeEvent) -> Void)?
    var onSystemPressureChanged: (@MainActor (PressureLevel) -> Void)?

    var capabilities: Set<RuntimeCapability> {
        resident?.enableVision == false ? Self.callCapabilities.subtracting([.visionStillFrame, .screenSharing]) : Self.callCapabilities
    }

    private(set) var o5LoadingPolicy: O5LoadingPolicy = .requiredStreaming(slots: 256)
    private(set) var resolvedConfig: O5ResolvedLoadConfig?
    private(set) var resolvedFootprint: ResolvedModelFootprint?
    private(set) var lastTelemetry: OmniRuntimeTelemetry?

    var loadedRequest: BundleLoadRequest? { resident }
    var isSessionActiveOrPaused: Bool { sessionID != nil }
    var loadOptionsProvider: (() -> O5LoadOptions)?

    private struct SessionSummaryAccumulator {
        var unitWallMs: [Double] = []
        var rtfSamples: [Double] = []
        var firstAudioMs: Double?
        var kvPeakUsed: Int = 0
        var totalUnits: UInt64 = 0
        var speakUnits: UInt64 = 0
        var listenUnits: UInt64 = 0
        var listenWithTailUnits: UInt64 = 0
        var slowUnitsOver1s: UInt64 = 0
        var fastRestores: UInt64 = 0
        var fullRebuilds: UInt64 = 0

        mutating func record(decision: DecisionOutcome, metrics: LiveUnitMetrics, kv: LiveKvTelemetry?, hasAudio: Bool) {
            totalUnits += 1
            switch decision {
            case .listen: listenUnits += 1
            case .speak: speakUnits += 1
            case .listenWithTail: listenWithTailUnits += 1
            }
            if let wall = metrics.msUnitWall {
                unitWallMs.append(wall)
                if wall > 1000.0 { slowUnitsOver1s += 1 }
                if hasAudio && firstAudioMs == nil { firstAudioMs = wall }
            }
            if let rtf = metrics.rtf { rtfSamples.append(rtf) }
            if let used = kv?.used { kvPeakUsed = max(kvPeakUsed, used) }
        }

        func build() -> LiveSessionSummary {
            func percentile(_ values: [Double], _ p: Double) -> Double? {
                guard !values.isEmpty else { return nil }
                let sorted = values.sorted()
                let idx = min(sorted.count - 1, max(0, Int(Double(sorted.count - 1) * p)))
                return sorted[idx]
            }
            return LiveSessionSummary(
                firstAudioMs: firstAudioMs,
                decisionP50Ms: percentile(unitWallMs, 0.50),
                decisionP95Ms: percentile(unitWallMs, 0.95),
                kvPeakUsed: kvPeakUsed > 0 ? kvPeakUsed : nil,
                totalUnits: totalUnits,
                speakUnits: speakUnits,
                listenUnits: listenUnits,
                listenWithTailUnits: listenWithTailUnits,
                unitTotalP50Ms: percentile(unitWallMs, 0.50),
                unitTotalP95Ms: percentile(unitWallMs, 0.95),
                slowUnitsOver1s: slowUnitsOver1s,
                medianRTF: percentile(rtfSamples, 0.50),
                fastRestores: fastRestores,
                fullRebuilds: fullRebuilds
            )
        }
    }

    private let engine: OmniLiveEngine
    private let marker: O5LoadMarker
    private var resident: BundleLoadRequest?
    private var changingModel = false
    private var reference: URL?
    private var sessionID: String?
    private var epoch: UInt64 = 0
    private var nextSeq: UInt64 = 1
    private var paused = false
    private var processing = false
    private var listenScale: Float = 1
    private var speaking = false
    private var unconfirmedText: UInt64?
    private var unplayed: (seq: UInt64, frames: UInt64)?
    private var needsBegin = false
    private var sessionPrompt = ""
    private var summaryAcc = SessionSummaryAccumulator()

    init(
        marker: O5LoadMarker = OmniDuplexAdapter.loadMarker,
        coordinator: NativeEngineCoordinator = .shared
    ) {
        self.marker = marker
        self.engine = OmniLiveEngine(coordinator: coordinator)
    }

    #if DEBUG || SIDELAMP_BRIDGE_CHECK
    func injectNextUnitPostEnqueueFailureOnce() async {
        await engine.injectNextUnitPostEnqueueFailureOnce()
    }

    func setLoadedRequestForTesting(_ request: BundleLoadRequest?) {
        resident = request
    }
    #endif

    /// Compares a proposed load request against the currently loaded O5 engine using the resolved
    /// `O5ResolvedLoadConfig` (so router reuse, memory estimator, and Developer Settings agree).
    func matchesLoadedConfiguration(_ proposed: BundleLoadRequest) -> Bool {
        guard let resident, let loadedResolved = resolvedConfig else { return false }
        guard proposed.directoryURL.standardizedFileURL == resident.directoryURL.standardizedFileURL,
              proposed.modelFilename == resident.modelFilename,
              proposed.enableVision == resident.enableVision,
              proposed.params.nCtx == resident.params.nCtx else { return false }
        let options = loadOptionsProvider?() ?? proposed.o5Options
        let availability = OmniLiveEngine.token2WavAvailability(in: proposed.directoryURL)
        let candidateResolved = o5LoadingPolicy.resolve(
            options,
            fiveStepAvailable: availability.fiveStep,
            tenStepAvailable: availability.tenStep
        )
        return candidateResolved == loadedResolved
    }

    func loadBundle(_ proposed: BundleLoadRequest) async throws {
        var request = proposed
        if let loadOptionsProvider { request.o5Options = loadOptionsProvider() }
        var transferred = false
        defer { if !transferred { request.directoryURL.stopAccessingSecurityScopedResource() } }
        guard !changingModel, sessionID == nil else { throw AdapterError.busy }
        changingModel = true
        defer { changingModel = false }

        if !matchesLoadedConfiguration(request) {
            if resident != nil {
                await releaseModel()
                onEvent?(.residentModelReleased(id: ModelCatalog.omni5.id))
            }
            let validated = try Self.validateOmniDirectory(request.directoryURL)
            guard validated.modelFilename == request.modelFilename else {
                throw AdapterError.invalidModelDirectory(AppLS("主模型名称与请求不一致，请重新选择目录。"))
            }
            guard !request.enableVision || validated.hasVisionWeights else {
                throw AdapterError.invalidModelDirectory(AppLS("此模型目录缺少视觉组件。"))
            }
            guard let voice = Bundle.main.url(forResource: "default_ref_audio", withExtension: "wav") else {
                throw AdapterError.missingReferenceAudio
            }
            try marker.begin()
            defer { _ = marker.consume() }
            onEvent?(.bundleLoading(stage: "loading", progress: nil))
            let outcome: OmniLiveEngine.LoadOutcome
            do {
                outcome = try await engine.load(request)
            } catch OmniLiveEngine.EngineError.initialization(let reason) {
                throw AdapterError.initialization(reason)
            } catch {
                throw AdapterError.initialization(error.localizedDescription)
            }
            reference = voice
            resident = request
            o5LoadingPolicy = outcome.policy
            resolvedConfig = outcome.resolvedConfig
            resolvedFootprint = outcome.footprint
            lastTelemetry = outcome.telemetry
            transferred = true
            onEvent?(.omniRuntimeUpdated(outcome.telemetry))
        }
        onEvent?(.bundleReady(modelName: request.modelFilename, helperFootprintBytes: nil))
        publishVisionState()
    }

    private func publishVisionState() {
        let loaded = resident?.enableVision == true
        onEvent?(.visionState(.init(visionLoaded: loaded, effectiveTier: loaded ? .full : .audioOnly,
                                    effectiveStride: 1), footprintBytes: nil))
    }

    private func releaseModel() async {
        let directory = resident?.directoryURL
        resident = nil
        reference = nil
        resolvedConfig = nil
        resolvedFootprint = nil
        lastTelemetry = nil
        await engine.close()
        directory?.stopAccessingSecurityScopedResource()
    }

    func unloadBundle() async throws {
        guard !changingModel, sessionID == nil else { throw AdapterError.busy }
        changingModel = true
        defer { changingModel = false }
        await releaseModel()
        onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
    }

    func startLiveSession(_ request: SessionStartRequest) async throws {
        guard !changingModel, let reference, sessionID == nil else { throw AdapterError.busy }
        sessionPrompt = request.systemPrompt
        listenScale = Float(request.params.listenProbScale)

        // Commit `sessionID` ONLY after `omni_ios_begin_live` succeeds.
        // State 1 (`-2`): lossless rejection — keep weights intact and do not fault.
        let initialKV: LiveKvTelemetry?
        do {
            initialKV = try await engine.begin(reference: reference, prompt: sessionPrompt)
        } catch OmniLiveEngine.EngineError.invalidInput(let reason) {
            sessionPrompt = ""
            throw AdapterError.invalidInput(reason)
        } catch {
            sessionPrompt = ""
            await fault(error)
            throw AdapterError.computation
        }

        sessionID = request.sessionID
        advanceEpoch()
        nextSeq = 1 // Unit numbers remain monotonic through pauses and cuts within this call.
        paused = false
        needsBegin = false
        summaryAcc = SessionSummaryAccumulator()
        if let used = initialKV?.used { summaryAcc.kvPeakUsed = used }

        onEvent?(.sessionReady(sessionID: request.sessionID, kv: initialKV, helperFootprintBytes: nil, epoch: epoch))
        publishVisionState()
        offerInput()
    }

    private func beginForRebuild(_ reference: URL) async throws -> LiveKvTelemetry? {
        do {
            let kv = try await engine.begin(reference: reference, prompt: sessionPrompt)
            needsBegin = false
            return kv
        } catch {
            await fault(error)
            throw AdapterError.computation
        }
    }

    private func advanceEpoch() {
        epoch += 1
        speaking = false
        unconfirmedText = nil
        unplayed = nil
    }

    private func offerInput() {
        onEvent?(.inputCredit(nextUnitSeq: nextSeq, prefetch: false, epoch: epoch))
    }

    func pushAudioUnit(_ pcm: Data, imageJPEG: Data?, forceListen: Bool) async throws {
        try await pushAudioUnit(pcm, imageJPEG: imageJPEG, forceListen: forceListen, options: .init())
    }

    func pushAudioUnit(_ pcm: Data, imageJPEG: Data?, forceListen: Bool, options: LiveUnitOptions) async throws {
        try await pushMediaUnit(pcm16k: pcm, imageJPEG: imageJPEG, maxSliceNums: 1, userText: nil,
                                forceListen: forceListen, options: options)
    }

    func pushMediaUnit(pcm16k: Data?, imageJPEG: Data?, maxSliceNums: Int, userText: String?, forceListen: Bool) async throws {
        try await pushMediaUnit(pcm16k: pcm16k, imageJPEG: imageJPEG, maxSliceNums: maxSliceNums, userText: userText,
                                forceListen: forceListen, options: .init(skipStartupForceListen: pcm16k == nil))
    }

    func pushMediaUnit(pcm16k: Data?, imageJPEG: Data?, maxSliceNums: Int, userText: String?,
                       forceListen: Bool, options: LiveUnitOptions) async throws {
        guard sessionID != nil, !paused, !processing, !needsBegin,
              options.expectedEpoch == 0 || options.expectedEpoch == epoch else { throw AdapterError.staleEpoch }
        guard maxSliceNums == 1, imageJPEG == nil || resident?.enableVision == true else { throw AdapterError.unsupported }
        if let userText {
            guard !userText.isEmpty, !userText.utf8.contains(0) else { throw StoreActionRejection.invalidState }
            guard userText.utf8.count <= LiveInputEvent.maxUserTextUTF8Bytes else {
                throw StoreActionRejection.textTooLong(maxBytes: LiveInputEvent.maxUserTextUTF8Bytes)
            }
        }
        // A typed message occupies one duplex unit, without starting the capture device.
        let pcm = pcm16k ?? Data(count: 32_000)
        processing = true
        defer { processing = false }
        let (seq, submittedEpoch) = (nextSeq, epoch)
        let unit: OmniLiveEngine.Unit
        do {
            unit = try await engine.process(
                pcm,
                image: imageJPEG,
                userText: userText,
                textOnly: options.outputMode == .text,
                seq: seq,
                listenScale: listenScale,
                listenOnly: forceListen || options.suppressSpeech,
                skipStartup: options.skipStartupForceListen,
                previousUnplayed: unplayed != nil || unconfirmedText != nil
            )
        } catch OmniLiveEngine.EngineError.invalidInput(let reason) {
            // State 1 (`-2`): pre-enqueue lossless rejection; keep weights and live session intact.
            throw AdapterError.invalidInput(reason)
        } catch OmniLiveEngine.EngineError.postEnqueueFailure {
            // State 2: post-enqueue failure with reusable weights -> end, begin_live, increment epoch, contextReset.
            guard submittedEpoch == epoch, let reference else { throw AdapterError.computation }
            await engine.end()
            advanceEpoch()
            needsBegin = true
            let rebuiltKV = try await beginForRebuild(reference)
            summaryAcc.fullRebuilds += 1
            onEvent?(.interrupted(newEpoch: epoch))
            onEvent?(.contextReset(epoch: epoch))
            if let telemetry = lastTelemetry {
                onEvent?(.omniRuntimeUpdated(telemetry, kv: rebuiltKV))
            }
            offerInput()
            throw AdapterError.computation
        } catch {
            // State 3: unrecoverable backend/worker failure.
            if submittedEpoch == epoch { await fault(error) }
            throw AdapterError.computation
        }

        guard epoch == submittedEpoch else { return }
        nextSeq += 1
        if unit.decision == .speak { speaking = true }
        if unit.final {
            speaking = false
            if options.outputMode == .text { unconfirmedText = seq }
        }
        summaryAcc.record(decision: unit.decision, metrics: unit.metrics, kv: unit.kv, hasAudio: !unit.audio.isEmpty)
        onEvent?(.decision(kind: unit.decision, text: unit.text, kv: unit.kv, metrics: unit.metrics, unitSeq: seq, epoch: epoch,
                           outputMode: options.outputMode))
        onEvent?(.unitMetrics(unit.metrics, helperFootprintBytes: nil, unitSeq: seq, epoch: epoch))
        if !unit.audio.isEmpty {
            unplayed = (seq, UInt64(unit.audio.count / 2))
            onEvent?(.audioPCM24k(unitSeq: seq, epoch: epoch, data: unit.audio, final: unit.final))
        }
        offerInput()
    }

    // A final arriving during an interrupt can be rejected by the Store. Only an
    // accepted text boundary (or a render report for audio) retires a reply.
    func ackText(unitSeq: UInt64, epoch: UInt64) async throws {
        if self.epoch == epoch, unconfirmedText == unitSeq { unconfirmedText = nil }
        onEvent?(.textAcked(unitSeq: unitSeq, epoch: epoch))
    }

    func ackPlayback(unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64) async throws {
        if self.epoch == epoch, let last = unplayed, last.seq == unitSeq, playedFrames == last.frames {
            unplayed = nil
        }
        onEvent?(.playbackAcked(unitSeq: unitSeq, epoch: epoch, playedFrames: playedFrames))
    }

    // The store drains input and playback reports first. Drop the entire unfinished
    // answer, not an estimated text prefix. Rebuild only when no safe boundary remains.
    private func cutPendingReply() async -> LiveKvTelemetry? {
        let pending = processing || speaking || unplayed != nil || unconfirmedText != nil
        advanceEpoch()
        if pending {
            let cut = await engine.cutReply()
            if cut.ok {
                summaryAcc.fastRestores += 1
                return cut.kv
            }
            await engine.end()
            needsBegin = true
            return nil
        }
        return await engine.kvStats()
    }

    func interrupt() async throws {
        guard sessionID != nil, !paused, let reference else { throw AdapterError.staleEpoch }
        _ = await cutPendingReply()
        let reset = needsBegin
        var rebuiltKV: LiveKvTelemetry?
        if reset {
            rebuiltKV = try await beginForRebuild(reference)
            summaryAcc.fullRebuilds += 1
        }
        onEvent?(.interrupted(newEpoch: epoch))
        if reset {
            onEvent?(.contextReset(epoch: epoch))
            if let telemetry = lastTelemetry {
                onEvent?(.omniRuntimeUpdated(telemetry, kv: rebuiltKV))
            }
        }
        offerInput()
    }

    func suspend() async throws {
        guard sessionID != nil, !paused else { throw AdapterError.staleEpoch }
        paused = true
        let kv = await cutPendingReply()
        onEvent?(.suspended(kv: kv, epoch: epoch))
    }

    func resume() async throws {
        guard sessionID != nil, paused, let reference else { throw AdapterError.staleEpoch }
        let reset = needsBegin
        let kv: LiveKvTelemetry?
        if reset {
            kv = try await beginForRebuild(reference)
            summaryAcc.fullRebuilds += 1
        } else {
            kv = await engine.kvStats()
        }
        paused = false
        onEvent?(.resumed(kv: kv, helperFootprintBytes: nil, epoch: epoch))
        if reset { onEvent?(.contextReset(epoch: epoch)) }
        offerInput()
    }

    func finish() async throws {
        guard let id = sessionID else { return }
        advanceEpoch()
        await engine.end()
        let summary = summaryAcc.build()
        sessionID = nil
        sessionPrompt = ""
        paused = false
        needsBegin = false
        onEvent?(.closed(sessionID: id, summary: summary, helperFootprintBytes: nil))
    }

    func abortAndTerminate() async {
        advanceEpoch()
        sessionID = nil
        sessionPrompt = ""
        paused = false
        needsBegin = false
        await releaseModel()
    }

    private func fault(_ error: Error) async {
        await abortAndTerminate()
        onEvent?(.faulted(quarantined: false, reason: error.localizedDescription))
    }

    func setForceListen(_ enabled: Bool) async throws {
        // The store owns the switch and carries it on each submitted unit.
        if enabled { try await interrupt() }
    }

    func updateLiveParams(listenProbScale: Double) async throws {
        listenScale = Float(listenProbScale)
    }

    func setPressure(_ level: PressureLevel) async throws {
        onSystemPressureChanged?(level)
    }
}
