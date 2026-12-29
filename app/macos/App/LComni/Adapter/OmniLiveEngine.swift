import Foundation
import LComniDuplexCore
import LComniMacMedia
import llama

nonisolated struct O5Token2WavAvailability: Sendable, Equatable {
    let fiveStep: Bool
    let tenStep: Bool
    let directPromptCacheSteps: Int?
}

/// Discovered asset paths inside an imported MiniCPM-o-5_5 model directory (no hardcoded single filename).
nonisolated struct O5BundleAssets: Sendable, Equatable {
    let directoryURL: URL
    let mainURL: URL
    let audioURL: URL
    let ttsURL: URL
    let projectorURL: URL
    let visionURL: URL?
    let token2WavDirectoryURL: URL

    var mainFilename: String { mainURL.lastPathComponent }
    var hasVisionWeights: Bool { visionURL != nil }
}

/// Only this actor touches the O5 C handle (`omni_ios_session`).
/// Coordinates process-wide invariants with `NativeEngineCoordinator.shared`.
actor OmniLiveEngine {
    nonisolated enum EngineError: Error, Sendable {
        case initialization(String)
        case invalidInput(String)
        case postEnqueueFailure(Int32)
        case fatal(String)
    }

    nonisolated struct LoadOutcome: Sendable, Equatable {
        let telemetry: OmniRuntimeTelemetry
        let resolvedConfig: O5ResolvedLoadConfig
        let policy: O5LoadingPolicy
        let footprint: ResolvedModelFootprint
        let actualContextLength: Int
    }

    nonisolated struct Unit: Sendable {
        let decision: DecisionOutcome
        let text: String
        let audio: Data
        let final: Bool
        let kv: LiveKvTelemetry?
        let metrics: LiveUnitMetrics
    }

    private let queue = DispatchSerialQueue(label: "LComni.llama.cpp-omni", qos: .userInitiated)
    nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

    private let coordinator: NativeEngineCoordinator
    private let sessionOwnerID = UUID()
    private var handle: OpaquePointer?
    private var activeContextLength: Int = ModelCatalog.omni5.contextLengthMax

    #if DEBUG || LCOMNI_BRIDGE_CHECK
    private var injectedPostEnqueueFailureCount = 0

    func injectNextUnitPostEnqueueFailureOnce() {
        injectedPostEnqueueFailureCount += 1
    }
    #endif

    init(coordinator: NativeEngineCoordinator = .shared) {
        self.coordinator = coordinator
    }

    isolated deinit {
        closeLocked()
    }

    // MARK: - Asset Discovery, Policy, and Footprint Resolution

    nonisolated static func isOmniMainFilename(_ name: String) -> Bool {
        let lower = name.lowercased()
        return lower.hasPrefix("minicpm-o-") && lower.hasSuffix(".gguf")
    }

    nonisolated static func isO5MainFilename(_ name: String) -> Bool {
        let lower = name.lowercased()
        return lower.hasPrefix("minicpm-o-5-") && lower.hasSuffix(".gguf")
    }

    nonisolated static func discoverAssets(in directory: URL) throws -> O5BundleAssets {
        let fm = FileManager.default
        let dir = directory.standardizedFileURL
        guard dir.isFileURL, let rootEntries = try? fm.contentsOfDirectory(atPath: dir.path) else {
            throw EngineError.initialization("请选择可读取的模型文件夹。")
        }

        func isReadableRegularFile(_ url: URL) -> Bool {
            let resolved = url.resolvingSymlinksInPath()
            guard let values = try? resolved.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]) else { return false }
            return values.isRegularFile == true && (values.fileSize ?? 0) > 0 && fm.isReadableFile(atPath: resolved.path)
        }

        func ggufFiles(in subdir: String) -> [URL] {
            let subURL = dir.appendingPathComponent(subdir, isDirectory: true)
            guard let names = try? fm.contentsOfDirectory(atPath: subURL.path) else { return [] }
            return names
                .filter { $0.lowercased().hasSuffix(".gguf") }
                .sorted()
                .map { subURL.appendingPathComponent($0) }
                .filter(isReadableRegularFile)
        }

        let omniMains = rootEntries.filter(isOmniMainFilename).sorted()
        guard omniMains.count == 1, let mainName = omniMains.first, isO5MainFilename(mainName) else {
            throw EngineError.initialization("请选用仅含一份 MiniCPM-o-5_5 主模型的目录，不支持 MiniCPM-o 4.5。")
        }
        let mainURL = dir.appendingPathComponent(mainName)
        guard isReadableRegularFile(mainURL) else {
            throw EngineError.initialization("缺少或无法读取主模型：\(mainName)。")
        }

        let audioCandidates = ggufFiles(in: "audio")
        guard let audioURL = audioCandidates.first(where: { $0.lastPathComponent.lowercased().contains("audio") }) ?? audioCandidates.first else {
            throw EngineError.initialization("缺少或无法读取组件：audio/*.gguf。")
        }

        let ttsCandidates = ggufFiles(in: "tts")
        guard let ttsURL = ttsCandidates.first(where: { !$0.lastPathComponent.lowercased().contains("projector") }) else {
            throw EngineError.initialization("缺少或无法读取组件：tts/MiniCPM-o-5-tts-*.gguf。")
        }
        guard let projectorURL = ttsCandidates.first(where: { $0.lastPathComponent.lowercased().contains("projector") }) else {
            throw EngineError.initialization("缺少或无法读取组件：tts/MiniCPM-o-5-projector-*.gguf。")
        }

        guard let token2WavDir = Token2WavCacheStager.resolveToken2WavDirectory(in: dir) else {
            throw EngineError.initialization("缺少或无法读取组件：token2wav/ 或 token2wav-gguf/。")
        }
        let t2wDirName = token2WavDir.lastPathComponent
        if let missing = Token2WavCacheStager.requiredCompanionFiles.first(where: { !isReadableRegularFile(token2WavDir.appendingPathComponent($0)) }) {
            throw EngineError.initialization("缺少或无法读取组件：\(t2wDirName)/\(missing)。")
        }
        let availability = token2WavAvailability(in: dir)
        if !availability.fiveStep && !availability.tenStep {
            if let steps = availability.directPromptCacheSteps {
                throw EngineError.initialization("不支持的 Token2Wav 缓存步数（\(t2wDirName)/prompt_cache.gguf 为 \(steps)-step，仅支持 5-step 或 10-step）。")
            }
            throw EngineError.initialization("缺少或无法读取组件：\(t2wDirName)/prompt_cache.gguf。")
        }

        let visionCandidates = ggufFiles(in: "vision")
        let visionURL = visionCandidates.first(where: { $0.lastPathComponent.lowercased().contains("vision") }) ?? visionCandidates.first

        return O5BundleAssets(
            directoryURL: dir,
            mainURL: mainURL,
            audioURL: audioURL,
            ttsURL: ttsURL,
            projectorURL: projectorURL,
            visionURL: visionURL,
            token2WavDirectoryURL: token2WavDir
        )
    }

    nonisolated static func token2WavAvailability(in directory: URL) -> O5Token2WavAvailability {
        let fm = FileManager.default
        guard let token2WavDir = Token2WavCacheStager.resolveToken2WavDirectory(in: directory, fileManager: fm) else {
            return O5Token2WavAvailability(fiveStep: false, tenStep: false, directPromptCacheSteps: nil)
        }
        let promptCacheURL = token2WavDir.appendingPathComponent(Token2WavCacheStager.activeCacheFilename)
        let resolvedPromptCache = promptCacheURL.resolvingSymlinksInPath()
        let promptCacheValues = try? resolvedPromptCache.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        let hasPromptCache = promptCacheValues?.isRegularFile == true
            && (promptCacheValues?.fileSize ?? 0) > 0
            && fm.isReadableFile(atPath: resolvedPromptCache.path)
        guard hasPromptCache else {
            return O5Token2WavAvailability(
                fiveStep: Token2WavCacheStager.isAvailable(in: directory, fileManager: fm),
                tenStep: false,
                directPromptCacheSteps: nil
            )
        }
        let directSteps = GGUFModelInspector.token2WavPromptCacheSteps(at: resolvedPromptCache)
        if directSteps == 5 {
            return O5Token2WavAvailability(fiveStep: true, tenStep: false, directPromptCacheSteps: 5)
        }
        if directSteps == 10 || directSteps == nil {
            return O5Token2WavAvailability(
                fiveStep: Token2WavCacheStager.isAvailable(in: directory, fileManager: fm),
                tenStep: true,
                directPromptCacheSteps: directSteps
            )
        }
        return O5Token2WavAvailability(fiveStep: false, tenStep: false, directPromptCacheSteps: directSteps)
    }

    /// Inspects the main O5 GGUF metadata (`architecture` + `les.moe.layout`) to derive `O5LoadingPolicy`.
    /// On `llama.cpp-omni`, `qwen35moe` LES weights require LES streaming (`moe_slot_bank > 0`, `useMmap == false`)
    /// because `src/llama-model.cpp:1345` rejects unstreamed `qwen35moe` LES loads.
    nonisolated static func resolveLoadingPolicy(for mainModelURL: URL) -> (policy: O5LoadingPolicy, metadata: GGUFModelMetadata?) {
        guard let metadata = try? GGUFModelInspector.inspectModel(at: mainModelURL) else {
            // Conservative fallback matching O5 LES default when metadata cannot be inspected yet.
            return (.requiredStreaming(slots: 256), nil)
        }
        if metadata.hasLESLayout {
            let slots = Int(metadata.moeGeometry?.nExpert ?? 256)
            return (.requiredStreaming(slots: max(1, slots)), metadata)
        }
        return (.standardWeights, metadata)
    }

    nonisolated static func resolveFootprint(
        assets: O5BundleAssets,
        metadata: GGUFModelMetadata?,
        resolvedConfig: O5ResolvedLoadConfig,
        enableVision: Bool
    ) -> (footprint: ResolvedModelFootprint, modelBytes: UInt64, auxiliaryBytes: UInt64, visionBytes: UInt64) {
        let modelBytes = metadata?.diskBytes ?? GGUFModelInspector.fileSizeBytes(at: assets.mainURL)
        let visionBytes: UInt64 = (enableVision ? assets.visionURL.map(GGUFModelInspector.fileSizeBytes(at:)) : nil) ?? 0

        var auxiliaryBytes = GGUFModelInspector.fileSizeBytes(at: assets.audioURL)
            + GGUFModelInspector.fileSizeBytes(at: assets.ttsURL)
            + GGUFModelInspector.fileSizeBytes(at: assets.projectorURL)
        for name in Token2WavCacheStager.requiredCompanionFiles + ["prompt_cache.gguf"] {
            let candidate = assets.token2WavDirectoryURL.appendingPathComponent(name)
            auxiliaryBytes += GGUFModelInspector.fileSizeBytes(at: candidate)
        }

        let totalDiskBytes = modelBytes + auxiliaryBytes + visionBytes
        let visionMode: VisionLoadMode = enableVision ? .eager : .none

        let kvBytesPerCell: UInt64 = {
            if let m = metadata, m.blockCount > 0, m.kvHeadCount > 0, m.headDim > 0 {
                return UInt64(4) * UInt64(m.blockCount) * UInt64(m.kvHeadCount) * UInt64(m.headDim)
            }
            return 96 * 1024
        }()

        let nonExpertMainBytes: UInt64
        let slotBankBytes: UInt64
        let decodeWindowBytes: UInt64
        if resolvedConfig.expertSlots > 0, let geom = metadata?.moeGeometry {
            // `geom.bytesPerSlot` spans ALL routed layers (never multiply by `nLayer`).
            let routedBytes = geom.totalRoutedExpertBytes
            nonExpertMainBytes = modelBytes > routedBytes ? (modelBytes - routedBytes) : 0
            // Shared bank allocates `slots` single-layer slots; live O5 decode window is 48 + prefetch K per layer.
            slotBankBytes = geom.perLayerBytesPerSlot * UInt64(resolvedConfig.expertSlots)
            let liveWindowSlots = 48 + Int(geom.nExpertUsed)
            decodeWindowBytes = geom.bytesPerSlot * UInt64(liveWindowSlots)
        } else {
            nonExpertMainBytes = modelBytes
            slotBankBytes = 0
            decodeWindowBytes = 0
        }

        let computeHeadroomBytes: UInt64 = 1_024 * 1024 * 1024
        let footprint = ResolvedModelFootprint(
            profileID: ModelCatalog.omni5.id,
            diskBytes: totalDiskBytes,
            nonExpertResidentBytes: nonExpertMainBytes + auxiliaryBytes,
            slotBankBytes: slotBankBytes,
            decodeWindowBytes: decodeWindowBytes,
            visionTowerBytes: visionBytes,
            visionLoadMode: visionMode,
            computeHeadroomBytes: computeHeadroomBytes,
            kvBytesPerCell: kvBytesPerCell,
            fixedRecurrentStateBytes: ModelCatalog.omni5.fixedRecurrentStateBytes
        )
        return (footprint, modelBytes, auxiliaryBytes, visionBytes)
    }

    // MARK: - Lifecycle

    func close() async {
        _ = try? await coordinator.withSerializedOperation(kind: .o5Lifecycle) {
            self.closeLocked()
        }
    }

    private func closeLocked() {
        if let handle {
            omni_ios_destroy(handle)
        }
        handle = nil
        coordinator.setO5CallActive(false)
        coordinator.releaseO5Session(id: sessionOwnerID)
    }

    func load(_ request: BundleLoadRequest) async throws -> LoadOutcome {
        try await coordinator.withSerializedOperation(kind: .o5Lifecycle) {
            try self.loadLocked(request)
        }
    }

    private func loadLocked(_ request: BundleLoadRequest) throws -> LoadOutcome {
        coordinator.ensureBackendInitialized()
        try coordinator.acquireO5Session(id: sessionOwnerID)
        var acquired = true
        defer {
            if acquired && handle == nil {
                coordinator.releaseO5Session(id: sessionOwnerID)
            }
        }

        if let existing = handle {
            omni_ios_destroy(existing)
            handle = nil
        }

        let assets = try Self.discoverAssets(in: request.directoryURL)
        guard assets.mainFilename == request.modelFilename else {
            throw EngineError.initialization("主模型名称与请求不一致：\(request.modelFilename)")
        }
        if request.enableVision, assets.visionURL == nil {
            throw EngineError.initialization("此模型目录缺少视觉组件。")
        }

        let (policy, metadata) = Self.resolveLoadingPolicy(for: assets.mainURL)
        let availability = Self.token2WavAvailability(in: assets.directoryURL)
        guard availability.fiveStep || availability.tenStep else {
            if let steps = availability.directPromptCacheSteps {
                throw EngineError.initialization("不支持的 Token2Wav 缓存步数（prompt_cache.gguf 为 \(steps)-step，仅支持 5-step 或 10-step）。")
            }
            throw EngineError.initialization("缺少可用的 Token2Wav 语音缓存（5-step 或 10-step）。")
        }
        let resolvedConfig = policy.resolve(
            request.o5Options,
            fiveStepAvailable: availability.fiveStep,
            tenStepAvailable: availability.tenStep
        )

        let t2wURL: URL = (resolvedConfig.token2WavSteps == 5 && availability.directPromptCacheSteps != 5)
            ? try Token2WavCacheStager.stageDirectory(for: assets.directoryURL)
            : assets.token2WavDirectoryURL
        let visionPath = request.enableVision ? assets.visionURL?.path : nil
        let requestedCtx = min(max(2048, request.params.nCtx), ModelCatalog.omni5.contextLengthMax)

        var errorBuf = [CChar](repeating: 0, count: 512)
        let created = omni_ios_create_live(
            assets.mainURL.path,
            visionPath,
            assets.audioURL.path,
            assets.ttsURL.path,
            t2wURL.path,
            Int32(resolvedConfig.token2WavSteps),
            Int32(requestedCtx),
            Int32(resolvedConfig.expertSlots),
            &errorBuf,
            Int32(errorBuf.count)
        )
        guard let created else {
            let reason = errorBuf.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            throw EngineError.initialization(reason.isEmpty ? "omni_ios_create_live failed" : reason)
        }

        handle = created
        acquired = false

        var liveCells: Int32 = 0
        var nKeep: Int32 = 0
        var actualNCtx: Int32 = Int32(requestedCtx)
        _ = omni_ios_kv_stats(created, &liveCells, &nKeep, &actualNCtx)
        let contextCells = actualNCtx > 0 ? Int(actualNCtx) : requestedCtx
        activeContextLength = contextCells

        let (footprint, modelBytes, auxBytes, visionBytes) = Self.resolveFootprint(
            assets: assets,
            metadata: metadata,
            resolvedConfig: resolvedConfig,
            enableVision: request.enableVision
        )

        let moeSnapshot = metadata?.moeGeometry.map {
            MoeGeometrySnapshot(
                layerCount: Int($0.nLayer),
                expertCount: Int($0.nExpert),
                expertsUsed: Int($0.nExpertUsed),
                bytesPerSlot: $0.bytesPerSlot
            )
        }
        let telemetry = OmniRuntimeTelemetry(
            executor: "llama.cpp-omni",
            contextCells: contextCells,
            talkerCapacity: 4096,
            expertSlots: resolvedConfig.expertSlots,
            prefetchDepth: resolvedConfig.expertSlots > 0 ? metadata?.moeGeometry.map { Int($0.nExpertUsed) } : nil,
            moeGeometry: moeSnapshot,
            modelFileBytes: modelBytes,
            auxiliaryFileBytes: auxBytes,
            visionFileBytes: request.enableVision ? visionBytes : nil,
            visionLoaded: request.enableVision,
            visionCoremlActive: false,
            fiveTrackSupported: false,
            fiveTrackEnabled: false,
            textOutputSupported: true,
            activeToken2WavSteps: resolvedConfig.token2WavSteps,
            visionLoadMode: request.enableVision ? VisionLoadMode.eager : VisionLoadMode.none,
            loadingPolicy: policy,
            activeUseMmap: resolvedConfig.useMmap
        )

        return LoadOutcome(
            telemetry: telemetry,
            resolvedConfig: resolvedConfig,
            policy: policy,
            footprint: footprint,
            actualContextLength: contextCells
        )
    }

    func begin(reference: URL, prompt: String) async throws -> LiveKvTelemetry? {
        try await coordinator.withSerializedOperation(kind: .o5Lifecycle) {
            guard let handle else { throw EngineError.fatal("MiniCPM-o-5_5 handle not loaded") }
            guard !prompt.utf8.contains(0) else {
                throw EngineError.invalidInput("系统提示包含非法 NUL 字符。")
            }
            let rc = omni_ios_begin_live(handle, reference.path, prompt)
            if rc == Int32(OMNI_LIVE_ERR_INVALID_INPUT) {
                throw EngineError.invalidInput("系统提示超出 2048 token 上限或无法分词。")
            }
            guard rc == 0 else {
                throw EngineError.fatal("omni_ios_begin_live failed (rc=\(rc))")
            }
            self.coordinator.setO5CallActive(true)
            return self.readKvStatsLocked()
        }
    }

    func kvStats() -> LiveKvTelemetry? {
        readKvStatsLocked()
    }

    private func readKvStatsLocked(nextPosition: Int? = nil) -> LiveKvTelemetry? {
        guard let handle else { return nil }
        var liveCells: Int32 = 0
        var nKeep: Int32 = 0
        var nCtx: Int32 = 0
        guard omni_ios_kv_stats(handle, &liveCells, &nKeep, &nCtx) == 0, nCtx > 0 else {
            return nil
        }
        return LiveKvTelemetry(
            used: max(0, Int(liveCells)),
            capacity: Int(nCtx),
            systemPreserved: max(0, Int(nKeep)),
            nextPosition: nextPosition
        )
    }

    func cutReply() async -> (ok: Bool, kv: LiveKvTelemetry?) {
        (try? await coordinator.withSerializedOperation(kind: .o5Lifecycle) {
            guard let handle = self.handle else { return (false, nil) }
            let ok = omni_ios_cut_reply(handle) == 1
            return (ok, self.readKvStatsLocked())
        }) ?? (false, nil)
    }

    func end() async {
        _ = try? await coordinator.withSerializedOperation(kind: .o5Lifecycle) {
            if let handle = self.handle {
                omni_ios_end(handle)
            }
            self.coordinator.setO5CallActive(false)
        }
    }

    func process(
        _ pcm: Data,
        image: Data?,
        userText: String?,
        textOnly: Bool,
        seq: UInt64,
        listenScale: Float,
        listenOnly: Bool,
        skipStartup: Bool,
        previousUnplayed: Bool
    ) async throws -> Unit {
        try await coordinator.withSerializedOperation(kind: .o5Unit) {
            try self.processLocked(
                pcm,
                image: image,
                userText: userText,
                textOnly: textOnly,
                seq: seq,
                listenScale: listenScale,
                listenOnly: listenOnly,
                skipStartup: skipStartup,
                previousUnplayed: previousUnplayed
            )
        }
    }

    private func processLocked(
        _ pcm: Data,
        image: Data?,
        userText: String?,
        textOnly: Bool,
        seq: UInt64,
        listenScale: Float,
        listenOnly: Bool,
        skipStartup: Bool,
        previousUnplayed: Bool
    ) throws -> Unit {
        guard let handle else { throw EngineError.fatal("MiniCPM-o-5_5 handle not loaded") }
        guard pcm.count == Int(omni_ios_sample_rate()) * 2 else {
            throw EngineError.invalidInput("音频帧长度不符合 16 kHz / 1 秒要求。")
        }
        guard let imageSize = Int32(exactly: image?.count ?? 0), image == nil || imageSize > 0 else {
            throw EngineError.invalidInput("图片字节为空或超出上限。")
        }

        #if DEBUG || LCOMNI_BRIDGE_CHECK
        if injectedPostEnqueueFailureCount > 0 {
            injectedPostEnqueueFailureCount -= 1
            throw EngineError.postEnqueueFailure(-1)
        }
        #endif

        var result = omni_ios_result()
        var flags: Int32 = 0
        if listenOnly { flags |= Int32(OMNI_LIVE_LISTEN_ONLY) }
        if skipStartup { flags |= Int32(OMNI_LIVE_SKIP_STARTUP) }
        if previousUnplayed { flags |= Int32(OMNI_LIVE_PREVIOUS_UNPLAYED) }
        if textOnly { flags |= Int32(OMNI_LIVE_TEXT_OUTPUT) }

        var finalFlag: Int32 = 0
        var output = [Int16](repeating: 0, count: textOnly ? 0 : 3 * 24_000)
        let startNs = DispatchTime.now().uptimeNanoseconds

        var samples = [Int16](repeating: 0, count: pcm.count / 2)
        _ = samples.withUnsafeMutableBytes { pcm.copyBytes(to: $0) }

        let frames = (image ?? Data()).withUnsafeBytes { bytes in
            omni_ios_process_unit(
                handle,
                Int64(seq),
                samples,
                Int32(samples.count),
                bytes.bindMemory(to: UInt8.self).baseAddress,
                imageSize,
                userText,
                listenScale,
                flags,
                &result,
                &output,
                Int32(output.count),
                &finalFlag
            )
        }

        if frames == Int32(OMNI_LIVE_ERR_INVALID_INPUT) {
            throw EngineError.invalidInput("图片无法解码或输入超出限制，已无损拒绝。")
        }
        if frames < 0 {
            throw EngineError.postEnqueueFailure(frames)
        }

        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1e6
        let text = withUnsafeBytes(of: result.text) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        let kv = readKvStatsLocked(nextPosition: Int(result.n_past))

        // Honest timing: `msLlmPrefill` stays `nil` (unmeasured in C); `msUnitWall` and `rtf` are real wall-clock.
        let metrics = LiveUnitMetrics(
            msLlmPrefill: nil,
            msLlmDecode: result.ms_decode > 0 ? result.ms_decode : nil,
            msUnitWall: elapsedMs,
            rtf: elapsedMs / 1000.0,
            visionFrame: image == nil ? nil : .encoded,
            outputAudioFrames: Int(frames)
        )
        return Unit(
            decision: finalFlag != 0 ? .listenWithTail : result.is_speak != 0 ? .speak : .listen,
            text: text,
            audio: output.withUnsafeBytes { Data($0.prefix(Int(frames) * 2)) },
            final: finalFlag != 0,
            kv: kv,
            metrics: metrics
        )
    }
}
