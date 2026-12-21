import Foundation
import OSLog
import SidelampDuplexCore

/// In-process turn-based specialist adapter (`MiniCPM5 15B`, `MiniCPM-V 4.7 1B/35B`, `MiniCPM-OCR 1.0`)
/// backed by `LlamaTurnBasedEngine` and `NativeEngineCoordinator`.
///
/// - `usesSeparateSpecialistProcess == false` (no `omni-turnbased-helper` process; `helperFootprintBytes` is `nil`).
/// - `supportsDocumentAttachments == false` (rejects PDF/document attachments honestly in v1).
/// - In-memory image attachments only (zero temp files).
/// - Off-actor cancellation (`I4`) via `engine.cancelCurrentTurn()` + tracked turn task drain.
/// - Crash-guard marker (`I6`) via `NativeLoadMarker`.
/// - Ported OCR numeric confidence tracking & low-confidence verification hints.
@MainActor
public final class LlamaTurnBasedAdapter: AssistantRuntime {
    public struct SpecialistWeightLocation: Sendable, Equatable {
        public let modelURL: URL
        public let mmprojURL: URL?

        public init(modelURL: URL, mmprojURL: URL? = nil) {
            self.modelURL = modelURL
            self.mmprojURL = mmprojURL
        }
    }

    public struct TurnBasedModelValidation: Sendable, Equatable {
        public let profile: ModelProfile
        public let directoryURL: URL
        public let modelURL: URL
        public let mmprojURL: URL?

        public var modelFilename: String { modelURL.lastPathComponent }
        public var mmprojFilename: String? { mmprojURL?.lastPathComponent }
        public var location: SpecialistWeightLocation {
            SpecialistWeightLocation(modelURL: modelURL, mmprojURL: mmprojURL)
        }
    }

    public enum AdapterError: LocalizedError {
        case unsupportedProfile(String)
        case missingSpecialistWeights(String)
        case invalidModelDirectory(String)
        case unsupportedDocumentAttachment
        case commandRejected(String)

        public var errorDescription: String? {
            switch self {
            case .unsupportedProfile(let name):
                AppLS("单工专才引擎不支持加载 \(name)。")
            case .missingSpecialistWeights(let name):
                AppLS("未找到 \(name) 的模型文件。可在「设置 → 模型」中导入或下载。")
            case .invalidModelDirectory(let reason):
                AppLS("无法识别专才模型目录：\(reason)")
            case .unsupportedDocumentAttachment:
                AppLS("当前版本暂不支持直接发送 PDF 或文档附件，请先截图或转为图片后再发送。")
            case .commandRejected(let reason):
                RuntimeCopy.faultReason(reason)
            }
        }
    }

    private struct ActiveTurnContext {
        let messageID: UUID
        let specialist: ModelProfile
        let stepID: UUID
        let taskDescription: String
        let startedAt: Date
        let recordOCRConfidence: Bool
        let cancelToken: EngineCancellationToken
        var task: Task<Void, Never>?
    }

    public typealias WeightResolver = @MainActor (ModelProfile) -> SpecialistWeightLocation?
    public typealias AttachmentDataProvider = @MainActor (TurnAttachment) -> Data?
    public typealias AttachmentURLProvider = @MainActor (TurnAttachment) -> URL?
    public typealias TuningParamsProvider = @MainActor () -> DuplexTuningParams

    public let runtimeProvenance: RuntimeProvenance = .native
    public let usesSeparateSpecialistProcess: Bool = false
    public let supportsFiveTrack: Bool = false
    public let supportsReminders: Bool = false
    public let supportsDocumentAttachments: Bool = false
    public var capabilities: Set<RuntimeCapability> {
        [.turnBasedText, .turnBasedVisionDocs, .localDirectoryImport]
    }

    public var onEvent: (@MainActor (RuntimeEvent) -> Void)?
    public var weightResolver: WeightResolver?
    public var attachmentDataProvider: AttachmentDataProvider?
    public var attachmentURLProvider: AttachmentURLProvider?
    public var tuningParamsProvider: TuningParamsProvider?
    public var markerDirectoryURL: URL

    public private(set) var loadedProfile: ModelProfile?
    public private(set) var loadedLocation: SpecialistWeightLocation?
    public private(set) var loadedFootprint: ResolvedModelFootprint?
    public private(set) var lastFootprintBytes: UInt64?
    public private(set) var lastFootprintBeforeParkBytes: UInt64?
    public private(set) var lastFootprintAfterParkBytes: UInt64?
    public private(set) var lastLESActive: Bool = false
    public private(set) var lastMoeSlotBank: Int?
    public private(set) var lastParkedExpertMemory: Bool?

    public var isModelLoaded: Bool { loadedProfile != nil && loadedLocation != nil }
    public var isGenerating: Bool { activeTurn != nil }

    private let log = Logger(subsystem: "dev.icebluesakura.sidelamp.macos", category: "LlamaTurnBasedAdapter")
    private let engine: LlamaTurnBasedEngine
    private var registeredWeights: [String: SpecialistWeightLocation] = [:]
    private var activeTurn: ActiveTurnContext?
    private var isChangingModel = false
    private var defaultNCtx: Int = 8192
    private var defaultNGpuLayers: Int = 999

    init(
        markerDirectoryURL: URL = MacDesktopActions.appSupportDirectory()
    ) {
        self.engine = LlamaTurnBasedEngine(coordinator: .shared)
        self.markerDirectoryURL = markerDirectoryURL
    }

    internal init(
        coordinator: NativeEngineCoordinator,
        markerDirectoryURL: URL = MacDesktopActions.appSupportDirectory()
    ) {
        self.engine = LlamaTurnBasedEngine(coordinator: coordinator)
        self.markerDirectoryURL = markerDirectoryURL
    }

    #if DEBUG || SIDELAMP_BRIDGE_CHECK
    func setLoadedProfileForTesting(_ profile: ModelProfile?, location: SpecialistWeightLocation?) {
        loadedProfile = profile
        loadedLocation = location
    }
    #endif

    // MARK: - Crash Marker (I6)

    /// Consumes any stale specialist crash-guard markers from a prior abnormal termination.
    public func consumeInterruptedLoadTags() -> [String] {
        var tags: [String] = []
        for profile in ModelCatalog.all where profile.family != .omniDuplex {
            let marker = NativeLoadMarker.specialistMarker(in: markerDirectoryURL, profileID: profile.id)
            if let tag = marker.consumeTag() {
                tags.append(tag)
            }
        }
        return tags
    }

    // MARK: - Weight Registration & Discovery

    public func registeredWeightLocation(forProfileID profileID: String) -> SpecialistWeightLocation? {
        registeredWeights[profileID]
    }

    public func registerWeights(_ location: SpecialistWeightLocation, forProfileID profileID: String) {
        registeredWeights[profileID] = location
    }

    public func unregisterWeights(forProfileID profileID: String) {
        registeredWeights.removeValue(forKey: profileID)
    }

    /// Validates a user-selected directory or standalone `.gguf` file for turn-based specialists,
    /// normalizing `LCO-` prefix & `_` <-> `.` variants and checking `mmproj` projection dim.
    public static func validateImportURL(_ url: URL) throws -> TurnBasedModelValidation {
        let manager = FileManager.default
        func isReadableGGUF(_ candidate: URL) -> Bool {
            candidate.pathExtension.lowercased() == "gguf"
                && (try? candidate.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
                && manager.isReadableFile(atPath: candidate.path)
        }

        guard url.isFileURL else {
            throw AdapterError.invalidModelDirectory(AppLS("请选择本机可读的模型文件夹或 .gguf 文件。"))
        }
        let resolved = url.resolvingSymlinksInPath()
        let values = try? resolved.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey])

        let directory: URL
        let selectedMain: URL
        let mmprojCandidates: [URL]

        if values?.isRegularFile == true {
            guard isReadableGGUF(url) else {
                throw AdapterError.invalidModelDirectory(AppLS("请选择可读的 .gguf 模型文件或包含模型的文件夹。"))
            }
            let lower = url.lastPathComponent.lowercased()
            if lower.hasPrefix("mmproj") || lower.hasPrefix("dspark-") {
                throw AdapterError.invalidModelDirectory(AppLS("请选择主模型 .gguf 文件或完整模型目录，而非 mmproj 辅助文件。"))
            }
            if lower.contains("sala") {
                throw AdapterError.unsupportedProfile(ModelCatalog.sala9B.displayName)
            }
            directory = url.deletingLastPathComponent().standardizedFileURL
            selectedMain = url.standardizedFileURL
            let siblingEntries = (try? manager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)) ?? []
            mmprojCandidates = siblingEntries
                .filter { isReadableGGUF($0) && $0.lastPathComponent.lowercased().hasPrefix("mmproj") }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
        } else {
            guard values?.isDirectory == true,
                  let entries = try? manager.contentsOfDirectory(at: url, includingPropertiesForKeys: nil, options: .skipsHiddenFiles) else {
                throw AdapterError.invalidModelDirectory(AppLS("请选择可读取的模型文件夹或 .gguf 文件。"))
            }
            let ggufs = entries.filter(isReadableGGUF).sorted { $0.lastPathComponent < $1.lastPathComponent }
            mmprojCandidates = ggufs.filter { $0.lastPathComponent.lowercased().hasPrefix("mmproj") }
            let mainCandidates = ggufs.filter { candidate in
                let lower = candidate.lastPathComponent.lowercased()
                return !lower.hasPrefix("mmproj") && !lower.hasPrefix("dspark-") && !lower.hasPrefix("minicpm-o-")
            }
            guard !mainCandidates.isEmpty else {
                throw AdapterError.invalidModelDirectory(AppLS("目录中未找到可读的专才 .gguf 主模型文件。"))
            }
            selectedMain = {
                if let les = mainCandidates.first(where: { $0.lastPathComponent.localizedCaseInsensitiveContains("-LES.") }) {
                    return les
                }
                if let q3 = mainCandidates.first(where: { $0.lastPathComponent.localizedCaseInsensitiveContains("q3") }) {
                    return q3
                }
                if let q4 = mainCandidates.first(where: { $0.lastPathComponent.localizedCaseInsensitiveContains("q4") }) {
                    return q4
                }
                return mainCandidates[0]
            }().standardizedFileURL
            directory = url.standardizedFileURL
            if selectedMain.lastPathComponent.lowercased().contains("sala") {
                throw AdapterError.unsupportedProfile(ModelCatalog.sala9B.displayName)
            }
        }

        let profile = try requireProfile(selectedMain.lastPathComponent)
        let selectedMMProj = pickMMProj(from: mmprojCandidates, for: profile)?.standardizedFileURL
        if (profile.family == .visionDocs || profile.family == .ocrDocs) && selectedMMProj == nil {
            throw AdapterError.invalidModelDirectory(AppLS("\(profile.displayName) 还需要同目录下的 mmproj*.gguf 视觉投影文件。"))
        }

        // Validate real GGUF metadata & `mmproj` projection dimension (1024 vs 2048) when files are real GGUFs.
        do {
            _ = try GGUFModelInspector.validatePair(modelURL: selectedMain, mmprojURL: selectedMMProj)
        } catch let error as LlamaTurnBasedEngineError {
            throw AdapterError.invalidModelDirectory(error.localizedDescription)
        }

        return TurnBasedModelValidation(
            profile: profile,
            directoryURL: directory,
            modelURL: selectedMain,
            mmprojURL: selectedMMProj
        )
    }

    private static func pickMMProj(from candidates: [URL], for profile: ModelProfile) -> URL? {
        guard profile.family == .visionDocs || profile.family == .ocrDocs else { return nil }
        if profile.id == ModelCatalog.ocr10.id {
            return candidates.first(where: { $0.lastPathComponent.localizedCaseInsensitiveContains("4x") })
                ?? candidates.first
        }
        return candidates.first(where: { !$0.lastPathComponent.localizedCaseInsensitiveContains("4x") })
            ?? candidates.first
    }

    public static func defaultTaskDescription(for profile: ModelProfile) -> String {
        switch profile.id {
        case ModelCatalog.vision35B.id, ModelCatalog.vision1B.id:
            AppLS("细看局部画面")
        case ModelCatalog.ocr10.id:
            AppLS("提取表格")
        case ModelCatalog.text15B.id:
            AppLS("深度思考")
        default:
            switch profile.family {
            case .visionDocs: AppLS("细看局部画面")
            case .ocrDocs: AppLS("提取表格")
            case .textCode: AppLS("深度思考")
            case .omniDuplex: AppLS("协助处理")
            }
        }
    }

    public static func discoverWeights(in directory: URL, for profile: ModelProfile) -> SpecialistWeightLocation? {
        let manager = FileManager.default
        func isReadableGGUF(_ url: URL) -> Bool {
            url.pathExtension.lowercased() == "gguf"
                && (try? url.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
                && manager.isReadableFile(atPath: url.path)
        }

        guard let entries = try? manager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil, options: .skipsHiddenFiles) else {
            return nil
        }
        let ggufs = entries.filter(isReadableGGUF).sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !ggufs.isEmpty else { return nil }

        let mmprojCandidates = ggufs.filter { $0.lastPathComponent.lowercased().hasPrefix("mmproj") }
        let mainCandidates = ggufs.filter { profileForMain($0.lastPathComponent)?.id == profile.id }
        guard !mainCandidates.isEmpty else { return nil }

        let selectedMain: URL = {
            if let les = mainCandidates.first(where: { $0.lastPathComponent.localizedCaseInsensitiveContains("-LES.") }) {
                return les
            }
            if let q3 = mainCandidates.first(where: { $0.lastPathComponent.localizedCaseInsensitiveContains("q3") }) {
                return q3
            }
            if let q4 = mainCandidates.first(where: { $0.lastPathComponent.localizedCaseInsensitiveContains("q4") }) {
                return q4
            }
            return mainCandidates[0]
        }()

        let selectedMMProj = pickMMProj(from: mmprojCandidates, for: profile)
        if (profile.family == .visionDocs || profile.family == .ocrDocs) && selectedMMProj == nil {
            return nil
        }
        return SpecialistWeightLocation(
            modelURL: selectedMain.standardizedFileURL,
            mmprojURL: selectedMMProj?.standardizedFileURL
        )
    }

    public func resolveWeights(for profile: ModelProfile) -> SpecialistWeightLocation? {
        if let explicit = registeredWeights[profile.id] {
            return explicit
        }
        if let resolved = weightResolver?(profile) {
            return resolved
        }
        if let managed = MacDesktopActions.managedModelDirectory(for: profile),
           let discovered = Self.discoverWeights(in: managed, for: profile) {
            return discovered
        }
        if let envRoot = ProcessInfo.processInfo.environment["SIDELAMP_MODELS_DIR"], !envRoot.isEmpty {
            let rootURL = URL(fileURLWithPath: envRoot, isDirectory: true)
            if let found = resolveInDeveloperModelsDirectory(rootURL, for: profile) {
                return found
            }
        }
        return nil
    }

    private func resolveInDeveloperModelsDirectory(_ root: URL, for profile: ModelProfile) -> SpecialistWeightLocation? {
        let fm = FileManager.default
        switch profile.id {
        case ModelCatalog.text15B.id:
            let direct = root.appendingPathComponent("LCO-MiniCPM5-15B-A2_5B-Q3_gud.gguf")
            if fm.isReadableFile(atPath: direct.path) {
                return SpecialistWeightLocation(modelURL: direct, mmprojURL: nil)
            }
            let dir = root.appendingPathComponent("MiniCPM5-15B-A2.5B", isDirectory: true)
            return Self.discoverWeights(in: dir, for: profile)
        case ModelCatalog.vision35B.id:
            let dir = root.appendingPathComponent("MiniCPM-V-4.7-35B-A3B-gguf", isDirectory: true)
            return Self.discoverWeights(in: dir, for: profile)
        case ModelCatalog.ocr10.id:
            let dir = root.appendingPathComponent("MiniCPM-OCR-1.0-gguf", isDirectory: true)
            return Self.discoverWeights(in: dir, for: profile)
        default:
            let dir = root.appendingPathComponent(profile.id, isDirectory: true)
            return Self.discoverWeights(in: dir, for: profile)
        }
    }

    // MARK: - Resolved Footprint Mapping

    public func resolvedFootprint(
        for profile: ModelProfile,
        at explicitLocation: SpecialistWeightLocation? = nil,
        nCtx: Int? = nil,
        deviceMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> ResolvedModelFootprint? {
        guard profile.family != .omniDuplex else { return nil }
        if loadedProfile?.id == profile.id, explicitLocation == nil, let loadedFootprint {
            return loadedFootprint
        }
        guard let location = explicitLocation ?? resolveWeights(for: profile),
              let validated = try? GGUFModelInspector.validatePair(
                modelURL: location.modelURL,
                mmprojURL: location.mmprojURL
              )
        else { return nil }
        let ctx = Int32(min(max(1024, nCtx ?? defaultNCtx), profile.contextLengthMax))
        let estimate = GGUFModelInspector.resolveLESAndFootprint(
            validated: validated,
            contextLength: ctx,
            enableLES: true,
            physicalMemoryBytes: deviceMemoryBytes
        )
        return Self.mapFootprint(estimate, profileID: profile.id, hasVision: validated.mmproj != nil)
    }

    private static func mapFootprint(
        _ estimate: EngineFootprintEstimate,
        profileID: String,
        hasVision: Bool
    ) -> ResolvedModelFootprint {
        ResolvedModelFootprint(
            profileID: profileID,
            diskBytes: estimate.diskBytes,
            nonExpertResidentBytes: estimate.nonExpertResidentBytes,
            slotBankBytes: estimate.slotBankBytes,
            decodeWindowBytes: estimate.decodeWindowBytes,
            visionTowerBytes: estimate.visionBytes,
            visionLoadMode: hasVision ? VisionLoadMode.eager : VisionLoadMode.none,
            computeHeadroomBytes: estimate.computeHeadroomBytes,
            kvBytesPerCell: estimate.kvBytesPerCell,
            fixedRecurrentStateBytes: 0
        )
    }

    // MARK: - AssistantRuntime

    public func loadBundle(_ request: BundleLoadRequest) async throws {
        defer { request.directoryURL.stopAccessingSecurityScopedResource() }
        let manager = FileManager.default
        let modelURL = request.directoryURL.appendingPathComponent(request.modelFilename).standardizedFileURL
        guard manager.isReadableFile(atPath: modelURL.path) else {
            throw AdapterError.invalidModelDirectory(AppLS("找不到主模型文件：\(request.modelFilename)"))
        }
        let entries = (try? manager.contentsOfDirectory(at: request.directoryURL, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)) ?? []
        let mmprojCandidates = entries
            .filter { candidate in
                candidate.pathExtension.lowercased() == "gguf"
                    && candidate.lastPathComponent.lowercased().hasPrefix("mmproj")
                    && (try? candidate.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
                    && manager.isReadableFile(atPath: candidate.path)
            }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        let inferredProfile = try Self.requireProfile(request.modelFilename)
        let mmprojURL = request.enableVision
            ? Self.pickMMProj(from: mmprojCandidates, for: inferredProfile)?.standardizedFileURL
            : nil
        defaultNCtx = max(2048, request.params.nCtx)
        defaultNGpuLayers = request.params.nGpuLayers < 0 ? 999 : request.params.nGpuLayers
        try await loadSpecialist(
            profile: inferredProfile,
            location: SpecialistWeightLocation(modelURL: modelURL, mmprojURL: mmprojURL),
            nCtx: min(request.params.nCtx, inferredProfile.contextLengthMax),
            nGpuLayers: defaultNGpuLayers
        )
    }

    public func unloadBundle() async throws {
        await cancelTurnGeneration()
        await engine.unload()
        clearLoadedState()
        onEvent?(.specialistRuntimeUpdated(nil))
        onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
    }

    public func selectModelProfile(_ profile: ModelProfile) async throws {
        guard profile.family != .omniDuplex else {
            throw AdapterError.unsupportedProfile(profile.displayName)
        }
        await cancelTurnGeneration()
        guard let location = resolveWeights(for: profile) else {
            throw AdapterError.missingSpecialistWeights(profile.displayName)
        }
        if loadedProfile?.id == profile.id, loadedLocation == location, await engine.isLoaded {
            onEvent?(.bundleReady(modelName: profile.displayName, helperFootprintBytes: nil))
            emitSpecialistTelemetry()
            return
        }
        let resolvedParams = tuningParamsProvider?()
        let effectiveNCtx = min(max(1024, resolvedParams?.nCtx ?? defaultNCtx), profile.contextLengthMax)
        let requestedGpuLayers = resolvedParams?.nGpuLayers ?? defaultNGpuLayers
        let effectiveGpuLayers = requestedGpuLayers < 0 ? 999 : requestedGpuLayers
        try await loadSpecialist(
            profile: profile,
            location: location,
            nCtx: effectiveNCtx,
            nGpuLayers: effectiveGpuLayers
        )
    }

    public func sendTurnMessage(_ request: TurnMessageRequest) async throws {
        let targetProfile = ModelCatalog.all.first(where: { $0.id == request.modelID }) ?? loadedProfile
        guard let targetProfile, targetProfile.family != .omniDuplex else {
            throw StoreActionRejection.capabilityUnavailable(.turnBasedText)
        }
        try await dispatchSpecialistTurn(request, specialist: targetProfile)
    }

    public func dispatchSpecialistTurn(_ request: TurnMessageRequest, specialist: ModelProfile) async throws {
        guard specialist.family != .omniDuplex else {
            throw AdapterError.unsupportedProfile(specialist.displayName)
        }
        guard activeTurn == nil, !isChangingModel else {
            throw StoreActionRejection.invalidState
        }
        if request.attachments.contains(where: { $0.kind == .document }) {
            throw AdapterError.unsupportedDocumentAttachment
        }

        let taskDesc = Self.defaultTaskDescription(for: specialist)
        let stepID = UUID()
        let startedAt = Date.now

        let engineLoaded = await engine.isLoaded
        if loadedProfile?.id != specialist.id || !engineLoaded {
            let preparingStep = SpecialistDispatchStep(
                id: stepID,
                modelID: specialist.id,
                modelDisplayName: Self.compactName(for: specialist),
                actionSummary: SpecialistDispatchStep.makeSummary(
                    modelDisplayName: Self.compactName(for: specialist),
                    taskDescription: taskDesc,
                    readiness: .preparing
                ),
                readiness: .preparing,
                iconName: specialist.family.symbolName,
                startedAt: startedAt
            )
            onEvent?(.specialistDispatchUpdated(messageID: request.messageID, step: preparingStep))
            do {
                try await selectModelProfile(specialist)
            } catch {
                let fallbackStep = SpecialistDispatchStep(
                    id: stepID,
                    modelID: specialist.id,
                    modelDisplayName: Self.compactName(for: specialist),
                    actionSummary: SpecialistDispatchStep.makeSummary(
                        modelDisplayName: Self.compactName(for: specialist),
                        taskDescription: taskDesc,
                        readiness: .fallback
                    ),
                    detail: error.localizedDescription,
                    readiness: .fallback,
                    iconName: specialist.family.symbolName,
                    startedAt: startedAt,
                    completedAt: .now
                )
                onEvent?(.specialistDispatchUpdated(messageID: request.messageID, step: fallbackStep))
                throw error
            }
        }

        // Gather in-memory image bytes (zero temporary files).
        var imageDataList: [Data] = []
        for attachment in request.attachments where attachment.kind == .image {
            if let data = attachmentDataProvider?(attachment) {
                imageDataList.append(data)
            } else if let fileURL = attachmentURLProvider?(attachment), fileURL.isFileURL,
                      let data = try? Data(contentsOf: fileURL) {
                imageDataList.append(data)
            }
        }

        let historyEntries = request.history.compactMap { msg -> TurnChatMessage? in
            let trimmed = msg.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return nil }
            return TurnChatMessage(role: msg.role == .user ? "user" : "assistant", content: trimmed)
        }

        let runningStep = SpecialistDispatchStep(
            id: stepID,
            modelID: specialist.id,
            modelDisplayName: Self.compactName(for: specialist),
            actionSummary: SpecialistDispatchStep.makeSummary(
                modelDisplayName: Self.compactName(for: specialist),
                taskDescription: taskDesc,
                readiness: .running
            ),
            readiness: .running,
            iconName: specialist.family.symbolName,
            startedAt: startedAt
        )
        onEvent?(.specialistDispatchUpdated(messageID: request.messageID, step: runningStep))

        let recordOCR = (specialist.id == ModelCatalog.ocr10.id || specialist.family == .ocrDocs)
        let genRequest = TurnGenerationRequest(
            history: historyEntries,
            userPrompt: request.prompt,
            imageDataList: imageDataList,
            maxSliceNums: recordOCR ? 4 : 1,
            deepThinking: request.deepThinking,
            maxTokens: Int32(min(4096, max(512, request.nCtx / 2))),
            temperature: recordOCR ? 0.0 : nil,
            recordOCRConfidence: recordOCR,
            ocrConfidenceThreshold: 0.85,
            parkExpertMemoryAfterTurn: true
        )

        let cancelToken = EngineCancellationToken()
        var turnContext = ActiveTurnContext(
            messageID: request.messageID,
            specialist: specialist,
            stepID: stepID,
            taskDescription: taskDesc,
            startedAt: startedAt,
            recordOCRConfidence: recordOCR,
            cancelToken: cancelToken,
            task: nil
        )

        let engineRef = self.engine
        let messageID = request.messageID
        let task = Task { [weak self] in
            guard let self else { return }
            let beforePark = NativeEngineCoordinator.currentPhysFootprintBytes()
            do {
                let result = try await engineRef.generate(genRequest, cancelToken: cancelToken) { [weak self] delta in
                    Task { @MainActor [weak self] in
                        guard let self, self.activeTurn?.messageID == messageID else { return }
                        self.onEvent?(.turnTextDelta(
                            messageID: messageID,
                            delta: delta.text,
                            isThinking: delta.isThinking
                        ))
                    }
                }
                self.finishTurnSuccess(
                    turn: turnContext,
                    result: result,
                    footprintBeforePark: beforePark
                )
            } catch {
                self.finishTurnFailure(turn: turnContext, reason: error.localizedDescription)
            }
        }
        turnContext.task = task
        activeTurn = turnContext
    }

    public func cancelTurnGeneration() async {
        // I4: flip the per-turn atomic cancel token off-actor immediately, then await the active task drain.
        activeTurn?.cancelToken.cancel()
        engine.cancelCurrentTurn()
        guard let task = activeTurn?.task else { return }
        await task.value
    }

    public func abortAndTerminate() async {
        await cancelTurnGeneration()
        await engine.unload()
        clearLoadedState()
        onEvent?(.specialistRuntimeUpdated(nil))
    }

    // Duplex-only methods are unsupported on the pure turn-based adapter.
    public func startLiveSession(_ request: SessionStartRequest) async throws {
        throw StoreActionRejection.capabilityUnavailable(.liveVoice)
    }
    public func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool) async throws {
        throw StoreActionRejection.capabilityUnavailable(.liveVoice)
    }
    public func interrupt() async throws {}
    public func setForceListen(_ enabled: Bool) async throws {}
    public func updateLiveParams(listenProbScale: Double) async throws {}
    public func suspend() async throws {}
    public func resume() async throws {}
    public func finish() async throws {}

    public func setPressure(_ level: PressureLevel) async throws {
        switch level {
        case .serious:
            if isGenerating {
                await cancelTurnGeneration()
            }
        case .critical:
            if isGenerating {
                await cancelTurnGeneration()
            }
            if isModelLoaded {
                try await unloadBundle()
            }
        case .nominal, .fair:
            break
        }
    }

    // MARK: - Private Load & Completion Helpers

    private func loadSpecialist(
        profile: ModelProfile,
        location: SpecialistWeightLocation,
        nCtx: Int,
        nGpuLayers: Int
    ) async throws {
        guard !isChangingModel, activeTurn == nil else {
            throw StoreActionRejection.invalidState
        }
        guard Self.profileForMain(location.modelURL.lastPathComponent)?.id == profile.id else {
            throw AdapterError.invalidModelDirectory(AppLS("专才模型与所选文件不匹配。"))
        }

        isChangingModel = true
        defer { isChangingModel = false }

        onEvent?(.bundleLoading(stage: "loading", progress: nil))
        let marker = NativeLoadMarker.specialistMarker(in: markerDirectoryURL, profileID: profile.id)
        let config = TurnEngineLoadConfig(
            modelURL: location.modelURL,
            mmprojURL: location.mmprojURL,
            contextLength: Int32(max(1024, nCtx)),
            nGpuLayers: Int32(nGpuLayers),
            enableLES: true,
            thinkingKeep: true,
            loadMarker: marker
        )

        let info: TurnEngineLoadedInfo
        do {
            info = try await engine.load(config)
        } catch {
            clearLoadedState()
            onEvent?(.specialistRuntimeUpdated(nil))
            throw AdapterError.commandRejected(error.localizedDescription)
        }

        loadedProfile = profile
        loadedLocation = location
        loadedFootprint = Self.mapFootprint(info.footprint, profileID: profile.id, hasVision: info.hasVision)
        lastLESActive = info.lesActive
        lastMoeSlotBank = info.moeSlotBank > 0 ? Int(info.moeSlotBank) : nil
        lastParkedExpertMemory = nil
        lastFootprintBytes = info.physFootprintBytes
        lastFootprintBeforeParkBytes = nil
        lastFootprintAfterParkBytes = nil

        onEvent?(.bundleReady(modelName: profile.displayName, helperFootprintBytes: nil))
        emitSpecialistTelemetry()
    }

    private func finishTurnSuccess(
        turn: ActiveTurnContext,
        result: TurnGenerationResult,
        footprintBeforePark: UInt64?
    ) {
        if activeTurn?.messageID == turn.messageID {
            activeTurn = nil
        }

        lastFootprintBeforeParkBytes = footprintBeforePark
        lastFootprintAfterParkBytes = result.footprintBytes
        lastParkedExpertMemory = result.parkedExpertMemory
        if let current = result.footprintBytes {
            lastFootprintBytes = current
        }
        emitSpecialistTelemetry()

        let measuredParts = [result.prefillMs, result.visionEncodeMs, result.decodeMs].compactMap { $0 }
        let measuredDurationMs: Double? = measuredParts.isEmpty ? nil : measuredParts.reduce(0, +)
        let lowConfidenceSpans = result.lowConfidenceOCRNumericSpans

        let stepDetail: String? = {
            guard turn.recordOCRConfidence, !lowConfidenceSpans.isEmpty else { return nil }
            let preview = lowConfidenceSpans.prefix(3).map { span in
                String(format: "%@ (%.0f%%)", span.text, span.minProb * 100)
            }.joined(separator: "、")
            return AppLS("发现 \(lowConfidenceSpans.count) 处低把握数值建议核对：\(preview)")
        }()

        let readiness: SpecialistReadinessState = result.cancelled ? .cancelled : .completed
        let compactName = Self.compactName(for: turn.specialist)
        let finalStep = SpecialistDispatchStep(
            id: turn.stepID,
            modelID: turn.specialist.id,
            modelDisplayName: compactName,
            actionSummary: SpecialistDispatchStep.makeSummary(
                modelDisplayName: compactName,
                taskDescription: turn.taskDescription,
                readiness: readiness
            ),
            detail: stepDetail,
            readiness: readiness,
            durationMs: measuredDurationMs,
            iconName: turn.specialist.family.symbolName,
            startedAt: turn.startedAt,
            completedAt: .now
        )
        onEvent?(.specialistDispatchUpdated(messageID: turn.messageID, step: finalStep))

        if !result.cancelled, turn.recordOCRConfidence, !lowConfidenceSpans.isEmpty {
            let detail = lowConfidenceSpans.prefix(5).map {
                String(format: AppLS("%@（置信度 %.0f%%）"), $0.text, $0.minProb * 100)
            }.joined(separator: "；")
            let traceItem = ActionTraceItem(
                kind: .specialistDispatch,
                iconName: "exclamationmark.triangle",
                label: AppLS("MiniCPM-OCR 低把握数值核对"),
                detail: detail,
                modelID: turn.specialist.id,
                readiness: .completed,
                durationMs: measuredDurationMs
            )
            onEvent?(.actionTraceAppended(messageID: turn.messageID, item: traceItem))
        }

        let metrics = TurnMetrics(
            prefillMs: result.prefillMs,
            visionEncodeMs: result.visionEncodeMs,
            decodeMs: result.decodeMs,
            ttftMs: result.ttftMs,
            tokensPerSec: result.tokensPerSec,
            outputTokens: Int(result.outputTokens),
            peakMemoryBytes: result.peakFootprintBytes
        )
        onEvent?(.turnCompleted(messageID: turn.messageID, metrics: metrics, footprintBytes: nil))
    }

    private func finishTurnFailure(turn: ActiveTurnContext, reason: String) {
        if activeTurn?.messageID == turn.messageID {
            activeTurn = nil
        }
        let compactName = Self.compactName(for: turn.specialist)
        let step = SpecialistDispatchStep(
            id: turn.stepID,
            modelID: turn.specialist.id,
            modelDisplayName: compactName,
            actionSummary: SpecialistDispatchStep.makeSummary(
                modelDisplayName: compactName,
                taskDescription: turn.taskDescription,
                readiness: .failed
            ),
            detail: RuntimeCopy.faultReason(reason),
            readiness: .failed,
            iconName: turn.specialist.family.symbolName,
            startedAt: turn.startedAt,
            completedAt: .now
        )
        onEvent?(.specialistDispatchUpdated(messageID: turn.messageID, step: step))
        onEvent?(.turnCompleted(messageID: turn.messageID, metrics: TurnMetrics(), footprintBytes: nil))
        onEvent?(.commandRejected(op: "generate_turn", reason: reason))
    }

    private func clearLoadedState() {
        loadedProfile = nil
        loadedLocation = nil
        loadedFootprint = nil
        lastFootprintBytes = nil
        lastFootprintBeforeParkBytes = nil
        lastFootprintAfterParkBytes = nil
        lastLESActive = false
        lastMoeSlotBank = nil
        lastParkedExpertMemory = nil
    }

    private func emitSpecialistTelemetry() {
        guard let profile = loadedProfile else { return }
        onEvent?(.specialistRuntimeUpdated(SpecialistRuntimeTelemetry(
            modelID: profile.id,
            modelName: profile.displayName,
            lesActive: lastLESActive,
            moeSlotBank: lastMoeSlotBank,
            parkedExpertMemory: lastParkedExpertMemory,
            footprintBeforeParkBytes: lastFootprintBeforeParkBytes,
            footprintAfterParkBytes: lastFootprintAfterParkBytes
        )))
    }

    public static func compactName(for profile: ModelProfile) -> String {
        switch profile.id {
        case ModelCatalog.vision35B.id, ModelCatalog.vision1B.id: "MiniCPM-V 4.7"
        case ModelCatalog.ocr10.id: "MiniCPM-OCR"
        case ModelCatalog.text15B.id: "MiniCPM5"
        default: profile.displayName
        }
    }

    public static func profileForMain(_ filename: String) -> ModelProfile? {
        let normalized = GGUFModelInspector.normalizeFilenameForMatch(filename)
        guard normalized.hasSuffix(".gguf"), !normalized.contains("/") else { return nil }
        if normalized.hasPrefix("minicpm5-15b-a2.5b-") { return ModelCatalog.text15B }
        if normalized.hasPrefix("minicpm-ocr-1.0-") { return ModelCatalog.ocr10 }
        if normalized.hasPrefix("minicpm-v-4.7-35b-") { return ModelCatalog.vision35B }
        if normalized.hasPrefix("minicpm-v-4.7-1b-") { return ModelCatalog.vision1B }
        return nil
    }

    private static func requireProfile(_ filename: String) throws -> ModelProfile {
        guard let profile = profileForMain(filename) else {
            throw AdapterError.invalidModelDirectory(AppLS("无法识别或暂不支持此专才模型，请选择受支持的主模型文件。"))
        }
        return profile
    }
}
