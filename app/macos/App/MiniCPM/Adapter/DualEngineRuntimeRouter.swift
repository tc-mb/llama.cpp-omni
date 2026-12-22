import Foundation
import OSLog
import SidelampDuplexCore
import SidelampMacMedia

public enum LocalModelImportValidation: Sendable, Equatable {
    case omni(directoryURL: URL, validation: OmniModelDirectoryValidation)
    case specialist(LlamaTurnBasedAdapter.TurnBasedModelValidation)
}

/// App-layer runtime contract for validating and importing local Omni and turn-based specialist
/// model directories/files without coupling `MacDesktopActions` to concrete adapter types.
@MainActor
public protocol ModelImportRuntime: AssistantRuntime {
    func validateOmniModelDirectory(_ url: URL) throws -> OmniModelDirectoryValidation
    func validateLocalModelImport(_ url: URL) throws -> LocalModelImportValidation
    func validateLocalModelImport(_ url: URL, expectedProfile: ModelProfile?) throws -> LocalModelImportValidation
    func stageOmniBundleOverride(_ request: BundleLoadRequest?)
    func registeredSpecialistWeights(forProfileID profileID: String) -> LlamaTurnBasedAdapter.SpecialistWeightLocation?
    func registerSpecialistWeights(_ validation: LlamaTurnBasedAdapter.TurnBasedModelValidation)
    func restoreSpecialistWeights(_ location: LlamaTurnBasedAdapter.SpecialistWeightLocation?, forProfileID profileID: String)
    func unregisterSpecialistWeights(forProfileID profileID: String)
    func resolveSpecialistWeights(for profile: ModelProfile) -> LlamaTurnBasedAdapter.SpecialistWeightLocation?
    func hasResolvableSpecialistWeights(for profile: ModelProfile) -> Bool
    func resolvedFootprint(for profile: ModelProfile) -> ResolvedModelFootprint?
}

public extension ModelImportRuntime {
    func validateOmniModelDirectory(_ url: URL) throws -> OmniModelDirectoryValidation {
        try OmniDuplexAdapter.validateOmniDirectory(url)
    }

    func validateLocalModelImport(_ url: URL) throws -> LocalModelImportValidation {
        .omni(directoryURL: url.standardizedFileURL, validation: try validateOmniModelDirectory(url))
    }

    func validateLocalModelImport(_ url: URL, expectedProfile: ModelProfile?) throws -> LocalModelImportValidation {
        try validateLocalModelImport(url)
    }

    func stageOmniBundleOverride(_ request: BundleLoadRequest?) {
        request?.directoryURL.stopAccessingSecurityScopedResource()
    }

    func registeredSpecialistWeights(forProfileID profileID: String) -> LlamaTurnBasedAdapter.SpecialistWeightLocation? { nil }
    func registerSpecialistWeights(_ validation: LlamaTurnBasedAdapter.TurnBasedModelValidation) {}
    func restoreSpecialistWeights(_ location: LlamaTurnBasedAdapter.SpecialistWeightLocation?, forProfileID profileID: String) {}
    func unregisterSpecialistWeights(forProfileID profileID: String) {}
    func resolveSpecialistWeights(for profile: ModelProfile) -> LlamaTurnBasedAdapter.SpecialistWeightLocation? { nil }
    func hasResolvableSpecialistWeights(for profile: ModelProfile) -> Bool { false }
    func resolvedFootprint(for profile: ModelProfile) -> ResolvedModelFootprint? { nil }
}

extension OmniDuplexAdapter: ModelImportRuntime {
    public func resolvedFootprint(for profile: ModelProfile) -> ResolvedModelFootprint? {
        profile.id == ModelCatalog.omni5.id ? resolvedFootprint : nil
    }
}

extension LlamaTurnBasedAdapter: ModelImportRuntime {
    public func validateLocalModelImport(_ url: URL) throws -> LocalModelImportValidation {
        .specialist(try Self.validateImportURL(url))
    }

    public func validateLocalModelImport(_ url: URL, expectedProfile: ModelProfile?) throws -> LocalModelImportValidation {
        let specialist = try Self.validateImportURL(url)
        if let expectedProfile, expectedProfile.family != .omniDuplex, specialist.profile.id != expectedProfile.id {
            throw AdapterError.invalidModelDirectory(
                AppLS("所选内容与 \(expectedProfile.displayName) 不匹配，请选择对应的模型目录或文件。")
            )
        }
        return .specialist(specialist)
    }

    public func registeredSpecialistWeights(forProfileID profileID: String) -> SpecialistWeightLocation? {
        registeredWeightLocation(forProfileID: profileID)
    }

    public func registerSpecialistWeights(_ validation: TurnBasedModelValidation) {
        registerWeights(validation.location, forProfileID: validation.profile.id)
    }

    public func restoreSpecialistWeights(_ location: SpecialistWeightLocation?, forProfileID profileID: String) {
        if let location {
            registerWeights(location, forProfileID: profileID)
        } else {
            unregisterWeights(forProfileID: profileID)
        }
    }

    public func unregisterSpecialistWeights(forProfileID profileID: String) {
        unregisterWeights(forProfileID: profileID)
    }

    public func resolveSpecialistWeights(for profile: ModelProfile) -> SpecialistWeightLocation? {
        resolveWeights(for: profile)
    }

    public func hasResolvableSpecialistWeights(for profile: ModelProfile) -> Bool {
        resolveWeights(for: profile) != nil
    }

    public func resolvedFootprint(for profile: ModelProfile) -> ResolvedModelFootprint? {
        resolvedFootprint(for: profile, at: nil, nCtx: nil)
    }
}

/// Routes in-process live O5 work to `OmniDuplexAdapter` and in-process specialist turns
/// to `LlamaTurnBasedAdapter`, enforcing unified memory co-residency & eviction invariants.
@MainActor
public final class DualEngineRuntimeRouter: ModelImportRuntime {
    public enum RouterError: LocalizedError, Equatable {
        case cannotEvictActiveOmniCall
        case specialistBlockedDuringActiveCall
        case coResidencyBudgetExceeded(specialist: String)

        public var errorDescription: String? {
            switch self {
            case .cannotEvictActiveOmniCall:
                AppLS("当前正在进行或暂停保留 MiniCPM-Omni-5 通话上下文，请先结束通话后再切换至需要卸载 O5 的模型。")
            case .specialistBlockedDuringActiveCall:
                AppLS("通话进行期间不支持并发运行专才模型，请先结束通话后再使用专才。")
            case .coResidencyBudgetExceeded(let specialist):
                AppLS("当前设备可用内存不足以在保留 MiniCPM-Omni-5 的同时共驻 \(specialist)，请通过模型切换器显式切换模型。")
            }
        }
    }

    public let supportsCoResidentSpecialists: Bool = true
    public let usesSeparateSpecialistProcess: Bool = false
    public let supportsReminders: Bool = false
    public let supportsDocumentAttachments: Bool = false
    public var o5LoadingPolicy: O5LoadingPolicy { omni.o5LoadingPolicy }
    public var runtimeProvenance: RuntimeProvenance { omni.runtimeProvenance }
    public var pairsStillWithAudio: Bool { omni.pairsStillWithAudio }
    public var supportsFiveTrack: Bool { omni.supportsFiveTrack }
    public var supportsTextOutput: Bool { omni.supportsTextOutput }

    let omni: OmniDuplexAdapter
    public let turnBased: LlamaTurnBasedAdapter
    public var deviceMemoryBytes: UInt64

    public var onEvent: (@MainActor (RuntimeEvent) -> Void)?
    public var omniBundleRequestProvider: (@MainActor () -> BundleLoadRequest?)?
    public var o5LoadOptionsProvider: (@MainActor () -> O5LoadOptions)?
    public var onSystemPressureChanged: (@MainActor (PressureLevel) -> Void)? {
        get { omni.onSystemPressureChanged }
        set { omni.onSystemPressureChanged = newValue }
    }

    /// Both O5 and turn-based specialists run in-process, so there is never a separate helper footprint.
    public var aggregatedFootprintBytes: UInt64? { nil }
    public var isOmniLoaded: Bool { omni.loadedRequest != nil }
    public var isSpecialistLoaded: Bool { turnBased.isModelLoaded }

    public var capabilities: Set<RuntimeCapability> {
        omni.capabilities.union(turnBased.capabilities)
    }

    private let log = Logger(subsystem: "dev.icebluesakura.sidelamp.macos", category: "DualEngineRuntimeRouter")
    private var pendingOmniImportOverride: BundleLoadRequest?
    private var activeProfile: ModelProfile = ModelCatalog.omni5
    private var lastLoadedSpecialistID: String?
    private var suppressingIntermediateTurnBasedUnload = false
    private var suppressingIntermediateOmniUnload = false
    private var suppressingBackgroundOmniReady = false
    private var isDispatchingCoResidentSpecialist = false

    init(
        omni: OmniDuplexAdapter = OmniDuplexAdapter(),
        turnBased: LlamaTurnBasedAdapter = LlamaTurnBasedAdapter(),
        deviceMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) {
        self.omni = omni
        self.turnBased = turnBased
        self.deviceMemoryBytes = deviceMemoryBytes
        self.lastLoadedSpecialistID = turnBased.loadedProfile?.id
        wireChildCallbacks()
    }

    // MARK: - ModelImportRuntime

    public func validateLocalModelImport(_ url: URL) throws -> LocalModelImportValidation {
        try validateLocalModelImport(url, expectedProfile: nil)
    }

    public func validateLocalModelImport(_ url: URL, expectedProfile: ModelProfile?) throws -> LocalModelImportValidation {
        guard url.isFileURL else { throw OmniDuplexAdapter.AdapterError.invalidModelDirectory(AppLS("请选择本机模型。")) }
        let file = try url.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey])
        let isFile = file.isRegularFile == true
        let directory = (isFile ? url.deletingLastPathComponent() : url).standardizedFileURL
        let isOmni: Bool
        if isFile {
            isOmni = OmniDuplexAdapter.isOmniFilename(url.lastPathComponent)
        } else {
            let names = try FileManager.default.contentsOfDirectory(atPath: directory.path)
            isOmni = names.contains(where: OmniDuplexAdapter.isOmniFilename)
        }
        if expectedProfile?.id == ModelCatalog.omni5.id {
            if !isOmni, !isFile, let child = Self.firstOmniChildDirectoryName(in: directory) {
                throw OmniDuplexAdapter.AdapterError.invalidModelDirectory(
                    AppLS("所选目录是模型总目录，请进入具体的模型文件夹（例如 \(child)）后再导入。")
                )
            }
            let validation = try validateOmniModelDirectory(directory)
            guard !isFile || validation.modelFilename == url.lastPathComponent else {
                throw OmniDuplexAdapter.AdapterError.invalidModelDirectory(AppLS("请选择匹配的主模型文件。"))
            }
            return .omni(directoryURL: directory, validation: validation)
        }
        if isOmni {
            let validation = try validateOmniModelDirectory(directory)
            guard !isFile || validation.modelFilename == url.lastPathComponent else {
                throw OmniDuplexAdapter.AdapterError.invalidModelDirectory(AppLS("请选择匹配的主模型文件。"))
            }
            return .omni(directoryURL: directory, validation: validation)
        }
        if !isFile, expectedProfile == nil, let child = Self.firstOmniChildDirectoryName(in: directory) {
            throw OmniDuplexAdapter.AdapterError.invalidModelDirectory(
                AppLS("所选目录是模型总目录，请进入具体的模型文件夹（例如 \(child)）后再导入。")
            )
        }
        let specialist = try LlamaTurnBasedAdapter.validateImportURL(url)
        if let expectedProfile, expectedProfile.family != .omniDuplex, specialist.profile.id != expectedProfile.id {
            throw LlamaTurnBasedAdapter.AdapterError.invalidModelDirectory(
                AppLS("所选内容与 \(expectedProfile.displayName) 不匹配，请选择对应的模型目录或文件。")
            )
        }
        return .specialist(specialist)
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

    public func stageOmniBundleOverride(_ request: BundleLoadRequest?) {
        if let previous = pendingOmniImportOverride {
            previous.directoryURL.stopAccessingSecurityScopedResource()
        }
        pendingOmniImportOverride = request
    }

    public func registeredSpecialistWeights(forProfileID profileID: String) -> LlamaTurnBasedAdapter.SpecialistWeightLocation? {
        turnBased.registeredWeightLocation(forProfileID: profileID)
    }

    public func registerSpecialistWeights(_ validation: LlamaTurnBasedAdapter.TurnBasedModelValidation) {
        turnBased.registerWeights(validation.location, forProfileID: validation.profile.id)
    }

    public func restoreSpecialistWeights(
        _ location: LlamaTurnBasedAdapter.SpecialistWeightLocation?,
        forProfileID profileID: String
    ) {
        if let location {
            turnBased.registerWeights(location, forProfileID: profileID)
        } else {
            turnBased.unregisterWeights(forProfileID: profileID)
        }
    }

    public func unregisterSpecialistWeights(forProfileID profileID: String) {
        turnBased.unregisterWeights(forProfileID: profileID)
    }

    public func resolveSpecialistWeights(for profile: ModelProfile) -> LlamaTurnBasedAdapter.SpecialistWeightLocation? {
        guard profile.family != .omniDuplex else { return nil }
        return turnBased.resolveWeights(for: profile)
    }

    public func hasResolvableSpecialistWeights(for profile: ModelProfile) -> Bool {
        resolveSpecialistWeights(for: profile) != nil
    }

    public func resolvedFootprint(for profile: ModelProfile) -> ResolvedModelFootprint? {
        if profile.id == ModelCatalog.omni5.id {
            if let loaded = omni.resolvedFootprint { return loaded }
            if let candidate = omniBundleRequestProvider?() {
                defer { candidate.directoryURL.stopAccessingSecurityScopedResource() }
                let options = o5LoadOptionsProvider?() ?? candidate.o5Options
                return OmniDuplexAdapter.inspectDirectory(
                    candidate.directoryURL,
                    options: options,
                    enableVision: candidate.enableVision
                )?.footprint
            }
            return nil
        }
        return turnBased.resolvedFootprint(for: profile, at: nil, nCtx: nil, deviceMemoryBytes: deviceMemoryBytes)
    }

    // MARK: - Co-Residency Memory Assessment

    public func assessCoResidency(
        omniRequest: BundleLoadRequest? = nil,
        specialist: ModelProfile,
        specialistNCtx: Int? = nil
    ) -> MemoryFitAssessment {
        let omniNCtx = omniRequest?.params.nCtx ?? omni.loadedRequest?.params.nCtx ?? 4096
        let omniFootprint: ResolvedModelFootprint? = {
            if let omniRequest {
                let options = o5LoadOptionsProvider?() ?? omniRequest.o5Options
                return OmniDuplexAdapter.inspectDirectory(
                    omniRequest.directoryURL,
                    options: options,
                    enableVision: omniRequest.enableVision
                )?.footprint ?? omni.resolvedFootprint
            }
            return resolvedFootprint(for: ModelCatalog.omni5)
        }()
        let specNCtx = min(specialistNCtx ?? turnBased.tuningParamsProvider?().nCtx ?? 8192, specialist.contextLengthMax)
        let specFootprint = turnBased.resolvedFootprint(
            for: specialist,
            at: nil,
            nCtx: specNCtx,
            deviceMemoryBytes: deviceMemoryBytes
        )
        return UnifiedMemoryEstimator.assessCoResidency(
            entries: [
                (profile: ModelCatalog.omni5, nCtx: omniNCtx, footprint: omniFootprint),
                (profile: specialist, nCtx: specNCtx, footprint: specFootprint),
            ],
            deviceMemoryBytes: deviceMemoryBytes
        )
    }

    // MARK: - AssistantRuntime Routing

    private func preparedOmniRequest(_ request: BundleLoadRequest) -> BundleLoadRequest {
        var resolved = request
        if let provider = o5LoadOptionsProvider {
            resolved.o5Options = provider()
        }
        return resolved
    }

    private func reuseOmni(_ request: BundleLoadRequest?) -> Bool {
        guard let loaded = omni.loadedRequest else { return false }
        if let request {
            guard omni.matchesLoadedConfiguration(request) else { return false }
            request.directoryURL.stopAccessingSecurityScopedResource()
        }
        activeProfile = ModelCatalog.omni5
        onEvent?(.bundleReady(modelName: loaded.modelFilename, helperFootprintBytes: nil))
        return true
    }

    private func evictIdleSpecialistIfNeededForOmni(_ omniRequest: BundleLoadRequest) async throws {
        guard let loadedSpecialist = turnBased.loadedProfile else { return }
        let assessment = assessCoResidency(omniRequest: omniRequest, specialist: loadedSpecialist)
        guard assessment.level == .modelTooLarge else { return }
        log.info("Evicting idle specialist \(loadedSpecialist.id, privacy: .public) before loading O5 (co-residency over budget)")
        suppressingIntermediateTurnBasedUnload = true
        defer { suppressingIntermediateTurnBasedUnload = false }
        try await turnBased.unloadBundle()
        lastLoadedSpecialistID = nil
        onEvent?(.residentModelReleased(id: loadedSpecialist.id))
    }

    private func evictIdleOmniIfNeededForSpecialist(_ specialist: ModelProfile) async throws {
        guard isOmniLoaded else { return }
        let assessment = assessCoResidency(specialist: specialist)
        guard assessment.level == .modelTooLarge else { return }
        guard !omni.isSessionActiveOrPaused else {
            throw RouterError.cannotEvictActiveOmniCall
        }
        log.info("Evicting idle O5 before loading specialist \(specialist.id, privacy: .public) (co-residency over budget)")
        suppressingIntermediateOmniUnload = true
        defer { suppressingIntermediateOmniUnload = false }
        try await omni.unloadBundle()
    }

    public func loadBundle(_ request: BundleLoadRequest) async throws {
        if OmniDuplexAdapter.isOmniFilename(request.modelFilename) {
            let prepared = preparedOmniRequest(request)
            if reuseOmni(prepared) { return }

            await turnBased.cancelTurnGeneration()
            do {
                try await evictIdleSpecialistIfNeededForOmni(prepared)
            } catch {
                prepared.directoryURL.stopAccessingSecurityScopedResource()
                throw error
            }

            if isOmniLoaded {
                suppressingIntermediateOmniUnload = true
                defer { suppressingIntermediateOmniUnload = false }
                do { try await omni.unloadBundle() } catch {
                    prepared.directoryURL.stopAccessingSecurityScopedResource()
                    throw error
                }
            }
            try await omni.loadBundle(prepared)
            activeProfile = ModelCatalog.omni5
        } else {
            await turnBased.cancelTurnGeneration()
            if let profile = LlamaTurnBasedAdapter.profileForMain(request.modelFilename) {
                do {
                    try await evictIdleOmniIfNeededForSpecialist(profile)
                } catch {
                    request.directoryURL.stopAccessingSecurityScopedResource()
                    throw error
                }
            }
            try await turnBased.loadBundle(request)
            if let profile = turnBased.loadedProfile {
                if !suppressingIntermediateTurnBasedUnload,
                   let prev = lastLoadedSpecialistID, prev != profile.id {
                    lastLoadedSpecialistID = profile.id
                    onEvent?(.residentModelReleased(id: prev))
                } else {
                    lastLoadedSpecialistID = profile.id
                }
                activeProfile = profile
            }
        }
    }

    public func reloadResidentOmniPreservingActive(_ request: BundleLoadRequest) async throws {
        let prepared = preparedOmniRequest(request)
        if omni.matchesLoadedConfiguration(prepared) {
            prepared.directoryURL.stopAccessingSecurityScopedResource()
            return
        }
        if isOmniLoaded {
            suppressingIntermediateOmniUnload = true
            defer { suppressingIntermediateOmniUnload = false }
            do { try await omni.unloadBundle() } catch {
                prepared.directoryURL.stopAccessingSecurityScopedResource()
                throw error
            }
        }
        suppressingBackgroundOmniReady = true
        defer { suppressingBackgroundOmniReady = false }
        try await omni.loadBundle(prepared)
    }

    public func unloadBundle() async throws {
        await turnBased.cancelTurnGeneration()

        let hadOmni = isOmniLoaded
        let hadTurnBased = turnBased.isModelLoaded

        if hadOmni && hadTurnBased {
            suppressingIntermediateTurnBasedUnload = true
            defer { suppressingIntermediateTurnBasedUnload = false }
            do {
                try await turnBased.unloadBundle()
                lastLoadedSpecialistID = nil
            } catch {
                if !turnBased.isModelLoaded {
                    lastLoadedSpecialistID = nil
                }
                log.error("TurnBased unload failed during dual-engine unload: \(error.localizedDescription, privacy: .public)")
            }
            try await omni.unloadBundle()
        } else if hadOmni {
            try await omni.unloadBundle()
        } else if hadTurnBased {
            suppressingIntermediateTurnBasedUnload = true
            defer { suppressingIntermediateTurnBasedUnload = false }
            do {
                try await turnBased.unloadBundle()
                lastLoadedSpecialistID = nil
                onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
            } catch {
                if !turnBased.isModelLoaded {
                    lastLoadedSpecialistID = nil
                    onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
                }
                throw error
            }
        } else {
            onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
        }
    }

    public func startLiveSession(_ request: SessionStartRequest) async throws {
        // Ensure no background specialist generation is active when entering a live O5 call.
        await turnBased.cancelTurnGeneration()
        try await omni.startLiveSession(request)
    }

    public func configureLiveSession(_ config: LiveSessionSystemConfig) async throws {
        try await omni.configureLiveSession(config)
    }

    public func pushInputEvent(_ event: LiveInputEvent) async throws {
        try await omni.pushInputEvent(event)
    }

    public func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool) async throws {
        try await omni.pushAudioUnit(pcm16k, imageJPEG: imageJPEG, forceListen: forceListen)
    }

    public func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool, options: LiveUnitOptions) async throws {
        try await omni.pushAudioUnit(pcm16k, imageJPEG: imageJPEG, forceListen: forceListen, options: options)
    }

    public func pushMediaUnit(
        pcm16k: Data?,
        imageJPEG: Data?,
        maxSliceNums: Int,
        userText: String?,
        forceListen: Bool
    ) async throws {
        try await omni.pushMediaUnit(
            pcm16k: pcm16k,
            imageJPEG: imageJPEG,
            maxSliceNums: maxSliceNums,
            userText: userText,
            forceListen: forceListen
        )
    }

    public func pushMediaUnit(
        pcm16k: Data?,
        imageJPEG: Data?,
        maxSliceNums: Int,
        userText: String?,
        forceListen: Bool,
        options: LiveUnitOptions
    ) async throws {
        try await omni.pushMediaUnit(
            pcm16k: pcm16k,
            imageJPEG: imageJPEG,
            maxSliceNums: maxSliceNums,
            userText: userText,
            forceListen: forceListen,
            options: options
        )
    }

    public func setVoice(_ profile: VoiceProfileRequest) async throws {
        try await omni.setVoice(profile)
    }

    public func interrupt() async throws {
        try await omni.interrupt()
    }

    public func setForceListen(_ enabled: Bool) async throws {
        try await omni.setForceListen(enabled)
    }

    public func updateLiveParams(listenProbScale: Double) async throws {
        try await omni.updateLiveParams(listenProbScale: listenProbScale)
    }

    public func suspend() async throws {
        try await omni.suspend()
    }

    public func resume() async throws {
        try await omni.resume()
    }

    public func finish() async throws {
        try await omni.finish()
    }

    public func abortAndTerminate() async {
        stageOmniBundleOverride(nil)
        await turnBased.abortAndTerminate()
        await omni.abortAndTerminate()
    }

    public func ackPlayback(unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64) async throws {
        try await omni.ackPlayback(unitSeq: unitSeq, epoch: epoch, playedFrames: playedFrames)
    }

    public func ackText(unitSeq: UInt64, epoch: UInt64) async throws {
        try await omni.ackText(unitSeq: unitSeq, epoch: epoch)
    }

    public func setVisionEnabled(_ enabled: Bool) async throws {
        try await omni.setVisionEnabled(enabled)
    }

    public func setVisionTier(_ tier: VisionTier, stride: Int?) async throws {
        try await omni.setVisionTier(tier, stride: stride)
    }

    public func setVisionPolicy(_ policy: VisionPolicyConfig) async throws {
        try await omni.setVisionPolicy(policy)
    }

    public func setPressure(_ level: PressureLevel) async throws {
        try await omni.setPressure(level)
        try await turnBased.setPressure(level)
    }

    public func selectModelProfile(_ profile: ModelProfile) async throws {
        // I4 drain fence before switching active profile.
        await turnBased.cancelTurnGeneration()

        if profile.family == .omniDuplex {
            guard profile.id == ModelCatalog.omni5.id else { throw StoreActionRejection.invalidState }
            let stagedOverride = pendingOmniImportOverride
            pendingOmniImportOverride = nil

            if stagedOverride == nil, reuseOmni(nil) { return }

            let request: BundleLoadRequest
            if let stagedOverride {
                request = stagedOverride
            } else if let resolved = omniBundleRequestProvider?() {
                request = resolved
            } else {
                throw OmniDuplexAdapter.AdapterError.invalidModelDirectory(
                    AppLS("请先导入完整的 MiniCPM-Omni-5 模型目录。")
                )
            }

            try await loadBundle(request)
            return
        }

        // Manual switch to a specialist: if already loaded, reuse; otherwise check co-residency budget
        // and evict idle O5 when over budget (refusing if O5 has an active/paused call).
        if turnBased.loadedProfile?.id == profile.id, turnBased.isModelLoaded {
            activeProfile = profile
            onEvent?(.bundleReady(modelName: profile.displayName, helperFootprintBytes: nil))
            return
        }

        try await evictIdleOmniIfNeededForSpecialist(profile)
        try await turnBased.selectModelProfile(profile)
        if !suppressingIntermediateTurnBasedUnload,
           let prev = lastLoadedSpecialistID, prev != profile.id {
            lastLoadedSpecialistID = profile.id
            onEvent?(.residentModelReleased(id: prev))
        } else {
            lastLoadedSpecialistID = profile.id
        }
        activeProfile = profile
    }

    public func sendTurnMessage(_ request: TurnMessageRequest) async throws {
        if let profile = ModelCatalog.all.first(where: { $0.id == request.modelID }), profile.family != .omniDuplex {
            try await dispatchSpecialistTurn(request, specialist: profile)
            return
        }
        if activeProfile.family != .omniDuplex {
            try await dispatchSpecialistTurn(request, specialist: activeProfile)
            return
        }
        guard let specialist = selectCoResidentSpecialist(for: request) else {
            throw StoreActionRejection.capabilityUnavailable(
                request.attachments.isEmpty ? .turnBasedText : .turnBasedVisionDocs
            )
        }
        try await dispatchSpecialistTurn(request, specialist: specialist)
    }

    internal func selectCoResidentSpecialist(for request: TurnMessageRequest) -> ModelProfile? {
        if !request.attachments.isEmpty {
            if let loaded = turnBased.loadedProfile, loaded.capabilities.contains(.turnBasedVisionDocs) {
                return loaded
            }
            let lower = request.prompt.lowercased()
            let wantsOCR = lower.contains("ocr")
                || request.prompt.contains("表格")
                || request.prompt.contains("票据")
                || request.prompt.contains("发票")
                || request.prompt.contains("扫描")
                || request.prompt.contains("公式")
                || request.prompt.contains("提取文字")
            let candidates = wantsOCR
                ? [ModelCatalog.ocr10, ModelCatalog.vision35B, ModelCatalog.vision1B]
                : [ModelCatalog.vision35B, ModelCatalog.vision1B, ModelCatalog.ocr10]
            return candidates.first(where: { turnBased.resolveWeights(for: $0) != nil })
        }

        if let loaded = turnBased.loadedProfile, loaded.capabilities.contains(.turnBasedText) {
            return loaded
        }
        let candidates = [ModelCatalog.text15B, ModelCatalog.vision35B, ModelCatalog.vision1B, ModelCatalog.ocr10]
        return candidates.first(where: { turnBased.resolveWeights(for: $0) != nil })
    }

    public func dispatchSpecialistTurn(_ request: TurnMessageRequest, specialist: ModelProfile) async throws {
        guard specialist.family != .omniDuplex else {
            throw StoreActionRejection.capabilityUnavailable(.turnBasedText)
        }
        // Invariant: NEVER run specialist turns concurrently during an active O5 call,
        // and NEVER silently evict O5 during background specialist dispatch.
        if omni.isSessionActiveOrPaused {
            throw RouterError.specialistBlockedDuringActiveCall
        }
        if isOmniLoaded, turnBased.loadedProfile?.id != specialist.id {
            let assessment = assessCoResidency(specialist: specialist, specialistNCtx: request.nCtx)
            if assessment.level == .modelTooLarge {
                throw RouterError.coResidencyBudgetExceeded(specialist: specialist.displayName)
            }
        }
        if turnBased.isGenerating {
            await turnBased.cancelTurnGeneration()
        }
        let preserveOmniDisplay = isOmniLoaded && activeProfile.family == .omniDuplex
        isDispatchingCoResidentSpecialist = preserveOmniDisplay
        defer { isDispatchingCoResidentSpecialist = false }
        try await turnBased.dispatchSpecialistTurn(request, specialist: specialist)
    }

    public func cancelTurnGeneration() async {
        await turnBased.cancelTurnGeneration()
    }

    // MARK: - Child Event Aggregation

    private func wireChildCallbacks() {
        omni.onEvent = { [weak self] event in
            self?.handleOmniEvent(event)
        }
        turnBased.onEvent = { [weak self] event in
            self?.handleTurnBasedEvent(event)
        }
    }

    private func handleOmniEvent(_ event: RuntimeEvent) {
        switch event {
        case .bundleReady(let name, _):
            if !suppressingBackgroundOmniReady {
                onEvent?(.bundleReady(modelName: name, helperFootprintBytes: nil))
            }
        case .bundleUnloaded:
            if suppressingIntermediateOmniUnload {
                onEvent?(.residentModelReleased(id: ModelCatalog.omni5.id))
            } else if !turnBased.isModelLoaded {
                onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
            } else {
                onEvent?(.residentModelReleased(id: ModelCatalog.omni5.id))
            }
        case .sessionReady(let id, let kv, _, let epoch):
            onEvent?(.sessionReady(sessionID: id, kv: kv, helperFootprintBytes: nil, epoch: epoch))
        case .visionState(let state, _):
            onEvent?(.visionState(state, footprintBytes: nil))
        case .voiceState(let state, _):
            onEvent?(.voiceState(state, footprintBytes: nil))
        case .resumed(let kv, _, let epoch):
            onEvent?(.resumed(kv: kv, helperFootprintBytes: nil, epoch: epoch))
        case .unitMetrics(let metrics, _, let seq, let epoch):
            onEvent?(.unitMetrics(metrics, helperFootprintBytes: nil, unitSeq: seq, epoch: epoch))
        case .closed(let id, let summary, _):
            onEvent?(.closed(sessionID: id, summary: summary, helperFootprintBytes: nil))
        default:
            onEvent?(event)
        }
    }

    private func handleTurnBasedEvent(_ event: RuntimeEvent) {
        switch event {
        case .bundleLoading(let stage, let progress):
            if !isOmniLoaded {
                onEvent?(.bundleLoading(stage: stage, progress: progress))
            }
        case .bundleReady(let name, _):
            if let nextID = turnBased.loadedProfile?.id {
                let prev = lastLoadedSpecialistID
                lastLoadedSpecialistID = nextID
                if !suppressingIntermediateTurnBasedUnload, let prev, prev != nextID {
                    onEvent?(.residentModelReleased(id: prev))
                }
            }
            if !(isDispatchingCoResidentSpecialist && isOmniLoaded) {
                onEvent?(.bundleReady(modelName: name, helperFootprintBytes: nil))
            }
        case .bundleUnloaded:
            if !suppressingIntermediateTurnBasedUnload {
                let releasedID = lastLoadedSpecialistID ?? turnBased.loadedProfile?.id
                lastLoadedSpecialistID = nil
                onEvent?(.specialistRuntimeUpdated(nil))
                if !isOmniLoaded {
                    onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
                } else if let prev = releasedID {
                    onEvent?(.residentModelReleased(id: prev))
                }
            }
        case .turnCompleted(let messageID, let metrics, _):
            onEvent?(.turnCompleted(messageID: messageID, metrics: metrics, footprintBytes: nil))
        case .faulted(let quarantined, let reason):
            let releasedID = lastLoadedSpecialistID ?? turnBased.loadedProfile?.id
            lastLoadedSpecialistID = nil
            onEvent?(.specialistRuntimeUpdated(nil))
            if isOmniLoaded {
                if !suppressingIntermediateTurnBasedUnload, let prev = releasedID {
                    onEvent?(.residentModelReleased(id: prev))
                }
                onEvent?(.commandRejected(op: "specialist_engine", reason: reason))
            } else {
                onEvent?(.faulted(quarantined: quarantined, reason: reason))
            }
        case .specialistRuntimeUpdated(let telemetry):
            if let telemetry {
                let prev = lastLoadedSpecialistID
                lastLoadedSpecialistID = telemetry.modelID
                if !suppressingIntermediateTurnBasedUnload, let prev, prev != telemetry.modelID {
                    onEvent?(.residentModelReleased(id: prev))
                }
                onEvent?(.specialistRuntimeUpdated(telemetry))
            } else {
                let releasedID = lastLoadedSpecialistID ?? turnBased.loadedProfile?.id
                lastLoadedSpecialistID = nil
                if !suppressingIntermediateTurnBasedUnload, let prev = releasedID {
                    onEvent?(.residentModelReleased(id: prev))
                }
                onEvent?(.specialistRuntimeUpdated(nil))
            }
        case .turnTextDelta, .specialistDispatchUpdated, .actionTraceAppended, .commandRejected:
            onEvent?(event)
        default:
            break
        }
    }
}
