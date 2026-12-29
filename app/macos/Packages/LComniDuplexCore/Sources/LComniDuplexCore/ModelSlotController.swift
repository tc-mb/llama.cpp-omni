import Foundation
import Observation

@MainActor
@Observable
public final class ModelSlotController {
    public var offlineMode: Bool = false
    public var backupOn: Bool = false

    public internal(set) var bundleState: ModelBundleState = .unloaded
    public internal(set) var capabilities: CapabilityIntersection
    public let availableModels = ModelCatalog.all
    public internal(set) var selectedModel: ModelProfile
    public internal(set) var residentModelIDs: Set<String> = []
    /// Optional weight-resolved footprints keyed by `ModelProfile.id`, populated by adapters from GGUF metadata.
    public var resolvedFootprints: [String: ResolvedModelFootprint] = [:]
    public internal(set) var deviceMemoryBytes: UInt64

    public internal(set) var preset: RunPreset = .balanced
    public var params: DuplexTuningParams = .forPreset(.balanced)
    public internal(set) var pendingReloadRequired: Bool = false
    public internal(set) var voiceState: VoiceRuntimeState?
    public internal(set) var capabilityGapPrompt: CapabilityGapPrompt?

    // bundleReady may arrive before the async operation releases the composer gate.
    var modelOperationInProgress = false
    @ObservationIgnored var loadingProfileID: String?
    @ObservationIgnored var previousLoadedBundleState: ModelBundleState?

    public init(
        selectedModel: ModelProfile,
        capabilities: CapabilityIntersection,
        deviceMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) {
        self.selectedModel = selectedModel
        self.capabilities = capabilities
        self.deviceMemoryBytes = deviceMemoryBytes
    }

    public var isModelLoaded: Bool {
        if case .loaded = bundleState { true } else { false }
    }

    public var canReloadOrStartModel: Bool {
        if case .quarantined(_, let waiting) = bundleState, waiting {
            return false
        }
        return !modelOperationInProgress
    }

    public var privacyStatement: PrivacyStatement {
        let active = capabilities.effective
        return backupOn ? .onDeviceBackedUp(capabilities: active) : .onDevice(capabilities: active)
    }

    public func memoryFit(for profile: ModelProfile) -> MemoryFitAssessment {
        UnifiedMemoryEstimator.assess(
            profile: profile,
            nCtx: contextLength(for: profile),
            deviceMemoryBytes: deviceMemoryBytes,
            footprint: resolvedFootprints[profile.id]
        )
    }

    public var memoryBreakdown: UnifiedMemoryBreakdown {
        UnifiedMemoryEstimator.breakdown(
            profile: selectedModel,
            nCtx: contextLength(for: selectedModel),
            deviceMemoryBytes: deviceMemoryBytes,
            footprint: resolvedFootprints[selectedModel.id]
        )
    }

    public var effectiveContextLength: Int {
        contextLength(for: selectedModel)
    }

    public func contextLength(for profile: ModelProfile) -> Int {
        profile.id == ModelCatalog.omni5.id ? profile.contextLengthMax : params.nCtx
    }

    public func requireMemoryFit(for profile: ModelProfile) throws {
        let level = memoryFit(for: profile).level
        if level == .modelTooLarge || level == .contextTooLong {
            throw StoreActionRejection.insufficientMemory(level)
        }
    }

    public func makeCapabilityGap(
        _ missing: RuntimeCapability,
        attachment: TurnAttachment? = nil,
        wantsLiveStart: Bool = false,
        supportsDocumentAttachments: Bool = true
    ) -> CapabilityGapPrompt? {
        guard capabilities.engine.contains(missing), capabilities.platformVerified.contains(missing) else { return nil }
        let candidates = availableModels.filter { $0.capabilities.contains(missing) }
        let suggested = candidates.last { profile in
            switch memoryFit(for: profile).level {
            case .fits, .tight: true
            case .modelTooLarge, .contextTooLong: false
            }
        } ?? candidates.first
        guard let suggested else { return nil }
        let headline: String
        if wantsLiveStart {
            headline = CoreL10n.string("当前模型不支持实时语音。")
        } else if supportsDocumentAttachments {
            headline = CoreL10n.string("当前模型不支持图片或文档。")
        } else {
            headline = CoreL10n.string("当前模型不支持图片。")
        }
        return CapabilityGapPrompt(
            missingCapability: missing, currentModelName: selectedModel.displayName, suggestedModel: suggested,
            headline: headline,
            actionLabel: wantsLiveStart ? CoreL10n.string("切换并开始实时会话") : CoreL10n.string("切换模型并保留附件"),
            pendingAttachment: attachment, wantsLiveStart: wantsLiveStart
        )
    }

    public func applyPreset(_ next: RunPreset) {
        let updated = DuplexTuningParams.forPreset(next)
        let needsReload = updated.nCtx != params.nCtx || updated.nGpuLayers != params.nGpuLayers
        preset = next
        params = updated
        if needsReload, isModelLoaded {
            pendingReloadRequired = true
        }
    }

    public func restoreSavedTuning(preset: RunPreset, params: DuplexTuningParams) {
        self.preset = preset
        self.params = params
        self.pendingReloadRequired = false
    }

    public func updateContextLength(_ nCtx: Int) {
        guard params.nCtx != nCtx else { return }
        params.nCtx = nCtx
        if isModelLoaded {
            pendingReloadRequired = true
        }
    }
}
