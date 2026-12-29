import Darwin
import Foundation

// MARK: - Four-Axis Live State Model (docs/09-live-session.md)

public enum LiveLifecycle: String, Sendable, Equatable {
    case idle
    case connecting
    case active
    case paused
    case ended
}

public enum LiveTurnState: String, CaseIterable, Identifiable, Sendable, Equatable {
    case preparing
    case listening
    case userSpeaking
    /// 正在想…: the user finished speaking where a reply is expected, and the model has not started yet.
    case thinking
    case responding
    case writing
    case forceListen
    case overlap
    case paused
    case restarting
    /// 离开桌前: soft state from camera presence sensing (pauses proactive speech; auto-resumes, NOT an L2 hard brake).
    case away

    public var id: String { rawValue }

    public var allowsCapture: Bool {
        switch self {
        case .listening, .userSpeaking, .thinking, .responding, .writing, .forceListen, .overlap, .away: true
        case .preparing, .paused, .restarting: false
        }
    }
}

public enum LiveVisionChannel: String, CaseIterable, Identifiable, Sendable, Equatable {
    case off
    case previewOnly
    case screen
    case camera

    public var id: String { rawValue }

    public var isSendingFrames: Bool {
        switch self {
        case .screen, .camera: true
        case .off, .previewOnly: false
        }
    }
}

public enum VisionTier: String, CaseIterable, Identifiable, Codable, Sendable {
    case audioOnly = "audio_only", throttled, full
    public var id: String { rawValue }
}

public enum PressureLevel: String, CaseIterable, Identifiable, Codable, Sendable {
    case nominal, fair, serious, critical
    public var id: String { rawValue }
}

public enum VisionFrameStatus: String, Codable, Sendable {
    case encoded
    case skippedThrottled = "skipped_throttled"
    case skippedAudioOnly = "skipped_audio_only"
}

public enum VisionTransitionReason: String, Codable, Sendable {
    case user
    case speakThrottle = "speak_throttle", speakRestore = "speak_restore"
    case idleUnload = "idle_unload", idleReload = "idle_reload"
    case pressureFair = "pressure_fair", pressureSerious = "pressure_serious"
    case pressureCritical = "pressure_critical", pressureRecover = "pressure_recover"
}

public struct VisionPolicyConfig: Codable, Sendable, Equatable {
    public var autoThrottleWhileSpeaking: Bool
    public var throttledStride: Int
    public var idleUnloadUnits: UInt32

    public init(autoThrottleWhileSpeaking: Bool = true, throttledStride: Int = 3, idleUnloadUnits: UInt32 = 15) {
        self.autoThrottleWhileSpeaking = autoThrottleWhileSpeaking
        self.throttledStride = throttledStride
        self.idleUnloadUnits = idleUnloadUnits
    }
}

public struct VisionRuntimeState: Sendable, Equatable {
    public let visionLoaded: Bool
    public let effectiveTier: VisionTier
    public let effectiveStride: Int
    public let requestedTier: VisionTier?
    public let requestedStride: Int?
    public let pressure: PressureLevel?
    public let reason: VisionTransitionReason?
    public let pending: Bool

    public init(
        visionLoaded: Bool, effectiveTier: VisionTier, effectiveStride: Int,
        requestedTier: VisionTier? = nil, requestedStride: Int? = nil,
        pressure: PressureLevel? = nil, reason: VisionTransitionReason? = nil, pending: Bool = false
    ) {
        self.visionLoaded = visionLoaded
        self.effectiveTier = effectiveTier
        self.effectiveStride = effectiveStride
        self.requestedTier = requestedTier
        self.requestedStride = requestedStride
        self.pressure = pressure
        self.reason = reason
        self.pending = pending
    }
}

/// A local preview and the engine's report for the current unit are independent.
public struct L1VisionStatus: Sendable, Equatable {
    public let isPreviewActive: Bool
    public let isModelSeeingFrames: Bool
    public let effectiveTier: VisionTier
    public let requestedTier: VisionTier?
    public let visionLoaded: Bool
    public let pressure: PressureLevel?
    public let reason: VisionTransitionReason?

    public init(isPreviewActive: Bool, isSessionActive: Bool, vision: VisionRuntimeState, frameStatus: VisionFrameStatus?) {
        self.isPreviewActive = isPreviewActive
        self.isModelSeeingFrames = isSessionActive && vision.visionLoaded && vision.effectiveTier != .audioOnly
            && frameStatus == .encoded
        self.effectiveTier = vision.effectiveTier
        self.requestedTier = vision.requestedTier
        self.visionLoaded = vision.visionLoaded
        self.pressure = vision.pressure
        self.reason = vision.reason
    }
}

public struct VoiceProfileRequest: Sendable, Equatable {
    public let displayName: String
    public let referenceAudioURL: URL
    public let promptCacheURL: URL?
    public let promptBundleDirectoryURL: URL?

    public init(
        displayName: String, referenceAudioURL: URL, promptCacheURL: URL? = nil,
        promptBundleDirectoryURL: URL? = nil
    ) {
        self.displayName = displayName
        self.referenceAudioURL = referenceAudioURL
        self.promptCacheURL = promptCacheURL
        self.promptBundleDirectoryURL = promptBundleDirectoryURL
    }
}

public struct VoiceRuntimeState: Sendable, Equatable {
    public let displayName: String
    public let referenceAudioPath: String
    public let promptSource: String
    public let lastTransitionMs: Double?

    public init(displayName: String, referenceAudioPath: String, promptSource: String, lastTransitionMs: Double? = nil) {
        self.displayName = displayName
        self.referenceAudioPath = referenceAudioPath
        self.promptSource = promptSource
        self.lastTransitionMs = lastTransitionMs
    }
}

public enum LiveQualityTier: String, Sendable, Equatable {
    case normal
    case throttled
    case audioOnly
    case suspended
}

public enum LivePauseReason: String, Codable, Sendable, Equatable {
    case headphoneUnplugged
    case thermalCritical
    case lowBattery
    case idleTimeout
    case screenLocked
    case appInterrupted
    case userPaused
}

public enum TelemetrySource: String, Sendable, Equatable {
    case live
    case turn
}

// MARK: - Transcript, Waveform & Four-Layer Measurements

public struct WaveLevelSample: Codable, Sendable, Equatable {
    public let you: Double
    public let model: Double
    public let overlap: Bool
    public let frameTick: Bool

    public init(you: Double, model: Double, overlap: Bool = false, frameTick: Bool = false) {
        self.you = you
        self.model = model
        self.overlap = overlap
        self.frameTick = frameTick
    }
}

public struct LiveTranscriptEntry: Identifiable, Codable, Sendable, Equatable {
    public enum Kind: Codable, Sendable, Equatable {
        case model(text: String, interrupted: Bool)
        case userSpeech(text: String)
        case gap(reason: LivePauseReason, durationSeconds: Int)
        case userNote(label: String, text: String, hasSnapshot: Bool, snapshotAsset: MediaAssetRef? = nil)
        case toolCall(LiveToolCallRecord)
    }

    public let id: UUID
    public let elapsedSeconds: Int
    public let kind: Kind
    public let sessionID: UUID?
    public let startSeconds: Double?
    public let endSeconds: Double?
    public let createdAt: Date?
    /// Per-reply mode. Older transcripts and non-model entries have no such evidence.
    public let outputMode: LiveOutputMode?

    public init(id: UUID = UUID(), elapsedSeconds: Int, kind: Kind, sessionID: UUID? = nil,
                startSeconds: Double? = nil, endSeconds: Double? = nil, createdAt: Date? = nil,
                outputMode: LiveOutputMode? = nil) {
        self.id = id
        self.elapsedSeconds = elapsedSeconds
        self.kind = kind
        self.sessionID = sessionID
        self.startSeconds = startSeconds
        self.endSeconds = endSeconds
        self.createdAt = createdAt
        self.outputMode = outputMode
    }
}

/// Measured per-unit timings. Missing fields stay `nil` and are NEVER fabricated as 0.
/// For O5, `msEncode`, `msLlmDecode`, `msTalker`, and `msWaveform` are host-call stage timings;
/// `msLlmPrefill`, `msLlmSeal`, and `msCheckpointSave` are explicit subsets of `msLlmDecode` (never additive).
public struct LiveUnitMetrics: Sendable, Equatable {
    public let msApm: Double?
    public let msVpm: Double?
    public let msEncode: Double?
    public let msLlmPrefill: Double?
    public let msLlmDecode: Double?
    public let msLlmSeal: Double?
    public let msCheckpointSave: Double?
    public let msTts: Double?
    public let msTalker: Double?
    public let msT2wMel: Double?
    public let msT2wVocoder: Double?
    public let msWaveform: Double?
    public let msUnitWall: Double?
    public let pendingUnits: Int?
    public let rtf: Double?
    public let visionFrame: VisionFrameStatus?
    public let visionSlices: Int?
    public let audioTokens: Int?
    public let imageTokens: Int?
    public let speechTokens: Int?
    public let eventTokens: Int?
    public let outputAudioFrames: Int?

    public init(
        msApm: Double? = nil,
        msVpm: Double? = nil,
        msEncode: Double? = nil,
        msLlmPrefill: Double? = nil,
        msLlmDecode: Double? = nil,
        msLlmSeal: Double? = nil,
        msCheckpointSave: Double? = nil,
        msTts: Double? = nil,
        msTalker: Double? = nil,
        msT2wMel: Double? = nil,
        msT2wVocoder: Double? = nil,
        msWaveform: Double? = nil,
        msUnitWall: Double? = nil,
        pendingUnits: Int? = nil,
        rtf: Double? = nil,
        visionFrame: VisionFrameStatus? = nil,
        visionSlices: Int? = nil,
        audioTokens: Int? = nil,
        imageTokens: Int? = nil,
        speechTokens: Int? = nil,
        eventTokens: Int? = nil,
        outputAudioFrames: Int? = nil
    ) {
        self.msApm = msApm
        self.msVpm = msVpm
        self.msEncode = msEncode
        self.msLlmPrefill = msLlmPrefill
        self.msLlmDecode = msLlmDecode
        self.msLlmSeal = msLlmSeal
        self.msCheckpointSave = msCheckpointSave
        self.msTts = msTts
        self.msTalker = msTalker
        self.msT2wMel = msT2wMel
        self.msT2wVocoder = msT2wVocoder
        self.msWaveform = msWaveform
        self.msUnitWall = msUnitWall
        self.pendingUnits = pendingUnits
        self.rtf = rtf
        self.visionFrame = visionFrame
        self.visionSlices = visionSlices
        self.audioTokens = audioTokens
        self.imageTokens = imageTokens
        self.speechTokens = speechTokens
        self.eventTokens = eventTokens
        self.outputAudioFrames = outputAudioFrames
    }
}

public struct LiveKvTelemetry: Sendable, Equatable {
    public let used: Int
    public let capacity: Int
    public let systemPreserved: Int
    public let droppedTurns: Int?
    public let droppedUnits: Int?
    public let revision: UInt64?
    public let rolledBackUnits: UInt64?
    public let rolledBackTokens: UInt64?
    public let nextPosition: Int?
    public let talkerCapacity: Int?
    public let voicePosition: Int?
    public let checkpointBytes: UInt64?
    public let checkpointSaves: UInt64?
    public let fastRestores: UInt64?
    public let fullRebuilds: UInt64?
    public let rollingSlides: UInt64?
    public let retiredUnits: UInt64?
    public let retiredCells: Int?
    public let anchorBytes: UInt64?

    public init(
        used: Int, capacity: Int, systemPreserved: Int,
        droppedTurns: Int? = nil, droppedUnits: Int? = nil,
        revision: UInt64? = nil, rolledBackUnits: UInt64? = nil, rolledBackTokens: UInt64? = nil,
        nextPosition: Int? = nil, talkerCapacity: Int? = nil, voicePosition: Int? = nil,
        checkpointBytes: UInt64? = nil, checkpointSaves: UInt64? = nil,
        fastRestores: UInt64? = nil, fullRebuilds: UInt64? = nil,
        rollingSlides: UInt64? = nil, retiredUnits: UInt64? = nil, retiredCells: Int? = nil,
        anchorBytes: UInt64? = nil
    ) {
        self.used = used
        self.capacity = capacity
        self.systemPreserved = systemPreserved
        self.droppedTurns = droppedTurns
        self.droppedUnits = droppedUnits
        self.revision = revision
        self.rolledBackUnits = rolledBackUnits
        self.rolledBackTokens = rolledBackTokens
        self.nextPosition = nextPosition
        self.talkerCapacity = talkerCapacity
        self.voicePosition = voicePosition
        self.checkpointBytes = checkpointBytes
        self.checkpointSaves = checkpointSaves
        self.fastRestores = fastRestores
        self.fullRebuilds = fullRebuilds
        self.rollingSlides = rollingSlides
        self.retiredUnits = retiredUnits
        self.retiredCells = retiredCells
        self.anchorBytes = anchorBytes
    }
}

public struct LiveSessionSummary: Sendable, Equatable {
    public let firstAudioMs: Double?
    public let decisionP50Ms: Double?
    public let decisionP95Ms: Double?
    public let droppedTurns: Int?
    public let kvPeakUsed: Int?
    public let totalUnits: UInt64?
    public let speakUnits: UInt64?
    public let listenUnits: UInt64?
    public let listenWithTailUnits: UInt64?
    public let unitTotalP50Ms: Double?
    public let unitTotalP95Ms: Double?
    public let slowUnitsOver1s: UInt64?
    public let medianRTF: Double?
    public let fastRestores: UInt64?
    public let fullRebuilds: UInt64?

    public init(
        firstAudioMs: Double? = nil,
        decisionP50Ms: Double? = nil,
        decisionP95Ms: Double? = nil,
        droppedTurns: Int? = nil,
        kvPeakUsed: Int? = nil,
        totalUnits: UInt64? = nil,
        speakUnits: UInt64? = nil,
        listenUnits: UInt64? = nil,
        listenWithTailUnits: UInt64? = nil,
        unitTotalP50Ms: Double? = nil,
        unitTotalP95Ms: Double? = nil,
        slowUnitsOver1s: UInt64? = nil,
        medianRTF: Double? = nil,
        fastRestores: UInt64? = nil,
        fullRebuilds: UInt64? = nil
    ) {
        self.firstAudioMs = firstAudioMs
        self.decisionP50Ms = decisionP50Ms
        self.decisionP95Ms = decisionP95Ms
        self.droppedTurns = droppedTurns
        self.kvPeakUsed = kvPeakUsed
        self.totalUnits = totalUnits
        self.speakUnits = speakUnits
        self.listenUnits = listenUnits
        self.listenWithTailUnits = listenWithTailUnits
        self.unitTotalP50Ms = unitTotalP50Ms
        self.unitTotalP95Ms = unitTotalP95Ms
        self.slowUnitsOver1s = slowUnitsOver1s
        self.medianRTF = medianRTF
        self.fastRestores = fastRestores
        self.fullRebuilds = fullRebuilds
    }
}

public struct MoeGeometrySnapshot: Codable, Sendable, Equatable {
    public let layerCount: Int
    public let expertCount: Int
    public let expertsUsed: Int
    /// Summed across routed MoE layers (never multiply by slot count blindly).
    public let bytesPerSlot: UInt64

    public init(layerCount: Int, expertCount: Int, expertsUsed: Int, bytesPerSlot: UInt64) {
        self.layerCount = layerCount
        self.expertCount = expertCount
        self.expertsUsed = expertsUsed
        self.bytesPerSlot = bytesPerSlot
    }
}

public struct OmniRuntimeTelemetry: Codable, Sendable, Equatable {
    public let executor: String
    public let contextCells: Int
    public let talkerCapacity: Int?
    public let expertSlots: Int?
    public let prefetchDepth: Int?
    public let moeGeometry: MoeGeometrySnapshot?
    public let modelFileBytes: UInt64?
    public let auxiliaryFileBytes: UInt64?
    public let visionFileBytes: UInt64?
    public var visionLoaded: Bool
    public var visionCoremlActive: Bool
    public var fiveTrackSupported: Bool
    public var fiveTrackEnabled: Bool
    public var textOutputSupported: Bool
    /// Active Token2Wav ODE step count reported by the loaded O5 session (default `10`, opt-in `5` in Developer Mode).
    public var activeToken2WavSteps: Int?
    /// Vision loading mode reported by the active O5 runtime (e.g. `.eager` for GGUF vision tower, `.deferredOnFirstFrame` for lazy load).
    public var visionLoadMode: VisionLoadMode?
    /// Effective O5 loading policy reported by the active runtime.
    public var loadingPolicy: O5LoadingPolicy?
    /// Whether the loaded O5 session is actively using full OS `mmap` instead of LES expert streaming.
    public var activeUseMmap: Bool?

    public var nonVisionDiskBytes: UInt64? {
        guard let model = modelFileBytes else { return nil }
        return model &+ (auxiliaryFileBytes ?? 0)
    }

    public init(
        executor: String,
        contextCells: Int,
        talkerCapacity: Int? = nil,
        expertSlots: Int? = nil,
        prefetchDepth: Int? = nil,
        moeGeometry: MoeGeometrySnapshot? = nil,
        modelFileBytes: UInt64? = nil,
        auxiliaryFileBytes: UInt64? = nil,
        visionFileBytes: UInt64? = nil,
        visionLoaded: Bool = false,
        visionCoremlActive: Bool = false,
        fiveTrackSupported: Bool = false,
        fiveTrackEnabled: Bool = false,
        textOutputSupported: Bool = false,
        activeToken2WavSteps: Int? = nil,
        visionLoadMode: VisionLoadMode? = nil,
        loadingPolicy: O5LoadingPolicy? = nil,
        activeUseMmap: Bool? = nil
    ) {
        self.executor = executor
        self.contextCells = contextCells
        self.talkerCapacity = talkerCapacity
        self.expertSlots = expertSlots
        self.prefetchDepth = prefetchDepth
        self.moeGeometry = moeGeometry
        self.modelFileBytes = modelFileBytes
        self.auxiliaryFileBytes = auxiliaryFileBytes
        self.visionFileBytes = visionFileBytes
        self.visionLoaded = visionLoaded
        self.visionCoremlActive = visionCoremlActive
        self.fiveTrackSupported = fiveTrackSupported
        self.fiveTrackEnabled = fiveTrackEnabled
        self.textOutputSupported = textOutputSupported
        self.activeToken2WavSteps = activeToken2WavSteps
        self.visionLoadMode = visionLoadMode
        self.loadingPolicy = loadingPolicy
        self.activeUseMmap = activeUseMmap
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            executor: try c.decode(String.self, forKey: .executor),
            contextCells: try c.decode(Int.self, forKey: .contextCells),
            talkerCapacity: try c.decodeIfPresent(Int.self, forKey: .talkerCapacity),
            expertSlots: try c.decodeIfPresent(Int.self, forKey: .expertSlots),
            prefetchDepth: try c.decodeIfPresent(Int.self, forKey: .prefetchDepth),
            moeGeometry: try c.decodeIfPresent(MoeGeometrySnapshot.self, forKey: .moeGeometry),
            modelFileBytes: try c.decodeIfPresent(UInt64.self, forKey: .modelFileBytes),
            auxiliaryFileBytes: try c.decodeIfPresent(UInt64.self, forKey: .auxiliaryFileBytes),
            visionFileBytes: try c.decodeIfPresent(UInt64.self, forKey: .visionFileBytes),
            visionLoaded: try c.decodeIfPresent(Bool.self, forKey: .visionLoaded) ?? false,
            visionCoremlActive: try c.decodeIfPresent(Bool.self, forKey: .visionCoremlActive) ?? false,
            fiveTrackSupported: try c.decodeIfPresent(Bool.self, forKey: .fiveTrackSupported) ?? false,
            fiveTrackEnabled: try c.decodeIfPresent(Bool.self, forKey: .fiveTrackEnabled) ?? false,
            textOutputSupported: try c.decodeIfPresent(Bool.self, forKey: .textOutputSupported) ?? false,
            activeToken2WavSteps: try c.decodeIfPresent(Int.self, forKey: .activeToken2WavSteps),
            visionLoadMode: try c.decodeIfPresent(VisionLoadMode.self, forKey: .visionLoadMode),
            loadingPolicy: try c.decodeIfPresent(O5LoadingPolicy.self, forKey: .loadingPolicy),
            activeUseMmap: try c.decodeIfPresent(Bool.self, forKey: .activeUseMmap)
        )
    }
}

public struct SpecialistRuntimeTelemetry: Codable, Sendable, Equatable {
    public let modelID: String
    public let modelName: String
    public let lesActive: Bool
    public let moeSlotBank: Int?
    /// Indicates `llama_moe_park_expert_memory()` was called, NOT a claim of physical pages returned to the OS.
    public let parkedExpertMemory: Bool?
    public let footprintBeforeParkBytes: UInt64?
    public let footprintAfterParkBytes: UInt64?

    public init(
        modelID: String,
        modelName: String,
        lesActive: Bool,
        moeSlotBank: Int? = nil,
        parkedExpertMemory: Bool? = nil,
        footprintBeforeParkBytes: UInt64? = nil,
        footprintAfterParkBytes: UInt64? = nil
    ) {
        self.modelID = modelID
        self.modelName = modelName
        self.lesActive = lesActive
        self.moeSlotBank = moeSlotBank
        self.parkedExpertMemory = parkedExpertMemory
        self.footprintBeforeParkBytes = footprintBeforeParkBytes
        self.footprintAfterParkBytes = footprintAfterParkBytes
    }
}

public struct EngineRuntimeSnapshot: Sendable, Equatable {
    public var omni: OmniRuntimeTelemetry?
    public var specialist: SpecialistRuntimeTelemetry?

    public init(omni: OmniRuntimeTelemetry? = nil, specialist: SpecialistRuntimeTelemetry? = nil) {
        self.omni = omni
        self.specialist = specialist
    }
}

/// Approximate host-wide macOS Unified Memory snapshot from `HOST_VM_INFO64`.
/// Separate from per-process `phys_footprint`; never add onto process footprints or attribute cache solely to LES.
public struct HostMemorySnapshot: Codable, Sendable, Equatable {
    public let physicalBytes: UInt64
    public let appAndWiredBytes: UInt64
    public let cachedFilesBytes: UInt64
    public let freeBytes: UInt64

    public init(physicalBytes: UInt64, appAndWiredBytes: UInt64, cachedFilesBytes: UInt64, freeBytes: UInt64) {
        self.physicalBytes = physicalBytes
        self.appAndWiredBytes = appAndWiredBytes
        self.cachedFilesBytes = cachedFilesBytes
        self.freeBytes = freeBytes
    }
}

public enum HostMemorySampler {
    public static func sample() -> HostMemorySnapshot? {
        let host = mach_host_self()
        var pageSize: vm_size_t = 0
        guard host_page_size(host, &pageSize) == KERN_SUCCESS, pageSize > 0 else { return nil }
        var vm = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let status = withUnsafeMutablePointer(to: &vm) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return nil }
        let page = UInt64(pageSize)
        let internalPages = UInt64(vm.internal_page_count)
        let purgeablePages = UInt64(vm.purgeable_count)
        let appAnonymous = internalPages > purgeablePages ? internalPages - purgeablePages : 0
        let wiredAndCompressed = UInt64(vm.wire_count) &+ UInt64(vm.compressor_page_count)
        let appAndWired = (appAnonymous &+ wiredAndCompressed).multipliedReportingOverflow(by: page)
        let cached = (UInt64(vm.external_page_count) &+ purgeablePages).multipliedReportingOverflow(by: page)
        let free = UInt64(vm.free_count).multipliedReportingOverflow(by: page)
        guard !appAndWired.overflow, !cached.overflow, !free.overflow else { return nil }
        return HostMemorySnapshot(
            physicalBytes: ProcessInfo.processInfo.physicalMemory,
            appAndWiredBytes: appAndWired.partialValue,
            cachedFilesBytes: cached.partialValue,
            freeBytes: free.partialValue
        )
    }
}

public struct RuntimeFootprint: Sendable, Equatable {
    public var appBytes: UInt64?
    public var helperBytes: UInt64?

    public init(appBytes: UInt64? = nil, helperBytes: UInt64? = nil) {
        self.appBytes = appBytes
        self.helperBytes = helperBytes
    }
}

public struct TelemetryPoint: Identifiable, Sendable, Equatable {
    public let id: UUID
    public let timestamp: Date
    public let elapsedSeconds: Int
    public let rtf: Double?
    public let tokensPerSec: Double?
    public let msUnitWall: Double?
    public let memoryBytes: UInt64?
    public let pressure: PressureLevel

    public init(
        id: UUID = UUID(), timestamp: Date = .now, elapsedSeconds: Int,
        rtf: Double? = nil, tokensPerSec: Double? = nil, msUnitWall: Double? = nil,
        memoryBytes: UInt64? = nil, pressure: PressureLevel
    ) {
        self.id = id
        self.timestamp = timestamp
        self.elapsedSeconds = elapsedSeconds
        self.rtf = rtf
        self.tokensPerSec = tokensPerSec
        self.msUnitWall = msUnitWall
        self.memoryBytes = memoryBytes
        self.pressure = pressure
    }
}

public enum ProcessFootprintSampler {
    public static func currentProcessBytes() -> UInt64? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: info) / MemoryLayout<integer_t>.stride)
        let capacity = Int(count)
        let result = withUnsafeMutablePointer(to: &info) { info in
            info.withMemoryRebound(to: integer_t.self, capacity: capacity) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        // Revision 1 ends at the 64-bit phys_footprint field; the C macro isn't imported by Swift.
        let footprintEnd = MemoryLayout.offset(of: \task_vm_info_data_t.phys_footprint).map { $0 + MemoryLayout<UInt64>.size }
        guard result == KERN_SUCCESS, let footprintEnd,
              Int(count) * MemoryLayout<integer_t>.stride >= footprintEnd,
              info.phys_footprint > 0 else { return nil }
        return info.phys_footprint
    }
}

// MARK: - Presets & Parameter Controls

public enum RunPreset: String, CaseIterable, Identifiable, Codable, Sendable {
    case powerSave, balanced, detailed
    public var id: String { rawValue }
}

public struct DuplexTuningParams: Codable, Sendable, Equatable {
    /// Effect boundary: `.live`
    public var listenProbScale: Double
    /// Effect boundary: `.nextSession`
    public var startupListenUnits: Int
    public var maxSpeakTokensPerChunk: Int
    public var llmTemperature: Double
    public var ttsTemperature: Double
    public var overlapEncode: Bool
    /// Effect boundary: `.reloadBundle`
    public var nCtx: Int
    public var nGpuLayers: Int

    public init(
        listenProbScale: Double = 1.0,
        startupListenUnits: Int = 3,
        maxSpeakTokensPerChunk: Int = 26,
        llmTemperature: Double = 0.8,
        ttsTemperature: Double = 0.8,
        overlapEncode: Bool = true,
        nCtx: Int = 4096,
        nGpuLayers: Int = 99
    ) {
        self.listenProbScale = listenProbScale
        self.startupListenUnits = startupListenUnits
        self.maxSpeakTokensPerChunk = maxSpeakTokensPerChunk
        self.llmTemperature = llmTemperature
        self.ttsTemperature = ttsTemperature
        self.overlapEncode = overlapEncode
        self.nCtx = nCtx
        self.nGpuLayers = nGpuLayers
    }

    public static func forPreset(_ preset: RunPreset) -> DuplexTuningParams {
        switch preset {
        case .powerSave:
            DuplexTuningParams(listenProbScale: 1.25, startupListenUnits: 3, maxSpeakTokensPerChunk: 18, nCtx: 2048)
        case .balanced:
            DuplexTuningParams()
        case .detailed:
            DuplexTuningParams(listenProbScale: 0.9, startupListenUnits: 2, maxSpeakTokensPerChunk: 30, nCtx: 8192)
        }
    }

    public func modifiedCount(comparedTo preset: RunPreset) -> Int {
        let base = Self.forPreset(preset)
        var count = 0
        if abs(listenProbScale - base.listenProbScale) > 0.001 { count += 1 }
        if startupListenUnits != base.startupListenUnits { count += 1 }
        if maxSpeakTokensPerChunk != base.maxSpeakTokensPerChunk { count += 1 }
        if abs(llmTemperature - base.llmTemperature) > 0.001 { count += 1 }
        if abs(ttsTemperature - base.ttsTemperature) > 0.001 { count += 1 }
        if overlapEncode != base.overlapEncode { count += 1 }
        if nCtx != base.nCtx { count += 1 }
        if nGpuLayers != base.nGpuLayers { count += 1 }
        return count
    }
}

public enum SessionTranscriptionState: Codable, Sendable, Equatable {
    case idle, transcribing, completed
    case unavailable(reason: String)
}

public struct UserTranscriptSegment: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public let startSeconds: Double
    public let endSeconds: Double
    public let text: String

    public init(id: UUID = UUID(), startSeconds: Double, endSeconds: Double, text: String) {
        self.id = id
        self.startSeconds = startSeconds
        self.endSeconds = endSeconds
        self.text = text
    }
}

/// Offsets into the retained PCM, not attributed speech. Absent on legacy recordings.
public struct RecordingTrackIndex: Codable, Sendable, Equatable {
    /// Each anchor maps the first retained sample of a continuous span to wall time.
    public struct MicrophoneAnchor: Codable, Sendable, Equatable {
        public let offset: Double
        public let date: Date

        public init(offset: Double, date: Date) {
            self.offset = offset
            self.date = date
        }
    }

    public let microphoneAnchors: [MicrophoneAnchor]?
    public let microphoneSeconds: Double
    public let modelSeconds: Double
    public let microphoneActivity: [Range<Double>]

    public init(microphoneSeconds: Double, modelSeconds: Double, microphoneActivity: [Range<Double>],
                microphoneAnchors: [MicrophoneAnchor]? = nil) {
        self.microphoneAnchors = microphoneAnchors
        self.microphoneSeconds = microphoneSeconds
        self.modelSeconds = modelSeconds
        self.microphoneActivity = microphoneActivity
    }

    public func microphoneDate(at offset: Double) -> Date? {
        guard offset >= 0, offset < microphoneSeconds,
              let anchor = microphoneAnchors?.last(where: { $0.offset <= offset }) else { return nil }
        return anchor.date.addingTimeInterval(offset - anchor.offset)
    }
}

public struct DualTrackRecordingRef: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public let userTrackFilename: String
    public let modelTrackFilename: String
    public let durationSeconds: Int
    public let conversationID: UUID?
    public let waveformPeaks: [WaveLevelSample]?
    public let trackIndex: RecordingTrackIndex?
    public internal(set) var transcriptionState: SessionTranscriptionState
    public internal(set) var summary: LiveSessionSummary?
    /// Legacy MediaHost adapters may assign their own recording ID for playback and reclamation.
    public internal(set) var sessionID: UUID?
    public let createdAt: Date?

    public init(id: UUID = UUID(), userTrackFilename: String, modelTrackFilename: String, durationSeconds: Int,
                conversationID: UUID? = nil, waveformPeaks: [WaveLevelSample]? = nil,
                trackIndex: RecordingTrackIndex? = nil,
                transcriptionState: SessionTranscriptionState = .idle, summary: LiveSessionSummary? = nil,
                createdAt: Date? = nil) {
        self.id = id
        self.userTrackFilename = userTrackFilename
        self.modelTrackFilename = modelTrackFilename
        self.durationSeconds = durationSeconds
        self.conversationID = conversationID
        self.waveformPeaks = waveformPeaks
        self.trackIndex = trackIndex
        self.transcriptionState = transcriptionState
        self.summary = summary
        self.createdAt = createdAt
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(id: try c.decode(UUID.self, forKey: .id),
                  userTrackFilename: try c.decode(String.self, forKey: .userTrackFilename),
                  modelTrackFilename: try c.decode(String.self, forKey: .modelTrackFilename),
                  durationSeconds: try c.decode(Int.self, forKey: .durationSeconds),
                  conversationID: try c.decodeIfPresent(UUID.self, forKey: .conversationID),
                  waveformPeaks: try c.decodeIfPresent([WaveLevelSample].self, forKey: .waveformPeaks),
                  trackIndex: try c.decodeIfPresent(RecordingTrackIndex.self, forKey: .trackIndex),
                  transcriptionState: try c.decodeIfPresent(SessionTranscriptionState.self, forKey: .transcriptionState) ?? .idle,
                  summary: try c.decodeIfPresent(LiveSessionSummary.self, forKey: .summary),
                  createdAt: try c.decodeIfPresent(Date.self, forKey: .createdAt))
        sessionID = try c.decodeIfPresent(UUID.self, forKey: .sessionID)
    }

    public var liveSessionID: UUID { sessionID ?? id }
}

// MARK: - Five-Track Live Output, Input Events & Tool-Call Timeline Models (D32)

public enum LiveOutputMode: String, Codable, Sendable, Equatable {
    case audio
    case text
}

public enum LiveInputEventKind: String, Codable, Sendable, Equatable {
    case userText
    case toolResponse
    case hostEvent
    case timestampAnchor
}

public struct LiveInputEvent: Codable, Sendable, Equatable {
    /// Conservative UTF-8 byte cap (~512 tokens) for user text injected into a 5-track unit.
    public static let maxUserTextUTF8Bytes = 2048
    /// Conservative UTF-8 byte cap for tool-response payloads so 5-track KV stays bounded.
    public static let maxToolResponseUTF8Bytes = 4096
    public static let truncationMarker = "\n[truncated]"

    public let kind: LiveInputEventKind
    public let payload: String
    public let callID: String
    public let isCancellation: Bool
    public let expectedSession: UInt64
    public let expectedEpoch: UInt64

    public init(
        kind: LiveInputEventKind,
        payload: String,
        callID: String = "",
        isCancellation: Bool = false,
        expectedSession: UInt64 = 0,
        expectedEpoch: UInt64 = 0
    ) {
        self.kind = kind
        self.payload = payload
        self.callID = callID
        self.isCancellation = isCancellation
        self.expectedSession = expectedSession
        self.expectedEpoch = expectedEpoch
    }

    /// Returns a bounded UTF-8 payload for this event kind, appending an explicit truncation marker
    /// (or wrapping oversized tool-response JSON in a valid truncated envelope).
    /// Direct user text from the composer is explicitly rejected above `maxUserTextUTF8Bytes`
    /// by `DuplexSessionStore.validateDirectText` (no silent truncation); this helper acts as a
    /// defensive bound for `.toolResponse`, `.hostEvent`, and `.timestampAnchor` at the adapter boundary.
    public func cappedPayload() -> String {
        switch kind {
        case .userText, .hostEvent, .timestampAnchor:
            return Self.truncateUTF8(payload, maxBytes: Self.maxUserTextUTF8Bytes, marker: Self.truncationMarker)
        case .toolResponse:
            guard payload.utf8.count > Self.maxToolResponseUTF8Bytes else { return payload }
            var previewBudget = max(256, Self.maxToolResponseUTF8Bytes - 256)
            while previewBudget >= 0 {
                let preview = previewBudget == 0
                    ? ""
                    : Self.truncateUTF8(payload, maxBytes: previewBudget, marker: "…[truncated]")
                let obj: [String: Any] = [
                    "status": "truncated",
                    "truncated": true,
                    "originalBytes": payload.utf8.count,
                    "preview": preview
                ]
                if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys, .withoutEscapingSlashes]),
                   data.count <= Self.maxToolResponseUTF8Bytes,
                   let encoded = String(data: data, encoding: .utf8) {
                    return encoded
                }
                if previewBudget == 0 { break }
                previewBudget = previewBudget > 256 ? previewBudget / 2 : max(0, previewBudget - 64)
            }
            return #"{"status":"truncated","truncated":true}"#
        }
    }

    public static func truncateUTF8(_ text: String, maxBytes: Int, marker: String = truncationMarker) -> String {
        guard maxBytes > 0, text.utf8.count > maxBytes else { return text }
        let markerBytes = marker.utf8.count
        let budget = max(0, maxBytes - markerBytes)
        var bytes = Data(text.utf8.prefix(budget))
        while !bytes.isEmpty && String(data: bytes, encoding: .utf8) == nil {
            bytes.removeLast()
        }
        let prefix = String(data: bytes, encoding: .utf8) ?? ""
        return prefix + marker
    }
}

/// Shared byte and pixel-dimension bounds for still images accepted into live sessions and composer fast paths.
public enum LiveImageBounds {
    public static let maxBytes = 4 * 1024 * 1024
    public static let maxDimension = 8192
    public static let maxPixels = 16_000_000

    public static func isWithinBounds(width: Int, height: Int) -> Bool {
        guard width > 0, height > 0, width <= maxDimension, height <= maxDimension else { return false }
        let (pixels, overflow) = width.multipliedReportingOverflow(by: height)
        return !overflow && pixels <= maxPixels
    }
}

public struct LiveUnitOptions: Sendable, Equatable {
    public let outputMode: LiveOutputMode
    public let skipStartupForceListen: Bool
    public let suppressSpeech: Bool
    /// Expected playback epoch for this unit; when non-zero, the adapter rejects stale-epoch `process()` calls.
    public let expectedEpoch: UInt64

    public init(
        outputMode: LiveOutputMode = .audio,
        skipStartupForceListen: Bool = false,
        suppressSpeech: Bool = false,
        expectedEpoch: UInt64 = 0
    ) {
        self.outputMode = outputMode
        self.skipStartupForceListen = skipStartupForceListen
        self.suppressSpeech = suppressSpeech
        self.expectedEpoch = expectedEpoch
    }
}

public struct LiveSessionSystemConfig: Sendable, Equatable {
    public let fiveTrack: Bool
    public let allowThink: Bool
    public let systemPrompt: String
    public let toolsJSON: String
    public let dateAnchor: String
    public let expandedNonSpokenBudget: Int32

    public init(
        fiveTrack: Bool,
        allowThink: Bool = false,
        systemPrompt: String = "",
        toolsJSON: String = "",
        dateAnchor: String = "",
        expandedNonSpokenBudget: Int32 = 64
    ) {
        self.fiveTrack = fiveTrack
        self.allowThink = allowThink
        self.systemPrompt = systemPrompt
        self.toolsJSON = toolsJSON
        self.dateAnchor = dateAnchor
        self.expandedNonSpokenBudget = expandedNonSpokenBudget
    }
}

public enum RuntimeToolCallStatus: String, Codable, Sendable, Equatable {
    case none
    case valid
    case invalidJSON
    case budgetExceeded
    case midTurnSkipped
    case rewriteUnavailable
}

public struct RuntimeToolCall: Codable, Sendable, Equatable {
    public let callID: String
    public let name: String
    public let argumentsJSON: String
    public let rawJSON: String
    public let originUnit: UInt64
    public let epoch: UInt64
    public let status: RuntimeToolCallStatus
    public let midTurnSkipped: Bool
    public let rewrittenToListen: Bool

    public init(
        callID: String,
        name: String,
        argumentsJSON: String = "{}",
        rawJSON: String = "",
        originUnit: UInt64 = 0,
        epoch: UInt64 = 0,
        status: RuntimeToolCallStatus = .valid,
        midTurnSkipped: Bool = false,
        rewrittenToListen: Bool = false
    ) {
        self.callID = callID
        self.name = name
        self.argumentsJSON = argumentsJSON
        self.rawJSON = rawJSON
        self.originUnit = originUnit
        self.epoch = epoch
        self.status = status
        self.midTurnSkipped = midTurnSkipped
        self.rewrittenToListen = rewrittenToListen
    }
}

public enum LiveToolCallState: String, Codable, Sendable, Equatable {
    case running
    case completed
    case cancelled
    case failed
}

/// Compact collapsible tool-call timeline row (Developer Mode reveals raw JSON, diagnostics, and boundary frame).
public struct LiveToolCallRecord: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public let callID: String
    public let name: String
    public var state: LiveToolCallState
    public var argumentsJSON: String
    public var rawJSON: String
    public var resultJSON: String?
    public var summary: String
    public var errorMessage: String?
    public let sessionID: String?
    public let originUnit: UInt64?
    public let epoch: UInt64
    public let diagnosticStatus: RuntimeToolCallStatus
    public let rewrittenToListen: Bool
    public let midTurnSkipped: Bool
    /// Persisted plaintext boundary vision frame path (inside session storage) for Developer Mode preview.
    public var boundaryFramePath: String?
    public var boundaryFrameAsset: MediaAssetRef?
    public var durationMs: Double?
    public let startedAt: Date
    public var completedAt: Date?

    public init(
        id: UUID = UUID(),
        callID: String,
        name: String,
        state: LiveToolCallState,
        argumentsJSON: String = "{}",
        rawJSON: String = "",
        resultJSON: String? = nil,
        summary: String = "",
        errorMessage: String? = nil,
        sessionID: String? = nil,
        originUnit: UInt64? = nil,
        epoch: UInt64 = 0,
        diagnosticStatus: RuntimeToolCallStatus = .valid,
        rewrittenToListen: Bool = false,
        midTurnSkipped: Bool = false,
        boundaryFramePath: String? = nil,
        boundaryFrameAsset: MediaAssetRef? = nil,
        durationMs: Double? = nil,
        startedAt: Date = .now,
        completedAt: Date? = nil
    ) {
        self.id = id
        self.callID = callID
        self.name = name
        self.state = state
        self.argumentsJSON = argumentsJSON
        self.rawJSON = rawJSON
        self.resultJSON = resultJSON
        self.summary = summary
        self.errorMessage = errorMessage
        self.sessionID = sessionID
        self.originUnit = originUnit
        self.epoch = epoch
        self.diagnosticStatus = diagnosticStatus
        self.rewrittenToListen = rewrittenToListen
        self.midTurnSkipped = midTurnSkipped
        self.boundaryFramePath = boundaryFramePath
        self.boundaryFrameAsset = boundaryFrameAsset
        self.durationMs = durationMs
        self.startedAt = startedAt
        self.completedAt = completedAt
    }
}

public struct PersistedBoundaryFrame: Sendable, Equatable {
    public let asset: MediaAssetRef?
    public let filePath: String?

    public init(asset: MediaAssetRef? = nil, filePath: String? = nil) {
        self.asset = asset
        self.filePath = filePath
    }
}

/// Tokenized temporary camera lease guarding against TOCTOU/ABA reopen (matches `LiveSessionGate.tla`).
public struct CameraBorrowLease: Sendable, Equatable, Hashable {
    public let id: UUID
    public let revision: UInt64
    public let sessionID: String?
    public let epoch: UInt64

    public init(id: UUID = UUID(), revision: UInt64, sessionID: String?, epoch: UInt64) {
        self.id = id
        self.revision = revision
        self.sessionID = sessionID
        self.epoch = epoch
    }
}
