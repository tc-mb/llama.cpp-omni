import Foundation

public enum ModelFamily: String, CaseIterable, Identifiable, Codable, Sendable {
    case textCode, visionDocs, ocrDocs, omniDuplex

    public var id: String { rawValue }
    public var roleTitle: String {
        roleTitle(supportsDocumentAttachments: true)
    }

    public func roleTitle(supportsDocumentAttachments: Bool) -> String {
        switch self {
        case .textCode:
            supportsDocumentAttachments ? CoreL10n.string("文字与文档") : CoreL10n.string("文字与代码")
        case .visionDocs:
            CoreL10n.string("高清视觉与相册")
        case .ocrDocs:
            supportsDocumentAttachments ? CoreL10n.string("文档解析") : CoreL10n.string("图片文字识别")
        case .omniDuplex:
            CoreL10n.string("全双工语音与看屏")
        }
    }
    public var symbolName: String {
        switch self {
        case .textCode: "chevron.left.forwardslash.chevron.right"
        case .visionDocs: "photo.on.rectangle.angled"
        case .ocrDocs: "doc.text.viewfinder"
        case .omniDuplex: "waveform"
        }
    }
}

public enum VisionLoadMode: String, Codable, Sendable, Equatable {
    case none
    case eager
    case deferredOnFirstFrame
}

public struct ModelProfile: Identifiable, Codable, Sendable, Equatable {
    public let id: String
    public let displayName: String
    public let shortName: String
    public let family: ModelFamily
    private let storedSummary: String
    private let storedParameterLabel: String
    public let quantizationLabel: String
    /// Estimated resident RAM for non-vision weights (under LES where applicable).
    public let estimatedWeightBytes: UInt64
    /// On-disk size of non-vision weight files (separate from LES resident RAM).
    public let diskSizeBytes: UInt64
    public let estimatedVisionEncoderBytes: UInt64
    public let visionLoadMode: VisionLoadMode
    public let kvBytesPerCell: UInt64?
    public let fixedRecurrentStateBytes: UInt64
    public let contextLengthMax: Int
    public let capabilities: Set<RuntimeCapability>
    private let storedAvailabilityNote: String?

    public var totalDiskSizeBytes: UInt64 { diskSizeBytes &+ estimatedVisionEncoderBytes }

    /// Dynamically localized summary for built-in catalog profiles so switching interface language updates live.
    public var summary: String {
        summary(supportsDocumentAttachments: true)
    }

    public func summary(supportsDocumentAttachments: Bool) -> String {
        switch id {
        case ModelCatalog.omni5.id: CoreL10n.string("本机实时语音对话，可在通话中发送图片。")
        case ModelCatalog.text15B.id: CoreL10n.string("适合写文案、写代码与阅读长文本。")
        case ModelCatalog.vision1B.id: CoreL10n.string("轻量快速识图、看截图与文字提取。")
        case ModelCatalog.vision35B.id:
            supportsDocumentAttachments
                ? CoreL10n.string("适合复杂图表、文档和细节丰富的图片。")
                : CoreL10n.string("适合复杂图表、文字排版和细节丰富的图片。")
        case ModelCatalog.ocr10.id:
            supportsDocumentAttachments
                ? CoreL10n.string("扫描 PDF、票据、表格与公式转 Markdown。")
                : CoreL10n.string("图片、票据、表格与公式转 Markdown。")
        case ModelCatalog.sala9B.id:
            supportsDocumentAttachments
                ? CoreL10n.string("百页长文档与超长对话低内存精读。")
                : CoreL10n.string("超长文本与超长对话低内存精读。")
        default: storedSummary
        }
    }

    public var parameterLabel: String {
        switch id {
        case ModelCatalog.text15B.id: CoreL10n.string("15B MoE · 2.5B 激活")
        case ModelCatalog.vision1B.id: CoreL10n.string("1.5B 轻量视觉")
        case ModelCatalog.vision35B.id: CoreL10n.string("35B MoE · 3B 激活")
        case ModelCatalog.ocr10.id: CoreL10n.string("1.3B 精准 OCR")
        case ModelCatalog.sala9B.id: CoreL10n.string("9B 混合注意力")
        default: storedParameterLabel
        }
    }

    public var availabilityNote: String? {
        guard storedAvailabilityNote != nil else { return nil }
        if id == ModelCatalog.sala9B.id {
            return CoreL10n.string("后续版本开放")
        }
        return storedAvailabilityNote
    }

    private enum CodingKeys: String, CodingKey {
        case id, displayName, shortName, family
        case storedSummary = "summary"
        case storedParameterLabel = "parameterLabel"
        case quantizationLabel, estimatedWeightBytes, diskSizeBytes, estimatedVisionEncoderBytes
        case visionLoadMode, kvBytesPerCell, fixedRecurrentStateBytes, contextLengthMax, capabilities
        case storedAvailabilityNote = "availabilityNote"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let weight = try c.decode(UInt64.self, forKey: .estimatedWeightBytes)
        let vision = try c.decode(UInt64.self, forKey: .estimatedVisionEncoderBytes)
        self.init(
            id: try c.decode(String.self, forKey: .id),
            displayName: try c.decode(String.self, forKey: .displayName),
            shortName: try c.decode(String.self, forKey: .shortName),
            family: try c.decode(ModelFamily.self, forKey: .family),
            summary: try c.decode(String.self, forKey: .storedSummary),
            parameterLabel: try c.decode(String.self, forKey: .storedParameterLabel),
            quantizationLabel: try c.decode(String.self, forKey: .quantizationLabel),
            estimatedWeightBytes: weight,
            diskSizeBytes: try c.decodeIfPresent(UInt64.self, forKey: .diskSizeBytes) ?? weight,
            estimatedVisionEncoderBytes: vision,
            visionLoadMode: try c.decodeIfPresent(VisionLoadMode.self, forKey: .visionLoadMode)
                ?? (vision > 0 ? .eager : .none),
            kvBytesPerCell: try c.decodeIfPresent(UInt64.self, forKey: .kvBytesPerCell),
            fixedRecurrentStateBytes: try c.decodeIfPresent(UInt64.self, forKey: .fixedRecurrentStateBytes) ?? 0,
            contextLengthMax: try c.decode(Int.self, forKey: .contextLengthMax),
            capabilities: try c.decode(Set<RuntimeCapability>.self, forKey: .capabilities),
            availabilityNote: try c.decodeIfPresent(String.self, forKey: .storedAvailabilityNote)
        )
    }

    public init(
        id: String, displayName: String, shortName: String, family: ModelFamily, summary: String,
        parameterLabel: String, quantizationLabel: String, estimatedWeightBytes: UInt64,
        diskSizeBytes: UInt64? = nil,
        estimatedVisionEncoderBytes: UInt64,
        visionLoadMode: VisionLoadMode? = nil,
        kvBytesPerCell: UInt64? = nil,
        fixedRecurrentStateBytes: UInt64 = 0,
        contextLengthMax: Int, capabilities: Set<RuntimeCapability>,
        availabilityNote: String? = nil
    ) {
        self.id = id
        self.displayName = displayName
        self.shortName = shortName
        self.family = family
        self.storedSummary = summary
        self.storedParameterLabel = parameterLabel
        self.quantizationLabel = quantizationLabel
        self.estimatedWeightBytes = estimatedWeightBytes
        self.diskSizeBytes = diskSizeBytes ?? estimatedWeightBytes
        self.estimatedVisionEncoderBytes = estimatedVisionEncoderBytes
        self.visionLoadMode = visionLoadMode ?? (estimatedVisionEncoderBytes > 0 ? .eager : .none)
        self.kvBytesPerCell = kvBytesPerCell
        self.fixedRecurrentStateBytes = fixedRecurrentStateBytes
        self.contextLengthMax = contextLengthMax
        self.capabilities = capabilities
        self.storedAvailabilityNote = availabilityNote
    }
}

public enum ModelCatalog {
    // Q3mix-p45 LES: the App defaults to 256 slots. Developer mmap residency depends on OS paging.
    // The resident estimate is based on M5 measurements, not a 16 GiB device qualification.
    public static let omni5 = ModelProfile(
        id: "minicpm-o-5_5", displayName: "MiniCPM-o-5_5", shortName: "o5.5", family: .omniDuplex,
        summary: "本机实时语音对话，可在通话中发送图片。", parameterLabel: "MoE", quantizationLabel: "Q3mix-p45 LES",
        estimatedWeightBytes: 7_000_000_000,
        diskSizeBytes: 20_300_000_000,
        estimatedVisionEncoderBytes: 1_110_000_000,
        visionLoadMode: .deferredOnFirstFrame,
        kvBytesPerCell: 24 * 1024,
        fixedRecurrentStateBytes: 64 * 1024 * 1024,
        contextLengthMax: 16_384,
        capabilities: [.localDirectoryImport, .liveVoice, .autoBargeIn, .visionStillFrame, .screenSharing, .duplexTextInject]
    )
    public static let text15B = ModelProfile(
        id: "minicpm5-15b-a2.5b", displayName: "MiniCPM5 15B-A2.5B", shortName: "CPM5 15B", family: .textCode,
        summary: "适合写文案、写代码与阅读长文本。", parameterLabel: "15B MoE · 2.5B 激活", quantizationLabel: "Q4_K_M",
        estimatedWeightBytes: 9_400_000_000, estimatedVisionEncoderBytes: 0, contextLengthMax: 131072,
        capabilities: [.turnBasedText, .localDirectoryImport]
    )
    public static let vision1B = ModelProfile(
        id: "minicpm-v-4.7-1b", displayName: "MiniCPM-V 4.7 1B", shortName: "V 4.7 1B", family: .visionDocs,
        summary: "轻量快速识图、看截图与文字提取。", parameterLabel: "1.5B 轻量视觉", quantizationLabel: "Q4_K_M",
        estimatedWeightBytes: 1_550_000_000, estimatedVisionEncoderBytes: 450_000_000, contextLengthMax: 32768,
        capabilities: [.turnBasedText, .turnBasedVisionDocs, .localDirectoryImport]
    )
    public static let vision35B = ModelProfile(
        id: "minicpm-v-4.7-35b-a3b", displayName: "MiniCPM-V 4.7 35B-A3B", shortName: "V 4.7 35B", family: .visionDocs,
        summary: "适合复杂图表、文档和细节丰富的图片。", parameterLabel: "35B MoE · 3B 激活", quantizationLabel: "MXFP4",
        estimatedWeightBytes: 22_600_000_000, estimatedVisionEncoderBytes: 1_200_000_000, contextLengthMax: 32768,
        capabilities: [.turnBasedText, .turnBasedVisionDocs, .localDirectoryImport]
    )
    public static let ocr10 = ModelProfile(
        id: "minicpm-ocr-1.0", displayName: "MiniCPM-OCR 1.0", shortName: "OCR 1.0", family: .ocrDocs,
        summary: "扫描 PDF、票据、表格与公式转 Markdown。",
        parameterLabel: "1.3B 精准 OCR", quantizationLabel: "Q4_K_M",
        estimatedWeightBytes: 950_000_000, estimatedVisionEncoderBytes: 350_000_000, contextLengthMax: 16384,
        capabilities: [.turnBasedText, .turnBasedVisionDocs, .localDirectoryImport]
    )
    public static let sala9B = ModelProfile(
        id: "minicpm-sala-9b", displayName: "MiniCPM-SALA 9B", shortName: "SALA 9B", family: .textCode,
        summary: "百页长文档与超长对话低内存精读。",
        parameterLabel: "9B 混合注意力", quantizationLabel: "Q4_K_M",
        estimatedWeightBytes: 5_800_000_000, estimatedVisionEncoderBytes: 0, contextLengthMax: 262144,
        capabilities: [.turnBasedText, .localDirectoryImport],
        availabilityNote: "后续版本开放"
    )
    public static let all = [omni5, text15B, ocr10, sala9B, vision1B, vision35B]
    public static let allCapabilities: Set<RuntimeCapability> = Set(all.flatMap(\.capabilities))
}

public enum MemoryFitLevel: String, Sendable, Equatable {
    case fits, tight, contextTooLong, modelTooLarge
}

public enum MemoryFitConstraint: Sendable, Equatable {
    case lowHeadroom, fixedMemoryExceedsBudget, invalidContextLength, contextExceedsBudget
    case modelContextLimit(maxTokens: Int)
}

public struct MemoryFitAssessment: Sendable, Equatable {
    public let level: MemoryFitLevel
    public let estimatedTotalBytes: UInt64
    public let safeBudgetBytes: UInt64
    public let deviceMemoryBytes: UInt64
    public let summaryText: String
    public let badgeLabel: String
    public let breakdown: UnifiedMemoryBreakdown
    public let constraint: MemoryFitConstraint?
    /// Largest positive context allowed by both the estimate and the model, or zero if none fits.
    public let contextTokensWithinBudget: Int

    /// Budget ruler uses physical (or explicitly simulated) capacity, not the safety threshold, as its axis.
    public func deviceFraction(for bytes: UInt64) -> Double {
        guard deviceMemoryBytes > 0 else { return 0 }
        return Double(min(bytes, deviceMemoryBytes)) / Double(deviceMemoryBytes)
    }
}

/// Planning estimates, not process or system measurements. `totalBytes` is the effective device cap.
/// `freeHeadroomBytes` is what remains inside the safe inference budget (not OS free memory).
public struct UnifiedMemoryBreakdown: Sendable, Equatable {
    public let weightsBytes: UInt64
    public let kvCacheBytes: UInt64
    public let multimodalEncodersBytes: UInt64
    public let appShellBytes: UInt64
    public let systemOtherBytes: UInt64
    public let freeHeadroomBytes: UInt64
    public let totalBytes: UInt64
    public let safeBudgetBytes: UInt64
    public let diskSizeBytes: UInt64
    public let visionLoadMode: VisionLoadMode

    fileprivate var baseBytes: UInt64 {
        UnifiedMemoryEstimator.saturatingAdd(weightsBytes, multimodalEncodersBytes, appShellBytes)
    }
    var workloadBytes: UInt64 { UnifiedMemoryEstimator.saturatingAdd(baseBytes, kvCacheBytes) }
}

/// Weight-resolved resource descriptor derived from actual GGUF metadata & LES geometry,
/// shared by `DuplexSessionStore`, `ModelSwitcherSheet`, and `DualEngineRuntimeRouter`.
/// NOTE: `bytesPerSlot` from `llama_moe_experts_geometry` already spans all MoE layers — never multiply by `layerCount`.
public struct ResolvedModelFootprint: Codable, Sendable, Equatable {
    public let profileID: String
    /// Total on-disk weight size (main model + auxiliary / mmproj files).
    public let diskBytes: UInt64
    /// Resident non-expert weights (dense layers, embeddings, norms, audio / auxiliary weights).
    public let nonExpertResidentBytes: UInt64
    /// Resident LES expert slot bank (`bytesPerSlot * slotBank`, where `bytesPerSlot` already spans all MoE layers).
    public let slotBankBytes: UInt64
    /// LES decode window working set (0 for non-LES models).
    public let decodeWindowBytes: UInt64
    /// Multimodal vision tower bytes (0 when text-only or vision disabled).
    public let visionTowerBytes: UInt64
    /// Vision loading mode reported by the runtime/engine for these weights.
    public let visionLoadMode: VisionLoadMode
    /// Compute graph / Metal scratch headroom.
    public let computeHeadroomBytes: UInt64
    /// Optional per-token KV cache bytes override; `nil` falls back to profile estimate.
    public let kvBytesPerCell: UInt64?
    /// Fixed recurrent / Mamba / talker state bytes; `nil` falls back to profile estimate.
    public let fixedRecurrentStateBytes: UInt64?

    /// Total estimated resident non-vision weight + compute bytes (excludes vision tower and KV cache).
    public var residentWeightBytes: UInt64 {
        UnifiedMemoryEstimator.saturatingAdd(
            nonExpertResidentBytes,
            slotBankBytes,
            decodeWindowBytes,
            computeHeadroomBytes
        )
    }

    public init(
        profileID: String,
        diskBytes: UInt64,
        nonExpertResidentBytes: UInt64,
        slotBankBytes: UInt64 = 0,
        decodeWindowBytes: UInt64 = 0,
        visionTowerBytes: UInt64 = 0,
        visionLoadMode: VisionLoadMode? = nil,
        computeHeadroomBytes: UInt64 = 0,
        kvBytesPerCell: UInt64? = nil,
        fixedRecurrentStateBytes: UInt64? = nil
    ) {
        self.profileID = profileID
        self.diskBytes = diskBytes
        self.nonExpertResidentBytes = nonExpertResidentBytes
        self.slotBankBytes = slotBankBytes
        self.decodeWindowBytes = decodeWindowBytes
        self.visionTowerBytes = visionTowerBytes
        self.visionLoadMode = visionLoadMode ?? (visionTowerBytes > 0 ? .eager : .none)
        self.computeHeadroomBytes = computeHeadroomBytes
        self.kvBytesPerCell = kvBytesPerCell
        self.fixedRecurrentStateBytes = fixedRecurrentStateBytes
    }

    /// Helper for LES MoE weights: computes `slotBankBytes = bytesPerSlot * slotBank` directly
    /// without multiplying by `layerCount` (`llama_moe_experts_geometry.bytes_per_slot` already sums across layers).
    public static func les(
        profileID: String,
        diskBytes: UInt64,
        nonExpertResidentBytes: UInt64,
        bytesPerSlot: UInt64,
        slotBank: Int,
        decodeWindowBytes: UInt64 = 0,
        visionTowerBytes: UInt64 = 0,
        visionLoadMode: VisionLoadMode? = nil,
        computeHeadroomBytes: UInt64 = 0,
        kvBytesPerCell: UInt64? = nil,
        fixedRecurrentStateBytes: UInt64? = nil
    ) -> ResolvedModelFootprint {
        let slots = UInt64(max(0, slotBank))
        let (slotBytes, overflow) = bytesPerSlot.multipliedReportingOverflow(by: slots)
        return ResolvedModelFootprint(
            profileID: profileID,
            diskBytes: diskBytes,
            nonExpertResidentBytes: nonExpertResidentBytes,
            slotBankBytes: overflow ? .max : slotBytes,
            decodeWindowBytes: decodeWindowBytes,
            visionTowerBytes: visionTowerBytes,
            visionLoadMode: visionLoadMode,
            computeHeadroomBytes: computeHeadroomBytes,
            kvBytesPerCell: kvBytesPerCell,
            fixedRecurrentStateBytes: fixedRecurrentStateBytes
        )
    }
}

public enum UnifiedMemoryEstimator {
    public static let bytesPerGiB: UInt64 = 1 << 30
    private static let appShellBytes: UInt64 = 128 * 1024 * 1024

    public static func safeBudgetBytes(forDeviceMemory deviceMemoryBytes: UInt64) -> UInt64 {
        UInt64(Double(deviceMemoryBytes) * (deviceMemoryBytes >= 32 * bytesPerGiB ? 0.70 : 0.65))
    }

    public static func assess(
        profile: ModelProfile,
        nCtx: Int = 4096,
        deviceMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        footprint: ResolvedModelFootprint? = nil
    ) -> MemoryFitAssessment {
        let memory = breakdown(profile: profile, nCtx: nCtx, deviceMemoryBytes: deviceMemoryBytes, footprint: footprint)
        let level: MemoryFitLevel
        let summary: String
        let badge: String
        let constraint: MemoryFitConstraint?
        let kvPerToken = max(1, kvBytesPerToken(profile, footprint: footprint))
        let tokensWithinBudget = min(max(0, profile.contextLengthMax),
                                     Int(clamping: (memory.safeBudgetBytes - min(memory.baseBytes, memory.safeBudgetBytes)) / kvPerToken))
        if memory.baseBytes > memory.safeBudgetBytes {
            (level, summary, badge) = (.modelTooLarge, CoreL10n.string("模型所需内存已超出当前设备的安全可用空间。"), CoreL10n.string("内存不足"))
            constraint = .fixedMemoryExceedsBudget
        } else if nCtx <= 0 || nCtx > profile.contextLengthMax || memory.workloadBytes > memory.safeBudgetBytes {
            (level, summary, badge) = (.contextTooLong, CoreL10n.string("请调短对话记忆范围以适应当前内存。"), CoreL10n.string("记忆偏长"))
            if nCtx <= 0 { constraint = .invalidContextLength }
            else if nCtx > profile.contextLengthMax { constraint = .modelContextLimit(maxTokens: profile.contextLengthMax) }
            else { constraint = .contextExceedsBudget }
        } else if Double(memory.workloadBytes) >= Double(memory.safeBudgetBytes) * 0.85 {
            (level, summary, badge) = (.tight, CoreL10n.string("可以运行，但可用内存余量较少。"), CoreL10n.string("余量较紧"))
            constraint = .lowHeadroom
        } else {
            (level, summary, badge) = (.fits, CoreL10n.string("可在当前设备上顺畅运行。"), CoreL10n.string("可运行"))
            constraint = nil
        }
        return MemoryFitAssessment(level: level, estimatedTotalBytes: memory.workloadBytes,
                                   safeBudgetBytes: memory.safeBudgetBytes, deviceMemoryBytes: memory.totalBytes,
                                   summaryText: summary, badgeLabel: badge, breakdown: memory,
                                   constraint: constraint, contextTokensWithinBudget: tokensWithinBudget)
    }

    public static func breakdown(
        profile: ModelProfile,
        nCtx: Int = 4096,
        deviceMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        footprint: ResolvedModelFootprint? = nil
    ) -> UnifiedMemoryBreakdown {
        let total = deviceMemoryBytes
        let budget = safeBudgetBytes(forDeviceMemory: total)
        let weights = footprint?.residentWeightBytes ?? profile.estimatedWeightBytes
        let vision = footprint?.visionTowerBytes ?? profile.estimatedVisionEncoderBytes
        let disk = footprint?.diskBytes ?? profile.totalDiskSizeBytes
        let visionMode = footprint?.visionLoadMode ?? profile.visionLoadMode
        let fixedRecurrent = footprint?.fixedRecurrentStateBytes ?? profile.fixedRecurrentStateBytes
        // Planning estimates (not process measurements): covers fixed recurrent state plus attention KV.
        let kv = saturatingAdd(
            fixedRecurrent,
            saturatingMultiply(UInt64(max(0, nCtx)), kvBytesPerToken(profile, footprint: footprint))
        )
        let shell = appShellBytes
        let workload = saturatingAdd(weights, vision, shell, kv)
        return UnifiedMemoryBreakdown(
            weightsBytes: weights, kvCacheBytes: kv,
            multimodalEncodersBytes: vision, appShellBytes: shell,
            systemOtherBytes: total - budget, freeHeadroomBytes: budget - min(workload, budget),
            totalBytes: total, safeBudgetBytes: budget,
            diskSizeBytes: disk, visionLoadMode: visionMode
        )
    }

    /// Evaluates whether multiple models (e.g. resident O5 + a turn-based specialist) can co-reside
    /// inside the device's safe memory budget, counting `appShellBytes` once for the process.
    public static func assessCoResidency(
        entries: [(profile: ModelProfile, nCtx: Int, footprint: ResolvedModelFootprint?)],
        deviceMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> MemoryFitAssessment {
        let total = deviceMemoryBytes
        let budget = safeBudgetBytes(forDeviceMemory: total)
        var totalWeights: UInt64 = 0
        var totalVision: UInt64 = 0
        var totalKV: UInt64 = 0
        var totalDisk: UInt64 = 0
        var anyEagerVision = false
        var anyDeferredVision = false
        for entry in entries {
            let weights = entry.footprint?.residentWeightBytes ?? entry.profile.estimatedWeightBytes
            let vision = entry.footprint?.visionTowerBytes ?? entry.profile.estimatedVisionEncoderBytes
            let disk = entry.footprint?.diskBytes ?? entry.profile.totalDiskSizeBytes
            let mode = entry.footprint?.visionLoadMode ?? entry.profile.visionLoadMode
            let fixedRecurrent = entry.footprint?.fixedRecurrentStateBytes ?? entry.profile.fixedRecurrentStateBytes
            let kv = saturatingAdd(
                fixedRecurrent,
                saturatingMultiply(UInt64(max(0, entry.nCtx)), kvBytesPerToken(entry.profile, footprint: entry.footprint))
            )
            totalWeights = saturatingAdd(totalWeights, weights)
            totalVision = saturatingAdd(totalVision, vision)
            totalKV = saturatingAdd(totalKV, kv)
            totalDisk = saturatingAdd(totalDisk, disk)
            if mode == .eager { anyEagerVision = true }
            else if mode == .deferredOnFirstFrame { anyDeferredVision = true }
        }
        let shell = appShellBytes
        let workload = saturatingAdd(totalWeights, totalVision, shell, totalKV)
        let combinedVisionMode: VisionLoadMode = anyEagerVision ? .eager : (anyDeferredVision ? .deferredOnFirstFrame : .none)
        let memory = UnifiedMemoryBreakdown(
            weightsBytes: totalWeights,
            kvCacheBytes: totalKV,
            multimodalEncodersBytes: totalVision,
            appShellBytes: shell,
            systemOtherBytes: total - budget,
            freeHeadroomBytes: budget - min(workload, budget),
            totalBytes: total,
            safeBudgetBytes: budget,
            diskSizeBytes: totalDisk,
            visionLoadMode: combinedVisionMode
        )
        let level: MemoryFitLevel
        let summary: String
        let badge: String
        let constraint: MemoryFitConstraint?
        if memory.workloadBytes > memory.safeBudgetBytes {
            (level, summary, badge) = (.modelTooLarge, CoreL10n.string("同时驻留多个模型将超出当前设备的安全可用空间。"), CoreL10n.string("内存不足"))
            constraint = .fixedMemoryExceedsBudget
        } else if Double(memory.workloadBytes) >= Double(memory.safeBudgetBytes) * 0.85 {
            (level, summary, badge) = (.tight, CoreL10n.string("可以共驻，但可用内存余量较少。"), CoreL10n.string("余量较紧"))
            constraint = .lowHeadroom
        } else {
            (level, summary, badge) = (.fits, CoreL10n.string("可在当前设备上共驻运行。"), CoreL10n.string("可共驻"))
            constraint = nil
        }
        return MemoryFitAssessment(
            level: level,
            estimatedTotalBytes: memory.workloadBytes,
            safeBudgetBytes: memory.safeBudgetBytes,
            deviceMemoryBytes: memory.totalBytes,
            summaryText: summary,
            badgeLabel: badge,
            breakdown: memory,
            constraint: constraint,
            contextTokensWithinBudget: 0
        )
    }

    private static func kvBytesPerToken(_ profile: ModelProfile, footprint: ResolvedModelFootprint? = nil) -> UInt64 {
        if let resolved = footprint?.kvBytesPerCell { return resolved }
        if let override = profile.kvBytesPerCell { return override }
        if profile.id == ModelCatalog.sala9B.id { return 8 * 1024 }
        switch profile.family {
        case .textCode: return 64 * 1024
        case .visionDocs: return 24 * 1024
        case .ocrDocs: return 20 * 1024
        case .omniDuplex: return 96 * 1024
        }
    }

    fileprivate static func saturatingAdd(_ values: UInt64...) -> UInt64 {
        values.reduce(0) { sum, value in
            let (result, overflow) = sum.addingReportingOverflow(value)
            return overflow ? .max : result
        }
    }

    private static func saturatingMultiply(_ lhs: UInt64, _ rhs: UInt64) -> UInt64 {
        let (result, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        return overflow ? .max : result
    }
}

public struct TurnAttachment: Identifiable, Codable, Sendable, Equatable {
    public enum Kind: String, Codable, Sendable { case image, document }
    public let id: UUID
    public let filename: String
    public let kind: Kind
    public let byteCount: UInt64

    public let asset: MediaAssetRef?

    public init(id: UUID = UUID(), filename: String, kind: Kind, byteCount: UInt64, asset: MediaAssetRef? = nil) {
        self.id = id
        self.filename = filename
        self.kind = kind
        self.byteCount = byteCount
        self.asset = asset
    }
}

public struct TurnMetrics: Codable, Sendable, Equatable {
    public let prefillMs: Double?
    public let visionEncodeMs: Double?
    public let decodeMs: Double?
    public let ttftMs: Double?
    public let tokensPerSec: Double?
    public let outputTokens: Int?
    public let peakMemoryBytes: UInt64?

    public init(
        prefillMs: Double? = nil, visionEncodeMs: Double? = nil, decodeMs: Double? = nil,
        ttftMs: Double? = nil, tokensPerSec: Double? = nil, outputTokens: Int? = nil, peakMemoryBytes: UInt64? = nil
    ) {
        self.prefillMs = prefillMs
        self.visionEncodeMs = visionEncodeMs
        self.decodeMs = decodeMs
        self.ttftMs = ttftMs
        self.tokensPerSec = tokensPerSec
        self.outputTokens = outputTokens
        self.peakMemoryBytes = peakMemoryBytes
    }
}

public struct TurnMessage: Identifiable, Codable, Sendable, Equatable {
    public enum Role: String, Codable, Sendable { case user, assistant }
    public let id: UUID
    public let role: Role
    public let modelID: String
    public let modelShortName: String
    public internal(set) var text: String
    public internal(set) var thinkingText: String?
    public let attachments: [TurnAttachment]
    public internal(set) var metrics: TurnMetrics?
    public internal(set) var isStreaming: Bool
    public internal(set) var wasCancelled: Bool
    public let createdAt: Date
    /// Per-turn specialist dispatch steps (`I12`), always available independent of `isDeveloperMode`.
    public internal(set) var dispatchSteps: [SpecialistDispatchStep]
    /// Optional structured action trace (`I11` / `I12`), always available independent of `isDeveloperMode`.
    public internal(set) var actionTrace: TurnActionTrace?

    public init(
        id: UUID = UUID(), role: Role, modelID: String, modelShortName: String, text: String,
        thinkingText: String? = nil, attachments: [TurnAttachment] = [], metrics: TurnMetrics? = nil,
        isStreaming: Bool = false, wasCancelled: Bool = false, createdAt: Date = .now,
        dispatchSteps: [SpecialistDispatchStep] = [], actionTrace: TurnActionTrace? = nil
    ) {
        self.id = id
        self.role = role
        self.modelID = modelID
        self.modelShortName = modelShortName
        self.text = text
        self.thinkingText = thinkingText
        self.attachments = attachments
        self.metrics = metrics
        self.isStreaming = isStreaming
        self.wasCancelled = wasCancelled
        self.createdAt = createdAt
        self.dispatchSteps = dispatchSteps
        self.actionTrace = actionTrace
    }

    private enum CodingKeys: String, CodingKey {
        case id, role, modelID, modelShortName, text, thinkingText, attachments, metrics
        case isStreaming, wasCancelled, createdAt, dispatchSteps, actionTrace
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            id: try c.decode(UUID.self, forKey: .id),
            role: try c.decode(Role.self, forKey: .role),
            modelID: try c.decode(String.self, forKey: .modelID),
            modelShortName: try c.decode(String.self, forKey: .modelShortName),
            text: try c.decode(String.self, forKey: .text),
            thinkingText: try c.decodeIfPresent(String.self, forKey: .thinkingText),
            attachments: try c.decodeIfPresent([TurnAttachment].self, forKey: .attachments) ?? [],
            metrics: try c.decodeIfPresent(TurnMetrics.self, forKey: .metrics),
            isStreaming: try c.decodeIfPresent(Bool.self, forKey: .isStreaming) ?? false,
            wasCancelled: try c.decodeIfPresent(Bool.self, forKey: .wasCancelled) ?? false,
            createdAt: try c.decode(Date.self, forKey: .createdAt),
            dispatchSteps: try c.decodeIfPresent([SpecialistDispatchStep].self, forKey: .dispatchSteps) ?? [],
            actionTrace: try c.decodeIfPresent(TurnActionTrace.self, forKey: .actionTrace)
        )
        // A decoded message is a record, never a turn in flight: a turn cut short by quitting must not
        // reopen as an endless spinner or 正在准备… row.
        isStreaming = false
        for index in dispatchSteps.indices where dispatchSteps[index].isPending {
            dispatchSteps[index].settle(as: .cancelled, taskDescription: "")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id)
        try c.encode(role, forKey: .role)
        try c.encode(modelID, forKey: .modelID)
        try c.encode(modelShortName, forKey: .modelShortName)
        try c.encode(text, forKey: .text)
        try c.encodeIfPresent(thinkingText, forKey: .thinkingText)
        try c.encode(attachments, forKey: .attachments)
        try c.encodeIfPresent(metrics, forKey: .metrics)
        try c.encode(isStreaming, forKey: .isStreaming)
        try c.encode(wasCancelled, forKey: .wasCancelled)
        try c.encode(createdAt, forKey: .createdAt)
        if !dispatchSteps.isEmpty { try c.encode(dispatchSteps, forKey: .dispatchSteps) }
        try c.encodeIfPresent(actionTrace, forKey: .actionTrace)
    }

    /// Unified default-visible trace combining `dispatchSteps` and `actionTrace` (decoupled from `isDeveloperMode`).
    public var effectiveActionTrace: TurnActionTrace? {
        var combinedDispatches = dispatchSteps
        var seen = Set(combinedDispatches.map(\.id))
        if let trace = actionTrace {
            for step in trace.specialistDispatches where seen.insert(step.id).inserted {
                combinedDispatches.append(step)
            }
        }
        let items = actionTrace?.actionItems ?? []
        guard !combinedDispatches.isEmpty || !items.isEmpty else { return nil }
        return TurnActionTrace(specialistDispatches: combinedDispatches, actionItems: items)
    }

    /// Lightweight collapsed summary always rendered above the reply when specialists or actions ran (`I12`).
    public var visibleDispatchSummary: String? {
        effectiveActionTrace?.collapsedSummary
    }
}

public struct TurnMessageRequest: Sendable, Equatable {
    public let messageID: UUID
    public let modelID: String
    public let prompt: String
    public let attachments: [TurnAttachment]
    public let nCtx: Int
    /// Prior messages, including model provenance, survive explicit switches (no model-private KV reuse).
    public let history: [TurnMessage]
    /// Explicit deep-thinking preference for this turn (`nil` defers to runtime/model default).
    public let deepThinking: Bool?

    public init(messageID: UUID, modelID: String, prompt: String, attachments: [TurnAttachment] = [], nCtx: Int,
                history: [TurnMessage] = [], deepThinking: Bool? = nil) {
        self.messageID = messageID
        self.modelID = modelID
        self.prompt = prompt
        self.attachments = attachments
        self.nCtx = nCtx
        self.history = history
        self.deepThinking = deepThinking
    }
}

public struct CapabilityGapPrompt: Identifiable, Sendable, Equatable {
    public let id: UUID
    public let missingCapability: RuntimeCapability
    public let currentModelName: String
    public let suggestedModel: ModelProfile
    public let headline: String
    public let actionLabel: String
    public let pendingAttachment: TurnAttachment?
    public let wantsLiveStart: Bool

    public init(
        id: UUID = UUID(), missingCapability: RuntimeCapability, currentModelName: String, suggestedModel: ModelProfile,
        headline: String, actionLabel: String, pendingAttachment: TurnAttachment? = nil, wantsLiveStart: Bool = false
    ) {
        self.id = id
        self.missingCapability = missingCapability
        self.currentModelName = currentModelName
        self.suggestedModel = suggestedModel
        self.headline = headline
        self.actionLabel = actionLabel
        self.pendingAttachment = pendingAttachment
        self.wantsLiveStart = wantsLiveStart
    }
}

public enum TimelineEntry: Identifiable, Codable, Sendable, Equatable {
    case turnMessage(TurnMessage)
    case liveSessionCard(DualTrackRecordingRef)
    case liveEntry(LiveTranscriptEntry)
    case modelSwitch(ModelSwitchEvent)

    public var id: UUID {
        switch self {
        case .turnMessage(let message): message.id
        case .liveSessionCard(let recording): recording.id
        case .liveEntry(let entry): entry.id
        case .modelSwitch(let event): event.id
        }
    }
}

public struct ModelSwitchEvent: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public let fromModelID: String
    public let fromModelName: String
    public let toModelID: String
    public let toModelName: String
    public let timestamp: Date

    public init(id: UUID = UUID(), fromModelID: String, fromModelName: String,
                toModelID: String, toModelName: String, timestamp: Date = .now) {
        self.id = id
        self.fromModelID = fromModelID
        self.fromModelName = fromModelName
        self.toModelID = toModelID
        self.toModelName = toModelName
        self.timestamp = timestamp
    }
}

public struct ModelBenchmarkRecord: Identifiable, Sendable, Equatable {
    public let modelID: String
    public var id: String { modelID }
    public let modelName: String
    public let family: ModelFamily
    public let ttftMs: Double?
    public let tokensPerSec: Double?
    public let firstAudioMs: Double?
    public let unitTotalP50Ms: Double?
    public let rtf: Double?
    public let kvPeakUsed: Int?
    public let peakMemoryBytes: UInt64?
    public let updatedAt: Date

    public init(
        modelID: String, modelName: String, family: ModelFamily, ttftMs: Double? = nil, tokensPerSec: Double? = nil,
        firstAudioMs: Double? = nil, unitTotalP50Ms: Double? = nil, rtf: Double? = nil, kvPeakUsed: Int? = nil,
        peakMemoryBytes: UInt64? = nil, updatedAt: Date = .now
    ) {
        self.modelID = modelID
        self.modelName = modelName
        self.family = family
        self.ttftMs = ttftMs
        self.tokensPerSec = tokensPerSec
        self.firstAudioMs = firstAudioMs
        self.unitTotalP50Ms = unitTotalP50Ms
        self.rtf = rtf
        self.kvPeakUsed = kvPeakUsed
        self.peakMemoryBytes = peakMemoryBytes
        self.updatedAt = updatedAt
    }
}
