import Darwin
import Foundation
import llama

// MARK: - Metadata, Validation, and Footprint Types

nonisolated struct LESExpertGeometry: Sendable, Equatable {
    let nLayer: Int32
    let nExpert: Int32
    let nExpertUsed: Int32
    /// Total bytes for ONE expert slot summed across ALL routed MoE layers
    /// (matches `llama_moe_experts_geometry.bytes_per_slot` — never multiply by `nLayer`).
    let bytesPerSlot: UInt64

    var perLayerBytesPerSlot: UInt64 {
        bytesPerSlot / UInt64(max(1, nLayer))
    }

    /// Total on-disk bytes occupied by all routed experts across all layers.
    var totalRoutedExpertBytes: UInt64 {
        bytesPerSlot.multipliedReportingOverflow(by: UInt64(max(0, nExpert))).partialValue
    }
}

nonisolated struct GGUFModelMetadata: Sendable, Equatable {
    let url: URL
    let diskBytes: UInt64
    let architecture: String
    let modelName: String?
    let hasLESLayout: Bool
    let embeddingLength: Int
    let blockCount: Int
    let contextLength: Int
    let kvHeadCount: Int
    let headDim: Int
    let moeGeometry: LESExpertGeometry?
}

nonisolated struct MMProjMetadata: Sendable, Equatable {
    let url: URL
    let diskBytes: UInt64
    let architecture: String
    let projectorType: String?
    let projectionDim: Int
    let visionEmbeddingLength: Int
}

nonisolated struct ValidatedSpecialistModel: Sendable, Equatable {
    let model: GGUFModelMetadata
    let mmproj: MMProjMetadata?
}

/// Engine-resolved memory footprint components ready to map 1:1 into `ResolvedModelFootprint`.
nonisolated struct EngineFootprintEstimate: Sendable, Equatable {
    let diskBytes: UInt64
    let nonExpertResidentBytes: UInt64
    let slotBankBytes: UInt64
    let decodeWindowBytes: UInt64
    let kvBytes: UInt64
    let kvBytesPerCell: UInt64
    let visionBytes: UInt64
    let computeHeadroomBytes: UInt64
    let moeSlotBank: Int32
    let moeDecodeWindow: Int32
    let moePrefetchDepth: Int32

    var estimatedResidentBytes: UInt64 {
        let parts: [UInt64] = [
            nonExpertResidentBytes,
            slotBankBytes,
            decodeWindowBytes,
            kvBytes,
            visionBytes,
            computeHeadroomBytes,
        ]
        return parts.reduce(0) { acc, value in
            let (sum, overflow) = acc.addingReportingOverflow(value)
            return overflow ? UInt64.max : sum
        }
    }
}

nonisolated struct OCRNumericSpan: Sendable, Equatable {
    let text: String
    let utf8Start: Int
    let utf8End: Int
    let minProb: Double
    let lowConfidence: Bool
}

nonisolated struct TurnChatMessage: Sendable, Equatable {
    let role: String
    let content: String

    init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

nonisolated struct TurnEngineLoadConfig: Sendable, Equatable {
    let modelURL: URL
    let mmprojURL: URL?
    let contextLength: Int32
    let nGpuLayers: Int32
    let nThreads: Int32?
    let enableLES: Bool
    let moeSlotBankOverride: Int32?
    let moeDecodeWindowOverride: Int32?
    let thinkingKeep: Bool
    let loadMarker: NativeLoadMarker?

    init(
        modelURL: URL,
        mmprojURL: URL? = nil,
        contextLength: Int32 = 8192,
        nGpuLayers: Int32 = 999,
        nThreads: Int32? = nil,
        enableLES: Bool = true,
        moeSlotBankOverride: Int32? = nil,
        moeDecodeWindowOverride: Int32? = nil,
        thinkingKeep: Bool = true,
        loadMarker: NativeLoadMarker? = nil
    ) {
        self.modelURL = modelURL
        self.mmprojURL = mmprojURL
        self.contextLength = contextLength
        self.nGpuLayers = nGpuLayers
        self.nThreads = nThreads
        self.enableLES = enableLES
        self.moeSlotBankOverride = moeSlotBankOverride
        self.moeDecodeWindowOverride = moeDecodeWindowOverride
        self.thinkingKeep = thinkingKeep
        self.loadMarker = loadMarker
    }
}

nonisolated struct TurnEngineLoadedInfo: Sendable, Equatable {
    let validated: ValidatedSpecialistModel
    let actualContextLength: Int32
    let hasVision: Bool
    let lesActive: Bool
    let moeSlotBank: Int32
    let moeDecodeWindow: Int32
    let footprint: EngineFootprintEstimate
    let loadDurationMs: Double
    let physFootprintBytes: UInt64?
}

nonisolated struct TurnGenerationRequest: Sendable {
    let systemPrompt: String?
    let history: [TurnChatMessage]
    let userPrompt: String
    /// Raw encoded image bytes (JPEG/PNG/etc.), decoded strictly in memory via `mtmd_helper_bitmap_init_from_buf`.
    let imageDataList: [Data]
    let maxSliceNums: Int32?
    let deepThinking: Bool?
    let maxTokens: Int32
    let temperature: Double
    let topP: Double
    let topK: Int32
    let repeatPenalty: Double
    let recordOCRConfidence: Bool
    let ocrConfidenceThreshold: Double
    let parkExpertMemoryAfterTurn: Bool

    init(
        systemPrompt: String? = nil,
        history: [TurnChatMessage] = [],
        userPrompt: String,
        imageDataList: [Data] = [],
        maxSliceNums: Int32? = nil,
        deepThinking: Bool? = nil,
        maxTokens: Int32 = 2048,
        temperature: Double? = nil,
        topP: Double = 0.9,
        topK: Int32 = 40,
        repeatPenalty: Double = 1.05,
        recordOCRConfidence: Bool = false,
        ocrConfidenceThreshold: Double = 0.85,
        parkExpertMemoryAfterTurn: Bool = true
    ) {
        self.systemPrompt = systemPrompt
        self.history = history
        self.userPrompt = userPrompt
        self.imageDataList = imageDataList
        self.maxSliceNums = maxSliceNums
        self.deepThinking = deepThinking
        self.maxTokens = maxTokens
        self.temperature = temperature ?? (recordOCRConfidence ? 0.0 : 0.7)
        self.topP = topP
        self.topK = topK
        self.repeatPenalty = repeatPenalty
        self.recordOCRConfidence = recordOCRConfidence
        self.ocrConfidenceThreshold = ocrConfidenceThreshold
        self.parkExpertMemoryAfterTurn = parkExpertMemoryAfterTurn
    }
}

nonisolated struct TurnStreamDelta: Sendable, Equatable {
    let text: String
    let isThinking: Bool
}

nonisolated struct TurnGenerationResult: Sendable, Equatable {
    let text: String
    let thinking: String
    let outputTokens: Int32
    let cancelled: Bool
    let visionEncodeMs: Double?
    let prefillMs: Double?
    let decodeMs: Double?
    let ttftMs: Double?
    let tokensPerSec: Double?
    let ocrNumericSpans: [OCRNumericSpan]
    let parkedExpertMemory: Bool
    let peakFootprintBytes: UInt64?
    let footprintBytes: UInt64?

    var lowConfidenceOCRNumericSpans: [OCRNumericSpan] {
        ocrNumericSpans.filter(\.lowConfidence)
    }
}

nonisolated enum LlamaTurnBasedEngineError: LocalizedError, Sendable, Equatable {
    case invalidPath(String)
    case unreadableGGUF(String)
    case notATextModel(String)
    case invalidMMProj(String)
    case mmprojProjectionMismatch(expected: Int, actual: Int, projectorType: String?)
    case modelNotLoaded
    case visionNotLoaded
    case unreadableImageData
    case promptExceedsContext(tokens: Int, capacity: Int)
    case tokenizationFailed(Int32)
    case loadFailed(String)
    case decodeFailed(String)

    var errorDescription: String? {
        switch self {
        case .invalidPath(let detail):
            return "Invalid model path: \(detail)"
        case .unreadableGGUF(let path):
            return "Failed to read GGUF metadata: \(path)"
        case .notATextModel(let arch):
            return "Expected a text/multimodal LLM GGUF, got architecture '\(arch)'."
        case .invalidMMProj(let detail):
            return "Invalid vision mmproj file: \(detail)"
        case .mmprojProjectionMismatch(let expected, let actual, let projectorType):
            let kind = projectorType ?? "unknown"
            return "Incompatible vision projector (\(kind)): projection_dim=\(actual) does not match model embedding_length=\(expected)."
        case .modelNotLoaded:
            return "No specialist model is currently loaded."
        case .visionNotLoaded:
            return "Images were provided but no vision mmproj is loaded."
        case .unreadableImageData:
            return "Failed to decode in-memory image attachment."
        case .promptExceedsContext(let tokens, let capacity):
            return "Prompt length (\(tokens) tokens) exceeds loaded context window (\(capacity))."
        case .tokenizationFailed(let code):
            return "Prompt tokenization failed (code=\(code))."
        case .loadFailed(let detail):
            return "Failed to load specialist model: \(detail)"
        case .decodeFailed(let detail):
            return "Specialist inference failed: \(detail)"
        }
    }
}

// MARK: - GGUF Inspection & Filename Normalization

nonisolated enum GGUFModelInspector {
    /// Normalizes filename variants (`LCO-` prefix and `_` <-> `.`) for model catalog matching.
    static func normalizeFilenameForMatch(_ filename: String) -> String {
        var lower = filename.lowercased()
        if lower.hasPrefix("lco-") {
            lower.removeFirst(4)
        }
        return lower.replacingOccurrences(of: "_", with: ".")
    }

    static func filenamesMatchNormalized(_ lhs: String, _ rhs: String) -> Bool {
        normalizeFilenameForMatch(lhs) == normalizeFilenameForMatch(rhs)
    }

    static func fileSizeBytes(at url: URL) -> UInt64 {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let number = attrs[.size] as? NSNumber
        else { return 0 }
        return number.uint64Value
    }

    static func inspectModel(at url: URL) throws -> GGUFModelMetadata {
        let path = url.path
        guard FileManager.default.fileExists(atPath: path) else {
            throw LlamaTurnBasedEngineError.invalidPath(path)
        }
        let params = gguf_init_params(no_alloc: true, ctx: nil)
        guard let ctx = path.withCString({ gguf_init_from_file($0, params) }) else {
            throw LlamaTurnBasedEngineError.unreadableGGUF(url.lastPathComponent)
        }
        defer { gguf_free(ctx) }

        let arch = readString(ctx, key: "general.architecture") ?? ""
        if arch == "clip" {
            throw LlamaTurnBasedEngineError.notATextModel(arch)
        }
        let name = readString(ctx, key: "general.name")
        let hasLES = gguf_find_key(ctx, "les.moe.layout") >= 0
        let embeddingLength = readInt(ctx, key: "\(arch).embedding_length") ?? 0
        let blockCount = readInt(ctx, key: "\(arch).block_count") ?? 0
        let contextLength = readInt(ctx, key: "\(arch).context_length") ?? 4096
        let headCount = readInt(ctx, key: "\(arch).attention.head_count") ?? 0
        let kvHeadCount = readInt(ctx, key: "\(arch).attention.head_count_kv") ?? headCount
        let keyLength = readInt(ctx, key: "\(arch).attention.key_length")
        let headDim: Int = {
            if let keyLength, keyLength > 0 { return keyLength }
            if headCount > 0, embeddingLength > 0 { return embeddingLength / headCount }
            return 128
        }()

        var geom: LESExpertGeometry?
        if hasLES {
            var raw = llama_moe_experts_geometry()
            let ok = path.withCString { llama_moe_experts_geometry_from_file($0, &raw) }
            if ok, raw.n_layer > 0, raw.n_expert > 0, raw.n_expert_used > 0, raw.bytes_per_slot > 0 {
                geom = LESExpertGeometry(
                    nLayer: raw.n_layer,
                    nExpert: raw.n_expert,
                    nExpertUsed: raw.n_expert_used,
                    bytesPerSlot: UInt64(raw.bytes_per_slot)
                )
            }
        }

        return GGUFModelMetadata(
            url: url.standardizedFileURL,
            diskBytes: fileSizeBytes(at: url),
            architecture: arch,
            modelName: name,
            hasLESLayout: hasLES,
            embeddingLength: embeddingLength,
            blockCount: blockCount,
            contextLength: contextLength,
            kvHeadCount: kvHeadCount,
            headDim: headDim,
            moeGeometry: geom
        )
    }

    static func inspectMMProj(at url: URL) throws -> MMProjMetadata {
        let path = url.path
        guard FileManager.default.fileExists(atPath: path) else {
            throw LlamaTurnBasedEngineError.invalidMMProj("missing file \(url.lastPathComponent)")
        }
        let params = gguf_init_params(no_alloc: true, ctx: nil)
        guard let ctx = path.withCString({ gguf_init_from_file($0, params) }) else {
            throw LlamaTurnBasedEngineError.invalidMMProj("unreadable GGUF \(url.lastPathComponent)")
        }
        defer { gguf_free(ctx) }

        let arch = readString(ctx, key: "general.architecture") ?? ""
        let projectorType = readString(ctx, key: "clip.projector_type")
        guard arch == "clip" || projectorType != nil else {
            throw LlamaTurnBasedEngineError.invalidMMProj(
                "\(url.lastPathComponent) is not a vision projector (architecture='\(arch)')"
            )
        }
        let projectionDim = readInt(ctx, key: "clip.vision.projection_dim") ?? 0
        let visionEmbedding = readInt(ctx, key: "clip.vision.embedding_length") ?? 0
        return MMProjMetadata(
            url: url.standardizedFileURL,
            diskBytes: fileSizeBytes(at: url),
            architecture: arch,
            projectorType: projectorType,
            projectionDim: projectionDim,
            visionEmbeddingLength: visionEmbedding
        )
    }

    static func validatePair(modelURL: URL, mmprojURL: URL?) throws -> ValidatedSpecialistModel {
        let model = try inspectModel(at: modelURL)
        guard let mmprojURL else {
            return ValidatedSpecialistModel(model: model, mmproj: nil)
        }
        let mmproj = try inspectMMProj(at: mmprojURL)
        guard mmproj.projectionDim > 0 else {
            throw LlamaTurnBasedEngineError.invalidMMProj(
                "\(mmprojURL.lastPathComponent) declares projection_dim=0 (projector_type='\(mmproj.projectorType ?? "unknown")')"
            )
        }
        if model.embeddingLength > 0, mmproj.projectionDim != model.embeddingLength {
            throw LlamaTurnBasedEngineError.mmprojProjectionMismatch(
                expected: model.embeddingLength,
                actual: mmproj.projectionDim,
                projectorType: mmproj.projectorType
            )
        }
        return ValidatedSpecialistModel(model: model, mmproj: mmproj)
    }

    /// Discovers and validates a specialist model (+ optional mmproj) from either a directory or a `.gguf` file URL.
    static func validateImportURL(
        _ url: URL,
        preferredModelFilename: String? = nil,
        preferredMMProjFilename: String? = nil
    ) throws -> ValidatedSpecialistModel {
        guard url.isFileURL else {
            throw LlamaTurnBasedEngineError.invalidPath("non-file URL")
        }
        let resolved = url.resolvingSymlinksInPath()
        let isFile = (try? resolved.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
        let directory = (isFile ? resolved.deletingLastPathComponent() : resolved).standardizedFileURL
        let entries = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        )
        let ggufs = entries.filter { $0.pathExtension.lowercased() == "gguf" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        let modelURL: URL
        if isFile, resolved.pathExtension.lowercased() == "gguf",
           !resolved.lastPathComponent.lowercased().hasPrefix("mmproj") {
            modelURL = resolved
        } else {
            let candidates = ggufs.filter {
                let lower = $0.lastPathComponent.lowercased()
                return !lower.hasPrefix("mmproj")
                    && !lower.hasPrefix("minicpm-o-")
                    && !lower.hasPrefix("dspark-")
            }
            if let preferred = preferredModelFilename,
               let exact = candidates.first(where: { filenamesMatchNormalized($0.lastPathComponent, preferred) }) {
                modelURL = exact
            } else if let les = candidates.first(where: { $0.lastPathComponent.lowercased().contains("-les.") }) {
                modelURL = les
            } else if let first = candidates.first {
                modelURL = first
            } else {
                throw LlamaTurnBasedEngineError.invalidPath("no specialist .gguf file found in \(directory.lastPathComponent)")
            }
        }

        let mmprojCandidates = ggufs.filter { $0.lastPathComponent.lowercased().hasPrefix("mmproj") }
        let mmprojURL: URL? = {
            if let preferred = preferredMMProjFilename,
               let exact = mmprojCandidates.first(where: { filenamesMatchNormalized($0.lastPathComponent, preferred) }) {
                return exact
            }
            if let standard = mmprojCandidates.first(where: { $0.lastPathComponent.lowercased() == "mmproj-model-f16.gguf" }) {
                return standard
            }
            return mmprojCandidates.first
        }()
        return try validatePair(modelURL: modelURL, mmprojURL: mmprojURL)
    }

    /// Inspects a Token2Wav `prompt_cache.gguf` tensor header to infer its diffusion step count (`ne.2 / 16`).
    /// Returns `nil` when the file is missing, invalid, or lacks `prompt_cache.estimator_cnn_cache`.
    static func token2WavPromptCacheSteps(at url: URL) -> Int? {
        let path = url.path
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDir), !isDir.boolValue else {
            return nil
        }
        var ggmlCtx: OpaquePointer?
        let ggufCtx: OpaquePointer? = withUnsafeMutablePointer(to: &ggmlCtx) { ctxPtr in
            let params = gguf_init_params(no_alloc: true, ctx: ctxPtr)
            return path.withCString { gguf_init_from_file($0, params) }
        }
        defer {
            if let ggmlCtx { ggml_free(ggmlCtx) }
            if let ggufCtx { gguf_free(ggufCtx) }
        }
        guard ggufCtx != nil, let ggmlCtx else {
            return nil
        }
        guard let tensor = "prompt_cache.estimator_cnn_cache".withCString({ ggml_get_tensor(ggmlCtx, $0) }) else {
            return nil
        }
        let ne2 = tensor.pointee.ne.2
        guard ne2 > 0, ne2 % 16 == 0 else {
            return nil
        }
        return Int(ne2 / 16)
    }

    /// Computes desktop LES slot parameters and accurate resident memory footprint
    /// without double-multiplying `n_layer`.
    static func resolveLESAndFootprint(
        validated: ValidatedSpecialistModel,
        contextLength: Int32,
        enableLES: Bool,
        moeSlotBankOverride: Int32? = nil,
        moeDecodeWindowOverride: Int32? = nil,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> EngineFootprintEstimate {
        let model = validated.model
        let visionBytes = validated.mmproj?.diskBytes ?? 0
        let totalDiskBytes = model.diskBytes + visionBytes

        let kvBytesPerCell: UInt64 = {
            if model.blockCount > 0, model.kvHeadCount > 0, model.headDim > 0 {
                // K + V in fp16 (2 bytes each) across all layers: 2 * 2 * n_layer * n_kv_head * head_dim.
                return UInt64(4) * UInt64(model.blockCount) * UInt64(model.kvHeadCount) * UInt64(model.headDim)
            }
            return 20_480
        }()
        let kvBytes = kvBytesPerCell * UInt64(max(0, contextLength))

        guard model.hasLESLayout, enableLES, let geom = model.moeGeometry else {
            let computeHeadroom: UInt64 = 512 * 1024 * 1024
            return EngineFootprintEstimate(
                diskBytes: totalDiskBytes,
                nonExpertResidentBytes: model.diskBytes,
                slotBankBytes: 0,
                decodeWindowBytes: 0,
                kvBytes: kvBytes,
                kvBytesPerCell: kvBytesPerCell,
                visionBytes: visionBytes,
                computeHeadroomBytes: computeHeadroom,
                moeSlotBank: 0,
                moeDecodeWindow: 0,
                moePrefetchDepth: 0
            )
        }

        // `geom.bytesPerSlot` already spans ALL `geom.nLayer` routed layers.
        let maxBank = max(geom.nExpertUsed, 32 * max(1, geom.nLayer))
        let requestedBank = moeSlotBankOverride ?? geom.nExpert
        let slotBank = min(max(requestedBank, geom.nExpertUsed), maxBank)

        let totalRoutedExpertBytes = geom.totalRoutedExpertBytes
        let nonExpertResidentBytes = model.diskBytes > totalRoutedExpertBytes
            ? (model.diskBytes - totalRoutedExpertBytes)
            : 0

        // Shared bank allocates `slotBank` single-layer slots (see `src/llama-model.cpp:1402`).
        let slotBankBytes = geom.perLayerBytesPerSlot * UInt64(slotBank)
        let computeHeadroom: UInt64 = 768 * 1024 * 1024

        let decodeWindow: Int32 = {
            if let override = moeDecodeWindowOverride {
                return max(0, min(1024, override))
            }
            // Reserve 55% of desktop unified memory for the active specialist, subtract base resident cost,
            // and size per-layer decode window cleanly for 16 GB / 32 GB+ Apple Silicon Macs.
            let budget = UInt64(Double(physicalMemoryBytes) * 0.55)
            let baseCost = nonExpertResidentBytes + slotBankBytes + visionBytes + kvBytes + computeHeadroom
            guard budget > baseCost, geom.bytesPerSlot > 0 else { return 0 }
            let totalWindowSlots = Int32((budget - baseCost) / geom.bytesPerSlot)
            let cacheSlots = totalWindowSlots - geom.nExpertUsed
            guard cacheSlots >= 8 else { return 0 }
            let targetCap: Int32 = physicalMemoryBytes >= 24 * 1_073_741_824 ? 32 : 16
            let aligned = (min(targetCap, cacheSlots) / 8) * 8
            return max(8, aligned)
        }()

        let prefetchDepth: Int32 = decodeWindow > 0 ? geom.nExpertUsed : 0
        // Decode window + lookahead prefetch spans ALL routed layers, so multiply directly by `bytesPerSlot`.
        let decodeWindowBytes = UInt64(decodeWindow + prefetchDepth) * geom.bytesPerSlot

        return EngineFootprintEstimate(
            diskBytes: totalDiskBytes,
            nonExpertResidentBytes: nonExpertResidentBytes,
            slotBankBytes: slotBankBytes,
            decodeWindowBytes: decodeWindowBytes,
            kvBytes: kvBytes,
            kvBytesPerCell: kvBytesPerCell,
            visionBytes: visionBytes,
            computeHeadroomBytes: computeHeadroom,
            moeSlotBank: slotBank,
            moeDecodeWindow: decodeWindow,
            moePrefetchDepth: prefetchDepth
        )
    }

    // MARK: - Private GGUF Helpers

    private static func readString(_ ctx: OpaquePointer, key: String) -> String? {
        let id = key.withCString { gguf_find_key(ctx, $0) }
        guard id >= 0, gguf_get_kv_type(ctx, id) == GGUF_TYPE_STRING,
              let ptr = gguf_get_val_str(ctx, id)
        else { return nil }
        return String(cString: ptr)
    }

    private static func readInt(_ ctx: OpaquePointer, key: String) -> Int? {
        let id = key.withCString { gguf_find_key(ctx, $0) }
        guard id >= 0 else { return nil }
        switch gguf_get_kv_type(ctx, id) {
        case GGUF_TYPE_UINT32: return Int(gguf_get_val_u32(ctx, id))
        case GGUF_TYPE_INT32:  return Int(gguf_get_val_i32(ctx, id))
        case GGUF_TYPE_UINT64: return Int(truncatingIfNeeded: gguf_get_val_u64(ctx, id))
        case GGUF_TYPE_INT64:  return Int(truncatingIfNeeded: gguf_get_val_i64(ctx, id))
        case GGUF_TYPE_UINT16: return Int(gguf_get_val_u16(ctx, id))
        case GGUF_TYPE_INT16:  return Int(gguf_get_val_i16(ctx, id))
        default:               return nil
        }
    }
}

// MARK: - Streaming Text / Thinking / OCR Confidence Helpers

/// Buffers partial multi-byte UTF-8 sequences across BPE token pieces.
nonisolated struct UTF8StreamBuffer: Sendable {
    private var pending: [UInt8] = []

    mutating func push(_ bytes: UnsafeBufferPointer<UInt8>) -> String {
        pending.append(contentsOf: bytes)
        var validEnd = 0
        let count = pending.count
        while validEnd < count {
            let c = pending[validEnd]
            let need: Int
            if (c & 0x80) == 0x00 { need = 1 }
            else if (c & 0xE0) == 0xC0 { need = 2 }
            else if (c & 0xF0) == 0xE0 { need = 3 }
            else if (c & 0xF8) == 0xF0 { need = 4 }
            else {
                validEnd += 1
                continue
            }
            if validEnd + need > count {
                break
            }
            validEnd += need
        }
        guard validEnd > 0 else { return "" }
        let ready = String(decoding: pending[..<validEnd], as: UTF8.self)
        pending.removeFirst(validEnd)
        return ready
    }

    mutating func flush() -> String {
        guard !pending.isEmpty else { return "" }
        let tail = String(decoding: pending, as: UTF8.self)
        pending.removeAll(keepingCapacity: false)
        return tail
    }
}

/// Splits `<think>...</think>` blocks cleanly across arbitrary token boundaries.
nonisolated struct ThinkingTagSplitter: Sendable {
    private static let openTag = "<think>"
    private static let closeTag = "</think>"

    private var inThinking: Bool
    private var buffer = ""

    init(initiallyThinking: Bool) {
        self.inThinking = initiallyThinking
    }

    mutating func push(_ chunk: String) -> [TurnStreamDelta] {
        guard !chunk.isEmpty else { return [] }
        buffer.append(chunk)
        return drain(finalFlush: false)
    }

    mutating func flush() -> [TurnStreamDelta] {
        drain(finalFlush: true)
    }

    private mutating func drain(finalFlush: Bool) -> [TurnStreamDelta] {
        var out: [TurnStreamDelta] = []
        while !buffer.isEmpty {
            let target = inThinking ? Self.closeTag : Self.openTag
            if let range = buffer.range(of: target) {
                let prefix = String(buffer[..<range.lowerBound])
                if !prefix.isEmpty {
                    out.append(TurnStreamDelta(text: prefix, isThinking: inThinking))
                }
                var eraseEnd = range.upperBound
                let closingThink = inThinking
                if closingThink {
                    while eraseEnd < buffer.endIndex, buffer[eraseEnd] == "\n" || buffer[eraseEnd] == "\r" {
                        eraseEnd = buffer.index(after: eraseEnd)
                    }
                } else if eraseEnd < buffer.endIndex, buffer[eraseEnd] == "\n" {
                    eraseEnd = buffer.index(after: eraseEnd)
                }
                buffer.removeSubrange(..<eraseEnd)
                inThinking.toggle()
                continue
            }

            if finalFlush {
                out.append(TurnStreamDelta(text: buffer, isThinking: inThinking))
                buffer.removeAll(keepingCapacity: false)
                break
            }

            let keep = Self.partialSuffixMatchUTF8Count(text: buffer, tag: target)
            let utf8Count = buffer.utf8.count
            let emitCount = utf8Count - keep
            if emitCount > 0 {
                let cutIndex = buffer.utf8.index(buffer.startIndex, offsetBy: emitCount)
                let emitted = String(buffer[..<cutIndex])
                if !emitted.isEmpty {
                    out.append(TurnStreamDelta(text: emitted, isThinking: inThinking))
                }
                buffer.removeSubrange(..<cutIndex)
            }
            break
        }
        return out
    }

    private static func partialSuffixMatchUTF8Count(text: String, tag: String) -> Int {
        let textBytes = Array(text.utf8)
        let tagBytes = Array(tag.utf8)
        let maxLen = min(textBytes.count, tagBytes.count - 1)
        guard maxLen > 0 else { return 0 }
        for len in stride(from: maxLen, through: 1, by: -1) {
            if textBytes[(textBytes.count - len)...].elementsEqual(tagBytes[..<len]) {
                return len
            }
        }
        return 0
    }
}

/// Ported from `TurnBasedHelper/main.cpp:348-430`: tracks minimum token softmax probability
/// across numeric spans in visible OCR output for low-confidence verification hints.
nonisolated struct OCRNumericSpanTracker: Sendable {
    private let threshold: Double
    private var utf8Offset = 0
    private var runStart = 0
    private var runBytes: [UInt8] = []
    private var runProbs: [Double] = []
    private var spans: [OCRNumericSpan] = []

    init(threshold: Double = 0.85) {
        self.threshold = threshold
    }

    mutating func push(visibleText: String, tokenProb: Double) {
        for byte in visibleText.utf8 {
            if Self.isNumericSpanByte(byte) {
                if runBytes.isEmpty {
                    runStart = utf8Offset
                }
                runBytes.append(byte)
                runProbs.append(tokenProb)
            } else {
                flushRun()
            }
            utf8Offset += 1
        }
    }

    mutating func finalize() -> [OCRNumericSpan] {
        flushRun()
        return spans
    }

    private static func isDigit(_ byte: UInt8) -> Bool {
        byte >= UInt8(ascii: "0") && byte <= UInt8(ascii: "9")
    }

    private static func isNumericSpanByte(_ byte: UInt8) -> Bool {
        isDigit(byte)
            || byte == UInt8(ascii: ".")
            || byte == UInt8(ascii: ",")
            || byte == UInt8(ascii: "%")
            || byte == UInt8(ascii: "-")
            || byte == UInt8(ascii: "+")
    }

    private mutating func flushRun() {
        guard !runBytes.isEmpty else { return }
        var lo = 0
        var hi = runBytes.count
        while lo < hi,
              runBytes[lo] == UInt8(ascii: ".")
                || runBytes[lo] == UInt8(ascii: ",")
                || runBytes[lo] == UInt8(ascii: "%") {
            lo += 1
        }
        while hi > lo,
              runBytes[hi - 1] == UInt8(ascii: ".")
                || runBytes[hi - 1] == UInt8(ascii: ",")
                || runBytes[hi - 1] == UInt8(ascii: "-")
                || runBytes[hi - 1] == UInt8(ascii: "+") {
            hi -= 1
        }

        var hasDigit = false
        var minProb = 1.0
        for i in lo..<hi {
            if Self.isDigit(runBytes[i]) { hasDigit = true }
            if runProbs[i] < minProb { minProb = runProbs[i] }
        }

        if hasDigit, hi > lo {
            let spanText = String(decoding: runBytes[lo..<hi], as: UTF8.self)
            spans.append(OCRNumericSpan(
                text: spanText,
                utf8Start: runStart + lo,
                utf8End: runStart + hi,
                minProb: minProb,
                lowConfidence: minProb < threshold
            ))
        }

        runBytes.removeAll(keepingCapacity: true)
        runProbs.removeAll(keepingCapacity: true)
    }
}

// MARK: - In-Process Turn-Based Engine Actor

/// In-process turn-based specialist engine using `llama` + `mtmd` + per-model LES directly from
/// `llama.xcframework`.
///
/// - Uses `NativeEngineCoordinator.shared` for single `llama_backend_init()` and serialized scheduling.
/// - Never calls `setenv("LLAMA_MOE_*", ...)` and never calls `llama_backend_free()`.
/// - Supports off-actor immediate cancellation via `cancelCurrentTurn()`.
actor LlamaTurnBasedEngine {
    private let coordinator: NativeEngineCoordinator
    private let cancelTokenLock = NSLock()
    private nonisolated(unsafe) var activeCancelToken: EngineCancellationToken?

    private var model: OpaquePointer?
    private var context: OpaquePointer?
    private var mtmdContext: OpaquePointer?
    private var vocab: OpaquePointer?
    private var loadedInfo: TurnEngineLoadedInfo?
    private var thinkingKeep = true

    init(coordinator: NativeEngineCoordinator = .shared) {
        self.coordinator = coordinator
    }

    isolated deinit {
        unloadLocked()
    }

    /// Off-actor cancellation (`I4`): flips the active per-turn atomic/lock-protected flag immediately
    /// without queueing behind a blocking `generate` call on this actor.
    nonisolated func cancelCurrentTurn() {
        cancelTokenLock.lock()
        let token = activeCancelToken
        cancelTokenLock.unlock()
        token?.cancel()
    }

    private func setActiveCancelToken(_ token: EngineCancellationToken) {
        cancelTokenLock.lock()
        activeCancelToken = token
        cancelTokenLock.unlock()
    }

    private func clearActiveCancelToken(_ token: EngineCancellationToken) {
        cancelTokenLock.lock()
        if activeCancelToken === token {
            activeCancelToken = nil
        }
        cancelTokenLock.unlock()
    }

    func currentLoadedInfo() -> TurnEngineLoadedInfo? {
        loadedInfo
    }

    var isLoaded: Bool {
        model != nil && context != nil
    }

    // MARK: - Load / Unload

    func load(_ config: TurnEngineLoadConfig) async throws -> TurnEngineLoadedInfo {
        let validated = try GGUFModelInspector.validatePair(
            modelURL: config.modelURL,
            mmprojURL: config.mmprojURL
        )
        guard config.contextLength > 0, config.contextLength <= 262_144 else {
            throw LlamaTurnBasedEngineError.loadFailed("contextLength \(config.contextLength) out of range")
        }

        return try await coordinator.withSerializedOperation(kind: .specialistLoad) {
            try self.loadLocked(config: config, validated: validated)
        }
    }

    func unload() async {
        _ = try? await coordinator.withSerializedOperation(kind: .specialistUnload) {
            self.unloadLocked()
        }
    }

    private func loadLocked(
        config: TurnEngineLoadConfig,
        validated: ValidatedSpecialistModel
    ) throws -> TurnEngineLoadedInfo {
        coordinator.ensureBackendInitialized()
        unloadLocked()

        let footprint = GGUFModelInspector.resolveLESAndFootprint(
            validated: validated,
            contextLength: config.contextLength,
            enableLES: config.enableLES,
            moeSlotBankOverride: config.moeSlotBankOverride,
            moeDecodeWindowOverride: config.moeDecodeWindowOverride
        )

        if let marker = config.loadMarker {
            try marker.begin()
        }
        defer {
            config.loadMarker?.clear()
        }

        let startNs = DispatchTime.now().uptimeNanoseconds

        var mparams = llama_model_default_params()
        mparams.n_gpu_layers = config.nGpuLayers
        mparams.use_mmap = true
        if footprint.moeSlotBank > 0 {
            mparams.moe_slot_bank = footprint.moeSlotBank
            mparams.moe_decode_window = footprint.moeDecodeWindow
            mparams.moe_prefill_resident = footprint.moeDecodeWindow > 0 ? min(footprint.moeDecodeWindow, 32) : 0
        } else {
            mparams.moe_slot_bank = 0
            mparams.moe_decode_window = 0
            mparams.moe_prefill_resident = 0
        }

        let loadedModel = validated.model.url.path.withCString { pathPtr in
            llama_model_load_from_file(pathPtr, mparams)
        }
        guard let loadedModel else {
            throw LlamaTurnBasedEngineError.loadFailed("llama_model_load_from_file returned nil for \(validated.model.url.lastPathComponent)")
        }

        let threads = config.nThreads ?? Int32(min(max(2, ProcessInfo.processInfo.activeProcessorCount - 2), 8))
        var cparams = llama_context_default_params()
        cparams.n_ctx = UInt32(config.contextLength)
        let batch = UInt32(min(Int32(512), config.contextLength))
        cparams.n_batch = batch
        cparams.n_ubatch = batch
        cparams.n_threads = threads
        cparams.n_threads_batch = threads
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
        cparams.no_perf = true
        cparams.abort_callback = nil
        cparams.abort_callback_data = nil

        guard let loadedContext = llama_init_from_model(loadedModel, cparams) else {
            llama_model_free(loadedModel)
            throw LlamaTurnBasedEngineError.loadFailed("llama_init_from_model returned nil")
        }

        var loadedMTMD: OpaquePointer?
        if let mmproj = validated.mmproj {
            var vparams = mtmd_context_params_default()
            vparams.use_gpu = (config.nGpuLayers != 0)
            vparams.print_timings = false
            vparams.n_threads = threads
            vparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
            vparams.warmup = false
            loadedMTMD = mmproj.url.path.withCString { pathPtr in
                mtmd_init_from_file(pathPtr, loadedModel, vparams)
            }
            guard loadedMTMD != nil else {
                llama_free(loadedContext)
                llama_model_free(loadedModel)
                throw LlamaTurnBasedEngineError.loadFailed("mtmd_init_from_file returned nil for \(mmproj.url.lastPathComponent)")
            }
        }

        self.model = loadedModel
        self.context = loadedContext
        self.mtmdContext = loadedMTMD
        self.vocab = llama_model_get_vocab(loadedModel)
        self.thinkingKeep = config.thinkingKeep

        let actualCtx = Int32(llama_n_ctx(loadedContext))
        let loadMs = Double(DispatchTime.now().uptimeNanoseconds - startNs) / 1e6
        let info = TurnEngineLoadedInfo(
            validated: validated,
            actualContextLength: actualCtx,
            hasVision: loadedMTMD != nil,
            lesActive: footprint.moeSlotBank > 0,
            moeSlotBank: footprint.moeSlotBank,
            moeDecodeWindow: footprint.moeDecodeWindow,
            footprint: footprint,
            loadDurationMs: loadMs,
            physFootprintBytes: NativeEngineCoordinator.currentPhysFootprintBytes()
        )
        self.loadedInfo = info
        return info
    }

    private func unloadLocked() {
        cancelCurrentTurn()
        if let context {
            llama_moe_park_expert_memory(context)
        }
        if let mtmdContext {
            mtmd_free(mtmdContext)
            self.mtmdContext = nil
        }
        if let context {
            llama_free(context)
            self.context = nil
        }
        if let model {
            llama_model_free(model)
            self.model = nil
        }
        self.vocab = nil
        self.loadedInfo = nil
    }

    // MARK: - Generation

    func generate(
        _ request: TurnGenerationRequest,
        cancelToken: EngineCancellationToken = EngineCancellationToken(),
        onDelta: @Sendable (TurnStreamDelta) -> Void = { _ in }
    ) async throws -> TurnGenerationResult {
        guard model != nil, context != nil, vocab != nil else {
            throw LlamaTurnBasedEngineError.modelNotLoaded
        }
        if !request.imageDataList.isEmpty, mtmdContext == nil {
            throw LlamaTurnBasedEngineError.visionNotLoaded
        }

        return try await coordinator.withSerializedOperation(kind: .specialistTurn) {
            try self.executeGenerateLocked(request, cancelToken: cancelToken, onDelta: onDelta)
        }
    }

    private func executeGenerateLocked(
        _ request: TurnGenerationRequest,
        cancelToken: EngineCancellationToken,
        onDelta: @Sendable (TurnStreamDelta) -> Void
    ) throws -> TurnGenerationResult {
        guard let model, let context, let vocab else {
            throw LlamaTurnBasedEngineError.modelNotLoaded
        }

        let turnStartNs = DispatchTime.now().uptimeNanoseconds
        var peakFootprint = NativeEngineCoordinator.currentPhysFootprintBytes()
        func recordPeak() {
            if let current = NativeEngineCoordinator.currentPhysFootprintBytes() {
                peakFootprint = max(peakFootprint ?? current, current)
            }
        }

        if cancelToken.isCancelled || Task.isCancelled {
            return TurnGenerationResult(
                text: "",
                thinking: "",
                outputTokens: 0,
                cancelled: true,
                visionEncodeMs: nil,
                prefillMs: nil,
                decodeMs: nil,
                ttftMs: nil,
                tokensPerSec: nil,
                ocrNumericSpans: [],
                parkedExpertMemory: false,
                peakFootprintBytes: peakFootprint,
                footprintBytes: NativeEngineCoordinator.currentPhysFootprintBytes()
            )
        }

        setActiveCancelToken(cancelToken)
        defer { clearActiveCancelToken(cancelToken) }

        return try withExtendedLifetime(cancelToken) {
            llama_set_abort_callback(
                context,
                EngineCancellationToken.cAbortCallback,
                Unmanaged.passUnretained(cancelToken).toOpaque()
            )
            defer { llama_set_abort_callback(context, nil, nil) }

            // Clear KV cache per turn so prior conversations never leak across switches.
            if let mem = llama_get_memory(context) {
                llama_memory_clear(mem, true)
            }

        let marker = mtmd_default_marker().map { String(cString: $0) } ?? "<__media__>"
        var userContent = request.userPrompt
        if !request.imageDataList.isEmpty {
            let existingCount = Self.countOccurrences(of: marker, in: userContent)
            if existingCount < request.imageDataList.count {
                let prefix = String(repeating: marker, count: request.imageDataList.count - existingCount)
                userContent = prefix + userContent
            }
        }

        let formattedPrompt = Self.buildFormattedPrompt(
            model: model,
            systemPrompt: request.systemPrompt,
            history: request.history,
            userContent: userContent,
            deepThinking: request.deepThinking,
            thinkingKeep: thinkingKeep
        )

        var nPast: llama_pos = 0
        var visionEncodeMs: Double?
        var prefillMs: Double?
        var decodeMs: Double?
        var ttftMs: Double?
        var outputTokens: Int32 = 0
        var cancelled = false
        var answerText = ""
        var thinkingText = ""

        let nBatch = Int32(llama_n_batch(context))
        let ctxLimit = Int32(llama_n_ctx(context))

        // MARK: Prefill (Multimodal or Text)
        if !request.imageDataList.isEmpty {
            guard let mtmdContext else {
                throw LlamaTurnBasedEngineError.visionNotLoaded
            }
            if let maxSlices = request.maxSliceNums, maxSlices > 0 {
                mtmd_set_image_max_slice_nums(mtmdContext, maxSlices)
            }

            var bitmaps: [OpaquePointer?] = []
            bitmaps.reserveCapacity(request.imageDataList.count)
            defer {
                for bmp in bitmaps where bmp != nil {
                    mtmd_bitmap_free(bmp)
                }
            }
            for imageData in request.imageDataList {
                guard !imageData.isEmpty else {
                    throw LlamaTurnBasedEngineError.unreadableImageData
                }
                let bitmap: OpaquePointer? = imageData.withUnsafeBytes { rawBuf in
                    guard let base = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return nil }
                    return mtmd_helper_bitmap_init_from_buf(mtmdContext, base, imageData.count)
                }
                guard let bitmap else {
                    throw LlamaTurnBasedEngineError.unreadableImageData
                }
                bitmaps.append(bitmap)
            }

            guard let chunks = mtmd_input_chunks_init() else {
                throw LlamaTurnBasedEngineError.decodeFailed("mtmd_input_chunks_init returned nil")
            }
            defer { mtmd_input_chunks_free(chunks) }

            let tokRC: Int32 = formattedPrompt.withCString { cText in
                var input = mtmd_input_text(text: cText, add_special: true, parse_special: true)
                return bitmaps.withUnsafeMutableBufferPointer { buf in
                    mtmd_tokenize(mtmdContext, chunks, &input, buf.baseAddress, buf.count)
                }
            }
            guard tokRC == 0 else {
                throw LlamaTurnBasedEngineError.tokenizationFailed(tokRC)
            }

            let totalPromptTokens = Int(mtmd_helper_get_n_tokens(chunks))
            guard totalPromptTokens < Int(ctxLimit) else {
                throw LlamaTurnBasedEngineError.promptExceedsContext(tokens: totalPromptTokens, capacity: Int(ctxLimit))
            }

            var accumVisionMs = 0.0
            var accumTextMs = 0.0
            let chunkCount = mtmd_input_chunks_size(chunks)
            for i in 0..<chunkCount {
                if cancelToken.isCancelled || Task.isCancelled {
                    cancelled = true
                    break
                }
                guard let chunk = mtmd_input_chunks_get(chunks, i) else { continue }
                let isMedia = mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_TEXT
                let logitsLast = (i + 1 == chunkCount)
                let c0 = DispatchTime.now().uptimeNanoseconds
                var nextPast = nPast
                let rc = mtmd_helper_eval_chunk_single(
                    mtmdContext, context, chunk, nPast, 0, nBatch, logitsLast, &nextPast
                )
                let dt = Double(DispatchTime.now().uptimeNanoseconds - c0) / 1e6
                if isMedia { accumVisionMs += dt } else { accumTextMs += dt }
                if rc != 0 {
                    if rc == 2 || cancelToken.isCancelled || Task.isCancelled {
                        cancelled = true
                        break
                    }
                    throw LlamaTurnBasedEngineError.decodeFailed("multimodal prefill failed (code=\(rc))")
                }
                nPast = nextPast
                recordPeak()
            }
            if accumVisionMs > 0 { visionEncodeMs = accumVisionMs }
            if accumTextMs > 0 { prefillMs = accumTextMs }
        } else {
            let promptTokens = try Self.tokenize(vocab: vocab, text: formattedPrompt, addSpecial: true, parseSpecial: true)
            guard !promptTokens.isEmpty else {
                throw LlamaTurnBasedEngineError.tokenizationFailed(-1)
            }
            guard promptTokens.count < Int(ctxLimit) else {
                throw LlamaTurnBasedEngineError.promptExceedsContext(tokens: promptTokens.count, capacity: Int(ctxLimit))
            }

            let prefillStartNs = DispatchTime.now().uptimeNanoseconds
            var offset = 0
            while offset < promptTokens.count {
                if cancelToken.isCancelled || Task.isCancelled {
                    cancelled = true
                    break
                }
                let chunkLen = min(Int(nBatch), promptTokens.count - offset)
                var batch = llama_batch_init(Int32(chunkLen), 0, 1)
                defer { llama_batch_free(batch) }
                batch.n_tokens = Int32(chunkLen)
                for i in 0..<chunkLen {
                    batch.token[i] = promptTokens[offset + i]
                    batch.pos[i] = nPast + Int32(i)
                    batch.n_seq_id[i] = 1
                    batch.seq_id[i]![0] = 0
                    batch.logits[i] = (offset + i + 1 == promptTokens.count) ? 1 : 0
                }
                let rc = llama_decode(context, batch)
                if rc != 0 {
                    if rc == 2 || cancelToken.isCancelled || Task.isCancelled {
                        cancelled = true
                        break
                    }
                    throw LlamaTurnBasedEngineError.decodeFailed("prefill llama_decode failed (code=\(rc))")
                }
                nPast += Int32(chunkLen)
                offset += chunkLen
                recordPeak()
            }
            if !cancelled {
                prefillMs = Double(DispatchTime.now().uptimeNanoseconds - prefillStartNs) / 1e6
            }
        }

        // MARK: Decode Loop + Thinking Split + OCR Numeric Confidence
        var ocrTracker = OCRNumericSpanTracker(threshold: request.ocrConfidenceThreshold)

        if !cancelled {
            var sparams = llama_sampler_chain_default_params()
            sparams.no_perf = true
            guard let sampler = llama_sampler_chain_init(sparams) else {
                throw LlamaTurnBasedEngineError.decodeFailed("llama_sampler_chain_init returned nil")
            }
            defer { llama_sampler_free(sampler) }

            if request.repeatPenalty > 1.0 {
                llama_sampler_chain_add(sampler, llama_sampler_init_penalties(64, Float(request.repeatPenalty), 0, 0))
            }
            if request.temperature <= 0.0 {
                llama_sampler_chain_add(sampler, llama_sampler_init_greedy())
            } else {
                if request.topK > 0 {
                    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(request.topK))
                }
                if request.topP > 0.0, request.topP < 1.0 {
                    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(Float(request.topP), 1))
                }
                llama_sampler_chain_add(sampler, llama_sampler_init_temp(Float(request.temperature)))
                llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED))
            }

            let nVocab = llama_vocab_n_tokens(vocab)
            var utf8Buffer = UTF8StreamBuffer()
            var tagSplitter = ThinkingTagSplitter(initiallyThinking: Self.promptOpensThinkingBlock(formattedPrompt))
            var nextBatch = llama_batch_init(1, 0, 1)
            defer { llama_batch_free(nextBatch) }
            var pieceBuf = [CChar](repeating: 0, count: 256)

            let decodeStartNs = DispatchTime.now().uptimeNanoseconds
            let maxSteps = max(1, min(request.maxTokens, 65_536))

            func emit(_ seg: TurnStreamDelta, prob: Double) {
                guard !seg.text.isEmpty else { return }
                if seg.isThinking {
                    thinkingText.append(seg.text)
                } else {
                    answerText.append(seg.text)
                    if request.recordOCRConfidence {
                        ocrTracker.push(visibleText: seg.text, tokenProb: prob)
                    }
                }
                onDelta(seg)
            }

            for step in 0..<maxSteps {
                if cancelToken.isCancelled || Task.isCancelled {
                    cancelled = true
                    break
                }
                if nPast >= ctxLimit {
                    break
                }

                let logits = request.recordOCRConfidence ? llama_get_logits_ith(context, -1) : nil
                let tokenID = llama_sampler_sample(sampler, context, -1)
                let tokenProb = request.recordOCRConfidence
                    ? Self.computeSelectedTokenSoftmaxProb(logits: logits, nVocab: nVocab, selected: tokenID)
                    : 1.0

                if llama_vocab_is_eog(vocab, tokenID) {
                    break
                }
                // `llama_sampler_sample` already calls `llama_sampler_accept` internally.

                if ttftMs == nil {
                    ttftMs = Double(DispatchTime.now().uptimeNanoseconds - turnStartNs) / 1e6
                }
                outputTokens += 1

                var written = llama_token_to_piece(vocab, tokenID, &pieceBuf, Int32(pieceBuf.count), 0, false)
                if written < 0 {
                    pieceBuf = [CChar](repeating: 0, count: Int(-written))
                    written = llama_token_to_piece(vocab, tokenID, &pieceBuf, Int32(pieceBuf.count), 0, false)
                }
                if written > 0 {
                    let ready: String = pieceBuf.withUnsafeBytes { raw in
                        let bytes = UnsafeBufferPointer<UInt8>(
                            start: raw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            count: Int(written)
                        )
                        return utf8Buffer.push(bytes)
                    }
                    if !ready.isEmpty {
                        for seg in tagSplitter.push(ready) {
                            emit(seg, prob: tokenProb)
                        }
                    }
                }

                if cancelToken.isCancelled || Task.isCancelled {
                    cancelled = true
                    break
                }

                nextBatch.n_tokens = 1
                nextBatch.token[0] = tokenID
                nextBatch.pos[0] = nPast
                nPast += 1
                nextBatch.n_seq_id[0] = 1
                nextBatch.seq_id[0]![0] = 0
                nextBatch.logits[0] = 1

                let rc = llama_decode(context, nextBatch)
                if rc != 0 {
                    if rc == 2 || cancelToken.isCancelled || Task.isCancelled {
                        cancelled = true
                        break
                    }
                    throw LlamaTurnBasedEngineError.decodeFailed("decode llama_decode failed (code=\(rc))")
                }
                if (step & 7) == 0 {
                    recordPeak()
                }
            }

            let tailUTF8 = utf8Buffer.flush()
            if !tailUTF8.isEmpty {
                for seg in tagSplitter.push(tailUTF8) {
                    emit(seg, prob: 1.0)
                }
            }
            for seg in tagSplitter.flush() {
                emit(seg, prob: 1.0)
            }

            decodeMs = Double(DispatchTime.now().uptimeNanoseconds - decodeStartNs) / 1e6
        }

        var parked = false
        if request.parkExpertMemoryAfterTurn, loadedInfo?.lesActive == true {
            llama_moe_park_expert_memory(context)
            parked = true
        }

        let finalFootprint = NativeEngineCoordinator.currentPhysFootprintBytes()
        let tps: Double? = {
            guard let decodeMs, decodeMs > 0, outputTokens > 0 else { return nil }
            return Double(outputTokens) / (decodeMs / 1000.0)
        }()

        return TurnGenerationResult(
            text: answerText,
            thinking: thinkingText,
            outputTokens: outputTokens,
            cancelled: cancelled,
            visionEncodeMs: visionEncodeMs,
            prefillMs: prefillMs,
            decodeMs: decodeMs,
            ttftMs: ttftMs,
            tokensPerSec: tps,
            ocrNumericSpans: request.recordOCRConfidence ? ocrTracker.finalize() : [],
            parkedExpertMemory: parked,
            peakFootprintBytes: peakFootprint,
            footprintBytes: finalFootprint
        )
        }
    }

    // MARK: - Chat Template & Tokenization

    nonisolated static func buildFormattedPrompt(
        model: OpaquePointer,
        systemPrompt: String?,
        history: [TurnChatMessage],
        userContent: String,
        deepThinking: Bool?,
        thinkingKeep: Bool
    ) -> String {
        var messages: [TurnChatMessage] = []
        if let systemPrompt, !systemPrompt.isEmpty {
            messages.append(TurnChatMessage(role: "system", content: systemPrompt))
        }
        messages.append(contentsOf: history.filter { !$0.content.isEmpty })
        messages.append(TurnChatMessage(role: "user", content: userContent))

        let rawTemplate = llama_model_chat_template(model, nil).map { String(cString: $0) }
        let isChatML = rawTemplate?.contains("<|im_start|>") == true

        // Try `llama_chat_apply_template` when a template exists, then normalize `<think>` suffix.
        if let rawTemplate, let applied = applyLlamaChatTemplate(template: rawTemplate, messages: messages) {
            return applyThinkingGuard(
                prompt: applied,
                deepThinking: deepThinking,
                thinkingKeep: thinkingKeep,
                isChatML: isChatML || applied.contains("<|im_start|>")
            )
        }

        // Non-Jinja fallback: ChatML models (MiniCPM-OCR-1.0, MiniCPM5-15B, MiniCPM-V-4.7-35B)
        // all use `<|im_start|>role\ncontent<|im_end|>\n` with `<think>` toggle.
        if isChatML {
            var out = ""
            for msg in messages {
                out += "<|im_start|>\(msg.role)\n\(msg.content)<|im_end|>\n"
            }
            out += "<|im_start|>assistant\n"
            return applyThinkingGuard(
                prompt: out,
                deepThinking: deepThinking,
                thinkingKeep: thinkingKeep,
                isChatML: true
            )
        }

        var plain = ""
        for msg in messages {
            plain += "\(msg.role): \(msg.content)\n"
        }
        plain += "assistant: "
        return plain
    }

    private nonisolated static func applyLlamaChatTemplate(
        template: String,
        messages: [TurnChatMessage]
    ) -> String? {
        var rolePtrs: [UnsafeMutablePointer<CChar>] = []
        var contentPtrs: [UnsafeMutablePointer<CChar>] = []
        rolePtrs.reserveCapacity(messages.count)
        contentPtrs.reserveCapacity(messages.count)
        defer {
            rolePtrs.forEach { free($0) }
            contentPtrs.forEach { free($0) }
        }

        var cMessages: [llama_chat_message] = []
        cMessages.reserveCapacity(messages.count)
        for msg in messages {
            guard let r = strdup(msg.role), let c = strdup(msg.content) else { return nil }
            rolePtrs.append(r)
            contentPtrs.append(c)
            cMessages.append(llama_chat_message(role: UnsafePointer(r), content: UnsafePointer(c)))
        }

        return template.withCString { tmplPtr in
            cMessages.withUnsafeBufferPointer { msgBuf in
                let needed = llama_chat_apply_template(tmplPtr, msgBuf.baseAddress, msgBuf.count, true, nil, 0)
                guard needed > 0 else { return nil }
                var outBuf = [CChar](repeating: 0, count: Int(needed) + 1)
                let written = llama_chat_apply_template(
                    tmplPtr, msgBuf.baseAddress, msgBuf.count, true, &outBuf, Int32(outBuf.count)
                )
                guard written > 0 else { return nil }
                let bytes = outBuf.prefix(Int(written)).map { UInt8(bitPattern: $0) }
                return String(decoding: bytes, as: UTF8.self)
            }
        }
    }

    nonisolated static func applyThinkingGuard(
        prompt: String,
        deepThinking: Bool?,
        thinkingKeep: Bool,
        isChatML: Bool
    ) -> String {
        guard thinkingKeep, let deepThinking else { return prompt }
        var result = prompt
        let bakedOff1 = "<think>\n\n</think>\n\n"
        let bakedOff2 = "<think>\n</think>\n\n"
        let bakedOn = "<think>\n"
        let bakedOnBare = "<think>"

        if deepThinking {
            if result.hasSuffix(bakedOff1) {
                result.removeLast(bakedOff1.count)
                result.append(bakedOn)
            } else if result.hasSuffix(bakedOff2) {
                result.removeLast(bakedOff2.count)
                result.append(bakedOn)
            } else if isChatML, result.hasSuffix("<|im_start|>assistant\n") {
                result.append(bakedOn)
            }
        } else {
            if result.hasSuffix(bakedOn) {
                result.append("\n</think>\n\n")
            } else if result.hasSuffix(bakedOnBare) {
                result.append("\n\n</think>\n\n")
            } else if isChatML, result.hasSuffix("<|im_start|>assistant\n") {
                result.append(bakedOff1)
            }
        }
        return result
    }

    nonisolated static func promptOpensThinkingBlock(_ prompt: String) -> Bool {
        guard let lastOpen = prompt.range(of: "<think>", options: .backwards) else { return false }
        guard let lastClose = prompt.range(of: "</think>", options: .backwards) else { return true }
        return lastClose.lowerBound < lastOpen.lowerBound
    }

    nonisolated static func computeSelectedTokenSoftmaxProb(
        logits: UnsafePointer<Float>?,
        nVocab: Int32,
        selected: llama_token
    ) -> Double {
        guard let logits, nVocab > 0, selected >= 0, selected < nVocab else { return 0.0 }
        let count = Int(nVocab)
        var maxLogit = -Double.infinity
        for i in 0..<count {
            let v = Double(logits[i])
            if v > maxLogit { maxLogit = v }
        }
        guard maxLogit.isFinite else { return 0.0 }
        var sumExp = 0.0
        for i in 0..<count {
            sumExp += exp(Double(logits[i]) - maxLogit)
        }
        guard sumExp > 0.0, sumExp.isFinite else { return 0.0 }
        return exp(Double(logits[Int(selected)]) - maxLogit) / sumExp
    }

    private nonisolated static func tokenize(
        vocab: OpaquePointer,
        text: String,
        addSpecial: Bool,
        parseSpecial: Bool
    ) throws -> [llama_token] {
        let utf8Count = Int32(text.utf8.count)
        let needed: Int32 = text.withCString { cStr in
            -llama_tokenize(vocab, cStr, utf8Count, nil, 0, addSpecial, parseSpecial)
        }
        guard needed > 0 else {
            throw LlamaTurnBasedEngineError.tokenizationFailed(needed)
        }
        var tokens = [llama_token](repeating: 0, count: Int(needed))
        let written: Int32 = text.withCString { cStr in
            llama_tokenize(vocab, cStr, utf8Count, &tokens, needed, addSpecial, parseSpecial)
        }
        guard written > 0 else {
            throw LlamaTurnBasedEngineError.tokenizationFailed(written)
        }
        if Int(written) < tokens.count {
            tokens.removeSubrange(Int(written)..<tokens.count)
        }
        return tokens
    }

    private nonisolated static func countOccurrences(of needle: String, in haystack: String) -> Int {
        guard !needle.isEmpty else { return 0 }
        var count = 0
        var start = haystack.startIndex
        while let range = haystack.range(of: needle, range: start..<haystack.endIndex) {
            count += 1
            start = range.upperBound
        }
        return count
    }
}
