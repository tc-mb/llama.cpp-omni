import Foundation
import LComniCore
import llama

///
///
///
///
enum DuplexAssets {
    struct Resolved {
        var llm: String
        var mmproj: String?
        var audio: String
        var coremlDir: String?
        var tts: String?
    }

    enum Missing: LocalizedError {
        case model(String)
        case audio(String)
        case noDuplexModel([String])

        var errorDescription: String? {
            switch self {
            case .model(let id): "找不到模型 \(id) 的文件"
            case .audio(let dir): "缺 \(dir)/audio.gguf：双工需要音频编码器"
            case .noDuplexModel(let installed):
                if installed.isEmpty {
                    "没有找到已安装的模型（全双工需要带 audio.gguf 的 MiniCPM-o-5_5 模型）"
                } else {
                    "已安装的模型都不支持全双工（需要 audio.gguf）：\(installed.joined(separator: ", "))"
                }
            }
        }
    }

    ///
    static func resolveTTS(modelDir: URL) -> String? {
        let fm = FileManager.default
        let ttsDir = modelDir.appendingPathComponent("tts", isDirectory: true)
        let t2wDir = modelDir.appendingPathComponent("token2wav-gguf", isDirectory: true)
        guard let names = try? fm.contentsOfDirectory(atPath: ttsDir.path(percentEncoded: false)) else {
            return nil
        }
        let ggufs = names.filter { $0.hasSuffix(".gguf") }.sorted()
        let nonProjector = ggufs.filter { !$0.lowercased().contains("projector") }
        let preferF16 = ProcessInfo.processInfo.physicalMemory >= 15 * 1024 * 1024 * 1024
        let main: String?
        if preferF16, let f16 = nonProjector.first(where: { $0.uppercased().contains("F16") }) {
            main = f16
        } else {
            main = nonProjector.first(where: { $0.contains("Q4_K_M") }) ?? nonProjector.first
        }
        guard let main,
              ggufs.contains(where: { $0.lowercased().contains("projector") }),
              fm.fileExists(atPath: t2wDir.appendingPathComponent("encoder.gguf")
                                .path(percentEncoded: false)) else {
            return nil
        }
        return ttsDir.appendingPathComponent(main).path(percentEncoded: false)
    }

    ///
    static func configureEnvironment(modelDir: URL) {
        setenv("LLAMA_T2W_DEVICE", "gpu:0", 1)
        if ProcessInfo.processInfo.physicalMemory >= 15 * 1024 * 1024 * 1024 {
            if getenv("OMNI_TTS_GPU_LAYERS") == nil {
                setenv("OMNI_TTS_GPU_LAYERS", "0", 1)
            }
        }
        if ProcessInfo.processInfo.physicalMemory < 15 * 1024 * 1024 * 1024 {
            if getenv("OMNI_P_ZEROCOPY") == nil {
                setenv("OMNI_P_ZEROCOPY", "1", 1)
            }
        }
        let decodeTable = "0:3,1:3,2:3,3:3,4:4,5:3,6:6,7:3,8:8,9:4,10:5,11:5,12:5,13:3,14:4,15:6,16:3,17:5,18:8,19:5,20:5,21:6,22:3,23:5,24:3,25:8,26:8,27:3,28:3,29:3,30:3,31:8,32:7,33:8,34:8,35:3,36:6,37:6,38:8,39:7"
        if getenv("LLAMA_MOE_DECODE_TOPK_LAYERS") == nil,
           getenv("LLAMA_MOE_DECODE_TOPK") == nil {
            setenv("LLAMA_MOE_DECODE_TOPK_LAYERS", decodeTable, 1)
        }
        let prefillTable = "0:3,1:3,2:3,3:3,4:4,5:3,6:3,7:3,8:4,9:4,10:3,11:5,12:5,13:3,14:3,15:4,16:3,17:3,18:7,19:3,20:5,21:4,22:3,23:3,24:3,25:3,26:3,27:3,28:3,29:3,30:3,31:8,32:3,33:6,34:8,35:3,36:6,37:4,38:8,39:6"
        if getenv("LLAMA_MOE_PREFILL_TOPK_LAYERS") == nil,
           getenv("LLAMA_MOE_PREFILL_TOPK") == nil {
            setenv("LLAMA_MOE_PREFILL_TOPK_LAYERS", prefillTable, 1)
        }
        if modelDir.lastPathComponent.lowercased().contains("o5-256"),
           getenv("LLAMA_MOE_ROUTER_MASK_FILE") == nil,
           let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first,
           FileManager.default.fileExists(atPath: docs.appendingPathComponent("mask-p192-all-layers.json").path(percentEncoded: false)) {
            setenv("LLAMA_MOE_ROUTER_MASK_FILE", "mask-p192-all-layers.json", 1)
            if getenv("LLAMA_MOE_ROUTER_MASK_PHASE") == nil {
                setenv("LLAMA_MOE_ROUTER_MASK_PHASE", "prefill", 1)
            }
        }
        if getenv("LLAMA_LES2_STALE") == nil {
            setenv("LLAMA_LES2_STALE", "1", 1)
        }
        if getenv("LLAMA_LES2_STALE_EXCEPT") == nil {
            setenv("LLAMA_LES2_STALE_EXCEPT", "39+2+1+10+35+12+36", 1)
        }
        if getenv("LLAMA_LES2_FILTER") == nil {
            setenv("LLAMA_LES2_FILTER", "0", 1)
        }
        if getenv("OMNI_DIT_PREFIX") == nil { setenv("OMNI_DIT_PREFIX", "1", 1) }
        if getenv("OMNI_DIT_PAIRED") == nil { setenv("OMNI_DIT_PAIRED", "1", 1) }
        if getenv("OMNI_TTS_RETRY_FIRST") == nil { setenv("OMNI_TTS_RETRY_FIRST", "1", 1) }
        if getenv("OMNI_RETRY_BUFFER_MS") == nil { setenv("OMNI_RETRY_BUFFER_MS", "600", 1) }
        if getenv("LLAMA_MOE_F_NOCACHE") == nil { setenv("LLAMA_MOE_F_NOCACHE", "auto", 1) }
        if getenv("LLAMA_MOE_PREFETCH_CONCURRENCY") == nil { setenv("LLAMA_MOE_PREFETCH_CONCURRENCY", "2", 1) }
        if getenv("OMNI_PF_SPEC_CAP") == nil { setenv("OMNI_PF_SPEC_CAP", "64", 1) }
        if getenv("LLAMA_MOE_KEEP_DECODE") == nil { setenv("LLAMA_MOE_KEEP_DECODE", "0", 1) }
        if getenv("OMNI_P_ZEROCOPY") == nil {
            setenv("OMNI_P_ZEROCOPY", "0", 1)
        }
        if getenv("OMNI_T2W_DIT_TIMING") == nil { setenv("OMNI_T2W_DIT_TIMING", "1", 1) }
        let dit = modelDir.appendingPathComponent("ane_o5_t2w_dit_f16_chunk56_cache396.mlmodelc",
                                                   isDirectory: true)
        if FileManager.default.fileExists(atPath: dit.path(percentEncoded: false)) {
            setenv("OMNI_T2W_DIT_COREML", dit.path(percentEncoded: false), 1)
            setenv("OMNI_T2W_DIT_ENABLE", "1", 1)
        } else {
            unsetenv("OMNI_T2W_DIT_COREML")
            unsetenv("OMNI_T2W_DIT_ENABLE")
        }
    }

    ///
    static func resolveRefAudio(modelDir: URL) -> String? {
        let fm = FileManager.default
        for name in ["default_ref_audio.wav", "ref_audio.wav"] {
            let url = modelDir.appendingPathComponent(name)
            if fm.fileExists(atPath: url.path(percentEncoded: false)) {
                return url.path(percentEncoded: false)
            }
        }
        if let url = Bundle.main.url(forResource: "default_ref_audio", withExtension: "wav") {
            return url.path(percentEncoded: false)
        }
        return nil
    }

    static func duplexContextLength() -> Int32 {
        if let s = getenv("OMNI_DUPLEX_N_CTX"), let v = Int32(String(cString: s)), v >= 1024 {
            return v
        }
        return ProcessInfo.processInfo.physicalMemory >= 15 * 1024 * 1024 * 1024 ? 16384 : 4096
    }

    ///
    struct DuplexDefaults {
        var slotBank: Int32
        var decodeWindow: Int32
        var prefillResident: Int32
        var moeLayerWindows: String?
    }

    private static let hot32 = [1, 2, 10, 12, 35, 36, 39,
                                31, 18, 11, 34, 33, 0, 4, 23, 14, 13, 37, 3, 5, 6,
                                7, 8, 9, 15, 16, 17, 19, 20, 21, 22, 24]

    static func duplexDefaults(llmPath: String) -> DuplexDefaults {
        let geometry = LlamaEngine.expertGeometry(llmPath)
        let nExpert = geometry.map { Int($0.n_expert) } ?? 192
        let bank = Int32(max(1, nExpert))
        let big = ProcessInfo.processInfo.physicalMemory >= 15 * 1024 * 1024 * 1024
        let window: Int32 = big ? 48 : 40
        let resident: Int32 = window
        var layers: String?
        if big {
            let nLayer = max(1, Int(geometry?.n_layer ?? 1))
            if nExpert == 256 {
                layers = (0..<nLayer).map { "\($0):80" }.joined(separator: ",")
            } else {
            let layerSlotBytes = Double(geometry?.bytes_per_slot ?? 0) / Double(nLayer)
            let prefetchSlots = 8
            let windowInt = Int(window)
            let baseSlots = Double(nExpert) + Double(nLayer * (windowInt + prefetchSlots))
            let hotExtraSlots = Double(max(0, nExpert - windowInt))
            let budgetMiB: Double = {
                if let s = getenv("OMNI_HOT_SLOT_BUDGET_MIB"), let v = Double(String(cString: s)), v > 0 { return v }
                return 6656   // ~6.5 GiB
            }()
            let budgetBytes = budgetMiB * 1024 * 1024
            var maxHot = 0
            if layerSlotBytes > 0 {
                for h in 0...hot32.count {
                    let slots = baseSlots + Double(h) * hotExtraSlots
                    let bytes = slots * layerSlotBytes
                    if bytes <= budgetBytes { maxHot = h } else { break }
                }
            }
            if let s = getenv("OMNI_HOT_MAX_LAYERS"), let v = Int(String(cString: s)), v >= 0 {
                maxHot = min(maxHot, v)
            }
            if maxHot > 0 {
                layers = hot32.prefix(maxHot).map { "\($0):\(nExpert)" }.joined(separator: ",")
            }
            }
        }
        return DuplexDefaults(slotBank: bank, decodeWindow: window,
                              prefillResident: resident, moeLayerWindows: layers)
    }

    static func resolve(modelID: String, prefersCoreML: Bool) throws -> Resolved {
        let dirs = AppModel.modelRoots(arguments: ProcessInfo.processInfo.arguments)
        let store = LocalModelStore(extraRoots: dirs.roots, exactDirs: dirs.exact)
        guard let files = try? store.files(for: modelID) else {
            throw Missing.model(modelID)
        }
        let dir = files.model.deletingLastPathComponent()
        let audio = dir.appendingPathComponent("audio.gguf")
        guard FileManager.default.fileExists(atPath: audio.path(percentEncoded: false)) else {
            throw Missing.audio(dir.lastPathComponent)
        }
        var coreml: String?
        if prefersCoreML,
           let encoder = LlamaEngine.coremlModelURL(beside: dir) {
            coreml = encoder.path(percentEncoded: false)
        }
        let tts = resolveTTS(modelDir: dir)
        return Resolved(llm: files.model.path(percentEncoded: false),
                        mmproj: files.mmproj?.path(percentEncoded: false),
                        audio: audio.path(percentEncoded: false),
                        coremlDir: coreml,
                        tts: tts)
    }

    ///
    static func resolveForDuplex(preferredID: String?) async throws -> Resolved {
        let dirs = AppModel.modelRoots(arguments: ProcessInfo.processInfo.arguments)
        let store = LocalModelStore(extraRoots: dirs.roots, exactDirs: dirs.exact)
        let installed = (await store.installed()).sorted()
        var order: [String] = []
        if installed.contains("o5-256") { order.append("o5-256") }
        if let preferredID { order.append(preferredID) }
        order.append(contentsOf: installed.filter { $0.lowercased().hasPrefix("o5") })
        order.append(contentsOf: installed)
        var seen = Set<String>()
        for id in order where seen.insert(id).inserted {
            if let resolved = try? resolve(modelID: id, prefersCoreML: true) {
                return resolved
            }
        }
        throw Missing.noDuplexModel(installed)
    }
}
