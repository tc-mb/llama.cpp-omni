import Foundation
import LComniCore
import llama

/// Runs MiniCPM-V (and any other GGUF the store knows) with `llama` + `mtmd` straight from
/// `llama.xcframework`. No Objective-C++: `mtmd_helper_eval_chunks` already handles batching,
/// M-RoPE positions and the non-causal mask that vision models need.
///
/// One model at a time. `load` frees the previous one first, `generate` clears the KV cache and
/// rebuilds the prompt from the request history, so no state leaks between turns.
actor LlamaEngine: Engine, ContextSizedEngine {
    /// Heap copy of the CoreML model path. `mtmd_context_params.coreml_model_path` is a
    /// `const char *` the context keeps, so a Swift `String`'s temporary buffer would
    /// dangle the moment the function that produced it returned.
    private var coremlPath: UnsafeMutablePointer<CChar>?

    /// Name of the compiled CoreML encoder shipped in the bundle. Absent or unloadable,
    /// the vision tower simply runs on the ggml graph.
    static let coremlModelName = "MiniCPMV47Vision"

    /// Which compute units the encoder may use; values are `clip_coreml_units` in
    /// `tools/mtmd/clip_coreml/clip_coreml.h`: 0 = Neural Engine, 1 = GPU, 2 = let CoreML
    /// place each op.
    ///
    /// The Neural Engine is the reason this encoder exists — it leaves the GPU to the LLM
    /// — but it is the less accurate of the two on the same weights. CoreML fuses each
    /// projection with the activation after it into one kernel that accumulates in fp16,
    /// which measured 3.7% relative error against 0.28% on the GPU. That is not tunable
    /// from the graph: rewriting the activation, chunking the projection, expressing it
    /// as a 1x1 convolution and inserting barriers between them all reproduce it exactly.
    ///
    /// Use the GPU when a frame is encoded once and accuracy matters more than keeping
    /// the GPU free; use the Neural Engine when frames are encoded continuously while the
    /// LLM is generating. Which of those wins on a phone is a measurement, so the choice
    /// is a launch argument, next to `-vision-burn`:
    ///
    ///   -vision-ne     the default; `-vision-ane` is accepted as the old spelling
    ///   -vision-gpu
    ///   -vision-auto
    static func visionComputeUnits(arguments: [String] = ProcessInfo.processInfo.arguments) -> Int32 {
        if arguments.contains("-vision-gpu") { return 1 }
        if arguments.contains("-vision-auto") { return 2 }
        return 0
    }

    /// Name of the compiled encoder as it sits beside a model and in the hub.
    static let coremlFileName = "coreml_minicpmv47_vit_f16.mlmodelc"

    /// Where the compiled encoder lives for the model being loaded.
    ///
    /// Beside the model first, because that is where it belongs: the encoder is derived from
    /// that model's own projector, it is 1 GB, and it differs between the 1B and the 35B (the
    /// final merger emits 1024 against 2048). Shipping it in the bundle would mean picking one
    /// of the two for everybody, and 1 GB in an install. The bundle is still checked last so a
    /// build with a local copy keeps working.
    ///
    /// `url(forResource:withExtension:)` is not reliable for a `.mlmodelc`: it is a directory
    /// bundle, and the lookup sometimes only resolves real files, hence the path check.
    static func coremlModelURL(beside modelDir: URL?) -> URL? {
        var candidates: [URL] = []
        if let modelDir {
            // both the spelled-out name and the fixed bundle-style one, so a hand-placed copy works
            candidates.append(modelDir.appendingPathComponent(coremlFileName, isDirectory: true))
            candidates.append(modelDir.appendingPathComponent("\(coremlModelName).mlmodelc", isDirectory: true))
            // Any encoder named to the `coreml_<model>_<part>_<precision>.mlmodelc` convention.
            //
            // The two names above are the V4.7 spellings. O5 ships
            // `coreml_minicpmo5_vit_f16.mlmodelc` beside its own model, and adding a third
            // hardcoded name per model does not scale: a model folder holds exactly one
            // model's artefacts, so the encoder is always the only `coreml_*.mlmodelc` in it.
            // Sorted so the choice is stable across launches.
            if let entries = try? FileManager.default.contentsOfDirectory(
                at: modelDir, includingPropertiesForKeys: nil) {
                candidates.append(contentsOf: entries
                    .filter { $0.pathExtension == "mlmodelc"
                              && $0.lastPathComponent.hasPrefix("coreml_") }
                    .sorted { $0.lastPathComponent < $1.lastPathComponent })
            }
        }
        for candidate in candidates
        where FileManager.default.fileExists(atPath: candidate.path(percentEncoded: false)) {
            return candidate
        }
        if let url = Bundle.main.url(forResource: coremlModelName, withExtension: "mlmodelc") {
            return url
        }
        guard let root = Bundle.main.resourceURL else { return nil }
        let candidate = root.appendingPathComponent("\(coremlModelName).mlmodelc", isDirectory: true)
        return FileManager.default.fileExists(atPath: candidate.path(percentEncoded: false)) ? candidate : nil
    }

    private let store: LocalModelStore
    private var contextLength: UInt32
    private let threads: Int32

    private var model: OpaquePointer?
    private var context: OpaquePointer?
    private var vision: OpaquePointer?

    /// How many vision tiles the preprocessor may emit, including the overview.
    ///
    /// On an iPhone this is always 1. Slicing costs one ViT forward per tile (~140 ms each on the
    /// 18 Pro Max), which does not fit a 1-second duplex unit, and the tower's 1 GiB competes with
    /// the expert window. The Mac build keeps the 3x3 grid because there the tower is cheap and
    /// the memory is not contended.
    ///
    /// `-vision-slices <n>` overrides it, so the cost of slicing can still be measured on a device.
    nonisolated static func visionSliceLimit(highDetail: Bool) -> Int32 {
        let arguments = ProcessInfo.processInfo.arguments
        if let index = arguments.firstIndex(of: "-vision-slices"),
           arguments.indices.contains(index + 1),
           let n = Int32(arguments[index + 1]), n > 0 {
            return n
        }
        #if targetEnvironment(macCatalyst)
        return highDetail ? 9 : 1
        #else
        return 1
        #endif
    }


    /// Change the decode top-k on a live context. Measured A/B within one session is the only honest
    /// comparison on a phone: the same configuration can differ by 10% purely from thermal state, so
    /// two runs minutes apart are not comparable.
    func setMoETopK(_ n: Int32) {
        guard let context else { return }
        llama_set_n_expert_used(context, n)
    }
    private var vocab: OpaquePointer?
    private var loadedID: String?
    private var backendReady = false

    private var imageFiles: [UUID: URL] = [:]

    init(store: LocalModelStore = LocalModelStore(), contextLength: UInt32 = 4096, threads: Int32? = nil) {
        self.store = store
        self.contextLength = contextLength
        self.threads = threads ?? max(2, Int32(ProcessInfo.processInfo.activeProcessorCount) - 2)
    }

    // MARK: Les

    /// Which expert packings this binary reads.
    ///
    /// The engine source decides this, not the app: `scripts/build-xcframework.sh` writes one
    /// compilation condition per readable packing into `Config/Engine.xcconfig`, so the model list
    /// cannot offer a file this particular binary would open with `notInstalled`.
    nonisolated static let expertLayouts: Set<ExpertLayout> = {
        var found: Set<ExpertLayout> = []
        #if LCOMNI_EXPERTS_LAYOUT
        found.insert(.layout)
        #endif
        #if LCOMNI_EXPERTS_DESCRIPTOR
        found.insert(.descriptor)
        #endif
        return found
    }()


    /// Whether the file declares an LES expert layout, read from the gguf header alone.
    ///
    /// Only the metadata is touched — `no_alloc` keeps the multi-gigabyte weights off the meter —
    /// and the answer decides how the file is loaded, so it has to come before the load itself.
    nonisolated static func streamsExperts(_ path: String) -> Bool {
        let params = gguf_init_params(no_alloc: true, ctx: nil)
        guard let ctx = path.withCString({ gguf_init_from_file($0, params) }) else { return false }
        defer { gguf_free(ctx) }
        let layout = gguf_find_key(ctx, "les.moe.layout")
        let descriptor = gguf_find_key(ctx, "les.moe.descriptor")
        return layout >= 0 || descriptor >= 0
    }

    /// Routed-expert geometry from the file header, through the engine's own reader.
    ///
    /// `bytes_per_slot` is one expert slot summed over every routed layer, which is the unit a
    /// per-layer window is spent in. Reading it beats hard-coding a stride: the number belongs to
    /// the file, and a second copy in the app is a second thing to get wrong.
    nonisolated static func expertGeometry(_ path: String) -> llama_moe_experts_geometry? {
        var geometry = llama_moe_experts_geometry()
        let ok = path.withCString { llama_moe_experts_geometry_from_file($0, &geometry) }
        guard ok, geometry.bytes_per_slot > 0, geometry.n_expert_used > 0 else { return nil }
        return geometry
    }

    /// Whether a plain (unmapped) read is worth attempting, i.e. the whole file could be held.
    ///
    /// A mapped file costs its dirty pages; an unmapped one costs every tensor the loader reads,
    /// including the ones a streamed model marks lazy. For a 33 GB Qwen4 that is 33 GB of nothing
    /// but a slower refusal, so the retry is skipped when the file is larger than the budget.
    nonisolated static func canReadWithoutMapping(modelPath: String, streamed: Bool) -> Bool {
        guard streamed else { return true }
        let fileBytes = (try? FileManager.default.attributesOfItem(atPath: modelPath)[.size] as? NSNumber)?.doubleValue ?? 0
        guard fileBytes > 0 else { return true }
        // The same ceiling the window sizing uses, so the two decisions cannot disagree.
        let budget = Double(os_proc_available_memory()) + memoryFootprint()
        return fileBytes <= budget
    }

    /// This process's own dirty pages, which `os_proc_available_memory` explicitly excludes.
    nonisolated static func memoryFootprint() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Double(info.phys_footprint) : 0
    }

    /// Resident expert slots: one whole expert set.
    ///
    /// Every slot is also prompt-eval capacity, not just a decode cache — one ubatch touches far
    /// more distinct experts than one token does, so a bank sized for decode alone throws
    /// `layer 0 requires more than 32 unique experts in one graph` on the very first prefill.
    nonisolated static func expertSlots(_ path: String) -> Int32 {
        guard let geometry = expertGeometry(path) else { return 32 }
        let n = geometry.n_expert
        // A sane bound: past this the file is not something to allocate slots for blindly.
        if n <= 0 || n > 1024 {
            return 32
        }
        //
        let gib = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        //
        let segments: Int32 = ((ProcessInfo.processInfo.environment["LLAMA_MOE_PREFILL_AHEAD"] ?? "0") == "1")
            ? (gib >= 9.5 ? 4 : 2)
            : 1
        let want = Int32(n) * max(1, segments)
        return min(want, 4096)
    }

    /// Bytes of a streamed file that are **not** routed experts — the part that stays resident.
    nonisolated static func residentWeightBytes(_ path: String) -> Double {
        guard let geometry = expertGeometry(path) else { return 0 }
        let fileBytes = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber)?.doubleValue ?? 0
        let expertBytes = Double(geometry.n_layer) * Double(geometry.n_expert) * Double(geometry.bytes_per_slot)
        return max(0, fileBytes - expertBytes)
    }

    /// Decode-cache slots per layer (the `c` in the engine's `LLAMA_MOE_DECODE_WINDOW`).
    ///
    /// The window is real memory: `c` slots × one slot across every layer, plus the prefetch area
    /// the engine adds on top. It sits on top of the resident weights, the projector, KV and the
    /// compute graph, and on this 12 GB phone that budget is tight enough that a fixed 64 slots
    /// (3.3 GB) died in `posix_memalign` reserving a 496 MB graph buffer. So the number is computed
    /// here instead of copied from a bigger device.
    ///
    /// Returns 0 when nothing fits, which leaves streaming on and the cache off: slow, not broken.
    nonisolated static func decodeWindowSlots(modelPath: String, nCtx: Int32, mapped: Bool) -> Int {
        let arguments = ProcessInfo.processInfo.arguments
        if arguments.contains("-moe-no-cache") { return 0 }
        if let i = arguments.firstIndex(of: "-moe-decode-window"), arguments.indices.contains(i + 1),
           let override = Int(arguments[i + 1]) {
            return max(0, min(1024, override))
        }
        guard let geometry = expertGeometry(modelPath) else { return 0 }

        let mib = 1_048_576.0
        #if os(iOS) && !targetEnvironment(macCatalyst)
        //
        // "the current memory limit minus the memory footprint of your app"），
        //
        var footprint = 0.0
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        if kr == KERN_SUCCESS { footprint = Double(info.phys_footprint) }
        let available = Double(os_proc_available_memory())
        let headroom = available > 0
            ? available
            : max(0, 5_000 * mib - footprint)
        #else
        let headroom = Double(ProcessInfo.processInfo.physicalMemory) * 0.55
        #endif
        guard headroom > 0 else { return 0 }

        // What has to stay resident alongside the window. The 2400 baseline already covers the
        // projector (~1.2 GiB), the Metal compute graph and 2k of KV; charging any of them again
        // here is what once computed a window of zero on a device that has room for one.
        //
        // A mapped file holds its non-expert weights as clean file-backed pages, which the system
        // can evict under pressure, so those do not count against the budget. A file read instead
        // holds them in anonymous memory and has to be charged.
        let kvMiB = Double(nCtx) * 20_480 / mib
        let heldMiB = mapped ? 0 : Self.residentWeightBytes(modelPath) / mib
        let reservedMiB = 2_400 + max(0, kvMiB - 40) + heldMiB
        let budget = headroom - reservedMiB * mib
        guard budget > 0 else { return 0 }

        let totalSlots = Int(budget / Double(geometry.bytes_per_slot))
        let cacheSlots = totalSlots - Int(geometry.n_expert_used)
        guard cacheSlots >= 16 else { return 0 }
        //
        //
        //   K=64 → 21.9%   K=96 → 69.9%   K=128 → 87.5%   K=160 → 93.8%
        //
        //
        return min(96, cacheSlots / 8 * 8)
    }

    /// Mirrors engine output to a file in the app container, in addition to stderr.
    ///
    /// On a physical device there is no console in the app's own path: when a load dies, the reason
    /// dies with it. Written from the engine's own log callback so the C loader's lines are
    /// included, and truncated at each launch so it always describes the run that matters.
    nonisolated(unsafe) private static var mirroredLog: UnsafeMutablePointer<FILE>?

    nonisolated static func startMirroringLogs() {
        guard mirroredLog == nil else { return }
        try? FileManager.default.createDirectory(at: AppPaths.root, withIntermediateDirectories: true)
        let url = AppPaths.root.appendingPathComponent("engine.log")
        guard let file = fopen(url.path(percentEncoded: false), "w") else { return }
        // Debug output has no business in a device backup, and the file only exists after this
        // point, so the mark has to go on here rather than with the folder at launch.
        AppPaths.excludeFromBackup(url)
        mirroredLog = file
        llama_log_set({ _, text, _ in
            guard let text else { return }
            fputs(text, stderr)
            if let file = LlamaEngine.mirroredLog { fputs(text, file); fflush(file) }
        }, nil)
    }

    nonisolated static var logURL: URL { AppPaths.root.appendingPathComponent("engine.log") }

    /// Footprint and remaining budget, so a load that dies can be read back from the log.
    nonisolated static func memorySnapshot() -> String {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        let footprint = kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1_000_000_000 : 0
        #if os(iOS) && !targetEnvironment(macCatalyst)
        let available = Double(os_proc_available_memory()) / 1_000_000_000
        #else
        let available: Double = 0
        #endif
        return String(format: "footprint=%.2f GB available=%.2f GB", footprint, available)
    }

    // MARK: Engine

    /// Set by `AppModel` from the 运行方式 preset right before `load`.
    func setContextLength(_ tokens: Int) async {
        contextLength = UInt32(max(512, min(tokens, 262_144)))
    }

    func probe() async -> DeviceProfile {
        let memory = Double(ProcessInfo.processInfo.physicalMemory) / 1_000_000_000
        let free = (try? URL(fileURLWithPath: NSHomeDirectory())
            .resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage)
            .map { Double($0) / 1_000_000_000 }
        return DeviceProfile(canRun: true, isResponding: true, memoryGB: memory, freeStorageGB: free)
    }

    func load(optionID: String) async throws {
        guard loadedID != optionID else { return }
        unloadNow()

        let files = try store.files(for: optionID)
        let modelPath = files.model.path(percentEncoded: false)
        let mmprojPath = files.mmproj?.path(percentEncoded: false)

        if !backendReady {
            Self.startMirroringLogs()
            llama_backend_init()
            backendReady = true
        }
        diagnostics("load \(optionID): before " + Self.memorySnapshot())

        var mparams = llama_model_default_params()
        #if targetEnvironment(simulator)
        // The simulator's Metal shim caps shared-memory buffers well below what the compute graph
        // asks for, so the whole engine runs on the CPU there. Device builds use Metal.
        mparams.n_gpu_layers = 0
        #else
        mparams.n_gpu_layers = 999
        #endif

        // A file that declares an LES layout streams its experts: they are read on demand through a
        // slot bank and never held whole. That is the only way a 35B runs on a phone, and it is the
        // mode this app always uses for such a file — there is no "load it all" alternative, because
        // there is no memory to load it into.
        let streamed = Self.streamsExperts(modelPath)
        let bank: Int32 = streamed
            ? (SelfTestPrompt.moeBank(arguments: ProcessInfo.processInfo.arguments) ?? Self.expertSlots(modelPath))
            : 0
        mparams.moe_slot_bank = bank
        // The mapping covers the whole file, but only the non-expert part of it is ever touched:
        // the expert carriers are consumed by the slot runtime, not read as tensors. If the system
        // still refuses the mapping the load retries as a plain read, which costs resident memory
        // for the non-expert weights instead.
        let forceNoMmap = ProcessInfo.processInfo.arguments.contains("-moe-no-mmap")
        mparams.use_mmap = !forceNoMmap

        if streamed {
            // Sized for the mapped case, which is what the first load attempt uses.
            let auto = Self.decodeWindowSlots(modelPath: modelPath, nCtx: Int32(contextLength), mapped: mparams.use_mmap)
            let window = Int(SelfTestPrompt.moeWindow(arguments: ProcessInfo.processInfo.arguments) ?? Int32(auto))
            // K is one whole top-k: prefetching fewer than a layer will use cannot cover a step, and
            // a deeper K only narrows the cache because prefetch and cache share one LRU window.
            //
            // Not gated on the decode window. The prefetch reads into the shared bank, which exists
            // whenever experts stream, so it is useful even with the window off: it overlaps the
            // read with the previous layer's compute instead of stalling on each miss. Gating it on
            // `window > 0` meant a phone too tight for a cache also lost the overlap — the slowest
            // configuration for the device that could least afford it.
            let k = Int(Self.expertGeometry(modelPath)?.n_expert_used ?? 8)
            setenv("LLAMA_MOE_DECODE_WINDOW", "\(window)", 1)
            setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "1", 1)
            setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "\(k)", 1)
            diagnostics("les: bank=\(bank) window=\(window) prefetch K=\(k)")
        } else {
            // Explicit zeros: the engine reads these once per load, and a previous streamed model in
            // this process would otherwise leave a window behind for a dense one.
            setenv("LLAMA_MOE_DECODE_WINDOW", "0", 1)
            setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0", 1)
        }

        var loaded = llama_model_load_from_file(modelPath, mparams)
        // A plain read is only a fair retry when the file could plausibly be held. For a streamed
        // model it is the opposite of what the file wants: without a mapping the tensors marked
        // lazy get read whole, and Qwen4's PLE table alone is 11.5 GB. Retrying there turns a
        // refusal into a slow death, so the failure is reported instead.
        let readable = Self.canReadWithoutMapping(modelPath: modelPath, streamed: streamed)
        if loaded == nil, mparams.use_mmap, readable {
            diagnostics("load failed with mmap; retrying as a plain read")
            mparams.use_mmap = false
            // Reading instead of mapping keeps the non-expert weights resident, so the window has
            // to shrink before the runtime reads it — hence the env is written again here.
            if streamed {
                let window = Self.decodeWindowSlots(modelPath: modelPath, nCtx: Int32(contextLength), mapped: false)
                let k = window > 0 ? Int(Self.expertGeometry(modelPath)?.n_expert_used ?? 8) : 0
                setenv("LLAMA_MOE_DECODE_WINDOW", "\(window)", 1)
                setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "1", 1)
                setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "\(k)", 1)
                diagnostics("les: retry without mmap, bank=\(bank) window=\(window) prefetch K=\(k)")
            }
            loaded = llama_model_load_from_file(modelPath, mparams)
        }
        guard let model = loaded else {
            diagnostics("llama_model_load_from_file failed: \(modelPath)")
            throw EngineError.outOfMemory
        }
        self.model = model
        vocab = llama_model_get_vocab(model)

        var cparams = llama_context_default_params()
        cparams.n_ctx = contextLength
        cparams.n_batch = 2048
        // A bigger chunk means fewer passes over the expert region. The engine caps this itself when
        // the bank cannot hold one chunk's fan-out, so there is no second copy of that arithmetic.
        cparams.n_ubatch = 1024
        cparams.n_threads = threads
        cparams.n_threads_batch = threads
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
        cparams.no_perf = false

        guard let context = llama_init_from_model(model, cparams) else {
            diagnostics("llama_init_from_model failed")
            llama_model_free(model)
            self.model = nil
            vocab = nil
            throw EngineError.outOfMemory
        }
        self.context = context

        // `-moe-topk <n>`: cap the per-layer decode top-k uniformly. The per-layer table in the file
        // is the real knob; this one exists so the top-k → ms/token curve can be measured on a single
        // installed file instead of re-pushing 11 GB per data point.
        if let topk = SelfTestPrompt.moeTopK(arguments: ProcessInfo.processInfo.arguments) {
            llama_set_n_expert_used(context, topk)
            diagnostics("les: moe-topk override=\(topk)")
        }

        if let mmprojPath {
            var vparams = mtmd_context_params_default()
            #if targetEnvironment(simulator)
            // The simulator's Metal shim rejects the large shmem allocation the CLIP loader
            // makes for the 1 GB projector, so the vision encoder runs on the CPU there.
            vparams.use_gpu = false
            #else
            vparams.use_gpu = true
            #endif
            vparams.n_threads = threads
            vparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
            vparams.warmup = true
            // The CoreML encoder covers the whole visual tower, so it only makes sense with
            // the projector it was exported for. `clip.cpp` checks the projection type
            // itself; the bundle lookup decides whether one is shipped at all.
            // `-no-coreml`: leave the encoder off so the tower runs on the ggml graph. That is
            // the baseline the CoreML path is measured against, and the only way to price the
            // two on the same device with the same image.
            // the encoder is per model: it is derived from that model's projector, and the
            // 1B and the 35B need different output widths
            if let url = Self.coremlModelURL(beside: files.model.deletingLastPathComponent()),
               !ProcessInfo.processInfo.arguments.contains("-no-coreml") {
                coremlPath = strdup(url.path(percentEncoded: false))
                vparams.coreml_model_path = UnsafePointer(coremlPath)
                let units = Self.visionComputeUnits()
                vparams.coreml_compute_units = units
                diagnostics("vision CoreML model: \(url.lastPathComponent), compute units \(units)")
            }
            if let vision = mtmd_init_from_file(mmprojPath, model, vparams) {
                self.vision = vision
            } else {
                diagnostics("mtmd_init_from_file failed: \(mmprojPath)")
            }
        }

        loadedID = optionID
        diagnostics("loaded \(optionID): after " + Self.memorySnapshot())
    }

    func unload() async {
        unloadNow()
    }

    func prepareImage(_ file: URL) async throws -> PreparedImage {
        // Decoding happens inside the generation call; here we only take a durable copy so the
        // caller can delete its temporary file as soon as the attachment is added.
        let data = try? Data(contentsOf: file)
        guard data != nil else { throw EngineError.notInstalled }

        let dir = AppPaths.attachments.appendingPathComponent("prepared", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let id = UUID()
        let destination = dir.appendingPathComponent(id.uuidString).appendingPathExtension(file.pathExtension.isEmpty ? "jpg" : file.pathExtension)
        try? FileManager.default.copyItem(at: file, to: destination)
        imageFiles[id] = destination
        return PreparedImage(id: id)
    }

    nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerationEvent, any Error> {
        AsyncThrowingStream { continuation in
            let task = Task { await self.run(request, into: continuation) }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// `-vision-burn N`: time `mtmd_encode_chunk` alone, with no LLM decode in the loop.
    ///
    /// The vision tower and the text model share one GPU, so a mixed run cannot say which of the two
    /// costs what. Encoding one image repeatedly isolates the ViT: no prefill, no decode, no KV
    /// writes — just the ViT graph, which is exactly the part the CoreML path would replace.
    func visionEncodeRounds(image: URL, rounds: Int, highDetail: Bool) async throws -> [Double] {
        guard let vision else {
            diagnostics("vision burn: no mtmd context (mmproj not loaded)")
            throw EngineError.unavailable
        }
        mtmd_set_image_max_slice_nums(vision, highDetail ? 9 : 1)
        // A preceding prefill releases the tower to give the memory back to the expert window, so
        // the weights have to come back before the ViT can be timed.
        if !mtmd_vision_loaded(vision) {
            diagnostics("vision burn: reloading the vision tower")
            guard mtmd_vision_reload(vision) else {
                diagnostics("vision burn: mtmd_vision_reload failed")
                throw EngineError.unavailable
            }
        }
        guard let bitmap = mtmd_helper_bitmap_init_from_file(vision, image.path(percentEncoded: false)) else {
            diagnostics("vision burn: bitmap failed for \(image.lastPathComponent)")
            throw EngineError.unreadableImage
        }
        defer { mtmd_bitmap_free(bitmap) }

        let chunks = mtmd_input_chunks_init()
        defer { mtmd_input_chunks_free(chunks) }
        // `mtmd_tokenize` splits the text on the context's media marker, so the marker in the prompt
        // has to be exactly that string. It also keeps the `const char *` past the call, so the
        // buffer has to stay alive across `mtmd_tokenize` — a bare Swift `String` would dangle and
        // the split would see an empty text (parts.size()==0 overflows to (size_t)-1 upstream).
        let marker = mtmd_default_marker().map { String(cString: $0) } ?? "<__media__>"
        var bmp: OpaquePointer? = bitmap
        let rc: Int32 = marker.withCString { cText in
            var input = mtmd_input_text(text: cText, add_special: true, parse_special: true)
            return withUnsafeMutablePointer(to: &bmp) { ptr in
                mtmd_tokenize(vision, chunks, &input, ptr, 1)
            }
        }
        guard rc == 0 else {
            diagnostics("vision burn: mtmd_tokenize rc=\(rc) marker=\(marker)")
            throw EngineError.unavailable
        }

        guard let imageChunk = (0..<mtmd_input_chunks_size(chunks)).lazy
            .map({ mtmd_input_chunks_get(chunks, $0) })
            .first(where: { $0 != nil && mtmd_input_chunk_get_type($0) == MTMD_INPUT_CHUNK_TYPE_IMAGE })
        else { throw EngineError.unreadableImage }

        let nTokens = mtmd_input_chunk_get_n_tokens(imageChunk)
        diagnostics("vision burn: \(rounds) rounds, image tokens=\(nTokens)")

        var samples: [Double] = []
        for round in 1...rounds {
            let start = ContinuousClock.now
            let e = mtmd_encode_chunk(vision, imageChunk)
            let ms = Double((ContinuousClock.now - start).components.attoseconds) / 1e15
            guard e == 0 else { throw EngineError.unavailable }
            samples.append(ms)
            diagnostics(String(format: "vision encode %2d %.1f ms", round, ms))
        }
        return samples
    }

    // MARK: Generation

    private func run(
        _ request: GenerateRequest,
        into continuation: AsyncThrowingStream<GenerationEvent, any Error>.Continuation
    ) async {
        guard let context, let model, let vocab else {
            continuation.finish(throwing: EngineError.notInstalled)
            return
        }

        var mediaCount = 0
        let marker = vision.map { _ in String(cString: mtmd_default_marker()!) } ?? ""
        let prompt = render(request, marker: marker, mediaCount: &mediaCount)

        let clock = ContinuousClock()
        let started = clock.now

        do {
            try prefill(prompt: prompt, request: request, into: continuation)
            // Prefill is a different phase with a different cost — an image can spend most of a
            // turn there — so the reported speed starts after it. Charging decode for prefill is
            // what made a phone generating 20 tok/s report half that.
            let decodeStart = clock.now
            let produced = try await decodeLoop(
                context: context,
                vocab: vocab,
                params: request.params,
                thinking: request.thinking,
                ignoreEOS: request.ignoreEOS,
                into: continuation
            )
            let decodeElapsed = clock.now - decodeStart
            let decodeSeconds = Double(decodeElapsed.components.seconds)
                + Double(decodeElapsed.components.attoseconds) / 1e18
            let elapsed = clock.now - started
            let seconds = Double(elapsed.components.seconds)
                + Double(elapsed.components.attoseconds) / 1e18
            let rate = decodeSeconds > 0 ? Double(produced) / decodeSeconds : 0
            continuation.yield(.done(tokensPerSecond: rate, seconds: seconds))
            continuation.finish()
        } catch {
            continuation.finish(throwing: error)
        }
    }

    /// Runs the prompt through the model. Images go through the mmproj; a text-only model takes the
    /// plain `llama_batch` path.
    private func prefill(
        prompt: String,
        request: GenerateRequest,
        into continuation: AsyncThrowingStream<GenerationEvent, any Error>.Continuation
    ) throws {
        guard let context else { throw EngineError.unavailable }
        llama_memory_clear(llama_get_memory(context), true)

        if let vision {
            // 高清细节 controls the slice cap the MiniCPM-V preprocessor may use. The GGUF carries
            // 9 (a 3x3 grid plus the overview); 1 means overview only. It has to be set before
            // `mtmd_tokenize`, which is where the grid is chosen.
            //
            let slices = Self.visionSliceLimit(highDetail: request.highDetail)
            mtmd_set_image_max_slice_nums(vision, slices)

            let hasImages = request.messages.contains { !$0.images.isEmpty }
            // The encoder is ~1.2 GiB and is only needed while an image is being turned into
            // embeddings. It is released after every prefill, so it has to come back for the next
            // picture — that trade is what lets a text turn use the memory for the expert window.
            if hasImages, !mtmd_vision_loaded(vision) {
                let reloadStart = ContinuousClock.now
                guard mtmd_vision_reload(vision) else {
                    diagnostics("mtmd_vision_reload failed")
                    throw EngineError.unavailable
                }
                diagnostics("vision reloaded in \(ContinuousClock.now - reloadStart)")
            }

            var bitmaps: [OpaquePointer?] = []
            for message in request.messages {
                for image in message.images {
                    guard let url = imageFiles[image.id] else { throw EngineError.notInstalled }
                    guard let bitmap = mtmd_helper_bitmap_init_from_file(vision, url.path(percentEncoded: false)) else {
                        diagnostics("bitmap failed: \(url.lastPathComponent)")
                        throw EngineError.unreadableImage
                    }
                    bitmaps.append(bitmap)
                }
            }
            defer { bitmaps.forEach { mtmd_bitmap_free($0) } }

            let chunks = mtmd_input_chunks_init()
            defer { mtmd_input_chunks_free(chunks) }

            let rc: Int32 = prompt.withCString { text in
                var input = mtmd_input_text(text: text, add_special: true, parse_special: true)
                return bitmaps.withUnsafeMutableBufferPointer { buffer in
                    mtmd_tokenize(vision, chunks, &input, buffer.baseAddress, buffer.count)
                }
            }
            guard rc == 0 else {
                diagnostics("mtmd_tokenize failed: \(rc) images=\(bitmaps.count)")
                throw EngineError.unavailable
            }

            var past: llama_pos = 0
            let eval: Int32 = mtmd_helper_eval_chunks(
                vision, context, chunks, 0, 0, 2048, true, &past
            )
            guard eval == 0 else {
                diagnostics("mtmd_helper_eval_chunks failed: \(eval)")
                throw EngineError.outOfMemory
            }

            // The embeddings are in the KV cache now, so the encoder is dead weight for the rest of
            // the turn — and the most expensive dead weight there is.
            if mtmd_vision_loaded(vision) {
                let before = Self.memorySnapshot()
                mtmd_vision_unload(vision)
                diagnostics("vision released after prefill: \(before) -> \(Self.memorySnapshot())")
            }
            return
        }

        var tokens = tokenize(prompt)
        guard !tokens.isEmpty else { throw EngineError.unavailable }

        let batchSize = Int(llama_n_batch(context))
        var offset = 0
        while offset < tokens.count {
            if Task.isCancelled { break }
            let count = min(batchSize, tokens.count - offset)
            let rc: Int32 = tokens.withUnsafeMutableBufferPointer { buffer in
                let batch = llama_batch_get_one(buffer.baseAddress! + offset, Int32(count))
                return llama_decode(context, batch)
            }
            guard rc == 0 else {
                diagnostics("llama_decode (prompt) failed: \(rc)")
                throw EngineError.outOfMemory
            }
            offset += count
        }
    }

    /// Streams text tokens. Returns how many were produced.
    @discardableResult
    private func decodeLoop(
        context: OpaquePointer,
        vocab: OpaquePointer,
        params: GenerationParams,
        thinking: Bool,
        ignoreEOS: Bool = false,
        into continuation: AsyncThrowingStream<GenerationEvent, any Error>.Continuation
    ) async throws -> Int {
        let chainParams = llama_sampler_chain_default_params()
        guard let sampler = llama_sampler_chain_init(chainParams) else {
            throw EngineError.unavailable
        }
        defer { llama_sampler_free(sampler) }

        if params.repeatPenalty > 0 {
            llama_sampler_chain_add(sampler, llama_sampler_init_penalties(64, Float(params.repeatPenalty), 0, 0))
        }
        if params.topK > 0 {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_k(Int32(params.topK)))
        }
        if params.topP > 0 && params.topP < 1 {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(Float(params.topP), 1))
        }
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(Float(max(params.temperature, 0))))
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(UInt32.random(in: 0...UInt32.max)))

        var pending = Data()
        var limit = max(1, params.maxTokens)
        var produced = 0
        // With 思考模式 on, everything up to `</think>` is the trace and the rest is the answer.
        var inReasoning = thinking
        var carry = ""
        let marker = "</think>"

        // The live number is a trailing window over decode only: prefill already ran before this
        // loop started, so nothing here is contaminated by it.
        let clock = ContinuousClock()
        let decodeStart = clock.now
        var samples: [(tokens: Int, seconds: Double)] = []
        var lastReport = -1.0
        let span = 8

        while limit > 0 {
            if Task.isCancelled { return produced }

            let token = llama_sampler_sample(sampler, context, -1)
            if !ignoreEOS, llama_vocab_is_eog(vocab, token) { break }
            llama_sampler_accept(sampler, token)

            var piece = [CChar](repeating: 0, count: 256)
            var written = llama_token_to_piece(vocab, token, &piece, Int32(piece.count), 0, false)
            if written < 0 {
                piece = [CChar](repeating: 0, count: Int(-written))
                written = llama_token_to_piece(vocab, token, &piece, Int32(piece.count), 0, false)
            }
            if written > 0 {
                pending.append(contentsOf: piece.prefix(Int(written)).map { UInt8(bitPattern: $0) })
                if let text = String(data: pending, encoding: .utf8), !text.isEmpty {
                    pending.removeAll(keepingCapacity: true)
                    carry += text
                } else if pending.count > 8 {
                    // Broken sequence: show what we have rather than holding it forever.
                    carry += String(decoding: pending, as: UTF8.self)
                    pending.removeAll(keepingCapacity: true)
                }

                if inReasoning, let split = carry.range(of: marker) {
                    let trace = String(carry[carry.startIndex..<split.lowerBound])
                    if !trace.isEmpty { continuation.yield(.reasoning(delta: trace)) }
                    carry = String(carry[split.upperBound...])
                    inReasoning = false
                }

                if inReasoning {
                    // Hold back as many characters as the marker is long, so a split marker is
                    // never shown as part of the trace.
                    if carry.count > marker.count {
                        let cut = carry.index(carry.endIndex, offsetBy: -marker.count)
                        continuation.yield(.reasoning(delta: String(carry[carry.startIndex..<cut])))
                        carry = String(carry[cut...])
                    }
                } else if !carry.isEmpty {
                    continuation.yield(.text(delta: carry))
                    carry = ""
                }
            }

            produced += 1
            limit -= 1

            var next = token
            let rc = llama_decode(context, llama_batch_get_one(&next, 1))
            if rc != 0 {
                diagnostics("llama_decode (token) failed: \(rc)")
                break
            }

            // Reported after the decode, so each sample covers work that actually happened.
            let elapsed = clock.now - decodeStart
            let at = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
            samples.append((produced, at))
            if samples.count > span + 1 { samples.removeFirst() }
            if let oldest = samples.first, samples.count > 1, at - lastReport >= 0.15 {
                let window = at - oldest.seconds
                if window > 0 {
                    continuation.yield(.speed(tokensPerSecond: Double(produced - oldest.tokens) / window))
                }
                lastReport = at
            }
        }
        if !carry.isEmpty {
            continuation.yield(inReasoning ? .reasoning(delta: carry) : .text(delta: carry))
        }
        return produced
    }

    // MARK: Prompt

    /// ChatML, which is what the MiniCPM-V GGUFs carry. The template writes an empty `<think>`
    /// block to switch thinking off; 思考模式 leaves the block open so the model reasons first.
    private func render(_ request: GenerateRequest, marker: String, mediaCount: inout Int) -> String {
        var out = ""
        if !request.system.isEmpty {
            out += "<|im_start|>system\n\(request.system)<|im_end|>\n"
        }
        for message in request.messages {
            switch message.role {
            case .user:
                var content = message.text
                if !message.images.isEmpty {
                    let marks = Array(repeating: marker, count: message.images.count).joined(separator: "\n")
                    mediaCount += message.images.count
                    content = content.isEmpty ? marks : marks + "\n" + content
                }
                out += "<|im_start|>user\n\(content)<|im_end|>\n"
            case .assistant:
                out += Self.closedThinkingPrefix + "\(message.text)<|im_end|>\n"
            }
        }
        out += request.thinking ? Self.thinkingPrefix : Self.closedThinkingPrefix
        return out
    }

    /// An assistant turn that ends by opening a think block, so the model reasons before answering.
    private static let thinkingPrefix = "<|im_start|>assistant\n<think>\n"
    /// A finished assistant turn: the same block, already closed.
    private static let closedThinkingPrefix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    private func tokenize(_ text: String) -> [llama_token] {
        guard let vocab else { return [] }
        var capacity = Int32(text.utf8.count) + 32
        var tokens = [llama_token](repeating: 0, count: Int(capacity))
        let count: Int32 = text.withCString { pointer in
            llama_tokenize(vocab, pointer, Int32(text.utf8.count), &tokens, capacity, true, true)
        }
        if count < 0 {
            capacity = -count
            tokens = [llama_token](repeating: 0, count: Int(capacity))
            return text.withCString { pointer in
                let written = llama_tokenize(vocab, pointer, Int32(text.utf8.count), &tokens, capacity, true, true)
                return written > 0 ? Array(tokens.prefix(Int(written))) : []
            }
        }
        return Array(tokens.prefix(Int(count)))
    }

    // MARK: Teardown

    private func unloadNow() {
        // The mtmd context keeps `coremlPath` as a bare `const char *`, so it has to outlive
        // `mtmd_free` and be released after it. Nothing else frees it, which used to leak the
        // string on every model switch.
        if let vision { mtmd_free(vision) }
        vision = nil
        if let coremlPath {
            free(coremlPath)
            self.coremlPath = nil
        }
        if let context { llama_free(context) }
        context = nil
        if let model { llama_model_free(model) }
        model = nil
        vocab = nil
        loadedID = nil
        imageFiles.removeAll()
    }

    private func diagnostics(_ message: String) {
        let line = "LComniEngine: \(message)\n"
        fputs(line, stderr)
        if let file = Self.mirroredLog {
            fputs(line, file)
            fflush(file)
        }
    }
}
