import Foundation
@preconcurrency import AVFoundation
import LComniCore
import SwiftUI
import UIKit
import llama

extension AppModel {
    /// The real engine, unless `-stub` asks for the design placeholder.
    ///
    /// With no model installed the app lands on onboarding and downloads one. `-model-dir` adds a
    /// folder to read from in place, which is how the simulator runs a model off the Mac without
    /// copying it into the container.
    static func launching(arguments: [String] = ProcessInfo.processInfo.arguments) -> AppModel {
        if arguments.contains("-stub") { return .stubbed(arguments: arguments) }

        let dirs = modelRoots(arguments: arguments)
        var store = LocalModelStore(extraRoots: dirs.roots, exactDirs: dirs.exact)
        store.expertLayouts = LlamaEngine.expertLayouts
        let engine = LlamaEngine(store: store)
        return AppModel(
            localEngine: engine,
            modelStore: store,
            persistence: JSONFilePersistence()
        )
    }

    /// `-model-dir <path>` naming a folder of `.gguf` files adds exactly that folder; naming a
    /// folder of such folders scans inside it. Repeating the flag is allowed.
    struct ModelDirs {
        var exact: [URL] = []
        var roots: [URL] = []
    }

    static func modelRoots(arguments: [String]) -> ModelDirs {
        var dirs = ModelDirs()
        var index = arguments.startIndex
        while index < arguments.endIndex {
            if arguments[index] == "-model-dir", arguments.indices.contains(index + 1) {
                let url = URL(fileURLWithPath: arguments[index + 1], isDirectory: true)
                let contents = (try? FileManager.default.contentsOfDirectory(atPath: url.path(percentEncoded: false))) ?? []
                if contents.contains(where: { $0.lowercased().hasSuffix(".gguf") }) {
                    dirs.exact.append(url)
                } else {
                    dirs.roots.append(url)
                }
                index += 2
            } else {
                index += 1
            }
        }
        return dirs
    }
}

/// Command-line hooks so the engine and the downloader can be checked from
/// `simctl launch --console-pty` without tapping through the UI.
enum EngineSelfTest {
    nonisolated private static func log(_ line: String) {
        // fputs, not FileHandle: a closed stderr would throw an ObjC exception and abort the app.
        fputs("SELFTEST \(line)\n", stderr)
        appendToSelfTestFile("SELFTEST \(line)")
    }

    nonisolated private static func appendToSelfTestFile(_ line: String) {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
        guard let url = dir?.appendingPathComponent("duplex-selftest.log") else { return }
        let data = Data((line + "\n").utf8)
        if let handle = try? FileHandle(forWritingTo: url) {
            defer { try? handle.close() }
            try? handle.seekToEnd()
            try? handle.write(contentsOf: data)
        } else {
            try? data.write(to: url)
        }
    }

    nonisolated static func resetSelfTestFile() {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
        if let url = dir?.appendingPathComponent("duplex-selftest.log") {
            try? FileManager.default.removeItem(at: url)
        }
    }

    nonisolated static func footprintMB() -> String {
        String(format: "%.0fMiB", LlamaEngine.memoryFootprint() / 1024 / 1024)
    }

    nonisolated final class UnitCounters: @unchecked Sendable {
        private let lock = NSLock()
        private var _sent = 0
        private var _heard = 0
        private var _speak = 0

        var sent: Int {
            get { lock.withLock { _sent } }
            set { lock.withLock { _sent = newValue } }
        }
        var heard: Int {
            get { lock.withLock { _heard } }
            set { lock.withLock { _heard = newValue } }
        }
        var speak: Int {
            get { lock.withLock { _speak } }
            set { lock.withLock { _speak = newValue } }
        }
    }

    /// The same store the app builds, so `-model-dir` works in the hooks too.
    private static func store(arguments: [String]) -> LocalModelStore {
        let dirs = AppModel.modelRoots(arguments: arguments)
        return LocalModelStore(extraRoots: dirs.roots, exactDirs: dirs.exact)
    }

    /// `-engine-selftest`: load the first (or named) installed model and generate one answer.
    static func run(arguments: [String]) async {
        // A benchmark outlives the display's idle timer: a Vision burn runs for minutes and a
        // Power Profiler recording needs the device awake for the whole run. Letting the screen
        // lock here does not slow the test down, it suspends the app and silently loses the
        // samples.
        await MainActor.run { UIApplication.shared.isIdleTimerDisabled = true }
        let store = store(arguments: arguments)
        let installed = await store.installed()
        log("models: \(installed)")
        // The smallest installed one by default: the catalog also lists models that were never fetched.
        let present = Set(installed)
        let smallest = await store.catalog(device: DeviceProfile(canRun: true))
            .filter { present.contains($0.id) }
            .min { $0.sizeGB < $1.sizeGB }?.id
        let id = SelfTestPrompt.model(arguments: arguments) ?? smallest ?? installed.first
        guard let id else {
            log("FAIL no model under \(LocalModelStore.defaultRoot.path(percentEncoded: false))")
            return
        }

        let engine = LlamaEngine(store: store)
        do {
            await engine.setContextLength(Preset.balanced.params!.nCtx)
            try await engine.load(optionID: id)
            log("loaded \(id)")
        } catch {
            log("FAIL load \(error)")
            return
        }

        var images: [PreparedImage] = []
        // `-engine-selftest-image` may repeat. A repeated flag is the only way to exercise what
        // happens with two or three pictures in one message.
        for path in SelfTestPrompt.imagePaths(arguments: arguments) {
            do {
                images.append(try await engine.prepareImage(URL(fileURLWithPath: path)))
                log("image \(path)")
            } catch {
                log("FAIL image \(error)")
                return
            }
        }
        log("images=\(images.count)")

        // `-vision-burn <rounds>`: price the ViT on its own, before anything else loads. Running it
        // after the LLM has warmed up leaves no headroom for the tower on a 12 GB phone, and jetsam
        // kills the process before the first sample.
        if let rounds = SelfTestPrompt.visionBurnRounds(arguments: arguments), rounds > 0,
           let image = SelfTestPrompt.imagePaths(arguments: arguments).first {
            do {
                let samples = try await engine.visionEncodeRounds(
                    image: URL(fileURLWithPath: image), rounds: rounds,
                    highDetail: arguments.contains("-high-detail"))
                if !samples.isEmpty {
                    let mean = samples.reduce(0, +) / Double(samples.count)
                    log(String(format: "vision burn summary: %d rounds, mean %.1f ms, min %.1f, max %.1f",
                               samples.count, mean, samples.min() ?? 0, samples.max() ?? 0))
                }
            } catch {
                log("FAIL vision burn \(error)")
            }
            // The caller asked for the ViT only; skip the LLM answer so memory stays bounded.
            if arguments.contains("-vision-only") { return }
        }

        let request = GenerateRequest(
            modelID: id,
            system: "你是一个耐心、直接的助手。回答简短，先说结论。",
            messages: [.init(role: .user, text: SelfTestPrompt.text(arguments: arguments), images: images)],
            params: Preset.balanced.params!,
            thinking: arguments.contains("-thinking"),
            highDetail: arguments.contains("-high-detail"),
            canRemember: false
        )

        var answer = ""
        do {
            var trace = ""
            for try await event in engine.generate(request) {
                switch event {
                case .text(let delta):
                    answer += delta
                case .reasoning(let delta):
                    trace += delta
                case .speed(let rate):
                    log(String(format: "speed %.1f tok/s", rate))
                case .done(let rate, let seconds):
                    log(String(format: "done %.1f tok/s in %.2fs", rate, seconds))
                default:
                    break
                }
            }
            if !trace.isEmpty { log("trace: \(trace.prefix(400))") }
            log("answer: \(answer)")
        } catch {
            log("FAIL generate \(error)")
        }

        // `-engine-burn <seconds>`: after the single answer above, keep the machine busy until the
        // deadline and print one sample per round. A phone only throttles after minutes of sustained
        // load, which a single short answer never reaches.
        if let seconds = SelfTestPrompt.burnSeconds(arguments: arguments), seconds > 0 {
            await burn(engine: engine, optionID: id, seconds: seconds,
                       tokens: SelfTestPrompt.burnTokens(arguments: arguments))
        }
    }

    /// Sustained-load loop: generate repeatedly until the deadline, then summarise the rate curve.
    /// Each sample is the cumulative rate over that round, so a downward trend is throttling rather
    /// than per-answer variance — the prompt is identical every round.
    private static func burn(engine: LlamaEngine, optionID: String, seconds: Int, tokens: Int,
                             arguments: [String] = ProcessInfo.processInfo.arguments) async {
        // An instruction the model will keep satisfying instead of answering once and stopping:
        // it lists numbers with no natural end, so EOS rarely fires before `maxTokens`.
        let prompt = "请从 1 开始依次输出自然数，每个数字用逗号分隔，不要停止，不要解释，一直输出到被强制截断为止。"
        let deadline = ContinuousClock.now.advanced(by: .seconds(seconds))
        var round = 0
        var rates: [(elapsed: Double, rate: Double)] = []
        var labelledRates: [(String, Double)] = []
        let started = ContinuousClock.now
        let sweep = SelfTestPrompt.moeTopKSweep(arguments: arguments)
        log("burn start: \(seconds)s, \(tokens) tokens/round, model=\(optionID)"
            + (sweep.isEmpty ? "" : ", topk sweep \(sweep)"))

        while ContinuousClock.now < deadline {
            round += 1
            // Rotate the top-k before each round, so every configuration sees the same thermal history
            // and the same already-warm page cache.
            var topkLabel = "table"
            if !sweep.isEmpty {
                let k = sweep[(round - 1) % sweep.count]
                topkLabel = k == 0 ? "table" : "\(k)"
                if k > 0 { await engine.setMoETopK(k) }
            }
            var params = Preset.balanced.params!
            params.maxTokens = tokens
            params.temperature = 0.0
            let request = GenerateRequest(
                modelID: optionID,
                system: "你是一个严格执行指令的助手。",
                messages: [.init(role: .user, text: prompt, images: [])],
                params: params,
                thinking: false,
                highDetail: false,
                canRemember: false,
                ignoreEOS: true
            )
            do {
                for try await event in engine.generate(request) {
                    if case .done(let rate, let answerSeconds) = event {
                        let elapsed = Double(started.duration(to: .now).components.seconds)
                        rates.append((elapsed, rate))
                        labelledRates.append((topkLabel, rate))
                        let mb = LlamaEngine.memoryFootprint() / 1024 / 1024
                        let tokensPerRound = Int((rate * answerSeconds).rounded())
                        log(String(format: "burn %2d k=%@ t=%5.1fs %5.1f tok/s (%d tok in %.2fs) rss=%.0fMiB",
                                   round, topkLabel, elapsed, rate, tokensPerRound, answerSeconds, mb))
                    }
                }
            } catch {
                log("FAIL burn round \(round): \(error)")
                break
            }
        }

        guard rates.count >= 4 else {
            log("burn: too few samples (\(rates.count))")
            return
        }
        // First and last quarter, so warm-up and end-state are not mixed into one average.
        let quarter = max(1, rates.count / 4)
        let head = rates.prefix(quarter).map(\.rate)
        let tail = rates.suffix(quarter).map(\.rate)
        let headAvg = head.reduce(0, +) / Double(head.count)
        let tailAvg = tail.reduce(0, +) / Double(tail.count)
        let all = rates.map(\.rate)
        log(String(format: "burn summary: %d rounds, mean %.1f tok/s", rates.count,
                   all.reduce(0, +) / Double(all.count)))
        log(String(format: "burn thermal: first %.1f -> last %.1f tok/s (%.1f%%)",
                   headAvg, tailAvg, tailAvg / headAvg * 100 - 100))
        // Per-top-k means. Comparisons are only meaningful within one session, so report the label the
        // round actually ran with rather than a single blended average.
        if !sweep.isEmpty {
            var byK: [String: [Double]] = [:]
            for (label, rate) in labelledRates { byK[label, default: []].append(rate) }
            for (label, values) in byK.sorted(by: { $0.key < $1.key }) {
                log(String(format: "burn sweek k=%@: %d rounds, mean %.1f tok/s",
                           label, values.count, values.reduce(0, +) / Double(values.count)))
            }
        }
        let mb = LlamaEngine.memoryFootprint() / 1024 / 1024
        log(String(format: "burn memory: rss=%.0fMiB", mb))
    }

    nonisolated static func resolvePath(_ raw: String) -> String {
        if raw.hasPrefix("/") {
            return raw
        }
        return NSHomeDirectory() + "/" + raw
    }

    ///
    static func memoryReport(arguments: [String]) async {
        let physical = Double(ProcessInfo.processInfo.physicalMemory) / 1024 / 1024 / 1024
        let footprint = LlamaEngine.memoryFootprint() / 1024 / 1024
        let available = Double(os_proc_available_memory()) / 1024 / 1024
        let limit = footprint + available
        log(String(format: "mem: physical=%.2fGiB  footprint=%.0fMiB  available=%.0fMiB  limit=%.0fMiB",
                   physical, footprint, available, limit))
        log(String(format: "mem: headroom %.0f MiB (limit - footprint)", available))

        if arguments.contains("-mem-with-model") {
            let store = store(arguments: arguments)
            let installed = await store.installed()
            if let id = SelfTestPrompt.model(arguments: arguments) ?? installed.first(where: { $0.hasPrefix("o5") }) {
                if let files = try? store.files(for: id) {
                    log("mem: loading \(id) …")
                    let engine = LlamaEngine(store: store)
                    let bank = SelfTestPrompt.moeBank(arguments: arguments) ?? 256
                    do {
                        await engine.setContextLength(Preset.balanced.params!.nCtx)
                        try await engine.load(optionID: id)
                        _ = files
                        let f2 = LlamaEngine.memoryFootprint() / 1024 / 1024
                        let a2 = Double(os_proc_available_memory()) / 1024 / 1024
                        log(String(format: "mem: after load footprint=%.0fMiB available=%.0fMiB (bank=%d)",
                                   f2, a2, bank))
                    } catch {
                        log("FAIL load: \(error)")
                    }
                }
            }
        }
        log("mem-report done")
    }

    ///
    ///
    static func memoryCeiling(arguments: [String]) async {
        let stepMiB = 256
        var blocks: [[UInt8]] = []
        log("mem-ceiling: step=\(stepMiB)MiB  start footprint=\(footprintMB())")

        var i = 0
        while i < 200 {
            var block = [UInt8](repeating: 0, count: stepMiB * 1024 * 1024)
            block.withUnsafeMutableBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                let page = 16 * 1024
                var off = 0
                while off < buf.count {
                    base[off] = 1
                    off += page
                }
            }
            blocks.append(block)
            i += 1
            let fp  = LlamaEngine.memoryFootprint() / 1024 / 1024
            let av  = Double(os_proc_available_memory()) / 1024 / 1024
            log(String(format: "mem-ceiling: +%d MiB  footprint=%.0fMiB  available=%.0fMiB  limit=%.0fMiB",
                       i * stepMiB, fp, av, fp + av))
            try? await Task.sleep(for: .milliseconds(120))
        }
        log("mem-ceiling: survived, allocated \(i * stepMiB) MiB (hold 5s)")
        try? await Task.sleep(for: .seconds(5))
        blocks.removeAll()
        log("mem-ceiling done")
    }

    ///
    static func readBandwidth(arguments: [String]) async {
        guard let index = arguments.firstIndex(of: "-read-bw"),
              arguments.indices.contains(index + 1) else {
            log("FAIL -read-bw needs a model path")
            return
        }
        let path = resolvePath(arguments[index + 1])
        guard FileManager.default.fileExists(atPath: path) else {
            log("FAIL missing \(path)")
            return
        }
        //
        log("read-bw: \(path)")
        for budget in [104, 208, 416, 1024] as [Int32] {
            let rc = path.withCString { omni_ios_probe_read_bw($0, 8, budget) }
            log("read-bw budget=\(budget)MiB rc=\(rc)")
        }
        log("read-bw done")
    }

    ///
    static func ditProbe(arguments: [String]) async {
        guard let index = arguments.firstIndex(of: "-dit-probe"),
              arguments.indices.contains(index + 1) else {
            log("FAIL -dit-probe needs a modelc path")
            return
        }
        let path = resolvePath(arguments[index + 1])
        var iters: Int32 = 10
        if arguments.indices.contains(index + 2), let n = Int32(arguments[index + 2]) {
            iters = n
        }
        log("dit probe: \(path) iters=\(iters) footprint=\(footprintMB())")
        let rc = path.withCString { omni_ios_probe_dit($0, iters) }
        log("dit probe done rc=\(rc) footprint=\(footprintMB())")
    }

    ///
    static func aneProbe(arguments: [String]) async {
        guard let index = arguments.firstIndex(of: "-ane-probe"),
              arguments.indices.contains(index + 1) else {
            log("FAIL -ane-probe needs a path")
            return
        }
        let raw = arguments[index + 1]
        let path = resolvePath(raw)
        log("ane probe: \(path) footprint=\(footprintMB())")
        let rc = path.withCString { omni_ios_probe_encoder($0) }
        log("ane probe done rc=\(rc)")
    }

    ///
    ///
    static func duplexRun(arguments: [String]) async {
        guard let seconds = SelfTestPrompt.duplexSeconds(arguments: arguments), seconds > 0 else {
            log("FAIL -duplex-selftest needs seconds")
            return
        }
        let store = store(arguments: arguments)
        let installed = await store.installed()
        log("models: \(installed)")
        guard let id = SelfTestPrompt.model(arguments: arguments) ?? installed.first(where: { $0.hasPrefix("o5") }) ?? installed.first else {
            log("FAIL no model")
            return
        }
        guard let files = try? store.files(for: id) else {
            log("FAIL model files for \(id)")
            return
        }
        let audio = files.model.deletingLastPathComponent().appendingPathComponent("audio.gguf")
        guard FileManager.default.fileExists(atPath: audio.path(percentEncoded: false)) else {
            log("FAIL missing audio.gguf in \(files.model.deletingLastPathComponent().path(percentEncoded: false))")
            return
        }

        let duplexDefaults = DuplexAssets.duplexDefaults(llmPath: files.model.path(percentEncoded: false))
        let bank = SelfTestPrompt.moeBank(arguments: arguments) ?? duplexDefaults.slotBank
        let resident = SelfTestPrompt.moeResident(arguments: arguments) ?? duplexDefaults.prefillResident
        resetSelfTestFile()
        log("duplex start: model=\(id) bank=\(bank) resident=\(resident) footprint=\(footprintMB())")
        let engine = DuplexEngine()
        let withVision = arguments.contains("-duplex-vision") || arguments.contains("-duplex-vision-ane")
        let modelDir = files.model.deletingLastPathComponent()
        var coremlDir: String?
        if arguments.contains("-duplex-vision-ane") {
            // Same resolution the engine uses, so both the V4.7 spelling and the
            // `coreml_<model>_...` convention are found. O5 ships the latter.
            if let dir = LlamaEngine.coremlModelURL(beside: modelDir) {
                coremlDir = dir.path(percentEncoded: false)
                log("vision encoder: \(coremlDir!)")
            } else {
                log("FAIL -duplex-vision-ane: no coreml_*.mlmodelc or \(LlamaEngine.coremlModelName).mlmodelc beside \(modelDir.lastPathComponent)")
                return
            }
        }
        //
        let ttsWanted = arguments.contains("-tts") && !arguments.contains("-no-tts")
        let ttsPath = ttsWanted
            ? DuplexAssets.resolveTTS(modelDir: files.model.deletingLastPathComponent())
            : nil
        log(ttsPath.map { "tts: \($0)" } ?? "tts: off (default; pass -tts to enable)")

        var ditDone = false
        let ditDisabled = arguments.contains("-no-dit-coreml")
        for name in (ditDisabled ? [] : ["ane_o5_t2w_dit_f16_chunk56_cache396.mlmodelc"]) {
            let ditDir = files.model.deletingLastPathComponent()
                .appendingPathComponent(name, isDirectory: true)
            if FileManager.default.fileExists(atPath: ditDir.path(percentEncoded: false)) {
                let p = ditDir.path(percentEncoded: false)
                //
                setenv("OMNI_T2W_DIT_COREML", p, 1)
                setenv("OMNI_T2W_DIT_ENABLE", "1", 1)
                log("dit coreml: \(ditDir.lastPathComponent)")
                ditDone = true
                break
            }
        }
        if !ditDone {
            log(ditDisabled ? "dit coreml: disabled via -no-dit-coreml (DiT on ggml)"
                            : "dit coreml: not installed (DiT on ggml; slow on phone CPU)")
        }
        DuplexAssets.configureEnvironment(modelDir: files.model.deletingLastPathComponent())
        let playback = AudioPlayback(sampleRate: DuplexEngine.ttsSampleRate)
        let measureSpeech = getenv("OMNI_SPEECH_BENCH") != nil
        engine.pcmSink = { samples in
            let now = measureSpeech ? DispatchTime.now().uptimeNanoseconds : 0
            playback.enqueue(samples)
            if measureSpeech { fputs("SELFTEST sink ns=\(now) n=\(samples.count)\n", stderr) }
        }
        do {
            try playback.start()
        } catch {
            log("WARN tts playback unavailable: \(error.localizedDescription)")
        }
        do {
            try await engine.load(llm: files.model.path(percentEncoded: false),
                                  mmproj: withVision ? files.mmproj?.path(percentEncoded: false) : nil,
                                  audio: audio.path(percentEncoded: false),
                                  tts: ttsPath,
                                  outputDir: NSTemporaryDirectory() + "duplex",
                                  coremlDir: coremlDir,
                                  nCtx: DuplexAssets.duplexContextLength(),
                                  nGpuLayers: 999,
                                  moeSlotBank: bank,
                                  decodeWindow: SelfTestPrompt.moeWindow(arguments: arguments) ?? duplexDefaults.decodeWindow,
                                  prefillResident: resident,
                                  moeLayerWindows: SelfTestPrompt.moeLayers(arguments: arguments) ?? duplexDefaults.moeLayerWindows,
                                  layerProfile: SelfTestPrompt.moeProfile(arguments: arguments))
            let refAudio = DuplexAssets.resolveRefAudio(modelDir: files.model.deletingLastPathComponent())
            log("ref audio: \(refAudio ?? "(missing)")")
            try await engine.begin(refAudio: refAudio)
        } catch {
            log("FAIL duplex load/begin: \(error)")
            return
        }
        log("duplex ready, footprint=\(footprintMB()), running \(seconds)s")
        if arguments.contains("-duplex-camera-probe") {
            let cam = DuplexCamera()
            let ok = await cam.start()
            try? await Task.sleep(for: .milliseconds(1600))
            let path = cam.latestJPEGPath()
            let size = path.flatMap { try? FileManager.default.attributesOfItem(atPath: $0)[.size] as? NSNumber }??.intValue ?? 0
            log("camera probe: ok=\(ok) path=\(path ?? "nil") bytes=\(size)")
            cam.stop()
        }

        let mic = MicCapture(sampleRate: DuplexEngine.sampleRate)
        let started = ContinuousClock.now
        let counters = UnitCounters()
        let fixtureStart = ContinuousClock.now
        engine.onUnit = { unit in
            counters.heard += 1
            if unit.isSpeak { counters.speak += 1 }
            let elapsed = Double(fixtureStart.duration(to: .now).components.attoseconds) / 1e18
                + Double(fixtureStart.duration(to: .now).components.seconds)
            if counters.heard == 1 || counters.heard.isMultiple(of: 10) {
                log("thermal unit=\(counters.heard) state=\(ProcessInfo.processInfo.thermalState.rawValue)")
            }
            let flag = unit.msTotal > 1000 ? " OVER" : ""
            let tail = unit.isSpeak ? " text=\(unit.text)" : ""
            log(String(format: "unit %2d t=%.2fs %@ n_past=%d prefill=%.0fms decode=%.0fms total=%.0fms%@%@",
                       counters.heard, elapsed,
                       unit.isSpeak ? "SPEAK " : "LISTEN",
                       unit.nPast, unit.msPrefill, unit.msDecode, unit.msTotal, flag, tail))
        }

        if let fixture = SelfTestPrompt.duplexFixture(arguments: arguments) {
            var pushed = 0
            let t0 = ContinuousClock.now
            for i in 0..<fixture.count {
                let deadline = t0.advanced(by: .milliseconds(i * 1000))
                let now = ContinuousClock.now
                if now < deadline {
                    try? await Task.sleep(for: deadline - now)
                } else if i > 0 {
                    let late = deadline.duration(to: now)
                    let lateMs = Int(Double(late.components.attoseconds) / 1e15
                                     + Double(late.components.seconds) * 1000)
                    log("LATE unit \(i + 1): push \(lateMs)ms behind the 1s clock")
                }

                let path = String(format: "%@%04d.wav", fixture.prefix, i)
                let exists = FileManager.default.fileExists(atPath: path)
                let fsize = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber)?.intValue ?? -1
                guard let samples = Self.decodeWav(path) else {
                    log("FAIL decode \(path) exists=\(exists) size=\(fsize)")
                    break
                }
                let visionEvery: Int = {
                    if let k = arguments.firstIndex(of: "-duplex-vision-every"),
                       arguments.indices.contains(k + 1), let v = Int(arguments[k + 1]), v > 0 {
                        return v
                    }
                    return 1
                }()
                let imgPath = String(format: "%@%04d.jpg", fixture.prefix, i)
                let useFrame = (i % visionEvery == 0)
                let img: String? = useFrame && FileManager.default.fileExists(atPath: imgPath) ? imgPath : nil
                pushed += 1
                counters.sent = pushed
                if measureSpeech { fputs("SELFTEST push ns=\(DispatchTime.now().uptimeNanoseconds) unit=\(pushed)\n", stderr) }
                engine.push(samples, imagePath: img, seq: Int64(pushed))
            }
            try? await Task.sleep(for: .seconds(8))
            engine.end()
            log("duplex fixture done: pushed=\(pushed) results=\(counters.heard) speak=\(counters.speak)")
            exit(0)
        }

        mic.onUnit = { samples in
            guard counters.sent < seconds else { return }
            counters.sent += 1
            engine.push(samples, seq: Int64(counters.sent))
        }

        do {
            try mic.start()
        } catch {
            log("FAIL mic: \(error)")
            engine.end()
            return
        }

        while (ContinuousClock.now - started) < .seconds(seconds) {
            try? await Task.sleep(for: .milliseconds(100))
        }
        mic.stop()
        try? await Task.sleep(for: .seconds(3))
        engine.end()
        log("duplex selftest done: pushed=\(counters.sent) results=\(counters.heard) speak=\(counters.speak)")
    }

    static func micProbe(arguments: [String]) async {
        guard let i = arguments.firstIndex(of: "-mic-probe"), arguments.indices.contains(i + 1),
              let seconds = Int(arguments[i + 1]), seconds > 0 else {
            log("FAIL -mic-probe needs seconds")
            return
        }
        resetSelfTestFile()
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let wavPath = docs.appendingPathComponent("mic_probe.wav").path(percentEncoded: false)
        let mic = MicCapture(sampleRate: 16000)
        let lock = NSLock()
        var chunks: [Int16] = []
        var unitNo = 0
        mic.onLevel = { peak in
            _ = peak
        }
        mic.onUnit = { samples in
            let n = samples.count
            var peak: Float = 0
            var sumSq: Double = 0
            var dc: Double = 0
            var clipped = 0
            for v in samples {
                let a = abs(v)
                if a > peak { peak = a }
                if a >= 0.999 { clipped += 1 }
                sumSq += Double(v) * Double(v)
                dc += Double(v)
            }
            let rms = sqrt(sumSq / Double(max(1, n)))
            let dcMean = dc / Double(max(1, n))
            unitNo += 1
            log(String(format: "mic unit %2d n=%d peak=%.4f rms=%.5f dc=%+.5f clipped=%d",
                       unitNo, n, peak, rms, dcMean, clipped))
            var safe = [Int16]()
            safe.reserveCapacity(n)
            for v in samples {
                let c = max(-32767.0, min(32767.0, v * 32767.0))
                safe.append(Int16(c))
            }
            lock.withLock { chunks.append(contentsOf: safe) }
        }
        do {
            try DuplexAudioSession.configure()
            try mic.start()
        } catch {
            log("FAIL mic probe start: \(error)")
            return
        }
        log("mic probe started: hw=\(mic.hwDescription) target=16000Hz mono duration=\(seconds)s")

        var player: AVAudioPlayer?
        if let pi = arguments.firstIndex(of: "-mic-probe-play"), arguments.indices.contains(pi + 1) {
            var url = URL(fileURLWithPath: arguments[pi + 1])
            if !FileManager.default.fileExists(atPath: url.path) {
                url = docs.appendingPathComponent(arguments[pi + 1])
            }
            do {
                let p = try AVAudioPlayer(contentsOf: url)
                p.numberOfLoops = -1
                p.volume = 1.0
                p.prepareToPlay()
                p.play()
                player = p
                log("mic probe playing: \(url.path)")
            } catch {
                log("mic probe play failed: \(error)")
            }
        }

        try? await Task.sleep(for: .seconds(Double(seconds)))
        player?.stop()
        mic.stop()
        log("mic probe stopped: units=\(unitNo) convertErrors=\(mic.convertErrors)")

        let pcm = lock.withLock { chunks }
        var data = Data()
        func le32(_ v: UInt32) { var x = v.littleEndian; withUnsafeBytes(of: &x) { data.append(contentsOf: $0) } }
        func le16(_ v: UInt16) { var x = v.littleEndian; withUnsafeBytes(of: &x) { data.append(contentsOf: $0) } }
        let dataBytes = UInt32(pcm.count * 2)
        data.append(contentsOf: "RIFF".utf8); le32(36 + dataBytes); data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8); le32(16); le16(1); le16(1); le32(16000); le32(32000); le16(2); le16(16)
        data.append(contentsOf: "data".utf8); le32(dataBytes)
        var pcmData = Data(capacity: pcm.count * 2)
        for v in pcm { var x = v.littleEndian; withUnsafeBytes(of: &x) { pcmData.append(contentsOf: $0) } }
        data.append(pcmData)
        try? data.write(to: URL(fileURLWithPath: wavPath))
        log("mic probe wrote \(wavPath) samples=\(pcm.count) bytes=\(data.count)")
        exit(0)
    }

    nonisolated static func decodeWav(_ path: String) -> [Float]? {
        var buffer = [Float](repeating: 0, count: 16_000 * 4)
        let n = path.withCString { cpath in
            buffer.withUnsafeMutableBufferPointer { buf in
                omni_ios_decode_wav(cpath, buf.baseAddress, Int32(buf.count))
            }
        }
        guard n > 0 else { return nil }
        return Array(buffer.prefix(Int(n)))
    }

    /// `-les-selftest <gguf>`: read a streamed-expert header through the engine, before trusting a
    /// 15 GB download. Prints whether the runtime is present and what the file declares.
    static func lesProbe(arguments: [String]) async {
        log("engine expert layouts=\(LlamaEngine.expertLayouts.map(\.rawValue).sorted())")
        guard let path = SelfTestPrompt.lesPath(arguments: arguments) else {
            log("FAIL no -les-selftest path")
            return
        }
        let streamed = LlamaEngine.streamsExperts(path)
        log("file declares streamed experts=\(streamed)")
        guard streamed else { return }
        // Load through the real path, so the slot bank, the packed-region take and the resident-only
        // mapping are all exercised — not just the header read.
        // The folder holding the file must look like an installed model: `model.gguf` + `mmproj.gguf`.
        let folder = URL(fileURLWithPath: path).deletingLastPathComponent()
        var store = LocalModelStore(extraRoots: [folder.deletingLastPathComponent()])
        store.expertLayouts = LlamaEngine.expertLayouts
        let engine = LlamaEngine(store: store)
        let optionID = folder.lastPathComponent
        do {
            try await engine.load(optionID: optionID)
            log("loaded \(optionID) with streamed experts")
        } catch {
            log("FAIL load \(optionID): \(error)")
        }
        await engine.unload()
    }

    /// `-attach-selftest N`: attaches N synthesised pictures through the same path the tray uses,
    /// then sends. Logs what reached the draft, the message, and the engine's own diagnostics (which
    /// print `images=N`), so a multi-image failure can be located in the right layer.
    @MainActor
    /// `-use-model <option-id>`: switch to an installed model and answer once. Used to prove a
    /// hand-dropped model actually runs, without tapping through the model list.
    static func useModel(_ model: AppModel, arguments: [String]) async {
        await model.start()
        guard let id = SelfTestPrompt.model(arguments: arguments) ?? SelfTestPrompt.useModel(arguments: arguments) else {
            log("FAIL no -use-model")
            return
        }
        log("switching to \(id) installed=\(model.installed.sorted())")
        let started = ContinuousClock.now
        model.setModel(id)
        for _ in 0..<1200 {
            try? await Task.sleep(for: .milliseconds(250))
            if model.loadedOptionID == id { break }
            if model.swapFailure != nil { log("FAIL load \(model.swapFailure!)"); return }
        }
        let waited = (ContinuousClock.now - started) / .seconds(1)
        log(String(format: "loaded=%@ in %.1fs banner=%@", model.loadedOptionID ?? "nil", waited, String(describing: model.banner)))
        guard model.loadedOptionID == id else { return }
        model.draftText = SelfTestPrompt.text(arguments: arguments)
        model.send()
        for _ in 0..<1800 {
            try? await Task.sleep(for: .milliseconds(250))
            if model.reply == nil, !model.isQueued { break }
        }
        let answer = model.current.items.compactMap { item -> String? in
            if case .assistant(let m) = item { return m.text } else { return nil }
        }.last ?? ""
        log("answer: \(answer)")
    }

    static func attach(_ model: AppModel, arguments: [String]) async {
        await model.start()
        if model.onboarding != nil {
            model.finishWelcome()
            model.leaveOnboarding()
        }
        let count = SelfTestPrompt.attachCount(arguments: arguments)
        let send = !arguments.contains("-attach-draft")
        log("attach count=\(count) send=\(send) installed=\(model.installed.sorted())")

        // Real files exercise the format problem the library has (HEIC); synthesised squares keep
        // the check runnable without any fixture on disk.
        let files = SelfTestPrompt.imagePaths(arguments: arguments)
        if !files.isEmpty {
            for path in files {
                do {
                    let attachment = try Files.store(pickedFile: URL(fileURLWithPath: path))
                    model.addAttachment(attachment)
                    log("added \(path) as \(attachment.name) bytes=\(attachment.byteCount) draft=\(model.draft.attachments.count)")
                } catch {
                    log("FAIL store \(path): \(error)")
                    return
                }
            }
        } else {
            for index in 0..<count {
                let name = "attach-\(index).png"
                guard let data = Self.square(index: index) else {
                    log("FAIL render \(name)")
                    return
                }
                guard let attachment = try? Files.storeImage(data: data, name: name) else {
                    log("FAIL store \(name)")
                    return
                }
                model.addAttachment(attachment)
                log("added \(name) bytes=\(data.count) draft=\(model.draft.attachments.count)")
            }
        }
        log("draft attachments=\(model.draft.attachments.count) processing=\(model.draft.attachments.filter(\.isProcessing).count)")
        guard send else { return }

        model.draftText = SelfTestPrompt.text(arguments: arguments)
        model.send()
        log("sent with attachments=\(model.current.items.last.flatMap { item -> Int? in if case .user(let m) = item { m.attachments.count } else { nil } } ?? -1)")

        for _ in 0..<600 {
            try? await Task.sleep(for: .milliseconds(200))
            if model.reply == nil, !model.isQueued { break }
        }
        let answer = model.current.items.compactMap { item -> String? in
            if case .assistant(let m) = item { return m.text } else { return nil }
        }.last ?? ""
        log("answer: \(answer)")
    }

    /// A numbered square, so a wrong number of pictures is visible in the answer, not just in logs.
    private static func square(index: Int) -> Data? {
        let side: CGFloat = 320
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: side, height: side))
        let image = renderer.image { context in
            let hues: [UIColor] = [.systemGreen, .systemOrange, .systemBlue, .systemPink, .systemPurple]
            hues[index % hues.count].setFill()
            context.fill(CGRect(x: 0, y: 0, width: side, height: side))
            let label = "\(index + 1)"
            let attributes: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 200, weight: .bold),
                .foregroundColor: UIColor.white,
            ]
            let size = label.size(withAttributes: attributes)
            label.draw(at: CGPoint(x: (side - size.width) / 2, y: (side - size.height) / 2), withAttributes: attributes)
        }
        return image.pngData()
    }

    /// Prints the live UIKit tree: the quickest way to tell whether a system bar actually exists.
    @MainActor
    private static func dumpWindows() {
        for scene in UIApplication.shared.connectedScenes {
            guard let windowScene = scene as? UIWindowScene else { continue }
            for window in windowScene.windows {
                walk(window, depth: 0)
            }
        }
    }

    @MainActor
    private static func walk(_ view: UIView, depth: Int) {
        guard depth < 14 else { return }
        let name = String(describing: type(of: view))
        guard depth < 4 || name.contains("TabBar") || name.contains("Toolbar") || name.contains("Button") || name.contains("Label") else {
            for child in view.subviews { walk(child, depth: depth + 1) }
            return
        }
        log("view \(String(repeating: "  ", count: depth))\(name) \(Int(view.frame.origin.x)),\(Int(view.frame.origin.y)) \(Int(view.frame.width))x\(Int(view.frame.height))")
        for child in view.subviews { walk(child, depth: depth + 1) }
    }

    /// `-dump-state`: what the rules layer actually loaded, for checking UI work headlessly.
    @MainActor
    static func dumpState(_ model: AppModel) async {
        await model.start()
        log("state onboarded=\(model.onboarding != nil ? "pending" : "done") device=\(model.device == nil ? "nil" : "ok")")
        log("state catalog=\(model.catalog.count) installed=\(model.installed.sorted()) current=\(model.currentOptionID ?? "-")")
        log("state conversations=\(model.conversations.count) currentID=\(model.currentID) items=\(model.current.items.count)")
        for option in model.catalog {
            log("state option \(option.id) name=\(option.name) kind=\(option.kind.rawValue) size=\(option.sizeGB)")
        }
        dumpWindows()
    }

    /// `-autosend`: drives the real `AppModel` once, so the rules layer → engine → streaming path
    /// is checked without tapping. Prints the reply text and the conversation item count.
    @MainActor
    static func autoSend(_ model: AppModel, arguments: [String]) async {
        await model.start()
        if model.onboarding != nil {
            model.finishWelcome()
            model.leaveOnboarding()
        }
        log("onboarded, model=\(model.currentOptionID ?? "nil") installed=\(model.installed.sorted())")

        model.draftText = SelfTestPrompt.text(arguments: arguments)
        model.send()
        log("sent, waiting")

        // The rules layer loads the model on demand, so a send first waits on `loadModel`. Poll
        // until a reply has actually started and then stopped, not just until `reply` is nil.
        // A reply can start and finish between two polls, so the end condition is "not answering
        // and the text stopped growing", not a transition of `reply`.
        var lastLength = -1
        var stableSteps = 0
        for step in 0..<1200 {
            let length = model.current.items.compactMap { item -> Int? in
                if case .assistant(let message) = item { return message.text.count }
                return nil
            }.last ?? 0
            if length > 0, length == lastLength { stableSteps += 1 } else { stableSteps = 0 }
            lastLength = length
            if model.reply == nil, length > 0, stableSteps >= 8 { break }
            if step % 40 == 0 {
                log("wait \(step): loaded=\(model.loadedOptionID ?? "-") queued=\(model.isQueued) reply=\(model.reply != nil) items=\(model.current.items.count) len=\(length)")
            }
            try? await Task.sleep(for: .milliseconds(250))
        }

        for item in model.current.items {
            switch item {
            case .user(let message):
                log("item user failed=\(message.failed) text=\(message.text.prefix(24))")
            case .assistant(let message):
                log("item assistant len=\(message.text.count) cut=\(String(describing: message.cut)) stopped=\(message.stopped) stats=\(message.stats != nil) model=\(message.modelName ?? "-")")
            default:
                log("item other")
            }
        }
        let answer = model.current.items.compactMap { item -> String? in
            if case .assistant(let message) = item { return message.text }
            return nil
        }.last ?? ""
        log("banner=\(model.backendState) items=\(model.current.items.count)")
        log("reply: \(answer)")
    }

    /// `-download-selftest <option-id>`: real download with a pause and resume in the middle.
    static func download(arguments: [String]) async {
        guard let id = SelfTestPrompt.download(arguments: arguments) else {
            log("FAIL -download-selftest needs an option id")
            return
        }
        // Probe first: separates "the app has no network" from "the downloader is wrong".
        if let probe = URL(string: "https://hf-mirror.com/api/models/Qwen/Qwen3-0.6B-GGUF") {
            do {
                let (data, response) = try await URLSession.shared.data(from: probe)
                log("probe \((response as? HTTPURLResponse)?.statusCode ?? -1) bytes=\(data.count)")
            } catch {
                log("probe FAILED \(error)")
            }
        }

        if let base = SelfTestPrompt.downloadBase(arguments: arguments) {
            // The path shape differs per host, so the kind has to be inferred from the URL rather
            // than assumed: a base pointed at a local `Range` server wants the Hub shape.
            let kind: DownloadHost.Kind = base.contains("modelscope.cn") ? .modelScope : .official
            ModelCatalog.hosts = [DownloadHost(base: base, kind: kind)]
            log("endpoint overridden to \(base) kind=\(kind)")
        }

        var store = LocalModelStore()
        store.bypassProxy = arguments.contains("-direct-network")
        log("downloading \(id) to \(LocalModelStore.defaultRoot.path(percentEncoded: false))")

        let handle = await store.download(optionID: id, allowsCellular: true)
        var lastPercent = -1
        var didPause = false
        for await update in handle.updates {
            let percent = Int(update.fraction * 100)
            if percent != lastPercent {
                log("\(percent)% \(update.status.rawValue)")
                lastPercent = percent
            }
            if update.status == .finished || update.status == .failed || update.status == .badFile { break }
            // One pause and resume proves the partial file is picked up again.
            if !didPause, update.status == .running, update.fraction > 0.15 {
                didPause = true
                log("pausing at \(percent)%")
                await handle.pause()
                try? await Task.sleep(for: .seconds(1))
                log("resuming")
                await handle.resume(allowsCellular: true)
            }
        }
        log("installed: \(await store.installed())")
    }
}
