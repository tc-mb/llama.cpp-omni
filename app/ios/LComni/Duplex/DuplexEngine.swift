import Foundation
import LComniCore
import llama
import os

///
///
///
nonisolated final class DuplexEngine: @unchecked Sendable {
    struct Unit: Sendable {
        let seq: Int64
        let isSpeak: Bool
        let text: String
        let nPast: Int32
        let msPrefill: Double
        let msDecode: Double
        let msTotal: Double
        let ok: Bool
    }

    private let log = Logger(subsystem: "com.tianchi.Comni", category: "duplex")

    ///
    private let stateCond = NSCondition()
    private var session: OpaquePointer?
    private var shutdownStarted = false
    private var opsInFlight = 0
    private var ownsSlot = false
    private let loopGroup = DispatchGroup()
    private var resultThread: Thread?
    private var pcmThread: Thread?
    private let running = ManagedAtomicFlag()

    private static let lifecycleCond = NSCondition()
    nonisolated(unsafe) private static var slotUsed = false

    private static func acquireSlot() {
        lifecycleCond.lock()
        while slotUsed { lifecycleCond.wait() }
        slotUsed = true
        lifecycleCond.unlock()
    }

    private static func releaseSlot() {
        lifecycleCond.lock()
        slotUsed = false
        lifecycleCond.broadcast()
        lifecycleCond.unlock()
    }

    var onUnit: (@Sendable (Unit) -> Void)?

    ///
    var pcmSink: (@Sendable ([Float]) -> Void)? {
        didSet {
            if pcmSink != nil && currentSession() != nil && running.get() {
                startPcmLoop()
            }
        }
    }

    private func currentSession() -> OpaquePointer? {
        stateCond.lock()
        defer { stateCond.unlock() }
        return session
    }

    static let sampleRate = Double(omni_ios_sample_rate())

    static let ttsSampleRate = 24000.0

    deinit {
        running.set(false)
        _ = loopGroup.wait(timeout: .now() + 1.0)
        stateCond.lock()
        while opsInFlight > 0 { stateCond.wait() }
        let s = session
        session = nil
        let held = ownsSlot
        ownsSlot = false
        stateCond.unlock()
        if let s {
            omni_ios_end(s)
            omni_ios_destroy(s)
        }
        if held { Self.releaseSlot() }
    }


    ///
    func load(llm: String,
              mmproj: String?,
              audio: String,
              tts: String? = nil,
              t2wDir: String? = nil,
              outputDir: String,
              coremlDir: String? = nil,
              nCtx: Int32 = 4096,
              nGpuLayers: Int32 = 999,
              moeSlotBank: Int32 = 0,
              decodeWindow: Int32? = nil,
              prefillResident: Int32 = 0,
              moeLayerWindows: String? = nil,
              layerProfile: Bool = false) async throws {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            DispatchQueue.global(qos: .userInitiated).async {
                Self.acquireSlot()
                cont.resume()
            }
        }
        guard enterLoadOp() else {
            Self.releaseSlot()
            throw NSError(domain: "LComni.Duplex", code: 4,
                          userInfo: [NSLocalizedDescriptionKey: "会话已取消"])
        }

        let result: Result<OpaquePointer, Error> = await withCheckedContinuation { cont in
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                guard let self else {
                    cont.resume(returning: .failure(NSError(domain: "LComni.Duplex", code: -1)))
                    return
                }
                cont.resume(returning: self.loadBlocking(llm: llm, mmproj: mmproj, audio: audio,
                                                         tts: tts, t2wDir: t2wDir, outputDir: outputDir,
                                                         coremlDir: coremlDir, nCtx: nCtx,
                                                         nGpuLayers: nGpuLayers, moeSlotBank: moeSlotBank,
                                                         decodeWindow: decodeWindow,
                                                         prefillResident: prefillResident,
                                                         moeLayerWindows: moeLayerWindows,
                                                         layerProfile: layerProfile))
            }
        }

        switch result {
        case .failure(let error):
            completeLoadOp(created: nil)
            throw error
        case .success(let created):
            let outcome = completeLoadOp(created: created)
            if outcome.aborted {
                throw NSError(domain: "LComni.Duplex", code: 4,
                              userInfo: [NSLocalizedDescriptionKey: "会话已取消"])
            }
            if let prev = outcome.previous {
                omni_ios_end(prev)
                omni_ios_destroy(prev)
            }
            if !outcome.installed {
                throw NSError(domain: "LComni.Duplex", code: 4,
                              userInfo: [NSLocalizedDescriptionKey: "会话已取消"])
            }
            log.info("duplex engine created, sampleRate=\(Self.sampleRate, privacy: .public)")
        }
    }

    private func enterLoadOp() -> Bool {
        stateCond.lock()
        defer { stateCond.unlock() }
        guard !shutdownStarted else { return false }
        ownsSlot = true
        opsInFlight += 1
        return true
    }

    private func completeLoadOp(created: OpaquePointer?) -> (installed: Bool, aborted: Bool, previous: OpaquePointer?) {
        stateCond.lock()
        let aborted  = shutdownStarted
        let failed   = (created == nil)
        if let created, !aborted && !failed {
            let prev = session
            session = created
            opsInFlight -= 1
            stateCond.broadcast()
            stateCond.unlock()
            return (true, false, prev)
        }
        stateCond.unlock()
        if let created { omni_ios_destroy(created) }
        stateCond.lock()
        let release = ownsSlot
        ownsSlot = false
        opsInFlight -= 1
        stateCond.broadcast()
        stateCond.unlock()
        if release { Self.releaseSlot() }
        return (false, aborted, nil)
    }

    private nonisolated func loadBlocking(llm: String,
                                          mmproj: String?,
                                          audio: String,
                                          tts: String?,
                                          t2wDir: String?,
                                          outputDir: String,
                                          coremlDir: String?,
                                          nCtx: Int32,
                                          nGpuLayers: Int32,
                                          moeSlotBank: Int32,
                                          decodeWindow: Int32?,
                                          prefillResident: Int32 = 0,
                                          moeLayerWindows: String? = nil,
                                          layerProfile: Bool = false) -> Result<OpaquePointer, Error> {
        var tracePath: String?
        if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
            let trace = docs.appendingPathComponent("vision-trace.log").path(percentEncoded: false)
            setenv("OMNI_TRACE_FILE", trace, 1)
            tracePath = trace
        }

        //
        if moeSlotBank > 0 {
            let window = decodeWindow ?? Int32(LlamaEngine.decodeWindowSlots(
                modelPath: llm, nCtx: nCtx, mapped: true))
            setenv("LLAMA_MOE_DECODE_WINDOW", "\(window)", 1)
            // `-moe-resident <n>`: after each layer's prefill, copy up to n of the experts
            // it just used into that layer's window, so the next frame binds them instead of
            // re-reading the SSD. Adjacent duplex frames share about two thirds of their
            // routed experts, so this is what turns "read 3.8 GiB per frame" into "read
            // under 1 GiB". Must be <= the window, and 0 keeps the old behaviour.
            if prefillResident > 0 {
                setenv("LLAMA_MOE_PREFILL_RESIDENT", "\(prefillResident)", 1)
            }
            setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "1", 1)
            if let geo = LlamaEngine.expertGeometry(llm) {
                setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "\(max(1, geo.n_expert_used))", 1)
            }
            //
            //
            if let layers = moeLayerWindows, !layers.isEmpty {
                setenv("LLAMA_MOE_LAYER_WINDOWS", layers, 1)
            }
            if layerProfile {
                setenv("LLAMA_MOE_LAYER_PROFILE", "1", 1)
            }
        }

        let stop = ManagedAtomicFlag()
        if let tracePath {
            Thread.detachNewThread {
                while !stop.get() {
                    let mb = LlamaEngine.memoryFootprint() / 1024 / 1024
                    Self.appendLine(tracePath, String(format: "[mem] footprint=%.0fMiB\n", mb))
                    Thread.sleep(forTimeInterval: 0.4)
                }
            }
        }
        defer { stop.set(true) }
        var err = [CChar](repeating: 0, count: 512)
        let created = llm.withCString { llmPath in
            audio.withCString { audioPath in
                withOptionalCString(mmproj) { mmprojPath in
                    withOptionalCString(tts) { ttsPath in
                        withOptionalCString(t2wDir) { t2wPath in
                            outputDir.withCString { outPath in
                                withOptionalCString(coremlDir) { coremlPath in
                                    omni_ios_create_ex(llmPath, mmprojPath, audioPath,
                                                       ttsPath, t2wPath, outPath,
                                                       coremlPath,
                                                       nCtx, nGpuLayers, moeSlotBank,
                                                       &err, Int32(err.count))
                                }
                            }
                        }
                    }
                }
            }
        }
        guard let created else {
            return .failure(NSError(domain: "LComni.Duplex", code: 1,
                                    userInfo: [NSLocalizedDescriptionKey:
                                                "omni_ios_create 失败：\(Self.describe(err))"]))
        }
        return .success(created)
    }

    private func beginEnterOp() -> OpaquePointer? {
        stateCond.lock()
        defer { stateCond.unlock() }
        guard let sess = session, !shutdownStarted else { return nil }
        opsInFlight += 1
        return sess
    }

    private func beginFinishOp(_ sess: OpaquePointer, ok: Bool) -> (aborted: Bool, started: Bool) {
        stateCond.lock()
        defer { stateCond.unlock() }
        let aborted = shutdownStarted
        var started = false
        if ok && !aborted {
            running.set(true)
            startResultLoop(sess)
            startPcmLoop(sess)
            started = true
        }
        opsInFlight -= 1
        stateCond.broadcast()
        return (aborted, started)
    }

    func begin(refAudio: String? = nil) async throws {
        guard let sess = beginEnterOp() else {
            throw NSError(domain: "LComni.Duplex", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "尚未加载模型"])
        }
        let rc: Int32 = await withCheckedContinuation { cont in
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                let r = self?.withOptionalCString(refAudio) { ref in
                    omni_ios_begin(sess, ref)
                } ?? -1
                cont.resume(returning: r)
            }
        }
        let outcome = beginFinishOp(sess, ok: rc == 0)
        if outcome.aborted {
            throw NSError(domain: "LComni.Duplex", code: 4,
                          userInfo: [NSLocalizedDescriptionKey: "会话已取消"])
        }
        guard rc == 0 else {
            throw NSError(domain: "LComni.Duplex", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "omni_ios_begin 失败（rc=\(rc)）"])
        }
        log.info("duplex session begun")
    }

    @discardableResult
    func push(_ pcm: [Float], imagePath: String? = nil, seq: Int64) -> Int64 {
        stateCond.lock()
        defer { stateCond.unlock() }
        guard let session, running.get() else { return -1 }
        return pcm.withUnsafeBufferPointer { buf in
            if let imagePath {
                return imagePath.withCString { cpath in
                    omni_ios_push_frame(session, buf.baseAddress, Int32(buf.count), cpath, seq)
                }
            }
            return omni_ios_push_frame(session, buf.baseAddress, Int32(buf.count), nil, seq)
        }
    }

    func end() {
        running.set(false)
        loopGroup.wait()
        stateCond.lock()
        while opsInFlight > 0 { stateCond.wait() }
        let s = session
        stateCond.unlock()
        if let s {
            omni_ios_end(s)
        }
        resultThread = nil
        pcmThread = nil
    }

    func shutdown() {
        stateCond.lock()
        if shutdownStarted {
            stateCond.unlock()
            return
        }
        shutdownStarted = true
        stateCond.unlock()
        running.set(false)
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            self.loopGroup.wait()
            self.stateCond.lock()
            while self.opsInFlight > 0 { self.stateCond.wait() }
            let s = self.session
            self.session = nil
            let held = self.ownsSlot
            self.ownsSlot = false
            self.stateCond.unlock()
            if let s {
                omni_ios_end(s)
                omni_ios_destroy(s)
            }
            if held { Self.releaseSlot() }
            self.resultThread = nil
            self.pcmThread = nil
        }
    }


    ///
    private func startPcmLoop(_ resolved: OpaquePointer? = nil) {
        guard pcmThread == nil, pcmSink != nil else { return }
        guard let sess = resolved ?? currentSession() else { return }
        loopGroup.enter()
        let thread = Thread { [weak self] in
            defer { self?.loopGroup.leave() }
            var buf = [Float](repeating: 0, count: 4096)
            while let self, self.running.get() {
                let n = buf.withUnsafeMutableBufferPointer { p -> Int32 in
                    omni_ios_take_pcm(sess, p.baseAddress, Int32(p.count), nil)
                }
                if n > 0 {
                    self.pcmSink?(Array(buf[0..<Int(n)]))
                } else {
                    Thread.sleep(forTimeInterval: 0.02)
                }
            }
        }
        thread.qualityOfService = QualityOfService.userInteractive
        thread.start()
        pcmThread = thread
    }


    private func startResultLoop(_ resolved: OpaquePointer? = nil) {
        guard resultThread == nil else { return }
        guard let sess = resolved ?? currentSession() else { return }
        loopGroup.enter()
        let thread = Thread { [weak self] in
            defer { self?.loopGroup.leave() }
            self?.resultLoop(sess)
        }
        thread.name = "duplex.results"
        thread.qualityOfService = .userInitiated
        thread.start()
        resultThread = thread
    }

    private func resultLoop(_ session: OpaquePointer) {
        while running.get() {
            var out = omni_ios_result()
            let rc = omni_ios_wait(session, &out, 500)
            if rc < 0 { break }
            if rc == 0 { continue }

            let text = withUnsafePointer(to: out.text) { ptr in
                ptr.withMemoryRebound(to: CChar.self, capacity: 1024) { cptr in
                    String(cString: cptr)
                }
            }
            let unit = Unit(seq: out.user_seq,
                            isSpeak: out.is_speak != 0,
                            text: text,
                            nPast: out.n_past,
                            msPrefill: out.ms_prefill,
                            msDecode: out.ms_decode,
                            msTotal: out.ms_total,
                            ok: out.ok != 0)
            onUnit?(unit)
        }
        log.info("duplex result loop exited")
    }


    private func withOptionalCString<T>(_ value: String?, _ body: (UnsafePointer<CChar>?) -> T) -> T {
        guard let value else { return body(nil) }
        return value.withCString { body($0) }
    }

    private static func appendLine(_ path: String, _ line: String) {
        guard let data = line.data(using: .utf8) else { return }
        if let handle = FileHandle(forWritingAtPath: path) {
            handle.seekToEndOfFile()
            handle.write(data)
            try? handle.close()
        } else {
            try? data.write(to: URL(fileURLWithPath: path))
        }
    }

    private static func describe(_ buffer: [CChar]) -> String {
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
    }
}

nonisolated final class ManagedAtomicFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false

    func set(_ new: Bool) {
        lock.lock()
        value = new
        lock.unlock()
    }

    func get() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}
