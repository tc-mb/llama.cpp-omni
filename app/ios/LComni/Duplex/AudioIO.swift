@preconcurrency import AVFoundation
import os

enum DuplexAudioSession {
    nonisolated static func configure() throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord,
                                mode: .voiceChat,
                                options: [.allowBluetooth, .defaultToSpeaker])
        try session.setActive(true, options: [])
    }
}

///
///
nonisolated final class MicCapture: @unchecked Sendable {
    private let log = Logger(subsystem: "com.tianchi.Comni", category: "audio")

    private let engine: AVAudioEngine
    private let targetRate: Double
    private let samplesPerUnit: Int

    private var converter: AVAudioConverter?
    private var pending: [Float] = []

    var onUnit: (([Float]) -> Void)?

    var onLevel: ((Float) -> Void)?

    private(set) var isRunning = false
    private(set) var hwDescription = ""
    private(set) var convertErrors = 0
    private var voiceProcessingActive = false

    static func requestPermission() async -> Bool {
        switch AVAudioApplication.shared.recordPermission {
        case .granted: return true
        case .denied: return false
        case .undetermined:
            return await withCheckedContinuation { cont in
                AVAudioApplication.requestRecordPermission { granted in
                    cont.resume(returning: granted)
                }
            }
        @unknown default:
            return false
        }
    }

    /// - Parameters:
    init(sampleRate: Double, unitSeconds: Double = 1.0, engine: AVAudioEngine = AVAudioEngine()) {
        self.engine = engine
        targetRate = sampleRate
        samplesPerUnit = Int(sampleRate * unitSeconds)
        pending.reserveCapacity(samplesPerUnit * 2)
    }

    func start() throws {
        guard !isRunning else { return }
        if AVAudioSession.sharedInstance().category != .playAndRecord {
            try DuplexAudioSession.configure()
        }

        let input = engine.inputNode
        if !input.isVoiceProcessingEnabled {
            do {
                try input.setVoiceProcessingEnabled(true)
                log.info("voice processing enabled: \(input.isVoiceProcessingEnabled, privacy: .public)")
            } catch {
                log.error("setVoiceProcessingEnabled failed: \(error.localizedDescription, privacy: .public)")
            }
        }
        voiceProcessingActive = input.isVoiceProcessingEnabled
        let hwFormat = input.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else {
            throw NSError(domain: "LComni.Audio", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "麦克风不可用（无输入格式）"])
        }

        guard let target = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                        sampleRate: targetRate,
                                        channels: 1,
                                        interleaved: false) else {
            throw NSError(domain: "LComni.Audio", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "无法创建 16 kHz 单声道格式"])
        }
        converter = AVAudioConverter(from: hwFormat, to: target)
        hwDescription = "\(hwFormat.sampleRate)Hz x\(hwFormat.channelCount) \(hwFormat.commonFormat == .pcmFormatFloat32 ? "float32" : "fmt\(hwFormat.commonFormat.rawValue)")"

        input.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { [weak self] buffer, _ in
            self?.consume(buffer, target: target)
        }

        engine.prepare()
        try engine.start()
        isRunning = true
        log.info("mic started: hw=\(hwFormat.sampleRate, privacy: .public)Hzx\(hwFormat.channelCount, privacy: .public) -> \(self.targetRate, privacy: .public)Hz")
    }

    func stop() {
        guard isRunning else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        isRunning = false
        pending.removeAll(keepingCapacity: true)
        try? AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
    }

    private func consume(_ buffer: AVAudioPCMBuffer, target: AVAudioFormat) {
        guard let converter else { return }

        let ratio = target.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else { return }

        var supplied = false
        var error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if supplied {
                status.pointee = .noDataNow
                return nil
            }
            supplied = true
            status.pointee = .haveData
            return buffer
        }
        if let error {
            convertErrors += 1
            log.error("resample failed: \(error.localizedDescription, privacy: .public)")
            return
        }
        guard out.frameLength > 0, let channel = out.floatChannelData?[0] else { return }

        let count = Int(out.frameLength)
        var gain: Float = voiceProcessingActive ? 1.0 : 4.0
        if let g = ProcessInfo.processInfo.environment["OMNI_MIC_GAIN"], let v = Float(g), v > 0 {
            gain = v
        }
        var peak: Float = 0
        for i in 0..<count {
            let v = tanhf(channel[i] * gain)
            channel[i] = v
            let a = abs(v)
            if a > peak { peak = a }
        }
        onLevel?(peak)

        pending.append(contentsOf: UnsafeBufferPointer(start: channel, count: count))

        while pending.count >= samplesPerUnit {
            let unit = Array(pending.prefix(samplesPerUnit))
            pending.removeFirst(samplesPerUnit)
            onUnit?(unit)
        }
    }
}

nonisolated final class MicRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: FileHandle?
    private var units = 0

    func start() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let url = docs.appendingPathComponent("live_input.pcm")
        try? FileManager.default.removeItem(at: url)
        FileManager.default.createFile(atPath: url.path(percentEncoded: false), contents: nil)
        lock.lock()
        handle = try? FileHandle(forWritingTo: url)
        units = 0
        lock.unlock()
    }

    func write(_ samples: [Float]) {
        lock.lock()
        guard let handle else { lock.unlock(); return }
        units += 1
        let n = units
        lock.unlock()
        var peak: Float = 0
        var sumSq: Double = 0
        var pcm = [Int16]()
        pcm.reserveCapacity(samples.count)
        for v in samples {
            let a = abs(v)
            if a > peak { peak = a }
            sumSq += Double(v) * Double(v)
            let c = max(-32767.0, min(32767.0, v * 32767.0))
            pcm.append(Int16(c))
        }
        let rms = sqrt(sumSq / Double(max(1, samples.count)))
        pcm.withUnsafeBytes { buf in
            try? handle.write(contentsOf: Data(buf))
        }
        FileHandle.standardError.write(Data(String(format: "duplex-in: unit=%d n=%d rms=%.5f peak=%.4f\n",
                                                   n, samples.count, rms, peak).utf8))
    }

    func stop() {
        lock.lock()
        try? handle?.close()
        handle = nil
        lock.unlock()
    }
}

nonisolated struct DuplexTimingLog: Sendable {
    let dir: URL

    init?() {
        let fm = FileManager.default
        guard let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        dir = docs.appendingPathComponent("duplex-perf", isDirectory: true)
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        do {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        } catch {
            return nil
        }
    }

    func appendTiming(_ row: String) {
        let path = dir.appendingPathComponent("playback.log").path
        if let file = fopen(path, "a") {
            fputs(row + "\n", file)
            fclose(file)
        }
    }
}

nonisolated final class DuplexCaptureRecorder: @unchecked Sendable {
    let dir: URL
    private let lock = NSLock()
    private var manifest: FileHandle?

    init?() {
        let fm = FileManager.default
        guard let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.dateFormat = "yyyyMMdd-HHmmss"
        let root = docs.appendingPathComponent("duplex-rec", isDirectory: true)
        let dir = root.appendingPathComponent("duplex-rec-" + fmt.string(from: Date()), isDirectory: true)
        do {
            try fm.createDirectory(at: dir.appendingPathComponent("audio", isDirectory: true),
                                   withIntermediateDirectories: true)
            try fm.createDirectory(at: dir.appendingPathComponent("images", isDirectory: true),
                                   withIntermediateDirectories: true)
        } catch {
            return nil
        }
        self.dir = dir
        let manifestURL = dir.appendingPathComponent("units.jsonl")
        fm.createFile(atPath: manifestURL.path(percentEncoded: false), contents: nil)
        self.manifest = try? FileHandle(forWritingTo: manifestURL)
    }

    deinit {
        try? manifest?.close()
    }

    private func appendJSON(_ line: String) {
        guard let data = (line + "\n").data(using: .utf8) else { return }
        lock.lock()
        defer { lock.unlock() }
        guard let manifest else { return }
        try? manifest.seekToEnd()
        try? manifest.write(contentsOf: data)
    }

    func writeAudio(seq: Int64, samples: [Float]) {
        var pcm = [Int16](repeating: 0, count: samples.count)
        for i in 0..<samples.count {
            let c = max(-32767.0, min(32767.0, samples[i] * 32767.0))
            pcm[i] = Int16(c)
        }
        let name = String(format: "audio/unit_%04lld.pcm", seq)
        let url = dir.appendingPathComponent(name)
        pcm.withUnsafeBufferPointer { buf in
            let data = Data(buffer: buf)
            try? data.write(to: url, options: .atomic)
        }
    }

    func saveImage(seq: Int64, from path: String?) {
        guard let path, let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else { return }
        let name = String(format: "images/unit_%04lld.jpg", seq)
        try? data.write(to: dir.appendingPathComponent(name), options: .atomic)
    }

    func writeResult(seq: Int64, isSpeak: Bool, text: String, nPast: Int32,
                     msPrefill: Double, msDecode: Double, msTotal: Double, ok: Bool) {
        let escaped = text
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
            .replacingOccurrences(of: "\n", with: "\\n")
        let line = String(format:
            "{\"seq\":%lld,\"isSpeak\":%d,\"ok\":%d,\"nPast\":%d,\"msPrefill\":%.1f,\"msDecode\":%.1f,\"msTotal\":%.1f,\"text\":\"%@\"}",
            seq, isSpeak ? 1 : 0, ok ? 1 : 0, nPast, msPrefill, msDecode, msTotal, escaped)
        appendJSON(line)
    }

    func writeSessionStart(vision: Bool, cameraFront: Bool) {
        appendJSON(String(format: "{\"event\":\"session_start\",\"vision\":%d,\"cameraFront\":%d}",
                          vision ? 1 : 0, cameraFront ? 1 : 0))
    }

    func writeCameraFlip(front: Bool) {
        appendJSON(String(format: "{\"event\":\"camera_flip\",\"cameraFront\":%d}", front ? 1 : 0))
    }
}

nonisolated final class AudioPlayback: @unchecked Sendable {
    private let log = Logger(subsystem: "com.tianchi.Comni", category: "audio")
    private let engine: AVAudioEngine
    private let player = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private var started = false
    private let lock = NSLock()

    init(sampleRate: Double, engine: AVAudioEngine = AVAudioEngine()) {
        self.engine = engine
        format = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                               sampleRate: sampleRate,
                               channels: 1,
                               interleaved: false)!
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
    }

    private static func log(_ msg: String) {
        FileHandle.standardError.write(Data("audio-out: \(msg)\n".utf8))
    }

    func start() throws {
        lock.lock()
        defer { lock.unlock() }
        guard !started else { return }
        let session = AVAudioSession.sharedInstance()
        if session.category != .playAndRecord {
            try DuplexAudioSession.configure()
        }
        if !engine.isRunning {
            engine.prepare()
            try engine.start()
        }
        player.volume = 1.0
        engine.mainMixerNode.outputVolume = 1.0
        player.play()
        started = true
        _ = session
    }

    func flush() {
        lock.lock()
        defer { lock.unlock() }
        guard started else { return }
        player.stop()
        player.play()
    }

    private func ensureRunningLocked() {
        guard started, !engine.isRunning else { return }
        do {
            engine.prepare()
            try engine.start()
            player.play()
        } catch {
            // best effort: next enqueue retries
        }
    }

    func enqueue(_ samples: [Float], played: (@Sendable () -> Void)? = nil) {
        lock.lock()
        defer { lock.unlock() }
        guard started, !samples.isEmpty else { return }
        ensureRunningLocked()
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format,
                                            frameCapacity: AVAudioFrameCount(samples.count)) else { return }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        if let channel = buffer.floatChannelData?[0] {
            samples.withUnsafeBufferPointer { src in
                channel.update(from: src.baseAddress!, count: samples.count)
            }
        }
        if let played {
            player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { _ in played() }
        } else {
            player.scheduleBuffer(buffer, completionHandler: nil)
        }
    }

    func stop() {
        lock.lock()
        defer { lock.unlock() }
        guard started else { return }
        player.stop()
        engine.stop()
        started = false
        try? AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
    }
}
