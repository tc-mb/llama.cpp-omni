import AVFoundation
import Foundation
import LComniCore
import Observation
import os

///
///
@MainActor
@Observable
final class DuplexController: Identifiable {
    nonisolated let id = UUID()

    enum Phase: Equatable {
        case idle
        case loading
        case ready
        case listening
        case thinking
        case speaking
        case failed(String)
    }

    private let log = Logger(subsystem: "com.tianchi.Comni", category: "duplex")


    private(set) var phase: Phase = .idle
    private(set) var captions: [String] = []
    private(set) var level: Double = 0
    private(set) var lastUnitMs: Double = 0
    private(set) var unitsHandled: Int = 0
    private(set) var overBudget: Int = 0
    private(set) var isRunning = false


    private let engine = DuplexEngine()
    private let audioEngine = AVAudioEngine()
    private let mic: MicCapture
    private let playback: AudioPlayback

    init() {
        mic = MicCapture(sampleRate: DuplexEngine.sampleRate, engine: audioEngine)
        playback = AudioPlayback(sampleRate: DuplexEngine.ttsSampleRate, engine: audioEngine)
    }
    private let unitCounter = AtomicCounter()
    private var pendingUnits = 0
    private var didStop = false
    nonisolated private let micRecorder = MicRecorder()
    nonisolated private let capture = ProcessInfo.processInfo.arguments.contains("-duplex-capture-input")
        ? DuplexCaptureRecorder() : nil
    private var timingLog: DuplexTimingLog?
    private var lastWasSpeaking = false

    ///
    var visionEnabled = false {
        didSet {
            guard visionEnabled != oldValue else { return }
            if visionEnabled {
                startCamera()
            } else {
                stopCamera()
            }
        }
    }
    private(set) var cameraRunning = false
    var cameraError: String?
    let camera = DuplexCamera()
    private(set) var supportsVision = false


    ///
    func start(llmPath: String,
               mmprojPath: String?,
               audioPath: String,
               coremlDir: String?,
               slotBank: Int32,
               decodeWindow: Int32? = nil,
               prefillResident: Int32 = 0,
               moeLayerWindows: String? = nil,
               layerProfile: Bool = false) async {
        guard !isRunning else { return }
        phase = .loading
        let args = ProcessInfo.processInfo.arguments
        let fixture = args.contains("-duplex-live") ? SelfTestPrompt.duplexFixture(arguments: args) : nil
        let trace = ProcessInfo.processInfo.environment["OMNI_PHASE_TRACE"]
        let measure = trace == "1" || (trace == nil && mmprojPath != nil)
        let timing = measure ? DuplexTimingLog() : nil
        timingLog = timing
        if let timing {
            setenv("OMNI_PHASE_FILE", timing.dir.appendingPathComponent("phase.log").path, 1)
            setenv("OMNI_PF_METRICS", "1", 1)
            fputs("duplex-ui: timings=\(timing.dir.path)\n", stderr)
        } else {
            unsetenv("OMNI_PHASE_FILE")
        }
        supportsVision = mmprojPath != nil
        let micAllowed = await MicCapture.requestPermission()
        guard micAllowed else {
            phase = .failed("麦克风权限未开启：请在系统设置 → LComni 里允许访问麦克风")
            return
        }
        let modelDir = URL(fileURLWithPath: llmPath).deletingLastPathComponent()
        let ttsPath = DuplexAssets.resolveTTS(modelDir: modelDir)
        let refAudio = DuplexAssets.resolveRefAudio(modelDir: modelDir)
        //
        do {
            try DuplexAudioSession.configure()
            try mic.start()
        } catch {
            phase = .failed("音频设备不可用：\(error.localizedDescription)")
            engine.shutdown()
            return
        }
        do {
            try await engine.load(llm: llmPath,
                                  mmproj: mmprojPath,
                                  audio: audioPath,
                                  tts: ttsPath,
                                  outputDir: NSTemporaryDirectory() + "duplex",
                                  coremlDir: coremlDir,
                                  nCtx: DuplexAssets.duplexContextLength(),
                                  nGpuLayers: 999,
                                  moeSlotBank: slotBank,
                                  decodeWindow: decodeWindow,
                                  prefillResident: prefillResident,
                                  moeLayerWindows: moeLayerWindows,
                                  layerProfile: layerProfile)
        } catch {
            mic.stop()
            phase = .failed(error.localizedDescription)
            log.error("duplex start failed: \(error.localizedDescription, privacy: .public)")
            return
        }

        engine.onUnit = { [weak self] unit in
            Task { @MainActor [weak self] in
                self?.handle(unit)
            }
        }

        mic.onLevel = { [weak self] peak in
            let level = Self.perceptual(peak)
            Task { @MainActor in self?.level = level }
        }
        let recorder = micRecorder
        let recording = ProcessInfo.processInfo.arguments.contains("-duplex-record")
        if recording { recorder.start() }
        mic.onUnit = { [weak self] samples in
            guard let self else { return }
            guard fixture == nil else { return }
            if recording { recorder.write(samples) }
            _ = self.push(samples)
        }

        engine.pcmSink = { [weak self] samples in
            guard let self else { return }
            if let timing {
                let ns = DispatchTime.now().uptimeNanoseconds
                self.playback.enqueue(samples) {
                    let row = "UI played id=\(ns) ns=\(DispatchTime.now().uptimeNanoseconds)"
                    fputs(row + "\n", stderr)
                    timing.appendTiming(row)
                }
                let row = "UI pcm id=\(ns) samples=\(samples.count)"
                fputs(row + "\n", stderr)
                timing.appendTiming(row)
            } else {
                self.playback.enqueue(samples)
            }
        }

        do {
            try await engine.begin(refAudio: refAudio)
        } catch {
            mic.stop()
            phase = .failed(error.localizedDescription)
            log.error("duplex begin failed: \(error.localizedDescription, privacy: .public)")
            return
        }

        do {
            try playback.start()
        } catch {
            mic.stop()
            phase = .failed("音频设备不可用：\(error.localizedDescription)")
            engine.shutdown()
            return
        }

        isRunning = true
        phase = .listening
        let active = audioEngine.inputNode.isVoiceProcessingEnabled
        fputs("UI voice_processing=\(active ? 1 : 0)\n", stderr)
        if let capture {
            FileHandle.standardError.write(Data("duplex-ui: capture=\(capture.dir.path)\n".utf8))
            capture.writeSessionStart(vision: visionEnabled && supportsVision,
                                      cameraFront: camera.isFrontCamera)
        }
        FileHandle.standardError.write(Data("duplex-ui: running (phase=listening)\n".utf8))
        log.info("duplex running")
        if let fixture {
            // Drive the actual UI/audio stack with deterministic model input.
            // Mic/AEC and camera preview stay live. Only fixture data can reach the optional recorder.
            visionEnabled = true
            for _ in 0..<100 {
                if cameraRunning || didStop { break }
                try? await Task.sleep(for: .milliseconds(50))
            }
            if didStop { return }
            guard cameraRunning, fixture.count > 0 else { fputs("UI camera failed\n", stderr); exit(2) }
            let start = ContinuousClock.now
            for i in 0..<fixture.count {
                try? await Task.sleep(until: start.advanced(by: .seconds(i)), clock: .continuous)
                guard isRunning && !Task.isCancelled else { return }
                let stem = String(format: "%@%04d", fixture.prefix, i)
                guard let samples = EngineSelfTest.decodeWav(stem + ".wav") else { exit(3) }
                let image = FileManager.default.fileExists(atPath: stem + ".jpg") ? stem + ".jpg" : nil
                let elapsed = start.duration(to: .now).components
                let lag = 1000 * Double(elapsed.seconds - Int64(i)) + Double(elapsed.attoseconds)/1e15
                let seq = unitCounter.next()
                capture?.writeAudio(seq: seq, samples: samples)
                capture?.saveImage(seq: seq, from: image)
                fputs("UI push seq=\(seq) ns=\(DispatchTime.now().uptimeNanoseconds) late=\(lag) camera=\(cameraRunning ? 1 : 0) jpeg=\(camera.latestJPEGPath() == nil ? 0 : 1)\n", stderr)
                guard engine.push(samples, imagePath: image, seq: seq) >= 0 else { exit(4) }
            }
            try? await Task.sleep(for: .seconds(9))
            fputs("UI done results=\(unitsHandled)\n", stderr)
            // Like the engine selftest, end the session synchronously. The UI's
            // asynchronous shutdown would race exit() and static destructors.
            mic.stop()
            playback.stop()
            camera.stop()
            engine.end()
            exit(unitsHandled == fixture.count ? 0 : 5)
        }
    }

    func fail(_ reason: String) {
        phase = .failed(reason)
    }

    func stop() {
        guard !didStop else { return }
        didStop = true
        if visionEnabled { visionEnabled = false }
        camera.stop()
        cameraRunning = false
        isRunning = false
        mic.stop()
        playback.stop()
        micRecorder.stop()
        engine.shutdown()
        phase = .idle
        pendingUnits = 0
        level = 0
        cameraError = nil
    }


    private func startCamera() {
        cameraError = nil
        Task { @MainActor [weak self] in
            guard let self else { return }
            let ok = await self.camera.start()
            self.cameraRunning = ok
            if !ok {
                self.cameraError = "无法打开摄像头：请在系统设置里允许访问相机"
                self.visionEnabled = false
            }
        }
    }

    private func stopCamera() {
        camera.stop()
        cameraRunning = false
    }

    func flipCamera(completion: @escaping @MainActor () -> Void = {}) {
        camera.flip { [weak self] in
            if let self { self.capture?.writeCameraFlip(front: self.camera.isFrontCamera) }
            completion()
        }
    }

    func interrupt() {
        playback.flush()
        captions.removeAll()
        lastWasSpeaking = false
        phase = .listening
    }


    private nonisolated func push(_ samples: [Float]) -> Int64 {
        let imagePath = camera.latestJPEGPath()
        let seq = unitCounter.next()
        capture?.writeAudio(seq: seq, samples: samples)
        capture?.saveImage(seq: seq, from: imagePath)
        return engine.push(samples, imagePath: imagePath, seq: seq)
    }

    private func handle(_ unit: DuplexEngine.Unit) {
        capture?.writeResult(seq: unit.seq, isSpeak: unit.isSpeak, text: unit.text,
                             nPast: unit.nPast, msPrefill: unit.msPrefill,
                             msDecode: unit.msDecode, msTotal: unit.msTotal, ok: unit.ok)
        if let timingLog {
            let state = ProcessInfo.processInfo.thermalState.rawValue
            let row = "UI unit seq=\(unit.seq) ns=\(DispatchTime.now().uptimeNanoseconds) speak=\(unit.isSpeak ? 1 : 0) past=\(unit.nPast) total=\(unit.msTotal) thermal=\(state) ok=\(unit.ok ? 1 : 0)"
            if ProcessInfo.processInfo.arguments.contains("-duplex-fixture") {
                fputs(row + " text=" + unit.text + "\n", stderr)
            }
            timingLog.appendTiming(row)
        }
        pendingUnits = max(0, pendingUnits - 1)
        unitsHandled += 1
        lastUnitMs = unit.msTotal
        if unit.msTotal > 1000 { overBudget += 1 }

        if unit.isSpeak {
            if !unit.text.isEmpty {
                if lastWasSpeaking, !captions.isEmpty {
                    captions[captions.count - 1] += unit.text
                } else {
                    captions.append(unit.text)
                    if captions.count > 60 { captions.removeFirst(captions.count - 60) }
                }
            }
            lastWasSpeaking = true
            phase = .speaking
        } else {
            lastWasSpeaking = false
            phase = .listening
        }
    }

    func applyPreview(phase: Phase, captions: [String], level: Double, unitMs: Double) {
        self.phase = phase
        self.captions = captions
        self.level = level
        self.lastUnitMs = unitMs
    }

    private static func perceptual(_ peak: Float) -> Double {
        min(1.0, Double(pow(peak, 0.6)) * 1.6)
    }
}

@MainActor
enum DuplexLauncher {
    static func start(_ controller: DuplexController, model: AppModel, preferredID: String?) async {
        let preferred = preferredID ?? model.loadedOptionID ?? model.currentOptionID
        do {
            FileHandle.standardError.write(Data("duplex-ui: release chat model\n".utf8))
            await model.releaseLoadedModelForDuplex()
            let assets = try await DuplexAssets.resolveForDuplex(preferredID: preferred)
            let modelDir = URL(fileURLWithPath: assets.llm).deletingLastPathComponent()
            DuplexAssets.configureEnvironment(modelDir: modelDir)
            let defaults = DuplexAssets.duplexDefaults(llmPath: assets.llm)
            let useVision = ProcessInfo.processInfo.physicalMemory >= 15 * 1024 * 1024 * 1024
            let mmproj = useVision ? assets.mmproj : nil
            FileHandle.standardError.write(Data("duplex-ui: launch llm=\(assets.llm) vision=\(mmproj != nil) window=\(defaults.decodeWindow) bank=\(defaults.slotBank)\n".utf8))
            await controller.start(llmPath: assets.llm,
                                   mmprojPath: mmproj,
                                   audioPath: assets.audio,
                                   coremlDir: assets.coremlDir,
                                   slotBank: defaults.slotBank,
                                   decodeWindow: defaults.decodeWindow,
                                   prefillResident: defaults.prefillResident,
                                   moeLayerWindows: defaults.moeLayerWindows)
        } catch {
            FileHandle.standardError.write(Data("duplex-ui: launch failed: \(error.localizedDescription)\n".utf8))
            controller.fail(error.localizedDescription)
        }
    }
}

nonisolated final class AtomicCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Int64 = 0

    func next() -> Int64 {
        lock.lock()
        defer { lock.unlock() }
        value += 1
        return value
    }
}
