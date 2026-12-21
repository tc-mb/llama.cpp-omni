import AVFoundation
import Foundation
import OSLog
import SidelampDuplexCore

@MainActor
protocol AudioCaptureGraphHandle: AnyObject {
    var isRunning: Bool { get }
    var voiceProcessingEnabled: Bool { get }
    var captureContinuityGeneration: UInt64 { get }
    var hasPendingPlayback: Bool { get }
    var onConfigurationChange: (@MainActor () -> Void)? { get set }
    func setMuted(_ muted: Bool)
    func finishMicrophoneTurn() -> [Data]
    func finishMicrophoneTurnObserved() -> [(data: Data, sampleRange: AudioSampleRange?, audioTimeHostTime: UInt64?)]
    func stop()
    func enqueuePlayback(_ pcm24k: Data, unitSeq: UInt64, epoch: UInt64, isFinal: Bool)
    func flushPlayback() -> PlaybackRingBuffer.Advance?
    func drainPlayback() -> (rms: Double, advances: [PlaybackRingBuffer.Advance], recording: Data?)
    func drainPlaybackObserved() -> (rms: Double, advances: [PlaybackRingBuffer.Advance], recording: Data?, stats: PlaybackRingBuffer.RenderStats?)
    func drainMicrophone(includeRecordingTail: Bool) -> (rms: Double, live: [Data], recording: [Data])
    func drainMicrophoneObserved(includeRecordingTail: Bool) -> (rms: Double, live: [(data: Data, sampleRange: AudioSampleRange?, audioTimeHostTime: UInt64?)], recording: [Data], blockSeq: UInt64, lastBlockSampleRange: AudioSampleRange?, blocksSinceLastDrain: UInt64, totalCapturedSamples16k: UInt64, audioTimeHostTime: UInt64?)
}

extension AudioCaptureGraphHandle {
    var voiceProcessingEnabled: Bool { false }
    var captureContinuityGeneration: UInt64 { 0 }
    var hasPendingPlayback: Bool { false }
    var onConfigurationChange: (@MainActor () -> Void)? {
        get { nil }
        set {}
    }
    func finishMicrophoneTurnObserved() -> [(data: Data, sampleRange: AudioSampleRange?, audioTimeHostTime: UInt64?)] {
        finishMicrophoneTurn().map { ($0, nil, nil) }
    }
    func drainPlaybackObserved() -> (rms: Double, advances: [PlaybackRingBuffer.Advance], recording: Data?, stats: PlaybackRingBuffer.RenderStats?) {
        let out = drainPlayback()
        return (out.rms, out.advances, out.recording, nil)
    }
    func drainMicrophoneObserved(includeRecordingTail: Bool) -> (rms: Double, live: [(data: Data, sampleRange: AudioSampleRange?, audioTimeHostTime: UInt64?)], recording: [Data], blockSeq: UInt64, lastBlockSampleRange: AudioSampleRange?, blocksSinceLastDrain: UInt64, totalCapturedSamples16k: UInt64, audioTimeHostTime: UInt64?) {
        let out = drainMicrophone(includeRecordingTail: includeRecordingTail)
        return (out.rms, out.live.map { ($0, nil, nil) }, out.recording, 0, nil, 0, 0, nil)
    }
}

@MainActor
package final class AudioEngineGraph: AudioCaptureGraphHandle {
    private static let logger = Logger(subsystem: "dev.icebluesakura.sidelamp.macos", category: "AudioEngineGraph")
    let engine = AVAudioEngine()
    let microphone: MicrophoneTap
    let playback: PlaybackRingBuffer
    var onConfigurationChange: (@MainActor () -> Void)?
    private var configChangeObserver: (any NSObjectProtocol)?
    var isRunning: Bool { engine.isRunning }
    var voiceProcessingEnabled: Bool { engine.inputNode.isVoiceProcessingEnabled }
    var captureContinuityGeneration: UInt64 { microphone.continuityGeneration }
    var hasPendingPlayback: Bool { playback.hasPendingAudio }

    package static func probeAEC() throws -> Bool {
        let graph = try AudioEngineGraph(muted: true, recordsMicrophone: false, recordsPlayback: false, tryAEC: true)
        defer { graph.stop() }
        return graph.engine.inputNode.isVoiceProcessingEnabled
    }

    static func start(muted: Bool, records: Bool) throws -> AudioEngineGraph {
        try start(muted: muted, recordsMicrophone: records, recordsPlayback: records)
    }

    static func start(muted: Bool, recordsMicrophone: Bool, recordsPlayback: Bool) throws -> AudioEngineGraph {
        do {
            return try AudioEngineGraph(
                muted: muted,
                recordsMicrophone: recordsMicrophone,
                recordsPlayback: recordsPlayback,
                tryAEC: true
            )
        } catch StartFailure.voiceProcessing {
            // Some devices allow enabling VPIO but cannot start that I/O graph.
            return try AudioEngineGraph(
                muted: muted,
                recordsMicrophone: recordsMicrophone,
                recordsPlayback: recordsPlayback,
                tryAEC: false
            )
        }
    }

    private enum StartFailure: LocalizedError {
        case noInputFormat, voiceProcessing

        var errorDescription: String? { MediaL10n.string("无法启动麦克风，请检查输入设备与访问权限。") }
    }

    private init(muted: Bool, recordsMicrophone: Bool, recordsPlayback: Bool, tryAEC: Bool) throws {
        let input = engine.inputNode
        if tryAEC { try? input.setVoiceProcessingEnabled(true) }
        let aecEnabled = input.isVoiceProcessingEnabled
        let native = input.outputFormat(forBus: 0)
        guard native.sampleRate > 0, native.channelCount > 0,
              let mic = MicrophoneTap(format: native, muted: muted, recordsMicrophone: recordsMicrophone,
                                      isVoiceProcessing: aecEnabled),
              let output = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 24_000, channels: 1, interleaved: false)
        else { throw aecEnabled ? StartFailure.voiceProcessing : StartFailure.noInputFormat }

        microphone = mic
        playback = PlaybackRingBuffer(recordsPlayback: recordsPlayback)
        let source = Self.makeSource(format: output, playback: playback)
        engine.attach(source)
        engine.connect(source, to: engine.mainMixerNode, format: output)
        if aecEnabled { input.isVoiceProcessingInputMuted = muted }
        microphone.install(on: input, format: native)
        engine.prepare()
        do {
            try engine.start()
        } catch {
            stop()
            if aecEnabled { throw StartFailure.voiceProcessing }
            throw error
        }
        configChangeObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: engine,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.onConfigurationChange?()
            }
        }
        let layoutTag = native.channelLayout?.layoutTag ?? 0
        Self.logger.info("Audio graph started: aec=\(aecEnabled, privacy: .public) rate=\(native.sampleRate, privacy: .public) ch=\(native.channelCount, privacy: .public) layoutTag=\(layoutTag, privacy: .public)")
    }

    func setMuted(_ muted: Bool) {
        let input = engine.inputNode
        if muted { microphone.setMuted(true) }
        if input.isVoiceProcessingEnabled { input.isVoiceProcessingInputMuted = muted }
        if !muted { microphone.setMuted(false) }
    }

    func finishMicrophoneTurn() -> [Data] {
        finishMicrophoneTurnObserved().map(\.data)
    }

    func finishMicrophoneTurnObserved() -> [(data: Data, sampleRange: AudioSampleRange?, audioTimeHostTime: UInt64?)] {
        let blocks = microphone.setMutedWithRanges(true, returningLiveAudio: true)
        let input = engine.inputNode
        if input.isVoiceProcessingEnabled { input.isVoiceProcessingInputMuted = true }
        return blocks.map { ($0.data, $0.sampleRange, $0.closingBlockHostTime) }
    }

    func stop() {
        if let observer = configChangeObserver {
            NotificationCenter.default.removeObserver(observer)
            configChangeObserver = nil
        }
        onConfigurationChange = nil
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
    }

    isolated deinit {
        if let observer = configChangeObserver {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    func enqueuePlayback(_ pcm24k: Data, unitSeq: UInt64, epoch: UInt64, isFinal: Bool) {
        playback.enqueue(pcm24k, unitSeq: unitSeq, epoch: epoch, isFinal: isFinal)
    }

    func flushPlayback() -> PlaybackRingBuffer.Advance? {
        playback.flush()
    }

    func drainPlayback() -> (rms: Double, advances: [PlaybackRingBuffer.Advance], recording: Data?) {
        playback.drain()
    }

    func drainPlaybackObserved() -> (rms: Double, advances: [PlaybackRingBuffer.Advance], recording: Data?, stats: PlaybackRingBuffer.RenderStats?) {
        let out = playback.drainObserved()
        return (out.rms, out.advances, out.recording, out.stats)
    }

    func drainMicrophone(includeRecordingTail: Bool) -> (rms: Double, live: [Data], recording: [Data]) {
        microphone.drain(includeRecordingTail: includeRecordingTail)
    }

    func drainMicrophoneObserved(includeRecordingTail: Bool) -> (rms: Double, live: [(data: Data, sampleRange: AudioSampleRange?, audioTimeHostTime: UInt64?)], recording: [Data], blockSeq: UInt64, lastBlockSampleRange: AudioSampleRange?, blocksSinceLastDrain: UInt64, totalCapturedSamples16k: UInt64, audioTimeHostTime: UInt64?) {
        let out = microphone.drainObserved(includeRecordingTail: includeRecordingTail)
        return (
            out.rms,
            out.live.map { ($0.data, $0.sampleRange, $0.closingBlockHostTime) },
            out.recording,
            out.blockSeq,
            out.lastBlockSampleRange,
            out.blocksSinceLastDrain,
            out.totalCapturedSamples16k,
            out.audioTimeHostTime
        )
    }

    private nonisolated static func makeSource(format: AVAudioFormat, playback: PlaybackRingBuffer) -> AVAudioSourceNode {
        AVAudioSourceNode(format: format) { _, _, frames, buffers in
            // The source's fixed format has exactly one Float32 plane.
            guard let samples = buffers.pointee.mBuffers.mData?.assumingMemoryBound(to: Float.self) else { return 0 }
            _ = playback.renderInto(samples, frameCount: Int(frames))
            return 0
        }
    }
}
