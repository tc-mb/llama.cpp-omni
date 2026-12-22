import Accelerate
import AVFoundation
import CoreAudio
import Darwin
import Foundation
import SidelampDuplexCore

/// AVAudioEngine owns the tap's callback thread. The converter, reusable mono buffer, and pending
/// chunks stay under an `os_unfair_lock`; only value snapshots leave the callback thread.
final class MicrophoneTap: @unchecked Sendable {
    struct DrainResult {
        let rms: Double
        let live: [AudioChunkAccumulator.EmittedUnit]
        let recording: [Data]
        let blockSeq: UInt64
        let lastBlockSampleRange: AudioSampleRange?
        let blocksSinceLastDrain: UInt64
        let totalCapturedSamples16k: UInt64
        let audioTimeHostTime: UInt64?
    }

    private let lock = UnfairLock()
    private let isVoiceProcessing: Bool
    private var converter: AVAudioConverter
    private var monoFormat: AVAudioFormat
    private var monoInput: AVAudioPCMBuffer?
    private var converted: AVAudioPCMBuffer?
    private var live = AudioChunkAccumulator()
    private var ordinaryRecording: AudioChunkAccumulator?
    private var recordingMirrorsLive = false
    private var liveUnits: [AudioChunkAccumulator.EmittedUnit] = []
    private var recordingUnits: [Data] = []
    private var lastDrainedBlockSeq: UInt64 = 0
    private var lastAudioTimeHostTime: UInt64?
    private var hasActiveBlockSinceMute = false
    private var discardedUnitContinuityGeneration: UInt64 = 0

    var continuityGeneration: UInt64 {
        lock.withLock { live.continuityGeneration &+ discardedUnitContinuityGeneration }
    }

    init?(format: AVAudioFormat, muted: Bool, recordsMicrophone: Bool, isVoiceProcessing: Bool = false) {
        guard format.sampleRate > 0, format.channelCount > 0,
              let monoFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: format.sampleRate,
                                             channels: 1, interleaved: false),
              let pcm16k = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000,
                                         channels: 1, interleaved: true),
              let converter = AVAudioConverter(from: monoFormat, to: pcm16k)
        else { return nil }
        self.isVoiceProcessing = isVoiceProcessing
        self.monoFormat = monoFormat
        self.converter = converter
        converter.primeMethod = .none
        live.isMuted = muted
        if recordsMicrophone {
            ordinaryRecording = AudioChunkAccumulator(computesRMS: false)
            recordingMirrorsLive = !muted
        }
        let initialInputCapacity = AVAudioFrameCount(max(4096, Int(ceil(format.sampleRate / 4))))
        monoInput = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: initialInputCapacity)
        let ratio = 16_000.0 / max(1, format.sampleRate)
        let initialOutCapacity = AVAudioFrameCount(ceil(Double(initialInputCapacity) * ratio)) + 64
        converted = AVAudioPCMBuffer(pcmFormat: pcm16k, frameCapacity: initialOutCapacity)
    }

    func install(on input: AVAudioInputNode, format: AVAudioFormat) {
        let frames = AVAudioFrameCount(ceil(format.sampleRate / 10)) // 100 ms tap buffer.
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: frames, format: format) { [self] buffer, time in
            receive(buffer, time: time)
        }
    }

    @discardableResult
    func setMuted(_ muted: Bool, returningLiveAudio: Bool = false) -> [Data] {
        setMutedWithRanges(muted, returningLiveAudio: returningLiveAudio).map(\.data)
    }

    @discardableResult
    func setMutedWithRanges(_ muted: Bool, returningLiveAudio: Bool = false) -> [AudioChunkAccumulator.EmittedUnit] {
        lock.withLock {
            guard live.isMuted != muted else { return [] }
            var submitted: [AudioChunkAccumulator.EmittedUnit] = []
            if muted && returningLiveAudio {
                swap(&submitted, &liveUnits)
                if let tail = live.peekPartialWithRange() { submitted.append(tail) }
            }
            if muted, recordingMirrorsLive {
                ordinaryRecording?.seedPartial(live.peekPartial())
                recordingMirrorsLive = false
            }
            converter.reset()
            let discardedCompleted = muted && !returningLiveAudio && !liveUnits.isEmpty
            live.isMuted = muted
            liveUnits.removeAll(keepingCapacity: true)
            if discardedCompleted {
                discardedUnitContinuityGeneration &+= 1
            }
            if muted {
                hasActiveBlockSinceMute = false
                lastDrainedBlockSeq = live.blockSeq
                lastAudioTimeHostTime = nil
            }
            return submitted
        }
    }

    func drain(includeRecordingTail: Bool = false) -> (rms: Double, live: [Data], recording: [Data]) {
        let result = drainObserved(includeRecordingTail: includeRecordingTail)
        return (result.rms, result.live.map(\.data), result.recording)
    }

    func drainObserved(includeRecordingTail: Bool = false) -> DrainResult {
        lock.withLock {
            if includeRecordingTail {
                let tail = recordingMirrorsLive ? live.takeTail() : (ordinaryRecording?.takeTail() ?? Data())
                if !tail.isEmpty { recordingUnits.append(tail) }
            }
            let drainedLive = liveUnits
            let drainedRecording = recordingUnits
            liveUnits.removeAll(keepingCapacity: true)
            recordingUnits.removeAll(keepingCapacity: true)
            let blocks = live.blockSeq >= lastDrainedBlockSeq ? live.blockSeq - lastDrainedBlockSeq : 0
            lastDrainedBlockSeq = live.blockSeq
            return DrainResult(
                rms: live.rms,
                live: drainedLive,
                recording: drainedRecording,
                blockSeq: hasActiveBlockSinceMute ? live.blockSeq : 0,
                lastBlockSampleRange: live.lastBlockSampleRange,
                blocksSinceLastDrain: blocks,
                totalCapturedSamples16k: live.totalSamples,
                audioTimeHostTime: lastAudioTimeHostTime
            )
        }
    }

    func receive(_ input: AVAudioPCMBuffer, time: AVAudioTime? = nil) {
        let hostTime: UInt64? = (time?.isHostTimeValid == true) ? time?.hostTime : nil
        lock.withLock {
            let inputFrames = Int(input.frameLength)
            guard inputFrames > 0, !live.isMuted || ordinaryRecording != nil else { return }
            guard ensureConverter(sampleRate: input.format.sampleRate) else { return }

            let neededIn = AVAudioFrameCount(inputFrames)
            if monoInput == nil || monoInput!.frameCapacity < neededIn {
                monoInput = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: neededIn)
            }
            guard let reusableMono = monoInput, let monoDst = reusableMono.floatChannelData?[0] else { return }
            let actualFrames = Self.collapseToMono(input, into: monoDst, maxFrames: inputFrames,
                                                   isVoiceProcessing: isVoiceProcessing)
            guard actualFrames > 0 else { return }
            reusableMono.frameLength = AVAudioFrameCount(actualFrames)

            let ratio = converter.outputFormat.sampleRate / monoFormat.sampleRate
            let capacity = AVAudioFrameCount(ceil(Double(actualFrames) * ratio)) + 32
            if converted.map({ $0.frameCapacity < capacity }) ?? true {
                converted = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: capacity)
            }
            guard let output = converted else { return }
            var supplied = false
            let status = converter.convert(to: output, error: nil) { _, status in
                if supplied {
                    status.pointee = .noDataNow
                    return nil
                }
                supplied = true
                status.pointee = .haveData
                return reusableMono
            }
            guard status != .error, output.frameLength > 0, let channel = output.int16ChannelData?[0] else { return }
            let count = Int(output.frameLength)
            if live.isMuted { channel.update(repeating: 0, count: count) }
            let samples = UnsafeBufferPointer(start: channel, count: count)
            live.append(samples, hostTime: hostTime) { unit in
                liveUnits.append(unit)
                if recordingMirrorsLive {
                    recordingUnits.append(unit.data)
                }
            }
            if !live.isMuted {
                hasActiveBlockSinceMute = true
                lastAudioTimeHostTime = hostTime
            }
            if !recordingMirrorsLive, var recording = ordinaryRecording {
                recording.append(samples, hostTime: nil) { unit in
                    recordingUnits.append(unit.data)
                }
                ordinaryRecording = recording
            }
        }
    }

    private func ensureConverter(sampleRate: Double) -> Bool {
        guard sampleRate > 0 else { return false }
        if monoFormat.sampleRate == sampleRate { return true }
        guard let nextMono = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate,
                                           channels: 1, interleaved: false),
              let nextConverter = AVAudioConverter(from: nextMono, to: converter.outputFormat)
        else { return false }
        nextConverter.primeMethod = .none
        monoFormat = nextMono
        converter = nextConverter
        monoInput = nil
        return true
    }

    /// Explicitly extracts or mixes multi-channel input into mono Float32 before `AVAudioConverter`.
    /// Apple Silicon VoiceProcessingIO exposes a 9-channel aggregate bus with `kAudioChannelLayoutTag_Unknown | 9`
    /// where `AVAudioConverter` silently zero-fills mono downmixes while duplicating the processed mono voice
    /// identically across channels.
    private static func collapseToMono(
        _ input: AVAudioPCMBuffer,
        into dst: UnsafeMutablePointer<Float>,
        maxFrames: Int,
        isVoiceProcessing: Bool
    ) -> Int {
        let format = input.format
        let channels = max(1, Int(format.channelCount))
        let isInterleaved = format.isInterleaved
        return withExtendedLifetime(input) {
            let srcList = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: input.audioBufferList))
            guard !srcList.isEmpty else { return 0 }
            switch format.commonFormat {
            case .pcmFormatFloat32:
                return collapseFloat32(srcList, channels: channels, interleaved: isInterleaved,
                                       maxFrames: maxFrames, isVoiceProcessing: isVoiceProcessing, into: dst)
            case .pcmFormatInt16:
                return collapseInt16(srcList, channels: channels, interleaved: isInterleaved,
                                     maxFrames: maxFrames, isVoiceProcessing: isVoiceProcessing, into: dst)
            case .pcmFormatInt32:
                return collapseInt32(srcList, channels: channels, interleaved: isInterleaved,
                                     maxFrames: maxFrames, isVoiceProcessing: isVoiceProcessing, into: dst)
            default:
                return 0
            }
        }
    }

    private static func collapseFloat32(
        _ srcList: UnsafeMutableAudioBufferListPointer,
        channels: Int,
        interleaved: Bool,
        maxFrames: Int,
        isVoiceProcessing: Bool,
        into dst: UnsafeMutablePointer<Float>
    ) -> Int {
        if interleaved {
            guard let raw = srcList[0].mData?.assumingMemoryBound(to: Float.self) else { return 0 }
            let frames = min(maxFrames, Int(srcList[0].mDataByteSize) / (MemoryLayout<Float>.size * channels))
            guard frames > 0 else { return 0 }
            if channels == 1 {
                memcpy(dst, raw, frames * MemoryLayout<Float>.size)
            } else if isVoiceProcessing {
                for i in 0..<frames { dst[i] = raw[i * channels] }
            } else {
                let scale = 1.0 / Float(channels)
                for i in 0..<frames {
                    var sum: Float = 0
                    let base = i * channels
                    for c in 0..<channels { sum += raw[base + c] }
                    dst[i] = sum * scale
                }
            }
            return frames
        }

        guard let ch0 = srcList[0].mData?.assumingMemoryBound(to: Float.self) else { return 0 }
        let frames = min(maxFrames, Int(srcList[0].mDataByteSize) / MemoryLayout<Float>.size)
        guard frames > 0 else { return 0 }
        memcpy(dst, ch0, frames * MemoryLayout<Float>.size)
        if channels == 1 || srcList.count == 1 || isVoiceProcessing { return frames }

        let count = min(channels, srcList.count)
        let bytesNeeded = frames * MemoryLayout<Float>.size
        var mixed = 1
        for c in 1..<count {
            guard Int(srcList[c].mDataByteSize) >= bytesNeeded,
                  let ch = srcList[c].mData?.assumingMemoryBound(to: Float.self)
            else { continue }
            vDSP_vadd(dst, 1, ch, 1, dst, 1, vDSP_Length(frames))
            mixed += 1
        }
        if mixed > 1 {
            var scale = 1.0 / Float(mixed)
            vDSP_vsmul(dst, 1, &scale, dst, 1, vDSP_Length(frames))
        }
        return frames
    }

    private static func collapseInt16(
        _ srcList: UnsafeMutableAudioBufferListPointer,
        channels: Int,
        interleaved: Bool,
        maxFrames: Int,
        isVoiceProcessing: Bool,
        into dst: UnsafeMutablePointer<Float>
    ) -> Int {
        let norm: Float = 1.0 / 32_768.0
        if interleaved {
            guard let raw = srcList[0].mData?.assumingMemoryBound(to: Int16.self) else { return 0 }
            let frames = min(maxFrames, Int(srcList[0].mDataByteSize) / (MemoryLayout<Int16>.size * channels))
            guard frames > 0 else { return 0 }
            if channels == 1 || isVoiceProcessing {
                for i in 0..<frames { dst[i] = Float(raw[i * channels]) * norm }
            } else {
                let scale = norm / Float(channels)
                for i in 0..<frames {
                    var sum: Float = 0
                    let base = i * channels
                    for c in 0..<channels { sum += Float(raw[base + c]) }
                    dst[i] = sum * scale
                }
            }
            return frames
        }

        guard let ch0 = srcList[0].mData?.assumingMemoryBound(to: Int16.self) else { return 0 }
        let frames = min(maxFrames, Int(srcList[0].mDataByteSize) / MemoryLayout<Int16>.size)
        guard frames > 0 else { return 0 }
        if channels == 1 || srcList.count == 1 || isVoiceProcessing {
            for i in 0..<frames { dst[i] = Float(ch0[i]) * norm }
            return frames
        }
        let count = min(channels, srcList.count)
        let bytesNeeded = frames * MemoryLayout<Int16>.size
        for i in 0..<frames { dst[i] = Float(ch0[i]) }
        var mixed = 1
        for c in 1..<count {
            guard Int(srcList[c].mDataByteSize) >= bytesNeeded,
                  let ch = srcList[c].mData?.assumingMemoryBound(to: Int16.self)
            else { continue }
            for i in 0..<frames { dst[i] += Float(ch[i]) }
            mixed += 1
        }
        var scale = norm / Float(mixed)
        vDSP_vsmul(dst, 1, &scale, dst, 1, vDSP_Length(frames))
        return frames
    }

    private static func collapseInt32(
        _ srcList: UnsafeMutableAudioBufferListPointer,
        channels: Int,
        interleaved: Bool,
        maxFrames: Int,
        isVoiceProcessing: Bool,
        into dst: UnsafeMutablePointer<Float>
    ) -> Int {
        let norm: Float = 1.0 / 2_147_483_648.0
        if interleaved {
            guard let raw = srcList[0].mData?.assumingMemoryBound(to: Int32.self) else { return 0 }
            let frames = min(maxFrames, Int(srcList[0].mDataByteSize) / (MemoryLayout<Int32>.size * channels))
            guard frames > 0 else { return 0 }
            if channels == 1 || isVoiceProcessing {
                for i in 0..<frames { dst[i] = Float(raw[i * channels]) * norm }
            } else {
                let scale = norm / Float(channels)
                for i in 0..<frames {
                    var sum: Float = 0
                    let base = i * channels
                    for c in 0..<channels { sum += Float(raw[base + c]) }
                    dst[i] = sum * scale
                }
            }
            return frames
        }

        guard let ch0 = srcList[0].mData?.assumingMemoryBound(to: Int32.self) else { return 0 }
        let frames = min(maxFrames, Int(srcList[0].mDataByteSize) / MemoryLayout<Int32>.size)
        guard frames > 0 else { return 0 }
        if channels == 1 || srcList.count == 1 || isVoiceProcessing {
            for i in 0..<frames { dst[i] = Float(ch0[i]) * norm }
            return frames
        }
        let count = min(channels, srcList.count)
        let bytesNeeded = frames * MemoryLayout<Int32>.size
        for i in 0..<frames { dst[i] = Float(ch0[i]) }
        var mixed = 1
        for c in 1..<count {
            guard Int(srcList[c].mDataByteSize) >= bytesNeeded,
                  let ch = srcList[c].mData?.assumingMemoryBound(to: Int32.self)
            else { continue }
            for i in 0..<frames { dst[i] += Float(ch[i]) }
            mixed += 1
        }
        var scale = norm / Float(mixed)
        vDSP_vsmul(dst, 1, &scale, dst, 1, vDSP_Length(frames))
        return frames
    }
}
