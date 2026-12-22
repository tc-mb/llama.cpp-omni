import AVFoundation
import Foundation
import SidelampDuplexCore

/// Mono raw PCM16LE. Each instance is confined to one playback, analysis, or waveform reader.
final class PCM16Track {
    let format: AVAudioFormat
    let byteCount: Int
    private let file: FileHandle
    private(set) var remaining: Int

    init(directory: LocalMediaDirectory, filename: String, rate: Double) throws {
        let (file, size) = try directory.openRegular(filename)
        guard size.isMultiple(of: 2), let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1) else {
            throw RecordingStorageError.invalidPCM
        }
        self.file = file
        self.format = format
        byteCount = size
        remaining = size
    }

    var duration: Double { Double(byteCount / 2) / format.sampleRate }

    func seek(to seconds: Double) throws {
        let offset = seconds >= duration ? byteCount : Int((seconds * format.sampleRate).rounded(.down)) * 2
        try seek(toByte: offset)
    }

    private func seek(toByte offset: Int) throws {
        try file.seek(toOffset: UInt64(offset))
        remaining = byteCount - offset
    }

    func readBuffer(maxFrames: Int) throws -> AVAudioPCMBuffer? {
        guard remaining > 0 else { return nil }
        let count = min(remaining / 2, maxFrames)
        let bytes = try readBytes(count * 2)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)),
              let samples = buffer.floatChannelData?[0] else { throw RecordingStorageError.invalidPCM }
        buffer.frameLength = buffer.frameCapacity
        bytes.withUnsafeBytes { raw in
            _ = PCM16Codec.decodeLE(raw, byteOffset: 0, into: samples, frameCount: count)
        }
        return buffer
    }

    private func readBytes(_ count: Int) throws -> Data {
        guard let bytes = try file.read(upToCount: count), bytes.count == count else { throw RecordingStorageError.invalidPCM }
        remaining -= count
        return bytes
    }

    /// Small bins are read in full. Long bins use bounded windows across their span so
    /// synchronous finalization does not scan arbitrarily large files on the main actor.
    func peaks(barCount: Int) throws -> [Double] {
        let frames = byteCount / 2
        let framesPerBar = frames / barCount
        let extraFrames = frames % barCount
        let framesPerWindow = 1024
        return try (0..<barCount).map { bar in
            let start = bar * framesPerBar + min(bar, extraFrames)
            let count = framesPerBar + (bar < extraFrames ? 1 : 0)
            guard count > 0 else { return 0 }
            let windows = count <= 3 * framesPerWindow ? [0] : [0, (count - framesPerWindow) / 2, count - framesPerWindow]
            let sampledFrames = windows.count == 1 ? count : framesPerWindow
            var peak = 0
            for offset in windows {
                try seek(toByte: (start + offset) * 2)
                let bytes = try readBytes(sampledFrames * 2)
                bytes.withUnsafeBytes { raw in
                    for index in stride(from: 0, to: raw.count, by: 2) {
                        let sample = Int16(littleEndian: raw.loadUnaligned(fromByteOffset: index, as: Int16.self))
                        peak = max(peak, abs(Int(sample)))
                    }
                }
            }
            return Double(peak) / 32_768
        }
    }

    static func waveform(in directory: LocalMediaDirectory, user: String, model: String, barCount: Int) throws -> [WaveLevelSample] {
        let userPeaks = try optionalPeaks(in: directory, filename: user, rate: 16_000, barCount: barCount)
        let modelPeaks = try optionalPeaks(in: directory, filename: model, rate: 24_000, barCount: barCount)
        guard userPeaks != nil || modelPeaks != nil else {
            throw POSIXError(.ENOENT)
        }
        let zeros = [Double](repeating: 0, count: barCount)
        return zip(userPeaks ?? zeros, modelPeaks ?? zeros).map {
            WaveLevelSample(you: $0, model: $1, overlap: $0 > 0.08 && $1 > 0.08)
        }
    }

    private static func optionalPeaks(in directory: LocalMediaDirectory, filename: String, rate: Double, barCount: Int) throws -> [Double]? {
        do {
            return try PCM16Track(directory: directory, filename: filename, rate: rate).peaks(barCount: barCount)
        } catch let error as POSIXError where error.code == .ENOENT {
            return nil
        }
    }
}
