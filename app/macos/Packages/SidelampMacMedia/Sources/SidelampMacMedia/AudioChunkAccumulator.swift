import Foundation
import SidelampDuplexCore

/// Accumulates one-second mono 16 kHz units, independent of tap buffer boundaries.
struct AudioChunkAccumulator {
    struct EmittedUnit {
        let data: Data
        let sampleRange: AudioSampleRange
        /// Mach `AVAudioTime.hostTime` of the closing capture callback buffer that completed this unit
        /// (or the latest callback in a partial tail). `nil` if unavailable or ambiguous (e.g. a single
        /// oversized buffer producing multiple units).
        let closingBlockHostTime: UInt64?
    }

    static let framesPerUnit = 16_000
    private static let bytesPerUnit = framesPerUnit * MemoryLayout<Int16>.size

    private var partial = Data()
    private var partialStartSample: UInt64 = 0
    private(set) var rms: Double = 0
    private(set) var totalSamples: UInt64 = 0
    private(set) var blockSeq: UInt64 = 0
    /// Incremented whenever `reset()` discards a non-empty incomplete partial buffer (e.g. on mute).
    private(set) var continuityGeneration: UInt64 = 0
    private(set) var lastBlockSampleRange: AudioSampleRange?
    private(set) var lastBlockHostTime: UInt64?
    private let computesRMS: Bool
    var isMuted = false {
        didSet {
            if isMuted { reset() }
        }
    }

    init(computesRMS: Bool = true) {
        self.computesRMS = computesRMS
        partial.reserveCapacity(Self.bytesPerUnit)
    }

    mutating func append(_ samples: UnsafeBufferPointer<Int16>) -> [Data] {
        var chunks: [Data] = []
        append(samples, hostTime: nil) { chunks.append($0.data) }
        return chunks
    }

    /// Appends 16 kHz Int16 samples and invokes `onUnit` directly for each completed 1-second unit
    /// without allocating an intermediate result array.
    mutating func append(
        _ samples: UnsafeBufferPointer<Int16>,
        hostTime: UInt64? = nil,
        onUnit: (EmittedUnit) -> Void
    ) {
        guard !isMuted, samples.baseAddress != nil, !samples.isEmpty else { return }
        if computesRMS { rms = PCM16Codec.rms(samples) }
        appendRawInt16(UnsafeRawBufferPointer(samples), hostTime: hostTime, onUnit: onUnit)
    }

    mutating func append(_ samples: UnsafeBufferPointer<Float>) -> [Data] {
        guard !isMuted, !samples.isEmpty else { return [] }
        return withUnsafeTemporaryAllocation(of: Int16.self, capacity: samples.count) { int16Buf in
            guard let dst = int16Buf.baseAddress else { return [] }
            PCM16Codec.quantize(samples, into: dst)
            let buffer = UnsafeBufferPointer(int16Buf)
            if computesRMS { rms = PCM16Codec.rms(buffer) }
            var chunks: [Data] = []
            appendRawInt16(UnsafeRawBufferPointer(buffer), hostTime: nil) { chunks.append($0.data) }
            return chunks
        }
    }

    mutating func reset() {
        if !partial.isEmpty {
            continuityGeneration &+= 1
        }
        partial.removeAll(keepingCapacity: true)
        partialStartSample = totalSamples
        rms = 0
        lastBlockSampleRange = nil
        lastBlockHostTime = nil
    }

    /// Seeds partial PCM16LE bytes (used when unmuted live recording splits off at a mute boundary).
    mutating func seedPartial(_ data: Data) {
        guard !data.isEmpty else { return }
        partial.append(data)
    }

    func peekPartial() -> Data { partial }

    func peekPartialWithRange() -> EmittedUnit? {
        guard !partial.isEmpty else { return nil }
        return EmittedUnit(
            data: partial,
            sampleRange: AudioSampleRange(start: partialStartSample, end: totalSamples),
            closingBlockHostTime: lastBlockHostTime
        )
    }

    /// The recording can end between units; this tail must never be sent to the Helper.
    mutating func takeTail() -> Data {
        var tail = Data()
        swap(&tail, &partial)
        partial.reserveCapacity(Self.bytesPerUnit)
        return tail
    }

    private mutating func appendRawInt16(
        _ raw: UnsafeRawBufferPointer,
        hostTime: UInt64?,
        onUnit: (EmittedUnit) -> Void
    ) {
        var offset = 0
        let totalBytes = raw.count
        let blockStart = totalSamples
        let sampleCount = UInt64(totalBytes / MemoryLayout<Int16>.size)
        // If a single callback buffer completes more than one unit, its single hostTime
        // cannot be attributed unambiguously to individual units; omit it (`nil`).
        let expectedUnits = (partial.count + totalBytes) / Self.bytesPerUnit
        let unitHostTime: UInt64? = expectedUnits == 1 ? hostTime : nil
        if partial.isEmpty { partialStartSample = blockStart }
        while offset < totalBytes {
            let needed = Self.bytesPerUnit - partial.count
            let take = min(needed, totalBytes - offset)
            if let base = raw.baseAddress {
                partial.append(base.advanced(by: offset).assumingMemoryBound(to: UInt8.self), count: take)
            }
            offset += take
            if partial.count == Self.bytesPerUnit {
                let unitEnd = partialStartSample + UInt64(Self.framesPerUnit)
                onUnit(EmittedUnit(
                    data: partial,
                    sampleRange: AudioSampleRange(start: partialStartSample, end: unitEnd),
                    closingBlockHostTime: unitHostTime
                ))
                partial = Data()
                partial.reserveCapacity(Self.bytesPerUnit)
                partialStartSample = unitEnd
            }
        }
        totalSamples = blockStart + sampleCount
        blockSeq &+= 1
        lastBlockSampleRange = AudioSampleRange(start: blockStart, end: totalSamples)
        lastBlockHostTime = hostTime
    }
}
