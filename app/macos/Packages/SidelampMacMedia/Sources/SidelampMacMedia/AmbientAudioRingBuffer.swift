import Darwin
import Foundation

/// Configurable short window for the in-RAM rolling ambient catch-up buffer (15 / 30 / 60s).
public enum AmbientBufferDuration: Int, CaseIterable, Identifiable, Codable, Sendable, Equatable {
    case fifteenSeconds = 15
    case thirtySeconds = 30
    case sixtySeconds = 60

    public static let defaultDuration: Self = .thirtySeconds

    public var id: Int { rawValue }
    public var seconds: Double { Double(rawValue) }
}

/// Lifecycle/privacy boundaries that require immediate zeroing of the in-RAM rolling audio buffer.
public enum AmbientBufferClearReason: String, Sendable, Equatable {
    case screenLocked
    case appLocked
    case sessionStopped
    case sessionPaused
    case temporarySessionEntered
    case temporarySessionExited
    case audioContention
    case manual
}

/// Immutable RAM-only catch-up PCM16LE extraction returned from `AmbientAudioRingBuffer`.
public struct AmbientAudioSnapshot: Sendable, Equatable {
    public let pcm16le: Data
    public let sampleRate: Int
    public let sampleCount: Int
    public let durationSeconds: Double
    public let capturedAt: Date
    public let wasTruncatedByWindow: Bool

    public var isEmpty: Bool { sampleCount == 0 }

    public init(
        pcm16le: Data,
        sampleRate: Int,
        sampleCount: Int,
        durationSeconds: Double,
        capturedAt: Date = Date(),
        wasTruncatedByWindow: Bool
    ) {
        self.pcm16le = pcm16le
        self.sampleRate = sampleRate
        self.sampleCount = sampleCount
        self.durationSeconds = durationSeconds
        self.capturedAt = capturedAt
        self.wasTruncatedByWindow = wasTruncatedByWindow
    }
}

/// Lock-safe, strictly RAM-only circular PCM16LE buffer for short "remember what was just said"
/// ambient catch-up extraction. Never touches disk and securely zeroes backing memory on clear/resize/deinit.
public final class AmbientAudioRingBuffer: @unchecked Sendable {
    public static let defaultSampleRate = 16_000

    private let lock = UnfairLock()
    public let sampleRate: Int
    private var _duration: AmbientBufferDuration
    private var storage: UnsafeMutablePointer<Int16>
    private var _capacitySamples: Int
    private var head: Int = 0
    private var count: Int = 0
    private var _totalWrittenSamples: UInt64 = 0

    public init(duration: AmbientBufferDuration = .defaultDuration, sampleRate: Int = AmbientAudioRingBuffer.defaultSampleRate) {
        let validRate = max(1, sampleRate)
        let capacity = max(1, duration.rawValue * validRate)
        self.sampleRate = validRate
        self._duration = duration
        self._capacitySamples = capacity
        let ptr = UnsafeMutablePointer<Int16>.allocate(capacity: capacity)
        ptr.initialize(repeating: 0, count: capacity)
        self.storage = ptr
    }

    deinit {
        Self.zeroAndDeallocate(storage, sampleCount: _capacitySamples)
    }

    public var duration: AmbientBufferDuration {
        lock.withLock { _duration }
    }

    public var capacitySamples: Int {
        lock.withLock { _capacitySamples }
    }

    public var capacityBytes: Int {
        capacitySamples * MemoryLayout<Int16>.stride
    }

    public var bufferedSamples: Int {
        lock.withLock { count }
    }

    public var bufferedDurationSeconds: Double {
        let samples = lock.withLock { count }
        return Double(samples) / Double(sampleRate)
    }

    public var isEmpty: Bool {
        lock.withLock { count == 0 }
    }

    public var totalWrittenSamples: UInt64 {
        lock.withLock { _totalWrittenSamples }
    }

    /// Appends mono little-endian PCM16 bytes into the circular RAM ring.
    /// Rejects empty or odd-byte buffers to keep sample alignment intact.
    public func appendPCM16LE(_ data: Data) {
        guard !data.isEmpty, data.count.isMultiple(of: MemoryLayout<Int16>.stride) else { return }
        let sampleCount = data.count / MemoryLayout<Int16>.stride
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            lock.withLock {
                appendRawBytesLocked(base, sampleCount: sampleCount)
            }
        }
    }

    /// Zero-allocation append path suitable for real-time audio callback threads.
    public func appendSamples(_ samples: UnsafeBufferPointer<Int16>) {
        guard let base = samples.baseAddress, !samples.isEmpty else { return }
        lock.withLock {
            appendRawBytesLocked(UnsafeRawPointer(base), sampleCount: samples.count)
        }
    }

    /// Extracts buffered audio in chronological order (oldest -> newest) purely in RAM.
    /// When `lastSeconds` is `nil`, extracts the entire currently buffered window.
    /// When `clearAfterExtract` is `true`, zeroes and clears the ring atomically under the same lock.
    public func extractSnapshot(lastSeconds: Double? = nil, clearAfterExtract: Bool = false) -> AmbientAudioSnapshot {
        lock.withLock {
            let take: Int
            if let lastSeconds {
                guard !lastSeconds.isNaN, lastSeconds > 0 else {
                    if clearAfterExtract { clearLocked() }
                    return AmbientAudioSnapshot(
                        pcm16le: Data(),
                        sampleRate: sampleRate,
                        sampleCount: 0,
                        durationSeconds: 0,
                        wasTruncatedByWindow: false
                    )
                }
                let maxDuration = Double(count) / Double(sampleRate)
                if !lastSeconds.isFinite || lastSeconds >= maxDuration {
                    take = count
                } else {
                    let scaled = (lastSeconds * Double(sampleRate)).rounded(.down)
                    take = scaled >= Double(count) ? count : max(0, Int(scaled))
                }
            } else {
                take = count
            }

            let data = copyLatestLocked(sampleCount: take)
            let truncated = _totalWrittenSamples > UInt64(_capacitySamples)
            if clearAfterExtract {
                clearLocked()
            }
            return AmbientAudioSnapshot(
                pcm16le: data,
                sampleRate: sampleRate,
                sampleCount: take,
                durationSeconds: Double(take) / Double(sampleRate),
                wasTruncatedByWindow: truncated
            )
        }
    }

    /// Convenience helper returning only the chronological PCM16LE bytes in RAM.
    public func extractPCM16LE(lastSeconds: Double? = nil) -> Data {
        extractSnapshot(lastSeconds: lastSeconds).pcm16le
    }

    /// Updates the rolling window duration (15 / 30 / 60s), preserving the newest samples
    /// that fit in the new capacity and securely zeroing the discarded backing storage.
    public func setDuration(_ newDuration: AmbientBufferDuration) {
        lock.withLock {
            guard newDuration != _duration else { return }
            let newCapacity = max(1, newDuration.rawValue * sampleRate)
            let nextStorage = UnsafeMutablePointer<Int16>.allocate(capacity: newCapacity)
            nextStorage.initialize(repeating: 0, count: newCapacity)

            let preserved = min(count, newCapacity)
            if preserved > 0 {
                let skip = count - preserved
                let readStart = (head + skip) % _capacitySamples
                let firstPart = min(preserved, _capacitySamples - readStart)
                let secondPart = preserved - firstPart
                memcpy(nextStorage, storage.advanced(by: readStart), firstPart * MemoryLayout<Int16>.stride)
                if secondPart > 0 {
                    memcpy(nextStorage.advanced(by: firstPart), storage, secondPart * MemoryLayout<Int16>.stride)
                }
            }

            Self.zeroAndDeallocate(storage, sampleCount: _capacitySamples)
            storage = nextStorage
            _capacitySamples = newCapacity
            _duration = newDuration
            head = 0
            count = preserved
            if preserved < Int(min(_totalWrittenSamples, UInt64(Int.max))) {
                // Keep truncation indicator honest after shrinking.
                _totalWrittenSamples = max(_totalWrittenSamples, UInt64(newCapacity) + 1)
            }
        }
    }

    /// Immediately zeroes all backing RAM bytes and resets buffer indices.
    public func clear() {
        lock.withLock {
            clearLocked()
        }
    }

    /// Test hook to verify that all physical storage slots contain zero bytes after `clear()`.
    func debugRawStorageIsAllZero() -> Bool {
        lock.withLock {
            for index in 0..<_capacitySamples where storage[index] != 0 {
                return false
            }
            return true
        }
    }

    private func appendRawBytesLocked(_ srcBase: UnsafeRawPointer, sampleCount: Int) {
        guard sampleCount > 0 else { return }
        let stride = MemoryLayout<Int16>.stride
        _totalWrittenSamples &+= UInt64(sampleCount)

        if sampleCount >= _capacitySamples {
            let skipSamples = sampleCount - _capacitySamples
            memcpy(storage, srcBase.advanced(by: skipSamples * stride), _capacitySamples * stride)
            head = 0
            count = _capacitySamples
            return
        }

        let overflow = max(0, count + sampleCount - _capacitySamples)
        if overflow > 0 {
            head = (head + overflow) % _capacitySamples
            count -= overflow
        }

        let writeStart = (head + count) % _capacitySamples
        let firstPart = min(sampleCount, _capacitySamples - writeStart)
        let secondPart = sampleCount - firstPart
        memcpy(storage.advanced(by: writeStart), srcBase, firstPart * stride)
        if secondPart > 0 {
            memcpy(storage, srcBase.advanced(by: firstPart * stride), secondPart * stride)
        }
        count += sampleCount
    }

    private func copyLatestLocked(sampleCount take: Int) -> Data {
        guard take > 0 else { return Data() }
        let stride = MemoryLayout<Int16>.stride
        var out = Data(count: take * stride)
        let skip = count - take
        let readStart = (head + skip) % _capacitySamples
        let firstPart = min(take, _capacitySamples - readStart)
        let secondPart = take - firstPart
        out.withUnsafeMutableBytes { dstRaw in
            guard let dstBase = dstRaw.baseAddress else { return }
            memcpy(dstBase, storage.advanced(by: readStart), firstPart * stride)
            if secondPart > 0 {
                memcpy(dstBase.advanced(by: firstPart * stride), storage, secondPart * stride)
            }
        }
        return out
    }

    private func clearLocked() {
        let byteCount = _capacitySamples * MemoryLayout<Int16>.stride
        _ = memset_s(storage, byteCount, 0, byteCount)
        head = 0
        count = 0
        _totalWrittenSamples = 0
    }

    private static func zeroAndDeallocate(_ ptr: UnsafeMutablePointer<Int16>, sampleCount: Int) {
        let byteCount = sampleCount * MemoryLayout<Int16>.stride
        if byteCount > 0 {
            _ = memset_s(ptr, byteCount, 0, byteCount)
        }
        ptr.deinitialize(count: sampleCount)
        ptr.deallocate()
    }
}
