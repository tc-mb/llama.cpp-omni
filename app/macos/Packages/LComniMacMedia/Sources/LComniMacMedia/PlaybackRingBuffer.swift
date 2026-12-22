import Darwin
import Foundation

/// The render thread and the main actor share this queue.
/// All mutable state is protected by an `os_unfair_lock`, and `renderInto` performs zero heap allocations.
final class PlaybackRingBuffer: @unchecked Sendable {
    typealias Advance = (unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64)
    struct RenderStats: Sendable, Equatable {
        let renderCallbackSeq: UInt64
        let callbacksSinceLastDrain: UInt64
        /// Cumulative zero-filled 24 kHz frames when `renderInto` requested more frames than queued
        /// (includes both idle silence between turns and mid-turn buffer exhaustion).
        let underrunFrames: UInt64
        /// Cumulative advances overwritten when `pendingAdvances` reached capacity.
        let droppedAdvanceCount: UInt64
        /// Cumulative 24 kHz frames overwritten inside `recordingRing` when the ring filled before draining.
        let droppedRecordingFrames: UInt64
    }
    private struct Unit: Hashable { let seq: UInt64; let epoch: UInt64 }
    private struct Segment {
        let unit: Unit
        let pcm16le: Data
        var cursorBytes = 0
    }

    private static let advanceCapacity = 64
    private static let recordingSampleCapacity = 96_000 // 4s @ 24 kHz

    private let lock = UnfairLock()
    private var segments: [Segment] = []
    private var head = 0
    // A drained queue is not a turn boundary. Only a final chunk or flush ends a turn.
    private var atTurnStart = true
    private var waitFrames = 0
    private var bufferedDuringWait = 0
    private var currentUnit: Unit?
    private var currentUnitFrames: UInt64 = 0
    private var pendingAdvances = [Advance?](repeating: nil, count: advanceCapacity)
    private var advHead = 0
    private var advCount = 0
    private var lastRendered: Advance?
    private var modelLevel = 0.0
    private var renderCallbackSeq: UInt64 = 0
    private var lastDrainedRenderCallbackSeq: UInt64 = 0
    private var underrunFrames: UInt64 = 0
    private var droppedAdvanceCount: UInt64 = 0
    private var droppedRecordingFrames: UInt64 = 0
    private var recordingRing: [Int16]?
    private var recHead = 0
    private var recCount = 0
    private var recordedSilenceFrames = 0

    init(recordsPlayback: Bool = false) {
        segments.reserveCapacity(64)
        if recordsPlayback {
            recordingRing = [Int16](repeating: 0, count: Self.recordingSampleCapacity)
        }
    }

    func enqueue(_ pcm24k: Data, unitSeq: UInt64, epoch: UInt64, isFinal: Bool = true) {
        guard !pcm24k.isEmpty, pcm24k.count.isMultiple(of: 2) else { return }
        lock.withLock {
            // Reclaim consumed segments on the producer, not on the render thread.
            if head == segments.count {
                segments.removeAll(keepingCapacity: true)
                head = 0
            } else if head >= 32, head >= segments.count / 2 {
                segments.removeFirst(head)
                head = 0
            }
            let frames = pcm24k.count / 2
            if isFinal {
                waitFrames = 0
            } else if atTurnStart && segments.isEmpty {
                bufferedDuringWait = frames
                waitFrames = min(3_840, max(0, 24_000 - frames)) // at most 160 ms
            } else if waitFrames > 0 {
                bufferedDuringWait += frames
                waitFrames = min(waitFrames, max(0, 24_000 - bufferedDuringWait))
            }
            atTurnStart = isFinal
            segments.append(Segment(unit: Unit(seq: unitSeq, epoch: epoch), pcm16le: pcm24k))
        }
    }

    func renderInto(_ outSamples: UnsafeMutablePointer<Float>, frameCount: Int) -> (rms: Double, advanced: Advance?) {
        lock.withLock {
            let waiting = min(frameCount, waitFrames)
            if waiting > 0 {
                outSamples.update(repeating: 0, count: waiting)
                waitFrames -= waiting
                if recordingRing != nil { recordedSilenceFrames += waiting }
            }
            var written = waiting
            var squares = 0.0
            var advanced: Advance?
            while written < frameCount, head < segments.count {
                let pcm = segments[head].pcm16le
                let unit = segments[head].unit
                let cursor = segments[head].cursorBytes
                let frames = min(frameCount - written, (pcm.count - cursor) / 2)
                pcm.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
                    squares += PCM16Codec.decodeLE(bytes, byteOffset: cursor, into: outSamples.advanced(by: written), frameCount: frames)
                    if recordingRing != nil {
                        if recordedSilenceFrames > 0 {
                            appendRecordingSilenceLocked(recordedSilenceFrames)
                            recordedSilenceFrames = 0
                        }
                        if let base = bytes.baseAddress {
                            appendRecordingBytesLocked(base.advanced(by: cursor), sampleCount: frames)
                        }
                    }
                }
                if currentUnit != unit {
                    currentUnit = unit
                    currentUnitFrames = 0
                }
                currentUnitFrames += UInt64(frames)
                let cumulative = currentUnitFrames
                segments[head].cursorBytes += frames * 2
                if segments[head].cursorBytes == pcm.count { head += 1 }
                written += frames

                let position: Advance = (unit.seq, unit.epoch, cumulative)
                lastRendered = position
                advanced = position
                pushAdvanceLocked(position)
            }
            if written < frameCount {
                let remainingFrames = frameCount - written
                outSamples.advanced(by: written).update(repeating: 0, count: remainingFrames)
                underrunFrames &+= UInt64(remainingFrames)
                if recordingRing != nil {
                    recordedSilenceFrames += remainingFrames
                }
            }
            renderCallbackSeq &+= 1
            modelLevel = frameCount > 0 ? (squares / Double(frameCount)).squareRoot() : 0
            return (modelLevel, advanced)
        }
    }

    /// `true` while queued playback PCM has not yet been rendered or rendered advances have not yet been drained.
    var hasPendingAudio: Bool {
        lock.withLock { head < segments.count || advCount > 0 }
    }

    /// Clears queued audio without discarding any unreported render acknowledgements.
    func flush() -> Advance? {
        lock.withLock {
            segments.removeAll(keepingCapacity: true)
            head = 0
            atTurnStart = true
            waitFrames = 0
            currentUnit = nil
            currentUnitFrames = 0
            modelLevel = 0
            defer { lastRendered = nil }
            return lastRendered
        }
    }

    func drain() -> (rms: Double, advances: [Advance], recording: Data?) {
        let output = drainObserved()
        return (output.rms, output.advances, output.recording)
    }

    func drainObserved() -> (rms: Double, advances: [Advance], recording: Data?, stats: RenderStats) {
        lock.withLock {
            var drainedAdvances: [Advance] = []
            if advCount > 0 {
                drainedAdvances.reserveCapacity(advCount)
                for offset in 0..<advCount {
                    let index = (advHead + offset) % Self.advanceCapacity
                    if let item = pendingAdvances[index] {
                        drainedAdvances.append(item)
                        pendingAdvances[index] = nil
                    }
                }
                advHead = 0
                advCount = 0
            }

            var drainedPCM: Data?
            if let ring = recordingRing {
                let silence = recordedSilenceFrames
                let totalSamples = recCount + silence
                var data = Data(count: totalSamples * MemoryLayout<Int16>.size)
                if recCount > 0 {
                    let copiedCount = recCount
                    let headIdx = recHead
                    data.withUnsafeMutableBytes { dstRaw in
                        guard let dstBase = dstRaw.baseAddress else { return }
                        ring.withUnsafeBytes { srcRaw in
                            guard let srcBase = srcRaw.baseAddress else { return }
                            let firstPart = min(copiedCount, Self.recordingSampleCapacity - headIdx)
                            let secondPart = copiedCount - firstPart
                            memcpy(dstBase, srcBase.advanced(by: headIdx * 2), firstPart * 2)
                            if secondPart > 0 {
                                memcpy(dstBase.advanced(by: firstPart * 2), srcBase, secondPart * 2)
                            }
                        }
                    }
                }
                recHead = 0
                recCount = 0
                recordedSilenceFrames = 0
                drainedPCM = data
            }
            let callbacks = renderCallbackSeq >= lastDrainedRenderCallbackSeq
                ? renderCallbackSeq - lastDrainedRenderCallbackSeq : 0
            lastDrainedRenderCallbackSeq = renderCallbackSeq
            let stats = RenderStats(
                renderCallbackSeq: renderCallbackSeq,
                callbacksSinceLastDrain: callbacks,
                underrunFrames: underrunFrames,
                droppedAdvanceCount: droppedAdvanceCount,
                droppedRecordingFrames: droppedRecordingFrames
            )
            return (modelLevel, drainedAdvances, drainedPCM, stats)
        }
    }

    private func pushAdvanceLocked(_ position: Advance) {
        if advCount > 0 {
            let lastIdx = (advHead + advCount - 1) % Self.advanceCapacity
            if let last = pendingAdvances[lastIdx], last.unitSeq == position.unitSeq, last.epoch == position.epoch {
                pendingAdvances[lastIdx] = position
                return
            }
        }
        if advCount < Self.advanceCapacity {
            let writeIdx = (advHead + advCount) % Self.advanceCapacity
            pendingAdvances[writeIdx] = position
            advCount += 1
        } else {
            pendingAdvances[advHead] = position
            advHead = (advHead + 1) % Self.advanceCapacity
            droppedAdvanceCount &+= 1
        }
    }

    private func appendRecordingSilenceLocked(_ count: Int) {
        guard count > 0 else { return }
        let effective = min(count, Self.recordingSampleCapacity)
        let truncatedInput = count - effective
        if effective == Self.recordingSampleCapacity {
            let totalDropped = recCount + truncatedInput
            if totalDropped > 0 { droppedRecordingFrames &+= UInt64(totalDropped) }
            recordingRing?.withUnsafeMutableBytes { raw in
                if let base = raw.baseAddress { memset(base, 0, raw.count) }
            }
            recHead = 0
            recCount = Self.recordingSampleCapacity
            return
        }
        let drop = max(0, recCount + effective - Self.recordingSampleCapacity)
        if drop > 0 {
            droppedRecordingFrames &+= UInt64(drop)
            recHead = (recHead + drop) % Self.recordingSampleCapacity
            recCount -= drop
        }
        let writeStart = (recHead + recCount) % Self.recordingSampleCapacity
        let firstPart = min(effective, Self.recordingSampleCapacity - writeStart)
        let secondPart = effective - firstPart
        recordingRing?.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            memset(base.advanced(by: writeStart * 2), 0, firstPart * 2)
            if secondPart > 0 {
                memset(base, 0, secondPart * 2)
            }
        }
        recCount += effective
    }

    private func appendRecordingBytesLocked(_ srcBase: UnsafeRawPointer, sampleCount: Int) {
        guard sampleCount > 0 else { return }
        let effectiveOffsetSamples = max(0, sampleCount - Self.recordingSampleCapacity)
        let effectiveCount = sampleCount - effectiveOffsetSamples
        let effectivePtr = srcBase.advanced(by: effectiveOffsetSamples * 2)

        let drop = max(0, recCount + effectiveCount - Self.recordingSampleCapacity)
        let totalDropped = effectiveOffsetSamples + drop
        if totalDropped > 0 { droppedRecordingFrames &+= UInt64(totalDropped) }
        if drop > 0 {
            recHead = (recHead + drop) % Self.recordingSampleCapacity
            recCount -= drop
        }
        let writeStart = (recHead + recCount) % Self.recordingSampleCapacity
        let firstPart = min(effectiveCount, Self.recordingSampleCapacity - writeStart)
        let secondPart = effectiveCount - firstPart
        recordingRing?.withUnsafeMutableBytes { raw in
            guard let dstBase = raw.baseAddress else { return }
            memcpy(dstBase.advanced(by: writeStart * 2), effectivePtr, firstPart * 2)
            if secondPart > 0 {
                memcpy(dstBase, effectivePtr.advanced(by: firstPart * 2), secondPart * 2)
            }
        }
        recCount += effectiveCount
    }
}
