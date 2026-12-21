/// Continuous-time estimates for immediate playback, not measured render silence.
public struct PlaybackSupply: Sendable {
    public struct Chunk: Sendable {
        public let arrivalMs: Double
        public let frames: Int
    }

    public let sessionID: String
    public let epoch: UInt64
    public let firstUnit: UInt64
    public let chunks: [Chunk]
    /// Each new high-water mark adds only the stall not already paid at earlier gaps.
    public var gapsMs: [Double] {
        var availableUntil = 0.0
        var gaps: [Double] = []
        for chunk in chunks {
            if chunk.arrivalMs > availableUntil {
                gaps.append(chunk.arrivalMs - availableUntil)
                availableUntil = chunk.arrivalMs
            }
            availableUntil += Double(chunk.frames) / 24
        }
        return gaps
    }
    public var requiredStartMs: Double { gapsMs.reduce(0, +) }

    /// Pass the full ordered timeline (including PCM descriptors). Missing events make
    /// boundaries unknowable; interrupted or unfinished turns yield a nil entry.
    public static func analyze(_ lines: [DuplexTraceLine], droppedEvents: UInt64) -> [PlaybackSupply?]? {
        guard droppedEvents == 0 else { return nil }
        var turns: [PlaybackSupply?] = []
        var first: DuplexDiagnosticEvent?
        var chunks: [Chunk] = []
        func cancel() {
            if first != nil { turns.append(nil) }
            first = nil
            chunks.removeAll()
        }
        for (index, line) in lines.enumerated() {
            guard line.seq == index + 1 else { return nil }
            guard case .event(let event) = line.payload else { continue }
            switch event.kind {
            case .sessionStarted, .sessionEnded, .sessionResumed, .playbackFlushRequested, .playbackFlushed,
                 .interrupted(_, _, _, true), .suspended(_, true):
                cancel()
            case .audioEnqueued(let frames, let final, true):
                guard let session = event.sessionID, !session.isEmpty, frames > 0 else { return nil }
                if let first, first.sessionID != session || first.epoch != event.epoch { cancel() }
                if first == nil { first = event }
                guard let start = first, let unit = start.unitSeq, event.monotonicNs >= start.monotonicNs else { return nil }
                let arrival = Double(event.monotonicNs - start.monotonicNs) / 1_000_000
                guard arrival >= (chunks.last?.arrivalMs ?? 0) else { return nil }
                chunks.append(Chunk(arrivalMs: arrival, frames: frames))
                if final {
                    turns.append(PlaybackSupply(sessionID: session, epoch: event.epoch, firstUnit: unit, chunks: chunks))
                    first = nil
                    chunks = []
                }
            default: continue
            }
        }
        cancel()
        return turns
    }
}
