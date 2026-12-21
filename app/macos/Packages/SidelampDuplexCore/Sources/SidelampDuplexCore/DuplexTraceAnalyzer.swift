import Foundation

// MARK: - Offline Analysis Configuration (Heuristics Only — NOT Runtime Policy)

/// Configurable thresholds used strictly by `DuplexTraceAnalyzer` for offline diagnostics.
/// These are analysis heuristics and never alter live interruption, polling, or sampling policy.
public struct DuplexTraceAnalyzerConfig: Codable, Sendable, Equatable {
    public var slowUnitWallMs: Double
    public var queueWaitLagMs: Double
    public var meterPollStallMs: Double
    public var expectedUnitFrames16k: UInt64
    public var correlationWindowMs: Double

    public static let `default` = DuplexTraceAnalyzerConfig()

    public init(
        slowUnitWallMs: Double = 1000.0,
        queueWaitLagMs: Double = 250.0,
        meterPollStallMs: Double = 250.0,
        expectedUnitFrames16k: UInt64 = 16_000,
        correlationWindowMs: Double = 2000.0
    ) {
        self.slowUnitWallMs = slowUnitWallMs
        self.queueWaitLagMs = queueWaitLagMs
        self.meterPollStallMs = meterPollStallMs
        self.expectedUnitFrames16k = expectedUnitFrames16k
        self.correlationWindowMs = correlationWindowMs
    }
}

// MARK: - Report Schema

public enum TruncationCause: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case duplicateMeterRead
    case freshMeterOverlap
    case unobservableMeter
    case audioDropOrGap
    case audioDuplication
    case processingLag
    case staleOutputDiscarded
    case intentionalOrExternal
    case indeterminate
}

public struct CaptureSampleAnomaly: Codable, Sendable, Equatable {
    public enum Kind: String, Codable, Sendable, Equatable {
        case gap
        case overlap
    }

    public let seq: UInt64
    public let monotonicNs: UInt64
    public let captureGeneration: UInt64?
    public let kind: Kind
    public let expectedStart: UInt64
    public let actualStart: UInt64
    public let deltaFrames: UInt64

    public init(
        seq: UInt64,
        monotonicNs: UInt64,
        captureGeneration: UInt64?,
        kind: Kind,
        expectedStart: UInt64,
        actualStart: UInt64,
        deltaFrames: UInt64
    ) {
        self.seq = seq
        self.monotonicNs = monotonicNs
        self.captureGeneration = captureGeneration
        self.kind = kind
        self.expectedStart = expectedStart
        self.actualStart = actualStart
        self.deltaFrames = deltaFrames
    }
}

public struct LatencyStats: Codable, Sendable, Equatable {
    public let count: Int
    public let minMs: Double
    public let p50Ms: Double
    public let p95Ms: Double
    public let maxMs: Double

    public init?(valuesMs: [Double]) {
        guard !valuesMs.isEmpty else { return nil }
        let sorted = valuesMs.sorted()
        self.count = sorted.count
        self.minMs = sorted.first!
        self.maxMs = sorted.last!
        self.p50Ms = Self.percentile(sorted, 0.50)
        self.p95Ms = Self.percentile(sorted, 0.95)
    }

    private static func percentile(_ sorted: [Double], _ p: Double) -> Double {
        guard sorted.count > 1 else { return sorted[0] }
        let idx = min(sorted.count - 1, max(0, Int((Double(sorted.count - 1) * p).rounded())))
        return sorted[idx]
    }
}

public struct IntegritySummary: Codable, Sendable, Equatable {
    public let sampleAnomalies: [CaptureSampleAnomaly]
    public let captureQueueDiscardedUnits: Int
    public let captureQueueDiscardedByReason: [String: Int]
    public let droppedAdvanceCountDelta: UInt64
    public let droppedRecordingFramesDelta: UInt64
    public let underrunFramesTotal: UInt64
    /// Drain-window heuristic: zero-filled 24 kHz frame deltas observed while the per-epoch active
    /// playback FIFO has uncompleted audio *and* at least one positive `renderAdvanced` has been observed
    /// for that epoch (excluding idle silence prior to the first render advance and trailing silence on
    /// the drain that empties the FIFO). Because `underrunFrames` is only sampled at drain boundaries,
    /// treat this as a drain-window heuristic rather than per-callback exact accounting.
    public let underrunDuringPendingPlayback: UInt64
    public let nonMonotonicEvents: Int
    public let nonMonotonicSeqs: Int
    public let sequenceGaps: Int
    public let manifestCountMismatches: [String]
    public let duplicateRenderAdvances: Int
    public let pcmSliceMismatches: Int
    public let pcmSliceErrors: [String]
    public let pcmCoverageErrors: [String]
    public let metadataErrors: [String]
    public let syntheticSilenceUnits: Int
    public let paddedTailUnits: Int
    public let invalidMachTimebase: Bool
    public let hostTimeOverflowCount: Int
    /// Machine-readable verdict for structural/accounting integrity errors (serialized in JSON).
    public let hasErrors: Bool
    /// Machine-readable strict completeness gate: `true` iff `!hasErrors` and no known losses or unclean close
    /// (`droppedEvents == 0`, `droppedPCMBytes == 0`, `writeErrorCount == 0`, `finalizedCleanly == true`).
    public let strictPassed: Bool
    public let strictFailureReasons: [String]
}

public struct LatencySummary: Codable, Sendable, Equatable {
    public let maxQueueDepth: Int
    public let maxQueueWaitMs: Double?
    public let maxOldestBufferedAgeMs: Double?
    public let queueWaitLagCount: Int
    public let unitPushToDecision: LatencyStats?
    public let unitPushToSpeechPending: LatencyStats?
    public let unitWall: LatencyStats?
    public let slowUnitsOverThreshold: Int
    public let maxMeterPollIntervalMs: Double?
    public let meterPollStallCount: Int
    public let maxCaptureHostToEnqueueMs: Double?
}

public struct UnitPlaybackComparison: Codable, Sendable, Equatable {
    public let epoch: UInt64
    public let unitSeq: UInt64
    public let generatedFrames: UInt64
    public let accepted: Bool
    public let isFinal: Bool
    public let maxRenderedFrames: UInt64
    public let flushedPlayedFrames: UInt64?
    public let maxAckedFrames: UInt64
    public let unrenderedFrames: UInt64
    public let truncatedByFlushOrInterrupt: Bool
    public let missingRenderWithoutCut: Bool
}

public struct MeterTickEvidence: Codable, Sendable, Equatable {
    public let seq: UInt64
    public let monotonicNs: UInt64
    public let you: Double
    public let model: Double
    public let overlap: Bool
    public let overlapTicksAfter: Int
    public let blockSeq: UInt64?
    public let sampleRange: AudioSampleRange?
    public let blocksSinceLastDrain: UInt64?
    public let isFreshBlock: Bool?
    public let meterSource: MeterSampleSource?
    public let captureGeneration: UInt64?
}

public struct AutoBargeInMeterEvidence: Codable, Sendable, Equatable {
    public let tick1: MeterTickEvidence?
    public let tick2: MeterTickEvidence?
    public let sameBlockSeq: Bool?
    public let sameSampleRange: Bool?
    public let tick2IsFresh: Bool?
    public let tick2MeterSource: MeterSampleSource?
}

public struct ActiveUnitSnapshot: Codable, Sendable, Equatable {
    public let epoch: UInt64
    public let unitSeq: UInt64
    public let engineTicket: EngineTicket?
    public let generatedFrames: UInt64
    public let renderedFramesBeforeCut: UInt64
    public let ackedFramesBeforeCut: UInt64
    public let unrenderedFrames: UInt64
}

public struct TruncationJudgment: Codable, Sendable, Equatable {
    public let seq: UInt64
    public let monotonicNs: UInt64
    public let wallTime: Date?
    public let epochBefore: UInt64
    public let epochAfter: UInt64?
    public let unitSeq: UInt64?
    public let reason: AppInterventionReason?
    public let wasInterrupted: Bool?
    public let replayMode: ReplayMode?
    public let droppedSpeechUnits: UInt64?
    public let activeUnitAtCut: ActiveUnitSnapshot?
    /// Reconciled snapshot captured after a subsequent flush/interrupt/ACK completes for this intervention.
    public let activeUnitAfterFlush: ActiveUnitSnapshot?
    public let latestDecisionTrace: DecisionTrace?
    public let meterEvidence: AutoBargeInMeterEvidence?
    public let categories: [TruncationCause]
    public let evidence: [String]
}

public struct DuplexTraceReport: Codable, Sendable, Equatable {
    public let sessionID: String?
    public let provenance: MeasurementProvenance?
    public let executor: String?
    public let finalizedCleanly: Bool?
    public let writeErrorCount: UInt64
    public let droppedEvents: UInt64
    public let droppedPCMBytes: UInt64
    public let suppressedWhileLockedBytes: UInt64
    public let eventCount: Int
    public let pcmSliceCount: Int
    public let hasVisionUnits: Bool
    public let generatedTotalBytes: UInt64
    public let renderedTotalBytes: UInt64
    public let heuristics: DuplexTraceAnalyzerConfig
    public let integrity: IntegritySummary
    public let latency: LatencySummary
    public let generatedVsRendered: [UnitPlaybackComparison]
    public let truncations: [TruncationJudgment]
    public let notes: [String]
}

// MARK: - Analyzer Implementation

public enum DuplexTraceAnalyzer {
    private struct UnitKey: Hashable, Comparable {
        let epoch: UInt64
        let unitSeq: UInt64
        static func < (lhs: UnitKey, rhs: UnitKey) -> Bool {
            lhs.epoch == rhs.epoch ? lhs.unitSeq < rhs.unitSeq : lhs.epoch < rhs.epoch
        }
    }

    private struct MutableUnitPlayback {
        let key: UnitKey
        let firstSeq: UInt64
        let firstMonotonicNs: UInt64
        let wallTime: Date
        var generatedFrames: UInt64
        var accepted: Bool
        var isFinal: Bool
        var maxRenderedFrames: UInt64 = 0
        var flushedPlayedFrames: UInt64?
        var maxAckedFrames: UInt64 = 0
        var wasCutByFlushOrInterrupt: Bool = false
    }

    private struct PendingIntervention {
        let index: Int
        let epoch: UInt64
        let monotonicNs: UInt64
    }

    private struct TaggedEvent {
        let monotonicNs: UInt64
        let seq: UInt64
        let description: String
    }

    public static func analyze(
        lines: [DuplexTraceLine],
        manifest: DuplexTraceManifest? = nil,
        actualFileSizes: [String: UInt64]? = nil,
        config: DuplexTraceAnalyzerConfig = .default
    ) -> DuplexTraceReport {
        var sessionID = manifest?.sessionID
        var provenance = manifest?.provenance
        var executor = manifest?.executor
        var eventCount = 0
        var pcmSliceCount = 0
        var hasVisionUnits = false
        var generatedTotalBytes: UInt64 = 0
        var renderedTotalBytes: UInt64 = 0

        var prevSeq: UInt64?
        var prevEventMonotonicNs: UInt64?
        var nonMonotonicSeqs = 0
        var nonMonotonicEvents = 0
        var sequenceGaps = 0
        var maxObservedSeq: UInt64 = 0
        var lastObservedSeq: UInt64 = 0
        var manifestCountMismatches: [String] = []
        var pcmCoverageErrors: [String] = []
        var slicesByFile: [String: [(offset: UInt64, length: UInt64, seq: UInt64)]] = [:]

        // Capture sample-range tracking scoped strictly per captureGeneration.
        var lastRange: AudioSampleRange?
        var lastCaptureGen: UInt64?
        var sawGeneration = false
        var sampleAnomalies: [CaptureSampleAnomaly] = []
        var discardedUnits = 0
        var discardedByReason: [String: Int] = [:]
        var syntheticSilenceUnits = 0
        var paddedTailUnits = 0

        // Render accounting (accumulate deltas starting at 0; handle resets across graph restarts).
        var prevDroppedAdvance: UInt64 = 0
        var droppedAdvanceDelta: UInt64 = 0
        var prevDroppedRecording: UInt64 = 0
        var droppedRecordingDelta: UInt64 = 0
        var prevUnderrun: UInt64?
        var underrunTotal: UInt64 = 0
        var underrunDuringPendingPlayback: UInt64 = 0
        var duplicateRenderAdvances = 0

        // PCM slice & cross-field metadata validation.
        var pcmSliceErrors: [String] = []
        var metadataErrors: [String] = []
        let expectedSessionID: String? = manifest.map { DuplexTraceCodec.normalizedSessionID($0.sessionID) }
        if let expectedSessionID, expectedSessionID.isEmpty {
            metadataErrors.append("manifest.sessionID is empty")
        }
        var seenNormalizedSessionID: String? = (expectedSessionID?.isEmpty == false) ? expectedSessionID : nil

        func checkSessionID(_ raw: String?, seq: UInt64, kind: String) {
            if let raw {
                let norm = DuplexTraceCodec.normalizedSessionID(raw)
                if norm.isEmpty {
                    metadataErrors.append("seq=\(seq) \(kind) has empty sessionID")
                } else if let expected = expectedSessionID, !expected.isEmpty {
                    if norm != expected {
                        metadataErrors.append("seq=\(seq) \(kind) sessionID=\(raw) mismatches manifest.sessionID=\(manifest?.sessionID ?? "")")
                    }
                } else if let seen = seenNormalizedSessionID, seen != norm {
                    metadataErrors.append("seq=\(seq) \(kind) conflicting sessionID=\(raw) (previous=\(seen))")
                } else {
                    seenNormalizedSessionID = norm
                }
            } else if expectedSessionID != nil {
                metadataErrors.append("seq=\(seq) \(kind) missing sessionID")
            }
        }

        // Mach timebase validation.
        let invalidMachTimebase = manifest.map { $0.machTimebaseDenom == 0 } ?? false
        var hostTimeOverflowCount = 0
        var maxCaptureHostToEnqueueMs: Double?

        // Latency tracking.
        var maxQueueDepth = 0
        var maxQueueWaitMs: Double?
        var maxOldestBufferedAgeMs: Double?
        var queueWaitLagCount = 0
        var pushTimeByKey: [UnitKey: UInt64] = [:]
        var ticketByKey: [UnitKey: EngineTicket] = [:]
        var latestDecisionByUnit: [UnitKey: DecisionTrace] = [:]
        var pushToDecisionMs: [Double] = []
        var pushToPendingMs: [Double] = []
        var unitWallMs: [Double] = []
        var slowUnitsOverThreshold = 0
        var lastPollMeterNs: UInt64?
        var maxMeterPollIntervalMs: Double?
        var meterPollStallCount = 0

        // Correlation histories for attributing causes to truncations.
        var recentDrops: [TaggedEvent] = []
        var recentDuplicates: [TaggedEvent] = []
        var recentLags: [TaggedEvent] = []
        var meterHistory: [(epoch: UInt64, tick: MeterTickEvidence)] = []
        var lastAutoBargeInTrigger: (epoch: UInt64, tick1: MeterTickEvidence?, tick2: MeterTickEvidence)?

        // Playback tracking (per-epoch FIFO matching PlaybackRingBuffer render order).
        var unitsByKey: [UnitKey: MutableUnitPlayback] = [:]
        var playbackFIFOByEpoch: [UInt64: [UnitKey]] = [:]
        var lastRenderedKeyByEpoch: [UInt64: UnitKey] = [:]
        var activeRenderingStartedEpochs: Set<UInt64> = []
        var currentEpochForPlayback: UInt64 = 0
        var latestDecisionTrace: DecisionTrace?

        // Truncations built incrementally and finalized after correlating interrupted/replay.
        struct MutableTruncation {
            let seq: UInt64
            let monotonicNs: UInt64
            let wallTime: Date?
            let epochBefore: UInt64
            var epochAfter: UInt64?
            let unitSeq: UInt64?
            let reason: AppInterventionReason?
            var wasInterrupted: Bool?
            var replayMode: ReplayMode?
            var droppedSpeechUnits: UInt64?
            let activeUnitAtCut: ActiveUnitSnapshot?
            var activeUnitAfterFlush: ActiveUnitSnapshot?
            let latestDecisionTrace: DecisionTrace?
            let meterEvidence: AutoBargeInMeterEvidence?
            var categories: Set<TruncationCause>
            var evidence: [String]
        }
        var truncations: [MutableTruncation] = []
        var pendingIntervention: PendingIntervention?

        let correlationWindowNs = UInt64(max(0, config.correlationWindowMs) * 1_000_000.0)

        func effectiveRendered(_ unit: MutableUnitPlayback) -> UInt64 {
            max(unit.maxRenderedFrames, unit.flushedPlayedFrames ?? 0, unit.maxAckedFrames)
        }

        func evictCompletedUnits(in epoch: UInt64) {
            guard var fifo = playbackFIFOByEpoch[epoch] else { return }
            fifo.removeAll { key in
                guard let unit = unitsByKey[key] else { return true }
                return effectiveRendered(unit) >= unit.generatedFrames
            }
            if fifo.isEmpty {
                playbackFIFOByEpoch.removeValue(forKey: epoch)
                activeRenderingStartedEpochs.remove(epoch)
                lastRenderedKeyByEpoch.removeValue(forKey: epoch)
            } else {
                playbackFIFOByEpoch[epoch] = fifo
                if let last = lastRenderedKeyByEpoch[epoch], !fifo.contains(last) {
                    lastRenderedKeyByEpoch.removeValue(forKey: epoch)
                }
            }
        }

        func isActivelyRendering() -> Bool {
            for epoch in activeRenderingStartedEpochs {
                if let fifo = playbackFIFOByEpoch[epoch], !fifo.isEmpty { return true }
            }
            return false
        }

        func clearPlaybackFIFO(in epoch: UInt64?) {
            if let epoch {
                playbackFIFOByEpoch.removeValue(forKey: epoch)
                activeRenderingStartedEpochs.remove(epoch)
                lastRenderedKeyByEpoch.removeValue(forKey: epoch)
            } else {
                playbackFIFOByEpoch.removeAll()
                activeRenderingStartedEpochs.removeAll()
                lastRenderedKeyByEpoch.removeAll()
            }
        }

        func snapshotUnit(for key: UnitKey) -> ActiveUnitSnapshot? {
            guard let unit = unitsByKey[key], unit.accepted else { return nil }
            let rendered = effectiveRendered(unit)
            let unrendered = unit.generatedFrames > rendered ? unit.generatedFrames - rendered : 0
            return ActiveUnitSnapshot(
                epoch: key.epoch,
                unitSeq: key.unitSeq,
                engineTicket: ticketByKey[key],
                generatedFrames: unit.generatedFrames,
                renderedFramesBeforeCut: rendered,
                ackedFramesBeforeCut: unit.maxAckedFrames,
                unrenderedFrames: unrendered
            )
        }

        func updatePendingInterventionAfterFlush(epoch: UInt64?) {
            guard let pending = pendingIntervention else { return }
            if let epoch, pending.epoch != epoch { return }
            if let cut = truncations[pending.index].activeUnitAtCut {
                truncations[pending.index].activeUnitAfterFlush = snapshotUnit(for: UnitKey(epoch: cut.epoch, unitSeq: cut.unitSeq))
            }
        }

        func observeRenderCounters(
            underrun: UInt64?,
            droppedAdvance: UInt64?,
            droppedRecording: UInt64?,
            seq: UInt64,
            monotonicNs: UInt64
        ) {
            if let u = underrun {
                if let prev = prevUnderrun {
                    let delta = u >= prev ? (u - prev) : u
                    underrunTotal &+= delta
                    if delta > 0, isActivelyRendering() {
                        underrunDuringPendingPlayback &+= delta
                        recentDrops.append(TaggedEvent(
                            monotonicNs: monotonicNs, seq: seq,
                            description: "seq=\(seq) underrunDuringPendingPlayback +\(delta) frames (drain-window heuristic)"
                        ))
                    }
                } else {
                    underrunTotal &+= u
                }
                prevUnderrun = u
            }
            if let da = droppedAdvance {
                let delta = da >= prevDroppedAdvance ? (da - prevDroppedAdvance) : da
                if delta > 0 {
                    droppedAdvanceDelta &+= delta
                    recentDrops.append(TaggedEvent(
                        monotonicNs: monotonicNs, seq: seq,
                        description: "seq=\(seq) droppedAdvanceCount +\(delta)"
                    ))
                }
                prevDroppedAdvance = da
            }
            if let dr = droppedRecording {
                let delta = dr >= prevDroppedRecording ? (dr - prevDroppedRecording) : dr
                if delta > 0 {
                    droppedRecordingDelta &+= delta
                    recentDrops.append(TaggedEvent(
                        monotonicNs: monotonicNs, seq: seq,
                        description: "seq=\(seq) droppedRecordingFrames +\(delta)"
                    ))
                }
                prevDroppedRecording = dr
            }
        }

        func markActiveUnitsTruncated(in epoch: UInt64? = nil) {
            for (key, unit) in unitsByKey where unit.accepted && !unit.wasCutByFlushOrInterrupt {
                if let epoch, key.epoch != epoch { continue }
                if effectiveRendered(unit) < unit.generatedFrames {
                    var updated = unit
                    updated.wasCutByFlushOrInterrupt = true
                    unitsByKey[key] = updated
                }
            }
        }

        func snapshotActiveUnit(epoch preferredEpoch: UInt64? = nil) -> ActiveUnitSnapshot? {
            var candidateEpoch: UInt64?
            if let preferredEpoch {
                evictCompletedUnits(in: preferredEpoch)
                if let fifo = playbackFIFOByEpoch[preferredEpoch], !fifo.isEmpty {
                    candidateEpoch = preferredEpoch
                }
            }
            if candidateEpoch == nil {
                evictCompletedUnits(in: currentEpochForPlayback)
                if let fifo = playbackFIFOByEpoch[currentEpochForPlayback], !fifo.isEmpty {
                    candidateEpoch = currentEpochForPlayback
                }
            }
            if candidateEpoch == nil {
                for epoch in playbackFIFOByEpoch.keys.sorted() {
                    evictCompletedUnits(in: epoch)
                    if let fifo = playbackFIFOByEpoch[epoch], !fifo.isEmpty {
                        candidateEpoch = epoch
                        break
                    }
                }
            }
            guard let epoch = candidateEpoch, let fifo = playbackFIFOByEpoch[epoch], !fifo.isEmpty else { return nil }
            let key: UnitKey
            if let last = lastRenderedKeyByEpoch[epoch], fifo.contains(last) {
                key = last
            } else {
                key = fifo[0]
            }
            guard let snap = snapshotUnit(for: key), snap.unrenderedFrames > 0 else { return nil }
            return snap
        }

        func correlateNearby(into categories: inout Set<TruncationCause>, evidence: inout [String], at monotonicNs: UInt64) {
            let floorNs = monotonicNs >= correlationWindowNs ? monotonicNs - correlationWindowNs : 0
            for item in recentDrops where item.monotonicNs >= floorNs && item.monotonicNs <= monotonicNs {
                categories.insert(.audioDropOrGap)
                if evidence.count < 16 { evidence.append(item.description) }
            }
            for item in recentDuplicates where item.monotonicNs >= floorNs && item.monotonicNs <= monotonicNs {
                categories.insert(.audioDuplication)
                if evidence.count < 16 { evidence.append(item.description) }
            }
            for item in recentLags where item.monotonicNs >= floorNs && item.monotonicNs <= monotonicNs {
                categories.insert(.processingLag)
                if evidence.count < 16 { evidence.append(item.description) }
            }
        }

        for line in lines {
            if let prev = prevSeq {
                if line.seq <= prev {
                    nonMonotonicSeqs += 1
                } else if line.seq != prev &+ 1 {
                    sequenceGaps += 1
                }
            } else if line.seq != 1 {
                sequenceGaps += 1
            }
            prevSeq = line.seq
            maxObservedSeq = max(maxObservedSeq, line.seq)
            lastObservedSeq = line.seq

            switch line.payload {
            case .pcm(let slice):
                pcmSliceCount += 1
                checkSessionID(slice.sessionID, seq: line.seq, kind: "pcm")
                if slice.filename != slice.channel.filename {
                    pcmSliceErrors.append("seq=\(line.seq) pcm filename=\(slice.filename) != canonical \(slice.channel.filename) for channel \(slice.channel.rawValue)")
                }
                if slice.sampleRate != slice.channel.sampleRate {
                    pcmSliceErrors.append("seq=\(line.seq) pcm sampleRate=\(slice.sampleRate) != expected \(slice.channel.sampleRate) for channel \(slice.channel.rawValue)")
                }
                if slice.byteLength % 2 != 0 {
                    pcmSliceErrors.append("seq=\(line.seq) pcm byteLength=\(slice.byteLength) is not even (pcm_s16le)")
                }
                let (expectedSliceBytes, sliceMulOverflow) = slice.frameCount.multipliedReportingOverflow(by: 2)
                if sliceMulOverflow || slice.byteLength != expectedSliceBytes {
                    pcmSliceErrors.append("seq=\(line.seq) pcm byteLength=\(slice.byteLength) != frameCount(\(slice.frameCount))*2")
                }
                if config.expectedUnitFrames16k > 0, slice.channel == .userInput16k {
                    let userTrackSemantics = manifest?.tracks.first(where: { $0.channel == .userInput16k })?.semantics
                        ?? DiagnosticAudioChannel.userInput16k.defaultSemantics
                    if userTrackSemantics == DiagnosticAudioChannel.userInput16k.defaultSemantics,
                       slice.frameCount != config.expectedUnitFrames16k {
                        pcmSliceErrors.append("seq=\(line.seq) userInput16k frameCount=\(slice.frameCount) != expectedUnitFrames16k=\(config.expectedUnitFrames16k)")
                    }
                }
                slicesByFile[slice.filename, default: []].append((slice.byteOffset, slice.byteLength, line.seq))
                if slice.channel == .generated24k { generatedTotalBytes &+= slice.byteLength }
                if slice.channel == .rendered24k { renderedTotalBytes &+= slice.byteLength }
                if let sizes = actualFileSizes {
                    guard let fileSize = sizes[slice.filename] else {
                        pcmSliceErrors.append("seq=\(line.seq) references missing file \(slice.filename)")
                        continue
                    }
                    if slice.byteOffset > fileSize || slice.byteLength > fileSize - slice.byteOffset {
                        pcmSliceErrors.append(
                            "seq=\(line.seq) slice [\(slice.byteOffset), +\(slice.byteLength)) exceeds \(slice.filename) size \(fileSize)"
                        )
                    }
                }

            case .event(let event):
                eventCount += 1
                checkSessionID(event.sessionID, seq: line.seq, kind: "event")
                if sessionID == nil { sessionID = event.sessionID }
                if provenance == nil { provenance = event.provenance }
                if let prevNs = prevEventMonotonicNs, event.monotonicNs < prevNs { nonMonotonicEvents += 1 }
                prevEventMonotonicNs = event.monotonicNs
                if let seq = event.unitSeq, let ticket = event.engineTicket {
                    ticketByKey[UnitKey(epoch: event.epoch, unitSeq: seq)] = ticket
                }

                switch event.kind {
                case .runtimeProfile(let exec, _, _):
                    if executor == nil { executor = exec }

                case .sessionStarted, .sessionReady:
                    lastRange = nil
                    lastCaptureGen = nil
                    sawGeneration = false
                    clearPlaybackFIFO(in: nil)

                case .sessionResumed:
                    // Pause/resume constructs a fresh AudioEngineGraph resetting sampleRange and ring counters to 0.
                    lastRange = nil
                    if !sawGeneration { lastCaptureGen = nil }
                    lastPollMeterNs = nil
                    prevDroppedAdvance = 0
                    prevDroppedRecording = 0
                    prevUnderrun = nil
                    clearPlaybackFIFO(in: nil)

                case .sessionEnded:
                    clearPlaybackFIFO(in: nil)
                    lastPollMeterNs = nil

                case .captureUnitEnqueued(let meta, let queueDepthAfter, let hasImage):
                    if hasImage { hasVisionUnits = true }
                    maxQueueDepth = max(maxQueueDepth, queueDepthAfter)
                    if meta.isSyntheticSilence { syntheticSilenceUnits += 1 }
                    if meta.paddedFrames > 0 { paddedTailUnits += 1 }
                    if let oldestNs = meta.oldestBufferedAgeNs {
                        let ms = Double(oldestNs) / 1_000_000.0
                        maxOldestBufferedAgeMs = max(maxOldestBufferedAgeMs ?? 0, ms)
                    }
                    if queueDepthAfter >= 2 {
                        recentLags.append(TaggedEvent(
                            monotonicNs: event.monotonicNs, seq: line.seq,
                            description: "seq=\(line.seq) captureQueueDepth=\(queueDepthAfter)"
                        ))
                    }
                    if let hostTime = meta.audioTimeHostTime, let m = manifest, m.machTimebaseDenom > 0 {
                        if let hostNs = DuplexTraceCodec.machHostTimeToNanoseconds(hostTime, numer: m.machTimebaseNumer, denom: m.machTimebaseDenom) {
                            if event.monotonicNs >= hostNs {
                                let deltaMs = Double(event.monotonicNs - hostNs) / 1_000_000.0
                                maxCaptureHostToEnqueueMs = max(maxCaptureHostToEnqueueMs ?? 0, deltaMs)
                            }
                        } else {
                            hostTimeOverflowCount += 1
                        }
                    }
                    if !meta.isSyntheticSilence, let range = meta.sampleRange {
                        if range.end < range.start || range.count != meta.realFrames {
                            metadataErrors.append("seq=\(line.seq) captureUnitEnqueued sampleRange [\(range.start), \(range.end)) count=\(range.count) != realFrames=\(meta.realFrames)")
                        }
                        let gen = meta.captureGeneration
                        if gen != nil { sawGeneration = true }
                        if sawGeneration && gen != lastCaptureGen {
                            lastCaptureGen = gen
                            lastRange = range
                        } else if let prev = lastRange {
                            if range.start > prev.end {
                                let missing = range.start - prev.end
                                sampleAnomalies.append(CaptureSampleAnomaly(
                                    seq: line.seq, monotonicNs: event.monotonicNs, captureGeneration: gen,
                                    kind: .gap, expectedStart: prev.end, actualStart: range.start, deltaFrames: missing
                                ))
                                recentDrops.append(TaggedEvent(
                                    monotonicNs: event.monotonicNs, seq: line.seq,
                                    description: "seq=\(line.seq) capture sample gap [\(prev.end), \(range.start)) (\(missing) frames)"
                                ))
                            } else if range.start < prev.end {
                                let overlap = prev.end - range.start
                                sampleAnomalies.append(CaptureSampleAnomaly(
                                    seq: line.seq, monotonicNs: event.monotonicNs, captureGeneration: gen,
                                    kind: .overlap, expectedStart: prev.end, actualStart: range.start, deltaFrames: overlap
                                ))
                                recentDuplicates.append(TaggedEvent(
                                    monotonicNs: event.monotonicNs, seq: line.seq,
                                    description: "seq=\(line.seq) capture sample overlap expected=\(prev.end) actual=\(range.start) (\(overlap) frames)"
                                ))
                            }
                            lastRange = range
                        } else {
                            lastCaptureGen = gen
                            lastRange = range
                        }
                    }

                case .captureQueueDiscarded(let dropped, let ranges, let reason):
                    discardedUnits += dropped
                    discardedByReason[reason, default: 0] += dropped
                    if reason == "capture_backlog_overflow" {
                        recentDrops.append(TaggedEvent(
                            monotonicNs: event.monotonicNs, seq: line.seq,
                            description: "seq=\(line.seq) captureQueueDiscarded reason=\(reason) units=\(dropped) ranges=\(ranges.count)"
                        ))
                    } else if dropped > 0 {
                        recentDrops.append(TaggedEvent(
                            monotonicNs: event.monotonicNs, seq: line.seq,
                            description: "seq=\(line.seq) captureQueueDiscarded reason=\(reason) units=\(dropped)"
                        ))
                    }

                case .unitPushed(let meta, _, let queueDepthAfter, let isDirectUnit):
                    maxQueueDepth = max(maxQueueDepth, queueDepthAfter)
                    if let meta, !isDirectUnit {
                        if !meta.isSyntheticSilence, let range = meta.sampleRange,
                           range.end < range.start || range.count != meta.realFrames {
                            metadataErrors.append("seq=\(line.seq) unitPushed sampleRange [\(range.start), \(range.end)) count=\(range.count) != realFrames=\(meta.realFrames)")
                        }
                        if config.expectedUnitFrames16k > 0 {
                            let (totalFrames, overflow) = meta.realFrames.addingReportingOverflow(meta.paddedFrames)
                            if overflow || totalFrames != config.expectedUnitFrames16k {
                                metadataErrors.append("seq=\(line.seq) unitPushed realFrames(\(meta.realFrames))+paddedFrames(\(meta.paddedFrames)) != expectedUnitFrames16k=\(config.expectedUnitFrames16k)")
                            }
                        }
                    }
                    if meta?.isSyntheticSilence == true { syntheticSilenceUnits += 1 }
                    if let seq = event.unitSeq {
                        pushTimeByKey[UnitKey(epoch: event.epoch, unitSeq: seq)] = event.monotonicNs
                    }
                    if let enqNs = meta?.enqueuedMonotonicNs {
                        let waitNs = event.monotonicNs >= enqNs ? event.monotonicNs - enqNs : 0
                        let waitMs = Double(waitNs) / 1_000_000.0
                        maxQueueWaitMs = max(maxQueueWaitMs ?? 0, waitMs)
                        if waitMs >= config.queueWaitLagMs {
                            queueWaitLagCount += 1
                            recentLags.append(TaggedEvent(
                                monotonicNs: event.monotonicNs, seq: line.seq,
                                description: "seq=\(line.seq) unit=\(event.unitSeq ?? 0) queueWaitMs=\(String(format: "%.1f", waitMs))"
                            ))
                        }
                    }
                    if let oldestNs = meta?.oldestBufferedAgeNs {
                        let ms = Double(oldestNs) / 1_000_000.0
                        maxOldestBufferedAgeMs = max(maxOldestBufferedAgeMs ?? 0, ms)
                    }

                case .speechPending(_, true):
                    if let seq = event.unitSeq, let pushNs = pushTimeByKey[UnitKey(epoch: event.epoch, unitSeq: seq)],
                       event.monotonicNs >= pushNs {
                        pushToPendingMs.append(Double(event.monotonicNs - pushNs) / 1_000_000.0)
                    }

                case .speechPending(_, false):
                    break

                case .decision(_, let trace, let accepted, _):
                    if let trace {
                        latestDecisionTrace = trace
                        if let seq = event.unitSeq {
                            latestDecisionByUnit[UnitKey(epoch: event.epoch, unitSeq: seq)] = trace
                        }
                    }
                    if accepted, let seq = event.unitSeq,
                       let pushNs = pushTimeByKey[UnitKey(epoch: event.epoch, unitSeq: seq)],
                       event.monotonicNs >= pushNs {
                        let deltaMs = Double(event.monotonicNs - pushNs) / 1_000_000.0
                        pushToDecisionMs.append(deltaMs)
                        if deltaMs >= config.slowUnitWallMs {
                            recentLags.append(TaggedEvent(
                                monotonicNs: event.monotonicNs, seq: line.seq,
                                description: "seq=\(line.seq) unit=\(seq) pushToDecisionMs=\(String(format: "%.1f", deltaMs))"
                            ))
                        }
                    }

                case .unitStages:
                    break

                case .unitMetrics(let metrics):
                    if metrics.encodedVision { hasVisionUnits = true }
                    if let wall = metrics.msUnitWall {
                        unitWallMs.append(wall)
                        if wall >= config.slowUnitWallMs {
                            slowUnitsOverThreshold += 1
                            recentLags.append(TaggedEvent(
                                monotonicNs: event.monotonicNs, seq: line.seq,
                                description: "seq=\(line.seq) unit=\(event.unitSeq ?? 0) msUnitWall=\(String(format: "%.1f", wall))"
                            ))
                        }
                    }

                case .meterSample(let sample, let obs, let overlapTicksAfter, let triggered):
                    if let obs {
                        observeRenderCounters(
                            underrun: obs.underrunFrames,
                            droppedAdvance: obs.droppedAdvanceCount,
                            droppedRecording: obs.droppedRecordingFrames,
                            seq: line.seq,
                            monotonicNs: event.monotonicNs
                        )
                        if obs.meterSource == .poll {
                            if let prevPoll = lastPollMeterNs, event.monotonicNs >= prevPoll {
                                let intervalMs = Double(event.monotonicNs - prevPoll) / 1_000_000.0
                                maxMeterPollIntervalMs = max(maxMeterPollIntervalMs ?? 0, intervalMs)
                                if intervalMs >= config.meterPollStallMs {
                                    meterPollStallCount += 1
                                    recentLags.append(TaggedEvent(
                                        monotonicNs: event.monotonicNs, seq: line.seq,
                                        description: "seq=\(line.seq) meterPollIntervalMs=\(String(format: "%.1f", intervalMs))"
                                    ))
                                }
                            }
                            lastPollMeterNs = event.monotonicNs
                        }
                    } else {
                        if let prevPoll = lastPollMeterNs, event.monotonicNs >= prevPoll {
                            let intervalMs = Double(event.monotonicNs - prevPoll) / 1_000_000.0
                            maxMeterPollIntervalMs = max(maxMeterPollIntervalMs ?? 0, intervalMs)
                        }
                        lastPollMeterNs = event.monotonicNs
                    }
                    let tick = MeterTickEvidence(
                        seq: line.seq,
                        monotonicNs: event.monotonicNs,
                        you: sample.you,
                        model: sample.model,
                        overlap: sample.overlap,
                        overlapTicksAfter: overlapTicksAfter,
                        blockSeq: obs?.blockSeq,
                        sampleRange: obs?.sampleRange,
                        blocksSinceLastDrain: obs?.blocksSinceLastDrain,
                        isFreshBlock: obs?.isFreshBlock,
                        meterSource: obs?.meterSource,
                        captureGeneration: obs?.captureGeneration
                    )
                    if triggered {
                        let prevTick = meterHistory.last(where: { $0.epoch == event.epoch && $0.tick.overlapTicksAfter == 1 })?.tick
                        lastAutoBargeInTrigger = (event.epoch, prevTick, tick)
                    }
                    meterHistory.append((event.epoch, tick))
                    if meterHistory.count > 16 { meterHistory.removeFirst() }

                case .audioEnqueued(let frameCount, let isFinal, let accepted):
                    if let seq = event.unitSeq {
                        let key = UnitKey(epoch: event.epoch, unitSeq: seq)
                        if var existing = unitsByKey[key] {
                            existing.generatedFrames &+= UInt64(max(0, frameCount))
                            existing.accepted = existing.accepted || accepted
                            existing.isFinal = existing.isFinal || isFinal
                            unitsByKey[key] = existing
                        } else {
                            unitsByKey[key] = MutableUnitPlayback(
                                key: key,
                                firstSeq: line.seq,
                                firstMonotonicNs: event.monotonicNs,
                                wallTime: event.wallTime,
                                generatedFrames: UInt64(max(0, frameCount)),
                                accepted: accepted,
                                isFinal: isFinal
                            )
                        }
                        if accepted, frameCount > 0 {
                            currentEpochForPlayback = max(currentEpochForPlayback, event.epoch)
                            var fifo = playbackFIFOByEpoch[event.epoch] ?? []
                            if !fifo.contains(key) {
                                fifo.append(key)
                                playbackFIFOByEpoch[event.epoch] = fifo
                            }
                        }
                    }

                case .renderAdvanced(let playedFrames, let render, let accepted, let ignoredReason):
                    var startedEpochOnThisAdvance: UInt64?
                    if accepted, let seq = event.unitSeq {
                        let key = UnitKey(epoch: event.epoch, unitSeq: seq)
                        if var unit = unitsByKey[key] {
                            unit.maxRenderedFrames = max(unit.maxRenderedFrames, playedFrames)
                            if effectiveRendered(unit) >= unit.generatedFrames {
                                unit.wasCutByFlushOrInterrupt = false
                            }
                            unitsByKey[key] = unit
                            if unit.accepted {
                                if playedFrames > 0 { lastRenderedKeyByEpoch[event.epoch] = key }
                                evictCompletedUnits(in: event.epoch)
                                if playedFrames > 0, let fifo = playbackFIFOByEpoch[event.epoch], !fifo.isEmpty,
                                   !activeRenderingStartedEpochs.contains(event.epoch) {
                                    startedEpochOnThisAdvance = event.epoch
                                }
                            }
                        }
                        updatePendingInterventionAfterFlush(epoch: event.epoch)
                    } else if !accepted, ignoredReason == "non_monotonic", render?.fromFlush != true {
                        duplicateRenderAdvances += 1
                        recentDuplicates.append(TaggedEvent(
                            monotonicNs: event.monotonicNs, seq: line.seq,
                            description: "seq=\(line.seq) non-monotonic renderAdvanced unit=\(event.unitSeq ?? 0) frames=\(playedFrames)"
                        ))
                    }
                    if let render {
                        observeRenderCounters(
                            underrun: render.underrunFrames,
                            droppedAdvance: render.droppedAdvanceCount,
                            droppedRecording: render.droppedRecordingFrames,
                            seq: line.seq,
                            monotonicNs: event.monotonicNs
                        )
                    }
                    if let started = startedEpochOnThisAdvance, let fifo = playbackFIFOByEpoch[started], !fifo.isEmpty {
                        activeRenderingStartedEpochs.insert(started)
                    }

                case .playbackFlushRequested:
                    break

                case .playbackFlushed(let finalUnitSeq, let finalEpoch, let finalPlayedFrames, let render):
                    if let u = finalUnitSeq, let e = finalEpoch, let f = finalPlayedFrames {
                        let key = UnitKey(epoch: e, unitSeq: u)
                        if var unit = unitsByKey[key] {
                            unit.flushedPlayedFrames = f
                            unit.maxRenderedFrames = max(unit.maxRenderedFrames, f)
                            if effectiveRendered(unit) >= unit.generatedFrames {
                                unit.wasCutByFlushOrInterrupt = false
                            }
                            unitsByKey[key] = unit
                        }
                        evictCompletedUnits(in: e)
                    }
                    updatePendingInterventionAfterFlush(epoch: finalEpoch)
                    clearPlaybackFIFO(in: finalEpoch)
                    if let render {
                        observeRenderCounters(
                            underrun: render.underrunFrames,
                            droppedAdvance: render.droppedAdvanceCount,
                            droppedRecording: render.droppedRecordingFrames,
                            seq: line.seq,
                            monotonicNs: event.monotonicNs
                        )
                    }
                    markActiveUnitsTruncated(in: finalEpoch)

                case .playbackFlushNoOp, .playbackAckSent:
                    break

                case .playbackAcked(let playedFrames, _, true, _):
                    if let seq = event.unitSeq {
                        let key = UnitKey(epoch: event.epoch, unitSeq: seq)
                        if var unit = unitsByKey[key] {
                            unit.maxAckedFrames = max(unit.maxAckedFrames, playedFrames)
                            if effectiveRendered(unit) >= unit.generatedFrames {
                                unit.wasCutByFlushOrInterrupt = false
                            }
                            unitsByKey[key] = unit
                            if unit.accepted {
                                evictCompletedUnits(in: event.epoch)
                            }
                        }
                        updatePendingInterventionAfterFlush(epoch: event.epoch)
                    }

                case .playbackAcked(_, _, false, _):
                    break

                case .appIntervention(let reason):
                    if reason == .sessionEnd {
                        markActiveUnitsTruncated(in: nil)
                        clearPlaybackFIFO(in: nil)
                        break
                    }
                    var categories: Set<TruncationCause> = []
                    var evidence: [String] = ["seq=\(line.seq) epoch=\(event.epoch) intervention=\(reason)"]
                    var meterEv: AutoBargeInMeterEvidence?

                    switch reason {
                    case .autoBargeInOverlap:
                        if let trig = lastAutoBargeInTrigger, trig.epoch == event.epoch {
                            let t1 = trig.tick1
                            let t2 = trig.tick2
                            let sameBlock: Bool? = if let b1 = t1?.blockSeq, let b2 = t2.blockSeq, b1 != 0, b2 != 0 {
                                b1 == b2
                            } else { nil }
                            let sameRange: Bool? = if let r1 = t1?.sampleRange, let r2 = t2.sampleRange {
                                r1 == r2
                            } else { nil }
                            meterEv = AutoBargeInMeterEvidence(
                                tick1: t1,
                                tick2: t2,
                                sameBlockSeq: sameBlock,
                                sameSampleRange: sameRange,
                                tick2IsFresh: t2.isFreshBlock,
                                tick2MeterSource: t2.meterSource
                            )
                            if t2.meterSource == .playbackFlush {
                                categories.insert(.duplicateMeterRead)
                                evidence.append("seq=\(t2.seq) tick2 came from playbackFlush (stale/non-fresh meter)")
                            } else if t1?.blockSeq == nil || t2.blockSeq == nil || t1?.blockSeq == 0 || t2.blockSeq == 0 {
                                categories.insert(.unobservableMeter)
                                evidence.append("meter observation missing or sentinel blockSeq=0")
                            } else if t2.isFreshBlock == false || sameBlock == true {
                                categories.insert(.duplicateMeterRead)
                                evidence.append("seq=\(t2.seq) blockSeq=\(t2.blockSeq ?? 0) repeated tick1 seq=\(t1?.seq ?? 0) blocksSinceLastDrain=\(t2.blocksSinceLastDrain ?? 0)")
                            } else {
                                categories.insert(.freshMeterOverlap)
                                evidence.append("seq=\(t2.seq) blockSeq=\(t2.blockSeq ?? 0) fresh vs tick1 seq=\(t1?.seq ?? 0) blockSeq=\(t1?.blockSeq ?? 0)")
                            }
                            lastAutoBargeInTrigger = nil
                        } else {
                            categories.insert(.unobservableMeter)
                            evidence.append("autoBargeInOverlap without matching triggering meterSample")
                        }
                    case .manualInterrupt, .userInputPreempt, .manualForceListen, .routePrivateToPublic, .pause, .captureInterrupted:
                        categories.insert(.intentionalOrExternal)
                        if case .pause = reason { lastPollMeterNs = nil }
                    case .captureBacklog:
                        categories.insert(.processingLag)
                        categories.insert(.audioDropOrGap)
                        lastPollMeterNs = nil
                    case .replyTimeout:
                        categories.insert(.processingLag)
                        lastPollMeterNs = nil
                    case .sessionEnd:
                        break
                    }

                    correlateNearby(into: &categories, evidence: &evidence, at: event.monotonicNs)
                    if categories == [.unobservableMeter] || categories.isEmpty {
                        categories.insert(.indeterminate)
                    }
                    let active = snapshotActiveUnit(epoch: event.epoch)
                    let trace = active.flatMap { latestDecisionByUnit[UnitKey(epoch: $0.epoch, unitSeq: $0.unitSeq)] } ?? latestDecisionTrace
                    let idx = truncations.count
                    truncations.append(MutableTruncation(
                        seq: line.seq,
                        monotonicNs: event.monotonicNs,
                        wallTime: event.wallTime,
                        epochBefore: event.epoch,
                        epochAfter: nil,
                        unitSeq: event.unitSeq ?? active?.unitSeq,
                        reason: reason,
                        wasInterrupted: nil,
                        replayMode: nil,
                        droppedSpeechUnits: nil,
                        activeUnitAtCut: active,
                        activeUnitAfterFlush: nil,
                        latestDecisionTrace: trace,
                        meterEvidence: meterEv,
                        categories: categories,
                        evidence: evidence
                    ))
                    pendingIntervention = PendingIntervention(index: idx, epoch: event.epoch, monotonicNs: event.monotonicNs)
                    markActiveUnitsTruncated(in: event.epoch)

                case .forceListenChanged:
                    break

                case .interrupted(let prevEpoch, let newEpoch, let trace, true):
                    currentEpochForPlayback = max(currentEpochForPlayback, newEpoch)
                    let activeForUnmatched = snapshotActiveUnit(epoch: prevEpoch)
                    markActiveUnitsTruncated(in: prevEpoch)
                    updatePendingInterventionAfterFlush(epoch: prevEpoch)
                    clearPlaybackFIFO(in: prevEpoch)
                    if let pending = pendingIntervention, pending.epoch == prevEpoch,
                       truncations[pending.index].epochAfter == nil {
                        truncations[pending.index].epochAfter = newEpoch
                        truncations[pending.index].wasInterrupted = trace?.interrupted ?? true
                        truncations[pending.index].replayMode = trace?.replay?.mode
                        truncations[pending.index].droppedSpeechUnits = trace?.replay?.droppedSpeechUnits
                        pendingIntervention = nil
                    } else {
                        var categories: Set<TruncationCause> = [.indeterminate]
                        var evidence = ["seq=\(line.seq) accepted interrupt \(prevEpoch)->\(newEpoch) without preceding appIntervention"]
                        correlateNearby(into: &categories, evidence: &evidence, at: event.monotonicNs)
                        truncations.append(MutableTruncation(
                            seq: line.seq,
                            monotonicNs: event.monotonicNs,
                            wallTime: event.wallTime,
                            epochBefore: prevEpoch,
                            epochAfter: newEpoch,
                            unitSeq: activeForUnmatched?.unitSeq,
                            reason: nil,
                            wasInterrupted: trace?.interrupted ?? true,
                            replayMode: trace?.replay?.mode,
                            droppedSpeechUnits: trace?.replay?.droppedSpeechUnits,
                            activeUnitAtCut: activeForUnmatched,
                            activeUnitAfterFlush: nil,
                            latestDecisionTrace: latestDecisionTrace,
                            meterEvidence: nil,
                            categories: categories,
                            evidence: evidence
                        ))
                    }

                case .interrupted(_, _, _, false):
                    break

                case .suspended(let trace, true):
                    lastPollMeterNs = nil
                    markActiveUnitsTruncated(in: nil)
                    updatePendingInterventionAfterFlush(epoch: nil)
                    clearPlaybackFIFO(in: nil)
                    if let pending = pendingIntervention, truncations[pending.index].replayMode == nil {
                        truncations[pending.index].wasInterrupted = trace?.interrupted
                        truncations[pending.index].replayMode = trace?.replay?.mode
                        truncations[pending.index].droppedSpeechUnits = trace?.replay?.droppedSpeechUnits
                        pendingIntervention = nil
                    }

                case .suspended(_, false):
                    break

                case .staleOutputDiscarded(let outputEpoch, let currentEpoch, _, let outcome, let outputAudioFrames, let trace, _, _, _):
                    if outputAudioFrames > 0 {
                        var categories: Set<TruncationCause> = [.staleOutputDiscarded]
                        var evidence = [
                            "seq=\(line.seq) staleOutputDiscarded unit=\(event.unitSeq ?? 0) epoch \(outputEpoch)->\(currentEpoch) outcome=\(outcome.rawValue) frames=\(outputAudioFrames)"
                        ]
                        if let u = event.unitSeq, let pushNs = pushTimeByKey[UnitKey(epoch: outputEpoch, unitSeq: u)],
                           event.monotonicNs >= pushNs {
                            let ms = Double(event.monotonicNs - pushNs) / 1_000_000.0
                            if ms >= config.slowUnitWallMs {
                                categories.insert(.processingLag)
                                evidence.append("pushToDiscardMs=\(String(format: "%.1f", ms))")
                            }
                        }
                        truncations.append(MutableTruncation(
                            seq: line.seq,
                            monotonicNs: event.monotonicNs,
                            wallTime: event.wallTime,
                            epochBefore: outputEpoch,
                            epochAfter: currentEpoch,
                            unitSeq: event.unitSeq,
                            reason: nil,
                            wasInterrupted: true,
                            replayMode: nil,
                            droppedSpeechUnits: nil,
                            activeUnitAtCut: nil,
                            activeUnitAfterFlush: nil,
                            latestDecisionTrace: trace,
                            meterEvidence: nil,
                            categories: categories,
                            evidence: evidence
                        ))
                    }

                case .controlCompleted, .toolCallReceived, .toolCallSettled, .textAcked:
                    break
                }
            }
        }

        // Validate manifest track metadata, counts, lastSeq, per-track sliceCount, disk sizes, and contiguous PCM coverage.
        if let manifest {
            var seenTrackChannels: Set<DiagnosticAudioChannel> = []
            for track in manifest.tracks {
                if !seenTrackChannels.insert(track.channel).inserted {
                    metadataErrors.append("manifest duplicate track for channel \(track.channel.rawValue)")
                }
                if track.filename != track.channel.filename {
                    pcmSliceErrors.append("manifest track \(track.channel.rawValue) filename=\(track.filename) != canonical \(track.channel.filename)")
                }
                if track.sampleRate != track.channel.sampleRate {
                    pcmSliceErrors.append("manifest track \(track.channel.rawValue) sampleRate=\(track.sampleRate) != expected \(track.channel.sampleRate)")
                }
                if track.channels != 1 {
                    pcmSliceErrors.append("manifest track \(track.channel.rawValue) channels=\(track.channels) != 1")
                }
                if track.format != "pcm_s16le" {
                    pcmSliceErrors.append("manifest track \(track.channel.rawValue) format=\(track.format) != pcm_s16le")
                }
                if track.byteCount % 2 != 0 {
                    pcmSliceErrors.append("manifest track \(track.channel.rawValue) byteCount=\(track.byteCount) is not even (pcm_s16le)")
                }
                let (expectedTrackBytes, trackMulOverflow) = track.frameCount.multipliedReportingOverflow(by: 2)
                if trackMulOverflow || track.byteCount != expectedTrackBytes {
                    pcmSliceErrors.append("manifest track \(track.channel.rawValue) byteCount=\(track.byteCount) != frameCount(\(track.frameCount))*2")
                }
            }
            if manifest.finalizedCleanly {
                if UInt64(eventCount) != manifest.eventCount {
                    manifestCountMismatches.append("eventCount observed=\(eventCount) != manifest=\(manifest.eventCount)")
                }
                if UInt64(pcmSliceCount) != manifest.pcmSliceCount {
                    manifestCountMismatches.append("pcmSliceCount observed=\(pcmSliceCount) != manifest=\(manifest.pcmSliceCount)")
                }
                if maxObservedSeq != manifest.lastSeq || lastObservedSeq != manifest.lastSeq {
                    manifestCountMismatches.append("lastSeq observed=\(lastObservedSeq) (max=\(maxObservedSeq)) != manifest=\(manifest.lastSeq)")
                }
                if manifest.lastSeq == 0, !lines.isEmpty {
                    manifestCountMismatches.append("manifest lastSeq=0 but events.jsonl has \(lines.count) line(s)")
                }
                for track in manifest.tracks {
                    let observedSlices = UInt64((slicesByFile[track.filename] ?? []).count)
                    if observedSlices != track.sliceCount {
                        manifestCountMismatches.append("track \(track.filename) sliceCount observed=\(observedSlices) != manifest=\(track.sliceCount)")
                    }
                }
            }
            if let sizes = actualFileSizes {
                for track in manifest.tracks {
                    if track.byteCount > 0 {
                        guard let actual = sizes[track.filename] else {
                            pcmSliceErrors.append("manifest track \(track.filename) (\(track.byteCount) bytes) missing on disk")
                            continue
                        }
                        if actual != track.byteCount {
                            pcmSliceErrors.append("manifest track \(track.filename) byteCount=\(track.byteCount) != disk size=\(actual)")
                        }
                    } else if let actual = sizes[track.filename], actual != 0 {
                        pcmSliceErrors.append("manifest zero-byte track \(track.filename) has non-zero disk size=\(actual)")
                    }
                }
                if manifest.finalizedCleanly && manifest.writeErrorCount == 0 {
                    var checkedFiles = Set(manifest.tracks.map(\.filename))
                    for channel in DiagnosticAudioChannel.allCases { checkedFiles.insert(channel.filename) }
                    for filename in checkedFiles.sorted() {
                        let actualSize = sizes[filename] ?? 0
                        let rawSlices = slicesByFile[filename] ?? []
                        guard actualSize > 0 || !rawSlices.isEmpty else { continue }
                        // Recorder appends each track in JSONL order. Sorting by offset
                        // would hide swapped slices that replay the wrong unit's audio.
                        var cursor: UInt64 = 0
                        for s in rawSlices {
                            if s.offset > cursor {
                                pcmCoverageErrors.append("\(filename) uncovered gap [\(cursor), \(s.offset)) before seq=\(s.seq)")
                                cursor = s.offset
                            } else if s.offset < cursor {
                                pcmCoverageErrors.append("\(filename) overlapping slice seq=\(s.seq) [\(s.offset), +\(s.length)) while cursor=\(cursor)")
                            }
                            let (end, overflow) = s.offset.addingReportingOverflow(s.length)
                            if overflow {
                                pcmCoverageErrors.append("\(filename) slice seq=\(s.seq) offset+length overflow")
                                cursor = UInt64.max
                                break
                            }
                            if end > cursor { cursor = end }
                        }
                        if cursor < actualSize {
                            pcmCoverageErrors.append("\(filename) uncovered trailing bytes [\(cursor), \(actualSize))")
                        } else if cursor > actualSize {
                            pcmCoverageErrors.append("\(filename) slice coverage end \(cursor) exceeds disk size \(actualSize)")
                        }
                    }
                }
            }
        }

        let comparisons: [UnitPlaybackComparison] = unitsByKey.values
            .sorted { $0.key < $1.key }
            .map { unit in
                let reconciledRendered = effectiveRendered(unit)
                let unrendered = unit.generatedFrames > reconciledRendered ? unit.generatedFrames - reconciledRendered : 0
                let truncated = unit.wasCutByFlushOrInterrupt && unrendered > 0
                let missing = unit.accepted && unrendered > 0 && !truncated
                if missing {
                    truncations.append(MutableTruncation(
                        seq: unit.firstSeq,
                        monotonicNs: unit.firstMonotonicNs,
                        wallTime: unit.wallTime,
                        epochBefore: unit.key.epoch,
                        epochAfter: nil,
                        unitSeq: unit.key.unitSeq,
                        reason: nil,
                        wasInterrupted: false,
                        replayMode: nil,
                        droppedSpeechUnits: nil,
                        activeUnitAtCut: ActiveUnitSnapshot(
                            epoch: unit.key.epoch,
                            unitSeq: unit.key.unitSeq,
                            engineTicket: ticketByKey[unit.key],
                            generatedFrames: unit.generatedFrames,
                            renderedFramesBeforeCut: reconciledRendered,
                            ackedFramesBeforeCut: unit.maxAckedFrames,
                            unrenderedFrames: unrendered
                        ),
                        activeUnitAfterFlush: nil,
                        latestDecisionTrace: latestDecisionByUnit[unit.key],
                        meterEvidence: nil,
                        categories: [.audioDropOrGap],
                        evidence: [
                            "seq=\(unit.firstSeq) unit=\(unit.key.unitSeq) epoch=\(unit.key.epoch) generated=\(unit.generatedFrames) rendered=\(unit.maxRenderedFrames) without flush/interrupt"
                        ]
                    ))
                }
                return UnitPlaybackComparison(
                    epoch: unit.key.epoch,
                    unitSeq: unit.key.unitSeq,
                    generatedFrames: unit.generatedFrames,
                    accepted: unit.accepted,
                    isFinal: unit.isFinal,
                    maxRenderedFrames: unit.maxRenderedFrames,
                    flushedPlayedFrames: unit.flushedPlayedFrames,
                    maxAckedFrames: unit.maxAckedFrames,
                    unrenderedFrames: unrendered,
                    truncatedByFlushOrInterrupt: truncated,
                    missingRenderWithoutCut: missing
                )
            }

        let orderedCauses = TruncationCause.allCases
        let finalTruncations: [TruncationJudgment] = truncations
            .sorted { $0.monotonicNs == $1.monotonicNs ? $0.seq < $1.seq : $0.monotonicNs < $1.monotonicNs }
            .map { t in
                let sortedCats = orderedCauses.filter { t.categories.contains($0) }
                return TruncationJudgment(
                    seq: t.seq,
                    monotonicNs: t.monotonicNs,
                    wallTime: t.wallTime,
                    epochBefore: t.epochBefore,
                    epochAfter: t.epochAfter,
                    unitSeq: t.unitSeq,
                    reason: t.reason,
                    wasInterrupted: t.wasInterrupted,
                    replayMode: t.replayMode,
                    droppedSpeechUnits: t.droppedSpeechUnits,
                    activeUnitAtCut: t.activeUnitAtCut,
                    activeUnitAfterFlush: t.activeUnitAfterFlush,
                    latestDecisionTrace: t.latestDecisionTrace,
                    meterEvidence: t.meterEvidence,
                    categories: sortedCats,
                    evidence: t.evidence
                )
            }

        var notes: [String] = []
        if provenance?.render == .audioSourceNodeCallback {
            notes.append("model-24k.pcm reflects AVAudioSourceNode callback output (including idle silence), not physical DAC output.")
        } else if provenance?.render == .simulated {
            notes.append("Playback and render progression are simulated, not hardware audio output.")
        }
        if hasVisionUnits {
            notes.append("Bundle contains units with paired vision frames; user-16k.pcm replay alone does not replay image bytes.")
        }
        if manifest?.finalizedCleanly == false {
            notes.append("Session did not finalize cleanly (crash or abrupt termination); trailing events may be truncated.")
        }
        if underrunTotal > 0 || underrunDuringPendingPlayback > 0 {
            notes.append("underrunDuringPendingPlayback is a drain-window heuristic (underrunFrames sampled at meterSample/renderAdvanced drains across the active playback FIFO, not per render callback).")
        }

        let hasErrors = !sampleAnomalies.isEmpty
            || discardedUnits > 0
            || droppedAdvanceDelta > 0
            || droppedRecordingDelta > 0
            || nonMonotonicEvents > 0
            || nonMonotonicSeqs > 0
            || sequenceGaps > 0
            || !manifestCountMismatches.isEmpty
            || !pcmSliceErrors.isEmpty
            || !pcmCoverageErrors.isEmpty
            || !metadataErrors.isEmpty
            || invalidMachTimebase
            || hostTimeOverflowCount > 0

        var strictFailureReasons: [String] = []
        if !sampleAnomalies.isEmpty { strictFailureReasons.append("sampleAnomalies=\(sampleAnomalies.count)") }
        if discardedUnits > 0 { strictFailureReasons.append("captureQueueDiscardedUnits=\(discardedUnits)") }
        if droppedAdvanceDelta > 0 { strictFailureReasons.append("droppedAdvanceCountDelta=\(droppedAdvanceDelta)") }
        if droppedRecordingDelta > 0 { strictFailureReasons.append("droppedRecordingFramesDelta=\(droppedRecordingDelta)") }
        if nonMonotonicEvents > 0 { strictFailureReasons.append("nonMonotonicEvents=\(nonMonotonicEvents)") }
        if nonMonotonicSeqs > 0 { strictFailureReasons.append("nonMonotonicSeqs=\(nonMonotonicSeqs)") }
        if sequenceGaps > 0 { strictFailureReasons.append("sequenceGaps=\(sequenceGaps)") }
        if !manifestCountMismatches.isEmpty { strictFailureReasons.append("manifestCountMismatches=\(manifestCountMismatches.count)") }
        if !pcmSliceErrors.isEmpty { strictFailureReasons.append("pcmSliceMismatches=\(pcmSliceErrors.count)") }
        if !pcmCoverageErrors.isEmpty { strictFailureReasons.append("pcmCoverageErrors=\(pcmCoverageErrors.count)") }
        if !metadataErrors.isEmpty { strictFailureReasons.append("metadataErrors=\(metadataErrors.count)") }
        if invalidMachTimebase { strictFailureReasons.append("invalidMachTimebase=true") }
        if hostTimeOverflowCount > 0 { strictFailureReasons.append("hostTimeOverflowCount=\(hostTimeOverflowCount)") }
        if let manifest {
            if !manifest.finalizedCleanly { strictFailureReasons.append("finalizedCleanly=false") }
            if manifest.writeErrorCount > 0 { strictFailureReasons.append("writeErrorCount=\(manifest.writeErrorCount)") }
            if manifest.droppedEvents > 0 { strictFailureReasons.append("droppedEvents=\(manifest.droppedEvents)") }
            if manifest.droppedPCMBytes > 0 { strictFailureReasons.append("droppedPCMBytes=\(manifest.droppedPCMBytes)") }
        } else {
            strictFailureReasons.append("finalizedCleanly=unknown")
        }
        let strictPassed = !hasErrors && strictFailureReasons.isEmpty

        return DuplexTraceReport(
            sessionID: sessionID,
            provenance: provenance,
            executor: executor,
            finalizedCleanly: manifest?.finalizedCleanly,
            writeErrorCount: manifest?.writeErrorCount ?? 0,
            droppedEvents: manifest?.droppedEvents ?? 0,
            droppedPCMBytes: manifest?.droppedPCMBytes ?? 0,
            suppressedWhileLockedBytes: manifest?.suppressedWhileLockedBytes ?? 0,
            eventCount: eventCount,
            pcmSliceCount: pcmSliceCount,
            hasVisionUnits: hasVisionUnits,
            generatedTotalBytes: generatedTotalBytes,
            renderedTotalBytes: renderedTotalBytes,
            heuristics: config,
            integrity: IntegritySummary(
                sampleAnomalies: sampleAnomalies,
                captureQueueDiscardedUnits: discardedUnits,
                captureQueueDiscardedByReason: discardedByReason,
                droppedAdvanceCountDelta: droppedAdvanceDelta,
                droppedRecordingFramesDelta: droppedRecordingDelta,
                underrunFramesTotal: underrunTotal,
                underrunDuringPendingPlayback: underrunDuringPendingPlayback,
                nonMonotonicEvents: nonMonotonicEvents,
                nonMonotonicSeqs: nonMonotonicSeqs,
                sequenceGaps: sequenceGaps,
                manifestCountMismatches: manifestCountMismatches,
                duplicateRenderAdvances: duplicateRenderAdvances,
                pcmSliceMismatches: pcmSliceErrors.count,
                pcmSliceErrors: pcmSliceErrors,
                pcmCoverageErrors: pcmCoverageErrors,
                metadataErrors: metadataErrors,
                syntheticSilenceUnits: syntheticSilenceUnits,
                paddedTailUnits: paddedTailUnits,
                invalidMachTimebase: invalidMachTimebase,
                hostTimeOverflowCount: hostTimeOverflowCount,
                hasErrors: hasErrors,
                strictPassed: strictPassed,
                strictFailureReasons: strictFailureReasons
            ),
            latency: LatencySummary(
                maxQueueDepth: maxQueueDepth,
                maxQueueWaitMs: maxQueueWaitMs,
                maxOldestBufferedAgeMs: maxOldestBufferedAgeMs,
                queueWaitLagCount: queueWaitLagCount,
                unitPushToDecision: LatencyStats(valuesMs: pushToDecisionMs),
                unitPushToSpeechPending: LatencyStats(valuesMs: pushToPendingMs),
                unitWall: LatencyStats(valuesMs: unitWallMs),
                slowUnitsOverThreshold: slowUnitsOverThreshold,
                maxMeterPollIntervalMs: maxMeterPollIntervalMs,
                meterPollStallCount: meterPollStallCount,
                maxCaptureHostToEnqueueMs: maxCaptureHostToEnqueueMs
            ),
            generatedVsRendered: comparisons,
            truncations: finalTruncations,
            notes: notes
        )
    }
}
