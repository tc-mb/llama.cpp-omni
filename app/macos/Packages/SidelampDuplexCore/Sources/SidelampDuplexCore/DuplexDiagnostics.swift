import Darwin
import Foundation

// MARK: - Monotonic Clock (CLOCK_UPTIME_RAW, aligned with omni/sdk and ModelCheck)

public enum DuplexMonotonicClock {
    public static func nowNanoseconds() -> UInt64 {
        clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
    }
}

// MARK: - Engine-Agnostic Identity & Measurement Provenance

/// Opaque native-stream ticket identifiers for joining Core diagnostics with engine traces.
/// Never carries engine handles or wire types.
public struct EngineTicket: Codable, Sendable, Equatable, Hashable {
    public let session: UInt64
    public let epoch: UInt64
    public let unit: UInt64

    public init(session: UInt64, epoch: UInt64, unit: UInt64) {
        self.session = session
        self.epoch = epoch
        self.unit = unit
    }
}

public struct EngineSession: Codable, Sendable, Equatable, Hashable {
    public let session: UInt64
    public let epoch: UInt64

    public init(session: UInt64, epoch: UInt64) {
        self.session = session
        self.epoch = epoch
    }
}

/// Half-open 16 kHz mono capture sample interval `[start, end)`.
public struct AudioSampleRange: Codable, Sendable, Equatable, Hashable {
    public let start: UInt64
    public let end: UInt64

    public var count: UInt64 { end >= start ? end - start : 0 }

    public init(start: UInt64, end: UInt64) {
        self.start = start
        self.end = end
    }
}

public enum RuntimeProvenance: String, Codable, Sendable, Equatable {
    /// Real in-process native runtime.
    case native
    /// Scripted native C/dylib fixture loaded via the real bridge (no weights).
    case fixture
    /// In-memory Swift test double or simulation runtime.
    case simulated
}

public enum CaptureProvenance: String, Codable, Sendable, Equatable {
    /// Real hardware microphone tap callback from `AVAudioEngine`.
    case hardwareTap
    /// Real `MicrophoneTap` / `AudioChunkAccumulator` fed synthetic buffers in tests.
    case injectedTestInput
    /// Fully simulated capture host without a microphone tap.
    case simulated
}

public enum RenderProvenance: String, Codable, Sendable, Equatable {
    /// Submitted to the `AVAudioSourceNode` render callback (NOT physical DAC acoustic output).
    case audioSourceNodeCallback
    /// Real `PlaybackRingBuffer` driven directly by test render calls (not an audio device).
    case injectedTestRender
    /// Fully simulated playback advancement (e.g. `FakeMediaHost` or `ModelCheck.FileMedia`).
    case simulated
}

public struct MeasurementProvenance: Codable, Sendable, Equatable {
    public let runtime: RuntimeProvenance
    public let capture: CaptureProvenance
    public let render: RenderProvenance

    public init(runtime: RuntimeProvenance, capture: CaptureProvenance, render: RenderProvenance) {
        self.runtime = runtime
        self.capture = capture
        self.render = render
    }
}

// MARK: - Decision, ACK & Replay Traces (Optional / Omitted When Unmeasured)

public enum ForceListenSource: String, Codable, Sendable, Equatable {
    case none
    case startup
    case host
    case both
}

public enum DecisionStopKind: String, Codable, Sendable, Equatable {
    case listen
    case chunkEos
    case chunkTtsEos
    case budget
    case other
}

public struct TokenLogit: Codable, Sendable, Equatable {
    public let tokenID: Int32
    public let rawLogit: Float

    public init(tokenID: Int32, rawLogit: Float) {
        self.tokenID = tokenID
        self.rawLogit = rawLogit
    }
}

/// Truthful per-unit decision evidence. Unmeasured or unapplicable fields stay `nil`.
public struct DecisionTrace: Codable, Sendable, Equatable {
    public let forced: ForceListenSource
    public let sampled: Bool
    public let continuingTurn: Bool
    public let chunkEOSEarlyReturn: Bool
    public let wasRewritten: Bool
    public let midChunkRewrites: UInt32
    public let turnEOSEmitted: Bool
    public let evaluatedTokens: UInt32
    public let stopKind: DecisionStopKind
    public let rawTokenID: Int32?
    public let effectiveTokenID: Int32?
    public let stopTokenID: Int32?
    public let rawListenLogit: Float?
    public let rawSpeakLogit: Float?
    public let rawChunkEOSLogit: Float?
    public let rawTTSBOSLogit: Float?
    public let rawTurnEOSLogit: Float?
    public let rawTopK: [TokenLogit]
    public let listenProbScale: Float?
    public let listenLogitBias: Float?
    public let listenRepeatPenalized: Bool?
    public let decisionUptimeNs: UInt64?

    public init(
        forced: ForceListenSource,
        sampled: Bool,
        continuingTurn: Bool = false,
        chunkEOSEarlyReturn: Bool = false,
        wasRewritten: Bool = false,
        midChunkRewrites: UInt32 = 0,
        turnEOSEmitted: Bool = false,
        evaluatedTokens: UInt32 = 0,
        stopKind: DecisionStopKind = .other,
        rawTokenID: Int32? = nil,
        effectiveTokenID: Int32? = nil,
        stopTokenID: Int32? = nil,
        rawListenLogit: Float? = nil,
        rawSpeakLogit: Float? = nil,
        rawChunkEOSLogit: Float? = nil,
        rawTTSBOSLogit: Float? = nil,
        rawTurnEOSLogit: Float? = nil,
        rawTopK: [TokenLogit] = [],
        listenProbScale: Float? = nil,
        listenLogitBias: Float? = nil,
        listenRepeatPenalized: Bool? = nil,
        decisionUptimeNs: UInt64? = nil
    ) {
        self.forced = forced
        self.sampled = sampled
        self.continuingTurn = continuingTurn
        self.chunkEOSEarlyReturn = chunkEOSEarlyReturn
        self.wasRewritten = wasRewritten
        self.midChunkRewrites = midChunkRewrites
        self.turnEOSEmitted = turnEOSEmitted
        self.evaluatedTokens = evaluatedTokens
        self.stopKind = stopKind
        self.rawTokenID = rawTokenID
        self.effectiveTokenID = effectiveTokenID
        self.stopTokenID = stopTokenID
        self.rawListenLogit = rawListenLogit
        self.rawSpeakLogit = rawSpeakLogit
        self.rawChunkEOSLogit = rawChunkEOSLogit
        self.rawTTSBOSLogit = rawTTSBOSLogit
        self.rawTurnEOSLogit = rawTurnEOSLogit
        self.rawTopK = rawTopK
        self.listenProbScale = listenProbScale
        self.listenLogitBias = listenLogitBias
        self.listenRepeatPenalized = listenRepeatPenalized
        self.decisionUptimeNs = decisionUptimeNs
    }
}

public struct RuntimeTokenIds: Codable, Sendable, Equatable {
    public let listen: Int32?
    public let speak: Int32?
    public let chunkEos: Int32?
    public let chunkTtsEos: Int32?
    public let turnEos: Int32?
    public let ttsBos: Int32?
    public let unitEnd: Int32?
    public let ttsPad: Int32?

    public init(
        listen: Int32? = nil,
        speak: Int32? = nil,
        chunkEos: Int32? = nil,
        chunkTtsEos: Int32? = nil,
        turnEos: Int32? = nil,
        ttsBos: Int32? = nil,
        unitEnd: Int32? = nil,
        ttsPad: Int32? = nil
    ) {
        self.listen = listen
        self.speak = speak
        self.chunkEos = chunkEos
        self.chunkTtsEos = chunkTtsEos
        self.turnEos = turnEos
        self.ttsBos = ttsBos
        self.unitEnd = unitEnd
        self.ttsPad = ttsPad
    }
}

public struct RuntimeSamplerConfig: Codable, Sendable, Equatable {
    public let forceListenCount: Int32?
    public let maxNewSpeakTokensPerChunk: Int32?
    public let temperature: Float?
    public let repeatPenalty: Float?
    public let repeatPenaltyLastN: Int32?

    public init(
        forceListenCount: Int32? = nil,
        maxNewSpeakTokensPerChunk: Int32? = nil,
        temperature: Float? = nil,
        repeatPenalty: Float? = nil,
        repeatPenaltyLastN: Int32? = nil
    ) {
        self.forceListenCount = forceListenCount
        self.maxNewSpeakTokensPerChunk = maxNewSpeakTokensPerChunk
        self.temperature = temperature
        self.repeatPenalty = repeatPenalty
        self.repeatPenaltyLastN = repeatPenaltyLastN
    }
}

public struct UnitStageTimestamps: Codable, Sendable, Equatable {
    public let encodeStartUptimeNs: UInt64?
    public let decodeStartUptimeNs: UInt64?
    public let decodeEndUptimeNs: UInt64?
    public let unitEndUptimeNs: UInt64?

    public init(
        encodeStartUptimeNs: UInt64? = nil,
        decodeStartUptimeNs: UInt64? = nil,
        decodeEndUptimeNs: UInt64? = nil,
        unitEndUptimeNs: UInt64? = nil
    ) {
        self.encodeStartUptimeNs = encodeStartUptimeNs
        self.decodeStartUptimeNs = decodeStartUptimeNs
        self.decodeEndUptimeNs = decodeEndUptimeNs
        self.unitEndUptimeNs = unitEndUptimeNs
    }
}

public struct PlaybackAckTrace: Codable, Sendable, Equatable {
    public let ticket: EngineTicket?
    public let playedFrames: UInt64
    public let totalFrames: UInt64?
    public let ticketComplete: Bool?
    public let duplicate: Bool?
    public let confirmedThrough: UInt64?
    public let turnConfirmed: Bool?

    public init(
        ticket: EngineTicket? = nil,
        playedFrames: UInt64,
        totalFrames: UInt64? = nil,
        ticketComplete: Bool? = nil,
        duplicate: Bool? = nil,
        confirmedThrough: UInt64? = nil,
        turnConfirmed: Bool? = nil
    ) {
        self.ticket = ticket
        self.playedFrames = playedFrames
        self.totalFrames = totalFrames
        self.ticketComplete = ticketComplete
        self.duplicate = duplicate
        self.confirmedThrough = confirmedThrough
        self.turnConfirmed = turnConfirmed
    }
}

public enum ReplayMode: String, Codable, Sendable, Equatable {
    case noop
    case checkpoint
    case anchor
    case rebuild
}

public struct ReplayTrace: Codable, Sendable, Equatable {
    public let mode: ReplayMode
    public let confirmedThrough: UInt64
    public let replayedUnits: UInt64
    public let droppedSpeechUnits: UInt64
    public let droppedTextUnits: UInt64?
    public let durationMs: Double?
    public let survivingToolCallIDs: [String]
    public let erasedToolCallIDs: [String]

    public init(
        mode: ReplayMode,
        confirmedThrough: UInt64,
        replayedUnits: UInt64,
        droppedSpeechUnits: UInt64,
        droppedTextUnits: UInt64? = nil,
        durationMs: Double? = nil,
        survivingToolCallIDs: [String] = [],
        erasedToolCallIDs: [String] = []
    ) {
        self.mode = mode
        self.confirmedThrough = confirmedThrough
        self.replayedUnits = replayedUnits
        self.droppedSpeechUnits = droppedSpeechUnits
        self.droppedTextUnits = droppedTextUnits
        self.durationMs = durationMs
        self.survivingToolCallIDs = survivingToolCallIDs
        self.erasedToolCallIDs = erasedToolCallIDs
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            mode: try c.decode(ReplayMode.self, forKey: .mode),
            confirmedThrough: try c.decode(UInt64.self, forKey: .confirmedThrough),
            replayedUnits: try c.decode(UInt64.self, forKey: .replayedUnits),
            droppedSpeechUnits: try c.decode(UInt64.self, forKey: .droppedSpeechUnits),
            droppedTextUnits: try c.decodeIfPresent(UInt64.self, forKey: .droppedTextUnits),
            durationMs: try c.decodeIfPresent(Double.self, forKey: .durationMs),
            survivingToolCallIDs: try c.decodeIfPresent([String].self, forKey: .survivingToolCallIDs) ?? [],
            erasedToolCallIDs: try c.decodeIfPresent([String].self, forKey: .erasedToolCallIDs) ?? []
        )
    }
}

public struct InterruptTrace: Codable, Sendable, Equatable {
    public let engineSession: UInt64?
    public let previousEngineEpoch: UInt64?
    public let newEngineEpoch: UInt64?
    public let confirmedThrough: UInt64?
    public let interrupted: Bool?
    public let replay: ReplayTrace?
    public let uptimeNs: UInt64?

    public init(
        engineSession: UInt64? = nil,
        previousEngineEpoch: UInt64? = nil,
        newEngineEpoch: UInt64? = nil,
        confirmedThrough: UInt64? = nil,
        interrupted: Bool? = nil,
        replay: ReplayTrace? = nil,
        uptimeNs: UInt64? = nil
    ) {
        self.engineSession = engineSession
        self.previousEngineEpoch = previousEngineEpoch
        self.newEngineEpoch = newEngineEpoch
        self.confirmedThrough = confirmedThrough
        self.interrupted = interrupted
        self.replay = replay
        self.uptimeNs = uptimeNs
    }
}

// MARK: - Capture, Render & Intervention Evidence

public enum MeterSampleSource: String, Codable, Sendable, Equatable {
    case poll
    case playbackFlush
}

/// Paired synchronously with `WaveLevelSample` to observe meter freshness and render accounting
/// without altering `WaveLevelSample`'s `Codable` schema or `observeOverlap` policy.
public struct CaptureMeterObservation: Codable, Sendable, Equatable {
    /// Capture-callback block sequence for the latest active unmuted block.
    /// `0` is a sentinel meaning no valid capture meter block is available (initial state or after
    /// mute, pause, or teardown reset) and must NOT be diffed as a continuous sequence number.
    /// Within a single unmuted capture graph run, non-zero values increase monotonically per tap callback.
    public let blockSeq: UInt64
    /// 16 kHz half-open sample interval of the latest captured block, or `nil` when none/muted.
    public let sampleRange: AudioSampleRange?
    /// Number of unmuted capture blocks received since the previous drain:
    /// `0` = duplicate/stale read, `1` = fresh 1:1, `>= 2` = `blocksSinceLastDrain - 1` overwritten meter readouts
    /// (audio samples themselves are still retained in the accumulator, not dropped).
    public let blocksSinceLastDrain: UInt64
    public var isFreshBlock: Bool { blocksSinceLastDrain > 0 }
    public var overwrittenMeterBlocksSinceLastDrain: UInt64 {
        blocksSinceLastDrain > 1 ? blocksSinceLastDrain - 1 : 0
    }
    public let totalCapturedSamples16k: UInt64
    /// Mach `AVAudioTime.hostTime` of the latest captured tap callback block, or `nil` when unavailable/muted.
    public let audioTimeHostTime: UInt64?
    public let captureProvenance: CaptureProvenance
    public let renderCallbackSeq: UInt64?
    public let renderCallbacksSinceLastDrain: UInt64?
    /// Cumulative zero-filled 24 kHz frames when `renderInto` requested more frames than queued
    /// (includes both idle silence between turns and mid-turn buffer exhaustion).
    public let underrunFrames: UInt64?
    /// Cumulative advance entries overwritten in `PlaybackRingBuffer`'s fixed-size ring.
    public let droppedAdvanceCount: UInt64?
    public let renderProvenance: RenderProvenance
    public let meterSource: MeterSampleSource
    /// Monotonic capture-graph generation from the host (changes on every graph start/restart)
    /// so offline analyzers do not treat post-resume `sampleRange` resets to 0 as overlaps.
    public let captureGeneration: UInt64?
    /// Cumulative 24 kHz frames overwritten inside `PlaybackRingBuffer`'s fixed-size recording ring.
    public let droppedRecordingFrames: UInt64?

    public init(
        blockSeq: UInt64,
        sampleRange: AudioSampleRange?,
        blocksSinceLastDrain: UInt64,
        totalCapturedSamples16k: UInt64,
        audioTimeHostTime: UInt64? = nil,
        captureProvenance: CaptureProvenance,
        renderCallbackSeq: UInt64? = nil,
        renderCallbacksSinceLastDrain: UInt64? = nil,
        underrunFrames: UInt64? = nil,
        droppedAdvanceCount: UInt64? = nil,
        renderProvenance: RenderProvenance,
        meterSource: MeterSampleSource = .poll,
        captureGeneration: UInt64? = nil,
        droppedRecordingFrames: UInt64? = nil
    ) {
        self.blockSeq = blockSeq
        self.sampleRange = sampleRange
        self.blocksSinceLastDrain = blocksSinceLastDrain
        self.totalCapturedSamples16k = totalCapturedSamples16k
        self.audioTimeHostTime = audioTimeHostTime
        self.captureProvenance = captureProvenance
        self.renderCallbackSeq = renderCallbackSeq
        self.renderCallbacksSinceLastDrain = renderCallbacksSinceLastDrain
        self.underrunFrames = underrunFrames
        self.droppedAdvanceCount = droppedAdvanceCount
        self.renderProvenance = renderProvenance
        self.meterSource = meterSource
        self.captureGeneration = captureGeneration
        self.droppedRecordingFrames = droppedRecordingFrames
    }
}

public struct CapturedAudioMetadata: Codable, Sendable, Equatable {
    public let sampleRange: AudioSampleRange?
    public let realFrames: UInt64
    public let paddedFrames: UInt64
    public let isSyntheticSilence: Bool
    public let captureProvenance: CaptureProvenance
    /// Mach `AVAudioTime.hostTime` of the closing capture-tap buffer that formed this unit
    /// (start timestamp of that closing callback buffer), or `nil` when unavailable or ambiguous
    /// (for example, when a single oversized buffer spans multiple units).
    public let audioTimeHostTime: UInt64?
    /// Monotonic capture-graph generation from the host, used to scope `sampleRange` continuity checks.
    public let captureGeneration: UInt64?
    /// `CLOCK_UPTIME_RAW` timestamp when this unit entered `LiveDuplexController.captured`.
    public let enqueuedMonotonicNs: UInt64?
    /// Age in nanoseconds of the oldest unit in `LiveDuplexController.captured` (on enqueue)
    /// or total queue wait of this unit before being popped (on push).
    public let oldestBufferedAgeNs: UInt64?

    public init(
        sampleRange: AudioSampleRange? = nil,
        realFrames: UInt64,
        paddedFrames: UInt64 = 0,
        isSyntheticSilence: Bool = false,
        captureProvenance: CaptureProvenance,
        audioTimeHostTime: UInt64? = nil,
        captureGeneration: UInt64? = nil,
        enqueuedMonotonicNs: UInt64? = nil,
        oldestBufferedAgeNs: UInt64? = nil
    ) {
        self.sampleRange = sampleRange
        self.realFrames = realFrames
        self.paddedFrames = paddedFrames
        self.isSyntheticSilence = isSyntheticSilence
        self.captureProvenance = captureProvenance
        self.audioTimeHostTime = audioTimeHostTime
        self.captureGeneration = captureGeneration
        self.enqueuedMonotonicNs = enqueuedMonotonicNs
        self.oldestBufferedAgeNs = oldestBufferedAgeNs
    }
}

public struct RenderAdvanceMetadata: Codable, Sendable, Equatable {
    public let renderCallbackSeq: UInt64?
    public let renderCallbacksSinceLastDrain: UInt64?
    public let underrunFrames: UInt64?
    public let droppedAdvanceCount: UInt64?
    public let droppedRecordingFrames: UInt64?
    public let renderProvenance: RenderProvenance
    public let fromFlush: Bool

    public init(
        renderCallbackSeq: UInt64? = nil,
        renderCallbacksSinceLastDrain: UInt64? = nil,
        underrunFrames: UInt64? = nil,
        droppedAdvanceCount: UInt64? = nil,
        droppedRecordingFrames: UInt64? = nil,
        renderProvenance: RenderProvenance,
        fromFlush: Bool = false
    ) {
        self.renderCallbackSeq = renderCallbackSeq
        self.renderCallbacksSinceLastDrain = renderCallbacksSinceLastDrain
        self.underrunFrames = underrunFrames
        self.droppedAdvanceCount = droppedAdvanceCount
        self.droppedRecordingFrames = droppedRecordingFrames
        self.renderProvenance = renderProvenance
        self.fromFlush = fromFlush
    }
}

public enum AppInterventionReason: Codable, Sendable, Equatable {
    case autoBargeInOverlap
    case manualInterrupt
    case userInputPreempt
    case manualForceListen
    case pause(LivePauseReason)
    case routePrivateToPublic
    case captureBacklog
    case replyTimeout
    case captureInterrupted
    case sessionEnd
}

// MARK: - Adapter-to-Core Sideband Diagnostics

public enum RuntimeDiagnostic: Sendable, Equatable {
    case runtimeProfile(executor: String, tokenIds: RuntimeTokenIds?, sampler: RuntimeSamplerConfig?)
    case unitStages(
        unitSeq: UInt64,
        adapterEpoch: UInt64,
        ticket: EngineTicket,
        stages: UnitStageTimestamps?,
        inputRealFrames: UInt32?,
        inputPaddedFrames: UInt32?
    )
    /// Recorded when a mid-unit response completes after the adapter epoch advanced, paused, or the call changed.
    /// Live turn, transcript, and audio queue state are not mutated; when `call === active`, inherited adapter
    /// per-call stats, context snapshot, and monotonic `active.units` bookkeeping run before the epoch/pause check.
    case staleOutputDiscarded(
        unitSeq: UInt64,
        outputEpoch: UInt64,
        currentEpoch: UInt64,
        paused: Bool,
        outcome: DecisionOutcome,
        outputAudioFrames: Int,
        ticket: EngineTicket,
        trace: DecisionTrace?,
        stages: UnitStageTimestamps?,
        inputRealFrames: UInt32?,
        inputPaddedFrames: UInt32?
    )
    case controlCompleted(op: String, adapterEpoch: UInt64, engineSession: EngineSession?, trace: InterruptTrace?)
}

// MARK: - Unified In-Memory Timeline Event (Zero Default Disk Writes)

public struct DuplexDiagnosticEvent: Codable, Sendable, Equatable {
    public enum Kind: Codable, Sendable, Equatable {
        case runtimeProfile(executor: String, tokenIds: RuntimeTokenIds?, sampler: RuntimeSamplerConfig?)
        case sessionStarted(isTemporary: Bool, isAmbient: Bool)
        case sessionReady
        case sessionResumed
        case sessionEnded
        case meterSample(
            sample: WaveLevelSample,
            observation: CaptureMeterObservation?,
            overlapTicksAfter: Int,
            triggeredAutoInterrupt: Bool
        )
        case captureUnitEnqueued(metadata: CapturedAudioMetadata, queueDepthAfter: Int, hasImage: Bool)
        case captureQueueDiscarded(droppedUnits: Int, sampleRanges: [AudioSampleRange], reason: String)
        case unitPushed(metadata: CapturedAudioMetadata?, forceListen: Bool, queueDepthAfter: Int, isDirectUnit: Bool)
        case speechPending(trace: DecisionTrace?, accepted: Bool)
        case decision(outcome: DecisionOutcome, trace: DecisionTrace?, accepted: Bool, ignoredReason: String?)
        case unitStages(stages: UnitStageTimestamps?, inputRealFrames: UInt32?, inputPaddedFrames: UInt32?)
        case unitMetrics(LiveUnitMetrics)
        case audioEnqueued(frameCount: Int, final: Bool, accepted: Bool)
        case renderAdvanced(playedFrames: UInt64, render: RenderAdvanceMetadata?, accepted: Bool, ignoredReason: String?)
        /// Emitted before `DuplexSessionStore` invokes `mediaHost.flushPlaybackImmediately()`.
        /// `observableHost == false` marks unobservable test doubles (e.g. `FakeMediaHost`) so no synthetic `.playbackFlushed` is fabricated.
        case playbackFlushRequested(observableHost: Bool)
        /// Emitted only when an observable `MediaHost` actually flushed an active playback graph.
        case playbackFlushed(
            finalUnitSeq: UInt64?,
            finalEpoch: UInt64?,
            finalPlayedFrames: UInt64?,
            render: RenderAdvanceMetadata?
        )
        /// Emitted when an observable `MediaHost` performed no flush on a request (e.g. graph already torn down).
        case playbackFlushNoOp(reason: String)
        case playbackAckSent(playedFrames: UInt64)
        case playbackAcked(playedFrames: UInt64, trace: PlaybackAckTrace?, accepted: Bool, ignoredReason: String?)
        case appIntervention(reason: AppInterventionReason)
        case forceListenChanged(enabled: Bool, reason: AppInterventionReason)
        case interrupted(previousEpoch: UInt64, newEpoch: UInt64, trace: InterruptTrace?, accepted: Bool)
        case suspended(trace: InterruptTrace?, accepted: Bool)
        case staleOutputDiscarded(
            outputEpoch: UInt64,
            currentEpoch: UInt64,
            paused: Bool,
            outcome: DecisionOutcome,
            outputAudioFrames: Int,
            trace: DecisionTrace?,
            stages: UnitStageTimestamps?,
            inputRealFrames: UInt32?,
            inputPaddedFrames: UInt32?
        )
        case controlCompleted(op: String, engineSession: EngineSession?, trace: InterruptTrace?)
        case toolCallReceived(callID: String, name: String, status: RuntimeToolCallStatus, rewrittenToListen: Bool, midTurnSkipped: Bool)
        case toolCallSettled(callID: String, name: String, state: LiveToolCallState, isCancellation: Bool)
        case textAcked(trace: PlaybackAckTrace?, accepted: Bool)
    }

    public let wallTime: Date
    public let monotonicNs: UInt64
    public let sessionID: String?
    public let epoch: UInt64
    public let unitSeq: UInt64?
    public let engineTicket: EngineTicket?
    public let provenance: MeasurementProvenance
    public let kind: Kind

    public init(
        wallTime: Date = .now,
        monotonicNs: UInt64 = DuplexMonotonicClock.nowNanoseconds(),
        sessionID: String?,
        epoch: UInt64,
        unitSeq: UInt64? = nil,
        engineTicket: EngineTicket? = nil,
        provenance: MeasurementProvenance,
        kind: Kind
    ) {
        self.wallTime = wallTime
        self.monotonicNs = monotonicNs
        self.sessionID = sessionID
        self.epoch = epoch
        self.unitSeq = unitSeq
        self.engineTicket = engineTicket
        self.provenance = provenance
        self.kind = kind
    }
}
