import Darwin
import Foundation

// MARK: - LiveUnitMetrics Codable (mirrors LiveSessionSummary in ConversationPersistenceStore.swift)

extension LiveUnitMetrics {
    // Tool results and muted stills can bypass the microphone capture FIFO entirely.
    var encodedVision: Bool { visionFrame == .encoded || (imageTokens ?? 0) > 0 }
}

extension LiveUnitMetrics: Codable {
    private enum CodingKeys: String, CodingKey {
        case msApm, msVpm, msEncode, msLlmPrefill, msLlmDecode, msLlmSeal, msCheckpointSave
        case msTts, msTalker, msT2wMel, msT2wVocoder, msWaveform, msUnitWall
        case pendingUnits, rtf, visionFrame, visionSlices, audioTokens, imageTokens, speechTokens, outputAudioFrames
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            msApm: try c.decodeIfPresent(Double.self, forKey: .msApm),
            msVpm: try c.decodeIfPresent(Double.self, forKey: .msVpm),
            msEncode: try c.decodeIfPresent(Double.self, forKey: .msEncode),
            msLlmPrefill: try c.decodeIfPresent(Double.self, forKey: .msLlmPrefill),
            msLlmDecode: try c.decodeIfPresent(Double.self, forKey: .msLlmDecode),
            msLlmSeal: try c.decodeIfPresent(Double.self, forKey: .msLlmSeal),
            msCheckpointSave: try c.decodeIfPresent(Double.self, forKey: .msCheckpointSave),
            msTts: try c.decodeIfPresent(Double.self, forKey: .msTts),
            msTalker: try c.decodeIfPresent(Double.self, forKey: .msTalker),
            msT2wMel: try c.decodeIfPresent(Double.self, forKey: .msT2wMel),
            msT2wVocoder: try c.decodeIfPresent(Double.self, forKey: .msT2wVocoder),
            msWaveform: try c.decodeIfPresent(Double.self, forKey: .msWaveform),
            msUnitWall: try c.decodeIfPresent(Double.self, forKey: .msUnitWall),
            pendingUnits: try c.decodeIfPresent(Int.self, forKey: .pendingUnits),
            rtf: try c.decodeIfPresent(Double.self, forKey: .rtf),
            visionFrame: try c.decodeIfPresent(VisionFrameStatus.self, forKey: .visionFrame),
            visionSlices: try c.decodeIfPresent(Int.self, forKey: .visionSlices),
            audioTokens: try c.decodeIfPresent(Int.self, forKey: .audioTokens),
            imageTokens: try c.decodeIfPresent(Int.self, forKey: .imageTokens),
            speechTokens: try c.decodeIfPresent(Int.self, forKey: .speechTokens),
            outputAudioFrames: try c.decodeIfPresent(Int.self, forKey: .outputAudioFrames)
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(msApm, forKey: .msApm)
        try c.encodeIfPresent(msVpm, forKey: .msVpm)
        try c.encodeIfPresent(msEncode, forKey: .msEncode)
        try c.encodeIfPresent(msLlmPrefill, forKey: .msLlmPrefill)
        try c.encodeIfPresent(msLlmDecode, forKey: .msLlmDecode)
        try c.encodeIfPresent(msLlmSeal, forKey: .msLlmSeal)
        try c.encodeIfPresent(msCheckpointSave, forKey: .msCheckpointSave)
        try c.encodeIfPresent(msTts, forKey: .msTts)
        try c.encodeIfPresent(msTalker, forKey: .msTalker)
        try c.encodeIfPresent(msT2wMel, forKey: .msT2wMel)
        try c.encodeIfPresent(msT2wVocoder, forKey: .msT2wVocoder)
        try c.encodeIfPresent(msWaveform, forKey: .msWaveform)
        try c.encodeIfPresent(msUnitWall, forKey: .msUnitWall)
        try c.encodeIfPresent(pendingUnits, forKey: .pendingUnits)
        try c.encodeIfPresent(rtf, forKey: .rtf)
        try c.encodeIfPresent(visionFrame, forKey: .visionFrame)
        try c.encodeIfPresent(visionSlices, forKey: .visionSlices)
        try c.encodeIfPresent(audioTokens, forKey: .audioTokens)
        try c.encodeIfPresent(imageTokens, forKey: .imageTokens)
        try c.encodeIfPresent(speechTokens, forKey: .speechTokens)
        try c.encodeIfPresent(outputAudioFrames, forKey: .outputAudioFrames)
    }
}

// MARK: - Diagnostic Trace Bundle Schema (P0-2)

public enum DiagnosticAudioChannel: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    /// Exact 16 kHz mono Int16LE units pushed into `AssistantRuntime.pushAudioUnit`
    /// (includes PTT tail zero-padding and synthetic reply-tick silence).
    case userInput16k
    /// 24 kHz mono Int16LE emitted by `RuntimeEvent.audioPCM24k` before the playback queue
    /// (records both `accepted == true` and `accepted == false`; does not include stale outputs dropped inside the adapter).
    case generated24k
    /// 24 kHz mono Int16LE rendered output (in App: `AVAudioSourceNode` callback ring buffer with silence,
    /// NOT physical DAC acoustic output; in `ModelCheck`: simulated rendered delta frames).
    case rendered24k

    public var filename: String {
        switch self {
        case .userInput16k: "user-16k.pcm"
        case .generated24k: "generated-24k.pcm"
        case .rendered24k: "model-24k.pcm"
        }
    }

    public var sampleRate: Int {
        switch self {
        case .userInput16k: 16_000
        case .generated24k, .rendered24k: 24_000
        }
    }

    public var defaultSemantics: String {
        switch self {
        case .userInput16k: "model_input_units"
        case .generated24k: "runtime_generated_before_queue"
        case .rendered24k: "rendered_output_with_silence"
        }
    }
}

public struct DiagnosticPCMSlice: Codable, Sendable, Equatable {
    public let wallTime: Date
    public let monotonicNs: UInt64
    public let sessionID: String?
    public let epoch: UInt64
    public let unitSeq: UInt64?
    public let channel: DiagnosticAudioChannel
    public let filename: String
    public let byteOffset: UInt64
    public let byteLength: UInt64
    public let frameCount: UInt64
    public let sampleRate: Int
    public let accepted: Bool

    public init(
        wallTime: Date = .now,
        monotonicNs: UInt64 = DuplexMonotonicClock.nowNanoseconds(),
        sessionID: String?,
        epoch: UInt64,
        unitSeq: UInt64?,
        channel: DiagnosticAudioChannel,
        filename: String? = nil,
        byteOffset: UInt64,
        byteLength: UInt64,
        frameCount: UInt64? = nil,
        sampleRate: Int? = nil,
        accepted: Bool = true
    ) {
        self.wallTime = wallTime
        self.monotonicNs = monotonicNs
        self.sessionID = sessionID
        self.epoch = epoch
        self.unitSeq = unitSeq
        self.channel = channel
        self.filename = filename ?? channel.filename
        self.byteOffset = byteOffset
        self.byteLength = byteLength
        self.frameCount = frameCount ?? (byteLength / 2)
        self.sampleRate = sampleRate ?? channel.sampleRate
        self.accepted = accepted
    }
}

public struct DuplexTraceLine: Codable, Sendable, Equatable {
    public enum Payload: Codable, Sendable, Equatable {
        case event(DuplexDiagnosticEvent)
        case pcm(DiagnosticPCMSlice)
    }

    public let seq: UInt64
    public let payload: Payload

    public init(seq: UInt64, payload: Payload) {
        self.seq = seq
        self.payload = payload
    }

    public static func event(seq: UInt64, _ event: DuplexDiagnosticEvent) -> DuplexTraceLine {
        DuplexTraceLine(seq: seq, payload: .event(event))
    }

    public static func pcm(seq: UInt64, _ slice: DiagnosticPCMSlice) -> DuplexTraceLine {
        DuplexTraceLine(seq: seq, payload: .pcm(slice))
    }
}

public struct DuplexTraceTrackManifest: Codable, Sendable, Equatable {
    public let channel: DiagnosticAudioChannel
    public let filename: String
    public let sampleRate: Int
    public let channels: Int
    public let format: String
    public let semantics: String
    public let retained: Bool
    public let byteCount: UInt64
    public let frameCount: UInt64
    public let sliceCount: UInt64

    public init(
        channel: DiagnosticAudioChannel,
        filename: String? = nil,
        sampleRate: Int? = nil,
        channels: Int = 1,
        format: String = "pcm_s16le",
        semantics: String? = nil,
        retained: Bool,
        byteCount: UInt64,
        frameCount: UInt64? = nil,
        sliceCount: UInt64 = 0
    ) {
        self.channel = channel
        self.filename = filename ?? channel.filename
        self.sampleRate = sampleRate ?? channel.sampleRate
        self.channels = channels
        self.format = format
        self.semantics = semantics ?? channel.defaultSemantics
        self.retained = retained
        self.byteCount = byteCount
        self.frameCount = frameCount ?? (byteCount / 2)
        self.sliceCount = sliceCount
    }
}

public struct DuplexTraceManifest: Codable, Sendable, Equatable {
    public static let currentSchemaVersion = 1

    public let schemaVersion: Int
    public let sessionID: String
    public let conversationID: String?
    public let callLabel: String?
    public let startedAt: Date
    public let endedAt: Date?
    public let monotonicOriginNs: UInt64
    public let machTimebaseNumer: UInt32
    public let machTimebaseDenom: UInt32
    public let provenance: MeasurementProvenance
    public let executor: String?
    public let modelFilename: String?
    public let listenProbScale: Double?
    public let hasCustomSystemPrompt: Bool?
    public let hasPersonaOverride: Bool?
    public let listenProbScaleChangedMidCall: Bool?
    public let linkedRecordingSessionID: String?
    public let tracks: [DuplexTraceTrackManifest]
    public let eventCount: UInt64
    public let pcmSliceCount: UInt64
    public let lastSeq: UInt64
    public let writeErrorCount: UInt64
    public let firstWriteError: Int32?
    public let droppedEvents: UInt64
    public let droppedPCMBytes: UInt64
    public let suppressedWhileLockedBytes: UInt64
    public let finalizedCleanly: Bool
    public let note: String?

    public init(
        schemaVersion: Int = DuplexTraceManifest.currentSchemaVersion,
        sessionID: String,
        conversationID: String? = nil,
        callLabel: String? = nil,
        startedAt: Date,
        endedAt: Date? = nil,
        monotonicOriginNs: UInt64,
        machTimebaseNumer: UInt32,
        machTimebaseDenom: UInt32,
        provenance: MeasurementProvenance,
        executor: String? = nil,
        modelFilename: String? = nil,
        listenProbScale: Double? = nil,
        hasCustomSystemPrompt: Bool? = nil,
        hasPersonaOverride: Bool? = nil,
        listenProbScaleChangedMidCall: Bool? = nil,
        linkedRecordingSessionID: String? = nil,
        tracks: [DuplexTraceTrackManifest] = [],
        eventCount: UInt64 = 0,
        pcmSliceCount: UInt64 = 0,
        lastSeq: UInt64 = 0,
        writeErrorCount: UInt64 = 0,
        firstWriteError: Int32? = nil,
        droppedEvents: UInt64 = 0,
        droppedPCMBytes: UInt64 = 0,
        suppressedWhileLockedBytes: UInt64 = 0,
        finalizedCleanly: Bool = false,
        note: String? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.sessionID = sessionID
        self.conversationID = conversationID
        self.callLabel = callLabel
        self.startedAt = startedAt
        self.endedAt = endedAt
        self.monotonicOriginNs = monotonicOriginNs
        self.machTimebaseNumer = machTimebaseNumer
        self.machTimebaseDenom = machTimebaseDenom
        self.provenance = provenance
        self.executor = executor
        self.modelFilename = modelFilename
        self.listenProbScale = listenProbScale
        self.hasCustomSystemPrompt = hasCustomSystemPrompt
        self.hasPersonaOverride = hasPersonaOverride
        self.listenProbScaleChangedMidCall = listenProbScaleChangedMidCall
        self.linkedRecordingSessionID = linkedRecordingSessionID
        self.tracks = tracks
        self.eventCount = eventCount
        self.pcmSliceCount = pcmSliceCount
        self.lastSeq = lastSeq
        self.writeErrorCount = writeErrorCount
        self.firstWriteError = firstWriteError
        self.droppedEvents = droppedEvents
        self.droppedPCMBytes = droppedPCMBytes
        self.suppressedWhileLockedBytes = suppressedWhileLockedBytes
        self.finalizedCleanly = finalizedCleanly
        self.note = note
    }
}

// MARK: - Codec & Timebase Utilities

public enum DuplexTraceCodecError: Error, Sendable, Equatable, LocalizedError {
    case invalidUTF8(line: Int)
    case malformedJSONL(line: Int, detail: String)
    case malformedManifest(detail: String)
    case unsupportedSchemaVersion(Int)
    case invalidManifestField(String)

    public var errorDescription: String? {
        switch self {
        case .invalidUTF8(let line):
            "Invalid UTF-8 in events.jsonl at line \(line)"
        case .malformedJSONL(let line, let detail):
            "Malformed JSONL in events.jsonl at line \(line): \(detail)"
        case .malformedManifest(let detail):
            "Malformed manifest.json: \(detail)"
        case .unsupportedSchemaVersion(let version):
            "Unsupported manifest schemaVersion \(version) (expected \(DuplexTraceManifest.currentSchemaVersion))"
        case .invalidManifestField(let detail):
            "Invalid manifest.json field: \(detail)"
        }
    }
}

public enum DuplexTraceCodec {
    public static let manifestFilename = "manifest.json"
    public static let eventsFilename = "events.jsonl"

    public static func normalizedSessionID(_ id: String) -> String {
        id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private static let fractionalISO8601 = Date.ISO8601FormatStyle(includingFractionalSeconds: true)
    private static let wholeISO8601 = Date.ISO8601FormatStyle(includingFractionalSeconds: false)

    public static func makeEncoder(prettyPrinted: Bool = false) -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = prettyPrinted ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        encoder.dateEncodingStrategy = .custom { date, enc in
            var container = enc.singleValueContainer()
            try container.encode(fractionalISO8601.format(date))
        }
        return encoder
    }

    public static func makeDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .custom { dec in
            let container = try dec.singleValueContainer()
            let raw = try container.decode(String.self)
            if let parsed = try? fractionalISO8601.parse(raw) { return parsed }
            if let parsed = try? wholeISO8601.parse(raw) { return parsed }
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Invalid ISO-8601 timestamp: \(raw)"
            )
        }
        return decoder
    }

    public static func decodeManifest(_ data: Data) throws -> DuplexTraceManifest {
        let manifest: DuplexTraceManifest
        do {
            manifest = try makeDecoder().decode(DuplexTraceManifest.self, from: data)
        } catch {
            throw DuplexTraceCodecError.malformedManifest(detail: error.localizedDescription)
        }
        guard manifest.schemaVersion == DuplexTraceManifest.currentSchemaVersion else {
            throw DuplexTraceCodecError.unsupportedSchemaVersion(manifest.schemaVersion)
        }
        guard !manifest.sessionID.isEmpty else {
            throw DuplexTraceCodecError.invalidManifestField("sessionID must be non-empty")
        }
        guard manifest.machTimebaseDenom > 0 else {
            throw DuplexTraceCodecError.invalidManifestField("machTimebaseDenom must be > 0")
        }
        return manifest
    }

    public static func parseJSONL(_ data: Data) throws -> [DuplexTraceLine] {
        guard !data.isEmpty else { return [] }
        let decoder = makeDecoder()
        var results: [DuplexTraceLine] = []
        var lineNumber = 1
        var cursor = data.startIndex
        let end = data.endIndex
        while cursor < end {
            let newlineIndex = data[cursor..<end].firstIndex(of: 0x0a) ?? end
            var lineSlice = data[cursor..<newlineIndex]
            if lineSlice.last == 0x0d {
                lineSlice = lineSlice.dropLast()
            }
            if !lineSlice.isEmpty {
                guard String(bytes: lineSlice, encoding: .utf8) != nil else {
                    throw DuplexTraceCodecError.invalidUTF8(line: lineNumber)
                }
                do {
                    results.append(try decoder.decode(DuplexTraceLine.self, from: Data(lineSlice)))
                } catch {
                    throw DuplexTraceCodecError.malformedJSONL(line: lineNumber, detail: error.localizedDescription)
                }
            } else if newlineIndex < end {
                // Reject blank interior lines; only a single trailing newline is allowed.
                let nextIndex = data.index(after: newlineIndex)
                if nextIndex < end {
                    throw DuplexTraceCodecError.malformedJSONL(line: lineNumber, detail: "unexpected blank line")
                }
            }
            if newlineIndex == end { break }
            cursor = data.index(after: newlineIndex)
            lineNumber += 1
        }
        return results
    }

    public static func currentMachTimebase() -> (numer: UInt32, denom: UInt32) {
        var info = mach_timebase_info_data_t()
        let status = mach_timebase_info(&info)
        guard status == KERN_SUCCESS, info.denom > 0 else { return (1, 1) }
        return (info.numer, info.denom)
    }

    /// Overflow-safe conversion from Mach `AVAudioTime.hostTime` ticks to nanoseconds.
    public static func machHostTimeToNanoseconds(_ hostTime: UInt64, numer: UInt32, denom: UInt32) -> UInt64? {
        guard denom > 0 else { return nil }
        let d = UInt64(denom)
        let product = hostTime.multipliedFullWidth(by: UInt64(numer))
        guard product.high < d else { return nil }
        return d.dividingFullWidth(product).quotient
    }
}

// MARK: - Dev-Call Capture Policy (D11 / D29 / I5 / I8)

public enum DuplexTraceCapturePolicy {
    public static let environmentKey = "SIDELAMP_DIAGNOSTIC_TRACE"

    /// Resolves the build/environment enable switch (D31):
    /// `SIDELAMP_DIAGNOSTIC_TRACE=0` forces off, `=1` forces on; otherwise defaults on during internal iteration
    /// (both Debug and Release) unless disabled by the caller's developer preference.
    public static func isEnabled(
        isDebugBuild: Bool,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        switch environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines) {
        case "0": false
        case "1": true
        default: true
        }
    }

    /// Returns an explicit `SIDELAMP_DIAGNOSTIC_TRACE` override when present (`nil` lets App preference decide).
    public static func environmentOverride(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool? {
        switch environment[environmentKey]?.trimmingCharacters(in: .whitespacesAndNewlines) {
        case "0": false
        case "1": true
        default: nil
        }
    }

    /// Privacy and scope gate applied before creating any session diagnostic directory or file.
    /// D31 unified session: `isAmbient` no longer suppresses trace capture.
    public static func shouldRecordSession(
        policyEnabled: Bool,
        hasPersistenceDirectory: Bool,
        isPreviewScenario: Bool,
        isTemporary: Bool,
        isAmbient: Bool = false,
        isScreenLocked: Bool,
        isAppLocked: Bool
    ) -> Bool {
        policyEnabled
            && hasPersistenceDirectory
            && !isPreviewScenario
            && !isTemporary
            && !isScreenLocked
            && !isAppLocked
    }
}

// MARK: - Replay Plan Extraction

/// Explicit playback/ACK expectation for a single replayed unit so replay never confuses
/// confirmed zero-frame playback or missing evidence with a full-frame ACK.
public enum ReplayPlaybackExpectation: Codable, Sendable, Equatable {
    /// No generated audio was accepted for this unit.
    case noAudio
    /// Recorded render advance or ACK reached `frames` (24 kHz) for this unit.
    case frames(UInt64)
    /// Confirmed unplayed (0 frames): accepted audio existed, followed by a flush, interrupt,
    /// intervention, suspend, or session end with no positive render advance or ACK.
    case unplayed
    /// Accepted audio existed, but neither render/ACK progress nor a flush/cut/end boundary
    /// was recorded (e.g. truncated or unclean trace). Replay must leave it un-ACKed (0 frames)
    /// and report a caveat rather than assuming full playback.
    case missingEvidence
}

/// Explicit generated-audio expectation for a single replayed unit so replay distinguishes
/// "no audio generated", "generated in source trace without retained PCM", and "retained PCM available".
public enum ReplayGeneratedAudioExpectation: Codable, Sendable, Equatable {
    case none
    case generatedButUnretained(expectedFrames: UInt64, accepted: Bool)
    case retained(slice: DiagnosticPCMSlice, accepted: Bool)
}

public struct DuplexTraceReplayPlan: Codable, Sendable, Equatable {
    public struct ReplayUnit: Codable, Sendable, Equatable {
        public let unitSeq: UInt64
        public let epoch: UInt64
        public let byteOffset: UInt64
        public let byteLength: UInt64
        public let realFrames: UInt64
        public let paddedFrames: UInt64
        public let isSyntheticSilence: Bool
        public let forceListen: Bool
        public let hasImage: Bool
        public let expectedOutcome: DecisionOutcome?
        public let expectedGeneratedOffset: UInt64?
        public let expectedGeneratedLength: UInt64?
        public let generatedAudio: ReplayGeneratedAudioExpectation
        public let playbackExpectation: ReplayPlaybackExpectation

        public init(
            unitSeq: UInt64,
            epoch: UInt64,
            byteOffset: UInt64,
            byteLength: UInt64,
            realFrames: UInt64,
            paddedFrames: UInt64,
            isSyntheticSilence: Bool,
            forceListen: Bool,
            hasImage: Bool,
            expectedOutcome: DecisionOutcome?,
            expectedGeneratedOffset: UInt64?,
            expectedGeneratedLength: UInt64?,
            generatedAudio: ReplayGeneratedAudioExpectation = .none,
            playbackExpectation: ReplayPlaybackExpectation
        ) {
            self.unitSeq = unitSeq
            self.epoch = epoch
            self.byteOffset = byteOffset
            self.byteLength = byteLength
            self.realFrames = realFrames
            self.paddedFrames = paddedFrames
            self.isSyntheticSilence = isSyntheticSilence
            self.forceListen = forceListen
            self.hasImage = hasImage
            self.expectedOutcome = expectedOutcome
            self.expectedGeneratedOffset = expectedGeneratedOffset
            self.expectedGeneratedLength = expectedGeneratedLength
            self.generatedAudio = generatedAudio
            self.playbackExpectation = playbackExpectation
        }
    }

    public struct ReplayControl: Codable, Sendable, Equatable {
        public enum Kind: String, Codable, Sendable, Equatable {
            case interrupt
            case forceListenOn
            case forceListenOff
            case pause
            case resume
        }

        public let afterUnitSeq: UInt64
        public let kind: Kind

        public init(afterUnitSeq: UInt64, kind: Kind) {
            self.afterUnitSeq = afterUnitSeq
            self.kind = kind
        }
    }

    public let sessionID: String?
    public let listenProbScale: Double?
    public let hasVisionUnits: Bool
    public let hasDirectUnits: Bool
    public let hasSubUnitRaces: Bool
    public let hasPauseResume: Bool
    public let endsWhilePaused: Bool
    public let nonUserPauseReasons: [String]
    public let pushedAudioUnitCount: Int
    public let missingInputUnitSeqs: [UInt64]
    public let userInputRetained: Bool?
    public let hasCustomSystemPrompt: Bool?
    public let hasPersonaOverride: Bool?
    public let listenProbScaleChangedMidCall: Bool?
    public let units: [ReplayUnit]
    public let controls: [ReplayControl]

    public init(
        sessionID: String?,
        listenProbScale: Double?,
        hasVisionUnits: Bool,
        hasDirectUnits: Bool,
        hasSubUnitRaces: Bool,
        hasPauseResume: Bool = false,
        endsWhilePaused: Bool = false,
        nonUserPauseReasons: [String] = [],
        pushedAudioUnitCount: Int = 0,
        missingInputUnitSeqs: [UInt64] = [],
        userInputRetained: Bool? = nil,
        hasCustomSystemPrompt: Bool? = nil,
        hasPersonaOverride: Bool? = nil,
        listenProbScaleChangedMidCall: Bool? = nil,
        units: [ReplayUnit],
        controls: [ReplayControl]
    ) {
        self.sessionID = sessionID
        self.listenProbScale = listenProbScale
        self.hasVisionUnits = hasVisionUnits
        self.hasDirectUnits = hasDirectUnits
        self.hasSubUnitRaces = hasSubUnitRaces
        self.hasPauseResume = hasPauseResume
        self.endsWhilePaused = endsWhilePaused
        self.nonUserPauseReasons = nonUserPauseReasons
        self.pushedAudioUnitCount = pushedAudioUnitCount
        self.missingInputUnitSeqs = missingInputUnitSeqs
        self.userInputRetained = userInputRetained
        self.hasCustomSystemPrompt = hasCustomSystemPrompt
        self.hasPersonaOverride = hasPersonaOverride
        self.listenProbScaleChangedMidCall = listenProbScaleChangedMidCall
        self.units = units
        self.controls = controls
    }

    public static func build(from lines: [DuplexTraceLine], manifest: DuplexTraceManifest? = nil) -> DuplexTraceReplayPlan {
        struct UnitKey: Hashable { let epoch: UInt64; let unitSeq: UInt64 }
        struct PushedInfo {
            let meta: CapturedAudioMetadata?
            let forceListen: Bool
            let hasImage: Bool
        }

        var enqueuedHasImageFIFO: [Bool] = []
        var encodedVisionKeys: Set<UnitKey> = []
        var pushedByKey: [UnitKey: PushedInfo] = [:]
        var expectedOutcome: [UnitKey: DecisionOutcome] = [:]
        var expectedGenerated: [UnitKey: DiagnosticPCMSlice] = [:]
        var enqueuedAudioByKey: [UnitKey: (frames: UInt64, accepted: Bool)] = [:]
        var acceptedAudioKeys: Set<UnitKey> = []
        var pushedAudioUnitSeqs: Set<UInt64> = []
        var expectedPlayed: [UnitKey: UInt64] = [:]
        var explicitZeroPlayed: Set<UnitKey> = []
        var endedByBoundaryKeys: Set<UnitKey> = []
        var rawInputSlices: [DiagnosticPCMSlice] = []
        var controls: [ReplayControl] = []
        var lastPushedUnitSeq: UInt64 = 0
        var lastInterruptEpoch: UInt64?
        var hasVisionUnits = false
        var hasDirectUnits = false
        var hasSubUnitRaces = false
        var isPaused = false
        var nonUserPauseReasons: [String] = []
        var sessionID = manifest?.sessionID
        var pendingForceListenOn = false

        func markOpenAudioEndedByBoundary() {
            for key in acceptedAudioKeys {
                endedByBoundaryKeys.insert(key)
            }
        }

        func appendControl(_ kind: ReplayControl.Kind, at unitSeq: UInt64, interruptEpoch: UInt64? = nil) {
            let control = ReplayControl(afterUnitSeq: unitSeq, kind: kind)
            // Match a cut request and its receipt by the epoch being cut. Several
            // cuts can finish before the next unit, each advancing the epoch.
            if let interruptEpoch {
                guard lastInterruptEpoch != interruptEpoch else { return }
                lastInterruptEpoch = interruptEpoch
            } else if controls.last == control { return }
            controls.append(control)
        }

        for line in lines {
            switch line.payload {
            case .event(let event):
                if sessionID == nil { sessionID = event.sessionID }
                switch event.kind {
                case .captureUnitEnqueued(_, _, let hasImage):
                    enqueuedHasImageFIFO.append(hasImage)
                    if hasImage { hasVisionUnits = true }
                case .unitMetrics(let metrics) where metrics.encodedVision:
                    hasVisionUnits = true
                    if let seq = event.unitSeq {
                        encodedVisionKeys.insert(UnitKey(epoch: event.epoch, unitSeq: seq))
                    }
                case .captureQueueDiscarded(_, _, let reason):
                    if reason != "capture_backlog_overflow" {
                        enqueuedHasImageFIFO.removeAll()
                    }
                case .unitPushed(let meta, let forceListen, _, let isDirectUnit):
                    if isDirectUnit {
                        hasDirectUnits = true
                        continue
                    }
                    let hasImage: Bool
                    if meta?.isSyntheticSilence == true {
                        hasImage = false
                    } else if !enqueuedHasImageFIFO.isEmpty {
                        hasImage = enqueuedHasImageFIFO.removeFirst()
                    } else {
                        hasImage = false
                    }
                    if let seq = event.unitSeq {
                        lastPushedUnitSeq = seq
                        pushedAudioUnitSeqs.insert(seq)
                        pushedByKey[UnitKey(epoch: event.epoch, unitSeq: seq)] = PushedInfo(
                            meta: meta, forceListen: forceListen, hasImage: hasImage
                        )
                    }
                case .decision(let outcome, _, true, _):
                    if let seq = event.unitSeq {
                        expectedOutcome[UnitKey(epoch: event.epoch, unitSeq: seq)] = outcome
                    }
                case .audioEnqueued(let frameCount, _, let accepted) where frameCount > 0:
                    if let seq = event.unitSeq {
                        let key = UnitKey(epoch: event.epoch, unitSeq: seq)
                        let prev = enqueuedAudioByKey[key] ?? (0, false)
                        enqueuedAudioByKey[key] = (prev.frames &+ UInt64(frameCount), prev.accepted || accepted)
                        if accepted {
                            acceptedAudioKeys.insert(key)
                        }
                    }
                case .renderAdvanced(let playedFrames, _, true, _):
                    if let seq = event.unitSeq {
                        let key = UnitKey(epoch: event.epoch, unitSeq: seq)
                        if playedFrames > 0 {
                            expectedPlayed[key] = max(expectedPlayed[key] ?? 0, playedFrames)
                        } else {
                            explicitZeroPlayed.insert(key)
                        }
                    }
                case .playbackAckSent(let playedFrames):
                    if let seq = event.unitSeq {
                        let key = UnitKey(epoch: event.epoch, unitSeq: seq)
                        if playedFrames > 0 {
                            expectedPlayed[key] = max(expectedPlayed[key] ?? 0, playedFrames)
                        } else {
                            explicitZeroPlayed.insert(key)
                        }
                    }
                case .playbackAcked(let playedFrames, _, true, _):
                    if let seq = event.unitSeq {
                        let key = UnitKey(epoch: event.epoch, unitSeq: seq)
                        if playedFrames > 0 {
                            expectedPlayed[key] = max(expectedPlayed[key] ?? 0, playedFrames)
                        } else {
                            explicitZeroPlayed.insert(key)
                        }
                    }
                case .playbackFlushed(let fu, let fe, let ff, _):
                    if let fu, let fe, let ff {
                        let key = UnitKey(epoch: fe, unitSeq: fu)
                        if ff > 0 {
                            expectedPlayed[key] = max(expectedPlayed[key] ?? 0, ff)
                        } else {
                            explicitZeroPlayed.insert(key)
                        }
                    }
                    markOpenAudioEndedByBoundary()
                case .playbackFlushRequested, .playbackFlushNoOp, .sessionEnded:
                    markOpenAudioEndedByBoundary()
                case .suspended(_, true):
                    markOpenAudioEndedByBoundary()
                    pendingForceListenOn = false
                    if !isPaused {
                        isPaused = true
                        appendControl(.pause, at: lastPushedUnitSeq)
                    }
                case .sessionResumed:
                    if isPaused {
                        isPaused = false
                        appendControl(.resume, at: lastPushedUnitSeq)
                    }
                case .appIntervention(let reason):
                    markOpenAudioEndedByBoundary()
                    switch reason {
                    case .manualInterrupt, .userInputPreempt, .autoBargeInOverlap:
                        pendingForceListenOn = false
                        appendControl(.interrupt, at: lastPushedUnitSeq, interruptEpoch: event.epoch)
                    case .manualForceListen:
                        pendingForceListenOn = true
                        appendControl(.forceListenOn, at: lastPushedUnitSeq)
                    case .pause(let pauseReason):
                        pendingForceListenOn = false
                        if !isPaused {
                            isPaused = true
                            appendControl(.pause, at: lastPushedUnitSeq)
                            if pauseReason != .userPaused {
                                nonUserPauseReasons.append(String(describing: pauseReason))
                            }
                        }
                    case .routePrivateToPublic, .captureBacklog, .replyTimeout, .captureInterrupted:
                        pendingForceListenOn = false
                        if !isPaused {
                            isPaused = true
                            appendControl(.pause, at: lastPushedUnitSeq)
                            nonUserPauseReasons.append(String(describing: reason))
                        }
                    case .sessionEnd:
                        pendingForceListenOn = false
                    }
                case .forceListenChanged(let enabled, _):
                    pendingForceListenOn = false
                    if isPaused {
                        hasSubUnitRaces = true
                    } else {
                        appendControl(enabled ? .forceListenOn : .forceListenOff, at: lastPushedUnitSeq)
                    }
                case .interrupted(let previousEpoch, _, _, true):
                    markOpenAudioEndedByBoundary()
                    if isPaused {
                        hasSubUnitRaces = true
                    } else if !pendingForceListenOn {
                        appendControl(.interrupt, at: lastPushedUnitSeq, interruptEpoch: previousEpoch)
                    }
                    pendingForceListenOn = false
                case .controlCompleted(let op, _, _):
                    if op == "force_listen_off" {
                        if isPaused {
                            hasSubUnitRaces = true
                        } else {
                            appendControl(.forceListenOff, at: lastPushedUnitSeq)
                        }
                    } else if op.hasSuffix("_superseded") {
                        hasSubUnitRaces = true
                    }
                case .staleOutputDiscarded:
                    hasSubUnitRaces = true
                default:
                    break
                }
            case .pcm(let slice):
                switch slice.channel {
                case .userInput16k:
                    rawInputSlices.append(slice)
                case .generated24k:
                    if let seq = slice.unitSeq {
                        let key = UnitKey(epoch: slice.epoch, unitSeq: seq)
                        if let existing = expectedGenerated[key], existing.accepted, !slice.accepted {
                            // Prefer accepted generated slice when both accepted and unaccepted exist.
                        } else {
                            expectedGenerated[key] = slice
                        }
                        if slice.accepted && slice.frameCount > 0 {
                            acceptedAudioKeys.insert(key)
                        }
                    }
                default:
                    break
                }
            }
        }

        let units: [ReplayUnit] = rawInputSlices.compactMap { slice in
            guard let seq = slice.unitSeq else { return nil }
            let key = UnitKey(epoch: slice.epoch, unitSeq: seq)
            guard slice.accepted, let info = pushedByKey[key] else { return nil }
            let gen = expectedGenerated[key]
            let generatedAudio: ReplayGeneratedAudioExpectation
            if let gen {
                generatedAudio = .retained(slice: gen, accepted: gen.accepted)
            } else if let enq = enqueuedAudioByKey[key], enq.frames > 0 {
                generatedAudio = .generatedButUnretained(expectedFrames: enq.frames, accepted: enq.accepted)
            } else {
                generatedAudio = .none
            }
            let expectation: ReplayPlaybackExpectation
            if !acceptedAudioKeys.contains(key) {
                expectation = .noAudio
            } else if let played = expectedPlayed[key], played > 0 {
                expectation = .frames(played)
            } else if endedByBoundaryKeys.contains(key) || explicitZeroPlayed.contains(key) {
                expectation = .unplayed
            } else {
                expectation = .missingEvidence
            }
            return ReplayUnit(
                unitSeq: seq,
                epoch: slice.epoch,
                byteOffset: slice.byteOffset,
                byteLength: slice.byteLength,
                realFrames: info.meta?.realFrames ?? slice.frameCount,
                paddedFrames: info.meta?.paddedFrames ?? 0,
                isSyntheticSilence: info.meta?.isSyntheticSilence ?? false,
                forceListen: info.forceListen,
                hasImage: info.hasImage || encodedVisionKeys.contains(key),
                expectedOutcome: expectedOutcome[key],
                expectedGeneratedOffset: (gen?.accepted == true) ? gen?.byteOffset : nil,
                expectedGeneratedLength: (gen?.accepted == true) ? gen?.byteLength : nil,
                generatedAudio: generatedAudio,
                playbackExpectation: expectation
            )
        }

        let inputUnitSeqSet = Set(units.map(\.unitSeq))
        let missingInputUnitSeqs = pushedAudioUnitSeqs.subtracting(inputUnitSeqSet).sorted()
        let userInputRetained = manifest?.tracks.first(where: { $0.channel == .userInput16k })?.retained
        let hasPauseResume = controls.contains { $0.kind == .pause || $0.kind == .resume }
        return DuplexTraceReplayPlan(
            sessionID: sessionID,
            listenProbScale: manifest?.listenProbScale,
            hasVisionUnits: hasVisionUnits,
            hasDirectUnits: hasDirectUnits,
            hasSubUnitRaces: hasSubUnitRaces,
            hasPauseResume: hasPauseResume,
            endsWhilePaused: isPaused,
            nonUserPauseReasons: nonUserPauseReasons,
            pushedAudioUnitCount: pushedAudioUnitSeqs.count,
            missingInputUnitSeqs: missingInputUnitSeqs,
            userInputRetained: userInputRetained,
            hasCustomSystemPrompt: manifest?.hasCustomSystemPrompt,
            hasPersonaOverride: manifest?.hasPersonaOverride,
            listenProbScaleChangedMidCall: manifest?.listenProbScaleChangedMidCall,
            units: units,
            controls: controls
        )
    }
}
