import Foundation
import Testing
@testable import SidelampDuplexCore

@Suite("DuplexTraceAnalyzer & Bundle Schema")
struct DuplexTraceAnalyzerTests {
    @Test func playbackSupplySeparatesStallsAndBoundaries() throws {
        let times: [UInt64] = [0, 949, 1823, 2957, 3854, 4957]
        var lines = times.enumerated().map { index, ms in
            Self.ev(UInt64(index + 1), ns: ms * 1_000_000, unit: UInt64(index),
                    .audioEnqueued(frameCount: index == 0 || index == 5 ? 20160 : 24000,
                                   final: index == 5, accepted: true))
        }
        let start = DuplexDiagnosticEvent.Kind.audioEnqueued(frameCount: 24000, final: false, accepted: true)
        let end = DuplexDiagnosticEvent.Kind.audioEnqueued(frameCount: 120, final: true, accepted: true)
        lines += [Self.ev(7, ns: 10_000_000_000, unit: 7, start),
                  Self.ev(8, ns: 10_100_000_000, unit: 8, end),
                  Self.ev(9, ns: 11_000_000_000, unit: 9, start),
                  Self.ev(10, ns: 11_100_000_000, .playbackFlushRequested(observableHost: true)),
                  Self.ev(11, ns: 20_000_000_000, epoch: 2, unit: 10, end)]
        let turns = try #require(PlaybackSupply.analyze(lines, droppedEvents: 0))
        try #require(turns.count == 4)
        #expect(turns[0]?.gapsMs == [109, 8])
        #expect(turns[0]?.requiredStartMs == 117)
        #expect(turns[1]?.gapsMs == [])
        #expect(turns[2] == nil)
        #expect(turns[3]?.requiredStartMs == 0)
        #expect(PlaybackSupply.analyze(lines, droppedEvents: 1) == nil)
        lines.remove(at: 2)
        #expect(PlaybackSupply.analyze(lines, droppedEvents: 0) == nil)
    }

    private static let testProvenance = MeasurementProvenance(
        runtime: .fixture,
        capture: .injectedTestInput,
        render: .injectedTestRender
    )

    private static func makeManifest(
        sessionID: String = "TEST-SESSION",
        numer: UInt32 = 125,
        denom: UInt32 = 3,
        tracks: [DuplexTraceTrackManifest] = [],
        eventCount: UInt64 = 0,
        pcmSliceCount: UInt64 = 0,
        lastSeq: UInt64 = 0,
        finalizedCleanly: Bool = true
    ) -> DuplexTraceManifest {
        DuplexTraceManifest(
            sessionID: sessionID,
            startedAt: Date(timeIntervalSince1970: 1_700_000_000.123),
            monotonicOriginNs: 1_000_000_000,
            machTimebaseNumer: numer,
            machTimebaseDenom: denom,
            provenance: testProvenance,
            executor: "trace-fixture",
            tracks: tracks,
            eventCount: eventCount,
            pcmSliceCount: pcmSliceCount,
            lastSeq: lastSeq,
            finalizedCleanly: finalizedCleanly
        )
    }

    private static func ev(
        _ seq: UInt64,
        ns: UInt64,
        epoch: UInt64 = 1,
        unit: UInt64? = nil,
        _ kind: DuplexDiagnosticEvent.Kind
    ) -> DuplexTraceLine {
        .event(
            seq: seq,
            DuplexDiagnosticEvent(
                wallTime: Date(timeIntervalSince1970: 1_700_000_000.0 + Double(ns) / 1_000_000_000.0),
                monotonicNs: ns,
                sessionID: "TEST-SESSION",
                epoch: epoch,
                unitSeq: unit,
                provenance: testProvenance,
                kind: kind
            )
        )
    }

    private static func obs(
        blockSeq: UInt64,
        range: AudioSampleRange? = nil,
        blocksSinceLastDrain: UInt64,
        source: MeterSampleSource = .poll,
        gen: UInt64? = 1,
        underrun: UInt64? = 0,
        droppedAdvance: UInt64? = 0,
        droppedRecording: UInt64? = 0
    ) -> CaptureMeterObservation {
        CaptureMeterObservation(
            blockSeq: blockSeq,
            sampleRange: range,
            blocksSinceLastDrain: blocksSinceLastDrain,
            totalCapturedSamples16k: range?.end ?? 0,
            captureProvenance: .injectedTestInput,
            underrunFrames: underrun,
            droppedAdvanceCount: droppedAdvance,
            renderProvenance: .injectedTestRender,
            meterSource: source,
            captureGeneration: gen,
            droppedRecordingFrames: droppedRecording
        )
    }

    struct MeterClassificationCase: Sendable, CustomTestStringConvertible {
        let name: String
        let obs1: CaptureMeterObservation?
        let obs2: CaptureMeterObservation?
        let tick2Ns: UInt64
        let interruptNs: UInt64
        let expectedCategories: [TruncationCause]
        let expectedSameBlockSeq: Bool?
        let expectedTick2IsFresh: Bool?

        var testDescription: String { name }
    }

    private static let meterClassificationCases: [MeterClassificationCase] = [
        .init(
            name: "duplicate blockSeq with zero blocksSinceLastDrain",
            obs1: obs(blockSeq: 5, range: .init(start: 6400, end: 8000), blocksSinceLastDrain: 1),
            obs2: obs(blockSeq: 5, range: .init(start: 6400, end: 8000), blocksSinceLastDrain: 0),
            tick2Ns: 183_000_000, interruptNs: 184_000_000,
            expectedCategories: [.duplicateMeterRead], expectedSameBlockSeq: true, expectedTick2IsFresh: false
        ),
        .init(
            name: "fresh overlap advancing blockSeq",
            obs1: obs(blockSeq: 5, range: .init(start: 6400, end: 8000), blocksSinceLastDrain: 1),
            obs2: obs(blockSeq: 6, range: .init(start: 8000, end: 9600), blocksSinceLastDrain: 1),
            tick2Ns: 183_000_000, interruptNs: 184_000_000,
            expectedCategories: [.freshMeterOverlap], expectedSameBlockSeq: false, expectedTick2IsFresh: nil
        ),
        .init(
            name: "playbackFlush meter source",
            obs1: obs(blockSeq: 5, blocksSinceLastDrain: 1),
            obs2: obs(blockSeq: 5, blocksSinceLastDrain: 0, source: .playbackFlush),
            tick2Ns: 110_000_000, interruptNs: 111_000_000,
            expectedCategories: [.duplicateMeterRead], expectedSameBlockSeq: nil, expectedTick2IsFresh: nil
        ),
        .init(
            name: "blockSeq==0 sentinel",
            obs1: obs(blockSeq: 0, blocksSinceLastDrain: 0),
            obs2: obs(blockSeq: 0, blocksSinceLastDrain: 0),
            tick2Ns: 183_000_000, interruptNs: 184_000_000,
            expectedCategories: [.unobservableMeter, .indeterminate], expectedSameBlockSeq: nil, expectedTick2IsFresh: nil
        ),
        .init(
            name: "missing observation (FakeMediaHost)",
            obs1: nil, obs2: nil,
            tick2Ns: 183_000_000, interruptNs: 184_000_000,
            expectedCategories: [.unobservableMeter, .indeterminate], expectedSameBlockSeq: nil, expectedTick2IsFresh: nil
        ),
    ]

    @Test("Distinguishes duplicate meter read, fresh overlap, playbackFlush, missing observation, and blockSeq==0 sentinel",
          arguments: meterClassificationCases)
    func autoBargeInMeterClassifications(_ testCase: MeterClassificationCase) {
        let loud = WaveLevelSample(you: 0.20, model: 0.20, overlap: true)
        let lines = [
            Self.ev(1, ns: 100_000_000, .meterSample(sample: loud, observation: testCase.obs1, overlapTicksAfter: 1, triggeredAutoInterrupt: false)),
            Self.ev(2, ns: testCase.tick2Ns, .meterSample(sample: loud, observation: testCase.obs2, overlapTicksAfter: 2, triggeredAutoInterrupt: true)),
            Self.ev(3, ns: testCase.interruptNs, .appIntervention(reason: .autoBargeInOverlap)),
        ]
        let report = DuplexTraceAnalyzer.analyze(lines: lines, manifest: Self.makeManifest())
        #expect(report.truncations.count == 1)
        #expect(report.truncations[0].categories == testCase.expectedCategories)
        if let expectedSameBlockSeq = testCase.expectedSameBlockSeq {
            #expect(report.truncations[0].meterEvidence?.sameBlockSeq == expectedSameBlockSeq)
        } else if testCase.obs1?.blockSeq == 0 {
            #expect(report.truncations[0].meterEvidence?.sameBlockSeq == nil)
        }
        if let expectedTick2IsFresh = testCase.expectedTick2IsFresh {
            #expect(report.truncations[0].meterEvidence?.tick2IsFresh == expectedTick2IsFresh)
        }
    }

    @Test("Scopes sampleRange continuity to captureGeneration so pause/resume reset is not flagged")
    func captureGenerationAndSampleAnomalies() {
        let lines = [
            Self.ev(1, ns: 1_000_000_000, .captureUnitEnqueued(metadata: .init(sampleRange: .init(start: 0, end: 16_000), realFrames: 16_000, captureProvenance: .injectedTestInput, captureGeneration: 1), queueDepthAfter: 1, hasImage: false)),
            Self.ev(2, ns: 2_000_000_000, .captureUnitEnqueued(metadata: .init(sampleRange: .init(start: 16_000, end: 32_000), realFrames: 16_000, captureProvenance: .injectedTestInput, captureGeneration: 1), queueDepthAfter: 1, hasImage: false)),
            // Pause & resume: fresh captureGeneration=2 starts back at 0 -> NOT an overlap!
            Self.ev(3, ns: 3_000_000_000, .appIntervention(reason: .pause(.userPaused))),
            Self.ev(4, ns: 4_000_000_000, .sessionResumed),
            Self.ev(5, ns: 5_000_000_000, .captureUnitEnqueued(metadata: .init(sampleRange: .init(start: 0, end: 16_000), realFrames: 16_000, captureProvenance: .injectedTestInput, captureGeneration: 2), queueDepthAfter: 1, hasImage: false)),
            // Same generation=2 gap: skips [16000, 20000).
            Self.ev(6, ns: 6_000_000_000, .captureUnitEnqueued(metadata: .init(sampleRange: .init(start: 20_000, end: 36_000), realFrames: 16_000, captureProvenance: .injectedTestInput, captureGeneration: 2), queueDepthAfter: 1, hasImage: false)),
            // Same generation=2 overlap: rewinds to 32000.
            Self.ev(7, ns: 7_000_000_000, .captureUnitEnqueued(metadata: .init(sampleRange: .init(start: 32_000, end: 48_000), realFrames: 16_000, captureProvenance: .injectedTestInput, captureGeneration: 2), queueDepthAfter: 1, hasImage: false)),
        ]
        let report = DuplexTraceAnalyzer.analyze(lines: lines, manifest: Self.makeManifest())
        #expect(report.integrity.sampleAnomalies.count == 2)
        #expect(report.integrity.sampleAnomalies[0].kind == .gap)
        #expect(report.integrity.sampleAnomalies[0].deltaFrames == 4_000)
        #expect(report.integrity.sampleAnomalies[0].captureGeneration == 2)
        #expect(report.integrity.sampleAnomalies[1].kind == .overlap)
        #expect(report.integrity.sampleAnomalies[1].deltaFrames == 4_000)
    }

    @Test("Counts underrunDuringPendingPlayback only during active rendering FIFO window (drain-window heuristic)")
    func turnEndSilenceVsPendingUnderrun() {
        let quiet = WaveLevelSample(you: 0, model: 0)
        let lines = [
            // Idle silence before turn -> total increases, pending stays 0.
            Self.ev(1, ns: 100_000_000, .meterSample(sample: quiet, observation: Self.obs(blockSeq: 1, blocksSinceLastDrain: 1, underrun: 500), overlapTicksAfter: 0, triggeredAutoInterrupt: false)),
            Self.ev(2, ns: 183_000_000, .meterSample(sample: quiet, observation: Self.obs(blockSeq: 2, blocksSinceLastDrain: 1, underrun: 900), overlapTicksAfter: 0, triggeredAutoInterrupt: false)),
            // Enqueued before first renderAdvanced -> still not actively rendering; pre-render silence (900->1000) excluded.
            Self.ev(3, ns: 200_000_000, unit: 1, .audioEnqueued(frameCount: 2400, final: false, accepted: true)),
            Self.ev(4, ns: 220_000_000, unit: 1, .renderAdvanced(playedFrames: 1200, render: RenderAdvanceMetadata(underrunFrames: 1000, renderProvenance: .injectedTestRender), accepted: true, ignoredReason: nil)),
            // Actively rendering u1 -> +300 counted.
            Self.ev(5, ns: 283_000_000, .meterSample(sample: quiet, observation: Self.obs(blockSeq: 3, blocksSinceLastDrain: 1, underrun: 1300), overlapTicksAfter: 0, triggeredAutoInterrupt: false)),
            Self.ev(6, ns: 300_000_000, unit: 1, .renderAdvanced(playedFrames: 2400, render: nil, accepted: true, ignoredReason: nil)),
            // Final turn unit completes -> empties FIFO; subsequent idle silence is not pending underrun.
            Self.ev(7, ns: 400_000_000, unit: 2, .audioEnqueued(frameCount: 1200, final: true, accepted: true)),
            Self.ev(8, ns: 450_000_000, unit: 2, .renderAdvanced(playedFrames: 1200, render: nil, accepted: true, ignoredReason: nil)),
            Self.ev(9, ns: 533_000_000, .meterSample(sample: quiet, observation: Self.obs(blockSeq: 4, blocksSinceLastDrain: 1, underrun: 3200), overlapTicksAfter: 0, triggeredAutoInterrupt: false)),
        ]
        let report = DuplexTraceAnalyzer.analyze(lines: lines, manifest: Self.makeManifest())
        #expect(report.integrity.underrunFramesTotal == 3200)
        #expect(report.integrity.underrunDuringPendingPlayback == 300)
        #expect(report.notes.contains { $0.contains("drain-window heuristic") })
        #expect(report.truncations.isEmpty)
    }

    @Test("Supports multi-label truncation, staleOutputDiscarded, missingRenderWithoutCut, and external reasons")
    func multiLabelAndAllTruncationCauses() {
        let loud = WaveLevelSample(you: 0.3, model: 0.2, overlap: true)
        let lines = [
            Self.ev(1, ns: 1_000_000_000, .captureUnitEnqueued(metadata: .init(sampleRange: .init(start: 0, end: 16_000), realFrames: 16_000, captureProvenance: .injectedTestInput, captureGeneration: 1, enqueuedMonotonicNs: 1_000_000_000), queueDepthAfter: 2, hasImage: false)),
            Self.ev(2, ns: 1_400_000_000, unit: 1, .unitPushed(metadata: .init(sampleRange: .init(start: 0, end: 16_000), realFrames: 16_000, captureProvenance: .injectedTestInput, captureGeneration: 1, enqueuedMonotonicNs: 1_000_000_000, oldestBufferedAgeNs: 400_000_000), forceListen: false, queueDepthAfter: 1, isDirectUnit: false)),
            Self.ev(3, ns: 2_600_000_000, unit: 1, .unitMetrics(LiveUnitMetrics(msUnitWall: 1200.0, rtf: 1.2))),
            Self.ev(4, ns: 2_700_000_000, .meterSample(sample: loud, observation: Self.obs(blockSeq: 10, blocksSinceLastDrain: 1, droppedAdvance: 2, droppedRecording: 128), overlapTicksAfter: 1, triggeredAutoInterrupt: false)),
            // 400ms poll stall + duplicate blockSeq=10
            Self.ev(5, ns: 3_100_000_000, .meterSample(sample: loud, observation: Self.obs(blockSeq: 10, blocksSinceLastDrain: 0, droppedAdvance: 2, droppedRecording: 128), overlapTicksAfter: 2, triggeredAutoInterrupt: true)),
            Self.ev(6, ns: 3_105_000_000, .captureQueueDiscarded(droppedUnits: 1, sampleRanges: [.init(start: 16_000, end: 32_000)], reason: "capture_backlog_overflow")),
            Self.ev(7, ns: 3_110_000_000, .appIntervention(reason: .autoBargeInOverlap)),
            Self.ev(8, ns: 3_120_000_000, epoch: 2, .interrupted(previousEpoch: 1, newEpoch: 2, trace: InterruptTrace(interrupted: true, replay: ReplayTrace(mode: .checkpoint, confirmedThrough: 0, replayedUnits: 1, droppedSpeechUnits: 1)), accepted: true)),
            // Late stale speaking output discarded
            Self.ev(9, ns: 3_200_000_000, epoch: 1, unit: 1, .staleOutputDiscarded(outputEpoch: 1, currentEpoch: 2, paused: false, outcome: .speak, outputAudioFrames: 2400, trace: nil, stages: nil, inputRealFrames: 16_000, inputPaddedFrames: 0)),
            // Capture backlog + reply timeout + manual + captureInterrupted
            Self.ev(10, ns: 6_000_000_000, epoch: 2, .appIntervention(reason: .captureBacklog)),
            Self.ev(11, ns: 9_000_000_000, epoch: 2, .appIntervention(reason: .replyTimeout)),
            Self.ev(12, ns: 12_000_000_000, epoch: 2, .appIntervention(reason: .captureInterrupted)),
            // Unattributed accepted interrupt
            Self.ev(13, ns: 15_000_000_000, epoch: 3, .interrupted(previousEpoch: 2, newEpoch: 3, trace: nil, accepted: true)),
            // Enqueued audio never rendered and never flushed/interrupted -> missingRenderWithoutCut
            Self.ev(14, ns: 16_000_000_000, epoch: 3, unit: 2, .audioEnqueued(frameCount: 2400, final: true, accepted: true)),
            Self.ev(15, ns: 17_000_000_000, epoch: 3, .sessionEnded),
        ]
        let report = DuplexTraceAnalyzer.analyze(lines: lines, manifest: Self.makeManifest())
        #expect(report.integrity.droppedAdvanceCountDelta == 2)
        #expect(report.integrity.droppedRecordingFramesDelta == 128)
        #expect(report.integrity.captureQueueDiscardedUnits == 1)
        #expect(report.latency.slowUnitsOverThreshold == 1)
        #expect(report.latency.queueWaitLagCount == 1)
        #expect(report.latency.meterPollStallCount == 1)

        let auto = report.truncations.first { $0.reason == .autoBargeInOverlap }
        #expect(auto?.categories.contains(.duplicateMeterRead) == true)
        #expect(auto?.categories.contains(.audioDropOrGap) == true)
        #expect(auto?.categories.contains(.processingLag) == true)
        #expect(auto?.replayMode == .checkpoint)
        #expect(auto?.epochAfter == 2)

        let stale = report.truncations.first { $0.categories.contains(.staleOutputDiscarded) }
        #expect(stale?.categories.contains(.processingLag) == true)

        let backlog = report.truncations.first { $0.reason == .captureBacklog }
        #expect(backlog?.categories.contains(.processingLag) == true)
        #expect(backlog?.categories.contains(.audioDropOrGap) == true)

        let timeout = report.truncations.first { $0.reason == .replyTimeout }
        #expect(timeout?.categories.contains(.processingLag) == true)

        let capInt = report.truncations.first { $0.reason == .captureInterrupted }
        #expect(capInt?.categories.contains(.intentionalOrExternal) == true)

        let missing = report.generatedVsRendered.first { $0.unitSeq == 2 }
        #expect(missing?.missingRenderWithoutCut == true)
        #expect(report.truncations.contains { $0.unitSeq == 2 && $0.categories.contains(.audioDropOrGap) && $0.reason == nil })
    }

    @Test("Flags out-of-bounds PCM slices, missing files, manifest mismatches, and non-monotonic sequences")
    func pcmSliceBoundsAndManifestValidation() {
        let sliceOK = DiagnosticPCMSlice(sessionID: "S", epoch: 1, unitSeq: 1, channel: .userInput16k, byteOffset: 0, byteLength: 100)
        let sliceOOB = DiagnosticPCMSlice(sessionID: "S", epoch: 1, unitSeq: 2, channel: .userInput16k, byteOffset: 80, byteLength: 50)
        let sliceMissing = DiagnosticPCMSlice(sessionID: "S", epoch: 1, unitSeq: 1, channel: .generated24k, byteOffset: 0, byteLength: 16)
        let manifest = Self.makeManifest(
            tracks: [
                DuplexTraceTrackManifest(channel: .userInput16k, retained: true, byteCount: 120, sliceCount: 2),
            ],
            eventCount: 2,
            pcmSliceCount: 3,
            lastSeq: 4
        )
        let lines: [DuplexTraceLine] = [
            .pcm(seq: 1, sliceOK),
            .pcm(seq: 2, sliceOOB),
            .pcm(seq: 2, sliceMissing), // non-monotonic seq
            Self.ev(3, ns: 200, .sessionReady),
            Self.ev(4, ns: 100, .sessionEnded), // non-monotonic monotonicNs
        ]
        let report = DuplexTraceAnalyzer.analyze(
            lines: lines,
            manifest: manifest,
            actualFileSizes: ["user-16k.pcm": 100],
            config: DuplexTraceAnalyzerConfig(expectedUnitFrames16k: 0)
        )
        #expect(report.integrity.pcmSliceMismatches == 3)
        #expect(report.integrity.nonMonotonicSeqs == 1)
        #expect(report.integrity.nonMonotonicEvents == 1)
        #expect(report.integrity.hasErrors)
    }

    @Test("Codec rejects malformed JSONL, blank interior lines, invalid UTF-8, bad manifest, and unsupported schemaVersion")
    func codecValidationAndMachTimebase() throws {
        // Fractional-second wallTime round-trip.
        let original = Self.ev(1, ns: 123_456_789, .sessionReady)
        let encoded = try DuplexTraceCodec.makeEncoder().encode(original) + Data([0x0a])
        let parsed = try DuplexTraceCodec.parseJSONL(encoded)
        #expect(parsed.count == 1)
        if case .event(let decodedEv) = parsed[0].payload, case .event(let origEv) = original.payload {
            #expect(abs(decodedEv.wallTime.timeIntervalSince(origEv.wallTime)) < 0.002)
        } else {
            Issue.record("Expected event payload")
        }

        // Malformed JSONL.
        #expect(throws: DuplexTraceCodecError.self) {
            _ = try DuplexTraceCodec.parseJSONL(Data("{\"not\":\"valid\"}\n".utf8))
        }
        // Blank interior line.
        #expect(throws: DuplexTraceCodecError.self) {
            _ = try DuplexTraceCodec.parseJSONL(encoded + Data([0x0a]) + encoded)
        }
        // Invalid UTF-8.
        #expect(throws: DuplexTraceCodecError.self) {
            _ = try DuplexTraceCodec.parseJSONL(Data([0xff, 0xfe, 0x0a]))
        }
        // Unsupported schemaVersion.
        let badSchema = DuplexTraceManifest(
            schemaVersion: 99,
            sessionID: "S",
            startedAt: .now,
            monotonicOriginNs: 0,
            machTimebaseNumer: 1,
            machTimebaseDenom: 1,
            provenance: Self.testProvenance
        )
        let badSchemaData = try DuplexTraceCodec.makeEncoder().encode(badSchema)
        #expect(throws: DuplexTraceCodecError.unsupportedSchemaVersion(99)) {
            _ = try DuplexTraceCodec.decodeManifest(badSchemaData)
        }
        // Zero machTimebaseDenom.
        let badDenom = Self.makeManifest(numer: 125, denom: 0)
        let badDenomData = try DuplexTraceCodec.makeEncoder().encode(badDenom)
        #expect(throws: DuplexTraceCodecError.self) {
            _ = try DuplexTraceCodec.decodeManifest(badDenomData)
        }
        // Overflow-safe Mach hostTime conversion.
        #expect(DuplexTraceCodec.machHostTimeToNanoseconds(24_000_000, numer: 125, denom: 3) == 1_000_000_000)
        #expect(DuplexTraceCodec.machHostTimeToNanoseconds(10, numer: 125, denom: 0) == nil)
        #expect(DuplexTraceCodec.machHostTimeToNanoseconds(UInt64.max, numer: 125, denom: 3) == nil)
        #expect(DuplexTraceCodec.machHostTimeToNanoseconds(UInt64.max, numer: 1, denom: 1) == UInt64.max)
    }

    struct CapturePolicyEnabledCase: Sendable {
        let isDebugBuild: Bool
        let envValue: String?
        let expected: Bool
    }

    @Test("DuplexTraceCapturePolicy.isEnabled honors D31 defaults and environment override",
          arguments: [
              CapturePolicyEnabledCase(isDebugBuild: true, envValue: nil, expected: true),
              CapturePolicyEnabledCase(isDebugBuild: false, envValue: nil, expected: true),
              CapturePolicyEnabledCase(isDebugBuild: true, envValue: "0", expected: false),
              CapturePolicyEnabledCase(isDebugBuild: false, envValue: "1", expected: true),
          ])
    func capturePolicyEnabledTable(_ row: CapturePolicyEnabledCase) {
        let env = row.envValue.map { ["SIDELAMP_DIAGNOSTIC_TRACE": $0] } ?? [:]
        #expect(DuplexTraceCapturePolicy.isEnabled(isDebugBuild: row.isDebugBuild, environment: env) == row.expected)
        #expect(DuplexTraceCapturePolicy.environmentOverride(environment: env) == row.envValue.map { $0 == "1" })
    }

    struct CapturePolicySessionCase: Sendable, CustomTestStringConvertible {
        let label: String
        let policyEnabled: Bool
        let hasDir: Bool
        let isPreview: Bool
        let isTemporary: Bool
        let isAmbient: Bool
        let isScreenLocked: Bool
        let isAppLocked: Bool
        let expected: Bool
        var testDescription: String { label }
    }

    @Test("DuplexTraceCapturePolicy.shouldRecordSession gates preview, temp, unified ambient, and lock states",
          arguments: [
              CapturePolicySessionCase(label: "focused ordinary", policyEnabled: true, hasDir: true, isPreview: false, isTemporary: false, isAmbient: false, isScreenLocked: false, isAppLocked: false, expected: true),
              CapturePolicySessionCase(label: "policy disabled", policyEnabled: false, hasDir: true, isPreview: false, isTemporary: false, isAmbient: false, isScreenLocked: false, isAppLocked: false, expected: false),
              CapturePolicySessionCase(label: "no persistence dir", policyEnabled: true, hasDir: false, isPreview: false, isTemporary: false, isAmbient: false, isScreenLocked: false, isAppLocked: false, expected: false),
              CapturePolicySessionCase(label: "preview scenario", policyEnabled: true, hasDir: true, isPreview: true, isTemporary: false, isAmbient: false, isScreenLocked: false, isAppLocked: false, expected: false),
              CapturePolicySessionCase(label: "temporary chat", policyEnabled: true, hasDir: true, isPreview: false, isTemporary: true, isAmbient: false, isScreenLocked: false, isAppLocked: false, expected: false),
              // D31 unified session: ambient-started ordinary sessions record diagnostics like focused calls.
              CapturePolicySessionCase(label: "unified ambient", policyEnabled: true, hasDir: true, isPreview: false, isTemporary: false, isAmbient: true, isScreenLocked: false, isAppLocked: false, expected: true),
              CapturePolicySessionCase(label: "screen locked", policyEnabled: true, hasDir: true, isPreview: false, isTemporary: false, isAmbient: false, isScreenLocked: true, isAppLocked: false, expected: false),
              CapturePolicySessionCase(label: "app locked", policyEnabled: true, hasDir: true, isPreview: false, isTemporary: false, isAmbient: false, isScreenLocked: false, isAppLocked: true, expected: false),
          ])
    func capturePolicySessionTruthTable(_ row: CapturePolicySessionCase) {
        #expect(
            DuplexTraceCapturePolicy.shouldRecordSession(
                policyEnabled: row.policyEnabled,
                hasPersistenceDirectory: row.hasDir,
                isPreviewScenario: row.isPreview,
                isTemporary: row.isTemporary,
                isAmbient: row.isAmbient,
                isScreenLocked: row.isScreenLocked,
                isAppLocked: row.isAppLocked
            ) == row.expected
        )
    }

    @Test("Vision encoded outside the capture FIFO is not replayable as audio alone")
    func visionToolResultInSilentUnit() {
        let lines: [DuplexTraceLine] = [
            Self.ev(1, ns: 10, epoch: 2, unit: 1, .unitPushed(metadata: nil, forceListen: false, queueDepthAfter: 0, isDirectUnit: false)),
            .pcm(seq: 2, DiagnosticPCMSlice(sessionID: "S", epoch: 2, unitSeq: 1, channel: .userInput16k, byteOffset: 0, byteLength: 32_000)),
            Self.ev(3, ns: 20, epoch: 2, unit: 1, .unitMetrics(.init(visionFrame: .encoded, imageTokens: 63))),
        ]
        let plan = DuplexTraceReplayPlan.build(from: lines)
        #expect(plan.hasVisionUnits && plan.units.first?.hasImage == true)
        #expect(DuplexTraceAnalyzer.analyze(lines: lines, manifest: Self.makeManifest()).hasVisionUnits)
    }

    @Test("ReplayPlan captures pre-unit-1 forceListen (afterUnitSeq=0) and distinguishes noAudio, frames, unplayed, and missingEvidence")
    func preUnit1ForceListenAndPlaybackExpectations() {
        let lines: [DuplexTraceLine] = [
            Self.ev(1, ns: 10, .sessionStarted(isTemporary: false, isAmbient: false)),
            Self.ev(2, ns: 20, .sessionReady),
            // Pre-unit-1 forceListen(true) before any unit is pushed -> afterUnitSeq == 0.
            Self.ev(3, ns: 30, .appIntervention(reason: .manualForceListen)),
            Self.ev(4, ns: 40, epoch: 2, .interrupted(previousEpoch: 1, newEpoch: 2, trace: nil, accepted: true)),
            Self.ev(5, ns: 50, epoch: 2, .forceListenChanged(enabled: true, reason: .manualForceListen)),
            // Unit 1 pushed while forceListen == true, listen outcome (noAudio).
            Self.ev(6, ns: 60, epoch: 2, unit: 1, .unitPushed(metadata: nil, forceListen: true, queueDepthAfter: 0, isDirectUnit: false)),
            .pcm(seq: 7, DiagnosticPCMSlice(sessionID: "S", epoch: 2, unitSeq: 1, channel: .userInput16k, byteOffset: 0, byteLength: 32_000)),
            Self.ev(8, ns: 70, epoch: 2, unit: 1, .decision(outcome: .listen, trace: nil, accepted: true, ignoredReason: nil)),
            Self.ev(9, ns: 80, epoch: 2, .forceListenChanged(enabled: false, reason: .manualForceListen)),
            // Unit 2 speaks 2400 frames, partial render 600 frames -> .frames(600).
            Self.ev(10, ns: 90, epoch: 2, unit: 2, .unitPushed(metadata: nil, forceListen: false, queueDepthAfter: 0, isDirectUnit: false)),
            .pcm(seq: 11, DiagnosticPCMSlice(sessionID: "S", epoch: 2, unitSeq: 2, channel: .userInput16k, byteOffset: 32_000, byteLength: 32_000)),
            Self.ev(12, ns: 100, epoch: 2, unit: 2, .audioEnqueued(frameCount: 2400, final: false, accepted: true)),
            .pcm(seq: 13, DiagnosticPCMSlice(sessionID: "S", epoch: 2, unitSeq: 2, channel: .generated24k, byteOffset: 0, byteLength: 4800, accepted: true)),
            Self.ev(14, ns: 110, epoch: 2, unit: 2, .renderAdvanced(playedFrames: 600, render: nil, accepted: true, ignoredReason: nil)),
            // Unit 3 speaks 2400 frames, interrupted at 0 rendered frames before first render advance -> .unplayed.
            Self.ev(15, ns: 120, epoch: 2, unit: 3, .unitPushed(metadata: nil, forceListen: false, queueDepthAfter: 0, isDirectUnit: false)),
            .pcm(seq: 16, DiagnosticPCMSlice(sessionID: "S", epoch: 2, unitSeq: 3, channel: .userInput16k, byteOffset: 64_000, byteLength: 32_000)),
            Self.ev(17, ns: 130, epoch: 2, unit: 3, .audioEnqueued(frameCount: 2400, final: false, accepted: true)),
            .pcm(seq: 18, DiagnosticPCMSlice(sessionID: "S", epoch: 2, unitSeq: 3, channel: .generated24k, byteOffset: 4800, byteLength: 4800, accepted: true)),
            Self.ev(19, ns: 140, epoch: 2, .appIntervention(reason: .manualInterrupt)),
            Self.ev(20, ns: 150, epoch: 3, .interrupted(previousEpoch: 2, newEpoch: 3, trace: nil, accepted: true)),
            // Unit 4 speaks 2400 frames, trace ends abruptly without render/ACK or flush/interrupt/sessionEnded -> .missingEvidence.
            Self.ev(21, ns: 160, epoch: 3, unit: 4, .unitPushed(metadata: nil, forceListen: false, queueDepthAfter: 0, isDirectUnit: false)),
            .pcm(seq: 22, DiagnosticPCMSlice(sessionID: "S", epoch: 3, unitSeq: 4, channel: .userInput16k, byteOffset: 96_000, byteLength: 32_000)),
            Self.ev(23, ns: 170, epoch: 3, unit: 4, .audioEnqueued(frameCount: 2400, final: false, accepted: true)),
            .pcm(seq: 24, DiagnosticPCMSlice(sessionID: "S", epoch: 3, unitSeq: 4, channel: .generated24k, byteOffset: 9600, byteLength: 4800, accepted: true)),
        ]
        let plan = DuplexTraceReplayPlan.build(from: lines)
        #expect(plan.controls == [
            .init(afterUnitSeq: 0, kind: .forceListenOn),
            .init(afterUnitSeq: 1, kind: .forceListenOff),
            .init(afterUnitSeq: 3, kind: .interrupt),
        ])
        #expect(plan.units.count == 4)
        #expect(plan.units[0].forceListen == true && plan.units[0].playbackExpectation == .noAudio)
        #expect(plan.units[1].forceListen == false && plan.units[1].playbackExpectation == .frames(600))
        #expect(plan.units[2].forceListen == false && plan.units[2].playbackExpectation == .unplayed)
        #expect(plan.units[3].forceListen == false && plan.units[3].playbackExpectation == .missingEvidence)
    }

    @Test("Two accepted cuts between inputs are distinct, even without a second intervention event")
    func repeatedCutsAcrossEpochs() {
        let first = [Self.ev(1, ns: 10, .appIntervention(reason: .manualInterrupt)),
                     Self.ev(2, ns: 20, epoch: 2, .interrupted(previousEpoch: 1, newEpoch: 2, trace: nil, accepted: true))]
        let request = Self.ev(3, ns: 30, epoch: 2, .appIntervention(reason: .manualInterrupt))
        let receipt = Self.ev(4, ns: 40, epoch: 3, .interrupted(previousEpoch: 2, newEpoch: 3, trace: nil, accepted: true))
        for tail in [[request, receipt], [receipt]] {
            let plan = DuplexTraceReplayPlan.build(from: first + tail)
            #expect(plan.controls == [.init(afterUnitSeq: 0, kind: .interrupt), .init(afterUnitSeq: 0, kind: .interrupt)])
        }
    }

    @Test("Detects dropped trailing complete JSONL lines, sequence gaps, and uncovered/overlapping PCM bytes")
    func droppedTrailingLinesAndPCMCoverage() {
        let fullLines: [DuplexTraceLine] = [
            Self.ev(1, ns: 100, .sessionStarted(isTemporary: false, isAmbient: false)),
            .pcm(seq: 2, DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 1, channel: .userInput16k, byteOffset: 0, byteLength: 64)),
            .pcm(seq: 3, DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 2, channel: .userInput16k, byteOffset: 64, byteLength: 64)),
            Self.ev(4, ns: 200, .sessionEnded),
        ]
        let manifest = Self.makeManifest(
            tracks: [
                DuplexTraceTrackManifest(channel: .userInput16k, retained: true, byteCount: 128, sliceCount: 2),
                DuplexTraceTrackManifest(channel: .generated24k, retained: true, byteCount: 0, sliceCount: 0),
                DuplexTraceTrackManifest(channel: .rendered24k, retained: true, byteCount: 0, sliceCount: 0),
            ],
            eventCount: 2,
            pcmSliceCount: 2,
            lastSeq: 4,
            finalizedCleanly: true
        )
        let sizes: [String: UInt64] = ["user-16k.pcm": 128]
        let smallConfig = DuplexTraceAnalyzerConfig(expectedUnitFrames16k: 32)

        // Complete trace is clean.
        let ok = DuplexTraceAnalyzer.analyze(lines: fullLines, manifest: manifest, actualFileSizes: sizes, config: smallConfig)
        #expect(!ok.integrity.hasErrors)

        // The same bytes are covered, but exchanging offsets feeds the wrong sound to both units.
        let swapped: [DuplexTraceLine] = [
            fullLines[0],
            .pcm(seq: 2, DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 1, channel: .userInput16k, byteOffset: 64, byteLength: 64)),
            .pcm(seq: 3, DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 2, channel: .userInput16k, byteOffset: 0, byteLength: 64)),
            fullLines[3],
        ]
        let reordered = DuplexTraceAnalyzer.analyze(lines: swapped, manifest: manifest, actualFileSizes: sizes, config: smallConfig)
        #expect(!reordered.integrity.strictPassed && !reordered.integrity.pcmCoverageErrors.isEmpty)

        // Drop last complete .event line (seq 4).
        let dropEvent = DuplexTraceAnalyzer.analyze(lines: Array(fullLines.dropLast(1)), manifest: manifest, actualFileSizes: sizes)
        #expect(dropEvent.integrity.hasErrors)
        #expect(dropEvent.integrity.manifestCountMismatches.contains { $0.contains("eventCount") })
        #expect(dropEvent.integrity.manifestCountMismatches.contains { $0.contains("lastSeq") })

        // Drop last 2 complete lines (seq 3 .pcm + seq 4 .event) while PCM file remains 128 bytes.
        let dropPCM = DuplexTraceAnalyzer.analyze(lines: Array(fullLines.dropLast(2)), manifest: manifest, actualFileSizes: sizes)
        #expect(dropPCM.integrity.hasErrors)
        #expect(dropPCM.integrity.manifestCountMismatches.contains { $0.contains("pcmSliceCount") })
        #expect(dropPCM.integrity.manifestCountMismatches.contains { $0.contains("sliceCount") })
        #expect(dropPCM.integrity.pcmCoverageErrors.contains { $0.contains("uncovered trailing bytes [64, 128)") })

        // Drop interior line (seq 2) -> sequence gap + uncovered leading gap [0, 64).
        let gapLines = [fullLines[0], fullLines[2], fullLines[3]]
        let gapReport = DuplexTraceAnalyzer.analyze(lines: gapLines, manifest: manifest, actualFileSizes: sizes)
        #expect(gapReport.integrity.sequenceGaps == 1)
        #expect(gapReport.integrity.pcmCoverageErrors.contains { $0.contains("uncovered gap [0, 64)") })

        // Uncovered trailing PCM bytes on disk even when JSONL counts match.
        let extraBytes = DuplexTraceAnalyzer.analyze(lines: fullLines, manifest: manifest, actualFileSizes: ["user-16k.pcm": 192])
        #expect(extraBytes.integrity.hasErrors)
        #expect(!extraBytes.integrity.strictPassed)
        #expect(extraBytes.integrity.pcmCoverageErrors.contains { $0.contains("uncovered trailing bytes [128, 192)") })
    }

    @Test("ReplayPlan deduplicates pause/suspended + resume across forceListen(true) and tracks non-user pause reasons")
    func pauseResumeDeduplicationAndStrictVerdict() throws {
        let lines: [DuplexTraceLine] = [
            Self.ev(1, ns: 10, .sessionStarted(isTemporary: false, isAmbient: false)),
            Self.ev(2, ns: 20, .appIntervention(reason: .manualForceListen)),
            Self.ev(3, ns: 30, epoch: 2, .forceListenChanged(enabled: true, reason: .manualForceListen)),
            Self.ev(4, ns: 40, epoch: 2, unit: 1, .unitPushed(metadata: nil, forceListen: true, queueDepthAfter: 0, isDirectUnit: false)),
            .pcm(seq: 5, DiagnosticPCMSlice(sessionID: "S", epoch: 2, unitSeq: 1, channel: .userInput16k, byteOffset: 0, byteLength: 32_000)),
            // Both appIntervention(.pause(.screenLocked)) and .suspended emit -> single .pause control.
            Self.ev(6, ns: 50, epoch: 2, .appIntervention(reason: .pause(.screenLocked))),
            Self.ev(7, ns: 60, epoch: 3, .suspended(trace: nil, accepted: true)),
            Self.ev(8, ns: 70, epoch: 3, .sessionResumed),
            Self.ev(9, ns: 80, epoch: 3, unit: 2, .unitPushed(metadata: nil, forceListen: false, queueDepthAfter: 0, isDirectUnit: false)),
            .pcm(seq: 10, DiagnosticPCMSlice(sessionID: "S", epoch: 3, unitSeq: 2, channel: .userInput16k, byteOffset: 32_000, byteLength: 32_000)),
        ]
        let plan = DuplexTraceReplayPlan.build(from: lines)
        #expect(plan.hasPauseResume && !plan.endsWhilePaused && !plan.hasSubUnitRaces)
        #expect(plan.nonUserPauseReasons == ["screenLocked"])
        #expect(plan.controls == [
            .init(afterUnitSeq: 0, kind: .forceListenOn),
            .init(afterUnitSeq: 1, kind: .pause),
            .init(afterUnitSeq: 1, kind: .resume),
        ])

        // Late in-flight interrupt/forceListenOff arriving while paused must not be replayed mid-pause.
        var racedLines = Array(lines.prefix(6))
        racedLines.append(Self.ev(7, ns: 55, epoch: 2, .interrupted(previousEpoch: 2, newEpoch: 3, trace: nil, accepted: true)))
        racedLines.append(Self.ev(8, ns: 56, epoch: 2, .forceListenChanged(enabled: false, reason: .manualForceListen)))
        racedLines.append(Self.ev(9, ns: 60, epoch: 3, .suspended(trace: nil, accepted: true)))
        racedLines.append(Self.ev(10, ns: 70, epoch: 3, .sessionResumed))
        let racedPlan = DuplexTraceReplayPlan.build(from: racedLines)
        #expect(racedPlan.hasSubUnitRaces)
        #expect(racedPlan.controls == [
            .init(afterUnitSeq: 0, kind: .forceListenOn),
            .init(afterUnitSeq: 1, kind: .pause),
            .init(afterUnitSeq: 1, kind: .resume),
        ])

        // Strict verdict rejects unclean close, droppedEvents, droppedPCMBytes, and writeErrorCount, and serializes in JSON.
        let unclean = DuplexTraceManifest(
            sessionID: "S", startedAt: .now, monotonicOriginNs: 0, machTimebaseNumer: 1, machTimebaseDenom: 1,
            provenance: Self.testProvenance, finalizedCleanly: false
        )
        let uncleanReport = DuplexTraceAnalyzer.analyze(lines: [], manifest: unclean)
        #expect(!uncleanReport.integrity.hasErrors)
        #expect(!uncleanReport.integrity.strictPassed)
        #expect(uncleanReport.integrity.strictFailureReasons.contains("finalizedCleanly=false"))
        let encoded = try String(decoding: DuplexTraceCodec.makeEncoder().encode(uncleanReport), as: UTF8.self)
        #expect(encoded.contains("\"hasErrors\":false"))
        #expect(encoded.contains("\"strictPassed\":false"))
        #expect(encoded.contains("\"strictFailureReasons\""))

        let lossy = DuplexTraceManifest(
            sessionID: "S", startedAt: .now, monotonicOriginNs: 0, machTimebaseNumer: 1, machTimebaseDenom: 1,
            provenance: Self.testProvenance, writeErrorCount: 1, droppedEvents: 3, droppedPCMBytes: 64, finalizedCleanly: true
        )
        let lossyReport = DuplexTraceAnalyzer.analyze(lines: [], manifest: lossy)
        #expect(!lossyReport.integrity.hasErrors)
        #expect(!lossyReport.integrity.strictPassed)
        #expect(lossyReport.integrity.strictFailureReasons.contains("writeErrorCount=1"))
        #expect(lossyReport.integrity.strictFailureReasons.contains("droppedEvents=3"))
        #expect(lossyReport.integrity.strictFailureReasons.contains("droppedPCMBytes=64"))
    }

    @Test("Per-epoch FIFO attributes active playing unit (not last enqueued), reconciles final flush, and returns nil when idle")
    func perEpochFIFOActiveUnitAndReconciledTruncation() {
        // (a) Multi-unit pre-queued (u1, u2, u3) while u1 is playing -> cut attributes u1, NOT u3.
        // (b) Final playbackFlushed completes u1 (2400/2400) -> u1 is NOT marked truncated (reconciled).
        let lines: [DuplexTraceLine] = [
            Self.ev(1, ns: 100, .sessionStarted(isTemporary: false, isAmbient: false)),
            Self.ev(2, ns: 200, unit: 1, .audioEnqueued(frameCount: 2400, final: false, accepted: true)),
            Self.ev(3, ns: 210, unit: 2, .audioEnqueued(frameCount: 2400, final: false, accepted: true)),
            Self.ev(4, ns: 220, unit: 3, .audioEnqueued(frameCount: 1200, final: true, accepted: true)),
            Self.ev(5, ns: 250, unit: 1, .renderAdvanced(playedFrames: 1000, render: nil, accepted: true, ignoredReason: nil)),
            Self.ev(6, ns: 300, .appIntervention(reason: .manualInterrupt)),
            Self.ev(7, ns: 310, .playbackFlushed(finalUnitSeq: 1, finalEpoch: 1, finalPlayedFrames: 2400, render: nil)),
            Self.ev(8, ns: 320, .interrupted(previousEpoch: 1, newEpoch: 2, trace: nil, accepted: true)),
            // (c) Epoch 2 completes u4 fully, then interrupt arrives while idle -> activeUnitAtCut == nil.
            Self.ev(9, ns: 400, epoch: 2, unit: 4, .audioEnqueued(frameCount: 1200, final: true, accepted: true)),
            Self.ev(10, ns: 450, epoch: 2, unit: 4, .renderAdvanced(playedFrames: 1200, render: nil, accepted: true, ignoredReason: nil)),
            Self.ev(11, ns: 500, epoch: 2, .appIntervention(reason: .manualInterrupt)),
            Self.ev(12, ns: 510, epoch: 2, .interrupted(previousEpoch: 2, newEpoch: 3, trace: nil, accepted: true)),
            Self.ev(13, ns: 600, epoch: 3, .sessionEnded),
        ]
        let report = DuplexTraceAnalyzer.analyze(lines: lines, manifest: Self.makeManifest(eventCount: 13, lastSeq: 13))
        #expect(report.truncations.count == 2)
        let firstCut = report.truncations[0]
        #expect(firstCut.activeUnitAtCut?.unitSeq == 1)
        #expect(firstCut.activeUnitAtCut?.renderedFramesBeforeCut == 1000)
        #expect(firstCut.activeUnitAfterFlush?.unitSeq == 1)
        #expect(firstCut.activeUnitAfterFlush?.renderedFramesBeforeCut == 2400)
        #expect(firstCut.activeUnitAfterFlush?.unrenderedFrames == 0)

        let u1 = report.generatedVsRendered.first { $0.unitSeq == 1 }
        #expect(u1?.truncatedByFlushOrInterrupt == false)
        #expect(u1?.unrenderedFrames == 0)
        let u2 = report.generatedVsRendered.first { $0.unitSeq == 2 }
        #expect(u2?.truncatedByFlushOrInterrupt == true)

        let idleCut = report.truncations[1]
        #expect(idleCut.activeUnitAtCut == nil)
    }

    @Test("3 consecutive pre-enqueued units (final on u3) count mid-playback underrun and exclude tail silence")
    func threePreEnqueuedUnitsUnderrunWindow() {
        let quiet = WaveLevelSample(you: 0, model: 0)
        let lines: [DuplexTraceLine] = [
            Self.ev(1, ns: 100, .sessionStarted(isTemporary: false, isAmbient: false)),
            Self.ev(2, ns: 150, .meterSample(sample: quiet, observation: Self.obs(blockSeq: 1, blocksSinceLastDrain: 1, underrun: 1000), overlapTicksAfter: 0, triggeredAutoInterrupt: false)),
            Self.ev(3, ns: 200, unit: 1, .audioEnqueued(frameCount: 24_000, final: false, accepted: true)),
            Self.ev(4, ns: 201, unit: 2, .audioEnqueued(frameCount: 24_000, final: false, accepted: true)),
            Self.ev(5, ns: 202, unit: 3, .audioEnqueued(frameCount: 12_000, final: true, accepted: true)),
            // First render advance sets active baseline 1200 (pre-render 1000->1200 excluded).
            Self.ev(6, ns: 300, unit: 1, .renderAdvanced(playedFrames: 1200, render: RenderAdvanceMetadata(underrunFrames: 1200, renderProvenance: .audioSourceNodeCallback), accepted: true, ignoredReason: nil)),
            // Active underrun between u1 render and u3 completion (+300).
            Self.ev(7, ns: 400, .meterSample(sample: quiet, observation: Self.obs(blockSeq: 2, blocksSinceLastDrain: 1, underrun: 1500), overlapTicksAfter: 0, triggeredAutoInterrupt: false)),
            Self.ev(8, ns: 500, unit: 1, .renderAdvanced(playedFrames: 24_000, render: RenderAdvanceMetadata(underrunFrames: 1500, renderProvenance: .audioSourceNodeCallback), accepted: true, ignoredReason: nil)),
            Self.ev(9, ns: 600, unit: 2, .renderAdvanced(playedFrames: 24_000, render: RenderAdvanceMetadata(underrunFrames: 1700, renderProvenance: .audioSourceNodeCallback), accepted: true, ignoredReason: nil)),
            // Final u3 completion empties FIFO -> +160 callback-tail silence excluded.
            Self.ev(10, ns: 700, unit: 3, .renderAdvanced(playedFrames: 12_000, render: RenderAdvanceMetadata(underrunFrames: 1860, renderProvenance: .audioSourceNodeCallback), accepted: true, ignoredReason: nil)),
            // Post-turn idle silence excluded.
            Self.ev(11, ns: 800, .meterSample(sample: quiet, observation: Self.obs(blockSeq: 3, blocksSinceLastDrain: 1, underrun: 5000), overlapTicksAfter: 0, triggeredAutoInterrupt: false)),
        ]
        let report = DuplexTraceAnalyzer.analyze(lines: lines, manifest: Self.makeManifest(eventCount: 11, lastSeq: 11))
        #expect(report.integrity.underrunDuringPendingPlayback == 500)
        #expect(report.integrity.underrunFramesTotal == 5000)
        #expect(report.notes.contains { $0.contains("drain-window heuristic") })
    }

    @Test("Strict-integrity rejects mismatched PCM slice metadata, bad frameCount, and odd byteLength",
          arguments: [
              DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 1, channel: .generated24k, filename: "wrong.pcm", byteOffset: 0, byteLength: 100, frameCount: 50, sampleRate: 24_000),
              DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 1, channel: .generated24k, byteOffset: 0, byteLength: 100, frameCount: 50, sampleRate: 16_000),
              DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 1, channel: .generated24k, byteOffset: 0, byteLength: 100, frameCount: 49, sampleRate: 24_000),
              DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 1, channel: .generated24k, byteOffset: 0, byteLength: 101, frameCount: 50, sampleRate: 24_000),
          ])
    func strictIntegrityRejectsInvalidPCMSlice(_ slice: DiagnosticPCMSlice) {
        let report = DuplexTraceAnalyzer.analyze(
            lines: [.pcm(seq: 1, slice)],
            manifest: Self.makeManifest(pcmSliceCount: 1, lastSeq: 1, finalizedCleanly: true)
        )
        #expect(report.integrity.hasErrors && !report.integrity.strictPassed)
    }

    @Test("Strict-integrity rejects cross-session splice, non-zero zero-byte track, and sampleRange mismatch")
    func strictIntegrityCrossFieldInvariants() {
        // Case-normalized UUID matching succeeds.
        let lowerEvent = DuplexTraceLine.event(
            seq: 1,
            DuplexDiagnosticEvent(monotonicNs: 100, sessionID: "test-session", epoch: 1, provenance: Self.testProvenance, kind: .sessionStarted(isTemporary: false, isAmbient: false))
        )
        let okManifest = Self.makeManifest(sessionID: "TEST-SESSION", eventCount: 1, lastSeq: 1, finalizedCleanly: true)
        let okReport = DuplexTraceAnalyzer.analyze(lines: [lowerEvent], manifest: okManifest)
        #expect(!okReport.integrity.hasErrors && okReport.integrity.strictPassed)

        // (a) Spliced cross-session event.
        let foreignEvent = DuplexTraceLine.event(
            seq: 1,
            DuplexDiagnosticEvent(monotonicNs: 100, sessionID: "OTHER-SESSION", epoch: 1, provenance: Self.testProvenance, kind: .sessionStarted(isTemporary: false, isAmbient: false))
        )
        let foreignReport = DuplexTraceAnalyzer.analyze(lines: [foreignEvent], manifest: okManifest)
        #expect(!foreignReport.integrity.strictPassed)
        #expect(foreignReport.integrity.metadataErrors.contains { $0.contains("OTHER-SESSION") })

        // (b) Non-zero disk file for zero-byte manifest track.
        let zeroTrackManifest = Self.makeManifest(
            tracks: [DuplexTraceTrackManifest(channel: .generated24k, retained: false, byteCount: 0, sliceCount: 0)],
            eventCount: 0, pcmSliceCount: 0, lastSeq: 0, finalizedCleanly: true
        )
        let zeroTrackReport = DuplexTraceAnalyzer.analyze(lines: [], manifest: zeroTrackManifest, actualFileSizes: ["generated-24k.pcm": 64])
        #expect(zeroTrackReport.integrity.hasErrors && zeroTrackReport.integrity.pcmSliceErrors.contains { $0.contains("zero-byte track") })

        // (g) sampleRange.count != realFrames and (h) realFrames + paddedFrames != expectedUnitFrames16k.
        let badRangeEv = Self.ev(1, ns: 100, .captureUnitEnqueued(
            metadata: CapturedAudioMetadata(sampleRange: AudioSampleRange(start: 0, end: 8000), realFrames: 16_000, captureProvenance: .injectedTestInput, captureGeneration: 1),
            queueDepthAfter: 1, hasImage: false
        ))
        let badRangeReport = DuplexTraceAnalyzer.analyze(lines: [badRangeEv], manifest: okManifest)
        #expect(badRangeReport.integrity.metadataErrors.contains { $0.contains("sampleRange") })

        let badUnitLenEv = Self.ev(1, ns: 100, unit: 1, .unitPushed(
            metadata: CapturedAudioMetadata(sampleRange: AudioSampleRange(start: 0, end: 8000), realFrames: 8000, paddedFrames: 4000, captureProvenance: .injectedTestInput, captureGeneration: 1),
            forceListen: false, queueDepthAfter: 0, isDirectUnit: false
        ))
        let badUnitLenReport = DuplexTraceAnalyzer.analyze(lines: [badUnitLenEv], manifest: okManifest)
        #expect(badUnitLenReport.integrity.metadataErrors.contains { $0.contains("expectedUnitFrames16k") })
    }

    @Test("ReplayPlan 3-way generatedAudio + legacy schemaVersion=1 manifest decode without new optional fields")
    func replayPlanThreeWayAndLegacyManifestDecode() throws {
        // Legacy schemaVersion=1 manifest omitting hasCustomSystemPrompt / hasPersonaOverride / listenProbScaleChangedMidCall.
        let legacyJSON = """
        {
          "schemaVersion": 1,
          "sessionID": "TEST-SESSION",
          "startedAt": "2026-12-15T14:30:02.000Z",
          "monotonicOriginNs": 100,
          "machTimebaseNumer": 1,
          "machTimebaseDenom": 1,
          "provenance": {"runtime": "fixture", "capture": "simulated", "render": "simulated"},
          "tracks": [],
          "eventCount": 0,
          "pcmSliceCount": 0,
          "lastSeq": 0,
          "writeErrorCount": 0,
          "droppedEvents": 0,
          "droppedPCMBytes": 0,
          "suppressedWhileLockedBytes": 0,
          "finalizedCleanly": true
        }
        """
        let decodedLegacy = try DuplexTraceCodec.decodeManifest(Data(legacyJSON.utf8))
        #expect(decodedLegacy.hasCustomSystemPrompt == nil)
        #expect(decodedLegacy.hasPersonaOverride == nil)
        #expect(decodedLegacy.listenProbScaleChangedMidCall == nil)

        let retainedSlice = DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 1, channel: .generated24k, byteOffset: 0, byteLength: 4800, accepted: true)
        let lines: [DuplexTraceLine] = [
            Self.ev(1, ns: 10, unit: 1, .unitPushed(metadata: nil, forceListen: false, queueDepthAfter: 0, isDirectUnit: false)),
            .pcm(seq: 2, DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 1, channel: .userInput16k, byteOffset: 0, byteLength: 32_000)),
            .pcm(seq: 3, retainedSlice),
            Self.ev(4, ns: 20, unit: 2, .unitPushed(metadata: nil, forceListen: false, queueDepthAfter: 0, isDirectUnit: false)),
            .pcm(seq: 5, DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 2, channel: .userInput16k, byteOffset: 32_000, byteLength: 32_000)),
            Self.ev(6, ns: 25, unit: 2, .audioEnqueued(frameCount: 2400, final: false, accepted: true)),
            Self.ev(7, ns: 30, unit: 3, .unitPushed(metadata: nil, forceListen: false, queueDepthAfter: 0, isDirectUnit: false)),
            .pcm(seq: 8, DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 3, channel: .userInput16k, byteOffset: 64_000, byteLength: 32_000)),
            Self.ev(9, ns: 35, unit: 3, .audioEnqueued(frameCount: 1200, final: false, accepted: false)),
            Self.ev(10, ns: 40, unit: 4, .unitPushed(metadata: nil, forceListen: false, queueDepthAfter: 0, isDirectUnit: false)),
            .pcm(seq: 11, DiagnosticPCMSlice(sessionID: "TEST-SESSION", epoch: 1, unitSeq: 4, channel: .userInput16k, byteOffset: 96_000, byteLength: 32_000)),
        ]
        let manifest = DuplexTraceManifest(
            sessionID: "TEST-SESSION", startedAt: .now, monotonicOriginNs: 0, machTimebaseNumer: 1, machTimebaseDenom: 1,
            provenance: Self.testProvenance, hasCustomSystemPrompt: true, hasPersonaOverride: false, listenProbScaleChangedMidCall: true, finalizedCleanly: true
        )
        let plan = DuplexTraceReplayPlan.build(from: lines, manifest: manifest)
        #expect(plan.units.count == 4)
        #expect(plan.units[0].generatedAudio == .retained(slice: retainedSlice, accepted: true))
        #expect(plan.units[1].generatedAudio == .generatedButUnretained(expectedFrames: 2400, accepted: true))
        #expect(plan.units[2].generatedAudio == .generatedButUnretained(expectedFrames: 1200, accepted: false))
        #expect(plan.units[3].generatedAudio == .none)
        #expect(plan.hasCustomSystemPrompt == true)
        #expect(plan.hasPersonaOverride == false)
        #expect(plan.listenProbScaleChangedMidCall == true)
    }
}
