import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("Duplex Diagnostics & Provenance", .timeLimit(.minutes(1)))
struct DuplexDiagnosticsTests {
    private func makeDiagnosticsStore() async throws -> (DuplexSessionStore, FakeAssistantRuntime, FakeMediaHost, () -> [DuplexDiagnosticEvent]) {
        var events: [DuplexDiagnosticEvent] = []
        let (store, runtime, media) = try await makeLiveStore(onDiagnosticEvent: { events.append($0) })
        return (store, runtime, media, { events })
    }

    @Test("Duplicate meter reads cannot trigger barge-in, and flushing breaks the streak")
    func freshOverlapOnly() async throws {
        let (store, _, media, _) = try await makeDiagnosticsStore()
        func emit(_ seq: UInt64, fresh: Bool, source: MeterSampleSource = .poll) {
            media.emitWave(you: 0.3, model: 0.3, observation: .init(
                blockSeq: seq, sampleRange: nil, blocksSinceLastDrain: fresh ? 1 : 0,
                totalCapturedSamples16k: seq * 1600, captureProvenance: .simulated,
                renderProvenance: .simulated, meterSource: source))
        }
        emit(1, fresh: true)
        emit(1, fresh: false)
        #expect(store.live.overlapTicks == 1)
        emit(1, fresh: false, source: .playbackFlush)
        #expect(store.live.overlapTicks == 0)
        emit(2, fresh: true)
        emit(3, fresh: true)
        #expect(store.live.overlapTicks == 2)
        await store.endLiveSession()
    }

    @Test("Sample -> rewrite -> App intervention -> render ACK regression preserves order, identity, and simulated provenance")
    func testSampleRewriteInterventionAckRegression() async throws {
        let (store, runtime, media, events) = try await makeDiagnosticsStore()
        let sessionID = try #require(store.live.liveSessionID)

        // Unit 1: startup forced listen (not sampled; raw logits/tokens omitted).
        let ticket1 = EngineTicket(session: 42, epoch: 7, unit: 1)
        let forcedTrace = DecisionTrace(
            forced: .startup,
            sampled: false,
            stopKind: .listen
        )
        runtime.emit(.decision(
            kind: .listen,
            text: "",
            kv: nil,
            metrics: nil,
            unitSeq: 1,
            epoch: 0,
            ticket: ticket1,
            trace: forcedTrace
        ))

        // Unit 2: sampled LISTEN (100) rewritten to tts_bos (101) while continuing an open turn.
        let ticket2 = EngineTicket(session: 42, epoch: 7, unit: 2)
        let rewriteTrace = DecisionTrace(
            forced: .none,
            sampled: true,
            continuingTurn: true,
            chunkEOSEarlyReturn: false,
            wasRewritten: true,
            midChunkRewrites: 1,
            turnEOSEmitted: false,
            evaluatedTokens: 6,
            stopKind: .chunkEos,
            rawTokenID: 100,
            effectiveTokenID: 101,
            stopTokenID: 102,
            rawListenLogit: 4.5,
            rawTTSBOSLogit: 1.2,
            rawTopK: [TokenLogit(tokenID: 100, rawLogit: 4.5), TokenLogit(tokenID: 101, rawLogit: 1.2)],
            listenProbScale: 1.0,
            listenLogitBias: nil,
            listenRepeatPenalized: false
        )
        runtime.emit(.decision(
            kind: .speak,
            text: "继续说",
            kv: nil,
            metrics: nil,
            unitSeq: 2,
            epoch: 0,
            ticket: ticket2,
            trace: rewriteTrace
        ))
        let pcm = Data(repeating: 0x20, count: 48_000) // 24,000 frames @ 24 kHz
        runtime.emit(.audioPCM24k(unitSeq: 2, epoch: 0, data: pcm, final: false))

        runtime.nextAckTrace = { unitSeq, _, played in
            PlaybackAckTrace(
                ticket: unitSeq == 2 ? ticket2 : nil,
                playedFrames: played,
                totalFrames: 24_000,
                ticketComplete: played == 24_000,
                confirmedThrough: 0,
                turnConfirmed: false
            )
        }
        runtime.nextInterruptTrace = { _, _ in
            InterruptTrace(
                engineSession: 42,
                previousEngineEpoch: 7,
                newEngineEpoch: 8,
                confirmedThrough: 0,
                replay: ReplayTrace(mode: .checkpoint, confirmedThrough: 0, replayedUnits: 1, droppedSpeechUnits: 1, durationMs: 3.5)
            )
        }

        // Flush delivers partial render progress (2400 frames) synchronously right as App intervenes.
        media.onPlaybackFlush = { [weak media] in
            media?.simulatePlayedFramesAdvanced(unitSeq: 2, epoch: 0, playedFrames: 2400)
        }

        // Trigger auto-barge-in via two consecutive overlap meter ticks (unchanged threshold/policy).
        let (cuts, interrupted) = AsyncStream<Void>.makeStream()
        defer { interrupted.finish() }
        runtime.onInterrupt = { interrupted.yield(()) }
        media.emitWave(you: 0.3, model: 0.3)
        media.emitWave(you: 0.3, model: 0.3)
        var cutIter = cuts.makeAsyncIterator()
        _ = await cutIter.next()
        // Allow interruptResponse() Task on MainActor to finish defer/state settle.
        #expect(await waitUntil { store.currentEpoch == 1 })
        media.onPlaybackFlush = nil

        // Stale old-epoch render advance, ACK, and decision arrive after interruption and must be ignored.
        media.simulatePlayedFramesAdvanced(unitSeq: 2, epoch: 0, playedFrames: 4800)
        runtime.emit(.playbackAcked(unitSeq: 2, epoch: 0, playedFrames: 4800))
        runtime.emit(.decision(
            kind: .speak,
            text: "stale",
            kv: nil,
            metrics: nil,
            unitSeq: 3,
            epoch: 0,
            ticket: EngineTicket(session: 42, epoch: 7, unit: 3),
            trace: nil
        ))
        // Adapter-reported mid-unit stale output discarded must be recorded without altering transcript.
        runtime.emit(.diagnostic(.staleOutputDiscarded(
            unitSeq: 3,
            outputEpoch: 0,
            currentEpoch: 1,
            paused: false,
            outcome: .speak,
            outputAudioFrames: 1200,
            ticket: EngineTicket(session: 42, epoch: 7, unit: 3),
            trace: rewriteTrace,
            stages: nil,
            inputRealFrames: 16_000,
            inputPaddedFrames: 0
        )))
        #expect(store.transcript.map(\.kind) == [.model(text: "继续说", interrupted: true)])

        let log = events()
        #expect(!log.isEmpty)
        // Monotonic timestamps never go backwards.
        for pair in zip(log, log.dropFirst()) {
            #expect(pair.1.monotonicNs >= pair.0.monotonicNs)
        }
        // Every event reports simulated provenance (never mislabeled as native/hardware).
        for event in log {
            #expect(event.provenance == MeasurementProvenance(runtime: .simulated, capture: .simulated, render: .simulated))
            if event.sessionID != nil {
                #expect(event.sessionID == sessionID)
            }
        }

        // Verify forced-listen unit 1 vs rewritten unit 2.
        let forcedIdx = try #require(log.firstIndex {
            if case .decision(.listen, let t, true, nil) = $0.kind {
                return $0.unitSeq == 1 && $0.epoch == 0 && $0.engineTicket == ticket1
                    && t?.forced == .startup && t?.sampled == false && t?.rawTokenID == nil
            }
            return false
        })
        let rewriteIdx = try #require(log.firstIndex {
            if case .decision(.speak, let t, true, nil) = $0.kind {
                return $0.unitSeq == 2 && $0.epoch == 0 && $0.engineTicket == ticket2
                    && t?.sampled == true && t?.wasRewritten == true
                    && t?.rawTokenID == 100 && t?.effectiveTokenID == 101
            }
            return false
        })
        let audioIdx = try #require(log.firstIndex {
            if case .audioEnqueued(24_000, false, true) = $0.kind {
                return $0.unitSeq == 2 && $0.engineTicket == ticket2
            }
            return false
        })
        let interventionIdx = try #require(log.firstIndex {
            if case .appIntervention(.autoBargeInOverlap) = $0.kind { return true }
            return false
        })
        let renderIdx = try #require(log.firstIndex {
            if case .renderAdvanced(2400, _, true, nil) = $0.kind {
                return $0.unitSeq == 2 && $0.epoch == 0 && $0.engineTicket == ticket2
            }
            return false
        })
        let flushIdx = try #require(log.firstIndex {
            if case .playbackFlushRequested(observableHost: false) = $0.kind { return true }
            return false
        })
        // FakeMediaHost does not report flush completion; Core must never fabricate `.playbackFlushed`.
        #expect(!log.contains {
            if case .playbackFlushed = $0.kind { return true }
            return false
        })
        let ackSentIdx = try #require(log.firstIndex {
            if case .playbackAckSent(2400) = $0.kind {
                return $0.unitSeq == 2 && $0.epoch == 0 && $0.engineTicket == ticket2
            }
            return false
        })
        let ackedIdx = try #require(log.firstIndex {
            if case .playbackAcked(2400, let trace, true, nil) = $0.kind {
                return $0.unitSeq == 2 && $0.epoch == 0 && $0.engineTicket == ticket2
                    && trace?.turnConfirmed == false && trace?.confirmedThrough == 0
            }
            return false
        })
        let interruptedIdx = try #require(log.firstIndex {
            if case .interrupted(0, 1, let trace, true) = $0.kind {
                return trace?.previousEngineEpoch == 7 && trace?.newEngineEpoch == 8
                    && trace?.replay?.mode == .checkpoint
            }
            return false
        })
        #expect(forcedIdx < rewriteIdx)
        #expect(rewriteIdx < audioIdx)
        #expect(audioIdx < interventionIdx)
        #expect(interventionIdx < flushIdx)
        #expect(flushIdx < renderIdx)
        #expect(renderIdx < ackSentIdx)
        #expect(ackSentIdx < ackedIdx)
        #expect(ackedIdx < interruptedIdx)

        // Verify stale post-interrupt events are explicitly recorded as ignored/discarded.
        #expect(log.contains {
            if case .renderAdvanced(4800, _, false, "stale_epoch") = $0.kind { return $0.epoch == 0 }
            return false
        })
        #expect(log.contains {
            if case .playbackAcked(4800, _, false, "stale_epoch") = $0.kind { return $0.epoch == 0 }
            return false
        })
        #expect(log.contains {
            if case .decision(.speak, _, false, "stale_epoch") = $0.kind {
                return $0.unitSeq == 3 && $0.epoch == 0
            }
            return false
        })
        #expect(log.contains {
            if case .staleOutputDiscarded(0, 1, false, .speak, 1200, _, _, 16_000, 0) = $0.kind {
                return $0.unitSeq == 3 && $0.engineTicket == EngineTicket(session: 42, epoch: 7, unit: 3)
            }
            return false
        })

        // Verify `DuplexDiagnosticEvent` round-trips through JSON (JSONL readiness).
        let encoded = try JSONEncoder().encode(log)
        let decoded = try JSONDecoder().decode([DuplexDiagnosticEvent].self, from: encoded)
        #expect(decoded.count == log.count)

        await store.endLiveSession()
    }

    @Test("chunk_eos early return and manual force-listen stay distinct from sampled LISTEN and auto-barge-in")
    func testChunkEosEarlyReturnAndManualForceListen() async throws {
        let (store, runtime, _, events) = try await makeDiagnosticsStore()

        // chunk_eos early return: matches o5.inc:783,792 (`listening=false -> .speak`),
        // with listenProbScale populated and bias/repeat penalty honestly omitted (nil).
        let earlyTrace = DecisionTrace(
            forced: .none,
            sampled: true,
            continuingTurn: false,
            chunkEOSEarlyReturn: true,
            wasRewritten: false,
            stopKind: .chunkEos,
            rawTokenID: 102,
            effectiveTokenID: 102,
            stopTokenID: 102,
            rawChunkEOSLogit: 5.0,
            listenProbScale: 1.0,
            listenLogitBias: nil,
            listenRepeatPenalized: nil
        )
        runtime.emit(.decision(kind: .speak, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 0, trace: earlyTrace))

        // Real sampled LISTEN (not forced, not early return).
        let realListenTrace = DecisionTrace(
            forced: .none,
            sampled: true,
            chunkEOSEarlyReturn: false,
            stopKind: .listen,
            rawTokenID: 100,
            effectiveTokenID: 100,
            stopTokenID: 100,
            listenProbScale: 1.0,
            listenLogitBias: nil,
            listenRepeatPenalized: false
        )
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 2, epoch: 0, trace: realListenTrace))

        // Manual force-listen toggle on and off.
        try await store.setForceListen(true)
        try await store.setForceListen(false)

        // Manual interrupt via default reason.
        try await store.interruptResponse()

        let log = events()
        #expect(log.contains {
            if case .decision(.speak, let t?, true, nil) = $0.kind {
                return $0.unitSeq == 1 && t.chunkEOSEarlyReturn == true
                    && t.listenProbScale == 1.0 && t.listenLogitBias == nil && t.listenRepeatPenalized == nil
            }
            return false
        })
        #expect(log.contains {
            if case .decision(.listen, let t?, true, nil) = $0.kind {
                return $0.unitSeq == 2 && t.chunkEOSEarlyReturn == false
                    && t.forced == .none && t.sampled == true
                    && t.listenProbScale == 1.0 && t.listenLogitBias == nil && t.listenRepeatPenalized == false
            }
            return false
        })
        #expect(log.contains {
            if case .appIntervention(.manualForceListen) = $0.kind { return true }
            return false
        })
        #expect(log.contains {
            if case .forceListenChanged(true, .manualForceListen) = $0.kind { return true }
            return false
        })
        #expect(log.contains {
            if case .forceListenChanged(false, .manualForceListen) = $0.kind { return true }
            return false
        })
        #expect(log.contains {
            if case .appIntervention(.manualInterrupt) = $0.kind { return true }
            return false
        })
        #expect(!log.contains {
            if case .appIntervention(.autoBargeInOverlap) = $0.kind { return true }
            return false
        })

        await store.endLiveSession()
    }

    @Test("Capture diagnostics record real vs zero-padded held-speech tail, synthetic silence ticks, and route intervention")
    func testCapturePaddingSyntheticSilenceAndRouteIntervention() async throws {
        let runtime = FakeAssistantRuntime()
        let media = FakeMediaHost()
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: media,
            platformVerified: runtime.capabilities,
            deviceMemoryBytes: 32 << 30
        )
        store.isTemporary = true
        store.setPushToListen(true)
        var log: [DuplexDiagnosticEvent] = []
        store.onDiagnosticEvent = { log.append($0) }
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()

        try store.beginPushToTalk()
        media.undeliveredMicrophonePCM = [Data(repeating: 5, count: 6_400)] // 3200 real frames + 12800 padded
        store.endPushToTalk()

        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 0))
        try await store.live.inputTask?.value

        // Released turn pushes one synthetic silence unit on the next 1-second tick.
        runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: false, epoch: 0))
        store.advanceElapsedSecond()
        try await store.live.inputTask?.value

        // Route change private -> public records .routePrivateToPublic (distinct from manual/barge-in).
        media.simulateRouteChange(to: .builtInSpeaker)

        #expect(log.contains {
            if case .captureUnitEnqueued(let meta, 1, false) = $0.kind {
                return meta.realFrames == 3200 && meta.paddedFrames == 12_800 && !meta.isSyntheticSilence
            }
            return false
        })
        #expect(log.contains {
            if case .unitPushed(let meta?, false, 0, false) = $0.kind {
                return $0.unitSeq == 1 && meta.realFrames == 3200 && meta.paddedFrames == 12_800 && !meta.isSyntheticSilence
            }
            return false
        })
        #expect(log.contains {
            if case .unitPushed(let meta?, false, 0, false) = $0.kind {
                return $0.unitSeq == 2 && meta.realFrames == 0 && meta.paddedFrames == 16_000
                    && meta.isSyntheticSilence && meta.captureProvenance == .simulated
            }
            return false
        })
        #expect(log.contains {
            if case .appIntervention(.routePrivateToPublic) = $0.kind { return true }
            return false
        })
        await store.endLiveSession()
    }

    @Test("DuplexSessionStore emits queue discard, unitMetrics, sessionResumed, and audio payloads only when hooked")
    func storeDiagnosticsEmission() async throws {
        try await withTempDirectory("sidelamp-diag-emission") { dir in
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let runtime = FakeAssistantRuntime()
            let media = FakeMediaHost()
            let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: Set(RuntimeCapability.allCases))
            #expect(store.onDiagnosticAudioPayload == nil)

            var events: [DuplexDiagnosticEvent] = []
            var payloads: [(DiagnosticAudioChannel, UInt64?, Bool, Int)] = []
            store.onDiagnosticEvent = { events.append($0) }
            store.onDiagnosticAudioPayload = { channel, _, _, unitSeq, accepted, data in
                payloads.append((channel, unitSeq, accepted, data.count))
            }

            try await store.loadModel(BundleLoadRequest(directoryURL: dir, modelFilename: "MiniCPM-o-5.gguf", params: store.params))
            try await store.startLiveSession()
            #expect(store.lifecycle == .active)

            // Emit unitMetrics and accepted/rejected audioPCM24k.
            let epoch = store.currentEpoch
            runtime.onEvent?(.unitMetrics(LiveUnitMetrics(msUnitWall: 123.0, rtf: 0.123), helperFootprintBytes: nil, unitSeq: 1, epoch: epoch))
            runtime.onEvent?(.audioPCM24k(unitSeq: 1, epoch: epoch, data: Data(repeating: 0x22, count: 16), final: true))
            runtime.onEvent?(.audioPCM24k(unitSeq: 1, epoch: epoch + 99, data: Data(repeating: 0x33, count: 8), final: false))
            #expect(events.contains {
                if case .unitMetrics(let m) = $0.kind { return m.msUnitWall == 123.0 }
                return false
            })
            #expect(payloads.contains { $0.0 == .generated24k && $0.1 == 1 && $0.2 == true && $0.3 == 16 })
            #expect(payloads.contains { $0.0 == .generated24k && $0.1 == 1 && $0.2 == false && $0.3 == 8 })

            // Offer credit 1 so unit 0 is pushed immediately, while units 1..8 fill the queue and 9 overflows.
            let pcm = Data(repeating: 0x11, count: 32_000)
            runtime.onEvent?(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: epoch))
            media.onCapturedAudioUnit?(pcm)
            try await store.live.inputTask?.value
            #expect(await waitUntil { payloads.contains { $0.0 == .userInput16k && $0.1 == 1 && $0.3 == 32_000 } })

            for _ in 1...9 {
                media.onCapturedAudioUnit?(pcm)
            }
            #expect(await waitUntil {
                store.lifecycle == .paused && !store.live.isSuspending
                && events.contains {
                    if case .captureQueueDiscarded(let count, _, "capture_backlog_overflow") = $0.kind { return count == 1 }
                    return false
                }
                && events.contains {
                    if case .captureQueueDiscarded(let count, _, "capture_lost") = $0.kind { return count == 8 }
                    return false
                }
                && events.contains {
                    if case .appIntervention(.captureBacklog) = $0.kind { return true }
                    return false
                }
            })

            // Resume and verify .sessionResumed + mic_muted discard.
            try await store.userResumeFromPause()
            #expect(events.contains {
                if case .sessionResumed = $0.kind { return true }
                return false
            })
            media.onCapturedAudioUnit?(pcm)
            store.setMicMuted(true)
            #expect(events.contains {
                if case .captureQueueDiscarded(let count, _, "mic_muted") = $0.kind { return count == 1 }
                return false
            })
        }
    }
}
