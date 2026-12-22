import AVFoundation
import CoreAudio
import Foundation
import SidelampDuplexCore
import Testing
@testable import SidelampMacMedia

@MainActor
@Suite("Capture Meter & Duplicate-Block Diagnostics")
struct CaptureMeterDiagnosticsTests {
    private func makeLoud100msBuffer(amplitude: Float = 0.25) throws -> AVAudioPCMBuffer {
        try makePCM16kBuffer(frames: 1600, amplitude: amplitude)
    }

    private func renderLoudPlaybackFrame(into ring: PlaybackRingBuffer, unitSeq: UInt64 = 1, epoch: UInt64 = 1) {
        // 480 Int16 samples = 960 bytes at 0x2000 (0.25 amplitude)
        ring.enqueue(makePCM16LE([Int16](repeating: 8192, count: 480)), unitSeq: unitSeq, epoch: epoch)
        var out = [Float](repeating: 0, count: 480)
        out.withUnsafeMutableBufferPointer { _ = ring.renderInto($0.baseAddress!, frameCount: 480) }
    }

    private func makeHarness() async throws -> (
        store: DuplexSessionStore,
        host: MacAudioHost,
        graph: RealTapAndRingGraphHandle,
        runtime: MinimalDuplexRuntime,
        events: () -> [DuplexDiagnosticEvent],
        cleanup: () -> Void
    ) {
        let dir = makeTestTempDir("sidelamp-meter")
        let backend = InjectedTapRingBackend()
        let host = MacAudioHost(
            recordingsDirectory: dir,
            backend: backend,
            contentionProvider: FakeContentionProvider()
        )
        host.disablesMeterTimerForTesting = true
        let runtime = MinimalDuplexRuntime()
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: host,
            platformVerified: runtime.capabilities,
            deviceMemoryBytes: 32 << 30
        )
        store.isTemporary = true
        var log: [DuplexDiagnosticEvent] = []
        store.onDiagnosticEvent = { log.append($0) }
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        let graph = try #require(backend.latestGraph)
        return (store, host, graph, runtime, { log }, { try? FileManager.default.removeItem(at: dir) })
    }

    private func pollMeterEvents(from events: [DuplexDiagnosticEvent]) -> [(sample: WaveLevelSample, obs: CaptureMeterObservation, ticks: Int, triggered: Bool)] {
        events.compactMap { event in
            if case .meterSample(let sample, let obs?, let ticks, let triggered) = event.kind, obs.meterSource == .poll {
                return (sample, obs, ticks, triggered)
            }
            return nil
        }
    }

    @Test("Reproduces single capture block queried twice: stale second read cannot trigger auto-barge-in")
    func testSingleCaptureBlockQueriedTwice() async throws {
        let h = try await makeHarness()
        defer { h.cleanup() }
        let loud = try makeLoud100msBuffer()

        // Only ONE 100 ms microphone capture block arrives.
        h.graph.tap.receive(loud, time: AVAudioTime(hostTime: 10_000))

        // Poll 1: fresh read of block 1.
        renderLoudPlaybackFrame(into: h.graph.playback)
        h.host.pumpAudioForTesting()

        // Poll 2: NO second tap.receive — simulates second 83 ms tick inside the same 100 ms window.
        renderLoudPlaybackFrame(into: h.graph.playback)
        h.host.pumpAudioForTesting()

        let meters = pollMeterEvents(from: h.events())
        #expect(meters.count == 2)
        #expect(meters[0].obs.blockSeq == 1)
        #expect(meters[0].obs.sampleRange == AudioSampleRange(start: 0, end: 1600))
        #expect(meters[0].obs.blocksSinceLastDrain == 1)
        #expect(meters[0].obs.isFreshBlock == true)
        #expect(meters[0].obs.overwrittenMeterBlocksSinceLastDrain == 0)
        #expect(meters[0].obs.audioTimeHostTime == 10_000)
        #expect(meters[0].obs.captureProvenance == .injectedTestInput)
        #expect(meters[0].obs.renderProvenance == .injectedTestRender)
        #expect(meters[0].obs.renderCallbackSeq == 1)
        #expect(meters[0].ticks == 1 && !meters[0].triggered)

        // Second poll observes the exact same blockSeq and sampleRange and cannot count as a second overlap.
        #expect(meters[1].obs.blockSeq == 1)
        #expect(meters[1].obs.sampleRange == AudioSampleRange(start: 0, end: 1600))
        #expect(meters[1].obs.blocksSinceLastDrain == 0)
        #expect(meters[1].obs.isFreshBlock == false)
        #expect(meters[1].obs.overwrittenMeterBlocksSinceLastDrain == 0)
        #expect(meters[1].obs.renderCallbackSeq == 2)
        #expect(meters[1].sample.you == meters[0].sample.you)
        #expect(meters[1].ticks == 1 && !meters[1].triggered)
        #expect(h.runtime.interruptCount == 0)
        await h.store.endLiveSession()
    }

    @Test("Contrasts two independent capture blocks: fresh blockSeq and contiguous sampleRange on both polls")
    func testTwoIndependentUtterances() async throws {
        let h = try await makeHarness()
        defer { h.cleanup() }
        let loud = try makeLoud100msBuffer()

        h.graph.tap.receive(loud, time: AVAudioTime(hostTime: 20_000))
        renderLoudPlaybackFrame(into: h.graph.playback)
        h.host.pumpAudioForTesting()

        h.graph.tap.receive(loud, time: AVAudioTime(hostTime: 20_100))
        renderLoudPlaybackFrame(into: h.graph.playback)
        try await h.runtime.wait(for: "auto-barge-in interrupt", until: { $0.interruptCount == 1 }) {
            h.host.pumpAudioForTesting()
        }

        let meters = pollMeterEvents(from: h.events())
        #expect(meters.count == 2)
        #expect(meters[0].obs.blockSeq == 1)
        #expect(meters[0].obs.sampleRange == AudioSampleRange(start: 0, end: 1600))
        #expect(meters[0].obs.blocksSinceLastDrain == 1 && meters[0].obs.isFreshBlock)
        #expect(meters[1].obs.blockSeq == 2)
        #expect(meters[1].obs.sampleRange == AudioSampleRange(start: 1600, end: 3200))
        #expect(meters[1].obs.blocksSinceLastDrain == 1 && meters[1].obs.isFreshBlock)
        #expect(meters[1].ticks == 2 && meters[1].triggered)
        #expect(h.runtime.interruptCount == 1)
        #expect(h.events().contains {
            if case .appIntervention(.autoBargeInOverlap) = $0.kind { return true }
            return false
        })
        #expect(h.events().contains {
            if case .playbackFlushed(1, 1, 960, let render?) = $0.kind {
                return render.fromFlush && render.renderProvenance == .injectedTestRender
            }
            return false
        })
        #expect(h.events().contains {
            if case .meterSample(_, let obs?, _, _) = $0.kind {
                return obs.meterSource == .playbackFlush
            }
            return false
        })
        await h.store.endLiveSession()
    }

    @Test("Multi-block RMS overwrite counterexample: 2x receive before 1x pump counts overwritten meter readout without dropping audio")
    func testMultiBlockRMSOverwriteWithoutDroppingAudio() async throws {
        let h = try await makeHarness()
        defer { h.cleanup() }
        let loud = try makeLoud100msBuffer()

        h.graph.tap.receive(loud, time: AVAudioTime(hostTime: 30_000))
        h.graph.tap.receive(loud, time: AVAudioTime(hostTime: 30_100))
        renderLoudPlaybackFrame(into: h.graph.playback)
        h.host.pumpAudioForTesting()

        let meters = pollMeterEvents(from: h.events())
        #expect(meters.count == 1)
        #expect(meters[0].obs.blockSeq == 2)
        #expect(meters[0].obs.sampleRange == AudioSampleRange(start: 1600, end: 3200))
        #expect(meters[0].obs.blocksSinceLastDrain == 2)
        #expect(meters[0].obs.overwrittenMeterBlocksSinceLastDrain == 1)
        #expect(meters[0].obs.isFreshBlock == true)
        #expect(meters[0].obs.totalCapturedSamples16k == 3200)
        #expect(meters[0].ticks == 1 && !meters[0].triggered)
        #expect(h.runtime.interruptCount == 0)

        // All 3200 samples remain intact in the accumulator (not dropped).
        let flushed = h.host.finishMicrophoneTurnObserved()
        #expect(flushed.count == 1)
        #expect(flushed[0].data.count == 6400)
        #expect(flushed[0].metadata?.sampleRange == AudioSampleRange(start: 0, end: 3200))
        await h.store.endLiveSession()
    }

    @Test("PlaybackRingBuffer exposes render stats, wraps advance ring at 64, and records rendered silence")
    func testPlaybackRingBufferRenderStats() {
        let ring = PlaybackRingBuffer(recordsPlayback: true)
        for seq in 1...80 {
            ring.enqueue(Data([0x10, 0x20]), unitSeq: UInt64(seq), epoch: 1) // 1 frame each
        }
        var out = [Float](repeating: 0, count: 100)
        out.withUnsafeMutableBufferPointer { _ = ring.renderInto($0.baseAddress!, frameCount: 100) }
        let first = ring.drainObserved()
        #expect(first.advances.count == 64)
        #expect(first.advances.last?.unitSeq == 80)
        #expect(first.recording?.count == 200) // 80 audio frames + 20 underrun silence frames (Int16LE)
        #expect(first.stats.renderCallbackSeq == 1)
        #expect(first.stats.callbacksSinceLastDrain == 1)
        #expect(first.stats.underrunFrames == 20)
        #expect(first.stats.droppedAdvanceCount == 16)

        // Second drain with no renderInto call reports 0 callbacksSinceLastDrain while keeping cumulative counts.
        let second = ring.drainObserved()
        #expect(second.stats.renderCallbackSeq == 1)
        #expect(second.stats.callbacksSinceLastDrain == 0)
        #expect(second.stats.underrunFrames == 20)
        #expect(second.stats.droppedAdvanceCount == 16)
    }

    @Test("Cross-unit backlog preserves per-unit closing hostTime; trailing block never overwrites; oversized multi-unit buffer yields nil")
    func testPerUnitHostTimeAttributionAcrossBacklog() async throws {
        let h = try await makeHarness()
        defer { h.cleanup() }
        let block = try makeLoud100msBuffer()

        // 10 blocks -> unit 1 closes on hostTime 1010; next 10 blocks -> unit 2 closes on 1020;
        // 1 trailing remainder block arrives on 1021 before a single pumpAudioForTesting().
        for i in 1...10 {
            h.graph.tap.receive(block, time: AVAudioTime(hostTime: UInt64(1000 + i)))
        }
        for i in 11...20 {
            h.graph.tap.receive(block, time: AVAudioTime(hostTime: UInt64(1000 + i)))
        }
        h.graph.tap.receive(block, time: AVAudioTime(hostTime: 1021))
        h.host.pumpAudioForTesting()

        let enqueued = h.events().compactMap { event -> CapturedAudioMetadata? in
            if case .captureUnitEnqueued(let meta, _, _) = event.kind { return meta }
            return nil
        }
        #expect(enqueued.count == 2)
        #expect(enqueued[0].sampleRange == AudioSampleRange(start: 0, end: 16_000))
        #expect(enqueued[0].audioTimeHostTime == 1010)
        #expect(enqueued[1].sampleRange == AudioSampleRange(start: 16_000, end: 32_000))
        #expect(enqueued[1].audioTimeHostTime == 1020)

        let meters = pollMeterEvents(from: h.events())
        #expect(meters.last?.obs.audioTimeHostTime == 1021)

        // Single oversized buffer spanning 2 full units (32,000 samples) -> ambiguous hostTime must be nil.
        let oversized = try makePCM16kBuffer(frames: 32_000)
        h.graph.tap.receive(oversized, time: AVAudioTime(hostTime: 9999))
        h.host.pumpAudioForTesting()

        let allEnqueued = h.events().compactMap { event -> CapturedAudioMetadata? in
            if case .captureUnitEnqueued(let meta, _, _) = event.kind { return meta }
            return nil
        }
        #expect(allEnqueued.count == 4)
        #expect(allEnqueued[2].sampleRange == AudioSampleRange(start: 32_000, end: 48_000))
        #expect(allEnqueued[2].audioTimeHostTime == nil)
        #expect(allEnqueued[3].sampleRange == AudioSampleRange(start: 48_000, end: 64_000))
        #expect(allEnqueued[3].audioTimeHostTime == nil)

        await h.store.endLiveSession()
    }

    @Test("Pause and session end emit only the real flush once, never fabricated duplicate playbackFlushed events")
    func testNoFabricatedDuplicatePlaybackFlushOnPauseAndEnd() async throws {
        let h = try await makeHarness()
        defer { h.cleanup() }
        renderLoudPlaybackFrame(into: h.graph.playback)

        await h.store.pauseForSystemReason(.userPaused)
        let flushesAfterPause = h.events().filter {
            if case .playbackFlushed = $0.kind { return true }
            return false
        }
        let noOpsAfterPause = h.events().filter {
            if case .playbackFlushNoOp("no_active_graph") = $0.kind { return true }
            return false
        }
        #expect(flushesAfterPause.count == 1)
        #expect(noOpsAfterPause.count == 1)

        // Ending from paused must not synthesize any extra `.playbackFlushed`.
        await h.store.endLiveSession()
        let flushesAfterEnd = h.events().filter {
            if case .playbackFlushed = $0.kind { return true }
            return false
        }
        #expect(flushesAfterEnd.count == 1)

        // Ending directly from active also emits only the single real flush from stopAudioCapture().
        let h2 = try await makeHarness()
        defer { h2.cleanup() }
        renderLoudPlaybackFrame(into: h2.graph.playback)
        await h2.store.endLiveSession()
        let directEndFlushes = h2.events().filter {
            if case .playbackFlushed = $0.kind { return true }
            return false
        }
        let directEndNoOps = h2.events().filter {
            if case .playbackFlushNoOp("no_active_graph") = $0.kind { return true }
            return false
        }
        #expect(directEndFlushes.count == 1)
        #expect(directEndNoOps.count >= 2)
    }

    @Test("Mute clears cached capture meter metadata so flush after immediate unmute never pairs zero level with pre-mute block")
    func testMuteClearsCachedMeterMetadataBeforeFlush() async throws {
        let h = try await makeHarness()
        defer { h.cleanup() }
        let loud = try makeLoud100msBuffer()

        h.graph.tap.receive(loud, time: AVAudioTime(hostTime: 40_000))
        h.host.pumpAudioForTesting()
        let before = try #require(pollMeterEvents(from: h.events()).last)
        #expect(before.obs.blockSeq == 1 && before.obs.audioTimeHostTime == 40_000 && before.sample.you > 0)

        h.host.setMicMuted(true)
        h.host.setMicMuted(false)
        // Flush before the next poll arrives.
        renderLoudPlaybackFrame(into: h.graph.playback)
        h.host.flushPlaybackImmediately()

        let flushMeters = h.events().compactMap { event -> (WaveLevelSample, CaptureMeterObservation)? in
            if case .meterSample(let sample, let obs?, _, _) = event.kind, obs.meterSource == .playbackFlush {
                return (sample, obs)
            }
            return nil
        }
        let after = try #require(flushMeters.last)
        #expect(after.0.you == 0)
        #expect(after.1.blockSeq == 0)
        #expect(after.1.sampleRange == nil)
        #expect(after.1.audioTimeHostTime == nil)
        await h.store.endLiveSession()
    }

    @Test("Mic mute partial discard advances diagnosticAudioContinuityGeneration and clears blockSeq without changing hardware captureGeneration")
    @MainActor
    func muteDiscardPreservesHardwareCaptureGeneration() async throws {
        let h = try await makeHarness()
        defer { h.cleanup() }
        let hwGenBefore = h.host.captureGeneration
        let diagGenBefore = h.host.diagnosticAudioContinuityGeneration
        #expect(hwGenBefore > 0)
        #expect(diagGenBefore > 0)

        let oneSec = try makePCM16kBuffer(frames: 16_000, amplitude: 0.2)
        let halfSec = try makePCM16kBuffer(frames: 8_000, amplitude: 0.2)
        h.graph.tap.receive(oneSec, time: nil)
        h.host.pumpAudioForTesting()
        let firstPoll = try #require(pollMeterEvents(from: h.events()).last)
        #expect(firstPoll.obs.captureGeneration == diagGenBefore)

        // Buffer an incomplete partial and mute through MacAudioHost: only diagnostic continuity advances.
        h.graph.tap.receive(halfSec, time: nil)
        h.host.pumpAudioForTesting()
        h.host.setMicMuted(true)
        #expect(h.host.captureGeneration == hwGenBefore)
        #expect(h.host.diagnosticAudioContinuityGeneration == diagGenBefore &+ 1)
        #expect(h.graph.tap.drainObserved().blockSeq == 0)

        h.host.pumpAudioForTesting()
        let mutedPoll = try #require(pollMeterEvents(from: h.events()).last)
        #expect(mutedPoll.obs.captureGeneration == diagGenBefore &+ 1)
        #expect(mutedPoll.obs.blockSeq == 0)
        #expect(h.host.captureGeneration == hwGenBefore)

        // Also cover tap-side continuity discontinuity synced inside publishAudio() (without setMicMuted).
        h.host.setMicMuted(false)
        h.graph.tap.receive(halfSec, time: nil)
        h.host.pumpAudioForTesting()
        h.graph.tap.setMuted(true)
        h.host.pumpAudioForTesting()
        #expect(h.host.captureGeneration == hwGenBefore)
        #expect(h.host.diagnosticAudioContinuityGeneration == diagGenBefore &+ 2)
        let syncedPoll = try #require(pollMeterEvents(from: h.events()).last)
        #expect(syncedPoll.obs.captureGeneration == diagGenBefore &+ 2)

        // Immediate unmute keeps blockSeq == 0 until a fresh capture block arrives.
        h.host.setMicMuted(false)
        #expect(h.graph.tap.drainObserved().blockSeq == 0)

        // Next captured unit carries the updated diagnostic generation while hardware generation stays constant.
        h.graph.tap.receive(oneSec, time: nil)
        h.host.pumpAudioForTesting()
        #expect(h.graph.tap.drainObserved().blockSeq > 0)
        let enqueuedMetas = h.events().compactMap { event -> CapturedAudioMetadata? in
            if case .captureUnitEnqueued(let meta, _, _) = event.kind { return meta }
            return nil
        }
        #expect(enqueuedMetas.count == 2)
        #expect(enqueuedMetas[0].sampleRange == AudioSampleRange(start: 0, end: 16_000))
        let secondRange = try #require(enqueuedMetas[1].sampleRange)
        #expect(secondRange.start > 16_000 && secondRange.count == 16_000)
        #expect(enqueuedMetas[0].captureGeneration == diagGenBefore)
        #expect(enqueuedMetas[1].captureGeneration == diagGenBefore &+ 2)
        #expect(h.host.captureGeneration == hwGenBefore)

        let traceLines = h.events().enumerated().map { DuplexTraceLine.event(seq: UInt64($0.offset + 1), $0.element) }
        let report = DuplexTraceAnalyzer.analyze(lines: traceLines)
        #expect(report.integrity.sampleAnomalies.isEmpty)

        // Real hardware lifecycle transitions (pause/resume) must still advance both generations.
        h.host.pauseAudioCapture()
        #expect(h.host.captureGeneration == hwGenBefore &+ 1)
        #expect(h.host.diagnosticAudioContinuityGeneration == diagGenBefore &+ 3)
        try h.host.resumeAudioCapture()
        #expect(h.host.captureGeneration == hwGenBefore &+ 2)
        #expect(h.host.diagnosticAudioContinuityGeneration == diagGenBefore &+ 4)

        await h.store.endLiveSession()
    }
}
