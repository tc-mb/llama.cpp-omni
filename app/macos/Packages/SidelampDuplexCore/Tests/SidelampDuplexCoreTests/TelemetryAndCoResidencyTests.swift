import Foundation
import Testing
@testable import SidelampDuplexCore

@Suite("O5 Telemetry, Memory Budget and Co-Residency")
struct TelemetryAndCoResidencyTests {

    @Test("O5 separates disk size from LES resident planning estimate and fits comfortably on 32 GiB")
    func o5DiskVsResidentPlanningFit() {
        let o5 = ModelCatalog.omni5
        let gib = UnifiedMemoryEstimator.bytesPerGiB

        #expect(o5.diskSizeBytes > o5.estimatedWeightBytes * 2)
        #expect(o5.visionLoadMode == .deferredOnFirstFrame)

        let fit32 = UnifiedMemoryEstimator.assess(profile: o5, nCtx: 16_384, deviceMemoryBytes: 32 * gib)
        #expect(fit32.level == .fits)
        #expect(fit32.breakdown.diskSizeBytes == o5.totalDiskSizeBytes)
        #expect(fit32.breakdown.visionLoadMode == .deferredOnFirstFrame)
        // Deferred vision stays reserved in planning budget and labeled as on-demand (not resident).
        #expect(fit32.breakdown.multimodalEncodersBytes == o5.estimatedVisionEncoderBytes)

        let fit16 = UnifiedMemoryEstimator.assess(profile: o5, nCtx: 16_384, deviceMemoryBytes: 16 * gib)
        #expect(fit16.level == .fits || fit16.level == .tight)
        #expect(fit16.estimatedTotalBytes < fit16.safeBudgetBytes)
    }

    @Test("Co-resident O5 events with nil helper footprint preserve specialist helperBytes and track separate peaks")
    @MainActor
    func coResidencyFootprintAndPeaks() async throws {
        let runtime = FakeAssistantRuntime()
        runtime.usesSeparateSpecialistProcess = true
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: FakeMediaHost(),
            platformVerified: runtime.capabilities,
            deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB
        )

        // 1. O5 loads in-process (helperFootprintBytes == nil).
        runtime.emit(.bundleReady(modelName: "MiniCPM-o-5-Q3mix-p45-LES.gguf", helperFootprintBytes: nil))
        let appAfterO5 = try #require(store.footprint.appBytes)
        #expect(store.residentModelIDs.contains(ModelCatalog.omni5.id))
        #expect(store.footprint.helperBytes == nil)

        // 2. Co-resident specialist runs a dispatched turn in the isolated helper process (2.4 GiB).
        let helperBytes: UInt64 = 2_400_000_000
        _ = try await store.dispatchSpecialistTurn(
            specialist: ModelCatalog.text15B,
            taskDescription: "总结",
            prompt: "请简短总结"
        )
        let msgID = try #require(store.messages.last?.id)
        runtime.emit(.specialistRuntimeUpdated(SpecialistRuntimeTelemetry(
            modelID: ModelCatalog.text15B.id,
            modelName: ModelCatalog.text15B.displayName,
            lesActive: true,
            moeSlotBank: 16,
            parkedExpertMemory: true
        )))
        runtime.emit(.turnCompleted(
            messageID: msgID,
            metrics: TurnMetrics(prefillMs: 80, decodeMs: 220, ttftMs: 90, tokensPerSec: 45, outputTokens: 20),
            footprintBytes: helperBytes
        ))
        #expect(store.footprint.helperBytes == helperBytes)
        #expect(store.engineRuntime.specialist?.modelID == ModelCatalog.text15B.id)
        #expect(store.engineRuntime.specialist?.moeSlotBank == 16)

        // 3. O5 Live session emits events with helperFootprintBytes == nil; specialist helperBytes MUST NOT be wiped.
        try await store.startLiveSession()
        runtime.emit(.visionState(
            VisionRuntimeState(visionLoaded: false, effectiveTier: .audioOnly, effectiveStride: 1),
            footprintBytes: nil
        ))
        let unitMetrics = LiveUnitMetrics(
            msEncode: 18,
            msLlmDecode: 340,
            msLlmSeal: 42,
            msCheckpointSave: 8,
            msTalker: 210,
            msWaveform: 65,
            msUnitWall: 640,
            rtf: 0.64,
            audioTokens: 10,
            imageTokens: 0,
            speechTokens: 14,
            outputAudioFrames: 24_000
        )
        let kv = LiveKvTelemetry(
            used: 320,
            capacity: 16_384,
            systemPreserved: 0,
            nextPosition: 324,
            talkerCapacity: 4_096,
            voicePosition: 88,
            checkpointBytes: 96 * 1024 * 1024,
            checkpointSaves: 3,
            fastRestores: 1,
            fullRebuilds: 0,
            rollingSlides: 0
        )
        runtime.emit(.decision(kind: .speak, text: "hello", kv: kv, metrics: unitMetrics, unitSeq: 1, epoch: 0))
        runtime.emit(.unitMetrics(unitMetrics, helperFootprintBytes: nil, unitSeq: 1, epoch: 0))

        #expect(store.footprint.helperBytes == helperBytes)
        #expect((store.liveAppPeakMemoryBytes ?? 0) >= appAfterO5)
        #expect((store.liveTotalPeakMemoryBytes ?? 0) >= appAfterO5 + helperBytes)
        // When O5 is in-process, telemetry.livePeakMemoryBytes tracks appBytes (not replaced by helperBytes alone).
        #expect(store.telemetry.livePeakMemoryBytes == store.liveAppPeakMemoryBytes)

        // 4. Specialist unload explicitly clears helperBytes and specialist runtime telemetry.
        runtime.emit(.specialistRuntimeUpdated(nil))
        runtime.emit(.residentModelReleased(id: ModelCatalog.text15B.id))
        #expect(store.footprint.helperBytes == nil)
        #expect(store.engineRuntime.specialist == nil)
    }

    @Test("O5 hybrid KV and session summary record truthful metrics without fabricating unavailable fields")
    @MainActor
    func o5TruthfulTelemetryAndBenchmark() async throws {
        let runtime = FakeAssistantRuntime()
        runtime.usesSeparateSpecialistProcess = true
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: FakeMediaHost(),
            platformVerified: runtime.capabilities,
            deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB
        )

        runtime.emit(.bundleReady(modelName: "MiniCPM-o-5-Q3mix-p45-LES.gguf", helperFootprintBytes: nil))
        let profile = OmniRuntimeTelemetry(
            executor: "stream",
            contextCells: 16_384,
            talkerCapacity: 4_096,
            expertSlots: 16,
            prefetchDepth: 8,
            moeGeometry: MoeGeometrySnapshot(
                layerCount: 40,
                expertCount: 256,
                expertsUsed: 8,
                bytesPerSlot: 92 * 1024 * 1024
            ),
            modelFileBytes: 18_200_000_000,
            auxiliaryFileBytes: 1_370_000_000,
            visionFileBytes: 910_000_000,
            visionLoaded: false
        )
        let initialKv = LiveKvTelemetry(
            used: 96,
            capacity: 16_384,
            systemPreserved: 0,
            nextPosition: 96,
            talkerCapacity: 4_096,
            voicePosition: 0
        )
        runtime.emit(.omniRuntimeUpdated(profile, kv: initialKv))

        #expect(store.engineRuntime.omni?.executor == "stream")
        #expect(store.engineRuntime.omni?.expertSlots == 16)
        #expect(store.engineRuntime.omni?.visionLoaded == false)
        #expect(store.engineRuntime.omni?.visionCoremlActive == false)
        #expect(store.latestKv?.used == 96)
        #expect(store.latestKv?.droppedTurns == nil)
        #expect(store.latestKv?.droppedUnits == nil)

        try await store.startLiveSession()
        let sessionID = try #require(store.live.liveSessionID)
        let unitMetrics = LiveUnitMetrics(
            msEncode: 20,
            msLlmDecode: 410,
            msTalker: 220,
            msWaveform: 90,
            msUnitWall: 740,
            rtf: 0.74
        )
        let unitKv = LiveKvTelemetry(
            used: 640,
            capacity: 16_384,
            systemPreserved: 0,
            nextPosition: 645,
            talkerCapacity: 4_096,
            voicePosition: 120
        )
        runtime.emit(.decision(kind: .speak, text: "test", kv: unitKv, metrics: unitMetrics, unitSeq: 1, epoch: 0))
        runtime.emit(.unitMetrics(unitMetrics, helperFootprintBytes: nil, unitSeq: 1, epoch: 0))
        #expect(store.telemetry.liveLastRTF == 0.74)

        let summary = LiveSessionSummary(
            firstAudioMs: nil,
            droppedTurns: nil,
            kvPeakUsed: 1_280,
            totalUnits: 6,
            speakUnits: 3,
            listenUnits: 2,
            listenWithTailUnits: 1,
            unitTotalP50Ms: 680,
            unitTotalP95Ms: 920,
            slowUnitsOver1s: 0,
            medianRTF: 0.68,
            fastRestores: 2,
            fullRebuilds: 0
        )
        runtime.emit(.closed(sessionID: sessionID, summary: summary, helperFootprintBytes: nil))

        let bench = try #require(store.benchmarks[ModelCatalog.omni5.id])
        #expect(bench.firstAudioMs == nil)
        #expect(bench.unitTotalP50Ms == 680)
        #expect(bench.kvPeakUsed == 1_280)
        #expect(bench.rtf == 0.68)

        // Verify JSON round-trip preserves new LiveSessionSummary fields and decodes legacy payloads cleanly.
        let encoded = try JSONEncoder().encode(summary)
        let decoded = try JSONDecoder().decode(LiveSessionSummary.self, from: encoded)
        #expect(decoded == summary)

        let legacyJSON = Data("{\"totalUnits\":4,\"speakUnits\":2}".utf8)
        let legacyDecoded = try JSONDecoder().decode(LiveSessionSummary.self, from: legacyJSON)
        #expect(legacyDecoded.totalUnits == 4)
        #expect(legacyDecoded.slowUnitsOver1s == nil)
        #expect(legacyDecoded.medianRTF == nil)
        #expect(legacyDecoded.fastRestores == nil)
    }

    @Test("HostMemorySampler returns bounded non-underflowing macOS memory snapshot")
    func hostMemorySamplerSanity() throws {
        let sample = try #require(HostMemorySampler.sample())
        #expect(sample.physicalBytes > 0)
        // Saturating arithmetic guarantees components never wrap around to huge UInt64 values.
        #expect(sample.appAndWiredBytes <= sample.physicalBytes * 2)
        #expect(sample.cachedFilesBytes <= sample.physicalBytes * 2)
        #expect(sample.freeBytes <= sample.physicalBytes * 2)
    }
}
