import Foundation
import Observation

@MainActor
@Observable
public final class TelemetryStore {
    public internal(set) var latestMetrics: LiveUnitMetrics?
    public internal(set) var latestKv: LiveKvTelemetry?
    public internal(set) var lastSummary: LiveSessionSummary?
    public internal(set) var latestTurnMetrics: TurnMetrics?
    public internal(set) var lastTelemetrySource: TelemetrySource?
    public internal(set) var footprint = RuntimeFootprint()
    public internal(set) var engineRuntime = EngineRuntimeSnapshot()
    public internal(set) var telemetryHistory: [TelemetryPoint] = []
    public internal(set) var benchmarks: [String: ModelBenchmarkRecord] = [:]
    public internal(set) var waveSamples: [WaveLevelSample] = []

    /// Measured peak for the active live workload (in-process O5 uses `appBytes`; co-resident totals track `app + helper`).
    public internal(set) var liveAppPeakMemoryBytes: UInt64?
    public internal(set) var liveTotalPeakMemoryBytes: UInt64?

    @ObservationIgnored var currentMetricsUnit: UInt64?
    @ObservationIgnored var telemetryStart = Date.now
    @ObservationIgnored var livePeakMemoryBytes: UInt64?
    @ObservationIgnored var liveLastRTF: Double?

    public init() {
        self.footprint.appBytes = ProcessFootprintSampler.currentProcessBytes()
    }

    public func refreshAppFootprint() {
        let next = RuntimeFootprint(
            appBytes: ProcessFootprintSampler.currentProcessBytes(),
            helperBytes: footprint.helperBytes
        )
        if footprint != next { footprint = next }
    }

    /// Updates process footprints without wiping a co-resident helper when an in-process O5 event omits `helperBytes`.
    /// Pass `clearHelperIfNil: true` ONLY on helper unload, reap, or fault.
    public func updateFootprint(
        _ helperBytes: UInt64?,
        clearHelperIfNil: Bool = false,
        isLiveNonEnded: Bool,
        isInProcessOmni: Bool = false
    ) {
        let app = ProcessFootprintSampler.currentProcessBytes()
        let resolvedHelper = helperBytes ?? (clearHelperIfNil ? nil : footprint.helperBytes)
        let next = RuntimeFootprint(appBytes: app, helperBytes: resolvedHelper)
        if footprint != next { footprint = next }
        if isLiveNonEnded {
            if let app {
                liveAppPeakMemoryBytes = max(liveAppPeakMemoryBytes ?? app, app)
            }
            let total: UInt64? = if isInProcessOmni {
                app.map { $0 &+ (resolvedHelper ?? 0) } ?? resolvedHelper
            } else {
                resolvedHelper ?? app
            }
            if let total {
                liveTotalPeakMemoryBytes = max(liveTotalPeakMemoryBytes ?? total, total)
            }
            let liveModelPeak: UInt64? = isInProcessOmni ? app : (resolvedHelper ?? app)
            if let liveModelPeak {
                livePeakMemoryBytes = max(livePeakMemoryBytes ?? liveModelPeak, liveModelPeak)
            }
        }
    }

    public func recordTelemetry(
        rtf: Double? = nil,
        tokensPerSec: Double? = nil,
        msUnitWall: Double? = nil,
        memoryBytes: UInt64?,
        pressure: PressureLevel
    ) {
        let now = Date.now
        telemetryHistory.append(
            TelemetryPoint(
                timestamp: now,
                elapsedSeconds: max(0, Int(now.timeIntervalSince(telemetryStart))),
                rtf: rtf,
                tokensPerSec: tokensPerSec,
                msUnitWall: msUnitWall,
                memoryBytes: memoryBytes,
                pressure: pressure
            )
        )
        if telemetryHistory.count > 120 {
            telemetryHistory.removeFirst(telemetryHistory.count - 120)
        }
    }

    public func acceptMetricsUnit(_ seq: UInt64?) -> Bool {
        guard let seq else { return true }
        if let currentMetricsUnit, seq < currentMetricsUnit { return false }
        currentMetricsUnit = seq
        return true
    }

    public func appendWaveSample(_ sample: WaveLevelSample) {
        // One inout access publishes one Observation change, including eviction.
        func append(to history: inout [WaveLevelSample]) {
            history.append(sample)
            if history.count > 160 { history.removeFirst(history.count - 160) }
        }
        append(to: &waveSamples)
    }

    public func resetForNewLiveSession() {
        latestMetrics = nil
        lastSummary = nil
        livePeakMemoryBytes = nil
        liveAppPeakMemoryBytes = nil
        liveTotalPeakMemoryBytes = nil
        liveLastRTF = nil
        currentMetricsUnit = nil
    }

    public func clearForNonLiveSwitch() {
        latestKv = nil
        latestMetrics = nil
        lastSummary = nil
    }

    public func recordLiveClosed(
        summary: LiveSessionSummary?,
        selectedModel: ModelProfile,
        helperBytes: UInt64?,
        isInProcessOmni: Bool = false
    ) {
        lastSummary = summary
        updateFootprint(helperBytes, clearHelperIfNil: false, isLiveNonEnded: false, isInProcessOmni: isInProcessOmni)
        if let summary {
            let previous = benchmarks[selectedModel.id]
            benchmarks[selectedModel.id] = ModelBenchmarkRecord(
                modelID: selectedModel.id,
                modelName: selectedModel.displayName,
                family: selectedModel.family,
                ttftMs: previous?.ttftMs,
                tokensPerSec: previous?.tokensPerSec,
                firstAudioMs: summary.firstAudioMs,
                unitTotalP50Ms: summary.unitTotalP50Ms,
                rtf: summary.medianRTF ?? liveLastRTF,
                kvPeakUsed: summary.kvPeakUsed ?? latestKv?.used,
                peakMemoryBytes: livePeakMemoryBytes ?? (isInProcessOmni ? footprint.appBytes : footprint.helperBytes)
            )
        }
    }

    public func recordTurnCompletion(
        metrics: TurnMetrics,
        selectedModel: ModelProfile,
        helperBytes: UInt64?,
        pressure: PressureLevel,
        isInProcessSpecialist: Bool = false
    ) {
        latestTurnMetrics = metrics
        lastTelemetrySource = .turn
        updateFootprint(
            isInProcessSpecialist ? nil : helperBytes,
            clearHelperIfNil: isInProcessSpecialist,
            isLiveNonEnded: false,
            isInProcessOmni: false
        )
        let recordedMemory = helperBytes ?? (isInProcessSpecialist ? footprint.appBytes : nil)
        recordTelemetry(tokensPerSec: metrics.tokensPerSec, memoryBytes: recordedMemory, pressure: pressure)
        let previous = benchmarks[selectedModel.id]
        benchmarks[selectedModel.id] = ModelBenchmarkRecord(
            modelID: selectedModel.id,
            modelName: selectedModel.displayName,
            family: selectedModel.family,
            ttftMs: metrics.ttftMs,
            tokensPerSec: metrics.tokensPerSec,
            firstAudioMs: previous?.firstAudioMs,
            unitTotalP50Ms: previous?.unitTotalP50Ms,
            rtf: previous?.rtf,
            kvPeakUsed: previous?.kvPeakUsed,
            peakMemoryBytes: metrics.peakMemoryBytes
        )
    }
}
