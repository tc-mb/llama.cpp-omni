import AppKit
import Charts
import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

private enum PerformanceTab: String, CaseIterable, Identifiable {
    case overview = "内存与进程"
    case timings = "耗时与趋势"
    case models = "模型与对比"
    var id: String { rawValue }
    var displayTitle: LocalizedStringResource {
        switch self {
        case .overview: L("内存与进程")
        case .timings: L("耗时与趋势")
        case .models: L("模型与对比")
        }
    }
}

private enum PerformanceTimelineMode { case pace, memory }

/// Activity Monitor-inspired independent Diagnostics & Performance window (`⌥⌘P`).
/// Strictly honors telemetry honesty: unavailable metrics are omitted rather than zero-padded.
public struct PerformanceMonitorView: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.sidelampMetrics) private var metrics
    @State private var activeTab: PerformanceTab = .overview
    @State private var timelineMode = PerformanceTimelineMode.pace
    @State private var isUnloading = false
    @State private var showsDiagnosticExport = false
    @State private var diagnosticExportStatus: String?
    @State private var diagnosticExportError: String?
    @State private var failure: String?
    @State private var hostMemory: HostMemorySnapshot?
    private let store: DuplexSessionStore
    private let configuredToken2WavSteps: Int?

    public init(store: DuplexSessionStore, configuredToken2WavSteps: Int? = nil) {
        self.store = store
        self.configuredToken2WavSteps = configuredToken2WavSteps
    }

    static func token2WavStepsReadout(active: Int?, configured: Int?) -> String? {
        guard let active else { return nil }
        if let configured, configured != active {
            return LS("\(active)-step · 待重载（\(configured)-step）")
        }
        return "\(active)-step"
    }

    static func showsHelperProcessRow(in store: DuplexSessionStore) -> Bool {
        store.usesSeparateSpecialistProcess
    }

    public var body: some View {
        VStack(spacing: 0) {
            activityHeader
            SidelampHairline()
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    PerformanceKPIStrip(store: store)
                    switch activeTab {
                    case .overview:
                        InstrumentSection(title: LS("Apple Silicon 统一内存预算地图")) {
                            PerformanceMemoryMapSection(store: store, hostMemory: hostMemory)
                        }
                        InstrumentSection(title: LS("内存占用明细")) { ActivityProcessTable(store: store) }
                        if store.isModelLoaded || InspectorSubsystemSection.hasVision(store.selectedModel.capabilities) {
                            InstrumentSection(title: LS("模型引擎、LES 与上下文水位")) {
                                InspectorSubsystemSection(store: store, configuredToken2WavSteps: configuredToken2WavSteps)
                            }
                        }
                    case .timings:
                        InstrumentSection(title: LS("分阶段耗时瀑布")) { InspectorWaterfallSection(store: store) }
                        if store.l1VisionStatus != nil || store.visionState != nil || store.latestMetrics?.visionSlices != nil {
                            InstrumentSection(title: LS("视觉预览与负载压力")) { InspectorVisionSection(store: store) }
                        }
                        InstrumentSection(title: LS("运行速度与内存趋势")) {
                            PerformanceTimelineSection(store: store, timelineMode: $timelineMode)
                        }
                    case .models:
                        if let summary = store.lastSummary {
                            InstrumentSection(title: LS("最近实时通话摘要")) {
                                LatestLiveSummarySection(summary: summary, peakBytes: store.liveAppPeakMemoryBytes)
                            }
                        }
                        InstrumentSection(title: LS("近期会话实测摘要")) {
                            PerformanceBenchmarkSection(store: store)
                        }
                    }
                }
                .padding(20)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .frame(minWidth: 680, minHeight: 520)
        .background(theme.surface)
        .foregroundStyle(theme.ink)
        .onAppear {
            store.refreshAppFootprint()
            if store.isDeveloperMode { hostMemory = HostMemorySampler.sample() }
        }
        // Sample host-wide Mach VM stats ONLY while this window stays open (zero cost when closed).
        .task(id: store.isDeveloperMode) {
            guard store.isDeveloperMode else {
                hostMemory = nil
                return
            }
            while !Task.isCancelled {
                store.refreshAppFootprint()
                hostMemory = HostMemorySampler.sample()
                do { try await Task.sleep(for: .seconds(2)) } catch { return }
            }
        }
        .sheet(isPresented: $showsDiagnosticExport) { diagnosticExportSheet }
    }

    private var activityHeader: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .center, spacing: 10) {
                Text(L("诊断与性能"))
                    .font(.title3.weight(.semibold))
                    .lineLimit(1)
                    .accessibilityAddTraits(.isHeader)

                Spacer(minLength: 12)

                Button(L("导出诊断包")) {
                    diagnosticExportStatus = nil
                    diagnosticExportError = nil
                    showsDiagnosticExport = true
                }
                .buttonStyle(.bordered)
                .fixedSize()

                Button(isUnloading ? LS("释放中…") : LS("释放内存"), action: unload)
                    .buttonStyle(.bordered)
                    .fixedSize()
                    .disabled(!canUnload)
            }
            .controlSize(.small)

            ViewThatFits(in: .horizontal) {
                HStack(alignment: .center, spacing: 12) {
                    tabPicker
                    Spacer(minLength: 12)
                    hardwareCaption
                }
                VStack(alignment: .leading, spacing: 8) {
                    tabPicker
                    hardwareCaption
                }
            }
            if let failure { Text(failure).font(.caption).foregroundStyle(theme.cinnabar) }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
        .background(theme.chrome)
    }

    private var tabPicker: some View {
        Picker(L("诊断视图"), selection: $activeTab) {
            ForEach(PerformanceTab.allCases) { tab in
                Text(tab.displayTitle).tag(tab)
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .controlSize(.small)
        .fixedSize()
    }

    private var hardwareCaption: some View {
        Text(store.hardwareProfile.compactDescription(includesUnifiedMemoryLabel: true))
            .font(.caption.monospaced())
            .monospacedDigit()
            .foregroundStyle(theme.ink2)
            .lineLimit(1)
            .truncationMode(.tail)
    }

    private var diagnosticExportSheet: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Label(L("导出脱敏引擎诊断包"), systemImage: "shippingbox")
                    .font(.headline)
                Spacer()
                Button(L("关闭")) { showsDiagnosticExport = false }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .keyboardShortcut(.cancelAction)
            }
            Text(L("自动移除对话内容、剪贴板、窗口标题和个人路径，仅保留设备与性能统计。"))
                .font(.caption)
                .foregroundStyle(theme.ink2)

            VStack(alignment: .leading, spacing: 6) {
                diagnosticFileRow("hardware-signature.json", LS("Apple Silicon 型号、统一内存上限与供电状态"))
                diagnosticFileRow("runtime-timings.json", LS("各阶段耗时、上下文峰值与温控降频记录"))
                diagnosticFileRow("engine-counters-sanitized.log", LS("已移除用户名与个人路径的运行摘要"))
            }
            .padding(12)
            .sidelampCard()

            if let diagnosticExportStatus {
                Text(diagnosticExportStatus)
                    .font(.caption)
                    .foregroundStyle(theme.jade)
            }
            if let diagnosticExportError {
                Text(diagnosticExportError)
                    .font(.caption)
                    .foregroundStyle(theme.cinnabar)
            }

            HStack {
                Spacer()
                Button(L("保存诊断包")) {
                    exportDiagnosticBundle()
                }
                .sidelampProminentPill()
                .controlSize(.regular)
            }
        }
        .padding(18)
        .frame(idealWidth: metrics.dialogIdealWidth)
        .presentationSizing(.fitted)
        .background(theme.surface)
        .foregroundStyle(theme.ink)
    }

    private func diagnosticFileRow(_ name: String, _ desc: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "doc.text").foregroundStyle(theme.jade).font(.caption)
            VStack(alignment: .leading, spacing: 2) {
                Text(name).font(.caption.monospaced().weight(.medium))
                Text(desc).font(.caption2).foregroundStyle(theme.ink2)
            }
        }
    }

    private var canUnload: Bool {
        !isUnloading && store.canModifyLoadedModel
    }

    private func unload() {
        isUnloading = true
        failure = nil
        Task {
            defer { isUnloading = false }
            do { try await store.unloadModel() } catch { failure = error.localizedDescription }
        }
    }

    private func exportDiagnosticBundle() {
        diagnosticExportStatus = nil
        diagnosticExportError = nil
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let panel = NSSavePanel()
        panel.canCreateDirectories = true
        panel.nameFieldStringValue = "sidelamp-diagnostics-\(formatter.string(from: .now))"
        panel.title = LS("导出脱敏引擎诊断包（新建文件夹）")
        panel.prompt = LS("导出文件夹")
        guard panel.runModal() == .OK, let directoryURL = panel.url else { return }

        do {
            try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            encoder.dateEncodingStrategy = .iso8601

            let hardwarePayload = SanitizedHardwareSignature(
                exportedAt: .now,
                appVersion: Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0.1",
                appBuild: Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "1",
                chipName: store.hardwareProfile.chipName,
                physicalMemoryBytes: store.hardwareProfile.physicalMemoryBytes,
                acceleratorLabel: store.hardwareProfile.acceleratorLabel,
                powerSource: sanitizedPowerSource(store.hardwareProfile.powerSource),
                thermalPressure: store.currentPressure.rawValue,
                hostMemory: hostMemory
            )
            let hardwareData = try encoder.encode(hardwarePayload)
            try hardwareData.write(to: directoryURL.appendingPathComponent("hardware-signature.json"), options: .atomic)

            let timingsPayload = SanitizedRuntimeTimings(
                selectedModelID: store.selectedModel.id,
                selectedModelName: store.selectedModel.displayName,
                lastTelemetrySource: store.lastTelemetrySource.map { "\($0)" },
                omniRuntime: store.engineRuntime.omni,
                specialistRuntime: store.engineRuntime.specialist,
                latestTurnMetrics: store.latestTurnMetrics,
                latestLiveUnitMetrics: store.latestMetrics.map(SanitizedLiveMetrics.init),
                latestKv: store.latestKv.map(SanitizedKvTelemetry.init),
                lastSessionSummary: store.lastSummary.map(SanitizedSessionSummary.init),
                benchmarks: benchmarkRecords.map(SanitizedBenchmarkRecord.init),
                telemetryPoints: store.telemetryHistory.map(SanitizedTelemetryPoint.init)
            )
            let timingsData = try encoder.encode(timingsPayload)
            try timingsData.write(to: directoryURL.appendingPathComponent("runtime-timings.json"), options: .atomic)

            let countersLog = buildSanitizedCountersLog()
            try Data(countersLog.utf8).write(
                to: directoryURL.appendingPathComponent("engine-counters-sanitized.log"),
                options: .atomic
            )
            diagnosticExportStatus = LS("已保存脱敏诊断包（3 个文件，不含对话正文、附件与个人路径）。")
        } catch {
            diagnosticExportError = LS("导出失败：\(error.localizedDescription)")
        }
    }

    private var benchmarkRecords: [ModelBenchmarkRecord] {
        let order = Dictionary(uniqueKeysWithValues: store.availableModels.enumerated().map { ($0.element.id, $0.offset) })
        return store.benchmarks.values.sorted {
            (order[$0.modelID] ?? Int.max, $0.modelName, $0.modelID) < (order[$1.modelID] ?? Int.max, $1.modelName, $1.modelID)
        }
    }

    private func sanitizedPowerSource(_ source: DevicePowerSource) -> String {
        switch source {
        case .acPower: "ac_power"
        case .battery(let percent?): "battery_\(percent)%"
        case .battery: "battery"
        case .unknown: "unknown"
        }
    }

    private func buildSanitizedCountersLog() -> String {
        let fit = store.memoryFit(for: store.selectedModel)
        var lines: [String] = [
            "Sidelamp Sanitized Engine Counters",
            "exported_at=\(ISO8601DateFormatter().string(from: .now))",
            "selected_model_id=\(store.selectedModel.id)",
            "selected_model_name=\(store.selectedModel.displayName)",
            "bundle_loaded=\(store.isModelLoaded)",
            "preset=\(store.preset.rawValue)",
            "n_ctx=\(store.effectiveContextLength)",
            "n_gpu_layers=\(store.params.nGpuLayers)",
            "listen_prob_scale=\(store.params.listenProbScale)",
            "offline_mode=\(store.offlineMode)",
            "pressure=\(store.currentPressure.rawValue)",
            "safe_budget_bytes=\(fit.safeBudgetBytes)",
            "estimated_total_bytes=\(fit.estimatedTotalBytes)"
        ]
        if let appBytes = store.footprint.appBytes {
            lines.append("app_phys_footprint_bytes=\(appBytes)")
        }
        if let helperBytes = store.footprint.helperBytes {
            lines.append("helper_phys_footprint_bytes=\(helperBytes)")
        }
        if let omni = store.engineRuntime.omni {
            lines.append("o5_executor=\(omni.executor) o5_context_cells=\(omni.contextCells) o5_vision_loaded=\(omni.visionLoaded)")
            if let slots = omni.expertSlots { lines.append("o5_expert_slots=\(slots)") }
            if let moe = omni.moeGeometry {
                lines.append("o5_moe_layers=\(moe.layerCount) o5_moe_experts=\(moe.expertCount) o5_moe_top_k=\(moe.expertsUsed) o5_moe_bytes_per_slot=\(moe.bytesPerSlot)")
            }
        }
        if let spec = store.engineRuntime.specialist {
            lines.append("specialist_model_id=\(spec.modelID) specialist_les_active=\(spec.lesActive)")
            if let bank = spec.moeSlotBank { lines.append("specialist_moe_slot_bank=\(bank)") }
            if let parked = spec.parkedExpertMemory { lines.append("specialist_parked=\(parked)") }
        }
        if let kv = store.latestKv {
            var kvLine = "kv_used=\(kv.used) kv_capacity=\(kv.capacity) kv_prefix=\(kv.systemPreserved)"
            if let pos = kv.nextPosition { kvLine += " kv_next_position=\(pos)" }
            if let vp = kv.voicePosition { kvLine += " talker_voice_position=\(vp)" }
            if let ckpt = kv.checkpointBytes { kvLine += " kv_checkpoint_bytes=\(ckpt)" }
            if let restores = kv.fastRestores { kvLine += " kv_fast_restores=\(restores)" }
            if let rebuilds = kv.fullRebuilds { kvLine += " kv_full_rebuilds=\(rebuilds)" }
            if let slides = kv.rollingSlides { kvLine += " kv_rolling_slides=\(slides)" }
            if let dt = kv.droppedTurns { kvLine += " kv_dropped_turns=\(dt)" }
            if let du = kv.droppedUnits { kvLine += " kv_dropped_units=\(du)" }
            lines.append(kvLine)
        }
        if let host = hostMemory {
            lines.append("host_uma_app_wired_bytes=\(host.appAndWiredBytes) host_uma_cached_files_bytes=\(host.cachedFilesBytes) host_uma_free_bytes=\(host.freeBytes)")
        }
        let allowed = RuntimeCapability.allCases.filter { store.capabilities.allows($0) }.map(\.rawValue)
        lines.append("capabilities_allowed=\(allowed.joined(separator: ","))")
        return lines.joined(separator: "\n") + "\n"
    }
}

/// Isolated KPI strip so 1 Hz live metric ticks only invalidate this compact header grid.
private struct PerformanceKPIStrip: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore

    var body: some View {
        let fit = store.memoryFit(for: store.selectedModel)
        let totalMeasured = InstrumentText.totalMeasuredWorkloadBytes(in: store)
        let memValue = totalMeasured.map(InstrumentText.memory) ?? LS("预估 \(InstrumentText.memory(fit.estimatedTotalBytes))")
        let memSubtitle: String? = {
            guard let totalMeasured, fit.safeBudgetBytes > 0 else { return nil }
            let pct = Int((Double(totalMeasured) / Double(fit.safeBudgetBytes) * 100).rounded())
            if let peak = store.liveTotalPeakMemoryBytes ?? store.liveAppPeakMemoryBytes, peak > totalMeasured {
                return LS("峰值 \(InstrumentText.memory(peak)) · 安全上限 \(pct)%")
            }
            return LS("占安全上限 \(pct)%")
        }()

        let pace: (value: String, subtitle: String?, accent: Color) = {
            if store.lastTelemetrySource == .turn, let tps = store.latestTurnMetrics?.tokensPerSec {
                let sub = store.latestTurnMetrics?.ttftMs.map { LS("首字 \(InstrumentText.ms($0))") }
                return (InstrumentText.rate(tps), sub, theme.chartBlue)
            }
            if let rtf = store.latestMetrics?.rtf {
                let accent: Color = rtf > 1.0 ? theme.cinnabar : (rtf >= 0.85 ? theme.amber : theme.jade)
                let sub = store.latestMetrics?.msUnitWall.map { LS("\(InstrumentText.ms($0)) / 1s 单元") }
                return ("RTF \(InstrumentText.rtf(rtf))", sub, accent)
            }
            if let tps = store.latestTurnMetrics?.tokensPerSec {
                let sub = store.latestTurnMetrics?.ttftMs.map { LS("首字 \(InstrumentText.ms($0))") }
                return (InstrumentText.rate(tps), sub, theme.chartBlue)
            }
            return ("—", nil, theme.chartBlue)
        }()

        let kv: (value: String, subtitle: String?) = {
            guard let latest = store.latestKv, latest.capacity > 0 else { return ("—", nil) }
            let pct = Int((Double(latest.used) / Double(latest.capacity) * 100).rounded())
            let value = "\(pct)% (\(latest.used.formatted()) / \(InstrumentText.compactTokens(latest.capacity)))"
            var subParts: [String] = []
            if store.isDeveloperMode {
                if let pos = latest.nextPosition { subParts.append(LS("游标 \(pos.formatted())")) }
                if let tc = latest.talkerCapacity { subParts.append("Talker \(InstrumentText.compactTokens(tc))") }
            }
            return (value, subParts.isEmpty ? nil : subParts.joined(separator: " · "))
        }()

        let pressure = store.currentPressure
        let powerSub: String? = switch store.hardwareProfile.powerSource {
        case .acPower: LS("外接电源")
        case .battery(let p?): LS("电池 \(p)%")
        case .battery(nil): LS("电池供电")
        case .unknown: nil
        }

        return LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 10), count: 4), spacing: 10) {
            kpiTile(title: totalMeasured == nil ? LS("模型内存预估") : LS("模型内存占用"),
                    value: memValue, subtitle: memSubtitle, accent: theme.jade)
            kpiTile(title: LS("最近吞吐 / 实时倍速"),
                    value: pace.value, subtitle: pace.subtitle, accent: pace.accent)
            kpiTile(title: LS("上下文 KV 水位"),
                    value: kv.value, subtitle: kv.subtitle, accent: theme.chartViolet)
            kpiTile(title: LS("系统热/电负载"),
                    value: pressure.instrumentLabel, subtitle: powerSub, accent: pressure.instrumentColor(theme))
        }
    }

    private func kpiTile(title: String, value: String, subtitle: String?, accent: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(theme.ink2)
                .lineLimit(1)
            Text(value)
                .font(.callout.monospacedDigit().weight(.semibold))
                .foregroundStyle(accent)
                .lineLimit(1)
            if let subtitle {
                Text(subtitle)
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(theme.ink3)
                    .lineLimit(1)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .frame(maxWidth: .infinity, minHeight: 60, alignment: .topLeading)
        .sidelampCard()
    }
}

private struct SanitizedHardwareSignature: Encodable {
    let exportedAt: Date
    let appVersion: String
    let appBuild: String
    let chipName: String
    let physicalMemoryBytes: UInt64
    let acceleratorLabel: String
    let powerSource: String
    let thermalPressure: String
    let hostMemory: HostMemorySnapshot?
}

private struct SanitizedLiveMetrics: Encodable {
    let msApm: Double?
    let msVpm: Double?
    let msEncode: Double?
    let msLlmPrefill: Double?
    let msLlmDecode: Double?
    let msLlmSeal: Double?
    let msCheckpointSave: Double?
    let msTts: Double?
    let msTalker: Double?
    let msT2wMel: Double?
    let msT2wVocoder: Double?
    let msWaveform: Double?
    let msUnitWall: Double?
    let pendingUnits: Int?
    let rtf: Double?
    let visionSlices: Int?
    let audioTokens: Int?
    let imageTokens: Int?
    let speechTokens: Int?
    let outputAudioFrames: Int?

    init(_ m: LiveUnitMetrics) {
        self.msApm = m.msApm
        self.msVpm = m.msVpm
        self.msEncode = m.msEncode
        self.msLlmPrefill = m.msLlmPrefill
        self.msLlmDecode = m.msLlmDecode
        self.msLlmSeal = m.msLlmSeal
        self.msCheckpointSave = m.msCheckpointSave
        self.msTts = m.msTts
        self.msTalker = m.msTalker
        self.msT2wMel = m.msT2wMel
        self.msT2wVocoder = m.msT2wVocoder
        self.msWaveform = m.msWaveform
        self.msUnitWall = m.msUnitWall
        self.pendingUnits = m.pendingUnits
        self.rtf = m.rtf
        self.visionSlices = m.visionSlices
        self.audioTokens = m.audioTokens
        self.imageTokens = m.imageTokens
        self.speechTokens = m.speechTokens
        self.outputAudioFrames = m.outputAudioFrames
    }
}

private struct SanitizedKvTelemetry: Encodable {
    let used: Int
    let capacity: Int
    let systemPreserved: Int
    let droppedTurns: Int?
    let droppedUnits: Int?
    let nextPosition: Int?
    let talkerCapacity: Int?
    let voicePosition: Int?
    let checkpointBytes: UInt64?
    let checkpointSaves: UInt64?
    let fastRestores: UInt64?
    let fullRebuilds: UInt64?
    let rollingSlides: UInt64?
    let retiredUnits: UInt64?
    let retiredCells: Int?
    let anchorBytes: UInt64?

    init(_ kv: LiveKvTelemetry) {
        self.used = kv.used
        self.capacity = kv.capacity
        self.systemPreserved = kv.systemPreserved
        self.droppedTurns = kv.droppedTurns
        self.droppedUnits = kv.droppedUnits
        self.nextPosition = kv.nextPosition
        self.talkerCapacity = kv.talkerCapacity
        self.voicePosition = kv.voicePosition
        self.checkpointBytes = kv.checkpointBytes
        self.checkpointSaves = kv.checkpointSaves
        self.fastRestores = kv.fastRestores
        self.fullRebuilds = kv.fullRebuilds
        self.rollingSlides = kv.rollingSlides
        self.retiredUnits = kv.retiredUnits
        self.retiredCells = kv.retiredCells
        self.anchorBytes = kv.anchorBytes
    }
}

private struct SanitizedSessionSummary: Encodable {
    let firstAudioMs: Double?
    let decisionP50Ms: Double?
    let decisionP95Ms: Double?
    let droppedTurns: Int?
    let kvPeakUsed: Int?
    let totalUnits: UInt64?
    let speakUnits: UInt64?
    let listenUnits: UInt64?
    let listenWithTailUnits: UInt64?
    let unitTotalP50Ms: Double?
    let unitTotalP95Ms: Double?
    let slowUnitsOver1s: UInt64?
    let medianRTF: Double?
    let fastRestores: UInt64?
    let fullRebuilds: UInt64?

    init(_ s: LiveSessionSummary) {
        self.firstAudioMs = s.firstAudioMs
        self.decisionP50Ms = s.decisionP50Ms
        self.decisionP95Ms = s.decisionP95Ms
        self.droppedTurns = s.droppedTurns
        self.kvPeakUsed = s.kvPeakUsed
        self.totalUnits = s.totalUnits
        self.speakUnits = s.speakUnits
        self.listenUnits = s.listenUnits
        self.listenWithTailUnits = s.listenWithTailUnits
        self.unitTotalP50Ms = s.unitTotalP50Ms
        self.unitTotalP95Ms = s.unitTotalP95Ms
        self.slowUnitsOver1s = s.slowUnitsOver1s
        self.medianRTF = s.medianRTF
        self.fastRestores = s.fastRestores
        self.fullRebuilds = s.fullRebuilds
    }
}

private struct SanitizedBenchmarkRecord: Encodable {
    let modelID: String
    let modelName: String
    let family: String
    let ttftMs: Double?
    let tokensPerSec: Double?
    let firstAudioMs: Double?
    let unitTotalP50Ms: Double?
    let rtf: Double?
    let kvPeakUsed: Int?
    let peakMemoryBytes: UInt64?
    let updatedAt: Date

    init(_ r: ModelBenchmarkRecord) {
        self.modelID = r.modelID
        self.modelName = r.modelName
        self.family = r.family.rawValue
        self.ttftMs = r.ttftMs
        self.tokensPerSec = r.tokensPerSec
        self.firstAudioMs = r.firstAudioMs
        self.unitTotalP50Ms = r.unitTotalP50Ms
        self.rtf = r.rtf
        self.kvPeakUsed = r.kvPeakUsed
        self.peakMemoryBytes = r.peakMemoryBytes
        self.updatedAt = r.updatedAt
    }
}

private struct SanitizedTelemetryPoint: Encodable {
    let timestamp: Date
    let elapsedSeconds: Int
    let rtf: Double?
    let tokensPerSec: Double?
    let msUnitWall: Double?
    let memoryBytes: UInt64?
    let pressure: String

    init(_ p: TelemetryPoint) {
        self.timestamp = p.timestamp
        self.elapsedSeconds = p.elapsedSeconds
        self.rtf = p.rtf
        self.tokensPerSec = p.tokensPerSec
        self.msUnitWall = p.msUnitWall
        self.memoryBytes = p.memoryBytes
        self.pressure = p.pressure.rawValue
    }
}

private struct SanitizedRuntimeTimings: Encodable {
    let selectedModelID: String
    let selectedModelName: String
    let lastTelemetrySource: String?
    let omniRuntime: OmniRuntimeTelemetry?
    let specialistRuntime: SpecialistRuntimeTelemetry?
    let latestTurnMetrics: TurnMetrics?
    let latestLiveUnitMetrics: SanitizedLiveMetrics?
    let latestKv: SanitizedKvTelemetry?
    let lastSessionSummary: SanitizedSessionSummary?
    let benchmarks: [SanitizedBenchmarkRecord]
    let telemetryPoints: [SanitizedTelemetryPoint]
}

private struct ActivityProcessTable: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore

    var body: some View {
        let appMem: String = {
            guard let bytes = store.footprint.appBytes else { return "—" }
            let base = InstrumentText.memory(bytes)
            if let peak = store.liveAppPeakMemoryBytes, peak > bytes {
                return LS("\(base)（峰值 \(InstrumentText.memory(peak))）")
            }
            return base
        }()
        let omniInProcess = store.isModelLoaded
            && (store.residentModelIDs.contains(ModelCatalog.omni5.id) || InstrumentText.isInProcessModel(store.selectedModel))
        let inProcessSpecialist: SpecialistRuntimeTelemetry? = store.usesSeparateSpecialistProcess ? nil : store.engineRuntime.specialist
        let appRole: String = {
            var activeParts: [String] = []
            if omniInProcess {
                if store.isDeveloperMode, let exec = store.engineRuntime.omni?.executor {
                    activeParts.append(LS("\(ModelCatalog.omni5.displayName)（进程内 · \(exec)）"))
                } else {
                    activeParts.append(LS("\(ModelCatalog.omni5.displayName)（进程内）"))
                }
            }
            if let spec = inProcessSpecialist {
                if store.isDeveloperMode, spec.lesActive {
                    let slotsTag = spec.moeSlotBank.map { LS("LES \($0) 槽") } ?? "LES"
                    activeParts.append("\(spec.modelName)（进程内 · \(slotsTag)）")
                } else {
                    activeParts.append(LS("\(spec.modelName)（进程内）"))
                }
            } else if !store.usesSeparateSpecialistProcess, store.isModelLoaded, store.selectedModel.family != .omniDuplex {
                activeParts.append(LS("\(store.selectedModel.displayName)（进程内）"))
            }
            if !activeParts.isEmpty {
                return LS("桌面界面、媒体与 \(activeParts.joined(separator: " + "))")
            }
            return LS("桌面界面与媒体宿主")
        }()
        let showsHelperRow = PerformanceMonitorView.showsHelperProcessRow(in: store)
        let specialistLoaded = showsHelperRow && (store.footprint.helperBytes != nil
            || store.engineRuntime.specialist != nil
            || store.residentModelIDs.contains { id in
                let profile = store.availableModels.first { $0.id == id } ?? store.selectedModel
                return !InstrumentText.isInProcessModel(profile)
            })
        let specialistRole: String = {
            if let spec = store.engineRuntime.specialist {
                if store.isDeveloperMode {
                    var tags: [String] = []
                    if spec.lesActive {
                        tags.append(spec.moeSlotBank.map { LS("LES \($0) 槽") } ?? "LES")
                    }
                    if spec.parkedExpertMemory == true { tags.append(LS("已停驻")) }
                    if !tags.isEmpty { return "\(spec.modelName)（\(tags.joined(separator: " · "))）" }
                }
                return spec.modelName
            }
            if store.selectedModel.family != .omniDuplex {
                return store.selectedModel.displayName
            }
            return LS("专才模型独立进程（按需启动）")
        }()
        let helperMem = store.footprint.helperBytes.map(InstrumentText.memory) ?? "—"
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 8) {
            GridRow {
                Text(L("进程 / 模块"))
                Text(L("角色"))
                    .frame(maxWidth: .infinity, alignment: .leading)
                Text(L("状态"))
                Text(L("口径"))
                Text(L("内存占用")).gridColumnAlignment(.trailing)
            }
            .font(.caption2.weight(.semibold))
            .foregroundStyle(theme.ink2)

            SidelampHairline().gridCellUnsizedAxes(.horizontal)

            GridRow {
                Text("Sidelamp.app").fontWeight(.medium)
                Text(appRole).foregroundStyle(theme.ink2)
                Text(L("运行中")).foregroundStyle(theme.jade)
                Text(store.isDeveloperMode ? LS("实测 phys_footprint") : LS("实测")).foregroundStyle(theme.ink2)
                Text(appMem).monospaced().monospacedDigit()
            }

            if showsHelperRow {
                SidelampHairline().gridCellUnsizedAxes(.horizontal)

                GridRow {
                    Text("omni-turnbased-helper")
                        .fontWeight(.medium)
                    Text(specialistRole).foregroundStyle(theme.ink2)
                    Text(specialistLoaded ? LS("运行中") : LS("未启动"))
                        .foregroundStyle(specialistLoaded ? theme.jade : theme.ink3)
                    Text(specialistLoaded ? (store.isDeveloperMode ? LS("实测 phys_footprint") : LS("实测")) : "—")
                        .foregroundStyle(theme.ink2)
                    Text(helperMem).monospaced().monospacedDigit()
                }
            }
        }
        .font(.caption)
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .sidelampCard()
    }
}

private struct PerformanceMemoryMapSection: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    let hostMemory: HostMemorySnapshot?

    var body: some View {
        let fit = store.memoryFit(for: store.selectedModel)
        let memory = fit.breakdown
        let tech = store.isDeveloperMode
        let measuredTotal = InstrumentText.totalMeasuredWorkloadBytes(in: store)

        VStack(alignment: .leading, spacing: 9) {
            if let measuredTotal {
                measuredView(measuredTotal: measuredTotal, memory: memory, tech: tech)
            } else {
                planningView(fit: fit, memory: memory, tech: tech)
            }
            if tech, let host = hostMemory {
                hostUMAReferenceRow(host)
            }
        }
    }

    @ViewBuilder
    private func measuredView(measuredTotal: UInt64, memory: UnifiedMemoryBreakdown, tech: Bool) -> some View {
        let load = InstrumentText.loadSummary(in: store)
        let overflowsBudget = measuredTotal > memory.safeBudgetBytes
        let headroom = memory.safeBudgetBytes > measuredTotal ? memory.safeBudgetBytes - measuredTotal : 0
        let omniInProcess = store.residentModelIDs.contains(ModelCatalog.omni5.id)
            || (InstrumentText.isInProcessModel(store.selectedModel) && store.footprint.helperBytes == nil)
        let appLabel: String = {
            if !store.usesSeparateSpecialistProcess {
                var activeNames: [String] = []
                if omniInProcess { activeNames.append("O5") }
                if let spec = store.engineRuntime.specialist {
                    activeNames.append(spec.modelName)
                } else if store.isModelLoaded, !omniInProcess, store.selectedModel.family != .omniDuplex {
                    activeNames.append(store.selectedModel.shortName)
                }
                if !activeNames.isEmpty {
                    if omniInProcess && activeNames.count == 1 {
                        return tech ? LS("Sidelamp.app (O5 进程内)") : LS("Sidelamp（含语音模型）")
                    }
                    return tech
                        ? LS("Sidelamp.app (\(activeNames.joined(separator: " + ")) 进程内)")
                        : LS("Sidelamp（含进程内模型）")
                }
            }
            return omniInProcess
                ? (tech ? LS("Sidelamp.app (O5 进程内)") : LS("Sidelamp（含语音模型）"))
                : "Sidelamp.app"
        }()
        let segments = [
            store.footprint.appBytes.flatMap { segment(appLabel, $0, theme.jade) },
            store.usesSeparateSpecialistProcess
                ? store.footprint.helperBytes.flatMap { $0 > 0 ? segment(tech ? "omni-turnbased-helper" : LS("专才进程"), $0, theme.chartBlue) : nil }
                : nil,
            overflowsBudget ? nil : segment(LS("安全余量"), headroom, theme.sunken),
            overflowsBudget ? nil : segment(LS("安全策略预留"), memory.systemOtherBytes, theme.chartSlate)
        ].compactMap { $0 }

        HStack(spacing: 8) {
            Text(store.selectedModel.displayName).font(.callout.weight(.medium))
            measuredBadge(load)
            Spacer()
            Text(L("物理内存 \(InstrumentText.gib(memory.totalBytes))"))
                .font(.caption.monospaced()).monospacedDigit()
        }
        InstrumentStackChart(
            title: LS("实测统一内存占用"),
            unit: "GiB",
            segments: segments,
            safeBudget: InstrumentText.inGiB(memory.safeBudgetBytes),
            physicalLimit: InstrumentText.inGiB(memory.totalBytes)
        )
        Text(L("实测 phys_footprint · 虚线 = 安全上限 \(InstrumentText.gib(memory.safeBudgetBytes)) · 灰段为安全策略预留，非系统实测"))
            .font(.caption).monospacedDigit().foregroundStyle(theme.ink2)
        if store.engineRuntime.omni?.visionLoaded == false, store.capabilities.allows(.visionStillFrame) {
            let visionBytes = store.engineRuntime.omni?.visionFileBytes ?? store.selectedModel.estimatedVisionEncoderBytes
            if visionBytes > 0 {
                Text(L("视觉编码器（约 \(InstrumentText.gib(visionBytes))）当前未载入，将在首次发送画面时按需加载。"))
                    .font(.caption).foregroundStyle(theme.ink3)
            }
        }
        if overflowsBudget {
            Text(L("当前实测占用已超出建议安全上限，建议释放未用模型或降低并发负载。"))
                .font(.caption).foregroundStyle(theme.amber)
        }
    }

    @ViewBuilder
    private func planningView(fit: MemoryFitAssessment, memory: UnifiedMemoryBreakdown, tech: Bool) -> some View {
        let overflowsBudget = fit.estimatedTotalBytes > memory.safeBudgetBytes
        let visionLabel: String = switch memory.visionLoadMode {
        case .deferredOnFirstFrame: tech ? LS("按需视觉编码器") : LS("按需视觉组件")
        case .eager, .none: tech ? LS("多模态编码器") : LS("视觉/语音组件")
        }
        let segments = [
            segment(LS("常驻权重估算"), memory.weightsBytes, theme.jade),
            segment(tech ? "KV Cache" : LS("对话记忆"), memory.kvCacheBytes, theme.chartBlue),
            memory.multimodalEncodersBytes == 0 ? nil : segment(visionLabel, memory.multimodalEncodersBytes, theme.chartViolet),
            segment(tech ? LS("App 外壳") : LS("应用界面"), memory.appShellBytes, theme.chartSage),
            overflowsBudget ? nil : segment(LS("安全余量"), memory.freeHeadroomBytes, theme.sunken),
            overflowsBudget ? nil : segment(LS("安全策略预留"), memory.systemOtherBytes, theme.chartSlate)
        ].compactMap { $0 }

        HStack(spacing: 8) {
            Text(store.selectedModel.displayName).font(.callout.weight(.medium))
            MemoryFitBadge(fit: fit)
            Spacer()
            Text(L("物理内存 \(InstrumentText.gib(memory.totalBytes))"))
                .font(.caption.monospaced()).monospacedDigit()
        }
        InstrumentStackChart(
            title: LS("加载前规划估算"),
            unit: "GiB",
            segments: segments,
            safeBudget: InstrumentText.inGiB(memory.safeBudgetBytes),
            physicalLimit: InstrumentText.inGiB(memory.totalBytes)
        )
        Text(L("加载前规划估算 · 虚线 = 安全上限 \(InstrumentText.gib(memory.safeBudgetBytes)) · 载入后自动切换为实测 phys_footprint"))
            .font(.caption).monospacedDigit().foregroundStyle(theme.ink2)
        if memory.diskSizeBytes > memory.weightsBytes &+ memory.multimodalEncodersBytes {
            Text(L("磁盘权重总计约 \(InstrumentText.gib(memory.diskSizeBytes))（LES 按需流式读取，不全部常驻内存）。"))
                .font(.caption).foregroundStyle(theme.ink3)
        }
        if overflowsBudget {
            Text(L("预计所需内存已超出安全上限。\(fit.summaryText)")).font(.caption).foregroundStyle(theme.cinnabar)
        }
    }

    private func measuredBadge(_ load: InstrumentText.LoadSummary) -> some View {
        let color: Color = switch load.severity {
        case .nominal: theme.jade
        case .elevated, .critical: theme.amber
        }
        return Text(load.plainStatus)
            .font(.caption.weight(.medium))
            .foregroundStyle(color)
            .padding(.horizontal, 7).padding(.vertical, 3)
            .background(theme.sunken, in: .capsule)
            .help(load.help(isDeveloperMode: store.isDeveloperMode))
    }

    private func hostUMAReferenceRow(_ host: HostMemorySnapshot) -> some View {
        Text(L("macOS 整机参考（近似，不与上条相加）：应用与常驻 \(InstrumentText.gib(host.appAndWiredBytes)) · 可回收文件缓存 \(InstrumentText.gib(host.cachedFilesBytes)) · 空闲 \(InstrumentText.gib(host.freeBytes))"))
            .font(.caption2.monospaced())
            .monospacedDigit()
            .foregroundStyle(theme.ink3)
            .padding(.top, 2)
    }

    private func segment(_ label: String, _ bytes: UInt64, _ color: Color) -> InstrumentSegment? {
        InstrumentSegment(label, InstrumentText.inGiB(bytes), color)
    }
}

private struct LatestLiveSummarySection: View {
    @Environment(\.sidelampTheme) private var theme
    let summary: LiveSessionSummary
    let peakBytes: UInt64?

    var body: some View {
        let unitParts = [
            summary.totalUnits.map { LS("总计 \($0.formatted())") },
            summary.speakUnits.map { LS("回应 \($0.formatted())") },
            summary.listenUnits.map { LS("倾听 \($0.formatted())") },
            summary.listenWithTailUnits.map { LS("尾音收口 \($0.formatted())") }
        ].compactMap { $0 }.joined(separator: " · ")

        let timingParts = [
            summary.unitTotalP50Ms.map { "P50 \(InstrumentText.ms($0))" },
            summary.unitTotalP95Ms.map { "P95 \(InstrumentText.ms($0))" },
            summary.medianRTF.map { "RTF \(InstrumentText.rtf($0))" },
            summary.slowUnitsOver1s.map { LS("超 1s 单元 \($0.formatted())") }
        ].compactMap { $0 }.joined(separator: " · ")

        let contextParts = [
            summary.kvPeakUsed.map { LS("KV 峰值 \($0.formatted())") },
            summary.fastRestores.flatMap { $0 > 0 ? LS("快恢 \($0.formatted())") : nil },
            summary.fullRebuilds.flatMap { $0 > 0 ? LS("重建 \($0.formatted())") : nil },
            peakBytes.map { LS("进程峰值 \(InstrumentText.memory($0))") }
        ].compactMap { $0 }.joined(separator: " · ")

        VStack(alignment: .leading, spacing: 6) {
            if !unitParts.isEmpty {
                LabeledContent(L("单元分布")) { Text(unitParts).font(.caption.monospaced()).monospacedDigit() }
            }
            if !timingParts.isEmpty {
                LabeledContent(L("单元耗时与倍速")) { Text(timingParts).font(.caption.monospaced()).monospacedDigit() }
            }
            if !contextParts.isEmpty {
                LabeledContent(L("上下文与内存峰值")) { Text(contextParts).font(.caption.monospaced()).monospacedDigit() }
            }
        }
        .font(.caption)
        .foregroundStyle(theme.ink)
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .sidelampCard()
    }
}

private struct PerformanceTimelineSection: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    @Binding var timelineMode: PerformanceTimelineMode

    var body: some View {
        let tech = store.isDeveloperMode
        VStack(alignment: .leading, spacing: 12) {
            Picker(L("时序指标"), selection: $timelineMode) {
                Text(tech ? LS("生成速率 / RTF") : LS("响应速度")).tag(PerformanceTimelineMode.pace)
                Text(L("内存占用")).tag(PerformanceTimelineMode.memory)
            }
            .labelsHidden().pickerStyle(.segmented).controlSize(.small).frame(maxWidth: 260, alignment: .leading)
            switch timelineMode {
            case .pace:
                TelemetryTimelineChart(history: store.telemetryHistory, metric: .throughput, isDeveloperMode: tech, showsPressure: true)
                TelemetryTimelineChart(history: store.telemetryHistory, metric: .rtf, isDeveloperMode: tech, showsPressure: true)
            case .memory:
                TelemetryTimelineChart(history: store.telemetryHistory, metric: .memory, isDeveloperMode: tech, showsPressure: true, height: 145)
            }
            if store.telemetryHistory.contains(where: { $0.pressure != .nominal }) {
                HStack(spacing: 14) {
                    ForEach([PressureLevel.fair, .serious, .critical]) { level in
                        Label(level.instrumentLabel, systemImage: "line.diagonal")
                            .foregroundStyle(level.instrumentColor(theme))
                    }
                }
                .font(.caption2)
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(L("压力标记：升高、严重、临界"))
            }
        }
    }
}

private struct PerformanceBenchmarkSection: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore

    var body: some View {
        let records = benchmarkRecords
        if records.isEmpty {
            Text(L("完成文字对话或实时通话后显示对比数据。"))
                .font(.caption).foregroundStyle(theme.ink2)
        } else {
            let tech = store.isDeveloperMode
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 7) {
                GridRow {
                    Text(L("模型"))
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Text(L("用途"))
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Text(L("首字 · 单元中位"))
                    Text(tech ? LS("速度 · RTF") : LS("速度 · 实时倍数"))
                    Text(L("峰值内存")).gridColumnAlignment(.trailing)
                }
                .fontWeight(.medium).foregroundStyle(theme.ink2).accessibilityAddTraits(.isHeader)
                ForEach(records) { record in
                    SidelampHairline().gridCellUnsizedAxes(.horizontal)
                    GridRow(alignment: .firstTextBaseline) {
                        Text(record.modelName).fontWeight(.medium)
                        Text(record.family.roleTitle).foregroundStyle(theme.ink2)
                        pair(record.ttftMs.map(InstrumentText.ms),
                             (record.unitTotalP50Ms ?? record.firstAudioMs).map(InstrumentText.ms))
                        pair(record.tokensPerSec.map { tech ? InstrumentText.rate($0) : LS("\(InstrumentText.number($0, digits: 1)) 字/秒") },
                             record.rtf.map(InstrumentText.rtf))
                        Text(record.peakMemoryBytes.map(InstrumentText.memory) ?? "—").monospaced().monospacedDigit()
                    }
                    .accessibilityElement(children: .combine)
                }
            }
            .font(.caption)
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .sidelampCard()
        }
    }

    private var benchmarkRecords: [ModelBenchmarkRecord] {
        let order = Dictionary(uniqueKeysWithValues: store.availableModels.enumerated().map { ($0.element.id, $0.offset) })
        return store.benchmarks.values.sorted {
            (order[$0.modelID] ?? Int.max, $0.modelName, $0.modelID) < (order[$1.modelID] ?? Int.max, $1.modelName, $1.modelID)
        }
    }

    private func pair(_ first: String?, _ second: String?) -> some View {
        Text("\(first ?? "—") · \(second ?? "—")").monospaced().monospacedDigit()
    }
}

#if DEBUG
#Preview("诊断与性能 · 实时语音", traits: .fixedLayout(width: 760, height: 720)) {
    PreviewStage(.live) { PerformanceMonitorView(store: $0) }
}

#Preview("诊断与性能 · 未加载模型", traits: .fixedLayout(width: 760, height: 720)) {
    PreviewStage(.noModel, appearance: .dark) { PerformanceMonitorView(store: $0) }
}
#endif
