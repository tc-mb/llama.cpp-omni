import Charts
import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

/// Sub-sections shared with `PerformanceMonitorView` for the independent Diagnostics & Performance window (`⌥⌘P`).
struct InspectorWaterfallSection: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore

    var body: some View {
        let tech = store.isDeveloperMode
        let liveResult = Self.liveStages(for: store.latestMetrics, technical: tech, theme: theme)
        let live = liveResult.segments
        let turn = turnStages(technical: tech)
        let hasTurnMetrics = !turn.isEmpty || store.latestTurnMetrics?.ttftMs != nil || store.latestTurnMetrics?.tokensPerSec != nil
        let preferTurn = store.lastTelemetrySource == .turn && hasTurnMetrics
        if preferTurn {
            turnSection(turn: turn, tech: tech)
        } else if !live.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                Text(tech
                     ? (liveResult.isWallClockOnly ? LS("最近实时单元 · 端到端实测") : LS("最近实时单元 · 宿主分阶段实测"))
                     : LS("最近一次实时响应耗时"))
                    .font(.caption)
                    .foregroundStyle(theme.ink2)
                InstrumentStackChart(title: LS("实时耗时"), unit: "ms", segments: live)
                if tech, let m = store.latestMetrics {
                    liveSubDetails(metrics: m)
                }
            }
        } else if hasTurnMetrics {
            turnSection(turn: turn, tech: tech)
        } else {
            Text(L("开始对话或实时通话后显示耗时详情")).font(.caption).foregroundStyle(theme.ink2)
        }
    }

    @ViewBuilder
    private func liveSubDetails(metrics m: LiveUnitMetrics) -> some View {
        let llmSubsets = [
            m.msLlmPrefill.map { "Prefill \(InstrumentText.ms($0))" },
            m.msLlmSeal.map { "Seal \(InstrumentText.ms($0))" },
            m.msCheckpointSave.map { LS("检查点 \(InstrumentText.ms($0))") }
        ].compactMap { $0 }
        if !llmSubsets.isEmpty {
            Text(LS("LLM 内部子集（不另计入总耗时）：\(llmSubsets.joined(separator: " · "))"))
                .font(.caption2.monospaced())
                .monospacedDigit()
                .foregroundStyle(theme.ink2)
        }

        let unitSummary = [
            m.msUnitWall.map { LS("总墙钟 \(InstrumentText.ms($0))") },
            m.rtf.map { "RTF \(InstrumentText.rtf($0))" },
            m.audioTokens.flatMap { $0 > 0 ? LS("音频 \($0) tok") : nil },
            m.imageTokens.flatMap { $0 > 0 ? LS("画面 \($0) tok") : nil },
            m.speechTokens.flatMap { $0 > 0 ? LS("语音 \($0) tok") : nil },
            m.outputAudioFrames.flatMap { $0 > 0 ? LS("输出 \(InstrumentText.number(Double($0) / 24_000.0, digits: 2)) s") : nil }
        ].compactMap { $0 }
        if !unitSummary.isEmpty {
            Text(unitSummary.joined(separator: " · "))
                .font(.caption2.monospaced())
                .monospacedDigit()
                .foregroundStyle(theme.ink2)
        }
    }

    @ViewBuilder
    private func turnSection(turn: [InstrumentSegment], tech: Bool) -> some View {
        Text(L("最近文字回复")).font(.caption).foregroundStyle(theme.ink2)
        if !turn.isEmpty { InstrumentStackChart(title: LS("回复耗时"), unit: "ms", segments: turn) }
        if let first = store.latestTurnMetrics?.ttftMs { inspectorReading(LS("首字等待"), InstrumentText.ms(first), theme: theme) }
        if let rate = store.latestTurnMetrics?.tokensPerSec {
            inspectorReading(LS("生成速度"), tech ? InstrumentText.rate(rate) : LS("\(InstrumentText.number(rate, digits: 1)) 字/秒"), theme: theme)
        }
    }

    static func liveStages(
        for metrics: LiveUnitMetrics?,
        technical: Bool,
        theme: SidelampThemePalette
    ) -> (segments: [InstrumentSegment], isWallClockOnly: Bool) {
        guard let m = metrics else { return ([], false) }
        // O5 host-call stages (strictly non-overlapping; prefill/seal/checkpoint stay in sub-caption).
        if m.msEncode != nil || m.msTalker != nil || m.msWaveform != nil {
            let talkLabel = technical ? "Talker" : LS("语音规划")
            let waveLabel = technical ? "Token2Wav" : LS("波形合成")
            let stages = [
                InstrumentSegment(technical ? LS("编码") : LS("音视编码"), m.msEncode, theme.chartViolet),
                InstrumentSegment(technical ? "LLM Decode" : LS("思考生成"), m.msLlmDecode, theme.chartBlue),
                InstrumentSegment(talkLabel, m.msTalker, theme.jade),
                InstrumentSegment(waveLabel, m.msWaveform, theme.amber)
            ].compactMap { $0 }
            if !stages.isEmpty { return (stages, false) }
        }
        // Legacy / simulated per-operator stages.
        let legacy = [
            InstrumentSegment(technical ? "APM" : LS("听觉理解"), m.msApm, theme.chartViolet),
            InstrumentSegment(technical ? "VPM" : LS("画面理解"), m.msVpm, theme.chartViolet.opacity(0.75)),
            InstrumentSegment(technical ? "Prefill" : LS("上下文读取"), m.msLlmPrefill, theme.chartBlue),
            InstrumentSegment(technical ? "Decode" : LS("思考生成"), m.msLlmDecode, theme.jade),
            InstrumentSegment(technical ? "TTS" : LS("语音规划"), m.msTts, theme.chartSage),
            InstrumentSegment(technical ? "T2W Mel" : LS("声音生成"), m.msT2wMel, theme.amber),
            InstrumentSegment(technical ? "Vocoder" : LS("波形合成"), m.msT2wVocoder, theme.chartSlate)
        ].compactMap { $0 }
        if !legacy.isEmpty { return (legacy, false) }
        // Honest fallback when only synchronous wall-clock unit latency is measured (never fabricate sub-stages).
        if let wall = m.msUnitWall, wall > 0,
           let segment = InstrumentSegment(technical ? LS("单单元总耗时") : LS("单次响应耗时"), wall, theme.jade) {
            return ([segment], true)
        }
        return ([], false)
    }

    private func turnStages(technical: Bool) -> [InstrumentSegment] {
        guard let m = store.latestTurnMetrics else { return [] }
        return [
            InstrumentSegment(LS("图像理解"), m.visionEncodeMs, theme.chartViolet.opacity(0.75)),
            InstrumentSegment(technical ? "Prefill" : LS("理解提问"), m.prefillMs, theme.chartBlue),
            InstrumentSegment(technical ? "Decode" : LS("生成回答"), m.decodeMs, theme.jade)
        ].compactMap { $0 }
    }
}

struct InspectorSubsystemSection: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    var configuredToken2WavSteps: Int? = nil

    static func hasVision(_ capabilities: Set<RuntimeCapability>) -> Bool {
        !capabilities.isDisjoint(with: [.visionStillFrame, .visionLiveStream, .turnBasedVisionDocs])
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if store.isDeveloperMode, let omni = store.engineRuntime.omni {
                inspectorReading(LS("推理执行器"), omni.executor, numeric: true, theme: theme)
                if let lesSummary = lesSummaryText(for: omni) {
                    inspectorReading(LS("LES 专家池"), lesSummary, numeric: true, theme: theme)
                }
                if let diskVsResident = diskVsResidentText(for: omni) {
                    inspectorReading(LS("磁盘权重 vs 常驻"), diskVsResident, numeric: true, theme: theme)
                }
                if let stepsText = PerformanceMonitorView.token2WavStepsReadout(
                    active: omni.activeToken2WavSteps,
                    configured: configuredToken2WavSteps
                ) {
                    inspectorReading(LS("Token2Wav 采样步数"), stepsText, numeric: true, theme: theme)
                }
            }
            if store.isDeveloperMode, let specialist = store.engineRuntime.specialist {
                inspectorReading(LS("专才引擎"), specialistSummaryText(for: specialist), numeric: false, theme: theme)
                if let parkText = specialistParkText(for: specialist) {
                    inspectorReading(LS("回合停驻 (park)"), parkText, numeric: true, theme: theme)
                }
            }
            if Self.hasVision(store.selectedModel.capabilities) {
                inspectorReading(LS("视觉模块"), visionLabel, numeric: false, theme: theme)
            }
            if store.isModelLoaded {
                let limit = contextLimitText
                inspectorReading(LS("对话记忆上限"), store.pendingReloadRequired ? LS("\(limit) · 待重载") : limit, theme: theme)
                if let kv = store.latestKv {
                    InspectorContextSection(kv: kv, isDeveloperMode: store.isDeveloperMode, isLive: store.isLiveNonEnded)
                }
            }
        }
    }

    private var contextLimitText: String {
        let base = "n_ctx \(store.effectiveContextLength.formatted())"
        if let talker = store.engineRuntime.omni?.talkerCapacity ?? store.latestKv?.talkerCapacity {
            return LS("\(base) cells · Talker \(talker.formatted())")
        }
        return "\(base) token"
    }

    private func lesSummaryText(for omni: OmniRuntimeTelemetry) -> String? {
        var parts: [String] = []
        if let slots = omni.expertSlots {
            if slots == 0 {
                if omni.loadingPolicy == .standardWeights {
                    parts.append(LS("标准权重"))
                } else {
                    parts.append(LS("原位 mmap（按需分页）"))
                }
            } else if slots > 0 {
                parts.append(LS("\(slots) 槽"))
            }
        }
        if let pf = omni.prefetchDepth, pf > 0 {
            parts.append(LS("预读 \(pf)"))
        }
        if let moe = omni.moeGeometry {
            parts.append("\(moe.layerCount)L×\(moe.expertCount)E top-\(moe.expertsUsed)")
            if moe.bytesPerSlot > 0 && (omni.expertSlots ?? 0) > 0 {
                parts.append(LS("单槽跨层 \(InstrumentText.memory(moe.bytesPerSlot))"))
            }
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private func diskVsResidentText(for omni: OmniRuntimeTelemetry) -> String? {
        guard let nonVisionDisk = omni.nonVisionDiskBytes, nonVisionDisk > 0 else { return nil }
        let visionSuffix: String = if let v = omni.visionFileBytes, v > 0 {
            LS("（+ 视觉 \(InstrumentText.gib(v))）")
        } else { "" }
        if let app = store.footprint.appBytes {
            return LS("磁盘 \(InstrumentText.gib(nonVisionDisk))\(visionSuffix) → 进程 \(InstrumentText.memory(app))")
        }
        return LS("磁盘 \(InstrumentText.gib(nonVisionDisk))\(visionSuffix)")
    }

    private func specialistSummaryText(for specialist: SpecialistRuntimeTelemetry) -> String {
        if specialist.lesActive {
            if let slots = specialist.moeSlotBank, slots > 0 {
                return LS("\(specialist.modelName) · LES \(slots) 槽")
            }
            return LS("\(specialist.modelName) · LES 已启用")
        }
        return LS("\(specialist.modelName) · 全量常驻")
    }

    private func specialistParkText(for specialist: SpecialistRuntimeTelemetry) -> String? {
        guard specialist.parkedExpertMemory != nil || specialist.footprintBeforeParkBytes != nil else { return nil }
        var parts: [String] = []
        if let parked = specialist.parkedExpertMemory {
            parts.append(parked ? LS("已调用停驻") : LS("未停驻"))
        }
        if let before = specialist.footprintBeforeParkBytes, let after = specialist.footprintAfterParkBytes {
            parts.append("\(InstrumentText.memory(before)) → \(InstrumentText.memory(after))")
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private var visionLabel: String {
        guard store.isModelLoaded else { return LS("未加载") }
        guard Self.hasVision(store.capabilities.effective) else { return LS("当前引擎不可用") }
        if let omni = store.engineRuntime.omni {
            if omni.visionLoaded {
                return omni.visionCoremlActive
                    ? LS("已常驻（CoreML / ANE · 63 tok）")
                    : LS("已常驻（Metal GGUF）")
            }
            if store.capabilities.allows(.visionStillFrame) {
                return LS("按需载入（开启画面时自动预热）")
            }
        }
        guard let state = store.visionState else {
            if store.selectedModel.id == ModelCatalog.omni5.id && store.capabilities.allows(.visionStillFrame) {
                return LS("按需载入（首次发送画面时）")
            }
            return store.capabilities.allows(.turnBasedVisionDocs) && !store.capabilities.allows(.liveVoice)
                ? (store.supportsDocumentAttachments ? LS("按需处理图片与文档") : LS("按需处理图片"))
                : LS("状态未报告")
        }
        guard state.visionLoaded else { return LS("音频模式（未载入视觉）") }
        switch state.effectiveTier {
        case .audioOnly: return LS("音频模式")
        case .throttled:
            return state.effectiveStride > 0 ? LS("节流看屏（每 \(state.effectiveStride.formatted()) 秒 1 帧）") : LS("节流看屏")
        case .full: return LS("全视觉就绪")
        }
    }
}

private struct InspectorContextSection: View {
    @Environment(\.sidelampTheme) private var theme
    let kv: LiveKvTelemetry
    let isDeveloperMode: Bool
    let isLive: Bool

    var body: some View {
        let system = min(max(kv.systemPreserved, 0), max(kv.used, 0))
        let used = max(kv.used, 0)
        let remaining = max(kv.capacity, 0) - min(used, max(kv.capacity, 0))
        let segments = [
            InstrumentSegment(LS("系统设定"), Double(system), theme.chartSlate),
            InstrumentSegment(LS("对话历史"), Double(used - system), theme.chartBlue),
            InstrumentSegment(LS("剩余空间"), Double(remaining), theme.sunken)
        ].compactMap { $0 }
        let pct = kv.capacity > 0 ? Int((Double(used) / Double(kv.capacity) * 100).rounded()) : 0
        VStack(alignment: .leading, spacing: 7) {
            inspectorReading(isLive ? LS("已用 / 总容量") : LS("最近已用 / 总容量"),
                             "\(kv.used.formatted()) / \(kv.capacity.formatted()) (\(pct)%)", theme: theme)
            InstrumentStackChart(title: isDeveloperMode ? LS("KV 上下文分配") : LS("对话记忆分配"),
                                 unit: isDeveloperMode ? "cells" : LS("容量格"), segments: segments)
            if isDeveloperMode {
                if let pos = kv.nextPosition {
                    inspectorReading(LS("M-RoPE 位置游标"), pos.formatted(), theme: theme)
                }
                if let voicePos = kv.voicePosition, let talkerCap = kv.talkerCapacity, talkerCap > 0 {
                    inspectorReading(LS("Talker 当前游标"), "\(voicePos.formatted()) / \(talkerCap.formatted())", theme: theme)
                }
                if let ckpt = kv.checkpointBytes, ckpt > 0 || (kv.checkpointSaves ?? 0) > 0 || (kv.fastRestores ?? 0) > 0 || (kv.fullRebuilds ?? 0) > 0 {
                    let counts = [
                        kv.checkpointSaves.map { LS("保存 \($0.formatted())") },
                        kv.fastRestores.map { LS("快恢 \($0.formatted())") },
                        kv.fullRebuilds.map { LS("重建 \($0.formatted())") }
                    ].compactMap { $0 }.joined(separator: " · ")
                    let sizePart = ckpt > 0 ? InstrumentText.memory(ckpt) : LS("未保存")
                    inspectorReading(LS("循环快速检查点"), counts.isEmpty ? sizePart : "\(sizePart)（\(counts)）", theme: theme)
                }
                if let slides = kv.rollingSlides, slides > 0 {
                    let retired = kv.retiredCells.map { LS(" · 已回收 \($0.formatted()) 格") } ?? ""
                    inspectorReading(LS("滚动淘汰"), LS("\(slides.formatted()) 次\(retired)"), theme: theme)
                }
            }
            if let dropped = kv.droppedTurns, dropped > 0 {
                Label(L("已丢弃 \(dropped.formatted()) 轮上下文"), systemImage: "exclamationmark.circle")
                    .font(.caption.monospacedDigit()).foregroundStyle(theme.amber)
            }
            if let units = kv.rolledBackUnits, units > 0 { inspectorReading(LS("打断回退"), units.formatted(), theme: theme) }
            if isDeveloperMode, let revision = kv.revision, revision > 0 { inspectorReading(LS("修订号"), revision.formatted(), theme: theme) }
        }
    }
}

struct InspectorVisionSection: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore

    var body: some View {
        if let status = store.l1VisionStatus {
            inspectorReading(LS("画面预览"), status.isPreviewActive ? LS("开启") : LS("未开启"), numeric: false, theme: theme)
            inspectorReading(LS("模型实际收看"), status.isModelSeeingFrames ? LS("已收到画面") : LS("未发送画面"), numeric: false, theme: theme)
        }
        if let slices = store.latestMetrics?.visionSlices {
            inspectorReading(store.isDeveloperMode ? LS("视觉切片") : LS("图片分块"), LS("\(slices) 块"), theme: theme)
        }
        let pressure = store.visionState?.pressure ?? store.currentPressure
        inspectorReading(LS("系统负载压力"), pressure.instrumentLabel, numeric: false, theme: theme)
            .foregroundStyle(pressure.instrumentColor(theme))
    }
}

private func inspectorReading(_ label: String, _ value: String, numeric: Bool = true, theme: SidelampThemePalette) -> some View {
    LabeledContent {
        Text(value).font(numeric ? .caption.monospaced() : .caption).monospacedDigit()
    } label: {
        Text(label).font(.caption).foregroundStyle(theme.ink2)
    }
}
