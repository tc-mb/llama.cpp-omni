import Charts
import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

struct TelemetryTimelineChart: View {
    enum Metric: Hashable {
        case rtf, throughput, memory

        func title(isDeveloperMode: Bool) -> String {
            switch self {
            case .rtf: isDeveloperMode ? LS("实时率（RTF）") : LS("实时响应倍数")
            case .throughput: isDeveloperMode ? LS("生成速率（tok/s）") : LS("文字生成速度")
            case .memory: isDeveloperMode ? LS("推理进程足迹（GiB）") : LS("实际内存占用（GiB）")
            }
        }

        func value(at point: TelemetryPoint) -> Double? {
            switch self {
            case .rtf: point.rtf
            case .throughput: point.tokensPerSec
            case .memory: point.memoryBytes.map(InstrumentText.inGiB)
            }
        }

        func readout(_ value: Double, isDeveloperMode: Bool) -> String {
            switch self {
            case .rtf: "\(InstrumentText.number(value, digits: 2))×"
            case .throughput:
                isDeveloperMode ? "\(InstrumentText.number(value, digits: 1)) tok/s" : LS("\(InstrumentText.number(value, digits: 1)) 字/秒")
            case .memory: "\(InstrumentText.number(value, digits: 2)) GiB"
            }
        }
    }

    private struct Sample: Identifiable {
        let point: TelemetryPoint
        let value: Double
        let series: Int
        var id: TelemetryPoint.ID { point.id }
    }

    private struct Analysis {
        let samples: [Sample]
        let byID: [TelemetryPoint.ID: Sample]
        let seriesCounts: [Int: Int]
        let timeDomain: ClosedRange<Date>
        let pressureTransitions: [TelemetryPoint]
    }

    private struct CacheKey: Equatable {
        let count: Int
        let firstID: TelemetryPoint.ID?
        let lastID: TelemetryPoint.ID?
        let metric: Metric
    }

    @Environment(\.sidelampTheme) private var theme
    @State private var selectedSampleID: TelemetryPoint.ID?
    @State private var cachedKey: CacheKey?
    @State private var cachedAnalysis: Analysis?
    let history: [TelemetryPoint]
    let metric: Metric
    var isDeveloperMode = true
    var showsPressure = false
    var height: CGFloat = 105

    private var currentKey: CacheKey {
        CacheKey(count: history.count, firstID: history.first?.id, lastID: history.last?.id, metric: metric)
    }

    var body: some View {
        let analysis = (cachedKey == currentKey ? cachedAnalysis : nil) ?? Self.analyze(history: history, metric: metric)
        let selected = selectedSampleID.flatMap { analysis.byID[$0]?.point }
        let title = metric.title(isDeveloperMode: isDeveloperMode)
        VStack(alignment: .leading, spacing: 5) {
            Text(title).font(.caption.weight(.medium)).foregroundStyle(theme.ink2)
            if analysis.samples.isEmpty {
                Text(L("暂无样本")).font(.caption).foregroundStyle(theme.ink2)
            } else {
                plot(title: title, analysis: analysis, selected: selected)
                HStack(spacing: 6) {
                    if let selected {
                        Text(selected.timestamp.formatted(.dateTime.hour().minute().second().secondFraction(.fractional(3))))
                        if let value = metric.value(at: selected), value.isFinite, value >= 0 {
                            Text(metric.readout(value, isDeveloperMode: isDeveloperMode))
                        }
                        if showsPressure, selected.pressure != .nominal {
                            Text(selected.pressure.instrumentLabel).foregroundStyle(selected.pressure.instrumentColor(theme))
                        }
                    } else {
                        Text(metric == .rtf ? LS("虚线 = 1.0× · 悬停查看数值") : LS("悬停查看数值"))
                    }
                }
                .font(.caption2.monospaced()).monospacedDigit().foregroundStyle(theme.ink2)
            }
        }
        .onAppear { refreshCacheIfNeeded() }
        .onChange(of: currentKey) { _, _ in
            refreshCacheIfNeeded()
            if let id = selectedSampleID, cachedAnalysis?.byID[id] == nil {
                selectedSampleID = nil
            }
        }
        .onChange(of: metric) { _, _ in selectedSampleID = nil }
    }

    private func refreshCacheIfNeeded() {
        let key = currentKey
        guard cachedKey != key else { return }
        cachedKey = key
        cachedAnalysis = Self.analyze(history: history, metric: metric)
    }

    private func plot(title: String, analysis: Analysis, selected: TelemetryPoint?) -> some View {
        let color = metric == .rtf ? theme.jade : metric == .throughput ? theme.chartBlue : theme.chartSlate
        return Chart {
            ForEach(analysis.samples) { sample in
                AreaMark(x: .value(LS("时间"), sample.point.timestamp), y: .value(title, sample.value),
                         series: .value(LS("连续区间"), sample.series), stacking: .unstacked)
                    .foregroundStyle(color.opacity(0.13))
                LineMark(x: .value(LS("时间"), sample.point.timestamp), y: .value(title, sample.value),
                         series: .value(LS("连续区间"), sample.series))
                    .lineStyle(StrokeStyle(lineWidth: 1.5)).foregroundStyle(color)
                if analysis.seriesCounts[sample.series] == 1 || selected?.id == sample.id {
                    PointMark(x: .value(LS("时间"), sample.point.timestamp), y: .value(title, sample.value))
                        .symbolSize(20).foregroundStyle(color)
                }
            }
            if metric == .rtf {
                RuleMark(y: .value(LS("实时基线"), 1.0)).lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                    .foregroundStyle(theme.ink3)
            }
            if showsPressure {
                ForEach(analysis.pressureTransitions) { point in
                    RuleMark(x: .value(LS("压力变化"), point.timestamp))
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [2, 3]))
                        .foregroundStyle(point.pressure.instrumentColor(theme))
                        .accessibilityLabel(L("压力\(point.pressure.instrumentLabel)"))
                }
            }
            if let selected {
                RuleMark(x: .value(LS("探针"), selected.timestamp)).foregroundStyle(theme.ink3)
            }
        }
        .chartXScale(domain: analysis.timeDomain)
        .chartOverlay { proxy in
            GeometryReader { geometry in
                Color.clear.contentShape(Rectangle()).onContinuousHover { phase in
                    switch phase {
                    case .active(let location):
                        if let frame = proxy.plotFrame, geometry[frame].contains(location),
                           let hoveredTime = proxy.value(atX: location.x - geometry[frame].minX, as: Date.self) {
                            // Deduplicate hover updates to sample boundaries to avoid per-pixel re-renders.
                            let nearest = analysis.samples.min {
                                abs($0.point.timestamp.timeIntervalSince(hoveredTime)) < abs($1.point.timestamp.timeIntervalSince(hoveredTime))
                            }?.id
                            if selectedSampleID != nearest { selectedSampleID = nearest }
                        } else if selectedSampleID != nil {
                            selectedSampleID = nil
                        }
                    case .ended:
                        if selectedSampleID != nil { selectedSampleID = nil }
                    }
                }
            }
        }
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 3)) { _ in
                AxisValueLabel(format: .dateTime.hour().minute().second()).font(.caption2.monospacedDigit())
            }
        }
        .chartYAxis {
            AxisMarks(values: .automatic(desiredCount: 3)) { _ in
                AxisGridLine().foregroundStyle(theme.line)
                AxisValueLabel().font(.caption2.monospacedDigit())
            }
        }
        .frame(height: height).accessibilityLabel(title)
    }

    private static func analyze(history: [TelemetryPoint], metric: Metric) -> Analysis {
        var samples: [Sample] = []
        samples.reserveCapacity(history.count)
        var byID: [TelemetryPoint.ID: Sample] = [:]
        byID.reserveCapacity(history.count)
        var seriesCounts: [Int: Int] = [:]
        var series = 0
        var minTime: Date?
        var maxTime: Date?
        var pressureTransitions: [TelemetryPoint] = []
        var previousSampleTime: Date?
        var previousPressure = PressureLevel.nominal

        for point in history {
            let t = point.timestamp
            if let previousSampleTime, t.timeIntervalSince(previousSampleTime) > 15 { series += 1 }
            previousSampleTime = t
            if minTime == nil || t < minTime! { minTime = t }
            if maxTime == nil || t > maxTime! { maxTime = t }
            if point.pressure != .nominal, point.pressure != previousPressure {
                pressureTransitions.append(point)
            }
            previousPressure = point.pressure

            if let value = metric.value(at: point), value.isFinite, value >= 0 {
                let sample = Sample(point: point, value: value, series: series)
                samples.append(sample)
                byID[sample.id] = sample
                seriesCounts[series, default: 0] += 1
            } else {
                series += 1
            }
        }

        let start = minTime ?? .now
        let end = maxTime ?? start
        let domain = start == end ? start.addingTimeInterval(-1)...end.addingTimeInterval(1) : start...end
        return Analysis(samples: samples, byID: byID, seriesCounts: seriesCounts, timeDomain: domain, pressureTransitions: pressureTransitions)
    }
}
