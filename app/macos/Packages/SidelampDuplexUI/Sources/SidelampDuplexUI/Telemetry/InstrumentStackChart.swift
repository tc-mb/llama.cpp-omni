import Charts
import Foundation
import SidelampDesign
import SwiftUI

struct InstrumentSegment: Identifiable {
    let label: String
    let value: Double
    let color: Color
    var id: String { label }

    init?(_ label: String, _ value: Double?, _ color: Color) {
        guard let value, value.isFinite, value >= 0 else { return nil }
        self.label = label
        self.value = value
        self.color = color
    }
}

/// Uses explicit cumulative ranges: the legend and chart read left-to-right in the same order.
struct InstrumentStackChart: View {
    @Environment(\.sidelampTheme) private var theme
    let title: String
    let unit: String
    let segments: [InstrumentSegment]
    var safeBudget: Double? = nil
    var physicalLimit: Double? = nil

    private struct Band: Identifiable {
        let segment: InstrumentSegment
        let start: Double
        var end: Double { start + segment.value }
        var id: String { segment.id }
    }

    var body: some View {
        let bands = segments.reduce(into: [Band]()) { bands, segment in
            bands.append(Band(segment: segment, start: bands.last?.end ?? 0))
        }
        let maxBand = bands.last?.end ?? 0
        let extent = max(maxBand, safeBudget ?? 0, physicalLimit ?? 0)
        // Only draw a physical-limit red line when bars actually exceed the physical cap;
        // otherwise it sits flush on the right border and is occluded by the outer stroke.
        let showsPhysicalRule = physicalLimit.map { maxBand > $0 } ?? false
        VStack(alignment: .leading, spacing: 8) {
            Chart {
                ForEach(bands) { band in
                    BarMark(xStart: .value(unit, band.start), xEnd: .value(unit, band.end), y: .value(LS("区间"), title))
                        .foregroundStyle(band.segment.color)
                        .accessibilityLabel(band.segment.label)
                        .accessibilityValue(readout(band.segment.value))
                }
                if let safeBudget {
                    RuleMark(x: .value(LS("安全预算"), safeBudget))
                        .foregroundStyle(theme.ink)
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 3]))
                        .accessibilityLabel(L("安全预算"))
                        .accessibilityValue(readout(safeBudget))
                }
                if showsPhysicalRule, let physicalLimit {
                    RuleMark(x: .value(LS("物理上限"), physicalLimit))
                        .foregroundStyle(theme.cinnabar)
                        .lineStyle(StrokeStyle(lineWidth: 1.5))
                        .accessibilityLabel(L("物理内存上限"))
                        .accessibilityValue(readout(physicalLimit))
                }
            }
            .chartXScale(domain: 0...(extent > 0 ? extent : 1))
            .chartXAxis(.hidden).chartYAxis(.hidden)
            .frame(height: 15)
            .overlay { Rectangle().strokeBorder(theme.line, lineWidth: 1).allowsHitTesting(false) }
            .accessibilityLabel(title)

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 112), alignment: .leading)], alignment: .leading, spacing: 8) {
                ForEach(segments) { segment in
                    HStack(alignment: .top, spacing: 5) {
                        RoundedRectangle(cornerRadius: 1).fill(segment.color).strokeBorder(theme.line, lineWidth: 1)
                            .frame(width: 8, height: 8).padding(.top, 3).accessibilityHidden(true)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(segment.label).foregroundStyle(theme.ink2)
                            Text(readout(segment.value)).monospaced().monospacedDigit()
                        }
                    }
                    .font(.caption).accessibilityElement(children: .combine)
                }
            }
        }
    }

    private func readout(_ value: Double) -> String {
        "\(InstrumentText.number(value, digits: 2)) \(unit)"
    }
}
