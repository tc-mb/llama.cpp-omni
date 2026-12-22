import SwiftUI

/// Concentric radius helper: guarantees nested surfaces preserve optical corner alignment.
public enum SidelampGeometry {
    public static func innerRadius(outer: CGFloat, padding: CGFloat, minimum: CGFloat = 6) -> CGFloat {
        max(minimum, outer - padding)
    }
}

/// Pixel-aligned 1-physical-pixel horizontal hairline divider.
public struct SidelampHairline: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.displayScale) private var displayScale

    public init() {}

    public var body: some View {
        theme.line
            .frame(height: 1 / max(displayScale, 1))
            .accessibilityHidden(true)
    }
}

/// Small solid status light (ready / live capture / residency), scaled with the caption text style.
public struct StatusDot: View {
    @ScaledMetric(relativeTo: .caption2) private var diameter: CGFloat = 6
    let color: Color
    public init(_ color: Color) { self.color = color }
    public var body: some View { Circle().fill(color).frame(width: diameter, height: diameter) }
}

/// Inward pixel-aligned continuous rounded container (never bleeds outside frame).
private struct SidelampCardModifier: ViewModifier {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.sidelampMetrics) private var metrics
    @Environment(\.displayScale) private var displayScale
    let cornerRadius: CGFloat?
    let fill: Color?
    let borderColor: Color?
    let dashed: Bool

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius ?? metrics.cardCornerRadius, style: .continuous)
        let strokeWidth = 1 / max(displayScale, 1)
        content
            .background(fill ?? theme.raised, in: shape)
            .overlay {
                if dashed {
                    shape.strokeBorder(
                        borderColor ?? theme.amber.opacity(0.8),
                        style: StrokeStyle(lineWidth: max(1, strokeWidth), dash: [5, 4])
                    )
                    .allowsHitTesting(false)
                } else {
                    shape.strokeBorder(borderColor ?? theme.line, lineWidth: strokeWidth)
                        .allowsHitTesting(false)
                }
            }
    }
}

extension View {
    public func sidelampCard(
        cornerRadius: CGFloat? = nil,
        fill: Color? = nil,
        borderColor: Color? = nil,
        dashed: Bool = false
    ) -> some View {
        modifier(SidelampCardModifier(cornerRadius: cornerRadius, fill: fill, borderColor: borderColor, dashed: dashed))
    }
}

/// Opt-in static context usage ring (0 ticking numbers by default; instant hover readout like `12K/128K(10%)`).
public struct ContextUsageRing: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.displayScale) private var displayScale
    @State private var isHovered = false
    let fraction: Double
    let compactLabel: String
    let tooltip: String

    public init(fraction: Double, compactLabel: String? = nil, tooltip: String) {
        self.fraction = min(1, max(0, fraction))
        self.compactLabel = compactLabel ?? tooltip
        self.tooltip = tooltip
    }

    private var ringColor: Color {
        if fraction >= 0.9 { return theme.cinnabar }
        if fraction >= 0.72 { return theme.amber }
        return theme.jade
    }

    public var body: some View {
        // A filled wedge inside an outline reads as a gauge; a bare arc looked like a loading spinner.
        ZStack {
            Circle()
                .stroke(theme.line2, lineWidth: 1.25)
            ContextUsageWedge(fraction: max(0.04, fraction))
                .fill(ringColor)
                .padding(2.5)
        }
        .frame(width: 15, height: 15)
        .frame(width: 22, height: 22)
        .contentShape(Circle())
        .onHover { isHovered = $0 }
        .overlay(alignment: .top) {
            if isHovered {
                Text(compactLabel)
                    .font(.caption2.monospacedDigit().weight(.medium))
                    .foregroundStyle(theme.ink)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(theme.raised, in: .capsule)
                    .overlay {
                        Capsule()
                            .strokeBorder(theme.line2, lineWidth: 1 / max(displayScale, 1))
                    }
                    .shadow(color: .black.opacity(0.16), radius: 6, y: 2)
                    .fixedSize()
                    .offset(y: -28)
                    .allowsHitTesting(false)
                    .zIndex(20)
            }
        }
        .help(tooltip)
        .accessibilityLabel(tooltip)
    }
}

/// A pie slice from 12 o'clock, clockwise.
private struct ContextUsageWedge: Shape {
    var fraction: Double

    func path(in rect: CGRect) -> Path {
        let center = CGPoint(x: rect.midX, y: rect.midY)
        let radius = min(rect.width, rect.height) / 2
        var path = Path()
        guard fraction < 1 else { return Path(ellipseIn: rect) }
        path.move(to: center)
        path.addArc(center: center, radius: radius, startAngle: .degrees(-90),
                    endAngle: .degrees(-90 + 360 * fraction), clockwise: false)
        path.closeSubpath()
        return path
    }
}

public enum LoadSeverity: Sendable {
    case nominal, elevated, critical
}

/// Toolbar load gauge: a native SF Symbols needle whose discrete position follows memory use.
/// Neutral while load is normal; amber / cinnabar only when it matters. No digits.
public struct LoadGaugeSymbol: View {
    @Environment(\.sidelampTheme) private var theme
    let fraction: Double?
    let severity: LoadSeverity

    /// - Parameter fraction: share of the safe memory budget in use; `nil` when no model is loaded.
    public init(fraction: Double?, severity: LoadSeverity) {
        self.fraction = fraction
        self.severity = severity
    }

    static func symbolName(for fraction: Double?) -> String {
        let step = switch fraction ?? 0 {
        case ..<0.2: "0"
        case ..<0.42: "33"
        case ..<0.58: "50"
        case ..<0.8: "67"
        default: "100"
        }
        return "gauge.with.dots.needle.\(step)percent"
    }

    private var tint: AnyShapeStyle {
        switch severity {
        case .nominal: fraction == nil ? AnyShapeStyle(.secondary) : AnyShapeStyle(.primary)
        case .elevated: AnyShapeStyle(theme.amber)
        case .critical: AnyShapeStyle(theme.cinnabar)
        }
    }

    public var body: some View {
        let name = Self.symbolName(for: fraction)
        Image(systemName: name)
            .foregroundStyle(tint)
            .contentTransition(.symbolEffect(.replace))
            .animation(.smooth, value: name)
    }
}

/// A hardware capture path that lights the L1 signal.
public enum CaptureChannel: Sendable, Hashable {
    case microphone, camera, screen, systemAudio

    /// Same glyphs as the macOS privacy indicators / Control Center.
    public var symbolName: String {
        switch self {
        case .microphone: "mic.fill"
        case .camera: "video.fill"
        case .screen: "record.circle"
        case .systemAudio: "speaker.wave.2.fill"
        }
    }

    public func spokenName(locale: Locale) -> String {
        var resource: LocalizedStringResource = switch self {
        case .microphone: L("麦克风")
        case .camera: L("摄像头")
        case .screen: L("屏幕")
        case .systemAudio: L("系统声音")
        }
        resource.locale = locale
        return String(localized: resource)
    }

    public var spokenName: String {
        spokenName(locale: Locale(identifier: "zh-Hans"))
    }

    /// "麦克风"、"麦克风和屏幕"、"麦克风、屏幕和系统声音" (locale-aware via `ListFormatter`).
    public static func spokenList(_ channels: [CaptureChannel], locale: Locale = Locale(identifier: "zh-Hans")) -> String {
        let names = channels.map { $0.spokenName(locale: locale) }
        guard !names.isEmpty else { return "" }
        let formatter = ListFormatter()
        formatter.locale = locale
        return formatter.string(from: names) ?? names.joined(separator: ", ")
    }
}

/// Canonical L1 hardware capture pill used inside Liquid Glass bars (replaces outer hard strokes):
/// a cinnabar dot plus one SF Symbol per active channel.
public struct L1CapturePill: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.locale) private var locale
    let channels: [CaptureChannel]

    public init(channels: [CaptureChannel]) {
        self.channels = channels
    }

    public var body: some View {
        if !channels.isEmpty {
            let list = CaptureChannel.spokenList(channels, locale: locale)
            let description: String = {
                var resource = L("正在使用\(list)")
                resource.locale = locale
                return String(localized: resource)
            }()
            HStack(spacing: 5) {
                StatusDot(theme.cinnabar)
                ForEach(channels, id: \.self) { channel in
                    Image(systemName: channel.symbolName)
                        .font(.caption2.weight(.semibold))
                        .contentTransition(.symbolEffect(.replace))
                }
            }
            .foregroundStyle(theme.cinnabar)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(theme.cinnabarSoft, in: .capsule)
            .animation(.smooth, value: channels)
            .help(description)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(description)
        }
    }
}
