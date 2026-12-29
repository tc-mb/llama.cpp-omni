import CoreGraphics
import Foundation
import SwiftUI

/// Three-state macOS `MenuBarExtra` presence indicator for LComni (Concept A default, Concept B alternative).
///
/// Renders directly as a SwiftUI `Image(size:label:renderer:)` so `MenuBarExtra` displays it cleanly inside
/// `NSStatusBarButton` with native `.template` vibrancy in monochrome states and `.original` rendering only
/// when the `L1` cinnabar hardware-capture dot is active.
public struct LComniMenuBarIcon: View {
    public enum PresenceState: Hashable, Sendable {
        /// Quiet standby: crisp hollow lamp dome outline (no capture dot).
        case standby
        /// Low-power wake-ready standby: hollow lamp dome with a single subtle dot beneath (no capture dot).
        case wake
        /// Continuous ambient listening: solid lamp dome with subtle light rays beneath, plus an interior/top-right
        /// `L1` cinnabar recording dot strictly when `isCapturing == true`.
        case continuous(isCapturing: Bool)
        /// A focused live call (not an ambient session): drawn like `continuous` (the lamp is on), but read by
        /// VoiceOver as a call rather than background listening. The cinnabar dot again follows `isCapturing` only.
        case liveCall(isCapturing: Bool)

        /// `L1` invariant: cinnabar capture indicator is strictly forbidden outside active hardware capture.
        public var showsCaptureDot: Bool {
            switch self {
            case .continuous(isCapturing: true), .liveCall(isCapturing: true): true
            default: false
            }
        }

        public var renderingMode: Image.TemplateRenderingMode {
            showsCaptureDot ? .original : .template
        }

        public var accessibilityDescription: LocalizedStringResource {
            switch self {
            case .standby:
                L("LComni · 未在听")
            case .wake:
                L("LComni · 轻量唤醒")
            case .continuous(isCapturing: false):
                L("LComni · 持续倾听（未采集）")
            case .continuous(isCapturing: true):
                L("LComni · 持续倾听（正在采集）")
            case .liveCall(isCapturing: false):
                L("LComni · 通话中（未采集）")
            case .liveCall(isCapturing: true):
                L("LComni · 通话中（正在采集）")
            }
        }

        /// Resolves `accessibilityDescription` under an explicit `Locale` so `MenuBarExtra`
        /// updates its `NSStatusItem` label on runtime language switches.
        public func localizedAccessibilityDescription(locale: Locale) -> String {
            var resource = accessibilityDescription
            resource.locale = locale
            return String(localized: resource)
        }
    }

    @Environment(\.lcomniTheme) private var theme
    @Environment(\.locale) private var locale

    public let state: PresenceState
    public let concept: BrandMark.Concept
    public let pointSize: CGFloat

    public init(
        state: PresenceState,
        concept: BrandMark.Concept = .lampDome,
        pointSize: CGFloat = 18
    ) {
        self.state = state
        self.concept = concept
        self.pointSize = pointSize
    }

    private var resolvedPointSize: CGFloat {
        pointSize.isFinite && pointSize > 0 ? pointSize : 18
    }

    public var body: some View {
        let side = resolvedPointSize
        let selectedState = state
        let cinnabar = theme.cinnabar
        let accessibilityLabel = selectedState.localizedAccessibilityDescription(locale: locale)

        Image(
            size: CGSize(width: side, height: side),
            label: Text(verbatim: accessibilityLabel)
        ) { context in
            let scale = side / 24
            let origin = CGPoint.zero
            let ink = Color.primary

            Self.drawWaveform(
                in: &context,
                state: selectedState,
                origin: origin,
                scale: scale,
                ink: ink,
                cinnabar: cinnabar
            )
        }
        .renderingMode(selectedState.renderingMode)
    }

    /// LComni two-track wave glyph. Amplitude grows by presence state; a top-right cinnabar dot marks capture.
    private static func drawWaveform(
        in context: inout GraphicsContext,
        state: PresenceState,
        origin: CGPoint,
        scale: CGFloat,
        ink: Color,
        cinnabar: Color
    ) {
        let upper: [(x: CGFloat, y: CGFloat)] = [(4, 9), (8, 6), (12, 3.5), (16, 7.5), (20, 9.5)]
        let lower: [(x: CGFloat, y: CGFloat)] = [(4, 15), (8, 16.5), (12, 16), (16, 20.5), (20, 17)]
        let factor: CGFloat
        switch state {
        case .standby:
            factor = 0.42
        case .wake:
            factor = 0.72
        case .continuous, .liveCall:
            factor = 1.0
        }
        func draw(_ bars: [(x: CGFloat, y: CGFloat)], baseline: CGFloat) {
            var path = Path()
            for bar in bars {
                let y = baseline + (bar.y - baseline) * factor
                path.move(to: LComniVectorGeometry.point(bar.x, baseline, origin: origin, scale: scale))
                path.addLine(to: LComniVectorGeometry.point(bar.x, y, origin: origin, scale: scale))
            }
            context.stroke(path, with: .color(ink), style: StrokeStyle(lineWidth: 2 * scale, lineCap: .butt))
        }
        draw(upper, baseline: 10.5)
        draw(lower, baseline: 13.5)
        if state.showsCaptureDot {
            drawCaptureDot(in: &context, origin: origin, scale: scale, cinnabar: cinnabar)
        }
    }

    private static func drawConceptA(
        in context: inout GraphicsContext,
        state: PresenceState,
        origin: CGPoint,
        scale: CGFloat,
        ink: Color,
        cinnabar: Color
    ) {
        // Wide low-slung modernist desk-lamp shade with crisp straight lower rim (zero service-bell stem).
        let dome = LComniVectorGeometry.lampDomePath(
            origin: origin,
            scale: scale,
            topY: 4.8,
            bottomY: 13.0,
            leftX: 3.0,
            rightX: 21.0,
            archLift: 0
        )
        let outlineStyle = StrokeStyle(lineWidth: 1.85 * scale, lineCap: .round, lineJoin: .round)

        switch state {
        case .standby:
            context.stroke(dome, with: .color(ink), style: outlineStyle)

        case .wake:
            context.stroke(dome, with: .color(ink), style: outlineStyle)

            // Single subtle warm-ready dot centered directly beneath the lamp shade.
            let dotRadius: CGFloat = 1.95 * scale
            let dotCenter = LComniVectorGeometry.point(12.0, 17.6, origin: origin, scale: scale)
            let dotRect = CGRect(
                x: dotCenter.x - dotRadius,
                y: dotCenter.y - dotRadius,
                width: dotRadius * 2,
                height: dotRadius * 2
            )
            context.fill(Path(ellipseIn: dotRect), with: .color(ink))

        case .continuous(let isCapturing), .liveCall(let isCapturing):
            context.fill(dome, with: .color(ink))

            // Three subtle pill-rounded light / acoustic rays radiating gently beneath the solid shade.
            var rays = Path()
            rays.move(to: LComniVectorGeometry.point(7.2, 16.0, origin: origin, scale: scale))
            rays.addLine(to: LComniVectorGeometry.point(6.0, 19.6, origin: origin, scale: scale))
            rays.move(to: LComniVectorGeometry.point(12.0, 16.2, origin: origin, scale: scale))
            rays.addLine(to: LComniVectorGeometry.point(12.0, 20.6, origin: origin, scale: scale))
            rays.move(to: LComniVectorGeometry.point(16.8, 16.0, origin: origin, scale: scale))
            rays.addLine(to: LComniVectorGeometry.point(18.0, 19.6, origin: origin, scale: scale))
            context.stroke(rays, with: .color(ink), style: StrokeStyle(lineWidth: 1.85 * scale, lineCap: .round))

            if isCapturing {
                drawCaptureDot(in: &context, origin: origin, scale: scale, cinnabar: cinnabar)
            }
        }
    }

    private static func drawConceptB(
        in context: inout GraphicsContext,
        state: PresenceState,
        origin: CGPoint,
        scale: CGFloat,
        ink: Color,
        cinnabar: Color
    ) {
        let strokeStyle = StrokeStyle(lineWidth: 1.8 * scale, lineCap: .round, lineJoin: .round)

        // Horizontal desk-edge line + minimal time ticks shared across all 3 states.
        var desk = Path()
        desk.move(to: LComniVectorGeometry.point(3.2, 18.9, origin: origin, scale: scale))
        desk.addLine(to: LComniVectorGeometry.point(20.8, 18.9, origin: origin, scale: scale))
        for x in [7.2, 12.0, 16.8] as [CGFloat] {
            desk.move(to: LComniVectorGeometry.point(x, 18.9, origin: origin, scale: scale))
            desk.addLine(to: LComniVectorGeometry.point(x, 17.0, origin: origin, scale: scale))
        }
        context.stroke(desk, with: .color(ink), style: strokeStyle)

        switch state {
        case .standby:
            break

        case .wake:
            // Restrained low-power diagonal light arc just above the desk edge.
            var wakeArc = Path()
            wakeArc.move(to: LComniVectorGeometry.point(8.0, 11.4, origin: origin, scale: scale))
            wakeArc.addQuadCurve(
                to: LComniVectorGeometry.point(16.2, 14.0, origin: origin, scale: scale),
                control: LComniVectorGeometry.point(12.4, 11.2, origin: origin, scale: scale)
            )
            context.stroke(wakeArc, with: .color(ink), style: StrokeStyle(lineWidth: 1.8 * scale, lineCap: .round))

        case .continuous(let isCapturing), .liveCall(let isCapturing):
            // Full diagonal light beam descending to the desk horizon.
            var beam = Path()
            beam.move(to: LComniVectorGeometry.point(4.2, 4.2, origin: origin, scale: scale))
            beam.addLine(to: LComniVectorGeometry.point(9.2, 4.2, origin: origin, scale: scale))
            beam.addLine(to: LComniVectorGeometry.point(19.4, 15.0, origin: origin, scale: scale))
            beam.addLine(to: LComniVectorGeometry.point(10.0, 15.0, origin: origin, scale: scale))
            beam.closeSubpath()
            context.fill(beam, with: .color(ink.opacity(0.88)))

            if isCapturing {
                drawCaptureDot(in: &context, origin: origin, scale: scale, cinnabar: cinnabar)
            }
        }
    }

    /// Top-right `L1` cinnabar recording dot with a crisp transparent knockout ring so it never muddies the dome edge.
    private static func drawCaptureDot(
        in context: inout GraphicsContext,
        origin: CGPoint,
        scale: CGFloat,
        cinnabar: Color
    ) {
        let center = LComniVectorGeometry.point(19.5, 5.2, origin: origin, scale: scale)
        let clearanceRadius = 4.0 * scale
        let dotRadius = 2.9 * scale

        let clearanceRect = CGRect(
            x: center.x - clearanceRadius,
            y: center.y - clearanceRadius,
            width: clearanceRadius * 2,
            height: clearanceRadius * 2
        )
        let dotRect = CGRect(
            x: center.x - dotRadius,
            y: center.y - dotRadius,
            width: dotRadius * 2,
            height: dotRadius * 2
        )

        context.blendMode = .clear
        context.fill(Path(ellipseIn: clearanceRect), with: .color(.black))
        context.blendMode = .normal
        context.fill(Path(ellipseIn: dotRect), with: .color(cinnabar))
    }
}
