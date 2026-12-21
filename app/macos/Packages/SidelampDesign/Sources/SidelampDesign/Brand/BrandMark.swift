import CoreGraphics
import Foundation
import SwiftUI

/// Shared pure-SwiftUI vector path builders in a normalized 24×24 coordinate space so `BrandMark`
/// and `SidelampMenuBarIcon` share one sculpted desk-lamp silhouette across every surface and scale.
enum SidelampVectorGeometry {
    /// Warm-ivory desk lamplight tint harmonized with Xuan paper (`#F3E0B5`), intentionally low-saturation
    /// so it stays optically distinct from locked `amber` and `cinnabar` signal hues.
    static let warmCreamGlow = Color(red: 0.953, green: 0.878, blue: 0.710)

    static func point(_ x: CGFloat, _ y: CGFloat, origin: CGPoint, scale: CGFloat) -> CGPoint {
        CGPoint(x: origin.x + x * scale, y: origin.y + y * scale)
    }

    /// Sculpted modernist desk-lamp shade (Louis Poulsen / Braun proportions):
    /// wide low-slung crown curving smoothly into a crisp horizontal lower rim without a protruding bell knob.
    static func lampDomePath(
        origin: CGPoint,
        scale: CGFloat,
        topY: CGFloat = 3.1,
        bottomY: CGFloat = 10.6,
        leftX: CGFloat = 2.8,
        rightX: CGFloat = 21.2,
        archLift: CGFloat = 0.35
    ) -> Path {
        let midX = (leftX + rightX) / 2
        let halfW = (rightX - leftX) / 2
        let height = bottomY - topY
        let rimCornerInset = halfW * 0.075
        let rimCornerLift = height * 0.10

        func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            point(x, y, origin: origin, scale: scale)
        }

        var path = Path()
        path.move(to: pt(midX, topY))
        // Right architectural shoulder sweeping smoothly to the flared lower rim
        path.addCurve(
            to: pt(rightX, bottomY - rimCornerLift),
            control1: pt(midX + halfW * 0.60, topY),
            control2: pt(rightX - halfW * 0.05, topY + height * 0.44)
        )
        // Softly rounded right rim edge
        path.addQuadCurve(
            to: pt(rightX - rimCornerInset, bottomY),
            control: pt(rightX, bottomY)
        )
        // Clean horizontal shade opening (optionally subtly arched)
        if archLift > 0 {
            path.addQuadCurve(
                to: pt(leftX + rimCornerInset, bottomY),
                control: pt(midX, bottomY - archLift)
            )
        } else {
            path.addLine(to: pt(leftX + rimCornerInset, bottomY))
        }
        // Softly rounded left rim edge
        path.addQuadCurve(
            to: pt(leftX, bottomY - rimCornerLift),
            control: pt(leftX, bottomY)
        )
        // Left shoulder symmetrically back to apex
        path.addCurve(
            to: pt(midX, topY),
            control1: pt(leftX + halfW * 0.05, topY + height * 0.44),
            control2: pt(midX - halfW * 0.60, topY)
        )
        path.closeSubpath()
        return path
    }

    /// Soft downward-flaring lamplight cone emerging from beneath the shade rim.
    static func lampLightConePath(origin: CGPoint, scale: CGFloat) -> Path {
        func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            point(x, y, origin: origin, scale: scale)
        }
        var path = Path()
        path.move(to: pt(4.6, 10.3))
        path.addLine(to: pt(19.4, 10.3))
        path.addLine(to: pt(22.2, 21.9))
        path.addLine(to: pt(1.8, 21.9))
        path.closeSubpath()
        return path
    }

    /// Subtle inner diffuser crescent tucked right beneath the shade rim.
    static func lampDiffuserPath(origin: CGPoint, scale: CGFloat) -> Path {
        let rect = CGRect(
            x: origin.x + 7.4 * scale,
            y: origin.y + 10.0 * scale,
            width: 9.2 * scale,
            height: 1.45 * scale
        )
        return Path(ellipseIn: rect)
    }

    /// Concept B diagonal light beam descending from upper-left onto the horizontal desk plane.
    static func diagonalConePath(origin: CGPoint, scale: CGFloat) -> Path {
        func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            point(x, y, origin: origin, scale: scale)
        }
        var path = Path()
        path.move(to: pt(3.2, 2.8))
        path.addLine(to: pt(8.6, 2.8))
        path.addLine(to: pt(20.6, 17.2))
        path.addLine(to: pt(9.0, 17.2))
        path.closeSubpath()
        return path
    }
}

/// Sidelamp brand mark rendered as pure SwiftUI vector geometry, scaling intrinsically to its proposed size.
///
/// Defaults to **Concept A** (`.lampDome`): a modern sculpted celadon lamp dome over a soft warm-cream
/// light cone containing 5 pill-rounded dual-voice acoustic/time pulse bars. Also supports **Concept B**
/// (`.diagonalCone`) as a documented abstract alternative.
public struct BrandMark: View {
    public enum Concept: String, CaseIterable, Hashable, Sendable {
        /// Concept A (default): sculpted celadon lamp dome + warm-cream light cone + 5 pill-rounded pulse bars.
        case lampDome
        /// Concept B (documented alternative): abstract diagonal light cone + horizontal desk-edge time ticks.
        case diagonalCone
    }

    @Environment(\.sidelampTheme) private var theme
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.colorSchemeContrast) private var contrast

    public let concept: Concept

    private struct PulseBar {
        let x: CGFloat
        let topY: CGFloat
        let bottomY: CGFloat
        let isModel: Bool
    }

    /// Five pill-rounded acoustic/time pulse bars inside the warm light cone:
    /// two voices (`youWave` + `jadeWave`) interleaved in a natural asymmetric cadence.
    private static let conceptABars: [PulseBar] = [
        PulseBar(x: 5.6, topY: 16.2, bottomY: 18.6, isModel: false),
        PulseBar(x: 8.8, topY: 14.1, bottomY: 19.3, isModel: false),
        PulseBar(x: 12.0, topY: 13.4, bottomY: 20.4, isModel: true),
        PulseBar(x: 15.2, topY: 14.6, bottomY: 19.8, isModel: true),
        PulseBar(x: 18.4, topY: 16.1, bottomY: 18.7, isModel: false),
    ]

    /// Four delicate time ticks along the Concept B desk-edge horizon (1 shadow-side + 3 illuminated).
    private static let conceptBTicks: [(x: CGFloat, topY: CGFloat, isModel: Bool)] = [
        (6.0, 18.1, false),
        (10.6, 17.4, true),
        (14.4, 16.6, true),
        (18.0, 17.7, true),
    ]

    public init(concept: Concept = .lampDome) {
        self.concept = concept
    }

    public var body: some View {
        let jade = theme.jade
        let jadeWave = theme.jadeWave
        let youWave = theme.youWave
        let surface = theme.surface
        let isDark = colorScheme == .dark
        let isHighContrast = contrast == .increased
        let selectedConcept = concept

        Canvas { context, size in
            let side = min(size.width, size.height)
            guard side > 0 else { return }
            let scale = side / 24
            let origin = CGPoint(x: (size.width - side) / 2, y: (size.height - side) / 2)

            switch selectedConcept {
            case .lampDome:
                drawConceptA(
                    in: &context,
                    origin: origin,
                    scale: scale,
                    jade: jade,
                    jadeWave: jadeWave,
                    youWave: youWave,
                    surface: surface,
                    isDark: isDark,
                    isHighContrast: isHighContrast
                )
            case .diagonalCone:
                drawConceptB(
                    in: &context,
                    origin: origin,
                    scale: scale,
                    jade: jade,
                    jadeWave: jadeWave,
                    youWave: youWave,
                    surface: surface,
                    isDark: isDark,
                    isHighContrast: isHighContrast
                )
            }
        }
        .accessibilityHidden(true)
    }

    private func drawConceptA(
        in context: inout GraphicsContext,
        origin: CGPoint,
        scale: CGFloat,
        jade: Color,
        jadeWave: Color,
        youWave: Color,
        surface: Color,
        isDark: Bool,
        isHighContrast: Bool
    ) {
        let warmGlow = SidelampVectorGeometry.warmCreamGlow

        // 1. Soft warm-cream light cone fading cleanly into the current surface.
        let conePath = SidelampVectorGeometry.lampLightConePath(origin: origin, scale: scale)
        let coneTopOpacity: Double = switch (isDark, isHighContrast) {
        case (false, false): 0.84
        case (false, true): 0.50
        case (true, false): 0.34
        case (true, true): 0.24
        }
        let coneMidOpacity = coneTopOpacity * 0.42
        let coneGradient = Gradient(stops: [
            .init(color: warmGlow.opacity(coneTopOpacity), location: 0.0),
            .init(color: warmGlow.opacity(coneMidOpacity), location: 0.56),
            .init(color: surface.opacity(0.0), location: 1.0),
        ])
        context.fill(
            conePath,
            with: .linearGradient(
                coneGradient,
                startPoint: SidelampVectorGeometry.point(12, 10.3, origin: origin, scale: scale),
                endPoint: SidelampVectorGeometry.point(12, 21.9, origin: origin, scale: scale)
            )
        )

        // 2. Subtle warm-cream inner diffuser right beneath the shade opening.
        let diffuserPath = SidelampVectorGeometry.lampDiffuserPath(origin: origin, scale: scale)
        let diffuserOpacity: Double = isDark ? (isHighContrast ? 0.38 : 0.54) : (isHighContrast ? 0.62 : 0.88)
        context.fill(diffuserPath, with: .color(warmGlow.opacity(diffuserOpacity)))

        // 3. Sculpted modernist celadon lamp dome.
        let domePath = SidelampVectorGeometry.lampDomePath(origin: origin, scale: scale)
        if isHighContrast {
            context.fill(domePath, with: .color(jade))
        } else {
            let crownColor = isDark ? jade : jadeWave
            let rimColor = isDark ? jadeWave : jade
            let domeShading = GraphicsContext.Shading.linearGradient(
                Gradient(colors: [crownColor, rimColor]),
                startPoint: SidelampVectorGeometry.point(10, 3.0, origin: origin, scale: scale),
                endPoint: SidelampVectorGeometry.point(14, 10.6, origin: origin, scale: scale)
            )
            context.fill(domePath, with: domeShading)
        }

        // 4. Five pill-rounded acoustic/time pulse bars inside the warm light cone.
        var youBars = Path()
        var modelBars = Path()
        for bar in Self.conceptABars {
            let start = SidelampVectorGeometry.point(bar.x, bar.topY, origin: origin, scale: scale)
            let end = SidelampVectorGeometry.point(bar.x, bar.bottomY, origin: origin, scale: scale)
            if bar.isModel {
                modelBars.move(to: start)
                modelBars.addLine(to: end)
            } else {
                youBars.move(to: start)
                youBars.addLine(to: end)
            }
        }
        let barStyle = StrokeStyle(lineWidth: 1.8 * scale, lineCap: .round)
        context.stroke(youBars, with: .color(youWave), style: barStyle)
        context.stroke(modelBars, with: .color(isHighContrast ? jade : jadeWave), style: barStyle)
    }

    private func drawConceptB(
        in context: inout GraphicsContext,
        origin: CGPoint,
        scale: CGFloat,
        jade: Color,
        jadeWave: Color,
        youWave: Color,
        surface: Color,
        isDark: Bool,
        isHighContrast: Bool
    ) {
        let warmGlow = SidelampVectorGeometry.warmCreamGlow

        // 1. Diagonal warm-cream-to-celadon light cone descending gently from upper-left to the desk horizon.
        let conePath = SidelampVectorGeometry.diagonalConePath(origin: origin, scale: scale)
        let originWarmOpacity: Double = isDark ? (isHighContrast ? 0.34 : 0.42) : (isHighContrast ? 0.50 : 0.72)
        let midWarmOpacity: Double = isDark ? (isHighContrast ? 0.56 : 0.62) : (isHighContrast ? 0.68 : 0.76)
        let baseAccentOpacity: Double = isHighContrast ? 0.92 : (isDark ? 0.78 : 0.76)
        let coneGradient = Gradient(stops: [
            .init(color: surface.opacity(0.0), location: 0.0),
            .init(color: warmGlow.opacity(originWarmOpacity), location: 0.22),
            .init(color: jadeWave.opacity(midWarmOpacity), location: 0.68),
            .init(color: jade.opacity(baseAccentOpacity), location: 1.0),
        ])
        context.fill(
            conePath,
            with: .linearGradient(
                coneGradient,
                startPoint: SidelampVectorGeometry.point(4.8, 2.8, origin: origin, scale: scale),
                endPoint: SidelampVectorGeometry.point(16.2, 17.2, origin: origin, scale: scale)
            )
        )

        // Subtle architectural leading light-ray edge along the upper diagonal boundary.
        var rayEdge = Path()
        rayEdge.move(to: SidelampVectorGeometry.point(8.6, 3.2, origin: origin, scale: scale))
        rayEdge.addLine(to: SidelampVectorGeometry.point(20.4, 17.0, origin: origin, scale: scale))
        context.stroke(
            rayEdge,
            with: .linearGradient(
                Gradient(stops: [
                    .init(color: warmGlow.opacity(0.0), location: 0.0),
                    .init(color: jade.opacity(isHighContrast ? 0.95 : 0.65), location: 1.0),
                ]),
                startPoint: SidelampVectorGeometry.point(8.6, 3.2, origin: origin, scale: scale),
                endPoint: SidelampVectorGeometry.point(20.4, 17.0, origin: origin, scale: scale)
            ),
            style: StrokeStyle(lineWidth: 1.05 * scale, lineCap: .round)
        )

        // 2. Horizontal desk-edge line with delicate upward time ticks.
        var deskLine = Path()
        deskLine.move(to: SidelampVectorGeometry.point(3.0, 19.8, origin: origin, scale: scale))
        deskLine.addLine(to: SidelampVectorGeometry.point(21.0, 19.8, origin: origin, scale: scale))
        context.stroke(
            deskLine,
            with: .color(youWave),
            style: StrokeStyle(lineWidth: 1.55 * scale, lineCap: .round)
        )

        var shadowTicks = Path()
        var litTicks = Path()
        for tick in Self.conceptBTicks {
            let base = SidelampVectorGeometry.point(tick.x, 19.8, origin: origin, scale: scale)
            let top = SidelampVectorGeometry.point(tick.x, tick.topY, origin: origin, scale: scale)
            if tick.isModel {
                litTicks.move(to: base)
                litTicks.addLine(to: top)
            } else {
                shadowTicks.move(to: base)
                shadowTicks.addLine(to: top)
            }
        }
        let tickStyle = StrokeStyle(lineWidth: 1.35 * scale, lineCap: .round)
        context.stroke(shadowTicks, with: .color(youWave), style: tickStyle)
        context.stroke(litTicks, with: .color(isHighContrast ? jade : jadeWave), style: tickStyle)
    }
}

public struct WaveBarSample: Sendable, Equatable {
    public let you: Double
    public let model: Double
    public let overlap: Bool
    public let frameTick: Bool

    public init(you: Double, model: Double, overlap: Bool = false, frameTick: Bool = false) {
        self.you = you
        self.model = model
        self.overlap = overlap
        self.frameTick = frameTick
    }
}

/// Dual-track live & replay waveform: upper track = you (`youWave`), lower track = model (`jadeWave`),
/// soft pill-rounded bar caps (`.round`), full-column `overlap` wash, top-edge frame ticks, 45% opacity when paused.
public struct DualTrackWaveformView: View {
    public enum Style: Sendable {
        case compact
        case regular
        /// Large presence waveform filling the main window while a live call has no transcript yet.
        case stage
        case replay(progress: Double)
    }

    @Environment(\.sidelampTheme) private var theme
    private let samples: [WaveBarSample]
    private let style: Style
    private let isPaused: Bool
    private let durationSeconds: Double?
    private let onSeek: ((Double) -> Void)?
    @State private var hoverFraction: Double?
    @GestureState private var dragFraction: Double?

    public init(samples: [WaveBarSample], style: Style = .regular, isPaused: Bool = false,
                durationSeconds: Double? = nil, onSeek: ((Double) -> Void)? = nil) {
        self.samples = samples
        self.style = style
        self.isPaused = isPaused
        self.durationSeconds = durationSeconds
        self.onSeek = onSeek
    }

    private var defaultHeight: CGFloat {
        switch style {
        case .compact: 28
        case .regular: 54
        case .stage: 96
        case .replay: 36
        }
    }

    /// Computes `.round`-capped stroke endpoints inset by `barWidth / 2` so the rendered pill bar
    /// sits cleanly within `[midY - gap - maxAmp, midY - gap]` (upper) or `[midY + gap, midY + gap + maxAmp]` (lower)
    /// without colliding with the center timeline axis or clipping outer bounds.
    static func barStrokeEndpoints(
        midY: CGFloat,
        gap: CGFloat,
        maxAmp: CGFloat,
        barWidth: CGFloat,
        amplitude: Double,
        isUpper: Bool
    ) -> (startY: CGFloat, endY: CGFloat) {
        let clamped = amplitude.isFinite ? min(1, max(0, amplitude)) : 0
        let capInset = barWidth / 2
        let effectiveMax = max(barWidth, maxAmp)
        let visualHeight = min(effectiveMax, max(barWidth, CGFloat(clamped) * effectiveMax))
        let strokeLength = max(0.1, visualHeight - barWidth)
        if isUpper {
            let startY = midY - gap - capInset
            return (startY, startY - strokeLength)
        } else {
            let startY = midY + gap + capInset
            return (startY, startY + strokeLength)
        }
    }

    public var body: some View {
        if let progress = replayProgress, let duration = durationSeconds, duration.isFinite, duration > 0, let onSeek {
            waveform.overlay { seekOverlay(duration: duration, onSeek: onSeek) }
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(Text(L("双轨回放位置")))
                .accessibilityValue(Text(verbatim: "\(clock(progress * duration)) / \(clock(duration))"))
                .accessibilityHint(Text(L("以 5 秒为步长调整；也可点击或拖动波形定位。")))
                .accessibilityAdjustableAction { direction in
                    switch direction {
                    case .increment: onSeek(min(duration, progress * duration + 5))
                    case .decrement: onSeek(max(0, progress * duration - 5))
                    @unknown default: break
                    }
                }
                .focusable()
                .focusEffectDisabled()
                .onKeyPress(.leftArrow) { onSeek(max(0, progress * duration - 5)); return .handled }
                .onKeyPress(.rightArrow) { onSeek(min(duration, progress * duration + 5)); return .handled }
        } else {
            waveform.accessibilityElement(children: .ignore)
                .accessibilityLabel(Text(replayProgress != nil ? L("双轨回放波形") : isPaused ? L("对话波形（已暂停）") : L("对话波形")))
        }
    }

    private var replayProgress: Double? {
        guard case .replay(let progress) = style else { return nil }
        return progress.isFinite ? min(1, max(0, progress)) : 0
    }

    private func seekOverlay(duration: Double, onSeek: @escaping (Double) -> Void) -> some View {
        GeometryReader { proxy in
            let width = proxy.size.width
            let height = proxy.size.height
            Color.clear.contentShape(Rectangle())
                .onContinuousHover { phase in
                    switch phase {
                    case .active(let point): hoverFraction = fraction(at: point.x, width: width)
                    case .ended: hoverFraction = nil
                    }
                }
                .gesture(DragGesture(minimumDistance: 0)
                    .updating($dragFraction) { value, preview, _ in preview = fraction(at: value.location.x, width: width) }
                    .onEnded { value in
                        guard width > 0 else { return }
                        onSeek(fraction(at: value.location.x, width: width) * duration)
                    })
                .overlay(alignment: .topLeading) {
                    if let preview = dragFraction ?? hoverFraction, width > 0 {
                        let x = CGFloat(preview) * width
                        ZStack {
                            Rectangle().fill(dragFraction == nil ? theme.ink2 : theme.jade)
                                .frame(width: 1, height: height)
                                .position(x: min(width - 0.5, max(0.5, x)), y: height / 2)
                            Text(verbatim: clock(preview * duration))
                                .font(.caption2.monospacedDigit()).foregroundStyle(theme.ink)
                                .padding(.horizontal, 6).padding(.vertical, 3)
                                .background(theme.raised, in: .capsule)
                                .overlay { Capsule().strokeBorder(theme.control, lineWidth: 0.5) }
                                .position(x: width < 52 ? width / 2 : min(width - 26, max(26, x)), y: 3)
                        }
                        .allowsHitTesting(false)
                    }
                }
        }
    }

    private func fraction(at x: CGFloat, width: CGFloat) -> Double {
        width > 0 ? Double(min(width, max(0, x)) / width) : 0
    }

    private func clock(_ seconds: Double) -> String {
        let whole = Int(exactly: seconds.rounded(.down)) ?? 0
        return String(format: "%02d:%02d", whole / 60, whole % 60)
    }

    private var waveform: some View {
        let youColor = theme.youWave
        let modelColor = theme.jadeWave
        let overlapColor = theme.overlap
        let axisColor = theme.line
        let tickColor = theme.cinnabar
        let replayProgress = replayProgress

        return Canvas { context, size in
            let midY = size.height / 2
            let isCompact: Bool = if case .compact = style { true } else { false }
            let gap: CGFloat = isCompact ? 1.5 : 2.5
            let maxAmp = max(3, midY - gap - (isCompact ? 2 : 5))
            let isStage: Bool = if case .stage = style { true } else { false }
            let barWidth: CGFloat = isCompact ? 2.5 : isStage ? 4 : 3
            let liveStep: CGFloat = isCompact ? 4.5 : isStage ? 7 : 5
            let count = max(1, Int(floor(size.width / liveStep)))
            let visible = replayProgress == nil ? samples.suffix(count) : replayBars(fitting: count)[...]
            let step = replayProgress == nil ? liveStep : size.width / CGFloat(max(1, visible.count))
            let xOffset = replayProgress == nil ? max(0, size.width - CGFloat(visible.count) * step) : 0

            var axis = Path()
            axis.move(to: CGPoint(x: 0, y: midY))
            axis.addLine(to: CGPoint(x: size.width, y: midY))
            context.stroke(axis, with: .color(axisColor), lineWidth: 0.75)

            var overlapPlayed = Path(), overlapUnplayed = Path()
            var ticksPlayed = Path(), ticksUnplayed = Path()
            var upperPlayed = Path(), upperUnplayed = Path()
            var lowerPlayed = Path(), lowerUnplayed = Path()

            for (index, sample) in visible.enumerated() {
                let x = xOffset + CGFloat(index) * step + step / 2
                let isPlayed = replayProgress.map { Double(index) + 0.5 <= Double(visible.count) * $0 } ?? true

                if sample.overlap {
                    let rect = CGRect(x: x - step / 2, y: 1, width: step, height: size.height - 2)
                    if isPlayed { overlapPlayed.addRect(rect) } else { overlapUnplayed.addRect(rect) }
                }

                if sample.frameTick && !isCompact {
                    let top = CGPoint(x: x, y: 1)
                    let bottom = CGPoint(x: x, y: 4.5)
                    if isPlayed {
                        ticksPlayed.move(to: top); ticksPlayed.addLine(to: bottom)
                    } else {
                        ticksUnplayed.move(to: top); ticksUnplayed.addLine(to: bottom)
                    }
                }

                let upper = Self.barStrokeEndpoints(
                    midY: midY,
                    gap: gap,
                    maxAmp: maxAmp,
                    barWidth: barWidth,
                    amplitude: sample.you,
                    isUpper: true
                )
                let upperStart = CGPoint(x: x, y: upper.startY)
                let upperEnd = CGPoint(x: x, y: upper.endY)
                if isPlayed {
                    upperPlayed.move(to: upperStart); upperPlayed.addLine(to: upperEnd)
                } else {
                    upperUnplayed.move(to: upperStart); upperUnplayed.addLine(to: upperEnd)
                }

                let lower = Self.barStrokeEndpoints(
                    midY: midY,
                    gap: gap,
                    maxAmp: maxAmp,
                    barWidth: barWidth,
                    amplitude: sample.model,
                    isUpper: false
                )
                let lowerStart = CGPoint(x: x, y: lower.startY)
                let lowerEnd = CGPoint(x: x, y: lower.endY)
                if isPlayed {
                    lowerPlayed.move(to: lowerStart); lowerPlayed.addLine(to: lowerEnd)
                } else {
                    lowerUnplayed.move(to: lowerStart); lowerUnplayed.addLine(to: lowerEnd)
                }
            }

            if !overlapPlayed.isEmpty { context.fill(overlapPlayed, with: .color(overlapColor)) }
            if !overlapUnplayed.isEmpty { context.fill(overlapUnplayed, with: .color(overlapColor.opacity(0.34))) }
            if !ticksPlayed.isEmpty { context.stroke(ticksPlayed, with: .color(tickColor.opacity(0.75)), lineWidth: 1.5) }
            if !ticksUnplayed.isEmpty { context.stroke(ticksUnplayed, with: .color(tickColor.opacity(0.255)), lineWidth: 1.5) }
            let barStyle = StrokeStyle(lineWidth: barWidth, lineCap: .round)
            if !upperPlayed.isEmpty { context.stroke(upperPlayed, with: .color(youColor), style: barStyle) }
            if !upperUnplayed.isEmpty { context.stroke(upperUnplayed, with: .color(youColor.opacity(0.34)), style: barStyle) }
            if !lowerPlayed.isEmpty { context.stroke(lowerPlayed, with: .color(modelColor), style: barStyle) }
            if !lowerUnplayed.isEmpty { context.stroke(lowerUnplayed, with: .color(modelColor.opacity(0.34)), style: barStyle) }

            if let replayProgress, size.width >= 2 {
                let cursorX = min(size.width - 1, max(1, size.width * replayProgress))
                var playhead = Path()
                playhead.move(to: CGPoint(x: cursorX, y: 0))
                playhead.addLine(to: CGPoint(x: cursorX, y: size.height))
                context.stroke(playhead, with: .color(modelColor), lineWidth: 1.5)
            }
        }
        .frame(height: defaultHeight)
        .opacity(isPaused ? 0.45 : 1.0)
    }

    private func replayBars(fitting count: Int) -> [WaveBarSample] {
        guard samples.count > count else { return samples }
        return (0..<count).map { index in
            let bin = samples[(index * samples.count / count)..<((index + 1) * samples.count / count)]
            return WaveBarSample(you: bin.map(\.you).max() ?? 0, model: bin.map(\.model).max() ?? 0,
                                 overlap: bin.contains { $0.overlap }, frameTick: bin.contains { $0.frameTick })
        }
    }
}
