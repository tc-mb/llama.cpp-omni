import AppKit
import Foundation
import SwiftUI

public enum AppAppearance: String, CaseIterable, Identifiable, Codable, Sendable {
    case system, light, dark
    public var id: String { rawValue }

    public var localizedLabel: LocalizedStringResource {
        switch self {
        case .system: L("跟随系统")
        case .light: L("浅色")
        case .dark: L("深色")
        }
    }

    public var label: String {
        switch self {
        case .system: "跟随系统"
        case .light: "浅色"
        case .dark: "深色"
        }
    }

    public var nsAppearance: NSAppearance? {
        switch self {
        case .system: nil
        case .light: NSAppearance(named: .aqua)
        case .dark: NSAppearance(named: .darkAqua)
        }
    }
}

/// Orthogonal "3 Surfaces × 4 Model Accents" palette read from synced Asset Catalog.
/// Model colors (`jade` / `jadeFill`) stay decoupled from system `.tint` so L1 cinnabar never collides.
public struct SidelampThemePalette: Sendable, Equatable {
    public static func == (lhs: SidelampThemePalette, rhs: SidelampThemePalette) -> Bool {
        lhs.surfaceTheme.id == rhs.surfaceTheme.id && lhs.modelAccent.id == rhs.modelAccent.id
    }

    private struct CacheKey: Hashable {
        let surfaceID: String
        let accentID: String
    }

    private static let cachedPalettes: [CacheKey: SidelampThemePalette] = {
        var map: [CacheKey: SidelampThemePalette] = [:]
        for surface in SurfaceCatalog.all {
            for accent in ModelAccentCatalog.all {
                map[CacheKey(surfaceID: surface.id, accentID: accent.id)] = SidelampThemePalette(
                    surfaceTheme: surface,
                    modelAccent: accent
                )
            }
        }
        return map
    }()

    public static func palette(surfaceID: String?, accentID: String?) -> SidelampThemePalette {
        let resolvedSurface = SurfaceCatalog.resolve(surfaceID)
        let resolvedAccent = ModelAccentCatalog.resolve(accentID)
        return cachedPalettes[CacheKey(surfaceID: resolvedSurface.id, accentID: resolvedAccent.id)]
            ?? SidelampThemePalette(surfaceTheme: resolvedSurface, modelAccent: resolvedAccent)
    }

    public let surfaceTheme: SurfaceTheme
    public let modelAccent: ModelAccent
    public let chrome, surface, raised, sunken: Color
    public let line, line2, control: Color
    public let ink, ink2, ink3, youWave: Color
    public let userBubble: Color
    public let jade, jadeFill, jadeWave, jadeSoft, onJade: Color
    public let cinnabar, cinnabarFill, cinnabarSoft, onCinnabar, amber, amberSoft, overlap: Color
    public let chartBlue, chartViolet, chartSage, chartSlate: Color

    public var usesThemePaper: Bool { surfaceTheme.surfaces == .theme }

    public init(surfaceTheme: SurfaceTheme, modelAccent: ModelAccent) {
        func surfaceColor(_ role: SurfaceRole) -> Color { Color(surfaceTheme.assetName(role), bundle: .module) }
        func accentColor(_ role: AccentRole) -> Color { Color(modelAccent.assetName(role), bundle: .module) }
        func signal(_ name: String) -> Color { Color(name, bundle: .module) }

        self.surfaceTheme = surfaceTheme
        self.modelAccent = modelAccent
        chrome = surfaceColor(.chrome)
        surface = surfaceColor(.surface)
        raised = surfaceColor(.raised)
        sunken = surfaceColor(.sunken)
        line = surfaceColor(.line)
        line2 = surfaceColor(.line2)
        control = surfaceColor(.control)
        ink = surfaceColor(.ink)
        ink2 = surfaceColor(.ink2)
        ink3 = surfaceColor(.ink3)
        youWave = surfaceColor(.youWave)
        userBubble = surfaceColor(.userBubble)

        jade = accentColor(.jade)
        jadeFill = accentColor(.jadeFill)
        jadeWave = accentColor(.jadeWave)
        jadeSoft = accentColor(.jadeSoft)
        onJade = accentColor(.onJade)

        cinnabar = signal("Cinnabar")
        cinnabarFill = signal("CinnabarFill")
        cinnabarSoft = signal("CinnabarSoft")
        onCinnabar = signal("OnCinnabar")
        amber = signal("Amber")
        amberSoft = signal("AmberSoft")
        overlap = signal("Overlap")
        chartBlue = signal("ChartBlue")
        chartViolet = signal("ChartViolet")
        chartSage = signal("ChartSage")
        chartSlate = signal("ChartSlate")
    }
}

extension EnvironmentValues {
    @Entry public var sidelampTheme = SidelampThemePalette.palette(surfaceID: nil, accentID: nil)
}

private struct ThemeModifier: ViewModifier {
    let surfaceID: String
    let accentID: String
    let appearance: AppAppearance

    private var scheme: ColorScheme? {
        switch appearance {
        case .system: nil
        case .light: .light
        case .dark: .dark
        }
    }

    func body(content: Content) -> some View {
        let palette = SidelampThemePalette.palette(surfaceID: surfaceID, accentID: accentID)
        content
            .environment(\.sidelampTheme, palette)
            .preferredColorScheme(scheme)
    }
}

private struct PaperBackground: ViewModifier {
    @Environment(\.sidelampTheme) private var theme

    func body(content: Content) -> some View {
        content.background {
            if theme.usesThemePaper {
                theme.surface.ignoresSafeArea()
            } else {
                Color(nsColor: .textBackgroundColor).ignoresSafeArea()
            }
        }
    }
}

private func pillMetrics(for controlSize: ControlSize) -> (height: CGFloat, horizontalPadding: CGFloat, font: Font) {
    switch controlSize {
    case .mini: (18, 8, .caption2.weight(.medium))
    case .small: (22, 10, .caption.weight(.medium))
    case .large: (32, 16, .callout.weight(.semibold))
    case .extraLarge: (36, 18, .body.weight(.semibold))
    default: (26, 12, .callout.weight(.medium))
    }
}

/// Control-size-aligned prominent capsule button using dedicated saturated solid fill (`jadeFill` / `cinnabarFill`)
/// paired with crisp white text so active and inactive macOS windows stay visually consistent with native `.bordered`.
private struct ProminentPillButtonStyle: ButtonStyle {
    let fills: Color?
    let labelColor: Color?

    func makeBody(configuration: Configuration) -> some View {
        ProminentPillBody(configuration: configuration, fills: fills, labelColor: labelColor)
    }
}

private struct ProminentPillBody: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.controlSize) private var controlSize
    @Environment(\.displayScale) private var displayScale
    let configuration: ButtonStyleConfiguration
    let fills: Color?
    let labelColor: Color?

    var body: some View {
        let metrics = pillMetrics(for: controlSize)
        let bg = isEnabled ? (fills ?? theme.jadeFill) : theme.raised
        let fg = isEnabled ? (labelColor ?? theme.onJade) : theme.ink3
        configuration.label
            .font(metrics.font)
            .lineLimit(1)
            .foregroundStyle(fg)
            .padding(.horizontal, metrics.horizontalPadding)
            .frame(minHeight: metrics.height)
            .background(bg.opacity(configuration.isPressed ? 0.84 : 1.0), in: .capsule)
            .overlay {
                if !isEnabled {
                    Capsule()
                        .strokeBorder(theme.line, lineWidth: 1 / max(displayScale, 1))
                        .allowsHitTesting(false)
                }
            }
            .contentShape(.capsule)
            .fixedSize(horizontal: true, vertical: false)
    }
}

/// Control-size-aligned quiet secondary capsule button matching `ProminentPillButtonStyle` heights.
private struct SecondaryPillButtonStyle: ButtonStyle {
    let highlighted: Bool

    func makeBody(configuration: Configuration) -> some View {
        SecondaryPillBody(configuration: configuration, highlighted: highlighted)
    }
}

/// `isEnabled` is only reliable when read from a View inside the style's body, not from the style itself.
private struct SecondaryPillBody: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.controlSize) private var controlSize
    @Environment(\.displayScale) private var displayScale
    let configuration: ButtonStyleConfiguration
    let highlighted: Bool

    var body: some View {
        let metrics = pillMetrics(for: controlSize)
        let bg = highlighted ? theme.jadeSoft : Color.primary.opacity(configuration.isPressed ? 0.12 : 0.06)
        let fg = !isEnabled ? theme.ink3 : (highlighted ? theme.jade : theme.ink)
        configuration.label
            .font(metrics.font)
            .lineLimit(1)
            .foregroundStyle(fg)
            .padding(.horizontal, metrics.horizontalPadding)
            .frame(minHeight: metrics.height)
            .background(bg, in: .capsule)
            .opacity(isEnabled ? 1 : 0.7)
            .overlay {
                Capsule()
                    .strokeBorder(highlighted ? theme.jade.opacity(0.35) : theme.line.opacity(0.8),
                                  lineWidth: 1 / max(displayScale, 1))
                    .allowsHitTesting(false)
            }
            .contentShape(.capsule)
            .fixedSize(horizontal: true, vertical: false)
    }
}

extension View {
    public func sidelampTheme(
        surfaceID: String,
        accentID: String,
        appearance: AppAppearance
    ) -> some View {
        modifier(ThemeModifier(surfaceID: surfaceID, accentID: accentID, appearance: appearance))
    }

    public func sidelampPaperBackground() -> some View {
        modifier(PaperBackground())
    }

    public func sidelampProminentPill(background: Color? = nil, foreground: Color? = nil) -> some View {
        buttonStyle(ProminentPillButtonStyle(fills: background, labelColor: foreground))
    }

    /// Solid ink capsule for ending a call or listening: a weighty action, but not a danger, so never cinnabar,
    /// which stays reserved for real capture (`L1`).
    public func sidelampEndPill() -> some View {
        modifier(EndPillModifier())
    }

    public func sidelampSecondaryPill(highlighted: Bool = false) -> some View {
        buttonStyle(SecondaryPillButtonStyle(highlighted: highlighted))
    }

    /// Control-size-matched circular icon button; pair with `Button("Title", systemImage:)` so VoiceOver keeps the title.
    public func sidelampIconButton() -> some View {
        buttonStyle(IconButtonStyle())
    }
}

private struct IconButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View { IconButtonBody(configuration: configuration) }
}

private struct IconButtonBody: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.controlSize) private var controlSize
    @State private var isHovered = false
    let configuration: ButtonStyleConfiguration

    var body: some View {
        let metrics = pillMetrics(for: controlSize)
        configuration.label
            .labelStyle(.iconOnly)
            .font(metrics.font)
            .foregroundStyle(isEnabled ? theme.ink2 : theme.ink3)
            .frame(width: metrics.height, height: metrics.height)
            .background {
                Circle()
                    .fill(.fill.quaternary)
                    .opacity(configuration.isPressed ? 1 : (isHovered && isEnabled ? 0.8 : 0))
            }
            .contentShape(.circle)
            .onHover { isHovered = $0 }
    }
}

private struct EndPillModifier: ViewModifier {
    @Environment(\.sidelampTheme) private var theme

    func body(content: Content) -> some View {
        content.sidelampProminentPill(background: theme.ink, foreground: theme.surface)
    }
}
