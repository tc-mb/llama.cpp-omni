import CoreGraphics
import SwiftUI

/// Preferred layout metrics for macOS Sidelamp surfaces (caps and preferred wrap widths, not rigid fixed frames).
public struct SidelampMetrics: Sendable {
    public var readingMaxWidth: CGFloat
    public var dialogIdealWidth: CGFloat
    public var cardCornerRadius: CGFloat

    public init(
        readingMaxWidth: CGFloat = 760,
        dialogIdealWidth: CGFloat = 540,
        cardCornerRadius: CGFloat = 10
    ) {
        self.readingMaxWidth = readingMaxWidth
        self.dialogIdealWidth = dialogIdealWidth
        self.cardCornerRadius = cardCornerRadius
    }

    public static let desktopDefault = SidelampMetrics()
}

extension EnvironmentValues {
    @Entry public var sidelampMetrics = SidelampMetrics.desktopDefault
}

private struct HoverHighlightModifier: ViewModifier {
    @State private var isHovered = false
    let cornerRadius: CGFloat

    func body(content: Content) -> some View {
        content
            .background {
                if isHovered {
                    RoundedRectangle(cornerRadius: cornerRadius).fill(.fill.quaternary)
                }
            }
            .onHover { isHovered = $0 }
    }
}

extension View {
    public func sidelampHoverHighlight(cornerRadius: CGFloat = 8) -> some View {
        modifier(HoverHighlightModifier(cornerRadius: cornerRadius))
    }

    /// A quiet text action that keeps native Button semantics without the system link tint.
    public func sidelampTextAction(_ color: Color) -> some View {
        buttonStyle(.plain).foregroundStyle(color)
            .padding(.horizontal, 4).padding(.vertical, 2).sidelampHoverHighlight(cornerRadius: 5)
    }
}
