import CoreGraphics
import SwiftUI

/// Preferred layout metrics for macOS LComni surfaces (caps and preferred wrap widths, not rigid fixed frames).
public struct LComniMetrics: Sendable {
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

    public static let desktopDefault = LComniMetrics()
}

extension EnvironmentValues {
    @Entry public var lcomniMetrics = LComniMetrics.desktopDefault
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
    public func lcomniHoverHighlight(cornerRadius: CGFloat = 8) -> some View {
        modifier(HoverHighlightModifier(cornerRadius: cornerRadius))
    }

    /// A quiet text action that keeps native Button semantics without the system link tint.
    public func lcomniTextAction(_ color: Color) -> some View {
        buttonStyle(.plain).foregroundStyle(color)
            .padding(.horizontal, 4).padding(.vertical, 2).lcomniHoverHighlight(cornerRadius: 5)
    }
}
