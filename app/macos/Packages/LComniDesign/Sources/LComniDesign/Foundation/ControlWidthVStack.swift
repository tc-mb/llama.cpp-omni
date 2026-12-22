import SwiftUI

private struct DrivesStackWidthKey: LayoutValueKey { static let defaultValue = false }

extension View {
    /// Lets this child's ideal (unwrapped) width set the width of the enclosing `ControlWidthVStack`.
    public func drivesStackWidth() -> some View { layoutValue(key: DrivesStackWidthKey.self, value: true) }
}

/// Leading-aligned vertical stack that, when no width is proposed, takes the widest `drivesStackWidth()` child's
/// ideal width (all children if none is marked) and lays every child out at that width: control rows never wrap
/// or clip, and free text (subtitles, notices) wraps to the controls instead of to a hard-coded panel width.
public struct ControlWidthVStack: Layout {
    public var spacing: CGFloat
    public init(spacing: CGFloat = 8) { self.spacing = spacing }

    public func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = resolvedWidth(proposal, subviews)
        let heights = subviews.map { $0.sizeThatFits(ProposedViewSize(width: width, height: nil)).height }
        let visible = heights.filter { $0 > 0 }
        return CGSize(width: width, height: visible.reduce(0, +) + spacing * CGFloat(max(visible.count - 1, 0)))
    }

    public func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var y = bounds.minY
        for subview in subviews {
            let height = subview.sizeThatFits(ProposedViewSize(width: bounds.width, height: nil)).height
            subview.place(at: CGPoint(x: bounds.minX, y: y), anchor: .topLeading,
                          proposal: ProposedViewSize(width: bounds.width, height: height))
            if height > 0 { y += height + spacing }
        }
    }

    private func resolvedWidth(_ proposal: ProposedViewSize, _ subviews: Subviews) -> CGFloat {
        if let width = proposal.width, width.isFinite { return width }
        let drivers = subviews.filter { $0[DrivesStackWidthKey.self] }
        let candidates = drivers.isEmpty ? Array(subviews) : drivers
        return (candidates.map { $0.sizeThatFits(.unspecified).width }.max() ?? 0).rounded(.up)
    }
}
