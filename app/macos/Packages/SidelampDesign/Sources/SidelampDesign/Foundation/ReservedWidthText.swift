import SwiftUI

/// One line of status text whose ideal width is the widest of `candidates`, not of the current string.
///
/// Use it for labels that change with runtime state inside content-sized containers (the companion HUD, toolbars):
/// the container keeps its width while the label cycles through its vocabulary, and a string longer than every
/// candidate truncates instead of widening the container. Inherits font and foreground style from the environment.
public struct ReservedWidthText: View {
    private let text: String
    private let candidates: [String]

    public init(_ text: String, reserving candidates: [String]) {
        self.text = text
        var seen = Set<String>()
        self.candidates = candidates.filter { seen.insert($0).inserted }
    }

    public var body: some View {
        ReservedWidthLayout {
            Text(text)
                .lineLimit(1)
                .truncationMode(.tail)
            ForEach(candidates, id: \.self) { candidate in
                Text(candidate)
                    .lineLimit(1)
                    .hidden()
                    .accessibilityHidden(true)
            }
        }
    }
}

/// First subview is shown; the remaining (hidden) subviews only contribute their ideal widths.
private struct ReservedWidthLayout: Layout {
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let content = subviews.first else { return .zero }
        let width = resolvedWidth(proposal, subviews)
        let height = content.sizeThatFits(ProposedViewSize(width: width, height: nil)).height
        return CGSize(width: width, height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let childProposal = ProposedViewSize(width: bounds.width, height: bounds.height)
        for subview in subviews {
            subview.place(at: CGPoint(x: bounds.minX, y: bounds.midY), anchor: .leading, proposal: childProposal)
        }
    }

    private func resolvedWidth(_ proposal: ProposedViewSize, _ subviews: Subviews) -> CGFloat {
        let reservations = subviews.dropFirst()
        let reserved = reservations.isEmpty
            ? subviews[0].sizeThatFits(.unspecified).width
            : reservations.map { $0.sizeThatFits(.unspecified).width }.max() ?? 0
        guard let proposed = proposal.width, proposed.isFinite else { return reserved.rounded(.up) }
        return min(reserved.rounded(.up), max(proposed, 0))
    }
}
