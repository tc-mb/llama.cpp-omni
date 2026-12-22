import SwiftUI

/// Capsule menu in the secondary-pill style, so every pill-shaped menu shows its arrow the same way.
///
/// The custom pill style draws no menu indicator, so the plain form puts the chevron inside the label. The split form
/// (`primaryAction`) runs the action from the pill and opens the menu from an adjoining chevron button;
/// `Menu(primaryAction:)` would lose its arrow under the custom style.
public struct SidelampPillMenu<Label: View, Content: View>: View {
    private let content: Content
    private let label: Label
    private let split: Split?
    private let highlighted: Bool

    private struct Split {
        let action: () -> Void
        let menuTitle: Text
        let menuHelp: Text?
        let menuValue: Text?
    }

    /// A pill that opens `content`; the chevron follows the label. `highlighted` marks an on state (sharing, a mode).
    public init(highlighted: Bool = false, @ViewBuilder content: () -> Content, @ViewBuilder label: () -> Label) {
        self.content = content()
        self.label = label()
        self.split = nil
        self.highlighted = highlighted
    }

    /// A split pill: `label` runs `primaryAction`, the chevron button (read as `menuTitle`) opens `content`.
    public init(
        menuTitle: Text,
        menuHelp: Text? = nil,
        menuValue: Text? = nil,
        @ViewBuilder content: () -> Content,
        @ViewBuilder label: () -> Label,
        primaryAction: @escaping () -> Void
    ) {
        self.content = content()
        self.label = label()
        self.split = Split(action: primaryAction, menuTitle: menuTitle, menuHelp: menuHelp, menuValue: menuValue)
        self.highlighted = false
    }

    public var body: some View {
        if let split {
            HStack(spacing: 2) {
                Button(action: split.action) { label }
                    .sidelampSecondaryPill()
                // The chevron is this menu's only content: hiding it would drop the menu from accessibility.
                Menu { content } label: { chevronImage }
                    .menuStyle(.button)
                    .menuIndicator(.hidden)
                    .sidelampIconButton()
                    .controlSize(.small)
                    .accessibilityLabel(split.menuTitle)
                    .accessibilityValue(split.menuValue ?? Text(verbatim: ""))
                    .help(split.menuHelp ?? split.menuTitle)
            }
            .fixedSize()
        } else {
            Menu {
                content
            } label: {
                HStack(spacing: 4) {
                    label
                    chevron
                }
            }
            .menuStyle(.button)
            .menuIndicator(.hidden)
            .sidelampSecondaryPill(highlighted: highlighted)
            .fixedSize()
        }
    }

    private var chevronImage: some View {
        Image(systemName: "chevron.down")
            .font(.caption2.weight(.semibold))
            .foregroundStyle(.secondary)
    }

    private var chevron: some View {
        chevronImage.accessibilityHidden(true)
    }
}
