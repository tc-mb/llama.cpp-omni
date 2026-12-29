import LComniCore
import SwiftUI

/// The chat tab. The bar carries the product name, never the conversation title: the title only
/// shows up in the history drawer, which is how the DeepSeek app does it.
///
/// There is no per-conversation settings panel. Renaming, exporting and deleting live in the
/// drawer's context menu; everything else belongs to 设置, behind the gear.
struct ChatView: View {
    @Environment(AppModel.self) private var model
    /// Opens the history drawer. There are no tabs, so this is the only way back to old chats.
    let onOpenHistory: () -> Void
    let onOpenSettings: () -> Void
    /// While the drawer is out its handle replaces the bar's leading button, and the trailing group
    /// is dropped: the strip beside the panel is kept empty so the handle reads as a drawer pull.
    var drawerOpen: Bool = false
    @State private var composerHeight: CGFloat = 0
    /// Owned here rather than in the composer, because closing the tray by tapping the conversation
    /// has to reach a view the composer is not an ancestor of.
    @State private var showsTray = ProcessInfo.processInfo.arguments.contains("-open-tray")

    var body: some View {
        Group {
            if model.current.isBlank {
                EmptyConversationView()
            } else {
                ThreadView()
            }
        }
        // A tap on the conversation puts the tray away. A gesture, not a transparent layer on top:
        // a full-screen catcher would also swallow the drags that scroll the thread, so the list
        // would stop dead for as long as the tray was open. A tap alongside the scroll pan is fine —
        // they are different recognizers, and only the pan is a drag. Attached only while the tray
        // is out, so a closed tray adds nothing at all to the messages' own taps.
        .modifier(TrayDismissTap(isActive: showsTray) {
            withAnimation(.snappy(duration: 0.2)) { showsTray = false }
        })
        .safeAreaBar(edge: .bottom) {
            ComposerArea(showsTray: $showsTray).onGeometryChange(for: CGFloat.self, of: \.size.height) { composerHeight = $0 }
        }
        // Outside the bar, because a view hanging out of it shows but takes no taps. The height clears a banner of any size.
        .overlay(alignment: .bottom) { ToastView(bottomInset: composerHeight + 8) }
        .navigationBarTitleDisplayMode(.inline)
        .toolbar { toolbar }
    }

    @ToolbarContentBuilder
    private var toolbar: some ToolbarContent {
        // History on the left. The model lives in settings, not in the bar. While the drawer is
        // out, the handle in the overlay takes over from exactly this spot.
        ToolbarItem(placement: .topBarLeading) {
            if !drawerOpen {
                Button("历史", systemImage: "line.3.horizontal", action: onOpenHistory)
                    .foregroundStyle(.secondary)
                    .accessibilityHint("打开历史对话")
            }
        }

        // The name of the app belongs in the middle, not the conversation title.
        ToolbarItem(placement: .principal) {
            HStack(spacing: 6) {
                BrandMark().frame(width: 20, height: 20)
                Text("LComni")
                    .font(.headline)
            }
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.isHeader)
        }

        ToolbarItemGroup(placement: .topBarTrailing) {
            if !drawerOpen {
                Button("设置", systemImage: "gearshape", action: onOpenSettings)
                    .foregroundStyle(.secondary)
                    .accessibilityHint("打开设置")
                Button("新对话", systemImage: "square.and.pencil") { model.newConversation() }
            }
        }
    }
}

/// The empty chat: the mark, one line, and nothing to tap. Examples were promised as shortcuts but
/// only ever guessed at what the user meant, so the composer carries the invitation instead.
struct EmptyConversationView: View {
    var body: some View {
        GeometryReader { proxy in
            ScrollView {
                VStack(spacing: 16) {
                    Spacer(minLength: 0)

                    BrandMark().frame(width: 56, height: 56)

                    VStack(spacing: 8) {
                        Text("想聊点什么？")
                            .font(.title2.bold())
                        Text("打字，或者把图片和文档给它看。")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }

                    Spacer(minLength: 0)
                }
                .multilineTextAlignment(.center)
                .padding(.horizontal, 24)
                .padding(.vertical, 24)
                .frame(maxWidth: .infinity)
                // A minimum, not a fixed height: when the space is short the content has to scroll
                // instead of sliding under the composer.
                .frame(minHeight: proxy.size.height)
            }
            .scrollDismissesKeyboard(.interactively)
        }
    }
}

#Preview("空白对话") {
    NavigationStack { ChatView(onOpenHistory: {}, onOpenSettings: {}) }
        .environment(PreviewData.model())
}

/// Tap-to-dismiss for the attachment tray, added only while the tray is open.
private struct TrayDismissTap: ViewModifier {
    let isActive: Bool
    let dismiss: () -> Void

    func body(content: Content) -> some View {
        if isActive {
            content.onTapGesture(perform: dismiss)
        } else {
            content
        }
    }
}
