import LComniCore
import SwiftUI

/// Phone layout, following the DeepSeek app: one chat, a bar with the brand in the middle, and the
/// history in a drawer that comes out from the left when the hamburger is tapped.
///
/// The drawer does not slide in as a slab. Its leading edge stays flush with the screen edge and the
/// panel is *revealed* to the right of it: the header — hamburger, brand — is in place from the first
/// frame and the panel unfolds behind it. A sliding slab would hold its own contents off-screen, so
/// the button would only fly in on the last frames and read as a separate thing.
///
/// There are no bottom tabs. Settings is reached from the gear in the bar.
struct MainView: View {
    @Environment(AppModel.self) private var model
    @State private var showsHistory: Bool
    /// 0 is fully tucked into the left edge, 1 is fully out. Drives the reveal and the scrim.
    @State private var reveal: CGFloat
    /// Follows the finger while the drawer is being dragged back.
    @State private var drag: CGFloat = 0
    @State private var path: [SettingsPage] = []

    /// `-open-history` starts with the drawer out, so the layout can be checked without tapping.
    init() {
        let open = ProcessInfo.processInfo.arguments.contains("-open-history")
        _showsHistory = State(initialValue: open)
        _reveal = State(initialValue: open ? 1 : 0)
    }

    var body: some View {
        NavigationStack(path: $path) {
            ChatView(
                onOpenHistory: open,
                onOpenSettings: { model.settingsRoute = .index },
                drawerOpen: showsHistory
            )
            .id(model.currentID)
            .navigationDestination(for: SettingsPage.self) { page in
                SettingsDestination(page: page)
                    .navigationBarTitleDisplayMode(.inline)
            }
        }
        .overlay {
            // The drawer covers everything, bar included, so it reads as one panel rather than a
            // column squeezed beside the chat.
            GeometryReader { proxy in
                // 86% of the screen, capped so the drawer never spans an iPad or a wide Catalyst
                // window. Measured from the overlay rather than `UIScreen.main`, which iOS 26
                // deprecated for exactly this reason.
                let width = min(320, proxy.size.width * 0.86)

                ZStack(alignment: .topLeading) {
                    Color.black
                        .opacity(0.36 * reveal)
                        .ignoresSafeArea()
                        .onTapGesture { close() }
                        .allowsHitTesting(showsHistory)
                        .accessibilityLabel("关闭历史")
                        .accessibilityAddTraits(.isButton)
                        .accessibilityHidden(!showsHistory)

                    drawer(width: width)
                        .offset(x: drag)

                    // The toggle rides the panel's trailing edge and is never part of the panel:
                    // it stays out over the chat, which is where it belongs, and travels right
                    // with the drawer as it opens. Fully closed it sits exactly on the chat bar's
                    // leading slot, so the bar's own copy can hand off without a jump.
                    if showsHistory {
                        handle
                            .offset(x: width * reveal + drag)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            }
            .ignoresSafeArea()
        }
        .onAppear {
            takeRoute()
            #if DEBUG
            // `-demo-drawer` opens and closes on its own, so the motion can be recorded headlessly.
            if ProcessInfo.processInfo.arguments.contains("-demo-drawer") {
                Task {
                    try? await Task.sleep(for: .milliseconds(1500))
                    open()
                    try? await Task.sleep(for: .milliseconds(1800))
                    close()
                }
            }
            #endif
        }
        .onChange(of: model.settingsRoute) { _, _ in takeRoute() }
        .onChange(of: showsHistory) { _, open in
            // Nothing behind the drawer should be reachable by VoiceOver while it is out.
            if open { drag = 0 }
        }
    }

    /// The drawer's toggle, riding the panel's trailing edge.
    ///
    /// It is outside the panel on purpose — a drawer's pull belongs on the outside — so it travels
    /// with the panel but always sits over the chat. Fully closed it lands exactly on the chat bar's
    /// leading button slot, so `ChatView` can drop its own copy at that moment with no jump.
    private var handle: some View {
        Button { close() } label: {
            Image(systemName: "line.3.horizontal")
                .font(.system(size: 22, weight: .regular))
                .foregroundStyle(.secondary)
                .frame(width: DrawerChrome.toggleSize, height: DrawerChrome.toggleSize)
                .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .accessibilityLabel("关闭历史")
        .accessibilityHint("收起历史对话")
        .padding(.leading, DrawerChrome.leading)
        .padding(.top, DrawerChrome.toggleTop)
    }

    /// The silhouette and the revealed content, as one piece that grows from the left edge.
    private func drawer(width: CGFloat) -> some View {
        ZStack(alignment: .topLeading) {
            // Fills as the panel unfolds, so the shadow rides the moving edge.
            UnevenRoundedRectangle(
                topLeadingRadius: 0,
                bottomLeadingRadius: 0,
                bottomTrailingRadius: 18,
                topTrailingRadius: 18
            )
            .fill(.background)
            .frame(width: max(0, width * reveal))
            .shadow(color: .black.opacity(0.22 * min(1, reveal * 2)), radius: 22, x: 8)

            HistoryDrawer(
                width: width,
                open: { id in
                    model.select(id)
                    close()
                },
                onClose: { close() }
            )
            // A fresh drawer each time it opens: the search field, the selection and the scroll
            // position should not survive a close.
            .id(showsHistory)
            // Laid out at full width, so nothing reflows while the panel unfolds, then cut to fit.
            .frame(width: width, alignment: .leading)
            .mask(alignment: .topLeading) {
                Rectangle().frame(width: max(0, width * reveal))
            }
        }
        .frame(width: width, alignment: .topLeading)
        .allowsHitTesting(showsHistory)
        .accessibilityHidden(!showsHistory)
    }

    /// Requests from anywhere (a banner, a model error, the gear, the drawer footer) push a
    /// settings page. `.index` is the list itself, not "go back".
    private func takeRoute() {
        guard let page = model.settingsRoute else { return }
        path = [page]
        model.settingsRoute = nil
    }

    private var drawerDuration: TimeInterval {
        #if DEBUG
        // `-slow-anim` stretches the motion so single frames can be inspected.
        return ProcessInfo.processInfo.arguments.contains("-slow-anim") ? 2.0 : 0.26
        #else
        return 0.26
        #endif
    }

    private var drawerAnimation: Animation {
        .snappy(duration: drawerDuration)
    }

    private func open() {
        showsHistory = true
        withAnimation(drawerAnimation) { reveal = 1 }
    }

    private func close() {
        withAnimation(drawerAnimation) { reveal = 0 }
        Task {
            // Only unmount once the panel is actually tucked away, and not if it was reopened.
            try? await Task.sleep(for: .seconds(drawerDuration + 0.1))
            if reveal == 0 { showsHistory = false }
        }
    }
}

#Preview {
    RootView().environment(PreviewData.model())
}
