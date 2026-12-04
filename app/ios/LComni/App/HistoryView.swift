import LComniCore
import SwiftUI

/// The panel that comes out from the left. It runs the full height of the screen.
///
/// The toggle is not in this panel. It rides the panel's trailing edge, outside it, in `MainView` —
/// a drawer's handle belongs on the outside. So the panel opens straight into the search field:
/// this is a list of records, and a brand line above it only ever ate the first row of the list.
///
/// Structure: search field; pinned chats, then the rest by day. In selection mode rows get
/// checkmarks and the footer offers 置顶 / 删除.

/// Geometry shared by the panel and the handle that rides its edge.
enum DrawerChrome {
    /// The status bar height, read from the window.
    ///
    /// Both the panel and the handle are drawn in an overlay that ignores the safe area, which also
    /// zeroes SwiftUI's own inset by the time they are laid out. Reading the window is the one place
    /// the real number is still available.
    static var statusBarInset: CGFloat {
        let scene = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first
        return scene?.windows.first { $0.isKeyWindow }?.safeAreaInsets.top ?? 0
    }

    /// The chat bar's leading button slot, measured off a screenshot: a 44pt touch target inset 16
    /// from the edge, which puts its centre at (38, statusBarInset + 22). The handle must land on
    /// exactly these numbers, or the hand-off from the bar's own button shows as a jump.
    static let leading: CGFloat = 16
    static let toggleSize: CGFloat = 44
    static var toggleTop: CGFloat { statusBarInset }
}

struct HistoryDrawer: View {
    @Environment(AppModel.self) private var model
    let width: CGFloat
    let open: (UUID) -> Void
    let onClose: () -> Void

    @State private var query = ""
    @State private var renaming: Conversation?
    @State private var newTitle = ""
    /// `-select-history` opens in selection mode, so the batch bar can be checked headlessly.
    @State private var isSelecting = ProcessInfo.processInfo.arguments.contains("-select-history")
    @State private var selection: Set<UUID> = []

    private var visible: [Conversation] {
        let needle = query.trimmingCharacters(in: .whitespaces).lowercased()
        return model.historyOrder
            .filter { needle.isEmpty || $0.title.lowercased().contains(needle) }
    }

    var body: some View {
        let rows = visible
        let pinned = rows.filter(\.isPinned)
        let unpinned = rows.filter { !$0.isPinned }
        let today = unpinned.filter { Calendar.current.isDateInToday($0.updatedAt) }
        let earlier = unpinned.filter { !Calendar.current.isDateInToday($0.updatedAt) }

        // 选择 goes on exactly one heading row: 今天 when there is one, otherwise the topmost group
        // that does exist, so the control never disappears from a list that is all older chats.
        let selectOnToday = !today.isEmpty
        let selectOnPinned = !selectOnToday && !pinned.isEmpty
        let selectOnEarlier = !selectOnToday && !selectOnPinned && !earlier.isEmpty

        VStack(spacing: 0) {
            // No brand line: the drawer is a list of records, and the toggle outside already says
            // which app this is. The search field takes the top slot, clear of the status bar.
            searchField

            if rows.isEmpty {
                emptyState
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        if !pinned.isEmpty {
                            groupTitle("置顶", showsSelect: selectOnPinned)
                            ForEach(pinned) { row($0) }
                        }
                        if !today.isEmpty {
                            groupTitle("今天", showsSelect: selectOnToday)
                            ForEach(today) { row($0) }
                        }
                        if !earlier.isEmpty {
                            groupTitle("更早", showsSelect: selectOnEarlier)
                            ForEach(earlier) { row($0) }
                        }
                    }
                    .padding(.bottom, 8)
                }
                .scrollIndicators(.hidden)
            }

            if isSelecting { selectionBar }
        }
        .frame(width: width)
        .frame(maxHeight: .infinity)
        // Background, corners and shadow belong to the silhouette in MainView: it is the piece that
        // grows out of the screen edge, and only it can draw an edge that moves.
        .overlay(alignment: .trailing) {
            // A narrow strip, so a drag here never competes with the list scrolling.
            Color.clear
                .frame(width: 22)
                .contentShape(.rect)
                .gesture(
                    DragGesture(minimumDistance: 8)
                        .onEnded { value in
                            if value.translation.width < -30 { onClose() }
                        }
                )
        }
        .alert("重命名", item: $renaming) { conversation in
            TextField("名称", text: $newTitle)
            Button("保存") { model.rename(conversation.id, to: newTitle) }
            Button("取消", role: .cancel) {}
        }
        .onChange(of: isSelecting) { _, selecting in
            if !selecting { selection.removeAll() }
        }
    }

    // MARK: Parts

    private var searchField: some View {
        HStack(spacing: 6) {
            Image(systemName: "magnifyingglass")
                .font(.subheadline)
                .foregroundStyle(.tertiary)
            TextField("搜索对话", text: $query)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
            if !query.isEmpty {
                Button("清除", systemImage: "xmark.circle.fill") { query = "" }
                    .labelStyle(.iconOnly)
                    .foregroundStyle(.tertiary)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 9)
        .background(.fill.quaternary, in: .rect(cornerRadius: 10))
        .padding(.horizontal, DrawerChrome.leading)
        .padding(.top, DrawerChrome.toggleTop)
        .padding(.bottom, 4)
    }

    /// Whether everything the search currently shows is selected. 全选 means the list in front of
    /// you, not the archive behind it: with a search typed, selecting rows you cannot see would make
    /// the delete button far more dangerous than its label suggests.
    private var allVisibleSelected: Bool {
        let ids = visible.map(\.id)
        return !ids.isEmpty && Set(ids).isSubset(of: selection)
    }

    /// Appears only while selecting: what the batch applies to, and the actions.
    private var selectionBar: some View {
        let allPinned = !selection.isEmpty && selection.allSatisfy { id in
            model.conversations.first { $0.id == id }?.isPinned == true
        }
        return VStack(spacing: 0) {
            Divider()
            HStack(spacing: 10) {
                // The exit lives here, not in a header: the bar never scrolls, so it is always in
                // reach even with the list scrolled a long way down.
                Button {
                    withAnimation(.snappy(duration: 0.2)) { isSelecting = false }
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 18))
                        .foregroundStyle(.tertiary)
                        .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .accessibilityLabel("退出选择")

                Text("已选 \(selection.count) 个")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .layoutPriority(-1)
                Spacer(minLength: 4)

                // Selects what the filter shows, and turns itself into the way back out. Kept to a
                // word instead of an icon: the count beside it is a word too, and a glyph here would
                // read as one more row action rather than a scope.
                Button(allVisibleSelected ? "取消全选" : "全选") {
                    let ids = Set(visible.map(\.id))
                    if allVisibleSelected {
                        selection.subtract(ids)
                    } else {
                        selection.formUnion(ids)
                    }
                }
                .buttonStyle(.plain)
                .font(.footnote)
                .foregroundStyle(.tint)
                .lineLimit(1)
                .fixedSize()
                .disabled(visible.isEmpty)

                Button(allPinned ? "取消置顶" : "置顶") {
                    model.setPinned(selection, pinned: !allPinned)
                    isSelecting = false
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(selection.isEmpty)

                Button("删除", role: .destructive) {
                    model.delete(selection)
                    isSelecting = false
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(selection.isEmpty)
            }
            .padding(.horizontal, DrawerChrome.leading)
            .padding(.vertical, 10)
        }
        .background(.bar)
    }

    private var emptyState: some View {
        VStack(spacing: 8) {
            Image(systemName: query.isEmpty ? "bubble.left.and.bubble.right" : "magnifyingglass")
                .font(.system(size: 28))
                .foregroundStyle(.tertiary)
            Text(query.isEmpty ? "还没有对话" : "没有找到")
                .font(.subheadline.weight(.medium))
            Text(query.isEmpty ? "开始一段新对话后，它会留在这里。" : "换个词试试。")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .multilineTextAlignment(.center)
        .padding(.horizontal, 24)
    }

    /// A day heading, with the select toggle on its trailing end when this row hosts it.
    private func groupTitle(_ text: LocalizedStringKey, showsSelect: Bool = false) -> some View {
        HStack(spacing: 8) {
            Text(text)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            Spacer(minLength: 4)

            if showsSelect { selectToggle }
        }
        .padding(.horizontal, 16)
        .padding(.top, 12)
        .padding(.bottom, 4)
    }

    /// Turns selection mode on and off. An icon rather than the word 选择: the heading row it sits
    /// on is small, and a glyph lines up with the caption text where a label would not.
    private var selectToggle: some View {
        Button {
            withAnimation(.snappy(duration: 0.2)) { isSelecting.toggle() }
        } label: {
            Image(systemName: isSelecting ? "checkmark.circle.fill" : "checkmark.circle")
                .font(.system(size: 15))
                .foregroundStyle(isSelecting ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                .frame(width: 26, height: 26)
                .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(isSelecting ? "完成选择" : "选择对话")
        .accessibilityAddTraits(isSelecting ? [.isButton, .isSelected] : .isButton)
    }

    private func row(_ conversation: Conversation) -> some View {
        Button {
            if isSelecting {
                if selection.contains(conversation.id) {
                    selection.remove(conversation.id)
                } else {
                    selection.insert(conversation.id)
                }
            } else {
                open(conversation.id)
            }
        } label: {
            HStack(spacing: 8) {
                if isSelecting {
                    Image(systemName: selection.contains(conversation.id) ? "checkmark.circle.fill" : "circle")
                        .font(.body)
                        .foregroundStyle(selection.contains(conversation.id) ? AnyShapeStyle(.tint) : AnyShapeStyle(.tertiary))
                        .accessibilityHidden(true)
                }

                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 4) {
                        if conversation.isPinned {
                            Image(systemName: "pin.fill")
                                .font(.system(size: 9))
                                .foregroundStyle(.tint)
                                .accessibilityLabel("已置顶")
                        }
                        Text(conversation.title)
                            .font(.subheadline)
                            .lineLimit(1)
                            .foregroundStyle(.primary)
                    }
                    Text(conversation.updatedAt.formatted(.relative(presentation: .named)))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }

                Spacer(minLength: 4)

                if !isSelecting {
                    if model.reply?.conversationID == conversation.id {
                        ProgressView().controlSize(.mini).accessibilityLabel("正在生成")
                    } else if conversation.id == model.currentID {
                        Image(systemName: "checkmark")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.tint)
                            .accessibilityLabel("当前对话")
                    } else if conversation.hasUnread {
                        Image(systemName: "circle.fill")
                            .font(.system(size: 6))
                            .foregroundStyle(.tint)
                            .accessibilityLabel("有新回复")
                    }
                }
            }
            .padding(.horizontal, isSelecting ? 14 : 16)
            .padding(.vertical, 9)
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(isSelecting && selection.contains(conversation.id) ? [.isButton, .isSelected] : .isButton)
        .contextMenu {
            if !isSelecting {
                Button(conversation.isPinned ? "取消置顶" : "置顶", systemImage: conversation.isPinned ? "pin.slash" : "pin") {
                    model.setPinned([conversation.id], pinned: !conversation.isPinned)
                }
                Button("重命名", systemImage: "pencil") {
                    newTitle = conversation.title
                    renaming = conversation
                }
                Button("删除", systemImage: "trash", role: .destructive) { model.delete(conversation.id) }
            }
        }
    }
}
