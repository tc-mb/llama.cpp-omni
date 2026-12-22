import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

public struct ConversationSidebarView: View {
    @Environment(\.sidelampTheme) private var theme
    @Bindable private var store: DuplexSessionStore
    @Binding private var pinnedIDs: Set<UUID>
    private let onOpenPerformanceMonitor: (() -> Void)?
    private let onOpenModelLibrary: (() -> Void)?
    private let onOpenSettings: (() -> Void)?
    private let onNewConversation: ((Bool) -> Void)?
    private let onToggleTemporary: (() -> Void)?
    private let onDeleteConversation: (UUID) -> Void
    private let mediaBridge: WorkspaceMediaBridge
    /// Distinguishes 尚未安装模型 from 模型未载入, matching the empty state.
    private let installedModels: ModelSwitcherDirectoryAccess?
    private let showsTemporaryChat: Bool
    @State private var renameTarget: ConversationSummary?
    @State private var showsRename = false
    @State private var proposedTitle = ""
    @State private var revealError: String?
    @State private var showsClearAmbientConfirm = false
    @State private var ambientActionError: String?
    @Environment(\.generationSwitchGuard) private var switchGuard

    public init(
        store: DuplexSessionStore,
        pinnedIDs: Binding<Set<UUID>> = .constant([]),
        onOpenPerformanceMonitor: (() -> Void)? = nil,
        onOpenModelLibrary: (() -> Void)? = nil,
        onOpenSettings: (() -> Void)? = nil,
        onNewConversation: ((Bool) -> Void)? = nil,
        onToggleTemporary: (() -> Void)? = nil,
        onDeleteConversation: @escaping (UUID) -> Void,
        mediaBridge: WorkspaceMediaBridge = .init(),
        installedModels: ModelSwitcherDirectoryAccess? = nil,
        showsTemporaryChat: Bool = true
    ) {
        self.store = store
        self._pinnedIDs = pinnedIDs
        self.onOpenPerformanceMonitor = onOpenPerformanceMonitor
        self.onOpenModelLibrary = onOpenModelLibrary
        self.onOpenSettings = onOpenSettings
        self.onNewConversation = onNewConversation
        self.onToggleTemporary = onToggleTemporary
        self.onDeleteConversation = onDeleteConversation
        self.mediaBridge = mediaBridge
        self.installedModels = installedModels
        self.showsTemporaryChat = showsTemporaryChat
    }

    public var body: some View {
        VStack(spacing: 0) {
            sidebarHeader
                .padding(.horizontal, 12)
                .padding(.top, 10)
                .padding(.bottom, 8)

            if store.pendingDeletionConversation != nil {
                undoBanner
                    .padding(.horizontal, 12)
                    .padding(.bottom, 8)
            }

            SidebarAmbientEntry(
                store: store,
                mediaBridge: mediaBridge,
                navigate: navigate,
                onClear: { showsClearAmbientConfirm = true },
                onRevealError: { revealError = $0 }
            )
            .padding(.horizontal, 12)
            .padding(.bottom, 6)

            SidebarConversationList(
                store: store,
                pinnedIDs: $pinnedIDs,
                mediaBridge: mediaBridge,
                navigate: navigate,
                onRename: { summary in
                    renameTarget = summary
                    proposedTitle = summary.title
                    showsRename = true
                },
                onRevealError: { revealError = $0 },
                onDeleteConversation: onDeleteConversation
            )
            Divider()
            SidebarMemoryFooter(
                store: store,
                installedModels: installedModels,
                onOpenPerformanceMonitor: onOpenPerformanceMonitor,
                onOpenModelLibrary: onOpenModelLibrary,
                onOpenSettings: onOpenSettings,
                navigate: navigate
            )
        }
        .alert(L("重命名对话"), isPresented: $showsRename, presenting: renameTarget) { summary in
            TextField(L("对话名称"), text: $proposedTitle)
            Button(L("取消"), role: .cancel) {}
            Button(L("重命名")) { store.renameConversation(summary.id, title: proposedTitle) }
                .disabled(proposedTitle.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        .alert(L("无法显示工作区"), isPresented: Binding(get: { revealError != nil }, set: { if !$0 { revealError = nil } })) {
            Button(L("好"), role: .cancel) {}
        } message: { Text(revealError ?? "") }
        .alert(L("清空「今日」？"), isPresented: $showsClearAmbientConfirm) {
            Button(L("取消"), role: .cancel) {}
            Button(L("清空"), role: .destructive) {
                do { try store.clearAmbientStream() }
                catch { ambientActionError = error.localizedDescription }
            }
        } message: {
            Text(L("将清空「今日」内的对话记录与归档媒体，保留此常驻入口且不可撤销。"))
        }
        .alert(L("无法清空「今日」"), isPresented: Binding(get: { ambientActionError != nil }, set: { if !$0 { ambientActionError = nil } })) {
            Button(L("好"), role: .cancel) {}
        } message: { Text(ambientActionError ?? "") }
    }

    private var sidebarHeader: some View {
        VStack(spacing: 8) {
            if let onNewConversation {
                HStack(spacing: 6) {
                    Button {
                        navigate { onNewConversation(false) }
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "square.and.pencil")
                            Text(L("新建对话"))
                            Spacer()
                            Text("⌘N")
                                .font(.caption2.monospaced())
                                .foregroundStyle(.tertiary)
                        }
                        .font(.callout.weight(.medium))
                        .padding(.horizontal, 10)
                        .frame(maxWidth: .infinity, minHeight: 28)
                        .background(Color.primary.opacity(0.06), in: .rect(cornerRadius: 8, style: .continuous))
                        .foregroundStyle(theme.ink)
                    }
                    .buttonStyle(.plain)
                    .help(L("新建对话 (⌘N)"))

                    if showsTemporaryChat || store.isTemporary {
                        Button {
                            navigate {
                                if let onToggleTemporary {
                                    onToggleTemporary()
                                } else {
                                    try? store.toggleTemporaryConversation()
                                }
                            }
                        } label: {
                            Image(systemName: store.isTemporary ? "eye.slash.fill" : "eye.slash")
                                .font(.callout)
                                .frame(width: 28, height: 28)
                                .background(store.isTemporary ? theme.amberSoft : Color.primary.opacity(0.06),
                                            in: .rect(cornerRadius: 8, style: .continuous))
                                .overlay {
                                    if store.isTemporary {
                                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                                            .strokeBorder(theme.amber.opacity(0.6), lineWidth: 0.75)
                                    }
                                }
                                .foregroundStyle(store.isTemporary ? theme.amber : .secondary)
                        }
                        .buttonStyle(.plain)
                        .disabled(store.isLiveNonEnded)
                        .help(store.isTemporary ? LS("退出临时对话") : LS("新建临时对话（不保存记录，也不用个人偏好）"))
                        .accessibilityLabel(store.isTemporary ? LS("退出临时对话") : LS("新建临时对话"))
                    }
                }
            }

            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                TextField(L("搜索对话"), text: $store.searchQuery)
                    .textFieldStyle(.plain)
                    .font(.callout)
                if !store.searchQuery.isEmpty {
                    Button {
                        store.searchQuery = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(L("清除搜索"))
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 6)
            .background(.quaternary.opacity(0.55), in: .rect(cornerRadius: 8, style: .continuous))
        }
    }

    @ViewBuilder
    private var undoBanner: some View {
        HStack {
            Text(L("已删除对话（7 秒可撤销）"))
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer()
            Button(L("撤销")) {
                store.undoConversationDeletion()
            }
            .sidelampTextAction(theme.jade)
            .font(.caption)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(.quaternary.opacity(0.45), in: .rect(cornerRadius: 8, style: .continuous))
    }

    /// Navigation while a reply streams goes through the stop-and-switch confirmation.
    private func navigate(_ action: @escaping @MainActor () -> Void) {
        if let switchGuard { switchGuard.perform(action) } else { action() }
    }

}

#if DEBUG
#Preview("侧栏 · 今日流与话题", traits: .fixedLayout(width: 260, height: 640)) {
    PreviewStage(.conversation) { ConversationSidebarView(store: $0, onDeleteConversation: { _ in }) }
}

#Preview("侧栏 · 实时语音中", traits: .fixedLayout(width: 260, height: 640)) {
    PreviewStage(.live, appearance: .dark) { ConversationSidebarView(store: $0, onDeleteConversation: { _ in }) }
}
#endif
