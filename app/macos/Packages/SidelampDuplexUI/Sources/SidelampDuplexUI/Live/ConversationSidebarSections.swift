import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

// The sidebar is split into views that each observe only what they draw. During a live call the store changes
// every unit (turn state, footprint, the live conversation's summary); a single sidebar body re-evaluated every row,
// context menu and the memory footer on each of those changes.

typealias SidebarNavigate = (@escaping @MainActor () -> Void) -> Void

/// The sidebar marks the conversation that hosts a call with a dot only; the call's state lives in the composer
/// status strip and the HUD, so rows keep their own subtitles.
enum SidebarCopy {
    /// The latest message excerpt, else media or record counts; empty conversations get no subtitle.
    static func subtitle(_ summary: ConversationSummary) -> String? {
        if let preview = summary.lastMessagePreview { return preview }
        let media = [
            summary.callCount > 0 ? LS("\(summary.callCount) 段通话") : nil,
            summary.imageCount > 0 ? LS("\(summary.imageCount) 张图") : nil,
            summary.documentCount > 0 ? LS("\(summary.documentCount) 份文档") : nil,
        ].compactMap { $0 }
        if !media.isEmpty { return media.joined(separator: " · ") }
        if summary.messageCount == 0 { return nil }
        return LS("\(summary.messageCount) 条记录")
    }
}

/// Recording light for the conversation that hosts the live session; the only sidebar view that follows turn state.
struct SidebarCaptureDot: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    var idleColor: Color?

    var body: some View {
        StatusDot(store.isActivelyCapturing ? theme.cinnabar : (idleColor ?? theme.jade))
    }
}

// MARK: - 今日

struct SidebarAmbientEntry: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.displayScale) private var displayScale
    let store: DuplexSessionStore
    let mediaBridge: WorkspaceMediaBridge
    let navigate: SidebarNavigate
    let onClear: () -> Void
    let onRevealError: (String) -> Void

    private var isAmbientStreamEmpty: Bool {
        if store.isViewingAmbientStream {
            return store.timeline.isEmpty &&
                store.recordings.isEmpty &&
                store.draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
                store.draftAttachments.isEmpty
        }
        let ambient = store.ambientStream
        return ambient.messageCount == 0 && ambient.callCount == 0 && ambient.lastRecording == nil
    }

    private var activeAmbientReminderCount: Int {
        guard !store.isTemporary else { return 0 }
        return AmbientReminderFilter.activeLinkedReminders(
            from: store.reminders.activeReminders,
            activeConversationID: store.ambientStreamID,
            ambientStreamID: store.ambientStreamID,
            isViewingAmbientStream: true,
            isTemporary: false
        ).count
    }

    private var subtitle: String {
        let summary = SidebarCopy.subtitle(store.ambientStream)
        if store.presenceMode == .continuousAmbient {
            if let summary { return LS("持续倾听 · \(summary)") }
            return store.supportsReminders ? LS("持续倾听中 · 随口可聊与提醒") : LS("持续倾听中")
        }
        return summary ?? (store.supportsReminders ? LS("全天候互动、提醒与随手提问") : LS("今天的对话"))
    }

    private var canReveal: Bool {
        guard mediaBridge.revealWorkspace != nil,
              !(store.isTemporary && store.activeConversationID == store.ambientStreamID) else { return false }
        return mediaBridge.hasWorkspace?(store.ambientStreamID) == true
    }

    var body: some View {
        let isSelected = store.isViewingAmbientStream
        let isLiveHere = store.liveConversationID == store.ambientStreamID
        let reminderCount = activeAmbientReminderCount
        let subtitle = subtitle
        let shape = RoundedRectangle(cornerRadius: 10, style: .continuous)
        let strokeWidth = 1 / max(displayScale, 1)

        Button {
            navigate { try? store.selectAmbientStream() }
        } label: {
            HStack(alignment: .center, spacing: 8) {
                BrandMark()
                    .frame(width: 16, height: 16)

                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 5) {
                        Text(L("今日"))
                            .font(.callout.weight(isSelected ? .semibold : .medium))
                            .foregroundStyle(isSelected ? theme.jade : theme.ink)
                            .lineLimit(1)
                        if (isLiveHere && store.isVoiceSession) || store.presenceMode == .continuousAmbient {
                            SidebarCaptureDot(store: store,
                                              idleColor: store.requiresManualPresenceResume ? theme.amber : theme.jade)
                        }
                    }
                    Text(subtitle)
                        .font(.caption2)
                        .foregroundStyle(theme.ink2)
                        .lineLimit(1)
                }

                Spacer(minLength: 4)

                if store.supportsReminders, reminderCount > 0 {
                    HStack(spacing: 3) {
                        Image(systemName: "bell.fill")
                            .font(.system(size: 9))
                        Text("\(reminderCount)")
                            .font(.caption2.monospacedDigit().weight(.medium))
                    }
                    .foregroundStyle(theme.amber)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(theme.amberSoft, in: .capsule)
                    .fixedSize()
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                isSelected ? theme.jadeSoft.opacity(0.85) : theme.jadeSoft.opacity(0.28),
                in: shape
            )
            .overlay {
                shape
                    .strokeBorder(
                        isSelected ? theme.jade.opacity(0.45) : theme.line.opacity(0.85),
                        lineWidth: strokeWidth
                    )
                    .allowsHitTesting(false)
            }
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .sidelampHoverHighlight(cornerRadius: 10)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
        .accessibilityLabel(L("今日，\(subtitle)"))
        .help(store.supportsReminders
              ? L("置顶常驻入口，按日期连续沉淀伴随互动、提醒与随手提问（不可删除）")
              : L("查看今天的对话"))
        .contextMenu {
            Button(L("在访达中显示工作区")) {
                do { try mediaBridge.revealWorkspace?(store.ambientStreamID) }
                catch { onRevealError(error.localizedDescription) }
            }
            .disabled(!canReveal)
            Divider()
            Button(L("清空「今日」…"), role: .destructive, action: onClear)
                .disabled(store.liveConversationID == store.ambientStreamID || store.isGeneratingTurn || isAmbientStreamEmpty)
        }
    }
}

// MARK: - Topic list

struct SidebarConversationList: View {
    let store: DuplexSessionStore
    @Binding var pinnedIDs: Set<UUID>
    let mediaBridge: WorkspaceMediaBridge
    let navigate: SidebarNavigate
    let onRename: (ConversationSummary) -> Void
    let onRevealError: (String) -> Void
    let onDeleteConversation: (UUID) -> Void

    var body: some View {
        let grouped = store.groupedFilteredConversations()
        let allItems = grouped.flatMap(\.items)
        let pinnedItems = allItems.filter { pinnedIDs.contains($0.id) }
        let unpinnedSections = grouped.compactMap { section -> (group: ConversationDateGroup, items: [ConversationSummary])? in
            let remaining = section.items.filter { !pinnedIDs.contains($0.id) }
            return remaining.isEmpty ? nil : (section.group, remaining)
        }
        // A typed exchange is not a call (no dot); a call or 持续倾听 marks its conversation.
        let liveID = store.isVoiceSession ? store.liveConversationID : nil
        let deletionBlocked = Self.deletionBlockedIDs(in: store)
        let temporaryActiveID = store.isTemporary ? store.activeConversationID : nil

        let selectionBinding = Binding<UUID?>(
            get: { (store.isViewingAmbientStream || store.isTemporary) ? nil : store.activeConversationID },
            set: { next in
                guard let next, next != store.activeConversationID else { return }
                navigate { try? store.selectConversation(next) }
            }
        )

        func row(_ summary: ConversationSummary) -> some View {
            SidebarConversationRow(
                summary: summary,
                isPinned: pinnedIDs.contains(summary.id),
                hostsCall: summary.id == liveID,
                deleteDisabled: deletionBlocked.contains(summary.id),
                revealAllowed: mediaBridge.revealWorkspace != nil && summary.id != temporaryActiveID,
                store: store,
                mediaBridge: mediaBridge,
                onTogglePin: {
                    if pinnedIDs.contains(summary.id) { pinnedIDs.remove(summary.id) }
                    else { pinnedIDs.insert(summary.id) }
                },
                onRename: { onRename(summary) },
                onRevealError: onRevealError,
                onDelete: { onDeleteConversation(summary.id) }
            )
            .equatable()
            .tag(summary.id)
        }

        return List(selection: selectionBinding) {
            if !pinnedItems.isEmpty {
                Section(L("置顶")) {
                    ForEach(pinnedItems) { row($0) }
                }
            }
            ForEach(unpinnedSections, id: \.group) { section in
                Section(section.group.displayTitle) {
                    ForEach(section.items) { row($0) }
                }
            }
        }
        .listStyle(.sidebar)
    }

    /// Mirrors `MacWorkspaceController.deleteConversation`: only the live conversation and a reply still streaming
    /// in the open conversation block deletion; other topics stay deletable during a call.
    static func deletionBlockedIDs(in store: DuplexSessionStore) -> Set<UUID> {
        var blocked: Set<UUID> = []
        if let live = store.liveConversationID { blocked.insert(live) }
        if store.isGeneratingTurn { blocked.insert(store.activeConversationID) }
        return blocked
    }
}

/// One topic row with its context menu. Equality covers what it draws, so an unrelated conversation saving
/// (or a list rebuild) does not re-evaluate it; the closures are rebuilt with the same meaning each time.
struct SidebarConversationRow: View, Equatable {
    @Environment(\.sidelampTheme) private var theme
    let summary: ConversationSummary
    let isPinned: Bool
    /// This conversation hosts the running call or 持续倾听.
    let hostsCall: Bool
    let deleteDisabled: Bool
    let revealAllowed: Bool
    let store: DuplexSessionStore
    let mediaBridge: WorkspaceMediaBridge
    let onTogglePin: () -> Void
    let onRename: () -> Void
    let onRevealError: (String) -> Void
    let onDelete: () -> Void

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.summary == rhs.summary && lhs.isPinned == rhs.isPinned && lhs.hostsCall == rhs.hostsCall
            && lhs.deleteDisabled == rhs.deleteDisabled && lhs.revealAllowed == rhs.revealAllowed
            && lhs.store === rhs.store
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                if hostsCall {
                    SidebarCaptureDot(store: store)
                }
                if isPinned {
                    Image(systemName: "pin.fill")
                        .font(.caption2)
                        .foregroundStyle(theme.jade)
                }
                Text(summary.title == "新对话" ? LS("新对话") : summary.title)
                    .font(.callout)
                    .lineLimit(1)
                Spacer(minLength: 0)
                if summary.lastRecording != nil {
                    Image(systemName: "waveform")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
            }
            if let subtitle = SidebarCopy.subtitle(summary) {
                HStack(spacing: 6) {
                    Text(subtitle).lineLimit(1)
                    Spacer(minLength: 0)
                    Text(summary.updatedAt, style: .time).monospacedDigit().fixedSize()
                }
                .font(.caption2)
                .foregroundStyle(.secondary)
            }
        }
        .padding(.vertical, 2)
        .contextMenu {
            Button(isPinned ? LS("取消置顶") : LS("置顶对话"), action: onTogglePin)
            Button(L("重命名对话"), action: onRename)
            Button(L("在访达中显示工作区")) {
                do { try mediaBridge.revealWorkspace?(summary.id) }
                catch { onRevealError(error.localizedDescription) }
            }
            .disabled(!revealAllowed || mediaBridge.hasWorkspace?(summary.id) != true)
            Divider()
            Button(L("删除对话"), role: .destructive, action: onDelete)
                .disabled(deleteDisabled)
        }
    }
}

// MARK: - Memory footer

/// Model readiness and memory. Only this view follows the per-unit footprint and load progress.
struct SidebarMemoryFooter: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.locale) private var locale
    @Environment(\.modelDownloads) private var downloads
    let store: DuplexSessionStore
    let installedModels: ModelSwitcherDirectoryAccess?
    let onOpenPerformanceMonitor: (() -> Void)?
    let onOpenModelLibrary: (() -> Void)?
    let onOpenSettings: (() -> Void)?
    let navigate: SidebarNavigate
    @State private var showsResourcePopover = false

    var body: some View {
        // Both modes show the model and what it occupies; Developer Mode adds the memory breakdown and diagnostics.
        // Pending reminders sit above it and hide themselves when there are none.
        VStack(alignment: .leading, spacing: 8) {
            SidebarRemindersButton(store: store, navigate: navigate)
            HStack(alignment: .center, spacing: 8) {
                statusButton(tech: store.isDeveloperMode)
                if let onOpenSettings {
                    Button(L("打开设置"), systemImage: "gearshape", action: onOpenSettings)
                        .sidelampIconButton()
                        .help(L("设置 (⌘,)"))
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
    }

    private func statusButton(tech: Bool) -> some View {
        let fit = store.memoryFit(for: store.selectedModel)
        let resident = store.isModelLoaded
        let measuredBytes = InstrumentText.measuredResidentBytes(for: store.selectedModel, in: store)
        let helperBytes = InstrumentText.residentHelperBytes(for: store.selectedModel, in: store)
        let memoryLabel = InstrumentText.modelMemoryLabel(for: store.selectedModel, fit: fit, in: store)
        let reading: String
        let fill: (fraction: Double, color: Color)?
        if case .loading(_, let progress) = store.bundleState {
            if let progress, progress.isFinite {
                let fraction = min(1, max(0, progress))
                reading = LS("载入中… \(fraction.formatted(.percent.precision(.fractionLength(0))))")
                fill = (fraction, theme.chartSlate)
            } else {
                reading = LS("载入中…")
                fill = nil
            }
        } else {
            // 「实测 / 预估」 says what the number is. Plain mode names an absent model's state in words
            // (未载入 / 未安装 / 载入失败) rather than an estimate.
            reading = resident ? memoryLabel : tech ? LS("未载入 · \(memoryLabel)") : plainReadiness
            if let measuredBytes, fit.safeBudgetBytes > 0 {
                let ratio = Double(measuredBytes) / Double(fit.safeBudgetBytes)
                fill = (min(1, ratio), ratio > 1 ? theme.cinnabar : ratio >= 0.85 ? theme.amber : theme.jade)
            } else { fill = nil }
        }
        let help = tech
            ? memoryStatusHelp(reading: reading, fit: fit, helperBytes: helperBytes)
            : LS("\(plainReadiness) · \(store.selectedModel.displayName)\n点击可前往模型库或释放内存")

        return Button {
            showsResourcePopover.toggle()
        } label: {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 5) {
                    Image(systemName: resident ? "checkmark.circle.fill" : "circle")
                        .font(.caption2)
                        .foregroundStyle(resident ? theme.jade : .secondary)
                    Text(store.selectedModel.displayName)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(theme.ink)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: 4)
                }
                Text(reading).font(.caption2.monospacedDigit()).foregroundStyle(theme.ink2).lineLimit(1)
                // Plain mode drops the empty track while nothing is loaded; Developer Mode keeps it as a fixed gauge.
                if tech || fill != nil { GeometryReader { proxy in
                    ZStack(alignment: .leading) {
                        Capsule().fill(theme.line.opacity(0.55))
                        if let fill, fill.fraction > 0 {
                            Capsule().fill(fill.color).frame(width: max(4, proxy.size.width * fill.fraction))
                        }
                    }
                }
                .frame(height: 3.5) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(help)
        .popover(isPresented: $showsResourcePopover, attachmentAnchor: .rect(.bounds), arrowEdge: .top) {
            ControlWidthVStack(spacing: 8) {
                Text(store.selectedModel.displayName)
                    .font(.callout.weight(.semibold))
                    .drivesStackWidth()
                Text(help)
                    .font(.caption2)
                    .foregroundStyle(theme.ink2)
                    .fixedSize(horizontal: false, vertical: true)
                SidelampHairline()
                HStack(spacing: 6) {
                    if let onOpenModelLibrary {
                        Button(L("模型库")) {
                            showsResourcePopover = false
                            onOpenModelLibrary()
                        }
                        .sidelampSecondaryPill()
                    }
                    if store.canModifyLoadedModel {
                        Button(L("释放内存")) {
                            showsResourcePopover = false
                            Task { try? await store.unloadModel() }
                        }
                        .sidelampSecondaryPill()
                    }
                    if tech, let onOpenPerformanceMonitor {
                        Button(L("诊断")) {
                            showsResourcePopover = false
                            onOpenPerformanceMonitor()
                        }
                        .sidelampSecondaryPill()
                    }
                }
                .controlSize(.small)
                .fixedSize()
                .drivesStackWidth()
            }
            .padding(12)
            // The NSPopover host does not inherit the window's injected locale, so `L` copy would fall back to the system language.
            .environment(\.locale, locale)
        }
    }

    private var plainReadiness: String {
        _ = downloads?.installRevision
        let installed = installedModels.map { !$0.readFiles().isEmpty } ?? true
        return RuntimeCopy.readiness(store.bundleState, hasInstalledModels: installed)
    }

    private func memoryStatusHelp(reading: String, fit: MemoryFitAssessment, helperBytes: UInt64?) -> String {
        let memory = fit.breakdown
        let state = store.isModelLoaded ? LS("已载入 · \(reading)") : reading
        var lines = [state, LS("内存预估：权重 \(InstrumentText.memory(memory.weightsBytes))")]
        if memory.multimodalEncodersBytes > 0 {
            lines.append(LS("多模态组件（含视觉） \(InstrumentText.memory(memory.multimodalEncodersBytes))"))
        }
        lines.append("KV Cache \(InstrumentText.memory(memory.kvCacheBytes))")
        if let helperBytes {
            lines.append(LS("Helper 实测 \(InstrumentText.memory(helperBytes))"))
        }
        if let appBytes = store.footprint.appBytes { lines.append(LS("App 实测 \(InstrumentText.memory(appBytes))")) }
        lines.append(LS("点击可直达模型库、释放内存或打开诊断窗"))
        return lines.joined(separator: "\n")
    }
}

// MARK: - Pending reminders

/// Quiet footer entry for every pending reminder, which otherwise only show inline in their own conversation.
/// Hidden when nothing is pending; actions go through `store.reminders`, which resyncs system notifications.
struct SidebarRemindersButton: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.locale) private var locale
    @Environment(\.sidelampMetrics) private var metrics
    let store: DuplexSessionStore
    let navigate: SidebarNavigate
    @State private var showsPopover = false
    @State private var busyIDs: Set<UUID> = []
    @State private var failure: String?

    var body: some View {
        let reminders = store.isTemporary ? [] : store.reminders.activeReminders
        if !reminders.isEmpty {
            Button {
                showsPopover.toggle()
            } label: {
                Label(LS("\(reminders.count) 条提醒"), systemImage: "bell")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(theme.ink2)
                    .contentShape(.rect)
            }
            .buttonStyle(.plain)
            .help(L("查看所有待触发的提醒"))
            .popover(isPresented: $showsPopover, arrowEdge: .top) {
                popoverContent(reminders)
                    .environment(\.locale, locale) // see SidebarMemoryFooter: the popover host drops the injected locale
            }
        }
    }

    private func popoverContent(_ reminders: [ReminderItem]) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(L("待触发的提醒")).font(.headline)
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    ForEach(groups(reminders), id: \.title) { group in
                        VStack(alignment: .leading, spacing: 6) {
                            Text(verbatim: group.title)
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(theme.ink3)
                            ForEach(group.items) { row($0) }
                        }
                    }
                }
            }
            .frame(maxHeight: metrics.dialogIdealWidth * 0.9)
            .fixedSize(horizontal: false, vertical: true)
            if let failure {
                Text(verbatim: failure).font(.caption).foregroundStyle(theme.amber)
            }
        }
        .padding(14)
        .frame(idealWidth: metrics.dialogIdealWidth * 0.8)
    }

    private func row(_ reminder: ReminderItem) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: reminder.recurrence.isRecurring ? "bell.badge" : "bell")
                .font(.caption)
                .foregroundStyle(reminder.status == .triggered ? theme.amber : theme.jade)
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: reminder.title).font(.callout).lineLimit(2)
                Text(verbatim: InlineReminderCardView.formattedFireTime(reminder.fireAt))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(theme.ink2)
            }
            Spacer(minLength: 8)
            Menu {
                Button(L("延后 10 分钟")) {
                    perform(reminder.id) { try await store.reminders.snoozeReminder(id: reminder.id, by: 600) }
                }
                Button(L("完成")) {
                    perform(reminder.id) { try await store.reminders.completeReminder(id: reminder.id) }
                }
                Divider()
                Button(L("取消提醒"), role: .destructive) {
                    perform(reminder.id) { await store.reminders.cancelReminder(id: reminder.id) }
                }
            } label: {
                Image(systemName: "ellipsis")
            }
            .menuStyle(.button)
            .menuIndicator(.hidden)
            .buttonStyle(.borderless)
            .fixedSize()
            .disabled(busyIDs.contains(reminder.id))
            .accessibilityLabel(LS("管理提醒：\(reminder.title)"))
            Button(L("打开")) { open(reminder) }
                .buttonStyle(.bordered)
                .controlSize(.small)
        }
    }

    private struct Group { let title: String; let items: [ReminderItem] }

    /// Groups by conversation in order of each group's earliest reminder (the input is already time-sorted).
    private func groups(_ reminders: [ReminderItem]) -> [Group] {
        var order: [String] = []
        var buckets: [String: [ReminderItem]] = [:]
        for reminder in reminders {
            let title = conversationTitle(reminder)
            if buckets[title] == nil { order.append(title) }
            buckets[title, default: []].append(reminder)
        }
        return order.map { Group(title: $0, items: buckets[$0] ?? []) }
    }

    private func conversationTitle(_ reminder: ReminderItem) -> String {
        if reminder.conversationIsAmbientStream { return LS("今日") }
        guard let id = reminder.conversationID,
              let title = store.conversations.first(where: { $0.id == id })?.title else { return LS("未关联对话") }
        return title == "新对话" ? LS("新对话") : title
    }

    private func open(_ reminder: ReminderItem) {
        guard case .openConversation(_, let target) = store.handleReminderNotificationTap(reminderID: reminder.id) else { return }
        showsPopover = false
        navigate {
            if let target { try? store.selectConversation(target) } else { try? store.selectAmbientStream() }
        }
    }

    private func perform(_ id: UUID, action: @escaping @MainActor () async throws -> Void) {
        guard !busyIDs.contains(id) else { return }
        busyIDs.insert(id)
        failure = nil
        Task {
            defer { busyIDs.remove(id) }
            do { try await action() } catch { failure = error.localizedDescription }
        }
    }
}
