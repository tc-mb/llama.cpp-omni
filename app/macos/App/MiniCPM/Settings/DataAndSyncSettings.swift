import AppKit
import Foundation
import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import SidelampMacMedia
import SwiftUI

struct StorageAndDataSettingsPage: View {
    @Environment(\.sidelampTheme) private var theme
    @Bindable var prefs: AppPreferences
    let store: DuplexSessionStore
    let savedModels: SavedModelDirectoryStore
    let onDeleteConversation: (UUID) throws -> Void
    let onClearAmbientStream: () throws -> Void
    let onClearAllConversations: () throws -> Void
    let onResetAllSettings: () -> Void

    @State private var snapshot: StorageUsageSnapshot?
    @State private var scanning = false
    @State private var scanError: String?
    @State private var actionError: String?
    @State private var refresh = 0
    @State private var confirmation: Confirmation?
    @State private var showsReminders = false

    private struct ScanRequest: Equatable {
        let refresh: Int
        let savedRevision: UInt64
        let conversations: [UUID]
        let pending: UUID?
    }

    private enum Confirmation {
        case model(String), conversation(ConversationSummary), clearAmbientStream, unreferencedRecordings, clearAll, reset

        var title: String {
            switch self {
            case .model(let name): AppLS("移除模型「\(name)」？")
            case .conversation(let summary): AppLS("删除对话「\(summary.title)」？")
            case .clearAmbientStream: AppLS("清空「今日」？")
            case .unreferencedRecordings: AppLS("清理未关联历史录音？")
            case .clearAll: AppLS("清空全部对话与录音？")
            case .reset: AppLS("恢复全部默认设置？")
            }
        }

        var confirmLabel: String {
            switch self {
            case .model: AppLS("移除模型")
            case .conversation: AppLS("删除对话")
            case .clearAmbientStream: AppLS("清空「今日」")
            case .unreferencedRecordings: AppLS("清理录音")
            case .clearAll: AppLS("清空全部数据")
            case .reset: AppLS("恢复默认设置")
            }
        }

        var detail: String {
            switch self {
            case .model: AppLS("只删除应用内的模型副本，不会删除你电脑上的原文件。此操作不可撤销。")
            case .conversation: AppLS("立即删除这条对话的记录、录音和附件。")
            case .clearAmbientStream: AppLS("清空「今日」内的全部消息与附件，同时保留置顶入口本身。此操作不可撤销。")
            case .unreferencedRecordings: AppLS("将清理确认不再关联任何对话的旧录音文件。此操作不可撤销。")
            case .clearAll: AppLS("将不可撤销地清空全部对话、录音、附件与联网记录。")
            case .reset: AppLS("外观、主题、对话偏好、场景、快捷键、运行参数及已关联的模型目录都将重置，并取消登录自动启动；不会删除磁盘上的模型文件。")
            }
        }
    }

    private var isResetDataBlocked: Bool { store.isLiveNonEnded || store.isGeneratingTurn }
    private var scanRequest: ScanRequest {
        .init(refresh: refresh, savedRevision: savedModels.associationRevision, conversations: store.allConversations.map(\.id),
              pending: store.pendingDeletionConversation?.summary.id)
    }

    var body: some View {
        Form {
            storageOverview
            downloadedModels
            conversationStorage
            if store.supportsReminders {
                remindersSection
            }

            Section {
                Button("在访达中显示数据文件夹", action: revealAppSupportDirectory)
                Button("清空全部对话与录音…", role: .destructive) { confirmation = .clearAll }
                    .tint(theme.cinnabar)
                    .disabled(isResetDataBlocked)
                Button("恢复全部默认设置…", role: .destructive) { confirmation = .reset }
                    .tint(theme.cinnabar)
                    .disabled(isResetDataBlocked)
            } header: {
                Text("数据清理与重置")
            } footer: {
                if isResetDataBlocked {
                    Text("实时通话或生成回答期间不能清空对话或重置设置。")
                }
            }
        }
        .formStyle(.grouped)
        .task(id: scanRequest) { await scanStorage() }
        .confirmationDialog(confirmation?.title ?? "", isPresented: Binding(
            get: { confirmation != nil }, set: { if !$0 { confirmation = nil } }
        ), titleVisibility: .visible, presenting: confirmation) { target in
            Button(target.confirmLabel, role: .destructive) { confirm(target) }
            Button("取消", role: .cancel) {}
        } message: { target in Text(target.detail) }
        .alert("操作未完成", isPresented: Binding(get: { actionError != nil }, set: { if !$0 { actionError = nil } })) {
            Button("好", role: .cancel) {}
        } message: { Text(actionError ?? "") }
    }

    private var storageOverview: some View {
        Section {
            LabeledContent("应用总占用") {
                HStack(spacing: 8) {
                    if scanning { ProgressView().controlSize(.small).accessibilityLabel("正在统计") }
                    size(snapshot?.totalBytes)
                    Button("刷新统计", systemImage: "arrow.clockwise") { refresh += 1 }
                        .labelStyle(.iconOnly).buttonStyle(.borderless).disabled(scanning).help("刷新存储占用")
                }
            }
            LabeledContent("模型文件") { size(snapshot?.managedModelsBytes) }
            LabeledContent("对话与附件") { size(snapshot?.conversationsBytes) }
            LabeledContent("其他缓存") { size(snapshot?.otherCacheBytes) }
            if let scanError { Text(scanError).font(.caption).foregroundStyle(.secondary) }
        } header: {
            Text("存储总览")
        } footer: {
            Text("已关联的外部模型目录请在「模型」页中查看或取消关联；取消关联不会删除磁盘原文件。")
        }
    }

    private var downloadedModels: some View {
        Section {
            if let snapshot, snapshot.managedModels.isEmpty {
                Text("通过应用管理或导入复制到托管目录的模型会显示在此处。")
                    .font(.callout).foregroundStyle(.secondary)
            }
            ForEach(snapshot?.managedModels ?? []) { model in
                let canRemove = canRemoveModel(model.folderName)
                LabeledContent(model.folderName) {
                    HStack(spacing: 8) {
                        size(model.byteCount)
                        Button("移除", role: .destructive) { confirmation = .model(model.folderName) }
                            .tint(theme.cinnabar)
                            .disabled(!canRemove)
                            .help("请先释放正在使用的模型；绝不删除用户原位置文件。")
                    }
                }
            }
            if snapshot == nil { pendingInventory }
        } header: {
            Text("托管模型副本")
        } footer: {
            Text("移除仅删除应用内副本，不会删除磁盘上的原文件。")
        }
    }

    private var conversationStorage: some View {
        let rows = (snapshot?.conversations ?? []).compactMap { item in summary(for: item.id).map { (item, $0) } }
        return Section("对话存储") {
            ForEach(rows, id: \.0.id) { item, summary in
                let canRemove = canRemoveConversation(summary.id)
                LabeledContent {
                    HStack(spacing: 8) {
                        size(item.byteCount)
                        if summary.isAmbientStream {
                            Button("清空", role: .destructive) { confirmation = .clearAmbientStream }
                                .tint(theme.cinnabar)
                                .disabled(!canRemove)
                        } else {
                            Button("删除", role: .destructive) { confirmation = .conversation(summary) }
                                .tint(theme.cinnabar)
                                .disabled(!canRemove)
                        }
                    }
                } label: {
                    Text(summary.isAmbientStream ? AppLS("今日") : summary.title).lineLimit(1)
                    Text(detail(for: summary)).foregroundStyle(.secondary)
                }
            }
            if let snapshot, rows.isEmpty {
                Text(snapshot.conversations.isEmpty ? AppLS("暂无已保存的对话记录。") : AppLS("暂无可管理的对话记录。"))
                    .font(.callout).foregroundStyle(.secondary)
            }
            if let snapshot {
                let listedBytes = rows.reduce(0) { $0 + $1.0.byteCount } + snapshot.unreferencedLegacyRecordingsBytes
                if snapshot.conversationsBytes > listedBytes {
                    LabeledContent("索引及其他未列出的文件") { size(snapshot.conversationsBytes - listedBytes) }
                }
                if snapshot.unreferencedLegacyRecordingsBytes > 0 {
                    let canClean = !isResetDataBlocked
                    LabeledContent("未关联历史录音") {
                        HStack(spacing: 8) {
                            size(snapshot.unreferencedLegacyRecordingsBytes)
                            Button("清理录音", role: .destructive) { confirmation = .unreferencedRecordings }
                                .tint(theme.cinnabar)
                                .disabled(!canClean)
                        }
                    }
                }
            }
            if snapshot == nil { pendingInventory }
        }
    }

    private var remindersSection: some View {
        let activeReminders = store.reminders.activeReminders
        let locked = store.isAppLocked || store.isScreenLocked
        return Section {
            Toggle("同步长期与周期提醒到 Apple 提醒事项", isOn: $prefs.syncDurableToAppleReminders)

            if let syncError = store.reminders.lastSyncError {
                Text("同步提示：\(syncError)")
                    .font(.caption)
                    .foregroundStyle(theme.amber)
            }

            if locked {
                Text("应用已锁定，解锁后查看或管理提醒。")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            } else {
                DisclosureGroup(isExpanded: $showsReminders) {
                    if activeReminders.isEmpty {
                        Text("暂无待触发的时间提醒。")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(activeReminders) { item in
                            reminderRow(item)
                        }
                    }
                } label: {
                    LabeledContent("待触发提醒") {
                        Text(activeReminders.isEmpty ? AppLS("无") : AppLS("\(activeReminders.count) 项"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
        } header: {
            Text("提醒与同步")
        } footer: {
            Text("长期与周期提醒默认单向同步至 Apple 提醒事项，方便离开 Mac 时由 iPhone / Apple Watch 兜底；短时一次性语境提醒始终留在本机。")
        }
    }

    private func reminderRow(_ item: ReminderItem) -> some View {
        LabeledContent {
            HStack(spacing: 6) {
                Button("延后 10 分钟") {
                    Task {
                        do {
                            _ = try await store.reminders.snoozeReminder(id: item.id, by: 600)
                        } catch {
                            actionError = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button("完成") {
                    Task {
                        do {
                            _ = try await store.reminders.completeReminder(id: item.id)
                        } catch {
                            actionError = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button("取消提醒", role: .destructive) {
                    Task {
                        await store.reminders.cancelReminder(id: item.id)
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .tint(theme.cinnabar)
            }
        } label: {
            HStack(spacing: 6) {
                Text(item.title)
                    .lineLimit(1)
                if item.status == .missedWhileAway {
                    Text("离开时错过")
                        .font(.caption2)
                        .foregroundStyle(theme.amber)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(theme.amberSoft, in: .capsule)
                }
            }
            Text(reminderSubtitle(for: item))
                .foregroundStyle(.secondary)
        }
    }

    private func reminderSubtitle(for item: ReminderItem) -> String {
        let timeString = item.fireAt.formatted(date: .abbreviated, time: .shortened)
        let recurrenceLabel: String = switch item.recurrence {
        case .once: AppLS("一次性")
        case .daily: AppLS("每天")
        case .weekly: AppLS("每周")
        case .interval: AppLS("周期")
        }
        let syncLabel: String = switch item.syncState {
        case .localOnly: item.tier == .shortContextual ? AppLS("短时本机") : AppLS("仅本机")
        case .pendingSync: AppLS("待同步")
        case .synced: AppLS("已同步 Apple 提醒")
        case .syncFailed: AppLS("同步失败")
        }
        return "\(timeString) · \(recurrenceLabel) · \(syncLabel)"
    }

    private var pendingInventory: some View {
        Text(scanning ? AppLS("正在统计占用空间…") : AppLS("暂无存储统计，可在总览中刷新。"))
            .font(.callout).foregroundStyle(.secondary)
    }

    private func size(_ bytes: UInt64?) -> some View {
        Text(bytes.map(InstrumentText.disk) ?? "—")
            .monospacedDigit().foregroundStyle(.secondary)
    }

    private func summary(for id: UUID) -> ConversationSummary? {
        store.allConversations.first { $0.id == id }
            ?? store.pendingDeletionConversation.flatMap { $0.summary.id == id ? $0.summary : nil }
    }

    private func detail(for summary: ConversationSummary) -> String {
        if summary.id == store.liveConversationID { return AppLS("正在实时通话") }
        let values = [summary.callCount > 0 ? AppLS("\(summary.callCount) 段通话") : nil,
                      summary.imageCount > 0 ? AppLS("\(summary.imageCount) 张图") : nil,
                      summary.documentCount > 0 ? AppLS("\(summary.documentCount) 份文档") : nil].compactMap { $0 }
        return values.isEmpty ? (summary.messageCount == 0 ? AppLS("新对话") : AppLS("\(summary.messageCount) 条记录")) : values.joined(separator: " · ")
    }

    private func canRemoveModel(_ name: String) -> Bool {
        guard !isResetDataBlocked, !store.residentModelIDs.contains(name) else { return false }
        if case .loading = store.bundleState { return false }
        guard let imported = try? savedModels.inventoryDirectoryURL() else { return true }
        let folder = MacDesktopActions.managedModelsDirectory().appendingPathComponent(name, isDirectory: true)
        let a = folder.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let b = imported.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        return !a.starts(with: b) && !b.starts(with: a)
    }

    private func canRemoveConversation(_ id: UUID) -> Bool {
        id != store.liveConversationID && (id != store.activeConversationID || !store.isGeneratingTurn)
    }

    private func scanStorage() async {
        scanning = true
        scanError = nil
        defer { if !Task.isCancelled { scanning = false } }
        do {
            let local = try await LocalStorageInventory.snapshot(in: MacDesktopActions.appSupportDirectory())
            try Task.checkCancellation()
            snapshot = local
        } catch is CancellationError { return } catch {
            if !Task.isCancelled { scanError = error.localizedDescription }
        }
    }

    private func confirm(_ target: Confirmation) {
        defer { refresh += 1 }
        do {
            switch target {
            case .model(let name):
                guard canRemoveModel(name) else { throw StoreActionRejection.invalidState }
                try LocalStorageInventory.deleteManagedModel(folderName: name, in: MacDesktopActions.managedModelsDirectory())
            case .conversation(let summary):
                guard canRemoveConversation(summary.id) else { throw StoreActionRejection.invalidState }
                try onDeleteConversation(summary.id)
            case .clearAmbientStream:
                guard canRemoveConversation(store.ambientStreamID) else { throw StoreActionRejection.invalidState }
                try onClearAmbientStream()
            case .unreferencedRecordings:
                guard !isResetDataBlocked else { throw StoreActionRejection.invalidState }
                try LocalStorageInventory.deleteUnreferencedLegacyRecordings(in: MacDesktopActions.appSupportDirectory(),
                                                                             retaining: store.conversation.retainedRecordings)
            case .clearAll:
                guard !isResetDataBlocked else { throw StoreActionRejection.invalidState }
                try onClearAllConversations()
            case .reset:
                guard !isResetDataBlocked else { throw StoreActionRejection.invalidState }
                onResetAllSettings()
            }
        } catch { actionError = error.localizedDescription }
    }

    private func revealAppSupportDirectory() {
        guard NSWorkspace.shared.open(MacDesktopActions.appSupportDirectory()) else {
            actionError = AppLS("数据文件夹尚未创建或无法访问。")
            return
        }
    }
}
