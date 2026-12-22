import Foundation
import SidelampDesign
import SidelampDuplexCore
import Observation
import SwiftUI

public enum WebSearchConfirmationState: Equatable, Sendable {
    case pending, allowed, fallbackLocal, offlineBlocked
}

public enum PersonalProposalKind: String, CaseIterable, Identifiable, Sendable {
    case photosTriage = "相册整理"
    case folderArchive = "文件夹归档"
    case calendarDraft = "日程与邮件草稿"
    public var id: String { rawValue }

    public var displayTitle: String {
        switch self {
        case .photosTriage: LS("相册整理")
        case .folderArchive: LS("文件夹归档")
        case .calendarDraft: LS("日程与邮件草稿")
        }
    }
}

/// Carrier 1 (Borderless Hairline Stream): ultra-light default-visible specialist dispatch & ActionTrace row
/// rendered above assistant replies (decoupled from `isDeveloperMode`, `I12`).
public struct ActionTraceGroupView: View {
    struct StepRow: Equatable {
        let icon: String
        let label: String
        let detail: String
        let readiness: SpecialistReadinessState
    }

    @Environment(\.sidelampTheme) private var theme
    @ScaledMetric(relativeTo: .caption2) private var dotDiameter: CGFloat = 5
    let summary: String
    let steps: [StepRow]
    let onOpenModelSwitcher: (() -> Void)?
    @State private var expanded = false

    public init(summary: String, steps: [(icon: String, label: String, detail: String)], onOpenModelSwitcher: (() -> Void)? = nil) {
        self.summary = summary
        self.steps = steps.map { StepRow(icon: $0.icon, label: $0.label, detail: $0.detail, readiness: .completed) }
        self.onOpenModelSwitcher = onOpenModelSwitcher
    }

    public init(trace: TurnActionTrace, summary: String? = nil, onOpenModelSwitcher: (() -> Void)? = nil) {
        self.summary = summary ?? trace.collapsedSummary ?? ""
        self.steps = Self.stepRows(from: trace)
        self.onOpenModelSwitcher = onOpenModelSwitcher
    }

    static func stepRows(from trace: TurnActionTrace) -> [StepRow] {
        trace.displaySteps.map { item in
            StepRow(icon: item.iconName, label: item.label, detail: item.detail, readiness: item.readiness)
        }
    }

    private var failedStep: StepRow? {
        steps.last { $0.readiness == .failed }
    }

    private var indicatorColor: Color {
        if steps.contains(where: { $0.readiness == .failed || $0.readiness == .fallback }) { return theme.amber }
        return theme.jade
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Button {
                guard !steps.isEmpty else { return }
                expanded.toggle()
            } label: {
                HStack(spacing: 6) {
                    Circle()
                        .fill(indicatorColor)
                        .frame(width: dotDiameter, height: dotDiameter)
                        .accessibilityHidden(true)
                    Text(summary)
                        .font(.caption)
                        .foregroundStyle(failedStep != nil ? theme.amber : theme.ink3)
                        .lineLimit(1)
                        .truncationMode(.tail)
                    if !steps.isEmpty {
                        Image(systemName: expanded ? "chevron.down" : "chevron.right")
                            .font(.system(size: 9, weight: .medium))
                            .foregroundStyle(theme.ink3.opacity(0.85))
                    }
                    Spacer(minLength: 0)
                }
                .padding(.vertical, 1)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(summary)
            .accessibilityHint(steps.isEmpty ? "" : (expanded ? LS("收起专才协作详情") : LS("展开查看专才协作详情")))

            if !expanded, let failed = failedStep, !failed.detail.isEmpty {
                HStack(spacing: 8) {
                    Text(failed.detail)
                        .font(.caption2)
                        .foregroundStyle(theme.ink2)
                        .fixedSize(horizontal: false, vertical: true)
                    if let onOpenModelSwitcher {
                        Button(L("换用其他模型"), action: onOpenModelSwitcher)
                            .sidelampTextAction(theme.jade)
                            .font(.caption2)
                    }
                }
                .padding(.leading, 11)
            }

            if expanded, !steps.isEmpty {
                VStack(alignment: .leading, spacing: 5) {
                    ForEach(Array(steps.enumerated()), id: \.offset) { _, step in
                        HStack(alignment: .firstTextBaseline, spacing: 6) {
                            Image(systemName: step.icon)
                                .font(.caption2)
                                .foregroundStyle((step.readiness == .fallback || step.readiness == .failed) ? theme.amber : theme.ink3)
                                .frame(width: 14)
                            Text(step.label)
                                .font(.caption.weight(.medium))
                                .foregroundStyle(theme.ink2)
                            if !step.detail.isEmpty {
                                Text(step.detail)
                                    .font(.caption)
                                    .foregroundStyle(theme.ink3)
                            }
                        }
                    }
                    if failedStep != nil, let onOpenModelSwitcher {
                        Button(L("换用其他模型"), action: onOpenModelSwitcher)
                            .sidelampTextAction(theme.jade)
                            .font(.caption2)
                            .padding(.top, 2)
                    }
                }
                .padding(.leading, 12)
                .overlay(alignment: .leading) {
                    Rectangle()
                        .fill(theme.line2)
                        .frame(width: 2)
                        .padding(.leading, 2)
                }
            }
        }
    }
}

/// Carrier 2 (Soft Tinted Capsule Strip): inline Global User Preference notice with Edit & timeless Undo.
public struct PreferenceInlineStrip: View {
    @Environment(\.sidelampTheme) private var theme
    @Binding var preferenceText: String?
    @Binding var isForgotten: Bool
    @State private var isEditing = false
    @State private var draft = ""

    public init(preferenceText: Binding<String?>, isForgotten: Binding<Bool>) {
        _preferenceText = preferenceText
        _isForgotten = isForgotten
    }

    public var body: some View {
        if isForgotten {
            HStack(spacing: 6) {
                Image(systemName: "checkmark.circle")
                    .font(.caption)
                    .foregroundStyle(theme.ink3)
                Text(L("已删除，不再记住"))
                    .font(.caption)
                    .foregroundStyle(theme.ink3)
                Spacer()
                Button(L("恢复示例")) {
                    preferenceText = LS("日常讨论优先给结论，使用简体中文")
                    isForgotten = false
                }
                .sidelampTextAction(theme.jade)
                .font(.caption2)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(theme.sunken, in: .capsule)
        } else if let text = preferenceText {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Image(systemName: "bookmark.fill")
                        .font(.caption2)
                        .foregroundStyle(theme.jade)
                    if isEditing {
                        TextField(L("编辑个人偏好…"), text: $draft)
                            .textFieldStyle(.plain)
                            .font(.caption)
                            .onSubmit(commitEdit)
                    } else {
                        Text(L("已记住：\(text)"))
                            .font(.caption)
                            .foregroundStyle(theme.ink)
                            .lineLimit(1)
                    }
                    Spacer(minLength: 6)
                    if isEditing {
                        Button(L("保存"), action: commitEdit)
                            .sidelampTextAction(theme.jade)
                            .font(.caption)
                        Button(L("取消")) { isEditing = false }
                            .sidelampTextAction(theme.ink2)
                            .font(.caption)
                    } else {
                        Button(L("编辑")) {
                            draft = text
                            isEditing = true
                        }
                        .sidelampTextAction(theme.jade)
                        .font(.caption)
                        Button(L("撤销")) {
                            preferenceText = nil
                            isForgotten = true
                        }
                        .sidelampTextAction(theme.ink2)
                        .font(.caption)
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(theme.jadeSoft, in: .capsule)
            }
        }
    }

    private func commitEdit() {
        let trimmed = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty { preferenceText = trimmed }
        isEditing = false
    }
}

/// Carrier 2 (Soft Tinted Capsule Strip): OCR low-confidence amber verification callout for scanned documents/reports.
public struct OCRConfidenceCallout: View {
    @Environment(\.sidelampTheme) private var theme

    public init() {}

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: "doc.text.viewfinder")
                    .font(.caption)
                    .foregroundStyle(theme.jade)
                Text(L("MiniCPM-OCR · 已提取体检单与表格"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(theme.ink)
                Spacer()
                Text(L("2 处需核对"))
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(theme.amber)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(theme.amberSoft, in: .capsule)
            }

            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 5) {
                GridRow {
                    Text(L("项目")).foregroundStyle(theme.ink2)
                    Text(L("识别结果")).foregroundStyle(theme.ink2)
                    Text(L("参考范围")).foregroundStyle(theme.ink2)
                }
                .font(.caption2.weight(.medium))
                SidelampHairline().gridCellUnsizedAxes(.horizontal)
                GridRow {
                    Text(L("空腹血糖"))
                    amberHighlight("6.4 mmol/L", hint: LS("原图反光，建议对照原图确认小数点"))
                    Text("3.9–6.1").foregroundStyle(theme.ink2)
                }
                GridRow {
                    Text(L("总胆固醇"))
                    Text("5.3 mmol/L")
                    Text("< 5.2").foregroundStyle(theme.ink2)
                }
                GridRow {
                    Text(L("检验日期印章"))
                    amberHighlight("2026-11-28", hint: LS("印章压字，建议核对日期"))
                    Text(L("手写/印章区")).foregroundStyle(theme.ink2)
                }
            }
            .font(.caption.monospacedDigit())

            Text(L("标黄的 2 处把握较低，建议对照原图核对。仅帮助理解，不能替代医生。"))
                .font(.caption2)
                .foregroundStyle(theme.ink3)
        }
        .padding(12)
        .sidelampCard()
    }

    private func amberHighlight(_ value: String, hint: String) -> some View {
        Text(value)
            .fontWeight(.semibold)
            .foregroundStyle(theme.amber)
            .padding(.horizontal, 5)
            .padding(.vertical, 1)
            .background(theme.amberSoft, in: .rect(cornerRadius: 4, style: .continuous))
            .help(hint)
    }
}

/// Carrier 2 (Soft Tinted Capsule Strip): Non-blocking turn-boundary specialist handoff bar above UnifiedWorkspaceComposer.
public struct LiveHandoffSuggestionBar: View {
    @Environment(\.sidelampTheme) private var theme
    let targetModelName: String
    let reason: String
    let onHandoff: () -> Void
    let onDismiss: () -> Void

    public init(targetModelName: String, reason: String, onHandoff: @escaping () -> Void, onDismiss: @escaping () -> Void) {
        self.targetModelName = targetModelName
        self.reason = reason
        self.onHandoff = onHandoff
        self.onDismiss = onDismiss
    }

    public var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "arrow.triangle.branch")
                .font(.caption)
                .foregroundStyle(theme.jade)
            Text(L("这段内容适合\(reason)，要结束当前通话并转交吗？"))
                .font(.caption)
                .foregroundStyle(theme.ink)
                .lineLimit(1)
                .help(L("将交给 \(targetModelName) 处理"))
            Spacer(minLength: 6)
            Button(L("继续聊"), action: onDismiss)
                .sidelampSecondaryPill()
                .controlSize(.small)
            Button(L("转交处理"), action: onHandoff)
                .sidelampProminentPill()
                .controlSize(.small)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .sidelampCard(cornerRadius: 12, fill: theme.raised, borderColor: theme.jade.opacity(0.35))
    }
}

/// Renders active dialogue-triggered overlay cards with explicit terminal states
/// (`information-architecture.md`: 对话拉起的浮层与卡片终态).
public struct ConversationOverlayStrip: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    let onFailure: (String) -> Void
    let onOpenModelSwitcher: (() -> Void)?
    @State private var busyCardIDs: Set<UUID> = []

    public init(
        store: DuplexSessionStore,
        onFailure: @escaping (String) -> Void,
        onOpenModelSwitcher: (() -> Void)? = nil
    ) {
        self.store = store
        self.onFailure = onFailure
        self.onOpenModelSwitcher = onOpenModelSwitcher
    }

    public var body: some View {
        let cards = store.visibleOverlays
        if !cards.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                ForEach(cards) { card in
                    cardView(card)
                        .transition(.opacity)
                }
            }
            .animation(.easeOut(duration: 0.2), value: cards.map(\.id))
        }
    }

    @ViewBuilder
    private func cardView(_ card: ConversationOverlayCard) -> some View {
        let isBusy = busyCardIDs.contains(card.id)
        switch card.state {
        case .waiting:
            HStack(spacing: 8) {
                ProgressView()
                    .controlSize(.mini)
                Text(card.kind.headline)
                    .font(.caption)
                    .foregroundStyle(theme.ink)
                    .lineLimit(3)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .layoutPriority(1)
                Button(card.kind.secondaryActionTitle) {
                    store.dismissOverlay(id: card.id)
                }
                .sidelampSecondaryPill()
                .controlSize(.small)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .sidelampCard(cornerRadius: 11, fill: theme.raised, borderColor: theme.line)

        case .failed(let reason, let nextStepHint):
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.callout)
                    .foregroundStyle(theme.amber)
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(card.kind.headline)：\(reason)")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(theme.ink)
                        .lineLimit(3)
                    if !nextStepHint.isEmpty {
                        Text(nextStepHint)
                            .font(.caption2)
                            .foregroundStyle(theme.ink2)
                            .lineLimit(2)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .layoutPriority(1)
                HStack(spacing: 6) {
                    if let onOpenModelSwitcher, !store.isLiveNonEnded {
                        Button(L("换用其他模型"), action: onOpenModelSwitcher)
                            .sidelampSecondaryPill()
                    }
                    Button(L("知道了")) {
                        store.dismissOverlay(id: card.id)
                    }
                    .sidelampProminentPill()
                }
                .controlSize(.small)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .sidelampCard(cornerRadius: 11, fill: theme.amberSoft, borderColor: theme.amber.opacity(0.45))

        case .active:
            activeCardView(card, isBusy: isBusy)

        case .confirmed, .dismissed, .collapsed:
            EmptyView()
        }
    }

    @ViewBuilder
    private func activeCardView(_ card: ConversationOverlayCard, isBusy: Bool) -> some View {
        switch card.kind {
        case .liveHandoff(_, let modelName, let reason):
            LiveHandoffSuggestionBar(
                targetModelName: modelName,
                reason: reason,
                onHandoff: { runAsync(card.id) { try await store.confirmOverlay(id: card.id) } },
                onDismiss: { store.dismissOverlay(id: card.id) }
            )
            .disabled(isBusy)

        case .dueReminder(_, let title):
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: "bell.badge.fill")
                    .font(.callout)
                    .foregroundStyle(theme.amber)
                Text(L("提醒到点：\(title)"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(theme.ink)
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .layoutPriority(1)
                HStack(spacing: 6) {
                    Button(L("延后 10 分钟")) {
                        runAsync(card.id) { try await store.snoozeDueReminderOverlay(id: card.id) }
                    }
                    .sidelampSecondaryPill()
                    Button(L("完成")) {
                        runAsync(card.id) { try await store.confirmOverlay(id: card.id) }
                    }
                    .sidelampProminentPill()
                    Button(L("取消提醒")) {
                        runAsync(card.id) {
                            if case .dueReminder(let reminderID, _) = card.kind {
                                await store.reminders.cancelReminder(id: reminderID)
                            }
                            store.dismissOverlay(id: card.id)
                        }
                    }
                    .sidelampTextAction(theme.ink3)
                }
                .controlSize(.small)
                .disabled(isBusy)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .sidelampCard(cornerRadius: 11, fill: theme.amberSoft.opacity(0.85), borderColor: theme.amber.opacity(0.45))

        case .reminderProposal(_, _, _, let snippet):
            confirmationRow(
                icon: "bell.and.waves.left.and.right",
                tint: theme.amber,
                headline: card.kind.headline,
                detail: snippet,
                primaryTitle: card.kind.primaryActionTitle ?? LS("确认"),
                secondaryTitle: card.kind.secondaryActionTitle,
                isBusy: isBusy,
                onConfirm: { runAsync(card.id) { try await store.confirmOverlay(id: card.id) } },
                onDismiss: { store.dismissOverlay(id: card.id) }
            )

        case .attentionNoteProposal:
            confirmationRow(
                icon: "sparkles",
                tint: theme.jade,
                headline: card.kind.headline,
                detail: LS("确认后会写入当前场景人设的「可以主动开口的情况」。"),
                primaryTitle: card.kind.primaryActionTitle ?? LS("添加"),
                secondaryTitle: card.kind.secondaryActionTitle,
                isBusy: isBusy,
                onConfirm: { runAsync(card.id) { try await store.confirmOverlay(id: card.id) } },
                onDismiss: { store.dismissOverlay(id: card.id) }
            )

        case .preferenceProposal:
            confirmationRow(
                icon: "bookmark.fill",
                tint: theme.jade,
                headline: card.kind.headline,
                detail: LS("确认后会记入本机个人偏好。"),
                primaryTitle: card.kind.primaryActionTitle ?? LS("记住"),
                secondaryTitle: card.kind.secondaryActionTitle,
                isBusy: isBusy,
                onConfirm: { runAsync(card.id) { try await store.confirmOverlay(id: card.id) } },
                onDismiss: { store.dismissOverlay(id: card.id) }
            )

        case .informationalNotice(let headline, let detail):
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: "info.circle")
                    .font(.callout)
                    .foregroundStyle(theme.jade)
                VStack(alignment: .leading, spacing: 2) {
                    Text(headline)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(theme.ink)
                        .lineLimit(3)
                    if let detail, !detail.isEmpty {
                        Text(detail)
                            .font(.caption2)
                            .foregroundStyle(theme.ink2)
                            .lineLimit(2)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .layoutPriority(1)
                Button(L("知道了")) {
                    store.dismissOverlay(id: card.id)
                }
                .sidelampSecondaryPill()
                .controlSize(.small)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .sidelampCard(cornerRadius: 11, fill: theme.raised, borderColor: theme.line)

        case .waitingTask:
            EmptyView()
        }
    }

    private func confirmationRow(
        icon: String,
        tint: Color,
        headline: String,
        detail: String?,
        primaryTitle: String,
        secondaryTitle: String,
        isBusy: Bool,
        onConfirm: @escaping () -> Void,
        onDismiss: @escaping () -> Void
    ) -> some View {
        HStack(alignment: .center, spacing: 10) {
            Image(systemName: icon)
                .font(.callout)
                .foregroundStyle(tint)
            VStack(alignment: .leading, spacing: 2) {
                Text(headline)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(theme.ink)
                    .lineLimit(3)
                if let detail, !detail.isEmpty {
                    Text(detail)
                        .font(.caption2)
                        .foregroundStyle(theme.ink2)
                        .lineLimit(2)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .layoutPriority(1)
            HStack(spacing: 6) {
                Button(secondaryTitle, action: onDismiss)
                    .sidelampSecondaryPill()
                Button(primaryTitle, action: onConfirm)
                    .sidelampProminentPill()
            }
            .controlSize(.small)
            .disabled(isBusy)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .sidelampCard(cornerRadius: 11, fill: theme.raised, borderColor: tint.opacity(0.4))
        .accessibilityHint(L("也可以直接口头说“好”或“不用”"))
    }

    private func runAsync(_ id: UUID, _ operation: @escaping () async throws -> Void) {
        guard !busyCardIDs.contains(id) else { return }
        busyCardIDs.insert(id)
        Task {
            defer { busyCardIDs.remove(id) }
            do {
                try await operation()
            } catch {
                onFailure(error.localizedDescription)
            }
        }
    }
}

/// Collapsed unhandled confirmation cards kept retrievable inside the owning conversation / Today stream
/// (`information-architecture.md` rule 2: never auto-executed, recoverable after auto-collapse).
struct RetrievableCollapsedOverlaysStrip: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    @State private var expanded = false

    var body: some View {
        let collapsed = store.retrievableCollapsedOverlays
        if !collapsed.isEmpty {
            DisclosureGroup(isExpanded: $expanded) {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(collapsed) { card in
                        HStack(spacing: 8) {
                            Text(card.kind.headline)
                                .font(.caption)
                                .foregroundStyle(theme.ink2)
                                .lineLimit(2)
                                .layoutPriority(1)
                            Spacer(minLength: 6)
                            Button(L("重新打开")) {
                                store.reopenCollapsedOverlay(id: card.id)
                            }
                            .sidelampSecondaryPill()
                            .controlSize(.small)
                        }
                    }
                }
                .padding(.top, 6)
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "tray")
                        .font(.caption)
                        .foregroundStyle(theme.amber)
                    Text(L("已收起 \(collapsed.count) 条未处理的确认卡片"))
                        .font(.caption.weight(.medium))
                        .foregroundStyle(theme.ink2)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .sidelampCard(cornerRadius: 10, fill: theme.sunken, borderColor: theme.line)
        }
    }
}

/// Carrier 3 (Single-Border Confirmation Card): High-risk personal action proposal + native Batch Review Sheet.
public struct PersonalActionProposalCard: View {
    @Environment(\.sidelampTheme) private var theme
    @Binding var selectedKind: PersonalProposalKind
    @Binding var appliedUndoable: Bool
    @State private var showsBatchSheet = false
    @State private var statusMessage: String?

    public init(selectedKind: Binding<PersonalProposalKind>, appliedUndoable: Binding<Bool>) {
        _selectedKind = selectedKind
        _appliedUndoable = appliedUndoable
    }

    private var summaryTitle: String {
        switch selectedKind {
        case .photosTriage: LS("建议将 18 张票据截图归入「票据」相簿，并将 3 张重复/闭眼连拍移入“最近删除”")
        case .folderArchive: LS("建议重命名并归档「下载」中的 12 个文件，不覆盖同名文件，执行后可撤回")
        case .calendarDraft: LS("已起草「周四项目复盘」日程与会后邮件草稿，确认后在对应应用中打开，绝不自动发送")
        }
    }

    private var previewItems: [(badge: String, text: String)] {
        switch selectedKind {
        case .photosTriage:
            [(LS("归入票据"), LS("IMG_4821.PNG · 电子发票 ¥1,280.00")),
             (LS("连拍择优"), LS("保留 IMG_4903（清晰），将 2 张闭眼移入最近删除")),
             (LS("过期截屏"), LS("IMG_4790.PNG · 快递取件码（已过期 14 天）"))]
        case .folderArchive:
            [(LS("归档"), LS("invoice_03.pdf → 财务票据/2026-12-差旅发票.pdf")),
             (LS("归档"), LS("report_v2_final.pdf → 工作文档/2026-12-体检对照.pdf")),
             (LS("清理"), LS("installer_old.dmg → 移入系统废纸篓"))]
        case .calendarDraft:
            [(LS("日历"), LS("本周四 14:30–15:15 · Sidelamp UI 评审")),
             (LS("邮件草稿"), LS("收件人：团队列表 · 仅在邮件应用打开草稿，不自动发信"))]
        }
    }

    private var primaryActionTitle: String {
        switch selectedKind {
        case .photosTriage, .folderArchive: LS("确认整理")
        case .calendarDraft: LS("打开草稿与确认")
        }
    }

    private var itemCount: Int {
        switch selectedKind {
        case .photosTriage: 21
        case .folderArchive: 12
        case .calendarDraft: 2
        }
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "exclamationmark.circle.fill")
                    .foregroundStyle(theme.amber)
                Text(L("待你确认 · 整理建议"))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(theme.amber)
                Spacer()
                Picker(L("提案示例"), selection: $selectedKind) {
                    ForEach(PersonalProposalKind.allCases) { kind in
                        Text(kind.displayTitle).tag(kind)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .controlSize(.mini)
                .fixedSize()
            }

            Text(summaryTitle)
                .font(.callout.weight(.medium))
                .foregroundStyle(theme.ink)
                .fixedSize(horizontal: false, vertical: true)

            VStack(alignment: .leading, spacing: 5) {
                ForEach(Array(previewItems.enumerated()), id: \.offset) { _, row in
                    HStack(spacing: 8) {
                        Text(row.badge)
                            .font(.caption2.weight(.medium))
                            .foregroundStyle(theme.jade)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(theme.jadeSoft, in: .capsule)
                        Text(row.text)
                            .font(.caption)
                            .foregroundStyle(theme.ink2)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }
            }

            if let message = statusMessage {
                HStack(spacing: 8) {
                    Text(message)
                        .font(.caption)
                        .foregroundStyle(theme.jade)
                    Spacer()
                    if appliedUndoable {
                        Button(L("撤回上一步")) {
                            appliedUndoable = false
                            statusMessage = LS("已撤回这次整理。")
                        }
                        .sidelampTextAction(theme.ink2)
                        .font(.caption)
                    }
                }
            }

            HStack(spacing: 8) {
                Button(L("查看全部 \(itemCount) 项与微调")) {
                    showsBatchSheet = true
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Spacer()

                Button(L("取消")) {
                    appliedUndoable = false
                    statusMessage = LS("已取消，未做任何改动。")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button(primaryActionTitle) {
                    appliedUndoable = true
                    statusMessage = selectedKind == .calendarDraft
                        ? LS("已在邮件中打开草稿，不会自动发送。")
                        : LS("已整理完成，清理项仅移入废纸篓或最近删除，可随时撤回。")
                }
                .sidelampProminentPill()
                .controlSize(.small)
            }
        }
        .padding(12)
        .sidelampCard(borderColor: theme.amber.opacity(0.45))
        .sheet(isPresented: $showsBatchSheet) {
            BatchProposalReviewSheet(kind: selectedKind) { count in
                appliedUndoable = true
                statusMessage = LS("已按你的勾选整理 \(count) 项，可随时撤回。")
            }
        }
    }
}

/// Native sheet for item-by-item batch review & micro-adjustment (`查看全部 N 项与微调`).
public struct BatchProposalReviewSheet: View {
    private struct Item: Identifiable {
        let id = UUID()
        var included: Bool
        let category: String
        let beforeText: String
        let afterText: String
    }

    @Environment(\.dismiss) private var dismiss
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.sidelampMetrics) private var metrics
    let kind: PersonalProposalKind
    let onApply: (Int) -> Void

    @State private var items: [Item]

    public init(kind: PersonalProposalKind, onApply: @escaping (Int) -> Void) {
        self.kind = kind
        self.onApply = onApply
        switch kind {
        case .photosTriage:
            _items = State(initialValue: [
                Item(included: true, category: LS("归入「票据」"), beforeText: LS("IMG_4821.PNG · 差旅电子发票"), afterText: LS("相簿：票据")),
                Item(included: true, category: LS("归入「票据」"), beforeText: LS("IMG_4835.PNG · 体检收费单"), afterText: LS("相簿：票据")),
                Item(included: true, category: LS("连拍择优"), beforeText: LS("IMG_4901/4902（闭眼/虚焦）"), afterText: LS("保留 IMG_4903，其余移入最近删除")),
                Item(included: true, category: LS("截屏大扫除"), beforeText: LS("IMG_4790.PNG · 过期取件码"), afterText: LS("移入系统“最近删除”")),
                Item(included: false, category: LS("截屏大扫除"), beforeText: LS("IMG_4812.PNG · Wi-Fi 密码便签"), afterText: LS("默认不勾选，供你复核"))
            ])
        case .folderArchive:
            _items = State(initialValue: [
                Item(included: true, category: LS("重命名归档"), beforeText: LS("下载/invoice_03.pdf"), afterText: LS("财务票据/2026-12-差旅发票.pdf")),
                Item(included: true, category: LS("重命名归档"), beforeText: LS("下载/report_v2_final.pdf"), afterText: LS("工作文档/2026-12-体检对照.pdf")),
                Item(included: true, category: LS("重命名归档"), beforeText: LS("下载/scan_0091.pdf"), afterText: LS("合同扫描/2026-11-租房协议.pdf")),
                Item(included: true, category: LS("移入废纸篓"), beforeText: LS("下载/installer_old.dmg"), afterText: LS("系统废纸篓（可恢复）"))
            ])
        case .calendarDraft:
            _items = State(initialValue: [
                Item(included: true, category: LS("新建日程"), beforeText: LS("周四 14:30–15:15"), afterText: LS("Sidelamp UI 评审（工作历）")),
                Item(included: true, category: LS("邮件草稿"), beforeText: LS("收件人：团队列表"), afterText: LS("在邮件 App 打开草稿（绝不自动发信）"))
            ])
        }
    }

    private var selectedCount: Int { items.filter(\.included).count }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(L("\(kind.displayTitle) · 逐项核对与微调"))
                        .font(.headline)
                    Text(L("所有清理仅移入系统废纸篓或照片“最近删除”，绝不静默硬删或自动发信。"))
                        .font(.caption)
                        .foregroundStyle(theme.ink2)
                }
                Spacer()
                Button(L("关闭")) { dismiss() }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .keyboardShortcut(.cancelAction)
            }

            List {
                ForEach($items) { $item in
                    HStack(spacing: 10) {
                        Toggle("", isOn: $item.included)
                            .labelsHidden()
                        Text(item.category)
                            .font(.caption2.weight(.medium))
                            .foregroundStyle(theme.jade)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(theme.jadeSoft, in: .capsule)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(item.beforeText).font(.callout)
                            Text("→ \(item.afterText)").font(.caption).foregroundStyle(theme.ink2)
                        }
                        Spacer()
                    }
                    .padding(.vertical, 2)
                }
            }
            .listStyle(.inset(alternatesRowBackgrounds: true))
            .frame(minHeight: 240)
            .clipShape(.rect(cornerRadius: 8, style: .continuous))

            HStack {
                Text(L("已勾选 \(selectedCount) / \(items.count) 项"))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(theme.ink2)
                Spacer()
                Button(L("取消")) { dismiss() }
                    .buttonStyle(.bordered)
                    .controlSize(.regular)
                Button(L("执行已选 \(selectedCount) 项")) {
                    onApply(selectedCount)
                    dismiss()
                }
                .sidelampProminentPill()
                .controlSize(.regular)
                .disabled(selectedCount == 0)
            }
        }
        .padding(20)
        .frame(idealWidth: metrics.dialogIdealWidth)
        .presentationSizing(.fitted)
        .background(theme.surface)
        .foregroundStyle(theme.ink)
    }
}

/// Carrier 3 (Single-Border Confirmation Card): Per-request confirmed Web Search respecting I3 offline mode.
public struct WebSearchConfirmationCard: View {
    @Environment(\.sidelampTheme) private var theme
    let query: String
    let isOffline: Bool
    @Binding var state: WebSearchConfirmationState

    public init(query: String, isOffline: Bool, state: Binding<WebSearchConfirmationState>) {
        self.query = query
        self.isOffline = isOffline
        _state = state
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: isOffline ? "wifi.slash" : "globe")
                    .foregroundStyle(isOffline ? theme.cinnabar : theme.amber)
                Text(isOffline ? LS("离线模式已暂停联网搜索") : LS("待你确认 · 联网搜索"))
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(isOffline ? theme.cinnabar : theme.amber)
                Spacer()
                if state != .pending {
                    Button(L("重置")) { state = .pending }
                        .sidelampTextAction(theme.ink3)
                        .font(.caption2)
                }
            }

            if isOffline {
                Text(L("当前处于离线模式，已取消联网搜索，将直接根据已有知识回答。"))
                    .font(.caption)
                    .foregroundStyle(theme.ink)
            } else {
                switch state {
                case .pending:
                    Text(L("这个问题需要联网查询最新信息，只会发送搜索词“\(query)”，不会附带对话内容和其他文件。"))
                        .font(.callout)
                        .foregroundStyle(theme.ink)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack(spacing: 8) {
                        Spacer()
                        Button(L("不联网，直接回答")) { state = .fallbackLocal }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        Button(L("允许这次搜索")) { state = .allowed }
                            .sidelampProminentPill()
                            .controlSize(.small)
                    }
                case .allowed:
                    Label(L("已按你的确认搜索“\(query)”，本次查询已记入最近 7 天联网记录。"), systemImage: "checkmark.circle")
                        .font(.caption)
                        .foregroundStyle(theme.jade)
                case .fallbackLocal:
                    Label(L("未联网，直接根据已有知识继续回答。"), systemImage: "shield")
                        .font(.caption)
                        .foregroundStyle(theme.ink2)
                case .offlineBlocked:
                    Label(L("当前处于离线模式，已取消联网搜索，直接根据已有知识回答。"), systemImage: "wifi.slash")
                        .font(.caption)
                        .foregroundStyle(theme.cinnabar)
                }
            }
        }
        .padding(12)
        .sidelampCard(borderColor: (isOffline ? theme.cinnabar : theme.amber).opacity(0.45))
    }
}

#if DEBUG
#Preview("浮层与卡片终态 · 确认、转交与超时失败", traits: .sizeThatFitsLayout) {
    PreviewStage(.ready) { store in
        VStack(alignment: .leading, spacing: 12) {
            ConversationOverlayStrip(store: store, onFailure: { _ in }, onOpenModelSwitcher: {})
            ActionTraceGroupView(
                trace: TurnActionTrace(specialistDispatches: [
                    SpecialistDispatchStep(
                        modelID: ModelCatalog.ocr10.id,
                        modelDisplayName: "MiniCPM-OCR",
                        actionSummary: SpecialistDispatchStep.makeSummary(
                            modelDisplayName: "MiniCPM-OCR",
                            taskDescription: "识别表格",
                            readiness: .failed
                        ),
                        detail: "等待超时，已停止等待。可以重试，或换用其他模型。",
                        readiness: .failed
                    )
                ]),
                onOpenModelSwitcher: {}
            )
            RetrievableCollapsedOverlaysStrip(store: store)
        }
        .padding(20)
        .frame(idealWidth: 560)
        .task {
            let now = Date.now
            store.presentOverlay(.attentionNoteProposal(note: "我分心刷手机时，轻声提醒我回到手头的事。"), at: now)
            let waitCard = store.presentOverlay(
                .waitingTask(title: "正在整理刚才的文档要点", nextStepHint: "可以重试，或换用其他模型。"),
                timeoutSeconds: 10,
                at: now.addingTimeInterval(-30)
            )
            _ = waitCard
            let collapsed = store.presentOverlay(
                .reminderProposal(
                    title: "给张总回电话",
                    fireAt: now.addingTimeInterval(1800),
                    tier: .shortContextual,
                    contextSnippet: "提到 15:00 给张总回电话"
                ),
                timeoutSeconds: 10,
                at: now.addingTimeInterval(-30)
            )
            _ = collapsed
            store.expireTimedOutOverlays(at: now)
        }
    }
}
#endif
