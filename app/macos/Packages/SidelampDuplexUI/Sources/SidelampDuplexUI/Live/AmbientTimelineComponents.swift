import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

// MARK: - Gentle Time-of-Day Rhythm Dividers (Today / Ambient Stream)

/// Four warm daytime/evening rhythm segments used inside the pinned Today / Ambient Stream
/// instead of harsh raw timestamps (`design-system.md`).
enum AmbientTimePeriod: String, CaseIterable, Hashable, Sendable {
    case morning = "上午"
    case noon = "中午"
    case afternoon = "下午"
    case evening = "晚间"

    public var displayTitle: String {
        switch self {
        case .morning: LS("上午")
        case .noon: LS("中午")
        case .afternoon: LS("下午")
        case .evening: LS("晚间")
        }
    }

    static func forHour(_ hour: Int) -> AmbientTimePeriod {
        switch hour {
        case 5..<11: .morning
        case 11..<14: .noon
        case 14..<18: .afternoon
        default: .evening
        }
    }
}

struct AmbientRhythmDividerModel: Equatable, Sendable {
    let label: String
    let timeTick: String
}

enum AmbientRhythmTimelineBuilder {
    private struct BucketKey: Equatable {
        let dayStart: Date
        let period: AmbientTimePeriod
    }

    static func entryDate(for entry: TimelineEntry) -> Date? {
        switch entry {
        case .turnMessage(let message): message.createdAt
        case .modelSwitch(let event): event.timestamp
        case .liveEntry(let live): live.createdAt
        case .liveSessionCard(let recording): recording.createdAt
        }
    }

    /// Maps the first entry of each time-of-day shift to its warm rhythm divider label and light `HH:mm` tick.
    /// Entries with `nil` timestamps never fabricate dates.
    static func dividers(
        for timeline: [TimelineEntry],
        isAmbientStream: Bool,
        now: Date = .now,
        calendar: Calendar = .current
    ) -> [UUID: AmbientRhythmDividerModel] {
        guard isAmbientStream, !timeline.isEmpty else { return [:] }
        var result: [UUID: AmbientRhythmDividerModel] = [:]
        var previousKey: BucketKey?

        for entry in timeline {
            guard let date = entryDate(for: entry) else { continue }
            let dayStart = calendar.startOfDay(for: date)
            let hour = calendar.component(.hour, from: date)
            let period = AmbientTimePeriod.forHour(hour)
            let key = BucketKey(dayStart: dayStart, period: period)
            guard key != previousKey else { continue }
            previousKey = key

            let label = dayQualifiedLabel(date: date, period: period, now: now, calendar: calendar)
            let minute = calendar.component(.minute, from: date)
            let tick = String(format: "%02d:%02d", hour, minute)
            result[entry.id] = AmbientRhythmDividerModel(label: label, timeTick: tick)
        }
        return result
    }

    private static func dayQualifiedLabel(
        date: Date,
        period: AmbientTimePeriod,
        now: Date,
        calendar: Calendar
    ) -> String {
        if calendar.isDate(date, inSameDayAs: now) {
            return period.displayTitle
        }
        if let yesterday = calendar.date(byAdding: .day, value: -1, to: now),
           calendar.isDate(date, inSameDayAs: yesterday) {
            return LS("昨天 · \(period.displayTitle)")
        }
        let month = calendar.component(.month, from: date)
        let day = calendar.component(.day, from: date)
        return LS("\(month)月\(day)日 · \(period.displayTitle)")
    }
}

struct AmbientRhythmDividerView: View {
    @Environment(\.sidelampTheme) private var theme
    let model: AmbientRhythmDividerModel

    var body: some View {
        HStack(spacing: 10) {
            SidelampHairline()
            HStack(spacing: 5) {
                Circle()
                    .fill(theme.jade.opacity(0.45))
                    .frame(width: 4, height: 4)
                    .accessibilityHidden(true)
                Text(model.label)
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(theme.ink2)
                Text(model.timeTick)
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(theme.ink3)
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 3)
            .background(theme.sunken.opacity(0.75), in: .capsule)
            .fixedSize()
            SidelampHairline()
        }
        .padding(.vertical, 2)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(L("时段：\(model.label) \(model.timeTick)"))
    }
}

// MARK: - Inline Reminder Filtering & Warm Note-Style Cards (Strict I5 Isolation)

enum AmbientReminderFilter {
    /// Returns active reminders linked to the currently viewed conversation, strictly empty in `I5` temporary chats.
    /// Urgent states (`.triggered`, `.missedWhileAway`) appear ahead of upcoming `.pending` / `.snoozed` reminders.
    static func activeLinkedReminders(
        from items: [ReminderItem],
        activeConversationID: UUID,
        ambientStreamID: UUID,
        isViewingAmbientStream: Bool,
        isTemporary: Bool
    ) -> [ReminderItem] {
        guard !isTemporary else { return [] }
        let linked = items.filter { item in
            guard item.status.isActive else { return false }
            if isViewingAmbientStream {
                return item.conversationID == nil || item.conversationIsAmbientStream || item.conversationID == ambientStreamID
            }
            return item.conversationID == activeConversationID
        }
        return linked.sorted { lhs, rhs in
            let lhsUrgent = lhs.status == .triggered || lhs.status == .missedWhileAway
            let rhsUrgent = rhs.status == .triggered || rhs.status == .missedWhileAway
            if lhsUrgent != rhsUrgent { return lhsUrgent }
            return lhs.fireAt < rhs.fireAt
        }
    }
}

/// Warm note-style inline reminder card with quick actions (`延后 10 分钟` / `已完成` / `取消`).
/// Strictly omitted in `I5` temporary conversations by callers.
public struct InlineReminderCardView: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.displayScale) private var displayScale
    let item: ReminderItem
    let isBusy: Bool
    let onSnoozeTenMinutes: () -> Void
    let onComplete: () -> Void
    let onCancel: () -> Void

    public init(
        item: ReminderItem,
        isBusy: Bool = false,
        onSnoozeTenMinutes: @escaping () -> Void,
        onComplete: @escaping () -> Void,
        onCancel: @escaping () -> Void
    ) {
        self.item = item
        self.isBusy = isBusy
        self.onSnoozeTenMinutes = onSnoozeTenMinutes
        self.onComplete = onComplete
        self.onCancel = onCancel
    }

    private var isUrgent: Bool {
        item.status == .triggered || item.status == .missedWhileAway
    }

    private var accentColor: Color {
        isUrgent ? theme.amber : theme.jade
    }

    private var cardFill: Color {
        isUrgent ? theme.amberSoft.opacity(0.85) : theme.raised
    }

    private var cardBorder: Color {
        isUrgent ? theme.amber.opacity(0.45) : theme.line
    }

    private var statusBadgeText: String {
        switch item.status {
        case .triggered:
            return LS("已到点")
        case .missedWhileAway:
            if let elapsed = item.missedElapsedSeconds, elapsed > 0 {
                return LS("离开时错过 · \(Self.compactDuration(elapsed))前")
            }
            return LS("离开时错过")
        case .snoozed:
            return LS("已延后 · \(Self.formattedFireTime(item.fireAt))")
        case .pending:
            return Self.formattedFireTime(item.fireAt)
        case .completed:
            return LS("已完成")
        case .cancelled:
            return LS("已取消")
        }
    }

    private var metaLine: String {
        var parts: [String] = []
        switch item.recurrence {
        case .once: break
        case .daily: parts.append(LS("每天"))
        case .weekly: parts.append(LS("每周"))
        case .interval: parts.append(LS("周期提醒"))
        }
        switch item.tier {
        case .shortContextual:
            parts.append(LS("仅本机提醒"))
        case .durableRecurring:
            switch item.syncState {
            case .synced: parts.append(LS("已同步 Apple 提醒事项"))
            case .pendingSync: parts.append(LS("同步中"))
            case .syncFailed: parts.append(LS("仅本机（同步未完成）"))
            case .localOnly: parts.append(LS("长期提醒"))
            }
        }
        return parts.joined(separator: " · ")
    }

    public var body: some View {
        let shape = RoundedRectangle(cornerRadius: 11, style: .continuous)
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Image(systemName: isUrgent ? "bell.badge.fill" : "bell.fill")
                    .font(.caption)
                    .foregroundStyle(accentColor)
                Text(item.title)
                    .font(.callout.weight(.medium))
                    .foregroundStyle(theme.ink)
                    .fixedSize(horizontal: false, vertical: true)
                    .layoutPriority(1)
                Spacer(minLength: 6)
                Text(statusBadgeText)
                    .font(.caption2.monospacedDigit().weight(.medium))
                    .foregroundStyle(isUrgent ? theme.amber : theme.ink2)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(
                        isUrgent ? theme.amberSoft : theme.sunken,
                        in: .capsule
                    )
                    .fixedSize()
            }

            if let snippet = item.contextSnippet, !snippet.isEmpty {
                Text(snippet)
                    .font(.caption)
                    .foregroundStyle(theme.ink2)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
            }

            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) {
                    metaLabel
                    Spacer(minLength: 6)
                    actionButtons
                }
                VStack(alignment: .leading, spacing: 6) {
                    metaLabel
                    actionButtons
                }
            }
        }
        .padding(.leading, 11)
        .overlay(alignment: .leading) {
            RoundedRectangle(cornerRadius: 1.5, style: .continuous)
                .fill(accentColor.opacity(isUrgent ? 0.9 : 0.65))
                .frame(width: 3)
                .padding(.vertical, 2)
                .accessibilityHidden(true)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(cardFill, in: shape)
        .overlay {
            shape
                .strokeBorder(cardBorder, lineWidth: 1 / max(displayScale, 1))
                .allowsHitTesting(false)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(L("提醒：\(item.title)，\(statusBadgeText)"))
    }

    private var metaLabel: some View {
        Text(metaLine)
            .font(.caption2)
            .foregroundStyle(theme.ink3)
            .lineLimit(1)
    }

    private var actionButtons: some View {
        HStack(spacing: 6) {
            Button(L("延后 10 分钟"), action: onSnoozeTenMinutes)
                .sidelampSecondaryPill()
            if isUrgent {
                Button(L("完成"), action: onComplete)
                    .sidelampProminentPill()
            } else {
                Button(L("完成"), action: onComplete)
                    .sidelampSecondaryPill()
            }
            Button(L("取消提醒"), action: onCancel)
                .sidelampTextAction(theme.ink3)
        }
        .controlSize(.small)
        .disabled(isBusy)
    }

    /// Interface-language fire time (今天 / 明天 / 月日 + 24h clock), shared with the sidebar reminders popover.
    static func formattedFireTime(_ date: Date, now: Date = .now, calendar: Calendar = .current) -> String {
        let hour = calendar.component(.hour, from: date)
        let minute = calendar.component(.minute, from: date)
        let clock = String(format: "%02d:%02d", hour, minute)
        if calendar.isDate(date, inSameDayAs: now) {
            return LS("今天 \(clock)")
        }
        if let tomorrow = calendar.date(byAdding: .day, value: 1, to: now),
           calendar.isDate(date, inSameDayAs: tomorrow) {
            return LS("明天 \(clock)")
        }
        let month = calendar.component(.month, from: date)
        let day = calendar.component(.day, from: date)
        return LS("\(month)月\(day)日 \(clock)")
    }

    private static func compactDuration(_ seconds: Int) -> String {
        if seconds >= 3600 {
            let hours = seconds / 3600
            let mins = (seconds % 3600) / 60
            return mins > 0 ? LS("\(hours) 小时 \(mins) 分钟") : LS("\(hours) 小时")
        }
        if seconds >= 60 {
            return LS("\(seconds / 60) 分钟")
        }
        return LS("\(seconds) 秒")
    }
}

// MARK: - Subtle Presence Return, Away Catch-Up & Hard-Brake Manual Resume Strips

struct PresenceTimelineBannerStrip: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    let onFailure: (String) -> Void
    @State private var isResuming = false

    var body: some View {
        if let away = store.pendingAwayReturnSummary {
            awayReturnBanner(away)
        } else if store.requiresManualPresenceResume, store.lifecycle != .paused {
            manualHardBrakeBanner
        } else if let prompt = store.pendingAmbientReturnPrompt {
            ambientReturnPromptBanner(prompt)
        } else if store.isYieldedForAudioContention {
            audioContentionStrip
        }
    }

    private func awayReturnBanner(_ summary: AwayReturnSummary) -> some View {
        let needsResume = summary.requiresManualResume || store.requiresManualPresenceResume
        // Temporary chats never echo reminder titles (`I5`); they only state what needs attention.
        let headline = store.isTemporary
            ? (needsResume
               ? LS("当前为临时对话，需手动确认后再恢复聆听。")
               : (store.supportsReminders ? LS("离开期间有错过的提醒，可在「今日」中查看。") : LS("离开期间已暂停，回到桌前可继续。")))
            : summary.headline
        let resumeLabel = store.stepDownReason == .headphoneUnplugged ? LS("外放继续") : LS("继续")

        return HStack(alignment: .center, spacing: 10) {
            Image(systemName: needsResume ? "hand.raised.circle.fill" : "bell.badge.fill")
                .font(.callout)
                .foregroundStyle(theme.amber)

            VStack(alignment: .leading, spacing: 3) {
                Text(headline)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(theme.ink)
                    .fixedSize(horizontal: false, vertical: true)
                if store.supportsReminders, !store.isTemporary, summary.missedReminders.count > 1 {
                    let titles = summary.missedReminders.prefix(3).map { "「\($0.title)」" }.joined(separator: "、")
                    Text(L("错过的提醒：\(titles)"))
                        .font(.caption2)
                        .foregroundStyle(theme.ink2)
                        .lineLimit(2)
                }
            }
            .layoutPriority(1)

            Spacer(minLength: 6)

            HStack(spacing: 6) {
                if needsResume {
                    Button(L("暂不恢复")) {
                        store.dismissAwayReturnSummary()
                    }
                    .sidelampSecondaryPill()
                    .disabled(isResuming)

                    Button(isResuming ? LS("正在恢复…") : resumeLabel) {
                        confirmHardBrakeResume()
                    }
                    .sidelampProminentPill()
                    .disabled(isResuming || store.currentPressure == .critical)
                } else {
                    Button(L("知道了")) {
                        store.dismissAwayReturnSummary()
                    }
                    .sidelampSecondaryPill()
                }
            }
            .controlSize(.small)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .sidelampCard(
            cornerRadius: 11,
            fill: needsResume ? theme.amberSoft : theme.raised,
            borderColor: needsResume ? theme.amber.opacity(0.45) : theme.line
        )
    }

    private var manualHardBrakeBanner: some View {
        let message = store.stepDownReason.map { RuntimeCopy.stepDownMessage($0, supportsReminders: store.supportsReminders) }
            ?? LS("监听已因安全保护暂停，请由你手动确认后再继续。")
        let actionTitle = store.stepDownReason == .headphoneUnplugged ? LS("外放继续") : LS("继续")

        return HStack(spacing: 10) {
            Image(systemName: "pause.circle.fill")
                .font(.callout)
                .foregroundStyle(theme.amber)
            Text(message)
                .font(.caption)
                .foregroundStyle(theme.ink)
                .fixedSize(horizontal: false, vertical: true)
                .layoutPriority(1)
            Spacer(minLength: 6)
            Button(isResuming ? LS("正在恢复…") : actionTitle) {
                confirmHardBrakeResume()
            }
            .sidelampProminentPill()
            .controlSize(.small)
            .disabled(isResuming || store.currentPressure == .critical)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .sidelampCard(
            cornerRadius: 11,
            fill: theme.amberSoft,
            borderColor: theme.amber.opacity(0.45)
        )
    }

    private func ambientReturnPromptBanner(_ prompt: AmbientReturnPrompt) -> some View {
        HStack(spacing: 10) {
            Image(systemName: "waveform")
                .font(.caption.weight(.medium))
                .foregroundStyle(theme.jade)
            Text(prompt.headline)
                .font(.caption)
                .foregroundStyle(theme.ink)
                .fixedSize(horizontal: false, vertical: true)
                .layoutPriority(1)
            Spacer(minLength: 6)
            HStack(spacing: 6) {
                Button(L("先不了")) {
                    store.dismissAmbientReturnPrompt()
                }
                .sidelampTextAction(theme.ink2)

                Button(prompt.actionLabel) {
                    do { try store.confirmReturnToContinuousAmbient() }
                    catch { onFailure(error.localizedDescription) }
                }
                .sidelampProminentPill()
            }
            .controlSize(.small)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .sidelampCard(
            cornerRadius: 11,
            fill: theme.jadeSoft.opacity(0.75),
            borderColor: theme.jade.opacity(0.35)
        )
    }

    private var audioContentionStrip: some View {
        HStack(spacing: 8) {
            Image(systemName: "speaker.slash")
                .font(.caption)
                .foregroundStyle(theme.ink2)
            Text(RuntimeCopy.stepDownMessage(.audioContention(source: store.audioContentionSource)))
                .font(.caption)
                .foregroundStyle(theme.ink2)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .sidelampCard(cornerRadius: 10, fill: theme.sunken, borderColor: theme.line)
    }

    private func confirmHardBrakeResume() {
        guard !isResuming else { return }
        isResuming = true
        Task {
            defer { isResuming = false }
            do {
                try await store.confirmResumePresenceAfterHardBrake()
            } catch {
                onFailure(error.localizedDescription)
            }
        }
    }
}
