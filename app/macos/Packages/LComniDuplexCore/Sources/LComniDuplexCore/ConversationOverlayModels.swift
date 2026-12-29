import Foundation
import Observation

// MARK: - Dialogue-Triggered Overlay & Card Terminal States (`information-architecture.md`)

/// Attribution source for a spoken utterance (`I13`: user-side facts and actions come only from the user).
public enum UtteranceAttribution: String, Codable, Sendable, Equatable {
    case userMicrophone
    case systemAudio
    case modelOutput
    case uncertain

    /// Only user-attributed microphone speech may confirm, create, or mutate user facts/cards (`I13`).
    public var allowsUserFactOrAction: Bool {
        self == .userMicrophone
    }
}

/// Deterministic spoken response intents equivalent to clicking card actions.
public enum SpokenOverlayIntent: String, Sendable, Equatable {
    case confirm
    case dismiss
    case acknowledge
    case snooze

    private static let punctuationAndSpaces = CharacterSet.whitespacesAndNewlines
        .union(.punctuationCharacters)
        .union(.symbols)

    private static let confirmPhrases: Set<String> = [
        "好", "好的", "好呀", "好啊", "可以", "行", "行啊", "嗯好", "确认",
        "设好", "设好提醒", "添加", "加上", "加上吧", "转交", "转交处理", "完成",
        "ok", "okay", "yes", "sure", "confirm", "done", "add", "handoff"
    ]

    private static let dismissPhrases: Set<String> = [
        "不用", "不用了", "不需要", "算了", "取消", "先不了", "不要", "不添加", "不用提醒",
        "继续聊", "先不转交", "不转交",
        "no", "nothanks", "cancel", "dismiss", "skip", "nevermind", "keeptalking"
    ]

    private static let acknowledgePhrases: Set<String> = [
        "知道了", "知道", "明白", "明白了", "收到", "好的知道了", "嗯知道了",
        "gotit", "understood", "noted"
    ]

    private static let snoozePhrases: Set<String> = [
        "延后", "稍后", "稍后提醒", "等会", "等会儿", "过会", "过会儿", "晚点", "晚点再说",
        "延后10分钟", "延后十分钟", "过十分钟", "过10分钟",
        "snooze", "later", "remindmelater", "snooze10min"
    ]

    /// Matches concise, unambiguous spoken replies so voice and clicks share one deterministic contract.
    public static func parse(_ utterance: String) -> SpokenOverlayIntent? {
        let stripped = utterance
            .lowercased()
            .unicodeScalars
            .filter { !punctuationAndSpaces.contains($0) }
        let normalized = String(String.UnicodeScalarView(stripped))
        guard !normalized.isEmpty else { return nil }

        // Check normalized compact phrases (and also original whitespace-normalized English phrases).
        let spaced = utterance
            .lowercased()
            .trimmingCharacters(in: punctuationAndSpaces)

        if snoozePhrases.contains(normalized) || snoozePhrases.contains(spaced) {
            return .snooze
        }
        if dismissPhrases.contains(normalized) || dismissPhrases.contains(spaced) {
            return .dismiss
        }
        if acknowledgePhrases.contains(normalized) || acknowledgePhrases.contains(spaced) {
            return .acknowledge
        }
        if confirmPhrases.contains(normalized) || confirmPhrases.contains(spaced) {
            return .confirm
        }
        return nil
    }
}

/// Lifecycle category of a dialogue-triggered overlay or card.
public enum ConversationOverlayCategory: String, Codable, Sendable, Equatable {
    /// Non-mutating notice; collapses cleanly after acknowledgement, topic shift, or timeout.
    case informational
    /// Mutating proposal or action card; NEVER auto-executes on collapse/timeout and stays retrievable in history.
    case confirmation
    /// Waiting placeholder ("正在准备 / 正在整理"); transitions to `.failed` on timeout, never spins indefinitely.
    case waiting
}

/// How an overlay card was resolved by the user.
public enum OverlayResolutionSource: String, Codable, Sendable, Equatable {
    case click
    case voiceUser
}

/// Why an unhandled overlay collapsed out of the active bar.
public enum OverlayCollapseReason: String, Codable, Sendable, Equatable {
    case topicShifted
    case timedOut
    case superseded
}

/// State machine for a dialogue-triggered overlay card (`information-architecture.md` 对话拉起的浮层与卡片终态).
public enum ConversationOverlayState: Codable, Sendable, Equatable {
    case active
    case waiting(startedAt: Date)
    case confirmed(by: OverlayResolutionSource)
    case dismissed(by: OverlayResolutionSource)
    /// Collapsed out of the active surface without executing any pending action.
    case collapsed(reason: OverlayCollapseReason)
    /// Waiting timed out or failed; shows plain reason and next step.
    case failed(reason: String, nextStepHint: String)

    public var isVisible: Bool {
        switch self {
        case .active, .waiting, .failed: true
        case .confirmed, .dismissed, .collapsed: false
        }
    }

    public var isWaiting: Bool {
        if case .waiting = self { return true }
        return false
    }

    public var isFailed: Bool {
        if case .failed = self { return true }
        return false
    }

    public var isTerminal: Bool {
        switch self {
        case .confirmed, .dismissed, .collapsed, .failed: true
        case .active, .waiting: false
        }
    }

    public var isCollapsedUnhandled: Bool {
        if case .collapsed = self { return true }
        return false
    }
}

/// Concrete payload for overlays raised from a live or turn-based conversation.
public enum ConversationOverlayKind: Codable, Sendable, Equatable {
    /// Live turn-boundary specialist handoff (`L4`: never switches without explicit confirmation).
    case liveHandoff(targetModelID: String, targetModelName: String, reason: String)
    /// Implicit commitment or extracted reminder proposal (requires user confirmation).
    case reminderProposal(title: String, fireAt: Date, tier: ReminderTier, contextSnippet: String?)
    /// Oral addition to persona attention notes ("以后看到我……就……", requires user confirmation).
    case attentionNoteProposal(note: String)
    /// Uncertain user-preference candidate (`I13`: requires explicit confirmation before saving).
    case preferenceProposal(text: String)
    /// Due reminder surfaced as a card-first overlay.
    case dueReminder(reminderID: UUID, title: String)
    /// Waiting placeholder that must reach completion or timeout failure.
    case waitingTask(title: String, nextStepHint: String)
    /// Informational notice (e.g. handoff completed).
    case informationalNotice(headline: String, detail: String?)

    public var category: ConversationOverlayCategory {
        switch self {
        case .liveHandoff, .reminderProposal, .attentionNoteProposal, .preferenceProposal, .dueReminder:
            .confirmation
        case .waitingTask:
            .waiting
        case .informationalNotice:
            .informational
        }
    }

    /// Spoken confirmation ("好" / "不用") is restricted to lightweight cards (`I13`),
    /// explicitly excluding `L2` safety hard brakes and `I11` high-risk file/photo/web actions.
    public var allowsSpokenConfirmation: Bool {
        switch self {
        case .liveHandoff, .reminderProposal, .attentionNoteProposal, .preferenceProposal, .dueReminder, .informationalNotice:
            true
        case .waitingTask:
            false
        }
    }

    /// Plain-language headline shown on the card (`copy-i18n.md` examples).
    public var headline: String {
        switch self {
        case .liveHandoff(_, _, let reason):
            return CoreL10n.string("这段内容适合\(reason)，要结束当前通话并转交吗？")
        case .reminderProposal(let title, let fireAt, _, _):
            let clock = fireAt.formatted(date: .omitted, time: .shortened)
            return CoreL10n.string("是否在 \(clock) 提醒：\(title)？")
        case .attentionNoteProposal(let note):
            return CoreL10n.string("新增主动开口条件：“\(note)”")
        case .preferenceProposal(let text):
            return CoreL10n.string("是否记住这条偏好：“\(text)”？")
        case .dueReminder(_, let title):
            return CoreL10n.string("提醒到点：\(title)")
        case .waitingTask(let title, _):
            return title
        case .informationalNotice(let headline, _):
            return headline
        }
    }

    public var primaryActionTitle: String? {
        switch self {
        case .liveHandoff: CoreL10n.string("转交处理")
        case .reminderProposal: CoreL10n.string("设好提醒")
        case .attentionNoteProposal: CoreL10n.string("添加")
        case .preferenceProposal: CoreL10n.string("记住")
        case .dueReminder: CoreL10n.string("完成")
        case .waitingTask, .informationalNotice: nil
        }
    }

    public var secondaryActionTitle: String {
        switch self {
        case .liveHandoff: CoreL10n.string("继续聊")
        case .reminderProposal, .attentionNoteProposal, .preferenceProposal: CoreL10n.string("不用")
        case .dueReminder: CoreL10n.string("取消提醒")
        case .waitingTask: CoreL10n.string("停止等待")
        case .informationalNotice: CoreL10n.string("知道了")
        }
    }

    /// Default auto-collapse or timeout interval in seconds (`[待实测]` initial tuning values).
    public var defaultTimeoutSeconds: Int {
        switch category {
        case .informational: 45
        case .confirmation: 60
        case .waiting: 30
        }
    }
}

/// A dialogue-triggered overlay or card with a complete, explicit lifecycle.
public struct ConversationOverlayCard: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public let conversationID: UUID
    public let kind: ConversationOverlayKind
    public var state: ConversationOverlayState
    public let createdAt: Date
    public var updatedAt: Date
    public let timeoutSeconds: Int?

    public init(
        id: UUID = UUID(),
        conversationID: UUID,
        kind: ConversationOverlayKind,
        state: ConversationOverlayState? = nil,
        createdAt: Date = .now,
        updatedAt: Date? = nil,
        timeoutSeconds: Int? = nil
    ) {
        self.id = id
        self.conversationID = conversationID
        self.kind = kind
        if let state {
            self.state = state
        } else if kind.category == .waiting {
            self.state = .waiting(startedAt: createdAt)
        } else {
            self.state = .active
        }
        self.createdAt = createdAt
        self.updatedAt = updatedAt ?? createdAt
        self.timeoutSeconds = timeoutSeconds ?? kind.defaultTimeoutSeconds
    }

    public var category: ConversationOverlayCategory { kind.category }

    /// Unhandled confirmation cards remain retrievable in the conversation or Today stream after collapsing.
    public var isRetrievableInHistory: Bool {
        category == .confirmation && state.isCollapsedUnhandled
    }
}

/// Owns dialogue-triggered overlays across conversations, enforcing voice-equivalence contracts,
/// auto-collapse without executing pending confirmations, and bounded waiting timeouts.
@MainActor
@Observable
public final class ConversationOverlayController {
    public private(set) var cards: [ConversationOverlayCard] = []

    /// Maximum settled/collapsed cards kept in memory to keep the list bounded.
    private let maxStoredCards = 64

    public init() {}

    /// Presents a new dialogue-triggered overlay, superseding an existing active overlay in the same slot.
    @discardableResult
    public func present(
        _ kind: ConversationOverlayKind,
        in conversationID: UUID,
        timeoutSeconds: Int? = nil,
        at now: Date = .now
    ) -> ConversationOverlayCard {
        for index in cards.indices where cards[index].conversationID == conversationID && cards[index].state.isVisible {
            if shouldSupersede(existing: cards[index].kind, with: kind) {
                cards[index].state = .collapsed(reason: .superseded)
                cards[index].updatedAt = now
            }
        }
        let card = ConversationOverlayCard(
            conversationID: conversationID,
            kind: kind,
            createdAt: now,
            timeoutSeconds: timeoutSeconds
        )
        cards.append(card)
        trimHistoryIfNeeded()
        return card
    }

    /// Currently visible cards (active, waiting, or failed) for a conversation.
    public func visibleCards(for conversationID: UUID) -> [ConversationOverlayCard] {
        cards.filter { $0.conversationID == conversationID && $0.state.isVisible }
    }

    /// Active due-reminder cards across all conversations (card-first HUD delivery).
    public var activeDueReminderCards: [ConversationOverlayCard] {
        cards.filter { card in
            guard card.state == .active else { return false }
            if case .dueReminder = card.kind { return true }
            return false
        }
    }

    /// Top-most active live handoff suggestion for a conversation, if any.
    public func activeLiveHandoff(for conversationID: UUID) -> ConversationOverlayCard? {
        cards.last { card in
            card.conversationID == conversationID
                && card.state == .active
                && {
                    if case .liveHandoff = card.kind { return true }
                    return false
                }()
        }
    }

    /// Unhandled confirmation cards that collapsed (on topic shift or timeout) and can still be retrieved.
    public func retrievableCollapsedCards(for conversationID: UUID) -> [ConversationOverlayCard] {
        cards.filter { $0.conversationID == conversationID && $0.isRetrievableInHistory }
    }

    /// Looks up a card by ID.
    public func card(id: UUID) -> ConversationOverlayCard? {
        cards.first { $0.id == id }
    }

    /// Re-opens a collapsed unhandled confirmation card so the user can still act on it.
    @discardableResult
    public func reopenCollapsedCard(id: UUID, at now: Date = .now) -> ConversationOverlayCard? {
        guard let index = cards.firstIndex(where: { $0.id == id }),
              cards[index].isRetrievableInHistory else { return nil }
        cards[index].state = .active
        cards[index].updatedAt = now
        return cards[index]
    }

    /// Marks an active or failed card as confirmed or dismissed.
    @discardableResult
    public func settle(
        id: UUID,
        confirmed: Bool,
        by source: OverlayResolutionSource,
        at now: Date = .now
    ) -> ConversationOverlayCard? {
        guard let index = cards.firstIndex(where: { $0.id == id }) else { return nil }
        switch cards[index].state {
        case .active, .waiting, .failed:
            cards[index].state = confirmed ? .confirmed(by: source) : .dismissed(by: source)
            cards[index].updatedAt = now
            return cards[index]
        case .confirmed, .dismissed, .collapsed:
            return nil
        }
    }

    /// Settles all active/visible `.dueReminder` overlays for `reminderID` when resolved from any surface (`A-H5`).
    public func settleDueReminders(
        forReminderID reminderID: UUID,
        confirmed: Bool,
        by source: OverlayResolutionSource = .click,
        at now: Date = .now
    ) {
        for index in cards.indices {
            guard case .dueReminder(let id, _) = cards[index].kind, id == reminderID, cards[index].state.isVisible else {
                continue
            }
            cards[index].state = confirmed ? .confirmed(by: source) : .dismissed(by: source)
            cards[index].updatedAt = now
        }
    }

    /// Moves a waiting placeholder directly to `.failed` with a clear reason and next step.
    @discardableResult
    public func failWaitingCard(
        id: UUID,
        reason: String,
        nextStepHint: String? = nil,
        at now: Date = .now
    ) -> ConversationOverlayCard? {
        guard let index = cards.firstIndex(where: { $0.id == id }),
              cards[index].state.isWaiting else { return nil }
        let fallbackHint: String = if case .waitingTask(_, let hint) = cards[index].kind {
            hint
        } else {
            CoreL10n.string("可以重试，或改用其他方式。")
        }
        cards[index].state = .failed(reason: reason, nextStepHint: nextStepHint ?? fallbackHint)
        cards[index].updatedAt = now
        return cards[index]
    }

    /// Collapses active informational and confirmation cards when the topic shifts.
    /// Confirmation cards NEVER execute on collapse and stay retrievable in history; waiting cards keep running.
    public func collapseForTopicShift(in conversationID: UUID? = nil, at now: Date = .now) {
        for index in cards.indices {
            if let conversationID, cards[index].conversationID != conversationID { continue }
            guard cards[index].state == .active else { continue }
            cards[index].state = .collapsed(reason: .topicShifted)
            cards[index].updatedAt = now
        }
    }

    /// Enforces rule 2 (auto-collapse on timeout without executing confirmations) and rule 3 (waiting -> failed).
    @discardableResult
    public func expireTimedOutCards(at now: Date = .now) -> Int {
        var changed = 0
        for index in cards.indices {
            guard let timeout = cards[index].timeoutSeconds, timeout > 0 else { continue }
            let limit = TimeInterval(timeout)
            switch cards[index].state {
            case .waiting(let startedAt):
                if now.timeIntervalSince(startedAt) >= limit {
                    let hint: String = if case .waitingTask(_, let nextStep) = cards[index].kind {
                        nextStep
                    } else {
                        CoreL10n.string("可以重试，或改用其他方式。")
                    }
                    cards[index].state = .failed(reason: CoreL10n.string("等待超时，已停止等待。"), nextStepHint: hint)
                    cards[index].updatedAt = now
                    changed += 1
                }
            case .active:
                if now.timeIntervalSince(cards[index].updatedAt) >= limit {
                    cards[index].state = .collapsed(reason: .timedOut)
                    cards[index].updatedAt = now
                    changed += 1
                }
            case .confirmed, .dismissed, .collapsed, .failed:
                break
            }
        }
        return changed
    }

    /// Removes all overlays belonging to a conversation (used when deleting or leaving an `I5` temporary chat).
    public func clearConversation(_ conversationID: UUID) {
        cards.removeAll { $0.conversationID == conversationID }
    }

    private func shouldSupersede(existing: ConversationOverlayKind, with incoming: ConversationOverlayKind) -> Bool {
        switch (existing, incoming) {
        case (.liveHandoff, .liveHandoff):
            true
        case (.dueReminder(let a, _), .dueReminder(let b, _)):
            a == b
        case (.attentionNoteProposal(let a), .attentionNoteProposal(let b)):
            a == b
        case (.preferenceProposal(let a), .preferenceProposal(let b)):
            a == b
        default:
            false
        }
    }

    private func trimHistoryIfNeeded() {
        guard cards.count > maxStoredCards else { return }
        // Drop oldest terminal non-retrievable cards first so visible and retrievable confirmations survive.
        while cards.count > maxStoredCards {
            if let dropIndex = cards.firstIndex(where: { !$0.state.isVisible && !$0.isRetrievableInHistory }) {
                cards.remove(at: dropIndex)
            } else if let dropIndex = cards.firstIndex(where: { !$0.state.isVisible }) {
                cards.remove(at: dropIndex)
            } else {
                break
            }
        }
    }
}
