import Foundation
import Observation

// MARK: - Hybrid Two-Tier Time-Aware Reminder Models (`memory-agent-routing.md` Section 0)

/// Two-tier reminder separation:
/// - `.shortContextual`: one-shot short timer staying strictly local in App + Omni context (never polluting Apple Reminders).
/// - `.durableRecurring`: persisted locally across restarts and synced by default to Apple Reminders via `SystemReminderSyncing`.
public enum ReminderTier: String, CaseIterable, Identifiable, Codable, Sendable, Equatable {
    case shortContextual
    case durableRecurring

    public var id: String { rawValue }
}

public enum ReminderRecurrence: Codable, Sendable, Equatable {
    case once
    case daily(hour: Int, minute: Int)
    case weekly(weekday: Int, hour: Int, minute: Int)
    case interval(seconds: TimeInterval)

    public var isRecurring: Bool {
        if case .once = self { return false }
        return true
    }

    /// Computes the next occurrence strictly after `referenceDate`.
    public func nextFireDate(after referenceDate: Date, calendar: Calendar = .current) -> Date? {
        switch self {
        case .once:
            return nil
        case .interval(let seconds):
            guard seconds.isFinite, seconds > 0 else { return nil }
            return referenceDate.addingTimeInterval(max(1, seconds))
        case .daily(let hour, let minute):
            var components = DateComponents()
            components.hour = min(23, max(0, hour))
            components.minute = min(59, max(0, minute))
            components.second = 0
            return calendar.nextDate(after: referenceDate, matching: components, matchingPolicy: .nextTime)
        case .weekly(let weekday, let hour, let minute):
            var components = DateComponents()
            components.weekday = min(7, max(1, weekday))
            components.hour = min(23, max(0, hour))
            components.minute = min(59, max(0, minute))
            components.second = 0
            return calendar.nextDate(after: referenceDate, matching: components, matchingPolicy: .nextTime)
        }
    }
}

public enum ReminderStatus: String, Codable, Sendable, Equatable {
    case pending
    case triggered
    case snoozed
    case completed
    case cancelled
    case missedWhileAway

    public var isActive: Bool {
        switch self {
        case .pending, .triggered, .snoozed, .missedWhileAway: true
        case .completed, .cancelled: false
        }
    }
}

public enum ReminderSyncState: String, Codable, Sendable, Equatable {
    /// Always used for `.shortContextual`, or for `.durableRecurring` when Apple Reminders sync is off.
    case localOnly
    case pendingSync
    case synced
    case syncFailed
}

public struct ReminderItem: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public var title: String
    public var contextSnippet: String?
    public var tier: ReminderTier
    public var fireAt: Date
    public var originalFireAt: Date
    public var recurrence: ReminderRecurrence
    public var status: ReminderStatus
    /// Linked conversation (either the pinned Ambient Stream or a Topic Chat).
    public var conversationID: UUID?
    public var conversationIsAmbientStream: Bool
    /// External EventKit identifier (always `nil` for `.shortContextual`).
    public var externalSystemID: String?
    public var syncState: ReminderSyncState
    public let createdAt: Date
    public var updatedAt: Date
    public var completedAt: Date?
    public var snoozeCount: Int
    public var politeDeferralCount: Int
    /// Elapsed seconds past `fireAt` if missed while locked/away.
    public var missedElapsedSeconds: Int?

    public init(
        id: UUID = UUID(),
        title: String,
        contextSnippet: String? = nil,
        tier: ReminderTier,
        fireAt: Date,
        originalFireAt: Date? = nil,
        recurrence: ReminderRecurrence = .once,
        status: ReminderStatus = .pending,
        conversationID: UUID? = nil,
        conversationIsAmbientStream: Bool = false,
        externalSystemID: String? = nil,
        syncState: ReminderSyncState = .localOnly,
        createdAt: Date = .now,
        updatedAt: Date? = nil,
        completedAt: Date? = nil,
        snoozeCount: Int = 0,
        politeDeferralCount: Int = 0,
        missedElapsedSeconds: Int? = nil
    ) {
        self.id = id
        self.title = title
        self.contextSnippet = contextSnippet
        self.tier = tier
        self.fireAt = fireAt
        self.originalFireAt = originalFireAt ?? fireAt
        self.recurrence = recurrence
        self.status = status
        self.conversationID = conversationID
        self.conversationIsAmbientStream = conversationIsAmbientStream
        self.externalSystemID = tier == .shortContextual ? nil : externalSystemID
        self.syncState = tier == .shortContextual ? .localOnly : syncState
        self.createdAt = createdAt
        self.updatedAt = updatedAt ?? createdAt
        self.completedAt = completedAt
        self.snoozeCount = snoozeCount
        self.politeDeferralCount = politeDeferralCount
        self.missedElapsedSeconds = missedElapsedSeconds
    }
}

/// Elapsed-time away/wake catch-up context injected back into Omni and the UI when returning to the desk.
public struct AwayCatchUpContext: Codable, Sendable, Equatable {
    public let awayStartedAt: Date
    public let returnedAt: Date
    public let elapsedSeconds: Int
    public let missedReminders: [ReminderItem]
    public let upcomingReminders: [ReminderItem]
    public let omniContextSummary: String

    public init(
        awayStartedAt: Date,
        returnedAt: Date,
        elapsedSeconds: Int,
        missedReminders: [ReminderItem],
        upcomingReminders: [ReminderItem],
        omniContextSummary: String
    ) {
        self.awayStartedAt = awayStartedAt
        self.returnedAt = returnedAt
        self.elapsedSeconds = elapsedSeconds
        self.missedReminders = missedReminders
        self.upcomingReminders = upcomingReminders
        self.omniContextSummary = omniContextSummary
    }
}

/// Decision produced when tapping a system reminder notification under Invariant `I8` (App Lock guard).
public enum ReminderNotificationNavigationDecision: Sendable, Equatable {
    /// `I8`: App is locked; authenticate first and keep target pending until unlocked.
    case requireUnlockFirst(reminderID: UUID, targetConversationID: UUID?)
    /// App is unlocked; safe to navigate directly to the linked conversation.
    case openConversation(reminderID: UUID, targetConversationID: UUID?)
    /// Reminder does not exist or has already been cancelled.
    case ignoredNotFound
}

public struct PendingReminderNavigation: Sendable, Equatable {
    public let reminderID: UUID
    public let conversationID: UUID?

    public init(reminderID: UUID, conversationID: UUID?) {
        self.reminderID = reminderID
        self.conversationID = conversationID
    }
}

// MARK: - Injectable System Reminder Sync Contract (EventKit in App/)

/// Abstract system reminders bridge implemented via EventKit in `App/`.
/// `SidelampDuplexCore` never imports EventKit directly.
@MainActor
public protocol SystemReminderSyncing: AnyObject {
    /// Creates or updates a `.durableRecurring` reminder in Apple Reminders and returns its external identifier.
    func upsertSystemReminder(_ item: ReminderItem) async throws -> String
    /// Marks a synced system reminder as completed.
    func completeSystemReminder(externalID: String) async throws
    /// Removes or cancels a synced system reminder.
    func removeSystemReminder(externalID: String) async throws
}

@MainActor
public final class NoOpSystemReminderSync: SystemReminderSyncing {
    public init() {}
    public func upsertSystemReminder(_ item: ReminderItem) async throws -> String { item.id.uuidString }
    public func completeSystemReminder(externalID: String) async throws {}
    public func removeSystemReminder(externalID: String) async throws {}
}

// MARK: - Hybrid Two-Tier ReminderStore

@MainActor
@Observable
public final class ReminderStore {
    public let persistenceURL: URL?
    @ObservationIgnored public var systemSync: (any SystemReminderSyncing)?

    public private(set) var items: [ReminderItem] = []
    /// Default `true` (`state-and-invariants.md`: `reminderSyncApple`); applies ONLY to `.durableRecurring`.
    public var syncDurableToAppleReminders: Bool = true
    /// `I8`: when `true`, tapping a notification requires unlocking before opening the linked conversation.
    public var isAppLocked: Bool = false
    public private(set) var pendingLockedNotification: PendingReminderNavigation?
    public private(set) var lastAwayCatchUp: AwayCatchUpContext?
    public private(set) var lastSyncError: String?
    public private(set) var persistenceError: String?

    @ObservationIgnored private var pendingRemovalTasks: [Task<Void, Never>] = []
    @ObservationIgnored private let manager = FileManager.default
    @ObservationIgnored private let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.dateEncodingStrategy = .iso8601
        return e
    }()
    @ObservationIgnored private let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .iso8601
        return d
    }()
    /// Fired whenever an active reminder transitions out of triggered/missed state from any surface (`A-H5`).
    @ObservationIgnored public var onReminderResolved: (@MainActor (_ reminderID: UUID, _ confirmed: Bool) -> Void)?

    public init(
        persistenceURL: URL? = nil,
        systemSync: (any SystemReminderSyncing)? = nil,
        syncDurableToAppleReminders: Bool = true
    ) {
        self.persistenceURL = persistenceURL
        self.systemSync = systemSync
        self.syncDurableToAppleReminders = syncDurableToAppleReminders
        loadPersistedDurableReminders()
    }

    public var activeReminders: [ReminderItem] {
        items.filter { $0.status.isActive }.sorted { $0.fireAt < $1.fireAt }
    }

    public var upcomingReminders: [ReminderItem] {
        items.filter { $0.status == .pending || $0.status == .snoozed }.sorted { $0.fireAt < $1.fireAt }
    }

    /// Nearest upcoming reminder for MenuBarExtra / HUD preview.
    public var nextUpcomingReminder: ReminderItem? {
        upcomingReminders.first
    }

    /// Schedules a new reminder while enforcing `I5` (forbidden in temporary chats) and two-tier boundaries.
    @discardableResult
    public func scheduleReminder(
        title: String,
        contextSnippet: String? = nil,
        tier: ReminderTier,
        fireAt: Date,
        recurrence: ReminderRecurrence = .once,
        conversationID: UUID? = nil,
        conversationIsAmbientStream: Bool = false,
        isTemporaryConversation: Bool = false,
        now: Date = .now
    ) async throws -> ReminderItem {
        // I5: Temporary conversations strictly forbid creating any reminder.
        guard !isTemporaryConversation else {
            throw StoreActionRejection.temporaryConversationForbidsReminders
        }
        let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanTitle.isEmpty else { throw StoreActionRejection.invalidState }
        // Track 1 short contextual reminders are strictly one-shot local timers.
        if tier == .shortContextual, recurrence.isRecurring {
            throw StoreActionRejection.invalidState
        }

        let cleanSnippet = contextSnippet?.trimmingCharacters(in: .whitespacesAndNewlines)
        var item = ReminderItem(
            title: cleanTitle,
            contextSnippet: cleanSnippet?.isEmpty == true ? nil : cleanSnippet,
            tier: tier,
            fireAt: fireAt,
            originalFireAt: fireAt,
            recurrence: recurrence,
            status: .pending,
            conversationID: conversationID,
            conversationIsAmbientStream: conversationIsAmbientStream,
            externalSystemID: nil,
            syncState: (tier == .durableRecurring && syncDurableToAppleReminders && systemSync != nil) ? .pendingSync : .localOnly,
            createdAt: now,
            updatedAt: now
        )
        items.append(item)
        if tier == .durableRecurring {
            persistDurableReminders()
            if syncDurableToAppleReminders, let systemSync {
                do {
                    let externalID = try await systemSync.upsertSystemReminder(item)
                    if let idx = items.firstIndex(where: { $0.id == item.id }), items[idx].status != .cancelled {
                        items[idx].externalSystemID = externalID
                        items[idx].syncState = .synced
                        items[idx].updatedAt = now
                        item = items[idx]
                        lastSyncError = nil
                        persistDurableReminders()
                    } else {
                        // Reminder was cancelled/deleted while upsert was in flight: clean up the orphan immediately.
                        try? await systemSync.removeSystemReminder(externalID: externalID)
                        if let idx = items.firstIndex(where: { $0.id == item.id }) {
                            item = items[idx]
                        }
                    }
                } catch {
                    if let idx = items.firstIndex(where: { $0.id == item.id }), items[idx].status != .cancelled {
                        items[idx].syncState = .syncFailed
                        item = items[idx]
                        persistDurableReminders()
                    }
                    lastSyncError = error.localizedDescription
                }
            }
        }
        return item
    }

    /// Evaluates reminders due at `now`. When `deferPolitely` is `true` (e.g. user speaking or in a meeting),
    /// due reminders are nudged forward politely instead of interrupting.
    @discardableResult
    public func evaluateDueReminders(
        now: Date = .now,
        deferPolitely: Bool = false,
        politeDeferralSeconds: TimeInterval = 15
    ) -> [ReminderItem] {
        var triggered: [ReminderItem] = []
        var mutatedDurable = false
        for index in items.indices {
            guard items[index].status == .pending || items[index].status == .snoozed,
                  items[index].fireAt <= now else { continue }
            if deferPolitely {
                let deferral = politeDeferralSeconds.isFinite ? max(1, politeDeferralSeconds) : 15
                items[index].fireAt = now.addingTimeInterval(deferral)
                items[index].politeDeferralCount += 1
                items[index].updatedAt = now
            } else {
                items[index].status = .triggered
                items[index].updatedAt = now
                triggered.append(items[index])
            }
            if items[index].tier == .durableRecurring { mutatedDurable = true }
        }
        if mutatedDurable { persistDurableReminders() }
        return triggered
    }

    /// Snoozes an active reminder forward by `duration` seconds and syncs durable items.
    @discardableResult
    public func snoozeReminder(id: UUID, by duration: TimeInterval, now: Date = .now) async throws -> ReminderItem {
        guard let index = items.firstIndex(where: { $0.id == id }), items[index].status.isActive else {
            throw StoreActionRejection.invalidState
        }
        guard duration.isFinite, duration > 0 else { throw StoreActionRejection.invalidState }
        items[index].fireAt = now.addingTimeInterval(max(1, duration))
        items[index].status = .snoozed
        items[index].snoozeCount += 1
        items[index].missedElapsedSeconds = nil
        items[index].updatedAt = now
        var updated = items[index]
        if updated.tier == .durableRecurring {
            persistDurableReminders()
            if syncDurableToAppleReminders, let systemSync {
                do {
                    let externalID = try await systemSync.upsertSystemReminder(updated)
                    if let currentIdx = items.firstIndex(where: { $0.id == id }), items[currentIdx].status != .cancelled {
                        items[currentIdx].externalSystemID = externalID
                        items[currentIdx].syncState = .synced
                        updated = items[currentIdx]
                        persistDurableReminders()
                        lastSyncError = nil
                    } else {
                        try? await systemSync.removeSystemReminder(externalID: externalID)
                        if let currentIdx = items.firstIndex(where: { $0.id == id }) {
                            updated = items[currentIdx]
                        }
                    }
                } catch {
                    if let currentIdx = items.firstIndex(where: { $0.id == id }), items[currentIdx].status != .cancelled {
                        items[currentIdx].syncState = .syncFailed
                        updated = items[currentIdx]
                        persistDurableReminders()
                    }
                    lastSyncError = error.localizedDescription
                }
            }
        }
        onReminderResolved?(id, true)
        return updated
    }

    /// Completes an active reminder.
    /// - One-shot reminders transition to `.completed` and complete their synced system item if any.
    /// - Recurring durable reminders record `completedAt` and advance `fireAt` to the next scheduled occurrence.
    @discardableResult
    public func completeReminder(id: UUID, now: Date = .now, calendar: Calendar = .current) async throws -> ReminderItem {
        guard let index = items.firstIndex(where: { $0.id == id }), items[index].status.isActive else {
            throw StoreActionRejection.invalidState
        }
        let externalID = items[index].externalSystemID
        let tier = items[index].tier
        items[index].completedAt = now
        items[index].missedElapsedSeconds = nil
        items[index].updatedAt = now

        if let nextFire = items[index].recurrence.nextFireDate(after: now, calendar: calendar) {
            items[index].fireAt = nextFire
            items[index].status = .pending
            items[index].snoozeCount = 0
            var updated = items[index]
            if tier == .durableRecurring {
                persistDurableReminders()
                if syncDurableToAppleReminders, let systemSync {
                    do {
                        let syncedID = try await systemSync.upsertSystemReminder(updated)
                        if let currentIdx = items.firstIndex(where: { $0.id == id }), items[currentIdx].status != .cancelled {
                            items[currentIdx].externalSystemID = syncedID
                            items[currentIdx].syncState = .synced
                            updated = items[currentIdx]
                            persistDurableReminders()
                            lastSyncError = nil
                        } else {
                            try? await systemSync.removeSystemReminder(externalID: syncedID)
                            if let currentIdx = items.firstIndex(where: { $0.id == id }) {
                                updated = items[currentIdx]
                            }
                        }
                    } catch {
                        if let currentIdx = items.firstIndex(where: { $0.id == id }), items[currentIdx].status != .cancelled {
                            items[currentIdx].syncState = .syncFailed
                            updated = items[currentIdx]
                            persistDurableReminders()
                        }
                        lastSyncError = error.localizedDescription
                    }
                }
            }
            onReminderResolved?(id, true)
            return updated
        } else {
            items[index].status = .completed
            let completed = items[index]
            if tier == .durableRecurring {
                persistDurableReminders()
                if let externalID, let systemSync {
                    do {
                        try await systemSync.completeSystemReminder(externalID: externalID)
                        lastSyncError = nil
                    } catch {
                        lastSyncError = error.localizedDescription
                    }
                }
            }
            onReminderResolved?(id, true)
            return completed
        }
    }

    /// Permanently cancels a reminder (including recurring ones) and removes it from Apple Reminders if synced.
    public func cancelReminder(id: UUID, now: Date = .now) async {
        guard let externalID = cancelReminderSync(id: id, now: now) else { return }
        guard let systemSync else { return }
        do {
            try await systemSync.removeSystemReminder(externalID: externalID)
            lastSyncError = nil
        } catch {
            lastSyncError = error.localizedDescription
        }
    }

    /// `I9`: Cancels all active reminders linked to a deleted topic conversation and removes synced Apple Reminders.
    @discardableResult
    public func cancelPendingReminders(forConversationID conversationID: UUID, now: Date = .now) async -> [UUID] {
        let result = cancelPendingRemindersSync(forConversationID: conversationID, now: now)
        if let systemSync {
            for externalID in result.externalIDsToRemove {
                do {
                    try await systemSync.removeSystemReminder(externalID: externalID)
                    lastSyncError = nil
                } catch {
                    lastSyncError = error.localizedDescription
                }
            }
        }
        return result.cancelledIDs
    }

    /// Synchronous `I9` cancellation used by synchronous conversation-deletion callbacks;
    /// immediately updates in-memory + durable disk state and schedules async EventKit removal.
    @discardableResult
    public func cancelPendingRemindersSchedulingSystemCleanup(
        forConversationID conversationID: UUID,
        now: Date = .now
    ) -> [UUID] {
        let result = cancelPendingRemindersSync(forConversationID: conversationID, now: now)
        if let systemSync, !result.externalIDsToRemove.isEmpty {
            let ids = result.externalIDsToRemove
            let task = Task { @MainActor [weak self] in
                for externalID in ids {
                    do {
                        try await systemSync.removeSystemReminder(externalID: externalID)
                        self?.lastSyncError = nil
                    } catch {
                        self?.lastSyncError = error.localizedDescription
                    }
                }
            }
            pendingRemovalTasks.append(task)
        }
        return result.cancelledIDs
    }

    /// `I9`: Clears every reminder (including standalone items with `conversationID == nil`) during a full privacy wipe.
    public func clearAllRemindersSchedulingSystemCleanup(now: Date = .now) {
        let externalIDs = items.compactMap { $0.status.isActive ? $0.externalSystemID : nil }
        let resolvedIDs = items.map(\.id)
        items.removeAll()
        pendingLockedNotification = nil
        lastAwayCatchUp = nil
        if let persistenceURL {
            try? FileManager.default.removeItem(at: persistenceURL)
        }
        for id in resolvedIDs { onReminderResolved?(id, false) }
        if let systemSync, !externalIDs.isEmpty {
            let task = Task { @MainActor [weak self] in
                for externalID in externalIDs {
                    do {
                        try await systemSync.removeSystemReminder(externalID: externalID)
                        self?.lastSyncError = nil
                    } catch {
                        self?.lastSyncError = error.localizedDescription
                    }
                }
            }
            pendingRemovalTasks.append(task)
        }
        _ = now
    }

    /// Awaits all background EventKit removal tasks scheduled by synchronous conversation deletions.
    public func flushPendingSystemSyncTasks() async {
        let tasks = pendingRemovalTasks
        pendingRemovalTasks.removeAll()
        for task in tasks { await task.value }
    }

    /// Records elapsed away/sleep/lock time on return and marks any overdue reminders as `.missedWhileAway`,
    /// producing an `AwayCatchUpContext` ready to inject into Omni and the desktop UI.
    @discardableResult
    public func recordAwayReturn(
        awayStartedAt: Date,
        returnedAt: Date = .now,
        upcomingWindowSeconds: TimeInterval = 3600
    ) -> AwayCatchUpContext {
        let elapsed = Self.clampedElapsedSeconds(from: awayStartedAt, to: returnedAt)
        var missed: [ReminderItem] = []
        var mutatedDurable = false
        for index in items.indices {
            guard items[index].status == .pending || items[index].status == .snoozed,
                  items[index].fireAt <= returnedAt else { continue }
            items[index].status = .missedWhileAway
            items[index].missedElapsedSeconds = Self.clampedElapsedSeconds(from: items[index].fireAt, to: returnedAt)
            items[index].updatedAt = returnedAt
            missed.append(items[index])
            if items[index].tier == .durableRecurring { mutatedDurable = true }
        }
        if mutatedDurable { persistDurableReminders() }

        let safeWindow = upcomingWindowSeconds.isFinite ? max(0, upcomingWindowSeconds) : 3600
        let horizon = returnedAt.addingTimeInterval(safeWindow)
        let upcoming = items
            .filter { ($0.status == .pending || $0.status == .snoozed) && $0.fireAt > returnedAt && $0.fireAt <= horizon }
            .sorted { $0.fireAt < $1.fireAt }
        let sortedMissed = missed.sorted { $0.fireAt < $1.fireAt }

        let summary = Self.formatAwayCatchUpSummary(elapsedSeconds: elapsed, missed: sortedMissed)
        let context = AwayCatchUpContext(
            awayStartedAt: awayStartedAt,
            returnedAt: returnedAt,
            elapsedSeconds: elapsed,
            missedReminders: sortedMissed,
            upcomingReminders: upcoming,
            omniContextSummary: summary
        )
        lastAwayCatchUp = context
        return context
    }

    /// `I8`: Evaluates a tap on a system reminder notification.
    /// While locked, refuses direct navigation and stores the pending target until unlocked.
    public func handleSystemNotificationTap(reminderID: UUID) -> ReminderNotificationNavigationDecision {
        guard let item = items.first(where: { $0.id == reminderID }), item.status != .cancelled else {
            return .ignoredNotFound
        }
        if isAppLocked {
            pendingLockedNotification = PendingReminderNavigation(reminderID: reminderID, conversationID: item.conversationID)
            return .requireUnlockFirst(reminderID: reminderID, targetConversationID: item.conversationID)
        }
        return .openConversation(reminderID: reminderID, targetConversationID: item.conversationID)
    }

    /// `I8`: Consumes the deferred notification navigation target once the app is unlocked.
    public func consumePendingNotificationAfterUnlock() -> PendingReminderNavigation? {
        guard !isAppLocked, let pending = pendingLockedNotification else { return nil }
        pendingLockedNotification = nil
        return pending
    }

    // MARK: - Internal Helpers

    private func cancelReminderSync(id: UUID, now: Date) -> String? {
        guard let index = items.firstIndex(where: { $0.id == id }), items[index].status != .cancelled else { return nil }
        let externalID = items[index].externalSystemID
        let tier = items[index].tier
        items[index].status = .cancelled
        items[index].updatedAt = now
        if pendingLockedNotification?.reminderID == id { pendingLockedNotification = nil }
        if tier == .durableRecurring { persistDurableReminders() }
        onReminderResolved?(id, false)
        return externalID
    }

    private func cancelPendingRemindersSync(
        forConversationID conversationID: UUID,
        now: Date
    ) -> (cancelledIDs: [UUID], externalIDsToRemove: [String]) {
        var cancelledIDs: [UUID] = []
        var externalIDs: [String] = []
        var mutatedDurable = false
        for index in items.indices {
            guard items[index].conversationID == conversationID, items[index].status.isActive else { continue }
            items[index].status = .cancelled
            items[index].updatedAt = now
            cancelledIDs.append(items[index].id)
            if let ext = items[index].externalSystemID { externalIDs.append(ext) }
            if pendingLockedNotification?.reminderID == items[index].id { pendingLockedNotification = nil }
            if items[index].tier == .durableRecurring { mutatedDurable = true }
        }
        if mutatedDurable { persistDurableReminders() }
        return (cancelledIDs, externalIDs)
    }

    private func loadPersistedDurableReminders() {
        guard let url = persistenceURL,
              let type = try? fileType(at: url),
              type == .typeRegular,
              let data = try? Data(contentsOf: url),
              let loaded = try? decoder.decode([ReminderItem].self, from: data) else {
            return
        }
        // Only durable/recurring reminders are loaded from disk.
        items = loaded.filter { $0.tier == .durableRecurring }
    }

    private func persistDurableReminders() {
        guard let url = persistenceURL else { return }
        let durable = items.filter { $0.tier == .durableRecurring }
        if durable.isEmpty {
            if let type = try? fileType(at: url), type == .typeRegular {
                try? manager.removeItem(at: url)
            }
            return
        }
        do {
            let parent = url.deletingLastPathComponent()
            try manager.createDirectory(at: parent, withIntermediateDirectories: true)
            let type = try fileType(at: url)
            guard type == nil || type == .typeRegular else {
                throw CocoaError(.fileWriteInvalidFileName)
            }
            try encoder.encode(durable).write(to: url, options: .atomic)
            persistenceError = nil
        } catch {
            persistenceError = error.localizedDescription
        }
    }

    private func fileType(at url: URL) throws -> FileAttributeType? {
        do { return try manager.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType }
        catch let error as CocoaError where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile { return nil }
    }

    private static func clampedElapsedSeconds(from start: Date, to end: Date) -> Int {
        let delta = end.timeIntervalSince(start)
        guard delta.isFinite, delta > 0 else { return 0 }
        let cap = Double(Int.max / 2)
        return delta >= cap ? Int.max / 2 : Int(delta.rounded(.down))
    }

    private static func formatAwayCatchUpSummary(elapsedSeconds: Int, missed: [ReminderItem]) -> String {
        let elapsedPhrase: String = if elapsedSeconds >= 3600 {
            CoreL10n.string("\(elapsedSeconds / 3600) 小时 \((elapsedSeconds % 3600) / 60) 分钟")
        } else if elapsedSeconds >= 60 {
            CoreL10n.string("\(elapsedSeconds / 60) 分钟")
        } else {
            CoreL10n.string("\(elapsedSeconds) 秒")
        }
        if missed.isEmpty {
            return CoreL10n.string("你离开了约 \(elapsedPhrase)，期间没有错过的提醒。")
        }
        let titles = missed.prefix(3).map { CoreL10n.string("「\($0.title)」") }.joined(separator: CoreL10n.string("、"))
        if missed.count > 3 {
            return CoreL10n.string("你离开了约 \(elapsedPhrase)，刚才错过了 \(titles)等 \(missed.count) 项提醒。")
        }
        return CoreL10n.string("你离开了约 \(elapsedPhrase)，刚才错过了 \(titles)。")
    }
}
