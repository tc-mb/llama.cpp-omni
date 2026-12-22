import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
private final class SpySystemReminderSync: SystemReminderSyncing {
    private(set) var upserted: [ReminderItem] = []
    private(set) var completedExternalIDs: [String] = []
    private(set) var removedExternalIDs: [String] = []
    var failNextUpsertWith: (any Error)?
    var onUpsert: (@MainActor (ReminderItem) async throws -> String)?

    func upsertSystemReminder(_ item: ReminderItem) async throws -> String {
        if let err = failNextUpsertWith {
            failNextUpsertWith = nil
            throw err
        }
        upserted.append(item)
        if let onUpsert {
            return try await onUpsert(item)
        }
        return item.externalSystemID ?? "ek-\(item.id.uuidString.prefix(8))"
    }

    func completeSystemReminder(externalID: String) async throws {
        completedExternalIDs.append(externalID)
    }

    func removeSystemReminder(externalID: String) async throws {
        removedExternalIDs.append(externalID)
    }
}

@MainActor
@Suite("Hybrid Two-Tier Time-Aware Reminder Engine (I5 / I8 / I9)")
struct HybridReminderEngineTests {
    @Test("Two-tier separation: shortContextual stays local (never Apple Reminders); durableRecurring persists & syncs")
    func testTwoTierSeparationPersistenceAndSync() async throws {
        try await withTempDirectory("sidelamp-reminders") { dir in
        let remindersURL = dir.appendingPathComponent("reminders.json")
        let sync = SpySystemReminderSync()
        let t0 = Date(timeIntervalSince1970: 1_760_000_000)

        let store = ReminderStore(persistenceURL: remindersURL, systemSync: sync, syncDurableToAppleReminders: true)

        // Track 1: shortContextual NEVER syncs to Apple Reminders and NEVER writes to reminders.json.
        let shortItem = try await store.scheduleReminder(
            title: "5 分钟后看构建结果",
            contextSnippet: "xcodebuild analyze",
            tier: .shortContextual,
            fireAt: t0.addingTimeInterval(300),
            recurrence: .once,
            now: t0
        )
        #expect(shortItem.externalSystemID == nil)
        #expect(shortItem.syncState == .localOnly)
        #expect(sync.upserted.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: remindersURL.path))

        // Track 1 rejects recurring recurrence.
        await #expect(throws: StoreActionRejection.invalidState) {
            try await store.scheduleReminder(
                title: "非法周期短提醒",
                tier: .shortContextual,
                fireAt: t0.addingTimeInterval(300),
                recurrence: .daily(hour: 12, minute: 0),
                now: t0
            )
        }

        // Track 2: durableRecurring persists locally and syncs to Apple Reminders by default.
        let durableItem = try await store.scheduleReminder(
            title: "每天中午提醒我吃药",
            tier: .durableRecurring,
            fireAt: t0.addingTimeInterval(3600),
            recurrence: .interval(seconds: 86_400),
            now: t0
        )
        #expect(durableItem.externalSystemID != nil)
        #expect(durableItem.syncState == .synced)
        #expect(sync.upserted.count == 1)
        #expect(FileManager.default.fileExists(atPath: remindersURL.path))

        // Snooze + Complete lifecycle on shortContextual & recurring durableRecurring.
        let snoozed = try await store.snoozeReminder(id: shortItem.id, by: 600, now: t0.addingTimeInterval(300))
        #expect(snoozed.status == .snoozed && snoozed.snoozeCount == 1)
        #expect(sync.upserted.count == 1) // shortContextual still never touches Apple Reminders!

        let completedShort = try await store.completeReminder(id: shortItem.id, now: t0.addingTimeInterval(900))
        #expect(completedShort.status == .completed && completedShort.completedAt != nil)
        #expect(sync.completedExternalIDs.isEmpty)

        // Completing a recurring durable reminder advances fireAt to the next cycle and updates Apple Reminders.
        let advancedDurable = try await store.completeReminder(id: durableItem.id, now: t0.addingTimeInterval(3610))
        #expect(advancedDurable.status == .pending)
        #expect(advancedDurable.fireAt > t0.addingTimeInterval(3610))
        #expect(sync.upserted.count == 2)

        // Restarting ReminderStore loads ONLY durableRecurring reminders, never ephemeral shortContextual timers.
        let reloaded = ReminderStore(persistenceURL: remindersURL, systemSync: sync)
        #expect(reloaded.items.map(\.id) == [durableItem.id])
        #expect(reloaded.nextUpcomingReminder?.id == durableItem.id)

        // Cancelling durable reminder removes it from Apple Reminders.
        let extID = try #require(durableItem.externalSystemID)
        await reloaded.cancelReminder(id: durableItem.id, now: t0.addingTimeInterval(3700))
        #expect(sync.removedExternalIDs == [extID])
        }
    }

    @Test("I5: temporary conversation strictly forbids creating any reminder")
    func testI5TemporaryChatForbidsReminders() async throws {
        try await withTempDirectory("sidelamp-rem-i5") { dir in
        let remindersURL = dir.appendingPathComponent("reminders.json")
        let sync = SpySystemReminderSync()
        let store = DuplexSessionStore(
            runtime: SimulationRuntime(),
            mediaHost: FakeMediaHost(),
            conversationsDirectory: dir.appendingPathComponent("Conversations"),
            remindersPersistenceURL: remindersURL,
            systemReminderSync: sync
        )

        try store.toggleTemporaryConversation()
        #expect(store.isTemporary)

        let fireAt = Date.now.addingTimeInterval(300)
        await #expect(throws: StoreActionRejection.temporaryConversationForbidsReminders) {
            try await store.scheduleReminder(title: "短时提醒", tier: .shortContextual, fireAt: fireAt)
        }
        await #expect(throws: StoreActionRejection.temporaryConversationForbidsReminders) {
            try await store.scheduleReminder(title: "长期提醒", tier: .durableRecurring, fireAt: fireAt)
        }
        #expect(store.reminders.items.isEmpty)
        #expect(sync.upserted.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: remindersURL.path))
        }
    }

    @Test("I8: tapping a reminder notification while app is locked defers navigation until unlocked")
    func testI8LockedNotificationGuard() async throws {
        let store = DuplexSessionStore(runtime: SimulationRuntime(), mediaHost: FakeMediaHost())
        let topicID = store.activeConversationID
        store.renameConversation(topicID, title: "医疗体检")

        let item = try await store.scheduleReminder(
            title: "下周二上午去体检",
            tier: .durableRecurring,
            fireAt: Date.now.addingTimeInterval(3600),
            conversationID: topicID
        )

        // Switch away to Ambient Stream, then lock the app.
        try store.selectAmbientStream()
        #expect(store.activeConversationID == store.ambientStreamID)
        await store.setAppLocked(true)
        #expect(store.isAppLocked)

        // Tapping notification while locked must require unlock first and NOT reveal/switch conversation.
        let lockedDecision = store.handleReminderNotificationTap(reminderID: item.id)
        #expect(lockedDecision == .requireUnlockFirst(reminderID: item.id, targetConversationID: topicID))
        #expect(store.activeConversationID == store.ambientStreamID)
        #expect(try store.consumePendingReminderNotificationAfterUnlock() == nil)

        // Unlocking lets the deferred deep-link navigate safely to the linked topic chat.
        await store.setAppLocked(false)
        let consumed = try store.consumePendingReminderNotificationAfterUnlock()
        #expect(consumed == PendingReminderNavigation(reminderID: item.id, conversationID: topicID))
        #expect(store.activeConversationID == topicID)
    }

    @Test("I9: deleting a linked topic chat cancels pending reminders for that topic only (and preserves undo)")
    func testI9TopicDeletionCancelsLinkedPendingReminders() async throws {
        try await withTempDirectory("sidelamp-rem-i9") { dir in
        let sync = SpySystemReminderSync()
        let store = DuplexSessionStore(
            runtime: SimulationRuntime(),
            mediaHost: FakeMediaHost(),
            conversationsDirectory: dir.appendingPathComponent("Conversations"),
            remindersPersistenceURL: dir.appendingPathComponent("reminders.json"),
            systemReminderSync: sync
        )

        // Topic A with 1 short + 1 durable reminder.
        try store.createNewConversation()  // launch lands on Today; topic-scoped tests open a topic explicitly
        let topicA = store.activeConversationID
        store.renameConversation(topicA, title: "专题 A")
        let shortA = try await store.scheduleReminder(
            title: "A 的短提醒",
            tier: .shortContextual,
            fireAt: Date.now.addingTimeInterval(300),
            conversationID: topicA
        )
        let durableA = try await store.scheduleReminder(
            title: "A 的周期提醒",
            tier: .durableRecurring,
            fireAt: Date.now.addingTimeInterval(3600),
            conversationID: topicA
        )

        // Topic B & Ambient Stream with their own reminders.
        try store.createNewConversation()
        let topicB = store.activeConversationID
        store.renameConversation(topicB, title: "专题 B")
        let durableB = try await store.scheduleReminder(
            title: "B 的提醒",
            tier: .durableRecurring,
            fireAt: Date.now.addingTimeInterval(7200),
            conversationID: topicB
        )
        let ambientRem = try await store.scheduleReminder(
            title: "伴随流提醒",
            tier: .durableRecurring,
            fireAt: Date.now.addingTimeInterval(5400),
            conversationID: store.ambientStreamID
        )

        // Entering 7s undo deletion does NOT cancel reminders yet so Undo restores cleanly.
        try store.deleteConversation(topicA)
        #expect(store.reminders.activeReminders.count == 4)
        store.undoConversationDeletion()
        #expect(store.reminders.activeReminders.count == 4)

        // Committing deletion of Topic A cancels ONLY Topic A's reminders and removes its synced EventKit item.
        try store.deleteConversation(topicA)
        store.commitConversationDeletion()
        await store.reminders.flushPendingSystemSyncTasks()

        let activeIDs = Set(store.reminders.activeReminders.map(\.id))
        #expect(!activeIDs.contains(shortA.id))
        #expect(!activeIDs.contains(durableA.id))
        #expect(activeIDs.contains(durableB.id))
        #expect(activeIDs.contains(ambientRem.id))
        #expect(sync.removedExternalIDs == [try #require(durableA.externalSystemID)])
        }
    }

    @Test("Async race: cancelling or deleting topic while upsertSystemReminder is in flight removes orphan Apple Reminder")
    func testCancelDuringInFlightUpsertCleansUpOrphanSystemReminder() async throws {
        let sync = SpySystemReminderSync()
        let (upserts, upsertStarted) = AsyncStream<CheckedContinuation<String, any Error>>.makeStream()
        defer { upsertStarted.finish() }
        sync.onUpsert = { _ in
            try await withCheckedThrowingContinuation { continuation in
                upsertStarted.yield(continuation)
            }
        }

        let store = DuplexSessionStore(
            runtime: SimulationRuntime(),
            mediaHost: FakeMediaHost(),
            systemReminderSync: sync
        )
        try store.createNewConversation()  // launch lands on Today; topic-scoped tests open a topic explicitly
        let topicID = store.activeConversationID
        store.renameConversation(topicID, title: "竞态专题")

        let scheduleTask = Task {
            try await store.scheduleReminder(
                title: "竞态长期提醒",
                tier: .durableRecurring,
                fireAt: Date.now.addingTimeInterval(3600),
                conversationID: topicID
            )
        }

        var iter = upserts.makeAsyncIterator()
        let resumeUpsert = try #require(await iter.next())

        // Delete the linked topic while EventKit upsert is still suspended (externalSystemID is still nil).
        try store.deleteConversationImmediately(topicID)
        let cancelledItem = try #require(store.reminders.items.first)
        #expect(cancelledItem.status == .cancelled)

        // Now EventKit returns the newly created external ID -> ReminderStore must immediately delete the orphan!
        resumeUpsert.resume(returning: "ek-orphan-999")
        let returned = try await scheduleTask.value
        #expect(returned.status == .cancelled)
        #expect(store.reminders.items.first?.status == .cancelled)
        #expect(sync.removedExternalIDs == ["ek-orphan-999"])
    }

    @Test("I9: clearAllConversations cancels both topic and Ambient Stream reminders and wipes 24h recall")
    func testClearAllConversationsClearsAmbientRemindersAnd24hRecall() async throws {
        try await withTempDirectory("sidelamp-clear-all-i9") { dir in
        let sync = SpySystemReminderSync()
        let recallURL = dir.appendingPathComponent("ambient-recall-24h.json")
        let store = DuplexSessionStore(
            runtime: SimulationRuntime(),
            mediaHost: FakeMediaHost(),
            conversationsDirectory: dir.appendingPathComponent("Conversations"),
            remindersPersistenceURL: dir.appendingPathComponent("reminders.json"),
            systemReminderSync: sync,
            ambientRecallPersistenceURL: recallURL
        )

        let topicRem = try await store.scheduleReminder(
            title: "专题提醒",
            tier: .durableRecurring,
            fireAt: Date.now.addingTimeInterval(1800),
            conversationID: store.activeConversationID
        )
        let ambientRem = try await store.scheduleReminder(
            title: "伴随流提醒",
            tier: .durableRecurring,
            fireAt: Date.now.addingTimeInterval(3600),
            conversationID: store.ambientStreamID
        )
        store.ambient24hTextRecall = true
        _ = store.recordAmbientRecallText("今日背景要点")
        #expect(store.ambientRecall.entries.count == 1)
        #expect(FileManager.default.fileExists(atPath: recallURL.path))

        try store.clearAllConversations()
        await store.reminders.flushPendingSystemSyncTasks()

        #expect(store.reminders.activeReminders.isEmpty)
        #expect(Set(sync.removedExternalIDs) == Set([try #require(topicRem.externalSystemID), try #require(ambientRem.externalSystemID)]))
        #expect(store.ambientRecall.entries.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: recallURL.path))
        }
    }

    @Test("Standalone reminders without a conversation are removed by clearAllRemindersSchedulingSystemCleanup")
    func testStandaloneReminderClearedBySystemCleanup() async throws {
        let now = Date(timeIntervalSince1970: 1_760_000_000)
        let store = DuplexSessionStore(runtime: SimulationRuntime(), mediaHost: FakeMediaHost())
        _ = try await store.reminders.scheduleReminder(
            title: "独立提醒", tier: .shortContextual, fireAt: now.addingTimeInterval(600), conversationID: nil, now: now
        )
        #expect(store.reminders.activeReminders.count == 1)
        store.reminders.clearAllRemindersSchedulingSystemCleanup(now: now)
        #expect(store.reminders.items.isEmpty)
    }
}
