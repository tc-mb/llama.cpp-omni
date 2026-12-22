import Foundation
import Testing
@testable import SidelampDuplexCore

/// Verifies optional camera presence sensing (`live-session.md` §3), soft `离开桌前` vs `L2` hard brake,
/// card-first due-reminder delivery (`memory-agent-routing.md` §0.3), and `I13` user-side fact attribution.
@MainActor
@Suite("Desk presence sensing, soft away state, card-first reminders, and I13 attribution")
struct DeskPresenceAndAttributionTests {
    private enum SimulatedCameraError: Error { case denied }

    @Test("L1: camera presence sensing lights cameraSending and isActivelyCapturing in every presence mode, and rolls back on denial")
    func testPresenceSensingL1AcrossPresenceModes() async throws {
        let (store, _, media) = try await makeLoadedStore()

        // Standby mode: off by default -> L1 off.
        #expect(store.presenceMode == .standby)
        #expect(!store.presenceSensingEnabled)
        #expect(!store.hardwareCapture.cameraSending)
        #expect(!store.isActivelyCapturing)

        // Enabling in Standby still lights L1 camera truth.
        try store.setPresenceSensingEnabled(true, deviceUniqueID: "cam-builtin")
        #expect(store.presenceSensingEnabled)
        #expect(store.hardwareCapture.cameraSending)
        #expect(store.isActivelyCapturing)
        #expect(media.selectedCameraDeviceIDs.last == "cam-builtin")

        // Wake mode keeps L1 camera truth active.
        store.setPresenceMode(.wake)
        #expect(store.isActivelyCapturing)

        // Turning off extinguishes L1 cleanly.
        try store.setPresenceSensingEnabled(false)
        #expect(!store.presenceSensingEnabled)
        #expect(!store.hardwareCapture.cameraSending)
        #expect(!store.isActivelyCapturing)

        // Denied permission throws honestly and never leaves presenceSensingEnabled stuck on.
        media.cameraStartError = SimulatedCameraError.denied
        #expect(throws: SimulatedCameraError.denied) {
            try store.setPresenceSensingEnabled(true)
        }
        #expect(!store.presenceSensingEnabled)
        #expect(!store.hardwareCapture.cameraSending)
    }

    @Test("Soft away auto-resumes silently with no missed reminders; missed reminders surface non-hard-brake summary; lock remains L2")
    func testSoftAwayVsL2HardBrake() async throws {
        let (store, runtime, media) = try await makeLoadedStore()
        store.live.awayDebounceSeconds = 15
        try await store.startAmbientListeningSession()
        try store.setPresenceSensingEnabled(true)
        let t0 = Date(timeIntervalSince1970: 1_700_000_000)

        // Open conversation window first, then leave desk.
        runtime.emit(.decision(kind: .speak, text: "在的。", kv: nil, metrics: nil))
        #expect(store.isConversationActive)

        media.emitDeskPresence(DeskPresenceObservation(personDetected: false, observedAt: t0))
        #expect(!store.deskPresence.isAway)

        media.emitDeskPresence(DeskPresenceObservation(personDetected: false, observedAt: t0.addingTimeInterval(16)))
        #expect(store.deskPresence.isAway)
        #expect(store.turnState == .away)
        #expect(!store.isConversationActive)
        // Listening continues; away is NOT an L2 hard brake.
        #expect(store.hardwareCapture.micCapturing)
        #expect(!store.requiresManualPresenceResume)

        // Brief return with zero missed reminders: auto-resumes silently (no banner, no manual confirmation).
        media.emitDeskPresence(DeskPresenceObservation(personDetected: true, faceOrientation: .facingScreen, observedAt: t0.addingTimeInterval(30)))
        #expect(!store.deskPresence.isAway)
        #expect(store.turnState == .listening)
        #expect(store.faceOrientation == .facingScreen)
        #expect(store.pendingAwayReturnSummary == nil)
        #expect(!store.requiresManualPresenceResume)

        // Leave again and miss a reminder while away -> return surfaces non-hard-brake summary.
        let t1 = t0.addingTimeInterval(100)
        _ = try await store.scheduleReminder(title: "吃药", tier: .durableRecurring, fireAt: t1.addingTimeInterval(40), now: t1)
        media.emitDeskPresence(DeskPresenceObservation(personDetected: false, observedAt: t1))
        media.emitDeskPresence(DeskPresenceObservation(personDetected: false, observedAt: t1.addingTimeInterval(20)))
        #expect(store.deskPresence.isAway)

        media.emitDeskPresence(DeskPresenceObservation(personDetected: true, faceOrientation: .facingScreen, observedAt: t1.addingTimeInterval(90)))
        #expect(!store.deskPresence.isAway)
        let summary = try #require(store.pendingAwayReturnSummary)
        #expect(!summary.requiresManualResume)
        #expect(summary.missedReminders.map(\.title) == ["吃药"])

        // Safety boundaries: D32 L2 audio contention pauses an active session (stopping camera L1 until manual resume).
        store.handleAudioContentionChanged(active: true, sourceName: "Zoom", at: t1.addingTimeInterval(100))
        #expect(!store.hardwareCapture.cameraSending)
        #expect(store.lifecycle == .paused)
        #expect(store.pauseReason == .appInterrupted)
        await Task.yield()
        store.handleAudioContentionChanged(active: false, at: t1.addingTimeInterval(120))
        #expect(!store.hardwareCapture.cameraSending)
        try await store.confirmResumePresenceAfterHardBrake()
        #expect(store.hardwareCapture.cameraSending)

        await store.handleScreenLocked(at: t1.addingTimeInterval(200))
        #expect(!store.hardwareCapture.cameraSending)
        #expect(store.deskPresence.isAway)
        let lockReturn = store.handleScreenUnlocked(at: t1.addingTimeInterval(300))
        #expect(lockReturn.requiresManualResume)
        #expect(store.requiresManualPresenceResume)
        #expect(!store.hardwareCapture.cameraSending)
    }

    @Test("Card-first delivery: due reminders raise overlay card when present & unlocked, and route to systemNotification when away or locked")
    func testCardFirstDueReminderDelivery() async throws {
        let (store, _, media) = try await makeLoadedStore()
        let now = Date(timeIntervalSince1970: 1_700_000_000)

        // 1. User present and unlocked -> deterministic overlay card even with zero model speech.
        let r1 = try await store.scheduleReminder(title: "看构建结果", tier: .shortContextual, fireAt: now.addingTimeInterval(10), now: now)
        let d1 = store.evaluateDueRemindersWithDelivery(now: now.addingTimeInterval(15))
        #expect(d1.count == 1)
        #expect(d1[0].route == .overlayCard)
        #expect(store.activeDueReminderOverlays.count == 1)

        // Completing via authoritative ReminderStore clears both visible and due-reminder overlays immediately (I13).
        _ = try await store.reminders.completeReminder(id: r1.id, now: now.addingTimeInterval(20))
        #expect(store.visibleOverlays.isEmpty)
        #expect(store.activeDueReminderOverlays.isEmpty)

        // 2. User soft-away -> routes to systemNotification, no HUD overlay card.
        store.live.awayDebounceSeconds = 0
        try store.setPresenceSensingEnabled(true)
        media.emitDeskPresence(DeskPresenceObservation(personDetected: false, observedAt: now.addingTimeInterval(30)))
        #expect(store.deskPresence.isAway)

        _ = try await store.scheduleReminder(title: "拿快递", tier: .shortContextual, fireAt: now.addingTimeInterval(40), now: now.addingTimeInterval(31))
        let d2 = store.evaluateDueRemindersWithDelivery(now: now.addingTimeInterval(45))
        #expect(d2.count == 1)
        #expect(d2[0].route == .systemNotification)
        #expect(store.activeDueReminderOverlays.isEmpty)
    }

    @Test("I13: only userMicrophone creates reminders, preferences, and user recall; model/systemAudio rejected; uncertain yields confirmation card")
    func testI13UserSideFactAttribution() async throws {
        let (store, _, _) = try await makeLoadedStore()
        let now = Date(timeIntervalSince1970: 1_700_000_000)
        var committedPreferences: [String] = []
        store.onPreferenceConfirmed = { committedPreferences.append($0) }
        store.ambient24hTextRecall = true

        // 1. Model output and system audio NEVER write reminders, preferences, or user recall.
        for forbidden in [UtteranceAttribution.modelOutput, .systemAudio] {
            let remOutcome = try await store.recordFactReminderFromUtterance(
                title: "模型例句里的吃药",
                tier: .shortContextual,
                fireAt: now.addingTimeInterval(300),
                attribution: forbidden,
                now: now
            )
            #expect(remOutcome == .rejected(.nonUserAttribution))

            let prefOutcome = store.recordFactPreferenceFromUtterance("喜欢喝美式", attribution: forbidden, now: now)
            #expect(prefOutcome == .rejected(.nonUserAttribution))
        }
        #expect(store.reminders.items.isEmpty)
        #expect(committedPreferences.isEmpty)
        #expect(store.visibleOverlays.isEmpty)

        // Recall: systemAudio & uncertain never write; modelOutput writes .assistant (never .user).
        #expect(store.recordAmbientRecallFromUtterance("视频里说三点开会", attribution: .systemAudio, now: now) == nil)
        #expect(store.recordAmbientRecallFromUtterance("不确定谁说的", attribution: .uncertain, now: now) == nil)
        let modelRecall = store.recordAmbientRecallFromUtterance("我可以帮你记下来", attribution: .modelOutput, now: now)
        #expect(modelRecall?.speaker == .assistant)
        let userRecall = store.recordAmbientRecallFromUtterance("三点提醒我开会", attribution: .userMicrophone, now: now)
        #expect(userRecall?.speaker == .user)

        // 2. Uncertain attribution NEVER writes directly — it produces a confirmation card.
        let uncertainRem = try await store.recordFactReminderFromUtterance(
            title: "下午三点开会",
            tier: .shortContextual,
            fireAt: now.addingTimeInterval(600),
            attribution: .uncertain,
            now: now
        )
        guard case .needsConfirmation(let remCard) = uncertainRem else {
            Issue.record("Expected confirmation card for uncertain reminder attribution")
            return
        }
        #expect(store.reminders.items.isEmpty)

        let uncertainPref = store.recordFactPreferenceFromUtterance("回答尽量简短", attribution: .uncertain, now: now)
        guard case .needsConfirmation(let prefCard) = uncertainPref else {
            Issue.record("Expected confirmation card for uncertain preference attribution")
            return
        }
        #expect(committedPreferences.isEmpty)

        // Confirming the cards commits both cleanly.
        try await store.confirmOverlay(id: remCard.id, by: .click, at: now)
        try await store.confirmOverlay(id: prefCard.id, by: .voiceUser, at: now)
        #expect(store.reminders.items.map(\.title) == ["下午三点开会"])
        #expect(committedPreferences == ["回答尽量简短"])

        // 3. Direct userMicrophone writes authoritatively; temporary chat blocks both (I5).
        let directRem = try await store.recordFactReminderFromUtterance(
            title: "看构建",
            tier: .shortContextual,
            fireAt: now.addingTimeInterval(900),
            attribution: .userMicrophone,
            now: now
        )
        if case .committed(let item) = directRem {
            #expect(item.title == "看构建")
        } else {
            Issue.record("Expected committed reminder for userMicrophone")
        }

        try store.createNewConversation(isTemporary: true)
        let tempRem = try await store.recordFactReminderFromUtterance(
            title: "临时提醒",
            tier: .shortContextual,
            fireAt: now.addingTimeInterval(900),
            attribution: .userMicrophone,
            now: now
        )
        #expect(tempRem == .rejected(.temporaryConversation))
        let tempPref = store.recordFactPreferenceFromUtterance("临时偏好", attribution: .userMicrophone, now: now)
        #expect(tempPref == .rejected(.temporaryConversation))
    }
}
