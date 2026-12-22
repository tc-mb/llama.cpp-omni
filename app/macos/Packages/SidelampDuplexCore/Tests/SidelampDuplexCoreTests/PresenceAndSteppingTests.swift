import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("3-Tier Presence, Proactivity, RAM-Only Ambient & Tiered Interruption Stepping", .timeLimit(.minutes(1)))
struct PresenceAndSteppingTests {
    enum StartupBrake: Sendable { case screen, app, speakers }

    @Test("A hard brake during startup survives a late ready event", arguments: [StartupBrake.screen, .app, .speakers])
    func lockDuringStartup(brake: StartupBrake) async throws {
        let (store, runtime, media) = try await makeLoadedStore(model: ModelCatalog.testFullDuplex, powerSource: .acPower)
        runtime.beforeSessionReady = { [weak store] in
            switch brake {
            case .app:
                await store?.setAppLocked(true)
                await store?.setAppLocked(false)
            case .screen:
                await store?.handleScreenLocked()
            case .speakers:
                media.simulateRouteChange(to: .builtInSpeaker)
                media.simulateRouteChange(to: .privateHeadphones)
            }
        }
        try await store.startLiveSession(systemPrompt: "New prompt")
        #expect(await waitUntil { !store.live.isSuspending })
        #expect(store.lifecycle == .paused)
        #expect(store.pauseReason == (brake == .speakers ? .headphoneUnplugged : .screenLocked))
        #expect(!media.captureTruth.micCapturing && media.recorderOpenedCount == 0)
        #expect(runtime.suspendCount == 1)
        if brake == .screen { store.handleScreenUnlocked() }
        try await store.userResumeFromPause()
        #expect(media.captureTruth.micCapturing && media.recorderOpenedCount == 1)
        await store.endLiveSession()
    }

    @Test("Ending during startup drains the late call without ever opening capture")
    func endDuringStartup() async throws {
        let (store, runtime, media) = try await makeLoadedStore(model: ModelCatalog.testFullDuplex, powerSource: .acPower)
        var ending: Task<Void, Never>?
        runtime.beforeSessionReady = { [weak store] in
            guard let store else { return }
            ending = Task { await store.endLiveSession() }
            await waitUntil { store.live.liveClosing || !store.isLiveNonEnded }
        }
        try await store.startLiveSession()
        await ending?.value
        #expect(store.lifecycle == .ended && runtime.liveSessionID == nil)
        #expect(runtime.finishCount == 1 && media.recorderOpenedCount == 0)
        runtime.beforeSessionReady = nil
        try await store.startLiveSession()
        #expect(store.lifecycle == .active && media.recorderOpenedCount == 1)
        await store.endLiveSession()
    }

    @Test("Idle return from screen lock surfaces no banner; missed reminders or a resume decision do")
    func testAwayReturnBannerOnlyWhenActionable() async throws {
        let (store, _, _) = try await makeLoadedStore(model: ModelCatalog.testFullDuplex, powerSource: .acPower)
        let t0 = Date(timeIntervalSince1970: 1_760_000_000)

        // Standby, nothing captured before the lock, nothing missed: no banner.
        await store.handleScreenLocked(at: t0)
        let idle = store.handleScreenUnlocked(at: t0.addingTimeInterval(600))
        #expect(!idle.requiresManualResume)
        #expect(idle.missedReminders.isEmpty)
        #expect(store.pendingAwayReturnSummary == nil)

        // A reminder fires while away: statement banner without a resume question.
        _ = try await store.scheduleReminder(title: "回邮件", tier: .shortContextual,
                                             fireAt: t0.addingTimeInterval(900), now: t0.addingTimeInterval(700))
        await store.handleScreenLocked(at: t0.addingTimeInterval(800))
        let missed = store.handleScreenUnlocked(at: t0.addingTimeInterval(1200))
        #expect(missed.missedReminders.count == 1)
        #expect(store.pendingAwayReturnSummary != nil)
        #expect(!missed.requiresManualResume)
        #expect(missed.headline.hasSuffix("已错过。"))
    }

    @Test("Away-return headline asks only when a resume decision is pending")
    func testAwayReturnHeadlineWording() {
        let fireAt = Date(timeIntervalSince1970: 1_760_000_000)
        let one = [ReminderItem(title: "吃药", tier: .durableRecurring, fireAt: fireAt)]
        let singleStatement = DuplexSessionStore.awayReturnHeadline(missed: one, needsConfirm: false)
        let singleQuestion = DuplexSessionStore.awayReturnHeadline(missed: one, needsConfirm: true)
        let emptyQuestion = DuplexSessionStore.awayReturnHeadline(missed: [], needsConfirm: true)
        let multiStatement = DuplexSessionStore.awayReturnHeadline(missed: one + one, needsConfirm: false)
        #expect(singleStatement.contains("吃药") && !singleStatement.hasSuffix("？"))
        #expect(singleQuestion.contains("吃药") && singleQuestion.hasSuffix("？"))
        #expect(emptyQuestion.hasSuffix("？"))
        #expect(multiStatement.contains("2") && !multiStatement.hasSuffix("？"))
    }

    @Test("Default presence, proactivity, retention, and universal Push-to-Talk across all 3 tiers (L1)")
    func testDefaultsAndUniversalPushToTalk() async throws {
        let (store, _, media) = try await makeLoadedStore(model: ModelCatalog.testFullDuplex, powerSource: .acPower)
        #expect(store.presenceMode == .standby)
        #expect(store.proactivityLevel == .quietObserver)
        #expect(store.ambient24hTextRecall == false)
        #expect(store.audioRetention == .defaultPolicy)
        #expect(store.idleTimeoutSeconds == nil)
        #expect(!store.isActivelyCapturing)

        // Push-to-Talk works in .standby, .wake, and .continuousAmbient, lighting L1 only while held.
        for mode in PresenceMode.allCases {
            store.setPresenceMode(mode)
            try store.beginPushToTalk()
            #expect(store.pushToTalk.isActive)
            #expect(store.pushToTalk.previousPresenceMode == mode)
            #expect(store.isActivelyCapturing)
            #expect(media.lastCaptureRamOnly == true)
            #expect(media.recorderOpenedCount == 0)

            store.endPushToTalk()
            #expect(!store.pushToTalk.isActive)
            #expect(store.presenceMode == mode)
            if mode != .continuousAmbient {
                #expect(!store.isActivelyCapturing)
            }
        }
    }

    @Test("Continuous ambient: NO 10-min silence auto-pause and NO 30-min plugged-in idle model unload")
    func testContinuousAmbientSuppressesSilencePauseAndPluggedIdleUnload() async throws {
        let (store, _, _) = try await makeLoadedStore(model: ModelCatalog.testFullDuplex, powerSource: .acPower)

        // In .standby or .wake, 30 min (1800s) idle triggers auto-unload even on AC power.
        store.setPresenceMode(.standby)
        #expect(store.shouldAutoUnloadIdleModel(idleSeconds: 1800, powerSource: .acPower))
        store.setPresenceMode(.wake)
        #expect(store.shouldAutoUnloadIdleModel(idleSeconds: 1800, powerSource: .acPower))

        // In .continuousAmbient on AC power, 30 min (and even 2h) idle NEVER unloads.
        store.setPresenceMode(.continuousAmbient)
        #expect(!store.shouldAutoUnloadIdleModel(idleSeconds: 1800, powerSource: .acPower))
        #expect(!store.shouldAutoUnloadIdleModel(idleSeconds: 7200, powerSource: .acPower))
        // On battery, idle unload is permitted.
        #expect(store.shouldAutoUnloadIdleModel(idleSeconds: 1800, powerSource: .battery(percent: 60)))

        // Start continuous ambient listening and advance well past the 10-min (600s) silence limit.
        store.idleTimeoutSeconds = 35
        try await store.startAmbientListeningSession()
        for _ in 0..<120 {
            store.advanceElapsedSecond()
        }
        await Task.yield()
        #expect(store.lifecycle == .active)
        #expect(store.pauseReason == nil)
        #expect(store.idleCountdownSeconds == nil)
        await store.endLiveSession()
    }

    @Test("D31 unified live session: ambient-started and focused calls both honor audioRetention; I5 still bypasses disk")
    func testAmbientRamOnlyVsFocusedCallAudioRetention() async throws {
        try await withTempDirectory("sidelamp-audio") { dir in
            let (store, runtime, media) = try await makeLoadedStore(conversationsDirectory: dir, modelFilename: "o.gguf")

            // 1. D31: ambient-started session is anchored to Today AND retains audio per defaultPolicy (mic + model, no system).
            try await store.startAmbientListeningSession()
            #expect(store.isViewingAmbientStream)
            #expect(store.effectiveAudioWritesToDisk)
            #expect(media.lastCaptureRamOnly == false)
            #expect(media.lastAudioRetention == .defaultPolicy)
            #expect(media.recorderOpenedCount == 1)

            runtime.emit(.decision(kind: .speak, text: "已记住下午三点看构建。", kv: nil, metrics: nil))
            await store.endLiveSession()
            #expect(store.recordings.count == 1)
            #expect(store.transcript.map(\.kind) == [.model(text: "已记住下午三点看构建。", interrupted: false)])

            // 2. Unified session with all 3 tracks disabled bypasses disk recording.
            try store.createNewConversation()
            store.audioRetention = .none
            try await store.startLiveSession(kind: .focusedCall)
            #expect(!store.effectiveAudioWritesToDisk)
            #expect(media.lastCaptureRamOnly == false)
            #expect(media.lastAudioRetention == AudioRetentionPolicy.none)
            #expect(media.recorderOpenedCount == 1)
            await store.endLiveSession()
            #expect(store.recordings.isEmpty)

            // 3. Selective track (modelVoice only) writes recording.
            store.audioRetention = AudioRetentionPolicy(userMic: false, modelVoice: true, systemAudio: false)
            try await store.startLiveSession(kind: .focusedCall)
            #expect(store.effectiveAudioWritesToDisk)
            #expect(media.lastAudioRetention == AudioRetentionPolicy(userMic: false, modelVoice: true, systemAudio: false))
            #expect(media.recorderOpenedCount == 2)
            await store.endLiveSession()
            #expect(store.recordings.count == 1)

            // 4. I5 temporary chat (frozen in UI) still bypasses disk in Core even when retention is on.
            store.audioRetention = .allEnabled
            try store.toggleTemporaryConversation()
            try await store.startLiveSession(kind: .focusedCall)
            #expect(!store.effectiveAudioWritesToDisk)
            #expect(media.recorderOpenedCount == 2) // unchanged!
            await store.endLiveSession()
            #expect(store.recordings.isEmpty)
        }
    }

    @Test("D31 thermal/power handling: battery never steps down or mutes; serious drops vision; critical pauses (L2)")
    func testOperationalBatteryAndThermalStepDownAndOneClickReturn() async throws {
        let (store, _, _) = try await makeLoadedStore(model: ModelCatalog.testFullDuplex, powerSource: .acPower)
        let t0 = Date(timeIntervalSince1970: 1_760_000_000)

        try await store.startAmbientListeningSession()
        let reminder = try await store.scheduleReminder(
            title: "站起来活动一下",
            tier: .shortContextual,
            fireAt: t0.addingTimeInterval(300),
            now: t0
        )

        // D31: unplugging to battery (above 5%) never steps down to `.wake` or mutes the mic.
        await store.applyPowerSource(.battery(percent: 72), at: t0.addingTimeInterval(10))
        #expect(store.presenceMode == .continuousAmbient)
        #expect(store.micOn)
        #expect(store.isActivelyCapturing)
        #expect(store.stepDownReason == nil)
        #expect(store.reminders.activeReminders.contains(where: { $0.id == reminder.id }))

        // Thermal `.serious` keeps audio active (no `.standby` mute) and drops active vision frames to `.off`.
        try store.setVisionChannel(.screen)
        await store.applyOperatingConditions(powerSource: .battery(percent: 65), pressure: .serious, at: t0.addingTimeInterval(20))
        #expect(store.presenceMode == .continuousAmbient)
        #expect(store.micOn)
        #expect(store.visionChannel == .off)
        #expect(store.stepDownReason == .thermalSerious)

        // Returning to `.nominal` clears `.thermalSerious`.
        await store.applyOperatingConditions(powerSource: .acPower, pressure: .nominal, at: t0.addingTimeInterval(40))
        #expect(store.stepDownReason == nil)
        #expect(store.isActivelyCapturing)
        await store.endLiveSession()
    }

    @Test("Operational audio contention yields/mutes automatically, defers reminders politely, and prompts on exit")
    func testAudioContentionYieldAndRecoveryPrompt() async throws {
        let (store, _, _) = try await makeLoadedStore(model: ModelCatalog.testFullDuplex, powerSource: .acPower)
        let t0 = Date(timeIntervalSince1970: 1_760_000_000)

        try await store.startAmbientListeningSession()
        let dueItem = try await store.scheduleReminder(
            title: "看构建日志",
            tier: .shortContextual,
            fireAt: t0.addingTimeInterval(60),
            now: t0
        )
        #expect(store.isActivelyCapturing)

        // External Zoom meeting takes mic -> auto-yields & extinguishes L1.
        store.handleAudioContentionChanged(active: true, sourceName: "Zoom", at: t0.addingTimeInterval(30))
        #expect(store.isYieldedForAudioContention)
        #expect(store.audioContentionSource == "Zoom")
        #expect(!store.isActivelyCapturing)

        // Reminder due during meeting is politely deferred instead of interrupting.
        let firedDuringMeeting = store.evaluateDueReminders(now: t0.addingTimeInterval(61), politeDeferralSeconds: 30)
        #expect(firedDuringMeeting.isEmpty)
        let deferred = try #require(store.reminders.items.first(where: { $0.id == dueItem.id }))
        #expect(deferred.politeDeferralCount == 1)

        // Ending meeting while active session was paused by D32 L2 contention requires explicit manual resume.
        store.handleAudioContentionChanged(active: false, at: t0.addingTimeInterval(95))
        #expect(!store.isYieldedForAudioContention)
        #expect(store.lifecycle == .paused)
        #expect(store.pauseReason == .appInterrupted)
        #expect(store.requiresManualPresenceResume)

        // Now due reminder triggers cleanly.
        let firedAfterMeeting = store.evaluateDueReminders(now: t0.addingTimeInterval(96))
        #expect(firedAfterMeeting.map(\.id) == [dueItem.id])
        await store.endLiveSession()
    }

    @Test("Safety hard brakes (L3 unplug, screen lock, critical thermal, <5% battery) always enforce L2 manual confirm")
    func testSafetyHardBrakesAlwaysRequireManualConfirmation() async throws {
        let (store, _, media) = try await makeLoadedStore(initialRoute: .privateHeadphones, model: ModelCatalog.testFullDuplex, powerSource: .acPower)
        let t0 = Date(timeIntervalSince1970: 1_760_000_000)

        // 1. L3 private-to-speaker during continuous ambient requires manual confirmation.
        try await store.startAmbientListeningSession()
        media.simulateRouteChange(to: .builtInSpeaker)
        await Task.yield()
        #expect(store.lifecycle == .paused)
        #expect(store.pauseReason == .headphoneUnplugged)
        #expect(store.requiresManualPresenceResume)
        #expect(!store.isActivelyCapturing)
        #expect(store.pendingAmbientReturnPrompt == nil)

        // Reconnecting headphones never auto-resumes (L2).
        media.simulateRouteChange(to: .privateHeadphones)
        await Task.yield()
        #expect(store.lifecycle == .paused)
        #expect(!store.isActivelyCapturing)

        // Manual confirmation resumes cleanly and preserves priorStepDownReason -> .continuousAmbient.
        store.live.presenceMode = .standby
        try await store.confirmResumePresenceAfterHardBrake()
        #expect(store.lifecycle == .active)
        #expect(store.presenceMode == .continuousAmbient)
        #expect(!store.requiresManualPresenceResume)
        #expect(store.isActivelyCapturing)

        // 2. Screen lock stops capture; unlock surfaces away summary + missed reminders, still requires L2 confirm.
        _ = try await store.scheduleReminder(
            title: "中午吃药",
            tier: .durableRecurring,
            fireAt: t0.addingTimeInterval(600),
            now: t0
        )
        await store.handleScreenLocked(at: t0.addingTimeInterval(60))
        #expect(store.isScreenLocked)
        #expect(store.lifecycle == .paused)
        #expect(store.pauseReason == .screenLocked)
        #expect(!store.isActivelyCapturing)
        #expect(throws: StoreActionRejection.appLocked) {
            try store.beginPushToTalk(at: t0.addingTimeInterval(120))
        }

        let awaySummary = store.handleScreenUnlocked(at: t0.addingTimeInterval(1860))
        #expect(!store.isScreenLocked)
        #expect(awaySummary.elapsedSeconds == 1800)
        #expect(awaySummary.missedReminders.count == 1)
        #expect(awaySummary.requiresManualResume)
        // L2: unlock alone NEVER auto-resumes capture!
        #expect(store.lifecycle == .paused)
        #expect(!store.isActivelyCapturing)

        try await store.confirmResumePresenceAfterHardBrake()
        #expect(store.lifecycle == .active)
        #expect(store.isActivelyCapturing)

        // 3. Battery < 5% triggers critical hard brake (no operational 1-click prompt on plug-in; manual resume only).
        await store.applyPowerSource(.battery(percent: 4), at: t0.addingTimeInterval(2000))
        #expect(store.lifecycle == .paused)
        #expect(store.pauseReason == .lowBattery)
        #expect(store.presenceMode == .standby)
        #expect(store.requiresManualPresenceResume)
        #expect(store.pendingAmbientReturnPrompt == nil)

        // Plugging back in does NOT auto-resume and does NOT bypass L2 hard-brake confirmation.
        await store.applyPowerSource(.acPower, at: t0.addingTimeInterval(2010))
        #expect(store.lifecycle == .paused)
        #expect(store.pendingAmbientReturnPrompt == nil)
        #expect(throws: StoreActionRejection.manualResumeRequired) {
            try store.confirmReturnToContinuousAmbient()
        }
        try await store.confirmResumePresenceAfterHardBrake()
        #expect(store.lifecycle == .active)
        await store.endLiveSession()
    }

    @Test("I8: App Lock cancels in-flight turn generation, blocks sends/dispatches, and stays distinct from OS screen lock")
    func testAppLockCancelsTurnBlocksSendsAndPreservesScreenLock() async throws {
        let (store, runtime, _) = try await makeLoadedStore(model: ModelCatalog.testFullDuplex, powerSource: .acPower)
        runtime.supportsCoResidentSpecialists = true

        // Start a streaming turn, then lock the app -> turn must be cancelled immediately.
        store.draftText = "帮我写一段说明"
        try await store.sendDraftMessage()
        #expect(store.isGeneratingTurn)
        let activeMsgID = try #require(runtime.sentTurnRequests.last?.messageID)
        runtime.emit(.turnTextDelta(messageID: activeMsgID, delta: "正在写…", isThinking: false))

        await store.setAppLocked(true)
        #expect(store.isAppLocked)
        #expect(!store.isScreenLocked) // Distinct from OS screen lock!
        #expect(!store.isGeneratingTurn)
        #expect(store.messages.last?.wasCancelled == true)

        // While app-locked, sending drafts and dispatching specialists are rejected with .appLocked.
        store.draftText = "锁屏时不应发出"
        await #expect(throws: StoreActionRejection.appLocked) {
            try await store.sendDraftMessage()
        }
        await #expect(throws: StoreActionRejection.appLocked) {
            try await store.dispatchSpecialistTurn(
                specialist: ModelCatalog.text15B,
                taskDescription: "分析文本",
                prompt: "锁屏时不应派发"
            )
        }

        // If OS screen is also locked, unlocking App Lock must NOT clear OS screen lock.
        let t0 = Date(timeIntervalSince1970: 1_760_000_000)
        await store.handleScreenLocked(at: t0)
        #expect(store.isScreenLocked)
        await store.setAppLocked(false)
        #expect(!store.isAppLocked)
        #expect(store.isScreenLocked)
        await #expect(throws: StoreActionRejection.appLocked) {
            try await store.sendDraftMessage()
        }

        _ = store.handleScreenUnlocked(at: t0.addingTimeInterval(120))
        #expect(!store.isScreenLocked)
    }
}
