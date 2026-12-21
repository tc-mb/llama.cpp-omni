import Foundation
import Testing
@testable import SidelampDuplexCore

/// Verifies overlay/card terminal states (`information-architecture.md` rules 1–3),
/// pending specialist dispatch timeout/fault/decode finalization, and persona attention notes (`live-session.md` §1).
@MainActor
@Suite("Overlay terminal states and persona attention notes")
struct OverlayAndPersonaTests {
    @Test("Rule 1 + I13: user-attributed voice confirms reminder proposal equivalently to click; non-user speech is rejected")
    func testVoiceEquivalenceAndAttribution() async throws {
        let (store, _, _) = try await makeLoadedStore()
        let now = Date(timeIntervalSince1970: 1_700_000_000)
        let card = store.presentOverlay(
            .reminderProposal(
                title: "给张总回电话",
                fireAt: now.addingTimeInterval(600),
                tier: .shortContextual,
                contextSnippet: "提到 15:00 给张总回电话"
            ),
            at: now
        )

        // I13: model output, system audio, and uncertain attribution MUST NOT resolve or mutate.
        for badSource in [UtteranceAttribution.systemAudio, .modelOutput, .uncertain] {
            let handled = await store.handleSpokenOverlayResponse("好的", attribution: badSource, at: now)
            #expect(!handled)
            #expect(store.reminders.items.isEmpty)
            #expect(store.overlays.card(id: card.id)?.state == .active)
        }

        // User-attributed speech produces the exact same outcome as clicking "设好提醒".
        let confirmed = await store.handleSpokenOverlayResponse("好的！", attribution: .userMicrophone, at: now)
        #expect(confirmed)
        #expect(store.reminders.items.count == 1)
        #expect(store.reminders.items.first?.title == "给张总回电话")
        #expect(store.overlays.card(id: card.id)?.state == .confirmed(by: .voiceUser))
        #expect(store.visibleOverlays.isEmpty)
    }

    @Test("Rule 1: spoken snooze and dismiss work on due-reminder overlays; voice never bypasses L2 hard brake")
    func testSpokenSnoozeAndHardBrakeGuard() async throws {
        let (store, _, _) = try await makeLoadedStore()
        let now = Date(timeIntervalSince1970: 1_700_000_000)
        let reminder = try await store.scheduleReminder(
            title: "看构建结果",
            tier: .shortContextual,
            fireAt: now,
            now: now
        )
        let dueCard = store.presentOverlay(.dueReminder(reminderID: reminder.id, title: reminder.title), at: now)

        let snoozed = await store.handleSpokenOverlayResponse("延后 10 分钟", attribution: .userMicrophone, at: now)
        #expect(snoozed)
        #expect(store.reminders.items.first(where: { $0.id == reminder.id })?.status == .snoozed)
        #expect(store.overlays.card(id: dueCard.id)?.state == .confirmed(by: .voiceUser))

        // L2 safety hard brake: screen lock return requiring manual click must never be bypassed by speech or timeout.
        store.setPresenceMode(.continuousAmbient)
        await store.handleScreenLocked(at: now)
        let summary = store.handleScreenUnlocked(at: now.addingTimeInterval(300))
        #expect(summary.requiresManualResume)
        #expect(store.pendingAwayReturnSummary != nil)

        let bypassed = await store.handleSpokenOverlayResponse("知道了", attribution: .userMicrophone, at: now.addingTimeInterval(301))
        #expect(!bypassed)
        #expect(store.pendingAwayReturnSummary != nil)
        store.expireTimedOutOverlays(at: now.addingTimeInterval(10_000))
        #expect(store.pendingAwayReturnSummary != nil)
    }

    @Test("Rule 1 + L4: confirming live handoff ends active call cleanly and switches model")
    func testLiveHandoffConfirmationEndsCallAndSwitches() async throws {
        let (store, _, _) = try await makeLoadedStore()
        try await store.startLiveSession()
        #expect(store.isLiveNonEnded)

        let handoff = store.presentOverlay(
            .liveHandoff(targetModelID: ModelCatalog.text15B.id, targetModelName: "MiniCPM5", reason: "长文档精读")
        )
        try await store.confirmOverlay(id: handoff.id, by: .click)
        #expect(!store.isLiveNonEnded)
        #expect(store.selectedModel.id == ModelCatalog.text15B.id)
        #expect(store.overlays.card(id: handoff.id)?.state == .confirmed(by: .click))
    }

    @Test("Rule 2: topic shift or timeout collapses confirmations without executing, stays retrievable; I5 temp clears completely")
    func testAutoCollapseRetrievableAndTemporaryIsolation() async throws {
        let (store, _, _) = try await makeLoadedStore()
        let now = Date(timeIntervalSince1970: 1_700_000_000)

        let reminderCard = store.presentOverlay(
            .reminderProposal(title: "提交周报", fireAt: now.addingTimeInterval(3600), tier: .shortContextual, contextSnippet: nil),
            timeoutSeconds: 30,
            at: now
        )
        let noticeCard = store.presentOverlay(
            .informationalNotice(headline: "已转交完成", detail: nil),
            timeoutSeconds: 20,
            at: now
        )

        // Timeout collapses both without creating any reminder.
        store.expireTimedOutOverlays(at: now.addingTimeInterval(35))
        #expect(store.reminders.items.isEmpty)
        #expect(store.visibleOverlays.isEmpty)
        #expect(store.overlays.card(id: noticeCard.id)?.state == .collapsed(reason: .timedOut))
        #expect(store.overlays.card(id: reminderCard.id)?.state == .collapsed(reason: .timedOut))
        // Unhandled confirmation stays retrievable; informational notice does not clutter recovery list.
        #expect(store.retrievableCollapsedOverlays.map(\.id) == [reminderCard.id])

        // Reopen and confirm works.
        #expect(store.reopenCollapsedOverlay(id: reminderCard.id, at: now.addingTimeInterval(40)) != nil)
        #expect(store.visibleOverlays.map(\.id) == [reminderCard.id])

        // Switching to a temporary chat collapses the ordinary conversation's active card on topic shift.
        try store.createNewConversation(isTemporary: true)
        #expect(store.overlays.card(id: reminderCard.id)?.state == .collapsed(reason: .topicShifted))

        // Inside temporary chat, attention-note confirmation is blocked (I5) and leaving wipes temporary overlays.
        let tempCard = store.presentOverlay(.attentionNoteProposal(note: "临时测试条件"), at: now)
        await #expect(throws: StoreActionRejection.invalidState) {
            try await store.confirmOverlay(id: tempCard.id, by: .click, at: now)
        }
        try store.selectAmbientStream()
        #expect(store.overlays.card(id: tempCard.id) == nil)
    }

    @Test("Rule 3: waiting overlay and pending specialist dispatch reach terminal states on timeout, fault, and decode")
    func testWaitingAndDispatchTerminalStates() async throws {
        let (store, runtime, _) = try await makeLoadedStore()
        let now = Date(timeIntervalSince1970: 1_700_000_000)

        // 1. Waiting overlay times out into .failed with next step.
        let waitCard = store.presentOverlay(
            .waitingTask(title: "正在整理要点", nextStepHint: "可以重试，或换用其他模型。"),
            timeoutSeconds: 15,
            at: now
        )
        #expect(store.overlays.card(id: waitCard.id)?.state.isWaiting == true)
        store.expireTimedOutOverlays(at: now.addingTimeInterval(20))
        if case .failed(let reason, let hint) = store.overlays.card(id: waitCard.id)?.state {
            #expect(reason.contains("超时"))
            #expect(hint.contains("重试"))
        } else {
            Issue.record("Expected waiting overlay to transition into .failed after timeout")
        }

        // 2. Specialist dispatch step times out into .failed and stops streaming.
        store.specialistDispatchTimeoutSeconds = 10
        let step = try await store.dispatchSpecialistTurn(
            specialist: ModelCatalog.text15B,
            taskDescription: "整理纪要",
            prompt: "帮我整理会议纪要"
        )
        #expect(store.isGeneratingTurn)
        let expired = store.expireTimedOutDispatches(at: step.startedAt.addingTimeInterval(12))
        #expect(expired)
        #expect(!store.isGeneratingTurn)
        let settledStep = store.messages.last?.dispatchSteps.first
        #expect(settledStep?.readiness == .failed)
        #expect(settledStep?.detail?.contains("超时") == true)

        // 3. Runtime fault settles pending dispatch step as .fallback.
        store.specialistDispatchTimeoutSeconds = 60
        _ = try await store.dispatchSpecialistTurn(
            specialist: ModelCatalog.text15B,
            taskDescription: "提炼重点",
            prompt: "再提炼一遍"
        )
        runtime.emit(.faulted(quarantined: false, reason: "helper exited"))
        #expect(!store.isGeneratingTurn)
        #expect(store.messages.last?.dispatchSteps.first?.readiness == .fallback)

        // 4. Decoding an interrupted TurnMessage never resurrects isStreaming or pending dispatch steps.
        let interrupted = TurnMessage(
            role: .assistant,
            modelID: ModelCatalog.ocr10.id,
            modelShortName: "MiniCPM-OCR",
            text: "",
            isStreaming: true,
            dispatchSteps: [
                SpecialistDispatchStep.forProfile(ModelCatalog.ocr10, taskDescription: "识别表格", readiness: .preparing)
            ]
        )
        let data = try JSONEncoder().encode(interrupted)
        let decoded = try JSONDecoder().decode(TurnMessage.self, from: data)
        #expect(!decoded.isStreaming)
        #expect(decoded.dispatchSteps.first?.readiness == .cancelled)
        #expect(decoded.dispatchSteps.first?.isPending == false)
    }

    @Test("Persona attention notes: default templates, legacy JSON decode, sanitized export/import, oral confirmation, and proactivity prompt")
    func testPersonaAttentionNotesContracts() async throws {
        // 1. Default companion preset carries both spec templates.
        let companion = try #require(PersonaPresetItem.defaults.first { $0.id == "companion" })
        #expect(companion.attentionNotes == AttentionNoteTemplate.defaultTexts)

        // 2. Legacy JSON without attentionNotes decodes cleanly and backfills companion defaults.
        let legacyCompanionJSON = """
        {"id":"companion","title":"日常伴侣","callName":"小明","systemPrompt":"保持克制","replyLanguage":"跟随输入","defaultVoice":"温和自然","proactiveCooldownSeconds":45,"routingPreference":"auto"}
        """
        let decodedCompanion = try JSONDecoder().decode(PersonaPresetItem.self, from: Data(legacyCompanionJSON.utf8))
        #expect(decodedCompanion.attentionNotes == AttentionNoteTemplate.defaultTexts)

        let legacyCustomJSON = """
        {"id":"custom-1","title":"代码评审","callName":"小明","systemPrompt":"直指缺陷","replyLanguage":"简体中文","defaultVoice":"沉稳播报","proactiveCooldownSeconds":0,"routingPreference":"text"}
        """
        let decodedCustom = try JSONDecoder().decode(PersonaPresetItem.self, from: Data(legacyCustomJSON.utf8))
        #expect(decodedCustom.attentionNotes.isEmpty)

        // 3. Export strips callName (I10) while keeping attention notes; import assigns fresh ID.
        var custom = companion.addingAttentionNote("  我分心刷手机时提醒我  ")
        custom.callName = "私人昵称"
        let exportedData = try JSONEncoder().encode(custom.sanitizedForExport())
        let imported = try JSONDecoder().decode(PersonaPresetItem.self, from: exportedData).sanitizedForImport(newID: "imported-id")
        #expect(imported.id == "imported-id")
        #expect(imported.callName.isEmpty)
        #expect(imported.attentionNotes.contains("我分心刷手机时提醒我"))

        // 4. Oral addition requires confirmation and invokes onAttentionNoteConfirmed.
        let (store, _, _) = try await makeLoadedStore()
        var recorded: [String] = []
        store.onAttentionNoteConfirmed = { recorded.append($0) }
        let proposal = store.presentOverlay(.attentionNoteProposal(note: "我对着镜头举起快递单时帮我读出来"))
        #expect(recorded.isEmpty)
        let ok = await store.handleSpokenOverlayResponse("添加", attribution: .userMicrophone)
        #expect(ok)
        #expect(recorded == ["我对着镜头举起快递单时帮我读出来"])
        #expect(store.overlays.card(id: proposal.id)?.state == .confirmed(by: .voiceUser))

        // 5. Prompt composition honors Quiet Observer vs Proactive tiers.
        let quietPrompt = PersonaPresetItem.composeLiveSystemPrompt(
            callName: "",
            replyLanguagePreference: "跟随输入",
            systemPrompt: "温和自然",
            attentionNotes: ["连续坐了很久提醒我休息"],
            proactivityLevel: .quietObserver
        )
        #expect(quietPrompt.contains("不要主动搭话"))
        #expect(!quietPrompt.contains("连续坐了很久"))
        #expect(quietPrompt.contains("用户最近的语言"))
        let detailed = PersonaPresetItem.composeLiveSystemPrompt(callName: "小林", replyLanguagePreference: "英文优先",
                                                                  systemPrompt: "保留原文", replyStyle: .detailed, scene: "保留原文")
        #expect(detailed.contains("优先用英文详细解释") && detailed.contains("小林"))
        #expect(detailed.components(separatedBy: "保留原文").count == 2)
        #expect(!detailed.contains("简短回答"))
        #expect(PersonaPresetItem.composeLiveSystemPrompt().contains("简体中文简短回答"))

        let proactivePrompt = PersonaPresetItem.composeLiveSystemPrompt(
            callName: "",
            replyLanguagePreference: "跟随输入",
            systemPrompt: "温和自然",
            attentionNotes: ["连续坐了很久提醒我休息"],
            proactivityLevel: .proactive
        )
        #expect(proactivePrompt.contains("可以主动开口的情况"))
        #expect(proactivePrompt.contains("连续坐了很久"))

        // 6. D31: Proactivity level still takes effect when attentionNotes is empty.
        let emptyQuiet = PersonaPresetItem.composeLiveSystemPrompt(
            callName: "",
            replyLanguagePreference: "跟随输入",
            systemPrompt: "温和自然",
            attentionNotes: [],
            proactivityLevel: .quietObserver
        )
        let emptyProactive = PersonaPresetItem.composeLiveSystemPrompt(
            callName: "",
            replyLanguagePreference: "跟随输入",
            systemPrompt: "温和自然",
            attentionNotes: [],
            proactivityLevel: .proactive
        )
        #expect(emptyQuiet != emptyProactive)
        #expect(emptyQuiet.contains("不要主动搭话"))
        #expect(emptyProactive.contains("主动开口"))
    }

    /// The interface shows a translated preview only for unedited built-in prompts; what the model gets never changes.
    @Test func promptPreviewLocalizesOnlyUneditedBuiltins() {
        let focus = try! #require(PersonaPresetItem.defaults.first { $0.id == "focus" })
        CoreL10n.withLocale(Locale(identifier: "en")) {
            #expect(focus.localizedSystemPromptPreview == "Help me stay focused on the work in front of me.")
        }
        CoreL10n.withLocale(Locale(identifier: "zh-Hans")) {
            #expect(focus.localizedSystemPromptPreview == "优先帮我专注于眼前的工作。")
        }
        var edited = focus
        edited.systemPrompt = "只在我提问时回答。"
        #expect(edited.localizedSystemPromptPreview == "只在我提问时回答。")
        let companion = try! #require(PersonaPresetItem.defaults.first { $0.id == "companion" })
        #expect(companion.localizedSystemPromptPreview.isEmpty)
    }
}
