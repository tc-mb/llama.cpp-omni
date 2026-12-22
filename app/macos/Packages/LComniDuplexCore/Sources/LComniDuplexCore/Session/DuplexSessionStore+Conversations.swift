import Foundation

extension DuplexSessionStore {
    // MARK: - Conversation Management

    private func handleConversationSwitchOverlays(leaving previousID: UUID, wasTemporary: Bool) {
        if wasTemporary {
            if live.isLiveNonEnded && conversation.liveSessionIsTemporary && conversation.liveConversationID == previousID {
                overlays.collapseForTopicShift(in: previousID)
            } else {
                // I5: temporary chat leaves zero trace in overlay history.
                overlays.clearConversation(previousID)
            }
        } else {
            overlays.collapseForTopicShift(in: previousID)
        }
    }

    public func createNewConversation(isTemporary: Bool = false) throws {
        guard !conversation.isGeneratingTurn else { throw StoreActionRejection.invalidState }
        if isTemporary && live.isLiveNonEnded { throw StoreActionRejection.liveSessionBlocksGlobalSwitch }
        let leavingID = conversation.activeConversationID
        let wasTemp = conversation.isTemporary
        conversation.createNewConversation(isTemporary: isTemporary)
        handleConversationSwitchOverlays(leaving: leavingID, wasTemporary: wasTemp)
        modelSlot.capabilityGapPrompt = nil
    }

    /// Toggles temporary conversation mode: enters a fresh temporary chat, or cancels/exits it back to ordinary mode.
    public func toggleTemporaryConversation() throws {
        guard !conversation.isGeneratingTurn else { throw StoreActionRejection.invalidState }
        guard !live.isLiveNonEnded else { throw StoreActionRejection.liveSessionBlocksGlobalSwitch }
        let leavingID = conversation.activeConversationID
        let wasTemp = conversation.isTemporary
        if conversation.isTemporary {
            conversation.exitTemporaryConversation()
        } else {
            conversation.createNewConversation(isTemporary: true)
        }
        handleConversationSwitchOverlays(leaving: leavingID, wasTemporary: wasTemp)
        modelSlot.capabilityGapPrompt = nil
    }

    public func clearAllConversations(makeTemporary: Bool = false) throws {
        guard !live.isLiveNonEnded else { throw StoreActionRejection.liveSessionBlocksGlobalSwitch }
        guard !conversation.isGeneratingTurn else { throw StoreActionRejection.invalidState }
        let idsToClear = conversation.conversations.map(\.id) + [conversation.activeConversationID]
        try conversation.clearAllConversations(makeTemporary: makeTemporary) { [mediaHost] rec in
            mediaHost.reclaimRecording(rec)
        }
        for id in Set(idsToClear) { overlays.clearConversation(id) }
        ambientRecall.clearAll()
        deletionTask?.cancel()
        deletionTask = nil
        modelSlot.capabilityGapPrompt = nil
    }

    public func restoreSavedTuning(preset: RunPreset, params: DuplexTuningParams) {
        modelSlot.restoreSavedTuning(preset: preset, params: params)
    }

    public func selectConversation(_ id: UUID) throws {
        guard !conversation.isGeneratingTurn else { throw StoreActionRejection.invalidState }
        let leavingID = conversation.activeConversationID
        let wasTemp = conversation.isTemporary
        conversation.selectConversation(id)
        if leavingID != conversation.activeConversationID {
            handleConversationSwitchOverlays(leaving: leavingID, wasTemporary: wasTemp)
        }
        modelSlot.capabilityGapPrompt = nil
    }

    public func selectAmbientStream() throws {
        guard !conversation.isGeneratingTurn else { throw StoreActionRejection.invalidState }
        let leavingID = conversation.activeConversationID
        let wasTemp = conversation.isTemporary
        conversation.selectAmbientStream()
        if leavingID != conversation.activeConversationID {
            handleConversationSwitchOverlays(leaving: leavingID, wasTemporary: wasTemp)
        }
        modelSlot.capabilityGapPrompt = nil
    }

    public func clearAmbientStream() throws {
        try conversation.clearAmbientStream { [mediaHost] rec in
            mediaHost.reclaimRecording(rec)
        }
    }

    @discardableResult
    public func pruneAmbientStream(olderThan cutoffDate: Date) throws -> Int {
        try conversation.pruneAmbientStream(olderThan: cutoffDate) { [mediaHost] rec in
            mediaHost.reclaimRecording(rec)
        }
    }

    public func returnToLiveConversation() throws {
        guard !conversation.isGeneratingTurn else { throw StoreActionRejection.invalidState }
        conversation.returnToLiveConversation()
    }

    public func deleteConversation(_ id: UUID) throws {
        guard pendingDeletionConversation?.summary.id != id else { return }
        try conversation.deleteConversation(id) { [mediaHost] rec in
            mediaHost.reclaimRecording(rec)
        }
        guard pendingDeletionConversation?.summary.id == id else { return }
        deletionTask?.cancel()
        let deadline = ContinuousClock.now + undoDeletionDelay
        deletionTask = Task { [weak self] in
            do { try await Task.sleep(until: deadline, clock: .continuous) } catch { return }
            guard let self, self.pendingDeletionConversation?.summary.id == id else { return }
            self.commitConversationDeletion()
        }
    }

    public func renameConversation(_ id: UUID, title: String) {
        conversation.renameConversation(id, title: title)
    }

    public func deleteConversationImmediately(_ id: UUID) throws {
        let wasPending = pendingDeletionConversation?.summary.id == id
        try conversation.deleteConversationImmediately(id) { [mediaHost] rec in mediaHost.reclaimRecording(rec) }
        if wasPending {
            deletionTask?.cancel()
            deletionTask = nil
        }
    }

    public func undoConversationDeletion() {
        deletionTask?.cancel()
        deletionTask = nil
        conversation.undoConversationDeletion()
    }

    public func commitConversationDeletion() {
        deletionTask?.cancel()
        deletionTask = nil
        do { try conversation.commitConversationDeletion { [mediaHost] rec in mediaHost.reclaimRecording(rec) } }
        catch { lastRuntimeError = error.localizedDescription }
    }

    public func setTranscriptionState(conversationID: UUID, sessionID: UUID, state: SessionTranscriptionState) {
        conversation.setTranscriptionState(conversationID: conversationID, sessionID: sessionID, state: state)
    }

    public func applyUserTranscription(conversationID: UUID, sessionID: UUID, segments: [UserTranscriptSegment]) {
        conversation.applyUserTranscription(conversationID: conversationID, sessionID: sessionID, segments: segments)
    }

    // MARK: - Ambient 24h Text Recall Facade (Strict I5 Isolation)

    @discardableResult
    public func recordAmbientRecallText(
        _ text: String,
        speaker: AmbientRecallEntry.Speaker = .contextSummary,
        now: Date = .now
    ) -> AmbientRecallEntry? {
        let isTemp = conversation.isTemporary || (live.isLiveNonEnded && conversation.liveSessionIsTemporary)
        return ambientRecall.record(text: text, speaker: speaker, isTemporaryConversation: isTemp, now: now)
    }

    public func ambientRecallEntries(now: Date = .now) -> [AmbientRecallEntry] {
        let isTemp = conversation.isTemporary || (live.isLiveNonEnded && conversation.liveSessionIsTemporary)
        return ambientRecall.activeEntries(isTemporaryConversation: isTemp, now: now)
    }

    // MARK: - Dialogue Overlay & Card Terminal-State Facade (`information-architecture.md`)

    public var visibleOverlays: [ConversationOverlayCard] {
        overlays.visibleCards(for: conversation.activeConversationID).filter { card in
            guard case .dueReminder(let reminderID, _) = card.kind else { return true }
            if let item = reminders.items.first(where: { $0.id == reminderID }) {
                return item.status != .completed && item.status != .cancelled && item.status != .snoozed
            }
            return true
        }
    }

    public var retrievableCollapsedOverlays: [ConversationOverlayCard] {
        guard !conversation.isTemporary else { return [] }
        return overlays.retrievableCollapsedCards(for: conversation.activeConversationID)
    }

    public var activeLiveHandoffOverlay: ConversationOverlayCard? {
        overlays.activeLiveHandoff(for: conversation.activeConversationID)
    }

    /// Card-first active due-reminder overlays for HUD/main-window rendering (hidden when locked or away).
    /// Filtered against authoritative `reminders.items` (`I13`) so resolving a reminder on any surface clears its overlay.
    public var activeDueReminderOverlays: [ConversationOverlayCard] {
        guard !live.isScreenLocked, !reminders.isAppLocked, !live.deskPresence.isAway else { return [] }
        return overlays.activeDueReminderCards.filter { card in
            guard case .dueReminder(let reminderID, _) = card.kind else { return false }
            guard let item = reminders.items.first(where: { $0.id == reminderID }) else { return false }
            return item.status == .triggered || item.status == .missedWhileAway
        }
    }

    @discardableResult
    public func presentOverlay(
        _ kind: ConversationOverlayKind,
        in conversationID: UUID? = nil,
        timeoutSeconds: Int? = nil,
        at now: Date = .now
    ) -> ConversationOverlayCard {
        overlays.present(kind, in: conversationID ?? conversation.activeConversationID, timeoutSeconds: timeoutSeconds, at: now)
    }

    /// Confirms an overlay card via click or user-attributed voice, running the exact same underlying action.
    public func confirmOverlay(
        id: UUID,
        by source: OverlayResolutionSource = .click,
        at now: Date = .now
    ) async throws {
        guard let card = overlays.card(id: id), card.state == .active else { return }
        switch card.kind {
        case .liveHandoff(let targetModelID, _, _):
            if live.isLiveNonEnded {
                await endLiveSession()
            }
            if let profile = modelSlot.availableModels.first(where: { $0.id == targetModelID }),
               profile.id != modelSlot.selectedModel.id {
                try await switchModel(to: profile)
            }
            overlays.settle(id: id, confirmed: true, by: source, at: now)

        case .reminderProposal(let title, let fireAt, let tier, let snippet):
            guard !conversation.isTemporary else {
                throw StoreActionRejection.temporaryConversationForbidsReminders
            }
            _ = try await scheduleReminder(
                title: title,
                contextSnippet: snippet,
                tier: tier,
                fireAt: fireAt,
                conversationID: card.conversationID,
                now: now
            )
            overlays.settle(id: id, confirmed: true, by: source, at: now)

        case .attentionNoteProposal(let note):
            guard !conversation.isTemporary else {
                throw StoreActionRejection.invalidState
            }
            let trimmed = note.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { throw StoreActionRejection.invalidState }
            onAttentionNoteConfirmed?(trimmed)
            overlays.settle(id: id, confirmed: true, by: source, at: now)

        case .preferenceProposal(let text):
            guard !conversation.isTemporary else {
                throw StoreActionRejection.invalidState
            }
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { throw StoreActionRejection.invalidState }
            onPreferenceConfirmed?(trimmed)
            overlays.settle(id: id, confirmed: true, by: source, at: now)

        case .dueReminder(let reminderID, _):
            settlingOverlayReminderID = reminderID
            defer { if settlingOverlayReminderID == reminderID { settlingOverlayReminderID = nil } }
            _ = try await reminders.completeReminder(id: reminderID, now: now)
            overlays.settle(id: id, confirmed: true, by: source, at: now)

        case .waitingTask, .informationalNotice:
            overlays.settle(id: id, confirmed: true, by: source, at: now)
        }
    }

    /// Dismisses an overlay card without executing any pending side effect.
    public func dismissOverlay(
        id: UUID,
        by source: OverlayResolutionSource = .click,
        at now: Date = .now
    ) {
        overlays.settle(id: id, confirmed: false, by: source, at: now)
    }

    /// Snoozes a due-reminder overlay by `bySeconds` (default 10 minutes) and closes the card.
    public func snoozeDueReminderOverlay(
        id: UUID,
        bySeconds: TimeInterval = 600,
        by source: OverlayResolutionSource = .click,
        at now: Date = .now
    ) async throws {
        guard let card = overlays.card(id: id), card.state == .active,
              case .dueReminder(let reminderID, _) = card.kind else { return }
        settlingOverlayReminderID = reminderID
        defer { if settlingOverlayReminderID == reminderID { settlingOverlayReminderID = nil } }
        _ = try await reminders.snoozeReminder(id: reminderID, by: bySeconds, now: now)
        overlays.settle(id: id, confirmed: true, by: source, at: now)
    }

    /// Re-opens an unhandled confirmation card that previously collapsed into conversation history.
    @discardableResult
    public func reopenCollapsedOverlay(id: UUID, at now: Date = .now) -> ConversationOverlayCard? {
        overlays.reopenCollapsedCard(id: id, at: now)
    }

    /// Applies a spoken response ("好" / "不用" / "知道了" / "延后") to the top active overlay.
    /// Enforces `I13` (only `.userMicrophone` attribution may act) and `L2` (never bypasses safety hard brakes).
    @discardableResult
    public func handleSpokenOverlayResponse(
        _ utterance: String,
        attribution: UtteranceAttribution,
        at now: Date = .now
    ) async -> Bool {
        guard attribution.allowsUserFactOrAction else { return false }
        guard let intent = SpokenOverlayIntent.parse(utterance) else { return false }

        let targetCard = visibleOverlays.last(where: { $0.state == .active && $0.kind.allowsSpokenConfirmation })
            ?? activeDueReminderOverlays.last
        if let activeCard = targetCard {
            switch intent {
            case .confirm:
                do {
                    try await confirmOverlay(id: activeCard.id, by: .voiceUser, at: now)
                    return true
                } catch {
                    lastRuntimeError = error.localizedDescription
                    return false
                }
            case .dismiss:
                if case .dueReminder(let reminderID, _) = activeCard.kind {
                    settlingOverlayReminderID = reminderID
                    defer { if settlingOverlayReminderID == reminderID { settlingOverlayReminderID = nil } }
                    await reminders.cancelReminder(id: reminderID, now: now)
                }
                dismissOverlay(id: activeCard.id, by: .voiceUser, at: now)
                return true
            case .acknowledge:
                if activeCard.category == .informational {
                    dismissOverlay(id: activeCard.id, by: .voiceUser, at: now)
                    return true
                }
                if case .dueReminder = activeCard.kind {
                    dismissOverlay(id: activeCard.id, by: .voiceUser, at: now)
                    return true
                }
                return false
            case .snooze:
                if case .dueReminder = activeCard.kind {
                    do {
                        try await snoozeDueReminderOverlay(id: activeCard.id, by: .voiceUser, at: now)
                        return true
                    } catch {
                        lastRuntimeError = error.localizedDescription
                        return false
                    }
                }
                return false
            }
        }

        // Fall back to top non-hard-brake presence banners (`L2`: hard brakes strictly require manual click).
        if live.pendingAmbientReturnPrompt != nil, !live.requiresManualPresenceResume {
            switch intent {
            case .confirm:
                do {
                    try confirmReturnToContinuousAmbient()
                    return true
                } catch {
                    lastRuntimeError = error.localizedDescription
                    return false
                }
            case .dismiss, .acknowledge:
                dismissAmbientReturnPrompt()
                return true
            case .snooze:
                return false
            }
        }

        if let summary = live.pendingAwayReturnSummary,
           !summary.requiresManualResume,
           !live.requiresManualPresenceResume,
           (intent == .acknowledge || intent == .dismiss) {
            dismissAwayReturnSummary()
            return true
        }

        return false
    }

    /// Expires timed-out overlays and non-hard-brake informational banners (`information-architecture.md` rules 2–3).
    /// `L2` safety hard-brake banners never auto-expire or auto-execute.
    public func expireTimedOutOverlays(at now: Date = .now) {
        overlays.expireTimedOutCards(at: now)
        if informationalBannerTimeoutSeconds > 0 {
            if let prompt = live.pendingAmbientReturnPrompt,
               now.timeIntervalSince(prompt.createdAt) >= informationalBannerTimeoutSeconds {
                live.pendingAmbientReturnPrompt = nil
            }
            if let summary = live.pendingAwayReturnSummary,
               !summary.requiresManualResume,
               !live.requiresManualPresenceResume,
               now.timeIntervalSince(summary.returnedAt) >= informationalBannerTimeoutSeconds {
                live.pendingAwayReturnSummary = nil
            }
        }
    }

    // MARK: - Hybrid Two-Tier Reminder Facade (I5 / I8 / I9)

    @discardableResult
    public func scheduleReminder(
        title: String,
        contextSnippet: String? = nil,
        tier: ReminderTier,
        fireAt: Date,
        recurrence: ReminderRecurrence = .once,
        conversationID: UUID? = nil,
        now: Date = .now
    ) async throws -> ReminderItem {
        let targetConversationID = conversationID ?? conversation.activeConversationID
        return try await reminders.scheduleReminder(
            title: title,
            contextSnippet: contextSnippet,
            tier: tier,
            fireAt: fireAt,
            recurrence: recurrence,
            conversationID: targetConversationID,
            conversationIsAmbientStream: targetConversationID == conversation.ambientStreamID,
            isTemporaryConversation: conversation.isTemporary,
            now: now
        )
    }

    // MARK: - I13 User-Side Fact Attribution & Card-First Delivery (`state-and-invariants.md` I13, `memory-agent-routing.md` §0.3)

    /// Records a reminder extracted from a spoken turn strictly under `I13`:
    /// - `.userMicrophone`: writes authoritatively to `ReminderStore` (blocked in `I5` temp chat).
    /// - `.uncertain`: NEVER writes directly; raises a `.reminderProposal` confirmation card.
    /// - `.modelOutput` / `.systemAudio`: strictly rejected with zero side effects.
    @discardableResult
    public func recordFactReminderFromUtterance(
        title: String,
        contextSnippet: String? = nil,
        tier: ReminderTier,
        fireAt: Date,
        recurrence: ReminderRecurrence = .once,
        attribution: UtteranceAttribution,
        conversationID: UUID? = nil,
        now: Date = .now
    ) async throws -> UserFactWriteOutcome<ReminderItem> {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .rejected(.emptyContent) }
        guard !conversation.isTemporary else { return .rejected(.temporaryConversation) }
        switch attribution {
        case .modelOutput, .systemAudio:
            return .rejected(.nonUserAttribution)
        case .uncertain:
            let card = presentOverlay(
                .reminderProposal(title: trimmed, fireAt: fireAt, tier: tier, contextSnippet: contextSnippet),
                in: conversationID ?? conversation.activeConversationID,
                at: now
            )
            return .needsConfirmation(card)
        case .userMicrophone:
            let item = try await scheduleReminder(
                title: trimmed,
                contextSnippet: contextSnippet,
                tier: tier,
                fireAt: fireAt,
                recurrence: recurrence,
                conversationID: conversationID,
                now: now
            )
            return .committed(item)
        }
    }

    /// Records a global user preference candidate strictly under `I13` and `I5`:
    /// - `.userMicrophone`: invokes `onPreferenceConfirmed` and returns `.committed`.
    /// - `.uncertain`: raises a `.preferenceProposal` confirmation card without writing.
    /// - `.modelOutput` / `.systemAudio`: strictly rejected.
    @discardableResult
    public func recordFactPreferenceFromUtterance(
        _ preference: String,
        attribution: UtteranceAttribution,
        now: Date = .now
    ) -> UserFactWriteOutcome<String> {
        let trimmed = preference.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .rejected(.emptyContent) }
        guard !conversation.isTemporary else { return .rejected(.temporaryConversation) }
        switch attribution {
        case .modelOutput, .systemAudio:
            return .rejected(.nonUserAttribution)
        case .uncertain:
            let card = presentOverlay(.preferenceProposal(text: trimmed), at: now)
            return .needsConfirmation(card)
        case .userMicrophone:
            onPreferenceConfirmed?(trimmed)
            return .committed(trimmed)
        }
    }

    /// Records an ambient 24h recall text entry while enforcing `I13` speaker attribution:
    /// only `.userMicrophone` may be stored as `.user`; `.systemAudio` and `.uncertain` never enter user recall.
    @discardableResult
    public func recordAmbientRecallFromUtterance(
        _ text: String,
        attribution: UtteranceAttribution,
        now: Date = .now
    ) -> AmbientRecallEntry? {
        switch attribution {
        case .userMicrophone:
            return recordAmbientRecallText(text, speaker: .user, now: now)
        case .modelOutput:
            return recordAmbientRecallText(text, speaker: .assistant, now: now)
        case .systemAudio, .uncertain:
            return nil
        }
    }

    /// Evaluates due reminders and deterministically routes each triggered item (`memory-agent-routing.md` §0.3):
    /// - User at desk & unlocked → `.overlayCard` (raises `.dueReminder` card first; Omni voice is an enhancement).
    /// - User away from desk, screen-locked, or app-locked → `.systemNotification` (never opens HUD or speaks).
    @discardableResult
    public func evaluateDueRemindersWithDelivery(
        now: Date = .now,
        politeDeferralSeconds: TimeInterval = 15
    ) -> [DueReminderDelivery] {
        let isAwayOrLocked = live.deskPresence.isAway || live.isScreenLocked || reminders.isAppLocked
        let shouldDefer = !isAwayOrLocked && (
            live.isYieldedForAudioContention ||
            (live.lifecycle == .active && (live.turnState == .userSpeaking || live.turnState == .overlap))
        )
        let triggered = reminders.evaluateDueReminders(
            now: now,
            deferPolitely: shouldDefer,
            politeDeferralSeconds: politeDeferralSeconds
        )
        let route: DueReminderDeliveryRoute = isAwayOrLocked ? .systemNotification : .overlayCard
        return triggered.map { item in
            if route == .overlayCard {
                let targetConversation = item.conversationID ?? conversation.ambientStreamID
                presentOverlay(
                    .dueReminder(reminderID: item.id, title: item.title),
                    in: targetConversation,
                    at: now
                )
            }
            return DueReminderDelivery(reminder: item, route: route)
        }
    }

    @discardableResult
    public func evaluateDueReminders(now: Date = .now, politeDeferralSeconds: TimeInterval = 15) -> [ReminderItem] {
        evaluateDueRemindersWithDelivery(now: now, politeDeferralSeconds: politeDeferralSeconds).map(\.reminder)
    }

    public func handleReminderNotificationTap(reminderID: UUID) -> ReminderNotificationNavigationDecision {
        reminders.handleSystemNotificationTap(reminderID: reminderID)
    }

    @discardableResult
    public func consumePendingReminderNotificationAfterUnlock() throws -> PendingReminderNavigation? {
        guard let pending = reminders.consumePendingNotificationAfterUnlock() else { return nil }
        if let targetID = pending.conversationID {
            try selectConversation(targetID)
        }
        return pending
    }
}
