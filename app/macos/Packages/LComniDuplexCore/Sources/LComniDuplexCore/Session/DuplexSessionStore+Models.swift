import Foundation

extension DuplexSessionStore {
    // MARK: - Profile Selection & Turn-Based Conversation

    public func switchModel(to profile: ModelProfile) async throws {
        try checkModelOperation()
        guard !conversation.isCancellingTurn else { throw StoreActionRejection.invalidState }
        try modelSlot.requireMemoryFit(for: profile)
        if profile == modelSlot.selectedModel, modelSlot.residentModelIDs.contains(profile.id) {
            modelSlot.capabilityGapPrompt = nil
            return
        }
        await endTypedExchangeForModelOperation()
        try checkModelOperation()
        modelSlot.modelOperationInProgress = true
        modelSlot.loadingProfileID = profile.id
        let previousModel = modelSlot.selectedModel
        let previousBundleState = modelSlot.bundleState
        let conversationID = conversation.activeConversationID
        let hasResidentOmni = modelSlot.availableModels.contains {
            $0.family == .omniDuplex && modelSlot.residentModelIDs.contains($0.id)
        }
        let preserveCoResident = runtime.supportsCoResidentSpecialists &&
            modelSlot.isModelLoaded &&
            (hasResidentOmni || previousModel.family == .omniDuplex || profile.family == .omniDuplex)
        lastRuntimeError = nil
        defer {
            modelSlot.loadingProfileID = nil
            modelSlot.modelOperationInProgress = false
        }
        await cancelTurnGeneration()
        if !preserveCoResident {
            if modelSlot.isModelLoaded {
                try await runtime.unloadBundle()
            }
            modelSlot.residentModelIDs.removeAll()
            modelSlot.bundleState = .unloaded
            live.visionState = nil
            modelSlot.voiceState = nil
            telemetry.footprint.helperBytes = nil
        }
        do {
            try await runtime.selectModelProfile(profile)
        } catch {
            if case .quarantined = modelSlot.bundleState { throw error }
            if !preserveCoResident {
                modelSlot.residentModelIDs.removeAll()
                modelSlot.bundleState = .failed(reason: error.localizedDescription)
            } else if modelSlot.residentModelIDs.isEmpty || !modelSlot.residentModelIDs.contains(previousModel.id) {
                // Evicted the previous resident before the replacement failed: never leave a phantom `.loaded` state.
                modelSlot.bundleState = .failed(reason: error.localizedDescription)
            } else if case .loading = modelSlot.bundleState {
                modelSlot.bundleState = previousBundleState
            }
            throw error
        }
        switch modelSlot.bundleState {
        case .failed, .quarantined: throw StoreActionRejection.invalidState
        default: break
        }
        modelSlot.selectedModel = profile
        if preserveCoResident {
            if previousModel.family != .omniDuplex && profile.family != .omniDuplex && previousModel.id != profile.id {
                modelSlot.residentModelIDs.remove(previousModel.id)
            }
            modelSlot.residentModelIDs.insert(profile.id)
        }
        if previousModel.id != profile.id {
            conversation.recordModelSwitch(.init(fromModelID: previousModel.id, fromModelName: previousModel.displayName,
                                                 toModelID: profile.id, toModelName: profile.displayName),
                                           conversationID: conversationID)
        }
        modelSlot.capabilities.model = profile.capabilities
        modelSlot.capabilities.engine = runtime.capabilities
        if !profile.capabilities.contains(.liveVoice) && !preserveCoResident {
            telemetry.clearForNonLiveSwitch()
        }
        modelSlot.capabilityGapPrompt = nil
    }

    /// Non-destructively dispatches a turn-based subtask to a specialist model (`I12`).
    /// On 32 GiB+ co-resident runtimes (`runtime.supportsCoResidentSpecialists == true`), keeps a loaded
    /// Omni bundle resident without calling `unloadBundle()`, and attaches a default-visible `SpecialistDispatchStep`
    /// to the assistant reply (decoupled from `isDeveloperMode`).
    @discardableResult
    public func dispatchSpecialistTurn(
        specialist: ModelProfile,
        taskDescription: String,
        prompt: String? = nil,
        attachments: [TurnAttachment]? = nil,
        deepThinking: Bool? = nil,
        iconName: String? = nil
    ) async throws -> SpecialistDispatchStep {
        guard !reminders.isAppLocked, !live.isScreenLocked else {
            throw StoreActionRejection.appLocked
        }
        if !runtime.supportsCoResidentSpecialists {
            try checkModelOperation()
        } else {
            guard !live.liveClosing, !modelSlot.modelOperationInProgress else { throw StoreActionRejection.invalidState }
            switch modelSlot.bundleState {
            case .quarantined(_, true): throw StoreActionRejection.waitingForHelperReap
            case .loading, .unloading: throw StoreActionRejection.invalidState
            default: break
            }
        }
        guard !conversation.isGeneratingTurn, !conversation.isViewingOtherConversationDuringLive else {
            throw StoreActionRejection.invalidState
        }
        guard specialist.capabilities.contains(.turnBasedText),
              modelSlot.capabilities.engine.contains(.turnBasedText),
              modelSlot.capabilities.platformVerified.contains(.turnBasedText) else {
            throw StoreActionRejection.capabilityUnavailable(.turnBasedText)
        }

        let usedDraft = prompt == nil && attachments == nil
        let originalDraftText = conversation.draftText
        let resolvedPrompt = (prompt ?? conversation.draftText).trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedAttachments = attachments ?? conversation.draftAttachments
        guard !resolvedPrompt.isEmpty || !resolvedAttachments.isEmpty else {
            throw StoreActionRejection.invalidState
        }
        if !resolvedAttachments.isEmpty {
            guard specialist.capabilities.contains(.turnBasedVisionDocs),
                  modelSlot.capabilities.engine.contains(.turnBasedVisionDocs),
                  modelSlot.capabilities.platformVerified.contains(.turnBasedVisionDocs) else {
                throw StoreActionRejection.capabilityUnavailable(.turnBasedVisionDocs)
            }
        }
        try modelSlot.requireMemoryFit(for: specialist)

        var step = SpecialistDispatchStep.forProfile(specialist, taskDescription: taskDescription, readiness: .running)
        if let iconName { step.iconName = iconName }

        let assistant = TurnMessage(
            role: .assistant,
            modelID: specialist.id,
            modelShortName: specialist.shortName,
            text: "",
            isStreaming: true,
            dispatchSteps: [step]
        )
        let request = TurnMessageRequest(
            messageID: assistant.id,
            modelID: specialist.id,
            prompt: resolvedPrompt,
            attachments: resolvedAttachments,
            nCtx: modelSlot.params.nCtx,
            history: conversation.messages,
            deepThinking: deepThinking
        )
        conversation.appendTurnMessage(TurnMessage(
            role: .user,
            modelID: modelSlot.selectedModel.id,
            modelShortName: modelSlot.selectedModel.shortName,
            text: resolvedPrompt,
            attachments: resolvedAttachments
        ))
        conversation.appendTurnMessage(assistant)
        conversation.activeTurnID = assistant.id
        activeDispatchTasks[step.id] = (step.modelDisplayName, taskDescription)
        overlays.collapseForTopicShift(in: conversation.activeConversationID)
        scheduleDispatchTimeoutWatchdog(for: assistant.id)
        telemetry.lastTelemetrySource = .turn
        lastRuntimeError = nil
        if usedDraft {
            conversation.draftText = ""
            conversation.draftAttachments.removeAll()
        }
        modelSlot.capabilityGapPrompt = nil
        do {
            try await runtime.dispatchSpecialistTurn(request, specialist: specialist)
        } catch {
            cancelDispatchTimeoutWatchdog()
            activeDispatchTasks.removeValue(forKey: step.id)
            if conversation.activeTurnID == assistant.id, let index = conversation.activeTurnIndex(for: assistant.id) {
                conversation.activeTurnID = nil
                if case .turnMessage(let msg) = conversation.timeline[index],
                   msg.text.isEmpty, msg.thinkingText == nil,
                   usedDraft, conversation.draftText.isEmpty, conversation.draftAttachments.isEmpty {
                    conversation.removeTurnPair(endingAt: index)
                    conversation.draftText = originalDraftText
                    conversation.draftAttachments = resolvedAttachments
                } else {
                    conversation.mutateTurnMessage(at: index) { msg in
                        msg.isStreaming = false
                        self.settlePendingDispatchSteps(&msg, as: .fallback, detail: error.localizedDescription)
                    }
                }
            }
            throw error
        }
        return step
    }

    /// Updates or appends a specialist dispatch step on a message (`I12`, always visible independent of `isDeveloperMode`).
    public func recordSpecialistDispatch(_ step: SpecialistDispatchStep, forMessageID messageID: UUID) {
        conversation.upsertSpecialistDispatch(step, forMessageID: messageID)
    }

    /// Appends a companion action trace item on a message (`I11` / `I12`).
    public func recordActionTraceItem(_ item: ActionTraceItem, forMessageID messageID: UUID) {
        conversation.appendActionTraceItem(item, forMessageID: messageID)
    }

    /// Returns the default-visible lightweight dispatch trace for a message, intentionally decoupled from `isDeveloperMode`.
    public func visibleDispatchTrace(for message: TurnMessage) -> TurnActionTrace? {
        message.effectiveActionTrace
    }

    public func requestStartLiveOrPrompt() async throws {
        if !modelSlot.capabilities.model.contains(.liveVoice) {
            guard let prompt = modelSlot.makeCapabilityGap(.liveVoice, wantsLiveStart: true) else {
                throw StoreActionRejection.capabilityUnavailable(.liveVoice)
            }
            modelSlot.capabilityGapPrompt = prompt
            return
        }
        try await startLiveSession()
    }

    public func attachDraftItemOrPrompt(_ attachment: TurnAttachment) {
        if !conversation.draftAttachments.contains(where: { $0.id == attachment.id }) {
            conversation.draftAttachments.append(attachment)
        }
        if !modelSlot.capabilities.model.contains(.turnBasedVisionDocs) {
            modelSlot.capabilityGapPrompt = modelSlot.makeCapabilityGap(
                .turnBasedVisionDocs,
                attachment: attachment,
                supportsDocumentAttachments: runtime.supportsDocumentAttachments
            )
        }
    }

    public func confirmCapabilityGapSwitch() async throws {
        guard let prompt = modelSlot.capabilityGapPrompt else { return }
        try await switchModel(to: prompt.suggestedModel)
        if prompt.wantsLiveStart { try await startLiveSession() }
    }

    public func dismissCapabilityGapPrompt() { modelSlot.capabilityGapPrompt = nil }

    public func sendDraftMessage(deepThinking: Bool? = nil) async throws {
        guard !reminders.isAppLocked, !live.isScreenLocked else {
            throw StoreActionRejection.appLocked
        }
        try checkModelOperation()
        guard !conversation.isGeneratingTurn, !conversation.isViewingOtherConversationDuringLive else {
            throw StoreActionRejection.invalidState
        }
        guard modelSlot.capabilities.allows(.turnBasedText) else {
            throw StoreActionRejection.capabilityUnavailable(.turnBasedText)
        }
        let originalText = conversation.draftText
        let text = conversation.draftText.trimmingCharacters(in: .whitespacesAndNewlines)
        let attachments = conversation.draftAttachments
        guard !text.isEmpty || !attachments.isEmpty else { return }
        if !attachments.isEmpty, !modelSlot.capabilities.allows(.turnBasedVisionDocs) {
            modelSlot.capabilityGapPrompt = modelSlot.makeCapabilityGap(
                .turnBasedVisionDocs,
                attachment: attachments.last,
                supportsDocumentAttachments: runtime.supportsDocumentAttachments
            )
            throw StoreActionRejection.capabilityUnavailable(.turnBasedVisionDocs)
        }
        try modelSlot.requireMemoryFit(for: modelSlot.selectedModel)

        let assistant = TurnMessage(role: .assistant, modelID: modelSlot.selectedModel.id,
                                    modelShortName: modelSlot.selectedModel.shortName, text: "", isStreaming: true)
        let request = TurnMessageRequest(messageID: assistant.id, modelID: modelSlot.selectedModel.id, prompt: text,
                                         attachments: attachments, nCtx: modelSlot.params.nCtx, history: conversation.messages,
                                         deepThinking: deepThinking)
        conversation.appendTurnMessage(TurnMessage(role: .user, modelID: modelSlot.selectedModel.id,
                                                   modelShortName: modelSlot.selectedModel.shortName,
                                                   text: text, attachments: attachments))
        conversation.appendTurnMessage(assistant)
        conversation.activeTurnID = assistant.id
        overlays.collapseForTopicShift(in: conversation.activeConversationID)
        telemetry.lastTelemetrySource = .turn
        lastRuntimeError = nil
        conversation.draftText = ""
        conversation.draftAttachments.removeAll()
        modelSlot.capabilityGapPrompt = nil
        do {
            try await runtime.sendTurnMessage(request)
        } catch {
            if conversation.activeTurnID == assistant.id, let index = conversation.activeTurnIndex(for: assistant.id) {
                conversation.activeTurnID = nil
                if case .turnMessage(let msg) = conversation.timeline[index],
                   msg.text.isEmpty, msg.thinkingText == nil, conversation.draftText.isEmpty, conversation.draftAttachments.isEmpty {
                    conversation.removeTurnPair(endingAt: index)
                    conversation.draftText = originalText
                    conversation.draftAttachments = attachments
                } else {
                    conversation.mutateTurnMessage(at: index) { msg in
                        msg.isStreaming = false
                        self.settlePendingDispatchSteps(&msg, as: .fallback, detail: error.localizedDescription)
                    }
                }
            }
            throw error
        }
    }

    /// Settles every still-pending dispatch step of `msg` (fault, failed send, cancel, timeout), so no row waits forever.
    func settlePendingDispatchSteps(_ msg: inout TurnMessage, as terminal: SpecialistReadinessState, detail: String? = nil) {
        for index in msg.dispatchSteps.indices where msg.dispatchSteps[index].isPending {
            let meta = activeDispatchTasks.removeValue(forKey: msg.dispatchSteps[index].id)
            msg.dispatchSteps[index].settle(as: terminal, taskDescription: meta?.taskDescription ?? "", detail: detail)
        }
    }

    func scheduleDispatchTimeoutWatchdog(for messageID: UUID) {
        cancelDispatchTimeoutWatchdog()
        guard specialistDispatchTimeoutSeconds > 0 else { return }
        let timeout = specialistDispatchTimeoutSeconds
        dispatchTimeoutTask = Task { [weak self] in
            do { try await Task.sleep(for: .seconds(timeout)) } catch { return }
            guard let self, self.conversation.activeTurnID == messageID else { return }
            self.expireTimedOutDispatches(at: .now)
        }
    }

    func cancelDispatchTimeoutWatchdog() {
        dispatchTimeoutTask?.cancel()
        dispatchTimeoutTask = nil
    }

    /// Transitions any still-pending specialist dispatch on the active turn into `.failed` once past timeout,
    /// guaranteeing no "正在准备 / 正在请…" placeholder waits indefinitely (`information-architecture.md` rule 3).
    @discardableResult
    public func expireTimedOutDispatches(at now: Date = .now) -> Bool {
        guard specialistDispatchTimeoutSeconds > 0,
              let id = conversation.activeTurnID,
              let index = conversation.activeTurnIndex(for: id),
              case .turnMessage(let existing) = conversation.timeline[index] else {
            return false
        }
        let hasExpiredStep = existing.dispatchSteps.contains { step in
            step.isPending && now.timeIntervalSince(step.startedAt) >= specialistDispatchTimeoutSeconds
        }
        guard hasExpiredStep else { return false }

        cancelDispatchTimeoutWatchdog()
        conversation.activeTurnID = nil
        let reason = CoreL10n.string("等待超时，已停止等待。可以重试，或换用其他模型。")
        conversation.mutateTurnMessage(at: index) { msg in
            msg.isStreaming = false
            self.settlePendingDispatchSteps(&msg, as: .failed, detail: reason)
        }
        lastRuntimeError = reason
        Task { await self.runtime.cancelTurnGeneration() }
        return true
    }

    public func cancelTurnGeneration() async {
        guard let id = conversation.activeTurnID, let index = conversation.activeTurnIndex(for: id) else { return }
        cancelDispatchTimeoutWatchdog()
        conversation.isCancellingTurn = true
        conversation.activeTurnID = nil
        conversation.mutateTurnMessage(at: index) { msg in
            msg.isStreaming = false
            msg.wasCancelled = true
            self.settlePendingDispatchSteps(&msg, as: .cancelled)
        }
        await runtime.cancelTurnGeneration()
        conversation.isCancellingTurn = false
    }

    public func dismissRuntimeError() {
        lastRuntimeError = nil
    }

    public func refreshAppFootprint() {
        telemetry.refreshAppFootprint()
    }

    public func updateListenProbScale(_ value: Double) async {
        let changed = abs(value - modelSlot.params.listenProbScale) > 0.001
        modelSlot.params.listenProbScale = value
        if changed, live.isLiveNonEnded, !activeLiveListenProbScaleChanged {
            activeLiveListenProbScaleChanged = true
            onListenProbScaleChangedMidCall?()
        }
        if live.lifecycle == .active {
            try? await runtime.updateLiveParams(listenProbScale: value)
        }
    }

    public func applyPreset(_ next: RunPreset) { modelSlot.applyPreset(next) }
    public func updateContextLength(_ nCtx: Int) { modelSlot.updateContextLength(nCtx) }

    public func updateTuningParams(_ update: (inout DuplexTuningParams) -> Void) {
        var next = modelSlot.params
        update(&next)
        guard next != modelSlot.params else { return }
        let needsReload = next.nCtx != modelSlot.params.nCtx || next.nGpuLayers != modelSlot.params.nGpuLayers
        let listenChanged = abs(next.listenProbScale - modelSlot.params.listenProbScale) > 0.001
        modelSlot.params = next
        if needsReload, modelSlot.isModelLoaded {
            modelSlot.pendingReloadRequired = true
        }
        if listenChanged, live.isLiveNonEnded, !activeLiveListenProbScaleChanged {
            activeLiveListenProbScaleChanged = true
            onListenProbScaleChangedMidCall?()
        }
        if listenChanged, live.lifecycle == .active {
            Task { try? await runtime.updateLiveParams(listenProbScale: next.listenProbScale) }
        }
    }

    public func resetTuningToPreset() {
        modelSlot.applyPreset(modelSlot.preset)
    }

    public func advanceElapsedSecond() {
        expireTimedOutOverlays(at: .now)
        if live.lifecycle == .active, !live.liveClosing { recordingSecond? += 1 }
        if live.lifecycle == .active || live.lifecycle == .paused {
            live.elapsedSeconds += 1
        }
        guard live.lifecycle == .active, !live.liveClosing else {
            live.idleCountdownSeconds = nil
            live.clearConversationClock()
            return
        }
        live.advanceConversationClock()
        if !live.pendingClockTick, live.inFlightUnit == nil,
           live.pushState == .idle || live.pushState == .loopCheck,
           hasAudioTickWork(mayAdvance: true) || readyMutedExplicitUnit != nil {
            live.pendingClockTick = true
            scheduleInputPush()
        }
        // Continuous ambient mode never triggers the 10-minute silence auto-pause.
        guard !live.shouldSuppressIdleSilencePause else {
            live.idleSilentSeconds = 0
            live.idleCountdownSeconds = nil
            return
        }
        live.idleSilentSeconds += 1
        guard let limit = live.idleTimeoutSeconds, limit > 0 else {
            live.idleCountdownSeconds = nil
            return
        }
        if live.idleSilentSeconds >= limit {
            live.idleCountdownSeconds = nil
            Task { await self.pauseForSystemReason(.idleTimeout) }
        } else {
            let remaining = limit - live.idleSilentSeconds
            live.idleCountdownSeconds = remaining <= 30 ? remaining : nil
        }
    }

    public func keepLiveSessionAlive() {
        live.keepLiveSessionAlive()
    }
}
