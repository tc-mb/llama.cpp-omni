import Foundation

extension DuplexSessionStore {
    // MARK: - Explicit text and attachment input

    /// Unified composer entry point (D32):
    /// - active live -> injects text/image (preempting open reply or pending tool)
    /// - connecting live -> stores in 1-slot `PendingFirstRequest` (survives `resetPipeline`)
    /// - paused live -> throws `.manualResumeRequired`
    /// - idle O5 -> cold-starts with `startMuted: true` (no mic TCC) and queues `PendingFirstRequest`
    /// - idle non-O5 -> delegates to turn-based `sendDraftMessage`
    public func submitUnifiedMessage(
        text: String? = nil,
        imageJPEG: Data? = nil,
        snapshotAsset: MediaAssetRef? = nil,
        deepThinking: Bool? = nil
    ) async throws {
        guard !reminders.isAppLocked, !live.isScreenLocked else {
            throw StoreActionRejection.appLocked
        }
        guard !conversation.isViewingOtherConversationDuringLive else {
            throw StoreActionRejection.invalidState
        }
        let trimmedText = text?.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanText = trimmedText.flatMap { $0.isEmpty ? nil : $0 }
        if !live.isLiveNonEnded && modelSlot.selectedModel.family != .omniDuplex {
            if let cleanText { conversation.draftText = cleanText }
            try await sendDraftMessage(deepThinking: deepThinking)
            return
        }
        guard cleanText != nil || imageJPEG != nil else { return }
        if let cleanText {
            try validateDirectText(cleanText)
            guard modelSlot.capabilities.allows(.duplexTextInject) else {
                throw StoreActionRejection.capabilityUnavailable(.duplexTextInject)
            }
        }
        if let imageJPEG {
            guard !imageJPEG.isEmpty, imageJPEG.count <= LiveImageBounds.maxBytes else {
                throw StoreActionRejection.invalidState
            }
            guard modelSlot.capabilities.allows(.visionStillFrame) else {
                throw StoreActionRejection.capabilityUnavailable(.visionStillFrame)
            }
        }
        switch live.lifecycle {
        case .paused:
            throw StoreActionRejection.manualResumeRequired
        case .connecting:
            guard !live.liveClosing, let sessionID = live.liveSessionID, pendingFirstRequest == nil else {
                throw StoreActionRejection.invalidState
            }
            pendingFirstRequest = PendingFirstRequest(
                sessionID: sessionID,
                text: cleanText,
                imageJPEG: imageJPEG,
                snapshotAsset: snapshotAsset
            )
        case .active:
            guard !live.liveClosing else { throw StoreActionRejection.invalidState }
            if let imageJPEG {
                try await sendHDVisionFrame(
                    imageJPEG,
                    maxSliceNums: runtime.pairsStillWithAudio ? 1 : 4,
                    note: cleanText,
                    snapshotAsset: snapshotAsset,
                    advanceMutedVisionFrame: true
                )
            } else if let cleanText {
                try await injectDuplexText(cleanText)
            }
        case .idle, .ended:
            guard textInputBlocker == nil else { throw StoreActionRejection.manualResumeRequired }
            try await startLiveSessionInternal(
                systemPrompt: "",
                kind: .focusedCall,
                startMuted: true,
                initialFirstRequest: (cleanText, imageJPEG, snapshotAsset)
            )
        }
    }

    /// Injects a structured host event (e.g. timer/reminder trigger) on a 5-track live session.
    public func sendHostEvent(_ payload: String) async throws {
        guard live.lifecycle == .active, !live.liveClosing else { throw StoreActionRejection.invalidState }
        guard sessionBlocker == nil else { throw StoreActionRejection.manualResumeRequired }
        guard runtime.supportsFiveTrack else {
            throw StoreActionRejection.capabilityUnavailable(.duplexTextInject)
        }
        let trimmed = payload.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw StoreActionRejection.invalidState }
        try validateDirectText(trimmed)
        let desiredMode: LiveOutputMode = (!live.micOn && runtime.supportsTextOutput) ? .text : .audio
        let unit = LiveDuplexController.DirectUnit(
            imageJPEG: nil,
            maxSliceNums: 1,
            userText: trimmed,
            advanceWhileMuted: true,
            desiredOutputMode: desiredMode,
            isHostEvent: true,
            loggedToTranscript: true
        )
        try await enqueueDirectUnitWithPreemption(unit)
    }

    func shouldPreemptForExplicitInput() -> Bool {
        let openTurnOrTool = live.activeReplyMode != nil
            || live.releasedTurn != nil
            || live.activeToolExecution != nil
            || !live.pendingToolResponses.isEmpty
            || live.playbackEnd != nil
        if openTurnOrTool { return true }
        // While muted, any in-flight silent unit must be interrupted before explicit input (`LiveSessionGate.tla`).
        // On open mic, an idle listening audio unit in flight completes cleanly without spurious interrupt.
        return !live.micOn && live.inFlightUnit != nil
    }

    private func preemptIfNeededForExplicitInput(
        beforeResumePush: @escaping @MainActor () -> Void
    ) async throws -> Bool {
        while live.playbackControlInProgress {
            await withCheckedContinuation { live.controlWaiters.append($0) }
        }
        guard live.lifecycle == .active, !live.liveClosing else { throw StoreActionRejection.invalidState }
        guard shouldPreemptForExplicitInput() else { return false }
        try await performInterrupt(reason: .userInputPreempt, beforeResumePush: beforeResumePush)
        guard live.lifecycle == .active, !live.liveClosing else { throw StoreActionRejection.invalidState }
        return true
    }

    private func awaitDirectUnitPush(_ unitID: UUID, didSpawnOrOwnTask: Bool) async throws {
        if let failure = live.directUnitFailures.removeValue(forKey: unitID) {
            throw failure
        }
        guard didSpawnOrOwnTask || live.inFlightDirectUnitID == unitID else { return }
        guard live.pendingDirectUnit?.id == unitID || live.inFlightDirectUnitID == unitID else { return }
        guard live.inputTask != nil else { return }
        // Only wait when the unit is currently in-flight or runnable by the active input loop (`M1`).
        let isRunnableNow = live.inFlightDirectUnitID == unitID
            || readyDirectUnit?.id == unitID
            || readyMutedExplicitUnit?.id == unitID
        guard isRunnableNow else { return }
        try await withCheckedThrowingContinuation { continuation in
            live.directUnitWaiters[unitID, default: []].append(continuation)
        }
    }

    private func enqueueDirectUnitWithPreemption(
        _ unit: LiveDuplexController.DirectUnit,
        logToTranscriptOnInstall: Bool = true,
        requireExistingPendingID: UUID? = nil
    ) async throws {
        var resolvedUnit = unit
        var installed = false
        live.directUnitTrackedIDs.insert(resolvedUnit.id)
        defer {
            live.directUnitTrackedIDs.remove(resolvedUnit.id)
            live.directUnitFailures.removeValue(forKey: resolvedUnit.id)
        }
        let install: @MainActor () -> Void = { [weak self] in
            guard let self, self.live.lifecycle == .active, !self.live.liveClosing else { return }
            if let requiredID = requireExistingPendingID, self.live.pendingDirectUnit?.id != requiredID {
                return
            }
            if let previous = self.live.pendingDirectUnit, previous.id != resolvedUnit.id {
                self.live.completeDirectUnit(previous.id)
            }
            self.live.pendingDirectUnit = resolvedUnit
            self.live.keepLiveSessionAlive()
            installed = true
        }
        _ = try await preemptIfNeededForExplicitInput { [weak self] in
            guard let self, self.live.lifecycle == .active, !self.live.liveClosing else { return }
            if let requiredID = requireExistingPendingID, self.live.pendingDirectUnit?.id != requiredID {
                return
            }
            if logToTranscriptOnInstall && !resolvedUnit.loggedToTranscript && !resolvedUnit.isHostEvent {
                resolvedUnit.loggedToTranscript = true
                self.appendLiveEntry(.userNote(
                    label: resolvedUnit.label.isEmpty ? CoreL10n.string("文字补充") : resolvedUnit.label,
                    text: resolvedUnit.transcriptText,
                    hasSnapshot: resolvedUnit.imageJPEG != nil,
                    snapshotAsset: resolvedUnit.snapshotAsset
                ), id: resolvedUnit.id)
            }
            install()
        }
        let didSpawnOrOwnTask: Bool
        if !installed {
            guard live.lifecycle == .active, !live.liveClosing else { throw StoreActionRejection.invalidState }
            if let requiredID = requireExistingPendingID, live.pendingDirectUnit?.id != requiredID {
                return
            }
            if live.pendingDirectUnit != nil && !runtime.pairsStillWithAudio {
                throw StoreActionRejection.invalidState
            }
            if logToTranscriptOnInstall && !resolvedUnit.loggedToTranscript && !resolvedUnit.isHostEvent {
                resolvedUnit.loggedToTranscript = true
                appendLiveEntry(.userNote(
                    label: resolvedUnit.label.isEmpty ? CoreL10n.string("文字补充") : resolvedUnit.label,
                    text: resolvedUnit.transcriptText,
                    hasSnapshot: resolvedUnit.imageJPEG != nil,
                    snapshotAsset: resolvedUnit.snapshotAsset
                ), id: resolvedUnit.id)
            }
            install()
            didSpawnOrOwnTask = scheduleInputPush() != nil
        } else {
            if live.inputTask == nil { _ = scheduleInputPush() }
            didSpawnOrOwnTask = true
        }
        try await awaitDirectUnitPush(resolvedUnit.id, didSpawnOrOwnTask: didSpawnOrOwnTask)
    }

    public func injectDuplexText(_ text: String) async throws {
        guard live.lifecycle == .active, !live.liveClosing else { throw StoreActionRejection.invalidState }
        guard modelSlot.capabilities.allows(.duplexTextInject) else {
            throw StoreActionRejection.capabilityUnavailable(.duplexTextInject)
        }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw StoreActionRejection.invalidState }
        try validateDirectText(trimmed)
        let desiredMode: LiveOutputMode = (!live.micOn && runtime.supportsTextOutput) ? .text : .audio
        let unit = LiveDuplexController.DirectUnit(
            imageJPEG: nil,
            maxSliceNums: 1,
            userText: trimmed,
            label: CoreL10n.string("文字补充"),
            transcriptText: trimmed,
            advanceWhileMuted: true,
            desiredOutputMode: desiredMode,
            isHostEvent: false,
            loggedToTranscript: false
        )
        if runtime.supportsFiveTrack || runtime.pairsStillWithAudio {
            try await enqueueDirectUnitWithPreemption(unit)
        } else {
            _ = try await preemptIfNeededForExplicitInput {}
            try await enqueueDirectUnit(unit, label: CoreL10n.string("文字补充"), transcriptText: trimmed)
        }
    }

    public func cancelPendingStillFrame() {
        guard runtime.pairsStillWithAudio, let pending = live.pendingDirectUnit, pending.imageJPEG != nil else { return }
        live.pendingDirectUnit = nil
        live.completeDirectUnit(pending.id)
    }

    /// Explicitly advances a staged paired still frame while muted using one synthetic silent 16 kHz unit
    /// (for example, to flush a frame staged during PTT standby without opening the microphone).
    public func advancePendingMutedVisionFrame() async throws {
        guard live.lifecycle == .active, !live.liveClosing, !live.micOn, !live.forceListen,
              runtime.pairsStillWithAudio, var unit = live.pendingDirectUnit,
              unit.imageJPEG != nil, unit.userText == nil else { return }
        unit.advanceWhileMuted = true
        unit.desiredOutputMode = runtime.supportsTextOutput ? .text : .audio
        // Preempt any open reply or pending tool before advancing the staged frame (`M2`).
        try await enqueueDirectUnitWithPreemption(unit, logToTranscriptOnInstall: false, requireExistingPendingID: unit.id)
    }

    public func sendHDVisionFrame(_ jpeg: Data, maxSliceNums: Int = 4, note: String? = nil,
                                  snapshotAsset: MediaAssetRef? = nil,
                                  advanceMutedVisionFrame: Bool? = nil) async throws {
        guard live.lifecycle == .active, !live.liveClosing else { throw StoreActionRejection.invalidState }
        guard modelSlot.capabilities.allows(.visionStillFrame) else {
            throw StoreActionRejection.capabilityUnavailable(.visionStillFrame)
        }
        guard !jpeg.isEmpty, jpeg.count <= LiveImageBounds.maxBytes, (1...9).contains(maxSliceNums) else {
            throw StoreActionRejection.invalidState
        }
        let trimmed = note?.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanNote = trimmed.flatMap { $0.isEmpty ? nil : $0 }
        if let cleanNote { try validateDirectText(cleanNote) }

        if runtime.pairsStillWithAudio {
            if cleanNote != nil {
                guard modelSlot.capabilities.allows(.duplexTextInject) else {
                    throw StoreActionRejection.capabilityUnavailable(.duplexTextInject)
                }
            }
            // In PTT standby (`usesPushToListen == true`), keep an image-only frame staged for the next held utterance (`A-C3`)
            // unless the caller explicitly requests `advanceMutedVisionFrame: true` or supplies a text note.
            let shouldAdvanceWhileMuted = cleanNote != nil || (advanceMutedVisionFrame ?? !live.usesPushToListen)
            let desiredMode: LiveOutputMode = (!live.micOn && runtime.supportsTextOutput) ? .text : .audio
            let unit = LiveDuplexController.DirectUnit(
                imageJPEG: jpeg,
                maxSliceNums: 1,
                userText: cleanNote,
                label: cleanNote != nil ? CoreL10n.string("文字补充") : CoreL10n.string("图片"),
                transcriptText: cleanNote ?? CoreL10n.string("已选择画面"),
                snapshotAsset: snapshotAsset,
                advanceWhileMuted: shouldAdvanceWhileMuted,
                desiredOutputMode: desiredMode,
                isHostEvent: false,
                loggedToTranscript: false
            )
            // Only preempt when sending an immediate explicit turn (with text note, or advancing while muted);
            // staging a frame for the next open-mic or PTT unit avoids spurious mid-call interrupts.
            let shouldPreempt = cleanNote != nil || (!live.micOn && shouldAdvanceWhileMuted)
            if shouldPreempt {
                try await enqueueDirectUnitWithPreemption(unit, logToTranscriptOnInstall: false)
            } else {
                live.directUnitTrackedIDs.insert(unit.id)
                defer {
                    live.directUnitTrackedIDs.remove(unit.id)
                    live.directUnitFailures.removeValue(forKey: unit.id)
                }
                if let previous = live.pendingDirectUnit, previous.id != unit.id {
                    live.completeDirectUnit(previous.id)
                }
                live.pendingDirectUnit = unit
                live.keepLiveSessionAlive()
                let spawned = scheduleInputPush() != nil
                try await awaitDirectUnitPush(unit.id, didSpawnOrOwnTask: spawned)
            }
            return
        }

        _ = try await preemptIfNeededForExplicitInput {}
        let needsVision = live.visionState?.visionLoaded != true || live.visionState?.effectiveTier == .audioOnly
        let desiredMode: LiveOutputMode = (!live.micOn && runtime.supportsTextOutput) ? .text : .audio
        try await enqueueDirectUnit(.init(imageJPEG: jpeg, maxSliceNums: maxSliceNums, userText: cleanNote,
                                          label: CoreL10n.string("高清看图"),
                                          transcriptText: cleanNote ?? CoreL10n.string("已发送高清画面"),
                                          snapshotAsset: snapshotAsset,
                                          requestingVisionTier: needsVision,
                                          advanceWhileMuted: true,
                                          desiredOutputMode: desiredMode,
                                          loggedToTranscript: true), label: CoreL10n.string("高清看图"),
                                    transcriptText: cleanNote ?? CoreL10n.string("已发送高清画面"), snapshotAsset: snapshotAsset)
    }

    private func validateDirectText(_ text: String) throws {
        guard text.utf8.count <= LiveInputEvent.maxUserTextUTF8Bytes else {
            throw StoreActionRejection.textTooLong(maxBytes: LiveInputEvent.maxUserTextUTF8Bytes)
        }
        guard !text.utf8.contains(0) else { throw StoreActionRejection.invalidState }
    }

    private func enqueueDirectUnit(_ unit: LiveDuplexController.DirectUnit, label: String, transcriptText: String,
                                   snapshotAsset: MediaAssetRef? = nil) async throws {
        guard live.lifecycle == .active, !live.liveClosing, live.pendingDirectUnit == nil else {
            throw StoreActionRejection.invalidState
        }
        live.pendingDirectUnit = unit
        if unit.requestingVisionTier {
            do { try await setVisionTier(.full, stride: nil) } catch {
                if live.pendingDirectUnit?.id == unit.id {
                    live.pendingDirectUnit = nil
                    scheduleInputPush()
                }
                throw error
            }
            guard live.pendingDirectUnit?.id == unit.id else { throw StoreActionRejection.invalidState }
            live.pendingDirectUnit?.requestingVisionTier = false
        }
        appendLiveEntry(.userNote(label: label, text: transcriptText, hasSnapshot: unit.imageJPEG != nil,
                                  snapshotAsset: snapshotAsset), id: unit.id)
        if live.pendingDirectUnit?.id == unit.id {
            live.pendingDirectUnit?.loggedToTranscript = true
        }
        live.directUnitTrackedIDs.insert(unit.id)
        defer {
            live.directUnitTrackedIDs.remove(unit.id)
            live.directUnitFailures.removeValue(forKey: unit.id)
        }
        live.keepLiveSessionAlive()
        let spawned = scheduleInputPush() != nil
        try await awaitDirectUnitPush(unit.id, didSpawnOrOwnTask: spawned)
    }
}
