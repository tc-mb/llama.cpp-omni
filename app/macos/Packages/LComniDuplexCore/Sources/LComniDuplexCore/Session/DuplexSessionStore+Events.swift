import Foundation

extension DuplexSessionStore {
    // MARK: - Callback Wiring

    func wireCallbacks() {
        conversation.onDidDeleteConversationInternal = { [weak self] deletedID in
            // I9: deleting a linked topic chat cancels pending reminders and discards overlays for that topic.
            self?.reminders.cancelPendingRemindersSchedulingSystemCleanup(forConversationID: deletedID)
            self?.overlays.clearConversation(deletedID)
        }

        reminders.onReminderResolved = { [weak self] reminderID, confirmed in
            guard let self, self.settlingOverlayReminderID != reminderID else { return }
            self.overlays.settleDueReminders(forReminderID: reminderID, confirmed: confirmed)
        }

        mediaHost.onCaptureInterrupted = { [weak self] reason in
            guard let self, self.live.lifecycle == .active, !self.live.liveClosing else { return }
            self.pauseForAudioFailure(reason, reason: .captureInterrupted)
        }

        mediaHost.onCaptureTruthChanged = { [weak self] truth in
            guard let self else { return }
            if self.live.hardwareCapture != truth { self.live.hardwareCapture = truth }
            if !self.canShareVision { self.stopVisionSharing() }
            if !truth.micCapturing, self.live.micOn {
                self.clearCapturedQueue(reason: "capture_lost")
                self.live.capturedDuringHold = false
            }
            if !self.isSendingVisionFrames { self.discardChannelFrames() }
        }

        mediaHost.onDeskPresenceObservation = { [weak self] observation in
            self?.applyDeskPresenceObservation(observation)
        }

        mediaHost.onRouteTransition = { [weak self] transition in
            guard let self else { return }
            let dest: AudioOutputRoute = switch transition {
            case .privateToPublic(_, let d), .publicToPrivate(_, let d), .unchanged(let d): d
            }
            if self.live.outputRoute != dest { self.live.outputRoute = dest }
            if case .privateToPublic = transition {
                if self.live.presenceMode == .continuousAmbient {
                    self.live.stepDownReason = .headphoneUnplugged
                    self.live.requiresManualPresenceResume = true
                    self.live.pendingAmbientReturnPrompt = nil
                    if !self.live.isLiveNonEnded { self.mediaHost.stopAudioCapture() }
                }
                if self.beginSystemPause(.headphoneUnplugged, interventionReason: .routePrivateToPublic) {
                    Task { await self.suspendAfterPausing() }
                }
            }
        }

        mediaHost.onWaveSample = { [weak self] sample in
            self?.handleWaveSample(sample, observation: nil)
        }

        mediaHost.onWaveSampleObserved = { [weak self] sample, observation in
            self?.handleWaveSample(sample, observation: observation)
        }

        runtime.onEvent = { [weak self] event in
            self?.handleRuntimeEvent(event)
        }

        mediaHost.onCapturedAudioUnit = { [weak self] data in
            self?.handleCapturedAudioUnit(data, metadata: nil)
        }

        mediaHost.onCapturedAudioUnitObserved = { [weak self] data, metadata in
            self?.handleCapturedAudioUnit(data, metadata: metadata)
        }

        mediaHost.onPlayedFramesAdvanced = { [weak self] seq, epoch, frames in
            self?.observePlayedFrames((seq, epoch, frames), render: nil)
        }

        mediaHost.onPlayedFramesObserved = { [weak self] seq, epoch, frames, render in
            self?.observePlayedFrames((seq, epoch, frames), render: render)
        }

        mediaHost.onPlaybackFlushedObserved = { [weak self] seq, epoch, frames, render in
            guard let self else { return }
            self.observedHostFlush = true
            self.emitDiagnostic(
                unitSeq: seq,
                epoch: epoch,
                .playbackFlushed(finalUnitSeq: seq, finalEpoch: epoch, finalPlayedFrames: frames, render: render)
            )
        }
    }

    private func handleWaveSample(_ sample: WaveLevelSample, observation: CaptureMeterObservation?) {
        telemetry.appendWaveSample(sample)
        live.updateTurnStateFromWaveSample(sample)
        let triggered = observeOverlap(sample, observation: observation)
        emitDiagnostic(.meterSample(
            sample: sample,
            observation: observation,
            overlapTicksAfter: live.overlapTicks,
            triggeredAutoInterrupt: triggered
        ))
    }

    private func handleCapturedAudioUnit(_ data: Data, metadata: CapturedAudioMetadata?) {
        guard live.lifecycle == .active, !live.liveClosing, live.micOn,
              live.hardwareCapture.micCapturing, data.count == 32_000 else { return }
        let isPTT = live.pushToTalk.isActive
        guard enqueueCapturedAudio(data, metadata: metadata, isPushToTalk: isPTT) else { return }
        if isPTT { live.capturedDuringHold = true }
        scheduleInputPush()
    }

    @discardableResult
    private func observeOverlap(_ sample: WaveLevelSample, observation: CaptureMeterObservation?) -> Bool {
        // A poll can repeat the last tap RMS. Count fresh blocks, not timer firings.
        // Hosts without observations still deliver one sample per callback.
        if let observation {
            guard observation.meterSource == .poll, observation.blockSeq != 0 else {
                live.overlapTicks = 0
                return false
            }
        }
        guard live.autoBargeInEnabled, modelSlot.capabilities.allows(.autoBargeIn),
              live.lifecycle == .active, !live.liveClosing, !live.playbackControlInProgress,
              !live.forceListen, live.micOn, live.hardwareCapture.micCapturing,
              sample.overlap, sample.you > live.autoBargeInThreshold, sample.model > 0.03 else { live.overlapTicks = 0; return false }
        guard observation?.isFreshBlock != false else { return false }
        live.overlapTicks += 1
        guard live.overlapTicks == 2 else { return false }
        let session = live.liveSessionID, epoch = live.currentEpoch
        Task { [weak self] in
            guard let self, self.live.liveSessionID == session, self.live.currentEpoch == epoch,
                  self.live.lifecycle == .active, !self.live.liveClosing, self.live.autoBargeInEnabled,
                  self.live.micOn, self.live.hardwareCapture.micCapturing, !self.live.forceListen else { return }
            do { try await self.interruptResponse(reason: .autoBargeInOverlap) } catch { self.lastRuntimeError = error.localizedDescription }
        }
        return true
    }

    private var isInProcessOmniResident: Bool {
        modelSlot.residentModelIDs.contains(ModelCatalog.omni5.id) || modelSlot.selectedModel.id == ModelCatalog.omni5.id
    }

    private func handleRuntimeEvent(_ event: RuntimeEvent) {
        switch event {
        case .residentModelReleased(let id):
            modelSlot.residentModelIDs.remove(id)
            if id == ModelCatalog.omni5.id {
                telemetry.engineRuntime.omni = nil
                telemetry.latestKv = nil
                live.visionState = nil
                modelSlot.voiceState = nil
            } else {
                telemetry.engineRuntime.specialist = nil
                telemetry.updateFootprint(nil, clearHelperIfNil: true, isLiveNonEnded: live.isLiveNonEnded,
                                          isInProcessOmni: isInProcessOmniResident)
            }
            modelSlot.capabilities.engine = runtime.capabilities
            if modelSlot.residentModelIDs.isEmpty, case .loaded = modelSlot.bundleState {
                modelSlot.bundleState = .unloaded
            } else if id == modelSlot.selectedModel.id, !modelSlot.modelOperationInProgress, case .loaded = modelSlot.bundleState {
                modelSlot.bundleState = .unloaded
            }
        case .bundleLoading, .bundleReady, .bundleUnloaded, .visionState, .voiceState,
             .omniRuntimeUpdated, .specialistRuntimeUpdated, .commandRejected, .processReaped, .faulted:
            handleBundleOrDeviceEvent(event)
        case .sessionReady, .suspended, .resumed, .closed, .interrupted:
            handleSessionLifecycleEvent(event)
        case .contextReset(let epoch):
            if live.isLiveNonEnded, !live.liveClosing, epoch == live.currentEpoch {
                live.needsContextReminder = true
            }
        case .inputCredit, .speechPending, .decision, .unitMetrics, .audioPCM24k, .playbackAcked, .textAcked:
            handleLiveUnitEvent(event)
        case .turnTextDelta, .turnCompleted, .specialistDispatchUpdated, .actionTraceAppended:
            handleTurnEvent(event)
        case .diagnostic(let diagnostic):
            handleRuntimeDiagnostic(diagnostic)
        }
    }

    private func handleBundleOrDeviceEvent(_ event: RuntimeEvent) {
        switch event {
        case .bundleLoading(let stage, let progress):
            modelSlot.bundleState = .loading(stage: stage, progress: progress)

        case .bundleReady(let name, let bytes):
            modelSlot.bundleState = .loaded(modelName: name, helperFootprintBytes: bytes)
            let loadedID = modelSlot.loadingProfileID ?? modelSlot.selectedModel.id
            if runtime.supportsCoResidentSpecialists {
                modelSlot.residentModelIDs.insert(loadedID)
            } else {
                modelSlot.residentModelIDs = [loadedID]
            }
            modelSlot.capabilities.engine = runtime.capabilities
            if loadedID != ModelCatalog.omni5.id || telemetry.latestKv == nil {
                telemetry.latestKv = nil
            }
            telemetry.updateFootprint(bytes, clearHelperIfNil: false, isLiveNonEnded: live.isLiveNonEnded,
                                      isInProcessOmni: isInProcessOmniResident)

        case .bundleUnloaded(let bytes):
            modelSlot.bundleState = .unloaded
            telemetry.latestKv = nil
            telemetry.engineRuntime = EngineRuntimeSnapshot()
            modelSlot.residentModelIDs.removeAll()
            live.visionState = nil
            modelSlot.voiceState = nil
            modelSlot.capabilities.engine = runtime.capabilities
            telemetry.updateFootprint(bytes, clearHelperIfNil: true, isLiveNonEnded: false, isInProcessOmni: false)

        case .omniRuntimeUpdated(let info, let kv):
            telemetry.engineRuntime.omni = info
            modelSlot.capabilities.engine = runtime.capabilities
            if let kv { telemetry.latestKv = kv }
            telemetry.updateFootprint(nil, clearHelperIfNil: false, isLiveNonEnded: live.isLiveNonEnded,
                                      isInProcessOmni: isInProcessOmniResident)

        case .specialistRuntimeUpdated(let info):
            telemetry.engineRuntime.specialist = info
            if let info, runtime.supportsCoResidentSpecialists {
                modelSlot.residentModelIDs.insert(info.modelID)
            }
            if !runtime.usesSeparateSpecialistProcess {
                telemetry.updateFootprint(nil, clearHelperIfNil: true, isLiveNonEnded: live.isLiveNonEnded,
                                          isInProcessOmni: isInProcessOmniResident)
            } else if let after = info?.footprintAfterParkBytes ?? info?.footprintBeforeParkBytes {
                telemetry.updateFootprint(after, clearHelperIfNil: false, isLiveNonEnded: live.isLiveNonEnded,
                                          isInProcessOmni: isInProcessOmniResident)
            } else if info == nil {
                telemetry.updateFootprint(nil, clearHelperIfNil: true, isLiveNonEnded: live.isLiveNonEnded,
                                          isInProcessOmni: isInProcessOmniResident)
            }

        case .visionState(let state, let bytes):
            if !state.visionLoaded || state.effectiveTier == .audioOnly { live.currentVisionFrame = nil }
            if live.visionState != state { live.visionState = state }
            if let unit = live.pendingDirectUnit, unit.imageJPEG != nil, !unit.requestingVisionTier, !state.pending {
                let wakesOnImage = state.reason == .idleUnload && state.requestedTier.map { $0 != .audioOnly } == true
                if (!state.visionLoaded || state.effectiveTier == .audioOnly) && !wakesOnImage {
                    live.pendingDirectUnit = nil
                    lastRuntimeError = CoreL10n.string("视觉模块未能就绪，当前仅保留语音对话。")
                }
            }
            telemetry.updateFootprint(bytes, clearHelperIfNil: false, isLiveNonEnded: live.isLiveNonEnded,
                                      isInProcessOmni: isInProcessOmniResident)
            scheduleInputPush()

        case .voiceState(let state, let bytes):
            guard case .loaded = modelSlot.bundleState else { return }
            if modelSlot.voiceState != state { modelSlot.voiceState = state }
            telemetry.updateFootprint(bytes, clearHelperIfNil: false, isLiveNonEnded: live.isLiveNonEnded,
                                      isInProcessOmni: isInProcessOmniResident)

        case .commandRejected(let op, let reason):
            lastRuntimeError = RuntimeCopy.faultReason(reason, technical: isDeveloperMode)
            switch op {
            case "load_bundle":
                if case .loading = modelSlot.bundleState { modelSlot.bundleState = .failed(reason: reason) }
            case "unload_bundle":
                if case .unloading = modelSlot.bundleState {
                    modelSlot.bundleState = modelSlot.previousLoadedBundleState ?? .unloaded
                }
            case "create_session":
                if live.lifecycle == .connecting { closeLivePipeline() }
            case "set_vision_tier", "set_vision":
                if live.pendingDirectUnit?.imageJPEG != nil {
                    live.pendingDirectUnit = nil
                    scheduleInputPush()
                }
            default:
                break
            }

        case .faulted(let quarantined, let reason):
            lastRuntimeError = reason
            cancelDispatchTimeoutWatchdog()
            if live.isLiveNonEnded { closeLivePipeline() }
            if let id = conversation.activeTurnID, let index = conversation.activeTurnIndex(for: id) {
                conversation.mutateTurnMessage(at: index) { msg in
                    msg.isStreaming = false
                    self.settlePendingDispatchSteps(&msg, as: .fallback, detail: RuntimeCopy.faultReason(reason, technical: false))
                }
            }
            conversation.activeTurnID = nil
            modelSlot.residentModelIDs.removeAll()
            telemetry.engineRuntime = EngineRuntimeSnapshot()
            live.visionState = nil
            modelSlot.voiceState = nil
            modelSlot.capabilities.engine = runtime.capabilities
            telemetry.updateFootprint(nil, clearHelperIfNil: true, isLiveNonEnded: false, isInProcessOmni: false)
            if quarantined {
                modelSlot.bundleState = .quarantined(reason: reason, waitingForReap: true)
                live.setTurnState(.restarting)
            } else {
                modelSlot.bundleState = .failed(reason: reason)
            }

        case .processReaped:
            modelSlot.voiceState = nil
            modelSlot.capabilities.engine = runtime.capabilities
            if case .quarantined(let reason, _) = modelSlot.bundleState {
                modelSlot.bundleState = .failed(reason: reason)
            }

        default:
            break
        }
    }

    private func handleSessionLifecycleEvent(_ event: RuntimeEvent) {
        switch event {
        case .sessionReady(let id, let kv, let bytes, let epoch):
            guard live.lifecycle == .connecting, live.liveSessionID == id, !live.liveClosing else { return }
            if epoch != live.currentEpoch { live.resetPipeline(epoch: epoch) }
            live.needsContextReminder = false
            telemetry.latestKv = kv
            live.lifecycle = .active
            emitDiagnostic(.sessionReady)
            telemetry.updateFootprint(bytes, clearHelperIfNil: false, isLiveNonEnded: true,
                                      isInProcessOmni: isInProcessOmniResident)
            live.setTurnState(.listening)
            syncElapsedTimer()
            if let reason = sessionBlocker ?? live.pauseReason {
                pendingFirstRequest = nil
                if beginSystemPause(reason, interventionReason: .pause(reason)) { Task { await self.suspendAfterPausing() } }
                return
            }
            // Cold-start muted text/image does NOT request microphone capture until explicit unmute or PTT.
            if live.micOn || live.startedWithMicrophone {
                do {
                    try startLiveAudioCapture()
                    mediaHost.setMicMuted(!live.micOn)
                } catch {
                    pendingFirstRequest = nil
                    lastRuntimeError = error.localizedDescription
                    if beginSystemPause(.appInterrupted, interventionReason: .captureInterrupted) { Task { await self.suspendAfterPausing() } }
                    return
                }
            }
            if let pending = pendingFirstRequest, pending.sessionID == id {
                pendingFirstRequest = nil
                let desiredMode: LiveOutputMode = (!live.micOn && runtime.supportsTextOutput) ? .text : .audio
                let hasImage = pending.imageJPEG != nil
                live.pendingDirectUnit = .init(
                    imageJPEG: pending.imageJPEG,
                    maxSliceNums: runtime.pairsStillWithAudio ? 1 : 4,
                    userText: pending.text,
                    label: pending.text != nil ? CoreL10n.string("文字补充") : CoreL10n.string("图片"),
                    transcriptText: pending.text ?? CoreL10n.string("已选择画面"),
                    snapshotAsset: pending.snapshotAsset,
                    advanceWhileMuted: true,
                    desiredOutputMode: desiredMode,
                    isHostEvent: false,
                    loggedToTranscript: false
                )
                if hasImage && !runtime.pairsStillWithAudio {
                    live.pendingDirectUnit?.requestingVisionTier = live.visionState?.visionLoaded != true
                        || live.visionState?.effectiveTier == .audioOnly
                }
                live.keepLiveSessionAlive()
            } else if pendingFirstRequest != nil {
                pendingFirstRequest = nil
            }
            reconcileCameraPresence()
            scheduleInputPush()

        case .interrupted(let epoch, let trace):
            let previousEpoch = live.currentEpoch
            let accepted = live.isLiveNonEnded && !live.liveClosing && epoch > live.currentEpoch
            guard accepted else {
                emitDiagnostic(epoch: epoch, .interrupted(previousEpoch: previousEpoch, newEpoch: epoch,
                                                          trace: trace, accepted: false))
                return
            }
            flushMediaPlayback()
            cancelActiveToolAndRegistry()
            finalizeActiveLiveModelEntry(interrupted: true)
            // A correction released while the engine was rolling back is still waiting for its first credit.
            let hasCorrection = live.releasedTurn != nil && !live.captured.isEmpty
            let preservedPairedStill = runtime.pairsStillWithAudio ? live.pendingDirectUnit : nil
            live.resetPipeline(epoch: epoch, clearConversationWindow: false, preservingDirectUnitID: preservedPairedStill?.id)
            if let preservedPairedStill { live.pendingDirectUnit = preservedPairedStill }
            reconcileReplayToolCalls(trace?.replay)
            if live.lifecycle == .active { live.setTurnState(live.forceListen ? .forceListen : .listening) }
            if hasCorrection, live.lifecycle == .active, !live.forceListen {
                live.activeReplyMode = .audio
                live.releasedTurn = .waitingForSpeech
                live.userFinishedSpeaking(forceExpectReply: true)
            } else if !live.micOn {
                live.wasDormantSinceLastPush = true
            }
            emitDiagnostic(epoch: epoch, .interrupted(previousEpoch: previousEpoch, newEpoch: epoch,
                                                      trace: trace, accepted: true))

        case .suspended(let kv, let epoch, let trace):
            let accepted = (live.lifecycle == .active || live.lifecycle == .paused) && !live.liveClosing
                && (epoch ?? live.currentEpoch) >= live.currentEpoch
            guard accepted else {
                emitDiagnostic(epoch: epoch ?? live.currentEpoch, .suspended(trace: trace, accepted: false))
                return
            }
            cancelActiveToolAndRegistry()
            finalizeActiveLiveModelEntry(interrupted: false)
            if let epoch, epoch > live.currentEpoch { live.resetPipeline(epoch: epoch) }
            clearStagedRuntimeMarkers()
            reconcileReplayToolCalls(trace?.replay)
            if let kv { telemetry.latestKv = kv }
            if live.lifecycle == .active {
                if beginSystemPause(.appInterrupted) { live.isSuspending = false }
            }
            emitDiagnostic(epoch: epoch ?? live.currentEpoch, .suspended(trace: trace, accepted: true))

        case .resumed(let kv, let bytes, let epoch):
            guard live.lifecycle == .paused, live.isResuming, !live.liveClosing,
                  (epoch ?? live.currentEpoch) >= live.currentEpoch else { return }
            if let epoch, epoch > live.currentEpoch { live.resetPipeline(epoch: epoch) }
            if let kv { telemetry.latestKv = kv }
            telemetry.updateFootprint(bytes, clearHelperIfNil: false, isLiveNonEnded: true,
                                      isInProcessOmni: isInProcessOmniResident)

        case .closed(let id, let summary, let bytes):
            guard live.isLiveNonEnded, live.liveSessionID == id else { return }
            live.needsContextReminder = false
            telemetry.recordLiveClosed(summary: summary, selectedModel: modelSlot.selectedModel,
                                       helperBytes: bytes, isInProcessOmni: isInProcessOmniResident)
            closeLivePipeline(summary: summary)

        default:
            break
        }
    }

    private func handleLiveUnitEvent(_ event: RuntimeEvent) {
        switch event {
        case .inputCredit(let seq, _, let epoch):
            guard live.isLiveNonEnded, !live.liveClosing, (epoch ?? live.currentEpoch) == live.currentEpoch,
                  live.lastConsumedCredit.map({ seq > $0 }) ?? true,
                  live.nextCreditSeq.map({ seq > $0 }) ?? true else { return }
            live.nextCreditSeq = seq
            live.finishReleasedTurnIfDrained()
            scheduleInputPush()

        case .speechPending(let seq, let epoch, let ticket, let trace):
            let accepted = live.lifecycle == .active && !live.liveClosing && !live.playbackControlInProgress
                && epoch == live.currentEpoch && seq == live.lastConsumedCredit && !live.hasInputCredit
                && !live.forceListen && live.turnState == .listening
            if accepted, let ticket { live.unitTickets[seq] = ticket }
            emitDiagnostic(unitSeq: seq, epoch: epoch, engineTicket: ticket,
                           .speechPending(trace: trace, accepted: accepted))
            guard accepted else { return }
            live.userFinishedSpeaking() // Respect the existing reply window and timeout.

        case .decision(let kind, let text, let kv, let metrics, let seq, let epoch, let ticket, let trace, let outputMode, let toolCall):
            let eventEpoch = epoch ?? live.currentEpoch
            let ignoredReason: String? = if live.lifecycle != .active {
                "not_active"
            } else if live.liveClosing {
                "closing"
            } else if live.playbackControlInProgress {
                "playback_control_in_progress"
            } else if eventEpoch != live.currentEpoch {
                "stale_epoch"
            } else {
                nil
            }
            if let ignoredReason {
                emitDiagnostic(unitSeq: seq, epoch: eventEpoch, engineTicket: ticket,
                               .decision(outcome: kind, trace: trace, accepted: false, ignoredReason: ignoredReason))
                return
            }
            if let seq, let ticket { live.unitTickets[seq] = ticket }
            emitDiagnostic(unitSeq: seq, epoch: eventEpoch, engineTicket: ticket,
                           .decision(outcome: kind, trace: trace, accepted: true, ignoredReason: nil))
            if let kv { telemetry.latestKv = kv }
            if acceptMetricsUnit(seq), let metrics {
                telemetry.latestMetrics = metrics
                live.currentVisionFrame = metrics.visionFrame
                if kind == .listen {
                    telemetry.updateFootprint(nil, clearHelperIfNil: false, isLiveNonEnded: true,
                                              isInProcessOmni: isInProcessOmniResident)
                }
            }
            // Non-executable tool-call statuses are recorded as diagnostic-only (never executed).
            if let toolCall, toolCall.status != .none,
               (toolCall.status != .valid || toolCall.midTurnSkipped || kind != .listen) {
                recordDiagnosticOnlyToolCall(toolCall, unitSeq: seq ?? toolCall.originUnit, epoch: eventEpoch)
            }
            switch kind {
            case .listen:
                if let toolCall, toolCall.status == .valid, !toolCall.midTurnSkipped {
                    live.activeModelEntryID = nil
                    if live.playbackEnd == nil { live.unconfirmedModelEntryID = nil }
                    startLiveToolCall(toolCall, unitSeq: seq ?? toolCall.originUnit, epoch: eventEpoch)
                    break
                }
                live.activeModelEntryID = nil
                if live.playbackEnd == nil { live.unconfirmedModelEntryID = nil }
                switch live.releasedTurn {
                case .speaking, .waiting, .waitingTool:
                    break
                case .draining, nil:
                    live.activeReplyMode = nil
                    if !live.micOn && live.activeToolExecution == nil && live.releasedTurn == nil {
                        live.wasDormantSinceLastPush = true
                    }
                }
                if live.forceListen {
                    live.setTurnState(.forceListen)
                } else if live.deskPresence.isAway {
                    live.setTurnState(.away)
                } else if live.turnState != .thinking {
                    // The engine reports listen every unit; 正在想… holds until it speaks or the timeout lapses.
                    live.setTurnState(.listening)
                }
            case .speak:
                live.needsContextReminder = false
                let resolvedMode = live.activeReplyMode ?? outputMode
                live.activeReplyMode = resolvedMode
                // Also arm `.startedSpeaking` when `setMicMuted(true)` raced while this unit was in flight
                // (or while a prior turn was draining) — `MutedReplyIsDriven` (`#16`).
                if case .waiting = live.releasedTurn {
                    live.releasedTurn = .startedSpeaking
                } else if !live.micOn && (live.releasedTurn == nil || live.releasedTurn == .draining) {
                    live.releasedTurn = .startedSpeaking
                }
                live.setTurnState(resolvedMode == .text ? .writing : .responding)
                live.refreshConversationWindow()
                telemetry.lastTelemetrySource = .live
                live.keepLiveSessionAlive()
                appendLiveModelChunk(text, mode: resolvedMode, endsTurn: false)
            case .listenWithTail:
                live.needsContextReminder = false
                let resolvedMode = outputMode
                live.pendingClockTick = false
                live.activeReplyMode = nil
                live.refreshConversationWindow()
                telemetry.lastTelemetrySource = .live
                live.keepLiveSessionAlive()
                if resolvedMode == .text {
                    live.releasedTurn = nil
                    live.capturedDuringHold = false
                    appendLiveModelChunk(text, mode: resolvedMode, endsTurn: true)
                    if !live.micOn && live.activeToolExecution == nil {
                        live.wasDormantSinceLastPush = true
                    }
                    if live.turnState == .writing || live.turnState == .responding || live.turnState == .thinking {
                        live.setTurnState(live.forceListen ? .forceListen : .listening)
                    }
                    // Acknowledge text strictly AFTER Core/App accepts the final text entry.
                    if let seq {
                        enqueueTextAck(unitSeq: seq, epoch: eventEpoch)
                    }
                } else {
                    if live.captured.isEmpty {
                        if !live.micOn || live.releasedTurn != nil {
                            live.releasedTurn = .draining
                        }
                        live.capturedDuringHold = false
                    }
                    live.setTurnState(.responding)
                    appendLiveModelChunk(text, mode: resolvedMode, endsTurn: true)
                }
            }

        case .unitMetrics(let metrics, let bytes, let seq, let epoch):
            guard live.lifecycle == .active, !live.liveClosing, (epoch ?? live.currentEpoch) == live.currentEpoch,
                  acceptMetricsUnit(seq) else { return }
            emitDiagnostic(unitSeq: seq, epoch: epoch, .unitMetrics(metrics))
            telemetry.latestMetrics = metrics
            telemetry.lastTelemetrySource = .live
            live.currentVisionFrame = metrics.visionFrame
            if let rtf = metrics.rtf { telemetry.liveLastRTF = rtf }
            let inProcessOmni = isInProcessOmniResident
            telemetry.updateFootprint(bytes, clearHelperIfNil: false, isLiveNonEnded: true,
                                      isInProcessOmni: inProcessOmni)
            let measuredBytes: UInt64? = if inProcessOmni {
                telemetry.footprint.appBytes.map { $0 &+ (telemetry.footprint.helperBytes ?? 0) } ?? telemetry.footprint.helperBytes
            } else {
                bytes ?? telemetry.footprint.helperBytes
            }
            telemetry.recordTelemetry(rtf: metrics.rtf, msUnitWall: metrics.msUnitWall, memoryBytes: measuredBytes, pressure: live.currentPressure)

        case .audioPCM24k(let seq, let epoch, let data, let final):
            let accepted = live.lifecycle == .active && !live.liveClosing && !live.playbackControlInProgress
                && epoch == live.currentEpoch && !data.isEmpty
            if accepted {
                live.playbackEnd = (seq, epoch, UInt64(data.count / 2))
                mediaHost.enqueueModelPlayback(data, unitSeq: seq, epoch: epoch, isFinal: final)
            }
            emitDiagnostic(unitSeq: seq, epoch: epoch,
                           .audioEnqueued(frameCount: data.count / 2, final: final, accepted: accepted))
            if let payloadSink = onDiagnosticAudioPayload, !data.isEmpty {
                payloadSink(.generated24k, live.liveSessionID, epoch, seq, accepted, data)
            }

        case .playbackAcked(let seq, let epoch, let frames, let trace):
            let position: LiveDuplexController.PlaybackPosition = (seq, epoch, frames)
            let ignoredReason: String? = if !live.isLiveNonEnded {
                "session_not_live"
            } else if epoch != live.currentEpoch {
                "stale_epoch"
            } else if let last = live.lastPlaybackAck, !live.isLater(position, than: last) {
                "non_monotonic"
            } else {
                nil
            }
            emitDiagnostic(unitSeq: seq, epoch: epoch, engineTicket: trace?.ticket,
                           .playbackAcked(playedFrames: frames, trace: trace,
                                          accepted: ignoredReason == nil, ignoredReason: ignoredReason))
            live.recordPlaybackAck(position)

        case .textAcked(let seq, let epoch, let trace):
            let accepted = live.isLiveNonEnded && epoch == live.currentEpoch
            emitDiagnostic(unitSeq: seq, epoch: epoch, engineTicket: trace?.ticket,
                           .textAcked(trace: trace, accepted: accepted))

        default:
            break
        }
    }

    private func handleRuntimeDiagnostic(_ diagnostic: RuntimeDiagnostic) {
        switch diagnostic {
        case .runtimeProfile(let executor, let tokenIds, let sampler):
            emitDiagnostic(.runtimeProfile(executor: executor, tokenIds: tokenIds, sampler: sampler))
        case .unitStages(let unitSeq, let adapterEpoch, let ticket, let stages, let realFrames, let paddedFrames):
            emitDiagnostic(unitSeq: unitSeq, epoch: adapterEpoch, engineTicket: ticket,
                           .unitStages(stages: stages, inputRealFrames: realFrames, inputPaddedFrames: paddedFrames))
        case .staleOutputDiscarded(let unitSeq, let outputEpoch, let currentEpoch, let paused, let outcome,
                                   let outputAudioFrames, let ticket, let trace, let stages,
                                   let realFrames, let paddedFrames):
            emitDiagnostic(unitSeq: unitSeq, epoch: outputEpoch, engineTicket: ticket,
                           .staleOutputDiscarded(outputEpoch: outputEpoch, currentEpoch: currentEpoch,
                                                 paused: paused, outcome: outcome,
                                                 outputAudioFrames: outputAudioFrames, trace: trace,
                                                 stages: stages, inputRealFrames: realFrames,
                                                 inputPaddedFrames: paddedFrames))
        case .controlCompleted(let op, let adapterEpoch, let engineSession, let trace):
            emitDiagnostic(epoch: adapterEpoch, .controlCompleted(op: op, engineSession: engineSession, trace: trace))
        }
    }

    private func handleTurnEvent(_ event: RuntimeEvent) {
        switch event {
        case .turnTextDelta(let id, let delta, let isThinking):
            guard let index = conversation.activeTurnIndex(for: id) else { return }
            conversation.mutateTurnMessage(at: index) { msg in
                if isThinking { msg.thinkingText = (msg.thinkingText ?? "") + delta }
                else { msg.text += delta }
            }

        case .turnCompleted(let id, let metrics, let bytes):
            guard let index = conversation.activeTurnIndex(for: id) else { return }
            var completedSteps: [SpecialistDispatchStep] = []
            conversation.mutateTurnMessage(at: index) { msg in
                msg.metrics = metrics
                msg.isStreaming = false
                let measuredDuration: Double? = {
                    let parts = [metrics.prefillMs, metrics.visionEncodeMs, metrics.decodeMs].compactMap { $0 }
                    return parts.isEmpty ? nil : parts.reduce(0, +)
                }()
                for stepIdx in msg.dispatchSteps.indices
                    where msg.dispatchSteps[stepIdx].readiness == .preparing || msg.dispatchSteps[stepIdx].readiness == .running {
                    let stepID = msg.dispatchSteps[stepIdx].id
                    let meta = activeDispatchTasks.removeValue(forKey: stepID)
                    msg.dispatchSteps[stepIdx].readiness = .completed
                    if let meta {
                        msg.dispatchSteps[stepIdx].actionSummary = SpecialistDispatchStep.makeSummary(
                            modelDisplayName: meta.modelDisplayName,
                            taskDescription: meta.taskDescription,
                            readiness: .completed
                        )
                    }
                    if msg.dispatchSteps[stepIdx].durationMs == nil {
                        msg.dispatchSteps[stepIdx].durationMs = measuredDuration
                    }
                    msg.dispatchSteps[stepIdx].completedAt = .now
                    completedSteps.append(msg.dispatchSteps[stepIdx])
                }
            }
            let servedProfile: ModelProfile = {
                if case .turnMessage(let msg) = conversation.timeline[index],
                   let matched = modelSlot.availableModels.first(where: { $0.id == msg.modelID }) {
                    return matched
                }
                return modelSlot.selectedModel
            }()
            conversation.activeTurnID = nil
            cancelDispatchTimeoutWatchdog()
            telemetry.recordTurnCompletion(
                metrics: metrics,
                selectedModel: servedProfile,
                helperBytes: runtime.usesSeparateSpecialistProcess ? bytes : nil,
                pressure: live.currentPressure,
                isInProcessSpecialist: !runtime.usesSeparateSpecialistProcess
            )
            for step in completedSteps {
                conversation.upsertSpecialistDispatch(step, forMessageID: id)
            }
            conversation.recordTurnCompletion(id: id)

        case .specialistDispatchUpdated(let id, let step):
            if !step.isPending {
                activeDispatchTasks.removeValue(forKey: step.id)
            } else if conversation.activeTurnID == id, dispatchTimeoutTask == nil {
                scheduleDispatchTimeoutWatchdog(for: id)
            }
            conversation.upsertSpecialistDispatch(step, forMessageID: id)

        case .actionTraceAppended(let id, let item):
            conversation.appendActionTraceItem(item, forMessageID: id)

        default:
            break
        }
    }
}
