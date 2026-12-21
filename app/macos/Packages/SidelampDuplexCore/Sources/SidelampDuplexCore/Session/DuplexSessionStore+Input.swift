import Foundation

extension DuplexSessionStore {
    var readyDirectUnit: LiveDuplexController.DirectUnit? {
        guard let unit = live.pendingDirectUnit, !unit.requestingVisionTier else { return nil }
        if unit.imageJPEG != nil {
            if runtime.pairsStillWithAudio {
                // Image-only paired frames wait for the next real mic unit (or `readyMutedExplicitUnit` when muted);
                // text+image on 5-track advances immediately via `input_event` + silence unit.
                return unit.userText != nil ? unit : nil
            }
            guard let visionState = live.visionState, !visionState.pending else { return nil }
            let wakesOnImage = visionState.reason == .idleUnload
                && visionState.requestedTier.map { $0 != .audioOnly } == true
            guard visionState.visionLoaded && visionState.effectiveTier != .audioOnly || wakesOnImage else { return nil }
        }
        return unit
    }

    private var readyCapturedAudio: LiveDuplexController.CapturedUnit? {
        // Admission checks capture truth. A release commits the already admitted queue;
        // ordinary mute, lost capture, pause and end discard it synchronously.
        guard live.pendingDirectUnit == nil || runtime.pairsStillWithAudio || live.currentPressure == .serious || live.visionState?.pressure == .serious else {
            return nil
        }
        return live.captured.first
    }

    func pauseForAudioFailure(_ message: String, reason: AppInterventionReason = .captureInterrupted) {
        lastRuntimeError = message
        if beginSystemPause(.appInterrupted, interventionReason: reason) { Task { await self.suspendAfterPausing() } }
    }

    private func emitCaptureDiscarded(count: Int, ranges: [AudioSampleRange], reason: String) {
        guard count > 0 else { return }
        emitDiagnostic(.captureQueueDiscarded(droppedUnits: count, sampleRanges: ranges, reason: reason))
    }

    func clearCapturedQueue(reason: String) {
        guard !live.captured.isEmpty else { return }
        let count = live.captured.count
        let ranges = live.captured.compactMap { $0.metadata?.sampleRange }
        live.captured.removeAll(keepingCapacity: true)
        emitCaptureDiscarded(count: count, ranges: ranges, reason: reason)
    }

    func enqueueCapturedAudio(
        _ data: Data,
        metadata: CapturedAudioMetadata? = nil,
        isPushToTalk: Bool = false
    ) -> Bool {
        guard live.captured.count < LiveDuplexController.maxBufferedUnits else {
            emitCaptureDiscarded(
                count: 1,
                ranges: metadata?.sampleRange.map { [$0] } ?? [],
                reason: "capture_backlog_overflow"
            )
            pauseForAudioFailure(CoreL10n.string("语音处理积压，已暂停。请恢复通话后重复最后一句。"),
                                 reason: .captureBacklog)
            return false
        }
        let pairedUnit = runtime.pairsStillWithAudio ? live.pendingDirectUnit : nil
        let still = (pairedUnit?.userText == nil) ? pairedUnit?.imageJPEG : nil
        if still != nil {
            live.pendingDirectUnit = nil
            if let pairedUnit {
                live.completeDirectUnit(pairedUnit.id)
                if !pairedUnit.loggedToTranscript && !pairedUnit.isHostEvent {
                    appendLiveEntry(.userNote(
                        label: pairedUnit.label.isEmpty ? CoreL10n.string("图片") : pairedUnit.label,
                        text: pairedUnit.transcriptText.isEmpty ? CoreL10n.string("已选择画面") : pairedUnit.transcriptText,
                        hasSnapshot: true,
                        snapshotAsset: pairedUnit.snapshotAsset
                    ))
                }
            }
        }
        let frame = still == nil && isSendingVisionFrames ? live.pendingImageJPEG : nil
        let image = still ?? frame
        let nowNs = DuplexMonotonicClock.nowNanoseconds()
        let oldestAgeNs = live.captured.first.map { nowNs >= $0.enqueuedMonotonicNs ? nowNs - $0.enqueuedMonotonicNs : 0 } ?? 0
        let resolvedMeta = CapturedAudioMetadata(
            sampleRange: metadata?.sampleRange,
            realFrames: metadata?.realFrames ?? UInt64(data.count / 2),
            paddedFrames: metadata?.paddedFrames ?? 0,
            isSyntheticSilence: metadata?.isSyntheticSilence ?? false,
            captureProvenance: metadata?.captureProvenance ?? mediaHost.captureProvenance,
            audioTimeHostTime: metadata?.audioTimeHostTime,
            captureGeneration: metadata?.captureGeneration,
            enqueuedMonotonicNs: nowNs,
            oldestBufferedAgeNs: oldestAgeNs
        )
        live.captured.append(.init(pcm: data, image: image, frameRevision: frame == nil ? nil : live.frameRevision,
                                   metadata: resolvedMeta, enqueuedMonotonicNs: nowNs, isPushToTalk: isPushToTalk))
        live.pendingImageJPEG = nil
        emitDiagnostic(.captureUnitEnqueued(metadata: resolvedMeta, queueDepthAfter: live.captured.count,
                                            hasImage: image != nil))
        return true
    }

    // Use the existing one-second clock and credit, never a timer backlog. These zeroes are
    // only model input: they cannot acquire an image, reach the recorder or open the mic.
    private static let silence = Data(count: 32_000)

    var readyMutedExplicitUnit: LiveDuplexController.DirectUnit? {
        guard live.lifecycle == .active, !live.liveClosing, !live.micOn, !live.forceListen,
              runtime.pairsStillWithAudio, live.captured.isEmpty,
              let unit = live.pendingDirectUnit, !unit.requestingVisionTier,
              unit.userText == nil, unit.imageJPEG != nil, unit.advanceWhileMuted else {
            return nil
        }
        return unit
    }

    private func pruneStaleToolResponses() {
        live.pendingToolResponses.removeAll { resp in
            resp.sessionID != live.liveSessionID
                || resp.epoch != live.currentEpoch
                || live.closedToolCallIDs.contains(resp.callID)
                || live.erasedToolCallIDs.contains(resp.callID)
        }
        live.pendingCancelToolCallIDs.removeAll { id in
            id.isEmpty
                || live.closedToolCallIDs.contains(id)
                || live.cancelledToolCallIDs.contains(id)
                || live.erasedToolCallIDs.contains(id)
        }
    }

    private var hasPendingCancelEvents: Bool {
        runtime.supportsFiveTrack && !live.pendingCancelToolCallIDs.isEmpty
    }

    private var hasExplicitInput: Bool {
        readyDirectUnit != nil
            || readyCapturedAudio != nil
            || readyMutedExplicitUnit != nil
            || !live.pendingToolResponses.isEmpty
            || hasPendingCancelEvents
    }

    private var hasRapidTextWork: Bool {
        guard !live.micOn, !live.forceListen, live.captured.isEmpty,
              live.activeReplyMode == .text else { return false }
        switch live.releasedTurn {
        case .waiting, .speaking: return true
        case .waitingTool, .draining, nil: return false
        }
    }

    func hasAudioTickWork(mayAdvance: Bool) -> Bool {
        guard mayAdvance, !live.micOn, !live.forceListen, live.captured.isEmpty,
              live.activeReplyMode != .text else { return false }
        switch live.releasedTurn {
        case .waiting, .speaking: return true
        case .waitingTool, .draining, nil: return false
        }
    }

    private func hasRunnableWork(mayAdvance: Bool) -> Bool {
        hasExplicitInput || hasRapidTextWork || hasAudioTickWork(mayAdvance: mayAdvance)
    }

    private func takeReplyTick() -> Bool {
        guard !live.micOn, !live.forceListen, live.captured.isEmpty, live.pendingDirectUnit == nil else { return false }
        switch live.releasedTurn {
        case .waiting(let remaining) where remaining > 0:
            live.releasedTurn = .waiting(remaining - 1)
            return true
        case .speaking(let remaining) where remaining > 0:
            live.releasedTurn = .speaking(remaining - 1)
            return true
        case .waiting:
            live.releasedTurn = nil
            live.activeReplyMode = nil
            live.wasDormantSinceLastPush = true
            if live.turnState == .thinking || live.turnState == .writing { live.setTurnState(.listening) }
            return false
        case .speaking:
            // Never abandon a partial reply as if the model finished it.
            live.releasedTurn = nil
            live.activeReplyMode = nil
            live.wasDormantSinceLastPush = true
            pauseForAudioFailure(CoreL10n.string("回答时间过长，已暂停。点继续恢复通话。"),
                                 reason: .replyTimeout)
            return false
        case .waitingTool, .draining, nil:
            return false
        }
    }

    @discardableResult
    func scheduleInputPush() -> Task<Void, any Error>? {
        pruneStaleToolResponses()
        guard live.inputTask == nil, live.lifecycle == .active, !live.liveClosing, !live.playbackControlInProgress,
              !live.hasPendingPreemption, !live.hasPendingInputDrain, live.hasInputCredit, sessionBlocker == nil,
              hasRunnableWork(mayAdvance: live.pendingClockTick) else { return nil }
        let initialMayAdvance = live.pendingClockTick
        live.pendingClockTick = false
        live.pushState = .scheduled
        let task = Task { [weak self] in
            guard let self else { return }
            try await self.pushNextInput(initialMayAdvance: initialMayAdvance)
        }
        live.inputTask = task
        return task
    }

    private static let syntheticSilenceMeta = CapturedAudioMetadata(
        sampleRange: nil,
        realFrames: 0,
        paddedFrames: 16_000,
        isSyntheticSilence: true,
        captureProvenance: .simulated,
        audioTimeHostTime: nil
    )

    func clearStagedRuntimeMarkers(forEpoch epoch: UInt64? = nil) {
        if epoch == nil || live.stagedToolCallIDsInRuntime.epoch == epoch {
            live.stagedToolCallIDsInRuntime = (0, [])
        }
        if epoch == nil || live.stagedTimestampAnchorEpoch == epoch {
            live.stagedTimestampAnchorEpoch = nil
        }
        if epoch == nil || live.stagedDirectUnitInEpoch?.epoch == epoch {
            live.stagedDirectUnitInEpoch = nil
        }
    }

    private func canStillSubmit(_ submission: LiveDuplexController.InFlightSubmission) -> Bool {
        guard live.currentEpoch == submission.epoch,
              live.liveSessionID == submission.sessionID,
              live.lifecycle == .active,
              !live.liveClosing,
              !live.playbackControlInProgress,
              !live.hasPendingPreemption,
              sessionBlocker == nil else {
            return false
        }
        if submission.origin.isContinuousMicAudio && !live.micOn {
            return false
        }
        return true
    }

    private func rollbackUncommittedSubmission(
        _ submission: LiveDuplexController.InFlightSubmission,
        error: (any Error)?
    ) {
        live.inFlightUnit = nil
        if let directID = submission.origin.directUnitID, live.inFlightDirectUnitID == directID {
            live.inFlightDirectUnitID = nil
        }
        let sameSessionAndEpoch = live.liveSessionID == submission.sessionID && live.currentEpoch == submission.epoch
        let stillActive = sameSessionAndEpoch && live.lifecycle == .active && !live.liveClosing
        // Do NOT clear `staged*` runtime markers on a same-epoch `pushAudioUnit` failure: non-fatal pre-flight
        // rejections occur before `Stream::next()` consumes `pending_events`/`pending_closures`, so clearing them
        // would re-send `pushInputEvent` and hit `"tool call already closed"`. Fatal failures clear via `resetPipeline`
        // / `.suspended` / `clearSessionToolTracking` (`H2` / `#90.1`).
        if !submission.cancelIDsToCommit.isEmpty && stillActive {
            let toRestore = submission.cancelIDsToCommit.filter { id in
                !id.isEmpty
                    && !live.closedToolCallIDs.contains(id)
                    && !live.cancelledToolCallIDs.contains(id)
                    && !live.erasedToolCallIDs.contains(id)
                    && !live.pendingCancelToolCallIDs.contains(id)
            }
            if !toRestore.isEmpty {
                live.pendingCancelToolCallIDs.insert(contentsOf: toRestore, at: 0)
            }
        }
        if stillActive {
            switch submission.origin {
            case .toolResponse(let resp):
                if !live.closedToolCallIDs.contains(resp.callID),
                   !live.erasedToolCallIDs.contains(resp.callID),
                   !live.pendingToolResponses.contains(where: { $0.callID == resp.callID }) {
                    live.pendingToolResponses.insert(resp, at: 0)
                }
                if !live.micOn && !live.playbackControlInProgress {
                    live.releasedTurn = submission.previousReleasedTurn
                    live.activeReplyMode = submission.previousActiveReplyMode
                }
            case .directUnit(var unit), .mutedStill(var unit):
                if error == nil, live.pendingDirectUnit == nil,
                   !live.playbackControlInProgress, !live.hasPendingPreemption {
                    unit.loggedToTranscript = submission.directUnitLoggedToTranscript
                    live.pendingDirectUnit = unit
                }
                if !live.micOn && !live.playbackControlInProgress {
                    live.releasedTurn = submission.previousReleasedTurn
                    live.activeReplyMode = submission.previousActiveReplyMode
                }
            case .heldPushToTalkAudio(let captured):
                if !live.playbackControlInProgress {
                    live.captured.insert(captured, at: 0)
                }
            case .continuousMicAudio(let captured):
                if live.micOn && live.hardwareCapture.micCapturing && !live.playbackControlInProgress {
                    live.captured.insert(captured, at: 0)
                } else {
                    emitCaptureDiscarded(
                        count: 1,
                        ranges: captured.metadata?.sampleRange.map { [$0] } ?? [],
                        reason: "mic_muted_during_stage"
                    )
                }
            case .cancelOnly:
                break
            case .syntheticReplyTick:
                if !live.micOn && !live.playbackControlInProgress {
                    live.releasedTurn = submission.previousReleasedTurn
                    live.activeReplyMode = submission.previousActiveReplyMode
                }
            }
            if live.nextCreditSeq == nil {
                live.nextCreditSeq = submission.seq
                if live.lastConsumedCredit == submission.seq {
                    live.lastConsumedCredit = submission.previousConsumedCredit
                }
            }
        }
        if let directID = submission.origin.directUnitID {
            if let error, stillActive {
                live.completeDirectUnit(directID, result: .failure(error))
            } else if live.pendingDirectUnit?.id != directID {
                live.completeDirectUnit(directID, result: .success(()))
            }
        }
    }

    private func commitSubmission(
        _ submission: LiveDuplexController.InFlightSubmission,
        dormantMarkBeforePush: UInt64
    ) {
        clearStagedRuntimeMarkers(forEpoch: submission.epoch)
        if live.liveSessionID == submission.sessionID {
            if live.pendingBargeInEpoch == submission.epoch { live.pendingBargeInEpoch = nil }
            for callID in submission.cancelIDsToCommit {
                if live.cancelledToolCallIDs.insert(callID).inserted {
                    emitDiagnostic(unitSeq: submission.seq, epoch: submission.epoch,
                                   .toolCallSettled(callID: callID, name: "", state: .cancelled, isCancellation: true))
                }
                live.closedToolCallIDs.insert(callID)
            }
            if case .toolResponse(let resp) = submission.origin {
                live.closedToolCallIDs.insert(resp.callID)
                if resp.isCancellation { live.cancelledToolCallIDs.insert(resp.callID) }
            }
            if live.currentEpoch == submission.epoch,
               (submission.needsTimestampAnchor || submission.origin.isCapturedAudio),
               live.dormantMarkCount == dormantMarkBeforePush {
                live.wasDormantSinceLastPush = false
            }
        }
        live.inFlightUnit = nil
        if let directID = submission.origin.directUnitID {
            if live.inFlightDirectUnitID == directID { live.inFlightDirectUnitID = nil }
            live.completeDirectUnit(directID, result: .success(()))
        }
    }

    // The credit and its input must leave the queue together, before the first suspension.
    private func reserveInput(seq: UInt64, mayAdvance: Bool) -> LiveDuplexController.InFlightSubmission? {
        let previousReleasedTurn = live.releasedTurn
        let previousActiveReplyMode = live.activeReplyMode

        // Snapshot and remove synchronously BEFORE any `await` so concurrent mute/interrupt
        // mutations can never trap on `.removeFirst()` (`H1`).
        let origin: LiveDuplexController.InputOrigin
        var initialDirectLogged = true
        if !live.pendingToolResponses.isEmpty {
            origin = .toolResponse(live.pendingToolResponses.removeFirst())
        } else if let direct = readyDirectUnit {
            live.inFlightDirectUnitID = direct.id
            live.pendingDirectUnit = nil
            initialDirectLogged = direct.loggedToTranscript
            origin = .directUnit(direct)
        } else if let captured = readyCapturedAudio {
            live.captured.removeFirst()
            let isContinuousMic = !captured.isPushToTalk && captured.metadata?.isSyntheticSilence != true
            origin = isContinuousMic ? .continuousMicAudio(captured) : .heldPushToTalkAudio(captured)
        } else if let mutedStill = readyMutedExplicitUnit {
            live.inFlightDirectUnitID = mutedStill.id
            live.pendingDirectUnit = nil
            initialDirectLogged = mutedStill.loggedToTranscript
            origin = .mutedStill(mutedStill)
        } else if hasPendingCancelEvents {
            origin = .cancelOnly
        } else {
            let useRapidText = hasRapidTextWork
            let useAudioTick = !useRapidText && hasAudioTickWork(mayAdvance: mayAdvance)
            guard (useRapidText || useAudioTick) && takeReplyTick() else { return nil }
            origin = .syntheticReplyTick(isRapidText: useRapidText)
        }

        // pruneStaleToolResponses already removed invalid and closed IDs.
        var cancelIDsToCommit: [String] = []
        if hasPendingCancelEvents {
            var seen: Set<String> = []
            cancelIDsToCommit = live.pendingCancelToolCallIDs.filter { seen.insert($0).inserted }
            live.pendingCancelToolCallIDs.removeAll()
        }

        let epoch = live.currentEpoch
        let sessionID = live.liveSessionID
        let previousConsumedCredit = live.lastConsumedCredit
        live.nextCreditSeq = nil
        live.lastConsumedCredit = seq

        let wasTool: Bool = if case .toolResponse = origin { true } else { false }
        let isCancelOnly: Bool = if case .cancelOnly = origin { true } else { false }
        let useExplicit = origin.isExplicit
        let unitMode: LiveOutputMode = {
            if let active = previousActiveReplyMode { return active }
            switch origin {
            case .toolResponse(let resp):
                return resp.resumeMode
            case .directUnit(let unit), .mutedStill(let unit):
                if let desired = unit.desiredOutputMode { return desired }
            default:
                break
            }
            if !live.micOn && runtime.supportsTextOutput { return .text }
            return .audio
        }()
        let wakingFromDormant = live.wasDormantSinceLastPush && (useExplicit || !live.micOn)
        let needsTimestampAnchor = runtime.supportsFiveTrack && wakingFromDormant
        let suppressSpeech = !wasTool && !live.forceListen && previousActiveReplyMode == nil
            && live.turnState != .responding && live.turnState != .writing
            && (live.activeToolExecution != nil || isCancelOnly)
        // Only continuous open-mic real captured audio consumes `startup_mic_units_seen`;
        // PTT, dormant wakes, and all synthetic silence units are uniformly exempt (`M4`).
        let skipStartupForceListen = !origin.isContinuousMicAudio || wakingFromDormant || !live.startedWithMicrophone
        let submission = LiveDuplexController.InFlightSubmission(
            sessionID: sessionID,
            epoch: epoch,
            seq: seq,
            previousConsumedCredit: previousConsumedCredit,
            origin: origin,
            unitMode: unitMode,
            cancelIDsToCommit: cancelIDsToCommit,
            needsTimestampAnchor: needsTimestampAnchor,
            wakingFromDormant: wakingFromDormant,
            suppressSpeech: suppressSpeech,
            skipStartupForceListen: skipStartupForceListen,
            previousReleasedTurn: previousReleasedTurn,
            previousActiveReplyMode: previousActiveReplyMode,
            directUnitLoggedToTranscript: initialDirectLogged
        )

        live.inFlightUnit = .init(
            sessionID: sessionID,
            epoch: epoch,
            seq: seq,
            mode: unitMode,
            wasToolResponse: wasTool,
            forcedListen: live.forceListen || suppressSpeech
        )
        live.pushState = .awaitingRuntime

        switch origin {
        case .toolResponse:
            if !live.micOn {
                live.activeReplyMode = unitMode
                live.releasedTurn = .waiting(live.effectivePostEventWaitBudget)
            } else {
                // Open-mic ToolResponse clears `.waitingTool` so a subsequent mute drives the turn (`#16.1`).
                live.releasedTurn = nil
            }
        case .directUnit, .mutedStill:
            if !live.micOn {
                live.activeReplyMode = unitMode
                live.releasedTurn = .waiting(live.effectivePostEventWaitBudget)
            }
        default:
            break
        }
        return submission
    }

    // Staged responses survive a rejected unit within the same epoch. Do not send them twice.
    private func stageToolResponse(_ event: LiveInputEvent, for submission: LiveDuplexController.InFlightSubmission) async throws {
        let epoch = submission.epoch
        if live.stagedToolCallIDsInRuntime.epoch == epoch,
           live.stagedToolCallIDsInRuntime.ids.contains(event.callID) { return }
        try await runtime.pushInputEvent(event)
        guard live.liveSessionID == submission.sessionID, live.currentEpoch == epoch else { return }
        if live.stagedToolCallIDsInRuntime.epoch != epoch {
            live.stagedToolCallIDsInRuntime = (epoch, [event.callID])
        } else {
            live.stagedToolCallIDsInRuntime.ids.insert(event.callID)
        }
    }

    private func stagePrelude(_ submission: LiveDuplexController.InFlightSubmission) async throws -> Bool {
        let epoch = submission.epoch
        for callID in submission.cancelIDsToCommit {
            try await stageToolResponse(.init(kind: .toolResponse, payload: #"{"status":"cancelled"}"#,
                                              callID: callID, isCancellation: true, expectedEpoch: epoch), for: submission)
            guard canStillSubmit(submission) else { return false }
        }
        if submission.needsTimestampAnchor && live.stagedTimestampAnchorEpoch != epoch {
            try await runtime.pushInputEvent(.init(kind: .timestampAnchor, payload: Self.currentTimestampAnchor(),
                                                   expectedEpoch: epoch))
            if live.liveSessionID == submission.sessionID && live.currentEpoch == epoch {
                live.stagedTimestampAnchorEpoch = epoch
            }
        }
        return canStillSubmit(submission)
    }

    private func stageOrigin(_ submission: LiveDuplexController.InFlightSubmission) async throws {
        let (sessionID, epoch, seq) = (submission.sessionID, submission.epoch, submission.seq)
        // A text reply can ask for history on a later silent tick or after another tool.
        switch submission.origin {
        case .directUnit(let direct):
            directHistoryOrigin = sessionID.map { ($0, epoch, seq, direct.id) }
        case .syntheticReplyTick, .toolResponse:
            if directHistoryOrigin?.epoch == epoch { directHistoryOrigin?.unit = seq }
        case .continuousMicAudio, .heldPushToTalkAudio, .mutedStill, .cancelOnly:
            directHistoryOrigin = nil
        }
        switch submission.origin {
        case .toolResponse(let response):
            guard runtime.supportsFiveTrack, !live.closedToolCallIDs.contains(response.callID),
                  !live.erasedToolCallIDs.contains(response.callID) else { return }
            try await stageToolResponse(.init(kind: .toolResponse, payload: response.payloadJSON,
                                              callID: response.callID, isCancellation: response.isCancellation,
                                              expectedEpoch: epoch), for: submission)
        case .directUnit(let direct):
            guard runtime.supportsFiveTrack, let text = direct.userText else { return }
            if live.stagedDirectUnitInEpoch?.epoch == epoch && live.stagedDirectUnitInEpoch?.id == direct.id { return }
            try await runtime.pushInputEvent(.init(kind: direct.isHostEvent ? .hostEvent : .userText,
                                                   payload: text, expectedEpoch: epoch))
            if live.liveSessionID == sessionID && live.currentEpoch == epoch {
                live.stagedDirectUnitInEpoch = (epoch, direct.id)
            }
        case .continuousMicAudio, .heldPushToTalkAudio:
            // Context only, never a fabricated user utterance. Do not spend a credit or
            // advance the clock for this event. A later explicit request supersedes it.
            if live.pendingBargeInEpoch == epoch, canStillSubmit(submission) {
                try await runtime.pushInputEvent(.init(
                    kind: .hostEvent,
                    payload: "[播放状态] 上一段回答已停止。请听用户接下来的话，只回应新请求。未明确要求继续时不要续讲。此状态本身不需要回应。",
                    expectedEpoch: epoch
                ))
                if live.liveSessionID == sessionID, live.pendingBargeInEpoch == epoch {
                    live.pendingBargeInEpoch = nil
                }
            }
        case .mutedStill, .cancelOnly, .syntheticReplyTick:
            break
        }
    }

    private func pushReservedInput(_ submission: inout LiveDuplexController.InFlightSubmission) async throws -> UInt64 {
        let (sessionID, epoch, seq) = (submission.sessionID, submission.epoch, submission.seq)
        let options = LiveUnitOptions(outputMode: submission.unitMode,
                                      skipStartupForceListen: submission.skipStartupForceListen,
                                      suppressSpeech: submission.suppressSpeech, expectedEpoch: epoch)
        var forceListen = live.forceListen
        var pcm = Self.silence
        var image: Data?
        var metadata: CapturedAudioMetadata? = Self.syntheticSilenceMeta
        var isDirect = true
        switch submission.origin {
        case .toolResponse(let response):
            image = response.imageJPEG
        case .directUnit(let direct), .mutedStill(let direct):
            let mutedStill = if case .mutedStill = submission.origin { true } else { false }
            if mutedStill { forceListen = false }
            if !submission.directUnitLoggedToTranscript && !direct.isHostEvent {
                submission.directUnitLoggedToTranscript = true
                let fallbackLabel = direct.imageJPEG != nil ? CoreL10n.string("图片") : CoreL10n.string("文字补充")
                let fallbackText = direct.userText ?? CoreL10n.string("已选择画面")
                appendLiveEntry(.userNote(
                    label: direct.label.isEmpty ? fallbackLabel : direct.label,
                    text: direct.transcriptText.isEmpty ? fallbackText : direct.transcriptText,
                    hasSnapshot: direct.imageJPEG != nil, snapshotAsset: direct.snapshotAsset
                ), id: direct.id)
            }
            if !runtime.supportsFiveTrack && !mutedStill {
                let mark = live.dormantMarkCount
                emitDiagnostic(unitSeq: seq, .unitPushed(metadata: nil, forceListen: forceListen,
                                                         queueDepthAfter: live.captured.count, isDirectUnit: true))
                try await runtime.pushMediaUnit(pcm16k: nil, imageJPEG: direct.imageJPEG,
                                                maxSliceNums: direct.maxSliceNums, userText: direct.userText,
                                                forceListen: forceListen, options: options)
                return mark
            }
            image = direct.imageJPEG
        case .continuousMicAudio(let captured), .heldPushToTalkAudio(let captured):
            isDirect = false
            pcm = captured.pcm
            let pushNowNs = DuplexMonotonicClock.nowNanoseconds()
            let waitNs = pushNowNs >= captured.enqueuedMonotonicNs ? pushNowNs - captured.enqueuedMonotonicNs : 0
            metadata = captured.metadata.map {
                CapturedAudioMetadata(
                    sampleRange: $0.sampleRange,
                    realFrames: $0.realFrames,
                    paddedFrames: $0.paddedFrames,
                    isSyntheticSilence: $0.isSyntheticSilence,
                    captureProvenance: $0.captureProvenance,
                    audioTimeHostTime: $0.audioTimeHostTime,
                    captureGeneration: $0.captureGeneration,
                    enqueuedMonotonicNs: captured.enqueuedMonotonicNs,
                    oldestBufferedAgeNs: waitNs
                )
            }
            // An earlier host event may have suspended while the source changed.
            let revoked = captured.frameRevision.map { $0 != live.frameRevision } ?? false
            image = revoked ? nil : captured.image
        case .cancelOnly: break
        case .syntheticReplyTick: isDirect = false
        }
        let mark = live.dormantMarkCount
        emitDiagnostic(unitSeq: seq, .unitPushed(metadata: metadata, forceListen: forceListen,
                                                 queueDepthAfter: live.captured.count, isDirectUnit: isDirect))
        if !pcm.isEmpty { onDiagnosticAudioPayload?(.userInput16k, sessionID, epoch, seq, true, pcm) }
        try await runtime.pushAudioUnit(pcm, imageJPEG: image, forceListen: forceListen, options: options)
        return mark
    }

    private func pushNextInput(initialMayAdvance: Bool) async throws {
        var exitedWithError = false
        defer {
            live.inFlightUnit = nil
            live.inFlightDirectUnitID = nil
            live.pushState = .idle
            live.inputTask = nil
            if !exitedWithError && live.pendingClockTick {
                scheduleInputPush()
            }
            if live.inputTask == nil {
                live.resolveAllDirectUnitWaiters()
            }
        }
        var mayAdvance = initialMayAdvance
        while live.lifecycle == .active, !live.liveClosing, !live.playbackControlInProgress,
              !live.hasPendingPreemption, !live.hasPendingInputDrain, sessionBlocker == nil, let seq = live.nextCreditSeq {
            pruneStaleToolResponses()
            // A pending tool pins the window. Close it before another mic tick consumes
            // the last two default closure reserves. The SDK checks exact token costs.
            if let exec = live.activeToolExecution, let kv = telemetry.latestKv,
               kv.capacity > 0, kv.capacity - kv.used < 512 {
                cancelWaitingTool(sessionID: exec.sessionID, callID: exec.callID,
                                  epoch: exec.originEpoch, lowContext: true)
            }
            if live.pushState == .loopCheck && live.pendingClockTick {
                mayAdvance = true
                live.pendingClockTick = false
            }

            guard var submission = reserveInput(seq: seq, mayAdvance: mayAdvance) else { return }
            mayAdvance = false
            do {
                guard try await stagePrelude(submission) else {
                    rollbackUncommittedSubmission(submission, error: nil)
                    guard hasPendingCancelEvents, live.hasInputCredit else { return }
                    live.pushState = .loopCheck
                    continue
                }
                try await stageOrigin(submission)
                guard canStillSubmit(submission) else {
                    rollbackUncommittedSubmission(submission, error: nil)
                    return
                }
                let mark = try await pushReservedInput(&submission)
                commitSubmission(submission, dormantMarkBeforePush: mark)
            } catch {
                exitedWithError = true
                live.pendingClockTick = false
                rollbackUncommittedSubmission(submission, error: error)
                // If an interrupt/pause invalidated this epoch mid-push, exit quietly without overwriting error state.
                if live.currentEpoch != submission.epoch || live.liveSessionID != submission.sessionID || live.lifecycle != .active || live.liveClosing {
                    return
                }
                lastRuntimeError = error.localizedDescription
                throw error
            }
            live.pushState = .loopCheck
        }
    }
}
