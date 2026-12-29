import Foundation

/// Why the 持续倾听 switch cannot turn listening on right now. Turning it off is never blocked.
public enum ContinuousListeningBlock: Equatable, Sendable {
    /// App lock (`I8`) or screen lock (`L2`).
    case locked
    /// After a hard brake (`L2`) listening comes back only through the explicit 「继续」 notice, which restores the prior mode.
    case awaitingManualResume
    /// `setPresenceMode(.continuousAmbient)` refuses while the Mac is critically hot.
    case thermalCritical
    /// `setPresenceMode(.continuousAmbient)` refuses on battery below 5%.
    case batteryCritical
    /// No loaded model can listen yet; the switch would show on while nothing captures.
    case modelNotReady
    /// A call is running; 持续倾听 starts after it ends.
    case inCall
}

/// Why 持续倾听 is on but not listening. The switch stays on (turning it off still works), but every surface says it is paused.
public enum ContinuousListeningSuspension: Equatable, Sendable {
    /// Another app holds the audio device (`L2`); listening comes back once it lets go.
    case audioContention
    /// A hard brake (`L2`) or a manual pause; only the explicit 「继续」 notice brings listening back.
    case awaitingManualResume
}

extension DuplexSessionStore {
    /// `presenceMode` stays `.continuousAmbient` through a hard brake so 「继续」 can restore it, while capture is stopped.
    /// Surfaces read this to show 「已暂停」 instead of an on switch that is not actually listening.
    public var continuousListeningSuspension: ContinuousListeningSuspension? {
        guard live.presenceMode == .continuousAmbient else { return nil }
        if live.isYieldedForAudioContention { return .audioContention }
        if live.requiresManualPresenceResume { return .awaitingManualResume }
        if live.isLiveNonEnded, live.liveSessionKind == .ambientListening, live.lifecycle == .paused {
            return .awaitingManualResume
        }
        return nil
    }

    /// Shared by every 持续倾听 switch (toolbar, menu bar, Settings, HUD) so each one is disabled for the same reasons
    /// and can say why. `nil` while listening is on or when turning it on would take effect.
    public var continuousListeningBlock: ContinuousListeningBlock? {
        guard live.presenceMode != .continuousAmbient else { return nil }
        if live.isScreenLocked || reminders.isAppLocked { return .locked }
        if live.requiresManualPresenceResume { return .awaitingManualResume }
        if live.currentPressure == .critical { return .thermalCritical }
        if case .battery(let percent?) = hardwareProfile.powerSource, percent < 5 { return .batteryCritical }
        if live.isLiveNonEnded, live.liveSessionKind == .focusedCall, isVoiceSession { return .inCall }
        if !isModelLoaded || !capabilities.allows(.liveVoice) { return .modelNotReady }
        return nil
    }

    // MARK: - 3-Tier Presence, Push-to-Talk & Tiered Interruption Actions

    /// Switches between `.standby`, `.wake`, and `.continuousAmbient`.
    public func setPresenceMode(_ mode: PresenceMode) {
        if mode == .continuousAmbient {
            guard !live.isScreenLocked, !reminders.isAppLocked, live.currentPressure != .critical else { return }
            if case .battery(let percent?) = hardwareProfile.powerSource, percent < 5 { return }
            live.presenceMode = .continuousAmbient
            live.steppedDownFromMode = nil
            live.stepDownReason = nil
            live.pendingAmbientReturnPrompt = nil
            live.requiresManualPresenceResume = false
            live.idleSilentSeconds = 0
            live.idleCountdownSeconds = nil
            return
        }
        live.presenceMode = mode
        live.steppedDownFromMode = nil
        live.pendingAmbientReturnPrompt = nil
        live.requiresManualPresenceResume = false
        if mode == .standby, !live.isLiveNonEnded, !live.pushToTalk.isActive {
            mediaHost.stopAudioCapture()
        }
    }

    /// Universal Push-to-Talk press available in `.standby`, `.wake`, and `.continuousAmbient`.
    public func beginPushToTalk(at now: Date = .now) throws {
        guard !reminders.isAppLocked, !live.isScreenLocked else { throw StoreActionRejection.appLocked }
        guard live.currentPressure != .critical, !live.isYieldedForAudioContention, !live.liveClosing,
              !live.isLiveNonEnded || live.lifecycle == .active else { throw StoreActionRejection.invalidState }
        guard !live.pushToTalk.isActive else { return }
        if !live.isLiveNonEnded {
            try mediaHost.startAudioCapture(
                isTemporary: conversation.isTemporary,
                conversationID: nil,
                sessionID: nil,
                ramOnly: true,
                audioRetention: .none
            )
            mediaHost.setMicMuted(false)
        }
        live.pushToTalk = PushToTalkState(isActive: true, previousPresenceMode: live.presenceMode, startedAt: now)
        if live.lifecycle == .active {
            if !liveCaptureStarted {
                do {
                    try startLiveAudioCapture()
                } catch {
                    live.pushToTalk = PushToTalkState(isActive: false, previousPresenceMode: live.pushToTalk.previousPresenceMode, startedAt: nil)
                    throw error
                }
            }
            live.micMutedBeforePushToTalk = !live.micOn
            let needsPreempt = shouldPreemptForExplicitInput()
            if needsPreempt {
                let sessionID = live.liveSessionID
                let startEpoch = live.currentEpoch
                live.pendingPreemptionCount += 1
                flushMediaPlayback()
                // Do not clear `activeReplyMode` / `releasedTurn` before acquiring `playbackControlInProgress`;
                // `hasPendingPreemption` blocks `scheduleInputPush()` until the interrupt runs or is superseded.
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    var holdsPreemption = true
                    defer {
                        if holdsPreemption, self.live.liveSessionID == sessionID {
                            self.live.pendingPreemptionCount = max(0, self.live.pendingPreemptionCount - 1)
                            if !self.live.hasPendingPreemption { self.scheduleInputPush() }
                        }
                    }
                    while self.live.playbackControlInProgress {
                        await withCheckedContinuation { self.live.controlWaiters.append($0) }
                    }
                    guard self.live.lifecycle == .active, !self.live.liveClosing,
                          self.live.liveSessionID == sessionID else { return }
                    let stillNeedsPreempt = self.live.currentEpoch == startEpoch || self.shouldPreemptForExplicitInput()
                    guard stillNeedsPreempt else { return }
                    holdsPreemption = false
                    self.live.pendingPreemptionCount = max(0, self.live.pendingPreemptionCount - 1)
                    try? await self.performInterrupt(reason: .userInputPreempt, beforeResumePush: nil)
                }
            }
            if !live.micOn { setMicMuted(false) }
        }
    }

    public func endPushToTalk() { finishPushToTalk(submit: true) }
    public func cancelPushToTalk() { finishPushToTalk(submit: false) }

    private func finishPushToTalk(submit: Bool) {
        guard live.pushToTalk.isActive else { return }
        let previous = live.pushToTalk.previousPresenceMode
        live.pushToTalk = PushToTalkState(isActive: false, previousPresenceMode: previous, startedAt: nil)
        defer {
            live.micMutedBeforePushToTalk = nil
            live.capturedDuringHold = false
        }
        if live.micMutedBeforePushToTalk == true {
            if submit, live.lifecycle == .active, !live.liveClosing, live.micOn, live.hardwareCapture.micCapturing {
                submitHeldSpeech()
            } else {
                setMicMuted(true)
            }
        } else if live.lifecycle == .active, submit, live.turnState == .userSpeaking {
            live.userFinishedSpeaking(forceExpectReply: true)
        } else if !live.isLiveNonEnded {
            if live.presenceMode != .continuousAmbient || live.isYieldedForAudioContention || live.requiresManualPresenceResume {
                mediaHost.stopAudioCapture()
            }
        }
        if !live.requiresManualPresenceResume && live.steppedDownFromMode == nil {
            live.presenceMode = previous
        }
    }

    private func submitHeldSpeech() {
        // Close admission before the synchronous capture-truth callback. The returned blocks
        // were authorized before release, unlike any subsequent microphone callbacks.
        live.micOn = false
        // The frame admitted during the hold pairs with the held blocks below.
        if !canShareVision { stopVisionSharing() }
        live.userSpeechHoldTicks = 0
        let blocks = mediaHost.finishMicrophoneTurnObserved()
        for (index, item) in blocks.enumerated() {
            let block = item.data
            guard !block.isEmpty, block.count.isMultiple(of: 2), block.count <= 32_000,
                  block.count == 32_000 || index == blocks.count - 1 else {
                pauseForAudioFailure(CoreL10n.string("语音数据不完整，已暂停。请恢复通话后重复最后一句。"),
                                     reason: .captureInterrupted)
                return
            }
            var pcm = block
            let realFrames = UInt64(block.count / 2)
            let paddedFrames = UInt64((32_000 - block.count) / 2)
            if pcm.count < 32_000 { pcm.append(Data(count: 32_000 - pcm.count)) }
            let metadata = CapturedAudioMetadata(
                sampleRange: item.metadata?.sampleRange,
                realFrames: realFrames,
                paddedFrames: paddedFrames,
                isSyntheticSilence: false,
                captureProvenance: item.metadata?.captureProvenance ?? mediaHost.captureProvenance,
                audioTimeHostTime: item.metadata?.audioTimeHostTime,
                captureGeneration: item.metadata?.captureGeneration
            )
            guard enqueueCapturedAudio(pcm, metadata: metadata, isPushToTalk: true) else { return }
        }
        live.pendingImageJPEG = nil
        guard !blocks.isEmpty || live.capturedDuringHold || !live.captured.isEmpty else {
            if live.turnState == .userSpeaking { live.setTurnState(.listening) }
            return
        }
        if !live.forceListen {
            live.activeReplyMode = .audio
            if live.turnState == .responding || live.turnState == .overlap {
                live.releasedTurn = .startedSpeaking
                live.setTurnState(.responding)
            } else {
                live.releasedTurn = .waitingForSpeech
                live.userFinishedSpeaking(forceExpectReply: true)
            }
        }
        scheduleInputPush()
    }

    /// D32 L2 audio contention: sessions that use audio enter `beginSystemPause(.appInterrupted)` (stop capture/playback,
    /// cancel in-flight tools, block wakes, require manual resume) rather than merely muting the microphone.
    /// A typed-only session keeps answering; the microphone stays unavailable until contention ends.
    public func handleAudioContentionChanged(active: Bool, sourceName: String? = nil, at now: Date = .now) {
        if active {
            // A typed-only session never opened audio, so it keeps running and only gives up the camera.
            let spareSession = live.isLiveNonEnded && live.lifecycle != .paused && !sessionUsesMicrophone
            live.isYieldedForAudioContention = true
            live.audioContentionSource = sourceName
            cancelPushToTalk()
            if spareSession {
                revokeCameraBorrow()
                return
            }
            cancelActiveToolAndRegistry(markCancelled: true)
            revokeCameraBorrow()
            if live.lifecycle == .active && !live.liveClosing {
                if live.presenceMode == .continuousAmbient {
                    live.stepDownReason = .audioContention(source: sourceName)
                    live.requiresManualPresenceResume = true
                    live.pendingAmbientReturnPrompt = nil
                }
                if beginSystemPause(.appInterrupted) {
                    Task { await self.suspendAfterPausing() }
                }
            } else if live.lifecycle == .connecting {
                if live.presenceMode == .continuousAmbient {
                    live.stepDownReason = .audioContention(source: sourceName)
                    live.requiresManualPresenceResume = true
                    live.pendingAmbientReturnPrompt = nil
                }
                _ = beginSystemPause(.appInterrupted)
            } else if !live.isLiveNonEnded {
                mediaHost.stopAudioCapture()
                if live.presenceMode == .continuousAmbient {
                    if live.steppedDownFromMode == nil { live.steppedDownFromMode = .continuousAmbient }
                    live.stepDownReason = .audioContention(source: sourceName)
                    live.pendingAmbientReturnPrompt = nil
                }
            }
            return
        }

        guard live.isYieldedForAudioContention else { return }
        let previousSource = live.audioContentionSource
        live.isYieldedForAudioContention = false
        live.audioContentionSource = nil
        live.micMutedBeforeContention = nil

        // Reconcile camera presence against CanRunPresence (stays off while session brake or lock remains active).
        reconcileCameraPresence()

        if !live.isLiveNonEnded, live.steppedDownFromMode == .continuousAmbient {
            if case .audioContention = live.stepDownReason {
                live.presenceMode = live.postContentionTargetMode
            }
            if live.currentPressure != .critical && !live.isScreenLocked && !live.requiresManualPresenceResume {
                let reason = live.stepDownReason ?? .audioContention(source: previousSource)
                live.pendingAmbientReturnPrompt = AmbientReturnPrompt(
                    targetMode: .continuousAmbient,
                    stepDownReason: reason,
                    headline: RuntimeCopy.ambientReturnHeadline(from: reason),
                    createdAt: now
                )
            }
        }
    }

    /// 1-click return to `.continuousAmbient` once plugged back in and cool (or after contention ends).
    public func confirmReturnToContinuousAmbient() throws {
        guard !live.isTerminating, !live.isScreenLocked, !reminders.isAppLocked, !live.isYieldedForAudioContention,
              !live.requiresManualPresenceResume, live.currentPressure != .critical else {
            throw StoreActionRejection.manualResumeRequired
        }
        guard live.pendingAmbientReturnPrompt != nil || live.steppedDownFromMode == .continuousAmbient else {
            throw StoreActionRejection.invalidState
        }
        live.presenceMode = .continuousAmbient
        live.steppedDownFromMode = nil
        live.stepDownReason = nil
        live.pendingAmbientReturnPrompt = nil
        if live.lifecycle == .active && !live.isYieldedForAudioContention {
            setMicMuted(false)
        }
    }

    public func dismissAmbientReturnPrompt() {
        live.pendingAmbientReturnPrompt = nil
        live.steppedDownFromMode = nil
    }

    /// Safety hard brake (`L2` / `I8`): screen lock stops capture immediately and records away timestamp.
    public func handleScreenLocked(at now: Date = .now) async {
        live.isScreenLocked = true
        live.lockedAt = now
        live.deskPresence = .away(since: now)
        live.noPersonSince = nil
        cancelPushToTalk()
        pendingFirstRequest = nil
        cancelActiveToolAndRegistry(markCancelled: true)
        revokeCameraBorrow()
        if live.presenceMode == .continuousAmbient {
            live.preLockPresenceMode = .continuousAmbient
            live.stepDownReason = .screenLocked
            live.requiresManualPresenceResume = true
            live.pendingAmbientReturnPrompt = nil
        } else if live.presenceSensingEnabled {
            live.stepDownReason = .screenLocked
            live.requiresManualPresenceResume = true
        }
        if beginSystemPause(.screenLocked) {
            await suspendAfterPausing()
        } else if !live.isLiveNonEnded {
            mediaHost.stopAudioCapture()
        }
    }

    /// Screen unlock / return to desk: computes elapsed away time & missed reminders (`AwayReturnSummary`),
    /// NEVER auto-resuming mic capture (`L2`).
    @discardableResult
    public func handleScreenUnlocked(at now: Date = .now) -> AwayReturnSummary {
        live.isScreenLocked = false
        live.deskPresence = .present
        live.noPersonSince = nil
        let awayStart = live.lockedAt ?? now
        live.lockedAt = nil
        let catchUp = reminders.recordAwayReturn(awayStartedAt: awayStart, returnedAt: now)
        let needsConfirm = live.requiresManualPresenceResume || live.lifecycle == .paused
        let headline = Self.awayReturnHeadline(missed: catchUp.missedReminders, needsConfirm: needsConfirm)
        let summary = AwayReturnSummary(
            awayStartedAt: awayStart,
            returnedAt: now,
            elapsedSeconds: catchUp.elapsedSeconds,
            missedReminders: catchUp.missedReminders,
            headline: headline,
            requiresManualResume: needsConfirm
        )
        // Surface the banner only when it carries an action (manual resume) or something the user missed;
        // an idle return (nothing captured before the lock, nothing missed) shows nothing.
        live.pendingAwayReturnSummary = (needsConfirm || !catchUp.missedReminders.isEmpty) ? summary : nil
        return summary
    }

    /// Neutral banner headline: a question only when there is a resume decision to make.
    static func awayReturnHeadline(missed: [ReminderItem], needsConfirm: Bool) -> String {
        switch (missed.count, needsConfirm) {
        case (0, false):
            return ""
        case (0, true):
            return CoreL10n.string("屏幕锁定期间已停止聆听。是否继续聆听？")
        case (1, false):
            let time = missed[0].fireAt.formatted(date: .omitted, time: .shortened)
            return CoreL10n.string("\(time) 的提醒「\(missed[0].title)」已错过。")
        case (1, true):
            let time = missed[0].fireAt.formatted(date: .omitted, time: .shortened)
            return CoreL10n.string("\(time) 的提醒「\(missed[0].title)」已错过。是否继续聆听？")
        case (let count, false):
            return CoreL10n.string("离开期间错过 \(count) 条提醒。")
        case (let count, true):
            return CoreL10n.string("离开期间错过 \(count) 条提醒。是否继续聆听？")
        }
    }

    /// Explicit manual confirmation after a safety hard brake (`L2`: `L3` unplug, lock return, critical protection).
    public func confirmResumePresenceAfterHardBrake() async throws {
        guard !live.isTerminating, !live.isScreenLocked, !reminders.isAppLocked, !live.isYieldedForAudioContention,
              live.currentPressure != .critical else {
            throw StoreActionRejection.manualResumeRequired
        }
        if case .battery(let percent?) = hardwareProfile.powerSource, percent < 5 {
            throw StoreActionRejection.manualResumeRequired
        }
        let priorPreLockMode = live.preLockPresenceMode
        let priorStepDownReason = live.stepDownReason
        if live.lifecycle == .paused {
            try await userResumeFromPause()
        }
        let target = priorPreLockMode
            ?? (priorStepDownReason == .headphoneUnplugged ? .continuousAmbient : live.presenceMode)
        live.preLockPresenceMode = nil
        live.requiresManualPresenceResume = false
        live.stepDownReason = nil
        live.pendingAwayReturnSummary = nil
        live.presenceMode = target
        reconcileCameraPresence()
    }

    public func dismissAwayReturnSummary() {
        let wasHardBrakePrompt = live.pendingAwayReturnSummary?.requiresManualResume == true || live.requiresManualPresenceResume
        live.pendingAwayReturnSummary = nil
        if wasHardBrakePrompt {
            // User explicitly declined resuming capture after a hard brake (`L2`):
            // stay cleanly in standby without starting capture and release the locked banner/HUD controls (`A-H4`).
            live.requiresManualPresenceResume = false
            live.preLockPresenceMode = nil
            live.stepDownReason = nil
            live.presenceMode = .standby
            if live.presenceDesired && !live.hardwareCapture.cameraSending {
                live.presenceDesired = false
                live.channelRevision &+= 1
                reconcileCameraPresence()
            }
        }
    }

    // MARK: - Optional Camera Presence Sensing & Soft Away State (`live-session.md` §3)

    /// Enables or disables the user's desk-presence preference (`presenceDesired`, never mutated by tool borrow).
    public func setPresenceSensingEnabled(_ enabled: Bool, deviceUniqueID: String? = nil) throws {
        if let deviceUniqueID {
            live.selectedCameraDeviceID = deviceUniqueID.isEmpty ? nil : deviceUniqueID
        }
        guard enabled else {
            live.presenceDesired = false
            live.channelRevision &+= 1
            live.noPersonSince = nil
            live.faceOrientation = .unknown
            reconcileCameraPresence()
            if !live.isScreenLocked, live.deskPresence.isAway {
                live.deskPresence = .present
                if live.lifecycle == .active, live.turnState == .away {
                    live.setTurnState(live.forceListen ? .forceListen : .listening)
                }
            }
            return
        }

        guard !live.isScreenLocked, !reminders.isAppLocked else {
            throw StoreActionRejection.appLocked
        }
        guard !userDisabledToolChannels.contains(.camera), live.currentPressure != .critical, !isBatteryCritical else {
            throw StoreActionRejection.invalidState
        }

        // D31: keep camera presence sensing mutually exclusive with O5 camera streaming to avoid AVCaptureSession preset contention.
        if live.visionChannel == .camera {
            stopVisionSharing()
        }
        live.presenceDesired = true
        live.channelRevision &+= 1
        if live.canRunCameraPresence(
            cameraChannelEnabled: !userDisabledToolChannels.contains(.camera),
            appLocked: reminders.isAppLocked,
            batteryCritical: isBatteryCritical
        ) {
            do {
                try mediaHost.startCameraPresenceSensing(deviceUniqueID: live.selectedCameraDeviceID)
                live.isCameraPresenceRunning = true
            } catch {
                live.presenceDesired = false
                live.isCameraPresenceRunning = false
                throw error
            }
        }
    }

    /// Acquires a tokenized temporary camera borrow without mutating `presenceDesired` (`CameraBorrowSafe`).
    /// Checks lock, contention, brake, and user channel toggle even when `lifecycle == .idle`.
    public func acquireCameraBorrow(requireActiveSession: Bool = false) -> CameraBorrowLease? {
        if requireActiveSession {
            guard live.lifecycle == .active, !live.liveClosing else { return nil }
        } else {
            guard live.lifecycle != .paused, live.lifecycle != .connecting, !live.liveClosing else { return nil }
        }
        guard !live.isTerminating, !live.isScreenLocked, !reminders.isAppLocked, !live.isYieldedForAudioContention,
              live.pauseReason == nil, !live.requiresManualPresenceResume,
              live.currentPressure != .critical, !isBatteryCritical,
              !userDisabledToolChannels.contains(.camera),
              live.visionChannel != .camera, live.cameraBorrow == nil, !live.isCameraStillRunning else {
            return nil
        }
        let lease = CameraBorrowLease(
            revision: live.channelRevision,
            sessionID: live.liveSessionID,
            epoch: live.currentEpoch
        )
        live.cameraBorrow = lease
        if live.isCameraPresenceRunning || live.hardwareCapture.cameraSending {
            mediaHost.stopCameraPresenceSensing()
        }
        live.isCameraPresenceRunning = false
        return lease
    }

    /// Marks the one-shot still capture active under `lease` after re-checking `channelRevision`, session, epoch, and brakes.
    public func beginCameraStill(with lease: CameraBorrowLease) -> Bool {
        guard isCameraBorrowValid(lease), !live.isCameraStillRunning else { return false }
        live.isCameraStillRunning = true
        return true
    }

    /// Validates that `lease` has not been revoked or superseded by a toggle (ABA), epoch bump, or brake.
    public func isCameraBorrowValid(_ lease: CameraBorrowLease) -> Bool {
        guard live.cameraBorrow == lease,
              !live.isTerminating,
              lease.revision == live.channelRevision,
              lease.sessionID == live.liveSessionID,
              lease.epoch == live.currentEpoch,
              !live.isScreenLocked, !reminders.isAppLocked, !live.isYieldedForAudioContention,
              live.pauseReason == nil, !live.requiresManualPresenceResume,
              live.currentPressure != .critical, !isBatteryCritical,
              !userDisabledToolChannels.contains(.camera),
              live.lifecycle != .paused, live.lifecycle != .connecting, !live.liveClosing else {
            return false
        }
        return true
    }

    /// Releases `lease` if still active and reconciles camera presence from current truth (never a cached `wasDesired`).
    public func releaseCameraBorrow(_ lease: CameraBorrowLease) {
        guard live.cameraBorrow == lease else { return }
        live.cameraBorrow = nil
        live.isCameraStillRunning = false
        reconcileCameraPresence()
    }

    /// Public boundary helper (used by security boundary / lock / termination callers) to cancel tools and camera borrows.
    public func cancelToolsAndCameraBorrow() {
        cancelActiveToolAndRegistry(markCancelled: true)
        revokeCameraBorrow()
    }

    /// Marks the store as terminating before cancelling tools, revoking camera borrows, and stopping presence (`C8`).
    public func beginTermination() {
        live.isTerminating = true
        stopVisionSharing()
        cancelToolsAndCameraBorrow()
        mediaHost.stopCameraPresenceSensing()
        live.isCameraPresenceRunning = false
    }

    /// Synchronously revokes any active camera borrow, cancels in-flight still capture, and reconciles presence.
    func revokeCameraBorrow() {
        live.cameraBorrow = nil
        live.isCameraStillRunning = false
        mediaHost.cancelCameraStillCapture()
        reconcileCameraPresence()
    }

    /// Reconciles `isCameraPresenceRunning` against `LiveSessionGate.tla` `CanRunPresence`.
    func reconcileCameraPresence() {
        let shouldRun = live.canRunCameraPresence(
            cameraChannelEnabled: !userDisabledToolChannels.contains(.camera),
            appLocked: reminders.isAppLocked,
            batteryCritical: isBatteryCritical
        )
        if shouldRun {
            guard !live.isCameraPresenceRunning else { return }
            if (try? mediaHost.startCameraPresenceSensing(deviceUniqueID: live.selectedCameraDeviceID)) != nil {
                live.isCameraPresenceRunning = true
            }
        } else {
            if live.isCameraPresenceRunning || (live.hardwareCapture.cameraSending && !live.isCameraStillRunning) {
                mediaHost.stopCameraPresenceSensing()
            }
            live.isCameraPresenceRunning = false
        }
    }

    /// Selects a specific camera unique ID (`nil` or empty = follow system default) for presence sensing.
    public func selectCameraDevice(_ deviceUniqueID: String?) throws {
        let normalized = deviceUniqueID.flatMap { $0.isEmpty ? nil : $0 }
        guard live.selectedCameraDeviceID != normalized else { return }
        live.selectedCameraDeviceID = normalized
        if live.canRunCameraPresence(
            cameraChannelEnabled: !userDisabledToolChannels.contains(.camera),
            appLocked: reminders.isAppLocked,
            batteryCritical: isBatteryCritical
        ) {
            mediaHost.stopCameraPresenceSensing()
            live.isCameraPresenceRunning = false
            try mediaHost.startCameraPresenceSensing(deviceUniqueID: normalized)
            live.isCameraPresenceRunning = true
        }
    }

    /// Processes a local Vision desk-presence observation (`AVCaptureSession` + `Vision`, RAM-only).
    /// Enters soft `.away(since:)` after debounce; auto-resumes on return (NOT an `L2` hard brake)
    /// and surfaces a summary ONLY when reminders were missed while away.
    public func applyDeskPresenceObservation(_ observation: DeskPresenceObservation) {
        guard !live.isScreenLocked, !reminders.isAppLocked else { return }
        live.faceOrientation = observation.faceOrientation

        if observation.personDetected {
            live.noPersonSince = nil
            if case .away(let awayStart) = live.deskPresence {
                live.deskPresence = .present
                if live.lifecycle == .active, live.turnState == .away {
                    live.setTurnState(live.forceListen ? .forceListen : .listening)
                }
                let catchUp = reminders.recordAwayReturn(awayStartedAt: awayStart, returnedAt: observation.observedAt)
                if !catchUp.missedReminders.isEmpty {
                    let headline = Self.awayReturnHeadline(missed: catchUp.missedReminders, needsConfirm: false)
                    live.pendingAwayReturnSummary = AwayReturnSummary(
                        awayStartedAt: awayStart,
                        returnedAt: observation.observedAt,
                        elapsedSeconds: catchUp.elapsedSeconds,
                        missedReminders: catchUp.missedReminders,
                        headline: headline,
                        requiresManualResume: false
                    )
                }
            }
            return
        }

        let missingSince = live.noPersonSince ?? observation.observedAt
        live.noPersonSince = missingSince
        guard !live.deskPresence.isAway else { return }
        if observation.observedAt.timeIntervalSince(missingSince) >= max(0, live.awayDebounceSeconds) {
            live.deskPresence = .away(since: missingSince)
            live.clearConversationClock()
            if live.lifecycle == .active,
               live.turnState != .preparing,
               live.turnState != .paused,
               live.turnState != .restarting {
                live.setTurnState(.away)
            }
        }
    }

    /// `I8` App Lock toggle: locking immediately stops active capture, cancels in-flight turn generation,
    /// and gates reminder notification deep-links (kept distinct from OS screen lock);
    /// unlocking NEVER auto-resumes capture (`L2`) and does not clear an active OS screen lock.
    public func setAppLocked(_ locked: Bool, at now: Date = .now) async {
        reminders.isAppLocked = locked
        live.isAppLocked = locked
        if locked {
            cancelPushToTalk()
            pendingFirstRequest = nil
            cancelActiveToolAndRegistry(markCancelled: true)
            revokeCameraBorrow()
            if live.presenceMode == .continuousAmbient {
                if live.preLockPresenceMode == nil { live.preLockPresenceMode = .continuousAmbient }
                live.stepDownReason = .screenLocked
                live.requiresManualPresenceResume = true
                live.pendingAmbientReturnPrompt = nil
            }
            if beginSystemPause(.screenLocked) {
                await suspendAfterPausing()
            } else if !live.isLiveNonEnded {
                mediaHost.stopAudioCapture()
            }
            await cancelTurnGeneration()
        }
        _ = now
    }

    /// Evaluates whether the idle model auto-unload timer should fire.
    /// Returns `false` while plugged in and in `.continuousAmbient`.
    public func shouldAutoUnloadIdleModel(idleSeconds: Int, powerSource: DevicePowerSource? = nil) -> Bool {
        live.shouldAutoUnloadIdleModel(
            idleSeconds: idleSeconds,
            powerSource: powerSource ?? hardwareProfile.powerSource,
            isGeneratingTurn: conversation.isGeneratingTurn
        )
    }
}
