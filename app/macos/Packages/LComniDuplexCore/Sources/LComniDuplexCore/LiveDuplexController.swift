import Foundation
import Observation

@MainActor
@Observable
public final class LiveDuplexController {
    typealias PlaybackPosition = (unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64)

    struct DirectUnit {
        let id = UUID()
        let imageJPEG: Data?
        let maxSliceNums: Int
        let userText: String?
        let label: String
        let transcriptText: String
        let snapshotAsset: MediaAssetRef?
        var requestingVisionTier = false
        /// When `true` on a `pairsStillWithAudio` runtime while muted (`!micOn && !forceListen`),
        /// the staged frame advances via one synthetic silent 16 kHz unit instead of waiting for speech.
        var advanceWhileMuted = false
        /// Desired reply mode locked when this explicit input is submitted (`LiveSessionGate.tla`).
        var desiredOutputMode: LiveOutputMode?
        /// When `true`, sends `hostEvent` instead of `userText` via 5-track `input_event`.
        var isHostEvent = false
        /// Whether the corresponding `.userNote` entry was already appended to the live timeline.
        var loggedToTranscript = false

        init(
            imageJPEG: Data?,
            maxSliceNums: Int,
            userText: String?,
            label: String = "",
            transcriptText: String = "",
            snapshotAsset: MediaAssetRef? = nil,
            requestingVisionTier: Bool = false,
            advanceWhileMuted: Bool = false,
            desiredOutputMode: LiveOutputMode? = nil,
            isHostEvent: Bool = false,
            loggedToTranscript: Bool = false
        ) {
            self.imageJPEG = imageJPEG
            self.maxSliceNums = maxSliceNums
            self.userText = userText
            self.label = label
            self.transcriptText = transcriptText
            self.snapshotAsset = snapshotAsset
            self.requestingVisionTier = requestingVisionTier
            self.advanceWhileMuted = advanceWhileMuted
            self.desiredOutputMode = desiredOutputMode
            self.isHostEvent = isHostEvent
            self.loggedToTranscript = loggedToTranscript
        }
    }

    public internal(set) var lifecycle: LiveLifecycle = .idle
    public internal(set) var turnState: LiveTurnState = .preparing
    public internal(set) var micOn: Bool = true
    internal var pushToListenEnabled = false
    /// The 倾听方式 preference presets calls only: a 持续倾听 session always listens.
    public var usesPushToListen: Bool {
        pushToListenEnabled && !(isLiveNonEnded && liveSessionKind == .ambientListening)
    }
    public internal(set) var visionChannel: LiveVisionChannel = .off
    public internal(set) var forceListen: Bool = false
    public internal(set) var pauseReason: LivePauseReason?
    public internal(set) var currentPressure: PressureLevel = .nominal
    public internal(set) var visionState: VisionRuntimeState?
    var currentVisionFrame: VisionFrameStatus?

    // 3-Tier All-Day Presence, Proactivity, Ambient Retention & Tiered Interruption Stepping
    public internal(set) var presenceMode: PresenceMode = .standby
    public var proactivityLevel: ProactivityLevel = .quietObserver
    /// User preference for optional camera presence sensing (`LiveSessionGate.tla` `presenceDesired`, never mutated by tool borrow).
    public internal(set) var presenceDesired: Bool = false
    /// Alias matching `presenceDesired` (remains true during a temporary one-shot camera borrow).
    public internal(set) var presenceSensingEnabled: Bool {
        get { presenceDesired }
        set { presenceDesired = newValue }
    }
    /// Whether the local Vision camera presence sensor is currently running (`cameraPresenceRunning`).
    public internal(set) var isCameraPresenceRunning: Bool = false
    /// Monotonic revision incremented on camera channel or presence preference toggles (prevents ABA).
    public internal(set) var channelRevision: UInt64 = 0
    /// Active temporary one-shot camera lease (`nil` when no tool/action is borrowing the camera).
    public internal(set) var cameraBorrow: CameraBorrowLease?
    public var isCameraBorrowed: Bool { cameraBorrow != nil }
    /// Whether a one-shot camera still capture is currently running under `cameraBorrow`.
    public internal(set) var isCameraStillRunning: Bool = false
    /// Set to `true` once app termination begins so revoking a borrow or closing a session never reopens capture (`C8`).
    public internal(set) var isTerminating: Bool = false
    /// Selected camera unique ID (`nil` = system default camera).
    public internal(set) var selectedCameraDeviceID: String?
    /// Soft desk-presence state (`present` / `away(since:)`); auto-resumes without manual confirmation (`L2`).
    public internal(set) var deskPresence: DeskPresenceState = .present
    /// Latest local Vision face orientation cue (used as addressing cue, never sole `I13` proof).
    public internal(set) var faceOrientation: FaceOrientationCue = .unknown
    /// How long no person must be seen before entering soft `离开桌前` state. **[待实测]**
    public var awayDebounceSeconds: TimeInterval = 20
    @ObservationIgnored var noPersonSince: Date?
    public internal(set) var liveSessionKind: LiveSessionKind = .focusedCall
    public var audioRetention: AudioRetentionPolicy = .defaultPolicy
    public var autoBargeInEnabled: Bool = true
    public var autoBargeInThreshold: Double = 0.045
    public var idleAutoUnloadPolicy: IdleAutoUnloadPolicy = .defaultPolicy
    public internal(set) var pushToTalk = PushToTalkState()
    public internal(set) var isYieldedForAudioContention: Bool = false
    public internal(set) var audioContentionSource: String?
    public internal(set) var isScreenLocked: Bool = false
    public internal(set) var isAppLocked: Bool = false
    public internal(set) var lockedAt: Date?
    public internal(set) var steppedDownFromMode: PresenceMode?
    public internal(set) var stepDownReason: PresenceStepDownReason?
    public internal(set) var requiresManualPresenceResume: Bool = false
    public internal(set) var pendingAmbientReturnPrompt: AmbientReturnPrompt?
    public internal(set) var pendingAwayReturnSummary: AwayReturnSummary?
    /// Preferred mode after external call/meeting audio contention ends (`D31`: `.standby`, since `.wake` is unimplemented).
    public var postContentionTargetMode: PresenceMode = .standby

    public internal(set) var hardwareCapture = HardwareCaptureTruth()
    public internal(set) var outputRoute: AudioOutputRoute = .privateHeadphones
    public internal(set) var elapsedSeconds: Int = 0
    /// D31: no 10-minute silent auto-pause by default (`nil` disables).
    public var idleTimeoutSeconds: Int? = nil
    public var customSystemPrompt: String = ""
    public internal(set) var idleCountdownSeconds: Int?

    /// Seconds left in the visible conversation-active window (`conversationActiveUntil` in the spec), counted on
    /// the one-second live tick. While it runs a follow-up needs no addressing, and ambient surfaces show 对话中.
    public internal(set) var conversationActiveSecondsRemaining: Int?
    /// Window length after an exchange. Tuning value **[待实测]**.
    public var conversationActiveWindowSeconds = 30
    /// How long 正在想… may wait for the model to start before quietly returning to 聆听中. **[待实测]**
    public var thinkingTimeoutSeconds = 8
    @ObservationIgnored var thinkingSecondsRemaining: Int?

    public var isConversationActive: Bool { conversationActiveSecondsRemaining != nil }

    /// A reply is expected after the user speaks in a focused call (the user started it to talk) or inside the
    /// ambient conversation-active window; otherwise ambient speech may be meant for someone else.
    var expectsReply: Bool { liveSessionKind == .focusedCall || isConversationActive }

    @ObservationIgnored public internal(set) var nextCreditSeq: UInt64?
    public var hasInputCredit: Bool { nextCreditSeq != nil }
    @ObservationIgnored public internal(set) var currentEpoch: UInt64 = 0
    @ObservationIgnored public internal(set) var lastPlaybackAck: (unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64)?

    public private(set) var hasPendingPairedStillFrame = false
    /// Locked reply modality for the currently open/pending reply (`LiveSessionGate.tla` `replyMode`).
    public internal(set) var activeReplyMode: LiveOutputMode?
    /// Currently executing single-in-flight live tool call record (`nil` when idle).
    public internal(set) var activeToolCallRecord: LiveToolCallRecord?
    /// Observable projection of whether `releasedTurn` is actively waiting or generating.
    public private(set) var isAwaitingOrGeneratingReleasedTurn = false
    /// Observable projection of whether any explicit live input or tool closure is waiting to be pushed.
    public private(set) var hasPendingLiveWork = false
    /// Bounded silent post-event wake window (`>= 3` units per S1A-bis `#9.1` / `#10.2`).
    public var postEventWaitBudget: Int = ReleasedTurn.defaultPostEventWaitBudget
    /// Effective bounded post-event wake window (always at least 3 units).
    public var effectivePostEventWaitBudget: Int { max(3, postEventWaitBudget) }
    /// Timeout for a single in-flight live tool execution before closing with cancellation (`resumeMode` preserved).
    public var toolTimeoutSeconds: TimeInterval = 30
    /// ID of the currently open (streaming) assistant reply in the active live session.
    /// Cleared on `.listenWithTail`, `.listen`, pause, interrupt, close, or any non-model entry.
    public internal(set) var activeModelEntryID: UUID?
    /// ID of the latest assistant reply whose playback has not yet finished draining (`playbackEnd != nil`),
    /// so interrupting during tail audio playback still marks that reply as interrupted.
    @ObservationIgnored var unconfirmedModelEntryID: UUID?
    @ObservationIgnored var pendingDirectUnit: DirectUnit? {
        didSet {
            let hasStill = pendingDirectUnit?.imageJPEG != nil && pendingDirectUnit?.userText == nil
            if hasPendingPairedStillFrame != hasStill { hasPendingPairedStillFrame = hasStill }
            refreshPendingLiveWork()
        }
    }
    struct CapturedUnit {
        let pcm: Data
        var image: Data?
        let frameRevision: UInt64? // Manual attachments do not belong to a continuous source.
        let metadata: CapturedAudioMetadata?
        let enqueuedMonotonicNs: UInt64
        /// `true` when captured during Push-to-Talk (or flushed from PTT release); exempt from `startup_mic_units_seen`.
        let isPushToTalk: Bool

        init(
            pcm: Data,
            image: Data?,
            frameRevision: UInt64?,
            metadata: CapturedAudioMetadata? = nil,
            enqueuedMonotonicNs: UInt64 = DuplexMonotonicClock.nowNanoseconds(),
            isPushToTalk: Bool = false
        ) {
            self.pcm = pcm
            self.image = image
            self.frameRevision = frameRevision
            self.metadata = metadata
            self.enqueuedMonotonicNs = enqueuedMonotonicNs
            self.isPushToTalk = isPushToTalk
        }
    }
    // One second per interval. Stop explicitly rather than overwrite a correction during replay.
    static let maxBufferedUnits = 8
    public private(set) var inputDelayed = false
    @ObservationIgnored var captured: [CapturedUnit] = [] {
        didSet {
            let delayed = captured.count >= 2
            if inputDelayed != delayed { inputDelayed = delayed }
            refreshPendingLiveWork()
        }
    }
    @ObservationIgnored var overlapTicks = 0
    @ObservationIgnored var controlWaiters: [CheckedContinuation<Void, Never>] = []
    /// Single-unit submission waiters keyed by `DirectUnit.id` so callers wait at most for that unit's push (`M1`).
    @ObservationIgnored var directUnitWaiters: [UUID: [CheckedContinuation<Void, any Error>]] = [:]
    @ObservationIgnored var directUnitTrackedIDs: Set<UUID> = []
    @ObservationIgnored var directUnitFailures: [UUID: any Error] = [:]
    @ObservationIgnored var inFlightDirectUnitID: UUID?
    @ObservationIgnored var pendingImageJPEG: Data?
    @ObservationIgnored var frameRevision: UInt64 = 0
    @ObservationIgnored var lastConsumedCredit: UInt64?
    @ObservationIgnored var startTask: Task<Void, any Error>?
    @ObservationIgnored var inputTask: Task<Void, any Error>?
    @ObservationIgnored var playbackAckTask: Task<Void, Never>?
    @ObservationIgnored var textAckTask: Task<Void, Never>?
    @ObservationIgnored var elapsedTimerTask: Task<Void, Never>?
    @ObservationIgnored var forceListenClearTask: Task<Void, Never>?
    @ObservationIgnored var pendingPlaybackAcks: [PlaybackPosition] = []
    @ObservationIgnored var pendingTextAcks: [(unitSeq: UInt64, epoch: UInt64)] = []
    @ObservationIgnored var latestPlayedPosition: PlaybackPosition?
    @ObservationIgnored var unitTickets: [UInt64: EngineTicket] = [:]
    @ObservationIgnored var liveSessionID: String?
    @ObservationIgnored var playbackControlInProgress = false
    public internal(set) var isInterrupting = false
    public internal(set) var needsContextReminder = false
    @ObservationIgnored var pendingPreemptionCount = 0
    var hasPendingPreemption: Bool { pendingPreemptionCount > 0 }
    /// Non-preempting drain counter (e.g. `setForceListen(false)`): blocks starting a new `inputTask` or
    /// next `while` iteration without aborting or dropping the currently executing submission (`#90.2`).
    @ObservationIgnored var pendingInputDrainCount = 0
    var hasPendingInputDrain: Bool { pendingInputDrainCount > 0 }
    @ObservationIgnored var liveClosing = false
    @ObservationIgnored var isSuspending = false
    @ObservationIgnored var isResuming = false
    @ObservationIgnored var userSpeechHoldTicks = 0
    @ObservationIgnored var idleSilentSeconds = 0
    @ObservationIgnored var pauseStartedElapsed: Int?
    @ObservationIgnored var micMutedBeforePushToTalk: Bool?
    @ObservationIgnored var micMutedBeforePushToListen: Bool?
    @ObservationIgnored var capturedDuringHold = false
    // A released turn can still need model time. Never infer that permission from mute or UI state.
    enum ReleasedTurn: Equatable {
        case waiting(Int), speaking(Int), waitingTool, draining
        static let defaultPostEventWaitBudget = 4
        static let waitingForSpeech = Self.waiting(8)
        static let startedSpeaking = Self.speaking(60)
    }
    enum PushState: Equatable {
        case idle, scheduled, awaitingRuntime, loopCheck
    }
    struct InFlightUnit: Equatable {
        let sessionID: String?
        let epoch: UInt64
        let seq: UInt64
        let mode: LiveOutputMode
        let wasToolResponse: Bool
        let forcedListen: Bool
    }
    struct PendingToolResponse {
        let callID: String
        let sessionID: String
        let epoch: UInt64
        let payloadJSON: String
        let isCancellation: Bool
        let imageJPEG: Data?
        let resumeMode: LiveOutputMode
    }
    struct ActiveToolExecution {
        enum State { case running, done }
        let entryID: UUID
        let callID: String
        let name: String
        let sessionID: String
        let originUnit: UInt64
        let originEpoch: UInt64
        let resumeMode: LiveOutputMode
        var state: State
        var task: Task<Void, Never>?
        var timeoutTask: Task<Void, Never>?
        var record: LiveToolCallRecord
    }
    enum InputOrigin {
        case toolResponse(PendingToolResponse)
        case directUnit(DirectUnit)
        case continuousMicAudio(CapturedUnit)
        case heldPushToTalkAudio(CapturedUnit)
        case mutedStill(DirectUnit)
        case cancelOnly
        case syntheticReplyTick(isRapidText: Bool)

        var isContinuousMicAudio: Bool {
            if case .continuousMicAudio = self { return true }
            return false
        }

        var isCapturedAudio: Bool {
            switch self {
            case .continuousMicAudio, .heldPushToTalkAudio: true
            default: false
            }
        }

        var isExplicit: Bool {
            if case .syntheticReplyTick = self { return false }
            return true
        }

        var directUnitID: UUID? {
            switch self {
            case .directUnit(let unit), .mutedStill(let unit): unit.id
            default: nil
            }
        }
    }
    struct InFlightSubmission {
        let sessionID: String?
        let epoch: UInt64
        let seq: UInt64
        let previousConsumedCredit: UInt64?
        let origin: InputOrigin
        let unitMode: LiveOutputMode
        let cancelIDsToCommit: [String]
        let needsTimestampAnchor: Bool
        let wakingFromDormant: Bool
        let suppressSpeech: Bool
        let skipStartupForceListen: Bool
        let previousReleasedTurn: ReleasedTurn?
        let previousActiveReplyMode: LiveOutputMode?
        var directUnitLoggedToTranscript: Bool
    }
    @ObservationIgnored var releasedTurn: ReleasedTurn? {
        didSet {
            let active: Bool = switch releasedTurn {
            case .waiting, .speaking: true
            case .waitingTool, .draining, nil: false
            }
            if isAwaitingOrGeneratingReleasedTurn != active {
                isAwaitingOrGeneratingReleasedTurn = active
            }
        }
    }
    @ObservationIgnored var pushState: PushState = .idle
    @ObservationIgnored var pendingClockTick = false
    @ObservationIgnored var inFlightUnit: InFlightUnit?
    public internal(set) var startedWithMicrophone = true
    @ObservationIgnored var dormantMarkCount: UInt64 = 0
    @ObservationIgnored var wasDormantSinceLastPush = false {
        didSet {
            if wasDormantSinceLastPush { dormantMarkCount &+= 1 }
        }
    }
    /// Tool call IDs already accepted by `runtime.pushInputEvent` in `epoch` awaiting `pushAudioUnit` consumption (`H2`).
    @ObservationIgnored var stagedToolCallIDsInRuntime: (epoch: UInt64, ids: Set<String>) = (0, [])
    /// Epoch in which a `timestampAnchor` `input_event` is already staged in `runtime` awaiting `pushAudioUnit`.
    @ObservationIgnored var stagedTimestampAnchorEpoch: UInt64?
    /// Only the first real microphone unit after an accepted overlap cut gets the interruption context.
    @ObservationIgnored var pendingBargeInEpoch: UInt64?
    /// `DirectUnit.id` whose text `input_event` is already staged in `runtime` awaiting `pushAudioUnit`.
    @ObservationIgnored var stagedDirectUnitInEpoch: (epoch: UInt64, id: UUID)?
    @ObservationIgnored var activeToolExecution: ActiveToolExecution?
    @ObservationIgnored var pendingToolResponses: [PendingToolResponse] = [] {
        didSet { refreshPendingLiveWork() }
    }
    /// Surviving tool call IDs from `replay()` needing one `{"status":"cancelled"}` closure under the new epoch.
    @ObservationIgnored var pendingCancelToolCallIDs: [String] = [] {
        didSet { refreshPendingLiveWork() }
    }
    @ObservationIgnored var closedToolCallIDs: Set<String> = []
    @ObservationIgnored var cancelledToolCallIDs: Set<String> = []
    @ObservationIgnored var erasedToolCallIDs: Set<String> = []
    @ObservationIgnored var playbackEnd: PlaybackPosition?
    @ObservationIgnored var micMutedBeforeContention: Bool?
    @ObservationIgnored var preLockPresenceMode: PresenceMode?

    private func refreshPendingLiveWork() {
        let pending = pendingDirectUnit != nil || !captured.isEmpty
            || !pendingToolResponses.isEmpty || !pendingCancelToolCallIDs.isEmpty
        if hasPendingLiveWork != pending { hasPendingLiveWork = pending }
    }

    public init(hardwareCapture: HardwareCaptureTruth, outputRoute: AudioOutputRoute) {
        self.hardwareCapture = hardwareCapture
        self.outputRoute = outputRoute
    }

    isolated deinit {
        elapsedTimerTask?.cancel()
    }

    /// Authoritative `L1` capture truth across focused live calls, continuous ambient presence, and Push-to-Talk.
    public var isActivelyCapturing: Bool {
        if isLiveNonEnded {
            return lifecycle == .active && turnState.allowsCapture && hardwareCapture.isAnyCapturing
        }
        if isScreenLocked || isAppLocked || isYieldedForAudioContention || requiresManualPresenceResume {
            return false
        }
        // L1: one-shot screen capture (e.g. from a tool or composer action) is real hardware capture even when idle.
        if hardwareCapture.screenSending {
            return true
        }
        if pushToTalk.isActive {
            return hardwareCapture.micCapturing || ((isCameraPresenceRunning || isCameraStillRunning) && hardwareCapture.cameraSending)
        }
        if presenceMode == .continuousAmbient {
            return hardwareCapture.isAnyCapturing
        }
        // L1: camera presence sensing or one-shot capture is real hardware capture in any presence mode.
        if (isCameraPresenceRunning || isCameraStillRunning || presenceDesired) && hardwareCapture.cameraSending {
            return true
        }
        return false
    }

    /// Mirrors `LiveSessionGate.tla` `CanRunPresence` (checks `~isScreenLocked && !appLocked` even when `.idle`).
    func canRunCameraPresence(cameraChannelEnabled: Bool, appLocked: Bool, batteryCritical: Bool = false) -> Bool {
        let braked = (isLiveNonEnded && lifecycle == .paused) || pauseReason != nil
            || requiresManualPresenceResume || currentPressure == .critical || batteryCritical
        return !isTerminating
            && presenceDesired
            && cameraChannelEnabled
            && cameraBorrow == nil
            && !isCameraStillRunning
            && !braked
            && !isYieldedForAudioContention
            && !isScreenLocked
            && !appLocked
            && visionChannel != .camera
    }

    /// Continuous ambient mode disables the 10-minute silence auto-pause threshold.
    public var shouldSuppressIdleSilencePause: Bool {
        presenceMode == .continuousAmbient || liveSessionKind == .ambientListening
    }

    /// Whether raw audio for the current live session writes to disk.
    /// D31 unified session: both focused and ambient-started ordinary sessions honor `audioRetention`;
    /// `I5` temporary chats remain frozen/bypassed in code.
    public func effectiveAudioWritesToDisk(isTemporary: Bool) -> Bool {
        !isTemporary && audioRetention.retainsAnyTrack
    }

    /// Evaluates whether idle model auto-unload should fire after `idleSeconds`.
    /// Plugged-in `.continuousAmbient` never triggers the 30-minute idle unload.
    public func shouldAutoUnloadIdleModel(
        idleSeconds: Int,
        powerSource: DevicePowerSource,
        isGeneratingTurn: Bool
    ) -> Bool {
        guard idleAutoUnloadPolicy.enabled, idleAutoUnloadPolicy.minutes > 0 else { return false }
        guard !isLiveNonEnded, !isGeneratingTurn, !pushToTalk.isActive else { return false }
        if presenceMode == .continuousAmbient {
            switch powerSource {
            case .acPower, .unknown:
                return false
            case .battery:
                break
            }
        }
        let (threshold, overflow) = idleAutoUnloadPolicy.minutes.multipliedReportingOverflow(by: 60)
        return idleSeconds >= (overflow ? Int.max : threshold)
    }

    public var isLiveNonEnded: Bool {
        switch lifecycle {
        case .connecting, .active, .paused: true
        case .idle, .ended: false
        }
    }

    public var qualityTier: LiveQualityTier {
        if lifecycle == .paused, pauseReason == .thermalCritical || pauseReason == .lowBattery { return .suspended }
        guard let visionState else { return .normal }
        return switch visionState.effectiveTier {
        case .audioOnly: .audioOnly
        case .throttled: .throttled
        case .full: .normal
        }
    }

    public var l1VisionStatus: L1VisionStatus? {
        let preview = visionChannel != .off
        guard visionState != nil || preview else { return nil }
        return L1VisionStatus(
            isPreviewActive: preview,
            isSessionActive: lifecycle == .active,
            vision: visionState ?? VisionRuntimeState(visionLoaded: false, effectiveTier: .audioOnly, effectiveStride: 1),
            frameStatus: currentVisionFrame
        )
    }

    func setTurnState(_ next: LiveTurnState) {
        guard turnState != next else { return }
        if next != .thinking { thinkingSecondsRemaining = nil }
        turnState = next
    }

    /// The user stopped speaking (voice level fell, or push-to-listen / push-to-talk released).
    func userFinishedSpeaking(forceExpectReply: Bool = false) {
        guard (expectsReply || forceExpectReply), thinkingTimeoutSeconds > 0 else {
            setTurnState(.listening)
            return
        }
        setTurnState(.thinking)
        thinkingSecondsRemaining = thinkingTimeoutSeconds
    }

    /// Opens or refreshes the conversation-active window after the model speaks or the user follows up inside it.
    func refreshConversationWindow() {
        guard conversationActiveWindowSeconds > 0 else { return }
        conversationActiveSecondsRemaining = conversationActiveWindowSeconds
    }

    /// One-second tick while the session is active: expires 正在想… and the conversation-active window.
    func advanceConversationClock() {
        if let remaining = thinkingSecondsRemaining {
            if remaining <= 1 {
                thinkingSecondsRemaining = nil
                if turnState == .thinking { setTurnState(.listening) }
            } else {
                thinkingSecondsRemaining = remaining - 1
            }
        }
        if let remaining = conversationActiveSecondsRemaining {
            conversationActiveSecondsRemaining = remaining <= 1 ? nil : remaining - 1
        }
    }

    func clearConversationClock() {
        thinkingSecondsRemaining = nil
        conversationActiveSecondsRemaining = nil
        if turnState == .thinking { setTurnState(.listening) }
    }

    public func keepLiveSessionAlive() {
        idleSilentSeconds = 0
        idleCountdownSeconds = nil
    }

    func completeDirectUnit(_ id: UUID, result: Result<Void, any Error> = .success(())) {
        if let waiters = directUnitWaiters.removeValue(forKey: id) {
            for waiter in waiters { waiter.resume(with: result) }
            directUnitFailures.removeValue(forKey: id)
            return
        }
        if case .failure(let error) = result, directUnitTrackedIDs.contains(id) {
            directUnitFailures[id] = error
        }
    }

    func resolveAllDirectUnitWaiters(keeping idToKeep: UUID? = nil) {
        let keys = directUnitWaiters.keys.filter { $0 != idToKeep }
        for key in keys {
            if let waiters = directUnitWaiters.removeValue(forKey: key) {
                for waiter in waiters { waiter.resume(returning: ()) }
            }
        }
    }

    func resetPipeline(epoch: UInt64, clearConversationWindow: Bool = true, preservingDirectUnitID: UUID? = nil) {
        currentEpoch = epoch
        nextCreditSeq = nil
        lastConsumedCredit = nil
        pendingDirectUnit = nil
        if clearConversationWindow {
            captured.removeAll(keepingCapacity: true)
            capturedDuringHold = false
        }
        releasedTurn = nil
        activeReplyMode = nil
        pendingClockTick = false
        inFlightUnit = nil
        pendingToolResponses.removeAll()
        pendingTextAcks.removeAll()
        stagedToolCallIDsInRuntime = (0, [])
        stagedTimestampAnchorEpoch = nil
        pendingBargeInEpoch = nil
        stagedDirectUnitInEpoch = nil
        inFlightDirectUnitID = nil
        playbackEnd = nil
        activeModelEntryID = nil
        unconfirmedModelEntryID = nil
        overlapTicks = 0
        pendingImageJPEG = nil
        currentVisionFrame = nil
        pendingPlaybackAcks.removeAll()
        latestPlayedPosition = nil
        lastPlaybackAck = nil
        unitTickets.removeAll(keepingCapacity: true)
        userSpeechHoldTicks = 0
        idleSilentSeconds = 0
        idleCountdownSeconds = nil
        thinkingSecondsRemaining = nil
        if clearConversationWindow {
            conversationActiveSecondsRemaining = nil
        }
        resolveAllDirectUnitWaiters(keeping: preservingDirectUnitID)
    }

    func isLater(_ position: PlaybackPosition, than previous: PlaybackPosition) -> Bool {
        position.epoch > previous.epoch || (position.epoch == previous.epoch &&
            (position.unitSeq > previous.unitSeq || (position.unitSeq == previous.unitSeq && position.playedFrames > previous.playedFrames)))
    }

    func recordPlaybackAck(_ position: PlaybackPosition) {
        guard isLiveNonEnded, position.epoch == currentEpoch else { return }
        if let lastPlaybackAck, !isLater(position, than: lastPlaybackAck) { return }
        lastPlaybackAck = position
        if let playbackEnd, !isLater(playbackEnd, than: position) {
            self.playbackEnd = nil
            if activeModelEntryID == nil { unconfirmedModelEntryID = nil }
            finishReleasedTurnIfDrained()
        }
    }

    func finishReleasedTurnIfDrained() {
        guard releasedTurn == .draining, playbackEnd == nil, hasInputCredit else { return }
        releasedTurn = nil
        if !micOn, activeReplyMode == nil, activeToolExecution == nil {
            wasDormantSinceLastPush = true
        }
        if turnState == .responding { setTurnState(.listening) }
    }

    func updateTurnStateFromWaveSample(_ sample: WaveLevelSample) {
        guard lifecycle == .active, !liveClosing,
              turnState != .forceListen, turnState != .preparing, turnState != .restarting,
              turnState != .away, turnState != .writing else { return }
        let userTalking = micOn && hardwareCapture.micCapturing && sample.you > 0.045
        let modelTalking = sample.model > 0.03
        if userTalking {
            userSpeechHoldTicks = 6
            keepLiveSessionAlive()
        } else if userSpeechHoldTicks > 0 {
            userSpeechHoldTicks -= 1
        }
        let userActive = userSpeechHoldTicks > 0
        if userActive {
            if isConversationActive { refreshConversationWindow() }
            if (turnState == .responding || turnState == .overlap) && (modelTalking || sample.overlap) {
                setTurnState(.overlap)
            } else if turnState == .listening || turnState == .userSpeaking || turnState == .thinking {
                setTurnState(.userSpeaking)
            }
        } else {
            if turnState == .userSpeaking {
                userFinishedSpeaking()
            } else if turnState == .overlap {
                setTurnState(modelTalking ? .responding : .listening)
            }
        }
    }
}
