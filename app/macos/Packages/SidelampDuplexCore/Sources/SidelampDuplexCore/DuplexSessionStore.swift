import Foundation
import Observation

public enum StoreActionRejection: LocalizedError, Sendable, Equatable {
    case liveSessionBlocksGlobalSwitch // L4
    case waitingForHelperReap          // Quarantined recovery gate
    case manualResumeRequired          // L2
    case capabilityUnavailable(RuntimeCapability)
    case insufficientMemory(MemoryFitLevel)
    case cannotDeleteAmbientStream     // I9: pinned Today / Ambient Stream cannot be deleted as a topic chat
    case temporaryConversationForbidsReminders // I5: temporary chat cannot create reminders
    case appLocked                     // I8: action blocked while app privacy lock is active
    case textTooLong(maxBytes: Int)    // M5: unified UTF-8 byte cap for direct user text
    case invalidState

    public var errorDescription: String? {
        switch self {
        case .liveSessionBlocksGlobalSwitch:
            CoreL10n.string("正在实时通话中，请先结束后再切换设置或模型。")
        case .waitingForHelperReap:
            CoreL10n.string("后台服务正在重置，请稍候再试。")
        case .manualResumeRequired:
            CoreL10n.string("实时通话已暂停，请由你手动点击继续。")
        case .capabilityUnavailable(let capability):
            switch capability {
            case .liveVoice: CoreL10n.string("当前模型不支持实时语音通话。")
            case .visionStillFrame, .screenSharing, .turnBasedVisionDocs: CoreL10n.string("当前模型不支持看图或屏幕识别。")
            case .voiceCloning: CoreL10n.string("当前模型不支持更换音色。")
            case .duplexTextInject: CoreL10n.string("当前会话暂不支持插入文字。")
            case .turnBasedText: CoreL10n.string("当前模型不支持文字对话。")
            default: CoreL10n.string("当前模型暂不支持这项功能。")
            }
        case .insufficientMemory(let level):
            level == .contextTooLong
                ? CoreL10n.string("对话记忆范围过长，请调小后再试。")
                : CoreL10n.string("当前设备可用内存不足，无法加载该模型。")
        case .cannotDeleteAmbientStream:
            CoreL10n.string("「今日」不可删除，你可以选择清空或清理旧记录。")
        case .temporaryConversationForbidsReminders:
            CoreL10n.string("临时对话不能创建提醒，以保证不留痕。")
        case .appLocked:
            CoreL10n.string("应用已锁定，请先解锁后再继续。")
        case .textTooLong(let maxBytes):
            CoreL10n.string("输入文字过长，请精简到 \(maxBytes) 字节以内后再发送。")
        case .invalidState:
            CoreL10n.string("当前状态暂时无法执行这项操作，请稍后重试。")
        }
    }
}

/// Core macOS full-duplex session & invariant store (UI-free, engine-agnostic).
/// Coordinates `ModelSlotController`, `LiveDuplexController`, `ConversationTimelineStore`, and `TelemetryStore`.
@MainActor
@Observable
public final class DuplexSessionStore {
    public static let defaultUndoDeletionDelay: Duration = .seconds(7)

    /// 1-slot cold-start request stored outside `LiveDuplexController` so `resetPipeline(epoch: 0)`
    /// cannot clear it before `sessionReady` promotes it (D32 / `LiveSessionGate.tla`).
    public struct PendingFirstRequest: Sendable, Equatable {
        public let sessionID: String
        public let text: String?
        public let imageJPEG: Data?
        public let snapshotAsset: MediaAssetRef?

        public init(sessionID: String, text: String? = nil, imageJPEG: Data? = nil, snapshotAsset: MediaAssetRef? = nil) {
            self.sessionID = sessionID
            self.text = text
            self.imageJPEG = imageJPEG
            self.snapshotAsset = snapshotAsset
        }
    }

    @ObservationIgnored public let runtime: any AssistantRuntime
    @ObservationIgnored public let mediaHost: any MediaHost

    public let modelSlot: ModelSlotController
    public let live: LiveDuplexController
    public let conversation: ConversationTimelineStore
    public let telemetry: TelemetryStore
    public let reminders: ReminderStore
    public let ambientRecall: Ambient24hRecallStore
    public let overlays: ConversationOverlayController

    /// 开发者模式: model names, runtime readings and technical notes in the UI, plus local directory import.
    public var isDeveloperMode: Bool = false
    /// Media channels explicitly disabled by the user for local tool execution (D31/Q7).
    public var userDisabledToolChannels: Set<LocalToolChannel> = []
    /// `true` while a cold-start text/image request is waiting for `sessionReady` (survives `resetPipeline`).
    public private(set) var hasPendingFirstRequest = false
    @ObservationIgnored var pendingFirstRequest: PendingFirstRequest? {
        didSet {
            let present = pendingFirstRequest != nil
            if hasPendingFirstRequest != present { hasPendingFirstRequest = present }
        }
    }
    /// Attached local tool registry for executing native live `<tool_call>`s and cancelling on lifecycle boundaries.
    @ObservationIgnored public private(set) weak var toolRegistry: LocalToolRegistry?
    /// Persists a boundary vision frame (e.g. from `capture_*_still`) into plaintext session storage.
    @ObservationIgnored public var onPersistBoundaryFrame: (@MainActor (_ jpeg: Data, _ toolName: String, _ conversationID: UUID, _ sessionID: UUID, _ isTemporary: Bool) -> PersistedBoundaryFrame?)?
    /// Optional hook notified when a user disables a tool channel via `setToolChannelEnabled(_:enabled:)`.
    @ObservationIgnored public var onToolChannelDisabled: (@MainActor (LocalToolChannel) -> Void)?
    @ObservationIgnored public var onVisionStopped: (@MainActor () -> Void)?
    public var hardwareProfile = DeviceHardwareProfile()
    public internal(set) var lastRuntimeError: String?
    public private(set) var activeLiveSessionUUID: UUID?
    @ObservationIgnored var directHistoryOrigin: (session: String, epoch: UInt64, unit: UInt64, entry: UUID)?

    public private(set) var activeLiveSessionHasCustomPrompt = false
    /// Scene title the next live session applies; the app keeps it in step with `customSystemPrompt`.
    public var liveSceneTitle: String?
    /// Scene the running live session started with, so the toolbar shows what is in effect rather than the
    /// preference, which only applies from the next session. `nil` for temporary chats and explicit per-call prompts.
    public private(set) var activeLiveSessionSceneTitle: String?
    public internal(set) var activeLiveListenProbScaleChanged = false
    /// How long a pending specialist dispatch may stay in 正在准备/正在请… before transitioning to `.failed`. **[待实测]**
    public var specialistDispatchTimeoutSeconds: TimeInterval = 45
    /// Auto-collapse timeout for non-hard-brake informational banners (`AmbientReturnPrompt`, non-confirm `AwayReturnSummary`). **[待实测]**
    public var informationalBannerTimeoutSeconds: TimeInterval = 90
    @ObservationIgnored public var onWillStartLiveSession: (@MainActor () -> Void)?
    /// Called when the user explicitly confirms an oral attention-note addition (`live-session.md` §1).
    @ObservationIgnored public var onAttentionNoteConfirmed: (@MainActor (String) -> Void)?
    /// Called when a user-attributed or confirmed global preference should be persisted (`I13`).
    @ObservationIgnored public var onPreferenceConfirmed: (@MainActor (String) -> Void)?
    /// In-memory diagnostic timeline callback (nil by default; zero default disk writes).
    @ObservationIgnored public var onDiagnosticEvent: (@MainActor (DuplexDiagnosticEvent) -> Void)?
    /// Raw PCM payload hook for optional asynchronous diagnostic trace recorders (nil by default; zero default disk writes).
    @ObservationIgnored public var onDiagnosticAudioPayload: (@MainActor (_ channel: DiagnosticAudioChannel, _ sessionID: String?, _ epoch: UInt64, _ unitSeq: UInt64?, _ accepted: Bool, _ data: Data) -> Void)?
    /// Called once when `listenProbScale` changes while a live session is non-ended (for non-sensitive trace manifests).
    @ObservationIgnored public var onListenProbScaleChangedMidCall: (@MainActor () -> Void)?
    // Session time includes muted text before first capture and hard pauses; the recording does not.
    @ObservationIgnored var recordingSecond: Int?
    var liveCaptureStarted: Bool { recordingSecond != nil }
    var recordingOffset: Double? { recordingSecond.map(Double.init) }
    @ObservationIgnored var observedHostFlush = false
    @ObservationIgnored let undoDeletionDelay: Duration
    @ObservationIgnored var deletionTask: Task<Void, Never>?
    @ObservationIgnored var dispatchTimeoutTask: Task<Void, Never>?
    @ObservationIgnored var activeDispatchTasks: [UUID: (modelDisplayName: String, taskDescription: String)] = [:]
    @ObservationIgnored var settlingOverlayReminderID: UUID?

    public init(
        runtime: any AssistantRuntime,
        mediaHost: any MediaHost,
        modelCapabilities: Set<RuntimeCapability>? = nil,
        platformVerified: Set<RuntimeCapability>? = nil,
        selectedModel: ModelProfile? = nil,
        deviceMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory,
        conversationsDirectory: URL? = nil,
        undoDeletionDelay: Duration = DuplexSessionStore.defaultUndoDeletionDelay,
        remindersPersistenceURL: URL? = nil,
        systemReminderSync: (any SystemReminderSyncing)? = nil,
        ambientRecallPersistenceURL: URL? = nil
    ) {
        self.runtime = runtime
        self.mediaHost = mediaHost
        self.undoDeletionDelay = undoDeletionDelay
        let profile = selectedModel ?? ModelCatalog.omni5
        let capIntersection = CapabilityIntersection(
            model: modelCapabilities ?? profile.capabilities,
            engine: runtime.capabilities,
            platformVerified: platformVerified ?? [.liveVoice, .localDirectoryImport]
        )
        self.modelSlot = ModelSlotController(
            selectedModel: profile,
            capabilities: capIntersection,
            deviceMemoryBytes: deviceMemoryBytes
        )
        self.live = LiveDuplexController(
            hardwareCapture: mediaHost.captureTruth,
            outputRoute: mediaHost.currentOutputRoute
        )
        self.conversation = ConversationTimelineStore(persistenceDirectory: conversationsDirectory)
        self.telemetry = TelemetryStore()
        self.reminders = ReminderStore(persistenceURL: remindersPersistenceURL, systemSync: systemReminderSync)
        self.ambientRecall = Ambient24hRecallStore(isEnabled: false, persistenceURL: ambientRecallPersistenceURL)
        self.overlays = ConversationOverlayController()
        wireCallbacks()
    }

    // MARK: - Facade State Projections

    public var offlineMode: Bool { get { modelSlot.offlineMode } set { modelSlot.offlineMode = newValue } }
    public var backupOn: Bool { get { modelSlot.backupOn } set { modelSlot.backupOn = newValue } }

    public var preset: RunPreset { modelSlot.preset }
    public var params: DuplexTuningParams { get { modelSlot.params } set { modelSlot.params = newValue } }
    public var pendingReloadRequired: Bool { modelSlot.pendingReloadRequired }
    public var bundleState: ModelBundleState { modelSlot.bundleState }
    public var capabilities: CapabilityIntersection { modelSlot.capabilities }
    public var availableModels: [ModelProfile] { modelSlot.availableModels }
    public var selectedModel: ModelProfile { modelSlot.selectedModel }
    public var residentModelIDs: Set<String> { modelSlot.residentModelIDs }
    public var resolvedFootprints: [String: ResolvedModelFootprint] {
        get { modelSlot.resolvedFootprints }
        set { modelSlot.resolvedFootprints = newValue }
    }
    public var usesSeparateSpecialistProcess: Bool { runtime.usesSeparateSpecialistProcess }
    public var supportsReminders: Bool { runtime.supportsReminders }
    public var supportsDocumentAttachments: Bool { runtime.supportsDocumentAttachments }
    public var o5LoadingPolicy: O5LoadingPolicy { runtime.o5LoadingPolicy }
    var deviceMemoryBytes: UInt64 {
        get { modelSlot.deviceMemoryBytes }
        set { modelSlot.deviceMemoryBytes = newValue }
    }
    public var voiceState: VoiceRuntimeState? { modelSlot.voiceState }
    public var capabilityGapPrompt: CapabilityGapPrompt? { modelSlot.capabilityGapPrompt }

    public var isTemporary: Bool {
        get { conversation.isTemporary }
        set { conversation.setTemporary(newValue) }
    }
    public var draftText: String {
        get { conversation.draftText }
        set { conversation.draftText = newValue }
    }
    public var draftAttachments: [TurnAttachment] {
        get { conversation.draftAttachments }
        set { conversation.draftAttachments = newValue }
    }
    public var timeline: [TimelineEntry] { conversation.timeline }
    public var messages: [TurnMessage] { conversation.messages }
    public var transcript: [LiveTranscriptEntry] { conversation.transcript }
    public var activeLiveModelEntryID: UUID? { live.activeModelEntryID }
    public var isGeneratingTurn: Bool { conversation.isGeneratingTurn }
    public var lastRecording: DualTrackRecordingRef? { conversation.lastRecording }
    public var recordings: [DualTrackRecordingRef] { conversation.recordings }
    public var temporaryMedia: TemporaryMediaVault { conversation.temporaryMedia }

    public var ambientStream: ConversationSummary { conversation.ambientStream }
    public var ambientStreamID: UUID { conversation.ambientStreamID }
    public var isViewingAmbientStream: Bool { conversation.isViewingAmbientStream }
    public var conversations: [ConversationSummary] { conversation.conversations }
    public var allConversations: [ConversationSummary] { conversation.allConversations }
    public var activeConversationID: UUID { conversation.activeConversationID }
    public var liveConversationID: UUID? { conversation.liveConversationID }
    public var liveSessionIsTemporary: Bool { conversation.liveSessionIsTemporary }
    public var searchQuery: String {
        get { conversation.searchQuery }
        set { conversation.searchQuery = newValue }
    }
    public var filteredConversations: [ConversationSummary] { conversation.filteredConversations }
    public var filteredAllConversations: [ConversationSummary] { conversation.filteredAllConversations }
    public func groupedFilteredConversations(now: Date = .now) -> [(group: ConversationDateGroup, items: [ConversationSummary])] {
        conversation.groupedFilteredConversations(now: now)
    }
    public var isViewingOtherConversationDuringLive: Bool { conversation.isViewingOtherConversationDuringLive }
    public var hasNonEmptyTemporaryContent: Bool { conversation.hasNonEmptyTemporaryContent }
    public var hasPendingPairedStillFrame: Bool { runtime.pairsStillWithAudio && live.hasPendingPairedStillFrame }
    public var pairsStillWithAudio: Bool { runtime.pairsStillWithAudio }
    public var pendingDeletionConversation: ConversationTimelineStore.PendingConversationDeletion? {
        conversation.pendingDeletionConversation
    }

    public var lifecycle: LiveLifecycle { live.lifecycle }
    public var turnState: LiveTurnState { live.turnState }
    public var micOn: Bool { live.micOn }
    public var visionChannel: LiveVisionChannel { live.visionChannel }
    public var forceListen: Bool { live.forceListen }
    /// Visible conversation-active window (对话中); see `LiveDuplexController.conversationActiveSecondsRemaining`.
    public var isConversationActive: Bool { live.isConversationActive }
    public var pauseReason: LivePauseReason? { live.pauseReason }
    public var currentPressure: PressureLevel { live.currentPressure }
    public var visionState: VisionRuntimeState? { live.visionState }
    public var presenceMode: PresenceMode { live.presenceMode }
    public var presenceDesired: Bool { live.presenceDesired }
    public var presenceSensingEnabled: Bool { live.presenceSensingEnabled }
    public var isCameraPresenceRunning: Bool { live.isCameraPresenceRunning }
    public var isCameraBorrowedByTool: Bool { live.isCameraBorrowed }
    public var activeReplyMode: LiveOutputMode? { live.activeReplyMode }
    public var activeToolCall: LiveToolCallRecord? { live.activeToolCallRecord }
    public var isToolRunning: Bool { live.activeToolCallRecord != nil }
    public var isWriting: Bool {
        live.lifecycle == .active && (live.turnState == .writing || (live.activeReplyMode == .text && live.isAwaitingOrGeneratingReleasedTurn))
    }
    public var isDormant: Bool {
        live.lifecycle == .active && !live.micOn && live.activeReplyMode == nil
            && !live.isAwaitingOrGeneratingReleasedTurn && live.activeToolCallRecord == nil
            && !live.hasPendingLiveWork && live.playbackEnd == nil
    }
    public var selectedCameraDeviceID: String? { live.selectedCameraDeviceID }
    public var deskPresence: DeskPresenceState { live.deskPresence }
    public var faceOrientation: FaceOrientationCue { live.faceOrientation }
    public var proactivityLevel: ProactivityLevel {
        get { live.proactivityLevel }
        set { live.proactivityLevel = newValue }
    }
    public var liveSessionKind: LiveSessionKind { live.liveSessionKind }
    public var audioRetention: AudioRetentionPolicy {
        get { live.audioRetention }
        set { live.audioRetention = newValue }
    }
    public var autoBargeInEnabled: Bool {
        get { live.autoBargeInEnabled }
        set { live.autoBargeInEnabled = newValue }
    }
    public var autoBargeInThreshold: Double {
        get { live.autoBargeInThreshold }
        set { live.autoBargeInThreshold = newValue }
    }
    public var idleAutoUnloadPolicy: IdleAutoUnloadPolicy {
        get { live.idleAutoUnloadPolicy }
        set { live.idleAutoUnloadPolicy = newValue }
    }
    public var ambient24hTextRecall: Bool {
        get { ambientRecall.isEnabled }
        set { ambientRecall.isEnabled = newValue }
    }
    public var pushToTalk: PushToTalkState { live.pushToTalk }
    public var isYieldedForAudioContention: Bool { live.isYieldedForAudioContention }
    public var audioContentionSource: String? { live.audioContentionSource }
    public var isScreenLocked: Bool { live.isScreenLocked }
    public var stepDownReason: PresenceStepDownReason? { live.stepDownReason }
    public var requiresManualPresenceResume: Bool { live.requiresManualPresenceResume }
    public var pendingAmbientReturnPrompt: AmbientReturnPrompt? { live.pendingAmbientReturnPrompt }
    public var pendingAwayReturnSummary: AwayReturnSummary? { live.pendingAwayReturnSummary }
    public var isAppLocked: Bool { reminders.isAppLocked }
    public var effectiveAudioWritesToDisk: Bool {
        let temp = live.isLiveNonEnded ? conversation.liveSessionIsTemporary : conversation.isTemporary
        return live.effectiveAudioWritesToDisk(isTemporary: temp)
    }
    public var hardwareCapture: HardwareCaptureTruth { live.hardwareCapture }
    public var outputRoute: AudioOutputRoute { live.outputRoute }
    public var elapsedSeconds: Int { live.elapsedSeconds }
    public var idleTimeoutSeconds: Int? {
        get { live.idleTimeoutSeconds }
        set { live.idleTimeoutSeconds = newValue }
    }
    public var customSystemPrompt: String {
        get { live.customSystemPrompt }
        set { live.customSystemPrompt = newValue }
    }
    public var idleCountdownSeconds: Int? { live.idleCountdownSeconds }
    public var nextCreditSeq: UInt64? { live.nextCreditSeq }
    public var hasInputCredit: Bool { live.hasInputCredit }
    public var currentEpoch: UInt64 { live.currentEpoch }
    public var liveSessionID: String? { live.liveSessionID }
    public var lastPlaybackAck: (unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64)? { live.lastPlaybackAck }

    public var isToolExecutionLockedOrHardPaused: Bool {
        live.isScreenLocked || reminders.isAppLocked || live.requiresManualPresenceResume
            || live.isYieldedForAudioContention
            || (live.isLiveNonEnded && live.lifecycle == .paused)
    }

    /// Pure user preference for a tool channel (independent of temporary lock, contention, or pause brakes).
    public func isToolChannelUserEnabled(_ channel: LocalToolChannel) -> Bool {
        !userDisabledToolChannels.contains(channel)
    }

    /// Production writer for `userDisabledToolChannels` (D31/Q7 & `LiveSessionGate.tla` `ToggleCameraChannel`).
    /// Tools never reopen a channel disabled here.
    public func setToolChannelEnabled(_ channel: LocalToolChannel, enabled: Bool) {
        let wasEnabled = !userDisabledToolChannels.contains(channel)
        guard wasEnabled != enabled else { return }
        if enabled {
            userDisabledToolChannels.remove(channel)
        } else {
            userDisabledToolChannels.insert(channel)
        }
        if channel == .camera {
            live.channelRevision &+= 1
        }
        if !enabled {
            toolRegistry?.cancel(forChannel: channel)
            if channel == .camera {
                live.cameraBorrow = nil
                live.isCameraStillRunning = false
                mediaHost.cancelCameraStillCapture()
                if live.visionChannel == .camera {
                    stopVisionSharing()
                }
                reconcileCameraPresence()
            } else if channel == .screen, live.visionChannel == .screen {
                stopVisionSharing()
            }
            onToolChannelDisabled?(channel)
        } else if channel == .camera {
            reconcileCameraPresence()
        }
    }

    public func isToolChannelEnabled(_ channel: LocalToolChannel) -> Bool {
        guard !live.isTerminating, !isToolExecutionLockedOrHardPaused, !live.isYieldedForAudioContention,
              !userDisabledToolChannels.contains(channel) else {
            return false
        }
        switch channel {
        case .microphone:
            return live.micOn
        case .camera:
            guard live.currentPressure != .critical else { return false }
            if modelSlot.isModelLoaded && modelSlot.selectedModel.family == .omniDuplex
                && !modelSlot.capabilities.engine.contains(.visionStillFrame) {
                return false
            }
            return true
        case .screen:
            guard live.currentPressure != .critical else { return false }
            if modelSlot.isModelLoaded && modelSlot.selectedModel.family == .omniDuplex
                && !modelSlot.capabilities.engine.contains(.screenSharing) {
                return false
            }
            return true
        case .systemAudio:
            return live.audioRetention.systemAudio
        }
    }

    public func attachToolRegistry(_ registry: LocalToolRegistry?) {
        toolRegistry = registry
    }

    public func makeToolExecutionContext(
        isChannelEnabled override: (@MainActor (LocalToolChannel) -> Bool)? = nil
    ) -> LocalToolExecutionContext {
        LocalToolExecutionContext.forStore(self, isChannelEnabled: override)
    }

    public var latestTurnMetrics: TurnMetrics? { telemetry.latestTurnMetrics }
    public var lastTelemetrySource: TelemetrySource? { telemetry.lastTelemetrySource }
    public var latestMetrics: LiveUnitMetrics? { telemetry.latestMetrics }
    public var latestKv: LiveKvTelemetry? { telemetry.latestKv }
    public var lastSummary: LiveSessionSummary? { telemetry.lastSummary }
    public var footprint: RuntimeFootprint { telemetry.footprint }
    public var engineRuntime: EngineRuntimeSnapshot { telemetry.engineRuntime }
    public var liveAppPeakMemoryBytes: UInt64? { telemetry.liveAppPeakMemoryBytes }
    public var liveTotalPeakMemoryBytes: UInt64? { telemetry.liveTotalPeakMemoryBytes }
    public var waveSamples: [WaveLevelSample] { telemetry.waveSamples }
    public var telemetryHistory: [TelemetryPoint] { telemetry.telemetryHistory }
    public var benchmarks: [String: ModelBenchmarkRecord] { telemetry.benchmarks }

    public var isActivelyCapturing: Bool { live.isActivelyCapturing }
    /// Direct hardware capture truth across mic, camera, and one-shot screen capture regardless of live lifecycle (`H5`).
    public var isAnyCaptureActive: Bool { live.hardwareCapture.isAnyCapturing }
    /// `true` while any model playback tail or acknowledgement is still unconfirmed (`H3`).
    public var hasUnconfirmedPlayback: Bool { live.playbackEnd != nil || !live.pendingPlaybackAcks.isEmpty }
    public var privacyStatement: PrivacyStatement { modelSlot.privacyStatement }
    public var isLiveNonEnded: Bool { live.isLiveNonEnded }
    public var isModelLoaded: Bool { modelSlot.isModelLoaded }
    public var canModifyLoadedModel: Bool {
        modelSlot.isModelLoaded && !liveBlocksModelOperation && !modelSlot.modelOperationInProgress && !conversation.isGeneratingTurn
    }
    public var qualityTier: LiveQualityTier { live.qualityTier }
    public var canReloadOrStartModel: Bool {
        modelSlot.canReloadOrStartModel && !liveBlocksModelOperation
    }

    /// A call or 持续倾听 holds the model until the user ends it. A typed exchange holds no hardware and shows no 「结束」
    /// of its own, so a model operation ends it first (`endTypedExchangeForModelOperation`), unless it is still starting
    /// or already closing.
    var liveBlocksModelOperation: Bool {
        live.isLiveNonEnded && (isVoiceSession || live.lifecycle == .connecting || live.liveClosing)
    }

    /// Ends a typed exchange before a load, unload or switch (see `liveBlocksModelOperation`).
    func endTypedExchangeForModelOperation() async {
        guard live.isLiveNonEnded, !liveBlocksModelOperation else { return }
        await endLiveSession()
    }
    public var l1VisionStatus: L1VisionStatus? { live.l1VisionStatus }
    public func memoryFit(for profile: ModelProfile) -> MemoryFitAssessment { modelSlot.memoryFit(for: profile) }
    public var memoryBreakdown: UnifiedMemoryBreakdown { modelSlot.memoryBreakdown }
    public var effectiveContextLength: Int {
        if selectedModel.family == .omniDuplex {
            if let active = engineRuntime.omni?.contextCells, active > 0 { return active }
            if isModelLoaded, let cap = latestKv?.capacity, cap > 0 { return cap }
        }
        return modelSlot.effectiveContextLength
    }
    public func contextLength(for profile: ModelProfile) -> Int { modelSlot.contextLength(for: profile) }

    // MARK: - Model and session lifecycle

    func checkModelOperation() throws {
        guard !liveBlocksModelOperation else { throw StoreActionRejection.liveSessionBlocksGlobalSwitch }
        guard !live.liveClosing, !modelSlot.modelOperationInProgress else { throw StoreActionRejection.invalidState }
        switch modelSlot.bundleState {
        case .quarantined(_, true): throw StoreActionRejection.waitingForHelperReap
        case .loading, .unloading: throw StoreActionRejection.invalidState
        default: break
        }
    }

    public func loadModel(_ request: BundleLoadRequest) async throws {
        try checkModelOperation()
        guard !conversation.isGeneratingTurn else { throw StoreActionRejection.invalidState }
        await endTypedExchangeForModelOperation()
        try checkModelOperation()
        modelSlot.modelOperationInProgress = true
        defer { modelSlot.modelOperationInProgress = false }
        lastRuntimeError = nil
        modelSlot.bundleState = .loading(stage: "validating", progress: nil)
        do {
            try await runtime.loadBundle(request)
            modelSlot.pendingReloadRequired = false
        } catch {
            // I2: failure never switches place.
            if case .loading = modelSlot.bundleState { modelSlot.bundleState = .failed(reason: error.localizedDescription) }
            throw error
        }
    }

    public func unloadModel() async throws {
        try checkModelOperation()
        guard !conversation.isGeneratingTurn else { throw StoreActionRejection.invalidState }
        await endTypedExchangeForModelOperation()
        try checkModelOperation()
        modelSlot.modelOperationInProgress = true
        defer { modelSlot.modelOperationInProgress = false }
        let previous = modelSlot.bundleState
        modelSlot.previousLoadedBundleState = previous
        modelSlot.bundleState = .unloading
        do { try await runtime.unloadBundle() } catch {
            if case .unloading = modelSlot.bundleState { modelSlot.bundleState = previous }
            modelSlot.previousLoadedBundleState = nil
            throw error
        }
        modelSlot.previousLoadedBundleState = nil
    }

    public func setVoiceProfile(_ profile: VoiceProfileRequest) async throws {
        guard !live.isLiveNonEnded else { throw StoreActionRejection.liveSessionBlocksGlobalSwitch }
        guard !conversation.isGeneratingTurn, !modelSlot.modelOperationInProgress, case .loaded = modelSlot.bundleState else {
            throw StoreActionRejection.invalidState
        }
        guard modelSlot.capabilities.allows(.voiceCloning) else { throw StoreActionRejection.capabilityUnavailable(.voiceCloning) }
        modelSlot.modelOperationInProgress = true
        defer { modelSlot.modelOperationInProgress = false }
        try await runtime.setVoice(profile)
    }

    var isBatteryCritical: Bool {
        if case .battery(let percent?) = hardwareProfile.powerSource, percent < 5 { return true }
        return false
    }

    var captureBlocker: LivePauseReason? {
        if live.isScreenLocked || reminders.isAppLocked { return .screenLocked }
        if live.isYieldedForAudioContention { return .appInterrupted }
        return textInputBlocker
    }

    /// Typed input needs no microphone, so another app holding it (a meeting, dictation) does not block it.
    var textInputBlocker: LivePauseReason? {
        if live.isScreenLocked || reminders.isAppLocked { return .screenLocked }
        if live.currentPressure == .critical { return .thermalCritical }
        if isBatteryCritical { return .lowBattery }
        return nil
    }

    /// Whether the live session has opened audio hardware (`LiveSessionGate.tla` `HoldsAudio`).
    var sessionUsesMicrophone: Bool {
        live.micOn || live.startedWithMicrophone || liveCaptureStarted || live.pushToTalk.isActive
    }

    /// A session the user talks in: a call or 持续倾听. A session opened by typing stays a text exchange, and shows no
    /// status strip, pause or end control, until the microphone opens (`start-voice` in the interaction spec).
    public var isVoiceSession: Bool {
        live.isLiveNonEnded && (live.liveSessionKind == .ambientListening || sessionUsesMicrophone)
    }

    /// 「开始通话」: starts a call, or turns the running typed exchange into one without resetting its context.
    /// Push-to-talk only marks the call; the microphone opens while the user holds.
    public func startVoiceCall() async throws {
        guard live.isLiveNonEnded else {
            try await requestStartLiveOrPrompt()
            return
        }
        guard live.lifecycle == .active, !live.liveClosing, live.liveSessionKind == .focusedCall, !isVoiceSession else {
            throw StoreActionRejection.invalidState
        }
        guard !live.isYieldedForAudioContention else { throw StoreActionRejection.invalidState }
        if live.usesPushToListen {
            live.startedWithMicrophone = true
        } else {
            setMicMuted(false)
        }
    }

    /// What stops the live session: audio contention only stops one that uses the microphone.
    var sessionBlocker: LivePauseReason? {
        sessionUsesMicrophone ? captureBlocker : textInputBlocker
    }

    public var canStartColdTextSession: Bool {
        !live.isLiveNonEnded && modelSlot.isModelLoaded && !live.liveClosing && !live.isSuspending
            && !live.isResuming && !live.playbackControlInProgress && !modelSlot.modelOperationInProgress
            && !conversation.isGeneratingTurn && !live.pushToTalk.isActive
            && modelSlot.selectedModel.family == .omniDuplex
            && modelSlot.capabilities.allows(.liveVoice)
            && (modelSlot.capabilities.allows(.duplexTextInject) || modelSlot.capabilities.allows(.visionStillFrame))
            && textInputBlocker == nil
    }

    public var canSubmitUnifiedComposer: Bool {
        guard !reminders.isAppLocked, !live.isScreenLocked, !conversation.isViewingOtherConversationDuringLive else {
            return false
        }
        if live.isLiveNonEnded {
            return (live.lifecycle == .active || live.lifecycle == .connecting) && !live.liveClosing
                && (modelSlot.capabilities.allows(.duplexTextInject) || modelSlot.capabilities.allows(.visionStillFrame))
        }
        if modelSlot.selectedModel.family == .omniDuplex {
            return canStartColdTextSession
        }
        return !conversation.isGeneratingTurn && modelSlot.capabilities.allows(.turnBasedText)
    }

    private static func currentDateAnchor(now: Date = .now) -> String {
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.timeZone = .current
        fmt.dateFormat = "yyyy-MM-dd"
        return fmt.string(from: now)
    }

    static func currentTimestampAnchor(now: Date = .now) -> String {
        let fmt = ISO8601DateFormatter()
        fmt.timeZone = .current
        fmt.formatOptions = [.withInternetDateTime, .withTimeZone]
        return fmt.string(from: now)
    }

    public func startLiveSession(systemPrompt: String = "", kind: LiveSessionKind = .focusedCall, startMuted: Bool = false) async throws {
        try await startLiveSessionInternal(systemPrompt: systemPrompt, kind: kind, startMuted: startMuted, initialFirstRequest: nil)
    }

    func startLiveSessionInternal(
        systemPrompt: String,
        kind: LiveSessionKind,
        startMuted: Bool,
        initialFirstRequest: (text: String?, imageJPEG: Data?, snapshotAsset: MediaAssetRef?)?
    ) async throws {
        guard modelSlot.capabilities.allows(.liveVoice) else { throw StoreActionRejection.capabilityUnavailable(.liveVoice) }
        guard case .loaded = modelSlot.bundleState, !live.isLiveNonEnded, !live.liveClosing, !live.isSuspending,
              !live.isResuming, !live.playbackControlInProgress, !modelSlot.modelOperationInProgress,
              !conversation.isGeneratingTurn, !live.pushToTalk.isActive,
              (startMuted ? textInputBlocker : captureBlocker) == nil else {
            throw StoreActionRejection.invalidState
        }

        onWillStartLiveSession?()
        lastRuntimeError = nil
        live.liveSessionKind = kind
        if kind == .ambientListening {
            live.presenceMode = .continuousAmbient
            live.steppedDownFromMode = nil
            live.stepDownReason = nil
            live.pendingAmbientReturnPrompt = nil
            live.requiresManualPresenceResume = false
        }
        live.lifecycle = .connecting
        live.setTurnState(.preparing)
        live.pauseReason = nil
        live.forceListen = false
        live.forceListenClearTask?.cancel()
        live.forceListenClearTask = nil
        // Apply startMuted / push-to-listen before capture starts; cold-start text never requests mic TCC.
        live.startedWithMicrophone = !startMuted
        live.micMutedBeforePushToListen = nil
        live.micOn = startMuted ? false : !live.usesPushToListen
        live.wasDormantSinceLastPush = !live.micOn
        conversation.liveConversationID = conversation.activeConversationID
        conversation.liveSessionIsTemporary = conversation.isTemporary
        let sessionID = UUID()
        activeLiveSessionUUID = sessionID
        recordingSecond = nil
        conversation.recordLiveStart(sessionID: sessionID)
        live.elapsedSeconds = 0
        telemetry.resetForNewLiveSession()
        live.visionState = nil
        live.pendingPreemptionCount = 0
        live.pendingInputDrainCount = 0
        clearSessionToolTracking()
        live.resetPipeline(epoch: 0)
        if let initial = initialFirstRequest {
            pendingFirstRequest = PendingFirstRequest(
                sessionID: sessionID.uuidString,
                text: initial.text,
                imageJPEG: initial.imageJPEG,
                snapshotAsset: initial.snapshotAsset
            )
        } else {
            pendingFirstRequest = nil
        }

        let trimmedPrompt = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        // I5: only an explicit per-call override may enter a temporary session.
        let resolvedPrompt = trimmedPrompt.isEmpty && !conversation.liveSessionIsTemporary
            ? live.customSystemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            : trimmedPrompt
        activeLiveSessionHasCustomPrompt = !resolvedPrompt.isEmpty && resolvedPrompt != PersonaPresetItem.composeLiveSystemPrompt()
        activeLiveSessionSceneTitle = trimmedPrompt.isEmpty && !conversation.liveSessionIsTemporary ? liveSceneTitle : nil
        activeLiveListenProbScaleChanged = false
        var excludedToolChannels: Set<LocalToolChannel> = []
        if !modelSlot.capabilities.allows(.visionStillFrame) { excludedToolChannels.insert(.camera) }
        if !modelSlot.capabilities.allows(.screenSharing) { excludedToolChannels.insert(.screen) }
        let request = SessionStartRequest(
            sessionID: sessionID.uuidString,
            systemPrompt: resolvedPrompt,
            params: modelSlot.params,
            allowThink: false,
            toolsJSON: toolRegistry?.qwen3ToolsJSON(excludingChannels: excludedToolChannels) ?? "",
            dateAnchor: Self.currentDateAnchor(),
            expandedNonSpokenBudget: 64
        )
        live.liveSessionID = request.sessionID
        emitDiagnostic(.sessionStarted(isTemporary: conversation.liveSessionIsTemporary,
                                       isAmbient: kind == .ambientListening))
        let start = Task {
            guard live.liveSessionID == request.sessionID else { return }
            if live.liveClosing { closeLivePipeline(); return }
            do {
                try await runtime.startLiveSession(request)
                if live.liveSessionID == request.sessionID { live.startTask = nil }
            } catch {
                if live.liveSessionID == request.sessionID { closeLivePipeline() }
                throw error
            }
        }
        live.startTask = start
        try await start.value
    }

    /// Starts continuous RAM-only ambient listening anchored to the pinned Today / Ambient Stream
    /// (cleanly leaving any temporary chat so `I5` isolation is never breached).
    public func startAmbientListeningSession(systemPrompt: String = "") async throws {
        if !conversation.isViewingAmbientStream {
            try selectAmbientStream()
        }
        try await startLiveSession(systemPrompt: systemPrompt, kind: .ambientListening)
    }

    public func interruptResponse(reason: AppInterventionReason = .manualInterrupt) async throws {
        try await performInterrupt(reason: reason, beforeResumePush: nil)
    }

    func performInterrupt(
        reason: AppInterventionReason,
        beforeResumePush: (@MainActor () -> Void)?
    ) async throws {
        guard live.lifecycle == .active, !live.liveClosing, !live.playbackControlInProgress else { return }
        live.playbackControlInProgress = true
        live.isInterrupting = true
        let cutEpoch = live.currentEpoch
        let cutSession = live.liveSessionID
        emitDiagnostic(.appIntervention(reason: reason))
        cancelActiveToolAndRegistry()
        if !runtime.pairsStillWithAudio { live.pendingDirectUnit = nil }
        var interruptedSuccessfully = false
        defer {
            live.isInterrupting = false
            let allowResume = interruptedSuccessfully && live.lifecycle == .active && !live.liveClosing
            finishPlaybackControl(beforeSchedule: allowResume ? beforeResumePush : nil)
        }
        try await stopPlaybackAndFlushAcks()
        // Clear pending tool responses only after `inputTask` finishes so no in-flight push races on the array (`H1`).
        live.pendingToolResponses.removeAll()
        guard live.lifecycle == .active, !live.liveClosing else { return }
        try await runtime.interrupt()
        guard live.liveSessionID == cutSession, live.lifecycle == .active, !live.liveClosing else { return }
        if reason == .autoBargeInOverlap, runtime.supportsFiveTrack, live.currentEpoch > cutEpoch {
            live.pendingBargeInEpoch = live.currentEpoch
        }
        finalizeActiveLiveModelEntry(interrupted: true)
        interruptedSuccessfully = true
        if live.turnState == .responding || live.turnState == .writing || live.turnState == .overlap {
            live.setTurnState(.listening)
        }
    }

    public func setForceListen(_ enabled: Bool, reason: AppInterventionReason = .manualForceListen) async throws {
        guard live.lifecycle == .active, !live.liveClosing, !live.playbackControlInProgress else { return }
        guard enabled != live.forceListen else { return }
        // Wait for any in-flight `pushNextInput` to settle BEFORE raising `playbackControlInProgress`,
        // so its `.decision` is still accepted. Use `pendingInputDrainCount` (not `pendingPreemptionCount`)
        // so an already-staged submission finishes instead of being discarded (`H7` / `#90.2`).
        let drainSessionID = live.liveSessionID
        var holdsDrain = false
        defer {
            if holdsDrain, live.liveSessionID == drainSessionID {
                live.pendingInputDrainCount = max(0, live.pendingInputDrainCount - 1)
                if !live.hasPendingInputDrain { scheduleInputPush() }
            }
        }
        if !enabled, let inFlight = live.inputTask {
            live.pendingInputDrainCount += 1
            holdsDrain = true
            _ = await inFlight.result
            if holdsDrain, live.liveSessionID == drainSessionID {
                holdsDrain = false
                live.pendingInputDrainCount = max(0, live.pendingInputDrainCount - 1)
            }
            guard live.lifecycle == .active, !live.liveClosing, live.liveSessionID == drainSessionID,
                  !live.playbackControlInProgress, enabled != live.forceListen else {
                if !live.hasPendingInputDrain { scheduleInputPush() }
                return
            }
        }
        live.playbackControlInProgress = true
        defer { finishPlaybackControl() }
        if enabled {
            emitDiagnostic(.appIntervention(reason: reason))
            cancelActiveToolAndRegistry()
            live.pendingClockTick = false
            try await stopPlaybackAndFlushAcks()
            guard live.lifecycle == .active, !live.liveClosing else { return }
        }
        try await runtime.setForceListen(enabled)
        if enabled { finalizeActiveLiveModelEntry(interrupted: true) }
        guard live.lifecycle == .active, !live.liveClosing else { return }
        live.forceListen = enabled
        live.setTurnState(enabled ? .forceListen : .listening)
        emitDiagnostic(.forceListenChanged(enabled: enabled, reason: reason))
    }

    public func setPushToListen(_ enabled: Bool) {
        guard live.pushToListenEnabled != enabled else { return }
        live.pushToListenEnabled = enabled
        guard live.isLiveNonEnded, live.liveSessionKind != .ambientListening else {
            if !enabled { live.micMutedBeforePushToListen = nil }
            return
        }
        if enabled {
            let wasMuted = live.pushToTalk.isActive ? (live.micMutedBeforePushToTalk ?? true) : !live.micOn
            cancelPushToTalk()
            live.micMutedBeforePushToListen = wasMuted
            setMicMuted(true)
            if live.lifecycle == .active, !live.liveClosing,
               live.forceListen || live.playbackControlInProgress {
                let sessionID = live.liveSessionID
                live.forceListenClearTask?.cancel()
                live.forceListenClearTask = Task { @MainActor [weak self] in
                    guard let self else { return }
                    defer { if !Task.isCancelled { self.live.forceListenClearTask = nil } }
                    while self.live.playbackControlInProgress {
                        await withCheckedContinuation { self.live.controlWaiters.append($0) }
                    }
                    guard !Task.isCancelled,
                          self.live.liveSessionID == sessionID,
                          self.live.usesPushToListen,
                          self.live.lifecycle == .active,
                          !self.live.liveClosing,
                          self.live.forceListen else { return }
                    do {
                        try await self.setForceListen(false)
                    } catch {
                        if !(error is CancellationError),
                           self.live.liveSessionID == sessionID,
                           !self.live.liveClosing,
                           self.live.usesPushToListen {
                            self.lastRuntimeError = error.localizedDescription
                        }
                    }
                }
            }
        } else {
            live.forceListenClearTask?.cancel()
            live.forceListenClearTask = nil
            let wasMuted = live.micMutedBeforePushToListen
            live.micMutedBeforePushToListen = nil
            cancelPushToTalk()
            if live.lifecycle == .active && !(wasMuted ?? !live.startedWithMicrophone) {
                setMicMuted(false)
            }
            if !canShareVision { stopVisionSharing() }
        }
    }

    public func setMicMuted(_ muted: Bool) {
        if !muted {
            guard !live.isYieldedForAudioContention, !live.isScreenLocked, !reminders.isAppLocked,
                  live.pauseReason == nil,
                  !live.usesPushToListen || live.pushToTalk.isActive else { return }
            if live.lifecycle == .active, !live.liveClosing, !liveCaptureStarted {
                do {
                    try startLiveAudioCapture()
                } catch {
                    lastRuntimeError = error.localizedDescription
                    return
                }
            }
            live.micOn = true
            if !live.pushToTalk.isActive {
                live.startedWithMicrophone = true
            }
            live.capturedDuringHold = false
            live.pendingClockTick = false
            // Keep `wasDormantSinceLastPush` intact until the wake unit succeeds so unmute/PTT emits `[时间锚点]` (`M4`).
            // UnmuteInput: live mic takes over from Waiting/Generating (keep WaitingTool / Draining).
            if case .waiting = live.releasedTurn {
                live.releasedTurn = nil
            } else if case .speaking = live.releasedTurn {
                live.releasedTurn = nil
            }
            if live.lifecycle == .active, !live.liveClosing { mediaHost.setMicMuted(false) }
            return
        }

        if live.pushToTalk.isActive, live.micMutedBeforePushToTalk == true {
            cancelPushToTalk()
            return
        }
        // MuteInput (LiveSessionGate.tla / D32 Q1-A): never clear `releasedTurn`; preserve an open reply
        // by promoting nil/draining to `.startedSpeaking` when `activeReplyMode` is active.
        if live.lifecycle == .active, live.activeReplyMode != nil,
           live.releasedTurn == nil || live.releasedTurn == .draining {
            live.releasedTurn = .startedSpeaking
        }
        live.capturedDuringHold = false
        live.micOn = false
        if canShareVision { live.pendingImageJPEG = nil } else { stopVisionSharing() }
        if live.lifecycle == .active, !live.liveClosing, liveCaptureStarted { mediaHost.setMicMuted(true) }
        clearCapturedQueue(reason: "mic_muted")
        live.userSpeechHoldTicks = 0
        if live.activeReplyMode == nil, live.releasedTurn == nil, live.activeToolExecution == nil {
            live.wasDormantSinceLastPush = true
        }
        if live.turnState == .userSpeaking {
            if live.usesPushToListen { live.setTurnState(.listening) }
            else { live.userFinishedSpeaking() }
        } else if live.turnState == .overlap {
            if live.activeReplyMode == .audio {
                live.setTurnState(.responding)
            } else if live.activeReplyMode == .text {
                live.setTurnState(.writing)
            } else {
                live.setTurnState(.listening)
            }
        }
        scheduleInputPush()
    }

    public func pauseForSystemReason(_ reason: LivePauseReason) async {
        if reason == .userPaused || reason == .headphoneUnplugged || reason == .screenLocked ||
            reason == .thermalCritical || reason == .lowBattery {
            let hardReason: PresenceStepDownReason = switch reason {
            case .headphoneUnplugged: .headphoneUnplugged
            case .screenLocked: .screenLocked
            case .thermalCritical: .thermalCritical
            case .lowBattery: .batteryCritical(percent: nil)
            case .userPaused, .idleTimeout, .appInterrupted: .userPaused
            }
            if live.presenceMode == .continuousAmbient {
                live.stepDownReason = hardReason
                live.requiresManualPresenceResume = true
                live.pendingAmbientReturnPrompt = nil
            }
        }
        guard beginSystemPause(reason) else { return }
        await suspendAfterPausing()
    }

    public func applySystemPressure(_ level: PressureLevel) async {
        await applyOperatingConditions(powerSource: hardwareProfile.powerSource, pressure: level)
    }

    public func applyPowerSource(_ powerSource: DevicePowerSource, at now: Date = .now) async {
        await applyOperatingConditions(powerSource: powerSource, pressure: live.currentPressure, at: now)
    }

    /// Evaluates battery & thermal conditions together (taking the more severe condition; thermal wins ties)
    /// to drive critical safety hard brakes (`L2`) vs smooth operational step-down from `.continuousAmbient`.
    public func applyOperatingConditions(
        powerSource: DevicePowerSource,
        pressure: PressureLevel,
        at now: Date = .now
    ) async {
        hardwareProfile.powerSource = powerSource
        live.currentPressure = pressure

        let batteryPercent: Int? = if case .battery(let percent) = powerSource { percent } else { nil }
        let isBatteryCritical = batteryPercent.map { $0 < 5 } ?? false

        if pressure == .critical || isBatteryCritical {
            let hardReason: PresenceStepDownReason = pressure == .critical
                ? .thermalCritical
                : .batteryCritical(percent: batteryPercent)
            let pauseReason: LivePauseReason = pressure == .critical ? .thermalCritical : .lowBattery
            cancelPushToTalk()
            cancelActiveToolAndRegistry(markCancelled: true)
            revokeCameraBorrow()
            if live.presenceMode == .continuousAmbient || live.presenceMode == .wake {
                live.presenceMode = .standby
                live.steppedDownFromMode = nil
                live.stepDownReason = hardReason
                live.pendingAmbientReturnPrompt = nil
                live.requiresManualPresenceResume = true
            } else if live.presenceSensingEnabled {
                live.stepDownReason = hardReason
                live.requiresManualPresenceResume = true
            }
            let mustSuspend = beginSystemPause(pauseReason)
            if !live.isLiveNonEnded { mediaHost.stopAudioCapture() }
            do { try await runtime.setPressure(pressure) } catch { lastRuntimeError = error.localizedDescription }
            if mustSuspend { await suspendAfterPausing() }
            return
        }

        // D31 3-tier thermal/power handling: never step down to `.wake` or mute the mic on battery/`.fair`.
        // `.fair` is recorded for future vision-rate throttling; `.serious` stops active vision frames (audio-only).
        if pressure == .serious {
            stopVisionSharing()
            if !live.isYieldedForAudioContention && !live.requiresManualPresenceResume {
                live.stepDownReason = .thermalSerious
            }
        } else if pressure == .nominal {
            if live.stepDownReason == .thermalSerious || live.stepDownReason == .thermalFair {
                live.stepDownReason = nil
            }
            if live.steppedDownFromMode == .continuousAmbient,
               live.presenceMode != .continuousAmbient,
               !live.isYieldedForAudioContention,
               !live.isScreenLocked,
               !live.requiresManualPresenceResume {
                let reason = live.stepDownReason ?? .thermalSerious
                live.pendingAmbientReturnPrompt = AmbientReturnPrompt(
                    targetMode: .continuousAmbient,
                    stepDownReason: reason,
                    headline: RuntimeCopy.ambientReturnHeadline(from: reason),
                    createdAt: now
                )
            }
        }

        do { try await runtime.setPressure(pressure) } catch { lastRuntimeError = error.localizedDescription }
    }

    private func stopLiveHardwareAndBuffers() {
        mediaHost.stopAudioCapture()
        clearLiveMediaBuffers(clearTextAcks: true)
    }

    private func pauseLiveHardwareAndBuffers() {
        mediaHost.pauseAudioCapture()
        // Keep `pendingTextAcks` so `suspendAfterPausing()` -> `settleLiveWork()` drains them before `runtime.suspend()` (`M9`).
        clearLiveMediaBuffers(clearTextAcks: false)
    }

    private func clearLiveMediaBuffers(clearTextAcks: Bool = true) {
        stopVisionSharing()
        cancelPushToTalk()
        live.releasedTurn = nil
        live.activeReplyMode = nil
        live.pendingClockTick = false
        live.pendingToolResponses.removeAll()
        if clearTextAcks { live.pendingTextAcks.removeAll() }
        live.playbackEnd = nil
        flushMediaPlayback()
        live.pendingDirectUnit = nil
        live.resolveAllDirectUnitWaiters()
        clearCapturedQueue(reason: "clear_live_media_buffers")
        live.overlapTicks = 0
        live.pendingImageJPEG = nil
        live.currentVisionFrame = nil
        live.userSpeechHoldTicks = 0
    }

    func beginSystemPause(_ reason: LivePauseReason, interventionReason: AppInterventionReason? = nil) -> Bool {
        guard !live.liveClosing else { return false }
        // No runtime call exists yet. Latch the brake even if the device unlocks before ready.
        if live.lifecycle == .connecting {
            live.pauseReason = reason
            pendingFirstRequest = nil
            cancelActiveToolAndRegistry(markCancelled: true)
            revokeCameraBorrow()
            return false
        }
        guard live.lifecycle == .active else { return false }
        emitDiagnostic(.appIntervention(reason: interventionReason ?? .pause(reason)))
        pendingFirstRequest = nil
        cancelActiveToolAndRegistry(markCancelled: true)
        finalizeActiveLiveModelEntry(interrupted: false)
        live.isSuspending = true
        live.pauseReason = reason
        live.pauseStartedElapsed = live.elapsedSeconds
        live.forceListen = false
        live.lifecycle = .paused
        live.idleSilentSeconds = 0
        live.idleCountdownSeconds = nil
        pauseLiveHardwareAndBuffers()
        revokeCameraBorrow()
        live.clearConversationClock()
        live.setTurnState(.paused)
        return true
    }

    func suspendAfterPausing() async {
        defer { live.isSuspending = false }
        let session = live.liveSessionID
        await settleLiveWork()
        guard live.lifecycle == .paused, live.liveSessionID == session, !live.liveClosing else { return }
        do { try await runtime.suspend() } catch { lastRuntimeError = error.localizedDescription }
    }

    public func userResumeFromPause() async throws {
        guard live.lifecycle == .paused else { throw StoreActionRejection.invalidState }
        guard !live.isScreenLocked, !reminders.isAppLocked else { throw StoreActionRejection.appLocked }
        guard !live.isSuspending, !live.isResuming, !live.liveClosing, sessionBlocker == nil else {
            throw StoreActionRejection.manualResumeRequired
        }
        live.isResuming = true
        defer { live.isResuming = false }
        let session = live.liveSessionID
        let reason = live.pauseReason ?? .userPaused
        let gapDuration = max(1, live.elapsedSeconds - (live.pauseStartedElapsed ?? live.elapsedSeconds))
        try await runtime.resume()
        guard live.lifecycle == .paused, live.liveSessionID == session, !live.liveClosing else { throw StoreActionRejection.invalidState }
        guard sessionBlocker == nil else {
            try await runtime.suspend()
            throw StoreActionRejection.manualResumeRequired
        }
        if live.micOn || live.startedWithMicrophone || liveCaptureStarted {
            do {
                let writesDisk = live.effectiveAudioWritesToDisk(isTemporary: conversation.liveSessionIsTemporary)
                if !live.micOn { mediaHost.setMicMuted(true) }
                if liveCaptureStarted && writesDisk { try mediaHost.resumeAudioCapture() }
                else { try startLiveAudioCapture() }
            } catch {
                mediaHost.pauseAudioCapture()
                do { try await runtime.suspend() } catch { lastRuntimeError = error.localizedDescription }
                throw error
            }
            mediaHost.setMicMuted(!live.micOn)
        }
        live.pauseReason = nil
        live.pauseStartedElapsed = nil
        if live.stepDownReason?.isSafetyHardBrake == true {
            live.stepDownReason = nil
        }
        if case .audioContention = live.stepDownReason {
            live.stepDownReason = nil
        }
        live.requiresManualPresenceResume = false
        live.keepLiveSessionAlive()
        live.lifecycle = .active
        live.wasDormantSinceLastPush = !live.micOn
        reconcileCameraPresence()
        emitDiagnostic(.sessionResumed)
        lastRuntimeError = nil
        live.setTurnState(.listening)
        syncElapsedTimer()
        appendLiveEntry(.gap(reason: reason, durationSeconds: gapDuration))
        scheduleInputPush()
        schedulePlaybackAcks()
        scheduleTextAcks()
    }

    public func endLiveSession() async {
        guard live.isLiveNonEnded, !live.liveClosing else { return }
        live.liveClosing = true
        lastRuntimeError = nil
        emitDiagnostic(.appIntervention(reason: .sessionEnd))
        pendingFirstRequest = nil
        cancelActiveToolAndRegistry(markCancelled: true)
        revokeCameraBorrow()
        defer { live.liveClosing = false }
        stopLiveHardwareAndBuffers()
        // Suppress late ready/credits immediately, then finish only after the runtime owns the call.
        _ = await live.startTask?.result
        await settleLiveWork()
        if live.isLiveNonEnded {
            do { try await runtime.finish() } catch { lastRuntimeError = error.localizedDescription }
        }
        // A successful adapter emits `.closed` first. Finalize without a summary only
        // when the terminal event was not delivered.
        if live.isLiveNonEnded { closeLivePipeline() }
    }

    // Capture/playback already stopped synchronously. Drain the last render position before
    // invalidating its ticket, including when a previously requested interruption is in flight.
    private func settleLiveWork() async {
        if live.playbackControlInProgress {
            await withCheckedContinuation { live.controlWaiters.append($0) }
        }
        _ = await live.inputTask?.result
        await live.playbackAckTask?.value
        do { try await drainPlaybackAcks() } catch { lastRuntimeError = error.localizedDescription }
        await live.textAckTask?.value
        do { try await drainTextAcks() } catch { lastRuntimeError = error.localizedDescription }
    }

    func syncElapsedTimer() {
        guard live.lifecycle == .active || live.lifecycle == .paused else {
            live.elapsedTimerTask?.cancel()
            live.elapsedTimerTask = nil
            return
        }
        guard live.elapsedTimerTask == nil else { return }
        live.elapsedTimerTask = Task { [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(1)) } catch { return }
                guard let self else { return }
                guard self.live.lifecycle == .active || self.live.lifecycle == .paused else { return }
                self.advanceElapsedSecond()
            }
        }
    }

    func startLiveAudioCapture() throws {
        let temporary = conversation.liveSessionIsTemporary
        if !live.micOn { mediaHost.setMicMuted(true) }
        // D31: unified live session honors `audioRetention` regardless of focused vs ambient origin.
        try mediaHost.startAudioCapture(
            isTemporary: temporary,
            conversationID: temporary ? nil : conversation.liveConversationID,
            sessionID: temporary ? nil : activeLiveSessionUUID,
            ramOnly: false,
            audioRetention: live.audioRetention
        )
        if recordingSecond == nil { recordingSecond = 0 }
    }

    func appendLiveEntry(_ kind: LiveTranscriptEntry.Kind, id: UUID = UUID()) {
        guard let sessionID = activeLiveSessionUUID else { return }
        if case .model = kind {
            // Model output goes through `appendLiveModelChunk` so per-unit slices stay in one turn entry.
        } else {
            finalizeActiveLiveModelEntry(interrupted: false)
        }
        conversation.appendLiveEntry(.init(id: id, elapsedSeconds: live.elapsedSeconds, kind: kind,
                                           sessionID: sessionID, startSeconds: recordingOffset, createdAt: .now))
    }

    func appendLiveModelChunk(_ text: String, mode: LiveOutputMode, endsTurn: Bool) {
        guard let sessionID = activeLiveSessionUUID else { return }
        if !text.isEmpty {
            if let activeID = live.activeModelEntryID,
               conversation.mutateLiveEntry(id: activeID, { existing in
                   guard case .model(let current, let interrupted) = existing.kind else { return existing }
                   return LiveTranscriptEntry(
                       id: existing.id,
                       elapsedSeconds: existing.elapsedSeconds,
                       kind: .model(text: current + text, interrupted: interrupted),
                       sessionID: existing.sessionID,
                       startSeconds: existing.startSeconds,
                       endSeconds: existing.endSeconds,
                       createdAt: existing.createdAt,
                       outputMode: existing.outputMode
                   )
               }) {
                live.unconfirmedModelEntryID = activeID
            } else {
                let entry = LiveTranscriptEntry(
                    elapsedSeconds: live.elapsedSeconds,
                    kind: .model(text: text, interrupted: false),
                    sessionID: sessionID,
                    startSeconds: recordingOffset,
                    createdAt: .now,
                    outputMode: mode
                )
                conversation.appendLiveEntry(entry)
                live.activeModelEntryID = entry.id
                live.unconfirmedModelEntryID = entry.id
            }
        }
        if endsTurn {
            live.activeModelEntryID = nil
        }
    }

    func finalizeActiveLiveModelEntry(interrupted: Bool) {
        let targetID = interrupted
            ? (live.activeModelEntryID ?? (live.playbackEnd != nil ? live.unconfirmedModelEntryID : nil))
            : nil
        live.activeModelEntryID = nil
        live.unconfirmedModelEntryID = nil
        guard interrupted, let targetID else { return }
        conversation.mutateLiveEntry(id: targetID) { existing in
            guard case .model(let text, _) = existing.kind else { return existing }
            return LiveTranscriptEntry(
                id: existing.id,
                elapsedSeconds: existing.elapsedSeconds,
                kind: .model(text: text, interrupted: true),
                sessionID: existing.sessionID,
                startSeconds: existing.startSeconds,
                endSeconds: existing.endSeconds,
                createdAt: existing.createdAt,
                outputMode: existing.outputMode
            )
        }
    }

    func closeLivePipeline(summary: LiveSessionSummary? = nil) {
        live.lifecycle = .ended
        pendingFirstRequest = nil
        cancelActiveToolAndRegistry()
        revokeCameraBorrow()
        activeLiveSessionHasCustomPrompt = false
        activeLiveSessionSceneTitle = nil
        activeLiveListenProbScaleChanged = false
        syncElapsedTimer()
        stopLiveHardwareAndBuffers()
        if let sessionID = activeLiveSessionUUID {
            let shouldFinalize = liveCaptureStarted && !conversation.liveSessionIsTemporary
            let recording = shouldFinalize ? mediaHost.finalizeRecording() : nil
            conversation.recordLiveCompletion(sessionID: sessionID, recording: recording, summary: summary)
        }
        if conversation.liveSessionIsTemporary, let liveID = conversation.liveConversationID,
           conversation.activeConversationID != liveID {
            overlays.clearConversation(liveID)
        }
        conversation.discardEndedBackgroundTemporaryLive()
        emitDiagnostic(.sessionEnded)
        activeLiveSessionUUID = nil
        recordingSecond = nil
        // Nothing listens once a 持续倾听 session ends (by 「关闭」, a failure or a forced switch), so the presence goes
        // off with it: no surface may keep showing it on. Pauses keep the session, so 「继续」 is unaffected.
        if live.liveSessionKind == .ambientListening, live.presenceMode == .continuousAmbient {
            live.presenceMode = .standby
            live.requiresManualPresenceResume = false
            live.stepDownReason = nil
            live.steppedDownFromMode = nil
            live.preLockPresenceMode = nil
            live.pendingAmbientReturnPrompt = nil
        }
        live.liveSessionKind = .focusedCall
        live.forceListen = false
        live.forceListenClearTask?.cancel()
        live.forceListenClearTask = nil
        live.micMutedBeforePushToListen = nil
        live.pauseReason = nil
        live.liveSessionID = nil
        live.startTask = nil
        live.pushState = .idle
        live.pendingPreemptionCount = 0
        live.pendingInputDrainCount = 0
        conversation.liveConversationID = nil
        conversation.liveSessionIsTemporary = false
        clearSessionToolTracking()
        live.resetPipeline(epoch: live.currentEpoch)
        reconcileCameraPresence()
    }
}
