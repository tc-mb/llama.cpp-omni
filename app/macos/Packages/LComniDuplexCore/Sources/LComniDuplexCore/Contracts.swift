import Foundation

// MARK: - Engine-Agnostic AssistantRuntime Contract

public enum ModelBundleState: Sendable, Equatable {
    case unloaded
    case loading(stage: String, progress: Double?)
    case loaded(modelName: String, helperFootprintBytes: UInt64?)
    case unloading
    case quarantined(reason: String, waitingForReap: Bool)
    case failed(reason: String)
}

public struct O5LoadOptions: Sendable, Equatable {
    public let token2WavSteps: Int
    public let useMmap: Bool
    public var expertSlots: Int { useMmap ? 0 : 256 }

    public init(token2WavSteps: Int = 5, useMmap: Bool = false) {
        self.token2WavSteps = token2WavSteps == 10 ? 10 : 5
        self.useMmap = useMmap
    }

    public func resolved(fiveStepAvailable: Bool, tenStepAvailable: Bool = true) -> Self {
        if !fiveStepAvailable {
            return Self(token2WavSteps: 10, useMmap: useMmap)
        }
        if !tenStepAvailable {
            return Self(token2WavSteps: 5, useMmap: useMmap)
        }
        return self
    }

    public func resolved(fiveStepAvailable: Bool, tenStepAvailable: Bool = true, policy: O5LoadingPolicy) -> O5ResolvedLoadConfig {
        policy.resolve(self, fiveStepAvailable: fiveStepAvailable, tenStepAvailable: tenStepAvailable)
    }
}

/// Engine-and-GGUF-derived loading policy for MiniCPM-Omni-5.
/// Separates user preferences (`O5LoadOptions`) from what the active engine + weights actually allow.
public enum O5LoadingPolicy: Codable, Sendable, Equatable {
    /// Engine supports toggling between LES expert streaming (256 slots) and full OS `mmap` (0 slots).
    case optionalMmap
    /// Engine requires LES expert streaming with a fixed slot bank (e.g. `llama.cpp-omni` `qwen35moe` LES).
    case requiredStreaming(slots: Int)
    /// Non-LES standard weights (no expert slot bank; `expertSlots == 0`).
    case standardWeights

    /// Whether the UI may allow toggling `useMmap` under this policy.
    public var allowsMmapToggle: Bool {
        if case .optionalMmap = self { true } else { false }
    }

    /// Resolves `O5LoadOptions` against this policy and 5-step/10-step cache availability so router reuse checks,
    /// memory estimation, actual engine load, and Developer Settings pending-reload checks compare one value.
    public func resolve(_ options: O5LoadOptions, fiveStepAvailable: Bool = true, tenStepAvailable: Bool = true) -> O5ResolvedLoadConfig {
        let steps: Int
        if !fiveStepAvailable {
            steps = 10
        } else if !tenStepAvailable {
            steps = 5
        } else {
            steps = options.token2WavSteps
        }
        switch self {
        case .optionalMmap:
            let useMmap = options.useMmap
            return O5ResolvedLoadConfig(
                token2WavSteps: steps,
                useMmap: useMmap,
                expertSlots: useMmap ? 0 : 256,
                policy: self
            )
        case .requiredStreaming(let slots):
            return O5ResolvedLoadConfig(
                token2WavSteps: steps,
                useMmap: false,
                expertSlots: max(1, slots),
                policy: self
            )
        case .standardWeights:
            return O5ResolvedLoadConfig(
                token2WavSteps: steps,
                useMmap: false,
                expertSlots: 0,
                policy: self
            )
        }
    }

    /// Human-readable explanation when `allowsMmapToggle == false`.
    public var restrictionNote: String? {
        switch self {
        case .optionalMmap:
            nil
        case .requiredStreaming(let slots):
            CoreL10n.string("当前引擎与权重组合必须使用 LES 专家流式加载（\(slots) 槽位），不支持切换为整文件 mmap。")
        case .standardWeights:
            CoreL10n.string("当前模型权重未启用 LES 专家分片，使用标准权重加载模式。")
        }
    }
}

/// Resolved O5 load configuration after applying `O5LoadingPolicy` and 5-step cache availability.
public struct O5ResolvedLoadConfig: Codable, Sendable, Equatable {
    public let token2WavSteps: Int
    public let useMmap: Bool
    public let expertSlots: Int
    public let policy: O5LoadingPolicy

    public init(token2WavSteps: Int, useMmap: Bool, expertSlots: Int, policy: O5LoadingPolicy) {
        self.token2WavSteps = token2WavSteps
        self.useMmap = useMmap
        self.expertSlots = expertSlots
        self.policy = policy
    }
}

public struct BundleLoadRequest: Sendable, Equatable {
    public let directoryURL: URL
    public let modelFilename: String
    public let params: DuplexTuningParams
    public let enableVision: Bool
    public var o5Options: O5LoadOptions

    public init(
        directoryURL: URL,
        modelFilename: String,
        params: DuplexTuningParams,
        enableVision: Bool = false,
        o5Options: O5LoadOptions = .init()
    ) {
        self.directoryURL = directoryURL
        self.modelFilename = modelFilename
        self.params = params
        self.enableVision = enableVision
        self.o5Options = o5Options
    }
}

public struct SessionStartRequest: Sendable, Equatable {
    public let sessionID: String
    public let systemPrompt: String
    public let params: DuplexTuningParams
    public let allowThink: Bool
    public let toolsJSON: String
    public let dateAnchor: String
    public let expandedNonSpokenBudget: Int32

    public init(
        sessionID: String,
        systemPrompt: String,
        params: DuplexTuningParams,
        allowThink: Bool = false,
        toolsJSON: String = "",
        dateAnchor: String = "",
        expandedNonSpokenBudget: Int32 = 64
    ) {
        self.sessionID = sessionID
        self.systemPrompt = systemPrompt
        self.params = params
        self.allowThink = allowThink
        self.toolsJSON = toolsJSON
        self.dateAnchor = dateAnchor
        self.expandedNonSpokenBudget = expandedNonSpokenBudget
    }
}

public enum RuntimeEvent: Sendable, Equatable {
    case bundleLoading(stage: String, progress: Double?)
    case bundleReady(modelName: String, helperFootprintBytes: UInt64?)
    /// A replacement released one model, not the other resident slots. Its successor may still fail.
    case residentModelReleased(id: String)
    case bundleUnloaded(helperFootprintBytes: UInt64?)
    case sessionReady(sessionID: String, kv: LiveKvTelemetry?, helperFootprintBytes: UInt64?, epoch: UInt64 = 0)
    /// One admission, including when offered as prefetch. Nil epoch is for unsequenced runtimes only.
    case inputCredit(nextUnitSeq: UInt64, prefetch: Bool, epoch: UInt64? = nil)
    /// Optional, ephemeral intent. No text, audio, credit or conversation commit.
    case speechPending(unitSeq: UInt64, epoch: UInt64, ticket: EngineTicket? = nil, trace: DecisionTrace? = nil)
    case decision(kind: DecisionOutcome, text: String, kv: LiveKvTelemetry?, metrics: LiveUnitMetrics?, unitSeq: UInt64? = nil, epoch: UInt64? = nil, ticket: EngineTicket? = nil, trace: DecisionTrace? = nil, outputMode: LiveOutputMode = .audio, toolCall: RuntimeToolCall? = nil)
    case unitMetrics(LiveUnitMetrics, helperFootprintBytes: UInt64?, unitSeq: UInt64? = nil, epoch: UInt64? = nil)
    case audioPCM24k(unitSeq: UInt64, epoch: UInt64, data: Data, final: Bool)
    case visionState(VisionRuntimeState, footprintBytes: UInt64?)
    case voiceState(VoiceRuntimeState, footprintBytes: UInt64?)
    case omniRuntimeUpdated(OmniRuntimeTelemetry?, kv: LiveKvTelemetry? = nil)
    case specialistRuntimeUpdated(SpecialistRuntimeTelemetry?)
    case playbackAcked(unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64, trace: PlaybackAckTrace? = nil)
    case textAcked(unitSeq: UInt64, epoch: UInt64, trace: PlaybackAckTrace? = nil)
    case turnTextDelta(messageID: UUID, delta: String, isThinking: Bool)
    case turnCompleted(messageID: UUID, metrics: TurnMetrics, footprintBytes: UInt64?)
    case specialistDispatchUpdated(messageID: UUID, step: SpecialistDispatchStep)
    case actionTraceAppended(messageID: UUID, item: ActionTraceItem)
    case interrupted(newEpoch: UInt64, trace: InterruptTrace? = nil)
    /// The call continues, but the engine cannot use the preceding conversation.
    case contextReset(epoch: UInt64)
    case suspended(kv: LiveKvTelemetry?, epoch: UInt64? = nil, trace: InterruptTrace? = nil)
    case resumed(kv: LiveKvTelemetry?, helperFootprintBytes: UInt64?, epoch: UInt64? = nil)
    case closed(sessionID: String, summary: LiveSessionSummary?, helperFootprintBytes: UInt64?)
    case diagnostic(RuntimeDiagnostic)
    case commandRejected(op: String, reason: String)
    case faulted(quarantined: Bool, reason: String)
    case processReaped
}

public struct RecordingPlaybackProgress: Sendable, Equatable {
    public let recordingID: UUID
    public let isPlaying: Bool
    public let elapsedSeconds: Double
    public let durationSeconds: Double

    public init(recordingID: UUID, isPlaying: Bool, elapsedSeconds: Double, durationSeconds: Double) {
        self.recordingID = recordingID
        self.isPlaying = isPlaying
        self.elapsedSeconds = elapsedSeconds
        self.durationSeconds = durationSeconds
    }

    public var progress: Double {
        guard durationSeconds > 0 else { return 0 }
        return min(1, max(0, elapsedSeconds / durationSeconds))
    }
}

public enum DecisionOutcome: String, Codable, Sendable, Equatable {
    case listen
    case speak
    case listenWithTail
}

/// On-device inference contract. The App adapter keeps engine types and wire formats out of Core.
@MainActor
public protocol AssistantRuntime: AnyObject {
    var capabilities: Set<RuntimeCapability> { get }
    /// Truthful runtime provenance for diagnostic timelines (defaults to `.simulated`).
    var runtimeProvenance: RuntimeProvenance { get }
    /// A still belongs to the next real microphone interval, not a separate synthetic utterance.
    var pairsStillWithAudio: Bool { get }
    /// Whether the loaded engine natively supports 5-track `input_event` / `configureSession`.
    var supportsFiveTrack: Bool { get }
    /// Whether the loaded engine natively supports silent `LiveOutputMode.text` turns and `skipStartupForceListen`.
    var supportsTextOutput: Bool { get }
    var onEvent: (@MainActor (RuntimeEvent) -> Void)? { get set }

    func loadBundle(_ request: BundleLoadRequest) async throws
    func unloadBundle() async throws
    func startLiveSession(_ request: SessionStartRequest) async throws
    func configureLiveSession(_ config: LiveSessionSystemConfig) async throws
    func pushInputEvent(_ event: LiveInputEvent) async throws
    func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool) async throws
    func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool, options: LiveUnitOptions) async throws
    func pushMediaUnit(pcm16k: Data?, imageJPEG: Data?, maxSliceNums: Int, userText: String?, forceListen: Bool) async throws
    func pushMediaUnit(pcm16k: Data?, imageJPEG: Data?, maxSliceNums: Int, userText: String?, forceListen: Bool, options: LiveUnitOptions) async throws
    func setVoice(_ profile: VoiceProfileRequest) async throws
    func interrupt() async throws
    func setForceListen(_ enabled: Bool) async throws
    func updateLiveParams(listenProbScale: Double) async throws
    func suspend() async throws
    func resume() async throws
    /// On success publish the session's terminal `.closed` event before returning.
    func finish() async throws
    func abortAndTerminate() async
    /// Reports cumulative frames actually rendered for this unit, not enqueued frames.
    func ackPlayback(unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64) async throws
    /// Explicitly confirms a completed text turn after Core/App accepts the final text.
    func ackText(unitSeq: UInt64, epoch: UInt64) async throws
    func setVisionEnabled(_ enabled: Bool) async throws
    func setVisionTier(_ tier: VisionTier, stride: Int?) async throws
    func setVisionPolicy(_ policy: VisionPolicyConfig) async throws
    func setPressure(_ level: PressureLevel) async throws
    /// Accepts a request; deltas and completion may arrive before or after this method returns.
    func sendTurnMessage(_ request: TurnMessageRequest) async throws
    /// Returns after the compute slot is drained, so a new turn or profile can safely use it (I4).
    func cancelTurnGeneration() async
    /// Profile-aware runtimes must release incompatible resident weights before loading the new profile.
    /// Emit `bundleReady` only when the new profile is usable for live inference.
    func selectModelProfile(_ profile: ModelProfile) async throws
    /// Whether this runtime supports keeping an Omni duplex bundle resident while dispatching
    /// turn-based LES specialists (e.g. 32 GiB+ dual-engine router). Defaults to `false`.
    var supportsCoResidentSpecialists: Bool { get }
    /// Whether turn-based specialists run in a separate helper process (`omni-turnbased-helper`). Defaults to `false`.
    var usesSeparateSpecialistProcess: Bool { get }
    /// Whether reminder workflows and reminder copy are active for this runtime. Defaults to `supportsFiveTrack`.
    var supportsReminders: Bool { get }
    /// Whether document attachments (e.g. PDF) are accepted by this runtime. Defaults to `false`.
    var supportsDocumentAttachments: Bool { get }
    /// Engine-and-GGUF loading policy for MiniCPM-Omni-5. Defaults to `.optionalMmap`.
    var o5LoadingPolicy: O5LoadingPolicy { get }
    /// Non-destructively dispatches a turn-based subtask to a specialist profile without unloading
    /// a co-resident Omni bundle when `supportsCoResidentSpecialists` is `true`.
    func dispatchSpecialistTurn(_ request: TurnMessageRequest, specialist: ModelProfile) async throws
}

public extension AssistantRuntime {
    var runtimeProvenance: RuntimeProvenance { .simulated }
    var pairsStillWithAudio: Bool { false }
    var supportsFiveTrack: Bool { false }
    var supportsTextOutput: Bool { false }
    var supportsCoResidentSpecialists: Bool { false }
    var usesSeparateSpecialistProcess: Bool { false }
    var supportsReminders: Bool { supportsFiveTrack }
    var supportsDocumentAttachments: Bool { false }
    var o5LoadingPolicy: O5LoadingPolicy { .optionalMmap }
    func configureLiveSession(_ config: LiveSessionSystemConfig) async throws {
        throw StoreActionRejection.capabilityUnavailable(.duplexTextInject)
    }
    func pushInputEvent(_ event: LiveInputEvent) async throws {
        throw StoreActionRejection.capabilityUnavailable(.duplexTextInject)
    }
    func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool, options: LiveUnitOptions) async throws {
        try await pushAudioUnit(pcm16k, imageJPEG: imageJPEG, forceListen: forceListen)
    }
    func pushMediaUnit(pcm16k: Data?, imageJPEG: Data?, maxSliceNums: Int, userText: String?, forceListen: Bool) async throws {
        guard let pcm16k else { throw StoreActionRejection.capabilityUnavailable(.duplexTextInject) }
        try await pushAudioUnit(pcm16k, imageJPEG: imageJPEG, forceListen: forceListen)
    }
    func pushMediaUnit(pcm16k: Data?, imageJPEG: Data?, maxSliceNums: Int, userText: String?, forceListen: Bool, options: LiveUnitOptions) async throws {
        if let pcm16k {
            try await pushAudioUnit(pcm16k, imageJPEG: imageJPEG, forceListen: forceListen, options: options)
        } else {
            try await pushMediaUnit(pcm16k: nil, imageJPEG: imageJPEG, maxSliceNums: maxSliceNums, userText: userText, forceListen: forceListen)
        }
    }
    func setVoice(_ profile: VoiceProfileRequest) async throws {
        throw StoreActionRejection.capabilityUnavailable(.voiceCloning)
    }
    func ackPlayback(unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64) async throws {}
    func ackText(unitSeq: UInt64, epoch: UInt64) async throws {}
    func setVisionEnabled(_ enabled: Bool) async throws {
        try await setVisionTier(enabled ? .full : .audioOnly, stride: nil)
    }
    func setVisionTier(_ tier: VisionTier, stride: Int?) async throws {}
    func setVisionPolicy(_ policy: VisionPolicyConfig) async throws {}
    func setPressure(_ level: PressureLevel) async throws {}
    func sendTurnMessage(_ request: TurnMessageRequest) async throws {
        throw StoreActionRejection.capabilityUnavailable(.turnBasedText)
    }
    func cancelTurnGeneration() async {}
    func selectModelProfile(_ profile: ModelProfile) async throws {}
    func dispatchSpecialistTurn(_ request: TurnMessageRequest, specialist: ModelProfile) async throws {
        try await sendTurnMessage(request)
    }
}

// MARK: - Authoritative Hardware MediaHost Contract (L1 / L3 / I5 / I9)

public enum AudioOutputRoute: String, Sendable, Equatable {
    case privateHeadphones
    case builtInSpeaker
    case externalSpeaker
    case unknown

    public var isPrivate: Bool { self == .privateHeadphones }
}

public enum AudioRouteTransition: Sendable, Equatable {
    case privateToPublic(from: AudioOutputRoute, to: AudioOutputRoute)
    case publicToPrivate(from: AudioOutputRoute, to: AudioOutputRoute)
    case unchanged(AudioOutputRoute)

    public static func classify(from previous: AudioOutputRoute, to current: AudioOutputRoute) -> AudioRouteTransition {
        if previous.isPrivate && !current.isPrivate && current != .unknown {
            return .privateToPublic(from: previous, to: current)
        }
        if !previous.isPrivate && current.isPrivate {
            return .publicToPrivate(from: previous, to: current)
        }
        return .unchanged(current)
    }
}

/// Authoritative hardware capture truth driving Invariant L1 across all four channels.
public struct HardwareCaptureTruth: Sendable, Equatable {
    public var micCapturing: Bool
    public var screenSending: Bool
    public var cameraSending: Bool
    public var systemAudioCapturing: Bool

    public init(
        micCapturing: Bool = false,
        screenSending: Bool = false,
        cameraSending: Bool = false,
        systemAudioCapturing: Bool = false
    ) {
        self.micCapturing = micCapturing
        self.screenSending = screenSending
        self.cameraSending = cameraSending
        self.systemAudioCapturing = systemAudioCapturing
    }

    public var isAnyCapturing: Bool { micCapturing || screenSending || cameraSending || systemAudioCapturing }
}

@MainActor
public protocol MediaHost: AnyObject {
    var captureTruth: HardwareCaptureTruth { get }
    var currentOutputRoute: AudioOutputRoute { get }
    /// Truthful capture/render provenance for diagnostics (defaults to `.simulated`).
    var captureProvenance: CaptureProvenance { get }
    var renderProvenance: RenderProvenance { get }
    /// `true` when the host reliably invokes `onPlaybackFlushedObserved` for every actual flush of an active graph.
    /// Defaults to `false` for unobservable test doubles so Core never fabricates a `.playbackFlushed` event.
    var reportsPlaybackFlush: Bool { get }
    var onCaptureTruthChanged: (@MainActor (HardwareCaptureTruth) -> Void)? { get set }
    var onRouteTransition: (@MainActor (AudioRouteTransition) -> Void)? { get set }
    var onWaveSample: (@MainActor (WaveLevelSample) -> Void)? { get set }
    /// Atomic paired delivery of `WaveLevelSample` and its meter/render freshness observation.
    /// Hosts implementing this should invoke it instead of `onWaveSample` when non-nil.
    var onWaveSampleObserved: (@MainActor (_ sample: WaveLevelSample, _ observation: CaptureMeterObservation?) -> Void)? { get set }
    /// One second of mono PCM16LE at 16 kHz, from the authoritative capture path.
    var onCapturedAudioUnit: (@MainActor (Data) -> Void)? { get set }
    /// Atomic paired delivery of a captured 16 kHz audio unit and its sample-range/provenance metadata.
    var onCapturedAudioUnitObserved: (@MainActor (_ data: Data, _ metadata: CapturedAudioMetadata?) -> Void)? { get set }
    var onPlayedFramesAdvanced: (@MainActor (_ unitSeq: UInt64, _ epoch: UInt64, _ playedFrames: UInt64) -> Void)? { get set }
    /// Atomic paired delivery of playback progress and render-ring diagnostics.
    var onPlayedFramesObserved: (@MainActor (_ unitSeq: UInt64, _ epoch: UInt64, _ playedFrames: UInt64, _ render: RenderAdvanceMetadata?) -> Void)? { get set }
    /// Optional diagnostic notification emitted synchronously when queued playback is flushed.
    var onPlaybackFlushedObserved: (@MainActor (_ finalUnitSeq: UInt64?, _ finalEpoch: UInt64?, _ finalPlayedFrames: UInt64?, _ render: RenderAdvanceMetadata?) -> Void)? { get set }
    /// Local Vision presence-sensing observations from the camera (`live-session.md` §3, RAM-only).
    var onDeskPresenceObservation: (@MainActor (DeskPresenceObservation) -> Void)? { get set }
    /// Fired when active audio capture stops unexpectedly (e.g. engine stop or mid-call TCC revocation, `L1`).
    var onCaptureInterrupted: (@MainActor (String) -> Void)? { get set }

    func startAudioCapture(isTemporary: Bool) throws
    func startAudioCapture(isTemporary: Bool, conversationID: UUID?, sessionID: UUID?) throws
    /// Extended capture entry point supporting RAM-only ambient listening and 3-track retention switches.
    func startAudioCapture(
        isTemporary: Bool,
        conversationID: UUID?,
        sessionID: UUID?,
        ramOnly: Bool,
        audioRetention: AudioRetentionPolicy
    ) throws
    func pauseAudioCapture()
    func resumeAudioCapture() throws
    func stopAudioCapture()
    func setMicMuted(_ muted: Bool)
    /// Explicit release only. Atomically close input and return undelivered live PCM16k in order.
    /// Only the last block may be short. Never drain recording or ambient history here.
    func finishMicrophoneTurn() -> [Data]
    /// Diagnostic variant returning undelivered live blocks paired with their 16 kHz sample ranges.
    func finishMicrophoneTurnObserved() -> [(data: Data, metadata: CapturedAudioMetadata?)]
    func enqueueModelPlayback(_ pcm24k: Data, unitSeq: UInt64, epoch: UInt64, isFinal: Bool)
    /// Stops playback synchronously. Any final observed advance must be delivered before returning.
    func flushPlaybackImmediately()
    func finalizeRecording() -> DualTrackRecordingRef?
    func reclaimRecording(_ ref: DualTrackRecordingRef)
    /// Starts low-rate RAM-only camera presence sensing (lights `L1` camera truth while running).
    func startCameraPresenceSensing(deviceUniqueID: String?) throws
    /// Stops camera presence sensing immediately and extinguishes `L1` camera truth.
    func stopCameraPresenceSensing()
    /// Cancels any in-flight one-shot camera still capture immediately.
    func cancelCameraStillCapture()
}

public extension MediaHost {
    var captureProvenance: CaptureProvenance { .simulated }
    var renderProvenance: RenderProvenance { .simulated }
    var reportsPlaybackFlush: Bool { false }
    var onWaveSampleObserved: (@MainActor (_ sample: WaveLevelSample, _ observation: CaptureMeterObservation?) -> Void)? {
        get { nil }
        set {}
    }
    var onCapturedAudioUnitObserved: (@MainActor (_ data: Data, _ metadata: CapturedAudioMetadata?) -> Void)? {
        get { nil }
        set {}
    }
    var onPlayedFramesObserved: (@MainActor (_ unitSeq: UInt64, _ epoch: UInt64, _ playedFrames: UInt64, _ render: RenderAdvanceMetadata?) -> Void)? {
        get { nil }
        set {}
    }
    var onPlaybackFlushedObserved: (@MainActor (_ finalUnitSeq: UInt64?, _ finalEpoch: UInt64?, _ finalPlayedFrames: UInt64?, _ render: RenderAdvanceMetadata?) -> Void)? {
        get { nil }
        set {}
    }
    var onDeskPresenceObservation: (@MainActor (DeskPresenceObservation) -> Void)? {
        get { nil }
        set {}
    }
    var onCaptureInterrupted: (@MainActor (String) -> Void)? {
        get { nil }
        set {}
    }

    func startCameraPresenceSensing(deviceUniqueID: String?) throws {}
    func stopCameraPresenceSensing() {}
    func cancelCameraStillCapture() {}
    func startAudioCapture(isTemporary: Bool, conversationID: UUID?, sessionID: UUID?) throws {
        try startAudioCapture(isTemporary: isTemporary)
    }

    func startAudioCapture(
        isTemporary: Bool,
        conversationID: UUID?,
        sessionID: UUID?,
        ramOnly: Bool,
        audioRetention: AudioRetentionPolicy
    ) throws {
        let bypassDisk = isTemporary || ramOnly || !audioRetention.retainsAnyTrack
        try startAudioCapture(
            isTemporary: bypassDisk,
            conversationID: bypassDisk ? nil : conversationID,
            sessionID: bypassDisk ? nil : sessionID
        )
    }

    func pauseAudioCapture() { stopAudioCapture() }
    func resumeAudioCapture() throws { try startAudioCapture(isTemporary: false) }
    func finishMicrophoneTurn() -> [Data] {
        setMicMuted(true)
        return [] // Unbuffered hosts have already delivered all authorized samples.
    }
    func finishMicrophoneTurnObserved() -> [(data: Data, metadata: CapturedAudioMetadata?)] {
        finishMicrophoneTurn().map { ($0, nil) }
    }
}
