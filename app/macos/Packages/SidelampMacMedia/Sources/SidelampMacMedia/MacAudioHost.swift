import AVFoundation
import CoreAudio
import Foundation
import SidelampDuplexCore
import OSLog

@MainActor
protocol AudioCaptureBackend: AnyObject {
    var captureProvenance: CaptureProvenance { get }
    var renderProvenance: RenderProvenance { get }
    func startRouteObserving(_ onChange: @escaping @MainActor (AudioOutputDeviceSnapshot) -> Void) -> OSStatus
    func stopRouteObserving()
    func currentDefaultOutput() -> AudioOutputDeviceSnapshot
    func microphoneAuthorizationStatus() -> AVAuthorizationStatus
    func requestMicrophoneAccess(_ handler: @escaping @Sendable (Bool) -> Void)
    func startGraph(muted: Bool, recordsMicrophone: Bool, recordsPlayback: Bool) throws -> any AudioCaptureGraphHandle
}

extension AudioCaptureBackend {
    var captureProvenance: CaptureProvenance { .simulated }
    var renderProvenance: RenderProvenance { .simulated }
}

@MainActor
private final class LiveAudioCaptureBackend: AudioCaptureBackend {
    var captureProvenance: CaptureProvenance { .hardwareTap }
    var renderProvenance: RenderProvenance { .audioSourceNodeCallback }
    private var routeObserver: CoreAudioRouteObserver?

    func startRouteObserving(_ onChange: @escaping @MainActor (AudioOutputDeviceSnapshot) -> Void) -> OSStatus {
        if routeObserver == nil {
            routeObserver = CoreAudioRouteObserver(onChange: onChange)
        }
        return routeObserver?.startObserving() ?? OSStatus(kAudioHardwareUnspecifiedError)
    }

    func stopRouteObserving() {
        routeObserver?.stop()
    }

    func currentDefaultOutput() -> AudioOutputDeviceSnapshot {
        CoreAudioRouteInspector.currentDefaultOutput()
    }

    func microphoneAuthorizationStatus() -> AVAuthorizationStatus {
        AVCaptureDevice.authorizationStatus(for: .audio)
    }

    func requestMicrophoneAccess(_ handler: @escaping @Sendable (Bool) -> Void) {
        AVCaptureDevice.requestAccess(for: .audio, completionHandler: handler)
    }

    func startGraph(muted: Bool, recordsMicrophone: Bool, recordsPlayback: Bool) throws -> any AudioCaptureGraphHandle {
        try AudioEngineGraph.start(muted: muted, recordsMicrophone: recordsMicrophone, recordsPlayback: recordsPlayback)
    }

    isolated deinit { stopRouteObserving() }
}

/// Owns the capture graph, hardware route policy boundary (L3), external audio contention monitor,
/// in-RAM ambient rolling catch-up buffer, and ordinary-session per-track recording (I5/I9).
@MainActor
public final class MacAudioHost: MediaHost {
    public private(set) var captureTruth = HardwareCaptureTruth()
    public private(set) var currentOutputRoute: AudioOutputRoute
    public var captureProvenance: CaptureProvenance { backend.captureProvenance }
    public var renderProvenance: RenderProvenance { backend.renderProvenance }
    public var reportsPlaybackFlush: Bool { true }
    /// Whether the active hardware audio graph currently has voice processing (VPIO AEC) enabled.
    public var isVoiceProcessingEnabled: Bool { graph?.voiceProcessingEnabled ?? false }
    public private(set) var captureMode: AudioCaptureMode = .focusedCall
    public private(set) var isYieldedForContention = false
    public var trackRetentionPolicy: AudioTrackRetentionPolicy
    public var ambientCatchUpEnabled = true
    public var autoYieldAmbientOnContention = true

    /// Lock-safe, strictly RAM-only circular PCM16LE catch-up buffer (15 / 30 / 60s, default 30s).
    public let ambientBuffer: AmbientAudioRingBuffer
    /// Latest external audio contention state from the CoreAudio contention monitor.
    public var currentContentionState: AudioContentionState { contentionMonitor.state }
    /// Policy governing which external processes count as call/meeting/mic contention.
    public var contentionPolicy: AudioContentionPolicy {
        get { contentionMonitor.policy }
        set { contentionMonitor.policy = newValue }
    }

    public var onCaptureTruthChanged: (@MainActor (HardwareCaptureTruth) -> Void)?
    public var onRouteTransition: (@MainActor (AudioRouteTransition) -> Void)?
    public var onAudioContentionChanged: (@MainActor (AudioContentionState) -> Void)?
    public var onWaveSample: (@MainActor (WaveLevelSample) -> Void)?
    public var onWaveSampleObserved: (@MainActor (_ sample: WaveLevelSample, _ observation: CaptureMeterObservation?) -> Void)?
    public var onCapturedAudioUnit: (@MainActor (Data) -> Void)?
    public var onCapturedAudioUnitObserved: (@MainActor (_ data: Data, _ metadata: CapturedAudioMetadata?) -> Void)?
    public var onPlayedFramesAdvanced: (@MainActor (UInt64, UInt64, UInt64) -> Void)?
    public var onPlayedFramesObserved: (@MainActor (_ unitSeq: UInt64, _ epoch: UInt64, _ playedFrames: UInt64, _ render: RenderAdvanceMetadata?) -> Void)?
    public var onPlaybackFlushedObserved: (@MainActor (_ finalUnitSeq: UInt64?, _ finalEpoch: UInt64?, _ finalPlayedFrames: UInt64?, _ render: RenderAdvanceMetadata?) -> Void)?
    /// Optional hook receiving drained post-render 24 kHz PCM (including silence) whenever the model track is retained.
    public var onRenderedAudioChunk: (@MainActor (Data) -> Void)?
    public var onDeskPresenceObservation: (@MainActor (DeskPresenceObservation) -> Void)?
    public var onCaptureInterrupted: (@MainActor (String) -> Void)?
    /// Invoked synchronously on `@MainActor` at the very start of `handleSecurityBoundaryEvent(_:)`
    /// before hardware capture/playback are paused or flushed (must remain non-blocking; no disk `sync`).
    public var onWillHandleSecurityBoundary: (@MainActor (AmbientBufferClearReason) -> Void)?
    /// Optional predicate returning `true` while Core still has any unconfirmed playback tail/ack (`H3`).
    public var hasUnconfirmedPlaybackProvider: (@MainActor () -> Bool)?
    /// Optional predicate checked before and right after `SCShareableContent` suspension in `captureLiveScreenJPEG` (`H5`).
    public var canCaptureScreen: (@MainActor @Sendable () -> Bool)?

    typealias ScreenCaptureProvider = @MainActor (_ willCapture: @escaping @MainActor @Sendable () throws -> Void) async throws -> Data

    private let recorder: DualTrackRecorder
    private let backend: any AudioCaptureBackend
    private let contentionMonitor: AudioContentionMonitor
    private let cameraSensor: MacCameraPresenceSensor
    private let screenCapture: ScreenCaptureProvider
    private struct PlaybackUnitKey: Hashable { let unitSeq: UInt64; let epoch: UInt64 }
    private var cameraFrames: CameraFrames?
    private var pendingCameraRequestID: UUID?
    private var cameraGeneration: UInt64 = 0
    private var screenCaptureGeneration: UInt64 = 0
    private var cameraRunning = false
    private var requestingScreen = false
    private var graph: (any AudioCaptureGraphHandle)?
    private var meter: Task<Void, Never>?
    var disablesMeterTimerForTesting = false
    var nowProvider: () -> ContinuousClock.Instant = { .now }
    private var recentSelfHealTimestamps: [ContinuousClock.Instant] = []
    private var unconfirmedPlaybackFrames: [PlaybackUnitKey: UInt64] = [:]
    private var lastRouteTransitionWasPrivateToPublic = false
    private(set) var captureGeneration: UInt64 = 0
    private(set) var diagnosticAudioContinuityGeneration: UInt64 = 0
    private var lastTapContinuityGeneration: UInt64 = 0
    private var isMicMuted = false
    private var isTemporary = true
    private var activeRetentionPolicy: AudioTrackRetentionPolicy
    private var conversationID: UUID?
    private var sessionID: UUID?
    private var micAuthorized = false
    private var lastKnownRoute: AudioOutputRoute
    private var lastUserLevel = 0.0
    private var lastCaptureBlockSeq: UInt64 = 0
    private var lastCaptureSampleRange: AudioSampleRange?
    private var lastCapturedSamples16k: UInt64 = 0
    private var lastCaptureHostTime: UInt64?
    private static let logger = Logger(subsystem: "dev.icebluesakura.sidelamp.macos", category: "MacAudioHost")

    private var shouldRecordToDisk: Bool {
        !isTemporary && captureMode.allowsDiskRecording && activeRetentionPolicy.isAnyEnabled
    }

    private var shouldWriteUserTrackToDisk: Bool {
        shouldRecordToDisk && activeRetentionPolicy.userMic
    }

    private var shouldWriteModelTrackToDisk: Bool {
        shouldRecordToDisk && activeRetentionPolicy.modelVoice
    }

    private var shouldWriteSystemTrackToDisk: Bool {
        shouldRecordToDisk && activeRetentionPolicy.systemAudio
    }

    public convenience init(
        recordingsDirectory: URL,
        conversationsDirectory: URL? = nil,
        ambientBufferDuration: AmbientBufferDuration = .defaultDuration,
        trackRetentionPolicy: AudioTrackRetentionPolicy = .all
    ) {
        self.init(
            recordingsDirectory: recordingsDirectory,
            conversationsDirectory: conversationsDirectory,
            ambientBufferDuration: ambientBufferDuration,
            trackRetentionPolicy: trackRetentionPolicy,
            backend: LiveAudioCaptureBackend(),
            contentionProvider: nil,
            contentionPolicy: .default
        )
    }

    init(
        recordingsDirectory: URL,
        conversationsDirectory: URL? = nil,
        ambientBufferDuration: AmbientBufferDuration = .defaultDuration,
        trackRetentionPolicy: AudioTrackRetentionPolicy = .all,
        backend: any AudioCaptureBackend,
        contentionProvider: (any AudioContentionSnapshotProviding)? = nil,
        contentionPolicy: AudioContentionPolicy = .default,
        cameraSensor: MacCameraPresenceSensor? = nil,
        screenCapture: ScreenCaptureProvider? = nil
    ) {
        self.backend = backend
        self.recorder = DualTrackRecorder(baseDirectory: recordingsDirectory, conversationsDirectory: conversationsDirectory)
        self.trackRetentionPolicy = trackRetentionPolicy
        self.activeRetentionPolicy = trackRetentionPolicy
        self.ambientBuffer = AmbientAudioRingBuffer(duration: ambientBufferDuration)
        self.contentionMonitor = AudioContentionMonitor(provider: contentionProvider, policy: contentionPolicy)
        self.cameraSensor = cameraSensor ?? MacCameraPresenceSensor()
        self.screenCapture = screenCapture ?? { willCapture in
            try await ScreenFrameCapture.captureDisplayJPEG(willCapture: willCapture)
        }

        let route = backend.currentDefaultOutput().route
        self.currentOutputRoute = route
        self.lastKnownRoute = route

        _ = backend.startRouteObserving { [weak self] snapshot in
            self?.applyRoute(snapshot.route)
        }
        self.contentionMonitor.onStateChanged = { [weak self] state in
            self?.handleContentionStateChanged(state)
        }
        _ = self.contentionMonitor.startObserving()

        self.cameraSensor.onCaptureStateChanged = { [weak self] _ in
            self?.updateCaptureTruth()
        }
        self.cameraSensor.onObservation = { [weak self] observation in
            self?.onDeskPresenceObservation?(observation)
        }
    }

    private func refreshRoute() { applyRoute(backend.currentDefaultOutput().route) }

    private func applyRoute(_ next: AudioOutputRoute) {
        guard next != currentOutputRoute else { return }
        // HAL can briefly report no device while switching: do not lose a prior private route.
        let transition = AudioRouteTransition.classify(from: lastKnownRoute, to: next)
        currentOutputRoute = next
        if next != .unknown { lastKnownRoute = next }
        if case .privateToPublic = transition {
            lastRouteTransitionWasPrivateToPublic = true
            flushPlaybackImmediately()
        } else if next != .unknown {
            lastRouteTransitionWasPrivateToPublic = false
        }
        onRouteTransition?(transition)
    }

    private func handleContentionStateChanged(_ state: AudioContentionState) {
        if state.isContended, autoYieldAmbientOnContention, captureMode == .ambientRAMOnly, graph?.isRunning == true {
            yieldAmbientForContention()
        }
        onAudioContentionChanged?(state)
    }

    public func startAudioCapture(isTemporary: Bool) throws {
        try startAudioCapture(isTemporary: isTemporary, conversationID: nil, sessionID: nil, mode: .focusedCall, retentionPolicy: nil)
    }

    public func startAudioCapture(isTemporary: Bool, conversationID: UUID?, sessionID: UUID?) throws {
        try startAudioCapture(isTemporary: isTemporary, conversationID: conversationID, sessionID: sessionID, mode: .focusedCall, retentionPolicy: nil)
    }

    /// Starts hardware capture in either `.focusedCall` (per-track disk recording for ordinary calls,
    /// physically bypassed for temporary chats I5) or `.ambientRAMOnly` (RAM-only streaming with zero disk writes).
    public func startAudioCapture(
        isTemporary: Bool,
        conversationID: UUID? = nil,
        sessionID: UUID? = nil,
        mode: AudioCaptureMode,
        retentionPolicy: AudioTrackRetentionPolicy? = nil
    ) throws {
        let effectiveRetention = retentionPolicy ?? trackRetentionPolicy
        if graph?.isRunning == true,
           !isYieldedForContention,
           self.isTemporary == isTemporary,
           self.conversationID == conversationID,
           self.sessionID == sessionID,
           self.captureMode == mode,
           self.activeRetentionPolicy == effectiveRetention {
            return
        }

        stopAudioCapture()
        self.isTemporary = isTemporary
        self.conversationID = conversationID
        self.sessionID = sessionID
        self.captureMode = mode
        self.activeRetentionPolicy = effectiveRetention
        self.isYieldedForContention = false
        recentSelfHealTimestamps.removeAll()

        let contentionStatus = contentionMonitor.startObserving()
        if contentionStatus != noErr {
            Self.logger.warning("CoreAudio contention monitor unavailable (OSStatus \(contentionStatus, privacy: .public))")
        }

        if mode == .ambientRAMOnly, autoYieldAmbientOnContention, contentionMonitor.refresh().isContended {
            ambientBuffer.clear()
            isYieldedForContention = true
            updateCaptureTruth()
            return
        }

        try startCaptureGraph(openRecorder: true)
    }

    /// Starts continuous ambient listening in RAM-only mode (zero disk writes) with optional catch-up window update.
    public func startAmbientListening(isTemporary: Bool = false, bufferDuration: AmbientBufferDuration? = nil) throws {
        if let bufferDuration {
            ambientBuffer.setDuration(bufferDuration)
        }
        try startAudioCapture(
            isTemporary: isTemporary,
            conversationID: nil,
            sessionID: nil,
            mode: .ambientRAMOnly,
            retentionPolicy: .disabled
        )
    }

    public func pauseAudioCapture() {
        advanceHardwareCaptureGeneration()
        cancelCameraStillCapture()
        cancelScreenCapture()
        meter?.cancel()
        meter = nil
        micAuthorized = false
        if let graph {
            graph.stop()
            flushPlaybackImmediately()
            let recorded = graph.drainMicrophone(includeRecordingTail: true).recording
            if shouldWriteUserTrackToDisk {
                recorder.appendMicrophoneBatch(recorded)
            }
            self.graph = nil
        }
        unconfirmedPlaybackFrames.removeAll()
        clearCachedCaptureMeter(resetTotals: true)
        ambientBuffer.clear()
        recorder.pause()
        updateCaptureTruth()
    }

    public func resumeAudioCapture() throws {
        if graph?.isRunning == true { return }
        if captureMode == .ambientRAMOnly, autoYieldAmbientOnContention, contentionMonitor.refresh().isContended {
            ambientBuffer.clear()
            isYieldedForContention = true
            updateCaptureTruth()
            return
        }
        isYieldedForContention = false
        recentSelfHealTimestamps.removeAll()
        if shouldRecordToDisk && !recorder.hasActiveSession {
            try startCaptureGraph(openRecorder: true)
        } else {
            try startCaptureGraph(openRecorder: false)
            if shouldRecordToDisk {
                recorder.resume()
            }
        }
    }

    /// Explicitly attempts to resume capture after an automatic contention yield (respecting L2 confirmation).
    /// Returns `false` if external audio contention is still active.
    @discardableResult
    public func resumeAfterContention() throws -> Bool {
        guard !contentionMonitor.refresh().isContended else {
            isYieldedForContention = true
            updateCaptureTruth()
            return false
        }
        isYieldedForContention = false
        try resumeAudioCapture()
        return graph?.isRunning == true
    }

    public func stopAudioCapture() {
        advanceHardwareCaptureGeneration()
        cancelCameraStillCapture()
        cancelScreenCapture()
        meter?.cancel()
        meter = nil
        micAuthorized = false
        if let graph {
            graph.stop()
            flushPlaybackImmediately()
            let recorded = graph.drainMicrophone(includeRecordingTail: true).recording
            if shouldWriteUserTrackToDisk {
                recorder.appendMicrophoneBatch(recorded)
            }
            self.graph = nil
        }
        unconfirmedPlaybackFrames.removeAll()
        recentSelfHealTimestamps.removeAll()
        clearCachedCaptureMeter(resetTotals: true)
        ambientBuffer.clear()
        isYieldedForContention = false
        recorder.pause()
        updateCaptureTruth()
    }

    /// Immediately zeroes the in-RAM ambient catch-up buffer and enforces capture pause/stop
    /// at security or privacy boundaries (lock, stop, temp-exit, audio contention).
    public func handleSecurityBoundaryEvent(_ reason: AmbientBufferClearReason) {
        onWillHandleSecurityBoundary?(reason)
        ambientBuffer.clear()
        switch reason {
        case .screenLocked, .appLocked, .sessionPaused:
            cameraSensor.stop()
            pauseAudioCapture()
        case .sessionStopped:
            cameraSensor.stop()
            stopAudioCapture()
        case .temporarySessionEntered, .temporarySessionExited:
            if isTemporary || reason == .temporarySessionExited {
                stopAudioCapture()
            }
        case .audioContention:
            cameraSensor.stop()
            yieldAmbientForContention()
        case .manual:
            break
        }
    }

    /// Extracts recent ambient PCM16LE audio purely in RAM without creating or writing any disk files.
    public func extractAmbientCatchUpPCM16k(
        lastSeconds: Double? = nil,
        clearAfterExtract: Bool = false
    ) -> AmbientAudioSnapshot {
        ambientBuffer.extractSnapshot(lastSeconds: lastSeconds, clearAfterExtract: clearAfterExtract)
    }

    /// Immediately zeroes and empties the in-RAM ambient rolling catch-up buffer.
    public func clearAmbientBuffer() {
        ambientBuffer.clear()
    }

    /// Forwards co-listened system audio PCM16k to the active focused-call recorder when `systemAudio`
    /// retention is enabled. Physically ignored for temporary chats (I5), ambient RAM-only mode, and disabled tracks.
    public func appendSystemAudioPCM16k(_ data: Data) {
        guard shouldWriteSystemTrackToDisk else { return }
        recorder.appendSystemPCM16k(data)
    }

    private func yieldAmbientForContention() {
        advanceHardwareCaptureGeneration()
        cancelCameraStillCapture()
        cancelScreenCapture()
        meter?.cancel()
        meter = nil
        micAuthorized = false
        if let graph {
            graph.stop()
            flushPlaybackImmediately()
            self.graph = nil
        }
        unconfirmedPlaybackFrames.removeAll()
        clearCachedCaptureMeter(resetTotals: true)
        ambientBuffer.clear()
        isYieldedForContention = true
        updateCaptureTruth()
    }

    private func startCaptureGraph(openRecorder: Bool, requirePrivateRoute: Bool = false) throws {
        advanceHardwareCaptureGeneration()
        let generation = captureGeneration
        let status = backend.startRouteObserving { [weak self] snapshot in
            self?.applyRoute(snapshot.route)
        }
        guard status == 0 else {
            Self.logger.error("CoreAudio route observer failed with OSStatus \(status, privacy: .public)")
            throw CaptureError.routeObserver
        }
        refreshRoute()
        // A private-to-public refresh can synchronously stop capture through the Core callback.
        guard captureGeneration == generation else { throw CaptureError.routeInterruptedCapture }
        // Self-heal must also abort if the route flipped to `.unknown` (which does not emit `.privateToPublic`, `N2`).
        if requirePrivateRoute && !currentOutputRoute.isPrivate {
            advanceHardwareCaptureGeneration()
            throw CaptureError.routeInterruptedCapture
        }
        let permission = backend.microphoneAuthorizationStatus()
        if permission == .notDetermined {
            // Never start a graph or recorder while authorization is pending. A late permission
            // callback cannot restart a paused, locked or already replaced session.
            backend.requestMicrophoneAccess { _ in }
            throw CaptureError.permissionPending
        }
        guard permission == .authorized else { throw CaptureError.microphonePermission }
        micAuthorized = true
        let graph = try backend.startGraph(
            muted: isMicMuted,
            recordsMicrophone: shouldWriteUserTrackToDisk,
            recordsPlayback: shouldWriteModelTrackToDisk
        )
        if openRecorder {
            do {
                try recorder.begin(
                    isTemporary: isTemporary,
                    conversationID: conversationID,
                    sessionID: sessionID,
                    captureMode: captureMode,
                    retention: activeRetentionPolicy
                )
            } catch {
                graph.stop()
                throw error
            }
        }
        let preChangeRoute = currentOutputRoute
        let configSessionID = sessionID
        graph.onConfigurationChange = { [weak self, weak graph] in
            guard let self, let graph else { return }
            self.handleAudioConfigurationChange(
                for: graph,
                expectedGeneration: generation,
                expectedSessionID: configSessionID,
                preChangeRoute: preChangeRoute
            )
        }
        self.graph = graph
        lastTapContinuityGeneration = graph.captureContinuityGeneration
        clearCachedCaptureMeter(resetTotals: true)
        if !disablesMeterTimerForTesting {
            meter = Task { [weak self] in
                while !Task.isCancelled {
                    do { try await Task.sleep(for: .milliseconds(83)) } catch { return }
                    self?.publishAudio()
                }
            }
        }
        updateCaptureTruth()
    }

    public func setMicMuted(_ muted: Bool) {
        isMicMuted = muted
        graph?.setMuted(muted)
        syncTapContinuityGeneration()
        updateCaptureTruth()
    }

    private func advanceHardwareCaptureGeneration() {
        captureGeneration &+= 1
        diagnosticAudioContinuityGeneration &+= 1
    }

    private func syncTapContinuityGeneration() {
        guard let graph else { return }
        let current = graph.captureContinuityGeneration
        if current != lastTapContinuityGeneration {
            diagnosticAudioContinuityGeneration &+= 1
            lastTapContinuityGeneration = current
        }
    }

    public func finishMicrophoneTurn() -> [Data] {
        finishMicrophoneTurnObserved().map(\.data)
    }

    public func finishMicrophoneTurnObserved() -> [(data: Data, metadata: CapturedAudioMetadata?)] {
        guard captureTruth.micCapturing, let graph, graph.isRunning else {
            setMicMuted(true)
            return []
        }
        isMicMuted = true
        let blocks = graph.finishMicrophoneTurnObserved()
        updateCaptureTruth()
        let provenance = captureProvenance
        let generation = diagnosticAudioContinuityGeneration
        return blocks.map { item in
            let meta = CapturedAudioMetadata(
                sampleRange: item.sampleRange,
                realFrames: UInt64(item.data.count / 2),
                paddedFrames: 0,
                isSyntheticSilence: false,
                captureProvenance: provenance,
                audioTimeHostTime: item.audioTimeHostTime,
                captureGeneration: generation
            )
            return (item.data, meta)
        }
    }

    public func enqueueModelPlayback(_ pcm24k: Data, unitSeq: UInt64, epoch: UInt64, isFinal: Bool) {
        if let graph {
            if !pcm24k.isEmpty, pcm24k.count.isMultiple(of: 2) {
                unconfirmedPlaybackFrames[PlaybackUnitKey(unitSeq: unitSeq, epoch: epoch), default: 0] &+= UInt64(pcm24k.count / 2)
            }
            graph.enqueuePlayback(pcm24k, unitSeq: unitSeq, epoch: epoch, isFinal: isFinal)
        }
    }

    public func flushPlaybackImmediately() {
        guard let graph else { return }
        let final = graph.flushPlayback()
        let output = graph.drainPlaybackObserved()
        let renderMeta = makeRenderMetadata(output.stats, fromFlush: true)
        onPlaybackFlushedObserved?(final?.unitSeq, final?.epoch, final?.playedFrames, renderMeta)
        publishPlayback(output.advances, recording: output.recording, render: renderMeta)
        if output.advances.isEmpty, let final {
            emitPlayedFrames(unitSeq: final.unitSeq, epoch: final.epoch, playedFrames: final.playedFrames, render: renderMeta)
        }
        unconfirmedPlaybackFrames.removeAll()
        let hasLiveMeter = captureTruth.micCapturing && graph.isRunning
        let you = hasLiveMeter ? lastUserLevel : 0
        let sample = WaveLevelSample(you: you, model: 0)
        let observation = CaptureMeterObservation(
            blockSeq: hasLiveMeter ? lastCaptureBlockSeq : 0,
            sampleRange: hasLiveMeter ? lastCaptureSampleRange : nil,
            blocksSinceLastDrain: 0,
            totalCapturedSamples16k: lastCapturedSamples16k,
            audioTimeHostTime: hasLiveMeter ? lastCaptureHostTime : nil,
            captureProvenance: captureProvenance,
            renderCallbackSeq: output.stats?.renderCallbackSeq,
            renderCallbacksSinceLastDrain: output.stats?.callbacksSinceLastDrain,
            underrunFrames: output.stats?.underrunFrames,
            droppedAdvanceCount: output.stats?.droppedAdvanceCount,
            renderProvenance: renderProvenance,
            meterSource: .playbackFlush,
            captureGeneration: diagnosticAudioContinuityGeneration,
            droppedRecordingFrames: output.stats?.droppedRecordingFrames
        )
        emitWaveSample(sample, observation: observation)
    }

    public func finalizeRecording() -> DualTrackRecordingRef? {
        guard shouldRecordToDisk else { return nil }
        stopAudioCapture()
        return recorder.finalize()
    }

    /// Strict `private -> private` self-heal on `AVAudioEngineConfigurationChange` (`AudioHealSafe` / D32).
    /// Treats `.unknown` as unsafe (never auto-restarts using cached `lastKnownRoute`), requires matching
    /// capture generation, graph identity, and session, and lets `L3` speaker-switch pause win.
    private func handleAudioConfigurationChange(
        for changedGraph: any AudioCaptureGraphHandle,
        expectedGeneration: UInt64,
        expectedSessionID: UUID?,
        preChangeRoute: AudioOutputRoute
    ) {
        guard let activeGraph = graph, activeGraph === changedGraph,
              captureGeneration == expectedGeneration,
              sessionID == expectedSessionID else {
            return
        }
        let observedRoute = backend.currentDefaultOutput().route
        let livePreRoute = currentOutputRoute
        let wasContended = isYieldedForContention || contentionMonitor.refresh().isContended
        let hadUnconfirmedPlayback = !unconfirmedPlaybackFrames.isEmpty
            || activeGraph.hasPendingPlayback
            || (hasUnconfirmedPlaybackProvider?() == true)
        lastRouteTransitionWasPrivateToPublic = false

        // Stop, flush, and detach the old graph first so no stale tap callbacks or buffers remain.
        advanceHardwareCaptureGeneration()
        let postStopGeneration = captureGeneration
        meter?.cancel()
        meter = nil
        activeGraph.stop()
        flushPlaybackImmediately()
        let micDrain = activeGraph.drainMicrophoneObserved(includeRecordingTail: true)
        if shouldWriteUserTrackToDisk {
            recorder.appendMicrophoneBatch(micDrain.recording)
        }
        // Preserve buffered live speech blocks (e.g. PTT/active turn) before detaching when still permitted (`H3`).
        if captureTruth.micCapturing && !wasContended && observedRoute.isPrivate {
            emitLiveCapturedBlocks(micDrain.live, activeGraph: activeGraph)
        }
        self.graph = nil
        clearCachedCaptureMeter(resetTotals: true)

        // Apply route transition synchronously so L3 private-to-public pause wins before any heal decision.
        applyRoute(observedRoute)
        let routeHandlerMutatedGeneration = captureGeneration != postStopGeneration

        // Strict guard: refuse auto-restart when any unconfirmed playback exists (`H3`),
        // require explicit `.privateHeadphones` before, at, and after (`.unknown` is unsafe!),
        // and rate-limit heals to <3 attempts per 10 seconds (`C6`).
        let canAttemptHeal = !routeHandlerMutatedGeneration
            && !hadUnconfirmedPlayback
            && !wasContended
            && !isYieldedForContention
            && sessionID == expectedSessionID
            && preChangeRoute.isPrivate
            && livePreRoute.isPrivate
            && observedRoute.isPrivate
            && currentOutputRoute.isPrivate

        if canAttemptHeal {
            let now = nowProvider()
            let windowStart = now - .seconds(10)
            recentSelfHealTimestamps.removeAll { $0 < windowStart }
            if recentSelfHealTimestamps.count >= 3 {
                Self.logger.warning("Audio engine self-heal rate limit reached (>=3 in 10s); escalating to pause.")
            } else {
                recentSelfHealTimestamps.append(now)
                do {
                    try startCaptureGraph(openRecorder: false, requirePrivateRoute: true)
                    if shouldRecordToDisk { recorder.resume() }
                    Self.logger.info("Audio engine configuration changed on private route; self-healed graph.")
                    return
                } catch {
                    Self.logger.error("Audio engine self-heal failed: \(error.localizedDescription, privacy: .public)")
                }
            }
        } else {
            Self.logger.warning("Audio engine configuration changed; refusing auto-restart (unconfirmedPlayback=\(hadUnconfirmedPlayback, privacy: .public), pre=\(preChangeRoute.rawValue, privacy: .public), livePre=\(livePreRoute.rawValue, privacy: .public), observed=\(observedRoute.rawValue, privacy: .public), current=\(self.currentOutputRoute.rawValue, privacy: .public)).")
        }

        micAuthorized = false
        ambientBuffer.clear()
        recorder.pause()
        updateCaptureTruth()
        let escalatedToL3 = routeHandlerMutatedGeneration || (lastRouteTransitionWasPrivateToPublic && currentOutputRoute != .unknown)
        if !escalatedToL3 {
            onCaptureInterrupted?(MediaL10n.string("音频采集已中断，通话已暂停。"))
        }
    }

    public func captureLiveScreenJPEG(
        requireActiveSession: Bool = true,
        shouldContinue: (@MainActor @Sendable () -> Bool)? = nil
    ) async throws -> Data {
        let generation = captureGeneration
        let screenGen = screenCaptureGeneration
        guard (!requireActiveSession || graph?.isRunning == true),
              !requestingScreen,
              !isYieldedForContention,
              canCaptureScreen?() ?? true,
              shouldContinue?() ?? true else {
            throw CancellationError()
        }
        requestingScreen = true
        defer {
            requestingScreen = false
            if captureTruth.screenSending {
                captureTruth.screenSending = false
                onCaptureTruthChanged?(captureTruth)
            }
        }
        let image = try await screenCapture { [self] in
            guard screenGen == screenCaptureGeneration,
                  !isYieldedForContention,
                  (!requireActiveSession || (generation == captureGeneration && graph?.isRunning == true)),
                  canCaptureScreen?() ?? true,
                  shouldContinue?() ?? true else {
                throw CancellationError()
            }
            captureTruth.screenSending = true
            onCaptureTruthChanged?(captureTruth)
        }
        guard screenGen == screenCaptureGeneration,
              !isYieldedForContention,
              (!requireActiveSession || generation == captureGeneration),
              canCaptureScreen?() ?? true,
              shouldContinue?() ?? true else {
            throw CancellationError()
        }
        return image
    }

    /// Invalidates any in-flight `captureLiveScreenJPEG` suspended on `SCShareableContent` enumeration (`H5`).
    public func cancelScreenCapture() {
        screenCaptureGeneration &+= 1
    }

    /// Sharing follows the live capture graph, not the mic mute: push to talk mutes between holds.
    private var isSharingCaptureOpen: Bool { graph?.isRunning == true && !isYieldedForContention }

    public func shareScreen(_ source: SharedScreen, sampling: VisionSampling,
                            deliver: @MainActor (Data) -> Void) async throws {
        guard !requestingScreen, isSharingCaptureOpen, canCaptureScreen?() == true else {
            throw CancellationError()
        }
        let generation = screenCaptureGeneration
        requestingScreen = true
        captureTruth.screenSending = true
        onCaptureTruthChanged?(captureTruth)
        defer {
            requestingScreen = false
            captureTruth.screenSending = false
            onCaptureTruthChanged?(captureTruth)
        }
        while !Task.isCancelled, generation == screenCaptureGeneration, isSharingCaptureOpen,
              canCaptureScreen?() == true {
            let next = ContinuousClock.now.advanced(by: .seconds(sampling.seconds))
            let jpeg = try await source.frame(edge: sampling.edge)
            guard !Task.isCancelled, generation == screenCaptureGeneration, isSharingCaptureOpen,
                  canCaptureScreen?() == true else { break }
            deliver(jpeg)
            try await Task.sleep(until: next, clock: .continuous)
        }
    }

    public func shareCamera(deviceID: String?, sampling: VisionSampling,
                            deliver: @escaping @MainActor (Data) -> Void) async throws {
        _ = try await runCamera(deviceID: deviceID, requireActiveSession: true, allowPermissionPrompt: true,
                                shouldContinue: { [weak self] in self?.isSharingCaptureOpen == true },
                                sampling: sampling, deliver: deliver)
    }

    /// The caller gets a preview only. The user must separately authorize sending it.
    /// Set `requireActiveSession: false` and `allowPermissionPrompt: false` for one-shot tool captures
    /// so L1 `cameraSending` truth and single-session exclusion remain centralized in `MacAudioHost`.
    public func captureCameraJPEG(
        deviceID: String?,
        requireActiveSession: Bool = true,
        allowPermissionPrompt: Bool = true,
        shouldContinue: (@MainActor () -> Bool)? = nil
    ) async throws -> Data {
        try await runCamera(deviceID: deviceID, requireActiveSession: requireActiveSession,
                            allowPermissionPrompt: allowPermissionPrompt, shouldContinue: shouldContinue)
    }

    private func runCamera(deviceID: String?, requireActiveSession: Bool, allowPermissionPrompt: Bool,
                           shouldContinue: (@MainActor () -> Bool)?, sampling: VisionSampling? = nil,
                           deliver: (@MainActor (Data) -> Void)? = nil) async throws -> Data {
        let generation = captureGeneration
        let camGen = cameraGeneration
        guard (!requireActiveSession || graph?.isRunning == true),
              cameraFrames == nil,
              pendingCameraRequestID == nil,
              !isYieldedForContention,
              shouldContinue?() ?? true else {
            throw CancellationError()
        }
        let requestID = UUID()
        pendingCameraRequestID = requestID
        defer {
            if pendingCameraRequestID == requestID {
                pendingCameraRequestID = nil
            }
        }
        if AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined {
            guard allowPermissionPrompt else { throw CameraPresenceError.permissionDenied }
            _ = await AVCaptureDevice.requestAccess(for: .video)
        }
        try Task.checkCancellation()
        guard pendingCameraRequestID == requestID,
              cameraGeneration == camGen,
              !isYieldedForContention,
              (!requireActiveSession || (generation == captureGeneration && graph?.isRunning == true)),
              cameraFrames == nil,
              shouldContinue?() ?? true else {
            throw CancellationError()
        }
        guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
            throw CameraPresenceError.permissionDenied
        }
        let capture = CameraFrames(sampling: sampling)
        cameraFrames = capture
        defer {
            cameraFrames = nil
            cameraRunning = false
            updateCaptureTruth()
        }
        do {
            let frame: Data = try await withTaskCancellationHandler {
                for try await event in capture.capture(deviceID: deviceID) {
                    try Task.checkCancellation()
                    guard cameraGeneration == camGen,
                          !isYieldedForContention,
                          (!requireActiveSession || generation == captureGeneration),
                          shouldContinue?() ?? true else {
                        throw CancellationError()
                    }
                    if !cameraRunning {
                        cameraRunning = true
                        updateCaptureTruth()
                    }
                    if case .frame(let data) = event {
                        guard let deliver else { return data }
                        deliver(data)
                    }
                }
                throw CancellationError()
            } onCancel: {
                capture.cancel()
            }
            await capture.cancelAndWait()
            return frame
        } catch {
            await capture.cancelAndWait()
            throw error
        }
    }

    public func startCameraPresenceSensing(deviceUniqueID: String? = nil) throws {
        try cameraSensor.start(deviceUniqueID: deviceUniqueID)
        updateCaptureTruth()
    }

    public func stopCameraPresenceSensing() {
        cameraSensor.stop()
        updateCaptureTruth()
    }

    public func cancelCameraStillCapture() {
        cameraGeneration &+= 1
        pendingCameraRequestID = nil
        cameraFrames?.cancel()
    }

    public func reclaimRecording(_ ref: DualTrackRecordingRef) { recorder.reclaim(ref) }

    /// Synchronously drains one meter cycle from the active capture graph (used by unit tests).
    func pumpAudioForTesting() {
        publishAudio()
    }

    private func clearCachedCaptureMeter(resetTotals: Bool) {
        lastUserLevel = 0
        lastCaptureBlockSeq = 0
        lastCaptureSampleRange = nil
        lastCaptureHostTime = nil
        if resetTotals {
            lastCapturedSamples16k = 0
        }
    }

    private func updateCaptureTruth() {
        if graph?.isRunning == true {
            let status = backend.microphoneAuthorizationStatus()
            if status == .denied || status == .restricted {
                micAuthorized = false
                stopAudioCapture()
                onCaptureInterrupted?(MediaL10n.string("麦克风权限已关闭，通话已暂停。"))
                return
            }
            micAuthorized = status == .authorized
        }
        let micCapturing = graph?.isRunning == true && !isMicMuted && !isYieldedForContention && micAuthorized
        let cameraSending = cameraSensor.isCapturing || cameraRunning
        guard captureTruth.micCapturing != micCapturing || captureTruth.cameraSending != cameraSending else { return }
        captureTruth.micCapturing = micCapturing
        captureTruth.cameraSending = cameraSending
        if !micCapturing { clearCachedCaptureMeter(resetTotals: false) }
        onCaptureTruthChanged?(captureTruth)
    }

    private func publishAudio() {
        guard let graph else { return }
        guard graph.isRunning else {
            stopAudioCapture()
            onCaptureInterrupted?(MediaL10n.string("音频采集已中断，通话已暂停。"))
            return
        }
        updateCaptureTruth()
        syncTapContinuityGeneration()
        let input = graph.drainMicrophoneObserved(includeRecordingTail: false)
        let output = graph.drainPlaybackObserved()
        if shouldWriteUserTrackToDisk {
            recorder.appendMicrophoneBatch(input.recording)
        }
        let renderMeta = makeRenderMetadata(output.stats, fromFlush: false)
        publishPlayback(output.advances, recording: output.recording, render: renderMeta)
        emitLiveCapturedBlocks(input.live, activeGraph: graph)
        if captureTruth.micCapturing {
            lastUserLevel = input.rms
            lastCaptureBlockSeq = input.blockSeq
            lastCaptureSampleRange = input.lastBlockSampleRange
            lastCapturedSamples16k = input.totalCapturedSamples16k
            lastCaptureHostTime = input.audioTimeHostTime
        } else {
            clearCachedCaptureMeter(resetTotals: false)
            lastCapturedSamples16k = input.totalCapturedSamples16k
        }
        // VPIO can fall back to a plain input. Never infer a barge-in from speaker bleed alone.
        let canSeparate = currentOutputRoute.isPrivate || graph.voiceProcessingEnabled
        let sample = WaveLevelSample(you: lastUserLevel, model: output.rms,
                                     overlap: canSeparate && lastUserLevel > 0.02 && output.rms > 0.02)
        let observation = CaptureMeterObservation(
            blockSeq: captureTruth.micCapturing ? input.blockSeq : 0,
            sampleRange: captureTruth.micCapturing ? input.lastBlockSampleRange : nil,
            blocksSinceLastDrain: captureTruth.micCapturing ? input.blocksSinceLastDrain : 0,
            totalCapturedSamples16k: input.totalCapturedSamples16k,
            audioTimeHostTime: captureTruth.micCapturing ? input.audioTimeHostTime : nil,
            captureProvenance: captureProvenance,
            renderCallbackSeq: output.stats?.renderCallbackSeq,
            renderCallbacksSinceLastDrain: output.stats?.callbacksSinceLastDrain,
            underrunFrames: output.stats?.underrunFrames,
            droppedAdvanceCount: output.stats?.droppedAdvanceCount,
            renderProvenance: renderProvenance,
            meterSource: .poll,
            captureGeneration: diagnosticAudioContinuityGeneration,
            droppedRecordingFrames: output.stats?.droppedRecordingFrames
        )
        emitWaveSample(sample, observation: observation)
    }

    private func makeRenderMetadata(_ stats: PlaybackRingBuffer.RenderStats?, fromFlush: Bool) -> RenderAdvanceMetadata {
        RenderAdvanceMetadata(
            renderCallbackSeq: stats?.renderCallbackSeq,
            renderCallbacksSinceLastDrain: stats?.callbacksSinceLastDrain,
            underrunFrames: stats?.underrunFrames,
            droppedAdvanceCount: stats?.droppedAdvanceCount,
            droppedRecordingFrames: stats?.droppedRecordingFrames,
            renderProvenance: renderProvenance,
            fromFlush: fromFlush
        )
    }

    private func emitWaveSample(_ sample: WaveLevelSample, observation: CaptureMeterObservation) {
        if let observed = onWaveSampleObserved {
            observed(sample, observation)
        } else {
            onWaveSample?(sample)
        }
    }

    private func emitLiveCapturedBlocks(
        _ blocks: [(data: Data, sampleRange: AudioSampleRange?, audioTimeHostTime: UInt64?)],
        activeGraph: any AudioCaptureGraphHandle
    ) {
        for item in blocks where self.graph === activeGraph && captureTruth.micCapturing {
            if captureMode == .ambientRAMOnly && ambientCatchUpEnabled {
                ambientBuffer.appendPCM16LE(item.data)
            }
            let meta = CapturedAudioMetadata(
                sampleRange: item.sampleRange,
                realFrames: UInt64(item.data.count / 2),
                paddedFrames: 0,
                isSyntheticSilence: false,
                captureProvenance: captureProvenance,
                audioTimeHostTime: item.audioTimeHostTime,
                captureGeneration: diagnosticAudioContinuityGeneration
            )
            if let observed = onCapturedAudioUnitObserved {
                observed(item.data, meta)
            } else {
                onCapturedAudioUnit?(item.data)
            }
        }
    }

    private func emitPlayedFrames(unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64, render: RenderAdvanceMetadata) {
        let key = PlaybackUnitKey(unitSeq: unitSeq, epoch: epoch)
        if let total = unconfirmedPlaybackFrames[key], playedFrames >= total {
            unconfirmedPlaybackFrames.removeValue(forKey: key)
        }
        if let observed = onPlayedFramesObserved {
            observed(unitSeq, epoch, playedFrames, render)
        } else {
            onPlayedFramesAdvanced?(unitSeq, epoch, playedFrames)
        }
    }

    private func publishPlayback(_ advances: [PlaybackRingBuffer.Advance], recording: Data?, render: RenderAdvanceMetadata) {
        if shouldWriteModelTrackToDisk, let recording, !recording.isEmpty {
            recorder.appendModelPCM24k(recording)
            onRenderedAudioChunk?(recording)
        }
        for (seq, epoch, frames) in advances {
            emitPlayedFrames(unitSeq: seq, epoch: epoch, playedFrames: frames, render: render)
        }
    }

    isolated deinit {
        meter?.cancel()
        graph?.stop()
        cameraSensor.stop()
        backend.stopRouteObserving()
        contentionMonitor.stopObserving()
        ambientBuffer.clear()
    }

    private enum CaptureError: LocalizedError {
        case routeObserver, routeInterruptedCapture, microphonePermission, permissionPending

        var errorDescription: String? {
            switch self {
            case .routeObserver: MediaL10n.string("无法监听音频输出设备切换，请重新启动应用。")
            case .routeInterruptedCapture: MediaL10n.string("音频输出已切换到扬声器，麦克风保持暂停。")
            case .microphonePermission: MediaL10n.string("无法访问麦克风，请在「系统设置 → 隐私与安全性 → 麦克风」中授权。")
            case .permissionPending: MediaL10n.string("请在系统提示中允许使用麦克风，然后手动开启或继续。")
            }
        }
    }
}
