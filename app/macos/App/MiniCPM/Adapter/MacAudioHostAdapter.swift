import Foundation
import SidelampDuplexCore
import SidelampMacMedia

/// Bridges `DuplexSessionStore`'s `MediaHost` 5-parameter `startAudioCapture` contract directly into
/// `MacAudioHost`'s `.ambientRAMOnly` / `.focusedCall` and 3-track `AudioTrackRetentionPolicy` APIs.
@MainActor
final class MacAudioHostAdapter: MediaHost {
    let audioHost: MacAudioHost

    init(audioHost: MacAudioHost) {
        self.audioHost = audioHost
    }

    var captureTruth: HardwareCaptureTruth { audioHost.captureTruth }
    var currentOutputRoute: AudioOutputRoute { audioHost.currentOutputRoute }
    var captureProvenance: CaptureProvenance { audioHost.captureProvenance }
    var renderProvenance: RenderProvenance { audioHost.renderProvenance }
    var reportsPlaybackFlush: Bool { audioHost.reportsPlaybackFlush }

    var onCaptureTruthChanged: (@MainActor (HardwareCaptureTruth) -> Void)? {
        get { audioHost.onCaptureTruthChanged }
        set { audioHost.onCaptureTruthChanged = newValue }
    }

    var onRouteTransition: (@MainActor (AudioRouteTransition) -> Void)? {
        get { audioHost.onRouteTransition }
        set { audioHost.onRouteTransition = newValue }
    }

    var onWaveSample: (@MainActor (WaveLevelSample) -> Void)? {
        get { audioHost.onWaveSample }
        set { audioHost.onWaveSample = newValue }
    }

    var onWaveSampleObserved: (@MainActor (_ sample: WaveLevelSample, _ observation: CaptureMeterObservation?) -> Void)? {
        get { audioHost.onWaveSampleObserved }
        set { audioHost.onWaveSampleObserved = newValue }
    }

    var onCapturedAudioUnit: (@MainActor (Data) -> Void)? {
        get { audioHost.onCapturedAudioUnit }
        set { audioHost.onCapturedAudioUnit = newValue }
    }

    var onCapturedAudioUnitObserved: (@MainActor (_ data: Data, _ metadata: CapturedAudioMetadata?) -> Void)? {
        get { audioHost.onCapturedAudioUnitObserved }
        set { audioHost.onCapturedAudioUnitObserved = newValue }
    }

    var onPlayedFramesAdvanced: (@MainActor (UInt64, UInt64, UInt64) -> Void)? {
        get { audioHost.onPlayedFramesAdvanced }
        set { audioHost.onPlayedFramesAdvanced = newValue }
    }

    var onPlayedFramesObserved: (@MainActor (_ unitSeq: UInt64, _ epoch: UInt64, _ playedFrames: UInt64, _ render: RenderAdvanceMetadata?) -> Void)? {
        get { audioHost.onPlayedFramesObserved }
        set { audioHost.onPlayedFramesObserved = newValue }
    }

    var onPlaybackFlushedObserved: (@MainActor (_ finalUnitSeq: UInt64?, _ finalEpoch: UInt64?, _ finalPlayedFrames: UInt64?, _ render: RenderAdvanceMetadata?) -> Void)? {
        get { audioHost.onPlaybackFlushedObserved }
        set { audioHost.onPlaybackFlushedObserved = newValue }
    }

    var onCaptureInterrupted: (@MainActor (String) -> Void)? {
        get { audioHost.onCaptureInterrupted }
        set { audioHost.onCaptureInterrupted = newValue }
    }

    var onDeskPresenceObservation: (@MainActor (DeskPresenceObservation) -> Void)? {
        get { audioHost.onDeskPresenceObservation }
        set { audioHost.onDeskPresenceObservation = newValue }
    }

    func startAudioCapture(isTemporary: Bool) throws {
        try audioHost.startAudioCapture(isTemporary: isTemporary)
    }

    func startAudioCapture(isTemporary: Bool, conversationID: UUID?, sessionID: UUID?) throws {
        try audioHost.startAudioCapture(isTemporary: isTemporary, conversationID: conversationID, sessionID: sessionID)
    }

    func startAudioCapture(
        isTemporary: Bool,
        conversationID: UUID?,
        sessionID: UUID?,
        ramOnly: Bool,
        audioRetention: AudioRetentionPolicy
    ) throws {
        let mode: AudioCaptureMode = ramOnly ? .ambientRAMOnly : .focusedCall
        let mappedRetention = Self.mapRetention(audioRetention)
        if !ramOnly {
            audioHost.trackRetentionPolicy = mappedRetention
        }
        try audioHost.startAudioCapture(
            isTemporary: isTemporary,
            conversationID: (isTemporary || ramOnly) ? nil : conversationID,
            sessionID: (isTemporary || ramOnly) ? nil : sessionID,
            mode: mode,
            retentionPolicy: ramOnly ? .disabled : mappedRetention
        )
    }

    func pauseAudioCapture() {
        audioHost.pauseAudioCapture()
    }

    func resumeAudioCapture() throws {
        try audioHost.resumeAudioCapture()
    }

    func stopAudioCapture() {
        audioHost.stopAudioCapture()
    }

    func setMicMuted(_ muted: Bool) {
        audioHost.setMicMuted(muted)
    }

    func finishMicrophoneTurn() -> [Data] {
        audioHost.finishMicrophoneTurn()
    }

    func finishMicrophoneTurnObserved() -> [(data: Data, metadata: CapturedAudioMetadata?)] {
        audioHost.finishMicrophoneTurnObserved()
    }

    func enqueueModelPlayback(_ pcm24k: Data, unitSeq: UInt64, epoch: UInt64, isFinal: Bool) {
        audioHost.enqueueModelPlayback(pcm24k, unitSeq: unitSeq, epoch: epoch, isFinal: isFinal)
    }

    func flushPlaybackImmediately() {
        audioHost.flushPlaybackImmediately()
    }

    func finalizeRecording() -> DualTrackRecordingRef? {
        audioHost.finalizeRecording()
    }

    func reclaimRecording(_ ref: DualTrackRecordingRef) {
        audioHost.reclaimRecording(ref)
    }

    func startCameraPresenceSensing(deviceUniqueID: String?) throws {
        try audioHost.startCameraPresenceSensing(deviceUniqueID: deviceUniqueID)
    }

    func stopCameraPresenceSensing() {
        audioHost.stopCameraPresenceSensing()
    }

    func cancelCameraStillCapture() {
        audioHost.cancelCameraStillCapture()
    }

    static func mapRetention(_ policy: AudioRetentionPolicy) -> AudioTrackRetentionPolicy {
        AudioTrackRetentionPolicy(
            userMic: policy.userMic,
            modelVoice: policy.modelVoice,
            systemAudio: policy.systemAudio
        )
    }
}
