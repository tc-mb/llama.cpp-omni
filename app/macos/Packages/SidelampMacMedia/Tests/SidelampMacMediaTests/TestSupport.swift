import AVFoundation
import CoreAudio
import Foundation
import SidelampDuplexCore
import Testing
@testable import SidelampMacMedia

// MARK: - Shared Helpers

func makeTestTempDir(_ prefix: String = "sidelamp-media-test") -> URL {
    FileManager.default.temporaryDirectory.appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
}

func makePCM16LE(_ samples: [Int16]) -> Data {
    var data = Data(capacity: samples.count * 2)
    for sample in samples {
        var le = sample.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }
    return data
}

func decodePCM16LE(_ data: Data) -> [Int16] {
    guard data.count.isMultiple(of: 2) else { return [] }
    return stride(from: 0, to: data.count, by: 2).map { offset in
        data.withUnsafeBytes { raw in
            Int16(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: Int16.self))
        }
    }
}

func makePCM16kBuffer(frames: Int, amplitude: Float = 0.25) throws -> AVAudioPCMBuffer {
    let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
    let count = AVAudioFrameCount(frames)
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count))
    buffer.frameLength = count
    let ch = try #require(buffer.floatChannelData?[0])
    ch.update(repeating: amplitude, count: frames)
    return buffer
}

// MARK: - Deterministic Async Signaling

enum TestWaitError: Error, CustomStringConvertible {
    case timedOut(String)

    var description: String {
        switch self {
        case .timedOut(let label): "Timed out waiting for \(label)"
        }
    }
}

@MainActor
final class OneShotSignal {
    var continuation: CheckedContinuation<Void, any Error>?
    var timeoutTask: Task<Void, Never>?

    func succeed() {
        guard let continuation else { return }
        self.continuation = nil
        timeoutTask?.cancel()
        timeoutTask = nil
        continuation.resume()
    }

    func fail(_ error: any Error) {
        guard let continuation else { return }
        self.continuation = nil
        timeoutTask?.cancel()
        timeoutTask = nil
        continuation.resume(throwing: error)
    }
}

@MainActor
func awaitSignal(
    _ label: String,
    timeout: Duration = .seconds(2),
    register: (@escaping @MainActor () -> Void) -> Void,
    trigger: () -> Void
) async throws {
    let signal = OneShotSignal()
    try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
        signal.continuation = continuation
        signal.timeoutTask = Task { @MainActor in
            do {
                try await Task.sleep(for: timeout)
                signal.fail(TestWaitError.timedOut(label))
            } catch {}
        }
        register {
            signal.succeed()
        }
        trigger()
    }
}

// MARK: - Shared Test Doubles

@MainActor
final class FakeContentionProvider: AudioContentionSnapshotProviding {
    var snapshot: AudioContentionSnapshot
    private var onChange: (@MainActor () -> Void)?
    private(set) var isObserving = false

    init(snapshot: AudioContentionSnapshot = AudioContentionSnapshot(processes: [], currentPID: 1000)) {
        self.snapshot = snapshot
    }

    func currentSnapshot() -> AudioContentionSnapshot { snapshot }

    func startObserving(_ onChange: @escaping @MainActor () -> Void) -> OSStatus {
        self.onChange = onChange
        isObserving = true
        return noErr
    }

    func stopObserving() {
        isObserving = false
        onChange = nil
    }

    func push(_ next: AudioContentionSnapshot) {
        snapshot = next
        onChange?()
    }
}

@MainActor
final class RealTapAndRingGraphHandle: AudioCaptureGraphHandle {
    let tap: MicrophoneTap
    let playback: PlaybackRingBuffer
    var isRunning = true
    var voiceProcessingEnabled = false
    var captureContinuityGeneration: UInt64 { tap.continuityGeneration }

    init(muted: Bool, recordsMicrophone: Bool = false, recordsPlayback: Bool = false) throws {
        let format = try #require(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
        self.tap = try #require(MicrophoneTap(format: format, muted: muted, recordsMicrophone: recordsMicrophone))
        self.playback = PlaybackRingBuffer(recordsPlayback: recordsPlayback)
    }

    func setMuted(_ muted: Bool) { tap.setMuted(muted) }
    func finishMicrophoneTurn() -> [Data] { tap.setMuted(true, returningLiveAudio: true) }
    func finishMicrophoneTurnObserved() -> [(data: Data, sampleRange: AudioSampleRange?, audioTimeHostTime: UInt64?)] {
        tap.setMutedWithRanges(true, returningLiveAudio: true).map { ($0.data, $0.sampleRange, $0.closingBlockHostTime) }
    }
    func stop() { isRunning = false }
    func enqueuePlayback(_ pcm24k: Data, unitSeq: UInt64, epoch: UInt64, isFinal: Bool) {
        playback.enqueue(pcm24k, unitSeq: unitSeq, epoch: epoch, isFinal: isFinal)
    }
    func flushPlayback() -> PlaybackRingBuffer.Advance? { playback.flush() }
    func drainPlayback() -> (rms: Double, advances: [PlaybackRingBuffer.Advance], recording: Data?) {
        playback.drain()
    }
    func drainPlaybackObserved() -> (rms: Double, advances: [PlaybackRingBuffer.Advance], recording: Data?, stats: PlaybackRingBuffer.RenderStats?) {
        let out = playback.drainObserved()
        return (out.rms, out.advances, out.recording, out.stats)
    }
    func drainMicrophone(includeRecordingTail: Bool) -> (rms: Double, live: [Data], recording: [Data]) {
        tap.drain(includeRecordingTail: includeRecordingTail)
    }
    func drainMicrophoneObserved(includeRecordingTail: Bool) -> (rms: Double, live: [(data: Data, sampleRange: AudioSampleRange?, audioTimeHostTime: UInt64?)], recording: [Data], blockSeq: UInt64, lastBlockSampleRange: AudioSampleRange?, blocksSinceLastDrain: UInt64, totalCapturedSamples16k: UInt64, audioTimeHostTime: UInt64?) {
        let out = tap.drainObserved(includeRecordingTail: includeRecordingTail)
        return (out.rms, out.live.map { ($0.data, $0.sampleRange, $0.closingBlockHostTime) }, out.recording, out.blockSeq,
                out.lastBlockSampleRange, out.blocksSinceLastDrain, out.totalCapturedSamples16k, out.audioTimeHostTime)
    }
}

@MainActor
final class InjectedTapRingBackend: AudioCaptureBackend {
    var captureProvenance: CaptureProvenance { .injectedTestInput }
    var renderProvenance: RenderProvenance { .injectedTestRender }
    var authStatus: AVAuthorizationStatus = .authorized
    private(set) var latestGraph: RealTapAndRingGraphHandle?

    func startRouteObserving(_ onChange: @escaping @MainActor (AudioOutputDeviceSnapshot) -> Void) -> OSStatus { noErr }
    func stopRouteObserving() {}
    func currentDefaultOutput() -> AudioOutputDeviceSnapshot {
        AudioOutputDeviceSnapshot(
            deviceID: 1,
            name: "Test Headphones",
            transportType: kAudioDeviceTransportTypeBluetooth,
            route: .privateHeadphones
        )
    }
    func microphoneAuthorizationStatus() -> AVAuthorizationStatus { authStatus }
    func requestMicrophoneAccess(_ handler: @escaping @Sendable (Bool) -> Void) { handler(authStatus == .authorized) }
    func startGraph(muted: Bool, recordsMicrophone: Bool, recordsPlayback: Bool) throws -> any AudioCaptureGraphHandle {
        let graph = try RealTapAndRingGraphHandle(
            muted: muted,
            recordsMicrophone: recordsMicrophone,
            recordsPlayback: recordsPlayback
        )
        latestGraph = graph
        return graph
    }
}

@MainActor
final class MinimalDuplexRuntime: AssistantRuntime {
    var capabilities: Set<RuntimeCapability> = [.localDirectoryImport, .liveVoice, .autoBargeIn]
    var onEvent: (@MainActor (RuntimeEvent) -> Void)?
    var beforeSessionReady: (@MainActor () async -> Void)?
    var emitsInitialInputCredit = false
    private(set) var interruptCount = 0
    private(set) var suspendCount = 0
    private(set) var pushedUnits: [Data] = []
    private(set) var acks: [(unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64)] = []
    private var epoch: UInt64 = 0
    private var sessionID: String?
    private var waiters: [UUID: @MainActor () -> Void] = [:]

    func wait(
        for label: String,
        timeout: Duration = .seconds(2),
        until predicate: @escaping @MainActor (MinimalDuplexRuntime) -> Bool,
        after trigger: () -> Void = {}
    ) async throws {
        let waiterID = UUID()
        defer { waiters.removeValue(forKey: waiterID) }
        try await awaitSignal(label, timeout: timeout, register: { [weak self] complete in
            self?.waiters[waiterID] = { [weak self] in
                guard let self, predicate(self) else { return }
                complete()
            }
        }, trigger: {
            trigger()
            if predicate(self) { notifyWaiters() }
        })
    }

    private func notifyWaiters() {
        for waiter in Array(waiters.values) {
            waiter()
        }
    }

    func loadBundle(_ request: BundleLoadRequest) async throws {
        onEvent?(.bundleReady(modelName: request.modelFilename, helperFootprintBytes: nil))
    }
    func selectModelProfile(_ profile: ModelProfile) async throws {
        onEvent?(.bundleReady(modelName: profile.displayName, helperFootprintBytes: nil))
    }
    func unloadBundle() async throws { onEvent?(.bundleUnloaded(helperFootprintBytes: nil)) }
    func startLiveSession(_ request: SessionStartRequest) async throws {
        await beforeSessionReady?()
        sessionID = request.sessionID
        epoch += 1
        onEvent?(.sessionReady(sessionID: request.sessionID, kv: nil, helperFootprintBytes: nil, epoch: epoch))
        if emitsInitialInputCredit {
            onEvent?(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: epoch))
        }
    }
    func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool) async throws {
        pushedUnits.append(pcm16k)
        notifyWaiters()
    }
    func interrupt() async throws {
        interruptCount += 1
        epoch += 1
        onEvent?(.interrupted(newEpoch: epoch))
        notifyWaiters()
    }
    func setForceListen(_ enabled: Bool) async throws {}
    func updateLiveParams(listenProbScale: Double) async throws {}
    func suspend() async throws {
        suspendCount += 1
        onEvent?(.suspended(kv: nil, epoch: epoch))
        notifyWaiters()
    }
    func resume() async throws { onEvent?(.resumed(kv: nil, helperFootprintBytes: nil, epoch: epoch)) }
    func finish() async throws {
        let id = sessionID ?? "done"
        sessionID = nil
        onEvent?(.closed(sessionID: id, summary: nil, helperFootprintBytes: nil))
    }
    func abortAndTerminate() async {}
    func ackPlayback(unitSeq: UInt64, epoch: UInt64, playedFrames: UInt64) async throws {
        acks.append((unitSeq, epoch, playedFrames))
        onEvent?(.playbackAcked(unitSeq: unitSeq, epoch: epoch, playedFrames: playedFrames))
    }
}

@MainActor
func wireDuplexTraceRecorder(to store: DuplexSessionStore, recorder: DuplexTraceRecorder) {
    store.onDiagnosticEvent = { event in
        switch event.kind {
        case .sessionStarted(let isTemp, let isAmbient):
            if DuplexTraceCapturePolicy.shouldRecordSession(
                policyEnabled: true,
                hasPersistenceDirectory: true,
                isPreviewScenario: false,
                isTemporary: isTemp,
                isAmbient: isAmbient,
                isScreenLocked: store.isScreenLocked,
                isAppLocked: store.isAppLocked
            ),
               let cid = store.liveConversationID,
               let sid = store.activeLiveSessionUUID {
                _ = try? recorder.beginInWorkspace(
                    persistence: store.conversation.persistence,
                    conversationID: cid,
                    configuration: DuplexTraceSessionConfiguration(
                        sessionID: sid,
                        conversationID: cid,
                        provenance: event.provenance,
                        retention: DuplexTraceTrackRetention(audioRetention: store.audioRetention)
                    )
                )
            }
            recorder.record(event: event)
        case .sessionReady, .sessionResumed:
            recorder.updateRetention(DuplexTraceTrackRetention(audioRetention: store.audioRetention))
            recorder.record(event: event)
        case .sessionEnded:
            recorder.record(event: event)
            recorder.flushAndClose(clean: true)
        default:
            recorder.record(event: event)
        }
    }
    store.onDiagnosticAudioPayload = { channel, sid, epoch, unitSeq, accepted, data in
        recorder.updateRetention(DuplexTraceTrackRetention(audioRetention: store.audioRetention))
        recorder.recordAudio(data, channel: channel, sessionID: sid, epoch: epoch, unitSeq: unitSeq, accepted: accepted)
    }
}
