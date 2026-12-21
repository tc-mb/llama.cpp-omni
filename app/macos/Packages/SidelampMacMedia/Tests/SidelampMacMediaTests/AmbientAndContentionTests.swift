import AVFoundation
import CoreAudio
import Foundation
import SidelampDuplexCore
import Testing
@testable import SidelampMacMedia

// MARK: - Test Doubles

@MainActor
private final class FakeAudioGraphHandle: AudioCaptureGraphHandle {
    var isRunning = true
    var isMuted: Bool
    let recordsMicrophone: Bool
    let recordsPlayback: Bool
    var pendingLiveUnits: [Data] = []
    var pendingRecordingUnits: [Data] = []
    var pendingPlaybackRecording: Data?
    var pendingAdvances: [PlaybackRingBuffer.Advance] = []
    var micRMS: Double = 0.25
    var modelRMS: Double = 0
    var flushCount = 0
    var stopCount = 0

    init(muted: Bool, recordsMicrophone: Bool, recordsPlayback: Bool) {
        self.isMuted = muted
        self.recordsMicrophone = recordsMicrophone
        self.recordsPlayback = recordsPlayback
    }

    func setMuted(_ muted: Bool) { isMuted = muted }
    func finishMicrophoneTurn() -> [Data] {
        isMuted = true
        defer { pendingLiveUnits.removeAll() }
        return pendingLiveUnits
    }

    func stop() {
        isRunning = false
        stopCount += 1
    }

    func enqueuePlayback(_ pcm24k: Data, unitSeq: UInt64, epoch: UInt64, isFinal: Bool) {
        if recordsPlayback {
            var buf = pendingPlaybackRecording ?? Data()
            buf.append(pcm24k)
            pendingPlaybackRecording = buf
        }
        pendingAdvances.append((unitSeq, epoch, UInt64(pcm24k.count / 2)))
    }

    func flushPlayback() -> PlaybackRingBuffer.Advance? {
        flushCount += 1
        return pendingAdvances.last
    }

    func drainPlayback() -> (rms: Double, advances: [PlaybackRingBuffer.Advance], recording: Data?) {
        let advances = pendingAdvances
        let rec = pendingPlaybackRecording
        pendingAdvances = []
        pendingPlaybackRecording = nil
        return (modelRMS, advances, rec)
    }

    func drainMicrophone(includeRecordingTail: Bool) -> (rms: Double, live: [Data], recording: [Data]) {
        let live = isMuted ? [] : pendingLiveUnits
        let rec = recordsMicrophone ? pendingRecordingUnits : []
        pendingLiveUnits = []
        pendingRecordingUnits = []
        return (isMuted ? 0 : micRMS, live, rec)
    }
}

@MainActor
private final class FakeAudioCaptureBackend: AudioCaptureBackend {
    var outputSnapshot = AudioOutputDeviceSnapshot(
        deviceID: 1,
        name: "AirPods Pro",
        transportType: kAudioDeviceTransportTypeBluetooth,
        route: .privateHeadphones
    )
    var authorizationStatus: AVAuthorizationStatus = .authorized
    var routeHandler: (@MainActor (AudioOutputDeviceSnapshot) -> Void)?
    private(set) var startedGraphs: [FakeAudioGraphHandle] = []

    var latestGraph: FakeAudioGraphHandle? { startedGraphs.last }

    func startRouteObserving(_ onChange: @escaping @MainActor (AudioOutputDeviceSnapshot) -> Void) -> OSStatus {
        routeHandler = onChange
        return noErr
    }

    func stopRouteObserving() {
        routeHandler = nil
    }

    func currentDefaultOutput() -> AudioOutputDeviceSnapshot { outputSnapshot }

    func microphoneAuthorizationStatus() -> AVAuthorizationStatus { authorizationStatus }

    func requestMicrophoneAccess(_ handler: @escaping @Sendable (Bool) -> Void) {
        handler(authorizationStatus == .authorized)
    }

    func startGraph(muted: Bool, recordsMicrophone: Bool, recordsPlayback: Bool) throws -> any AudioCaptureGraphHandle {
        let graph = FakeAudioGraphHandle(
            muted: muted,
            recordsMicrophone: recordsMicrophone,
            recordsPlayback: recordsPlayback
        )
        startedGraphs.append(graph)
        return graph
    }
}

// MARK: - Test Suites

struct ZeroDiskBypassCase: Sendable, CustomTestStringConvertible {
    let testDescription: String
    let isTemporary: Bool
    let captureMode: AudioCaptureMode
    let retention: AudioTrackRetentionPolicy
}

@MainActor
@Suite("Ambient RAM-Only Listening & Per-Track Retention Boundaries")
struct AmbientAndRetentionTests {
    @Test(
        "Zero-disk recording bypasses create zero directories or files on disk",
        arguments: [
            ZeroDiskBypassCase(testDescription: "ambientRAMOnly", isTemporary: false, captureMode: .ambientRAMOnly, retention: .all),
            ZeroDiskBypassCase(testDescription: "retention.disabled", isTemporary: false, captureMode: .focusedCall, retention: .disabled),
            ZeroDiskBypassCase(testDescription: "I5 isTemporary", isTemporary: true, captureMode: .focusedCall, retention: .all),
        ]
    )
    func testZeroDiskBypass(mode: ZeroDiskBypassCase) throws {
        let root = makeTestTempDir("minicpm-zero-disk")
        defer { try? FileManager.default.removeItem(at: root) }

        let recorder = DualTrackRecorder(
            baseDirectory: root.appendingPathComponent("Recordings"),
            conversationsDirectory: root.appendingPathComponent("Conversations")
        )
        try recorder.begin(
            isTemporary: mode.isTemporary,
            conversationID: UUID(),
            sessionID: UUID(),
            captureMode: mode.captureMode,
            retention: mode.retention
        )
        #expect(recorder.isDiskBypassed)
        #expect(!recorder.hasActiveSession)

        recorder.appendUserPCM16k(Data(repeating: 0x22, count: 640))
        recorder.appendModelPCM24k(Data(repeating: 0x33, count: 960))
        recorder.appendSystemPCM16k(Data(repeating: 0x44, count: 640))

        #expect(recorder.finalize() == nil)
        #expect(!FileManager.default.fileExists(atPath: root.path))
    }

    @Test func microphoneClockUsesDrainedPCMAndReanchorsAfterPause() throws {
        let dir = makeTestTempDir("minicpm-mic-clock")
        defer { try? FileManager.default.removeItem(at: dir) }
        let recorder = DualTrackRecorder(baseDirectory: dir)
        try recorder.begin(isTemporary: false)
        let second = Data(repeating: 0, count: 32_000)
        let start = Date(timeIntervalSince1970: 10_000)
        recorder.appendMicrophoneBatch([second, second], drainedAt: start.addingTimeInterval(2))
        recorder.pause()
        recorder.resume()
        recorder.appendMicrophoneBatch([second], drainedAt: start.addingTimeInterval(63))
        let track = try #require(recorder.finalize()?.trackIndex)
        #expect(track.microphoneAnchors?.count == 2)
        #expect(track.microphoneDate(at: 0) == start)
        #expect(track.microphoneDate(at: 1.5) == start.addingTimeInterval(1.5))
        #expect(track.microphoneDate(at: 2) == start.addingTimeInterval(62))
        #expect(track.microphoneDate(at: 3) == nil)
    }

    @Test("Recorded microphone activity joins short gaps across writes, ignores a spike, and resets between calls")
    func microphoneActivityIndex() throws {
        let dir = makeTestTempDir("minicpm-mic-activity")
        defer { try? FileManager.default.removeItem(at: dir) }
        let recorder = DualTrackRecorder(baseDirectory: dir)
        try recorder.begin(isTemporary: false)
        let loud = makePCM16LE(Array(repeating: 4_000, count: 1_600))
        let quiet = Data(repeating: 0, count: 3_200)
        recorder.appendUserPCM16k(loud)
        for _ in 0..<6 { recorder.appendUserPCM16k(quiet) }
        recorder.appendUserPCM16k(loud.prefix(800))
        recorder.appendUserPCM16k(loud.dropFirst(800))
        recorder.appendUserPCM16k(quiet)
        recorder.appendUserPCM16k(loud)
        let index = try #require(recorder.finalize()?.trackIndex)
        #expect(index.microphoneActivity == [0.7..<1.0])
        #expect(index.microphoneSeconds == 1 && index.modelSeconds == 0)
        try recorder.begin(isTemporary: false, retention: .init(userMic: false, modelVoice: true))
        recorder.appendUserPCM16k(loud)
        recorder.appendModelPCM24k(Data(repeating: 0, count: 48_000))
        let second = try #require(recorder.finalize()?.trackIndex)
        #expect(second.microphoneActivity.isEmpty && second.microphoneSeconds == 0 && second.modelSeconds == 1)
    }

    @Test("Independent per-track retention switches write only enabled tracks and remain playable")
    func testPerTrackRetentionCombinations() throws {
        let root = makeTestTempDir("minicpm-per-track")
        defer { try? FileManager.default.removeItem(at: root) }
        let conversations = root.appendingPathComponent("Conversations")
        let legacy = root.appendingPathComponent("Recordings")
        let persistence = ConversationPersistenceStore(directory: conversations)
        let recorder = DualTrackRecorder(baseDirectory: legacy, conversationsDirectory: conversations)
        let player = DualTrackAudioPlayer(recordingsDirectory: legacy, conversationsDirectory: conversations)
        defer { player.stop() }

        let conversationID = UUID()
        let userData = makePCM16LE([16_000, -16_000, 8_000, -8_000])
        let modelData = makePCM16LE([12_000, -12_000, 6_000, -6_000])
        let systemData = makePCM16LE([4_000, -4_000, 2_000, -2_000])

        // 1. userMic only
        let userOnlyID = UUID()
        try recorder.begin(
            isTemporary: false,
            conversationID: conversationID,
            sessionID: userOnlyID,
            captureMode: .focusedCall,
            retention: AudioTrackRetentionPolicy(userMic: true, modelVoice: false, systemAudio: false)
        )
        recorder.appendUserPCM16k(userData)
        recorder.appendModelPCM24k(modelData)
        recorder.appendSystemPCM16k(systemData)
        let userOnlyRef = try #require(recorder.finalize())
        let userOnlyDir = try #require(persistence.sessionDirectory(conversationID: conversationID, sessionID: userOnlyID))
        #expect(FileManager.default.fileExists(atPath: userOnlyDir.appendingPathComponent("user-16k.pcm").path))
        #expect(!FileManager.default.fileExists(atPath: userOnlyDir.appendingPathComponent("model-24k.pcm").path))
        #expect(!FileManager.default.fileExists(atPath: userOnlyDir.appendingPathComponent("system-16k.pcm").path))
        #expect(try Data(contentsOf: userOnlyDir.appendingPathComponent("user-16k.pcm")) == userData)
        let userOnlyPeaks = try #require(userOnlyRef.waveformPeaks)
        #expect(userOnlyPeaks.contains { $0.you > 0 } && userOnlyPeaks.allSatisfy { $0.model == 0 })
        try player.seek(to: 0, for: userOnlyRef, startPlaying: false)
        #expect(player.playingRecordingID == userOnlyRef.id)

        // 2. modelVoice only
        let modelOnlyID = UUID()
        try recorder.begin(
            isTemporary: false,
            conversationID: conversationID,
            sessionID: modelOnlyID,
            captureMode: .focusedCall,
            retention: AudioTrackRetentionPolicy(userMic: false, modelVoice: true, systemAudio: false)
        )
        recorder.appendUserPCM16k(userData)
        recorder.appendModelPCM24k(modelData)
        recorder.appendSystemPCM16k(systemData)
        let modelOnlyRef = try #require(recorder.finalize())
        let modelOnlyDir = try #require(persistence.sessionDirectory(conversationID: conversationID, sessionID: modelOnlyID))
        #expect(!FileManager.default.fileExists(atPath: modelOnlyDir.appendingPathComponent("user-16k.pcm").path))
        #expect(FileManager.default.fileExists(atPath: modelOnlyDir.appendingPathComponent("model-24k.pcm").path))
        #expect(!FileManager.default.fileExists(atPath: modelOnlyDir.appendingPathComponent("system-16k.pcm").path))
        let modelOnlyPeaks = try #require(modelOnlyRef.waveformPeaks)
        #expect(modelOnlyPeaks.allSatisfy { $0.you == 0 } && modelOnlyPeaks.contains { $0.model > 0 })
        try player.seek(to: 0, for: modelOnlyRef, startPlaying: false)
        #expect(player.playingRecordingID == modelOnlyRef.id)

        // 3. systemAudio only with NO system audio appended -> zero disk artifacts
        let unusedSystemID = UUID()
        try recorder.begin(
            isTemporary: false,
            conversationID: conversationID,
            sessionID: unusedSystemID,
            captureMode: .focusedCall,
            retention: AudioTrackRetentionPolicy(userMic: false, modelVoice: false, systemAudio: true)
        )
        recorder.appendUserPCM16k(userData)
        recorder.appendModelPCM24k(modelData)
        #expect(recorder.finalize() == nil)
        let unusedSystemDir = try #require(persistence.sessionDirectory(conversationID: conversationID, sessionID: unusedSystemID))
        #expect(!FileManager.default.fileExists(atPath: unusedSystemDir.path))

        // 4. systemAudio only WITH system audio appended -> lazily writes system-16k.pcm only
        let systemOnlyID = UUID()
        try recorder.begin(
            isTemporary: false,
            conversationID: conversationID,
            sessionID: systemOnlyID,
            captureMode: .focusedCall,
            retention: AudioTrackRetentionPolicy(userMic: false, modelVoice: false, systemAudio: true)
        )
        recorder.appendSystemPCM16k(systemData)
        let systemOnlyRef = try #require(recorder.finalize())
        let systemOnlyDir = try #require(persistence.sessionDirectory(conversationID: conversationID, sessionID: systemOnlyID))
        #expect(!FileManager.default.fileExists(atPath: systemOnlyDir.appendingPathComponent("user-16k.pcm").path))
        #expect(!FileManager.default.fileExists(atPath: systemOnlyDir.appendingPathComponent("model-24k.pcm").path))
        #expect(try Data(contentsOf: systemOnlyDir.appendingPathComponent("system-16k.pcm")) == systemData)
        try player.seek(to: 0, for: systemOnlyRef, startPlaying: false)
        #expect(player.playingRecordingID == systemOnlyRef.id)
    }

    @Test("Legacy three-track recording writes, protects in inventory cleanup, and reclaims all three files")
    func testLegacyThreeTrackReclaimAndInventory() throws {
        let root = makeTestTempDir("minicpm-legacy-3track")
        defer { try? FileManager.default.removeItem(at: root) }
        let recordings = root.appendingPathComponent("Recordings")
        let recorder = DualTrackRecorder(baseDirectory: recordings)

        try recorder.begin(isTemporary: false, captureMode: .focusedCall, retention: .all)
        recorder.appendUserPCM16k(Data(repeating: 1, count: 64))
        recorder.appendModelPCM24k(Data(repeating: 2, count: 96))
        recorder.appendSystemPCM16k(Data(repeating: 3, count: 64))
        let ref = try #require(recorder.finalize())

        let userURL = recordings.appendingPathComponent(ref.userTrackFilename)
        let modelURL = recordings.appendingPathComponent(ref.modelTrackFilename)
        let systemURL = recordings.appendingPathComponent(DualTrackRecorder.systemTrackName(ref.id, inWorkspace: false))
        #expect(FileManager.default.fileExists(atPath: userURL.path))
        #expect(FileManager.default.fileExists(atPath: modelURL.path))
        #expect(FileManager.default.fileExists(atPath: systemURL.path))

        // Cleanup retaining `ref` must preserve all three track files including system audio.
        try LocalStorageInventory.deleteUnreferencedLegacyRecordings(in: root, retaining: [ref])
        #expect(FileManager.default.fileExists(atPath: systemURL.path))

        recorder.reclaim(ref)
        #expect(!FileManager.default.fileExists(atPath: userURL.path))
        #expect(!FileManager.default.fileExists(atPath: modelURL.path))
        #expect(!FileManager.default.fileExists(atPath: systemURL.path))
    }

    @Test func finishingAHoldClosesInputWithoutFlushingOutputOrDrainingRecording() throws {
        let backend = FakeAudioCaptureBackend()
        let host = MacAudioHost(recordingsDirectory: FileManager.default.temporaryDirectory,
                                backend: backend, contentionProvider: FakeContentionProvider())
        host.setMicMuted(true)
        try host.startAudioCapture(isTemporary: true)
        defer { host.stopAudioCapture() }
        let graph = try #require(backend.latestGraph)
        #expect(graph.isMuted && !host.captureTruth.micCapturing)
        host.setMicMuted(false)
        let tail = makePCM16LE([10, 20, 30])
        graph.pendingLiveUnits = [tail]
        graph.pendingRecordingUnits = [Data(count: 12)]
        #expect(host.finishMicrophoneTurn() == [tail])
        #expect(host.finishMicrophoneTurn().isEmpty && graph.pendingRecordingUnits.count == 1)
        #expect(graph.isMuted && graph.isRunning && graph.flushCount == 0 && !host.captureTruth.micCapturing)
        var played: UInt64 = 0
        host.onPlayedFramesAdvanced = { _, _, frames in played = frames }
        host.enqueueModelPlayback(Data(count: 96), unitSeq: 1, epoch: 0, isFinal: true)
        host.pumpAudioForTesting()
        #expect(played == 48 && !host.captureTruth.micCapturing)
    }

    @Test func microphoneAuthorizationPrecedesCaptureAndNeedsExplicitRetry() throws {
        let backend = FakeAudioCaptureBackend()
        let host = MacAudioHost(recordingsDirectory: FileManager.default.temporaryDirectory,
                                backend: backend, contentionProvider: FakeContentionProvider())
        for status in [AVAuthorizationStatus.notDetermined, .denied, .restricted] {
            backend.authorizationStatus = status
            #expect(throws: (any Error).self) { try host.startAudioCapture(isTemporary: true) }
            #expect(backend.startedGraphs.isEmpty && !host.captureTruth.micCapturing)
        }
        backend.authorizationStatus = .authorized
        #expect(backend.startedGraphs.isEmpty)
        try host.startAudioCapture(isTemporary: true)
        #expect(backend.startedGraphs.count == 1 && host.captureTruth.micCapturing)
        host.stopAudioCapture()
    }

    @Test("MacAudioHost ambientRAMOnly streams PCM to consumer and RAM catch-up buffer with zero disk writes")
    func testHostAmbientRAMOnlyEndToEnd() throws {
        let root = makeTestTempDir("minicpm-host-ambient")
        defer { try? FileManager.default.removeItem(at: root) }

        let backend = FakeAudioCaptureBackend()
        let contentionProvider = FakeContentionProvider()
        let host = MacAudioHost(
            recordingsDirectory: root.appendingPathComponent("Recordings"),
            conversationsDirectory: root.appendingPathComponent("Conversations"),
            ambientBufferDuration: .thirtySeconds,
            trackRetentionPolicy: .all,
            backend: backend,
            contentionProvider: contentionProvider
        )

        var deliveredUnits: [Data] = []
        host.onCapturedAudioUnit = { deliveredUnits.append($0) }

        try host.startAmbientListening(bufferDuration: .fifteenSeconds)
        #expect(host.captureMode == .ambientRAMOnly)
        #expect(host.captureTruth.micCapturing)
        #expect(host.ambientBuffer.duration == .fifteenSeconds)

        let graph = try #require(backend.latestGraph)
        #expect(!graph.recordsMicrophone)
        #expect(!graph.recordsPlayback)

        let unit1 = makePCM16LE([100, 200, 300, 400])
        let unit2 = makePCM16LE([500, 600, 700, 800])
        graph.pendingLiveUnits = [unit1, unit2]
        host.enqueueModelPlayback(makePCM16LE([900, 1000]), unitSeq: 1, epoch: 1, isFinal: true)
        host.appendSystemAudioPCM16k(makePCM16LE([1100, 1200]))
        host.pumpAudioForTesting()

        #expect(deliveredUnits == [unit1, unit2])
        let snapshot = host.extractAmbientCatchUpPCM16k()
        #expect(decodePCM16LE(snapshot.pcm16le) == [100, 200, 300, 400, 500, 600, 700, 800])
        #expect(host.finalizeRecording() == nil)
        #expect(!FileManager.default.fileExists(atPath: root.path))

        // Stop immediately zeroes backing RAM storage and extinguishes capture truth.
        host.stopAudioCapture()
        #expect(!host.captureTruth.micCapturing)
        #expect(host.ambientBuffer.isEmpty)
        #expect(host.ambientBuffer.debugRawStorageIsAllZero())
        #expect(!FileManager.default.fileExists(atPath: root.path))
    }

    @Test("MacAudioHost focusedCall honors per-track retention and I5 temporary bypass")
    func testHostFocusedCallRetentionAndI5Bypass() throws {
        let root = makeTestTempDir("minicpm-host-focused")
        defer { try? FileManager.default.removeItem(at: root) }
        let recordings = root.appendingPathComponent("Recordings")
        let conversations = root.appendingPathComponent("Conversations")

        let backend = FakeAudioCaptureBackend()
        let host = MacAudioHost(
            recordingsDirectory: recordings,
            conversationsDirectory: conversations,
            backend: backend,
            contentionProvider: FakeContentionProvider()
        )

        // Focused call with userMic=true, modelVoice=false, systemAudio=true
        let policy = AudioTrackRetentionPolicy(userMic: true, modelVoice: false, systemAudio: true)
        try host.startAudioCapture(
            isTemporary: false,
            conversationID: nil,
            sessionID: nil,
            mode: .focusedCall,
            retentionPolicy: policy
        )
        let graph = try #require(backend.latestGraph)
        #expect(graph.recordsMicrophone)
        #expect(!graph.recordsPlayback)

        let micChunk = makePCM16LE([1000, -1000, 2000, -2000])
        let sysChunk = makePCM16LE([300, -300])
        graph.pendingLiveUnits = [micChunk]
        graph.pendingRecordingUnits = [micChunk]
        host.enqueueModelPlayback(makePCM16LE([500, -500]), unitSeq: 1, epoch: 1, isFinal: true)
        host.appendSystemAudioPCM16k(sysChunk)
        host.pumpAudioForTesting()

        let ref = try #require(host.finalizeRecording())
        #expect(FileManager.default.fileExists(atPath: recordings.appendingPathComponent(ref.userTrackFilename).path))
        #expect(!FileManager.default.fileExists(atPath: recordings.appendingPathComponent(ref.modelTrackFilename).path))
        #expect(FileManager.default.fileExists(
            atPath: recordings.appendingPathComponent(DualTrackRecorder.systemTrackName(ref.id, inWorkspace: false)).path
        ))

        // Temporary call (I5) physically bypasses all writers even with retentionPolicy == .all
        let tempRoot = makeTestTempDir("minicpm-host-temp")
        defer { try? FileManager.default.removeItem(at: tempRoot) }
        let tempHost = MacAudioHost(
            recordingsDirectory: tempRoot.appendingPathComponent("Recordings"),
            conversationsDirectory: tempRoot.appendingPathComponent("Conversations"),
            trackRetentionPolicy: .all,
            backend: FakeAudioCaptureBackend(),
            contentionProvider: FakeContentionProvider()
        )
        try tempHost.startAudioCapture(isTemporary: true)
        tempHost.appendSystemAudioPCM16k(sysChunk)
        tempHost.pumpAudioForTesting()
        #expect(tempHost.finalizeRecording() == nil)
        #expect(!FileManager.default.fileExists(atPath: tempRoot.path))
    }

    @Test("MacAudioHost immediately clears ambient RAM buffer on screen lock, app lock, and temporary exit")
    func testHostSecurityBoundaryZeroesAmbientBuffer() throws {
        let root = makeTestTempDir("minicpm-host-sec")
        defer { try? FileManager.default.removeItem(at: root) }
        let backend = FakeAudioCaptureBackend()
        let host = MacAudioHost(
            recordingsDirectory: root,
            backend: backend,
            contentionProvider: FakeContentionProvider()
        )

        for reason in [AmbientBufferClearReason.screenLocked, .appLocked, .temporarySessionExited] {
            try host.startAmbientListening(isTemporary: reason == .temporarySessionExited)
            let graph = try #require(backend.latestGraph)
            graph.pendingLiveUnits = [makePCM16LE([1234, 5678, -9012, 3456])]
            host.pumpAudioForTesting()
            #expect(host.ambientBuffer.bufferedSamples == 4)

            host.handleSecurityBoundaryEvent(reason)
            #expect(!host.captureTruth.micCapturing)
            #expect(host.ambientBuffer.isEmpty)
            #expect(host.ambientBuffer.debugRawStorageIsAllZero())
        }
        #expect(!FileManager.default.fileExists(atPath: root.path))
    }
}

@Suite("AmbientAudioRingBuffer RAM-Only Circular Catch-Up Guarantees")
struct AmbientAudioRingBufferTests {
    @Test("Defaults to 30 seconds at 16 kHz and supports 15/30/60 second configurations")
    func testDefaultAndSupportedDurations() {
        let buffer = AmbientAudioRingBuffer()
        #expect(buffer.duration == .thirtySeconds)
        #expect(buffer.sampleRate == 16_000)
        #expect(buffer.capacitySamples == 480_000)
        #expect(buffer.capacityBytes == 960_000)
        #expect(buffer.isEmpty)

        #expect(AmbientAudioRingBuffer(duration: .fifteenSeconds).capacitySamples == 240_000)
        #expect(AmbientAudioRingBuffer(duration: .sixtySeconds).capacitySamples == 960_000)
    }

    @Test("Circular wrap-around preserves chronological order and supports partial tail extraction")
    func testWrapAroundAndTailExtraction() {
        // Use sampleRate = 2 Hz so 15s capacity = 30 samples for crisp exact verification.
        let ring = AmbientAudioRingBuffer(duration: .fifteenSeconds, sampleRate: 2)
        #expect(ring.capacitySamples == 30)

        // Append 20 samples (no wrap yet).
        ring.appendPCM16LE(makePCM16LE((1...20).map(Int16.init)))
        let initial = ring.extractSnapshot()
        #expect(decodePCM16LE(initial.pcm16le) == (1...20).map(Int16.init))
        #expect(initial.sampleCount == 20)
        #expect(initial.durationSeconds == 10.0)
        #expect(!initial.wasTruncatedByWindow)

        // Append 25 more samples -> total 45 written, buffer wraps and retains samples 16...45.
        ring.appendPCM16LE(makePCM16LE((21...45).map(Int16.init)))
        let wrapped = ring.extractSnapshot()
        #expect(decodePCM16LE(wrapped.pcm16le) == (16...45).map(Int16.init))
        #expect(wrapped.sampleCount == 30)
        #expect(wrapped.durationSeconds == 15.0)
        #expect(wrapped.wasTruncatedByWindow)

        // Partial tail extraction across wrapped boundary: last 4 seconds = last 8 samples (38...45).
        let tail = ring.extractSnapshot(lastSeconds: 4.0)
        #expect(decodePCM16LE(tail.pcm16le) == (38...45).map(Int16.init))
        #expect(tail.sampleCount == 8)
        #expect(tail.durationSeconds == 4.0)

        // Invalid non-positive / NaN lastSeconds yields empty snapshot without corrupting ring.
        #expect(ring.extractSnapshot(lastSeconds: 0).isEmpty)
        #expect(ring.extractSnapshot(lastSeconds: -5).isEmpty)
        #expect(ring.extractSnapshot(lastSeconds: -.infinity).isEmpty)
        #expect(ring.extractSnapshot(lastSeconds: .nan).isEmpty)
        #expect(ring.bufferedSamples == 30)

        // Very large finite and +infinity lastSeconds clamp safely to buffered count without Int overflow.
        for huge in [1e18, Double.greatestFiniteMagnitude, Double.infinity] {
            let clamped = ring.extractSnapshot(lastSeconds: huge)
            #expect(clamped.sampleCount == 30)
            #expect(decodePCM16LE(clamped.pcm16le) == (16...45).map(Int16.init))
        }
    }

    @Test("Oversized single append retains only the newest capacity window and rejects odd-byte payloads")
    func testOversizedWriteAndOddByteGuard() {
        let ring = AmbientAudioRingBuffer(duration: .fifteenSeconds, sampleRate: 1) // capacity = 15
        ring.appendPCM16LE(Data([0x01, 0x02, 0x03])) // odd byte count ignored
        #expect(ring.isEmpty)

        ring.appendPCM16LE(makePCM16LE((1...50).map(Int16.init)))
        let snap = ring.extractSnapshot()
        #expect(decodePCM16LE(snap.pcm16le) == (36...50).map(Int16.init))
        #expect(snap.wasTruncatedByWindow)
    }

    @Test("Clear and clearAfterExtract immediately zero every backing sample in RAM")
    func testSecureClearZeroesRawStorage() {
        let ring = AmbientAudioRingBuffer(duration: .fifteenSeconds, sampleRate: 4) // capacity = 60
        let samples = (1...60).map { Int16($0 * 100) }
        samples.withUnsafeBufferPointer { ring.appendSamples($0) }
        #expect(!ring.debugRawStorageIsAllZero())

        ring.clear()
        #expect(ring.isEmpty)
        #expect(ring.bufferedSamples == 0)
        #expect(ring.totalWrittenSamples == 0)
        #expect(ring.debugRawStorageIsAllZero())

        // Also test atomic extract + clearAfterExtract.
        ring.appendPCM16LE(makePCM16LE([11, 22, 33, 44]))
        let extracted = ring.extractSnapshot(clearAfterExtract: true)
        #expect(decodePCM16LE(extracted.pcm16le) == [11, 22, 33, 44])
        #expect(ring.isEmpty)
        #expect(ring.debugRawStorageIsAllZero())
    }

    @Test("Duration reconfiguration preserves newest samples when shrinking or expanding")
    func testDurationResizePreservesChronologicalNewest() {
        let ring = AmbientAudioRingBuffer(duration: .thirtySeconds, sampleRate: 1) // 30 samples
        ring.appendPCM16LE(makePCM16LE((1...25).map(Int16.init)))

        // Shrink 30s -> 15s: keeps newest 15 samples (11...25).
        ring.setDuration(.fifteenSeconds)
        #expect(ring.duration == .fifteenSeconds)
        #expect(ring.capacitySamples == 15)
        let shrunk = ring.extractSnapshot()
        #expect(decodePCM16LE(shrunk.pcm16le) == (11...25).map(Int16.init))
        #expect(shrunk.wasTruncatedByWindow)

        // Expand 15s -> 60s: preserves existing 15 samples and accepts more without wrapping.
        ring.setDuration(.sixtySeconds)
        #expect(ring.capacitySamples == 60)
        ring.appendPCM16LE(makePCM16LE([26, 27, 28]))
        #expect(decodePCM16LE(ring.extractPCM16LE()) == (11...28).map(Int16.init))
    }

    @Test("Concurrent producers and readers stay lock-safe and sample-aligned")
    func testConcurrentAccessSafety() async {
        let ring = AmbientAudioRingBuffer(duration: .fifteenSeconds, sampleRate: 100)
        let chunk = makePCM16LE([Int16](repeating: 42, count: 50))

        await withTaskGroup(of: Void.self) { group in
            group.addTask {
                for _ in 0..<200 {
                    ring.appendPCM16LE(chunk)
                }
            }
            group.addTask {
                for _ in 0..<200 {
                    let snap = ring.extractSnapshot(lastSeconds: 2.0)
                    #expect(snap.pcm16le.count == snap.sampleCount * 2)
                    #expect(snap.sampleCount <= ring.capacitySamples)
                }
            }
            group.addTask {
                for i in 0..<20 {
                    if i.isMultiple(of: 5) { ring.clear() }
                    _ = ring.bufferedDurationSeconds
                }
            }
        }
        ring.clear()
        #expect(ring.debugRawStorageIsAllZero())
    }
}

@MainActor
@Suite("AudioContentionMonitor Classification & Smooth Ambient Yield")
struct AudioContentionMonitorTests {
    @Test("Ignores self PID, macOS passive audio daemons, and playback-only apps")
    func testNoFalsePositivesForSelfDaemonsOrPlayback() {
        let snapshot = AudioContentionSnapshot(
            processes: [
                // Sidelamp itself capturing microphone
                AudioProcessActivity(pid: 1000, bundleIdentifier: "dev.icebluesakura.sidelamp.macos", isRunningInput: true, isRunningOutput: true, inputDeviceIDs: [89]),
                // Passive macOS background daemons observed on macOS 27
                AudioProcessActivity(pid: 819, bundleIdentifier: nil, isRunningInput: true, isRunningOutput: false, inputDeviceIDs: []),
                AudioProcessActivity(pid: 1361, bundleIdentifier: "com.apple.CoreSpeech", isRunningInput: true, isRunningOutput: false, inputDeviceIDs: []),
                AudioProcessActivity(pid: 79562, bundleIdentifier: "com.apple.MediaRemoteUIService", isRunningInput: true, isRunningOutput: false, inputDeviceIDs: []),
                // Browser watching video (output only)
                AudioProcessActivity(pid: 2001, bundleIdentifier: "com.google.Chrome", isRunningInput: false, isRunningOutput: true, inputDeviceIDs: []),
                // Zoom open idle in background (not in meeting)
                AudioProcessActivity(pid: 2002, bundleIdentifier: "us.zoom.xos", isRunningInput: false, isRunningOutput: false, inputDeviceIDs: []),
            ],
            defaultInputDeviceID: 89,
            defaultInputRunningSomewhere: true,
            currentPID: 1000
        )

        #expect(AudioContentionMonitor.classify(snapshot) == .clear)
    }

    @Test("Classifies communication calls, meeting apps, and external mic capture with clear priority")
    func testContentionClassificationPriority() {
        let zoom = AudioProcessActivity(pid: 3001, bundleIdentifier: "us.zoom.xos", isRunningInput: true, isRunningOutput: true, inputDeviceIDs: [89])
        let teams = AudioProcessActivity(pid: 3002, bundleIdentifier: "com.microsoft.teams2", isRunningInput: true, isRunningOutput: false, inputDeviceIDs: [89])
        let chromeMeet = AudioProcessActivity(pid: 3003, bundleIdentifier: "com.google.Chrome", isRunningInput: true, isRunningOutput: true, inputDeviceIDs: [89])
        let faceTime = AudioProcessActivity(pid: 3004, bundleIdentifier: "com.apple.avconferenced", isRunningInput: false, isRunningOutput: true, inputDeviceIDs: [])

        // External browser meeting mic input
        let browserState = AudioContentionMonitor.classify(
            AudioContentionSnapshot(processes: [chromeMeet], defaultInputDeviceID: 89, defaultInputRunningSomewhere: true, currentPID: 1000)
        )
        #expect(browserState.info?.kind == .externalMicrophoneCapture)
        #expect(browserState.info?.primaryBundleIdentifier == "com.google.Chrome")

        // Meeting app takes priority over generic external capture
        let meetingState = AudioContentionMonitor.classify(
            AudioContentionSnapshot(processes: [chromeMeet, zoom, teams], defaultInputDeviceID: 89, defaultInputRunningSomewhere: true, currentPID: 1000)
        )
        #expect(meetingState.info?.kind == .meetingApp)
        #expect(meetingState.info?.contendingProcesses.map(\.pid) == [3001, 3002])

        // System FaceTime / Phone call takes highest priority even when muted (output-only on avconferenced)
        let callState = AudioContentionMonitor.classify(
            AudioContentionSnapshot(processes: [chromeMeet, zoom, faceTime], defaultInputDeviceID: 89, defaultInputRunningSomewhere: true, currentPID: 1000)
        )
        #expect(callState.info?.kind == .communicationCall)
        #expect(callState.info?.primaryBundleIdentifier == "com.apple.avconferenced")
    }

    @Test("AudioContentionMonitor deduplicates unchanged notifications and re-evaluates on policy change")
    func testMonitorTransitionsAndDeduplication() {
        let provider = FakeContentionProvider()
        var transitions: [AudioContentionState] = []
        let monitor = AudioContentionMonitor(provider: provider) { transitions.append($0) }
        #expect(monitor.state == .clear)
        #expect(monitor.startObserving() == noErr)
        #expect(transitions.isEmpty)

        let zoomSnap = AudioContentionSnapshot(
            processes: [AudioProcessActivity(pid: 4001, bundleIdentifier: "us.zoom.xos", isRunningInput: true, inputDeviceIDs: [89])],
            defaultInputDeviceID: 89,
            defaultInputRunningSomewhere: true,
            currentPID: 1000
        )
        provider.push(zoomSnap)
        provider.push(zoomSnap) // duplicate should not refire
        #expect(transitions.count == 1)
        #expect(transitions[0].info?.kind == .meetingApp)

        // Adding Zoom PID to ignoredPIDs clears contention immediately.
        var customPolicy = AudioContentionPolicy.default
        customPolicy.ignoredPIDs.insert(4001)
        monitor.policy = customPolicy
        #expect(monitor.state == .clear)
        #expect(transitions.count == 2)
        #expect(transitions[1] == .clear)

        monitor.stopObserving()
        #expect(!provider.isObserving)
    }

    @Test("MacAudioHost smoothly yields ambient listening on contention, zeroes buffer, and requires explicit resume")
    func testHostAmbientContentionYieldAndExplicitResume() throws {
        let root = makeTestTempDir("minicpm-host-contention")
        defer { try? FileManager.default.removeItem(at: root) }

        let backend = FakeAudioCaptureBackend()
        let provider = FakeContentionProvider()
        let host = MacAudioHost(
            recordingsDirectory: root,
            backend: backend,
            contentionProvider: provider
        )

        var contentionEvents: [AudioContentionState] = []
        var truthHistory: [Bool] = []
        host.onAudioContentionChanged = { contentionEvents.append($0) }
        host.onCaptureTruthChanged = { truthHistory.append($0.micCapturing) }

        try host.startAmbientListening()
        let firstGraph = try #require(backend.latestGraph)
        firstGraph.pendingLiveUnits = [makePCM16LE([10, 20, 30, 40])]
        host.pumpAudioForTesting()
        #expect(host.captureTruth.micCapturing)
        #expect(host.ambientBuffer.bufferedSamples == 4)

        // Incoming Zoom meeting grabs microphone.
        provider.push(AudioContentionSnapshot(
            processes: [AudioProcessActivity(pid: 5001, bundleIdentifier: "us.zoom.xos", isRunningInput: true, inputDeviceIDs: [89])],
            defaultInputDeviceID: 89,
            defaultInputRunningSomewhere: true,
            currentPID: 1000
        ))

        #expect(host.isYieldedForContention)
        #expect(host.currentContentionState.info?.kind == .meetingApp)
        #expect(!host.captureTruth.micCapturing)
        #expect(!firstGraph.isRunning)
        #expect(host.ambientBuffer.isEmpty)
        #expect(host.ambientBuffer.debugRawStorageIsAllZero())
        #expect(contentionEvents.last?.info?.kind == .meetingApp)

        // Attempting to resume while Zoom is still active stays safely yielded.
        #expect(try !host.resumeAfterContention())
        #expect(host.isYieldedForContention)
        #expect(!host.captureTruth.micCapturing)

        // Zoom meeting ends -> monitor reports clear, but host does NOT silently auto-resume (L2 safe).
        provider.push(AudioContentionSnapshot(processes: [], defaultInputDeviceID: 89, defaultInputRunningSomewhere: false, currentPID: 1000))
        #expect(host.currentContentionState == .clear)
        #expect(contentionEvents.last == .clear)
        #expect(host.isYieldedForContention)
        #expect(!host.captureTruth.micCapturing)

        // Explicit user/store confirmation resumes ambient capture cleanly.
        #expect(try host.resumeAfterContention())
        #expect(!host.isYieldedForContention)
        #expect(host.captureTruth.micCapturing)
        #expect(backend.startedGraphs.count == 2)
        #expect(!FileManager.default.fileExists(atPath: root.path))
        #expect(truthHistory == [true, false, true])
    }

    @Test("Starting ambient listening while contention is already active yields immediately without starting graph")
    func testStartAmbientWhileAlreadyContendedYieldsImmediately() throws {
        let root = makeTestTempDir("minicpm-host-precontended")
        defer { try? FileManager.default.removeItem(at: root) }

        let backend = FakeAudioCaptureBackend()
        let provider = FakeContentionProvider(snapshot: AudioContentionSnapshot(
            processes: [AudioProcessActivity(pid: 6001, bundleIdentifier: "com.apple.TelephonyUtilities", isRunningInput: false, isRunningOutput: true)],
            currentPID: 1000
        ))
        let host = MacAudioHost(
            recordingsDirectory: root,
            backend: backend,
            contentionProvider: provider
        )

        try host.startAmbientListening()
        #expect(host.isYieldedForContention)
        #expect(!host.captureTruth.micCapturing)
        #expect(backend.startedGraphs.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: root.path))
    }
}
