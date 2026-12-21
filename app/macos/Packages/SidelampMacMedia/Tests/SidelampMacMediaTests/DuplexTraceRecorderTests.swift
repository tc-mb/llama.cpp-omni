import AVFoundation
import CoreAudio
import Darwin
import Foundation
import SidelampDuplexCore
import Testing
@testable import SidelampMacMedia

@Suite("DuplexTraceRecorder & Media Integration")
struct DuplexTraceRecorderTests {
    private static func makeTempDir() throws -> URL {
        let dir = makeTestTempDir("sidelamp-trace")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @Test("A permanently failed event stream stops subsequent PCM writes, including already-open tracks")
    @MainActor
    func noUnindexedPCMAfterEventFailure() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let recorder = DuplexTraceRecorder()
        let prov = MeasurementProvenance(runtime: .fixture, capture: .injectedTestInput, render: .injectedTestRender)
        let id = UUID()
        let url = try recorder.begin(in: root, configuration: .init(sessionID: id, provenance: prov))
        let pcm = Data(repeating: 1, count: 32_000)
        recorder.recordAudio(pcm, channel: .userInput16k, sessionID: id.uuidString, epoch: 1, unitSeq: 1)
        recorder.record(event: .init(sessionID: id.uuidString, epoch: 1, provenance: prov,
                                     kind: .runtimeProfile(executor: "fixture", tokenIds: nil, sampler: .init(temperature: .nan))))
        recorder.recordAudio(pcm, channel: .userInput16k, sessionID: id.uuidString, epoch: 1, unitSeq: 2)
        recorder.recordAudio(pcm, channel: .generated24k, sessionID: id.uuidString, epoch: 1, unitSeq: 2)
        recorder.flushAndClose(clean: true)
        let loaded = try DuplexTraceRecorder.loadBundle(at: url)
        #expect(loaded.manifest.writeErrorCount == 1)
        #expect(loaded.manifest.pcmSliceCount == 1)
        #expect(loaded.actualFileSizes["user-16k.pcm"] == 32_000)
        #expect(!FileManager.default.fileExists(atPath: url.appendingPathComponent("generated-24k.pcm").path))
    }

    @Test("Writes 5 files with 0700/0600 permissions, exact PCM slice fidelity, LiveUnitMetrics round-trip, and idempotent close")
    @MainActor
    func fiveFilesAndSliceFidelity() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let traceRoot = root.appendingPathComponent("traces", isDirectory: true)
        let sessionID = UUID()
        let prov = MeasurementProvenance(runtime: .fixture, capture: .injectedTestInput, render: .injectedTestRender)

        let recorder = DuplexTraceRecorder()
        let bundleURL = try recorder.begin(
            in: traceRoot,
            createParentIfMissing: true,
            configuration: DuplexTraceSessionConfiguration(
                sessionID: sessionID,
                callLabel: "unit-test",
                provenance: prov,
                modelFilename: "MiniCPM-o-5.gguf",
                listenProbScale: 1.25,
                retention: .all
            )
        )

        // Initial manifest records finalizedCleanly == false before close.
        let initialLoaded = try DuplexTraceRecorder.loadBundle(at: bundleURL)
        #expect(initialLoaded.manifest.finalizedCleanly == false)

        let user1 = Data((0..<64).map { UInt8($0) })
        let user2 = Data((64..<128).map { UInt8($0) })
        let gen1 = Data(repeating: 0x3A, count: 48)
        let ren1 = Data(repeating: 0x5C, count: 24)

        recorder.record(event: DuplexDiagnosticEvent(sessionID: sessionID.uuidString, epoch: 1, provenance: prov, kind: .runtimeProfile(executor: "stream", tokenIds: nil, sampler: nil)))
        recorder.record(event: DuplexDiagnosticEvent(sessionID: sessionID.uuidString, epoch: 1, unitSeq: 1, provenance: prov, kind: .unitMetrics(LiveUnitMetrics(msEncode: 12.5, msUnitWall: 250.0, rtf: 0.25))))
        recorder.recordAudio(user1, channel: .userInput16k, sessionID: sessionID.uuidString, epoch: 1, unitSeq: 1)
        recorder.recordAudio(user2, channel: .userInput16k, sessionID: sessionID.uuidString, epoch: 1, unitSeq: 2)
        recorder.recordAudio(gen1, channel: .generated24k, sessionID: sessionID.uuidString, epoch: 1, unitSeq: 1, accepted: true)
        recorder.recordAudio(ren1, channel: .rendered24k, sessionID: sessionID.uuidString, epoch: 1, unitSeq: 1, accepted: true)

        recorder.flushAndClose(clean: true, linkedRecordingSessionID: sessionID)
        // Idempotent second call must not overwrite finalizedCleanly or throw.
        recorder.flushAndClose(clean: false)
        #expect(!recorder.hasActiveSession)

        let fm = FileManager.default
        let dirAttrs = try fm.attributesOfItem(atPath: bundleURL.path)
        #expect((dirAttrs[.posixPermissions] as? Int) == 0o700)
        for name in ["manifest.json", "events.jsonl", "user-16k.pcm", "generated-24k.pcm", "model-24k.pcm"] {
            let attrs = try fm.attributesOfItem(atPath: bundleURL.appendingPathComponent(name).path)
            #expect((attrs[.posixPermissions] as? Int) == 0o600)
        }

        let loaded = try DuplexTraceRecorder.loadBundle(at: bundleURL)
        #expect(loaded.manifest.finalizedCleanly == true)
        #expect(loaded.manifest.executor == "stream")
        #expect(loaded.manifest.linkedRecordingSessionID == sessionID.uuidString)
        #expect(loaded.manifest.eventCount == 2)
        #expect(loaded.manifest.pcmSliceCount == 4)
        #expect(loaded.manifest.lastSeq == 6)
        #expect(loaded.manifest.tracks.first(where: { $0.channel == .userInput16k })?.sliceCount == 2)
        #expect(loaded.manifest.writeErrorCount == 0)
        #expect(loaded.manifest.droppedEvents == 0)
        #expect(loaded.manifest.droppedPCMBytes == 0)
        #expect(loaded.lines.contains {
            if case .event(let e) = $0.payload, case .unitMetrics(let m) = e.kind {
                return m.msEncode == 12.5 && m.msUnitWall == 250.0
            }
            return false
        })

        let pcmSlices = loaded.lines.compactMap { line -> DiagnosticPCMSlice? in
            if case .pcm(let s) = line.payload { return s }
            return nil
        }
        #expect(pcmSlices.count == 4)
        #expect(try DuplexTraceRecorder.readSlice(from: bundleURL, filename: "user-16k.pcm", byteOffset: pcmSlices[0].byteOffset, byteLength: pcmSlices[0].byteLength) == user1)
        #expect(try DuplexTraceRecorder.readSlice(from: bundleURL, filename: "user-16k.pcm", byteOffset: pcmSlices[1].byteOffset, byteLength: pcmSlices[1].byteLength) == user2)
        #expect(try DuplexTraceRecorder.readSlice(from: bundleURL, filename: "generated-24k.pcm", byteOffset: pcmSlices[2].byteOffset, byteLength: pcmSlices[2].byteLength) == gen1)
        #expect(try DuplexTraceRecorder.readSlice(from: bundleURL, filename: "model-24k.pcm", byteOffset: pcmSlices[3].byteOffset, byteLength: pcmSlices[3].byteLength) == ren1)

        // Discover from both single bundle and parent dir.
        #expect(try DuplexTraceRecorder.discoverBundles(at: bundleURL) == [bundleURL])
        #expect(try DuplexTraceRecorder.discoverBundles(at: traceRoot).map(\.standardizedFileURL) == [bundleURL.standardizedFileURL])
    }

    @Test("Respects audioRetention omissions and marks retained == false in manifest")
    @MainActor
    func respectsAudioRetention() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let prov = MeasurementProvenance(runtime: .fixture, capture: .simulated, render: .simulated)
        let retention = DuplexTraceTrackRetention(audioRetention: AudioRetentionPolicy(userMic: false, modelVoice: true, systemAudio: false))
        let recorder = DuplexTraceRecorder()
        let url = try recorder.begin(
            in: root,
            configuration: DuplexTraceSessionConfiguration(sessionID: UUID(), provenance: prov, retention: retention)
        )
        recorder.recordAudio(Data(repeating: 1, count: 32), channel: .userInput16k, sessionID: nil, epoch: 1, unitSeq: 1)
        recorder.recordAudio(Data(repeating: 2, count: 32), channel: .generated24k, sessionID: nil, epoch: 1, unitSeq: 1)
        recorder.flushAndClose(clean: true)

        #expect(!FileManager.default.fileExists(atPath: url.appendingPathComponent("user-16k.pcm").path))
        #expect(FileManager.default.fileExists(atPath: url.appendingPathComponent("generated-24k.pcm").path))
        #expect(!FileManager.default.fileExists(atPath: url.appendingPathComponent("model-24k.pcm").path))

        let loaded = try DuplexTraceRecorder.loadBundle(at: url)
        let userTrack = try #require(loaded.manifest.tracks.first { $0.channel == .userInput16k })
        #expect(userTrack.retained == false && userTrack.byteCount == 0)
        let genTrack = try #require(loaded.manifest.tracks.first { $0.channel == .generated24k })
        #expect(genTrack.retained == true && genTrack.byteCount == 32)
    }

    @Test("Soft pending-byte cap drops oversized slices without advancing byteOffset or emitting dangling slices")
    @MainActor
    func softPendingByteCapHonestOffsets() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let prov = MeasurementProvenance(runtime: .fixture, capture: .simulated, render: .simulated)
        // Small cap: accepts 64-byte payload (+256 overhead = 320 <= 600), rejects 1024-byte payload.
        let recorder = DuplexTraceRecorder(maxPendingBytes: 600)
        let url = try recorder.begin(in: root, configuration: DuplexTraceSessionConfiguration(sessionID: UUID(), provenance: prov))

        let a = Data(repeating: 0xAA, count: 64)
        let dropped = Data(repeating: 0xDD, count: 1024)
        let b = Data(repeating: 0xBB, count: 64)
        recorder.recordAudio(a, channel: .userInput16k, sessionID: nil, epoch: 1, unitSeq: 1)
        recorder.flush()
        recorder.recordAudio(dropped, channel: .userInput16k, sessionID: nil, epoch: 1, unitSeq: 2)
        recorder.recordAudio(b, channel: .userInput16k, sessionID: nil, epoch: 1, unitSeq: 3)
        recorder.flushAndClose(clean: true)

        let loaded = try DuplexTraceRecorder.loadBundle(at: url)
        #expect(loaded.manifest.droppedPCMBytes == 1024)
        #expect(loaded.manifest.droppedEvents == 1)
        let slices = loaded.lines.compactMap { line -> DiagnosticPCMSlice? in
            if case .pcm(let s) = line.payload { return s }
            return nil
        }
        #expect(slices.count == 2)
        #expect(slices[0].byteOffset == 0 && slices[0].byteLength == 64)
        #expect(slices[1].byteOffset == 64 && slices[1].byteLength == 64)
        #expect(try DuplexTraceRecorder.readSlice(from: url, filename: "user-16k.pcm", byteOffset: 64, byteLength: 64) == b)

        let report = DuplexTraceAnalyzer.analyze(
            lines: loaded.lines,
            manifest: loaded.manifest,
            actualFileSizes: loaded.actualFileSizes,
            config: DuplexTraceAnalyzerConfig(expectedUnitFrames16k: 32)
        )
        #expect(report.integrity.pcmSliceMismatches == 0)
    }

    @Test("I8 mid-call lock suppresses subsequent PCM writes until unlocked and resumed")
    @MainActor
    func midCallLockSuppression() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let prov = MeasurementProvenance(runtime: .fixture, capture: .simulated, render: .simulated)
        let recorder = DuplexTraceRecorder()
        let url = try recorder.begin(in: root, configuration: DuplexTraceSessionConfiguration(sessionID: UUID(), provenance: prov))

        let before = Data(repeating: 0x10, count: 32)
        let whileLocked = Data(repeating: 0xFF, count: 96)
        let after = Data(repeating: 0x20, count: 32)

        recorder.recordAudio(before, channel: .generated24k, sessionID: nil, epoch: 1, unitSeq: 1)
        recorder.setLockedSuppressed(true)
        recorder.recordAudio(whileLocked, channel: .generated24k, sessionID: nil, epoch: 1, unitSeq: 2)
        // Confirm locked payload was not written to disk while active.
        let midSize = try FileManager.default.attributesOfItem(atPath: url.appendingPathComponent("generated-24k.pcm").path)[.size] as? UInt64
        #expect(midSize == 32)

        recorder.setLockedSuppressed(false)
        recorder.recordAudio(after, channel: .generated24k, sessionID: nil, epoch: 2, unitSeq: 3)
        recorder.flushAndClose(clean: true)

        let loaded = try DuplexTraceRecorder.loadBundle(at: url)
        #expect(loaded.manifest.suppressedWhileLockedBytes == 96)
        let raw = try Data(contentsOf: url.appendingPathComponent("generated-24k.pcm"))
        #expect(raw == before + after)
        let report = DuplexTraceAnalyzer.analyze(
            lines: loaded.lines,
            manifest: loaded.manifest,
            actualFileSizes: loaded.actualFileSizes,
            config: DuplexTraceAnalyzerConfig(expectedUnitFrames16k: 32)
        )
        #expect(report.integrity.pcmSliceMismatches == 0)
    }

    @Test("Coexists with DualTrackRecorder, rejects symlinks (O_NOFOLLOW), rejects duplicate session ID, and deletes with workspace (I9)")
    @MainActor
    func workspaceCoexistenceSymlinkAndCleanup() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let convRoot = root.appendingPathComponent("Conversations", isDirectory: true)
        let recRoot = root.appendingPathComponent("Recordings", isDirectory: true)
        let persistence = ConversationPersistenceStore(directory: convRoot)
        let convID = UUID()
        let sessionID = UUID()
        try persistence.saveDocument(ConversationDocument(id: convID, title: "Dev Call"))

        let prov = MeasurementProvenance(runtime: .fixture, capture: .injectedTestInput, render: .injectedTestRender)
        let traceRecorder = DuplexTraceRecorder()
        // Open diagnostics BEFORE DualTrackRecorder.begin() (mirrors .sessionStarted before .sessionReady).
        let diagURL = try traceRecorder.beginInWorkspace(
            persistence: persistence,
            conversationID: convID,
            configuration: DuplexTraceSessionConfiguration(sessionID: sessionID, conversationID: convID, provenance: prov)
        )
        #expect(FileManager.default.fileExists(atPath: diagURL.path))

        // Duplicate session ID must fail (mkdirat EEXIST).
        let dupRecorder = DuplexTraceRecorder()
        #expect(throws: Error.self) {
            _ = try dupRecorder.beginInWorkspace(
                persistence: persistence,
                conversationID: convID,
                configuration: DuplexTraceSessionConfiguration(sessionID: sessionID, conversationID: convID, provenance: prov)
            )
        }

        // DualTrackRecorder uses withIntermediateDirectories: false on sessions/<sessionID>/ and must NOT collide.
        let dual = DualTrackRecorder(baseDirectory: recRoot, conversationsDirectory: convRoot)
        try dual.begin(isTemporary: false, conversationID: convID, sessionID: sessionID)
        dual.appendUserPCM16k(Data(repeating: 0x12, count: 64))
        _ = dual.finalize()
        traceRecorder.flushAndClose(clean: true, linkedRecordingSessionID: sessionID)

        // Deleting the workspace atomically reclaims diagnostics/ as well.
        try persistence.deleteWorkspace(id: convID)
        #expect(!FileManager.default.fileExists(atPath: diagURL.path))

        // Symlink rejection for explicit trace dir.
        let targetDir = root.appendingPathComponent("real-target", isDirectory: true)
        try FileManager.default.createDirectory(at: targetDir, withIntermediateDirectories: true)
        let symlinkDir = root.appendingPathComponent("link-target", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: symlinkDir, withDestinationURL: targetDir)
        let symRecorder = DuplexTraceRecorder()
        #expect(throws: RecordingStorageError.invalidFilename) {
            _ = try symRecorder.begin(in: symlinkDir, configuration: DuplexTraceSessionConfiguration(sessionID: UUID(), provenance: prov))
        }
    }

    @Test("PlaybackRingBuffer counts droppedRecordingFrames on >4s overflow without dropping on normal drain")
    func playbackRingBufferDroppedRecordingFrames() {
        let ring = PlaybackRingBuffer(recordsPlayback: true)
        let out = UnsafeMutablePointer<Float>.allocate(capacity: 24_000)
        defer { out.deallocate() }

        // Render 3s of PCM (< 4s capacity): 0 drops.
        let threeSec = Data(repeating: 0x01, count: 72_000 * 2)
        ring.enqueue(threeSec, unitSeq: 1, epoch: 1)
        for _ in 0..<3 { _ = ring.renderInto(out, frameCount: 24_000) }
        var stats = ring.drainObserved().stats
        #expect(stats.droppedRecordingFrames == 0)

        // Render 5s of PCM without draining (> 96_000 capacity): drops 24_000 frames.
        let fiveSec = Data(repeating: 0x02, count: 120_000 * 2)
        ring.enqueue(fiveSec, unitSeq: 2, epoch: 1)
        for _ in 0..<5 { _ = ring.renderInto(out, frameCount: 24_000) }
        stats = ring.drainObserved().stats
        #expect(stats.droppedRecordingFrames == 24_000)

        // Render 5s of silence followed by 100 samples of audio (flushes silence into 96_000 ring): drops 24_000 + 100.
        for _ in 0..<5 { _ = ring.renderInto(out, frameCount: 24_000) }
        ring.enqueue(Data(repeating: 0x03, count: 200), unitSeq: 3, epoch: 1)
        _ = ring.renderInto(out, frameCount: 100)
        let stats2 = ring.drainObserved().stats
        #expect(stats2.droppedRecordingFrames == 24_000 + 24_000 + 100)
    }

    @Test("MacAudioHost advances captureGeneration on resume, forwards onRenderedAudioChunk and onCaptureInterrupted, and avoids I5/ambient/locked dirs")
    @MainActor
    func macAudioHostIntegrationAndCaptureInterrupted() async throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let convRoot = root.appendingPathComponent("Conversations", isDirectory: true)
        let recRoot = root.appendingPathComponent("Recordings", isDirectory: true)
        let backend = InjectedTapRingBackend()
        let host = MacAudioHost(
            recordingsDirectory: recRoot,
            conversationsDirectory: convRoot,
            backend: backend,
            contentionProvider: FakeContentionProvider()
        )
        host.disablesMeterTimerForTesting = true
        let runtime = MinimalDuplexRuntime()
        runtime.emitsInitialInputCredit = true
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: host,
            platformVerified: Set(RuntimeCapability.allCases),
            conversationsDirectory: convRoot
        )
        let recorder = DuplexTraceRecorder()
        var renderedBytes = 0
        host.onRenderedAudioChunk = { data in renderedBytes += data.count }
        wireDuplexTraceRecorder(to: store, recorder: recorder)

        try await store.loadModel(BundleLoadRequest(directoryURL: root, modelFilename: "MiniCPM-o-5.gguf", params: store.params))

        // 1. Temporary call (I5) creates zero diagnostics/ directories.
        try store.createNewConversation(isTemporary: true)
        try await store.startLiveSession()
        #expect(!recorder.hasActiveSession)
        await store.endLiveSession()

        // 2. D31 unified session: ambient-started ordinary call records diagnostics in ambientStream workspace.
        try await store.startAmbientListeningSession()
        #expect(recorder.hasActiveSession)
        await store.endLiveSession()

        // 3. Ordinary focused call records, forwards onRenderedAudioChunk, and logs captureInterrupted.
        try store.createNewConversation(isTemporary: false)
        try await store.startLiveSession()
        let bundleURL = try #require(recorder.activeSessionDirectory)
        let graph1 = try #require(backend.latestGraph)
        let oneSec = try makePCM16kBuffer(frames: 16_000, amplitude: 0.1)
        graph1.tap.receive(oneSec, time: nil)
        host.enqueueModelPlayback(Data(repeating: 0x05, count: 400), unitSeq: 1, epoch: store.currentEpoch, isFinal: true)
        let out = UnsafeMutablePointer<Float>.allocate(capacity: 200)
        defer { out.deallocate() }
        _ = graph1.playback.renderInto(out, frameCount: 200)
        host.pumpAudioForTesting()
        #expect(renderedBytes >= 400)

        // Simulate abrupt graph stop -> onCaptureInterrupted -> pauseForAudioFailure(.captureInterrupted).
        graph1.isRunning = false
        try await runtime.wait(for: "captureInterrupted suspend", until: { $0.suspendCount == 1 }) {
            host.pumpAudioForTesting()
        }
        #expect(store.lifecycle == .paused)

        // Resume creates fresh graph with incremented captureGeneration; [0, 16000) is not flagged as overlap.
        try await store.userResumeFromPause()
        let graph2 = try #require(backend.latestGraph)
        graph2.tap.receive(oneSec, time: nil)
        host.pumpAudioForTesting()

        await store.endLiveSession()

        let loaded = try DuplexTraceRecorder.loadBundle(at: bundleURL)
        let report = DuplexTraceAnalyzer.analyze(lines: loaded.lines, manifest: loaded.manifest, actualFileSizes: loaded.actualFileSizes)
        #expect(report.integrity.sampleAnomalies.isEmpty)
        #expect(report.truncations.contains { $0.reason == .captureInterrupted && $0.categories.contains(.intentionalOrExternal) })

        // Verify diagnostics/ exists in ambientStream workspace from the ambient-started call (D31).
        let ambientDiag = store.conversation.persistence.diagnosticsDirectory(for: store.ambientStreamID)
        #expect(ambientDiag.map { FileManager.default.fileExists(atPath: $0.path) } ?? false)
    }

    @Test("Reader rejects missing manifest, missing events, empty dir, and OOB readSlice")
    func readerErrorPaths() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        #expect(throws: DuplexTraceBundleError.noBundlesFound(root.path)) {
            _ = try DuplexTraceRecorder.discoverBundles(at: root)
        }
        #expect(throws: DuplexTraceBundleError.missingManifest(root.path)) {
            _ = try DuplexTraceRecorder.loadBundle(at: root)
        }

        let manifest = DuplexTraceManifest(
            sessionID: "S",
            startedAt: .now,
            monotonicOriginNs: 0,
            machTimebaseNumer: 1,
            machTimebaseDenom: 1,
            provenance: MeasurementProvenance(runtime: .fixture, capture: .simulated, render: .simulated)
        )
        try DuplexTraceCodec.makeEncoder().encode(manifest).write(to: root.appendingPathComponent("manifest.json"))
        #expect(throws: DuplexTraceBundleError.missingEvents(root.path)) {
            _ = try DuplexTraceRecorder.loadBundle(at: root)
        }

        try Data("not-json\n".utf8).write(to: root.appendingPathComponent("events.jsonl"))
        #expect(throws: DuplexTraceCodecError.self) {
            _ = try DuplexTraceRecorder.loadBundle(at: root)
        }

        try Data([1, 2, 3, 4]).write(to: root.appendingPathComponent("user-16k.pcm"))
        #expect(throws: DuplexTraceBundleError.sliceOutOfBounds(filename: "user-16k.pcm", byteOffset: 2, byteLength: 5, fileSize: 4)) {
            _ = try DuplexTraceRecorder.readSlice(from: root, filename: "user-16k.pcm", byteOffset: 2, byteLength: 5)
        }
        // Path traversal rejected.
        #expect(throws: RecordingStorageError.invalidFilename) {
            _ = try DuplexTraceRecorder.readSlice(from: root, filename: "../secret", byteOffset: 0, byteLength: 1)
        }
    }

    @Test("Revoking userMic retention during .connecting omits raw PCM in both formal and diagnostic recorders and mid-session revoke stops further writes")
    @MainActor
    func revokeRetentionDuringConnectingAndMidSession() async throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let convRoot = root.appendingPathComponent("Conversations", isDirectory: true)
        let recRoot = root.appendingPathComponent("Recordings", isDirectory: true)
        let backend = InjectedTapRingBackend()
        let host = MacAudioHost(
            recordingsDirectory: recRoot,
            conversationsDirectory: convRoot,
            backend: backend,
            contentionProvider: FakeContentionProvider()
        )
        host.disablesMeterTimerForTesting = true
        let runtime = MinimalDuplexRuntime()
        runtime.emitsInitialInputCredit = true
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: host,
            platformVerified: Set(RuntimeCapability.allCases),
            conversationsDirectory: convRoot
        )
        let recorder = DuplexTraceRecorder()
        wireDuplexTraceRecorder(to: store, recorder: recorder)

        try await store.loadModel(BundleLoadRequest(directoryURL: root, modelFilename: "MiniCPM-o-5.gguf", params: store.params))
        try store.createNewConversation(isTemporary: false)
        let convID = store.activeConversationID

        // Revoke userMic retention while in `.connecting` (after .sessionStarted, before .sessionReady).
        runtime.beforeSessionReady = {
            #expect(recorder.hasActiveSession)
            store.audioRetention = AudioRetentionPolicy(userMic: false, modelVoice: true, systemAudio: true)
            host.trackRetentionPolicy = AudioTrackRetentionPolicy(userMic: false, modelVoice: true, systemAudio: true)
            recorder.updateRetention(DuplexTraceTrackRetention(audioRetention: store.audioRetention))
        }
        try await store.startLiveSession()
        let sessionID = try #require(store.activeLiveSessionUUID)
        let diagURL = try #require(recorder.activeSessionDirectory)

        let graph = try #require(backend.latestGraph)
        let oneSec = try makePCM16kBuffer(frames: 16_000, amplitude: 0.2)
        graph.tap.receive(oneSec, time: nil)
        try await runtime.wait(for: "pushed unit 1", until: { $0.pushedUnits.count == 1 }) {
            host.pumpAudioForTesting()
        }

        // Generated audio while modelVoice is still retained (40 bytes).
        runtime.onEvent?(.audioPCM24k(unitSeq: 1, epoch: store.currentEpoch, data: Data(repeating: 0x11, count: 40), final: false))
        // Now revoke modelVoice mid-session; subsequent 80 bytes must NOT be written.
        store.audioRetention = AudioRetentionPolicy(userMic: false, modelVoice: false, systemAudio: false)
        recorder.updateRetention(DuplexTraceTrackRetention(audioRetention: store.audioRetention))
        runtime.onEvent?(.audioPCM24k(unitSeq: 2, epoch: store.currentEpoch, data: Data(repeating: 0x22, count: 80), final: true))
        await store.endLiveSession()

        let formalSessionDir = try #require(store.conversation.persistence.sessionDirectory(conversationID: convID, sessionID: sessionID))
        #expect(!FileManager.default.fileExists(atPath: formalSessionDir.appendingPathComponent("user-16k.pcm").path))
        #expect(!FileManager.default.fileExists(atPath: diagURL.appendingPathComponent("user-16k.pcm").path))

        let loaded = try DuplexTraceRecorder.loadBundle(at: diagURL)
        let userTrack = try #require(loaded.manifest.tracks.first { $0.channel == .userInput16k })
        #expect(userTrack.retained == false && userTrack.byteCount == 0 && userTrack.sliceCount == 0)
        let genTrack = try #require(loaded.manifest.tracks.first { $0.channel == .generated24k })
        #expect(genTrack.retained == false && genTrack.byteCount == 40 && genTrack.sliceCount == 1)
        let genRaw = try Data(contentsOf: diagURL.appendingPathComponent("generated-24k.pcm"))
        #expect(genRaw == Data(repeating: 0x11, count: 40))

        let report = DuplexTraceAnalyzer.analyze(lines: loaded.lines, manifest: loaded.manifest, actualFileSizes: loaded.actualFileSizes)
        #expect(!report.integrity.hasErrors)
    }

    @Test("Dropping trailing complete JSONL lines from a finalized bundle fails integrity check while PCM remains intact")
    @MainActor
    func droppedTrailingCompleteJSONLLinesEndToEnd() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let prov = MeasurementProvenance(runtime: .fixture, capture: .simulated, render: .simulated)
        let recorder = DuplexTraceRecorder()
        let url = try recorder.begin(in: root, configuration: DuplexTraceSessionConfiguration(sessionID: UUID(), provenance: prov))
        recorder.record(event: DuplexDiagnosticEvent(sessionID: url.lastPathComponent, epoch: 1, provenance: prov, kind: .sessionStarted(isTemporary: false, isAmbient: false)))
        recorder.recordAudio(Data(repeating: 0x0A, count: 32), channel: .userInput16k, sessionID: url.lastPathComponent, epoch: 1, unitSeq: 1)
        recorder.recordAudio(Data(repeating: 0x0B, count: 32), channel: .userInput16k, sessionID: url.lastPathComponent, epoch: 1, unitSeq: 2)
        recorder.record(event: DuplexDiagnosticEvent(sessionID: url.lastPathComponent, epoch: 1, provenance: prov, kind: .sessionEnded))
        let summary = recorder.flushAndClose(clean: true)
        #expect(summary == DuplexTraceRecorder.CloseSummary(writeErrorCount: 0, firstWriteError: nil))

        // Confirm valid bundle first.
        let cleanLoaded = try DuplexTraceRecorder.loadBundle(at: url)
        #expect(!DuplexTraceAnalyzer.analyze(
            lines: cleanLoaded.lines,
            manifest: cleanLoaded.manifest,
            actualFileSizes: cleanLoaded.actualFileSizes,
            config: DuplexTraceAnalyzerConfig(expectedUnitFrames16k: 16)
        ).integrity.hasErrors)

        // Drop the last 2 complete lines (second .pcm + .sessionEnded), leaving user-16k.pcm (64 B) untouched.
        let eventsURL = url.appendingPathComponent("events.jsonl")
        let rawLines = try String(contentsOf: eventsURL, encoding: .utf8).split(separator: "\n", omittingEmptySubsequences: true)
        #expect(rawLines.count == 4)
        let truncated = rawLines.prefix(2).joined(separator: "\n") + "\n"
        try Data(truncated.utf8).write(to: eventsURL, options: .atomic)

        let damagedLoaded = try DuplexTraceRecorder.loadBundle(at: url)
        #expect(damagedLoaded.lines.count == 2)
        let report = DuplexTraceAnalyzer.analyze(lines: damagedLoaded.lines, manifest: damagedLoaded.manifest, actualFileSizes: damagedLoaded.actualFileSizes)
        #expect(report.integrity.hasErrors)
        #expect(!report.integrity.manifestCountMismatches.isEmpty)
        #expect(report.integrity.pcmCoverageErrors.contains { $0.contains("uncovered trailing bytes [32, 64)") })
        #expect(!report.integrity.strictPassed)
    }

    @Test("Zero-capacity soft cap rejects events and PCM cleanly without seq gaps, and fails strictPassed")
    @MainActor
    func zeroCapacitySoftCapAndUncleanClose() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let prov = MeasurementProvenance(runtime: .fixture, capture: .simulated, render: .simulated)

        let zeroCap = DuplexTraceRecorder(maxPendingBytes: 0)
        let zeroURL = try zeroCap.begin(in: root, configuration: DuplexTraceSessionConfiguration(sessionID: UUID(), provenance: prov))
        zeroCap.record(event: DuplexDiagnosticEvent(sessionID: zeroURL.lastPathComponent, epoch: 1, provenance: prov, kind: .sessionStarted(isTemporary: false, isAmbient: false)))
        zeroCap.recordAudio(Data(repeating: 0xAA, count: 64), channel: .userInput16k, sessionID: zeroURL.lastPathComponent, epoch: 1, unitSeq: 1)
        zeroCap.flushAndClose(clean: true)

        let zeroLoaded = try DuplexTraceRecorder.loadBundle(at: zeroURL)
        #expect(zeroLoaded.lines.isEmpty)
        #expect(zeroLoaded.manifest.droppedEvents == 2)
        #expect(zeroLoaded.manifest.droppedPCMBytes == 64)
        #expect(zeroLoaded.manifest.lastSeq == 0)
        #expect(!FileManager.default.fileExists(atPath: zeroURL.appendingPathComponent("user-16k.pcm").path))
        let zeroReport = DuplexTraceAnalyzer.analyze(lines: zeroLoaded.lines, manifest: zeroLoaded.manifest, actualFileSizes: zeroLoaded.actualFileSizes)
        #expect(!zeroReport.integrity.hasErrors)
        #expect(!zeroReport.integrity.strictPassed)
        #expect(zeroReport.integrity.strictFailureReasons.contains("droppedEvents=2"))
        #expect(zeroReport.integrity.strictFailureReasons.contains("droppedPCMBytes=64"))

        // Unclean close (finalizedCleanly == false) also fails strictPassed.
        let unclean = DuplexTraceRecorder()
        let uncleanURL = try unclean.begin(in: root, configuration: DuplexTraceSessionConfiguration(sessionID: UUID(), provenance: prov))
        unclean.record(event: DuplexDiagnosticEvent(sessionID: uncleanURL.lastPathComponent, epoch: 1, provenance: prov, kind: .sessionStarted(isTemporary: false, isAmbient: false)))
        unclean.flushAndClose(clean: false)
        let uncleanLoaded = try DuplexTraceRecorder.loadBundle(at: uncleanURL)
        #expect(uncleanLoaded.manifest.finalizedCleanly == false)
        let uncleanReport = DuplexTraceAnalyzer.analyze(lines: uncleanLoaded.lines, manifest: uncleanLoaded.manifest, actualFileSizes: uncleanLoaded.actualFileSizes)
        #expect(!uncleanReport.integrity.strictPassed)
        #expect(uncleanReport.integrity.strictFailureReasons.contains("finalizedCleanly=false"))
    }

    @Test("Production-order screen lock suppresses undrained PlaybackRingBuffer PCM synchronously before flush")
    @MainActor
    func productionOrderLockScreenSuppressesUndrainedRenderedPCM() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let recRoot = root.appendingPathComponent("Recordings", isDirectory: true)
        let diagRoot = root.appendingPathComponent("Diagnostics", isDirectory: true)
        let backend = InjectedTapRingBackend()
        let host = MacAudioHost(
            recordingsDirectory: recRoot,
            trackRetentionPolicy: .all,
            backend: backend,
            contentionProvider: FakeContentionProvider(),
            contentionPolicy: .default
        )
        host.disablesMeterTimerForTesting = true
        let recorder = DuplexTraceRecorder()
        let sid = UUID()
        let cid = UUID()
        let prov = MeasurementProvenance(runtime: .simulated, capture: .injectedTestInput, render: .injectedTestRender)
        let bundleURL = try recorder.begin(in: diagRoot, configuration: DuplexTraceSessionConfiguration(sessionID: sid, conversationID: cid, provenance: prov))

        // Production wiring order (matches MacWorkspaceController + MacSystemLifecycleMonitor).
        var order: [String] = []
        host.onWillHandleSecurityBoundary = { reason in
            if reason == .screenLocked || reason == .appLocked {
                order.append("suppress")
                recorder.setLockedSuppressed(true, flush: false)
            }
        }
        host.onRenderedAudioChunk = { data in
            order.append("rendered:\(data.count)")
            recorder.recordAudio(data, channel: .rendered24k, sessionID: sid.uuidString, epoch: 1, unitSeq: nil, accepted: true)
        }
        try host.startAudioCapture(isTemporary: false, conversationID: cid, sessionID: sid, mode: .focusedCall, retentionPolicy: .all)
        let graph = try #require(backend.latestGraph)

        // Pre-lock rendered PCM IS recorded.
        let pcm1 = Data(repeating: 0x22, count: 960)
        graph.playback.enqueue(pcm1, unitSeq: 1, epoch: 1)
        var out = [Float](repeating: 0, count: 480)
        out.withUnsafeMutableBufferPointer { _ = graph.playback.renderInto($0.baseAddress!, frameCount: 480) }
        host.pumpAudioForTesting()
        recorder.flush()
        let preLockBytes = try Data(contentsOf: bundleURL.appendingPathComponent("model-24k.pcm")).count
        #expect(preLockBytes == 960)

        // Render fresh PCM into PlaybackRingBuffer WITHOUT draining, then fire screenLocked security boundary.
        let pcm2 = Data(repeating: 0x33, count: 1920)
        graph.playback.enqueue(pcm2, unitSeq: 2, epoch: 1)
        var out2 = [Float](repeating: 0, count: 960)
        out2.withUnsafeMutableBufferPointer { _ = graph.playback.renderInto($0.baseAddress!, frameCount: 960) }

        order.removeAll()
        host.handleSecurityBoundaryEvent(.screenLocked)
        recorder.flush()
        recorder.flushAndClose(clean: true)

        #expect(order.first == "suppress")
        #expect(order.contains("rendered:1920"))
        let postLockBytes = try Data(contentsOf: bundleURL.appendingPathComponent("model-24k.pcm")).count
        #expect(postLockBytes == preLockBytes)
        let loaded = try DuplexTraceRecorder.loadBundle(at: bundleURL)
        #expect(loaded.manifest.suppressedWhileLockedBytes == 1920)
    }

    @Test("Monotonic tighten-only in-call retention prevents retroactive capture of backlogged units; re-enable applies on next call")
    @MainActor
    func monotonicTightenOnlyInCallRetentionPreventsRetroactiveCapture() async throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let convRoot = root.appendingPathComponent("Conversations", isDirectory: true)
        let recRoot = root.appendingPathComponent("Recordings", isDirectory: true)
        let backend = InjectedTapRingBackend()
        let host = MacAudioHost(
            recordingsDirectory: recRoot,
            conversationsDirectory: convRoot,
            backend: backend,
            contentionProvider: FakeContentionProvider(),
            contentionPolicy: .default
        )
        host.disablesMeterTimerForTesting = true
        let runtime = MinimalDuplexRuntime()
        runtime.emitsInitialInputCredit = true
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: host,
            platformVerified: Set(RuntimeCapability.allCases),
            conversationsDirectory: convRoot
        )
        let recorder = DuplexTraceRecorder()
        wireDuplexTraceRecorder(to: store, recorder: recorder)

        try await store.loadModel(BundleLoadRequest(directoryURL: root, modelFilename: "MiniCPM-o-5.gguf", params: store.params))
        try store.createNewConversation(isTemporary: false)
        store.audioRetention = AudioRetentionPolicy(userMic: false, modelVoice: true, systemAudio: true)
        try await store.startLiveSession()
        let call1URL = try #require(recorder.activeSessionDirectory)
        let graph1 = try #require(backend.latestGraph)

        // Push unit 1 (consumes credit 1) and enqueue backlogged unit 2 while userMic is disabled.
        let oneSec = try makePCM16kBuffer(frames: 16_000, amplitude: 0.2)
        graph1.tap.receive(oneSec, time: nil)
        try await runtime.wait(for: "pushed unit 1", until: { $0.pushedUnits.count == 1 }) {
            host.pumpAudioForTesting()
        }
        graph1.tap.receive(oneSec, time: nil)
        host.pumpAudioForTesting()

        // Re-enable userMic mid-call BEFORE unit 2 is granted credit; must NOT widen for call 1.
        store.audioRetention = AudioRetentionPolicy(userMic: true, modelVoice: true, systemAudio: true)
        recorder.updateRetention(DuplexTraceTrackRetention(audioRetention: store.audioRetention))
        try await runtime.wait(for: "pushed unit 2", until: { $0.pushedUnits.count == 2 }) {
            runtime.onEvent?(.inputCredit(nextUnitSeq: 2, prefetch: false, epoch: store.currentEpoch))
        }
        await store.endLiveSession()

        #expect(!FileManager.default.fileExists(atPath: call1URL.appendingPathComponent("user-16k.pcm").path))
        let loaded1 = try DuplexTraceRecorder.loadBundle(at: call1URL)
        let userTrack1 = try #require(loaded1.manifest.tracks.first { $0.channel == .userInput16k })
        #expect(userTrack1.retained == false && userTrack1.byteCount == 0 && userTrack1.sliceCount == 0)

        // Next call starts with userMic=true and records user-16k.pcm normally.
        try await store.startLiveSession()
        let call2URL = try #require(recorder.activeSessionDirectory)
        let graph2 = try #require(backend.latestGraph)
        graph2.tap.receive(oneSec, time: nil)
        try await runtime.wait(for: "pushed unit 3", until: { $0.pushedUnits.count == 3 }) {
            host.pumpAudioForTesting()
        }
        await store.endLiveSession()
        let user2Size = try Data(contentsOf: call2URL.appendingPathComponent("user-16k.pcm")).count
        #expect(user2Size == 32_000)
    }

    @Test("beginInWorkspace rejects root, conversation, and diagnostics symlinks without writing to target")
    @MainActor
    func beginInWorkspaceRejectsParentAndRootSymlinks() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let outside = root.appendingPathComponent("outside", isDirectory: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        let prov = MeasurementProvenance(runtime: .fixture, capture: .simulated, render: .simulated)
        let recorder = DuplexTraceRecorder()

        // (a) <conversations>/<conv-uuid> is a symlink.
        let convRootA = root.appendingPathComponent("conv-a", isDirectory: true)
        try FileManager.default.createDirectory(at: convRootA, withIntermediateDirectories: true)
        let convA = UUID()
        try FileManager.default.createSymbolicLink(at: convRootA.appendingPathComponent(convA.uuidString.lowercased()), withDestinationURL: outside)
        let persistA = ConversationPersistenceStore(directory: convRootA)
        #expect(throws: RecordingStorageError.invalidFilename) {
            try recorder.beginInWorkspace(persistence: persistA, conversationID: convA, configuration: DuplexTraceSessionConfiguration(sessionID: UUID(), conversationID: convA, provenance: prov))
        }

        // (b) <conversations>/<conv-uuid>/diagnostics is a symlink.
        let convRootB = root.appendingPathComponent("conv-b", isDirectory: true)
        let convB = UUID()
        let convBDir = convRootB.appendingPathComponent(convB.uuidString.lowercased(), isDirectory: true)
        try FileManager.default.createDirectory(at: convBDir, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: convBDir.appendingPathComponent("diagnostics"), withDestinationURL: outside)
        let persistB = ConversationPersistenceStore(directory: convRootB)
        #expect(throws: RecordingStorageError.invalidFilename) {
            try recorder.beginInWorkspace(persistence: persistB, conversationID: convB, configuration: DuplexTraceSessionConfiguration(sessionID: UUID(), conversationID: convB, provenance: prov))
        }

        // (c) <conversations> root itself is a symlink.
        let convRootC = root.appendingPathComponent("conv-c-link")
        try FileManager.default.createSymbolicLink(at: convRootC, withDestinationURL: outside)
        let persistC = ConversationPersistenceStore(directory: convRootC)
        #expect(throws: RecordingStorageError.invalidFilename) {
            try recorder.beginInWorkspace(persistence: persistC, conversationID: UUID(), configuration: DuplexTraceSessionConfiguration(sessionID: UUID(), provenance: prov))
        }

        let outsideEntries = try FileManager.default.contentsOfDirectory(atPath: outside.path)
        #expect(outsideEntries.isEmpty)
    }
}
