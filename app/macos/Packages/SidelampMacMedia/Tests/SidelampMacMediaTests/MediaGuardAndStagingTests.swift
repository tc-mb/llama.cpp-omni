import AVFoundation
import CoreAudio
import Foundation
import SidelampDuplexCore
import Testing
@testable import SidelampMacMedia

@MainActor
@Suite("Audio Configuration Change Guard, Screen Capture L1 & Token2Wav Staging")
struct MediaGuardAndStagingTests {
    private final class ConfigFakeGraph: AudioCaptureGraphHandle {
        var isRunning = true
        var hasPendingPlayback = false
        var onConfigurationChange: (@MainActor () -> Void)?
        var stopCount = 0
        var bufferedLiveBlocks: [Data] = []
        var flushResult: PlaybackRingBuffer.Advance?

        func setMuted(_ muted: Bool) {}
        func finishMicrophoneTurn() -> [Data] { [] }
        func stop() {
            isRunning = false
            stopCount += 1
        }
        func enqueuePlayback(_ pcm24k: Data, unitSeq: UInt64, epoch: UInt64, isFinal: Bool) {
            hasPendingPlayback = true
        }
        func flushPlayback() -> PlaybackRingBuffer.Advance? {
            hasPendingPlayback = false
            defer { flushResult = nil }
            return flushResult
        }
        func drainPlayback() -> (rms: Double, advances: [PlaybackRingBuffer.Advance], recording: Data?) { (0, [], nil) }
        func drainMicrophone(includeRecordingTail: Bool) -> (rms: Double, live: [Data], recording: [Data]) {
            defer { bufferedLiveBlocks.removeAll() }
            return (0, bufferedLiveBlocks, [])
        }
    }

    private final class ConfigFakeBackend: AudioCaptureBackend {
        var snapshot: AudioOutputDeviceSnapshot
        var onQueryOutput: (@MainActor () -> AudioOutputDeviceSnapshot)?
        var graphs: [ConfigFakeGraph] = []
        var routeCallback: (@MainActor (AudioOutputDeviceSnapshot) -> Void)?

        init(route: AudioOutputRoute) {
            self.snapshot = Self.makeSnapshot(route)
        }

        static func makeSnapshot(_ route: AudioOutputRoute) -> AudioOutputDeviceSnapshot {
            switch route {
            case .privateHeadphones:
                AudioOutputDeviceSnapshot(deviceID: 1, name: "AirPods", transportType: kAudioDeviceTransportTypeBluetooth, route: .privateHeadphones)
            case .builtInSpeaker:
                AudioOutputDeviceSnapshot(deviceID: 2, name: "Speakers", transportType: kAudioDeviceTransportTypeBuiltIn, route: .builtInSpeaker)
            case .externalSpeaker:
                AudioOutputDeviceSnapshot(deviceID: 3, name: "HDMI", transportType: kAudioDeviceTransportTypeHDMI, route: .externalSpeaker)
            case .unknown:
                AudioOutputDeviceSnapshot(deviceID: 0, name: "", transportType: 0, route: .unknown)
            }
        }

        func startRouteObserving(_ onChange: @escaping @MainActor (AudioOutputDeviceSnapshot) -> Void) -> OSStatus {
            routeCallback = onChange
            return noErr
        }
        func stopRouteObserving() { routeCallback = nil }
        func currentDefaultOutput() -> AudioOutputDeviceSnapshot {
            if let onQueryOutput { return onQueryOutput() }
            return snapshot
        }
        func microphoneAuthorizationStatus() -> AVAuthorizationStatus { .authorized }
        func requestMicrophoneAccess(_ handler: @escaping @Sendable (Bool) -> Void) { handler(true) }
        func startGraph(muted: Bool, recordsMicrophone: Bool, recordsPlayback: Bool) throws -> any AudioCaptureGraphHandle {
            let g = ConfigFakeGraph()
            graphs.append(g)
            return g
        }
    }

    private func makeHost(
        route: AudioOutputRoute,
        screenCapture: MacAudioHost.ScreenCaptureProvider? = nil
    ) -> (MacAudioHost, ConfigFakeBackend, URL) {
        let dir = makeTestTempDir("media-guard")
        let backend = ConfigFakeBackend(route: route)
        let host = MacAudioHost(
            recordingsDirectory: dir,
            backend: backend,
            contentionProvider: FakeContentionProvider(),
            screenCapture: screenCapture
        )
        host.disablesMeterTimerForTesting = true
        return (host, backend, dir)
    }

    @Test("AVAudioEngineConfigurationChange self-heals strictly on private -> private")
    func healsOnPrivateToPrivate() throws {
        let (host, backend, dir) = makeHost(route: .privateHeadphones)
        defer { try? FileManager.default.removeItem(at: dir) }
        var interruptions = 0
        host.onCaptureInterrupted = { _ in interruptions += 1 }

        try host.startAudioCapture(isTemporary: true)
        #expect(backend.graphs.count == 1)
        let first = try #require(backend.graphs.first)

        // Fire configuration change while still on explicit `.privateHeadphones`.
        first.onConfigurationChange?()
        #expect(first.stopCount == 1)
        #expect(backend.graphs.count == 2)
        #expect(host.captureTruth.micCapturing)
        #expect(interruptions == 0)

        // Stale notification from the replaced first graph is ignored.
        first.onConfigurationChange?()
        #expect(backend.graphs.count == 2)
        #expect(interruptions == 0)
        host.stopAudioCapture()
    }

    struct RouteRefusalCase: Sendable, CustomTestStringConvertible {
        let testDescription: String
        let from: AudioOutputRoute
        let to: AudioOutputRoute
    }

    @Test(
        "AVAudioEngineConfigurationChange refuses auto-restart outside private -> private",
        arguments: [
            RouteRefusalCase(testDescription: "private -> unknown", from: .privateHeadphones, to: .unknown),
            RouteRefusalCase(testDescription: "speaker -> private", from: .builtInSpeaker, to: .privateHeadphones),
        ]
    )
    func abortsOnUnsafeRouteChange(_ transition: RouteRefusalCase) throws {
        let (host, backend, dir) = makeHost(route: transition.from)
        defer { try? FileManager.default.removeItem(at: dir) }
        var interruptions = 0
        host.onCaptureInterrupted = { _ in interruptions += 1 }

        try host.startAudioCapture(isTemporary: true)
        let first = try #require(backend.graphs.first)
        backend.snapshot = ConfigFakeBackend.makeSnapshot(transition.to)

        first.onConfigurationChange?()
        #expect(backend.graphs.count == 1)
        #expect(!host.captureTruth.micCapturing)
        #expect(host.currentOutputRoute == transition.to)
        #expect(interruptions == 1)
        host.stopAudioCapture()
    }

    @Test("AVAudioEngineConfigurationChange lets L3 private -> speaker pause win without double-interrupting")
    func abortsOnSpeakerSwitchL3Wins() throws {
        let (host, backend, dir) = makeHost(route: .privateHeadphones)
        defer { try? FileManager.default.removeItem(at: dir) }
        var sawPrivateToPublic = false
        var interruptions = 0
        host.onRouteTransition = { transition in
            if case .privateToPublic = transition {
                sawPrivateToPublic = true
                host.pauseAudioCapture()
            }
        }
        host.onCaptureInterrupted = { _ in interruptions += 1 }

        try host.startAudioCapture(isTemporary: true)
        let first = try #require(backend.graphs.first)
        backend.snapshot = ConfigFakeBackend.makeSnapshot(.builtInSpeaker)

        first.onConfigurationChange?()
        #expect(sawPrivateToPublic)
        #expect(backend.graphs.count == 1)
        #expect(!host.captureTruth.micCapturing)
        #expect(interruptions == 0)
        host.stopAudioCapture()
    }

    @Test("AVAudioEngineConfigurationChange aborts after stopAudioCapture changes generation")
    func ignoresAfterStop() throws {
        let (host, backend, dir) = makeHost(route: .privateHeadphones)
        defer { try? FileManager.default.removeItem(at: dir) }
        var interruptions = 0
        host.onCaptureInterrupted = { _ in interruptions += 1 }

        try host.startAudioCapture(isTemporary: true)
        let first = try #require(backend.graphs.first)
        host.stopAudioCapture()

        first.onConfigurationChange?()
        #expect(backend.graphs.count == 1)
        #expect(interruptions == 0)
    }

    @Test("captureLiveScreenJPEG(requireActiveSession: false) flips L1 screenSending true -> false even on failure")
    func screenCaptureFlipsL1Truth() async throws {
        var observed: [Bool] = []
        let expected = Data([0xFF, 0xD8, 0x01, 0xFF, 0xD9])
        let (host, _, dir) = makeHost(route: .privateHeadphones) { willCapture in
            try willCapture()
            return expected
        }
        defer { try? FileManager.default.removeItem(at: dir) }
        host.onCaptureTruthChanged = { truth in observed.append(truth.screenSending) }

        // Succeeds even with no active audio graph when `requireActiveSession == false`.
        let data = try await host.captureLiveScreenJPEG(requireActiveSession: false)
        #expect(data == expected)
        #expect(observed == [true, false])
        #expect(!host.captureTruth.screenSending)

        // Also resets to false on error.
        struct Boom: Error {}
        var observedErr: [Bool] = []
        let (host2, _, dir2) = makeHost(route: .privateHeadphones) { willCapture in
            try willCapture()
            throw Boom()
        }
        defer { try? FileManager.default.removeItem(at: dir2) }
        host2.onCaptureTruthChanged = { truth in observedErr.append(truth.screenSending) }
        await #expect(throws: Boom.self) {
            _ = try await host2.captureLiveScreenJPEG(requireActiveSession: false)
        }
        #expect(observedErr == [true, false])
        #expect(!host2.captureTruth.screenSending)
    }

    @Test("Configuration change with unconfirmed playback escalates to L2 pause without self-healing")
    func unconfirmedPlaybackRefusesSelfHeal() throws {
        let (host, backend, dir) = makeHost(route: .privateHeadphones)
        defer { try? FileManager.default.removeItem(at: dir) }
        var interruptions = 0
        host.onCaptureInterrupted = { _ in interruptions += 1 }

        try host.startAudioCapture(isTemporary: true)
        let first = try #require(backend.graphs.first)
        host.enqueueModelPlayback(Data(count: 4800), unitSeq: 1, epoch: 1, isFinal: true)
        first.flushResult = (1, 1, 1200)

        first.onConfigurationChange?()
        #expect(backend.graphs.count == 1)
        #expect(!host.captureTruth.micCapturing)
        #expect(interruptions == 1)

        // Also escalates when external provider reports unconfirmed playback tail.
        try host.startAudioCapture(isTemporary: true)
        let second = try #require(backend.graphs.last)
        host.hasUnconfirmedPlaybackProvider = { true }
        second.onConfigurationChange?()
        #expect(backend.graphs.count == 2)
        #expect(interruptions == 2)
        host.stopAudioCapture()
    }

    @Test("Configuration change preserves buffered .live microphone audio before detaching graph")
    func preservesLiveMicAudioOnConfigChange() throws {
        let (host, backend, dir) = makeHost(route: .privateHeadphones)
        defer { try? FileManager.default.removeItem(at: dir) }
        var delivered: [Data] = []
        host.onCapturedAudioUnit = { delivered.append($0) }

        try host.startAudioCapture(isTemporary: true)
        let first = try #require(backend.graphs.first)
        let block = Data(repeating: 0x2A, count: 32_000)
        first.bufferedLiveBlocks = [block]

        first.onConfigurationChange?()
        #expect(delivered == [block])
        #expect(backend.graphs.count == 2)
        host.stopAudioCapture()
    }

    @Test("Self-heal rate-limits to 3 attempts within 10s and escalates 4th to pause")
    func selfHealRateLimit() throws {
        let (host, backend, dir) = makeHost(route: .privateHeadphones)
        defer { try? FileManager.default.removeItem(at: dir) }
        let base = ContinuousClock.now
        var offset: Double = 0
        host.nowProvider = { base + .seconds(offset) }
        var interruptions = 0
        host.onCaptureInterrupted = { _ in interruptions += 1 }

        try host.startAudioCapture(isTemporary: true)
        for i in 1...3 {
            offset = Double(i)
            backend.graphs.last?.onConfigurationChange?()
            #expect(backend.graphs.count == i + 1)
            #expect(interruptions == 0)
        }
        // 4th within 10s -> refused and escalated.
        offset = 4
        backend.graphs.last?.onConfigurationChange?()
        #expect(backend.graphs.count == 4)
        #expect(!host.captureTruth.micCapturing)
        #expect(interruptions == 1)

        // Manual resume resets rate-limit window.
        try host.resumeAudioCapture()
        #expect(backend.graphs.count == 5)
        offset = 5
        backend.graphs.last?.onConfigurationChange?()
        #expect(backend.graphs.count == 6)
        #expect(interruptions == 1)
        host.stopAudioCapture()
    }

    @Test("Self-heal aborts if route flips to .unknown during startCaptureGraph refreshRoute")
    func unknownRouteDuringRestartAborts() throws {
        let (host, backend, dir) = makeHost(route: .privateHeadphones)
        defer { try? FileManager.default.removeItem(at: dir) }
        var interruptions = 0
        host.onCaptureInterrupted = { _ in interruptions += 1 }

        try host.startAudioCapture(isTemporary: true)
        let first = try #require(backend.graphs.first)
        var queries = 0
        backend.onQueryOutput = {
            queries += 1
            // 1st query is `observedRoute` (private); 2nd query inside `startCaptureGraph` is `.unknown`.
            return ConfigFakeBackend.makeSnapshot(queries == 1 ? .privateHeadphones : .unknown)
        }
        let genBefore = host.captureGeneration
        first.onConfigurationChange?()
        #expect(backend.graphs.count == 1)
        #expect(host.captureGeneration > genBefore + 1)
        #expect(!host.captureTruth.micCapturing)
        #expect(interruptions == 1)
        host.stopAudioCapture()
    }

    @Test("captureLiveScreenJPEG aborts on cancelScreenCapture or canCaptureScreen turning false during suspension")
    func screenCaptureAbortsOnLockOrGenerationChange() async throws {
        var hasEntered = false
        var onEntered: (@MainActor () -> Void)?
        var gate: CheckedContinuation<Void, Never>?
        let (host, _, dir) = makeHost(route: .privateHeadphones) { willCapture in
            await withCheckedContinuation { continuation in
                gate = continuation
                hasEntered = true
                onEntered?()
                onEntered = nil
            }
            try willCapture()
            return Data([0xFF, 0xD8, 0xFF, 0xD9])
        }
        defer { try? FileManager.default.removeItem(at: dir) }

        func awaitCaptureEntry() async throws -> Task<Data, any Error> {
            hasEntered = false
            var task: Task<Data, any Error>?
            try await awaitSignal("screen capture entered", register: { complete in
                onEntered = complete
            }, trigger: {
                task = Task { try await host.captureLiveScreenJPEG(requireActiveSession: false) }
                if hasEntered { onEntered?(); onEntered = nil }
            })
            return try #require(task)
        }

        let task1 = try await awaitCaptureEntry()
        host.cancelScreenCapture()
        gate?.resume()
        gate = nil
        await #expect(throws: CancellationError.self) {
            _ = try await task1.value
        }
        #expect(!host.captureTruth.screenSending)

        // Predicate flipping false before grab also cancels cleanly.
        @MainActor final class Flag: Sendable { var value = true }
        let allowed = Flag()
        host.canCaptureScreen = { allowed.value }
        let task2 = try await awaitCaptureEntry()
        allowed.value = false
        gate?.resume()
        gate = nil
        await #expect(throws: CancellationError.self) {
            _ = try await task2.value
        }
        #expect(!host.captureTruth.screenSending)
    }

    private func writeCompanions(in directory: URL, prefix: String) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        for name in Token2WavCacheStager.requiredCompanionFiles {
            try Data("\(prefix)-\(name)".utf8).write(to: directory.appendingPathComponent(name))
        }
    }

    private func expectSymlink(_ linkURL: URL, pointsTo targetURL: URL) throws {
        let dest = try FileManager.default.destinationOfSymbolicLink(atPath: linkURL.path)
        #expect(URL(fileURLWithPath: dest).standardizedFileURL == targetURL.resolvingSymlinksInPath().standardizedFileURL)
    }

    @Test("Token2WavCacheStager validates tar paths, discovers direct/archive caches, rejects missing, and stages atomically")
    func token2WavFiveStepStager() throws {
        // Safe path validation.
        #expect(Token2WavCacheStager.isSafeFiveStepCacheEntry("prompt_cache.5step.gguf"))
        #expect(Token2WavCacheStager.isSafeFiveStepCacheEntry("token2wav/prompt_cache.5step.gguf"))
        #expect(Token2WavCacheStager.isSafeFiveStepCacheEntry("./prompt_cache.5step.gguf"))
        #expect(!Token2WavCacheStager.isSafeFiveStepCacheEntry("/etc/passwd"))
        #expect(!Token2WavCacheStager.isSafeFiveStepCacheEntry("../prompt_cache.5step.gguf"))
        #expect(!Token2WavCacheStager.isSafeFiveStepCacheEntry("a/../prompt_cache.5step.gguf"))
        #expect(!Token2WavCacheStager.isSafeFiveStepCacheEntry("prompt_cache.gguf"))
        #expect(!Token2WavCacheStager.isSafeTarPath("/abs/path"))
        #expect(!Token2WavCacheStager.isSafeTarPath("dir/../escape"))
        #expect(!Token2WavCacheStager.isSafeTarPath("bad\0entry"))

        let fm = FileManager.default
        let root = makeTestTempDir("t2w-stage")
        let modelDir = root.appendingPathComponent("model", isDirectory: true)
        let t2wDir = modelDir.appendingPathComponent("token2wav", isDirectory: true)
        let cacheRoot = root.appendingPathComponent("cache", isDirectory: true)
        defer { try? fm.removeItem(at: root) }

        try writeCompanions(in: t2wDir, prefix: "weight")
        let tenStep = t2wDir.appendingPathComponent("prompt_cache.gguf")
        try Data("ten-step-data".utf8).write(to: tenStep)

        // Missing 5-step cache (and empty `.tar.gz` or directory matching prefix) -> rejected explicitly.
        let emptyArchive = modelDir.appendingPathComponent("t2w-token2wav-5step-empty.tar.gz")
        try Data().write(to: emptyArchive)
        let dirArchive = modelDir.appendingPathComponent("t2w-token2wav-5step-dir.tar.gz")
        try fm.createDirectory(at: dirArchive, withIntermediateDirectories: true)
        #expect(!Token2WavCacheStager.isAvailable(in: modelDir))
        #expect(throws: Token2WavCacheStager.StagingError.missingFiveStepCache) {
            _ = try Token2WavCacheStager.stageDirectory(for: modelDir, cacheRoot: cacheRoot)
        }
        try fm.removeItem(at: emptyArchive)
        try fm.removeItem(at: dirArchive)

        // Tar archive containing `prompt_cache.5step.gguf` -> extracted atomically into cache dir.
        let srcTarDir = root.appendingPathComponent("tar-src", isDirectory: true)
        try fm.createDirectory(at: srcTarDir, withIntermediateDirectories: true)
        let fiveStepBytes = Data("five-step-from-tar".utf8)
        try fiveStepBytes.write(to: srcTarDir.appendingPathComponent("prompt_cache.5step.gguf"))
        let archiveURL = modelDir.appendingPathComponent("t2w-token2wav-5step-v1.tar.gz")
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/tar")
        proc.arguments = ["-czf", archiveURL.path, "-C", srcTarDir.path, "prompt_cache.5step.gguf"]
        try proc.run()
        proc.waitUntilExit()
        #expect(proc.terminationStatus == 0)

        #expect(Token2WavCacheStager.isAvailable(in: modelDir))
        let stagedFromTar = try Token2WavCacheStager.stageDirectory(for: modelDir, cacheRoot: cacheRoot)
        #expect(try Data(contentsOf: stagedFromTar.appendingPathComponent("prompt_cache.gguf")) == fiveStepBytes)
        for name in Token2WavCacheStager.requiredCompanionFiles {
            #expect(fm.fileExists(atPath: stagedFromTar.appendingPathComponent(name).path))
        }
        // Original model directory 10-step prompt_cache.gguf untouched.
        #expect(try Data(contentsOf: tenStep) == Data("ten-step-data".utf8))

        // Direct `prompt_cache.5step.gguf` takes precedence over archive and is symlinked.
        let directURL = t2wDir.appendingPathComponent("prompt_cache.5step.gguf")
        let directBytes = Data("five-step-direct-gguf-payload".utf8)
        try directBytes.write(to: directURL)
        if case .directGGUF(let resolved) = Token2WavCacheStager.resolveSource(in: modelDir) {
            #expect(resolved.standardizedFileURL == directURL.standardizedFileURL)
        } else {
            Issue.record("Expected directGGUF to take precedence")
        }
        let stagedDirect = try Token2WavCacheStager.stageDirectory(for: modelDir, cacheRoot: cacheRoot)
        try expectSymlink(stagedDirect.appendingPathComponent("prompt_cache.gguf"), pointsTo: directURL)
    }

    @Test("Token2WavCacheStager falls back to token2wav-gguf and prefers token2wav when both exist")
    func token2WavDirectoryFallbackAndPrecedence() throws {
        let fm = FileManager.default
        let root = makeTestTempDir("t2w-fallback")
        let modelDir = root.appendingPathComponent("model", isDirectory: true)
        let fallbackDir = modelDir.appendingPathComponent("token2wav-gguf", isDirectory: true)
        let preferredDir = modelDir.appendingPathComponent("token2wav", isDirectory: true)
        let cacheRoot = root.appendingPathComponent("cache", isDirectory: true)
        defer { try? fm.removeItem(at: root) }

        try fm.createDirectory(at: modelDir, withIntermediateDirectories: true)
        #expect(Token2WavCacheStager.resolveToken2WavDirectory(in: modelDir) == nil)
        #expect(!Token2WavCacheStager.isAvailable(in: modelDir))
        #expect(throws: Token2WavCacheStager.StagingError.missingToken2WavDirectory) {
            _ = try Token2WavCacheStager.stageDirectory(for: modelDir, cacheRoot: cacheRoot)
        }

        // Only token2wav-gguf/ exists -> fallback is resolved, reported available, and staged.
        try writeCompanions(in: fallbackDir, prefix: "fallback")
        let fallbackDirect = fallbackDir.appendingPathComponent("prompt_cache.5step.gguf")
        try Data("fallback-5step".utf8).write(to: fallbackDirect)

        #expect(Token2WavCacheStager.resolveToken2WavDirectory(in: modelDir)?.standardizedFileURL == fallbackDir.standardizedFileURL)
        if case .directGGUF(let resolved) = Token2WavCacheStager.resolveSource(in: modelDir) {
            #expect(resolved.standardizedFileURL == fallbackDirect.standardizedFileURL)
        } else {
            Issue.record("Expected resolveSource to find prompt_cache.5step.gguf in token2wav-gguf/")
        }
        #expect(Token2WavCacheStager.isAvailable(in: modelDir))

        let stagedFallback = try Token2WavCacheStager.stageDirectory(for: modelDir, cacheRoot: cacheRoot)
        try expectSymlink(stagedFallback.appendingPathComponent("prompt_cache.gguf"), pointsTo: fallbackDirect)
        for name in Token2WavCacheStager.requiredCompanionFiles {
            try expectSymlink(stagedFallback.appendingPathComponent(name), pointsTo: fallbackDir.appendingPathComponent(name))
        }

        // Both token2wav/ and token2wav-gguf/ exist -> token2wav/ takes precedence.
        try writeCompanions(in: preferredDir, prefix: "preferred")
        let preferredDirect = preferredDir.appendingPathComponent("prompt_cache.5step.gguf")
        try Data("preferred-5step-payload".utf8).write(to: preferredDirect)

        #expect(Token2WavCacheStager.resolveToken2WavDirectory(in: modelDir)?.standardizedFileURL == preferredDir.standardizedFileURL)
        if case .directGGUF(let resolved) = Token2WavCacheStager.resolveSource(in: modelDir) {
            #expect(resolved.standardizedFileURL == preferredDirect.standardizedFileURL)
        } else {
            Issue.record("Expected resolveSource to prefer token2wav/ over token2wav-gguf/")
        }
        #expect(Token2WavCacheStager.isAvailable(in: modelDir))

        let stagedPreferred = try Token2WavCacheStager.stageDirectory(for: modelDir, cacheRoot: cacheRoot)
        try expectSymlink(stagedPreferred.appendingPathComponent("prompt_cache.gguf"), pointsTo: preferredDirect)
        for name in Token2WavCacheStager.requiredCompanionFiles {
            try expectSymlink(stagedPreferred.appendingPathComponent(name), pointsTo: preferredDir.appendingPathComponent(name))
        }
    }
}
