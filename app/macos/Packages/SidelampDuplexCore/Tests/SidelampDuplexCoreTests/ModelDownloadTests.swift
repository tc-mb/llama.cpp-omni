import Foundation
import Testing
@testable import SidelampDuplexCore

/// Scripted transport: each `download` call consumes the next outcome.
private final class ScriptedTransport: ModelDownloadTransport, @unchecked Sendable {
    enum Outcome {
        case complete
        case interrupt(atBytes: Int64)
        case noSource
        /// Streams `bytes`, then waits until the task is cancelled (pause).
        case hang(afterBytes: Int64)
    }

    private let lock = NSLock()
    private var _partial: Int64
    private var _outcomes: [Outcome]
    private var _verifyResults: [Bool]
    var freeDisk: Int64?
    private(set) var installed = false
    private(set) var removedPartial = 0
    private(set) var downloadCalls = 0

    init(partial: Int64 = 0, outcomes: [Outcome] = [.complete], verifyResults: [Bool] = [true], freeDisk: Int64? = nil) {
        _partial = partial
        _outcomes = outcomes
        _verifyResults = verifyResults
        self.freeDisk = freeDisk
    }

    private func locked<T>(_ body: () -> T) -> T { lock.lock(); defer { lock.unlock() }; return body() }

    func partialBytes(for manifest: ModelDownloadManifest) async -> Int64 { locked { _partial } }
    func availableDiskBytes() async -> Int64? { freeDisk }

    func download(
        _ manifest: ModelDownloadManifest,
        progress: @escaping @Sendable (Int64) -> Void,
        record: @escaping @Sendable (NetworkTransferRecord) -> Void
    ) async throws {
        let outcome: Outcome = locked {
            downloadCalls += 1
            return _outcomes.isEmpty ? .complete : _outcomes.removeFirst()
        }
        let start = locked { _partial }
        record(NetworkTransferRecord(purpose: .sourceProbe, host: "mirror.example", file: "model.gguf", bytes: 0))
        func advance(to bytes: Int64) {
            locked { _partial = bytes }
            progress(bytes)
        }
        switch outcome {
        case .complete:
            advance(to: manifest.totalBytes)
            record(NetworkTransferRecord(purpose: .modelDownload, host: "mirror.example", file: "model.gguf",
                                         bytes: manifest.totalBytes - start))
        case .interrupt(let bytes):
            advance(to: bytes)
            record(NetworkTransferRecord(purpose: .modelDownload, host: "mirror.example", file: "model.gguf", bytes: bytes - start))
            throw ModelDownloadTransportError.interrupted("连接已断开")
        case .noSource:
            throw ModelDownloadTransportError.noSource
        case .hang(let bytes):
            advance(to: bytes)
            record(NetworkTransferRecord(purpose: .modelDownload, host: "mirror.example", file: "model.gguf", bytes: bytes - start))
            do {
                try await Task.sleep(for: .seconds(60))
            } catch {
                throw CancellationError()
            }
            throw CancellationError()
        }
    }

    func verify(_ manifest: ModelDownloadManifest) async throws -> Bool {
        locked { _verifyResults.isEmpty ? true : _verifyResults.removeFirst() }
    }

    func install(_ manifest: ModelDownloadManifest) async throws { locked { installed = true; _partial = 0 } }
    func removePartial(_ manifest: ModelDownloadManifest) async { locked { removedPartial += 1; _partial = 0 } }
}

@MainActor
@Suite("Managed model downloads (I3 / I7, kept partials, two-strike verification)", .timeLimit(.minutes(1)))
struct ModelDownloadTests {
    private let manifest = ModelDownloadManifest(
        profileID: "minicpm-omni-5",
        files: [ModelDownloadFile(path: "model.gguf", bytes: 1_000)],
        sources: [URL(string: "https://mirror.example/minicpm-omni-5")!]
    )

    private func makeCenter(_ transport: ScriptedTransport, offline: Bool = false) -> ModelDownloadCenter {
        ModelDownloadCenter(manifests: [manifest], transport: transport, networkLog: NetworkActivityLog(),
                            isOffline: { offline })
    }

    private func settled(_ center: ModelDownloadCenter) async -> ModelDownloadStatus? {
        _ = await waitUntil(timeout: .seconds(2)) {
            guard let status = center.status(for: manifest.profileID) else { return false }
            return !status.isActive
        }
        return center.status(for: manifest.profileID)
    }

    @Test("I3: offline mode blocks before any request and leaves no network log")
    func offlineBlocksWithoutTrace() async {
        let transport = ScriptedTransport()
        let center = makeCenter(transport, offline: true)
        await center.start(manifest.profileID)
        #expect(center.status(for: manifest.profileID) == .failed(.offline, received: 0, total: 1_000))
        #expect(transport.downloadCalls == 0)
        #expect(center.networkLog.entries.isEmpty)
    }

    @Test("Short disk space is reported with the missing amount, before any request")
    func insufficientSpace() async {
        let transport = ScriptedTransport(partial: 200, freeDisk: 500)
        let center = makeCenter(transport)
        await center.start(manifest.profileID)
        #expect(center.status(for: manifest.profileID) == .failed(.insufficientSpace(shortBytes: 300), received: 200, total: 1_000))
        #expect(transport.downloadCalls == 0)
    }

    @Test("A completed download verifies, installs and logs one task with probe and download purposes")
    func completeInstallsAndLogs() async {
        let transport = ScriptedTransport()
        let center = makeCenter(transport)
        await center.start(manifest.profileID)
        #expect(await settled(center) == .finished)
        #expect(transport.installed)
        #expect(center.installRevision == 1)
        #expect(await waitUntil {
            center.networkLog.entries.count == 1
                && center.networkLog.entries.first?.purposes == [.sourceProbe, .modelDownload]
                && center.networkLog.entries.first?.bytes == 1_000
        })
        let entry = center.networkLog.entries.first
        #expect(entry?.hosts == ["mirror.example"])
        center.acknowledgeFinished(manifest.profileID)
        #expect(center.status(for: manifest.profileID) == nil)
    }

    @Test("Interruption keeps the partial file; 继续下载 resumes into the same log entry")
    func interruptionKeepsPartialAndResumes() async {
        let transport = ScriptedTransport(outcomes: [.interrupt(atBytes: 420), .complete])
        let center = makeCenter(transport)
        await center.start(manifest.profileID)
        let interrupted = await settled(center)
        #expect(interrupted == .failed(.interrupted("连接已断开"), received: 420, total: 1_000))
        #expect(interrupted?.keptPartialBytes == 420)

        await center.start(manifest.profileID)
        #expect(await settled(center) == .finished)
        #expect(await waitUntil {
            center.networkLog.entries.count == 1 && center.networkLog.entries.first?.bytes == 1_000
        })
    }

    @Test("I7: resuming a kept partial after app restart appends into the same persisted network log entry")
    func crossRestartResumeReusesNetworkLogEntry() async throws {
        try await withTempDirectory("sidelamp-dl-test") { tempDir in
            let logURL = tempDir.appendingPathComponent("network-log.json")

            let firstTransport = ScriptedTransport(outcomes: [.interrupt(atBytes: 420)])
            let firstLog = NetworkActivityLog(persistenceURL: logURL)
            let firstCenter = ModelDownloadCenter(manifests: [manifest], transport: firstTransport, networkLog: firstLog, isOffline: { false })
            await firstCenter.start(manifest.profileID)
            #expect(await settled(firstCenter) == .failed(.interrupted("连接已断开"), received: 420, total: 1_000))
            #expect(await waitUntil {
                firstLog.entries.count == 1 && firstLog.entries.first?.bytes == 420
            })
            let originalTaskID = try #require(firstLog.entries.first?.id)

            // Simulate app relaunch with persisted log and kept 420-byte partial on disk.
            let secondTransport = ScriptedTransport(partial: 420, outcomes: [.complete])
            let secondLog = NetworkActivityLog(persistenceURL: logURL)
            let secondCenter = ModelDownloadCenter(manifests: [manifest], transport: secondTransport, networkLog: secondLog, isOffline: { false })
            await secondCenter.refreshKeptPartials()
            await secondCenter.start(manifest.profileID)
            #expect(await settled(secondCenter) == .finished)
            #expect(await waitUntil {
                secondLog.entries.count == 1
                    && secondLog.entries.first?.bytes == 1_000
                    && secondLog.entries.first?.isFinished == true
            })
            #expect(secondLog.entries.first?.id == originalTaskID)

            // A later fresh download after completion starts a distinct log entry rather than mutating the finished one.
            let thirdTransport = ScriptedTransport(partial: 0, outcomes: [.complete])
            let thirdLog = NetworkActivityLog(persistenceURL: logURL)
            let thirdCenter = ModelDownloadCenter(manifests: [manifest], transport: thirdTransport, networkLog: thirdLog, isOffline: { false })
            await thirdCenter.start(manifest.profileID)
            #expect(await settled(thirdCenter) == .finished)
            #expect(await waitUntil { thirdLog.entries.count == 2 })
        }
    }

    @Test("Pause keeps received bytes; 清理 deletes them and clears the row")
    func pauseThenDiscard() async {
        let transport = ScriptedTransport(outcomes: [.hang(afterBytes: 300)])
        let center = makeCenter(transport)
        await center.start(manifest.profileID)
        #expect(await waitUntil(timeout: .seconds(2)) {
            center.status(for: manifest.profileID) == .running(received: 300, total: 1_000)
        })
        center.pause(manifest.profileID)
        #expect(await settled(center) == .paused(received: 300, total: 1_000))

        await center.discard(manifest.profileID)
        #expect(center.status(for: manifest.profileID) == nil)
        #expect(transport.removedPartial == 1)
        #expect(await transport.partialBytes(for: manifest) == 0)
    }

    @Test("Kept partial files from an earlier session show as paused")
    func refreshPicksUpPartials() async {
        let center = makeCenter(ScriptedTransport(partial: 640))
        await center.refreshKeptPartials()
        #expect(center.status(for: manifest.profileID) == .paused(received: 640, total: 1_000))
    }

    @Test("First verification failure keeps files; the second consecutive failure deletes them")
    func twoStrikeVerification() async {
        let transport = ScriptedTransport(verifyResults: [false, false])
        let center = makeCenter(transport)
        await center.start(manifest.profileID)
        let first = await settled(center)
        #expect(first == .badFile(strikes: 1, total: 1_000))
        #expect(first?.keptPartialBytes == 1_000)
        #expect(transport.removedPartial == 0)

        await center.reverify(manifest.profileID)
        #expect(await settled(center) == .badFile(strikes: 2, total: 1_000))
        #expect(transport.removedPartial == 1)
        #expect(!transport.installed)
    }

    @Test("A failed verification followed by 重新下载 starts a fresh count")
    func restartResetsStrikes() async {
        let transport = ScriptedTransport(outcomes: [.complete, .complete], verifyResults: [false, true])
        let center = makeCenter(transport)
        await center.start(manifest.profileID)
        #expect(await settled(center) == .badFile(strikes: 1, total: 1_000))
        await center.restart(manifest.profileID)
        #expect(await settled(center) == .finished)
        #expect(transport.downloadCalls == 2)
    }

    @Test("No source passing the length probe fails without installing")
    func noSource() async {
        let center = makeCenter(ScriptedTransport(outcomes: [.noSource]))
        await center.start(manifest.profileID)
        #expect(await settled(center) == .failed(.noSource, received: 0, total: 1_000))
    }

    @Test("Manifests without sources never start")
    func noSourcesConfigured() async {
        let bare = ModelDownloadManifest(profileID: "x", files: [ModelDownloadFile(path: "a", bytes: 1)], sources: [])
        let transport = ScriptedTransport()
        let center = ModelDownloadCenter(manifests: [bare], transport: transport, networkLog: NetworkActivityLog(),
                                         isOffline: { false })
        await center.start("x")
        #expect(center.status(for: "x") == nil)
        #expect(transport.downloadCalls == 0)
    }

    @Test("Speed is a sliding-window average and gives the remaining time; none before a meaningful span")
    func rateEstimate() async {
        var clock = Date(timeIntervalSince1970: 0)
        let transport = ScriptedTransport(outcomes: [.hang(afterBytes: 0)])
        let center = ModelDownloadCenter(manifests: [manifest], transport: transport, networkLog: NetworkActivityLog(),
                                         isOffline: { false }, now: { clock })
        await center.start(manifest.profileID)
        clock += 0.5
        center.noteProgress(manifest.profileID, received: 50)
        #expect(center.rate(for: manifest.profileID) == nil)
        clock += 1.5
        center.noteProgress(manifest.profileID, received: 200)
        let rate = center.rate(for: manifest.profileID)
        #expect(rate?.bytesPerSecond == 100)
        #expect(rate?.secondsRemaining == 8)
        center.pause(manifest.profileID)
        _ = await settled(center)
        #expect(center.rate(for: manifest.profileID) == nil)
    }
}
