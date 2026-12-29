import Foundation
import Observation

// MARK: - Manifest

/// One file of a managed model, relative to the model's managed folder.
public struct ModelDownloadFile: Codable, Sendable, Equatable {
    public let path: String
    public let bytes: Int64
    /// Lower-case hex SHA-256; `nil` verifies by length only.
    public let sha256: String?
    /// Optional per-file candidate URLs (e.g. ModelScope `?Revision=master&FilePath=...`).
    /// When present and non-empty, transports prefer these over joining `manifest.sources` with `path`.
    public let urls: [URL]?

    public init(path: String, bytes: Int64, sha256: String? = nil, urls: [URL]? = nil) {
        self.path = path
        self.bytes = bytes
        self.sha256 = sha256
        self.urls = urls
    }
}

/// What a managed download fetches for one catalog profile, and from where.
public struct ModelDownloadManifest: Codable, Sendable, Equatable, Identifiable {
    public let profileID: String
    public let files: [ModelDownloadFile]
    /// Candidate base URLs, tried in order; each file is `source/path`. Empty until sources are chosen.
    public let sources: [URL]

    public var id: String { profileID }
    public var totalBytes: Int64 { files.reduce(0) { $0 + $1.bytes } }
    public var hasSources: Bool {
        !sources.isEmpty || (!files.isEmpty && files.allSatisfy { $0.urls?.isEmpty == false })
    }

    public init(profileID: String, files: [ModelDownloadFile], sources: [URL]) {
        self.profileID = profileID
        self.files = files
        self.sources = sources
    }

    /// Candidate download URLs for `file`, preferring explicit per-file `urls` and falling back to `sources/path`.
    public func candidateURLs(for file: ModelDownloadFile) -> [URL] {
        if let explicit = file.urls, !explicit.isEmpty {
            return explicit
        }
        return sources.map { base in
            file.path.split(separator: "/").reduce(base) { url, component in
                url.appendingPathComponent(String(component))
            }
        }
    }
}

// MARK: - Status

public enum ModelDownloadFailure: Sendable, Equatable {
    /// `I3`: offline mode blocked the request before anything was sent.
    case offline
    /// No source answered with the expected file lengths.
    case noSource
    /// The transfer broke off; the partial files stay for 继续下载.
    case interrupted(String)
    case insufficientSpace(shortBytes: Int64)
}

/// `running → paused / failed → verifying → badFile / finished`; `paused` and `failed` keep partial files.
public enum ModelDownloadStatus: Sendable, Equatable {
    case running(received: Int64, total: Int64)
    case paused(received: Int64, total: Int64)
    case failed(ModelDownloadFailure, received: Int64, total: Int64)
    case verifying(total: Int64)
    /// Verification failed `strikes` times in a row; the first failure keeps the files, the second deletes them.
    case badFile(strikes: Int, total: Int64)
    case finished

    /// Bytes of a partial download kept on disk, when there are any.
    public var keptPartialBytes: Int64? {
        switch self {
        case .paused(let received, _), .failed(_, let received, _): received > 0 ? received : nil
        case .badFile(1, let total): total
        default: nil
        }
    }

    public var isActive: Bool {
        switch self {
        case .running, .verifying: true
        default: false
        }
    }
}

/// Recent transfer speed of a running download and the time it implies for the rest.
public struct ModelDownloadRate: Sendable, Equatable {
    public let bytesPerSecond: Double
    /// `nil` until the speed is meaningful.
    public let secondsRemaining: TimeInterval?
}

/// Sliding-window speed estimate over the last few seconds of progress samples.
struct TransferRateEstimator {
    static let window: TimeInterval = 6
    static let minimumSpan: TimeInterval = 1
    private var samples: [(time: Date, bytes: Int64)] = []

    mutating func reset() { samples.removeAll() }

    mutating func add(bytes: Int64, at time: Date, total: Int64) -> ModelDownloadRate? {
        samples.append((time, bytes))
        samples.removeAll { time.timeIntervalSince($0.time) > Self.window }
        guard let first = samples.first, let last = samples.last else { return nil }
        let span = last.time.timeIntervalSince(first.time)
        guard span >= Self.minimumSpan, last.bytes > first.bytes else { return nil }
        let speed = Double(last.bytes - first.bytes) / span
        return ModelDownloadRate(bytesPerSecond: speed, secondsRemaining: Double(max(0, total - last.bytes)) / speed)
    }
}

// MARK: - Network log (`I7`)

public enum NetworkRequestPurpose: String, Codable, Sendable {
    case modelDownload
    case sourceProbe

    public var label: String {
        switch self {
        case .modelDownload: CoreL10n.string("模型下载")
        case .sourceProbe: CoreL10n.string("来源探测")
        }
    }
}

/// One request the transport actually sent, reported after it ended.
public struct NetworkTransferRecord: Sendable, Equatable {
    public let purpose: NetworkRequestPurpose
    public let host: String
    public let file: String
    public let bytes: Int64

    public init(purpose: NetworkRequestPurpose, host: String, file: String, bytes: Int64) {
        self.purpose = purpose
        self.host = host
        self.file = file
        self.bytes = bytes
    }
}

/// One download task in the network log: resumed transfers append to the same entry.
public struct NetworkLogEntry: Codable, Sendable, Equatable, Identifiable {
    public let id: UUID
    public let subject: String
    public let startedAt: Date
    public var updatedAt: Date
    public var purposes: [NetworkRequestPurpose]
    public var hosts: [String]
    public var files: [String]
    public var bytes: Int64
    /// `true` once the download task installed or was discarded; keeps cross-restart resumes attached to active tasks only.
    public var isFinished: Bool?

    public init(
        id: UUID,
        subject: String,
        startedAt: Date,
        updatedAt: Date,
        purposes: [NetworkRequestPurpose],
        hosts: [String],
        files: [String],
        bytes: Int64,
        isFinished: Bool? = nil
    ) {
        self.id = id
        self.subject = subject
        self.startedAt = startedAt
        self.updatedAt = updatedAt
        self.purposes = purposes
        self.hosts = hosts
        self.files = files
        self.bytes = bytes
        self.isFinished = isFinished
    }
}

/// Local record of external requests that were really sent; blocked or never-sent requests leave nothing.
@MainActor
@Observable
public final class NetworkActivityLog {
    public private(set) var entries: [NetworkLogEntry] = []
    public private(set) var persistenceError: String?
    @ObservationIgnored private let persistenceURL: URL?
    @ObservationIgnored private let now: () -> Date

    public init(persistenceURL: URL? = nil, now: @escaping () -> Date = Date.init) {
        self.persistenceURL = persistenceURL
        self.now = now
        if let persistenceURL, let data = try? Data(contentsOf: persistenceURL) {
            entries = (try? JSONDecoder().decode([NetworkLogEntry].self, from: data)) ?? []
        }
    }

    /// Appends `record` to the task entry `taskID`, creating it on the first real request.
    func append(_ record: NetworkTransferRecord, toTask taskID: UUID, subject: String) {
        let date = now()
        if let index = entries.firstIndex(where: { $0.id == taskID }) {
            var entry = entries[index]
            entry.updatedAt = date
            if !entry.purposes.contains(record.purpose) { entry.purposes.append(record.purpose) }
            if !entry.hosts.contains(record.host) { entry.hosts.append(record.host) }
            if !entry.files.contains(record.file) { entry.files.append(record.file) }
            entry.bytes += record.bytes
            entries[index] = entry
        } else {
            entries.insert(NetworkLogEntry(
                id: taskID, subject: subject, startedAt: date, updatedAt: date,
                purposes: [record.purpose], hosts: [record.host], files: [record.file], bytes: record.bytes
            ), at: 0)
        }
        persist()
    }

    /// Most recent unfinished task ID for `subject`, so a cross-restart resume appends into the same `I7` log entry.
    func resumableTaskID(for subject: String) -> UUID? {
        entries.first { $0.subject == subject && $0.isFinished != true }?.id
    }

    /// Marks `taskID` finished so future fresh downloads for the same subject start a separate log entry.
    func markFinished(taskID: UUID) {
        guard let index = entries.firstIndex(where: { $0.id == taskID }) else { return }
        guard entries[index].isFinished != true else { return }
        entries[index].isFinished = true
        persist()
    }

    public func clear() {
        entries.removeAll()
        persist()
    }

    private func persist() {
        guard let persistenceURL else { return }
        do {
            try FileManager.default.createDirectory(at: persistenceURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONEncoder().encode(entries).write(to: persistenceURL, options: .atomic)
            persistenceError = nil
        } catch {
            persistenceError = error.localizedDescription
        }
    }
}

// MARK: - Transport

/// Platform file and network work behind managed downloads; the app supplies the URLSession implementation.
public protocol ModelDownloadTransport: Sendable {
    /// Bytes of an earlier interrupted download still on disk.
    func partialBytes(for manifest: ModelDownloadManifest) async -> Int64
    /// Free space on the volume holding managed models; `nil` when unknown.
    func availableDiskBytes() async -> Int64?
    /// Probes the sources, then fetches the missing bytes, resuming kept partial files and moving to the next
    /// source with the bytes already received when one breaks off. Reports each sent request through `record`
    /// and the running total through `progress`; throws `CancellationError` when paused.
    func download(
        _ manifest: ModelDownloadManifest,
        progress: @escaping @Sendable (Int64) -> Void,
        record: @escaping @Sendable (NetworkTransferRecord) -> Void
    ) async throws
    /// Checks the downloaded files against the manifest.
    func verify(_ manifest: ModelDownloadManifest) async throws -> Bool
    /// Moves verified files into the managed model folder.
    func install(_ manifest: ModelDownloadManifest) async throws
    func removePartial(_ manifest: ModelDownloadManifest) async
    /// Profiles installed in memory by non-disk transports (DEBUG previews).
    var inMemoryInstalledProfileIDs: Set<String> { get }
}

public extension ModelDownloadTransport {
    var inMemoryInstalledProfileIDs: Set<String> { [] }
}

public enum ModelDownloadTransportError: Error, Equatable {
    case noSource
    case interrupted(String)
}

// MARK: - Center

/// Managed model downloads: one task per catalog profile, offline-blocked (`I3`), logged (`I7`),
/// with kept partial files and two-strike verification.
@MainActor
@Observable
public final class ModelDownloadCenter {
    public private(set) var statuses: [String: ModelDownloadStatus] = [:]
    /// Speed and remaining time of running downloads, refreshed about twice a second.
    public private(set) var rates: [String: ModelDownloadRate] = [:]
    /// Bumps when a download is installed, so file-presence readers refresh.
    public private(set) var installRevision: UInt64 = 0
    /// Free space on the managed-model volume at the last refresh; `nil` when unknown.
    public private(set) var availableDiskBytes: Int64?
    public let manifests: [String: ModelDownloadManifest]
    public let networkLog: NetworkActivityLog

    @ObservationIgnored private let transport: any ModelDownloadTransport
    @ObservationIgnored private let isOffline: @MainActor () -> Bool
    @ObservationIgnored private var tasks: [String: Task<Void, Never>] = [:]
    /// Profiles currently suspended inside `start(_:)` preflight (`partialBytes` / `availableDiskBytes`),
    /// preventing duplicate concurrent starts and capturing pause/offline/discard races before `tasks[id]` is set.
    @ObservationIgnored private var startingProfiles: Set<String> = []
    @ObservationIgnored private var cancelledStartingProfiles: Set<String> = []
    @ObservationIgnored private var discardedStartingProfiles: Set<String> = []
    @ObservationIgnored private var logTaskIDs: [String: UUID] = [:]
    /// Consecutive verification failures of the files currently on disk.
    @ObservationIgnored private var verificationStrikes: [String: Int] = [:]
    @ObservationIgnored private var estimators: [String: TransferRateEstimator] = [:]
    @ObservationIgnored private var lastRatePublish: [String: Date] = [:]
    @ObservationIgnored private let now: () -> Date

    public init(
        manifests: [ModelDownloadManifest],
        transport: any ModelDownloadTransport,
        networkLog: NetworkActivityLog,
        isOffline: @escaping @MainActor () -> Bool,
        now: @escaping () -> Date = Date.init
    ) {
        self.now = now
        self.manifests = Dictionary(manifests.map { ($0.profileID, $0) }, uniquingKeysWith: { first, _ in first })
        self.transport = transport
        self.networkLog = networkLog
        self.isOffline = isOffline
    }

    public func status(for profileID: String) -> ModelDownloadStatus? { statuses[profileID] }
    public func rate(for profileID: String) -> ModelDownloadRate? { rates[profileID] }

    /// Whether `profileID` was installed into an in-memory preview transport (always `false` on disk transports).
    public func hasInMemoryInstalledModel(_ profileID: String) -> Bool {
        _ = installRevision
        return transport.inMemoryInstalledProfileIDs.contains(profileID)
    }

    /// Re-reads free disk space, for 「可用空间」 and download shortfall notes.
    public func refreshDiskSpace() async {
        availableDiskBytes = await transport.availableDiskBytes()
    }

    /// Bytes still missing on disk before `profileID` could download; `nil` when it fits or space is unknown.
    public func diskShortfall(for profileID: String) -> Int64? {
        guard let manifest = manifests[profileID], let free = availableDiskBytes else { return nil }
        let kept = statuses[profileID]?.keptPartialBytes ?? 0
        let short = manifest.totalBytes - kept - free
        return short > 0 ? short : nil
    }

    /// Picks up partial files left by an earlier session as paused downloads, and refreshes free space.
    public func refreshKeptPartials() async {
        await refreshDiskSpace()
        for manifest in manifests.values where statuses[manifest.profileID] == nil {
            let kept = await transport.partialBytes(for: manifest)
            if kept > 0, statuses[manifest.profileID] == nil {
                statuses[manifest.profileID] = .paused(received: kept, total: manifest.totalBytes)
            }
        }
    }

    /// Starts or resumes (继续下载) a download. Offline mode and a full disk stop it before any request.
    public func start(_ profileID: String) async {
        guard let manifest = manifests[profileID], manifest.hasSources,
              tasks[profileID] == nil, !startingProfiles.contains(profileID) else { return }
        startingProfiles.insert(profileID)
        cancelledStartingProfiles.remove(profileID)
        discardedStartingProfiles.remove(profileID)
        defer {
            startingProfiles.remove(profileID)
            cancelledStartingProfiles.remove(profileID)
            discardedStartingProfiles.remove(profileID)
        }

        let total = manifest.totalBytes
        let kept = await transport.partialBytes(for: manifest)
        guard !discardedStartingProfiles.contains(profileID) else { return }
        guard !isOffline() else {
            statuses[profileID] = .failed(.offline, received: kept, total: total)
            return
        }
        guard !cancelledStartingProfiles.contains(profileID) else {
            statuses[profileID] = .paused(received: kept, total: total)
            return
        }
        let free = await transport.availableDiskBytes()
        guard !discardedStartingProfiles.contains(profileID) else { return }
        // Re-check offline and pause/cancel after the second preflight suspension (`I3`).
        guard !isOffline() else {
            statuses[profileID] = .failed(.offline, received: kept, total: total)
            return
        }
        guard !cancelledStartingProfiles.contains(profileID) else {
            statuses[profileID] = .paused(received: kept, total: total)
            return
        }
        if let free, free < total - kept {
            statuses[profileID] = .failed(.insufficientSpace(shortBytes: total - kept - free), received: kept, total: total)
            return
        }
        guard tasks[profileID] == nil else { return }
        let logTaskID = logTaskIDs[profileID]
            ?? (kept > 0 ? networkLog.resumableTaskID(for: profileID) : nil)
            ?? UUID()
        logTaskIDs[profileID] = logTaskID
        statuses[profileID] = .running(received: kept, total: total)
        estimators[profileID] = TransferRateEstimator()
        _ = estimators[profileID]?.add(bytes: kept, at: now(), total: total)
        let subject = profileID
        tasks[profileID] = Task { [weak self, transport] in
            do {
                try await transport.download(
                    manifest,
                    progress: { received in
                        Task { @MainActor in self?.noteProgress(profileID, received: received) }
                    },
                    record: { record in
                        Task { @MainActor in self?.networkLog.append(record, toTask: logTaskID, subject: subject) }
                    }
                )
                await self?.verifyAndInstall(manifest)
            } catch is CancellationError {
                let kept = await transport.partialBytes(for: manifest)
                self?.settle(profileID, as: .paused(received: kept, total: total))
            } catch ModelDownloadTransportError.noSource {
                let kept = await transport.partialBytes(for: manifest)
                self?.settle(profileID, as: .failed(.noSource, received: kept, total: total))
            } catch {
                let kept = await transport.partialBytes(for: manifest)
                let reason = (error as? ModelDownloadTransportError).flatMap { error -> String? in
                    if case .interrupted(let reason) = error { return reason }
                    return nil
                } ?? error.localizedDescription
                self?.settle(profileID, as: .failed(.interrupted(reason), received: kept, total: total))
            }
        }
    }

    /// 暂停: stops the transfer and keeps what arrived.
    public func pause(_ profileID: String) {
        if startingProfiles.contains(profileID) {
            cancelledStartingProfiles.insert(profileID)
        }
        tasks[profileID]?.cancel()
    }

    /// Offline mode turned on: running transfers stop and keep their partial files.
    public func pauseAll() {
        for profileID in startingProfiles {
            cancelledStartingProfiles.insert(profileID)
        }
        for task in tasks.values { task.cancel() }
    }

    /// 重新校验 after a first verification failure, without downloading again.
    public func reverify(_ profileID: String) async {
        guard let manifest = manifests[profileID], tasks[profileID] == nil, !startingProfiles.contains(profileID),
              case .badFile(1, _) = statuses[profileID] else { return }
        statuses[profileID] = .verifying(total: manifest.totalBytes)
        tasks[profileID] = Task { [weak self] in await self?.verifyAndInstall(manifest) }
    }

    /// 清理 / 取消下载: deletes kept partial files and forgets the task.
    public func discard(_ profileID: String) async {
        guard let manifest = manifests[profileID] else { return }
        if startingProfiles.contains(profileID) {
            discardedStartingProfiles.insert(profileID)
            cancelledStartingProfiles.insert(profileID)
        }
        tasks[profileID]?.cancel()
        await tasks[profileID]?.value
        await transport.removePartial(manifest)
        if let taskID = logTaskIDs[profileID] ?? networkLog.resumableTaskID(for: profileID) {
            networkLog.markFinished(taskID: taskID)
        }
        statuses[profileID] = nil
        logTaskIDs[profileID] = nil
        verificationStrikes[profileID] = nil
    }

    /// 重新下载 after a failed verification: drops the bad files, then starts over.
    public func restart(_ profileID: String) async {
        guard tasks[profileID] == nil, !startingProfiles.contains(profileID) else { return }
        await discard(profileID)
        await start(profileID)
    }

    /// Drops a `.finished` marker once its row shows the installed state.
    public func acknowledgeFinished(_ profileID: String) {
        if statuses[profileID] == .finished { statuses[profileID] = nil }
    }

    func noteProgress(_ profileID: String, received: Int64) {
        guard case .running(let current, let total) = statuses[profileID], received > current else { return }
        statuses[profileID] = .running(received: received, total: total)
        let time = now()
        let rate = estimators[profileID]?.add(bytes: received, at: time, total: total)
        if let last = lastRatePublish[profileID], time.timeIntervalSince(last) < 0.5 { return }
        lastRatePublish[profileID] = time
        rates[profileID] = rate
    }

    private func verifyAndInstall(_ manifest: ModelDownloadManifest) async {
        let profileID = manifest.profileID
        let total = manifest.totalBytes
        statuses[profileID] = .verifying(total: total)
        rates[profileID] = nil
        do {
            if try await transport.verify(manifest) {
                try await transport.install(manifest)
                if let taskID = logTaskIDs[profileID] {
                    networkLog.markFinished(taskID: taskID)
                }
                verificationStrikes[profileID] = nil
                logTaskIDs[profileID] = nil
                installRevision &+= 1
                settle(profileID, as: .finished)
                await refreshDiskSpace()
            } else {
                let strikes = (verificationStrikes[profileID] ?? 0) + 1
                if strikes >= 2 {
                    await transport.removePartial(manifest)
                    verificationStrikes[profileID] = nil
                } else {
                    verificationStrikes[profileID] = strikes
                }
                settle(profileID, as: .badFile(strikes: min(strikes, 2), total: total))
            }
        } catch {
            let kept = await transport.partialBytes(for: manifest)
            settle(profileID, as: .failed(.interrupted(error.localizedDescription), received: kept, total: total))
        }
    }

    private func settle(_ profileID: String, as status: ModelDownloadStatus) {
        tasks[profileID] = nil
        estimators[profileID] = nil
        lastRatePublish[profileID] = nil
        rates[profileID] = nil
        statuses[profileID] = status
    }
}
