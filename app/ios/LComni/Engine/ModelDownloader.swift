import CryptoKit
import Foundation
import LComniCore
import Network

/// Downloads one catalog entry into `Models/<id>/`.
///
/// Each file is fetched with an HTTP `Range` request over `URLSession.bytes(for:)`, so pausing
/// cancels the task and keeps the partial file, and resuming continues from its last byte. The
/// text model comes first: if the projector is still missing the model can at least answer text.
nonisolated final class ModelDownloader: DownloadHandle, @unchecked Sendable {
    let updates: AsyncStream<DownloadUpdate>
    private let continuation: AsyncStream<DownloadUpdate>.Continuation

    private let model: RemoteModel
    private let modelsRoot: URL
    private let bypassProxy: Bool

    private let lock = NSLock()
    private var work: Task<Void, Never>?
    private var fileIndex = 0
    private var received: Int64 = 0
    private var completed: Int64 = 0
    private var urlIndex = 0
    private var attempts = 0
    private var allowsCellular = true
    private var paused = false
    private var cancelled = false
    private var done = false
    private var lastReport = Date.distantPast

    private let monitor = NWPathMonitor()
    private let monitorQueue = DispatchQueue(label: "LComni.ModelDownloader.path")
    private var cellularPath = false

    init(model: RemoteModel, modelsRoot: URL, allowsCellular: Bool, bypassProxy: Bool = false) {
        self.model = model
        self.modelsRoot = modelsRoot
        self.bypassProxy = bypassProxy
        self.allowsCellular = allowsCellular

        let stream = AsyncStream.makeStream(of: DownloadUpdate.self)
        updates = stream.stream
        continuation = stream.continuation

        monitor.pathUpdateHandler = { [weak self] path in
            guard let self else { return }
            let cellular = path.status == .satisfied && path.usesInterfaceType(.cellular)
            self.withLock { self.cellularPath = cellular }
            if path.status == .satisfied { self.startIfIdle() }
        }
        monitor.start(queue: monitorQueue)

        startIfIdle()
    }

    deinit {
        monitor.cancel()
        work?.cancel()
        continuation.finish()
    }

    // MARK: DownloadHandle

    func pause() async {
        let task: Task<Void, Never>? = withLock {
            guard !done, !paused else { return nil }
            paused = true
            let task = work
            work = nil
            return task
        }
        task?.cancel()
        report(.paused, force: true)
    }

    func resume(allowsCellular: Bool) async {
        let shouldStart: Bool = withLock {
            guard !done, paused else { return false }
            paused = false
            self.allowsCellular = allowsCellular
            attempts = 0
            return true
        }
        guard shouldStart else { return }
        report(.running, force: true)
        startIfIdle()
    }

    func cancel() async {
        let task: Task<Void, Never>? = withLock {
            guard !done else { return nil }
            cancelled = true
            let task = work
            work = nil
            return task
        }
        task?.cancel()
        try? FileManager.default.removeItem(at: partialDir)
        finish()
    }

    // MARK: Driving

    private func startIfIdle() {
        let waiting: Bool = withLock { !done && !paused && !cancelled && !allowsCellular && cellularPath }
        if waiting {
            report(.waitingForWiFi, force: true)
            return
        }
        let task: Task<Void, Never>? = withLock {
            guard !done, !paused, !cancelled, work == nil else { return nil }
            let task = Task { [weak self] in await self?.run() ?? () }
            work = task
            return task
        }
        _ = task
    }

    private func run() async {
        do {
            for (index, file) in model.files.enumerated() {
                withLock {
                    fileIndex = index
                    received = partialSize(for: file)
                    attempts = 0
                }
                try await fetch(file)
                guard !Task.isCancelled else { throw CancellationError() }
                withLock {
                    completed += model.files[index].bytes
                    received = 0
                }
                report(.running, force: true)
            }
            try install()
        } catch is CancellationError {
            // Pause and cancel both land here; the caller already reported the state it wants.
        } catch {
            trace("download failed: \(error)")
            report(.failed, force: true)
            finish()
        }
    }

    /// Fetches one file, resuming from whatever is already on disk, and switches mirror on errors.
    private func fetch(_ file: RemoteModel.File) async throws {
        let partial = partialURL(for: file)
        try FileManager.default.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: partial.path(percentEncoded: false)) {
            FileManager.default.createFile(atPath: partial.path(percentEncoded: false), contents: nil)
        }

        var existing = partialSize(for: file)
        if existing >= file.bytes {
            // A partial at or past the full size can only be a leftover: start that file over.
            try? FileManager.default.removeItem(at: partial)
            FileManager.default.createFile(atPath: partial.path(percentEncoded: false), contents: nil)
            existing = 0
        }

        let urls = ModelCatalog.urls(for: model, file: file)
        guard !urls.isEmpty else { throw EngineError.network }
        trace("sources for \(file.name): " + urls.map(\.absoluteString).joined(separator: " | "))

        // Choose a host by asking all of them at once, rather than by believing a region setting.
        //
        // The sequential version ordered the hosts by `Locale.current.region` and paid a 15s stall
        // whenever that guess was wrong — which it often is: a phone bought abroad, a VPN, an English
        // interface on a Chinese network. Racing answers the question the guess was approximating,
        // because the host that can actually deliver replies first.
        //
        // The probe asks for one byte, so a losing host transfers 1 byte before it is cancelled. It
        // also rejects a host whose reported size disagrees with the catalog before any of the file
        // is downloaded — a redirect page or an error body would otherwise win the race and then fail
        // halfway through.
        if urls.count > 1, let winner = await firstResponding(urls: urls, expected: file.bytes) {
            withLock { urlIndex = winner }
            trace("race winner: \(urls[winner].host ?? "?")")
        }

        while existing < file.bytes {
            let index: Int = withLock { min(urlIndex, urls.count - 1) }
            // Uniform patience now that the host has been chosen by the race: a slow-but-working
            // host is worth waiting for, and the stalled one never became the choice.
            var request = URLRequest(url: urls[index], timeoutInterval: 60)
            if existing > 0 {
                request.setValue("bytes=\(existing)-", forHTTPHeaderField: "Range")
            }
            trace("fetch \(file.name) from=\(existing) host=\(urls[index].host ?? "?")")

            do {
                existing = try await stream(request, into: partial, startingAt: existing, expected: file.bytes)
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                trace("fetch error: \(error)")
                let canRetry: Bool = withLock {
                    attempts += 1
                    guard attempts <= urls.count * 2 else { return false }
                    urlIndex = (urlIndex + 1) % urls.count
                    return true
                }
                guard canRetry else { throw error }
                existing = partialSize(for: file)
            }
        }
        withLock { urlIndex = 0 }
    }

    /// Streams the body into the partial file and returns the new byte count.
    /// Index of the first host that answers with the expected file size, or nil if none did.
    ///
    /// Every probe is a one-byte `Range` request. The first correct answer wins and the rest are
    /// cancelled, which is what keeps a stalling host from costing its timeout: it is never the one
    /// that is waited for.
    private func firstResponding(urls: [URL], expected: Int64) async -> Int? {
        let session = self.session
        return await withTaskGroup(of: Int?.self) { group in
            for (index, url) in urls.enumerated() {
                group.addTask {
                    var request = URLRequest(url: url, timeoutInterval: 15)
                    request.setValue("bytes=0-0", forHTTPHeaderField: "Range")
                    guard let (_, response) = try? await session.data(for: request),
                          let http = response as? HTTPURLResponse,
                          http.statusCode == 200 || http.statusCode == 206 else { return nil }
                    // A host that cannot state the size cannot be trusted to serve the file, and one
                    // that states a different size is serving something else.
                    let total: Int64? = http.value(forHTTPHeaderField: "Content-Range")
                        .flatMap { $0.split(separator: "/").last.flatMap { Int64($0) } }
                        ?? http.value(forHTTPHeaderField: "Content-Length").flatMap { Int64($0) }
                    guard let total, total == expected else { return nil }
                    return index
                }
            }
            for await winner in group {
                if let winner {
                    group.cancelAll()
                    return winner
                }
            }
            return nil
        }
    }

    private func stream(_ request: URLRequest, into partial: URL, startingAt existing: Int64, expected: Int64) async throws -> Int64 {
        let (bytes, response) = try await session.bytes(for: request)
        guard let http = response as? HTTPURLResponse else { throw EngineError.network }

        var offset = existing
        if http.statusCode == 200, existing > 0 {
            // The host ignored the range request, so the body starts at byte zero.
            try? FileManager.default.removeItem(at: partial)
            offset = 0
        } else if http.statusCode != 200, http.statusCode != 206 {
            throw EngineError.network
        }

        let handle = try FileHandle(forWritingTo: partial)
        defer { try? handle.close() }
        try? handle.truncate(atOffset: UInt64(offset))
        try? handle.seek(toOffset: UInt64(offset))
        withLock { received = offset }
        report(.running, force: true)

        var buffer = [UInt8]()
        buffer.reserveCapacity(1 << 16)
        for try await byte in bytes {
            if Task.isCancelled { throw CancellationError() }
            buffer.append(byte)
            if buffer.count >= (1 << 16) {
                try handle.write(contentsOf: Data(buffer))
                offset += Int64(buffer.count)
                withLock { received = offset }
                buffer.removeAll(keepingCapacity: true)
                report(.running)
            }
        }
        if !buffer.isEmpty {
            try handle.write(contentsOf: Data(buffer))
            offset += Int64(buffer.count)
            withLock { received = offset }
        }
        report(.running, force: true)
        _ = expected
        return offset
    }

    // MARK: Verification

    private func install() throws {
        report(.verifying, fraction: 1, force: true)

        for file in model.files {
            let url = partialURL(for: file)
            let size = partialSize(for: file)
            guard size == file.bytes else {
                throw BadFile("\(file.name): \(size) bytes, expected \(file.bytes)")
            }
            guard let handle = try? FileHandle(forReadingFrom: url) else {
                throw BadFile("\(file.name): unreadable")
            }
            let head = try? handle.read(upToCount: 4)
            try? handle.close()
            guard head == Data("GGUF".utf8) else {
                throw BadFile("\(file.name): not a GGUF file")
            }
            // The Hub publishes the LFS object id, so a body that is the right length but the wrong
            // bytes (a captive portal page sized to the file, a swapped mirror) is caught here.
            guard try hash(of: url) == file.sha256 else {
                throw BadFile("\(file.name): checksum mismatch")
            }
        }

        let finalDir = modelsRoot.appendingPathComponent(model.id, isDirectory: true)
        try FileManager.default.createDirectory(at: finalDir, withIntermediateDirectories: true)
        for file in model.files {
            let destination = finalDir.appendingPathComponent(Self.installedName(for: file, in: model))
            try? FileManager.default.removeItem(at: destination)
            try FileManager.default.moveItem(at: partialURL(for: file), to: destination)
        }
        let info = Info(
            name: model.name,
            shortName: model.shortName,
            modelID: model.modelID,
            specLabel: model.specLabel,
            specTag: model.specTag
        )
        try JSONEncoder().encode(info).write(to: finalDir.appendingPathComponent("info.json"), options: .atomic)

        try? FileManager.default.removeItem(at: partialDir)
        trace("installed \(model.id)")
        report(.finished, fraction: 1, force: true)
        finish()
    }

    /// Streams the file through SHA-256; 640 MB takes about a second on Apple silicon.
    private func hash(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty {
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private struct BadFile: Error {
        let reason: String
        init(_ reason: String) { self.reason = reason }
    }

    /// The store only looks for `model.gguf` and `mmproj.gguf`, so the Hub file names are not kept.
    private static func installedName(for file: RemoteModel.File, in model: RemoteModel) -> String {
        file == model.modelFile ? "model.gguf" : "mmproj.gguf"
    }

    private struct Info: Encodable {
        var name: String
        var shortName: String
        var modelID: String
        var specLabel: String
        var specTag: String
    }

    // MARK: Session

    private var session: URLSession {
        let configuration = URLSessionConfiguration.default
        configuration.allowsCellularAccess = withLock { allowsCellular }
        configuration.timeoutIntervalForRequest = 60
        configuration.timeoutIntervalForResource = 60 * 60 * 12
        if bypassProxy {
            // Debug switch: a local proxy that cannot tunnel HTTPS otherwise fails the handshake.
            configuration.connectionProxyDictionary = [:]
        }
        return URLSession(configuration: configuration)
    }

    // MARK: Reporting

    private func trace(_ message: String) {
        // fputs, not FileHandle: a closed stderr would throw an ObjC exception and abort the app.
        fputs("LComniDownload: \(message)\n", stderr)
    }

    private func report(_ status: DownloadStatus, fraction: Double? = nil, force: Bool = false) {
        if !force, Date().timeIntervalSince(lastReport) < 0.2 { return }
        lastReport = Date()
        let total = Double(model.bytes)
        let value = fraction ?? withLock {
            let done = completed + received
            return total > 0 ? min(1, Double(done) / total) : 0
        }
        continuation.yield(DownloadUpdate(fraction: value, status: status))
    }

    private func finish() {
        withLock { done = true }
        continuation.finish()
    }

    // MARK: Paths

    private var partialDir: URL {
        modelsRoot.appendingPathComponent(".partial", isDirectory: true)
            .appendingPathComponent(model.id, isDirectory: true)
    }

    private func partialURL(for file: RemoteModel.File) -> URL {
        partialDir.appendingPathComponent(file.name)
    }

    private func partialSize(for file: RemoteModel.File) -> Int64 {
        let attributes = try? FileManager.default.attributesOfItem(atPath: partialURL(for: file).path(percentEncoded: false))
        return (attributes?[.size] as? NSNumber)?.int64Value ?? 0
    }

    private func withLock<T>(_ body: () -> T) -> T {
        lock.lock()
        defer { lock.unlock() }
        return body()
    }
}
