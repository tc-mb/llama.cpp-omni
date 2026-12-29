import AppleArchive
import CryptoKit
import Foundation
import LComniCore
import Network
import System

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
    /// A failure that the user may retry. Kept separate from `done`, which means "this handle is
    /// spent": a failed download used to be `done`, so the retry the banner offers was accepted and
    /// then refused by `resume`'s `!done` guard, and the button did nothing at all.
    private var failed = false
    /// Consecutive verification failures for this handle. The first one leaves the bytes alone:
    /// re-verifying is seconds, and a stale hash in the catalog must not cost another 6.8 GB
    /// download. The second one drops them, so genuinely corrupt bytes are refetched instead of
    /// being verified forever.
    private var badFiles = 0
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
            guard !done, paused || failed else { return false }
            paused = false
            failed = false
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
        } catch let bad as BadFile {
            trace("download bad file: \(bad.reason)")
            let repeatOffence: Bool = withLock {
                failed = true
                work = nil
                badFiles += 1
                guard badFiles > 1 else { return false }
                badFiles = 0
                return true
            }
            if repeatOffence {
                // Verified twice and still wrong: the bytes on disk are the problem, not the hash.
                try? FileManager.default.removeItem(at: partialDir)
                trace("dropped the partial file; the next attempt downloads")
            }
            report(.badFile, force: true)
        } catch {
            trace("download failed: \(error)")
            withLock {
                failed = true
                work = nil
            }
            report(.failed, force: true)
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
        if existing > file.bytes {
            // Longer than the model can only be a leftover from a different build. A file of exactly
            // the right length is left alone: the common case for "downloaded, then killed before it
            // could be installed" is a complete file, and deleting it there is what made a finished
            // download start over from zero. Verification decides what happens to it.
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
                    // Headers only. `data(for:)` returns once it has read the *whole* body, and a host
                    // that ignores `Range` answers a one-byte request with every byte of the model —
                    // measured at 543 MB resident for a 256 MB file, before a byte was refused. This
                    // returns as soon as the headers arrive, never iterates the body, and the task is
                    // torn down when the sequence goes out of scope (or when `cancelAll` runs).
                    guard let (_, response) = try? await session.bytes(for: request),
                          let http = response as? HTTPURLResponse,
                          http.statusCode == 200 || http.statusCode == 206 else { return nil }
                    // A host that cannot state the size cannot be trusted to serve the file, and one
                    // that states a different size is serving something else.
                    let total = Self.contentRange(http)?.total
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
        } else if http.statusCode == 206 {
            // The bytes are appended at `offset`, so a range that does not start there would splice
            // two different parts of the file together and only surface as a checksum failure after
            // the whole download. A different total means the host is serving something else.
            guard let range = Self.contentRange(http), range.start == existing, range.total == expected else {
                throw EngineError.network
            }
        } else if http.statusCode != 200 {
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

    /// `Content-Range: bytes <start>-<end>/<total>`, which both the probe and the body read.
    private static func contentRange(_ http: HTTPURLResponse) -> (start: Int64, total: Int64)? {
        guard let raw = http.value(forHTTPHeaderField: "Content-Range"),
              raw.hasPrefix("bytes "),
              let span = raw.split(separator: " ").last else { return nil }
        let parts = span.split(separator: "/")
        guard parts.count == 2,
              let total = Int64(parts[1]),
              let start = Int64(parts[0].split(separator: "-").first ?? "") else { return nil }
        return (start, total)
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
            // The encoder ships as an AppleArchive rather than a GGUF, so the magic differs. The
            // checksum below is what actually proves the bytes, and it applies to both.
            if file != model.encoderFile {
                guard head == Data("GGUF".utf8) else {
                    throw BadFile("\(file.name): not a GGUF file")
                }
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
            if file == model.encoderFile {
                // Unpacked, not moved: `MLModel` needs a directory named `.mlmodelc`, and the
                // archive stores its contents flat. A failure here is not fatal — the tower falls
                // back to the ggml graph — so it is logged rather than thrown, and the archive is
                // removed either way so a retry does not think it already succeeded.
                do {
                    try Self.unpackEncoder(from: partialURL(for: file), into: finalDir)
                } catch {
                    trace("encoder not installed: \(error)")
                }
                try? FileManager.default.removeItem(at: partialURL(for: file))
                continue
            }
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
    ///
    /// The reads run inside an explicit autorelease pool. `FileHandle.read` returns an autoreleased
    /// `Data`, and without a pool of its own every chunk stays alive until the surrounding task ends:
    /// hashing then grows the process by the size of the file, byte for byte. Measured on a 1 GB
    /// file, this loop peaked at 1034 MB; with the pool around it, 9 MB. For a 6.8 GB model that is
    /// the difference between installing it and being killed by iOS the moment it finishes.
    private func hash(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let finished = try autoreleasepool { () -> Bool in
                guard let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty else { return true }
                hasher.update(data: chunk)
                return false
            }
            if finished { break }
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private struct BadFile: Error {
        let reason: String
        init(_ reason: String) { self.reason = reason }
    }

    /// The store only looks for `model.gguf` and `mmproj.gguf`, so the Hub file names are not kept.
    /// Unpacks the downloaded encoder into `<modelDir>/<name>.mlmodelc`.
    ///
    /// `aa archive -d <dir>` stores the *contents* of a directory, so extracting into a fresh folder
    /// reproduces the `.mlmodelc` tree but the folder itself has to be created and named first —
    /// that is what `MLModel` keys on. Verified end to end on a Mac and an iPad: 8 entries in 0.7 s,
    /// byte-identical to the source.
    private static func unpackEncoder(from archive: URL, into modelDir: URL) throws {
        let name = LlamaEngine.coremlFileName
        let target = modelDir.appendingPathComponent(name, isDirectory: true)
        try? FileManager.default.removeItem(at: target)
        try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)

        let read = try ArchiveByteStream.withFileStream(
            path: FilePath(archive.path(percentEncoded: false)),
            mode: .readOnly, options: [], permissions: FilePermissions(rawValue: 0o644)
        ) { compressed in
            try ArchiveByteStream.withDecompressionStream(readingFrom: compressed) { decompressed in
                try ArchiveStream.withDecodeStream(readingFrom: decompressed) { decoded in
                    try ArchiveStream.withExtractStream(
                        extractingTo: FilePath(target.path(percentEncoded: false)),
                        flags: [.ignoreOperationNotPermitted]
                    ) { extracted in
                        try ArchiveStream.process(readingFrom: decoded, writingTo: extracted)
                    }
                }
            }
        }
        guard read > 0 else { throw EngineError.network }
    }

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
