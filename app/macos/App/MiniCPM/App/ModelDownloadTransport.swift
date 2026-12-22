import CryptoKit
import Foundation
import SidelampDuplexCore

// MARK: - Verified 3-Host Catalog

/// Host URL conventions matching `app/ios/LComni/Engine/ModelCatalog.swift`.
nonisolated enum ModelDownloadHostKind: Hashable, Sendable {
    /// `https://huggingface.co/<repo>/resolve/main/<file>`
    case official
    /// `https://hf-mirror.com/<repo>/resolve/main/<file>`
    case mirror
    /// `https://modelscope.cn/api/v1/models/zerg13/LComni/repo?Revision=master&FilePath=<folder>/<file>`
    case modelScope
}

nonisolated struct ModelDownloadHost: Hashable, Sendable {
    let base: String
    let kind: ModelDownloadHostKind

    func url(repo: String, folder: String?, file: String) -> URL? {
        switch kind {
        case .official, .mirror:
            return URL(string: "\(base)/\(repo)/resolve/main/\(file)")
        case .modelScope:
            // ModelScope nested files require `api/v1/.../repo?Revision=master&FilePath=`
            // (`resolve/master` returns 404 for subdirectory paths).
            let dir = folder ?? repo.split(separator: "/").last.map(String.init) ?? repo
            guard let encodedPath = "\(dir)/\(file)".addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) else {
                return nil
            }
            return URL(string: "\(base)/repo?Revision=master&FilePath=\(encodedPath)")
        }
    }
}

/// Official macOS managed-download catalog aligned with `app/ios/LComni/Engine/ModelCatalog.swift`
/// (GGUF + mmproj only; skips iOS CoreML `.aar` archives. O5 and OCR 1.0 remain local-folder imports).
nonisolated enum ModelDownloadCatalog {
    static let officialBase = "https://huggingface.co"
    static let mirrorBase = "https://hf-mirror.com"
    static let modelScopeBase = "https://modelscope.cn/api/v1/models/zerg13/LComni"

    static let defaultHosts: [ModelDownloadHost] = [
        ModelDownloadHost(base: officialBase, kind: .official),
        ModelDownloadHost(base: mirrorBase, kind: .mirror),
        ModelDownloadHost(base: modelScopeBase, kind: .modelScope),
    ]

    private struct Entry {
        let profileID: String
        let repo: String
        let modelScopeFolder: String?
        let files: [(path: String, bytes: Int64, sha256: String)]
    }

    private static let entries: [Entry] = [
        Entry(
            profileID: "minicpm-v-4.7-1b",
            repo: "openbmb/MiniCPM-V-4.7-1B-gguf",
            modelScopeFolder: "LCO-MiniCPM-V-4.7-1B-gguf",
            files: [
                (
                    path: "MiniCPM-V-4_7-1B-Q4_K_M.gguf",
                    bytes: 672_003_680,
                    sha256: "f18f594747e5317ab490cff9c06339c9cfb89acbe2f02ebc48a4e167bc23576d"
                ),
                (
                    path: "mmproj-model-f16.gguf",
                    bytes: 1_110_117_984,
                    sha256: "fb9cc047a3cdad5317fd8433a4aeda2d22f00f02ca4bd93b34ad84165b25a900"
                ),
            ]
        ),
        Entry(
            profileID: "minicpm5-15b-a2.5b",
            repo: "openbmb/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF",
            modelScopeFolder: "LCO-MiniCPM5-15B-A2.5B-gguf",
            files: [
                (
                    path: "MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf",
                    bytes: 6_819_610_624,
                    sha256: "eaf2ebe86871055a18785b2dc2ab57879db6da36bf6d01bf0a5742aef5870e17"
                ),
            ]
        ),
        Entry(
            profileID: "minicpm-v-4.7-35b-a3b",
            repo: "LComni/LCO-MiniCPM-V-4.7-35B-A3B-gguf",
            modelScopeFolder: nil,
            files: [
                (
                    path: "LCO-MiniCPM-V-4_7-35B-A3B-mix_q3gud_im.gguf",
                    bytes: 15_504_371_712,
                    sha256: "9ad86afa0e2191127ae527548c125b01960b1f10ef10b4de14352da3872a58ba"
                ),
                (
                    path: "mmproj-model-f16.gguf",
                    bytes: 1_119_575_840,
                    sha256: "bff3b688e14c300eca273092c37c50a0ddfcc2054e079af1a0480edeed5d20f1"
                ),
            ]
        ),
    ]

    static let manifests: [ModelDownloadManifest] = manifests(hosts: defaultHosts)

    static func manifests(hosts: [ModelDownloadHost]) -> [ModelDownloadManifest] {
        entries.map { entry in
            let files = entry.files.map { file in
                var seen = Set<String>()
                let urls = hosts.compactMap { host -> URL? in
                    guard let url = host.url(repo: entry.repo, folder: entry.modelScopeFolder, file: file.path),
                          seen.insert(url.absoluteString).inserted else {
                        return nil
                    }
                    return url
                }
                return ModelDownloadFile(
                    path: file.path,
                    bytes: file.bytes,
                    sha256: file.sha256,
                    urls: urls
                )
            }
            return ModelDownloadManifest(profileID: entry.profileID, files: files, sources: [])
        }
    }

    static func manifest(for profileID: String, hosts: [ModelDownloadHost] = defaultHosts) -> ModelDownloadManifest? {
        manifests(hosts: hosts).first { $0.profileID == profileID }
    }
}

// MARK: - HTTP Content-Range

/// Strict RFC 9110 `bytes <start>-<end>/<total>` parser (rejects `*`, negative values, and malformed ranges).
nonisolated struct HTTPContentRange: Equatable, Sendable {
    let start: Int64
    let end: Int64
    let total: Int64

    static func parse(_ rawHeader: String) -> HTTPContentRange? {
        let trimmed = rawHeader.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count > 6 else { return nil }
        let prefixEnd = trimmed.index(trimmed.startIndex, offsetBy: 6)
        guard trimmed[..<prefixEnd].lowercased() == "bytes " else { return nil }

        let body = trimmed[prefixEnd...].trimmingCharacters(in: .whitespaces)
        let slashParts = body.split(separator: "/", omittingEmptySubsequences: false)
        guard slashParts.count == 2 else { return nil }

        let rangePart = slashParts[0]
        let totalPart = slashParts[1]
        guard let total = parseNonNegativeDecimal(totalPart), total > 0 else { return nil }

        let dashParts = rangePart.split(separator: "-", omittingEmptySubsequences: false)
        guard dashParts.count == 2,
              let start = parseNonNegativeDecimal(dashParts[0]),
              let end = parseNonNegativeDecimal(dashParts[1]),
              start <= end,
              end < total else {
            return nil
        }

        return HTTPContentRange(start: start, end: end, total: total)
    }

    private static func parseNonNegativeDecimal(_ slice: Substring) -> Int64? {
        guard !slice.isEmpty, slice.allSatisfy({ $0.isASCII && $0.isNumber }) else { return nil }
        return Int64(slice)
    }
}

// MARK: - URLSession Transport

/// URLSession transport for managed downloads. Partial files live in `Models/.partial/<id>/` and swap
/// atomically into `Models/<id>/` once verified; both are excluded from Time Machine when created.
nonisolated final class URLSessionModelDownloadTransport: ModelDownloadTransport {
    private let modelsRoot: URL
    private let probeTimeout: TimeInterval
    private let session: URLSession
    private let ownsSession: Bool

    init(modelsRoot: URL, probeTimeout: TimeInterval = 15, session: URLSession? = nil) {
        self.modelsRoot = modelsRoot
        self.probeTimeout = probeTimeout
        if let session {
            self.session = session
            self.ownsSession = false
        } else {
            let configuration = URLSessionConfiguration.ephemeral
            configuration.httpCookieStorage = nil
            configuration.urlCache = nil
            configuration.waitsForConnectivity = false
            configuration.timeoutIntervalForRequest = 60
            self.session = URLSession(configuration: configuration)
            self.ownsSession = true
        }
    }

    deinit {
        if ownsSession {
            session.invalidateAndCancel()
        }
    }

    private var partialRoot: URL { modelsRoot.appendingPathComponent(".partial", isDirectory: true) }

    private func partialDirectory(for manifest: ModelDownloadManifest) -> URL {
        partialRoot.appendingPathComponent(manifest.profileID, isDirectory: true)
    }

    func partialBytes(for manifest: ModelDownloadManifest) async -> Int64 {
        let directory = partialDirectory(for: manifest)
        return manifest.files.reduce(0) { sum, file in
            guard let url = Self.resolve(file.path, in: directory) else { return sum }
            return sum + min(Self.fileSize(url), file.bytes)
        }
    }

    func availableDiskBytes() async -> Int64? {
        var probe = modelsRoot
        while !FileManager.default.fileExists(atPath: probe.path), probe.pathComponents.count > 1 {
            probe = probe.deletingLastPathComponent()
        }
        let values = try? probe.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage
    }

    func download(
        _ manifest: ModelDownloadManifest,
        progress: @escaping @Sendable (Int64) -> Void,
        record: @escaping @Sendable (NetworkTransferRecord) -> Void
    ) async throws {
        try Self.makeExcludedDirectory(modelsRoot)
        try Self.makeExcludedDirectory(partialRoot)
        try Self.makeExcludedDirectory(partialDirectory(for: manifest))

        guard !manifest.files.isEmpty else { return }

        let candidateMatrix = manifest.files.map { manifest.candidateURLs(for: $0) }
        let sourceCount = candidateMatrix.map(\.count).min() ?? 0
        guard sourceCount > 0 else {
            throw ModelDownloadTransportError.noSource
        }

        var remaining = Array(0..<sourceCount)
        var lastFailure: Error?

        while !remaining.isEmpty {
            try Task.checkCancellation()
            let (winner, failedProbes) = await raceProbes(
                sourceIndices: remaining,
                manifest: manifest,
                candidateMatrix: candidateMatrix,
                record: record
            )
            try Task.checkCancellation()

            remaining.removeAll { failedProbes.contains($0) }
            guard let selectedSource = winner else {
                break
            }
            remaining.removeAll { $0 == selectedSource }

            do {
                try await fetchAll(
                    sourceIndex: selectedSource,
                    manifest: manifest,
                    candidateMatrix: candidateMatrix,
                    progress: progress,
                    record: record
                )
                return
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                // Carry the bytes received so far to the next surviving source.
                lastFailure = error
            }
        }

        if let lastFailure {
            throw ModelDownloadTransportError.interrupted(lastFailure.localizedDescription)
        }
        throw ModelDownloadTransportError.noSource
    }

    @concurrent
    func verify(_ manifest: ModelDownloadManifest) async throws -> Bool {
        let directory = partialDirectory(for: manifest)
        for file in manifest.files {
            guard let url = Self.resolve(file.path, in: directory), Self.fileSize(url) == file.bytes else { return false }
            guard let expected = file.sha256?.lowercased() else { continue }
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            var hasher = SHA256()
            while let chunk = try handle.read(upToCount: 8 << 20), !chunk.isEmpty {
                try Task.checkCancellation()
                hasher.update(data: chunk)
            }
            let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
            guard digest == expected else { return false }
        }
        return true
    }

    func install(_ manifest: ModelDownloadManifest) async throws {
        let partial = partialDirectory(for: manifest)
        let destination = modelsRoot.appendingPathComponent(manifest.profileID, isDirectory: true)
        let fm = FileManager.default

        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: partial.path, isDirectory: &isDir), isDir.boolValue else {
            throw CocoaError(.fileNoSuchFile)
        }
        for file in manifest.files {
            guard let fileURL = Self.resolve(file.path, in: partial),
                  fm.fileExists(atPath: fileURL.path) else {
                throw CocoaError(.fileNoSuchFile)
            }
        }

        try Self.makeExcludedDirectory(modelsRoot)
        try Self.excludeFromBackup(partial)

        if fm.fileExists(atPath: destination.path) {
            // Atomic replacement on the same volume: if swap fails, the existing installed model stays intact.
            _ = try fm.replaceItemAt(
                destination,
                withItemAt: partial,
                backupItemName: nil,
                options: [.usingNewMetadataOnly]
            )
        } else {
            try fm.moveItem(at: partial, to: destination)
        }
        try Self.excludeFromBackup(destination)
    }

    func removePartial(_ manifest: ModelDownloadManifest) async {
        try? FileManager.default.removeItem(at: partialDirectory(for: manifest))
    }

    // MARK: Concurrent 1-Byte Probing & Fetching

    /// Races 1-byte `Range: bytes=0-0` probes across all candidate sources concurrently and returns the first
    /// source whose files all match the manifest lengths, cancelling slower probes immediately.
    private func raceProbes(
        sourceIndices: [Int],
        manifest: ModelDownloadManifest,
        candidateMatrix: [[URL]],
        record: @escaping @Sendable (NetworkTransferRecord) -> Void
    ) async -> (winner: Int?, failed: Set<Int>) {
        await withTaskGroup(of: (index: Int, qualified: Bool).self) { group in
            for sourceIndex in sourceIndices {
                let fileURLs = manifest.files.enumerated().map { ($0.element, candidateMatrix[$0.offset][sourceIndex]) }
                group.addTask { [self] in
                    let ok = await self.probeSource(fileURLs: fileURLs, record: record)
                    return (sourceIndex, ok)
                }
            }

            var failed = Set<Int>()
            for await result in group {
                if result.qualified {
                    group.cancelAll()
                    return (result.index, failed)
                }
                failed.insert(result.index)
            }
            return (nil, failed)
        }
    }

    /// Probes every file for one candidate source using `GET` + `Range: bytes=0-0` and cancelling immediately after
    /// response headers arrive, so servers ignoring `Range` with `200 OK` never stream body bytes.
    private func probeSource(
        fileURLs: [(file: ModelDownloadFile, url: URL)],
        record: @escaping @Sendable (NetworkTransferRecord) -> Void
    ) async -> Bool {
        for (file, url) in fileURLs {
            guard !Task.isCancelled else { return false }
            var request = URLRequest(url: url)
            request.httpMethod = "GET"
            request.timeoutInterval = probeTimeout
            if file.bytes > 0 {
                request.setValue("bytes=0-0", forHTTPHeaderField: "Range")
            }

            let probe = HeaderProbe()
            guard let http = await probe.run(request, on: session) else {
                return false
            }

            // `I7`: only a request that reached the source (it answered) is logged; a refused connection is not.
            record(NetworkTransferRecord(
                purpose: .sourceProbe,
                host: url.host() ?? url.absoluteString,
                file: file.path,
                bytes: 0
            ))

            guard Self.probeResponseMatches(http, expectedBytes: file.bytes) else {
                return false
            }
        }
        return true
    }

    private static func probeResponseMatches(_ http: HTTPURLResponse, expectedBytes: Int64) -> Bool {
        switch http.statusCode {
        case 206:
            guard expectedBytes > 0,
                  let rawRange = http.value(forHTTPHeaderField: "Content-Range"),
                  let range = HTTPContentRange.parse(rawRange) else {
                return false
            }
            return range.start == 0 && range.total == expectedBytes
        case 200:
            guard let length = explicitContentLength(http) else {
                return false
            }
            return length == expectedBytes
        default:
            return false
        }
    }

    private func fetchAll(
        sourceIndex: Int,
        manifest: ModelDownloadManifest,
        candidateMatrix: [[URL]],
        progress: @escaping @Sendable (Int64) -> Void,
        record: @escaping @Sendable (NetworkTransferRecord) -> Void
    ) async throws {
        let directory = partialDirectory(for: manifest)
        var completed: Int64 = 0
        for (fileIndex, file) in manifest.files.enumerated() {
            try Task.checkCancellation()
            let url = candidateMatrix[fileIndex][sourceIndex]
            guard let destination = Self.resolve(file.path, in: directory) else {
                throw ModelDownloadTransportError.interrupted(AppLS("清单中的文件路径无效。"))
            }
            try FileManager.default.createDirectory(
                at: destination.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            var existing = Self.fileSize(destination)
            if existing > file.bytes {
                try FileManager.default.removeItem(at: destination)
                existing = 0
            }
            if file.bytes == 0 {
                if !FileManager.default.fileExists(atPath: destination.path) {
                    FileManager.default.createFile(atPath: destination.path, contents: nil)
                }
            } else if existing < file.bytes {
                let baseline = completed
                let stream = FileStream(
                    destination: destination,
                    existing: existing,
                    expectedBytes: file.bytes
                ) { written in
                    progress(baseline + written)
                }
                var request = URLRequest(url: url)
                if existing > 0 {
                    request.setValue("bytes=\(existing)-", forHTTPHeaderField: "Range")
                }
                defer {
                    if stream.didRespond {
                        record(NetworkTransferRecord(
                            purpose: .modelDownload,
                            host: url.host() ?? url.absoluteString,
                            file: file.path,
                            bytes: stream.transferred
                        ))
                    }
                }
                try await stream.run(request, on: session)
                guard Self.fileSize(destination) == file.bytes else {
                    throw ModelDownloadTransportError.interrupted(AppLS("\(file.path) 长度与清单不一致。"))
                }
            }
            completed += file.bytes
            progress(completed)
        }
    }

    // MARK: Files & Headers

    fileprivate static func explicitContentLength(_ http: HTTPURLResponse) -> Int64? {
        if let raw = http.value(forHTTPHeaderField: "Content-Length")?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !raw.isEmpty,
           raw.allSatisfy({ $0.isASCII && $0.isNumber }),
           let parsed = Int64(raw) {
            return parsed
        }
        return http.expectedContentLength >= 0 ? http.expectedContentLength : nil
    }

    private static func resolve(_ relativePath: String, in directory: URL) -> URL? {
        let components = relativePath.split(separator: "/")
        guard !relativePath.hasPrefix("/"), !components.isEmpty,
              !components.contains(where: { $0 == ".." || $0 == "." }) else { return nil }
        return directory.appendingPathComponent(relativePath)
    }

    private static func fileSize(_ url: URL) -> Int64 {
        ((try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? NSNumber)?.int64Value ?? 0
    }

    private static func makeExcludedDirectory(_ url: URL) throws {
        guard !FileManager.default.fileExists(atPath: url.path) else { return }
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        try excludeFromBackup(url)
    }

    private static func excludeFromBackup(_ url: URL) throws {
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        var mutableURL = url
        try mutableURL.setResourceValues(values)
    }
}

// MARK: - Header-Only Range Probe

/// Executes a single `GET` probe and cancels immediately upon receiving response headers, guaranteeing
/// zero body bytes are streamed even when a server ignores `Range: bytes=0-0` and replies `200 OK`.
private nonisolated final class HeaderProbe: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var capturedResponse: HTTPURLResponse?
    private var cancelledByCaller = false
    private var continuation: CheckedContinuation<HTTPURLResponse?, Never>?

    func run(_ request: URLRequest, on session: URLSession) async -> HTTPURLResponse? {
        let task = session.dataTask(with: request)
        task.delegate = self
        return await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                let shouldResumeTask = lock.withLock { () -> Bool in
                    if cancelledByCaller {
                        return false
                    }
                    self.continuation = continuation
                    return true
                }
                if shouldResumeTask {
                    task.resume()
                } else {
                    continuation.resume(returning: nil)
                }
            }
        } onCancel: {
            let pending = self.lock.withLock { () -> CheckedContinuation<HTTPURLResponse?, Never>? in
                self.cancelledByCaller = true
                return nil
            }
            _ = pending
            task.cancel()
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        var redirected = request
        if let range = task.originalRequest?.value(forHTTPHeaderField: "Range"),
           redirected.value(forHTTPHeaderField: "Range") == nil {
            redirected.setValue(range, forHTTPHeaderField: "Range")
        }
        completionHandler(redirected)
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        lock.withLock {
            capturedResponse = response as? HTTPURLResponse
        }
        // Always cancel at headers so no payload is ever streamed during probing.
        completionHandler(.cancel)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let (continuation, response, callerCancelled): (CheckedContinuation<HTTPURLResponse?, Never>?, HTTPURLResponse?, Bool) = lock.withLock {
            defer { self.continuation = nil }
            return (self.continuation, self.capturedResponse, self.cancelledByCaller)
        }
        if callerCancelled {
            continuation?.resume(returning: nil)
        } else {
            continuation?.resume(returning: response)
        }
    }
}

// MARK: - Ranged File Stream

/// Streams one ranged GET into a file: verifies `206` `Content-Range` strictly before appending,
/// restarts the file cleanly on a length-valid `200`, and caps total bytes written to `expectedBytes`.
private nonisolated final class FileStream: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let destination: URL
    private let expectedBytes: Int64
    private let lock = NSLock()
    private var existing: Int64
    private var handle: FileHandle?
    private var _transferred: Int64 = 0
    private var failure: Error?
    private var cancelledByCaller = false
    private var continuation: CheckedContinuation<Void, Error>?
    private let onWritten: @Sendable (Int64) -> Void

    init(
        destination: URL,
        existing: Int64,
        expectedBytes: Int64,
        onWritten: @escaping @Sendable (Int64) -> Void
    ) {
        self.destination = destination
        self.existing = existing
        self.expectedBytes = expectedBytes
        self.onWritten = onWritten
    }

    private var _didRespond = false

    var transferred: Int64 { lock.withLock { _transferred } }
    /// The source answered, so the request counts as sent (`I7`).
    var didRespond: Bool { lock.withLock { _didRespond } }

    func run(_ request: URLRequest, on session: URLSession) async throws {
        let task = session.dataTask(with: request)
        task.delegate = self
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let shouldResumeTask = lock.withLock { () -> Bool in
                    if cancelledByCaller {
                        return false
                    }
                    self.continuation = continuation
                    return true
                }
                if shouldResumeTask {
                    task.resume()
                } else {
                    continuation.resume(throwing: CancellationError())
                }
            }
        } onCancel: {
            self.lock.withLock {
                self.cancelledByCaller = true
            }
            task.cancel()
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        var redirected = request
        if let range = task.originalRequest?.value(forHTTPHeaderField: "Range"),
           redirected.value(forHTTPHeaderField: "Range") == nil {
            redirected.setValue(range, forHTTPHeaderField: "Range")
        }
        completionHandler(redirected)
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse else {
            lock.withLock { failure = ModelDownloadTransportError.interrupted(AppLS("来源返回的响应无效。")) }
            completionHandler(.cancel)
            return
        }
        lock.withLock { _didRespond = true }
        do {
            let currentExisting = lock.withLock { existing }
            switch http.statusCode {
            case 206:
                guard let rawRange = http.value(forHTTPHeaderField: "Content-Range"),
                      let range = HTTPContentRange.parse(rawRange),
                      range.start == currentExisting,
                      range.total == expectedBytes,
                      range.end == expectedBytes - 1 else {
                    lock.withLock {
                        failure = ModelDownloadTransportError.interrupted(AppLS("来源返回的分段范围无效。"))
                    }
                    completionHandler(.cancel)
                    return
                }
                if let contentLength = URLSessionModelDownloadTransport.explicitContentLength(http),
                   contentLength != expectedBytes - currentExisting {
                    lock.withLock {
                        failure = ModelDownloadTransportError.interrupted(AppLS("来源返回的分段范围无效。"))
                    }
                    completionHandler(.cancel)
                    return
                }
            case 200:
                if let contentLength = URLSessionModelDownloadTransport.explicitContentLength(http),
                   contentLength != expectedBytes {
                    lock.withLock {
                        failure = ModelDownloadTransportError.interrupted(AppLS("来源返回的数据长度与清单不一致。"))
                    }
                    completionHandler(.cancel)
                    return
                }
                lock.withLock { existing = 0 }
                try? FileManager.default.removeItem(at: destination)
            default:
                lock.withLock {
                    failure = ModelDownloadTransportError.interrupted(AppLS("来源返回状态 \(http.statusCode)。"))
                }
                completionHandler(.cancel)
                return
            }

            if !FileManager.default.fileExists(atPath: destination.path) {
                FileManager.default.createFile(atPath: destination.path, contents: nil)
            }
            let handle = try FileHandle(forWritingTo: destination)
            let seekOffset = lock.withLock { existing }
            try handle.seek(toOffset: UInt64(seekOffset))
            lock.withLock { self.handle = handle }
            completionHandler(.allow)
        } catch {
            lock.withLock { failure = error }
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        let written: Int64? = lock.withLock {
            guard let handle else { return nil }
            let nextTotal = existing + _transferred + Int64(data.count)
            guard nextTotal <= expectedBytes else {
                failure = ModelDownloadTransportError.interrupted(AppLS("来源返回的数据超过清单长度。"))
                return nil
            }
            do {
                try handle.write(contentsOf: data)
                _transferred += Int64(data.count)
                return existing + _transferred
            } catch {
                failure = error
                return nil
            }
        }
        if let written {
            onWritten(written)
        } else {
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let (continuation, failure, callerCancelled): (CheckedContinuation<Void, Error>?, Error?, Bool) = lock.withLock {
            try? handle?.close()
            handle = nil
            defer { self.continuation = nil }
            return (self.continuation, self.failure, self.cancelledByCaller)
        }
        if let failure {
            continuation?.resume(throwing: failure)
        } else if callerCancelled {
            continuation?.resume(throwing: CancellationError())
        } else if let error = error as? URLError, error.code == .cancelled {
            continuation?.resume(throwing: CancellationError())
        } else if let error {
            continuation?.resume(throwing: error)
        } else {
            continuation?.resume()
        }
    }
}
