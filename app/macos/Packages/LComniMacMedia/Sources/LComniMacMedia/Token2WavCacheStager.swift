import Foundation

/// Stages a read-only `token2wav` directory configured for the 5-step Token2Wav prompt cache
/// under `~/Library/Caches/<bundle-id>/token2wav-5step/<size>-<mtime>/` without
/// mutating the user's model directory.
public enum Token2WavCacheStager {
    public static let fiveSteps = 5
    public static let directFiveStepFilename = "prompt_cache.5step.gguf"
    public static let activeCacheFilename = "prompt_cache.gguf"
    public static let archivePrefix = "t2w-token2wav-5step"
    public static let archiveSuffix = ".tar.gz"
    public static let supportedDirectoryNames = ["token2wav", "token2wav-gguf"]
    public static let requiredCompanionFiles = [
        "encoder.gguf",
        "flow_matching.gguf",
        "flow_extra.gguf",
        "causal_hift.gguf"
    ]

    public enum FiveStepSource: Sendable, Equatable {
        case directGGUF(URL)
        case tarArchive(URL)

        public var url: URL {
            switch self {
            case .directGGUF(let url), .tarArchive(let url): url
            }
        }
    }

    public enum StagingError: LocalizedError, Sendable, Equatable {
        case missingToken2WavDirectory
        case missingRequiredWeight(String)
        case missingFiveStepCache
        case invalidArchiveEntry(String)
        case archiveExtractionFailed(String)

        public var errorDescription: String? {
            switch self {
            case .missingToken2WavDirectory:
                MediaL10n.string("当前模型目录缺少 token2wav 语音权重目录，无法启用 5-step 模式。")
            case .missingRequiredWeight(let name):
                MediaL10n.string("当前模型目录缺少语音权重文件 \(name)，无法启用 5-step 模式。")
            case .missingFiveStepCache:
                MediaL10n.string("未在模型目录中找到 5-step 语音缓存文件，请切回 10-step 或先补齐缓存。")
            case .invalidArchiveEntry(let detail):
                MediaL10n.string("5-step 语音缓存压缩包内容无效（\(detail)）。")
            case .archiveExtractionFailed(let detail):
                MediaL10n.string("解压 5-step 语音缓存失败（\(detail)）。")
            }
        }
    }

    /// Returns `true` when `entry` is a safe relative tar member path (no leading `/`, no `..`, no NUL/newline/backslash).
    public static func isSafeTarPath(_ entry: String) -> Bool {
        guard !entry.isEmpty,
              !entry.hasPrefix("/"),
              !entry.hasPrefix("\\"),
              !entry.contains("\0"),
              !entry.contains("\n"),
              !entry.contains("\r"),
              !entry.contains("\\") else {
            return false
        }
        let components = entry.split(separator: "/", omittingEmptySubsequences: false)
        return !components.contains("..")
    }

    /// Returns `true` when `entry` is a safe tar member targeting `prompt_cache.5step.gguf`.
    public static func isSafeFiveStepCacheEntry(_ entry: String) -> Bool {
        guard isSafeTarPath(entry), !entry.hasSuffix("/") else { return false }
        let components = entry.split(separator: "/").filter { $0 != "." }
        return components.last == Substring(directFiveStepFilename)
    }

    /// Resolves the Token2Wav directory inside `modelDirectory`, preferring `token2wav/` over `token2wav-gguf/`.
    public static func resolveToken2WavDirectory(in modelDirectory: URL, fileManager: FileManager = .default) -> URL? {
        for name in supportedDirectoryNames {
            let candidate = modelDirectory.appendingPathComponent(name, isDirectory: true)
            var isDir: ObjCBool = false
            if fileManager.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue {
                return candidate
            }
        }
        return nil
    }

    /// Resolves the 5-step Token2Wav prompt-cache source inside `modelDirectory`, returning `nil` if
    /// no supported token2wav directory or required companion weight is present or no 5-step cache is found.
    public static func resolveSource(in modelDirectory: URL, fileManager: FileManager = .default) -> FiveStepSource? {
        guard let token2WavDir = resolveToken2WavDirectory(in: modelDirectory, fileManager: fileManager) else {
            return nil
        }
        for name in requiredCompanionFiles {
            guard fileManager.fileExists(atPath: token2WavDir.appendingPathComponent(name).path) else {
                return nil
            }
        }
        let direct = token2WavDir.appendingPathComponent(directFiveStepFilename)
        if let values = try? direct.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]),
           (values.isRegularFile == true || values.isSymbolicLink == true),
           fileManager.fileExists(atPath: direct.path) {
            let resolvedSize = (try? direct.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? values.fileSize ?? 0
            if resolvedSize > 0 {
                return .directGGUF(direct)
            }
        }
        guard let entries = try? fileManager.contentsOfDirectory(
            at: modelDirectory,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }
        let archives = entries
            .filter { url in
                let name = url.lastPathComponent
                guard name.hasPrefix(archivePrefix) && name.hasSuffix(archiveSuffix) else { return false }
                let resolved = url.resolvingSymlinksInPath()
                guard let values = try? resolved.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                      values.isRegularFile == true, let size = values.fileSize, size > 0 else {
                    return false
                }
                return true
            }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        if let latest = archives.last {
            return .tarArchive(latest)
        }
        return nil
    }

    public static func isAvailable(in modelDirectory: URL, fileManager: FileManager = .default) -> Bool {
        resolveSource(in: modelDirectory, fileManager: fileManager) != nil
    }

    /// Stages a cache directory containing symlinks to `token2wav/*` (excluding `prompt_cache.gguf`)
    /// plus the 5-step `prompt_cache.gguf` (symlinked from direct `.gguf` or atomically extracted from `.tar.gz`).
    /// Never modifies `modelDirectory`.
    public static func stageDirectory(
        for modelDirectory: URL,
        cacheRoot: URL? = nil,
        fileManager: FileManager = .default
    ) throws -> URL {
        guard let token2WavDir = resolveToken2WavDirectory(in: modelDirectory, fileManager: fileManager) else {
            throw StagingError.missingToken2WavDirectory
        }
        for name in requiredCompanionFiles {
            guard fileManager.fileExists(atPath: token2WavDir.appendingPathComponent(name).path) else {
                throw StagingError.missingRequiredWeight(name)
            }
        }
        guard let source = resolveSource(in: modelDirectory, fileManager: fileManager) else {
            throw StagingError.missingFiveStepCache
        }
        let resolvedSourceURL = source.url.resolvingSymlinksInPath()
        guard let values = try? resolvedSourceURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]),
              values.isRegularFile == true,
              let size = values.fileSize, size > 0 else {
            throw StagingError.missingFiveStepCache
        }
        let mtime = Int64((values.contentModificationDate?.timeIntervalSince1970 ?? 0).rounded())
        let bundleID = Bundle.main.bundleIdentifier ?? "com.tianchi.Comni"
        let root: URL
        if let cacheRoot {
            root = cacheRoot
        } else if let caches = fileManager.urls(for: .cachesDirectory, in: .userDomainMask).first {
            root = caches
                .appendingPathComponent(bundleID, isDirectory: true)
                .appendingPathComponent("token2wav-5step", isDirectory: true)
        } else {
            root = fileManager.temporaryDirectory
                .appendingPathComponent(bundleID, isDirectory: true)
                .appendingPathComponent("token2wav-5step", isDirectory: true)
        }
        let key = "\(size)-\(mtime)"
        let stageDir = root.appendingPathComponent(key, isDirectory: true)
        if isCompleteStagedDirectory(stageDir, matching: token2WavDir, fileManager: fileManager) {
            return stageDir
        }

        try fileManager.createDirectory(at: root, withIntermediateDirectories: true)
        let tmpDir = root.appendingPathComponent(".\(key)-\(UUID().uuidString).tmp", isDirectory: true)
        defer { try? fileManager.removeItem(at: tmpDir) }
        try fileManager.createDirectory(at: tmpDir, withIntermediateDirectories: true)

        let existingItems = try fileManager.contentsOfDirectory(at: token2WavDir, includingPropertiesForKeys: nil)
        for item in existingItems {
            let name = item.lastPathComponent
            if name == activeCacheFilename || name == directFiveStepFilename { continue }
            try fileManager.createSymbolicLink(
                at: tmpDir.appendingPathComponent(name),
                withDestinationURL: item.resolvingSymlinksInPath()
            )
        }

        let targetCache = tmpDir.appendingPathComponent(activeCacheFilename)
        switch source {
        case .directGGUF:
            try fileManager.createSymbolicLink(at: targetCache, withDestinationURL: resolvedSourceURL)
        case .tarArchive:
            try extractFiveStepCache(from: resolvedSourceURL, to: targetCache, fileManager: fileManager)
        }

        guard isCompleteStagedDirectory(tmpDir, matching: token2WavDir, fileManager: fileManager) else {
            throw StagingError.archiveExtractionFailed("incomplete_stage")
        }

        if fileManager.fileExists(atPath: stageDir.path) {
            if isCompleteStagedDirectory(stageDir, matching: token2WavDir, fileManager: fileManager) {
                return stageDir
            }
            try fileManager.removeItem(at: stageDir)
        }
        do {
            try fileManager.moveItem(at: tmpDir, to: stageDir)
        } catch {
            if isCompleteStagedDirectory(stageDir, matching: token2WavDir, fileManager: fileManager) {
                return stageDir
            }
            throw error
        }
        return stageDir
    }

    private static func isCompleteStagedDirectory(_ dir: URL, matching token2WavDir: URL, fileManager: FileManager) -> Bool {
        let cacheURL = dir.appendingPathComponent(activeCacheFilename)
        guard fileManager.fileExists(atPath: cacheURL.path),
              let cacheSize = try? cacheURL.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey]).fileSize,
              cacheSize > 0 else {
            return false
        }
        for name in requiredCompanionFiles {
            let linkURL = dir.appendingPathComponent(name)
            guard fileManager.fileExists(atPath: linkURL.path) else { return false }
            // Ensure cached symlinks still point to the requested model directory (not a stale relocated bundle).
            if linkURL.resolvingSymlinksInPath().standardizedFileURL
                != token2WavDir.appendingPathComponent(name).resolvingSymlinksInPath().standardizedFileURL {
                return false
            }
        }
        return true
    }

    private static func extractFiveStepCache(from archiveURL: URL, to targetCache: URL, fileManager: FileManager) throws {
        let listProc = Process()
        listProc.executableURL = URL(fileURLWithPath: "/usr/bin/tar")
        listProc.arguments = ["-tzf", archiveURL.path]
        let listOut = Pipe()
        let listErrURL = fileManager.temporaryDirectory
            .appendingPathComponent("lcomni-tar-\(UUID().uuidString).err")
        guard fileManager.createFile(atPath: listErrURL.path, contents: nil),
              let listErrHandle = try? FileHandle(forWritingTo: listErrURL) else {
            throw StagingError.archiveExtractionFailed("create_stderr_tmp_failed")
        }
        defer {
            try? listErrHandle.close()
            try? fileManager.removeItem(at: listErrURL)
        }
        listProc.standardOutput = listOut
        listProc.standardError = listErrHandle
        do {
            try listProc.run()
        } catch {
            throw StagingError.archiveExtractionFailed(error.localizedDescription)
        }
        let stdoutData = listOut.fileHandleForReading.readDataToEndOfFile()
        listProc.waitUntilExit()
        try? listErrHandle.close()
        let stderrData = (try? Data(contentsOf: listErrURL)) ?? Data()
        guard listProc.terminationStatus == 0 else {
            let msg = String(data: stderrData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "tar_list_failed"
            throw StagingError.archiveExtractionFailed(msg.isEmpty ? "exit \(listProc.terminationStatus)" : msg)
        }
        guard let listing = String(data: stdoutData, encoding: .utf8) else {
            throw StagingError.invalidArchiveEntry("non_utf8_listing")
        }
        let entries = listing.split(separator: "\n", omittingEmptySubsequences: true).map(String.init)
        var matches: [String] = []
        for entry in entries {
            guard isSafeTarPath(entry) else {
                throw StagingError.invalidArchiveEntry(entry)
            }
            if isSafeFiveStepCacheEntry(entry) {
                matches.append(entry)
            }
        }
        guard matches.count == 1, let chosen = matches.first else {
            throw StagingError.invalidArchiveEntry(matches.isEmpty ? "missing_\(directFiveStepFilename)" : "ambiguous_\(matches.count)")
        }

        let tmpFile = targetCache.deletingLastPathComponent().appendingPathComponent(".\(activeCacheFilename).\(UUID().uuidString).tmp")
        defer { try? fileManager.removeItem(at: tmpFile) }
        guard fileManager.createFile(atPath: tmpFile.path, contents: nil) else {
            throw StagingError.archiveExtractionFailed("create_tmp_failed")
        }
        let outHandle = try FileHandle(forWritingTo: tmpFile)
        defer { try? outHandle.close() }

        let extractProc = Process()
        extractProc.executableURL = URL(fileURLWithPath: "/usr/bin/tar")
        extractProc.arguments = ["-xOzf", archiveURL.path, "--", chosen]
        let extractErr = Pipe()
        extractProc.standardOutput = outHandle
        extractProc.standardError = extractErr
        do {
            try extractProc.run()
        } catch {
            throw StagingError.archiveExtractionFailed(error.localizedDescription)
        }
        let extractErrData = extractErr.fileHandleForReading.readDataToEndOfFile()
        extractProc.waitUntilExit()
        try outHandle.close()
        guard extractProc.terminationStatus == 0 else {
            let msg = String(data: extractErrData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "tar_extract_failed"
            throw StagingError.archiveExtractionFailed(msg.isEmpty ? "exit \(extractProc.terminationStatus)" : msg)
        }
        let extractedSize = (try? tmpFile.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        guard extractedSize > 0 else {
            throw StagingError.archiveExtractionFailed("empty_cache")
        }
        try fileManager.moveItem(at: tmpFile, to: targetCache)
    }
}
