import Foundation
import Observation

struct SavedModelDirectoryInfo: Sendable, Equatable {
    let folderName: String
    let modelFilename: String
}

struct SavedSpecialistModelInfo: Identifiable, Codable, Sendable, Equatable {
    let profileID: String
    let folderName: String
    let modelFilename: String
    let mmprojFilename: String?
    let bookmarkData: Data
    let isSingleFile: Bool

    var id: String { profileID }
}

enum SavedModelDirectoryError: LocalizedError {
    case missingSavedDirectory
    case staleBookmark

    var errorDescription: String? {
        switch self {
        case .missingSavedDirectory: AppLS("尚未保存上次使用的模型目录，请重新选择模型文件夹。")
        case .staleBookmark: AppLS("上次保存的模型目录权限已失效，请重新选择模型文件夹。")
        }
    }
}

/// Persists bookmarks for validated local Omni and specialist model folders (A3).
/// Non-sandbox Hardened Runtime builds store plain bookmarks (with fallback resolution for legacy
/// security-scoped bookmarks), while sandboxed builds retain read-only app-scope bookmarks.
@MainActor
@Observable
final class SavedModelDirectoryStore {
    private enum Keys {
        static let bookmark = "sidelamp.savedModelDirectory.bookmark"
        static let folderName = "sidelamp.savedModelDirectory.folderName"
        static let modelFilename = "sidelamp.savedModelDirectory.modelFilename"
        static let specialists = "sidelamp.savedSpecialistModels"
    }

    private static var isAppSandboxed: Bool {
        ProcessInfo.processInfo.environment["APP_SANDBOX_CONTAINER_ID"] != nil
    }

    private let defaults: UserDefaults?
    private(set) var savedInfo: SavedModelDirectoryInfo?
    var savedO5: SavedModelDirectoryInfo? {
        guard let savedInfo, OmniDuplexAdapter.isOmniFilename(savedInfo.modelFilename) else { return nil }
        return savedInfo
    }
    private(set) var savedSpecialists: [String: SavedSpecialistModelInfo] = [:]
    private(set) var associationRevision: UInt64 = 0

    init(defaults: UserDefaults? = .standard) {
        self.defaults = defaults
        if defaults?.data(forKey: Keys.bookmark) != nil,
           let folder = defaults?.string(forKey: Keys.folderName),
           let filename = defaults?.string(forKey: Keys.modelFilename) {
            savedInfo = SavedModelDirectoryInfo(folderName: folder, modelFilename: filename)
        }
        if let data = defaults?.data(forKey: Keys.specialists),
           let decoded = try? JSONDecoder().decode([String: SavedSpecialistModelInfo].self, from: data) {
            savedSpecialists = decoded
        }
    }

    func createBookmarkData(for directoryURL: URL) throws -> Data {
        if Self.isAppSandboxed {
            do {
                return try directoryURL.bookmarkData(
                    options: [.withSecurityScope, .securityScopeAllowOnlyReadAccess],
                    includingResourceValuesForKeys: nil,
                    relativeTo: nil
                )
            } catch {
                // Fall back to a plain bookmark if security-scoped creation is unavailable.
            }
        }
        return try directoryURL.bookmarkData(options: [], includingResourceValuesForKeys: nil, relativeTo: nil)
    }

    func save(bookmarkData: Data, directoryURL: URL, modelFilename: String) {
        let folderName = directoryURL.lastPathComponent
        defaults?.set(bookmarkData, forKey: Keys.bookmark)
        defaults?.set(folderName, forKey: Keys.folderName)
        defaults?.set(modelFilename, forKey: Keys.modelFilename)
        savedInfo = SavedModelDirectoryInfo(folderName: folderName, modelFilename: modelFilename)
        associationRevision &+= 1
    }

    func resolveDirectoryURL() throws -> URL {
        guard let data = defaults?.data(forKey: Keys.bookmark) else {
            throw SavedModelDirectoryError.missingSavedDirectory
        }
        var stale = false
        let url: URL
        do {
            url = try resolve(data, stale: &stale)
        } catch {
            clear()
            throw SavedModelDirectoryError.staleBookmark
        }
        let startedScope = url.startAccessingSecurityScopedResource()
        if Self.isAppSandboxed {
            guard startedScope else {
                clear()
                throw SavedModelDirectoryError.staleBookmark
            }
        } else {
            let isReadableDirectory = (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
                && FileManager.default.isReadableFile(atPath: url.path)
            guard isReadableDirectory else {
                if startedScope { url.stopAccessingSecurityScopedResource() }
                clear()
                throw SavedModelDirectoryError.staleBookmark
            }
        }
        if stale, let filename = savedInfo?.modelFilename, let refreshed = try? createBookmarkData(for: url) {
            save(bookmarkData: refreshed, directoryURL: url, modelFilename: filename)
        }
        return url
    }

    /// Inventory failures must not refresh or clear the saved import association.
    func inventoryDirectoryURL() throws -> URL {
        guard let data = defaults?.data(forKey: Keys.bookmark) else { throw SavedModelDirectoryError.missingSavedDirectory }
        var stale = false
        let url = try resolve(data, stale: &stale)
        guard !stale else { throw SavedModelDirectoryError.staleBookmark }
        return url
    }

    private func resolve(_ data: Data, stale: inout Bool) throws -> URL {
        let primaryOptions: URL.BookmarkResolutionOptions = Self.isAppSandboxed
            ? [.withSecurityScope, .withoutUI, .withoutMounting]
            : [.withoutUI, .withoutMounting]
        let fallbackOptions: URL.BookmarkResolutionOptions = Self.isAppSandboxed
            ? [.withoutUI, .withoutMounting]
            : [.withSecurityScope, .withoutUI, .withoutMounting]
        do {
            return try URL(resolvingBookmarkData: data, options: primaryOptions,
                           relativeTo: nil, bookmarkDataIsStale: &stale)
        } catch {
            return try URL(resolvingBookmarkData: data, options: fallbackOptions,
                           relativeTo: nil, bookmarkDataIsStale: &stale)
        }
    }

    func clear() {
        defaults?.removeObject(forKey: Keys.bookmark)
        defaults?.removeObject(forKey: Keys.folderName)
        defaults?.removeObject(forKey: Keys.modelFilename)
        savedInfo = nil
        associationRevision &+= 1
    }

    func saveSpecialist(
        profileID: String,
        bookmarkData: Data,
        sourceURL: URL,
        modelFilename: String,
        mmprojFilename: String?,
        isSingleFile: Bool
    ) {
        let info = SavedSpecialistModelInfo(
            profileID: profileID,
            folderName: sourceURL.lastPathComponent,
            modelFilename: modelFilename,
            mmprojFilename: mmprojFilename,
            bookmarkData: bookmarkData,
            isSingleFile: isSingleFile
        )
        savedSpecialists[profileID] = info
        persistSpecialists()
        associationRevision &+= 1
    }

    /// Non-destructive read-only lookup for weight probing and auto-routing (`weightResolver`).
    /// Never clears or mutates saved bookmarks on transient failures (e.g. unmounted external drive)
    /// and always balances security-scoped resource access.
    func peekSpecialistLocation(for profileID: String) -> LlamaTurnBasedAdapter.SpecialistWeightLocation? {
        try? resolveSpecialistLocation(for: profileID, clearOnFailure: false, refreshStaleBookmark: false)
    }

    func resolveSpecialistLocation(
        for profileID: String,
        clearOnFailure: Bool = true,
        refreshStaleBookmark: Bool = true
    ) throws -> LlamaTurnBasedAdapter.SpecialistWeightLocation {
        guard let info = savedSpecialists[profileID] else {
            throw SavedModelDirectoryError.missingSavedDirectory
        }
        var stale = false
        let url: URL
        do {
            url = try resolve(info.bookmarkData, stale: &stale)
        } catch {
            if clearOnFailure { clearSpecialist(profileID: profileID) }
            throw SavedModelDirectoryError.staleBookmark
        }
        let startedScope = url.startAccessingSecurityScopedResource()
        defer {
            if startedScope { url.stopAccessingSecurityScopedResource() }
        }
        if Self.isAppSandboxed {
            guard startedScope else {
                if clearOnFailure { clearSpecialist(profileID: profileID) }
                throw SavedModelDirectoryError.staleBookmark
            }
        }

        let fm = FileManager.default
        let modelURL: URL
        let mmprojURL: URL?
        if info.isSingleFile {
            modelURL = url.standardizedFileURL
            mmprojURL = info.mmprojFilename.map { url.deletingLastPathComponent().appendingPathComponent($0).standardizedFileURL }
        } else {
            modelURL = url.appendingPathComponent(info.modelFilename).standardizedFileURL
            mmprojURL = info.mmprojFilename.map { url.appendingPathComponent($0).standardizedFileURL }
        }

        let modelReadable = fm.isReadableFile(atPath: modelURL.path)
        let mmprojReadable = mmprojURL.map { fm.isReadableFile(atPath: $0.path) } ?? true
        guard modelReadable && mmprojReadable else {
            if clearOnFailure { clearSpecialist(profileID: profileID) }
            throw SavedModelDirectoryError.staleBookmark
        }

        if stale && refreshStaleBookmark, let refreshed = try? createBookmarkData(for: url) {
            saveSpecialist(
                profileID: profileID,
                bookmarkData: refreshed,
                sourceURL: url,
                modelFilename: info.modelFilename,
                mmprojFilename: info.mmprojFilename,
                isSingleFile: info.isSingleFile
            )
        }
        return LlamaTurnBasedAdapter.SpecialistWeightLocation(modelURL: modelURL, mmprojURL: mmprojURL)
    }

    func clearSpecialist(profileID: String) {
        guard savedSpecialists.removeValue(forKey: profileID) != nil else { return }
        persistSpecialists()
        associationRevision &+= 1
    }

    func clearAll() {
        defaults?.removeObject(forKey: Keys.bookmark)
        defaults?.removeObject(forKey: Keys.folderName)
        defaults?.removeObject(forKey: Keys.modelFilename)
        defaults?.removeObject(forKey: Keys.specialists)
        savedInfo = nil
        savedSpecialists.removeAll()
        associationRevision &+= 1
    }

    private func persistSpecialists() {
        if savedSpecialists.isEmpty {
            defaults?.removeObject(forKey: Keys.specialists)
        } else if let data = try? JSONEncoder().encode(savedSpecialists) {
            defaults?.set(data, forKey: Keys.specialists)
        }
    }
}
