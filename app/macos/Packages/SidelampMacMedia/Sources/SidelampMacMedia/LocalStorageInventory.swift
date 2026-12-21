import Darwin
import Foundation
import SidelampDuplexCore

public struct ManagedModelDiskItem: Identifiable, Equatable, Sendable {
    public var id: String { folderName }
    public let folderName: String
    public let byteCount: UInt64
}

public struct ConversationDiskItem: Identifiable, Equatable, Sendable {
    public let id: UUID
    public let byteCount: UInt64
}

public struct StorageUsageSnapshot: Equatable, Sendable {
    public static let empty = Self(totalBytes: 0, managedModelsBytes: 0, conversationsBytes: 0, otherCacheBytes: 0,
                                   managedModels: [], conversations: [], externalModelDirectoryBytes: nil,
                                   unreferencedLegacyRecordingsBytes: 0)
    /// Logical bytes of regular files in the app-managed locations. Excludes external imports.
    public let totalBytes: UInt64
    public let managedModelsBytes: UInt64
    public let conversationsBytes: UInt64
    public let otherCacheBytes: UInt64
    public let managedModels: [ManagedModelDiskItem]
    public let conversations: [ConversationDiskItem]
    public let externalModelDirectoryBytes: UInt64?
    public let unreferencedLegacyRecordingsBytes: UInt64
}

public enum LocalStorageInventory {
    public enum CleanupError: LocalizedError {
        case unreadableConversationMetadata

        public var errorDescription: String? {
            MediaL10n.string("部分对话资料不可读取，无法确认哪些旧录音仍被引用，因此未删除任何文件。")
        }
    }

    /// A local filesystem snapshot. Does not follow symbolic links or count directory metadata.
    @concurrent
    public static func snapshot(in baseDirectory: URL, externalModelDirectory: URL? = nil) async throws -> StorageUsageSnapshot {
        guard baseDirectory.isFileURL, externalModelDirectory?.isFileURL != false else { throw RecordingStorageError.invalidFilename }
        let manager = FileManager.default
        if let rootType = try attributes(of: baseDirectory, manager: manager)?[.type] as? FileAttributeType,
           rootType != .typeDirectory { throw RecordingStorageError.invalidFilename }
        let (modelsBytes, models) = try scanModels(in: baseDirectory.appendingPathComponent("Models"), manager: manager)
        let (conversationBytes, conversations, orphanBytes) = try scanConversations(in: baseDirectory, manager: manager)
        let cacheBytes = try treeBytes(at: baseDirectory.appendingPathComponent("VoiceCache"), manager: manager)
        // Existing installs also keep selected reference voices under Voices/.
        let voicesBytes = try treeBytes(at: baseDirectory.appendingPathComponent("Voices"), manager: manager)
        let otherBytes = cacheBytes + voicesBytes
        let external = try externalModelDirectory.map { try externalBytes(at: $0, manager: manager) }
        return StorageUsageSnapshot(totalBytes: modelsBytes + conversationBytes + otherBytes, managedModelsBytes: modelsBytes,
                                    conversationsBytes: conversationBytes, otherCacheBytes: otherBytes, managedModels: models,
                                    conversations: conversations, externalModelDirectoryBytes: external,
                                    unreferencedLegacyRecordingsBytes: orphanBytes)
    }

    /// Recheck references at confirmation, serialized with App changes to conversations and pending undo.
    @MainActor
    public static func deleteUnreferencedLegacyRecordings(in baseDirectory: URL, retaining retained: [DualTrackRecordingRef]) throws {
        guard baseDirectory.isFileURL else { throw RecordingStorageError.invalidFilename }
        let manager = FileManager.default
        let recordings = baseDirectory.appendingPathComponent("Recordings")
        let conversations = baseDirectory.appendingPathComponent("Conversations")
        try validateDirectoryIfPresent(baseDirectory, manager: manager)
        try validateDirectoryIfPresent(conversations, manager: manager)
        try validateDirectoryIfPresent(recordings, manager: manager)
        guard try isDirectory(recordings, manager: manager) else { return }
        let directory = try LocalMediaDirectory(recordings)
        let references = try conversationReferences(in: children(of: conversations, manager: manager))
        guard !references.unreadable else { throw CleanupError.unreadableConversationMetadata }
        let protected = try legacyIdentities(for: references.byID.values.flatMap { $0 } + retained, in: directory)
        for url in try children(of: recordings, manager: manager) {
            let name = url.lastPathComponent
            guard isLegacyTrack(name), (try? DualTrackRecorder.validateRelativeFilename(name)) != nil,
                  let info = try directory.regularFileStat(name), !protected.contains(FileIdentity(info)) else { continue }
            try directory.unlinkFile(name)
        }
    }

    @concurrent
    public static func estimateExternalDirectoryBytes(at directory: URL) async throws -> UInt64 {
        try externalBytes(at: directory, manager: .default)
    }

    private static func externalBytes(at url: URL, manager: FileManager) throws -> UInt64 {
        guard url.isFileURL else { throw RecordingStorageError.invalidFilename }
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        guard try isDirectory(url, manager: manager) else { throw RecordingStorageError.invalidFilename }
        return try treeBytes(at: url, manager: manager)
    }

    /// Only a direct, real directory under the caller's configured managed Models root is eligible.
    public static func deleteManagedModel(folderName: String, in modelsDirectory: URL) throws {
        try DualTrackRecorder.validateRelativeFilename(folderName)
        let manager = FileManager.default
        guard modelsDirectory.isFileURL, try isDirectory(modelsDirectory, manager: manager) else {
            throw RecordingStorageError.invalidFilename
        }
        let root = modelsDirectory.resolvingSymlinksInPath().standardizedFileURL
        let child = root.appendingPathComponent(folderName, isDirectory: true)
        guard try isDirectory(child, manager: manager), child.resolvingSymlinksInPath().path == child.path,
              child.deletingLastPathComponent().path == root.path else { throw RecordingStorageError.invalidFilename }
        try manager.removeItem(at: child)
    }

    private static func scanModels(in root: URL, manager: FileManager) throws -> (UInt64, [ManagedModelDiskItem]) {
        var rows: [ManagedModelDiskItem] = []
        var total: UInt64 = 0
        for child in try children(of: root, manager: manager) {
            let bytes = try treeBytes(at: child, manager: manager)
            total += bytes
            if try isDirectory(child, manager: manager), (try? DualTrackRecorder.validateRelativeFilename(child.lastPathComponent)) != nil {
                rows.append(ManagedModelDiskItem(folderName: child.lastPathComponent, byteCount: bytes))
            }
        }
        return (total, rows.sorted { $0.byteCount == $1.byteCount ? $0.folderName < $1.folderName : $0.byteCount > $1.byteCount })
    }

    private static func scanConversations(in base: URL, manager: FileManager) throws -> (UInt64, [ConversationDiskItem], UInt64) {
        let root = base.appendingPathComponent("Conversations")
        let legacy = base.appendingPathComponent("Recordings")
        try validateDirectoryIfPresent(root, manager: manager)
        try validateDirectoryIfPresent(legacy, manager: manager)
        let entries = try children(of: root, manager: manager)
        var byID: [UUID: UInt64] = [:]
        var total: UInt64 = 0
        for child in entries {
            let bytes = try treeBytes(at: child, manager: manager)
            total += bytes
            switch try attributes(of: child, manager: manager)?[.type] as? FileAttributeType {
            case .typeDirectory:
                if let id = UUID(uuidString: child.lastPathComponent) { byID[id, default: 0] += bytes }
            case .typeRegular where child.pathExtension == "json":
                if let id = UUID(uuidString: child.deletingPathExtension().lastPathComponent) { byID[id, default: 0] += bytes }
            default: break
            }
        }
        var orphanBytes: UInt64 = 0
        if try isDirectory(legacy, manager: manager) {
            let directory = try LocalMediaDirectory(legacy)
            let references = try conversationReferences(in: entries).byID
            var owner: [FileIdentity: UUID] = [:]
            // A track shared by multiple documents is charged once, to a stable owner.
            for id in references.keys.sorted(by: { $0.uuidString < $1.uuidString }) {
                for identity in try legacyIdentities(for: references[id] ?? [], in: directory) where owner[identity] == nil {
                    owner[identity] = id
                }
            }
            var billed: Set<FileIdentity> = []
            var orphanIdentities: Set<FileIdentity> = []
            for url in try children(of: legacy, manager: manager) {
                try Task.checkCancellation()
                let name = url.lastPathComponent
                guard (try? DualTrackRecorder.validateRelativeFilename(name)) != nil,
                      let info = try directory.regularFileStat(name) else {
                    total += try treeBytes(at: url, manager: manager)
                    continue
                }
                let identity = FileIdentity(info)
                let bytes = UInt64(info.st_size)
                if billed.insert(identity).inserted {
                    total += bytes
                    if let id = owner[identity] { byID[id, default: 0] += bytes }
                }
                if owner[identity] == nil, isLegacyTrack(name), orphanIdentities.insert(identity).inserted {
                    orphanBytes += bytes
                }
            }
        }
        var rows: [ConversationDiskItem] = byID.map { ConversationDiskItem(id: $0.key, byteCount: $0.value) }
        rows.sort { lhs, rhs in
            if lhs.byteCount != rhs.byteCount { return lhs.byteCount > rhs.byteCount }
            return lhs.id.uuidString < rhs.id.uuidString
        }
        return (total, rows, orphanBytes)
    }

    private struct FileIdentity: Hashable {
        let device: dev_t
        let inode: ino_t

        init(_ info: stat) { device = info.st_dev; inode = info.st_ino }
    }

    private static func isLegacyTrack(_ name: String) -> Bool { name.lowercased().hasSuffix(".pcm") }

    private static func legacyIdentities(for refs: [DualTrackRecordingRef], in directory: LocalMediaDirectory) throws -> Set<FileIdentity> {
        let names = Set(refs.filter { $0.conversationID == nil }.flatMap {
            [$0.userTrackFilename, $0.modelTrackFilename, DualTrackRecorder.systemTrackName($0.id, inWorkspace: false)]
        })
        return Set(try names.compactMap { name in
            guard (try? DualTrackRecorder.validateRelativeFilename(name)) != nil else { return nil }
            return try directory.regularFileStat(name).map(FileIdentity.init)
        })
    }

    private static func conversationReferences(in entries: [URL]) throws -> (byID: [UUID: [DualTrackRecordingRef]], unreadable: Bool) {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var refs: [UUID: [DualTrackRecordingRef]] = [:]
        var unreadable = false

        func decode<T: Decodable>(_ type: T.Type, at url: URL) throws -> T? {
            let directory = try LocalMediaDirectory(url.deletingLastPathComponent())
            do {
                let file = try directory.openRegular(url.lastPathComponent).handle
                return try decoder.decode(type, from: file.readToEnd() ?? Data())
            } catch let error as POSIXError where error.code == .ENOENT { return nil }
        }

        for entry in entries {
            try Task.checkCancellation()
            let name = entry.lastPathComponent
            do {
                if name.lowercased() == "index.json" {
                    // The legacy index can be the only remaining copy of a recording reference.
                    for summary in try decode([ConversationSummary].self, at: entry) ?? [] {
                        if let rec = summary.lastRecording { refs[summary.id, default: []].append(rec) }
                    }
                } else {
                    let flat = entry.pathExtension == "json"
                    let stem = flat ? entry.deletingPathExtension().lastPathComponent : name
                    guard let id = UUID(uuidString: stem),
                          let doc = try decode(ConversationDocument.self, at: flat ? entry : entry.appendingPathComponent("conversation.json")) else { continue }
                    guard doc.id == id else { unreadable = true; continue }
                    refs[id, default: []] += doc.recordings
                    refs[id, default: []] += doc.timeline.compactMap {
                        if case .liveSessionCard(let ref) = $0 { return ref }
                        return nil
                    }
                }
            } catch {
                // Inventory can still show sizes. Cleanup must not turn uncertainty into deletion.
                unreadable = true
            }
        }
        return (refs, unreadable)
    }

    private static func validateDirectoryIfPresent(_ url: URL, manager: FileManager) throws {
        if let type = try attributes(of: url, manager: manager)?[.type] as? FileAttributeType, type != .typeDirectory {
            throw RecordingStorageError.invalidFilename
        }
    }

    private static func treeBytes(at root: URL, manager: FileManager) throws -> UInt64 {
        var pending = [root]
        var bytes: UInt64 = 0
        while let next = pending.popLast() {
            try Task.checkCancellation()
            let info = try attributes(of: next, manager: manager)
            switch info?[.type] as? FileAttributeType {
            case .typeDirectory: pending += try children(of: next, manager: manager)
            case .typeRegular: bytes += (info?[.size] as? NSNumber)?.uint64Value ?? 0
            default: break
            }
        }
        return bytes
    }

    private static func children(of url: URL, manager: FileManager) throws -> [URL] {
        guard try isDirectory(url, manager: manager) else { return [] }
        do { return try manager.contentsOfDirectory(at: url, includingPropertiesForKeys: nil) }
        catch let error as CocoaError where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile { return [] }
    }

    private static func isDirectory(_ url: URL, manager: FileManager) throws -> Bool {
        try attributes(of: url, manager: manager)?[.type] as? FileAttributeType == .typeDirectory
    }

    private static func attributes(of url: URL, manager: FileManager) throws -> [FileAttributeKey: Any]? {
        do { return try manager.attributesOfItem(atPath: url.path) }
        catch let error as CocoaError where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile { return nil }
    }
}
