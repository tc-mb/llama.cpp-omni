import Foundation
import Synchronization

public enum AppPaths {
    /// Application Support rather than Documents: a folder in Documents can lose its exclusion mark
    /// when the user rearranges files through the Files app.
    public static var root: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("LComni", isDirectory: true)
    }

    public static var attachments: URL { root.appendingPathComponent("Attachments", isDirectory: true) }

    public static var models: URL { root.appendingPathComponent("Models", isDirectory: true) }

    /// Keeps a file or folder out of the device backup.
    ///
    /// The mark is a resource value, and it applies to the item *and everything inside it* — a new
    /// file written under an excluded folder is excluded too, which is why setting it once on
    /// `Models` covers every model and the `.partial` scratch space without touching each download.
    public static func excludeFromBackup(_ url: URL) {
        setBackupExclusion(true, for: url)
    }

    /// Clears a mark left by an earlier build, which excluded the whole container.
    public static func includeInBackup(_ url: URL) {
        setBackupExclusion(false, for: url)
    }

    private static func setBackupExclusion(_ excluded: Bool, for url: URL) {
        var url = url
        var values = URLResourceValues()
        values.isExcludedFromBackup = excluded
        try? url.setResourceValues(values)
    }
}

public struct Snapshot: Codable, Sendable {
    public var version = 1
    public var onboarded = false
    public var conversations: [Conversation] = []
    public var currentID: UUID?
    public var prefs = Prefs()
    public var memories: [String] = []
    public var persona = "你是一个耐心、直接的助手。回答简短，先说结论。"
    public var preset = Preset.balanced
    public var params = Preset.balanced.params!
    public var optionID: String?

    public init() {}
}

public protocol Persistence: Sendable {
    func load() -> Snapshot?
    func save(_ snapshot: Snapshot)
    /// Written before a load starts and cleared after it ends. Still there at launch means the app died loading.
    var loadMarker: String? { get }
    func setLoadMarker(_ optionID: String?)
}

public struct JSONFilePersistence: Persistence {
    private let directory: URL
    private var stateFile: URL { directory.appendingPathComponent("state.json") }
    private var markerFile: URL { directory.appendingPathComponent("loading") }

    public init(directory: URL = AppPaths.root) {
        self.directory = directory
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        // The conversations are the one thing worth restoring onto a new phone, so the container is
        // no longer excluded whole. Earlier builds excluded it, and that mark survives an upgrade —
        // it has to be cleared on purpose or the chats would stay out of the backup forever.
        AppPaths.includeInBackup(directory)
        // The weights are re-downloadable and run to tens of gigabytes, which is more than an iCloud
        // quota. The engine and camera logs are marked where they are written, because they do not
        // exist yet at this point — a resource value cannot be set on a missing file.
        AppPaths.excludeFromBackup(directory.appendingPathComponent("Models"))
    }

    public func load() -> Snapshot? {
        guard let data = try? Data(contentsOf: stateFile) else { return nil }
        return try? JSONDecoder().decode(Snapshot.self, from: data)
    }

    public func save(_ snapshot: Snapshot) {
        guard let data = try? JSONEncoder().encode(snapshot) else { return }
        try? data.write(to: stateFile, options: .atomic)
    }

    public var loadMarker: String? {
        (try? String(contentsOf: markerFile, encoding: .utf8)).flatMap { $0.isEmpty ? nil : $0 }
    }

    public func setLoadMarker(_ optionID: String?) {
        if let optionID {
            try? Data(optionID.utf8).write(to: markerFile, options: .atomic)
        } else {
            try? FileManager.default.removeItem(at: markerFile)
        }
    }
}

/// For previews and tests.
public final class InMemoryPersistence: Persistence {
    private struct State {
        var snapshot: Snapshot?
        var marker: String?
    }

    private let state: Mutex<State>

    public init(snapshot: Snapshot? = nil, loadMarker: String? = nil) {
        state = Mutex(State(snapshot: snapshot, marker: loadMarker))
    }

    public func load() -> Snapshot? { state.withLock { $0.snapshot } }
    public func save(_ snapshot: Snapshot) { state.withLock { $0.snapshot = snapshot } }
    public var loadMarker: String? { state.withLock { $0.marker } }
    public func setLoadMarker(_ optionID: String?) { state.withLock { $0.marker = optionID } }
}
