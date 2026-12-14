import Foundation
import LComniCore

/// The two files one installed model needs.
nonisolated public struct ModelFiles: Sendable {
    public var model: URL
    public var mmproj: URL?

    public init(model: URL, mmproj: URL? = nil) {
        self.model = model
        self.mmproj = mmproj
    }

    public var hasVision: Bool { mmproj != nil }
}

/// Models live in one folder per option:
///
///     <Application Support>/LComni/Models/minicpm-v-4.7-1b-q4/
///         model.gguf      the text model
///         mmproj.gguf     the vision projector, omitted for text-only models
///         info.json       display overrides written at install time
///
/// `id` is the folder name, so two builds of the same model can sit side by side. The catalog
/// combines the built-in Hub entries with any folder dropped in by hand.
///
/// `extraRoots` exists for development: `-model-dir /path/on/the/mac` makes the simulator read a
/// model straight off the host, with no copy and no download. Nothing is ever removed from those.
nonisolated public struct LocalModelStore: ModelStore {
    public static var defaultRoot: URL {
        AppPaths.root.appendingPathComponent("Models", isDirectory: true)
    }

    /// Containers first, so an installed copy always wins over a development one.
    private let roots: [URL]
    /// Single model folders named directly, not scanned for children. `-model-dir` on one folder
    /// must not pull in its siblings.
    private let exactDirs: [URL]
    /// Debug switch, set from `-direct-network`: download without the system proxy.
    public var bypassProxy = false
    /// Which expert packing the linked engine reads, from the binary's own build info. Empty means
    /// it reads none, so streamed models are not offered.
    public var expertLayouts: Set<ExpertLayout> = []

    public init(root: URL = LocalModelStore.defaultRoot, extraRoots: [URL] = [], exactDirs: [URL] = []) {
        self.roots = [root] + extraRoots
        self.exactDirs = exactDirs
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        // Weights never go into the device backup: a single model can be 27 GB, and a restore would
        // try to pull all of it back over iCloud. Marked here rather than once at launch because this
        // is where the folder is created, including right after the user removes every model.
        AppPaths.excludeFromBackup(root)
    }

    private var root: URL { roots[0] }

    private var fileManager: FileManager { .default }

    /// Everything this device can run: the Hub entries that fit in memory, plus hand-copied folders.
    public func catalog(device: DeviceProfile) async -> [ModelOption] {
        let budget = device.memoryGB.map { $0 * 0.6 }
        let readable = expertLayouts
        let remote = ModelCatalog.all
            .filter { model in
                // A streamed model is only offered when this binary reads that packing; otherwise
                // the user would download 15 GB and get `notInstalled`.
                if let layout = model.expertLayout, !readable.contains(layout) { return false }
                return budget.map { model.memoryGB <= $0 } ?? true
            }
            .map(\.option)
        let known = Set(remote.map(\.id))
        let local = scan()
            .filter { !known.contains($0.id) }
            .map(\.option)
        return remote + local
    }

    public func installed() async -> [String] {
        scan().map(\.id)
    }

    /// The files the engine loads. Throws `notInstalled` instead of returning empty URLs.
    public func files(for optionID: String) throws -> ModelFiles {
        guard let dir = directory(for: optionID) else { throw EngineError.notInstalled }
        guard let files = layout(in: dir) else { throw EngineError.notInstalled }
        return files
    }

    /// The folder behind a model id. Resolved by scanning rather than by name: `info.json` may let a
    /// folder declare a different id, and assuming `id == lastPathComponent` would then find nothing.
    private func directory(for optionID: String) -> URL? {
        for dir in exactDirs where dir.lastPathComponent == optionID {
            return dir
        }
        for dir in exactDirs where entry(in: dir)?.id == optionID {
            return dir
        }
        for root in roots {
            let named = root.appendingPathComponent(optionID, isDirectory: true)
            if fileManager.fileExists(atPath: named.path(percentEncoded: false)) {
                return named
            }
        }
        let contents = roots.flatMap { (try? fileManager.contentsOfDirectory(
            at: $0,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        )) ?? [] }
        for dir in contents where entry(in: dir)?.id == optionID {
            return dir
        }
        return nil
    }

    /// Accepts both our own layout (`model.gguf` / `mmproj.gguf`) and a folder copied straight out
    /// of the Hub (`MiniCPM-V-4_7-1B-Q4_K_M.gguf` / `mmproj-model-f16.gguf`), which is what a
    /// `-model-dir` development folder looks like.
    private func layout(in dir: URL) -> ModelFiles? {
        let named = dir.appendingPathComponent("model.gguf")
        if fileManager.fileExists(atPath: named.path(percentEncoded: false)) {
            let projector = dir.appendingPathComponent("mmproj.gguf")
            return ModelFiles(
                model: named,
                mmproj: fileManager.fileExists(atPath: projector.path(percentEncoded: false)) ? projector : nil
            )
        }

        let contents = (try? fileManager.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: [.fileSizeKey],
            options: [.skipsHiddenFiles]
        )) ?? []
        let ggufs = contents.filter { $0.pathExtension.lowercased() == "gguf" }
        guard !ggufs.isEmpty else { return nil }

        let projector = ggufs.first { $0.lastPathComponent.lowercased().contains("mmproj") }
        let candidates = ggufs.filter { $0 != projector }
        guard let model = candidates.max(by: { size(of: $0) < size(of: $1) }) else { return nil }
        return ModelFiles(model: model, mmproj: projector)
    }

    /// Follows symlinks: a model folder can be a set of links to a file elsewhere on the Mac (the
    /// development case, `-model-dir`), and `attributesOfItem` reports the link's own size, not the
    /// target's.
    private func size(of url: URL) -> Int64 {
        let resolved = url.resolvingSymlinksInPath()
        let attributes = try? fileManager.attributesOfItem(atPath: resolved.path(percentEncoded: false))
        return (attributes?[.size] as? NSNumber)?.int64Value ?? 0
    }

    public func download(optionID: String, allowsCellular: Bool) async -> any DownloadHandle {
        guard let model = ModelCatalog.find(optionID) else { return UnavailableDownload() }
        return ModelDownloader(
            model: model,
            modelsRoot: root,
            allowsCellular: allowsCellular,
            bypassProxy: bypassProxy
        )
    }

    public func remove(optionID: String) async {
        // Only the container is ever written to, so only it is ever deleted from. The path comes from
        // the same resolution the loader uses, so a folder that declares its id via `info.json` is
        // deleted as a whole rather than left behind.
        let dir = directory(for: optionID) ?? root.appendingPathComponent(optionID, isDirectory: true)
        try? fileManager.removeItem(at: dir)
        try? fileManager.removeItem(at: partialDir(optionID))
    }

    /// Bytes waiting in `.partial/<id>/`. Zero when nothing was downloaded, or when the folder only
    /// holds an empty placeholder file.
    public func partial(optionID: String) async -> Int64 {
        let dir = partialDir(optionID)
        let contents = (try? fileManager.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: [.fileSizeKey],
            options: [.skipsHiddenFiles]
        )) ?? []
        return contents.reduce(Int64(0)) { total, url in
            let size = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            return total + Int64(size)
        }
    }

    public func discardPartial(optionID: String) async {
        try? fileManager.removeItem(at: partialDir(optionID))
    }

    private func partialDir(_ optionID: String) -> URL {
        root.appendingPathComponent(".partial", isDirectory: true)
            .appendingPathComponent(optionID, isDirectory: true)
    }

    // MARK: Scanning

    private struct Entry {
        var id: String
        var hasProjector: Bool
        var size: Int64
        var info: Info

        var option: ModelOption {
            let sizeGB = Double(size) / 1_000_000_000
            return ModelOption(
                id: id,
                modelID: info.modelID ?? id,
                name: info.name ?? id,
                shortName: info.shortName ?? info.name ?? id,
                kind: hasProjector ? .vision : .text,
                capabilities: hasProjector ? [.image, .video] : [],
                specLabel: info.specLabel ?? "轻量",
                specTag: info.specTag ?? "GGUF",
                sizeGB: sizeGB,
                memoryGB: sizeGB * 1.35 + 0.9,
                isRecommended: false,
                loadSeconds: max(2, Int(sizeGB * 2)),
                // discovered in the container, not offered by the app
                isListed: false
            )
        }
    }

    private struct Info: Decodable {
        var name: String? = nil
        var shortName: String? = nil
        var modelID: String? = nil
        var specLabel: String? = nil
        var specTag: String? = nil
    }

    private func scan() -> [Entry] {
        var seen = Set<String>()
        let direct = exactDirs.compactMap { entry(in: $0) }
        return (direct + roots.flatMap(scan(root:))).filter { seen.insert($0.id).inserted }
    }

    private func entry(in dir: URL) -> Entry? {
        guard let files = layout(in: dir) else { return nil }
        let infoData = try? Data(contentsOf: dir.appendingPathComponent("info.json"))
        let info = infoData.flatMap { try? JSONDecoder().decode(Info.self, from: $0) } ?? Info()
        return Entry(
            // `info.json` may declare which model this folder holds. A folder copied in by hand, or
            // unpacked under the name the Hub or a packer gave it, then still reports the catalog's
            // id — so it merges with that entry instead of appearing beside it as a second copy of
            // the same model. The folder name is only a fallback for a model the catalog never heard
            // of, where it is all there is.
            id: info.modelID?.trimmingCharacters(in: .whitespacesAndNewlines).nilIfEmpty ?? dir.lastPathComponent,
            hasProjector: files.hasVision,
            size: size(of: files.model),
            info: info
        )
    }

    private func scan(root: URL) -> [Entry] {
        let contents = (try? fileManager.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        )) ?? []

        return contents
            .filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
            .compactMap(entry(in:))
            .sorted { $0.id < $1.id }
    }
}

private extension String {
    /// `""` after trimming is the same as absent: an empty `modelID` in `info.json` must not become
    /// a model whose id is the empty string. `nonisolated` because the module defaults every
    /// declaration to the main actor, and this is read while scanning models off the main thread.
    nonisolated var nilIfEmpty: String? { isEmpty ? nil : self }
}

/// Reports one failure and stops: used when a catalog entry has no download source.
nonisolated struct UnavailableDownload: DownloadHandle {
    let updates: AsyncStream<DownloadUpdate>

    init() {
        let stream = AsyncStream.makeStream(of: DownloadUpdate.self)
        updates = stream.stream
        stream.continuation.yield(DownloadUpdate(fraction: 0, status: .failed))
        stream.continuation.finish()
    }

    func pause() async {}
    func resume(allowsCellular: Bool) async {}
    func cancel() async {}
}
