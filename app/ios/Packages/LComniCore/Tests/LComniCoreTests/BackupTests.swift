import Foundation
import Testing
@testable import LComniCore

/// The backup split is easy to get wrong and impossible to see from the UI: the conversations must
/// survive a device restore, the weights must not be uploaded. Both are resource values on folders,
/// so this checks the flags on disk rather than the intent.
@Suite("Backup")
struct BackupTests {
    private func tempRoot() -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("lcomni-backup-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func excluded(_ url: URL) -> Bool {
        (try? url.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup) ?? false
    }

    @Test func conversationsAndAttachmentsAreBackedUp() throws {
        let root = tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }

        _ = JSONFilePersistence(directory: root)
        try JSONFilePersistence(directory: root).save(Snapshot())

        #expect(excluded(root) == false)
        #expect(excluded(root.appendingPathComponent("state.json")) == false)

        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Attachments"), withIntermediateDirectories: true
        )
        #expect(excluded(root.appendingPathComponent("Attachments")) == false)
    }

    @Test func theModelFolderAndItsPartialsAreExcluded() throws {
        let root = tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }

        _ = JSONFilePersistence(directory: root)
        let models = root.appendingPathComponent("Models", isDirectory: true)
        try FileManager.default.createDirectory(
            at: models.appendingPathComponent(".partial/minicpm5"), withIntermediateDirectories: true
        )
        // A model written after the mark was set has to inherit it; the backup walks the folder.
        try Data(repeating: 0, count: 32).write(to: models.appendingPathComponent("model.gguf"))
        try Data(repeating: 0, count: 32).write(
            to: models.appendingPathComponent(".partial/minicpm5/model.gguf")
        )

        AppPaths.excludeFromBackup(models)

        #expect(excluded(models))
        #expect(excluded(models.appendingPathComponent("model.gguf")))
        #expect(excluded(models.appendingPathComponent(".partial/minicpm5/model.gguf")))
    }

    /// Earlier builds excluded the whole container. That mark outlives an upgrade, so initialising
    /// has to clear it — otherwise the fix would never take effect on an existing install.
    @Test func anOldContainerExclusionIsCleared() throws {
        let root = tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }

        AppPaths.excludeFromBackup(root)
        #expect(excluded(root))

        _ = JSONFilePersistence(directory: root)
        #expect(excluded(root) == false)
    }

    /// The logs are created after the container is marked, so they are excluded where they are
    /// written. This pins the helper that those two call sites rely on.
    @Test func aFileCanBeExcludedAfterItIsCreated() throws {
        let root = tempRoot()
        defer { try? FileManager.default.removeItem(at: root) }

        _ = JSONFilePersistence(directory: root)
        let log = root.appendingPathComponent("engine.log")
        try Data("load: 1\n".utf8).write(to: log)
        #expect(excluded(log) == false)

        AppPaths.excludeFromBackup(log)
        #expect(excluded(log))
    }
}
