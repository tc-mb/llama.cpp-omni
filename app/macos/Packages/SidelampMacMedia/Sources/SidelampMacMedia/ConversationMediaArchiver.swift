import CoreGraphics
import Foundation
import ImageIO
import SidelampDuplexCore
import UniformTypeIdentifiers

/// Workspace-only storage. For I5 use `prepareTemporaryImage`, which has no filesystem dependency.
@MainActor
public final class ConversationMediaArchiver {
    public enum ArchiveError: LocalizedError, Equatable, Sendable {
        case invalidImage, invalidPDF, exceedsSizeLimit, notArchived

        public var errorDescription: String? {
            switch self {
            case .invalidImage: MediaL10n.string("无法读取或规范化这张图片。")
            case .invalidPDF: MediaL10n.string("无法读取这个 PDF 文件。")
            case .exceedsSizeLimit: MediaL10n.string("附件超过本机归档的 64 MiB 上限。")
            case .notArchived: MediaL10n.string("此附件没有可读取的本机归档。")
            }
        }
    }

    private nonisolated static let maxBytes = 64 * 1024 * 1024
    private nonisolated static let maxImageEdge = 2048
    private nonisolated static let maxThumbnailEdge = 320
    private let workspace: ConversationPersistenceStore

    public init(conversationsDirectory: URL) {
        workspace = ConversationPersistenceStore(directory: conversationsDirectory)
    }

    public nonisolated static func prepareTemporaryImage(_ data: Data, originalFilename: String) throws -> (asset: MediaAssetRef, data: Data) {
        let prepared = try prepareImage(data)
        let asset = MediaAssetRef(originalFilename: originalFilename, kind: .image, byteCount: UInt64(prepared.data.count),
                                  pixelWidth: prepared.image.width, pixelHeight: prepared.image.height)
        return (asset, prepared.data)
    }

    /// Read an explicitly selected local file without creating a workspace or a temporary copy.
    public nonisolated static func prepareInMemoryAttachment(at source: URL) throws -> (asset: MediaAssetRef, data: Data) {
        let data = try readSource(source)
        if source.pathExtension.lowercased() == "pdf" {
            try validatePDF(data)
            return (.init(originalFilename: source.lastPathComponent, kind: .document, byteCount: UInt64(data.count)), data)
        }
        return try prepareTemporaryImage(data, originalFilename: source.lastPathComponent)
    }

    public func archiveImage(_ data: Data, originalFilename: String, conversationID: UUID) throws -> MediaAssetRef {
        let prepared = try Self.prepareImage(data)
        let thumbnail = try Self.thumbnailData(from: prepared.data)
        let id = UUID()
        let stem = id.uuidString.lowercased()
        let name = "\(stem).\(prepared.fileExtension)"
        let thumbnailName = "\(stem).thumb.jpg"
        let directory = try mediaDirectory(for: conversationID, create: true)
        try directory.writeNew(prepared.data, named: name)
        do { try directory.writeNew(thumbnail, named: thumbnailName) }
        catch {
            try directory.unlinkFile(name)
            throw error
        }
        return MediaAssetRef(id: id, originalFilename: originalFilename, storedFilename: name, thumbnailFilename: thumbnailName,
                             kind: .image, byteCount: UInt64(prepared.data.count),
                             pixelWidth: prepared.image.width, pixelHeight: prepared.image.height)
    }

    public func archiveFile(at source: URL, conversationID: UUID) throws -> MediaAssetRef {
        if source.pathExtension.lowercased() == "pdf" { return try archivePDF(at: source, conversationID: conversationID) }
        let data = try Self.readSource(source)
        return try archiveImage(data, originalFilename: source.lastPathComponent, conversationID: conversationID)
    }

    public func archivePDF(at source: URL, conversationID: UUID) throws -> MediaAssetRef {
        let data = try Self.readSource(source)
        try Self.validatePDF(data)
        let id = UUID()
        let name = "\(id.uuidString.lowercased()).pdf"
        try mediaDirectory(for: conversationID, create: true).writeNew(data, named: name)
        return MediaAssetRef(id: id, originalFilename: source.lastPathComponent, storedFilename: name,
                             kind: .document, byteCount: UInt64(data.count))
    }

    private nonisolated static func validatePDF(_ data: Data) throws {
        guard let provider = CGDataProvider(data: data as CFData), let document = CGPDFDocument(provider),
              document.numberOfPages > 0 else { throw ArchiveError.invalidPDF }
    }

    public func readMediaData(_ asset: MediaAssetRef, conversationID: UUID) throws -> Data {
        let name = try primaryName(for: asset)
        return try Self.readBounded(mediaDirectory(for: conversationID).openRegular(name))
    }

    public func readThumbnailData(_ asset: MediaAssetRef, conversationID: UUID) throws -> Data? {
        guard let name = try thumbnailName(for: asset) else { return nil }
        return try Self.readBounded(mediaDirectory(for: conversationID).openRegular(name))
    }

    /// The URL names a validated regular file at the time of lookup; use `readMediaData` for I/O.
    public func mediaFileURL(_ asset: MediaAssetRef, conversationID: UUID) throws -> URL {
        let name = try primaryName(for: asset)
        let directory = try mediaDirectory(for: conversationID)
        try directory.openRegular(name).handle.close()
        return directory.url.appendingPathComponent(name)
    }

    public func removeArchivedAsset(_ asset: MediaAssetRef, conversationID: UUID) throws {
        guard asset.storedFilename != nil || asset.thumbnailFilename != nil else { return }
        let names = [try primaryName(for: asset), try thumbnailName(for: asset)].compactMap { $0 }
        let directory: LocalMediaDirectory
        do { directory = try mediaDirectory(for: conversationID) }
        catch let error as POSIXError where error.code == .ENOENT { return }
        // Reject an unsafe reference before touching either file; missing files are already reclaimed.
        for name in names {
            do { try directory.openRegular(name).handle.close() }
            catch let error as POSIXError where error.code == .ENOENT { continue }
        }
        for name in names { try directory.unlinkFile(name) }
    }

    private func mediaDirectory(for id: UUID, create: Bool = false) throws -> LocalMediaDirectory {
        guard let url = workspace.mediaDirectory(for: id) else { throw RecordingStorageError.invalidFilename }
        if create { try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true) }
        return try LocalMediaDirectory(url)
    }

    private func primaryName(for asset: MediaAssetRef) throws -> String {
        guard let name = asset.storedFilename else { throw ArchiveError.notArchived }
        try DualTrackRecorder.validateRelativeFilename(name)
        let parts = name.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 2, parts[0] == asset.id.uuidString.lowercased(), !parts[1].isEmpty,
              asset.kind == .image || parts[1] == "pdf" else { throw RecordingStorageError.invalidFilename }
        return name
    }

    private func thumbnailName(for asset: MediaAssetRef) throws -> String? {
        guard let name = asset.thumbnailFilename else { return nil }
        try DualTrackRecorder.validateRelativeFilename(name)
        guard asset.kind == .image, name == "\(asset.id.uuidString.lowercased()).thumb.jpg" else {
            throw RecordingStorageError.invalidFilename
        }
        return name
    }

    private nonisolated static func readSource(_ url: URL) throws -> Data {
        guard url.isFileURL else { throw RecordingStorageError.invalidFilename }
        let hasScope = url.startAccessingSecurityScopedResource()
        defer { if hasScope { url.stopAccessingSecurityScopedResource() } }
        let directory = try LocalMediaDirectory(url.deletingLastPathComponent())
        return try readBounded(directory.openRegular(url.lastPathComponent))
    }

    private nonisolated static func readBounded(_ file: (handle: FileHandle, byteCount: Int)) throws -> Data {
        guard file.byteCount <= maxBytes else { throw ArchiveError.exceedsSizeLimit }
        let data = try file.handle.read(upToCount: maxBytes + 1) ?? Data()
        guard data.count <= maxBytes else { throw ArchiveError.exceedsSizeLimit }
        return data
    }

    private nonisolated static func prepareImage(_ data: Data) throws -> (data: Data, image: CGImage, fileExtension: String) {
        guard data.count <= maxBytes else { throw ArchiveError.exceedsSizeLimit }
        guard let source = CGImageSourceCreateWithData(data as CFData, nil), let typeID = CGImageSourceGetType(source),
              let type = UTType(typeID as String), type.conforms(to: .image),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int, width > 0,
              let height = properties[kCGImagePropertyPixelHeight] as? Int, height > 0,
              let image = boundedImage(source, edge: maxImageEdge) else { throw ArchiveError.invalidImage }
        if max(width, height) <= maxImageEdge, let ext = type.preferredFilenameExtension,
           ext.utf8.allSatisfy({ (48...57).contains($0) || (97...122).contains($0) }), !ext.isEmpty {
            return (data, image, ext)
        }
        let alpha = image.alphaInfo == .first || image.alphaInfo == .last ||
            image.alphaInfo == .premultipliedFirst || image.alphaInfo == .premultipliedLast
        let normalizedType: UTType = alpha ? .png : .jpeg
        return (try encodeImage(image, type: normalizedType), image, alpha ? "png" : "jpg")
    }

    private nonisolated static func thumbnailData(from data: Data) throws -> Data {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let thumbnail = boundedImage(source, edge: maxThumbnailEdge) else { throw ArchiveError.invalidImage }
        return try encodeImage(thumbnail, type: .jpeg)
    }

    private nonisolated static func boundedImage(_ source: CGImageSource, edge: Int) -> CGImage? {
        let options = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                       kCGImageSourceCreateThumbnailWithTransform: true,
                       kCGImageSourceThumbnailMaxPixelSize: edge] as CFDictionary
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options)
    }

    private nonisolated static func encodeImage(_ image: CGImage, type: UTType) throws -> Data {
        let bytes = NSMutableData()
        guard let encoder = CGImageDestinationCreateWithData(bytes, type.identifier as CFString, 1, nil) else {
            throw ArchiveError.invalidImage
        }
        let options = type == .jpeg ? [kCGImageDestinationLossyCompressionQuality: 0.86] as CFDictionary : nil
        CGImageDestinationAddImage(encoder, image, options)
        guard CGImageDestinationFinalize(encoder) else { throw ArchiveError.invalidImage }
        return bytes as Data
    }
}
