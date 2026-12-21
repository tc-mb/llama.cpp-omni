import AVFoundation
import CoreMedia
import CoreGraphics
import Foundation
import ImageIO
import SidelampDuplexCore
import Speech
import Testing
import UniformTypeIdentifiers
@testable import SidelampMacMedia

@MainActor
@Suite("Workspace media, offline transcription gate, and storage inventory")
struct WorkspaceMediaTests {
    @Test func finalizedRecordingPersistsWaveformAndCanAppendTranscription() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let conversations = root.appendingPathComponent("Conversations")
        let workspace = ConversationPersistenceStore(directory: conversations)
        let recorder = DualTrackRecorder(baseDirectory: root.appendingPathComponent("Recordings"), conversationsDirectory: conversations)
        let conversation = UUID()
        let call = UUID()
        try recorder.begin(isTemporary: false, conversationID: conversation, sessionID: call)
        // session.json uses whole-second ISO 8601 dates. Start this two-sample span on a second.
        recorder.appendMicrophoneBatch([Data([0, 0x80, 0, 0])], drainedAt: Date(timeIntervalSinceReferenceDate: 2.0 / 16_000))
        recorder.appendModelPCM24k(Data([0, 0x40, 0, 0]))
        let ref = try #require(recorder.finalize())
        let peaks = try #require(ref.waveformPeaks)
        #expect(peaks.count == 72)
        #expect(peaks.map(\.you).max() == 1 && peaks.map(\.model).max() == 0.5)
        let directory = try #require(workspace.sessionDirectory(conversationID: conversation, sessionID: call))
        let metadata = directory.appendingPathComponent("session.json")
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        #expect(ref.trackIndex?.microphoneAnchors?.first?.date == Date(timeIntervalSinceReferenceDate: 0))
        #expect(try decoder.decode(DualTrackRecordingRef.self, from: Data(contentsOf: metadata)) == ref)

        let segment = UserTranscriptSegment(startSeconds: 0, endSeconds: 0.25, text: "你好")
        try recorder.persistSessionTranscription(for: ref, segments: [segment])
        let updated = try Data(contentsOf: metadata)
        struct Transcript: Decodable { let transcriptionSegments: [UserTranscriptSegment] }
        #expect(try decoder.decode(Transcript.self, from: updated).transcriptionSegments == [segment])
        let updatedRef = try decoder.decode(DualTrackRecordingRef.self, from: updated)
        #expect(updatedRef.transcriptionState == .completed && updatedRef.waveformPeaks == peaks)

        try workspace.deleteWorkspace(id: conversation)
        #expect(throws: CocoaError.self) { try recorder.persistSessionTranscription(for: ref, segments: [segment]) }
        #expect(!FileManager.default.fileExists(atPath: metadata.path))
    }

    @Test func pcmSeekFloorsSamplesAtEachTrackRateAndNeverReadsAfterEOF() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var userBytes = Data(count: 4_000)
        userBytes[3_203] = 0x40 // sample 1601, 16 kHz
        var modelBytes = Data(count: 6_000)
        modelBytes[4_805] = 0x80 // sample 2402, 24 kHz
        try userBytes.write(to: root.appendingPathComponent("user.pcm"))
        try modelBytes.write(to: root.appendingPathComponent("model.pcm"))
        let directory = try LocalMediaDirectory(root)
        let user = try PCM16Track(directory: directory, filename: "user.pcm", rate: 16_000)
        let model = try PCM16Track(directory: directory, filename: "model.pcm", rate: 24_000)
        try user.seek(to: 0.10009)
        try model.seek(to: 0.10009)
        #expect(user.remaining == 798 && model.remaining == 1196)
        let userRead = try user.readBuffer(maxFrames: 1)
        let modelRead = try model.readBuffer(maxFrames: 1)
        let userBuffer = try #require(userRead)
        let modelBuffer = try #require(modelRead)
        #expect(userBuffer.floatChannelData?[0][0] == 0.5 && modelBuffer.floatChannelData?[0][0] == -1)
        try user.seek(to: 999)
        try model.seek(to: 999)
        #expect(try user.readBuffer(maxFrames: 1) == nil && model.readBuffer(maxFrames: 1) == nil)
    }

    @Test func playerSeekClampsAndPreservesPausedOrPlayingState() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try Data(count: 128_000).write(to: root.appendingPathComponent("user.pcm"))
        try Data(count: 192_000).write(to: root.appendingPathComponent("model.pcm"))
        let ref = DualTrackRecordingRef(userTrackFilename: "user.pcm", modelTrackFilename: "model.pcm", durationSeconds: 4)
        let player = DualTrackAudioPlayer(recordingsDirectory: root)
        defer { player.stop() }

        try player.seek(to: -.infinity, for: ref)
        #expect(player.playingRecordingID == ref.id && player.elapsedSeconds == 0 && !player.isPlaying)
        try player.seek(to: 1.125, for: ref, startPlaying: true)
        #expect(player.isPlaying && player.elapsedSeconds == 1.125)
        try player.seek(to: 2.25, for: ref)
        #expect(player.isPlaying && player.elapsedSeconds == 2.25)
        player.pause()
        try player.seek(to: 0.375, for: ref)
        #expect(!player.isPlaying && player.elapsedSeconds == 0.375)
        try player.seek(to: .infinity, for: ref)
        #expect(!player.isPlaying && player.elapsedSeconds == 4 && player.durationSeconds == 4)
    }

    @Test func cachedWaveformDoesNotRequireTrackFiles() {
        let ref = DualTrackRecordingRef(userTrackFilename: "missing.pcm", modelTrackFilename: "missing-model.pcm", durationSeconds: 1,
                                        waveformPeaks: [.init(you: 0.9, model: 0.2), .init(you: 0.1, model: 0.8)])
        let player = DualTrackAudioPlayer(recordingsDirectory: temporaryRoot())
        #expect(player.waveformSamples(for: ref, barCount: 2) == ref.waveformPeaks)
        #expect(player.waveformSamples(for: ref, barCount: 1) == [.init(you: 0.9, model: 0.8)])
    }

    @Test func speechWithoutInstalledAssetReturnsTypedError() {
        #expect(throws: OfflineSpeechTranscriber.TranscriptionError.offlineAssetNotInstalled(localeIdentifier: "zh-Hans-CN")) {
            try OfflineSpeechTranscriber.checkAssetStatus(.supported, localeIdentifier: "zh-Hans-CN")
        }
        #expect(throws: OfflineSpeechTranscriber.TranscriptionError.offlineAssetNotInstalled(localeIdentifier: "zh-Hans-CN")) {
            try OfflineSpeechTranscriber.checkAssetStatus(.downloading, localeIdentifier: "zh-Hans-CN")
        }
        #expect(throws: OfflineSpeechTranscriber.TranscriptionError.localeUnsupported) {
            try OfflineSpeechTranscriber.checkAssetStatus(.unsupported, localeIdentifier: "zh-Hans-CN")
        }
    }

    @Test func speechInputConvertsAndDrainsPCMWithoutCreatingFiles() async throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let filename = "user-16k.pcm"
        try put(16_000, at: root.appendingPathComponent(filename)) // half a second of PCM16LE
        let source = try PCM16Track(directory: LocalMediaDirectory(root), filename: filename, rate: 16_000)
        let format = try #require(AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 24_000, channels: 1, interleaved: true))
        let reader = try SpeechPCMInput(source: source, outputFormat: format)
        var convertedFrames: Int64 = 0
        // At most 3 full 4096-frame chunks plus EOF for this input.
        for _ in 0..<4 {
            guard let input = try await reader.next() else { break }
            if #available(macOS 27, *) {
                #expect(input.bufferFormat == format)
                convertedFrames += CMTimeConvertScale(input.bufferDuration, timescale: 24_000, method: .default).value
            } else {
                #expect(input.buffer.format == format)
                convertedFrames += Int64(input.buffer.frameLength)
            }
        }
        #expect(convertedFrames == 12_000)
        #expect(try await reader.next() == nil)
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path) == [filename])
    }

    @Test func archivePreservesSmallOriginalWritesThumbnailAndPDFAndReclaimsOnlyOneAttachment() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let archiver = ConversationMediaArchiver(conversationsDirectory: root.appendingPathComponent("Conversations"))
        let id = UUID()
        let image = try png(width: 640, height: 320)
        let asset = try archiver.archiveImage(image, originalFilename: "粘贴.png", conversationID: id)
        #expect(asset.pixelWidth == 640 && asset.pixelHeight == 320 && asset.byteCount == image.count)
        #expect(try archiver.readMediaData(asset, conversationID: id) == image)
        let storedThumbnail = try archiver.readThumbnailData(asset, conversationID: id)
        let thumbnailBytes = try #require(storedThumbnail)
        let thumbnailSource = try #require(CGImageSourceCreateWithData(thumbnailBytes as CFData, nil))
        let thumbnail = try #require(CGImageSourceCreateImageAtIndex(thumbnailSource, 0, nil))
        #expect(CGImageSourceGetType(thumbnailSource) as String? == UTType.jpeg.identifier)
        #expect(thumbnail.width == 320 && thumbnail.height == 160)

        let source = root.appendingPathComponent("参考.pdf")
        let pdf = try pdfData()
        try pdf.write(to: source)
        let document = try archiver.archiveFile(at: source, conversationID: id)
        #expect(document.kind == .document && document.thumbnailFilename == nil)
        #expect(try archiver.readMediaData(document, conversationID: id) == pdf)
        let output = try archiver.mediaFileURL(asset, conversationID: id)
        let thumbnailURL = output.deletingLastPathComponent().appendingPathComponent(try #require(asset.thumbnailFilename))
        try archiver.removeArchivedAsset(asset, conversationID: id)
        try archiver.removeArchivedAsset(asset, conversationID: id)
        #expect(!FileManager.default.fileExists(atPath: output.path) && !FileManager.default.fileExists(atPath: thumbnailURL.path))
        #expect(try archiver.readMediaData(document, conversationID: id) == pdf)
    }

    @Test func attachmentReadAndRemovalRejectTraversalAndSymlinks() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let archiver = ConversationMediaArchiver(conversationsDirectory: root.appendingPathComponent("Conversations"))
        let id = UUID()
        let image = try png(width: 10, height: 10)
        let asset = try archiver.archiveImage(image, originalFilename: "小图.png", conversationID: id)
        let outside = root.appendingPathComponent("outside.pdf")
        let pdf = try pdfData()
        try pdf.write(to: outside)
        let traversal = MediaAssetRef(id: asset.id, originalFilename: "escape", storedFilename: "../outside.pdf", kind: .image, byteCount: 0)
        #expect(throws: RecordingStorageError.invalidFilename) { try archiver.mediaFileURL(traversal, conversationID: id) }
        #expect(throws: RecordingStorageError.invalidFilename) { try archiver.removeArchivedAsset(traversal, conversationID: id) }

        let archiveURL = try archiver.mediaFileURL(asset, conversationID: id)
        try FileManager.default.removeItem(at: archiveURL)
        try FileManager.default.createSymbolicLink(at: archiveURL, withDestinationURL: outside)
        let symlink = root.appendingPathComponent("shortcut.pdf")
        try FileManager.default.createSymbolicLink(at: symlink, withDestinationURL: outside)
        #expect(throws: POSIXError.self) { try archiver.archivePDF(at: symlink, conversationID: id) }
        #expect(throws: POSIXError.self) { try archiver.readMediaData(asset, conversationID: id) }
        #expect(throws: POSIXError.self) { try archiver.removeArchivedAsset(asset, conversationID: id) }
        #expect(try archiver.readThumbnailData(asset, conversationID: id) != nil)
        #expect(try Data(contentsOf: outside) == pdf)
    }

    @Test func inMemoryPDFPreparationLeavesOnlyTheSelectedSourceFile() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let name = "示例.pdf"
        let source = root.appendingPathComponent(name)
        let pdf = try pdfData()
        try pdf.write(to: source)
        let prepared = try ConversationMediaArchiver.prepareInMemoryAttachment(at: source)
        #expect(prepared.data == pdf && prepared.asset.kind == .document)
        #expect(prepared.asset.storedFilename == nil && prepared.asset.thumbnailFilename == nil)
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path) == [name])
    }

    @Test func temporaryImageIsNormalizedWithoutCreatingWorkspace() throws {
        let root = temporaryRoot()
        _ = ConversationMediaArchiver(conversationsDirectory: root)
        let image = try png(width: 2560, height: 1280)
        let (asset, bytes) = try ConversationMediaArchiver.prepareTemporaryImage(image, originalFilename: "大图.png")
        #expect(asset.pixelWidth == 2048 && asset.pixelHeight == 1024)
        #expect(asset.storedFilename == nil && asset.thumbnailFilename == nil && asset.byteCount == bytes.count)
        let source = try #require(CGImageSourceCreateWithData(bytes as CFData, nil))
        let normalized = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
        #expect(normalized.width == 2048 && normalized.height == 1024)
        #expect(!FileManager.default.fileExists(atPath: root.path))
    }

    @Test func inventoryCountsRegularFileBytesAndSeparatesExternalModels() async throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let base = root.appendingPathComponent("AppSupport")
        let external = root.appendingPathComponent("Import")
        let first = UUID()
        let second = UUID()
        try put(40, at: base.appendingPathComponent("Models/Large/sub/model.gguf"))
        try put(20, at: base.appendingPathComponent("Models/Small/.weights"))
        try put(3, at: base.appendingPathComponent("Conversations/index.json"))
        try put(10, at: base.appendingPathComponent("Conversations/\(first)/conversation.json"))
        try put(11, at: base.appendingPathComponent("Conversations/\(first).json"))
        try put(13, at: base.appendingPathComponent("Conversations/\(second)/sessions/one/user-16k.pcm"))
        try put(4, at: base.appendingPathComponent("Recordings/legacy.pcm"))
        try put(5, at: base.appendingPathComponent("VoiceCache/cache"))
        try put(7, at: base.appendingPathComponent("Voices/preset.wav"))
        try put(100, at: external.appendingPathComponent("model.gguf"))
        try FileManager.default.createSymbolicLink(at: base.appendingPathComponent("Models/Imported"), withDestinationURL: external)
        let snapshot = try await LocalStorageInventory.snapshot(in: base, externalModelDirectory: external)
        #expect(snapshot.totalBytes == 113 && snapshot.managedModelsBytes == 60)
        #expect(snapshot.conversationsBytes == 41 && snapshot.otherCacheBytes == 12 && snapshot.externalModelDirectoryBytes == 100)
        #expect(snapshot.managedModels.map(\.folderName) == ["Large", "Small"] && snapshot.managedModels.map(\.byteCount) == [40, 20])
        #expect(snapshot.conversations.map(\.id) == [first, second] && snapshot.conversations.map(\.byteCount) == [21, 13])
    }

    @Test func inventoryChargesLegacyTracksToBothDocumentLayoutsWithoutDoubleCounting() async throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let manager = FileManager.default
        let oldID = UUID()
        let legacy = root.appendingPathComponent("Recordings")
        let conversations = root.appendingPathComponent("Conversations")
        let oldURL = conversations.appendingPathComponent("\(oldID.uuidString.lowercased()).json")
        let persistence = ConversationPersistenceStore(directory: conversations)
        let newerRef = DualTrackRecordingRef(userTrackFilename: "newer-user.pcm", modelTrackFilename: "newer-model.pcm", durationSeconds: 10)
        let newer = ConversationDocument(recordings: [newerRef, newerRef])
        try persistence.saveDocument(newer)
        let oldJSON = Data("""
        {"id":"\(oldID)","title":"旧档","createdAt":"2026-01-01T00:00:00Z","updatedAt":"2026-01-01T00:00:00Z",
         "timeline":[],"draftText":"","draftAttachments":[],"lastRecording":{"id":"\(UUID())",
         "userTrackFilename":"old-user.pcm","modelTrackFilename":"old-model.pcm","durationSeconds":40}}
        """.utf8)
        try oldJSON.write(to: oldURL)
        try put(20, at: legacy.appendingPathComponent("old-user.pcm"))
        try put(40, at: legacy.appendingPathComponent("old-model.pcm"))
        try put(30, at: legacy.appendingPathComponent("newer-user.pcm"))
        try put(70, at: legacy.appendingPathComponent("newer-model.pcm"))
        try put(9, at: legacy.appendingPathComponent("orphan.pcm"))
        try manager.linkItem(at: legacy.appendingPathComponent("newer-model.pcm"), to: legacy.appendingPathComponent("alias.pcm"))
        let corrupt = conversations.appendingPathComponent("\(UUID().uuidString.lowercased()).json")
        try put(4, at: corrupt)

        let result = try await LocalStorageInventory.snapshot(in: root)
        let sizes = Dictionary(uniqueKeysWithValues: result.conversations.map { ($0.id, $0.byteCount) })
        let newDirectory = try #require(persistence.workspaceDirectory(for: newer.id))
        let newJSON = try Data(contentsOf: newDirectory.appendingPathComponent("conversation.json"))
        #expect(sizes[oldID] == UInt64(oldJSON.count + 60))
        #expect(sizes[newer.id] == UInt64(newJSON.count + 100))
        #expect(result.unreferencedLegacyRecordingsBytes == 9)
        #expect(result.conversationsBytes == UInt64(oldJSON.count + newJSON.count + 173))
        #expect(result.totalBytes == result.conversationsBytes)
    }

    @Test func legacyCleanupRechecksReferencesAndPreservesPendingAndUnsafePaths() async throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let manager = FileManager.default
        let legacy = root.appendingPathComponent("Recordings")
        let keep = legacy.appendingPathComponent("keep.pcm")
        let pending = legacy.appendingPathComponent("pending.pcm")
        let remove = legacy.appendingPathComponent("remove.pcm")
        let symlink = legacy.appendingPathComponent("symlink.pcm")
        let outside = root.appendingPathComponent("outside.pcm")
        try put(11, at: keep)
        try put(17, at: pending)
        try put(19, at: remove)
        try put(23, at: outside)
        try put(29, at: legacy.appendingPathComponent("note.txt"))
        try manager.createSymbolicLink(at: symlink, withDestinationURL: outside)
        try manager.linkItem(at: keep, to: legacy.appendingPathComponent("alias.pcm"))
        let before = try await LocalStorageInventory.snapshot(in: root)
        #expect(before.unreferencedLegacyRecordingsBytes == 47)

        // Create a reference after the estimate to prove deletion does not use a stale list.
        let saved = DualTrackRecordingRef(userTrackFilename: "keep.pcm", modelTrackFilename: "../outside.pcm", durationSeconds: 5)
        let toUndo = DualTrackRecordingRef(userTrackFilename: "pending.pcm", modelTrackFilename: "missing.pcm", durationSeconds: 8)
        let persistence = ConversationPersistenceStore(directory: root.appendingPathComponent("Conversations"))
        try persistence.saveDocument(ConversationDocument(recordings: [saved]))
        try LocalStorageInventory.deleteUnreferencedLegacyRecordings(in: root, retaining: [toUndo])

        #expect(!manager.fileExists(atPath: remove.path))
        #expect(try Set(manager.contentsOfDirectory(atPath: legacy.path)) == ["keep.pcm", "alias.pcm", "pending.pcm", "symlink.pcm", "note.txt"])
        #expect(try Data(contentsOf: outside).count == 23)
    }

    @Test func legacyCleanupRefusesToGuessReferencesFromDamagedMetadata() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("Recordings/maybe-referenced.pcm")
        try put(17, at: file)
        try put(4, at: root.appendingPathComponent("Conversations/\(UUID().uuidString.lowercased()).json"))
        #expect(throws: LocalStorageInventory.CleanupError.unreadableConversationMetadata) {
            try LocalStorageInventory.deleteUnreferencedLegacyRecordings(in: root, retaining: [])
        }
        #expect(try Data(contentsOf: file).count == 17)
    }

    @Test func managedModelDeletionRefusesEscapesAndNeverFollowsNestedLinks() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let models = root.appendingPathComponent("Models")
        let external = root.appendingPathComponent("Import")
        let externalWeights = external.appendingPathComponent("weights")
        try put(10, at: models.appendingPathComponent("Local/weights"))
        try put(99, at: externalWeights)
        try FileManager.default.createSymbolicLink(at: models.appendingPathComponent("Imported"), withDestinationURL: external)
        try FileManager.default.createSymbolicLink(at: models.appendingPathComponent("Local/link"), withDestinationURL: external)
        #expect(throws: RecordingStorageError.invalidFilename) {
            try LocalStorageInventory.deleteManagedModel(folderName: "../Import", in: models)
        }
        #expect(throws: RecordingStorageError.invalidFilename) {
            try LocalStorageInventory.deleteManagedModel(folderName: "Imported", in: models)
        }
        try LocalStorageInventory.deleteManagedModel(folderName: "Local", in: models)
        #expect(!FileManager.default.fileExists(atPath: models.appendingPathComponent("Local").path))
        #expect(try Data(contentsOf: externalWeights).count == 99)
    }

    private func temporaryRoot() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("minicpm-stage2-\(UUID())", isDirectory: true)
    }

    private func put(_ count: Int, at url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(count: count).write(to: url)
    }

    private func png(width: Int, height: Int) throws -> Data {
        let context = try #require(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(red: 0.25, green: 0.5, blue: 0.75, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let image = try #require(context.makeImage())
        let bytes = NSMutableData()
        let destination = try #require(CGImageDestinationCreateWithData(bytes, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        try #require(CGImageDestinationFinalize(destination))
        return bytes as Data
    }

    private func pdfData() throws -> Data {
        let bytes = NSMutableData()
        let consumer = try #require(CGDataConsumer(data: bytes))
        var page = CGRect(x: 0, y: 0, width: 72, height: 72)
        let context = try #require(CGContext(consumer: consumer, mediaBox: &page, nil))
        context.beginPDFPage(nil)
        context.fill(page)
        context.endPDFPage()
        context.closePDF()
        return bytes as Data
    }
}
