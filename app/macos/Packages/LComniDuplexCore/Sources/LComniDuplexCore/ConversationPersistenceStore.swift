import Darwin
import Foundation

public struct ConversationSummary: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public var title: String
    public let createdAt: Date
    public var updatedAt: Date
    public var messageCount: Int
    public var lastRecording: DualTrackRecordingRef?
    public var callCount: Int
    public var imageCount: Int
    public var documentCount: Int
    public var kind: ConversationKind
    /// Single-line excerpt of the latest message with text, for sidebar rows; `nil` when there is none.
    public var lastMessagePreview: String?

    public var isAmbientStream: Bool { kind == .ambientStream }

    /// Collapses line breaks, whitespace and light Markdown markers into one short line.
    public static func makePreview(_ text: String, limit: Int = 80) -> String? {
        let markers = CharacterSet(charactersIn: "#>-*").union(.whitespaces)
        let collapsed = text.replacingOccurrences(of: "**", with: "")
            .replacingOccurrences(of: "`", with: "")
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: markers) }
            .joined(separator: " ")
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
        guard !collapsed.isEmpty else { return nil }
        return collapsed.count > limit ? String(collapsed.prefix(limit)) + "…" : collapsed
    }

    public init(
        id: UUID = UUID(), title: String = "新对话", createdAt: Date = .now, updatedAt: Date = .now,
        messageCount: Int = 0, lastRecording: DualTrackRecordingRef? = nil,
        callCount: Int = 0, imageCount: Int = 0, documentCount: Int = 0,
        kind: ConversationKind = .topic,
        lastMessagePreview: String? = nil
    ) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.messageCount = messageCount
        self.lastRecording = lastRecording
        self.callCount = callCount
        self.imageCount = imageCount
        self.documentCount = documentCount
        self.kind = kind
        self.lastMessagePreview = lastMessagePreview
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let lastRecording = try c.decodeIfPresent(DualTrackRecordingRef.self, forKey: .lastRecording)
        self.init(id: try c.decode(UUID.self, forKey: .id),
                  title: try c.decode(String.self, forKey: .title),
                  createdAt: try c.decode(Date.self, forKey: .createdAt),
                  updatedAt: try c.decode(Date.self, forKey: .updatedAt),
                  messageCount: try c.decode(Int.self, forKey: .messageCount),
                  lastRecording: lastRecording,
                  callCount: try c.decodeIfPresent(Int.self, forKey: .callCount) ?? (lastRecording == nil ? 0 : 1),
                  imageCount: try c.decodeIfPresent(Int.self, forKey: .imageCount) ?? 0,
                  documentCount: try c.decodeIfPresent(Int.self, forKey: .documentCount) ?? 0,
                  kind: try c.decodeIfPresent(ConversationKind.self, forKey: .kind) ?? .topic,
                  lastMessagePreview: try c.decodeIfPresent(String.self, forKey: .lastMessagePreview))
    }
}

public struct ConversationDocument: Identifiable, Codable, Sendable, Equatable {
    public static let defaultAmbientStreamTitle = "今日伴随流"

    public let id: UUID
    public var title: String
    public let createdAt: Date
    public var updatedAt: Date
    public var timeline: [TimelineEntry]
    public var draftText: String
    public var draftAttachments: [TurnAttachment]
    public var recordings: [DualTrackRecordingRef]
    public var lastRecording: DualTrackRecordingRef? { recordings.last }
    public var lastSummary: LiveSessionSummary?
    public var kind: ConversationKind

    public var isAmbientStream: Bool { kind == .ambientStream }

    public static func makeAmbientStream(id: UUID = UUID(), createdAt: Date = .now) -> ConversationDocument {
        ConversationDocument(
            id: id,
            title: defaultAmbientStreamTitle,
            createdAt: createdAt,
            updatedAt: createdAt,
            kind: .ambientStream
        )
    }

    public init(
        id: UUID = UUID(), title: String = "新对话", createdAt: Date = .now, updatedAt: Date = .now,
        timeline: [TimelineEntry] = [], draftText: String = "", draftAttachments: [TurnAttachment] = [],
        recordings: [DualTrackRecordingRef] = [], lastRecording: DualTrackRecordingRef? = nil,
        lastSummary: LiveSessionSummary? = nil, kind: ConversationKind = .topic
    ) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.updatedAt = updatedAt
        self.timeline = timeline
        self.draftText = draftText
        self.draftAttachments = draftAttachments
        self.recordings = recordings
        if let lastRecording, !recordings.contains(where: { $0.id == lastRecording.id }) {
            self.recordings.append(lastRecording)
        }
        self.lastSummary = lastSummary
        self.kind = kind
    }

    private enum CodingKeys: String, CodingKey {
        case id, title, createdAt, updatedAt, timeline, draftText, draftAttachments, recordings, lastRecording, lastSummary, kind
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(id: try c.decode(UUID.self, forKey: .id),
                  title: try c.decode(String.self, forKey: .title),
                  createdAt: try c.decode(Date.self, forKey: .createdAt),
                  updatedAt: try c.decode(Date.self, forKey: .updatedAt),
                  timeline: try c.decode([TimelineEntry].self, forKey: .timeline),
                  draftText: try c.decode(String.self, forKey: .draftText),
                  draftAttachments: try c.decode([TurnAttachment].self, forKey: .draftAttachments),
                  recordings: try c.decodeIfPresent([DualTrackRecordingRef].self, forKey: .recordings) ?? [],
                  lastRecording: try c.decodeIfPresent(DualTrackRecordingRef.self, forKey: .lastRecording),
                  lastSummary: try c.decodeIfPresent(LiveSessionSummary.self, forKey: .lastSummary),
                  kind: try c.decodeIfPresent(ConversationKind.self, forKey: .kind) ?? .topic)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id)
        try c.encode(title, forKey: .title)
        try c.encode(createdAt, forKey: .createdAt)
        try c.encode(updatedAt, forKey: .updatedAt)
        try c.encode(timeline, forKey: .timeline)
        try c.encode(draftText, forKey: .draftText)
        try c.encode(draftAttachments, forKey: .draftAttachments)
        try c.encode(recordings, forKey: .recordings)
        try c.encodeIfPresent(lastSummary, forKey: .lastSummary)
        if kind != .topic { try c.encode(kind, forKey: .kind) }
    }

    public var isEmptyContent: Bool {
        timeline.isEmpty && draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty &&
            draftAttachments.isEmpty && recordings.isEmpty
    }

    public var summary: ConversationSummary {
        var callIDs = Set(recordings.map(\.liveSessionID))
        var imageCount = 0
        var documentCount = 0
        for entry in timeline {
            switch entry {
            case .turnMessage(let message):
                for attachment in message.attachments {
                    switch attachment.kind {
                    case .image: imageCount += 1
                    case .document: documentCount += 1
                    }
                }
            case .liveEntry(let live):
                // Typed exchanges also have a live session ID. Count a call only
                // when there is a recording, a capture offset or speech evidence.
                if let sessionID = live.sessionID {
                    if live.startSeconds != nil || live.outputMode == .audio { callIDs.insert(sessionID) }
                    if case .userSpeech = live.kind { callIDs.insert(sessionID) }
                }
                if case .userNote(_, _, true, _) = live.kind { imageCount += 1 }
            case .liveSessionCard, .modelSwitch: break
            }
        }
        let preview = timeline.reversed().lazy.compactMap { entry -> String? in
            switch entry {
            case .turnMessage(let message): return ConversationSummary.makePreview(message.text)
            case .liveEntry(let live):
                switch live.kind {
                case .model(let text, _) where live.outputMode == .text,
                     .userNote(_, let text, false, _) where live.startSeconds == nil:
                    return ConversationSummary.makePreview(text)
                default: return nil
                }
            default: return nil
            }
        }.first
        return ConversationSummary(id: id, title: title, createdAt: createdAt, updatedAt: updatedAt,
                                   messageCount: timeline.count, lastRecording: lastRecording,
                                   callCount: callIDs.count, imageCount: imageCount, documentCount: documentCount,
                                   kind: kind, lastMessagePreview: preview)
    }
}

extension LiveSessionSummary: Codable {
    private enum CodingKeys: String, CodingKey {
        case firstAudioMs, decisionP50Ms, decisionP95Ms, droppedTurns, kvPeakUsed
        case totalUnits, speakUnits, listenUnits, listenWithTailUnits, unitTotalP50Ms, unitTotalP95Ms
        case slowUnitsOver1s, medianRTF, fastRestores, fullRebuilds
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            firstAudioMs: try c.decodeIfPresent(Double.self, forKey: .firstAudioMs),
            decisionP50Ms: try c.decodeIfPresent(Double.self, forKey: .decisionP50Ms),
            decisionP95Ms: try c.decodeIfPresent(Double.self, forKey: .decisionP95Ms),
            droppedTurns: try c.decodeIfPresent(Int.self, forKey: .droppedTurns),
            kvPeakUsed: try c.decodeIfPresent(Int.self, forKey: .kvPeakUsed),
            totalUnits: try c.decodeIfPresent(UInt64.self, forKey: .totalUnits),
            speakUnits: try c.decodeIfPresent(UInt64.self, forKey: .speakUnits),
            listenUnits: try c.decodeIfPresent(UInt64.self, forKey: .listenUnits),
            listenWithTailUnits: try c.decodeIfPresent(UInt64.self, forKey: .listenWithTailUnits),
            unitTotalP50Ms: try c.decodeIfPresent(Double.self, forKey: .unitTotalP50Ms),
            unitTotalP95Ms: try c.decodeIfPresent(Double.self, forKey: .unitTotalP95Ms),
            slowUnitsOver1s: try c.decodeIfPresent(UInt64.self, forKey: .slowUnitsOver1s),
            medianRTF: try c.decodeIfPresent(Double.self, forKey: .medianRTF),
            fastRestores: try c.decodeIfPresent(UInt64.self, forKey: .fastRestores),
            fullRebuilds: try c.decodeIfPresent(UInt64.self, forKey: .fullRebuilds)
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(firstAudioMs, forKey: .firstAudioMs)
        try c.encodeIfPresent(decisionP50Ms, forKey: .decisionP50Ms)
        try c.encodeIfPresent(decisionP95Ms, forKey: .decisionP95Ms)
        try c.encodeIfPresent(droppedTurns, forKey: .droppedTurns)
        try c.encodeIfPresent(kvPeakUsed, forKey: .kvPeakUsed)
        try c.encodeIfPresent(totalUnits, forKey: .totalUnits)
        try c.encodeIfPresent(speakUnits, forKey: .speakUnits)
        try c.encodeIfPresent(listenUnits, forKey: .listenUnits)
        try c.encodeIfPresent(listenWithTailUnits, forKey: .listenWithTailUnits)
        try c.encodeIfPresent(unitTotalP50Ms, forKey: .unitTotalP50Ms)
        try c.encodeIfPresent(unitTotalP95Ms, forKey: .unitTotalP95Ms)
        try c.encodeIfPresent(slowUnitsOver1s, forKey: .slowUnitsOver1s)
        try c.encodeIfPresent(medianRTF, forKey: .medianRTF)
        try c.encodeIfPresent(fastRestores, forKey: .fastRestores)
        try c.encodeIfPresent(fullRebuilds, forKey: .fullRebuilds)
    }
}

/// Owns the UUID-keyed workspace layout. Path queries never create directories.
@MainActor
public final class ConversationPersistenceStore {
    public nonisolated let directory: URL?
    private let manager = FileManager.default
    private let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.dateEncodingStrategy = .iso8601
        return e
    }()
    private nonisolated var decoder: JSONDecoder {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .iso8601
        return d
    }

    public init(directory: URL?) { self.directory = directory }

    public nonisolated func workspaceDirectory(for id: UUID) -> URL? {
        childDirectory(id.uuidString.lowercased(), in: checkedDirectory(directory))
    }

    public func sessionsDirectory(for id: UUID) -> URL? {
        childDirectory("sessions", in: workspaceDirectory(for: id))
    }

    public func sessionDirectory(conversationID: UUID, sessionID: UUID) -> URL? {
        childDirectory(sessionID.uuidString.lowercased(), in: sessionsDirectory(for: conversationID))
    }

    public func diagnosticsDirectory(for id: UUID) -> URL? {
        childDirectory("diagnostics", in: workspaceDirectory(for: id))
    }

    public func diagnosticSessionDirectory(conversationID: UUID, sessionID: UUID) -> URL? {
        childDirectory(sessionID.uuidString.lowercased(), in: diagnosticsDirectory(for: conversationID))
    }

    public func mediaDirectory(for id: UUID) -> URL? {
        childDirectory("media", in: workspaceDirectory(for: id))
    }

    public func traceURL(for id: UUID) -> URL? {
        workspaceDirectory(for: id)?.appendingPathComponent("trace.jsonl")
    }

    public func loadIndex() -> [ConversationSummary] {
        guard let directory = checkedDirectory(directory) else { return [] }
        if let index = decode([ConversationSummary].self, at: directory.appendingPathComponent("index.json")),
           Set(index.map(\.id)).count == index.count {
            return Self.sortIndex(index)
        }
        let ids = Set(children(of: directory).compactMap { url -> UUID? in
            let stem = url.pathExtension == "json" ? url.deletingPathExtension() : url
            return UUID(uuidString: stem.lastPathComponent)
        })
        return Self.sortIndex(ids.compactMap { loadDocument(id: $0)?.summary })
    }

    /// Always pins `.ambientStream` at the top ahead of `.topic` conversations ordered by `updatedAt`.
    static func sortIndex(_ summaries: [ConversationSummary]) -> [ConversationSummary] {
        summaries.sorted { lhs, rhs in
            if lhs.isAmbientStream != rhs.isAmbientStream { return lhs.isAmbientStream }
            return lhs.updatedAt > rhs.updatedAt
        }
    }

    public nonisolated func loadDocument(id: UUID) -> ConversationDocument? {
        for url in documentURLs(for: id) {
            if let doc = decode(ConversationDocument.self, at: url), doc.id == id { return doc }
        }
        return nil
    }

    func hasStoredDocument(id: UUID) -> Bool {
        documentURLs(for: id).contains { (try? fileType(at: $0)) == .typeRegular }
    }

    public func saveDocument(_ doc: ConversationDocument) throws {
        guard directory != nil else { return }
        let workspace = try prepareWorkspace(for: doc.id)
        try encode(doc, at: workspace.appendingPathComponent("conversation.json"))
    }

    public func saveIndex(_ summaries: [ConversationSummary]) throws {
        guard directory != nil else { return }
        guard let directory = checkedDirectory(directory) else { throw invalidLocation() }
        let index = directory.appendingPathComponent("index.json")
        if summaries.isEmpty, try fileType(at: index) == nil { return }
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        try encode(summaries, at: index)
    }

    public func appendTraceEvent(_ event: ConversationTraceEvent, for id: UUID) throws {
        guard directory != nil else { return }
        let workspace = try prepareWorkspace(for: id)
        let url = workspace.appendingPathComponent("trace.jsonl")
        var line = try encoder.encode(event)
        line.append(0x0a)
        let fd = open(url.path, O_WRONLY | O_APPEND | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? handle.close() }
        var info = stat()
        guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else { throw invalidLocation() }
        try handle.write(contentsOf: line)
    }

    /// Recorder finalization may write metadata only to the session directory it already opened.
    public func saveFinalizedSession(_ recording: DualTrackRecordingRef) throws {
        let url = try existingSessionMetadataURL(for: recording)
        let previous = try readSessionMetadata(at: url)
        try encode(SessionFile(recording: recording, transcriptionSegments: previous?.transcriptionSegments), at: url)
    }

    public func persistSessionTranscription(for recording: DualTrackRecordingRef, segments: [UserTranscriptSegment]) throws {
        let url = try existingSessionMetadataURL(for: recording)
        guard var previous = try readSessionMetadata(at: url), previous.recording.id == recording.id,
              previous.recording.conversationID == recording.conversationID else { throw invalidLocation() }
        previous.recording.transcriptionState = .completed
        previous.transcriptionSegments = segments
        try encode(previous, at: url)
    }

    func saveSession(_ recording: DualTrackRecordingRef, conversationID: UUID,
                     transcriptionSegments: [UserTranscriptSegment]? = nil) throws {
        guard directory != nil else { return }
        guard hasStoredDocument(id: conversationID),
              let session = sessionDirectory(conversationID: conversationID, sessionID: recording.liveSessionID) else {
            throw invalidLocation()
        }
        try manager.createDirectory(at: session, withIntermediateDirectories: true)
        let url = session.appendingPathComponent("session.json")
        let previous = try readSessionMetadata(at: url)
        try encode(SessionFile(recording: recording, transcriptionSegments: transcriptionSegments ?? previous?.transcriptionSegments), at: url)
    }

    private func existingSessionMetadataURL(for recording: DualTrackRecordingRef) throws -> URL {
        guard let id = recording.conversationID,
              let session = sessionDirectory(conversationID: id, sessionID: recording.liveSessionID),
              try fileType(at: session) == .typeDirectory else { throw invalidLocation() }
        return session.appendingPathComponent("session.json")
    }

    private func readSessionMetadata(at url: URL) throws -> SessionFile? {
        guard let type = try fileType(at: url) else { return nil }
        guard type == .typeRegular else { throw invalidLocation() }
        return try decoder.decode(SessionFile.self, from: Data(contentsOf: url))
    }

    public func deleteWorkspace(id: UUID) throws {
        guard directory != nil else { return }
        guard let directory = checkedDirectory(directory) else { throw invalidLocation() }
        // Remove the fallback first so a deleted workspace cannot reappear through the legacy path.
        if let legacy = legacyURL(for: id, in: directory) { try removeFileIfPresent(at: legacy) }
        try reclaimWorkspace(at: directory.appendingPathComponent(id.uuidString.lowercased()))
    }

    public func deleteAllDocuments() throws {
        guard directory != nil else { return }
        guard let directory = checkedDirectory(directory) else { throw invalidLocation() }
        let files = try fileType(at: directory) == nil ? [] : manager.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil, options: []
        )
        for url in files where url.pathExtension == "json" { try removeFileIfPresent(at: url) }
        for url in files where UUID(uuidString: url.lastPathComponent) != nil {
            try reclaimWorkspace(at: url)
        }
        for url in files where url.lastPathComponent.hasPrefix(".deleted-") &&
            UUID(uuidString: String(url.lastPathComponent.dropFirst(".deleted-".count))) != nil {
            try manager.removeItem(at: url)
        }
    }

    private func prepareWorkspace(for id: UUID) throws -> URL {
        guard let workspace = workspaceDirectory(for: id), let sessions = sessionsDirectory(for: id),
              let media = mediaDirectory(for: id), let trace = traceURL(for: id) else {
            throw invalidLocation()
        }
        try manager.createDirectory(at: sessions, withIntermediateDirectories: true)
        try manager.createDirectory(at: media, withIntermediateDirectories: true)
        let traceType = try fileType(at: trace)
        guard traceType == nil || traceType == .typeRegular else { throw invalidLocation() }
        if traceType == nil {
            try Data().write(to: trace, options: .withoutOverwriting)
        }
        return workspace
    }

    private func reclaimWorkspace(at url: URL) throws {
        guard let type = try fileType(at: url) else { return }
        if type != .typeDirectory {
            try removeFileIfPresent(at: url)
            return
        }
        // Detach the whole workspace in one same-directory rename before recursive cleanup.
        let detached = url.deletingLastPathComponent().appendingPathComponent(".deleted-\(UUID().uuidString)")
        try manager.moveItem(at: url, to: detached)
        try manager.removeItem(at: detached)
    }

    private func removeFileIfPresent(at url: URL) throws {
        guard let type = try fileType(at: url), type != .typeDirectory else { return }
        try manager.removeItem(at: url)
    }

    private nonisolated func legacyURL(for id: UUID, in directory: URL?) -> URL? {
        directory?.appendingPathComponent("\(id.uuidString.lowercased()).json")
    }

    private nonisolated func documentURLs(for id: UUID) -> [URL] {
        [workspaceDirectory(for: id)?.appendingPathComponent("conversation.json"),
         legacyURL(for: id, in: checkedDirectory(directory))].compactMap { $0 }
    }

    private func children(of directory: URL) -> [URL] {
        (try? manager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)) ?? []
    }

    private nonisolated func checkedDirectory(_ url: URL?) -> URL? {
        guard let url else { return nil }
        do {
            let type = try fileType(at: url)
            return type == nil || type == .typeDirectory ? url : nil
        } catch { return nil }
    }

    private nonisolated func childDirectory(_ name: String, in parent: URL?) -> URL? {
        checkedDirectory(parent?.appendingPathComponent(name, isDirectory: true))
    }

    private nonisolated func fileType(at url: URL) throws -> FileAttributeType? {
        do { return try FileManager.default.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType }
        catch let error as CocoaError where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile { return nil }
    }

    private nonisolated func decode<T: Decodable>(_ type: T.Type, at url: URL) -> T? {
        guard (try? fileType(at: url)) == .typeRegular, let data = try? Data(contentsOf: url) else { return nil }
        return try? decoder.decode(type, from: data)
    }

    private func encode<T: Encodable>(_ value: T, at url: URL) throws {
        let type = try fileType(at: url)
        guard type == nil || type == .typeRegular else { throw invalidLocation() }
        try encoder.encode(value).write(to: url, options: .atomic)
    }

    private func invalidLocation() -> CocoaError { CocoaError(.fileWriteInvalidFileName) }
}

private struct SessionFile: Codable {
    var recording: DualTrackRecordingRef
    var transcriptionSegments: [UserTranscriptSegment]?

    private enum CodingKeys: String, CodingKey { case transcriptionSegments }

    init(recording: DualTrackRecordingRef, transcriptionSegments: [UserTranscriptSegment]?) {
        self.recording = recording
        self.transcriptionSegments = transcriptionSegments
    }

    init(from decoder: any Decoder) throws {
        recording = try DualTrackRecordingRef(from: decoder)
        let c = try decoder.container(keyedBy: CodingKeys.self)
        transcriptionSegments = try c.decodeIfPresent([UserTranscriptSegment].self, forKey: .transcriptionSegments)
    }

    func encode(to encoder: any Encoder) throws {
        // Keep flat recording keys readable by existing consumers.
        try recording.encode(to: encoder)
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(transcriptionSegments, forKey: .transcriptionSegments)
    }
}
