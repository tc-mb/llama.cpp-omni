import Foundation

public struct MediaAssetRef: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    public let originalFilename: String
    public let storedFilename: String?
    public let thumbnailFilename: String?
    public let kind: TurnAttachment.Kind
    public let byteCount: UInt64
    public let pixelWidth: Int?
    public let pixelHeight: Int?
    public let createdAt: Date

    public init(id: UUID = UUID(), originalFilename: String, storedFilename: String? = nil,
                thumbnailFilename: String? = nil, kind: TurnAttachment.Kind, byteCount: UInt64,
                pixelWidth: Int? = nil, pixelHeight: Int? = nil, createdAt: Date = .now) {
        self.id = id
        self.originalFilename = originalFilename
        self.storedFilename = storedFilename
        self.thumbnailFilename = thumbnailFilename
        self.kind = kind
        self.byteCount = byteCount
        self.pixelWidth = pixelWidth
        self.pixelHeight = pixelHeight
        self.createdAt = createdAt
    }
}

/// I5: owns only in-memory bytes, with no persistence dependency.
@MainActor
public final class TemporaryMediaVault {
    private var assets: [UUID: Data] = [:]

    public init() {}

    public subscript(id: UUID) -> Data? {
        get { assets[id] }
        set { assets[id] = newValue }
    }

    public func clear() { assets.removeAll() }
}

/// Top-level persistent container kind (`information-architecture.md`).
/// `.ambientStream` is the single always-present pinned Today / Ambient Stream container.
public enum ConversationKind: String, Codable, Sendable, Equatable {
    case topic
    case ambientStream
}

public enum ConversationTraceEvent: Identifiable, Codable, Sendable, Equatable {
    case turnCompleted(messageID: UUID, timestamp: Date = .now, id: UUID = UUID())
    case modelSwitched(ModelSwitchEvent)
    case liveSessionStarted(sessionID: UUID, timestamp: Date = .now, id: UUID = UUID())
    case liveSessionEnded(sessionID: UUID, timestamp: Date = .now, id: UUID = UUID())
    case specialistDispatched(messageID: UUID, step: SpecialistDispatchStep, timestamp: Date = .now, id: UUID = UUID())

    public var id: UUID {
        switch self {
        case .turnCompleted(_, _, let id), .liveSessionStarted(_, _, let id), .liveSessionEnded(_, _, let id),
             .specialistDispatched(_, _, _, let id): id
        case .modelSwitched(let event): event.id
        }
    }
}

public enum ConversationFlowStage: Sendable, Equatable {
    case textBlock([TurnMessage])
    case modelSwitch(ModelSwitchEvent)
    case liveCallBlock(sessionID: UUID?, recording: DualTrackRecordingRef?)
}

public enum ConversationFlowBuilder {
    private static func hasVoiceEvidence(_ entry: LiveTranscriptEntry) -> Bool {
        if entry.startSeconds != nil || entry.outputMode == .audio { return true }
        switch entry.kind {
        case .userSpeech, .gap: return true
        case .model where entry.outputMode == nil: return true
        default: return false
        }
    }

    private static func textMessage(from entry: LiveTranscriptEntry) -> TurnMessage? {
        switch entry.kind {
        case .userNote(_, let text, _, let asset):
            let attachments = asset.map {
                [TurnAttachment(filename: $0.originalFilename, kind: $0.kind, byteCount: $0.byteCount, asset: $0)]
            } ?? []
            return TurnMessage(
                id: entry.id,
                role: .user,
                modelID: ModelCatalog.omni5.id,
                modelShortName: ModelCatalog.omni5.shortName,
                text: text,
                attachments: attachments,
                createdAt: entry.createdAt ?? .distantPast
            )
        case .model(let text, let interrupted):
            return TurnMessage(
                id: entry.id,
                role: .assistant,
                modelID: ModelCatalog.omni5.id,
                modelShortName: ModelCatalog.omni5.shortName,
                text: text,
                wasCancelled: interrupted,
                createdAt: entry.createdAt ?? .distantPast
            )
        default:
            return nil
        }
    }

    public static func build(from timeline: [TimelineEntry], recordings: [DualTrackRecordingRef] = []) -> [ConversationFlowStage] {
        let cards = timeline.compactMap { entry -> DualTrackRecordingRef? in
            guard case .liveSessionCard(let recording) = entry else { return nil }
            return recording
        }
        let recordedSessions = Set(cards.map(\.liveSessionID))
        var recordingIDs = Set(cards.map(\.id))
        let unbound = recordings.filter { !recordedSessions.contains($0.liveSessionID) && recordingIDs.insert($0.id).inserted }
        let entrySessions = Set(timeline.compactMap { entry -> UUID? in
            guard case .liveEntry(let live) = entry else { return nil }
            return live.sessionID
        })
        let bySession = Dictionary(unbound.map { ($0.liveSessionID, $0) }, uniquingKeysWith: { first, _ in first })
        var voiceSessions = recordedSessions.union(bySession.keys)
        for item in timeline {
            if case .liveEntry(let live) = item, let sessionID = live.sessionID, hasVoiceEvidence(live) {
                voiceSessions.insert(sessionID)
            }
        }
        var legacy = unbound.lazy.filter { !entrySessions.contains($0.liveSessionID) }.makeIterator()
        var stages: [ConversationFlowStage] = []
        var text: [TurnMessage] = []
        var emittedSessions: Set<UUID> = []
        var inLegacyCall = false

        func flushText() {
            guard !text.isEmpty else { return }
            stages.append(.textBlock(text))
            text.removeAll()
        }

        for entry in timeline {
            switch entry {
            case .turnMessage(let message):
                inLegacyCall = false
                text.append(message)
            case .modelSwitch(let event):
                inLegacyCall = false
                flushText()
                stages.append(.modelSwitch(event))
            case .liveSessionCard(let recording):
                inLegacyCall = false
                flushText()
                if emittedSessions.insert(recording.liveSessionID).inserted {
                    stages.append(.liveCallBlock(sessionID: recording.liveSessionID, recording: recording))
                }
            case .liveEntry(let entry):
                if let sessionID = entry.sessionID {
                    inLegacyCall = false
                    if voiceSessions.contains(sessionID) {
                        if !recordedSessions.contains(sessionID), emittedSessions.insert(sessionID).inserted {
                            flushText()
                            stages.append(.liveCallBlock(sessionID: sessionID, recording: bySession[sessionID]))
                        }
                    } else if let message = textMessage(from: entry) {
                        text.append(message)
                    }
                } else if !inLegacyCall {
                    flushText()
                    stages.append(.liveCallBlock(sessionID: nil, recording: legacy.next()))
                    inLegacyCall = true
                }
            }
        }
        flushText()
        while let recording = legacy.next() { stages.append(.liveCallBlock(sessionID: nil, recording: recording)) }
        return stages
    }
}
