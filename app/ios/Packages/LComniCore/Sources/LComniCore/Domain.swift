import Foundation

public struct Attachment: Identifiable, Codable, Hashable, Sendable {
    public enum Kind: String, Codable, Sendable { case image, video, file }

    public var id: UUID
    public var kind: Kind
    public var name: String
    public var byteCount: Int64
    /// File name under `AppPaths.attachments`. Absolute paths would break when the container moves.
    public var storedFileName: String?

    public init(id: UUID = UUID(), kind: Kind, name: String, byteCount: Int64, storedFileName: String? = nil) {
        self.id = id
        self.kind = kind
        self.name = name
        self.byteCount = byteCount
        self.storedFileName = storedFileName
    }

    public var fileURL: URL? { storedFileName.map { AppPaths.attachments.appendingPathComponent($0) } }
}

public struct UserMessage: Identifiable, Codable, Hashable, Sendable {
    public var id = UUID()
    public var text: String
    public var attachments: [Attachment]
    public var failed: Bool

    public init(text: String, attachments: [Attachment] = [], failed: Bool = false) {
        self.text = text
        self.attachments = attachments
        self.failed = failed
    }
}

public enum CutReason: String, Codable, Sendable {
    case length, interrupted
}

public struct ReplyStats: Codable, Hashable, Sendable {
    public var tokensPerSecond: Double
    public var seconds: Double

    public init(tokensPerSecond: Double, seconds: Double) {
        self.tokensPerSecond = tokensPerSecond
        self.seconds = seconds
    }
}

public struct AssistantMessage: Identifiable, Codable, Hashable, Sendable {
    public var id = UUID()
    public var text = ""
    /// What the model thought before answering. Nil when 思考模式 was off or the model said nothing.
    public var reasoning: String?
    /// Which model answered, so an upgrade from vision to omni keeps old replies attributable.
    public var modelName: String?
    public var stopped = false
    public var cut: CutReason?
    /// Decode speed while this reply is still streaming. Cleared when `stats` arrives, so the
    /// finished message shows one number, not a stale live one.
    public var liveSpeed: Double?
    public var stats: ReplyStats?

    public init(modelName: String? = nil) { self.modelName = modelName }
}

public struct MemoryLine: Identifiable, Codable, Hashable, Sendable {
    public var id = UUID()
    public var text: String

    public init(text: String) { self.text = text }
}

public enum CardState: String, Codable, Sendable {
    case pending, accepted, declined
}

public enum ActionKind: String, Codable, Sendable {
    case notify, memo
}

public struct ActionCard: Identifiable, Codable, Hashable, Sendable {
    public var id = UUID()
    public var kind: ActionKind
    public var when: String?
    public var text: String
    public var state = CardState.pending

    public init(kind: ActionKind, when: String?, text: String) {
        self.kind = kind
        self.when = when
        self.text = text
    }
}

/// One entry in a conversation. New kinds arrive with later stages (live sessions first),
/// so `Conversation` drops types it cannot read instead of failing the whole file.
public enum ThreadItem: Identifiable, Hashable, Sendable {
    case user(UserMessage)
    case assistant(AssistantMessage)
    case memory(MemoryLine)
    case action(ActionCard)

    public var id: UUID {
        switch self {
        case .user(let m): m.id
        case .assistant(let m): m.id
        case .memory(let m): m.id
        case .action(let m): m.id
        }
    }
}

extension ThreadItem: Codable {
    private enum TypeKey: String, CodingKey { case type }

    public init(from decoder: any Decoder) throws {
        let type = try decoder.container(keyedBy: TypeKey.self).decode(String.self, forKey: .type)
        switch type {
        case "user": self = .user(try UserMessage(from: decoder))
        case "assistant": self = .assistant(try AssistantMessage(from: decoder))
        case "memory": self = .memory(try MemoryLine(from: decoder))
        case "action": self = .action(try ActionCard(from: decoder))
        default:
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "Unknown item type \(type)"))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: TypeKey.self)
        switch self {
        case .user(let m): try container.encode("user", forKey: .type); try m.encode(to: encoder)
        case .assistant(let m): try container.encode("assistant", forKey: .type); try m.encode(to: encoder)
        case .memory(let m): try container.encode("memory", forKey: .type); try m.encode(to: encoder)
        case .action(let m): try container.encode("action", forKey: .type); try m.encode(to: encoder)
        }
    }
}

public struct Conversation: Identifiable, Codable, Hashable, Sendable {
    public var id = UUID()
    public var title = ""
    public var autoTitle = true
    public var isTemporary = false
    public var items: [ThreadItem] = []
    public var updatedAt = Date()
    public var hasUnread = false
    /// Names of files sent here, shown in the conversation details.
    public var sources: [String] = []
    /// Kept at the top of the history list regardless of when it was last used.
    public var isPinned = false

    public init(isTemporary: Bool = false) {
        self.isTemporary = isTemporary
    }

    public var isBlank: Bool { items.isEmpty }
    /// A blank conversation nobody has named; the title shows the model instead.
    public var isFresh: Bool { isBlank && autoTitle }

    private enum CodingKeys: String, CodingKey {
        case id, title, autoTitle, isTemporary, items, updatedAt, hasUnread, sources, isPinned
    }

    private struct Lossy: Decodable {
        let item: ThreadItem?
        init(from decoder: any Decoder) throws { item = try? ThreadItem(from: decoder) }
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        title = try c.decode(String.self, forKey: .title)
        autoTitle = try c.decode(Bool.self, forKey: .autoTitle)
        isTemporary = try c.decode(Bool.self, forKey: .isTemporary)
        items = try c.decode([Lossy].self, forKey: .items).compactMap(\.item)
        updatedAt = try c.decode(Date.self, forKey: .updatedAt)
        hasUnread = try c.decodeIfPresent(Bool.self, forKey: .hasUnread) ?? false
        sources = try c.decodeIfPresent([String].self, forKey: .sources) ?? []
        isPinned = try c.decodeIfPresent(Bool.self, forKey: .isPinned) ?? false
    }
}

public enum ModelKind: String, Codable, Sendable {
    case vision, omni, text
}

public enum Capability: String, Codable, Sendable {
    case image, video, audio, speech, live
}

/// One downloadable choice. The backend reads the hardware and lists what this device can pick,
/// so name, size and spec words are data rather than constants in the UI.
public struct ModelOption: Identifiable, Hashable, Sendable {
    public var id: String
    public var modelID: String
    public var name: String
    public var shortName: String
    public var kind: ModelKind
    public var capabilities: [Capability]
    public var specLabel: String
    public var specTag: String
    public var sizeGB: Double
    public var memoryGB: Double
    public var isRecommended: Bool
    public var loadSeconds: Int
    /// Set when the routed experts are read from disk on demand instead of held in memory. Then
    /// `memoryGB` is the resident part plus the decode window — not `sizeGB` — and the engine has to
    /// read this particular packing of them.
    public var expertLayout: ExpertLayout?
    /// Whether this model is one the app itself offers, as opposed to a folder that happens to be
    /// in the container.
    ///
    /// Anything copied into `Models/` becomes selectable, which is how side-loading and the
    /// `install-model.sh` path work. But a folder left over from development also becomes
    /// selectable — and, without this flag, auto-loadable on every launch: a stale 11 GB test model
    /// was being mapped before the first frame, which is what made startup slow. Only listed models
    /// are loaded without being asked for.
    public var isListed: Bool

    public init(id: String, modelID: String, name: String, shortName: String, kind: ModelKind, capabilities: [Capability], specLabel: String, specTag: String, sizeGB: Double, memoryGB: Double, isRecommended: Bool, loadSeconds: Int, expertLayout: ExpertLayout? = nil, isListed: Bool = true) {
        self.id = id
        self.modelID = modelID
        self.name = name
        self.shortName = shortName
        self.kind = kind
        self.capabilities = capabilities
        self.specLabel = specLabel
        self.specTag = specTag
        self.sizeGB = sizeGB
        self.memoryGB = memoryGB
        self.isRecommended = isRecommended
        self.loadSeconds = loadSeconds
        self.expertLayout = expertLayout
        self.isListed = isListed
    }
}

