import Foundation

// The contract is docs/11-client-architecture.md. Web mirrors it in apps/web/src/engine/types.ts.

/// nil means the value could not be read, which is different from zero.
public struct DeviceProfile: Hashable, Sendable {
    public var canRun: Bool
    /// False when the engine or server does not answer right now, which a retry can fix. `canRun` is about the device.
    public var isResponding: Bool
    public var memoryGB: Double?
    public var freeStorageGB: Double?

    public init(canRun: Bool, isResponding: Bool = true, memoryGB: Double? = nil, freeStorageGB: Double? = nil) {
        self.canRun = canRun
        self.isResponding = isResponding
        self.memoryGB = memoryGB
        self.freeStorageGB = freeStorageGB
    }
}

/// Opaque handle to an image the engine already encoded.
public struct PreparedImage: Hashable, Sendable {
    public var id: UUID

    public init(id: UUID = UUID()) { self.id = id }
}

public enum EngineError: Error, Hashable, Sendable {
    case unavailable, outOfMemory, network, notInstalled
    /// The picture reached the engine but could not be decoded. Separate from `notInstalled`, which
    /// is about the model, so the screen can say which of the two is wrong.
    case unreadableImage
}

public enum GenerationEvent: Hashable, Sendable {
    case text(delta: String)
    /// Chain of thought, streamed before the answer when 思考模式 is on. Dimmed and collapsible.
    case reasoning(delta: String)
    case memory(text: String)
    case action(kind: ActionKind, when: String?, text: String)
    case cut(reason: CutReason)
    /// Decode speed while the answer is still streaming, from a short trailing window rather than
    /// the running average: the first tokens after a long prefill would otherwise pin the number
    /// low for the rest of the answer. Decode only — prefill is a separate phase and a separate
    /// cost, and mixing the two is what made the finished number read far slower than the phone
    /// actually generates.
    case speed(tokensPerSecond: Double)
    case done(tokensPerSecond: Double, seconds: Double)
}

public struct GenerateRequest: Hashable, Sendable {
    public struct Message: Hashable, Sendable {
        public enum Role: String, Sendable { case user, assistant }

        public var role: Role
        public var text: String
        public var images: [PreparedImage]

        public init(role: Role, text: String, images: [PreparedImage] = []) {
            self.role = role
            self.text = text
            self.images = images
        }
    }

    public var modelID: String
    public var system: String
    public var messages: [Message]
    public var params: GenerationParams
    public var thinking: Bool
    public var highDetail: Bool
    /// False in temporary chats or with memory off: the model has to say it cannot remember.
    public var canRemember: Bool
    /// Decode past the end-of-sequence token. Used by the throughput probe: a configuration that
    /// degenerates early would otherwise be measured over a short, cold-window generation and look
    /// slower than one that runs long, which is a property of the sampling, not of the top-k.
    public var ignoreEOS: Bool

    public init(modelID: String, system: String, messages: [Message], params: GenerationParams, thinking: Bool, highDetail: Bool, canRemember: Bool, ignoreEOS: Bool = false) {
        self.modelID = modelID
        self.system = system
        self.messages = messages
        self.params = params
        self.thinking = thinking
        self.highDetail = highDetail
        self.canRemember = canRemember
        self.ignoreEOS = ignoreEOS
    }
}

/// One instance per place. `AppModel` picks by the user's choice and never falls over to the other.
public protocol Engine: Sendable {
    func probe() async -> DeviceProfile
    /// Throws `EngineError.outOfMemory` when the model does not fit; the rules layer restores the previous one.
    func load(optionID: String) async throws
    func unload() async
    func prepareImage(_ file: URL) async throws -> PreparedImage
    /// Cancelling the consuming task cancels generation. Text already produced stays in the reply.
    func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerationEvent, any Error>
}

/// Which on-disk shape the routed experts are packed in, because an engine reads one and not the
/// other. `layout` is `les.moe.layout`, the one this tree's loader implements and the one the Hub
/// file uses; `descriptor` is the newer `les.moe.descriptor` from the private checkout.
///
/// The app offers a model only when the linked engine reads that packing — a 15 GB download that
/// opens with `notInstalled` is worse than a model that was never listed.
public enum ExpertLayout: String, Codable, Sendable, CaseIterable {
    case layout, descriptor
}

/// An engine whose context window is decided by the rules layer, so the "运行方式" presets reach it.
/// Called right before `load`. Native only; the Web engine fixes its own context size.
public protocol ContextSizedEngine: Sendable {
    func setContextLength(_ tokens: Int) async
}

public enum DownloadStatus: String, Sendable {
    case running, paused, waitingForWiFi, failed, verifying, badFile, finished
}

public struct DownloadUpdate: Hashable, Sendable {
    public var fraction: Double
    public var status: DownloadStatus

    public init(fraction: Double, status: DownloadStatus) {
        self.fraction = fraction
        self.status = status
    }
}

public protocol DownloadHandle: Sendable {
    var updates: AsyncStream<DownloadUpdate> { get }
    func pause() async
    /// Also retries after a failure and starts over after a bad file.
    func resume(allowsCellular: Bool) async
    func cancel() async
}

public protocol ModelStore: Sendable {
    func catalog(device: DeviceProfile) async -> [ModelOption]
    func installed() async -> [String]
    func download(optionID: String, allowsCellular: Bool) async -> any DownloadHandle
    func remove(optionID: String) async
    /// Bytes of an unfinished download, 0 when there is none. A download that was interrupted keeps
    /// its partial file, so the rows can offer to resume it or to throw it away — without this the
    /// only way to reclaim that space was to start the download again and cancel it.
    func partial(optionID: String) async -> Int64
    /// Deletes the unfinished download and keeps anything installed.
    func discardPartial(optionID: String) async
}

public extension ModelStore {
    func partial(optionID: String) async -> Int64 { 0 }
    func discardPartial(optionID: String) async {}
}
