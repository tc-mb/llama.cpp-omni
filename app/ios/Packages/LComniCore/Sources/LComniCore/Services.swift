import Foundation

// Everything the app does outside the model. `Engine` and `ModelStore` stay the seam for inference; these are the
// seams for the rest. Each has a real rule in `AppModel` already, so connecting one means swapping it in `AppServices`.

public enum ServiceError: Error, Hashable, Sendable {
    /// No implementation yet. Rules turn this into "这项还没接入" and change nothing.
    case notConnected
    case unavailable, network, unreadableFile
}

/// System features only: nothing here runs a model, because nothing computes in the background.
public protocol SystemActionService: Sendable {
    func scheduleNotification(when: String?, text: String, conversationID: UUID) async throws
    func writeMemo(_ text: String) async throws
}

/// The file format is undecided, so it stays behind this.
public protocol ArchiveService: Sendable {
    var isConnected: Bool { get }
    func export(_ conversations: [Conversation]) async throws -> URL
    /// Throws `ServiceError.unreadableFile` for anything this app did not write.
    func read(_ file: URL) async throws -> [Conversation]
}

public protocol AppLockService: Sendable {
    /// False means the app never locks, so a missing implementation cannot shut anyone out.
    var isAvailable: Bool { get }
    func authenticate() async -> Bool
}

public enum ThermalLevel: Int, Comparable, Sendable {
    case nominal, warm, hot

    public static func < (a: ThermalLevel, b: ThermalLevel) -> Bool { a.rawValue < b.rawValue }
}

public enum DeviceCondition: Hashable, Sendable {
    case screenCaptured(Bool)
    case thermal(ThermalLevel)
}

public protocol DeviceConditionService: Sendable {
    var updates: AsyncStream<DeviceCondition> { get }
}

public struct AppServices: Sendable {
    public var actions: any SystemActionService
    public var archive: any ArchiveService
    public var lock: any AppLockService
    public var conditions: any DeviceConditionService

    public init(
        actions: any SystemActionService = UnconnectedServices(),
        archive: any ArchiveService = UnconnectedServices(),
        lock: any AppLockService = UnconnectedServices(),
        conditions: any DeviceConditionService = UnconnectedServices()
    ) {
        self.actions = actions
        self.archive = archive
        self.lock = lock
        self.conditions = conditions
    }

    public static let unconnected = AppServices()

    /// Pretends everything works, so the screens behind each service can be walked. `-stub services` turns it on.
    public static func demo(conditions: [DeviceCondition] = [], lockPasses: Bool = true) -> AppServices {
        let demo = DemoServices(conditions: conditions, lockPasses: lockPasses)
        return AppServices(actions: demo, archive: demo, lock: demo, conditions: demo)
    }
}

/// What ships until a service is written: every action reports `notConnected`, and nothing locks or leaves the device.
public struct UnconnectedServices: SystemActionService, ArchiveService, AppLockService, DeviceConditionService {
    public init() {}

    public func scheduleNotification(when: String?, text: String, conversationID: UUID) async throws { throw ServiceError.notConnected }
    public func writeMemo(_ text: String) async throws { throw ServiceError.notConnected }

    public var isConnected: Bool { false }
    public func export(_ conversations: [Conversation]) async throws -> URL { throw ServiceError.notConnected }
    public func read(_ file: URL) async throws -> [Conversation] { throw ServiceError.notConnected }

    public var isAvailable: Bool { false }
    public func authenticate() async -> Bool { false }

    public var updates: AsyncStream<DeviceCondition> { AsyncStream { $0.finish() } }
}

/// Nothing here reaches a network or the system. It only makes the states reachable.
public actor DemoServices: SystemActionService, ArchiveService, AppLockService, DeviceConditionService {
    private let conditions: [DeviceCondition]
    private let lockPasses: Bool

    public init(conditions: [DeviceCondition] = [], lockPasses: Bool = true) {
        self.conditions = conditions
        self.lockPasses = lockPasses
    }

    public func scheduleNotification(when: String?, text: String, conversationID: UUID) async throws {}
    public func writeMemo(_ text: String) async throws {}

    public nonisolated var isConnected: Bool { true }
    public func export(_ conversations: [Conversation]) throws -> URL {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("LComni 对话.json")
        try JSONEncoder().encode(conversations).write(to: file, options: .atomic)
        return file
    }
    public func read(_ file: URL) throws -> [Conversation] {
        let scoped = file.startAccessingSecurityScopedResource()
        defer { if scoped { file.stopAccessingSecurityScopedResource() } }
        guard let data = try? Data(contentsOf: file), let conversations = try? JSONDecoder().decode([Conversation].self, from: data) else {
            throw ServiceError.unreadableFile
        }
        return conversations
    }

    public nonisolated var isAvailable: Bool { true }
    public func authenticate() -> Bool { lockPasses }

    public nonisolated var updates: AsyncStream<DeviceCondition> {
        let conditions = conditions
        return AsyncStream { continuation in
            conditions.forEach { continuation.yield($0) }
            continuation.finish()
        }
    }
}
