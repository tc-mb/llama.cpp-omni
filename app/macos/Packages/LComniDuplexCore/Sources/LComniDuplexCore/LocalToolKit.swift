import Foundation
import Observation

/// Hardware or user-controlled media channel gated by D31/Q7.
/// When the user has disabled a channel (or the app is locked / hard-paused),
/// tools requiring that channel must fail immediately with `.channelDisabledByUser`
/// without invoking their handler or reopening capture.
public enum LocalToolChannel: String, Codable, Sendable, CaseIterable, Equatable, Hashable, Identifiable {
    case microphone
    case camera
    case screen
    case systemAudio

    public var id: String { rawValue }
}

/// Static tool specification exposed to the model runtime.
/// `description` and `parametersJSONSchema` descriptions are fixed Simplified Chinese
/// (with English tool names and JSON parameter keys) per D31 / S1A-bis, so UI language
/// switches never alter model tool schemas.
public struct LocalToolDescriptor: Sendable, Equatable, Identifiable {
    public var id: String { name }
    public let name: String
    public let description: String
    public let parametersJSONSchema: String
    public let requiredChannel: LocalToolChannel?

    public init(
        name: String,
        description: String,
        parametersJSONSchema: String,
        requiredChannel: LocalToolChannel? = nil
    ) {
        self.name = name
        self.description = description
        self.parametersJSONSchema = parametersJSONSchema
        self.requiredChannel = requiredChannel
    }
}

/// Correlation metadata binding a tool call to a specific request, live session, and epoch.
public struct LocalToolEnvelope: Sendable, Equatable, Codable {
    public let requestID: UUID
    public let sessionID: String?
    public let epoch: UInt64
    public let callID: String?
    public let originUnit: UInt64?
    public let source: String
    public let timestamp: Date

    public init(
        requestID: UUID = UUID(),
        sessionID: String? = nil,
        epoch: UInt64 = 0,
        callID: String? = nil,
        originUnit: UInt64? = nil,
        source: String,
        timestamp: Date = .now
    ) {
        self.requestID = requestID
        self.sessionID = sessionID
        self.epoch = epoch
        self.callID = callID
        self.originUnit = originUnit
        self.source = source
        self.timestamp = timestamp
    }
}

/// A single invocation request dispatched through `LocalToolRegistry`.
public struct LocalToolInvocation: Sendable, Equatable {
    public let envelope: LocalToolEnvelope
    public let name: String
    public let argumentsJSON: String

    public init(envelope: LocalToolEnvelope, name: String, argumentsJSON: String = "{}") {
        self.envelope = envelope
        self.name = name
        self.argumentsJSON = argumentsJSON
    }
}

public enum LocalToolStatus: String, Codable, Sendable, Equatable, Hashable {
    case succeeded
    case failed
    case cancelled
    case staleEpoch
    case channelDisabledByUser
    case permissionDenied
    case notFound
}

/// Handler payload returned to `LocalToolRegistry` before envelope and timing are attached.
public struct LocalToolResult: Sendable, Equatable {
    public let status: LocalToolStatus
    public let outputJSON: String
    public let imageJPEG: Data?
    public let errorMessage: String?

    public init(
        status: LocalToolStatus = .succeeded,
        outputJSON: String = "{}",
        imageJPEG: Data? = nil,
        errorMessage: String? = nil
    ) {
        self.status = status
        self.outputJSON = outputJSON
        self.imageJPEG = imageJPEG
        self.errorMessage = errorMessage
    }

    public static func succeeded(outputJSON: String = "{}", imageJPEG: Data? = nil) -> LocalToolResult {
        LocalToolResult(status: .succeeded, outputJSON: outputJSON, imageJPEG: imageJPEG)
    }

    public static func failed(_ message: String, outputJSON: String = "{}") -> LocalToolResult {
        LocalToolResult(status: .failed, outputJSON: outputJSON, errorMessage: message)
    }

    public static func permissionDenied(_ message: String, outputJSON: String = "{}") -> LocalToolResult {
        LocalToolResult(status: .permissionDenied, outputJSON: outputJSON, errorMessage: message)
    }

    public static func channelDisabledByUser(_ message: String, outputJSON: String = "{}") -> LocalToolResult {
        LocalToolResult(status: .channelDisabledByUser, outputJSON: outputJSON, errorMessage: message)
    }
}

/// Completed outcome recorded by `LocalToolRegistry`.
public struct LocalToolOutcome: Sendable, Equatable, Identifiable {
    public var id: UUID { envelope.requestID }
    public let envelope: LocalToolEnvelope
    public let name: String
    public let status: LocalToolStatus
    public let outputJSON: String
    public let imageJPEG: Data?
    public let boundaryFramePath: String?
    public let errorMessage: String?
    public let durationMs: Double

    public init(
        envelope: LocalToolEnvelope,
        name: String,
        status: LocalToolStatus,
        outputJSON: String = "{}",
        imageJPEG: Data? = nil,
        boundaryFramePath: String? = nil,
        errorMessage: String? = nil,
        durationMs: Double = 0
    ) {
        self.envelope = envelope
        self.name = name
        self.status = status
        self.outputJSON = outputJSON
        self.imageJPEG = imageJPEG
        self.boundaryFramePath = boundaryFramePath
        self.errorMessage = errorMessage
        self.durationMs = durationMs
    }
}

/// Live guard readers evaluated both pre-flight and post-flight so epoch changes,
/// session ends, locks, or user channel toggles mid-flight discard late outputs.
@MainActor
public struct LocalToolExecutionContext {
    private let sessionIDProvider: @MainActor () -> String?
    private let epochProvider: @MainActor () -> UInt64
    private let channelEnabledProvider: @MainActor (LocalToolChannel) -> Bool
    private let lockedOrHardPausedProvider: @MainActor () -> Bool

    public var currentSessionID: String? { sessionIDProvider() }
    public var currentEpoch: UInt64 { epochProvider() }
    public var isLockedOrHardPaused: Bool { lockedOrHardPausedProvider() }

    public func isChannelEnabled(_ channel: LocalToolChannel) -> Bool {
        channelEnabledProvider(channel)
    }

    public init(
        currentSessionID: @escaping @MainActor () -> String? = { nil },
        currentEpoch: @escaping @MainActor () -> UInt64 = { 0 },
        isChannelEnabled: @escaping @MainActor (LocalToolChannel) -> Bool = { _ in true },
        isLockedOrHardPaused: @escaping @MainActor () -> Bool = { false }
    ) {
        self.sessionIDProvider = currentSessionID
        self.epochProvider = currentEpoch
        self.channelEnabledProvider = isChannelEnabled
        self.lockedOrHardPausedProvider = isLockedOrHardPaused
    }

    public static func forStore(
        _ store: DuplexSessionStore,
        isChannelEnabled override: (@MainActor (LocalToolChannel) -> Bool)? = nil
    ) -> LocalToolExecutionContext {
        LocalToolExecutionContext(
            currentSessionID: { [weak store] in store?.liveSessionID },
            currentEpoch: { [weak store] in store?.currentEpoch ?? 0 },
            isChannelEnabled: override ?? { [weak store] channel in store?.isToolChannelEnabled(channel) ?? false },
            isLockedOrHardPaused: { [weak store] in store?.isToolExecutionLockedOrHardPaused ?? true }
        )
    }
}

/// Engine-agnostic registry and guarded dispatcher for local on-device tools (S1B).
@MainActor
@Observable
public final class LocalToolRegistry {
    public typealias Handler = @MainActor (LocalToolInvocation) async throws -> LocalToolResult

    private struct Entry {
        let descriptor: LocalToolDescriptor
        let handler: Handler
    }

    public static let maxOutcomeHistory = 50

    @ObservationIgnored private var entries: [String: Entry] = [:]
    @ObservationIgnored private var descriptorOrder: [String] = []
    @ObservationIgnored private var activeTasks: [UUID: Task<LocalToolResult, any Error>] = [:]
    @ObservationIgnored private var activeTaskChannels: [UUID: LocalToolChannel] = [:]

    /// Bounded chronological history of recent tool executions (at most `maxOutcomeHistory`).
    public var lastToolOutcomes: [LocalToolOutcome] = []

    /// Registered tool descriptors in registration order (revision-tracked for SwiftUI observation).
    public private(set) var descriptors: [LocalToolDescriptor] = []

    public init() {}

    public func register(_ descriptor: LocalToolDescriptor, handler: @escaping Handler) {
        if entries[descriptor.name] == nil {
            descriptorOrder.append(descriptor.name)
        }
        entries[descriptor.name] = Entry(descriptor: descriptor, handler: handler)
        descriptors = descriptorOrder.compactMap { entries[$0]?.descriptor }
    }

    public func descriptor(named name: String) -> LocalToolDescriptor? {
        entries[name]?.descriptor
    }

    public var hasActiveTasks: Bool { !activeTasks.isEmpty }

    /// Serializes registered descriptors in fixed single-language OpenAI/Qwen3 function-schema JSON array format.
    /// Pass `excludingChannels` (e.g. `[.camera, .screen]` on audio-only sessions) to omit tools whose channel
    /// cannot be satisfied by the active runtime.
    public func qwen3ToolsJSON(excludingChannels: Set<LocalToolChannel> = []) -> String {
        let filtered = excludingChannels.isEmpty
            ? descriptors
            : descriptors.filter { descriptor in
                guard let channel = descriptor.requiredChannel else { return true }
                return !excludingChannels.contains(channel)
            }
        guard !filtered.isEmpty else { return "" }
        let items: [[String: Any]] = filtered.map { descriptor in
            let params: Any = {
                guard let data = descriptor.parametersJSONSchema.data(using: .utf8),
                      let parsed = try? JSONSerialization.jsonObject(with: data) else {
                    return ["type": "object", "properties": [String: Any]()] as [String: Any]
                }
                return parsed
            }()
            return [
                "type": "function",
                "function": [
                    "name": descriptor.name,
                    "description": descriptor.description,
                    "parameters": params
                ] as [String: Any]
            ]
        }
        guard let data = try? JSONSerialization.data(withJSONObject: items, options: [.sortedKeys, .withoutEscapingSlashes]),
              let encoded = String(data: data, encoding: .utf8) else {
            return "[]"
        }
        return encoded
    }

    @discardableResult
    public func execute(_ invocation: LocalToolInvocation, context: LocalToolExecutionContext) async -> LocalToolOutcome {
        let startNs = DuplexMonotonicClock.nowNanoseconds()
        func elapsedMs() -> Double {
            let now = DuplexMonotonicClock.nowNanoseconds()
            return now >= startNs ? Double(now - startNs) / 1_000_000.0 : 0
        }

        guard let entry = entries[invocation.name] else {
            return record(LocalToolOutcome(
                envelope: invocation.envelope,
                name: invocation.name,
                status: .notFound,
                errorMessage: "Tool '\(invocation.name)' is not registered.",
                durationMs: elapsedMs()
            ))
        }

        // 1. User-disabled channel / lock / hard-pause guard (D31/Q7).
        if let channel = entry.descriptor.requiredChannel,
           context.isLockedOrHardPaused || !context.isChannelEnabled(channel) {
            return record(LocalToolOutcome(
                envelope: invocation.envelope,
                name: invocation.name,
                status: .channelDisabledByUser,
                errorMessage: context.isLockedOrHardPaused
                    ? "Channel '\(channel.rawValue)' is temporarily unavailable because the session is locked or paused."
                    : "Channel '\(channel.rawValue)' is disabled by the user in Settings.",
                durationMs: elapsedMs()
            ))
        }

        // 2. Pre-flight session & epoch guard.
        if isStale(invocation.envelope, context: context) {
            return record(LocalToolOutcome(
                envelope: invocation.envelope,
                name: invocation.name,
                status: .staleEpoch,
                errorMessage: "Invocation session or epoch no longer matches the active session.",
                durationMs: elapsedMs()
            ))
        }

        // 3. Cooperative cancellation before starting.
        if Task.isCancelled {
            return record(LocalToolOutcome(
                envelope: invocation.envelope,
                name: invocation.name,
                status: .cancelled,
                errorMessage: "Invocation was cancelled.",
                durationMs: elapsedMs()
            ))
        }

        let requestID = invocation.envelope.requestID
        let handler = entry.handler
        let task = Task<LocalToolResult, any Error> { @MainActor in
            try Task.checkCancellation()
            return try await handler(invocation)
        }
        activeTasks[requestID]?.cancel()
        activeTasks[requestID] = task
        if let channel = entry.descriptor.requiredChannel {
            activeTaskChannels[requestID] = channel
        }
        defer {
            if activeTasks[requestID] == task {
                activeTasks.removeValue(forKey: requestID)
                activeTaskChannels.removeValue(forKey: requestID)
            }
        }

        let outcome: LocalToolOutcome
        do {
            let result = try await withTaskCancellationHandler {
                try await task.value
            } onCancel: {
                task.cancel()
            }

            if Task.isCancelled || task.isCancelled || result.status == .cancelled {
                outcome = LocalToolOutcome(
                    envelope: invocation.envelope,
                    name: invocation.name,
                    status: .cancelled,
                    errorMessage: result.errorMessage ?? "Invocation was cancelled.",
                    durationMs: elapsedMs()
                )
            } else if isStale(invocation.envelope, context: context) {
                // Post-flight epoch guard: discard late output and image payload.
                outcome = LocalToolOutcome(
                    envelope: invocation.envelope,
                    name: invocation.name,
                    status: .staleEpoch,
                    outputJSON: "{}",
                    imageJPEG: nil,
                    errorMessage: "Session or epoch changed before tool completion; late output discarded.",
                    durationMs: elapsedMs()
                )
            } else if let channel = entry.descriptor.requiredChannel,
                      context.isLockedOrHardPaused || !context.isChannelEnabled(channel) {
                // Post-flight channel/lock guard: discard late media captured across a pause/lock boundary.
                outcome = LocalToolOutcome(
                    envelope: invocation.envelope,
                    name: invocation.name,
                    status: .channelDisabledByUser,
                    outputJSON: "{}",
                    imageJPEG: nil,
                    errorMessage: "Channel '\(channel.rawValue)' was disabled, locked, or paused before completion.",
                    durationMs: elapsedMs()
                )
            } else {
                outcome = LocalToolOutcome(
                    envelope: invocation.envelope,
                    name: invocation.name,
                    status: result.status,
                    outputJSON: result.outputJSON,
                    imageJPEG: result.imageJPEG,
                    errorMessage: result.errorMessage,
                    durationMs: elapsedMs()
                )
            }
        } catch is CancellationError {
            outcome = LocalToolOutcome(
                envelope: invocation.envelope,
                name: invocation.name,
                status: .cancelled,
                errorMessage: "Invocation was cancelled.",
                durationMs: elapsedMs()
            )
        } catch {
            if Task.isCancelled || task.isCancelled {
                outcome = LocalToolOutcome(
                    envelope: invocation.envelope,
                    name: invocation.name,
                    status: .cancelled,
                    errorMessage: "Invocation was cancelled.",
                    durationMs: elapsedMs()
                )
            } else if isStale(invocation.envelope, context: context) {
                outcome = LocalToolOutcome(
                    envelope: invocation.envelope,
                    name: invocation.name,
                    status: .staleEpoch,
                    errorMessage: "Session or epoch changed before tool completion; late error discarded.",
                    durationMs: elapsedMs()
                )
            } else {
                outcome = LocalToolOutcome(
                    envelope: invocation.envelope,
                    name: invocation.name,
                    status: .failed,
                    errorMessage: error.localizedDescription,
                    durationMs: elapsedMs()
                )
            }
        }

        return record(outcome)
    }

    public func cancel(requestID: UUID) {
        activeTasks[requestID]?.cancel()
    }

    public func cancelAll() {
        for task in activeTasks.values {
            task.cancel()
        }
    }

    public func cancel(forChannel channel: LocalToolChannel) {
        for (requestID, taskChannel) in activeTaskChannels where taskChannel == channel {
            activeTasks[requestID]?.cancel()
        }
    }

    public func clearHistory() {
        lastToolOutcomes.removeAll()
    }

    private func isStale(_ envelope: LocalToolEnvelope, context: LocalToolExecutionContext) -> Bool {
        guard let expectedSession = envelope.sessionID else { return false }
        return context.currentSessionID != expectedSession || context.currentEpoch != envelope.epoch
    }

    private func record(_ outcome: LocalToolOutcome) -> LocalToolOutcome {
        lastToolOutcomes.append(outcome)
        if lastToolOutcomes.count > Self.maxOutcomeHistory {
            lastToolOutcomes.removeFirst(lastToolOutcomes.count - Self.maxOutcomeHistory)
        }
        return outcome
    }
}
