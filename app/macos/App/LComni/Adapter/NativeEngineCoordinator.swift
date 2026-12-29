import Darwin
import Foundation
import llama

/// Process-wide invariant coordinator for native `llama`, `mtmd`, and `omni` runtimes.
///
/// Enforced invariants (never violated):
/// 1. `llama_backend_init()` and process log callbacks are initialized exactly once by this owner;
///    `llama_backend_free()` is NEVER called on model unload.
/// 2. `setenv("LLAMA_MOE_*", ...)` is NEVER called; all LES parameters are configured per model via
///    `llama_model_params`.
/// 3. At most one O5 `omni_ios_session` may exist in the process at any time.
/// 4. Native inference operations are serialized, and specialist turns are rejected while an O5
///    duplex call is active.
/// 5. Cancellation tokens (`EngineCancellationToken`) are lock-protected and polled off-actor (`I4`)
///    so cancellation never queues behind a blocking decode turn.
/// 6. Load crash-guard markers (`NativeLoadMarker`, `I6`) cover both O5 and in-process specialist loads
///    without ever recording model paths or user content.
nonisolated final class EngineCancellationToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false

    init() {}

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    func reset() {
        lock.lock()
        cancelled = false
        lock.unlock()
    }

    /// C-compatible `ggml_abort_callback` bound to an unretained `EngineCancellationToken` pointer.
    static let cAbortCallback: @convention(c) (UnsafeMutableRawPointer?) -> Bool = { userData in
        guard let userData else { return false }
        let token = Unmanaged<EngineCancellationToken>.fromOpaque(userData).takeUnretainedValue()
        return token.isCancelled
    }
}

/// I6 generalized crash-guard marker for native model loads (O5 and in-process specialists).
/// Stores only a short opaque model/profile tag (never a filesystem path or conversation text).
nonisolated struct NativeLoadMarker: Sendable, Equatable {
    let url: URL
    let tag: String

    init(url: URL, tag: String) {
        self.url = url
        self.tag = tag
    }

    static func specialistMarker(in directory: URL, profileID: String) -> NativeLoadMarker {
        let sanitized = profileID.map { ch -> Character in
            (ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_")) ? ch : "_"
        }
        return NativeLoadMarker(
            url: directory.appendingPathComponent("native-loading-\(String(sanitized))"),
            tag: profileID
        )
    }

    func begin() throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try Data(tag.utf8).write(to: url, options: .atomic)
    }

    func clear() {
        try? FileManager.default.removeItem(at: url)
    }

    func peekTag() -> String? {
        guard let data = try? Data(contentsOf: url),
              let text = String(data: data, encoding: .utf8),
              !text.isEmpty
        else { return nil }
        return text
    }

    /// Removes the marker if present and returns `true` when a prior load terminated abnormally.
    func consume() -> Bool {
        guard FileManager.default.fileExists(atPath: url.path) else { return false }
        try? FileManager.default.removeItem(at: url)
        return true
    }

    /// Removes the marker if present and returns the recorded tag.
    func consumeTag() -> String? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let value = peekTag()
        try? FileManager.default.removeItem(at: url)
        return value
    }
}

nonisolated enum NativeOperationKind: String, Sendable {
    case o5Lifecycle
    case o5Unit
    case specialistLoad
    case specialistTurn
    case specialistUnload
}

nonisolated enum NativeCoordinatorError: LocalizedError, Sendable, Equatable {
    case o5SessionAlreadyActive
    case specialistBlockedDuringActiveCall

    var errorDescription: String? {
        switch self {
        case .o5SessionAlreadyActive:
            return "Another MiniCPM-o-5_5 live session is already active in this process."
        case .specialistBlockedDuringActiveCall:
            return "Specialist inference cannot run concurrently during an active MiniCPM-o-5_5 live call."
        }
    }
}

nonisolated final class NativeEngineCoordinator: @unchecked Sendable {
    static let shared = NativeEngineCoordinator()

    private let stateLock = NSLock()
    private var backendInitialized = false
    private var activeO5SessionID: UUID?
    private var o5CallActive = false
    private var operationBusy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    /// Lock-protected verbose flag polled by the process-wide C log callback.
    private static let logLock = NSLock()
    nonisolated(unsafe) private static var verboseLogs = false

    private static let nativeLogCallback: ggml_log_callback = { level, text, _ in
        guard let text else { return }
        let verbose: Bool = {
            NativeEngineCoordinator.logLock.lock()
            defer { NativeEngineCoordinator.logLock.unlock() }
            return NativeEngineCoordinator.verboseLogs
        }()
        if level == GGML_LOG_LEVEL_ERROR || verbose {
            fputs(text, stderr)
            fflush(stderr)
        }
    }

    private init() {}

    var isVerboseLoggingEnabled: Bool {
        get {
            Self.logLock.lock()
            defer { Self.logLock.unlock() }
            return Self.verboseLogs
        }
        set {
            Self.logLock.lock()
            Self.verboseLogs = newValue
            Self.logLock.unlock()
        }
    }

    /// Initializes the `llama` backend and installs the unified log callback once per process.
    /// Intentionally never paired with `llama_backend_free()` during model unloads.
    func ensureBackendInitialized() {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard !backendInitialized else { return }
        llama_log_set(Self.nativeLogCallback, nil)
        mtmd_helper_log_set(Self.nativeLogCallback, nil)
        llama_backend_init()
        backendInitialized = true
    }

    // MARK: - Single O5 Session Exclusivity

    func acquireO5Session(id: UUID) throws {
        stateLock.lock()
        defer { stateLock.unlock() }
        if let existing = activeO5SessionID, existing != id {
            throw NativeCoordinatorError.o5SessionAlreadyActive
        }
        activeO5SessionID = id
    }

    func releaseO5Session(id: UUID) {
        stateLock.lock()
        defer { stateLock.unlock() }
        if activeO5SessionID == id {
            activeO5SessionID = nil
            o5CallActive = false
        }
    }

    var hasActiveO5Session: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return activeO5SessionID != nil
    }

    func setO5CallActive(_ active: Bool) {
        stateLock.lock()
        o5CallActive = active
        stateLock.unlock()
    }

    var isO5CallActive: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return o5CallActive
    }

    // MARK: - Serialized Native Scheduling

    /// Runs a native operation under the process-wide FIFO serializer.
    /// Rejects `.specialistTurn` immediately when an O5 call is active.
    func withSerializedOperation<T: Sendable>(
        isolation: isolated (any Actor)? = #isolation,
        kind: NativeOperationKind,
        _ body: () async throws -> T
    ) async throws -> T {
        if kind == .specialistTurn, isO5CallActive {
            throw NativeCoordinatorError.specialistBlockedDuringActiveCall
        }
        await acquireTurnSlot()
        defer { releaseTurnSlot() }
        if kind == .specialistTurn, isO5CallActive {
            throw NativeCoordinatorError.specialistBlockedDuringActiveCall
        }
        return try await body()
    }

    private func acquireTurnSlot() async {
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            stateLock.lock()
            if !operationBusy {
                operationBusy = true
                stateLock.unlock()
                continuation.resume()
            } else {
                waiters.append(continuation)
                stateLock.unlock()
            }
        }
    }

    private func releaseTurnSlot() {
        stateLock.lock()
        if waiters.isEmpty {
            operationBusy = false
            stateLock.unlock()
        } else {
            let next = waiters.removeFirst()
            stateLock.unlock()
            next.resume()
        }
    }

    // MARK: - Process Memory Probe

    static func currentPhysFootprintBytes() -> UInt64? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr: kern_return_t = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }
        return info.phys_footprint
    }
}
