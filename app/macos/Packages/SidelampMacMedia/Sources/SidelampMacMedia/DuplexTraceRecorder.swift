import Darwin
import Dispatch
import Foundation
import OSLog
import SidelampDuplexCore

public struct DuplexTraceTrackRetention: Sendable, Equatable {
    public let userInput: Bool
    public let generated: Bool
    public let rendered: Bool

    public static let all = DuplexTraceTrackRetention(userInput: true, generated: true, rendered: true)

    public init(userInput: Bool, generated: Bool, rendered: Bool) {
        self.userInput = userInput
        self.generated = generated
        self.rendered = rendered
    }

    public init(audioRetention: AudioRetentionPolicy) {
        self.userInput = audioRetention.userMic
        self.generated = audioRetention.modelVoice
        self.rendered = audioRetention.modelVoice
    }

    func retains(_ channel: DiagnosticAudioChannel) -> Bool {
        switch channel {
        case .userInput16k: userInput
        case .generated24k: generated
        case .rendered24k: rendered
        }
    }

    /// Returns a monotonic (tighten-only) intersection: tracks can transition `true -> false`, never `false -> true`.
    public func intersected(with other: DuplexTraceTrackRetention) -> DuplexTraceTrackRetention {
        DuplexTraceTrackRetention(
            userInput: userInput && other.userInput,
            generated: generated && other.generated,
            rendered: rendered && other.rendered
        )
    }
}

public struct DuplexTraceSessionConfiguration: Sendable, Equatable {
    public let sessionID: UUID
    public let conversationID: UUID?
    public let callLabel: String?
    public let provenance: MeasurementProvenance
    public let executor: String?
    public let modelFilename: String?
    public let listenProbScale: Double?
    public let hasCustomSystemPrompt: Bool?
    public let hasPersonaOverride: Bool?
    public let retention: DuplexTraceTrackRetention
    public let note: String?

    public init(
        sessionID: UUID,
        conversationID: UUID? = nil,
        callLabel: String? = nil,
        provenance: MeasurementProvenance,
        executor: String? = nil,
        modelFilename: String? = nil,
        listenProbScale: Double? = nil,
        hasCustomSystemPrompt: Bool? = nil,
        hasPersonaOverride: Bool? = nil,
        retention: DuplexTraceTrackRetention = .all,
        note: String? = nil
    ) {
        self.sessionID = sessionID
        self.conversationID = conversationID
        self.callLabel = callLabel
        self.provenance = provenance
        self.executor = executor
        self.modelFilename = modelFilename
        self.listenProbScale = listenProbScale
        self.hasCustomSystemPrompt = hasCustomSystemPrompt
        self.hasPersonaOverride = hasPersonaOverride
        self.retention = retention
        self.note = note
    }
}

public struct LoadedDuplexTraceBundle: Sendable, Equatable {
    public let directory: URL
    public let manifest: DuplexTraceManifest
    public let lines: [DuplexTraceLine]
    public let actualFileSizes: [String: UInt64]

    public init(directory: URL, manifest: DuplexTraceManifest, lines: [DuplexTraceLine], actualFileSizes: [String: UInt64]) {
        self.directory = directory
        self.manifest = manifest
        self.lines = lines
        self.actualFileSizes = actualFileSizes
    }
}

public enum DuplexTraceBundleError: Error, LocalizedError, Sendable, Equatable {
    case invalidDirectory(String)
    case missingManifest(String)
    case missingEvents(String)
    case noBundlesFound(String)
    case sliceOutOfBounds(filename: String, byteOffset: UInt64, byteLength: UInt64, fileSize: UInt64)

    public var errorDescription: String? {
        switch self {
        case .invalidDirectory(let path): "Invalid trace directory (not a real directory): \(path)"
        case .missingManifest(let path): "Missing manifest.json in \(path)"
        case .missingEvents(let path): "Missing events.jsonl in \(path)"
        case .noBundlesFound(let path): "No diagnostic trace bundles found in \(path)"
        case .sliceOutOfBounds(let name, let offset, let length, let size):
            "PCM slice [\(offset), +\(length)) exceeds \(name) size \(size)"
        }
    }
}

/// Asynchronous per-session diagnostic trace bundle recorder (P0-2).
///
/// Writes a self-contained directory (`manifest.json`, `events.jsonl`, and lazily created
/// `user-16k.pcm`, `generated-24k.pcm`, `model-24k.pcm`) using `O_NOFOLLOW` / `openat`
/// relative to a pinned `dirFD` (directory mode `0700`, file mode `0600`).
/// JSON encoding and POSIX `write` calls run strictly on a dedicated serial `.utility` queue.
@MainActor
public final class DuplexTraceRecorder {
    public static let defaultMaxPendingBytes = 64 * 1024 * 1024

    private struct ManifestDraft: Sendable {
        let sessionID: String
        let conversationID: String?
        let callLabel: String?
        let startedAt: Date
        let monotonicOriginNs: UInt64
        let machTimebaseNumer: UInt32
        let machTimebaseDenom: UInt32
        let provenance: MeasurementProvenance
        var executor: String?
        let modelFilename: String?
        let listenProbScale: Double?
        let hasCustomSystemPrompt: Bool?
        let hasPersonaOverride: Bool?
        var retention: DuplexTraceTrackRetention
        let note: String?
    }

    private struct FinalCounts: Sendable {
        let endedAt: Date?
        let clean: Bool
        let linkedRecordingSessionID: String?
        let executor: String?
        let droppedEvents: UInt64
        let droppedPCMBytes: UInt64
        let suppressedWhileLockedBytes: UInt64
        let listenProbScaleChangedMidCall: Bool?
    }

    public struct CloseSummary: Sendable, Equatable {
        public let writeErrorCount: UInt64
        public let firstWriteError: Int32?

        public init(writeErrorCount: UInt64, firstWriteError: Int32?) {
            self.writeErrorCount = writeErrorCount
            self.firstWriteError = firstWriteError
        }
    }

    private final class AsyncWriter: @unchecked Sendable {
        private static let logger = Logger(subsystem: "dev.icebluesakura.sidelamp.macos", category: "DuplexTraceRecorder")
        private let queue = DispatchQueue(label: "sidelamp.diagnostic-trace-recorder", qos: .utility)
        private let pendingLock = UnfairLock()
        private let maxPendingBytes: Int
        private var pendingBytes = 0

        // Queue-confined state.
        private let encoder = DuplexTraceCodec.makeEncoder(prettyPrinted: false)
        private let prettyEncoder = DuplexTraceCodec.makeEncoder(prettyPrinted: true)
        private var dirFD: Int32 = -1
        private var eventsFD: Int32 = -1
        private var pcmFDs: [DiagnosticAudioChannel: Int32] = [:]
        private var pcmFailed: Set<DiagnosticAudioChannel> = []
        private var eventsFailed = false
        private var writtenBytes: [DiagnosticAudioChannel: UInt64] = [:]
        private var writtenSliceCounts: [DiagnosticAudioChannel: UInt64] = [:]
        private var writtenEventCount: UInt64 = 0
        private var writtenPCMSliceCount: UInt64 = 0
        private var writtenLastSeq: UInt64 = 0
        private var writeErrorCount: UInt64 = 0
        private var firstWriteError: Int32?
        private var loggedWriteError = false
        private var manifestGeneration: UInt64 = 0
        private var draft: ManifestDraft?
        private var closed = false

        init(maxPendingBytes: Int) {
            self.maxPendingBytes = max(0, maxPendingBytes)
        }

        func open(dirFD: Int32, eventsFD: Int32, draft: ManifestDraft) {
            queue.sync {
                self.closeLocked(finalCounts: nil)
                self.dirFD = dirFD
                self.eventsFD = eventsFD
                self.pcmFDs = [:]
                self.pcmFailed = []
                self.eventsFailed = false
                self.writtenBytes = [:]
                self.writtenSliceCounts = [:]
                self.writtenEventCount = 0
                self.writtenPCMSliceCount = 0
                self.writtenLastSeq = 0
                self.writeErrorCount = 0
                self.firstWriteError = nil
                self.loggedWriteError = false
                self.manifestGeneration = 0
                self.draft = draft
                self.closed = false
                self.writeManifestLocked(counts: FinalCounts(
                    endedAt: nil,
                    clean: false,
                    linkedRecordingSessionID: nil,
                    executor: draft.executor,
                    droppedEvents: 0,
                    droppedPCMBytes: 0,
                    suppressedWhileLockedBytes: 0,
                    listenProbScaleChangedMidCall: nil
                ))
            }
        }

        func tryReserve(_ bytes: Int) -> Bool {
            let cost = max(1, bytes)
            return pendingLock.withLock {
                guard pendingBytes <= maxPendingBytes, maxPendingBytes - pendingBytes >= cost else { return false }
                pendingBytes += cost
                return true
            }
        }

        private func release(_ bytes: Int) {
            let cost = max(1, bytes)
            pendingLock.withLock {
                pendingBytes = max(0, pendingBytes - cost)
            }
        }

        func updateRetention(_ retention: DuplexTraceTrackRetention, counts: FinalCounts) {
            queue.async {
                guard !self.closed, self.dirFD >= 0, var draft = self.draft else { return }
                let tightened = draft.retention.intersected(with: retention)
                guard draft.retention != tightened else { return }
                draft.retention = tightened
                self.draft = draft
                self.writeManifestLocked(counts: counts)
            }
        }

        func refreshManifest(counts: FinalCounts) {
            queue.async {
                guard !self.closed, self.dirFD >= 0, self.draft != nil else { return }
                self.writeManifestLocked(counts: counts)
            }
        }

        func enqueueLine(_ line: DuplexTraceLine, reserved: Int) {
            queue.async {
                defer { self.release(reserved) }
                guard !self.closed, self.dirFD >= 0, self.eventsFD >= 0, !self.eventsFailed else { return }
                do {
                    var encoded = try self.encoder.encode(line)
                    encoded.append(0x0a)
                    if !self.writeAllLocked(encoded, to: self.eventsFD) {
                        self.eventsFailed = true
                    } else {
                        self.writtenEventCount &+= 1
                        self.writtenLastSeq = line.seq
                    }
                } catch {
                    self.noteErrorLocked(EIO)
                    self.eventsFailed = true
                }
            }
        }

        func enqueuePCM(_ data: Data, channel: DiagnosticAudioChannel, sliceLine: DuplexTraceLine, reserved: Int) {
            queue.async {
                defer { self.release(reserved) }
                // Once JSONL has failed, no later PCM can be indexed or replayed.
                guard !self.closed, self.dirFD >= 0, self.eventsFD >= 0, !self.eventsFailed,
                      !self.pcmFailed.contains(channel) else { return }
                let fd: Int32
                if let existing = self.pcmFDs[channel], existing >= 0 {
                    fd = existing
                } else {
                    let opened = openat(
                        self.dirFD,
                        channel.filename,
                        O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                        S_IRUSR | S_IWUSR
                    )
                    guard opened >= 0 else {
                        self.noteErrorLocked(errno)
                        self.pcmFailed.insert(channel)
                        return
                    }
                    self.pcmFDs[channel] = opened
                    fd = opened
                }
                guard self.writeAllLocked(data, to: fd) else {
                    self.pcmFailed.insert(channel)
                    return
                }
                self.writtenBytes[channel, default: 0] &+= UInt64(data.count)
                do {
                    var encoded = try self.encoder.encode(sliceLine)
                    encoded.append(0x0a)
                    if !self.writeAllLocked(encoded, to: self.eventsFD) {
                        self.eventsFailed = true
                    } else {
                        self.writtenPCMSliceCount &+= 1
                        self.writtenSliceCounts[channel, default: 0] &+= 1
                        self.writtenLastSeq = sliceLine.seq
                    }
                } catch {
                    self.noteErrorLocked(EIO)
                    self.eventsFailed = true
                }
            }
        }

        func flush() {
            queue.sync {}
        }

        func flushAndClose(counts: FinalCounts) -> CloseSummary {
            queue.sync {
                self.closeLocked(finalCounts: counts)
                return CloseSummary(writeErrorCount: self.writeErrorCount, firstWriteError: self.firstWriteError)
            }
        }

        private func closeLocked(finalCounts: FinalCounts?) {
            guard dirFD >= 0 || eventsFD >= 0 || !pcmFDs.isEmpty else {
                closed = true
                return
            }
            if eventsFD >= 0 {
                _ = Darwin.close(eventsFD)
                eventsFD = -1
            }
            for fd in pcmFDs.values where fd >= 0 {
                _ = Darwin.close(fd)
            }
            pcmFDs.removeAll()
            if let finalCounts, dirFD >= 0 {
                writeManifestLocked(counts: finalCounts)
            }
            if dirFD >= 0 {
                _ = Darwin.close(dirFD)
                dirFD = -1
            }
            draft = nil
            closed = true
        }

        private func writeManifestLocked(counts: FinalCounts) {
            guard dirFD >= 0, let draft else { return }
            let tracks = DiagnosticAudioChannel.allCases.map { channel -> DuplexTraceTrackManifest in
                let bytes = writtenBytes[channel] ?? 0
                let semantics: String = switch (channel, draft.provenance.render) {
                case (.rendered24k, .audioSourceNodeCallback): "audio_source_node_callback_with_silence"
                case (.rendered24k, .simulated): "simulated_rendered_delta"
                case (.rendered24k, .injectedTestRender): "injected_test_render_with_silence"
                default: channel.defaultSemantics
                }
                return DuplexTraceTrackManifest(
                    channel: channel,
                    semantics: semantics,
                    retained: draft.retention.retains(channel),
                    byteCount: bytes,
                    sliceCount: writtenSliceCounts[channel] ?? 0
                )
            }
            let manifest = DuplexTraceManifest(
                schemaVersion: DuplexTraceManifest.currentSchemaVersion,
                sessionID: draft.sessionID,
                conversationID: draft.conversationID,
                callLabel: draft.callLabel,
                startedAt: draft.startedAt,
                endedAt: counts.endedAt,
                monotonicOriginNs: draft.monotonicOriginNs,
                machTimebaseNumer: draft.machTimebaseNumer,
                machTimebaseDenom: draft.machTimebaseDenom,
                provenance: draft.provenance,
                executor: counts.executor ?? draft.executor,
                modelFilename: draft.modelFilename,
                listenProbScale: draft.listenProbScale,
                hasCustomSystemPrompt: draft.hasCustomSystemPrompt,
                hasPersonaOverride: draft.hasPersonaOverride,
                listenProbScaleChangedMidCall: counts.listenProbScaleChangedMidCall,
                linkedRecordingSessionID: counts.linkedRecordingSessionID,
                tracks: tracks,
                eventCount: writtenEventCount,
                pcmSliceCount: writtenPCMSliceCount,
                lastSeq: writtenLastSeq,
                writeErrorCount: writeErrorCount,
                firstWriteError: firstWriteError,
                droppedEvents: counts.droppedEvents,
                droppedPCMBytes: counts.droppedPCMBytes,
                suppressedWhileLockedBytes: counts.suppressedWhileLockedBytes,
                finalizedCleanly: counts.clean,
                note: draft.note
            )
            let encoded: Data
            do {
                encoded = try prettyEncoder.encode(manifest)
            } catch {
                noteErrorLocked(EIO)
                return
            }
            manifestGeneration &+= 1
            let tempName = ".manifest-\(manifestGeneration).tmp"
            let fd = openat(
                dirFD,
                tempName,
                O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                S_IRUSR | S_IWUSR
            )
            guard fd >= 0 else {
                noteErrorLocked(errno)
                return
            }
            let ok = writeAllLocked(encoded, to: fd)
            _ = Darwin.close(fd)
            guard ok else {
                _ = unlinkat(dirFD, tempName, 0)
                return
            }
            if renameat(dirFD, tempName, dirFD, DuplexTraceCodec.manifestFilename) != 0 {
                noteErrorLocked(errno)
                _ = unlinkat(dirFD, tempName, 0)
            }
        }

        private func writeAllLocked(_ data: Data, to fd: Int32) -> Bool {
            guard fd >= 0 else { return false }
            return data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return true }
                var written = 0
                while written < raw.count {
                    let n = Darwin.write(fd, base.advanced(by: written), raw.count - written)
                    if n > 0 {
                        written += n
                    } else if n < 0 && errno == EINTR {
                        continue
                    } else {
                        noteErrorLocked(errno)
                        return false
                    }
                }
                return true
            }
        }

        private func noteErrorLocked(_ code: Int32) {
            writeErrorCount &+= 1
            if firstWriteError == nil { firstWriteError = code }
            if !loggedWriteError {
                loggedWriteError = true
                Self.logger.warning("Diagnostic trace write failed (errno \(code, privacy: .public)); session continues without full trace.")
            }
        }

        deinit {
            closeLocked(finalCounts: nil)
        }
    }

    private static let estimatedEventReserveBytes = 512
    private static let estimatedSliceReserveBytes = 256

    private let writer: AsyncWriter
    private var active = false
    public private(set) var activeSessionID: UUID?
    public private(set) var activeSessionDirectory: URL?
    private var activeRetention: DuplexTraceTrackRetention = .all
    private var seqCounter: UInt64 = 0
    private var byteOffsets: [DiagnosticAudioChannel: UInt64] = [:]
    private var droppedEvents: UInt64 = 0
    private var droppedPCMBytes: UInt64 = 0
    private var suppressedWhileLockedBytes: UInt64 = 0
    private var observedExecutor: String?
    private var listenProbScaleChangedMidCall = false
    public private(set) var isLockedSuppressed = false
    public var hasActiveSession: Bool { active }

    public init(maxPendingBytes: Int = DuplexTraceRecorder.defaultMaxPendingBytes) {
        self.writer = AsyncWriter(maxPendingBytes: maxPendingBytes)
    }

    /// Starts a new bundle inside `<parentDirectory>/<session-uuid>/`.
    /// Creates `parentDirectory` (mode `0700`) only when `createParentIfMissing == true`.
    /// Always rejects symlinks via `O_NOFOLLOW` and requires `<session-uuid>/` to be newly created.
    @discardableResult
    public func begin(
        in parentDirectory: URL,
        createParentIfMissing: Bool = true,
        configuration: DuplexTraceSessionConfiguration
    ) throws -> URL {
        flushAndClose(clean: false)
        guard parentDirectory.isFileURL else { throw RecordingStorageError.invalidFilename }
        let parentFD = try Self.openParentDirectoryFD(parentDirectory, createIfMissing: createParentIfMissing)
        defer { _ = Darwin.close(parentFD) }
        return try begin(inParentFD: parentFD, parentDirectoryURL: parentDirectory, configuration: configuration)
    }

    private func begin(
        inParentFD parentFD: Int32,
        parentDirectoryURL parentDirectory: URL,
        configuration: DuplexTraceSessionConfiguration
    ) throws -> URL {
        let sessionName = configuration.sessionID.uuidString.lowercased()
        try DualTrackRecorder.validateRelativeFilename(sessionName)

        guard mkdirat(parentFD, sessionName, S_IRWXU) == 0 else {
            throw LocalMediaDirectory.posixError()
        }
        let dirFD = openat(parentFD, sessionName, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard dirFD >= 0 else {
            let err = LocalMediaDirectory.posixError()
            _ = unlinkat(parentFD, sessionName, AT_REMOVEDIR)
            throw err
        }
        _ = fchmod(dirFD, S_IRWXU)

        let eventsFD = openat(
            dirFD,
            DuplexTraceCodec.eventsFilename,
            O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
            S_IRUSR | S_IWUSR
        )
        guard eventsFD >= 0 else {
            let err = LocalMediaDirectory.posixError()
            _ = Darwin.close(dirFD)
            _ = unlinkat(parentFD, sessionName, AT_REMOVEDIR)
            throw err
        }

        let timebase = DuplexTraceCodec.currentMachTimebase()
        let sessionURL = parentDirectory.appendingPathComponent(sessionName, isDirectory: true)
        let draft = ManifestDraft(
            sessionID: configuration.sessionID.uuidString,
            conversationID: configuration.conversationID?.uuidString,
            callLabel: configuration.callLabel,
            startedAt: .now,
            monotonicOriginNs: DuplexMonotonicClock.nowNanoseconds(),
            machTimebaseNumer: timebase.numer,
            machTimebaseDenom: timebase.denom,
            provenance: configuration.provenance,
            executor: configuration.executor,
            modelFilename: configuration.modelFilename,
            listenProbScale: configuration.listenProbScale,
            hasCustomSystemPrompt: configuration.hasCustomSystemPrompt,
            hasPersonaOverride: configuration.hasPersonaOverride,
            retention: configuration.retention,
            note: configuration.note
        )
        writer.open(dirFD: dirFD, eventsFD: eventsFD, draft: draft)
        active = true
        activeSessionID = configuration.sessionID
        activeSessionDirectory = sessionURL
        activeRetention = configuration.retention
        seqCounter = 0
        byteOffsets = [:]
        droppedEvents = 0
        droppedPCMBytes = 0
        suppressedWhileLockedBytes = 0
        observedExecutor = configuration.executor
        listenProbScaleChangedMidCall = false
        isLockedSuppressed = false
        return sessionURL
    }

    /// Starts a new bundle inside `<conversationsDirectory>/<conv-uuid>/diagnostics/<session-uuid>/`
    /// by stepping component-by-component via `openat`/`mkdirat` (`O_NOFOLLOW`) from the trusted
    /// `conversationsDirectory` file descriptor (avoiding full-path TOCTOU reopen).
    @discardableResult
    public func beginInWorkspace(
        persistence: ConversationPersistenceStore,
        conversationID: UUID,
        configuration: DuplexTraceSessionConfiguration
    ) throws -> URL {
        flushAndClose(clean: false)
        guard let rootURL = persistence.directory, rootURL.isFileURL else {
            throw RecordingStorageError.invalidFilename
        }
        let convName = conversationID.uuidString.lowercased()
        try DualTrackRecorder.validateRelativeFilename(convName)

        let rootFD = try Self.openParentDirectoryFD(rootURL, createIfMissing: true)
        defer { _ = Darwin.close(rootFD) }
        let convFD = try Self.openOrCreateChildDirectoryFD(parentFD: rootFD, name: convName, createIfMissing: true)
        defer { _ = Darwin.close(convFD) }
        let diagFD = try Self.openOrCreateChildDirectoryFD(parentFD: convFD, name: "diagnostics", createIfMissing: true)
        defer { _ = Darwin.close(diagFD) }

        let diagnosticsURL = rootURL
            .appendingPathComponent(convName, isDirectory: true)
            .appendingPathComponent("diagnostics", isDirectory: true)
        return try begin(inParentFD: diagFD, parentDirectoryURL: diagnosticsURL, configuration: configuration)
    }

    /// Monotonically (tighten-only) updates per-track PCM retention for an active session.
    /// Once a track is disabled in a session it cannot be re-enabled until the next session starts,
    /// preventing retroactive capture of buffered/in-flight PCM recorded while disabled.
    public func updateRetention(_ retention: DuplexTraceTrackRetention) {
        let tightened = active ? activeRetention.intersected(with: retention) : retention
        guard activeRetention != tightened else { return }
        activeRetention = tightened
        guard active else { return }
        let counts = FinalCounts(
            endedAt: nil,
            clean: false,
            linkedRecordingSessionID: nil,
            executor: observedExecutor,
            droppedEvents: droppedEvents,
            droppedPCMBytes: droppedPCMBytes,
            suppressedWhileLockedBytes: suppressedWhileLockedBytes,
            listenProbScaleChangedMidCall: listenProbScaleChangedMidCall ? true : nil
        )
        writer.updateRetention(tightened, counts: counts)
    }

    /// Marks that `listenProbScale` changed mid-call (non-sensitive replay-equivalence flag).
    public func markListenProbScaleChangedMidCall() {
        guard active, !listenProbScaleChangedMidCall else { return }
        listenProbScaleChangedMidCall = true
        let counts = FinalCounts(
            endedAt: nil,
            clean: false,
            linkedRecordingSessionID: nil,
            executor: observedExecutor,
            droppedEvents: droppedEvents,
            droppedPCMBytes: droppedPCMBytes,
            suppressedWhileLockedBytes: suppressedWhileLockedBytes,
            listenProbScaleChangedMidCall: true
        )
        writer.refreshManifest(counts: counts)
    }

    /// Suppresses or resumes raw PCM enqueue at a lock/security boundary.
    /// Pass `flush: false` at the security boundary entry so hardware capture/playback are stopped
    /// before any disk `queue.sync` runs; call `flush()` afterward.
    public func setLockedSuppressed(_ suppressed: Bool, flush: Bool = true) {
        if suppressed {
            isLockedSuppressed = true
            if flush, active { writer.flush() }
        } else if isLockedSuppressed {
            isLockedSuppressed = false
        }
    }

    public func record(event: DuplexDiagnosticEvent) {
        guard active else { return }
        if case .runtimeProfile(let exec, _, _) = event.kind {
            observedExecutor = exec
        }
        guard writer.tryReserve(Self.estimatedEventReserveBytes) else {
            droppedEvents &+= 1
            return
        }
        seqCounter &+= 1
        writer.enqueueLine(.event(seq: seqCounter, event), reserved: Self.estimatedEventReserveBytes)
    }

    /// Asynchronously appends a raw PCM payload and its companion `.pcm` slice line.
    /// If suppressed by lock, disabled by retention, or dropped due to pending-byte backpressure,
    /// `byteOffset` is NOT advanced and NO dangling `.pcm` slice line is emitted.
    public func recordAudio(
        _ data: Data,
        channel: DiagnosticAudioChannel,
        sessionID: String?,
        epoch: UInt64,
        unitSeq: UInt64?,
        accepted: Bool = true
    ) {
        guard active, !data.isEmpty else { return }
        guard activeRetention.retains(channel) else { return }
        if isLockedSuppressed {
            suppressedWhileLockedBytes &+= UInt64(data.count)
            return
        }
        let reserve = data.count <= Int.max - Self.estimatedSliceReserveBytes
            ? data.count + Self.estimatedSliceReserveBytes
            : Int.max
        guard writer.tryReserve(reserve) else {
            droppedPCMBytes &+= UInt64(data.count)
            droppedEvents &+= 1
            return
        }
        let offset = byteOffsets[channel] ?? 0
        byteOffsets[channel] = offset &+ UInt64(data.count)
        seqCounter &+= 1
        let slice = DiagnosticPCMSlice(
            wallTime: .now,
            monotonicNs: DuplexMonotonicClock.nowNanoseconds(),
            sessionID: sessionID ?? activeSessionID?.uuidString,
            epoch: epoch,
            unitSeq: unitSeq,
            channel: channel,
            byteOffset: offset,
            byteLength: UInt64(data.count),
            accepted: accepted
        )
        writer.enqueuePCM(data, channel: channel, sliceLine: .pcm(seq: seqCounter, slice), reserved: reserve)
    }

    public func flush() {
        guard active else { return }
        writer.flush()
    }

    /// Idempotently flushes pending writes, atomically finalizes `manifest.json`, and closes all file descriptors.
    /// Returns the write-error summary when closing an active session, or `nil` if already closed.
    @discardableResult
    public func flushAndClose(clean: Bool, linkedRecordingSessionID: UUID? = nil) -> CloseSummary? {
        guard active else { return nil }
        let counts = FinalCounts(
            endedAt: .now,
            clean: clean,
            linkedRecordingSessionID: linkedRecordingSessionID?.uuidString,
            executor: observedExecutor,
            droppedEvents: droppedEvents,
            droppedPCMBytes: droppedPCMBytes,
            suppressedWhileLockedBytes: suppressedWhileLockedBytes,
            listenProbScaleChangedMidCall: listenProbScaleChangedMidCall ? true : nil
        )
        active = false
        activeSessionID = nil
        activeSessionDirectory = nil
        listenProbScaleChangedMidCall = false
        isLockedSuppressed = false
        return writer.flushAndClose(counts: counts)
    }

    isolated deinit {
        flushAndClose(clean: false)
    }

    /// Validates (and creates if missing) an explicit trace root directory without leaving an active session.
    /// Rejects symlinks, regular files, and unwritable roots.
    public nonisolated static func validateOrPrepareRoot(_ url: URL) throws {
        guard url.isFileURL else { throw RecordingStorageError.invalidFilename }
        let fd = try openParentDirectoryFD(url, createIfMissing: true)
        defer { _ = Darwin.close(fd) }
        guard access(url.path, W_OK | X_OK) == 0 else {
            throw LocalMediaDirectory.posixError()
        }
    }

    private nonisolated static func openParentDirectoryFD(_ url: URL, createIfMissing: Bool) throws -> Int32 {
        var fd = open(url.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        if fd >= 0 { return fd }
        guard createIfMissing, errno == ENOENT else {
            if errno == ELOOP || errno == ENOTDIR { throw RecordingStorageError.invalidFilename }
            throw LocalMediaDirectory.posixError()
        }
        try FileManager.default.createDirectory(
            at: url,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        fd = open(url.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            if errno == ELOOP || errno == ENOTDIR { throw RecordingStorageError.invalidFilename }
            throw LocalMediaDirectory.posixError()
        }
        return fd
    }

    private nonisolated static func openOrCreateChildDirectoryFD(
        parentFD: Int32,
        name: String,
        createIfMissing: Bool
    ) throws -> Int32 {
        try validateRelativeFilename(name)
        var fd = openat(parentFD, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        if fd >= 0 { return fd }
        guard createIfMissing, errno == ENOENT else {
            if errno == ELOOP || errno == ENOTDIR { throw RecordingStorageError.invalidFilename }
            throw LocalMediaDirectory.posixError()
        }
        if mkdirat(parentFD, name, S_IRWXU) != 0 && errno != EEXIST {
            throw LocalMediaDirectory.posixError()
        }
        fd = openat(parentFD, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            if errno == ELOOP || errno == ENOTDIR { throw RecordingStorageError.invalidFilename }
            throw LocalMediaDirectory.posixError()
        }
        _ = fchmod(fd, S_IRWXU)
        return fd
    }

    // MARK: - Safe Bundle Reader (O_NOFOLLOW)

    public nonisolated static func discoverBundles(at url: URL) throws -> [URL] {
        guard url.isFileURL else { throw RecordingStorageError.invalidFilename }
        let dir = try LocalMediaDirectory(url)
        if try dir.regularFileStat(DuplexTraceCodec.manifestFilename) != nil {
            return [url]
        }
        let entries = try FileManager.default.contentsOfDirectory(
            at: url,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        )
        var found: [URL] = []
        for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            let name = entry.lastPathComponent
            guard (try? validateRelativeFilename(name)) != nil else { continue }
            var info = stat()
            guard lstat(entry.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFDIR else { continue }
            if let child = try? LocalMediaDirectory(entry),
               (try? child.regularFileStat(DuplexTraceCodec.manifestFilename)) != nil {
                found.append(entry)
            }
        }
        guard !found.isEmpty else {
            throw DuplexTraceBundleError.noBundlesFound(url.path)
        }
        return found
    }

    public nonisolated static func loadBundle(at directory: URL) throws -> LoadedDuplexTraceBundle {
        let dir: LocalMediaDirectory
        do {
            dir = try LocalMediaDirectory(directory)
        } catch {
            throw DuplexTraceBundleError.invalidDirectory(directory.path)
        }
        let manifestData: Data
        do {
            let (handle, _) = try dir.openRegular(DuplexTraceCodec.manifestFilename)
            manifestData = try handle.readToEnd() ?? Data()
        } catch let error as POSIXError where error.code == .ENOENT {
            throw DuplexTraceBundleError.missingManifest(directory.path)
        }
        let manifest = try DuplexTraceCodec.decodeManifest(manifestData)

        let eventsData: Data
        do {
            let (handle, _) = try dir.openRegular(DuplexTraceCodec.eventsFilename)
            eventsData = try handle.readToEnd() ?? Data()
        } catch let error as POSIXError where error.code == .ENOENT {
            throw DuplexTraceBundleError.missingEvents(directory.path)
        }
        let lines = try DuplexTraceCodec.parseJSONL(eventsData)

        var sizes: [String: UInt64] = [:]
        var namesToCheck = Set(DiagnosticAudioChannel.allCases.map(\.filename))
        for track in manifest.tracks { namesToCheck.insert(track.filename) }
        for line in lines {
            if case .pcm(let slice) = line.payload { namesToCheck.insert(slice.filename) }
        }
        for name in namesToCheck {
            guard (try? validateRelativeFilename(name)) != nil else { continue }
            if let info = try dir.regularFileStat(name), info.st_size >= 0 {
                sizes[name] = UInt64(info.st_size)
            }
        }
        return LoadedDuplexTraceBundle(directory: directory, manifest: manifest, lines: lines, actualFileSizes: sizes)
    }

    public nonisolated static func readSlice(
        from directory: URL,
        filename: String,
        byteOffset: UInt64,
        byteLength: UInt64
    ) throws -> Data {
        try validateRelativeFilename(filename)
        let dir = try LocalMediaDirectory(directory)
        let (handle, byteCount) = try dir.openRegular(filename)
        let fileSize = UInt64(byteCount)
        guard byteOffset <= fileSize, byteLength <= fileSize - byteOffset, let lengthInt = Int(exactly: byteLength) else {
            throw DuplexTraceBundleError.sliceOutOfBounds(
                filename: filename, byteOffset: byteOffset, byteLength: byteLength, fileSize: fileSize
            )
        }
        guard lengthInt > 0 else { return Data() }
        try handle.seek(toOffset: byteOffset)
        guard let data = try handle.read(upToCount: lengthInt), data.count == lengthInt else {
            throw DuplexTraceBundleError.sliceOutOfBounds(
                filename: filename, byteOffset: byteOffset, byteLength: byteLength, fileSize: fileSize
            )
        }
        return data
    }

    private nonisolated static func validateRelativeFilename(_ name: String) throws {
        try DualTrackRecorder.validateRelativeFilename(name)
    }
}
