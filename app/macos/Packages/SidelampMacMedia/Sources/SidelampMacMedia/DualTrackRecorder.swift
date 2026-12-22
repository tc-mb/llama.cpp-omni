import Darwin
import Dispatch
import Foundation
import SidelampDuplexCore
import OSLog

public enum RecordingStorageError: LocalizedError, Sendable, Equatable {
    case invalidFilename
    case invalidPCM

    public var errorDescription: String? {
        switch self {
        case .invalidFilename: MediaL10n.string("录音文件路径无效，已拒绝访问。")
        case .invalidPCM: MediaL10n.string("录音 PCM 数据不完整或格式无效。")
        }
    }
}

/// Runs on the disk writer, never the audio callback or main actor. A 100 ms RMS window
/// crosses arbitrary write boundaries. Ignore isolated spikes and join brief gaps.
private struct RecordedActivity {
    var modelBytes = 0
    private var frames = 0
    private var energy: Int64 = 0
    private var firstActive: Int?
    private var lastActive = 0
    private var clips: [Range<Double>] = []

    private var anchors: [RecordingTrackIndex.MicrophoneAnchor] = []
    private var needsAnchor = true

    mutating func pause() {
        finishClip()
        needsAnchor = true
    }

    mutating func appendMicrophone(_ data: Data, written: Int, startedAt: Date) {
        guard written >= 2 else { return }
        let offset = Double(frames) / 16_000
        // Ignore normal drain jitter, but re-anchor after capture discontinuities or clock jumps.
        if needsAnchor || anchors.last.map({ abs(startedAt.timeIntervalSince($0.date) - (offset - $0.offset)) > 2 }) == true {
            anchors.append(.init(offset: offset, date: startedAt))
            needsAnchor = false
        }
        data.withUnsafeBytes { bytes in
            for offset in stride(from: 0, to: written - written % 2, by: 2) {
                let sample = Int64(Int16(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: Int16.self)))
                energy += sample * sample
                frames += 1
                guard frames.isMultiple(of: 1_600) else { continue }
                // About -35 dBFS. This identifies audible regions, not words or speakers.
                if energy >= 1_600 * 580 * 580 {
                    if firstActive == nil { firstActive = frames - 1_600 }
                    lastActive = frames
                } else if frames - lastActive >= 9_600 {
                    finishClip()
                }
                energy = 0
            }
        }
    }

    private mutating func finishClip() {
        guard let start = firstActive else { return }
        firstActive = nil
        guard lastActive - start >= 3_200 else { return }
        clips.append(Double(start) / 16_000 ..< Double(lastActive) / 16_000)
    }

    mutating func finish() -> RecordingTrackIndex {
        finishClip()
        return RecordingTrackIndex(microphoneSeconds: Double(frames) / 16_000,
                                   modelSeconds: Double(modelBytes) / 48_000, microphoneActivity: clips,
                                   microphoneAnchors: anchors.isEmpty ? nil : anchors)
    }
}

/// Manages ordinary-session per-track audio files (I9) and physically bypasses all disk I/O
/// for temporary chats (I5), continuous ambient RAM-only listening, and all-off retention policies.
@MainActor
public final class DualTrackRecorder {
    private final class TrackWriter: @unchecked Sendable {
        private let queue = DispatchQueue(label: "sidelamp.dual-track-recorder", qos: .utility)
        private var userFD: Int32 = -1
        private var modelFD: Int32 = -1
        private var systemFD: Int32 = -1
        private var activity = RecordedActivity()

        func openTracks(userFD: Int32, modelFD: Int32, systemFD: Int32 = -1) {
            queue.sync {
                closeLocked()
                self.userFD = userFD
                self.modelFD = modelFD
                self.systemFD = systemFD
            }
        }

        func openSystemTrack(_ systemFD: Int32) {
            queue.sync {
                if self.systemFD >= 0 {
                    _ = close(self.systemFD)
                }
                self.systemFD = systemFD
            }
        }

        func pauseMicrophone() {
            queue.async { self.activity.pause() }
        }

        func writeUser(_ data: Data, startedAt: Date) {
            guard !data.isEmpty else { return }
            queue.async {
                let written = Self.writeAll(data, to: self.userFD)
                self.activity.appendMicrophone(data, written: written, startedAt: startedAt)
            }
        }

        func writeModel(_ data: Data) {
            guard !data.isEmpty else { return }
            queue.async { self.activity.modelBytes += Self.writeAll(data, to: self.modelFD) }
        }

        func writeSystem(_ data: Data) {
            guard !data.isEmpty else { return }
            queue.async { _ = Self.writeAll(data, to: self.systemFD) }
        }

        func flushAndClose() -> RecordingTrackIndex {
            queue.sync {
                closeLocked()
                defer { activity = RecordedActivity() }
                return activity.finish()
            }
        }

        private func closeLocked() {
            if userFD >= 0 {
                _ = close(userFD)
                userFD = -1
            }
            if modelFD >= 0 {
                _ = close(modelFD)
                modelFD = -1
            }
            if systemFD >= 0 {
                _ = close(systemFD)
                systemFD = -1
            }
        }

        private static func writeAll(_ data: Data, to fd: Int32) -> Int {
            guard fd >= 0 else { return 0 }
            return data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return 0 }
                var written = 0
                while written < raw.count {
                    let n = Darwin.write(fd, base.advanced(by: written), raw.count - written)
                    if n > 0 {
                        written += n
                    } else if n < 0 && errno == EINTR {
                        continue
                    } else {
                        break
                    }
                }
                return written
            }
        }
    }

    private let baseDirectory: URL
    private let workspace: ConversationPersistenceStore
    private let writer = TrackWriter()
    private static let logger = Logger(subsystem: "dev.icebluesakura.sidelamp.macos", category: "DualTrackRecorder")
    private var activeSessionID: UUID?
    private var activeConversationID: UUID?
    private var activeDirectory: URL?
    private var activeIsTemporary: Bool = true
    public private(set) var activeCaptureMode: AudioCaptureMode = .focusedCall
    public private(set) var activeRetentionPolicy: AudioTrackRetentionPolicy = .all
    private var hasCreatedActiveDirectory = false
    private var hasOpenedUserTrack = false
    private var hasOpenedModelTrack = false
    private var hasOpenedSystemTrack = false
    private var systemTrackOpenFailed = false
    private var accumulatedDuration: TimeInterval = 0
    private var segmentStartedAt: Date?

    /// True whenever disk I/O is physically bypassed (temporary chat I5, ambient RAM-only mode,
    /// or all per-track retention switches disabled).
    public var isDiskBypassed: Bool {
        activeIsTemporary || !activeCaptureMode.allowsDiskRecording || !activeRetentionPolicy.isAnyEnabled
    }

    public var hasActiveSession: Bool { !isDiskBypassed && activeSessionID != nil }

    public init(baseDirectory: URL, conversationsDirectory: URL? = nil) {
        self.baseDirectory = baseDirectory
        self.workspace = ConversationPersistenceStore(directory: conversationsDirectory)
    }

    /// Validates filenames strictly inside `baseDirectory` (Invariant I9 path traversal guard).
    public nonisolated static func validateRelativeFilename(_ name: String) throws {
        guard !name.isEmpty,
              name != ".",
              !name.hasPrefix("/"),
              !name.contains(".."),
              !name.contains("/"),
              !name.contains("\\"),
              !name.utf8.contains(0)
        else {
            throw RecordingStorageError.invalidFilename
        }
    }

    public func begin(
        isTemporary: Bool,
        conversationID: UUID? = nil,
        sessionID: UUID? = nil,
        captureMode: AudioCaptureMode = .focusedCall,
        retention: AudioTrackRetentionPolicy = .all
    ) throws {
        // Invariant I5 + Sidelamp ambient RAM-only boundary + all-off policy:
        // NEVER create directories or file handles on disk.
        if isTemporary || !captureMode.allowsDiskRecording || !retention.isAnyEnabled {
            discardUnfinalized()
            activeIsTemporary = isTemporary
            activeCaptureMode = captureMode
            activeRetentionPolicy = retention
            return
        }

        discardUnfinalized()
        let id = sessionID ?? UUID()
        let workspaceID = workspace.directory == nil ? nil : conversationID
        let directory: URL
        if let workspaceID {
            guard workspace.sessionsDirectory(for: workspaceID) != nil,
                  let session = workspace.sessionDirectory(conversationID: workspaceID, sessionID: id) else {
                throw RecordingStorageError.invalidFilename
            }
            directory = session
        } else {
            directory = baseDirectory
        }

        var createdDirectory = false
        var openedUser = false
        var openedModel = false
        if retention.userMic || retention.modelVoice {
            try createSessionDirectoryIfNeeded(directory: directory, workspaceID: workspaceID)
            createdDirectory = true

            let (userFile, modelFile) = Self.trackNames(id, inWorkspace: workspaceID != nil)
            let userURL = directory.appendingPathComponent(userFile)
            let modelURL = directory.appendingPathComponent(modelFile)

            var userFD: Int32 = -1
            var modelFD: Int32 = -1
            do {
                if retention.userMic {
                    userFD = try Self.createTrackFD(at: userURL)
                    openedUser = true
                }
                if retention.modelVoice {
                    modelFD = try Self.createTrackFD(at: modelURL)
                    openedModel = true
                }
                writer.openTracks(userFD: userFD, modelFD: modelFD, systemFD: -1)
            } catch {
                if userFD >= 0 {
                    _ = close(userFD)
                    _ = unlink(userURL.path)
                }
                if workspaceID != nil { _ = rmdir(directory.path) }
                throw error
            }
        }

        activeSessionID = id
        activeConversationID = workspaceID
        activeDirectory = directory
        activeIsTemporary = false
        activeCaptureMode = captureMode
        activeRetentionPolicy = retention
        hasCreatedActiveDirectory = createdDirectory
        hasOpenedUserTrack = openedUser
        hasOpenedModelTrack = openedModel
        hasOpenedSystemTrack = false
        systemTrackOpenFailed = false
        accumulatedDuration = 0
        segmentStartedAt = Date()
    }

    public func pause() {
        guard !isDiskBypassed, activeSessionID != nil, let segmentStartedAt else { return }
        accumulatedDuration += max(0, Date().timeIntervalSince(segmentStartedAt))
        writer.pauseMicrophone()
        self.segmentStartedAt = nil
    }

    public func resume() {
        guard !isDiskBypassed, activeSessionID != nil, segmentStartedAt == nil else { return }
        segmentStartedAt = Date()
    }

    public func appendUserPCM16k(_ data: Data) {
        appendMicrophoneBatch([data])
    }

    /// Estimate capture time from a single drain, never from when the background write finishes.
    func appendMicrophoneBatch(_ chunks: [Data], drainedAt: Date = .now) {
        guard !isDiskBypassed, activeSessionID != nil, activeRetentionPolicy.userMic, hasOpenedUserTrack else { return }
        var remaining = chunks.reduce(0) { $0 + $1.count }
        for data in chunks {
            writer.writeUser(data, startedAt: drainedAt.addingTimeInterval(-Double(remaining) / 32_000))
            remaining -= data.count
        }
    }

    public func appendModelPCM24k(_ data: Data) {
        guard !isDiskBypassed, activeSessionID != nil, activeRetentionPolicy.modelVoice, hasOpenedModelTrack else { return }
        writer.writeModel(data)
    }

    /// Appends co-listened system audio PCM16k when `retention.systemAudio` is enabled on an
    /// active ordinary focused call. Lazily creates the system track file on first non-empty write
    /// and remains a physical no-op for temporary, ambient RAM-only, or disabled-track sessions.
    public func appendSystemPCM16k(_ data: Data) {
        guard !data.isEmpty, !isDiskBypassed, let id = activeSessionID, let directory = activeDirectory,
              activeRetentionPolicy.systemAudio, !systemTrackOpenFailed else { return }

        if !hasOpenedSystemTrack {
            let workspaceID = activeConversationID
            var createdDirNow = false
            do {
                if !hasCreatedActiveDirectory {
                    try createSessionDirectoryIfNeeded(directory: directory, workspaceID: workspaceID)
                    hasCreatedActiveDirectory = true
                    createdDirNow = true
                }
                let systemFile = Self.systemTrackName(id, inWorkspace: workspaceID != nil)
                let systemURL = directory.appendingPathComponent(systemFile)
                let systemFD = try Self.createTrackFD(at: systemURL)
                writer.openSystemTrack(systemFD)
                hasOpenedSystemTrack = true
            } catch {
                if createdDirNow, workspaceID != nil {
                    _ = rmdir(directory.path)
                    hasCreatedActiveDirectory = false
                }
                systemTrackOpenFailed = true
                Self.logger.error("Failed to open system audio track: \(error.localizedDescription, privacy: .private)")
                return
            }
        }
        writer.writeSystem(data)
    }

    public func finalize() -> DualTrackRecordingRef? {
        guard !isDiskBypassed, let id = activeSessionID, let directory = activeDirectory else { return nil }
        let anyTrackWritten = hasOpenedUserTrack || hasOpenedModelTrack || hasOpenedSystemTrack
        guard anyTrackWritten else {
            endAndDiscardHandles()
            return nil
        }

        let conversationID = activeConversationID
        let hasUserOrModel = hasOpenedUserTrack || hasOpenedModelTrack
        let total = accumulatedDuration + (segmentStartedAt.map { max(0, Date().timeIntervalSince($0)) } ?? 0)
        let (userFilename, modelFilename) = Self.trackNames(id, inWorkspace: conversationID != nil)
        let index = endAndDiscardHandles()

        let peaks: [WaveLevelSample]?
        if hasUserOrModel {
            do {
                let source = try LocalMediaDirectory(directory)
                peaks = try PCM16Track.waveform(in: source, user: userFilename, model: modelFilename, barCount: 72)
            } catch {
                Self.logger.error("Failed to compute finalized recording waveform: \(error.localizedDescription, privacy: .private)")
                peaks = nil
            }
        } else {
            peaks = nil
        }

        let duration = max(1, Int(total.rounded()))
        let recording = DualTrackRecordingRef(
            id: id,
            userTrackFilename: userFilename,
            modelTrackFilename: modelFilename,
            durationSeconds: duration,
            conversationID: conversationID,
            waveformPeaks: peaks,
            trackIndex: index
        )
        if conversationID != nil {
            do { try workspace.saveFinalizedSession(recording) }
            catch { Self.logger.error("Failed to save recording metadata: \(error.localizedDescription, privacy: .private)") }
        }
        return recording
    }

    public func persistSessionTranscription(for recording: DualTrackRecordingRef, segments: [UserTranscriptSegment]) throws {
        try workspace.persistSessionTranscription(for: recording, segments: segments)
    }

    public func reclaim(_ ref: DualTrackRecordingRef) {
        // Workspace tracks are reclaimed as a unit by ConversationPersistenceStore.
        guard ref.conversationID == nil, Self.trackNames(ref.id) == (ref.userTrackFilename, ref.modelTrackFilename),
              ref.id != activeSessionID,
              (try? FileManager.default.attributesOfItem(atPath: baseDirectory.path)[.type] as? FileAttributeType) == .typeDirectory
        else { return }
        Self.unlinkTrack(ref.userTrackFilename, from: baseDirectory)
        Self.unlinkTrack(ref.modelTrackFilename, from: baseDirectory)
        Self.unlinkTrack(Self.systemTrackName(ref.id, inWorkspace: false), from: baseDirectory)
    }

    static func trackNames(_ id: UUID, inWorkspace: Bool = false) -> (String, String) {
        if inWorkspace { return ("user-16k.pcm", "model-24k.pcm") }
        let stem = "duplex-\(id.uuidString.lowercased())"
        return ("\(stem)-user-16k.pcm", "\(stem)-model-24k.pcm")
    }

    public nonisolated static func systemTrackName(_ id: UUID, inWorkspace: Bool = false) -> String {
        if inWorkspace { return "system-16k.pcm" }
        return "duplex-\(id.uuidString.lowercased())-system-16k.pcm"
    }

    private func createSessionDirectoryIfNeeded(directory: URL, workspaceID: UUID?) throws {
        if let workspaceID {
            guard let sessions = workspace.sessionsDirectory(for: workspaceID) else {
                throw RecordingStorageError.invalidFilename
            }
            try FileManager.default.createDirectory(at: sessions, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        } else {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        }
    }

    private static func createTrackFD(at url: URL) throws -> Int32 {
        let fd = open(url.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, S_IRUSR | S_IWUSR)
        guard fd >= 0 else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno)) }
        return fd
    }

    private func discardUnfinalized() {
        let id = activeSessionID
        let workspaceID = activeConversationID
        let directory = activeDirectory
        let hadDirectory = hasCreatedActiveDirectory
        endAndDiscardHandles()
        guard let id, let directory, hadDirectory else { return }
        if let workspaceID, workspace.sessionDirectory(conversationID: workspaceID, sessionID: id) == nil { return }
        let (user, model) = Self.trackNames(id, inWorkspace: workspaceID != nil)
        let system = Self.systemTrackName(id, inWorkspace: workspaceID != nil)
        Self.unlinkTrack(user, from: directory)
        Self.unlinkTrack(model, from: directory)
        Self.unlinkTrack(system, from: directory)
        if workspaceID != nil { _ = rmdir(directory.path) }
    }

    private static func unlinkTrack(_ name: String, from directory: URL) {
        // Unlike removeItem, unlink cannot recurse if the expected file was replaced by a directory.
        _ = unlink(directory.appendingPathComponent(name).path)
    }

    @discardableResult
    private func endAndDiscardHandles() -> RecordingTrackIndex {
        let index = writer.flushAndClose()
        activeSessionID = nil
        activeConversationID = nil
        activeDirectory = nil
        hasCreatedActiveDirectory = false
        hasOpenedUserTrack = false
        hasOpenedModelTrack = false
        hasOpenedSystemTrack = false
        systemTrackOpenFailed = false
        accumulatedDuration = 0
        segmentStartedAt = nil
        return index
    }

    isolated deinit { discardUnfinalized() }
}
