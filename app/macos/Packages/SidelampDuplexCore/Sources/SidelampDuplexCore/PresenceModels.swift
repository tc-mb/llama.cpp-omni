import Darwin
import Foundation
import Observation

// MARK: - 3-Tier All-Day Presence, Proactivity & Audio Retention

/// Three mutually exclusive all-day desktop presence modes (`live-session.md`).
/// Universal Push-to-Talk works on top of any mode.
public enum PresenceMode: String, CaseIterable, Identifiable, Codable, Sendable, Equatable {
    /// Microphone off (`L1` off); reminder scheduler stays online.
    case standby
    /// Low-power local acoustic wake gate; does not continuously run heavy Omni streaming.
    case wake
    /// Continuous streaming microphone into resident Omni (`L1` clearly visible); flagship plugged-in mode.
    case continuousAmbient

    public var id: String { rawValue }

    /// D31 active presence modes exposed in UI pickers (`.wake` has no local acoustic wake model yet).
    public static let activeCases: [PresenceMode] = [.standby, .continuousAmbient]
}

/// Soft desk-presence state (`live-session.md` §3, `state-and-invariants.md` `deskPresence`).
/// `.away` stops proactive speech & routes due reminders to system notifications without altering capture;
/// returning to `.present` resumes automatically (distinct from `L2` lock-screen hard brakes).
public enum DeskPresenceState: Codable, Sendable, Equatable {
    case present
    case away(since: Date)

    public var isAway: Bool {
        if case .away = self { return true }
        return false
    }

    public var awaySince: Date? {
        if case .away(let since) = self { return since }
        return nil
    }
}

/// Face orientation hint produced locally by Vision during camera presence sensing.
/// Helps judge whether the user is addressing Sidelamp; never used as sole `I13` speaker proof.
public enum FaceOrientationCue: String, Codable, Sendable, Equatable {
    case facingScreen
    case turnedAway
    case unknown
}

/// One in-RAM local camera presence observation (`AVCaptureSession` + Apple `Vision`, zero disk writes).
public struct DeskPresenceObservation: Sendable, Equatable {
    public let personDetected: Bool
    public let faceOrientation: FaceOrientationCue
    public let observedAt: Date

    public init(
        personDetected: Bool,
        faceOrientation: FaceOrientationCue = .unknown,
        observedAt: Date = .now
    ) {
        self.personDetected = personDetected
        self.faceOrientation = faceOrientation
        self.observedAt = observedAt
    }
}

/// Deterministic card-first delivery route for a due reminder (`memory-agent-routing.md` §0.3).
public enum DueReminderDeliveryRoute: String, Codable, Sendable, Equatable {
    /// User is at the desk and unlocked: surface the deterministic reminder card immediately (HUD / Today);
    /// Omni voice is an optional enhancement.
    case overlayCard
    /// User is away from desk, screen-locked, or app-locked: deliver via system notification (no HUD / no voice).
    case systemNotification
}

/// Result of evaluating a due reminder with its deterministic delivery route.
public struct DueReminderDelivery: Sendable, Equatable {
    public let reminder: ReminderItem
    public let route: DueReminderDeliveryRoute

    public init(reminder: ReminderItem, route: DueReminderDeliveryRoute) {
        self.reminder = reminder
        self.route = route
    }
}

/// Outcome of an `I13` attribution-checked write (reminder or preference extracted from a spoken turn).
public enum UserFactRejectionReason: String, Codable, Sendable, Equatable {
    /// Attribution was `.modelOutput` or `.systemAudio`; never creates user-side facts (`I13`).
    case nonUserAttribution
    /// Active conversation is `I5` temporary; zero reminders or global preferences may be written.
    case temporaryConversation
    case emptyContent
}

public enum UserFactWriteOutcome<Value: Sendable & Equatable>: Sendable, Equatable {
    /// Attributed unambiguously to the user (`.userMicrophone`) and written to authoritative storage.
    case committed(Value)
    /// Attribution was `.uncertain`; surfaced as a confirmation card without writing directly (`I13`).
    case needsConfirmation(ConversationOverlayCard)
    /// Rejected without side effects (`I13` / `I5`).
    case rejected(UserFactRejectionReason)
}

/// Conversational initiative scale while in continuous ambient presence (`live-session.md`).
public enum ProactivityLevel: String, CaseIterable, Identifiable, Codable, Sendable, Equatable {
    /// Default: speaks only on explicit address, explicit time commitment/reminder, or active turn.
    case quietObserver
    /// Geek opt-in: proactive conversational interjections subject to cooldown and Focus mode.
    case proactive

    public var id: String { rawValue }
}

/// Distinguishes RAM-only ambient background listening from a user-initiated focused live call.
public enum LiveSessionKind: String, Codable, Sendable, Equatable {
    /// Focused live call: honors 3-track `AudioRetentionPolicy` (unless `I5` temporary chat bypasses disk).
    case focusedCall
    /// Continuous ambient background listening: RAM-only audio (zero default raw audio disk recording);
    /// persists only effective turns, reminders, and explicit captures.
    case ambientListening
}

/// Independent 3-track audio retention switches for unified live sessions (`D31`; `I5` still bypasses disk).
public struct AudioRetentionPolicy: Codable, Sendable, Equatable {
    public var userMic: Bool
    public var modelVoice: Bool
    public var systemAudio: Bool

    public init(userMic: Bool = true, modelVoice: Bool = true, systemAudio: Bool = false) {
        self.userMic = userMic
        self.modelVoice = modelVoice
        self.systemAudio = systemAudio
    }

    /// D31 internal-iteration default: retain user mic and model voice; system audio waits for Process Taps co-listen.
    public static let defaultPolicy = AudioRetentionPolicy(userMic: true, modelVoice: true, systemAudio: false)
    public static let allEnabled = AudioRetentionPolicy(userMic: true, modelVoice: true, systemAudio: true)
    public static let disabled = AudioRetentionPolicy(userMic: false, modelVoice: false, systemAudio: false)
    public static let none = disabled

    public var retainsAnyTrack: Bool { userMic || modelVoice || systemAudio }
}

/// Universal Push-to-Talk gesture state available across all three `PresenceMode` tiers.
public struct PushToTalkState: Sendable, Equatable {
    public var isActive: Bool
    /// The presence mode active before Push-to-Talk began, restored automatically on release.
    public var previousPresenceMode: PresenceMode
    public var startedAt: Date?

    public init(isActive: Bool = false, previousPresenceMode: PresenceMode = .standby, startedAt: Date? = nil) {
        self.isActive = isActive
        self.previousPresenceMode = previousPresenceMode
        self.startedAt = startedAt
    }
}

/// Idle unified-memory auto-unload policy for non-ambient / unplugged states.
/// Plugged-in `.continuousAmbient` never triggers the 30-minute idle model unload.
public struct IdleAutoUnloadPolicy: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var minutes: Int

    public init(enabled: Bool = true, minutes: Int = 30) {
        self.enabled = enabled
        self.minutes = minutes
    }

    public static let defaultPolicy = IdleAutoUnloadPolicy(enabled: true, minutes: 30)
    public static let never = IdleAutoUnloadPolicy(enabled: false, minutes: 30)
}

// MARK: - Tiered Interruption Stepping (Safety Hard Brakes vs Operational Transitions)

/// Classifies why presence or live capture stepped down or paused (`live-session.md` Section 2).
public enum PresenceStepDownReason: Codable, Sendable, Equatable {
    // Safety hard brakes (`L2` / `L3`): always require explicit manual user confirmation to resume capture.
    case headphoneUnplugged
    case screenLocked
    case userPaused
    case thermalCritical
    case batteryCritical(percent: Int?)

    // Operational transitions: smooth step-down / contention yield keeping reminders alive.
    case audioContention(source: String?)
    case onBattery(percent: Int?)
    case thermalFair
    case thermalSerious

    /// Safety hard brakes ALWAYS require manual user confirmation (`L2`).
    public var isSafetyHardBrake: Bool {
        switch self {
        case .headphoneUnplugged, .screenLocked, .userPaused, .thermalCritical, .batteryCritical:
            true
        case .audioContention, .onBattery, .thermalFair, .thermalSerious:
            false
        }
    }
}

/// Lightweight 1-click prompt surfaced when power & thermal conditions become favorable again
/// after an operational step-down from `.continuousAmbient`.
public struct AmbientReturnPrompt: Identifiable, Sendable, Equatable {
    public let id: UUID
    public let targetMode: PresenceMode
    public let stepDownReason: PresenceStepDownReason
    public let headline: String
    public let actionLabel: String
    public let createdAt: Date

    public init(
        id: UUID = UUID(),
        targetMode: PresenceMode = .continuousAmbient,
        stepDownReason: PresenceStepDownReason,
        headline: String,
        actionLabel: String = CoreL10n.string("回到持续倾听"),
        createdAt: Date = .now
    ) {
        self.id = id
        self.targetMode = targetMode
        self.stepDownReason = stepDownReason
        self.headline = headline
        self.actionLabel = actionLabel
        self.createdAt = createdAt
    }
}

/// Return-to-desk summary surfaced after screen lock / away return (`L2` still requires manual capture confirmation).
public struct AwayReturnSummary: Identifiable, Sendable, Equatable {
    public let id: UUID
    public let awayStartedAt: Date
    public let returnedAt: Date
    public let elapsedSeconds: Int
    public let missedReminders: [ReminderItem]
    public let headline: String
    public let requiresManualResume: Bool

    public init(
        id: UUID = UUID(),
        awayStartedAt: Date,
        returnedAt: Date,
        elapsedSeconds: Int,
        missedReminders: [ReminderItem],
        headline: String,
        requiresManualResume: Bool = true
    ) {
        self.id = id
        self.awayStartedAt = awayStartedAt
        self.returnedAt = returnedAt
        self.elapsedSeconds = elapsedSeconds
        self.missedReminders = missedReminders
        self.headline = headline
        self.requiresManualResume = requiresManualResume
    }
}

// MARK: - Optional 24-Hour Text-Only Ambient Recall (Off-by-Default Geek Switch, Strict I5 Isolation)

public struct AmbientRecallEntry: Identifiable, Codable, Sendable, Equatable {
    public enum Speaker: String, Codable, Sendable, Equatable {
        case user
        case assistant
        case contextSummary
    }

    public let id: UUID
    public let speaker: Speaker
    public let text: String
    public let createdAt: Date
    public let expiresAt: Date

    public init(
        id: UUID = UUID(),
        speaker: Speaker,
        text: String,
        createdAt: Date = .now,
        retentionInterval: TimeInterval = Ambient24hRecallStore.defaultRetentionInterval
    ) {
        self.id = id
        self.speaker = speaker
        self.text = text
        self.createdAt = createdAt
        let safeInterval = retentionInterval.isFinite ? max(1, retentionInterval) : Ambient24hRecallStore.defaultRetentionInterval
        self.expiresAt = createdAt.addingTimeInterval(safeInterval)
    }

    public init(id: UUID = UUID(), speaker: Speaker, text: String, createdAt: Date, expiresAt: Date) {
        self.id = id
        self.speaker = speaker
        self.text = text
        self.createdAt = createdAt
        self.expiresAt = expiresAt
    }

    public func isExpired(at now: Date) -> Bool {
        expiresAt <= now
    }
}

/// Off-by-default 24-hour text-only rolling recall store for continuous ambient mode.
/// Never stores raw audio, auto-expires entries after 24 hours, purges immediately when disabled,
/// and enforces strict `I5` temporary conversation isolation.
@MainActor
@Observable
public final class Ambient24hRecallStore {
    nonisolated public static let defaultRetentionInterval: TimeInterval = 24 * 60 * 60

    public var isEnabled: Bool {
        didSet {
            if !isEnabled {
                clearAll()
            }
        }
    }

    public let retentionInterval: TimeInterval
    public let persistenceURL: URL?
    public private(set) var entries: [AmbientRecallEntry] = []
    public private(set) var persistenceError: String?

    @ObservationIgnored private let manager = FileManager.default
    @ObservationIgnored private let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.dateEncodingStrategy = .iso8601
        return e
    }()
    @ObservationIgnored private let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .iso8601
        return d
    }()

    public init(
        isEnabled: Bool = false,
        retentionInterval: TimeInterval = Ambient24hRecallStore.defaultRetentionInterval,
        persistenceURL: URL? = nil,
        now: Date = .now
    ) {
        self.isEnabled = isEnabled
        self.retentionInterval = retentionInterval.isFinite ? max(1, retentionInterval) : Self.defaultRetentionInterval
        self.persistenceURL = persistenceURL
        if isEnabled {
            loadPersisted(now: now)
        }
    }

    /// Records a plain-text entry if the switch is enabled and the context is NOT temporary (`I5`).
    @discardableResult
    public func record(
        text: String,
        speaker: AmbientRecallEntry.Speaker = .contextSummary,
        isTemporaryConversation: Bool = false,
        now: Date = .now
    ) -> AmbientRecallEntry? {
        guard isEnabled, !isTemporaryConversation else { return nil }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        pruneExpired(now: now)
        let entry = AmbientRecallEntry(
            speaker: speaker,
            text: trimmed,
            createdAt: now,
            retentionInterval: retentionInterval
        )
        entries.append(entry)
        persist()
        return entry
    }

    /// Returns non-expired recall entries. Returns `[]` for `I5` temporary conversations.
    public func activeEntries(isTemporaryConversation: Bool = false, now: Date = .now) -> [AmbientRecallEntry] {
        guard isEnabled, !isTemporaryConversation else { return [] }
        pruneExpired(now: now)
        return entries
    }

    /// Searches non-expired text recall entries for time-anchor lookback. Returns `[]` in `I5` temporary conversations.
    public func search(query: String, isTemporaryConversation: Bool = false, now: Date = .now) -> [AmbientRecallEntry] {
        let active = activeEntries(isTemporaryConversation: isTemporaryConversation, now: now)
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return active }
        return active.filter { $0.text.localizedCaseInsensitiveContains(trimmed) }
    }

    /// Burns all expired entries whose `expiresAt <= now` and updates or removes the backing file.
    @discardableResult
    public func pruneExpired(now: Date = .now) -> Int {
        let before = entries.count
        entries.removeAll { $0.isExpired(at: now) }
        let removed = before - entries.count
        if removed > 0 { persist() }
        return removed
    }

    /// Immediately clears all recall entries from memory and removes any persisted file.
    public func clearAll() {
        entries.removeAll()
        removePersistedFile()
    }

    private func loadPersisted(now: Date) {
        guard let url = persistenceURL,
              let type = try? fileType(at: url),
              type == .typeRegular,
              let data = try? Data(contentsOf: url),
              let loaded = try? decoder.decode([AmbientRecallEntry].self, from: data) else {
            return
        }
        entries = loaded.filter { !$0.isExpired(at: now) }
        if entries.count != loaded.count {
            persist()
        }
    }

    private func persist() {
        guard let url = persistenceURL else { return }
        guard isEnabled, !entries.isEmpty else {
            removePersistedFile()
            return
        }
        do {
            let parent = url.deletingLastPathComponent()
            try manager.createDirectory(at: parent, withIntermediateDirectories: true)
            let type = try fileType(at: url)
            guard type == nil || type == .typeRegular else {
                throw CocoaError(.fileWriteInvalidFileName)
            }
            try encoder.encode(entries).write(to: url, options: .atomic)
            persistenceError = nil
        } catch {
            persistenceError = error.localizedDescription
        }
    }

    private func removePersistedFile() {
        guard let url = persistenceURL else { return }
        if let type = try? fileType(at: url), type == .typeRegular {
            try? manager.removeItem(at: url)
        }
    }

    private func fileType(at url: URL) throws -> FileAttributeType? {
        do { return try manager.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType }
        catch let error as CocoaError where error.code == .fileReadNoSuchFile || error.code == .fileNoSuchFile { return nil }
    }
}
