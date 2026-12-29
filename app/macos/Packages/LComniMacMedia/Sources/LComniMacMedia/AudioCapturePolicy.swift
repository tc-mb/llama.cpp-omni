import Foundation

/// Distinguishes continuous ambient RAM-only listening from user-initiated focused live calls.
public enum AudioCaptureMode: String, CaseIterable, Codable, Sendable, Equatable {
    /// Active focused live call: persists enabled tracks according to `AudioTrackRetentionPolicy`
    /// unless bypassed by temporary chat mode (`I5`).
    case focusedCall
    /// Continuous ambient listening: streams microphone PCM in RAM to the live audio consumer
    /// (and optional rolling catch-up buffer) while physically bypassing all disk writers.
    case ambientRAMOnly

    public var allowsDiskRecording: Bool {
        switch self {
        case .focusedCall: true
        case .ambientRAMOnly: false
        }
    }
}

/// Independent per-track disk retention switches for ordinary focused live calls (I9).
/// Temporary sessions (I5) and `.ambientRAMOnly` sessions physically bypass all disk writers
/// regardless of this policy.
public struct AudioTrackRetentionPolicy: Codable, Sendable, Equatable, Hashable {
    public var userMic: Bool
    public var modelVoice: Bool
    public var systemAudio: Bool

    public static let all = AudioTrackRetentionPolicy(userMic: true, modelVoice: true, systemAudio: true)
    /// All per-track disk writers disabled (named `disabled` to avoid shadowing `Optional.none`).
    public static let disabled = AudioTrackRetentionPolicy(userMic: false, modelVoice: false, systemAudio: false)

    public init(userMic: Bool = true, modelVoice: Bool = true, systemAudio: Bool = true) {
        self.userMic = userMic
        self.modelVoice = modelVoice
        self.systemAudio = systemAudio
    }

    public var isAnyEnabled: Bool { userMic || modelVoice || systemAudio }
}
