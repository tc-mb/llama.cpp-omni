import CoreAudio
import CoreFoundation
import Darwin
import DefaultOutputListener
import Foundation

/// Snapshot of a single CoreAudio client process.
public struct AudioProcessActivity: Sendable, Equatable, Hashable {
    public let pid: Int32
    public let bundleIdentifier: String?
    public let isRunningInput: Bool
    public let isRunningOutput: Bool
    public let inputDeviceIDs: [UInt32]

    public var hasActiveInputDevice: Bool { !inputDeviceIDs.isEmpty }

    public init(
        pid: Int32,
        bundleIdentifier: String?,
        isRunningInput: Bool,
        isRunningOutput: Bool = false,
        inputDeviceIDs: [UInt32] = []
    ) {
        self.pid = pid
        self.bundleIdentifier = bundleIdentifier
        self.isRunningInput = isRunningInput
        self.isRunningOutput = isRunningOutput
        self.inputDeviceIDs = inputDeviceIDs
    }
}

/// Point-in-time CoreAudio input/process snapshot used for contention classification.
public struct AudioContentionSnapshot: Sendable, Equatable {
    public let processes: [AudioProcessActivity]
    public let defaultInputDeviceID: UInt32
    public let defaultInputRunningSomewhere: Bool
    public let currentPID: Int32

    public init(
        processes: [AudioProcessActivity],
        defaultInputDeviceID: UInt32 = 0,
        defaultInputRunningSomewhere: Bool = false,
        currentPID: Int32 = getpid()
    ) {
        self.processes = processes
        self.defaultInputDeviceID = defaultInputDeviceID
        self.defaultInputRunningSomewhere = defaultInputRunningSomewhere
        self.currentPID = currentPID
    }
}

/// Classification of external audio/microphone contention.
public enum AudioContentionKind: String, Codable, Sendable, Equatable {
    /// Active system phone / FaceTime / Continuity voice call daemon.
    case communicationCall
    /// Known conferencing/meeting app actively capturing microphone input.
    case meetingApp
    /// Another non-self application actively capturing a microphone hardware input device.
    case externalMicrophoneCapture
}

/// Details about active external audio contention.
public struct AudioContentionInfo: Sendable, Equatable {
    public let kind: AudioContentionKind
    public let contendingProcesses: [AudioProcessActivity]

    public var primaryBundleIdentifier: String? { contendingProcesses.first?.bundleIdentifier }
    public var primaryPID: Int32? { contendingProcesses.first?.pid }

    public init(kind: AudioContentionKind, contendingProcesses: [AudioProcessActivity]) {
        self.kind = kind
        self.contendingProcesses = contendingProcesses
    }
}

/// Current external audio contention state for ambient yield policy.
public enum AudioContentionState: Sendable, Equatable {
    case clear
    case contended(AudioContentionInfo)

    public var isContended: Bool {
        if case .contended = self { return true }
        return false
    }

    public var info: AudioContentionInfo? {
        if case .contended(let info) = self { return info }
        return nil
    }
}

/// Configurable policy defining which CoreAudio clients count as calls, meetings, or ignored background daemons.
public struct AudioContentionPolicy: Sendable, Equatable {
    public static let defaultCommunicationCallBundleIdentifiers: Set<String> = [
        "com.apple.avconferenced",
        "com.apple.TelephonyUtilities",
        "com.apple.FaceTime",
        "com.apple.Phone",
    ]

    public static let defaultMeetingAppBundleIdentifiers: Set<String> = [
        "us.zoom.xos",
        "us.zoom.videomeetings",
        "com.microsoft.teams",
        "com.microsoft.teams2",
        "com.tencent.meeting",
        "com.tencent.voov",
        "com.electron.lark",
        "com.bytedance.lark",
        "com.larksuite.larkApp",
        "com.alibaba.DingTalkMac",
        "com.tencent.WeWorkMac",
        "com.tencent.xinWeChat",
        "com.tinyspeck.slackmacgap",
        "com.hnc.Discord",
        "com.cisco.webexmeetingsapp",
        "Cisco-Systems.Spark",
        "com.skype.skype",
        "com.google.Meet",
    ]

    /// macOS passive/system audio daemons that may hold internal DSP or metadata streams
    /// (`kAudioProcessPropertyIsRunningInput == 1`) even while no microphone call is active.
    public static let defaultIgnoredBundleIdentifiers: Set<String> = [
        "com.apple.CoreSpeech",
        "com.apple.corespeechd_system",
        "com.apple.MediaRemoteUIService",
        "com.apple.mediaremoted",
        "com.apple.audiomxd",
        "com.apple.controlcenter",
        "com.apple.accessibility.heard",
        "com.apple.universalaccessd",
        "com.apple.Siri",
        "com.apple.SiriNCService",
        "com.apple.SiriSetup.SiriSetupSettingsIntents",
        "com.apple.assistantd",
        "systemsoundserverd",
        "com.apple.PowerChime",
        "com.apple.airplay.receiver",
    ]

    public static let `default` = AudioContentionPolicy()

    public var communicationCallBundleIdentifiers: Set<String>
    public var meetingAppBundleIdentifiers: Set<String>
    public var ignoredBundleIdentifiers: Set<String>
    public var ignoredPIDs: Set<Int32>
    public var detectAnyExternalMicInput: Bool

    public init(
        communicationCallBundleIdentifiers: Set<String> = AudioContentionPolicy.defaultCommunicationCallBundleIdentifiers,
        meetingAppBundleIdentifiers: Set<String> = AudioContentionPolicy.defaultMeetingAppBundleIdentifiers,
        ignoredBundleIdentifiers: Set<String> = AudioContentionPolicy.defaultIgnoredBundleIdentifiers,
        ignoredPIDs: Set<Int32> = [],
        detectAnyExternalMicInput: Bool = true
    ) {
        self.communicationCallBundleIdentifiers = communicationCallBundleIdentifiers
        self.meetingAppBundleIdentifiers = meetingAppBundleIdentifiers
        self.ignoredBundleIdentifiers = ignoredBundleIdentifiers
        self.ignoredPIDs = ignoredPIDs
        self.detectAnyExternalMicInput = detectAnyExternalMicInput
    }
}

/// Testable abstraction over CoreAudio process & input activity observation.
@MainActor
public protocol AudioContentionSnapshotProviding: AnyObject {
    func currentSnapshot() -> AudioContentionSnapshot
    @discardableResult
    func startObserving(_ onChange: @escaping @MainActor () -> Void) -> OSStatus
    func stopObserving()
}

/// Stateless CoreAudio HAL inspector for active client processes and default input state.
public enum CoreAudioContentionInspector {
    public static func currentSnapshot(currentPID: Int32 = getpid()) -> AudioContentionSnapshot {
        let defaultInput = defaultInputDeviceID()
        let inputRunning = defaultInput != AudioDeviceID(kAudioObjectUnknown) && deviceIsRunningSomewhere(defaultInput)
        let processes = processObjectIDs().compactMap { inspectProcess($0) }
        return AudioContentionSnapshot(
            processes: processes,
            defaultInputDeviceID: defaultInput,
            defaultInputRunningSomewhere: inputRunning,
            currentPID: currentPID
        )
    }

    static func processObjectIDs() -> [AudioObjectID] {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyProcessObjectList,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size) == noErr,
              size >= UInt32(MemoryLayout<AudioObjectID>.size) else { return [] }
        let count = Int(size) / MemoryLayout<AudioObjectID>.size
        var ids = [AudioObjectID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &ids) == noErr else {
            return []
        }
        return ids.filter { $0 != AudioObjectID(kAudioObjectUnknown) }
    }

    static func defaultInputDeviceID() -> AudioDeviceID {
        var deviceID = AudioDeviceID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultInputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let status = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &deviceID)
        return status == noErr ? deviceID : AudioDeviceID(kAudioObjectUnknown)
    }

    static func deviceIsRunningSomewhere(_ deviceID: AudioDeviceID) -> Bool {
        guard deviceID != AudioDeviceID(kAudioObjectUnknown) else { return false }
        return uint32Property(objectID: deviceID, selector: kAudioDevicePropertyDeviceIsRunningSomewhere) != 0
    }

    static func inspectProcess(_ objectID: AudioObjectID) -> AudioProcessActivity? {
        var pid: pid_t = 0
        var pidSize = UInt32(MemoryLayout<pid_t>.size)
        var pidAddress = AudioObjectPropertyAddress(
            mSelector: kAudioProcessPropertyPID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        guard AudioObjectGetPropertyData(objectID, &pidAddress, 0, nil, &pidSize, &pid) == noErr, pid > 0 else {
            return nil
        }

        let bundle = stringProperty(objectID: objectID, selector: kAudioProcessPropertyBundleID)
        let normalizedBundle = bundle?.isEmpty == true ? nil : bundle
        let isRunningInput = uint32Property(objectID: objectID, selector: kAudioProcessPropertyIsRunningInput) != 0
        let isRunningOutput = uint32Property(objectID: objectID, selector: kAudioProcessPropertyIsRunningOutput) != 0
        let inputDevices = deviceListProperty(objectID: objectID, scope: kAudioObjectPropertyScopeInput)

        return AudioProcessActivity(
            pid: pid,
            bundleIdentifier: normalizedBundle,
            isRunningInput: isRunningInput,
            isRunningOutput: isRunningOutput,
            inputDeviceIDs: inputDevices
        )
    }

    private static func uint32Property(objectID: AudioObjectID, selector: AudioObjectPropertySelector) -> UInt32 {
        var value: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        var address = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let status = AudioObjectGetPropertyData(objectID, &address, 0, nil, &size, &value)
        return status == noErr ? value : 0
    }

    private static func stringProperty(objectID: AudioObjectID, selector: AudioObjectPropertySelector) -> String? {
        var address = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfValue: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        let status = AudioObjectGetPropertyData(objectID, &address, 0, nil, &size, &cfValue)
        guard status == noErr, let str = cfValue?.takeRetainedValue() as String? else { return nil }
        return str
    }

    private static func deviceListProperty(objectID: AudioObjectID, scope: AudioObjectPropertyScope) -> [UInt32] {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioProcessPropertyDevices,
            mScope: scope,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(objectID, &address, 0, nil, &size) == noErr,
              size >= UInt32(MemoryLayout<AudioDeviceID>.size) else { return [] }
        let count = Int(size) / MemoryLayout<AudioDeviceID>.size
        var devices = [AudioDeviceID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(objectID, &address, 0, nil, &size, &devices) == noErr else { return [] }
        return devices.filter { $0 != AudioDeviceID(kAudioObjectUnknown) }
    }
}

/// CoreAudio HAL-backed contention provider observing process list, default input, and per-process I/O changes.
@MainActor
public final class CoreAudioContentionProvider: AudioContentionSnapshotProviding {
    private let currentPID: Int32
    private var onChange: (@MainActor () -> Void)?
    private var processListListener: OpaquePointer?
    private var defaultInputListener: OpaquePointer?
    private var observedInputDeviceID: AudioDeviceID = AudioDeviceID(kAudioObjectUnknown)
    private var inputRunningListener: OpaquePointer?
    private var processListeners: [AudioObjectID: [OpaquePointer]] = [:]
    private var registration: UInt64 = 0
    private var isObserving = false

    public init(currentPID: Int32 = getpid()) {
        self.currentPID = currentPID
    }

    public func currentSnapshot() -> AudioContentionSnapshot {
        CoreAudioContentionInspector.currentSnapshot(currentPID: currentPID)
    }

    @discardableResult
    public func startObserving(_ onChange: @escaping @MainActor () -> Void) -> OSStatus {
        self.onChange = onChange
        guard !isObserving else { return noErr }
        registration &+= 1
        let token = registration

        let processStatus = SidelampAddAudioObjectListener(
            AudioObjectID(kAudioObjectSystemObject),
            kAudioHardwarePropertyProcessObjectList,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain,
            { [weak self] in
                MainActor.assumeIsolated {
                    guard let self, self.isObserving, self.registration == token else { return }
                    self.reconcileProcessListeners(token: token)
                    self.onChange?()
                }
            },
            &processListListener
        )
        guard processStatus == noErr else {
            stopObserving()
            return processStatus
        }

        let defaultInputStatus = SidelampAddAudioObjectListener(
            AudioObjectID(kAudioObjectSystemObject),
            kAudioHardwarePropertyDefaultInputDevice,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain,
            { [weak self] in
                MainActor.assumeIsolated {
                    guard let self, self.isObserving, self.registration == token else { return }
                    self.reconcileDefaultInputListener(token: token)
                    self.onChange?()
                }
            },
            &defaultInputListener
        )
        guard defaultInputStatus == noErr else {
            stopObserving()
            return defaultInputStatus
        }

        isObserving = true
        reconcileDefaultInputListener(token: token)
        reconcileProcessListeners(token: token)
        return noErr
    }

    public func stopObserving() {
        isObserving = false
        registration &+= 1
        onChange = nil
        if let listener = processListListener {
            processListListener = nil
            SidelampRemoveAudioObjectListener(listener)
        }
        if let listener = defaultInputListener {
            defaultInputListener = nil
            SidelampRemoveAudioObjectListener(listener)
        }
        removeDefaultInputRunningListener()
        for (_, listeners) in processListeners {
            for listener in listeners {
                SidelampRemoveAudioObjectListener(listener)
            }
        }
        processListeners.removeAll()
    }

    private func reconcileDefaultInputListener(token: UInt64) {
        let nextDevice = CoreAudioContentionInspector.defaultInputDeviceID()
        guard nextDevice != observedInputDeviceID else { return }
        removeDefaultInputRunningListener()
        guard nextDevice != AudioDeviceID(kAudioObjectUnknown) else { return }

        var listener: OpaquePointer?
        let status = SidelampAddAudioObjectListener(
            nextDevice,
            kAudioDevicePropertyDeviceIsRunningSomewhere,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain,
            { [weak self] in
                MainActor.assumeIsolated {
                    guard let self, self.isObserving, self.registration == token else { return }
                    self.onChange?()
                }
            },
            &listener
        )
        if status == noErr, let listener {
            observedInputDeviceID = nextDevice
            inputRunningListener = listener
        }
    }

    private func removeDefaultInputRunningListener() {
        observedInputDeviceID = AudioDeviceID(kAudioObjectUnknown)
        if let listener = inputRunningListener {
            inputRunningListener = nil
            SidelampRemoveAudioObjectListener(listener)
        }
    }

    private func reconcileProcessListeners(token: UInt64) {
        let activeIDs = Set(CoreAudioContentionInspector.processObjectIDs())
        for existingID in Array(processListeners.keys) where !activeIDs.contains(existingID) {
            if let listeners = processListeners.removeValue(forKey: existingID) {
                for listener in listeners {
                    SidelampRemoveAudioObjectListener(listener)
                }
            }
        }

        for objectID in activeIDs where processListeners[objectID] == nil {
            guard let activity = CoreAudioContentionInspector.inspectProcess(objectID),
                  activity.pid != currentPID else { continue }
            var added: [OpaquePointer] = []
            var selectors: [AudioObjectPropertySelector] = [kAudioProcessPropertyIsRunningInput]
            if let bundle = activity.bundleIdentifier,
               AudioContentionPolicy.defaultCommunicationCallBundleIdentifiers.contains(bundle) {
                selectors.append(kAudioProcessPropertyIsRunningOutput)
            }
            for selector in selectors {
                var listener: OpaquePointer?
                let status = SidelampAddAudioObjectListener(
                    objectID,
                    selector,
                    kAudioObjectPropertyScopeGlobal,
                    kAudioObjectPropertyElementMain,
                    { [weak self] in
                        MainActor.assumeIsolated {
                            guard let self, self.isObserving, self.registration == token else { return }
                            self.onChange?()
                        }
                    },
                    &listener
                )
                if status == noErr, let listener {
                    added.append(listener)
                }
            }
            if !added.isEmpty {
                processListeners[objectID] = added
            }
        }
    }

    isolated deinit { stopObserving() }
}

/// Detects when an external phone call, meeting app, or microphone-capturing process takes
/// audio communication focus so the media host can smoothly yield ambient listening.
/// Cleanly complementary to `CoreAudioRouteObserver` (L3 output route privacy boundary).
@MainActor
public final class AudioContentionMonitor {
    public private(set) var state: AudioContentionState = .clear
    public private(set) var isObserving = false
    public var onStateChanged: (@MainActor (AudioContentionState) -> Void)?
    public var policy: AudioContentionPolicy {
        didSet {
            guard policy != oldValue else { return }
            _ = refresh()
        }
    }

    private let provider: any AudioContentionSnapshotProviding

    public init(
        provider: (any AudioContentionSnapshotProviding)? = nil,
        policy: AudioContentionPolicy = .default,
        onStateChanged: (@MainActor (AudioContentionState) -> Void)? = nil
    ) {
        self.provider = provider ?? CoreAudioContentionProvider()
        self.policy = policy
        self.onStateChanged = onStateChanged
        self.state = Self.classify(self.provider.currentSnapshot(), policy: policy)
    }

    @discardableResult
    public func startObserving() -> OSStatus {
        guard !isObserving else { return noErr }
        let status = provider.startObserving { [weak self] in
            self?.refresh()
        }
        if status == noErr {
            isObserving = true
            _ = refresh()
        }
        return status
    }

    public func stopObserving() {
        guard isObserving else { return }
        isObserving = false
        provider.stopObserving()
    }

    @discardableResult
    public func refresh() -> AudioContentionState {
        let next = Self.classify(provider.currentSnapshot(), policy: policy)
        guard next != state else { return state }
        state = next
        onStateChanged?(next)
        return next
    }

    /// Pure deterministic classification of a CoreAudio snapshot against contention rules.
    public nonisolated static func classify(
        _ snapshot: AudioContentionSnapshot,
        policy: AudioContentionPolicy = .default
    ) -> AudioContentionState {
        let candidates = snapshot.processes.filter { process in
            guard process.pid != snapshot.currentPID, !policy.ignoredPIDs.contains(process.pid) else {
                return false
            }
            if let bundle = process.bundleIdentifier, policy.ignoredBundleIdentifiers.contains(bundle) {
                return false
            }
            return true
        }

        // Priority 1: Active system voice/video call daemon (FaceTime / Phone / Continuity Call).
        let callProcesses = candidates.filter { process in
            guard let bundle = process.bundleIdentifier,
                  policy.communicationCallBundleIdentifiers.contains(bundle) else { return false }
            return process.isRunningInput || process.isRunningOutput
        }
        if !callProcesses.isEmpty {
            return .contended(AudioContentionInfo(kind: .communicationCall, contendingProcesses: callProcesses))
        }

        // Priority 2: Known conferencing / meeting apps actively capturing audio input.
        let meetingProcesses = candidates.filter { process in
            guard let bundle = process.bundleIdentifier,
                  policy.meetingAppBundleIdentifiers.contains(bundle) else { return false }
            return process.isRunningInput
        }
        if !meetingProcesses.isEmpty {
            return .contended(AudioContentionInfo(kind: .meetingApp, contendingProcesses: meetingProcesses))
        }

        // Priority 3: Any other external process actively capturing a microphone hardware device.
        if policy.detectAnyExternalMicInput {
            let externalMicProcesses = candidates.filter { process in
                guard process.isRunningInput else { return false }
                if process.hasActiveInputDevice {
                    return true
                }
                // Guard against passive unnamed daemons (e.g., historicalaudiod) that have no
                // hardware input device attached and no user-facing bundle ID.
                let hasBundle = !(process.bundleIdentifier?.isEmpty ?? true)
                return snapshot.defaultInputRunningSomewhere && hasBundle
            }
            if !externalMicProcesses.isEmpty {
                return .contended(AudioContentionInfo(kind: .externalMicrophoneCapture, contendingProcesses: externalMicProcesses))
            }
        }

        return .clear
    }

    isolated deinit { stopObserving() }
}
