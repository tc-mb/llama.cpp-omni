import AppKit
import CoreFoundation
import Foundation
import IOKit.ps
import SidelampDuplexCore
import SidelampMacMedia
import Observation

/// Coordinates macOS system lifecycle boundaries for SideLamp:
/// - Display-sleep prevention during active live calls and plugged-in continuous ambient listening
/// - Screen lock/sleep & unlock/wake transitions (`handleScreenLocked` / `handleScreenUnlocked` + `L2` / `I8`)
/// - IOKit power-source (AC vs battery) and `ProcessInfo.thermalState` operating-condition updates
/// - `MacAudioHost.onAudioContentionChanged` external call/meeting yield bridging
/// - Periodic overlay expiry, presence-aware idle model auto-unload, and (when enabled) due-reminder evaluation
@MainActor
final class MacSystemLifecycleMonitor {
    let hardwareProbe = MacDeviceHardwareProbe()
    private weak var store: DuplexSessionStore?
    private weak var audioHost: MacAudioHost?
    private var sleepAssertion: NSObjectProtocol?
    private var lastShouldPreventSleep = false
    private var idleSeconds = 0

    var preventDisplaySleep = true {
        didSet { applySleepAssertion() }
    }
    var onTriggeredReminders: (@MainActor ([DueReminderDelivery]) -> Void)?
    var onAwayReturn: (@MainActor (AwayReturnSummary) -> Void)?
    /// Non-blocking hook called at the very entry of `handleSystemLocked()` before hardware stops/flushes.
    var onWillLock: (@MainActor () -> Void)?
    /// Hook called immediately after `audioHost.handleSecurityBoundaryEvent(.screenLocked)` stops/flushes hardware.
    var onDidStopHardwareForLock: (@MainActor () -> Void)?

    private var workspaceObservers: [NSObjectProtocol] = []
    private var distributedObservers: [NSObjectProtocol] = []
    private var pressureObservers: [NSObjectProtocol] = []
    private var powerSourceObserver: CFRunLoopSource?
    private var periodicTask: Task<Void, Never>?
    private var observationToken: UInt64 = 0

    func startObserving(
        store: DuplexSessionStore,
        audioHost: MacAudioHost? = nil
    ) {
        self.store = store
        if let audioHost {
            self.audioHost = audioHost
            audioHost.onAudioContentionChanged = { [weak self] state in
                self?.handleAudioContentionStateChanged(state)
            }
            handleAudioContentionStateChanged(audioHost.currentContentionState)
        }

        syncSleepAssertion(for: store)
        pushOperatingConditions()
        startSleepAssertionObservation()

        guard workspaceObservers.isEmpty else { return }

        let wsCenter = NSWorkspace.shared.notificationCenter
        let lockWorkspaceNames: [Notification.Name] = [
            NSWorkspace.screensDidSleepNotification,
            NSWorkspace.sessionDidResignActiveNotification,
            NSWorkspace.willSleepNotification
        ]
        for name in lockWorkspaceNames {
            workspaceObservers.append(wsCenter.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in
                    await self?.handleSystemLocked()
                }
            })
        }

        let unlockWorkspaceNames: [Notification.Name] = [
            NSWorkspace.screensDidWakeNotification,
            NSWorkspace.sessionDidBecomeActiveNotification,
            NSWorkspace.didWakeNotification
        ]
        for name in unlockWorkspaceNames {
            workspaceObservers.append(wsCenter.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in
                    self?.handleSystemUnlocked()
                }
            })
        }

        let distCenter = DistributedNotificationCenter.default()
        distributedObservers.append(distCenter.addObserver(
            forName: Notification.Name("com.apple.screenIsLocked"),
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                await self?.handleSystemLocked()
            }
        })
        distributedObservers.append(distCenter.addObserver(
            forName: Notification.Name("com.apple.screenIsUnlocked"),
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.handleSystemUnlocked()
            }
        })

        for name in [ProcessInfo.thermalStateDidChangeNotification, .NSProcessInfoPowerStateDidChange] {
            let observer = NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in self?.pushOperatingConditions() }
            }
            pressureObservers.append(observer)
        }

        installPowerSourceObserver()
        startPeriodicMaintenanceLoop()
    }

    func syncSleepAssertion(isActive: Bool) {
        lastShouldPreventSleep = isActive
        applySleepAssertion()
    }

    func syncSleepAssertion(for store: DuplexSessionStore) {
        let isPluggedAmbient = store.presenceMode == .continuousAmbient &&
            store.hardwareProfile.powerSource == .acPower &&
            !store.isScreenLocked &&
            !store.isAppLocked &&
            !store.requiresManualPresenceResume
        let shouldPrevent = store.lifecycle == .active || isPluggedAmbient
        syncSleepAssertion(isActive: shouldPrevent)
    }

    /// Resets the idle model auto-unload counter when the user interacts with the app.
    func noteUserActivity() {
        idleSeconds = 0
    }

    private func handleAudioContentionStateChanged(_ state: AudioContentionState) {
        guard let store else { return }
        switch state {
        case .clear:
            store.handleAudioContentionChanged(active: false, sourceName: nil)
        case .contended(let info):
            guard audioHost?.autoYieldAmbientOnContention ?? true else { return }
            store.handleAudioContentionChanged(active: true, sourceName: Self.friendlyContentionSource(for: info))
        }
    }

    private func handleSystemLocked() async {
        guard let store else { return }
        onWillLock?()
        audioHost?.handleSecurityBoundaryEvent(.screenLocked)
        onDidStopHardwareForLock?()
        // Guard against duplicate lock/sleep notifications overwriting the true initial `lockedAt` timestamp.
        guard !store.isScreenLocked else {
            syncSleepAssertion(for: store)
            return
        }
        await store.handleScreenLocked()
        syncSleepAssertion(for: store)
    }

    private func handleSystemUnlocked() {
        guard let store, store.isScreenLocked else { return }
        let summary = store.handleScreenUnlocked()
        syncSleepAssertion(for: store)
        if store.supportsReminders {
            onAwayReturn?(summary)
        }
    }

    private func pushOperatingConditions() {
        guard let store else { return }
        let power = Self.currentPowerSource()
        let pressure = Self.currentThermalPressure()
        Task { @MainActor [weak self, weak store] in
            guard let store else { return }
            await store.applyOperatingConditions(powerSource: power, pressure: pressure)
            self?.syncSleepAssertion(for: store)
        }
    }

    private func installPowerSourceObserver() {
        guard powerSourceObserver == nil else { return }
        let context = Unmanaged.passUnretained(self).toOpaque()
        guard let source = IOPSNotificationCreateRunLoopSource({ context in
            guard let context else { return }
            MainActor.assumeIsolated {
                Unmanaged<MacSystemLifecycleMonitor>.fromOpaque(context).takeUnretainedValue().pushOperatingConditions()
            }
        }, context)?.takeRetainedValue() else { return }
        powerSourceObserver = source
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
    }

    private func startSleepAssertionObservation() {
        observationToken &+= 1
        let token = observationToken
        observeNextSleepState(token: token)
    }

    private func observeNextSleepState(token: UInt64) {
        guard observationToken == token, let store else { return }
        withObservationTracking {
            _ = store.lifecycle
            _ = store.presenceMode
            _ = store.hardwareProfile.powerSource
            _ = store.isScreenLocked
            _ = store.isAppLocked
            _ = store.requiresManualPresenceResume
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, self.observationToken == token, let store = self.store else { return }
                self.syncSleepAssertion(for: store)
                self.observeNextSleepState(token: token)
            }
        }
    }

    private func startPeriodicMaintenanceLoop() {
        guard periodicTask == nil else { return }
        periodicTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(10)) } catch { return }
                guard let self, let store = self.store else { return }

                self.syncSleepAssertion(for: store)

                // 1. Evaluate due reminders only when supported; always expire timed-out overlays.
                if store.supportsReminders {
                    let deliveries = store.evaluateDueRemindersWithDelivery()
                    if !deliveries.isEmpty {
                        self.onTriggeredReminders?(deliveries)
                    }
                }
                store.expireTimedOutOverlays()

                // 2. Presence-aware idle unified-memory auto-unload (never unloads plugged-in `.continuousAmbient`).
                if store.isModelLoaded && !store.isLiveNonEnded && !store.isGeneratingTurn && !store.pushToTalk.isActive {
                    self.idleSeconds += 10
                    if store.shouldAutoUnloadIdleModel(idleSeconds: self.idleSeconds) {
                        self.idleSeconds = 0
                        try? await store.unloadModel()
                    }
                } else {
                    self.idleSeconds = 0
                }
            }
        }
    }

    private func applySleepAssertion() {
        if lastShouldPreventSleep && preventDisplaySleep {
            guard sleepAssertion == nil else { return }
            sleepAssertion = ProcessInfo.processInfo.beginActivity(
                options: [.idleDisplaySleepDisabled, .userInitiatedAllowingIdleSystemSleep],
                reason: "SideLamp Live & Continuous Ambient Session"
            )
        } else if let assertion = sleepAssertion {
            ProcessInfo.processInfo.endActivity(assertion)
            sleepAssertion = nil
        }
    }

    private static func currentThermalPressure() -> PressureLevel {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: ProcessInfo.processInfo.isLowPowerModeEnabled ? .fair : .nominal
        case .fair: .fair
        case .serious: .serious
        case .critical: .critical
        @unknown default: .nominal
        }
    }

    private static func currentPowerSource() -> DevicePowerSource {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let type = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() else {
            return .unknown
        }
        switch type as String {
        case kIOPMACPowerKey:
            return .acPower
        case kIOPMBatteryPowerKey:
            break
        default:
            return .unknown
        }
        let sources = IOPSCopyPowerSourcesList(info)?.takeRetainedValue() as? [CFTypeRef] ?? []
        for source in sources {
            guard let details = IOPSGetPowerSourceDescription(info, source)?.takeUnretainedValue() as? [String: Any],
                  details[kIOPSTypeKey] as? String == kIOPSInternalBatteryType,
                  details[kIOPSIsPresentKey] as? Bool != false,
                  let current = details[kIOPSCurrentCapacityKey] as? Int,
                  let maximum = details[kIOPSMaxCapacityKey] as? Int,
                  maximum > 0, (0...maximum).contains(current) else { continue }
            return .battery(percent: Int((100 * Double(current) / Double(maximum)).rounded()))
        }
        return .battery(percent: nil)
    }

    private static func friendlyContentionSource(for info: AudioContentionInfo) -> String {
        if let bundleID = info.primaryBundleIdentifier,
           let running = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID).first,
           let name = running.localizedName,
           !name.isEmpty {
            return name
        }
        switch info.kind {
        case .communicationCall: return AppLS("系统通话")
        case .meetingApp: return AppLS("会议软件")
        case .externalMicrophoneCapture: return AppLS("其他音频应用")
        }
    }

    isolated deinit {
        observationToken &+= 1
        periodicTask?.cancel()
        if let assertion = sleepAssertion {
            ProcessInfo.processInfo.endActivity(assertion)
        }
        if let powerSourceObserver {
            CFRunLoopSourceInvalidate(powerSourceObserver)
        }
        for observer in pressureObservers {
            NotificationCenter.default.removeObserver(observer)
        }
        let wsCenter = NSWorkspace.shared.notificationCenter
        for observer in workspaceObservers {
            wsCenter.removeObserver(observer)
        }
        let distCenter = DistributedNotificationCenter.default()
        for observer in distributedObservers {
            distCenter.removeObserver(observer)
        }
    }
}
