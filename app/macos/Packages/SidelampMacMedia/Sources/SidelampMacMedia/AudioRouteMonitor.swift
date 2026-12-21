import CoreAudio
import CoreFoundation
import DefaultOutputListener
import Foundation
import SidelampDuplexCore

public struct AudioOutputDeviceSnapshot: Sendable, Equatable {
    public let deviceID: UInt32
    public let name: String
    public let transportType: UInt32
    public let route: AudioOutputRoute

    public init(deviceID: UInt32, name: String, transportType: UInt32, route: AudioOutputRoute) {
        self.deviceID = deviceID
        self.name = name
        self.transportType = transportType
        self.route = route
    }
}

/// Queries macOS CoreAudio default output hardware and classifies private vs public routes (Invariant L3).
public enum CoreAudioRouteInspector {
    public static func currentDefaultOutput() -> AudioOutputDeviceSnapshot {
        var deviceID = AudioDeviceID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let status = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &deviceID)
        guard status == noErr, deviceID != AudioDeviceID(kAudioObjectUnknown) else {
            return AudioOutputDeviceSnapshot(deviceID: 0, name: "Unknown", transportType: 0, route: .unknown)
        }

        let name = deviceName(deviceID) ?? "Audio Device \(deviceID)"
        let transport = transportType(deviceID)
        let route = classify(name: name, transportType: transport)
        return AudioOutputDeviceSnapshot(deviceID: deviceID, name: name, transportType: transport, route: route)
    }

    public static func classify(name: String, transportType: UInt32) -> AudioOutputRoute {
        let lowered = name.lowercased()
        if lowered.contains("headphone") || lowered.contains("airpods") || lowered.contains("earbuds") || lowered.contains("耳机") {
            return .privateHeadphones
        }
        if transportType == kAudioDeviceTransportTypeBluetooth || transportType == kAudioDeviceTransportTypeBluetoothLE {
            return .privateHeadphones
        }
        if transportType == kAudioDeviceTransportTypeBuiltIn {
            return .builtInSpeaker
        }
        if transportType == kAudioDeviceTransportTypeHDMI || transportType == kAudioDeviceTransportTypeDisplayPort || transportType == kAudioDeviceTransportTypeAirPlay {
            return .externalSpeaker
        }
        return .externalSpeaker
    }

    private static func deviceName(_ id: AudioDeviceID) -> String? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioObjectPropertyName,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfName: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        let status = AudioObjectGetPropertyData(id, &address, 0, nil, &size, &cfName)
        guard status == noErr, let str = cfName?.takeRetainedValue() as String? else { return nil }
        return str
    }

    private static func transportType(_ id: AudioDeviceID) -> UInt32 {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyTransportType,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var value: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        let status = AudioObjectGetPropertyData(id, &address, 0, nil, &size, &value)
        return status == noErr ? value : 0
    }
}

/// Owns the HAL registration and delivers route snapshots on the main actor.
@MainActor
public final class CoreAudioRouteObserver {
    private let onChange: @MainActor (AudioOutputDeviceSnapshot) -> Void
    private var listener: OpaquePointer?
    private var registration: UInt64 = 0

    public init(onChange: @escaping @MainActor (AudioOutputDeviceSnapshot) -> Void) {
        self.onChange = onChange
    }

    @discardableResult
    public func startObserving() -> OSStatus {
        guard listener == nil else { return noErr }
        registration &+= 1
        let token = registration
        // The C registration preserves the HAL block's identity across add/remove.
        return SidelampAddDefaultOutputListener({ [weak self] in
            MainActor.assumeIsolated {
                guard let self, self.registration == token, self.listener != nil else { return }
                self.onChange(CoreAudioRouteInspector.currentDefaultOutput())
            }
        }, &listener)
    }

    public func stop() {
        guard let listener else { return }
        self.listener = nil
        SidelampRemoveDefaultOutputListener(listener)
    }

    isolated deinit { stop() }
}
