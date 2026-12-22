import CoreFoundation
import Darwin
import Foundation
import IOKit.ps
import Metal
import SidelampDuplexCore

/// Samples the Mac once at composition and refreshes power on the main run loop.
@MainActor
final class MacDeviceHardwareProbe {
    private weak var store: DuplexSessionStore?
    private var powerSourceObserver: CFRunLoopSource?

    func startObserving(store: DuplexSessionStore) {
        self.store = store
        store.hardwareProfile = DeviceHardwareProfile(chipName: Self.chipName(),
                                                       acceleratorLabel: MTLCreateSystemDefaultDevice() == nil ? "CPU" : "Metal",
                                                       powerSource: Self.powerSource())
        guard powerSourceObserver == nil else { return }
        let context = Unmanaged.passUnretained(self).toOpaque()
        guard let source = IOPSNotificationCreateRunLoopSource({ context in
            guard let context else { return }
            // The callback only runs on the main run loop where we register the source.
            MainActor.assumeIsolated {
                Unmanaged<MacDeviceHardwareProbe>.fromOpaque(context).takeUnretainedValue().refreshPowerSource()
            }
        }, context)?.takeRetainedValue() else { return }
        powerSourceObserver = source
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
    }

    isolated deinit {
        if let powerSourceObserver { CFRunLoopSourceInvalidate(powerSourceObserver) }
    }

    private func refreshPowerSource() {
        guard let store else { return }
        let power = Self.powerSource()
        if store.hardwareProfile.powerSource != power { store.hardwareProfile.powerSource = power }
    }

    private static func chipName() -> String {
        #if arch(arm64)
        let fallback = "Apple Silicon"
        #elseif arch(x86_64)
        let fallback = "x86_64"
        #else
        let fallback = AppLS("本机芯片")
        #endif
        var size = 0
        let key = "machdep.cpu.brand_string"
        guard sysctlbyname(key, nil, &size, nil, 0) == 0, (1...4096).contains(size) else { return fallback }
        var bytes = [UInt8](repeating: 0, count: size)
        let status = bytes.withUnsafeMutableBytes { sysctlbyname(key, $0.baseAddress, &size, nil, 0) }
        guard status == 0 else { return fallback }
        let name = String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return name.isEmpty ? fallback : name
    }

    static func powerSource() -> DevicePowerSource {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let type = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() else { return .unknown }
        switch type as String {
        case kIOPMACPowerKey: return .acPower
        case kIOPMBatteryPowerKey: break
        default: return .unknown
        }
        let sources = IOPSCopyPowerSourcesList(info)?.takeRetainedValue() as? [CFTypeRef] ?? []
        for source in sources {
            guard let details = IOPSGetPowerSourceDescription(info, source)?.takeUnretainedValue() as? [String: Any],
                  details[kIOPSTypeKey] as? String == kIOPSInternalBatteryType,
                  details[kIOPSIsPresentKey] as? Bool != false,
                  let current = details[kIOPSCurrentCapacityKey] as? Int,
                  let maximum = details[kIOPSMaxCapacityKey] as? Int, maximum > 0, (0...maximum).contains(current) else { continue }
            return .battery(percent: Int((100 * Double(current) / Double(maximum)).rounded()))
        }
        return .battery(percent: nil)
    }
}
