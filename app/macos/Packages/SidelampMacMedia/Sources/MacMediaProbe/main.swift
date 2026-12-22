import Darwin
import Foundation
import SidelampDuplexCore
import SidelampMacMedia

let arguments = Array(CommandLine.arguments.dropFirst())
if arguments == ["--help"] || arguments == ["-h"] {
    print("""
        Usage: mac-media-probe [--probe-aec | --watch-route <seconds> | --watch-contention <seconds>]

        Examples:
          mac-media-probe
          mac-media-probe --probe-aec
          mac-media-probe --watch-route 10
          mac-media-probe --watch-contention 10
        """)
    exit(0)
}

let watchRouteSeconds: Double?
let watchContentionSeconds: Double?
if arguments.isEmpty || arguments == ["--probe-aec"] {
    watchRouteSeconds = nil
    watchContentionSeconds = nil
} else if arguments.count == 2, arguments[0] == "--watch-route",
          let seconds = Double(arguments[1]), seconds > 0, seconds <= 3600 {
    watchRouteSeconds = seconds
    watchContentionSeconds = nil
} else if arguments.count == 2, arguments[0] == "--watch-contention",
          let seconds = Double(arguments[1]), seconds > 0, seconds <= 3600 {
    watchRouteSeconds = nil
    watchContentionSeconds = seconds
} else {
    fail("Expected --probe-aec, --watch-route <seconds>, or --watch-contention <seconds> in (0, 3600]. See --help.", code: 2)
}

/// Standalone hardware probe CLI (`swift run --package-path Packages/SidelampMacMedia mac-media-probe`)
/// allowing rapid macOS CoreAudio / VoiceProcessingIO / contention inspection without opening Xcode.
let output = CoreAudioRouteInspector.currentDefaultOutput()
let contentionSnapshot = CoreAudioContentionInspector.currentSnapshot()
let contentionState = AudioContentionMonitor.classify(contentionSnapshot)

print("Sidelamp mac-media-probe")
print("  defaultOutputDeviceID : \(output.deviceID)")
print("  defaultOutputName     : \(output.name)")
print("  transportType         : 0x\(String(output.transportType, radix: 16))")
print("  classifiedRoute       : \(output.route.rawValue) (private=\(output.route.isPrivate))")
print("  defaultInputDeviceID  : \(contentionSnapshot.defaultInputDeviceID)")
print("  defaultInputRunning   : \(contentionSnapshot.defaultInputRunningSomewhere)")
print("  audioContention       : \(formatContention(contentionState))")
let cameras = MediaDeviceCatalog.cameraDevices()
print("  cameraDevices         : \(cameras.isEmpty ? "none" : cameras.map { "\($0.name)\($0.isDefault ? " [default]" : "")" }.joined(separator: ", "))")

if arguments == ["--probe-aec"] {
    do {
        if try AudioEngineGraph.probeAEC() {
            print("  VoiceProcessingIO AEC: enabled; AVAudioEngine started")
        } else {
            fail("VoiceProcessingIO AEC unavailable; AVAudioEngine started without it.")
        }
    } catch {
        fail("VoiceProcessingIO AEC setup failed: \(error.localizedDescription)")
    }
}

if let watchRouteSeconds {
    let observer = CoreAudioRouteObserver { snapshot in
        print("  routeChanged          : \(snapshot.deviceID) \(snapshot.name) [\(snapshot.route.rawValue)]")
    }
    let status = observer.startObserving()
    guard status == 0 else { fail("Couldn't observe the default output (CoreAudio \(status)).") }
    print("  watchingRouteSeconds  : \(watchRouteSeconds)")
    try await Task.sleep(for: .seconds(watchRouteSeconds))
    observer.stop()
}

if let watchContentionSeconds {
    let monitor = AudioContentionMonitor { state in
        print("  contentionChanged     : \(formatContention(state))")
    }
    let status = monitor.startObserving()
    guard status == 0 else { fail("Couldn't observe CoreAudio contention (CoreAudio \(status)).") }
    print("  watchingContentionSec : \(watchContentionSeconds)")
    try await Task.sleep(for: .seconds(watchContentionSeconds))
    monitor.stopObserving()
}

func formatContention(_ state: AudioContentionState) -> String {
    switch state {
    case .clear:
        return "clear"
    case .contended(let info):
        let names = info.contendingProcesses.map { process in
            let label = process.bundleIdentifier ?? "unknown"
            return "\(label)(pid=\(process.pid))"
        }.joined(separator: ", ")
        return "contended(\(info.kind.rawValue): \(names))"
    }
}

func fail(_ message: String, code: Int32 = 1) -> Never {
    FileHandle.standardError.write(Data("mac-media-probe: \(message)\n".utf8))
    exit(code)
}
