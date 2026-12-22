import AVFoundation
import Foundation
import SidelampDuplexCore
@testable import SidelampMacMedia
import Testing

@MainActor
private final class FakeCameraPresenceBackend: CameraPresenceBackend {
    var status: AVAuthorizationStatus = .authorized
    var isRunning = false
    var startedDeviceIDs: [String?] = []
    var stopCount = 0
    private var observationHandler: (@Sendable (DeskPresenceObservation) -> Void)?

    func cameraAuthorizationStatus() -> AVAuthorizationStatus { status }

    func requestCameraAccess(_ handler: @escaping @Sendable (Bool) -> Void) {
        handler(status == .authorized)
    }

    func startCapture(
        deviceUniqueID: String?,
        sampleIntervalSeconds: Double,
        onObservation: @escaping @Sendable (DeskPresenceObservation) -> Void
    ) throws {
        startedDeviceIDs.append(deviceUniqueID)
        isRunning = true
        observationHandler = onObservation
    }

    func stopCapture() {
        isRunning = false
        stopCount += 1
        observationHandler = nil
    }

    func emit(_ observation: DeskPresenceObservation) {
        observationHandler?(observation)
    }
}

@MainActor
private final class MinimalAudioBackend: AudioCaptureBackend {
    func startRouteObserving(_ onChange: @escaping @MainActor (AudioOutputDeviceSnapshot) -> Void) -> OSStatus { noErr }
    func stopRouteObserving() {}
    func currentDefaultOutput() -> AudioOutputDeviceSnapshot {
        AudioOutputDeviceSnapshot(deviceID: 1, name: "Headphones", transportType: 0, route: .privateHeadphones)
    }
    func microphoneAuthorizationStatus() -> AVAuthorizationStatus { .authorized }
    func requestMicrophoneAccess(_ handler: @escaping @Sendable (Bool) -> Void) { handler(true) }
    func startGraph(muted: Bool, recordsMicrophone: Bool, recordsPlayback: Bool) throws -> any AudioCaptureGraphHandle {
        fatalError("Audio graph not needed for camera presence tests")
    }
}

@MainActor
@Suite("Camera presence sensor L1 truth and security boundaries")
struct CameraPresenceSensorTests {
    @Test("Authorized sensor lights isCapturing, forwards observations, and extinguishes L1 on stop or denial")
    func testSensorLifecycleAndPermissionGuard() async throws {
        let backend = FakeCameraPresenceBackend()
        let sensor = MacCameraPresenceSensor(backend: backend)
        var states: [Bool] = []
        var observations: [DeskPresenceObservation] = []
        sensor.onCaptureStateChanged = { states.append($0) }
        sensor.onObservation = { observations.append($0) }

        try sensor.start(deviceUniqueID: "usb-cam-1")
        #expect(sensor.isCapturing)
        #expect(states == [true])
        #expect(backend.startedDeviceIDs == ["usb-cam-1"])

        let sample = DeskPresenceObservation(personDetected: true, faceOrientation: .facingScreen)
        try await awaitSignal("camera presence observation", register: { complete in
            sensor.onObservation = {
                observations.append($0)
                complete()
            }
        }, trigger: {
            backend.emit(sample)
        })
        #expect(observations == [sample])

        sensor.stop()
        #expect(!sensor.isCapturing)
        #expect(states == [true, false])

        // Denied permission throws honestly without lighting capture.
        backend.status = .denied
        #expect(throws: CameraPresenceError.permissionDenied) {
            try sensor.start()
        }
        #expect(!sensor.isCapturing)
    }

    @Test("MacAudioHost integrates cameraSending into L1 HardwareCaptureTruth and stops camera on security boundaries")
    func testMacAudioHostCameraL1AndSecurityBoundaries() throws {
        let tempDir = makeTestTempDir("sidelamp-camera-host")
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let camBackend = FakeCameraPresenceBackend()
        let sensor = MacCameraPresenceSensor(backend: camBackend)
        let host = MacAudioHost(
            recordingsDirectory: tempDir,
            backend: MinimalAudioBackend(),
            contentionProvider: FakeContentionProvider(),
            cameraSensor: sensor
        )

        var truths: [HardwareCaptureTruth] = []
        host.onCaptureTruthChanged = { truths.append($0) }

        try host.startCameraPresenceSensing(deviceUniqueID: nil)
        #expect(host.captureTruth.cameraSending)
        #expect(!host.captureTruth.micCapturing)
        #expect(host.captureTruth.isAnyCapturing)
        #expect(truths.last?.cameraSending == true)

        // Screen lock boundary immediately extinguishes camera L1.
        host.handleSecurityBoundaryEvent(.screenLocked)
        #expect(!host.captureTruth.cameraSending)
        #expect(!host.captureTruth.isAnyCapturing)

        // Audio contention also extinguishes camera L1.
        try host.startCameraPresenceSensing(deviceUniqueID: nil)
        #expect(host.captureTruth.cameraSending)
        host.handleSecurityBoundaryEvent(.audioContention)
        #expect(!host.captureTruth.cameraSending)
    }
}
