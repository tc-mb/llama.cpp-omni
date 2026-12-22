@preconcurrency import AVFoundation
import CoreAudio
import CoreFoundation
import CoreMedia
import Foundation
import SidelampDuplexCore
import OSLog
import Vision

// MARK: - Native macOS Audio & Camera Device Enumeration

public enum MediaDeviceKind: String, Sendable, Equatable {
    case audioInput
    case audioOutput
    case camera
}

public struct MediaDeviceDescriptor: Identifiable, Hashable, Sendable {
    public let id: String
    public let name: String
    public let isDefault: Bool
    public let kind: MediaDeviceKind

    public init(id: String, name: String, isDefault: Bool, kind: MediaDeviceKind) {
        self.id = id
        self.name = name
        self.isDefault = isDefault
        self.kind = kind
    }
}

/// Read-only hardware device discovery for macOS audio inputs/outputs and cameras (zero permission prompts).
public enum MediaDeviceCatalog {
    public static func cameraDevices() -> [MediaDeviceDescriptor] {
        let defaultID = AVCaptureDevice.default(for: .video)?.uniqueID
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .external, .continuityCamera],
            mediaType: .video,
            position: .unspecified
        )
        return discovery.devices.map { device in
            MediaDeviceDescriptor(
                id: device.uniqueID,
                name: device.localizedName,
                isDefault: device.uniqueID == defaultID,
                kind: .camera
            )
        }
    }

    public static func audioInputDevices() -> [MediaDeviceDescriptor] {
        audioDevices(scope: kAudioDevicePropertyScopeInput, defaultSelector: kAudioHardwarePropertyDefaultInputDevice, kind: .audioInput)
    }

    public static func audioOutputDevices() -> [MediaDeviceDescriptor] {
        audioDevices(scope: kAudioDevicePropertyScopeOutput, defaultSelector: kAudioHardwarePropertyDefaultOutputDevice, kind: .audioOutput)
    }

    private static func audioDevices(
        scope: AudioObjectPropertyScope,
        defaultSelector: AudioObjectPropertySelector,
        kind: MediaDeviceKind
    ) -> [MediaDeviceDescriptor] {
        let defaultID = defaultAudioDeviceID(selector: defaultSelector)
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size) == noErr,
              size > 0 else {
            return []
        }
        let count = Int(size) / MemoryLayout<AudioDeviceID>.size
        var ids = Array(repeating: AudioDeviceID(0), count: count)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &ids) == noErr else {
            return []
        }
        return ids.compactMap { deviceID in
            guard hasChannels(deviceID: deviceID, scope: scope),
                  let uid = stringProperty(deviceID: deviceID, selector: kAudioDevicePropertyDeviceUID),
                  let name = stringProperty(deviceID: deviceID, selector: kAudioObjectPropertyName) else {
                return nil
            }
            return MediaDeviceDescriptor(id: uid, name: name, isDefault: deviceID == defaultID, kind: kind)
        }
    }

    private static func defaultAudioDeviceID(selector: AudioObjectPropertySelector) -> AudioDeviceID {
        var deviceID = AudioDeviceID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var address = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let status = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &deviceID)
        return status == noErr ? deviceID : AudioDeviceID(kAudioObjectUnknown)
    }

    private static func hasChannels(deviceID: AudioDeviceID, scope: AudioObjectPropertyScope) -> Bool {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamConfiguration,
            mScope: scope,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(deviceID, &address, 0, nil, &size) == noErr, size > 0 else {
            return false
        }
        let rawBuffer = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { rawBuffer.deallocate() }
        guard AudioObjectGetPropertyData(deviceID, &address, 0, nil, &size, rawBuffer) == noErr else {
            return false
        }
        let listPointer = rawBuffer.assumingMemoryBound(to: AudioBufferList.self)
        let buffers = UnsafeMutableAudioBufferListPointer(listPointer)
        return buffers.contains { $0.mNumberChannels > 0 }
    }

    private static func stringProperty(deviceID: AudioDeviceID, selector: AudioObjectPropertySelector) -> String? {
        var address = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfValue: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(deviceID, &address, 0, nil, &size, &cfValue) == noErr,
              let value = cfValue?.takeRetainedValue() as String?,
              !value.isEmpty else {
            return nil
        }
        return value
    }
}

// MARK: - Camera Presence Sensor (`AVCaptureSession` + Apple `Vision`, RAM-only, L1 truthful)

public enum CameraPresenceError: LocalizedError, Sendable, Equatable {
    case permissionDenied
    case noCameraAvailable
    case sessionConfigurationFailed

    public var errorDescription: String? {
        switch self {
        case .permissionDenied:
            MediaL10n.string("无法访问摄像头，请在「系统设置 → 隐私与安全性 → 摄像头」中授权。")
        case .noCameraAvailable:
            MediaL10n.string("当前没有检测到可用的摄像头设备。")
        case .sessionConfigurationFailed:
            MediaL10n.string("无法启动摄像头桌前感知，请检查摄像头是否被占用或重新选择设备。")
        }
    }
}

@MainActor
protocol CameraPresenceBackend: AnyObject {
    var isRunning: Bool { get }
    func cameraAuthorizationStatus() -> AVAuthorizationStatus
    func requestCameraAccess(_ handler: @escaping @Sendable (Bool) -> Void)
    func startCapture(
        deviceUniqueID: String?,
        sampleIntervalSeconds: Double,
        onObservation: @escaping @Sendable (DeskPresenceObservation) -> Void
    ) throws
    func stopCapture()
}

/// Low-rate RAM-only `AVCaptureSession` + Apple `Vision` presence detector (`system-integration.md` §1).
/// Never writes any camera frames to disk.
private final class LiveCameraPresenceBackend: NSObject, CameraPresenceBackend, @unchecked Sendable {
    private static let logger = Logger(subsystem: "dev.icebluesakura.sidelamp.macos", category: "CameraPresence")
    private let queue = CameraFrames.sharedQueue
    private let stateLock = UnfairLock()
    private var session: AVCaptureSession?
    private var delegateProxy: SampleBufferDelegate?
    private var running = false

    @MainActor
    var isRunning: Bool {
        stateLock.withLock { running }
    }

    @MainActor
    func cameraAuthorizationStatus() -> AVAuthorizationStatus {
        AVCaptureDevice.authorizationStatus(for: .video)
    }

    @MainActor
    func requestCameraAccess(_ handler: @escaping @Sendable (Bool) -> Void) {
        AVCaptureDevice.requestAccess(for: .video, completionHandler: handler)
    }

    @MainActor
    func startCapture(
        deviceUniqueID: String?,
        sampleIntervalSeconds: Double,
        onObservation: @escaping @Sendable (DeskPresenceObservation) -> Void
    ) throws {
        stopCapture()

        let device: AVCaptureDevice?
        if let uniqueID = deviceUniqueID, !uniqueID.isEmpty {
            device = AVCaptureDevice(uniqueID: uniqueID) ?? AVCaptureDevice.default(for: .video)
        } else {
            device = AVCaptureDevice.default(for: .video)
        }
        guard let device else { throw CameraPresenceError.noCameraAvailable }

        let session = AVCaptureSession()
        session.beginConfiguration()
        if session.canSetSessionPreset(.low) {
            session.sessionPreset = .low
        } else if session.canSetSessionPreset(.medium) {
            session.sessionPreset = .medium
        }

        let input: AVCaptureDeviceInput
        do {
            input = try AVCaptureDeviceInput(device: device)
        } catch {
            Self.logger.error("Camera input failed: \(error.localizedDescription, privacy: .public)")
            throw CameraPresenceError.sessionConfigurationFailed
        }
        guard session.canAddInput(input) else {
            throw CameraPresenceError.sessionConfigurationFailed
        }
        session.addInput(input)

        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        let proxy = SampleBufferDelegate(
            sampleIntervalSeconds: max(0.5, sampleIntervalSeconds),
            onObservation: onObservation
        )
        output.setSampleBufferDelegate(proxy, queue: queue)
        guard session.canAddOutput(output) else {
            throw CameraPresenceError.sessionConfigurationFailed
        }
        session.addOutput(output)
        session.commitConfiguration()

        self.session = session
        self.delegateProxy = proxy
        stateLock.withLock { running = true }
        queue.async {
            session.startRunning()
        }
    }

    @MainActor
    func stopCapture() {
        stateLock.withLock { running = false }
        let activeSession = session
        session = nil
        delegateProxy = nil
        if let activeSession {
            queue.async {
                if activeSession.isRunning {
                    activeSession.stopRunning()
                }
            }
        }
    }

    private final class SampleBufferDelegate: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
        private let sampleIntervalSeconds: Double
        private let onObservation: @Sendable (DeskPresenceObservation) -> Void
        private var lastEvaluatedUptime: TimeInterval = 0

        init(sampleIntervalSeconds: Double, onObservation: @escaping @Sendable (DeskPresenceObservation) -> Void) {
            self.sampleIntervalSeconds = sampleIntervalSeconds
            self.onObservation = onObservation
        }

        func captureOutput(
            _ output: AVCaptureOutput,
            didOutput sampleBuffer: CMSampleBuffer,
            from connection: AVCaptureConnection
        ) {
            let uptime = ProcessInfo.processInfo.systemUptime
            guard uptime - lastEvaluatedUptime >= sampleIntervalSeconds else { return }
            lastEvaluatedUptime = uptime

            guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
            let observation = Self.evaluateFrame(pixelBuffer: pixelBuffer, observedAt: .now)
            onObservation(observation)
        }

        private static func evaluateFrame(pixelBuffer: CVPixelBuffer, observedAt: Date) -> DeskPresenceObservation {
            let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
            let faceRequest = VNDetectFaceRectanglesRequest()
            do {
                try handler.perform([faceRequest])
                if let faces = faceRequest.results, !faces.isEmpty {
                    let primary = faces.max { lhs, rhs in
                        (lhs.boundingBox.width * lhs.boundingBox.height) < (rhs.boundingBox.width * rhs.boundingBox.height)
                    }
                    let orientation: FaceOrientationCue
                    if let yaw = primary?.yaw?.doubleValue {
                        orientation = abs(yaw) <= 0.45 ? .facingScreen : .turnedAway
                    } else {
                        orientation = .facingScreen
                    }
                    return DeskPresenceObservation(
                        personDetected: true,
                        faceOrientation: orientation,
                        observedAt: observedAt
                    )
                }
            } catch {
                // Fall through to upper-body detection if face detection errors.
            }

            let humanRequest = VNDetectHumanRectanglesRequest()
            humanRequest.upperBodyOnly = true
            do {
                try handler.perform([humanRequest])
                if let humans = humanRequest.results, !humans.isEmpty {
                    return DeskPresenceObservation(
                        personDetected: true,
                        faceOrientation: .turnedAway,
                        observedAt: observedAt
                    )
                }
            } catch {
                return DeskPresenceObservation(personDetected: false, faceOrientation: .unknown, observedAt: observedAt)
            }

            return DeskPresenceObservation(personDetected: false, faceOrientation: .unknown, observedAt: observedAt)
        }
    }
}

/// Manages optional low-rate camera presence sensing strictly in RAM (`live-session.md` §3).
/// Reports authoritative `isCapturing` state to drive `HardwareCaptureTruth.cameraSending` (`L1`).
@MainActor
public final class MacCameraPresenceSensor {
    public private(set) var isCapturing = false
    public var sampleIntervalSeconds: Double = 1.0
    public var onCaptureStateChanged: (@MainActor (Bool) -> Void)?
    public var onObservation: (@MainActor (DeskPresenceObservation) -> Void)?

    private let backend: any CameraPresenceBackend
    private var generation: UInt64 = 0

    public convenience init() {
        self.init(backend: LiveCameraPresenceBackend())
    }

    init(backend: any CameraPresenceBackend) {
        self.backend = backend
    }

    public func start(deviceUniqueID: String? = nil) throws {
        generation &+= 1
        let token = generation
        let status = backend.cameraAuthorizationStatus()
        switch status {
        case .denied, .restricted:
            setCapturing(false)
            throw CameraPresenceError.permissionDenied
        case .notDetermined:
            backend.requestCameraAccess { [weak self] granted in
                Task { @MainActor in
                    guard let self, self.generation == token else { return }
                    guard granted else {
                        self.setCapturing(false)
                        return
                    }
                    try? self.beginBackendCapture(deviceUniqueID: deviceUniqueID, token: token)
                }
            }
        case .authorized:
            try beginBackendCapture(deviceUniqueID: deviceUniqueID, token: token)
        @unknown default:
            setCapturing(false)
            throw CameraPresenceError.permissionDenied
        }
    }

    public func stop() {
        generation &+= 1
        backend.stopCapture()
        setCapturing(false)
    }

    private func beginBackendCapture(deviceUniqueID: String?, token: UInt64) throws {
        try backend.startCapture(
            deviceUniqueID: deviceUniqueID,
            sampleIntervalSeconds: sampleIntervalSeconds
        ) { [weak self] observation in
            Task { @MainActor in
                guard let self, self.generation == token, self.isCapturing else { return }
                self.onObservation?(observation)
            }
        }
        setCapturing(backend.isRunning)
    }

    private func setCapturing(_ next: Bool) {
        guard isCapturing != next else { return }
        isCapturing = next
        onCaptureStateChanged?(next)
    }

    isolated deinit {
        backend.stopCapture()
    }
}
