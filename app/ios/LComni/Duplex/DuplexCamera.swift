import AVFoundation
import CoreImage
import SwiftUI
import UIKit
import os

///
nonisolated final class DuplexCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    let session = AVCaptureSession()

    private let log = Logger(subsystem: "com.tianchi.Comni", category: "duplex.camera")
    private let sessionQueue = DispatchQueue(label: "comni.duplex.camera.session")
    private let frameQueue = DispatchQueue(label: "comni.duplex.camera.frames")
    private let output = AVCaptureVideoDataOutput()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private let lock = NSLock()

    private var latestBuffer: CVPixelBuffer?
    private var latestPath: String?
    private var encodeIndex = 0
    private var lastEncodeMs: Int64 = 0
    private let lowRate = ProcessInfo.processInfo.environment["OMNI_CAMERA_LOW"] == "1"
    private let traceRate = ProcessInfo.processInfo.environment["OMNI_PHASE_TRACE"] == "1"
    private var epochMs: Int64 = 0
    private var frames = 0
    private var encodes = 0
    private var configured = false
    private var input: AVCaptureDeviceInput?
    private var frontInput: AVCaptureDeviceInput?
    private var backInput: AVCaptureDeviceInput?
    private var isRunningFlag = false
    private var position: AVCaptureDevice.Position = .front
    private var activeDevice: AVCaptureDevice?

    var isFrontCamera: Bool {
        lock.lock()
        defer { lock.unlock() }
        return position == .front
    }

    var currentDevice: AVCaptureDevice? {
        lock.lock()
        defer { lock.unlock() }
        return activeDevice
    }

    private let frameDir: URL = {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("duplex-camera", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    static var isAvailable: Bool {
        AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front) != nil
            || AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) != nil
    }

    var isRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return isRunningFlag
    }


    func start() async -> Bool {
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        log.info("camera auth status=\(status.rawValue)")
        switch status {
        case .authorized:
            break
        case .notDetermined:
            let granted = await AVCaptureDevice.requestAccess(for: .video)
            guard granted else { return false }
        case .denied, .restricted:
            return false
        @unknown default:
            return false
        }
        return await withCheckedContinuation { cont in
            sessionQueue.async { [weak self] in
                guard let self else {
                    cont.resume(returning: false)
                    return
                }
                self.configureIfNeeded()
                if let device = self.input?.device { self.configureFrameRate(device) }
                if !self.session.isRunning {
                    self.session.startRunning()
                }
                let ok = self.session.isRunning
                self.lock.lock()
                self.isRunningFlag = ok
                self.lock.unlock()
                self.log.info("camera start: running=\(ok) inputs=\(self.session.inputs.count) outputs=\(self.session.outputs.count)")
                cont.resume(returning: ok)
            }
        }
    }

    func stop() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if self.session.isRunning {
                self.session.stopRunning()
            }
            self.lock.lock()
            self.isRunningFlag = false
            self.latestBuffer = nil
            self.latestPath = nil
            self.lock.unlock()
        }
    }

    func flip(completion: @escaping @MainActor () -> Void = {}) {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            let next: AVCaptureDevice.Position = self.position == .front ? .back : .front
            guard let newInput = (next == .front ? self.frontInput : self.backInput) else {
                Task { @MainActor in completion() }
                return
            }
            let device = newInput.device
            self.session.beginConfiguration()
            if let old = self.input {
                self.session.removeInput(old)
            }
            let switched = self.session.canAddInput(newInput)
            if switched {
                self.session.addInput(newInput)
                self.input = newInput
            } else if let old = self.input {
                self.session.addInput(old)
            }
            self.session.commitConfiguration()
            if switched {
                self.configureFrameRate(device)
                self.lock.lock()
                self.position = next
                self.activeDevice = device
                self.lock.unlock()
                self.configureOutputConnectionLocked()
            }
            Task { @MainActor in completion() }
        }
    }


    private func configureFrameRate(_ device: AVCaptureDevice) {
        guard lowRate else { return }
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            guard device.activeFormat.videoSupportedFrameRateRanges.contains(where: {
                $0.minFrameRate <= 15 && $0.maxFrameRate >= 15
            }) else {
                fputs("UI camera 15fps unsupported\n", stderr)
                return
            }
            let duration = CMTime(value: 1, timescale: 15)
            device.activeVideoMaxFrameDuration = duration
            device.activeVideoMinFrameDuration = duration
        } catch {
            fputs("UI camera lock failed\n", stderr)
        }
    }

    private func configureIfNeeded() {
        guard !configured else { return }
        configured = true

        session.beginConfiguration()
        session.sessionPreset = .hd1280x720

        if let frontDevice = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front) {
            frontInput = try? AVCaptureDeviceInput(device: frontDevice)
        }
        if let backDevice = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) {
            backInput = try? AVCaptureDeviceInput(device: backDevice)
        }
        let preferred = position == .front ? frontInput : backInput
        let fallback = position == .front ? backInput : frontInput
        if let input = preferred ?? fallback, session.canAddInput(input) {
            session.addInput(input)
            self.input = input
            lock.lock()
            self.activeDevice = input.device
            self.position = input.device.position
            lock.unlock()
        }
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ]
        output.setSampleBufferDelegate(self, queue: frameQueue)
        if session.canAddOutput(output) {
            session.addOutput(output)
        }
        session.commitConfiguration()
        configureOutputConnectionLocked()
    }

    ///
    private func configureOutputConnectionLocked() {
        guard let conn = output.connection(with: .video) else { return }
        if conn.isVideoMirroringSupported {
            conn.automaticallyAdjustsVideoMirroring = false
            conn.isVideoMirrored = false
        }
    }

    func setOutputRotationAngle(_ angle: CGFloat) {
        sessionQueue.async { [weak self] in
            guard let self, let conn = self.output.connection(with: .video) else { return }
            if conn.isVideoRotationAngleSupported(angle) {
                conn.videoRotationAngle = angle
            }
        }
    }

    func logRotation(previewAngle: CGFloat, captureAngle: CGFloat) {
        log.info("camera rotation: preview=\(previewAngle) capture=\(captureAngle) front=\(self.isFrontCamera)")
    }


    nonisolated func captureOutput(_ output: AVCaptureOutput,
                                   didOutput sampleBuffer: CMSampleBuffer,
                                   from connection: AVCaptureConnection) {
        guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        let now = Int64(DispatchTime.now().uptimeNanoseconds / 1_000_000)
        lock.lock()
        latestBuffer = buffer
        let last = lastEncodeMs
        let due = last == 0 || now - last >= (lowRate ? 900 : 450)
        if due { lastEncodeMs = now }
        lock.unlock()
        if traceRate {
            if epochMs == 0 { epochMs = now }
            frames += 1
            if due { encodes += 1 }
            if now - epochMs >= 10000 {
                fputs("UI rate span=\(now - epochMs) frames=\(frames) jpeg=\(encodes)\n", stderr)
                epochMs = now
                frames = 0
                encodes = 0
            }
        }
        guard due else { return }

        encodeJPEG(buffer)
    }

    private func encodeJPEG(_ buffer: CVPixelBuffer) {
        var image = CIImage(cvPixelBuffer: buffer)
        let maxSide = max(image.extent.width, image.extent.height)
        let scale = maxSide > 640 ? 640.0 / maxSide : 1.0
        if scale < 1.0 {
            image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }
        guard let data = ciContext.jpegRepresentation(
            of: image,
            colorSpace: CGColorSpaceCreateDeviceRGB(),
            options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.8]
        ) else { return }

        lock.lock()
        let idx = encodeIndex
        encodeIndex = (encodeIndex + 1) % 6
        lock.unlock()

        let url = frameDir.appendingPathComponent("frame-\(idx).jpg")
        do {
            try data.write(to: url, options: .atomic)
            lock.lock()
            latestPath = url.path(percentEncoded: false)
            lock.unlock()
        } catch {
        }
    }

    func latestJPEGPath() -> String? {
        lock.lock()
        defer { lock.unlock() }
        guard isRunningFlag else { return nil }
        return latestPath
    }
}


///
struct DuplexCameraPreview: UIViewRepresentable {
    let camera: DuplexCamera
    let token: Int

    final class Coordinator {
        private weak var camera: DuplexCamera?
        private weak var view: PreviewView?
        private var rotationCoordinator: AVCaptureDevice.RotationCoordinator?
        private weak var configuredDevice: AVCaptureDevice?
        private var observations: [NSKeyValueObservation] = []
        private var lastLoggedKey: String?

        func update(view: PreviewView, camera: DuplexCamera, token: Int) {
            self.camera = camera
            self.view = view
            if let device = camera.currentDevice, configuredDevice !== device {
                configure(device: device, layer: view.preview)
            }
            apply()
        }

        private func configure(device: AVCaptureDevice, layer: AVCaptureVideoPreviewLayer) {
            observations.removeAll()
            rotationCoordinator = nil
            configuredDevice = device
            let coordinator = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: layer)
            rotationCoordinator = coordinator
            observations = [
                coordinator.observe(\.videoRotationAngleForHorizonLevelPreview, options: [.new]) { [weak self] _, _ in
                    Task { @MainActor in self?.apply() }
                },
                coordinator.observe(\.videoRotationAngleForHorizonLevelCapture, options: [.new]) { [weak self] _, _ in
                    Task { @MainActor in self?.apply() }
                },
            ]
        }

        func apply() {
            guard let view, view.window != nil, let layer = view.preview as AVCaptureVideoPreviewLayer?,
                  let conn = layer.connection, let coordinator = rotationCoordinator,
                  let camera else { return }
            let previewAngle = coordinator.videoRotationAngleForHorizonLevelPreview
            let captureAngle = coordinator.videoRotationAngleForHorizonLevelCapture
            if conn.isVideoMirroringSupported {
                conn.automaticallyAdjustsVideoMirroring = false
                conn.isVideoMirrored = camera.isFrontCamera
            }
            if conn.isVideoRotationAngleSupported(previewAngle) {
                conn.videoRotationAngle = previewAngle
            }
            camera.setOutputRotationAngle(captureAngle)
            let key = "\(previewAngle)/\(captureAngle)/\(camera.isFrontCamera)"
            if key != lastLoggedKey {
                lastLoggedKey = key
                camera.logRotation(previewAngle: previewAngle, captureAngle: captureAngle)
            }
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.backgroundColor = .black
        view.preview.session = camera.session
        view.preview.videoGravity = .resizeAspectFill
        view.onLayout = { [weak coordinator = context.coordinator, weak view] in
            guard let view else { return }
            coordinator?.update(view: view, camera: camera, token: token)
        }
        context.coordinator.update(view: view, camera: camera, token: token)
        return view
    }

    func updateUIView(_ view: PreviewView, context: Context) {
        view.preview.session = camera.session
        context.coordinator.update(view: view, camera: camera, token: token)
    }
}

extension DuplexCameraPreview {
    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var preview: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
        var onLayout: (() -> Void)?

        override func didMoveToWindow() {
            super.didMoveToWindow()
            onLayout?()
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            onLayout?()
        }
    }
}
