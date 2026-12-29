import AVFoundation
import VideoToolbox
import LComniCore
import SwiftUI
import UIKit

/// Our own camera, presented modally from the key window.
///
/// Not `UIImagePickerController`. On a phone with the 35B model loaded the system picker took the
/// process down with a bare `SIGKILL` a few milliseconds after it appeared — the camera flashed and
/// the app came back. A plain `AVCaptureSession` under the same engine state survives, so what the
/// OS refused was the extra the picker brings: its own photo pipeline, its UI, its capture formats.
/// Owning the session means we pick a modest preset and only pay for the preview we show.
///
/// Authorization is requested before presenting: asking by presenting makes iOS raise the alert over
/// a viewfinder that has not drawn yet, which is the black screen people report.
@MainActor
enum CameraCapture {
    /// Strong reference while the camera is up. Presenting alone does not keep it alive across the
    /// dismissal that its own close button starts.
    private static var controller: CameraViewController?

    static var isAvailable: Bool { UIImagePickerController.isSourceTypeAvailable(.camera) }

    /// `onCapture` gets JPEG data. Returns false when there is no camera to show, so the caller can
    /// fall back to the photo library instead of doing nothing.
    @discardableResult
    static func present(onCapture: @escaping @MainActor (Data) -> Void) -> Bool {
        guard isAvailable, let host = keyWindow?.rootViewController else { return false }

        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            show(from: host, onCapture: onCapture)
            return true
        case .denied, .restricted:
            return false
        default:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                Task { @MainActor in
                    guard granted else { return }
                    // The alert is still dismissing when the completion fires; presenting in the same
                    // turn is what gets the request dropped.
                    try? await Task.sleep(for: .milliseconds(260))
                    if let host = keyWindow?.rootViewController {
                        show(from: host, onCapture: onCapture)
                    }
                }
            }
            return true
        }
    }

    private static func show(from host: UIViewController, onCapture: @escaping @MainActor (Data) -> Void) {
        // Present from whatever is already on top, or UIKit refuses while another controller is up.
        var presenter = host
        while let shown = presenter.presentedViewController, !shown.isBeingDismissed {
            presenter = shown
        }
        CameraLog.note("present from \(type(of: presenter)) \(LlamaEngine.memorySnapshot())")
        let camera = CameraViewController(onCapture: onCapture) { controller = nil }
        camera.modalPresentationStyle = .fullScreen
        camera.modalTransitionStyle = .coverVertical
        controller = camera
        presenter.present(camera, animated: true)
    }

    /// `-camera-selftest`, with optional `-camera-delay <seconds>` and `-camera-shoot`: opens the
    /// camera on launch and presses the shutter a few seconds in, logging to stderr. Verification
    /// only — the camera cannot be driven from a Mac.
    static func selfTest() {
        let arguments = ProcessInfo.processInfo.arguments
        let delay = arguments.firstIndex(of: "-camera-delay").flatMap {
            arguments.indices.contains($0 + 1) ? Double(arguments[$0 + 1]) : nil
        } ?? 2
        Task { @MainActor in
            try? await Task.sleep(for: .seconds(delay))
            let shown = present { data in
                FileHandle.standardError.write(Data("[camera] captured \(data.count) bytes\n".utf8))
            }
            FileHandle.standardError.write(Data("[camera] present=\(shown) mem=\(LlamaEngine.memorySnapshot())\n".utf8))
            let shoots = arguments.contains("-camera-shoot")
            for step in 1...20 {
                try? await Task.sleep(for: .milliseconds(500))
                FileHandle.standardError.write(Data("[camera] t+\(step * 500)ms controller=\(controller == nil ? "gone" : "up")\n".utf8))
                if shoots && step == 6 { controller?.takePhoto() }
            }
        }
    }

    private static var keyWindow: UIWindow? {
        UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .flatMap(\.windows)
            .first { $0.isKeyWindow }
    }
}

/// Where the camera went, written to `camera.log` in the app's container.
///
/// A process killed for memory leaves no crash report, so the only evidence left is the last line it
/// wrote. Each line is written straight through — no buffering — or a `SIGKILL` would take the tail
/// with it, which is exactly the part worth having.
nonisolated enum CameraLog {
    static var url: URL { AppPaths.root.appendingPathComponent("camera.log") }

    static func note(_ line: String) {
        // Debug only. This file exists for the one failure that leaves nothing behind — a process
        // the OS kills for memory writes no crash report, so a line-by-line trace is the only
        // evidence. Shipping it would write on every use of the camera for no reader.
        #if !DEBUG
        return
        #else
        let stamp = ISO8601DateFormatter.string(from: Date(), timeZone: .current, formatOptions: [.withTime, .withFractionalSeconds])
        guard let data = "[\(stamp)] \(line)\n".data(using: .utf8) else { return }
        try? FileManager.default.createDirectory(at: AppPaths.root, withIntermediateDirectories: true)
        if let handle = try? FileHandle(forWritingTo: url) {
            handle.seekToEndOfFile()
            handle.write(data)
            try? handle.close()
        } else {
            try? data.write(to: url)
        }
        // Written after the folder was marked at launch, so the exclusion has to be re-applied to
        // the new file: debug output should not ride along in a device backup.
        AppPaths.excludeFromBackup(url)
        #endif
    }

    /// Times a step that allocates, so a kill right after it names the step that did it.
    static func measure<T>(_ label: String, _ body: () -> T?) -> T? {
        let start = ContinuousClock.now
        let result = body()
        note("\(label): \(result == nil ? "failed" : "ok") in \(ContinuousClock.now - start) \(LlamaEngine.memorySnapshot())")
        return result
    }
}

/// Holds the newest frame between the capture queue and the shutter.
///
/// Split out from the controller and marked `nonisolated` on purpose. The module builds with
/// `SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor`, so *every* declaration defaults to the main actor —
/// including this one, and including a delegate method written on the controller. AVFoundation
/// delivers frames on its own queue, and the mismatch is not a compile error: it is a runtime
/// assertion, which is an instant `SIGTRAP` on the first frame.
nonisolated final class FrameSink: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var buffer: CVPixelBuffer?
    /// Called once, off the main thread, when the pipeline starts producing.
    var onFirstFrame: (@Sendable (Int, Int) -> Void)?

    nonisolated func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let frame = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        lock.lock()
        let first = buffer == nil
        buffer = frame
        lock.unlock()
        if first { onFirstFrame?(CVPixelBufferGetWidth(frame), CVPixelBufferGetHeight(frame)) }
    }

    /// The shutter's frame. Handing out a reference is safe: the pool does not recycle a buffer
    /// while someone else holds it.
    func take() -> CVPixelBuffer? {
        lock.lock()
        defer { lock.unlock() }
        return buffer
    }
}

/// The viewfinder: preview, shutter, close, and a flip button when there is a second camera.
///
/// Deliberately plain — a photo taken here becomes an attachment, not a gallery item. The preset is
/// 720p and the shutter grabs a frame from the video stream: the model reads images at 448pt, so a
/// 12MP still buys nothing and its buffer is what the streaming mode cannot spare. Rotation is read
/// from the scene at capture time, because the app allows landscape on both phone and tablet.
final class CameraViewController: UIViewController {
    private let onCapture: @MainActor (Data) -> Void
    private let onClose: () -> Void

    private let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "comni.camera.session")
    /// Frames, not `AVCapturePhotoOutput`. The still-photo path asks the ISP for a full-size capture
    /// and had the process killed within a second of the shutter on a phone holding the 35B model;
    /// a 720p video frame costs a fraction of that buffer and is more than the model can read anyway.
    private let frames = AVCaptureVideoDataOutput()
    private let frameQueue = DispatchQueue(label: "comni.camera.frames")
    private let sink = FrameSink()
    private let preview = AVCaptureVideoPreviewLayer()
    private var cameraPosition: AVCaptureDevice.Position = .back
    private var isCapturing = false

    private let shutter = UIButton(type: .system)
    private let close = UIButton(type: .system)
    private let flip = UIButton(type: .system)
    private let hint = UILabel()

    init(onCapture: @escaping @MainActor (Data) -> Void, onDismiss: @escaping () -> Void) {
        self.onCapture = onCapture
        self.onClose = onDismiss
        super.init(nibName: nil, bundle: nil)
        modalPresentationCapturesStatusBarAppearance = true
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    override var preferredStatusBarStyle: UIStatusBarStyle { .lightContent }

    override func viewDidLoad() {
        super.viewDidLoad()
        CameraLog.note("viewDidLoad \(LlamaEngine.memorySnapshot())")
        view.backgroundColor = .black

        preview.session = session
        preview.videoGravity = .resizeAspectFill
        preview.frame = view.bounds
        view.layer.addSublayer(preview)

        configureShutter()
        configureClose()
        configureFlip()
        configureHint()
        startSession()
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        preview.frame = view.bounds
        positionControls()
        applyOrientation()
    }

    override func viewWillTransition(to size: CGSize, with coordinator: UIViewControllerTransitionCoordinator) {
        super.viewWillTransition(to: size, with: coordinator)
        // The angle is read from the scene, which has already flipped by the time the transition
        // finishes — asking before that would rotate the preview to where the screen used to be.
        coordinator.animate(alongsideTransition: nil) { [weak self] _ in self?.applyOrientation() }
    }

    /// The current interface orientation, from the scene rather than the device: a locked-rotation
    /// app must follow what is on screen, not which way the phone is being held.
    private var orientation: UIInterfaceOrientation {
        view.window?.windowScene?.interfaceOrientation ?? .portrait
    }

    private func applyOrientation() {
        guard #available(iOS 17.0, *) else { return }
        preview.connection?.videoRotationAngle = Self.rotationAngle(for: orientation)
        // The frame grab reads the same value at capture time, so both stay in step even if the
        // phone is turned between the preview drawing and the shutter being pressed.
    }

    /// AVFoundation counts clockwise degrees from the sensor's own landscape-right frame.
    static func rotationAngle(for orientation: UIInterfaceOrientation) -> CGFloat {
        switch orientation {
        case .portrait: 90
        case .portraitUpsideDown: 270
        case .landscapeLeft: 180
        case .landscapeRight: 0
        default: 90
        }
    }

    /// The same turn, as `UIImage` describes it, for redrawing the captured frame.
    static func imageOrientation(for orientation: UIInterfaceOrientation) -> UIImage.Orientation {
        switch orientation {
        case .portrait: .right
        case .portraitUpsideDown: .left
        case .landscapeLeft: .down
        case .landscapeRight: .up
        default: .right
        }
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        CameraLog.note("viewWillAppear")
        sessionQueue.async { [session] in
            guard !session.isRunning else { return }
            session.startRunning()
        }
    }

    override func viewDidDisappear(_ animated: Bool) {
        super.viewDidDisappear(animated)
        CameraLog.note("viewDidDisappear")
        sessionQueue.async { [session] in
            guard session.isRunning else { return }
            session.stopRunning()
        }
    }

    // MARK: - Session

    private func startSession() {
        session.beginConfiguration()
        session.sessionPreset = .hd1280x720
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: cameraPosition),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            session.commitConfiguration()
            report(String(localized: "打不开相机。", comment: "Shown when the camera cannot be configured."))
            return
        }
        session.addInput(input)
        frames.alwaysDiscardsLateVideoFrames = true
        frames.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        frames.setSampleBufferDelegate(sink, queue: frameQueue)
        sink.onFirstFrame = { [weak self] width, height in
            CameraLog.note("first frame \(width)x\(height)")
            Task { @MainActor in self?.shutter.isEnabled = true }
        }
        guard session.canAddOutput(frames) else {
            session.commitConfiguration()
            report(String(localized: "打不开相机。", comment: "Shown when the camera cannot be configured."))
            return
        }
        session.addOutput(frames)
        session.commitConfiguration()
        CameraLog.note("session configured preset=\(session.sessionPreset.rawValue)")

        sessionQueue.async { [session] in
            if !session.isRunning { session.startRunning() }
        }
    }

    private func report(_ message: String) {
        hint.text = message
        hint.isHidden = false
        shutter.isEnabled = false
    }

    // MARK: - Controls

    private func configureShutter() {
        shutter.backgroundColor = .white
        shutter.layer.cornerRadius = 34
        shutter.layer.borderWidth = 4
        shutter.layer.borderColor = UIColor.white.withAlphaComponent(0.35).cgColor
        shutter.accessibilityLabel = String(localized: "拍照", comment: "Camera shutter button.")
        // Nothing to capture until the first frame arrives, which takes a moment after presenting.
        shutter.isEnabled = false
        shutter.addTarget(self, action: #selector(takePhoto), for: .touchUpInside)
        view.addSubview(shutter)
    }

    private func configureClose() {
        let symbol = UIImage.SymbolConfiguration(pointSize: 15, weight: .semibold)
        close.setImage(UIImage(systemName: "xmark", withConfiguration: symbol), for: .normal)
        close.tintColor = .white
        close.backgroundColor = UIColor.black.withAlphaComponent(0.35)
        close.layer.cornerRadius = 18
        close.accessibilityLabel = String(localized: "关闭相机", comment: "Closes the camera without taking a photo.")
        close.addTarget(self, action: #selector(dismissSelf), for: .touchUpInside)
        view.addSubview(close)
    }

    private func configureFlip() {
        let symbol = UIImage.SymbolConfiguration(pointSize: 15, weight: .semibold)
        flip.setImage(UIImage(systemName: "arrow.triangle.2.circlepath.camera", withConfiguration: symbol), for: .normal)
        flip.tintColor = .white
        flip.backgroundColor = UIColor.black.withAlphaComponent(0.35)
        flip.layer.cornerRadius = 18
        flip.accessibilityLabel = String(localized: "切换摄像头", comment: "Switches between the front and back camera.")
        flip.addTarget(self, action: #selector(flipCamera), for: .touchUpInside)
        view.addSubview(flip)
    }

    private func configureHint() {
        hint.textColor = .white
        hint.font = .preferredFont(forTextStyle: .subheadline)
        hint.textAlignment = .center
        hint.numberOfLines = 0
        hint.isHidden = true
        view.addSubview(hint)
    }

    private func positionControls() {
        let safe = view.safeAreaInsets
        let width = view.bounds.width
        let height = view.bounds.height
        // Laid out by hand: the preview is a layer, so autolayout would only ever see the buttons.
        shutter.frame = CGRect(x: (width - 68) / 2, y: height - safe.bottom - 102, width: 68, height: 68)
        close.frame = CGRect(x: 20, y: safe.top + 8, width: 36, height: 36)
        flip.frame = CGRect(x: width - 56, y: safe.top + 8, width: 36, height: 36)
        hint.frame = CGRect(x: 24, y: height / 2 - 40, width: width - 48, height: 80)
    }

    // MARK: - Actions

    @objc func takePhoto() {
        guard !isCapturing, let buffer = sink.take() else { return }
        isCapturing = true
        CameraLog.note("shutter: frame \(CVPixelBufferGetWidth(buffer))x\(CVPixelBufferGetHeight(buffer)) orientation=\(orientation.rawValue) \(LlamaEngine.memorySnapshot())")
        // A CPU bitmap, not CoreImage: a `CIContext` opens its own Metal device, and the engine is
        // already the one holding the GPU on this phone. Turning the sensor's landscape frame
        // upright through `UIImage` costs one 3.7 MB buffer at 720p and nothing else.
        guard let data = CameraLog.measure("decode", { Self.jpeg(from: buffer, orientation: orientation) }) else {
            isCapturing = false
            return
        }
        closeOnce {
            onClose()
            dismiss(animated: true) { [onCapture] in
                MainActor.assumeIsolated { onCapture(data) }
            }
        }
    }

    /// The sensor delivers landscape frames, so the frame is turned to match the screen before it is
    /// encoded. `UIImage`'s orientation is a tag, and the app's loader ignores it, so the pixels
    /// themselves have to be redrawn — whereas `CIImage.oriented` is enough to say which way is up,
    /// CoreGraphics needs the actual rotation.
    private static func jpeg(from buffer: CVPixelBuffer, orientation: UIInterfaceOrientation) -> Data? {
        var raw: CGImage?
        guard VTCreateCGImageFromCVPixelBuffer(buffer, options: nil, imageOut: &raw) == noErr, let raw else { return nil }
        let turned = UIImage(cgImage: raw, scale: 1, orientation: Self.imageOrientation(for: orientation))
        let renderer = UIGraphicsImageRenderer(size: turned.size)
        let upright = renderer.image { _ in turned.draw(in: CGRect(origin: .zero, size: turned.size)) }
        return upright.jpegData(compressionQuality: 0.85)
    }

    /// Both paths call `onClose` before dismissing, and only the first may: the picker's close button
    /// and a capture can land in the same turn.
    private var didClose = false

    private func closeOnce(_ body: () -> Void) {
        guard !didClose else { return }
        didClose = true
        CameraLog.note("closing")
        body()
    }

    @objc private func flipCamera() {
        let next: AVCaptureDevice.Position = cameraPosition == .back ? .front : .back
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: next),
              let input = try? AVCaptureDeviceInput(device: device) else { return }
        session.beginConfiguration()
        for existing in session.inputs { session.removeInput(existing) }
        if session.canAddInput(input) {
            session.addInput(input)
            cameraPosition = next
            applyOrientation()
        }
        session.commitConfiguration()
    }

    @objc private func dismissSelf() {
        closeOnce {
            onClose()
            dismiss(animated: true)
        }
    }
}

