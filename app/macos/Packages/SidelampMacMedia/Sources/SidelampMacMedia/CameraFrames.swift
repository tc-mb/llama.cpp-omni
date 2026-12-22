@preconcurrency import AVFoundation
import CoreImage
import CoreMedia
import Foundation

/// One session per user request, either a still or a sampled stream. No recording tracks.
final class CameraFrames: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    enum Event: Sendable { case started, frame(Data) }
    private let events = AsyncThrowingStream<Event, Error>.makeStream(bufferingPolicy: .bufferingNewest(1))
    static let sharedQueue = DispatchQueue(label: "sidelamp.camera", qos: .userInitiated)
    private let context = CIContext()
    private let sampling: VisionSampling?
    private var lastFrame: ContinuousClock.Instant?

    init(sampling: VisionSampling? = nil) { self.sampling = sampling }
    private var queue: DispatchQueue { Self.sharedQueue }
    private let lock = UnfairLock()
    private var cancelled = false
    // Session and completion are confined to queue. Revocation may come from the main actor.
    private var session: AVCaptureSession?
    private var finished = false

    func capture(deviceID: String?) -> AsyncThrowingStream<Event, Error> {
        queue.async { [self] in
            do {
                try start(deviceID: deviceID)
                checkProgress()
            } catch { finish(.failure(error)) }
        }
        return events.stream
    }

    private func checkProgress() {
        let previous = lastFrame
        queue.asyncAfter(deadline: .now() + 6) { [weak self] in
            guard let self, !finished else { return }
            if previous == lastFrame {
                finish(.failure(ScreenFrameCapture.CaptureError.captureFailed(MediaL10n.string("摄像头未返回画面。"))))
            } else { checkProgress() }
        }
    }

    func cancel() {
        lock.withLock { cancelled = true }
        queue.async { [self] in finish(.failure(CancellationError())) }
    }

    /// Cancels capture and waits until `AVCaptureSession.stopRunning()` has completed on the shared serial queue (`H4`).
    func cancelAndWait() async {
        lock.withLock { cancelled = true }
        await withCheckedContinuation { continuation in
            queue.async { [self] in
                finish(.failure(CancellationError()))
                continuation.resume()
            }
        }
    }

    private func start(deviceID: String?) throws {
        guard !lock.withLock({ cancelled }) else { throw CancellationError() }
        let camera = if let deviceID, !deviceID.isEmpty {
            AVCaptureDevice(uniqueID: deviceID)
        } else { AVCaptureDevice.default(for: .video) }
        guard let camera else { throw CameraPresenceError.noCameraAvailable }
        let session = AVCaptureSession()
        let input = try AVCaptureDeviceInput(device: camera)
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }
        guard session.canAddInput(input) else { throw CameraPresenceError.sessionConfigurationFailed }
        session.addInput(input)
        guard session.canAddOutput(output) else { throw CameraPresenceError.sessionConfigurationFailed }
        session.addOutput(output)
        output.setSampleBufferDelegate(self, queue: queue)
        guard !lock.withLock({ cancelled }) else { throw CancellationError() }
        self.session = session
        session.startRunning()
        guard !lock.withLock({ cancelled }) else {
            session.stopRunning()
            self.session = nil
            throw CancellationError()
        }
        guard session.isRunning else { throw CameraPresenceError.sessionConfigurationFailed }
        events.continuation.yield(.started)
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput buffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard !finished, !lock.withLock({ cancelled }), let pixels = CMSampleBufferGetImageBuffer(buffer) else { return }
        let now = ContinuousClock.now
        if let sampling, let lastFrame, now - lastFrame < .seconds(sampling.seconds) { return }
        let image = CIImage(cvPixelBuffer: pixels)
        guard let frame = context.createCGImage(image, from: image.extent) else { return }
        lastFrame = now
        if let sampling {
            do {
                let jpeg = try ScreenFrameCapture.encodeBoundedJPEG(frame, edgeLimit: sampling.edge)
                events.continuation.yield(.frame(jpeg))
            } catch { queue.async { [self] in finish(.failure(error)) } }
            return
        }
        // Stop outside the delegate callback. Ignore frames already queued for this output.
        (output as? AVCaptureVideoDataOutput)?.setSampleBufferDelegate(nil, queue: nil)
        queue.async { [self] in
            guard !finished, !lock.withLock({ cancelled }) else { return }
            finish(Result { try ScreenFrameCapture.encodeBoundedJPEG(frame) })
        }
    }

    private func finish(_ result: Result<Data, Error>) {
        guard !finished else { return }
        finished = true
        session?.stopRunning()
        session = nil
        switch result {
        case .success(let data):
            events.continuation.yield(.frame(data))
            events.continuation.finish()
        case .failure(let error): events.continuation.finish(throwing: error)
        }
    }
}
