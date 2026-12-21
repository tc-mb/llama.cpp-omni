import CoreGraphics
import Carbon.HIToolbox
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers

/// Keep the selected filter for the entire share. Never fall back to another display.
// SCContentFilter is not Sendable. It stays private and immutable after construction.
public struct SharedScreen: Identifiable, @unchecked Sendable {
    public let id: String
    public let label: String
    fileprivate let filter: SCContentFilter

    /// Presents the system content-sharing picker (windows grouped by app with live previews, and displays) and
    /// returns the chosen source, or `nil` when the user cancels. The system draws the previews, so nothing is
    /// captured before the user picks. Sidelamp's own windows are excluded.
    @MainActor
    public static func pickWithSystemPicker() async throws -> Self? {
        guard !IsSecureEventInputEnabled() else { throw ScreenFrameCapture.CaptureError.protectedInput }
        guard let filter = try await SystemSharingPickerSession().run() else { return nil }
        return Self(id: UUID().uuidString, label: label(for: filter), filter: filter)
    }

    private static func label(for filter: SCContentFilter) -> String {
        if filter.style == .window, let window = filter.includedWindows.first {
            let app = window.owningApplication?.applicationName ?? ""
            let title = window.title ?? ""
            return [app, title].filter { !$0.isEmpty }.joined(separator: " · ")
        }
        if filter.style == .application, let app = filter.includedApplications.first {
            return app.applicationName
        }
        let size = filter.contentRect.size
        return MediaL10n.string("显示器 · \(Int(size.width)) × \(Int(size.height))")
    }

    @concurrent
    func frame(edge: Int, willCapture: (@MainActor @Sendable () throws -> Void)? = nil) async throws -> Data {
        try Task.checkCancellation()
        guard !IsSecureEventInputEnabled() else { throw ScreenFrameCapture.CaptureError.protectedInput }
        let config = SCStreamConfiguration()
        let scale = CGFloat(filter.pointPixelScale)
        let size = ScreenFrameCapture.boundedSize(width: Int(filter.contentRect.width * scale),
                                                  height: Int(filter.contentRect.height * scale), maxEdge: edge)
        config.width = size.width
        config.height = size.height
        config.showsCursor = false
        try await willCapture?()
        guard !IsSecureEventInputEnabled() else { throw ScreenFrameCapture.CaptureError.protectedInput }
        let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
        try Task.checkCancellation()
        guard !IsSecureEventInputEnabled() else { throw ScreenFrameCapture.CaptureError.protectedInput }
        return try ScreenFrameCapture.encodeBoundedJPEG(image, edgeLimit: edge)
    }
}

public enum ScreenFrameCapture {
    public enum CaptureError: LocalizedError, Equatable {
        case displayUnavailable
        case permissionDenied
        case captureFailed(String)
        case encodingFailed
        case byteLimitTooSmall
        case protectedInput

        public var errorDescription: String? {
            switch self {
            case .displayUnavailable: MediaL10n.string("未找到可截取的显示器。请连接或唤醒显示器，解锁屏幕后重试。")
            case .permissionDenied: MediaL10n.string("未获屏幕录制权限。请在「系统设置 → 隐私与安全性 → 屏幕与系统音频录制」中允许 Sidelamp，然后重新打开应用。")
            case .captureFailed(let reason): MediaL10n.string("无法截取屏幕：\(reason)")
            case .encodingFailed: MediaL10n.string("无法处理截取的画面，请重新截取。")
            case .byteLimitTooSmall: MediaL10n.string("画面体积超出限制，无法发送，请尝试缩小内容区域后重试。")
            case .protectedInput: MediaL10n.string("安全输入期间无法截取屏幕。")
            }
        }
    }

    private static let maxEdge = 1600

    /// Captures one display on demand, without creating a stream or saving a file.
    @concurrent
    public static func captureDisplayJPEG(displayID: CGDirectDisplayID = CGMainDisplayID(),
                                          willCapture: (@MainActor @Sendable () throws -> Void)? = nil) async throws -> Data {
        guard !IsSecureEventInputEnabled() else { throw CaptureError.protectedInput }
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            guard let display = content.displays.first(where: { $0.displayID == displayID }) else {
                throw CaptureError.displayUnavailable
            }
            let source = SharedScreen(id: "d\(displayID)", label: "", filter: SCContentFilter(display: display, excludingWindows: []))
            return try await source.frame(edge: maxEdge, willCapture: willCapture)
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as CaptureError {
            throw error
        } catch let error as SCStreamError where error.code == .userDeclined {
            throw CaptureError.permissionDenied
        } catch {
            throw CaptureError.captureFailed(error.localizedDescription)
        }
    }

    /// Encodes into memory at a bounded resolution and byte count, or throws if the limit is impossible.
    public static func encodeBoundedJPEG(_ image: CGImage, maxBytes: Int = 4 * 1024 * 1024, edgeLimit: Int = 1600) throws -> Data {
        guard maxBytes > 0 else { throw CaptureError.byteLimitTooSmall }
        var edge = min(maxEdge, max(1, edgeLimit), max(image.width, image.height))
        while true {
            let size = boundedSize(width: image.width, height: image.height, maxEdge: edge)
            let scaled: CGImage
            if size.width == image.width && size.height == image.height {
                scaled = image
            } else {
                guard let context = CGContext(data: nil, width: size.width, height: size.height, bitsPerComponent: 8,
                                              bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
                    throw CaptureError.encodingFailed
                }
                context.interpolationQuality = .high
                context.draw(image, in: CGRect(x: 0, y: 0, width: size.width, height: size.height))
                guard let resized = context.makeImage() else { throw CaptureError.encodingFailed }
                scaled = resized
            }

            for quality in [0.9, 0.75, 0.55, 0.35, 0.18] {
                let data = NSMutableData()
                guard let destination = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else {
                    throw CaptureError.encodingFailed
                }
                let properties = [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary
                CGImageDestinationAddImage(destination, scaled, properties)
                guard CGImageDestinationFinalize(destination) else { throw CaptureError.encodingFailed }
                if data.length <= maxBytes { return data as Data }
            }
            guard edge > 1 else { throw CaptureError.byteLimitTooSmall }
            edge = max(1, edge * 3 / 4)
        }
    }

    static func boundedSize(width: Int, height: Int, maxEdge: Int) -> (width: Int, height: Int) {
        let scale = min(1, Double(maxEdge) / Double(max(1, width, height)))
        return (max(1, Int(Double(width) * scale)), max(1, Int(Double(height) * scale)))
    }
}

/// One presentation of `SCContentSharingPicker`; resumes once with the chosen filter, `nil` on cancel, or the error.
@MainActor
private final class SystemSharingPickerSession: NSObject, SCContentSharingPickerObserver {
    /// `SCContentFilter` is not Sendable; it crosses from the observer callback to the main actor exactly once.
    private struct FilterBox: @unchecked Sendable { let filter: SCContentFilter? }

    private var continuation: CheckedContinuation<FilterBox, any Error>?

    func run() async throws -> SCContentFilter? {
        let picker = SCContentSharingPicker.shared
        var configuration = SCContentSharingPickerConfiguration()
        configuration.allowedPickerModes = [.singleWindow, .singleDisplay]
        if let bundleID = Bundle.main.bundleIdentifier { configuration.excludedBundleIDs = [bundleID] }
        picker.defaultConfiguration = configuration
        picker.add(self)
        picker.isActive = true
        defer {
            picker.remove(self)
            picker.isActive = false
        }
        return try await withCheckedThrowingContinuation { continuation in
            self.continuation = continuation
            picker.present()
        }.filter
    }

    private func finish(_ result: Result<FilterBox, any Error>) {
        continuation?.resume(with: result)
        continuation = nil
    }

    nonisolated func contentSharingPicker(_ picker: SCContentSharingPicker, didCancelFor stream: SCStream?) {
        Task { @MainActor in self.finish(.success(FilterBox(filter: nil))) }
    }

    nonisolated func contentSharingPicker(_ picker: SCContentSharingPicker, didUpdateWith filter: SCContentFilter,
                                          for stream: SCStream?) {
        let box = FilterBox(filter: filter)
        Task { @MainActor in self.finish(.success(box)) }
    }

    nonisolated func contentSharingPickerStartDidFailWithError(_ error: any Error) {
        let description = error.localizedDescription
        Task { @MainActor in self.finish(.failure(ScreenFrameCapture.CaptureError.captureFailed(description))) }
    }
}
