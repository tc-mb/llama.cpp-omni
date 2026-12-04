import Observation
import Photos
import SwiftUI
import UIKit

/// The library's most recent photos, for the strip above 拍照 / 相册 / 文件.
///
/// Asking for the library on first open is the point: the strip is what makes 相册 one tap instead
/// of a modal round trip. Denied access is not an error — the strip simply does not appear, and
/// 相册 still works, because `PHPickerViewController` needs no permission at all.
@MainActor
@Observable
final class RecentPhotos {
    enum Access: Sendable { case unknown, denied, granted }

    private(set) var access = Access.unknown
    private(set) var assets: [PHAsset] = []

    /// Requested once. Reopening the tray is not another prompt.
    func loadIfNeeded() async {
        guard access == .unknown else { return }

        switch PHPhotoLibrary.authorizationStatus(for: .readWrite) {
        case .authorized, .limited:
            access = .granted
        case .notDetermined:
            let status = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
            access = (status == .authorized || status == .limited) ? .granted : .denied
        default:
            access = .denied
        }
        guard access == .granted else { return }
        assets = Self.fetch(limit: 24)
    }

    /// Newest first, images only. `creationDate` is nil for some imported assets, so the sort is
    /// best-effort rather than exact.
    private static func fetch(limit: Int) -> [PHAsset] {
        let options = PHFetchOptions()
        options.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: false)]
        options.predicate = NSPredicate(format: "mediaType == %d", PHAssetMediaType.image.rawValue)
        options.fetchLimit = limit
        let result = PHAsset.fetchAssets(with: options)
        var found: [PHAsset] = []
        found.reserveCapacity(result.count)
        result.enumerateObjects { asset, _, _ in found.append(asset) }
        return found
    }

    /// The bytes for one asset. Network access is allowed because a recent photo can be in iCloud
    /// only; without it the pick would silently return nothing on an optimised device.
    nonisolated static func data(for asset: PHAsset) async -> Data? {
        await withCheckedContinuation { continuation in
            let options = PHImageRequestOptions()
            options.isNetworkAccessAllowed = true
            options.version = .current
            options.deliveryMode = .highQualityFormat
            PHImageManager.default().requestImageDataAndOrientation(for: asset, options: options) { data, _, _, _ in
                continuation.resume(returning: data)
            }
        }
    }
}

/// One square thumbnail. Loads at the size it is drawn, so a strip of 24 costs 24 small requests
/// rather than 24 full-size images.
struct PhotoThumbnail: View {
    let asset: PHAsset
    let side: CGFloat

    @State private var image: UIImage?

    var body: some View {
        ZStack {
            if let image {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFill()
            } else {
                Rectangle().fill(.fill.tertiary)
            }
        }
        .frame(width: side, height: side)
        .clipShape(.rect(cornerRadius: 12))
        .contentShape(.rect)
        .task(id: asset.localIdentifier) { image = await load() }
    }

    private func load() async -> UIImage? {
        let scale = UITraitCollection.current.displayScale
        let target = CGSize(width: side * scale, height: side * scale)
        return await withCheckedContinuation { continuation in
            // Kept in a class so the once-guard is captured by reference: `requestImage` may deliver
            // a degraded image and then the final one, and resuming a continuation twice traps.
            let once = Once()
            let options = PHImageRequestOptions()
            options.isNetworkAccessAllowed = true
            options.deliveryMode = .highQualityFormat
            options.resizeMode = .fast
            PHImageManager.default().requestImage(for: asset, targetSize: target, contentMode: .aspectFill, options: options) { image, _ in
                once.run { continuation.resume(returning: image) }
            }
        }
    }

    /// Resumes the continuation at most once.
    private final class Once: @unchecked Sendable {
        private let lock = NSLock()
        private var done = false

        func run(_ body: () -> Void) {
            lock.lock()
            guard !done else { return lock.unlock() }
            done = true
            lock.unlock()
            body()
        }
    }
}
