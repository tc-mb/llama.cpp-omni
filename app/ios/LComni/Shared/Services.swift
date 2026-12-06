import LComniCore
import Observation
import SwiftUI
import UIKit
import UniformTypeIdentifiers

enum Files {
    enum Failure: Error { case undecodable }

    /// Longest edge kept for a picture. Each slice the model actually reads is 448px, and a 3×3 grid
    /// needs 1344, so anything past 1600 is memory spent on pixels nothing will see.
    static let maxImageEdge: CGFloat = 1600

    /// Copies into the app's own folder, beside the conversations. Attachments are part of a chat, so
    /// they travel with it in the backup; only the model weights are excluded.
    static func store(data: Data, name: String, kind: Attachment.Kind) throws -> Attachment {
        try FileManager.default.createDirectory(at: AppPaths.attachments, withIntermediateDirectories: true)
        let stored = "\(UUID().uuidString)-\(name)"
        try data.write(to: AppPaths.attachments.appending(path: stored), options: .atomic)
        return Attachment(kind: kind, name: name, byteCount: Int64(data.count), storedFileName: stored)
    }

    /// Stores a picture as JPEG, whatever it arrived as.
    ///
    /// The photo library hands back the **original format**, which on any modern iPhone is HEIC. The
    /// engine's image loader reads JPEG and PNG but not HEIC, so a library photo stored verbatim
    /// failed at generation time as `notInstalled` — the message went red and nothing was sent.
    /// Re-encoding also bakes EXIF orientation into the pixels, which the loader ignores, and caps
    /// the long edge at `maxImageEdge`.
    static func storeImage(data: Data, name: String) throws -> Attachment {
        guard let image = UIImage(data: data) else { throw Failure.undecodable }
        let prepared = normalized(image)
        guard let jpeg = prepared.jpegData(compressionQuality: 0.9) else { throw Failure.undecodable }
        return try store(data: jpeg, name: jpegName(name), kind: .image)
    }

    static func store(pickedFile url: URL) throws -> Attachment {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let type = (try? url.resourceValues(forKeys: [.contentTypeKey]))?.contentType
        if type?.conforms(to: .image) == true {
            return try storeImage(data: Data(contentsOf: url), name: url.lastPathComponent)
        }
        let kind: Attachment.Kind = type?.conforms(to: .movie) == true ? .video : .file
        return try store(data: Data(contentsOf: url), name: url.lastPathComponent, kind: kind)
    }

    /// Orientation baked in, long edge capped, and pixels only — no alpha, because JPEG has none.
    private static func normalized(_ image: UIImage) -> UIImage {
        let longest = max(image.size.width, image.size.height)
        let scale = longest > maxImageEdge ? maxImageEdge / longest : 1
        let size = CGSize(width: (image.size.width * scale).rounded(), height: (image.size.height * scale).rounded())
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        format.opaque = true
        return UIGraphicsImageRenderer(size: size, format: format).image { context in
            UIColor.white.setFill()
            context.fill(CGRect(origin: .zero, size: size))
            image.draw(in: CGRect(origin: .zero, size: size))
        }
    }

    /// A name that matches what is on disk: the bytes are JPEG now, so the extension is too.
    private static func jpegName(_ name: String) -> String {
        let base = (name as NSString).deletingPathExtension
        return "\(base.isEmpty ? "图片" : base).jpg"
    }
}

/// SwiftUI's `ShareLink` needs the file before the tap; the file exists only after the export runs.
struct ShareSheet: UIViewControllerRepresentable {
    let url: URL

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: [url], applicationActivities: nil)
    }

    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}

/// Copy goes through UIKit because SwiftUI has no pasteboard writer.
@MainActor
enum Pasteboard {
    static func copy(_ text: String) {
        UIPasteboard.general.string = text
    }
}

@MainActor
enum SystemSettings {
    static var url: URL { URL(string: UIApplication.openSettingsURLString)! }
}

/// Applies the interface-language preference to the one place the OS reads it.
///
/// `AppleLanguages` in the app's own defaults is the supported override: iOS looks it up when the
/// process starts, so a change takes effect on the next launch. Kept callable at startup as well, so
/// a stored preference and the actual language cannot drift apart — a reinstall restores
/// `state.json` but not this key.
extension AppLanguage {
    func apply() {
        if let code {
            UserDefaults.standard.set([code], forKey: "AppleLanguages")
        } else {
            UserDefaults.standard.removeObject(forKey: "AppleLanguages")
        }
    }
}
