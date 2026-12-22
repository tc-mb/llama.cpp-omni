import AppKit
import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI
import UniformTypeIdentifiers

struct WorkspaceThumbnail: View {
    @Environment(\.sidelampTheme) private var theme
    @State private var image: NSImage?
    let asset: MediaAssetRef
    let media: WorkspaceMediaAccess
    var width: CGFloat = 96
    var height: CGFloat = 66

    var body: some View {
        ZStack {
            theme.sunken
            if let image {
                Image(nsImage: image).resizable().scaledToFill()
            } else {
                Image(systemName: "photo").font(.callout).foregroundStyle(theme.ink2)
            }
        }
        .frame(width: width, height: height).clipShape(.rect(cornerRadius: 7))
        .overlay { RoundedRectangle(cornerRadius: 7).strokeBorder(theme.line, lineWidth: 0.5).allowsHitTesting(false) }
        .accessibilityLabel(Text(asset.originalFilename)).help(asset.originalFilename)
        .task(id: asset.id) {
            image = nil
            if let bytes = try? await media.load(asset, thumbnail: true), !Task.isCancelled, media.isCurrent {
                image = NSImage(data: bytes)
            }
        }
    }
}

struct WorkspaceDocumentCard: View {
    @Environment(\.sidelampTheme) private var theme
    let attachment: TurnAttachment
    var open: (() -> Void)?

    var body: some View {
        if let open {
            Button(action: open) { label }.buttonStyle(.plain).sidelampHoverHighlight(cornerRadius: 7)
                .help(L("在预览中打开 \(attachment.filename)"))
        } else {
            label.help(attachment.filename)
        }
    }

    private var label: some View {
        HStack(spacing: 8) {
            Image(systemName: attachment.kind == .document ? "doc.richtext" : "photo")
                .font(.callout).foregroundStyle(theme.ink2)
            VStack(alignment: .leading, spacing: 2) {
                Text(attachment.filename).font(.caption.weight(.medium)).foregroundStyle(theme.ink).lineLimit(1)
                if attachment.byteCount > 0 {
                    Text(workspaceFileSize(attachment.byteCount)).font(.caption2.monospacedDigit()).foregroundStyle(theme.ink2)
                }
            }
        }
        .padding(.horizontal, 9).padding(.vertical, 6)
        .background(theme.sunken, in: .rect(cornerRadius: 7)).contentShape(.rect)
    }
}

func workspaceFileSize(_ bytes: UInt64) -> String {
    ByteCountFormatter.string(fromByteCount: Int64(clamping: bytes), countStyle: .file)
}

/// NSTextView keeps ordinary text paste. Only an explicit image representation, in the
/// composer's own window, is intercepted before the system Paste command reaches the field editor.
struct WorkspaceImagePaste: NSViewRepresentable {
    let composerHasFocus: Bool
    let accept: (Data) -> Bool

    func makeNSView(context: Context) -> MonitorView { MonitorView() }

    func updateNSView(_ view: MonitorView, context: Context) {
        view.composerHasFocus = composerHasFocus
        view.accept = accept
    }

    static func dismantleNSView(_ view: MonitorView, coordinator: ()) { view.stop() }

    final class MonitorView: NSView {
        var composerHasFocus = false
        var accept: ((Data) -> Bool)?
        private var monitor: Any?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            stop()
            if window != nil {
                monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
                    self?.handle(event) == true ? nil : event
                }
            }
        }

        func stop() {
            if let monitor { NSEvent.removeMonitor(monitor) }
            monitor = nil
        }

        private func handle(_ event: NSEvent) -> Bool {
            guard let window, window.isKeyWindow, event.window === window, !event.isARepeat,
                  event.modifierFlags.intersection([.command, .shift, .control, .option]) == .command,
                  event.charactersIgnoringModifiers?.lowercased() == "v" else { return false }
            if let editor = window.firstResponder as? NSTextView, editor.isEditable,
               !composerHasFocus || editor.hasMarkedText() { return false }
            let pasteboard = NSPasteboard.general
            // Prefer PNG/JPEG where available; never resolve clipboard file URLs here.
            let imageTypes = (pasteboard.types ?? []).filter { UTType($0.rawValue)?.conforms(to: .image) == true }
            let candidates = [NSPasteboard.PasteboardType.png, .init(UTType.jpeg.identifier)] + imageTypes
            guard let bytes = candidates.lazy.compactMap({ pasteboard.data(forType: $0) }).first, !bytes.isEmpty else { return false }
            return accept?(bytes) == true
        }
    }
}
