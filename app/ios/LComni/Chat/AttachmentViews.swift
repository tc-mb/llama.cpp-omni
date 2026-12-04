import LComniCore
import SwiftUI
import UIKit

/// Documents and videos stay folded into one small row: a 40pt chip each, opened by tapping.
/// Photos do not come through here — they are the question, so they are shown at size by
/// `UserImageGallery`.
struct AttachmentStrip: View {
    let attachments: [Attachment]
    @State private var viewing: Attachment?

    var body: some View {
        if !attachments.isEmpty {
            HStack(spacing: 6) {
                ForEach(attachments.prefix(3)) { attachment in
                    Button { viewing = attachment } label: {
                        AttachmentThumbnail(attachment: attachment)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(attachment.name)
                    .accessibilityHint("打开")
                }
                if attachments.count > 3 {
                    Button { viewing = attachments[3] } label: {
                        Text("+\(attachments.count - 3)")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .frame(width: 40, height: 40)
                            .background(.fill.tertiary, in: .rect(cornerRadius: 10))
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("还有 \(attachments.count - 3) 个附件")
                }
            }
            .fullScreenCover(item: $viewing) { attachment in
                AttachmentViewer(attachments: attachments, start: attachment)
            }
        }
    }
}

/// Photos in a sent message, at the size the reference app shows them: large enough to actually
/// see what was asked about, rather than a 40pt chip that has to be tapped to mean anything.
///
/// One photo gets most of the width; several shrink to a row so the message does not become a
/// wall of images. All keep their aspect ratio — a cropped photo misleads about what the model
/// was shown, and the model sees the whole thing.
struct UserImageGallery: View {
    let images: [Attachment]
    @State private var viewing: Attachment?

    /// The read-back size of one photo. Most of the column, so the picture is legible without
    /// opening it — the whole point of showing it inline — but not edge to edge, which would read
    /// as a post rather than a question.
    private var singleWidth: CGFloat { 280 }
    private var singleHeight: CGFloat { 340 }

    var body: some View {
        Group {
            if images.count == 1, let image = images.first {
                tile(image, width: singleWidth, height: singleHeight, corner: 16)
            } else {
                HStack(spacing: 4) {
                    ForEach(images.prefix(3)) { image in
                        tile(image, width: 116, height: 130, corner: 12)
                    }
                    if images.count > 3 {
                        Button { viewing = images[3] } label: {
                            Text("+\(images.count - 3)")
                                .font(.headline)
                                .foregroundStyle(.secondary)
                                // Same box as the photos beside it: a short tile in a row of tall
                                // ones reads as a misaligned button.
                                .frame(width: 116, height: 130)
                                .background(.fill.tertiary, in: .rect(cornerRadius: 12))
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("还有 \(images.count - 3) 张图片")
                    }
                }
            }
        }
        .fullScreenCover(item: $viewing) { attachment in
            AttachmentViewer(attachments: images, start: attachment)
        }
    }

    private func tile(_ attachment: Attachment, width: CGFloat, height: CGFloat, corner: CGFloat) -> some View {
        Button { viewing = attachment } label: {
            Group {
                if let image = AttachmentThumbnail.preview(of: attachment) {
                    // `fit`, not `fill`: a crop would show a different picture than the one sent to
                    // the model, and the question is usually about what was cropped out.
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFit()
                        .frame(maxWidth: width, maxHeight: height)
                } else {
                    Image(systemName: "photo")
                        .font(.system(size: 20))
                        .foregroundStyle(.secondary)
                        .frame(width: width, height: height * 0.6)
                        .background(.fill.tertiary)
                }
            }
            .clipShape(.rect(cornerRadius: corner, style: .continuous))
            .contentShape(.rect(cornerRadius: corner))
        }
        .buttonStyle(.plain)
        .accessibilityLabel("图片")
        .accessibilityHint("打开")
    }
}

/// 40pt square: a document glyph, or a photo preview where a small chip is the right size.
struct AttachmentThumbnail: View {
    let attachment: Attachment

    var body: some View {
        Group {
            if attachment.kind == .image, let image = Self.preview(of: attachment) {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFill()
            } else {
                Image(systemName: attachment.kind == .video ? "film" : "doc.text")
                    .font(.system(size: 16))
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(.fill.tertiary)
            }
        }
        .frame(width: 40, height: 40)
        .clipShape(.rect(cornerRadius: 10))
        .overlay {
            RoundedRectangle(cornerRadius: 10).strokeBorder(.separator, lineWidth: 0.5)
        }
    }

    /// `path()` percent-encodes, and the folder is "Application Support": an encoded path names no file.
    static func preview(of attachment: Attachment) -> UIImage? {
        guard let url = attachment.fileURL else { return nil }
        return UIImage(contentsOfFile: url.path(percentEncoded: false))
    }
}

/// Full screen: photos page left to right, documents show their name and a way out.
struct AttachmentViewer: View {
    @Environment(\.dismiss) private var dismiss
    let attachments: [Attachment]
    @State private var index: Int
    @State private var sharing: SharedFile?

    init(attachments: [Attachment], start: Attachment) {
        self.attachments = attachments
        _index = State(initialValue: attachments.firstIndex(of: start) ?? 0)
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            if attachments.isEmpty {
                EmptyView()
            } else {
                TabView(selection: $index) {
                    ForEach(Array(attachments.enumerated()), id: \.offset) { offset, attachment in
                        page(attachment).tag(offset)
                    }
                }
                .tabViewStyle(.page(indexDisplayMode: attachments.count > 1 ? .automatic : .never))
            }
        }
        .overlay(alignment: .top) {
            HStack {
                Button("关闭") { dismiss() }
                    .labelStyle(.iconOnly)
                    .font(.title3)
                    .foregroundStyle(.white)
                    .padding(12)
                Spacer()
                if attachments.indices.contains(index) {
                    Text(attachments[index].name)
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.8))
                        .lineLimit(1)
                }
                Spacer()
                if let url = attachments.indices.contains(index) ? attachments[index].fileURL : nil {
                    Button("共享") { sharing = SharedFile(url: url) }
                        .labelStyle(.iconOnly)
                        .font(.title3)
                        .foregroundStyle(.white)
                        .padding(12)
                } else {
                    Color.clear.frame(width: 44, height: 44)
                }
            }
        }
        .sheet(item: $sharing) { file in
            ShareSheet(url: file.url)
        }
        .statusBarHidden()
    }

    @ViewBuilder
    private func page(_ attachment: Attachment) -> some View {
        if attachment.kind == .image, let image = AttachmentThumbnail.preview(of: attachment) {
            ZoomableImage(image: image)
        } else {
            VStack(spacing: 12) {
                Image(systemName: attachment.kind == .video ? "film" : "doc.text")
                    .font(.system(size: 52))
                    .foregroundStyle(.white.opacity(0.7))
                Text(attachment.name).foregroundStyle(.white)
                Text(ByteCountFormatter.string(fromByteCount: attachment.byteCount, countStyle: .file))
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.6))
            }
        }
    }
}

/// `sheet(item:)` needs an identity, and a bare `URL` has none.
private struct SharedFile: Identifiable {
    let url: URL
    var id: String { url.absoluteString }
}

/// Double-tap zooms in and out; pinch adjusts. Enough to read a receipt without leaving the chat.
private struct ZoomableImage: View {
    let image: UIImage
    @State private var scale: CGFloat = 1
    @State private var lastScale: CGFloat = 1

    var body: some View {
        Image(uiImage: image)
            .resizable()
            .scaledToFit()
            .scaleEffect(scale)
            .gesture(
                MagnifyGesture()
                    .onChanged { value in scale = min(max(lastScale * value.magnification, 1), 6) }
                    .onEnded { _ in lastScale = scale }
            )
            .onTapGesture(count: 2) {
                withAnimation(.snappy(duration: 0.2)) {
                    scale = scale > 1.2 ? 1 : 2.6
                    lastScale = scale
                }
            }
            .accessibilityLabel("图片")
    }
}
