import LComniCore
import Photos
import SwiftUI

/// What opens under the composer when 加号 is tapped: a strip of the newest photos, then three
/// large buttons — 拍照 / 相册 / 文件.
///
/// A `Menu` was the wrong shape here. It opens *away* from the control, cannot show previews, and
/// reads as a context menu rather than a set of destinations. Three buttons under the field are one
/// tap each, and the strip makes the common case — "the photo I just took" — no modal at all.
struct AttachmentTray: View {
    /// The 24 newest photos, empty when the library is not readable.
    let recent: [PHAsset]
    let openCamera: () -> Void
    let openAlbum: () -> Void
    let openFiles: () -> Void
    let pickRecent: (PHAsset) -> Void

    private let thumbSide: CGFloat = 72

    var body: some View {
        VStack(spacing: 10) {
            if !recent.isEmpty {
                ScrollView(.horizontal) {
                    HStack(spacing: 8) {
                        ForEach(recent, id: \.localIdentifier) { asset in
                            Button {
                                pickRecent(asset)
                            } label: {
                                PhotoThumbnail(asset: asset, side: thumbSide)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.horizontal, 4)
                }
                .scrollIndicators(.hidden)
                .frame(height: thumbSide)
                // A strip of the newest photos is the reason to ask; without access it is simply
                // absent and the three buttons carry the tray on their own.
                .accessibilityLabel("最近的照片")
            }

            HStack(spacing: 8) {
                tile("拍照", "camera", action: openCamera)
                tile("相册", "photo", action: openAlbum)
                tile("文件", "doc", action: openFiles)
            }
        }
    }

    /// One destination: icon over label, equal width, so the three read as a row of choices rather
    /// than a list of menu items.
    private func tile(_ title: LocalizedStringKey, _ symbol: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 6) {
                Image(systemName: symbol)
                    .font(.system(size: 21, weight: .regular))
                Text(title)
                    .font(.footnote)
            }
            .foregroundStyle(.primary)
            .frame(maxWidth: .infinity)
            .frame(height: 68)
            .background(.fill.quaternary, in: .rect(cornerRadius: 16))
            .contentShape(.rect(cornerRadius: 16))
        }
        .buttonStyle(.plain)
    }
}
