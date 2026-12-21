import AppKit
import Foundation
import ImageIO
import SidelampDesign
import SidelampDuplexCore
import SwiftUI
import UniformTypeIdentifiers

struct MediaLightboxSelection: Identifiable {
    let id = UUID()
    let scope: WorkspaceScope
    let assets: [MediaAssetRef]
    let initiallySelected: UUID
}

struct MediaLightboxView: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.displayScale) private var displayScale
    @State private var index: Int
    @State private var zoom: Double? // nil fits the viewing area; 1 is one image pixel per display pixel.
    @State private var loaded: LoadedImage?
    @State private var failure: String?
    @State private var savePanel: NSSavePanel?
    private let assets: [MediaAssetRef]
    let media: WorkspaceMediaAccess

    private struct LoadedImage {
        let assetID: UUID
        let image: NSImage
        let bytes: Data
        let type: UTType
    }

    init(selection: MediaLightboxSelection, media: WorkspaceMediaAccess) {
        assets = selection.assets
        _index = State(initialValue: assets.firstIndex { $0.id == selection.initiallySelected } ?? 0)
        self.media = media
    }

    private var asset: MediaAssetRef { assets[index] }
    private var currentImage: LoadedImage? { loaded?.assetID == asset.id && media.isCurrent ? loaded : nil }

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            imageSurface
            HStack(spacing: 8) {
                Text(L("第 \(index + 1) / \(assets.count) 张")).monospacedDigit().fixedSize()
                Text("·")
                Text(asset.originalFilename).lineLimit(1).truncationMode(.middle).help(asset.originalFilename)
                if let width = asset.pixelWidth, let height = asset.pixelHeight {
                    Text("· \(width) × \(height)").monospacedDigit().fixedSize()
                }
                Text("· \(workspaceFileSize(asset.byteCount))").monospacedDigit().fixedSize()
                Text("· \(asset.createdAt.formatted(date: .abbreviated, time: .shortened))").fixedSize()
                Spacer(minLength: 0)
            }
            .font(.caption).foregroundStyle(theme.ink2).padding(.horizontal, 14).padding(.vertical, 10)
            if let failure, currentImage != nil {
                Text(failure).font(.caption).foregroundStyle(theme.ink2).padding(.bottom, 8)
            }
        }
        .frame(minWidth: 590, idealWidth: 780, minHeight: 420, idealHeight: 560)
        .background(theme.raised)
        .task(id: asset.id) { await loadImage() }
        .onDisappear {
            savePanel?.cancel(nil)
            loaded = nil
        }
    }

    private var toolbar: some View {
        HStack(spacing: 9) {
            Button(L("上一张"), systemImage: "chevron.left") { step(-1) }
                .labelStyle(.iconOnly).keyboardShortcut(.leftArrow, modifiers: []).disabled(index == 0)
            Button(L("下一张"), systemImage: "chevron.right") { step(1) }
                .labelStyle(.iconOnly).keyboardShortcut(.rightArrow, modifiers: []).disabled(index == assets.count - 1)
            Spacer()
            Button(L("适应窗口")) { zoom = nil }.disabled(currentImage == nil || zoom == nil)
            Button("1:1") { zoom = 1 }.disabled(currentImage == nil || zoom == 1).help(L("按原始像素显示"))
            Button(L("缩小"), systemImage: "minus.magnifyingglass") { changeZoom(by: 0.8) }
                .labelStyle(.iconOnly).disabled(currentImage == nil)
            Button(L("放大"), systemImage: "plus.magnifyingglass") { changeZoom(by: 1.25) }
                .labelStyle(.iconOnly).disabled(currentImage == nil)
            Spacer()
            Button(L("复制原图"), systemImage: "document.on.document", action: copyOriginal)
                .labelStyle(.iconOnly).keyboardShortcut("c").disabled(currentImage == nil)
            Button(L("另存为…"), action: saveOriginal)
                .disabled(currentImage == nil || !canExport || savePanel != nil)
                .help(canExport ? LS("保存原图") : LS("当前模式不写入文件"))
            Button(L("关闭"), systemImage: "xmark") { dismiss() }.labelStyle(.iconOnly).keyboardShortcut(.cancelAction)
        }
        .buttonStyle(.borderless).font(.callout).foregroundStyle(theme.ink).padding(12)
    }

    private var imageSurface: some View {
        GeometryReader { geometry in
            ZStack {
                Color(nsColor: .black).opacity(0.9)
                if let image = currentImage?.image {
                    let pixelWidth = CGFloat(asset.pixelWidth ?? image.representations.first?.pixelsWide ?? Int(image.size.width))
                    let pixelHeight = CGFloat(asset.pixelHeight ?? image.representations.first?.pixelsHigh ?? Int(image.size.height))
                    let actual = CGSize(width: max(1, pixelWidth) / displayScale, height: max(1, pixelHeight) / displayScale)
                    let fit = max(0.01, min((geometry.size.width - 24) / actual.width, (geometry.size.height - 24) / actual.height))
                    let scale = zoom ?? fit
                    ScrollView([.horizontal, .vertical]) {
                        Image(nsImage: image).resizable().interpolation(.high)
                            .frame(width: actual.width * scale, height: actual.height * scale)
                            .padding(12).frame(minWidth: geometry.size.width, minHeight: geometry.size.height)
                            .accessibilityLabel(Text(asset.originalFilename))
                    }
                } else if let failure {
                    Text(failure).font(.callout).foregroundStyle(.white).multilineTextAlignment(.center).padding(24)
                } else {
                    ProgressView(LS("正在读取原图…")).colorScheme(.dark)
                }
            }
            .onChange(of: geometry.size, initial: true) { _, size in viewport = size }
        }
    }

    @State private var viewport = CGSize.zero

    private func changeZoom(by factor: Double) {
        guard let image = currentImage?.image else { return }
        let width = CGFloat(max(1, asset.pixelWidth ?? image.representations.first?.pixelsWide ?? Int(image.size.width)))
        let height = CGFloat(max(1, asset.pixelHeight ?? image.representations.first?.pixelsHigh ?? Int(image.size.height)))
        let fit = min((viewport.width - 24) * displayScale / width, (viewport.height - 24) * displayScale / height)
        zoom = min(8, max(0.02, (zoom ?? fit) * factor))
    }

    private func step(_ amount: Int) {
        let next = index + amount
        guard assets.indices.contains(next) else { return }
        loaded = nil
        failure = nil
        zoom = nil
        index = next
    }

    private func loadImage() async {
        let target = asset
        do {
            let bytes = try await media.load(target, thumbnail: false)
            try Task.checkCancellation()
            guard media.isCurrent, target.id == asset.id else { return }
            guard let bytes, let image = NSImage(data: bytes) else { failure = LS("无法读取这张原图。"); return }
            let source = CGImageSourceCreateWithData(bytes as CFData, nil)
            let type = source.flatMap(CGImageSourceGetType).flatMap { UTType($0 as String) } ?? .image
            loaded = LoadedImage(assetID: target.id, image: image, bytes: bytes, type: type)
        } catch is CancellationError {} catch {
            if media.isCurrent, target.id == asset.id { failure = error.localizedDescription }
        }
    }

    private func copyOriginal() {
        guard let currentImage else { return }
        NSPasteboard.general.clearContents()
        if !NSPasteboard.general.setData(currentImage.bytes, forType: .init(currentImage.type.identifier)) {
            failure = LS("无法复制这张图片。")
        }
    }

    private var canExport: Bool { !media.scope.isTemporary && media.bridge.allowsExport }

    private func saveOriginal() {
        guard let currentImage, canExport else { return }
        let target = asset
        let panel = NSSavePanel()
        let base = (URL(fileURLWithPath: target.originalFilename).lastPathComponent as NSString).deletingPathExtension
        panel.nameFieldStringValue = currentImage.type.preferredFilenameExtension.map { "\(base).\($0)" } ?? target.originalFilename
        panel.allowedContentTypes = [currentImage.type]
        savePanel = panel
        panel.begin { response in
            MainActor.assumeIsolated {
                savePanel = nil
                guard response == .OK, let url = panel.url, media.isCurrent, target.id == asset.id else { return }
                do { try currentImage.bytes.write(to: url, options: .atomic) }
                catch { failure = error.localizedDescription }
            }
        }
    }
}
