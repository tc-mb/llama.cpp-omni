import AppKit
import CoreGraphics
import Foundation
import ImageIO
import SidelampDesign
import SwiftUI
import UniformTypeIdentifiers

/// Local privacy redaction gate ("本地隐私脱敏安检门").
/// Re-hydration mappings stay strictly in memory with zero disk writes, cleared on close/lock/exit (I8/I9/I10).
public struct LocalRedactionView: View {
    public enum Mode: String, CaseIterable, Identifiable {
        case text = "文本 / 日志脱敏"
        case image = "图片 / 截屏遮罩"
        public var id: String { rawValue }
        public var displayTitle: LocalizedStringResource {
            switch self {
            case .text: L("文本 / 日志脱敏")
            case .image: L("图片 / 截屏遮罩")
            }
        }
    }

    private struct MappingEntry: Identifiable, Hashable {
        let id = UUID()
        let placeholder: String
        let original: String
        let category: String
    }

    private struct MaskRect: Identifiable {
        let id = UUID()
        var normalizedRect: CGRect
    }

    @Environment(\.dismiss) private var dismiss
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.displayScale) private var displayScale

    private let onClose: (() -> Void)?
    private let isPinned: Binding<Bool>?

    @State private var mode: Mode
    @State private var sourceText: String
    @State private var redactedText = ""
    @State private var mappings: [MappingEntry] = []
    @State private var showMappingTable = false
    @State private var externalReplyToRestore = ""
    @State private var restoredPreview: String?
    @State private var selectedImage: NSImage?
    @State private var masks: [MaskRect] = []
    @State private var dragStart: CGPoint?
    @State private var dragCurrent: CGPoint?
    @State private var showsImagePicker = false
    @State private var statusBanner: String?

    public init(
        initialMode: Mode = .text,
        initialText: String = "",
        initialImage: NSImage? = nil,
        isPinned: Binding<Bool>? = nil,
        onClose: (() -> Void)? = nil
    ) {
        self._mode = State(initialValue: initialMode)
        self._sourceText = State(initialValue: initialText)
        self._selectedImage = State(initialValue: initialImage)
        self.isPinned = isPinned
        self.onClose = onClose
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            headerBar
            cautionBanner
            Picker(L("脱敏类型"), selection: $mode) {
                ForEach(Mode.allCases) { item in
                    Text(item.displayTitle).tag(item)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            Group {
                switch mode {
                case .text:
                    textRedactionBody
                case .image:
                    imageRedactionBody
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if let statusBanner {
                Text(statusBanner)
                    .font(.caption)
                    .foregroundStyle(theme.jade)
            }

            footerActions
        }
        .padding(18)
        .frame(minWidth: 660, minHeight: 540)
        .background(theme.surface)
        .foregroundStyle(theme.ink)
        .onChange(of: mode) { _, _ in
            statusBanner = nil
        }
        .onAppear {
            if !sourceText.isEmpty && redactedText.isEmpty {
                applyLocalTextRedaction()
            }
        }
        .onDisappear {
            clearEphemeralState(wipeInputs: true)
        }
        .onReceive(NSWorkspace.shared.notificationCenter.publisher(for: NSWorkspace.screensDidSleepNotification)) { _ in
            clearEphemeralState(wipeInputs: true)
        }
        .onReceive(DistributedNotificationCenter.default().publisher(for: Notification.Name("com.apple.screenIsLocked"))) { _ in
            clearEphemeralState(wipeInputs: true)
        }
        .fileImporter(isPresented: $showsImagePicker, allowedContentTypes: [.image], allowsMultipleSelection: false) { result in
            if case .success(let urls) = result, let url = urls.first {
                loadImageFile(url)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard mode == .image, let url = urls.first else { return false }
            return loadImageFile(url)
        }
        .background {
            WorkspaceImagePaste(composerHasFocus: mode == .image) { bytes in
                guard mode == .image else { return false }
                return loadImageData(bytes, banner: LS("已从剪贴板载入图片，导出前不会改动原图。"))
            }
        }
    }

    private var headerBar: some View {
        HStack(spacing: 10) {
            Image(systemName: "checkmark.shield")
                .font(.title3)
                .foregroundStyle(theme.jade)
            VStack(alignment: .leading, spacing: 2) {
                Text(L("隐私脱敏"))
                    .font(.headline)
                Text(L("内容只保存在内存里，关闭窗口或锁屏后清空，不会改动原文件"))
                    .font(.caption)
                    .foregroundStyle(theme.ink2)
            }
            Spacer()
            if let isPinned {
                Button {
                    isPinned.wrappedValue.toggle()
                } label: {
                    Label(isPinned.wrappedValue ? LS("已置顶") : LS("置顶"),
                          systemImage: isPinned.wrappedValue ? "pin.fill" : "pin")
                }
                .sidelampSecondaryPill(highlighted: isPinned.wrappedValue)
                .controlSize(.small)
                .help(L("始终置顶以提醒当前处于纯内存脱敏工作态，关闭或锁屏即清空"))
            }
        }
    }

    private var cautionBanner: some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(theme.amber)
            Text(L("自动识别可能有遗漏，分享前请核对。这里只生成脱敏副本，不会代发外部请求。"))
                .font(.caption.weight(.medium))
                .foregroundStyle(theme.ink)
            Spacer()
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .sidelampCard(cornerRadius: 8, fill: theme.amberSoft, borderColor: theme.amber.opacity(0.4))
    }

    private var textRedactionBody: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text(L("自动识别手机号、邮箱、证件号、IP、路径用户名和密钥"))
                    .font(.caption)
                    .foregroundStyle(theme.ink2)
                Spacer()
                Button(L("执行脱敏")) {
                    applyLocalTextRedaction()
                }
                .sidelampProminentPill()
                .disabled(sourceText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .controlSize(.small)

            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(L("原始文本"))
                        .font(.caption.weight(.medium))
                        .foregroundStyle(theme.ink2)
                    TextEditor(text: $sourceText)
                        .font(.body)
                        .scrollContentBackground(.hidden)
                        .padding(8)
                        .sidelampCard(cornerRadius: 8)
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(L("脱敏结果"))
                            .font(.caption.weight(.medium))
                            .foregroundStyle(theme.ink2)
                        Spacer()
                        if !mappings.isEmpty {
                            Text(L("已识别 \(mappings.count) 处"))
                                .font(.caption2)
                                .foregroundStyle(theme.jade)
                        }
                    }
                    TextEditor(text: .constant(redactedText))
                        .font(.body)
                        .scrollContentBackground(.hidden)
                        .padding(8)
                        .sidelampCard(cornerRadius: 8, fill: theme.sunken)
                }
            }

            DisclosureGroup(L("对照表与还原（关闭窗口即清空，不保存到硬盘）"), isExpanded: $showMappingTable) {
                VStack(alignment: .leading, spacing: 8) {
                    if mappings.isEmpty {
                        Text(L("脱敏后会在这里生成临时对照表，关闭窗口自动清空。"))
                            .font(.caption)
                            .foregroundStyle(theme.ink3)
                    } else {
                        LazyVGrid(
                            columns: [GridItem(.flexible(), spacing: 6), GridItem(.flexible(), spacing: 6)],
                            alignment: .leading,
                            spacing: 6
                        ) {
                            ForEach(mappings) { entry in
                                HStack(spacing: 4) {
                                    Text(entry.placeholder).fontWeight(.medium).foregroundStyle(theme.jade)
                                    Text("↔").foregroundStyle(theme.ink3)
                                    Text(entry.original).foregroundStyle(theme.ink).lineLimit(1).truncationMode(.middle)
                                    Spacer(minLength: 0)
                                }
                                .font(.caption.monospaced())
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background(theme.raised, in: .rect(cornerRadius: 6, style: .continuous))
                            }
                        }

                        HStack(spacing: 8) {
                            TextField(L("粘贴含 [手机号1] 等脱敏标签的外部回复…"), text: $externalReplyToRestore)
                                .textFieldStyle(.roundedBorder)
                                .font(.caption)
                            Button(L("粘贴并还原")) {
                                if externalReplyToRestore.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                                   let clip = NSPasteboard.general.string(forType: .string), !clip.isEmpty {
                                    externalReplyToRestore = clip
                                }
                                let target = externalReplyToRestore.isEmpty ? redactedText : externalReplyToRestore
                                restoredPreview = restoreText(target)
                            }
                            .sidelampProminentPill()
                            Button(L("清空对照")) {
                                mappings.removeAll()
                                externalReplyToRestore = ""
                                restoredPreview = nil
                                statusBanner = LS("已清空还原对照表。")
                            }
                            .sidelampSecondaryPill()
                        }
                        .controlSize(.small)

                        if let restoredPreview {
                            Text(L("还原结果：\(restoredPreview)"))
                                .font(.caption)
                                .foregroundStyle(theme.ink)
                                .textSelection(.enabled)
                                .padding(8)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .sidelampCard(cornerRadius: 7, fill: theme.jadeSoft.opacity(0.65), borderColor: theme.jade.opacity(0.35))
                        }
                    }
                }
                .padding(.top, 6)
            }
            .font(.caption)
            .foregroundStyle(theme.ink2)
        }
    }

    private var imageRedactionBody: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Button(L("选取图片")) { showsImagePicker = true }
                    .buttonStyle(.bordered)
                Button(L("撤销")) {
                    if !masks.isEmpty { masks.removeLast() }
                }
                .buttonStyle(.bordered)
                .disabled(masks.isEmpty)
                Spacer()
                Label(L("导出自动剥离 EXIF / GPS"), systemImage: "checkmark.shield")
                    .font(.caption)
                    .foregroundStyle(theme.ink2)
            }
            .controlSize(.small)

            GeometryReader { proxy in
                let imageRect = selectedImage.map { Self.fittedImageRect(imageSize: $0.size, in: proxy.size) }
                    ?? CGRect(origin: .zero, size: proxy.size)
                ZStack {
                    if let selectedImage {
                        Image(nsImage: selectedImage)
                            .resizable()
                            .scaledToFit()

                        ForEach(masks) { item in
                            let rect = Self.denormalize(item.normalizedRect, in: imageRect)
                            Rectangle()
                                .fill(Color.black)
                                .frame(width: rect.width, height: rect.height)
                                .overlay(alignment: .topTrailing) {
                                    Button {
                                        masks.removeAll { $0.id == item.id }
                                    } label: {
                                        Image(systemName: "xmark.circle.fill")
                                            .font(.caption)
                                            .foregroundStyle(.white, Color.black.opacity(0.75))
                                    }
                                    .buttonStyle(.plain)
                                    .padding(3)
                                }
                                .position(x: rect.midX, y: rect.midY)
                        }

                        if let start = dragStart, let current = dragCurrent {
                            let rawRect = CGRect(x: min(start.x, current.x),
                                                 y: min(start.y, current.y),
                                                 width: abs(current.x - start.x),
                                                 height: abs(current.y - start.y))
                            let clipped = rawRect.intersection(imageRect)
                            if !clipped.isNull && clipped.width > 0 && clipped.height > 0 {
                                Rectangle()
                                    .fill(Color.black.opacity(0.6))
                                    .overlay {
                                        Rectangle().strokeBorder(theme.cinnabar, lineWidth: max(1, 1 / max(displayScale, 1)))
                                    }
                                    .frame(width: clipped.width, height: clipped.height)
                                    .position(x: clipped.midX, y: clipped.midY)
                            }
                        }
                    } else {
                        emptyImageCanvas
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .sidelampCard()
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 6)
                        .onChanged { value in
                            guard selectedImage != nil else { return }
                            if dragStart == nil { dragStart = value.startLocation }
                            dragCurrent = value.location
                        }
                        .onEnded { value in
                            guard selectedImage != nil else {
                                dragStart = nil
                                dragCurrent = nil
                                return
                            }
                            let rect = CGRect(
                                x: min(value.startLocation.x, value.location.x),
                                y: min(value.startLocation.y, value.location.y),
                                width: abs(value.location.x - value.startLocation.x),
                                height: abs(value.location.y - value.startLocation.y)
                            )
                            dragStart = nil
                            dragCurrent = nil
                            if let normalized = Self.normalizeMaskRect(rect, inImageRect: imageRect) {
                                masks.append(MaskRect(normalizedRect: normalized))
                            }
                        }
                )
            }

            Text(L("选取、拖入或按 ⌘V 粘贴图片后，拖拽矩形可增删实心遮罩；导出时自动合成遮罩并剥离 EXIF / GPS 元数据。"))
                .font(.caption2)
                .foregroundStyle(theme.ink3)
        }
    }

    private var emptyImageCanvas: some View {
        VStack(spacing: 10) {
            Image(systemName: "photo.badge.plus")
                .font(.title2)
                .foregroundStyle(theme.ink3)
            Text(L("选取、拖入图片，或按 ⌘V 粘贴剪贴板图片"))
                .font(.callout)
                .foregroundStyle(theme.ink2)
            Button(L("选取图片")) { showsImagePicker = true }
                .sidelampSecondaryPill()
                .controlSize(.small)
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var footerActions: some View {
        let canExport = (mode == .text && !redactedText.isEmpty) || (mode == .image && selectedImage != nil)
        return HStack(spacing: 10) {
            Spacer()
            Button(L("关闭")) { closeWindow() }
                .sidelampSecondaryPill()
                .keyboardShortcut(.cancelAction)

            Button(mode == .text ? LS("复制脱敏内容") : LS("复制脱敏图片")) { copyRedacted() }
                .sidelampSecondaryPill()
                .disabled(!canExport)

            Button(L("另存脱敏副本")) { saveRedactedCopy() }
                .sidelampProminentPill()
                .disabled(!canExport)
        }
        .controlSize(.regular)
    }

    private func clearEphemeralState(wipeInputs: Bool) {
        mappings.removeAll()
        externalReplyToRestore = ""
        restoredPreview = nil
        if wipeInputs {
            sourceText = ""
            redactedText = ""
            selectedImage = nil
            masks.removeAll()
            dragStart = nil
            dragCurrent = nil
            statusBanner = nil
        }
    }

    private func closeWindow() {
        clearEphemeralState(wipeInputs: true)
        if let onClose { onClose() }
        else { dismiss() }
    }

    private func applyLocalTextRedaction() {
        let patterns: [(regex: String, category: String, label: String)] = [
            (#"(?<!\d)1[3-9]\d{9}(?!\d)"#, LS("手机号"), LS("手机号")),
            (#"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"#, LS("邮箱"), LS("邮箱")),
            (#"(?<!\d)\d{17}[\dXx](?!\d)"#, LS("证件号"), LS("证件号")),
            (#"\b(?:\d{1,3}\.){3}\d{1,3}\b"#, "IP", "IP"),
            (#"(?<=/Users/)[A-Za-z0-9._-]+"#, LS("路径用户"), LS("路径用户")),
            (#"\b(?:sk-[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{12,}|AKIA[0-9A-Z]{16})\b"#, LS("密钥"), LS("密钥"))
        ]

        var working = sourceText
        var generated: [MappingEntry] = []
        var byValue: [String: String] = [:]
        var categoryCounts: [String: Int] = [:]

        for spec in patterns {
            guard let regex = try? NSRegularExpression(pattern: spec.regex) else { continue }
            let ns = working as NSString
            let matches = regex.matches(in: working, range: NSRange(location: 0, length: ns.length))
            for match in matches.reversed() {
                let raw = ns.substring(with: match.range)
                let placeholder: String
                if let existing = byValue[raw] {
                    placeholder = existing
                } else {
                    let next = (categoryCounts[spec.label] ?? 0) + 1
                    categoryCounts[spec.label] = next
                    placeholder = "[\(spec.label)\(next)]"
                    byValue[raw] = placeholder
                    generated.insert(MappingEntry(placeholder: placeholder, original: raw, category: spec.category), at: 0)
                }
                working = (working as NSString).replacingCharacters(in: match.range, with: placeholder)
            }
        }

        mappings = generated
        redactedText = working
        restoredPreview = nil
        statusBanner = generated.isEmpty ? LS("未识别到敏感项，请继续人工核对。") : LS("已替换 \(generated.count) 处敏感信息，对照表关闭即清。")
    }

    private func restoreText(_ text: String) -> String {
        var result = text
        for entry in mappings {
            result = result.replacingOccurrences(of: entry.placeholder, with: entry.original)
        }
        return result
    }

    private func renderRedactedPNGData() -> Data? {
        let cg = selectedImage?.cgImage(forProposedRect: nil, context: nil, hints: nil)
        let width = max(1, cg?.width ?? Int((selectedImage?.size.width ?? 960).rounded()))
        let height = max(1, cg?.height ?? Int((selectedImage?.size.height ?? 540).rounded()))
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                data: nil,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: 0,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
              ) else { return nil }

        if let cg {
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
        } else {
            ctx.setFillColor(CGColor(srgbRed: 0.96, green: 0.96, blue: 0.97, alpha: 1))
            ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        }

        ctx.setFillColor(CGColor(srgbRed: 0, green: 0, blue: 0, alpha: 1))
        for mask in masks {
            let r = mask.normalizedRect
            let rect = CGRect(
                x: r.minX * CGFloat(width),
                y: (1 - r.maxY) * CGFloat(height),
                width: r.width * CGFloat(width),
                height: r.height * CGFloat(height)
            )
            ctx.fill(rect)
        }

        guard let outputImage = ctx.makeImage() else { return nil }
        let mutableData = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(mutableData, UTType.png.identifier as CFString, 1, nil) else { return nil }
        // Omitting source EXIF/GPS dictionaries produces a clean metadata-stripped PNG copy.
        CGImageDestinationAddImage(dest, outputImage, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return mutableData as Data
    }

    private func copyRedacted() {
        NSPasteboard.general.clearContents()
        if mode == .text {
            NSPasteboard.general.setString(redactedText, forType: .string)
            statusBanner = LS("已复制脱敏文本到剪贴板。")
        } else if let png = renderRedactedPNGData() {
            NSPasteboard.general.setData(png, forType: .png)
            statusBanner = LS("已复制实心遮罩 PNG 到剪贴板（已剥离 EXIF / GPS）。")
        }
    }

    private func saveRedactedCopy() {
        let panel = NSSavePanel()
        panel.canCreateDirectories = true
        panel.nameFieldStringValue = mode == .text ? "redacted-copy.txt" : "redacted-copy.png"
        panel.title = LS("另存已脱敏副本（不记录路径历史）")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            if mode == .text {
                try redactedText.write(to: url, atomically: true, encoding: .utf8)
            } else if let png = renderRedactedPNGData() {
                try png.write(to: url, options: .atomic)
            }
            statusBanner = LS("已按用户显式选择保存脱敏副本（应用未记录导出路径）。")
        } catch {
            statusBanner = LS("保存失败：\(error.localizedDescription)")
        }
    }

    @discardableResult
    private func loadImageFile(_ url: URL) -> Bool {
        guard url.isFileURL else { return false }
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        guard let values = try? url.resourceValues(forKeys: [.contentTypeKey, .isRegularFileKey, .isSymbolicLinkKey]),
              values.isRegularFile == true, values.isSymbolicLink != true,
              values.contentType?.conforms(to: .image) == true,
              let data = try? Data(contentsOf: url) else {
            statusBanner = LS("无法读取该图片文件，请选择常规图片。")
            return false
        }
        return loadImageData(data, banner: LS("已载入图片，导出前不会改动原图。"))
    }

    @discardableResult
    private func loadImageData(_ data: Data, banner: String) -> Bool {
        guard let img = NSImage(data: data) else {
            statusBanner = LS("无法解析图片内容，请重试。")
            return false
        }
        selectedImage = img
        masks = []
        dragStart = nil
        dragCurrent = nil
        statusBanner = banner
        return true
    }

    /// Computes the exact aspect-fit rectangle of `imageSize` inside `container`, eliminating letterbox coordinate drift (`A-C4`).
    public static func fittedImageRect(imageSize: CGSize, in container: CGSize) -> CGRect {
        guard imageSize.width > 0, imageSize.height > 0, container.width > 0, container.height > 0 else {
            return CGRect(origin: .zero, size: container)
        }
        let scale = min(container.width / imageSize.width, container.height / imageSize.height)
        let width = imageSize.width * scale
        let height = imageSize.height * scale
        return CGRect(
            x: (container.width - width) / 2,
            y: (container.height - height) / 2,
            width: width,
            height: height
        )
    }

    /// Clips a drag rectangle against `imageRect` and normalizes it into `[0, 1] × [0, 1]` image-space coordinates.
    public static func normalizeMaskRect(_ dragRect: CGRect, inImageRect imageRect: CGRect, minimumPoints: CGFloat = 6) -> CGRect? {
        guard imageRect.width > 0, imageRect.height > 0 else { return nil }
        let clipped = dragRect.intersection(imageRect)
        guard !clipped.isNull, clipped.width >= minimumPoints, clipped.height >= minimumPoints else { return nil }
        return CGRect(
            x: max(0, min(1, (clipped.minX - imageRect.minX) / imageRect.width)),
            y: max(0, min(1, (clipped.minY - imageRect.minY) / imageRect.height)),
            width: max(0, min(1, clipped.width / imageRect.width)),
            height: max(0, min(1, clipped.height / imageRect.height))
        )
    }

    public static func denormalize(_ normalized: CGRect, in imageRect: CGRect) -> CGRect {
        CGRect(
            x: imageRect.minX + normalized.minX * imageRect.width,
            y: imageRect.minY + normalized.minY * imageRect.height,
            width: normalized.width * imageRect.width,
            height: normalized.height * imageRect.height
        )
    }
}

#if DEBUG
#Preview("本地脱敏 · 文本", traits: .sizeThatFitsLayout) {
    PreviewStage(.ready) { _ in
        LocalRedactionView(initialText: "联系人：张三，电话 138-0000-0000，邮箱 zhangsan@example.com\n服务器 10.0.0.12 登录令牌 sk-test-0000")
    }
}
#endif
