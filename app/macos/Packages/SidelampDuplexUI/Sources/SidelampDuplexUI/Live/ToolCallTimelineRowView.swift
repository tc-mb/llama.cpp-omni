import AppKit
import Foundation
import ImageIO
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

/// Shared pretty-printer for raw tool arguments/results in Developer Mode surfaces.
public enum ToolCallJSONFormatter {
    public static func pretty(_ raw: String) -> String {
        guard let data = raw.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) else { return raw }
        if (object as? [String: Any])?.isEmpty == true { return "{}" }
        if (object as? [Any])?.isEmpty == true { return "[]" }
        guard let formatted = try? JSONSerialization.data(
                  withJSONObject: object,
                  options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
              ) else {
            return raw
        }
        return String(decoding: formatted, as: UTF8.self)
            .replacingOccurrences(of: #"\{\s*\n\s*\}"#, with: "{}", options: .regularExpression)
            .replacingOccurrences(of: #"\[\s*\n\s*\]"#, with: "[]", options: .regularExpression)
    }
}

/// Plain-language presentation helpers for native tool calls (D31 / D32).
/// Keeps raw JSON and engine diagnostic labels behind `isDeveloperMode`.
public enum ToolCallPresentation {
    /// Maps fixed English local read-tool names (`LocalReadTools.swift`) to calm localized labels.
    /// Unknown tools fall back to their verbatim identifier.
    public static func displayName(for toolName: String) -> String {
        switch toolName {
        case "get_current_time": LS("查看当前时间")
        case "get_system_status": LS("查看设备状态")
        case "list_common_files": LS("查看常见目录文件")
        case "read_common_file": LS("读取文件内容")
        case "read_clipboard": LS("读取剪贴板")
        case "search_history": LS("回看较早对话")
        case "read_reminders": LS("查看提醒事项")
        case "read_calendar_events": LS("查看日历日程")
        case "capture_screen_still": LS("截取当前屏幕")
        case "capture_camera_still": LS("拍摄摄像头画面")
        default: toolName
        }
    }

    public static func runningStatus(for record: LiveToolCallRecord?) -> String {
        guard let record else { return LS("正在使用工具…") }
        switch record.name {
        case "get_current_time": return LS("正在查看当前时间…")
        case "get_system_status": return LS("正在查看设备状态…")
        case "list_common_files": return LS("正在查看常见目录文件…")
        case "read_common_file": return LS("正在读取文件内容…")
        case "read_clipboard": return LS("正在读取剪贴板…")
        case "search_history": return LS("正在回看较早对话…")
        case "read_reminders": return LS("正在查看提醒事项…")
        case "read_calendar_events": return LS("正在查看日历日程…")
        case "capture_screen_still": return LS("正在截取当前屏幕…")
        case "capture_camera_still": return LS("正在拍摄摄像头画面…")
        default: return LS("正在使用 \(record.name)…")
        }
    }

    public static func isDiagnosticOnly(_ record: LiveToolCallRecord) -> Bool {
        record.midTurnSkipped || (record.diagnosticStatus != .valid && record.diagnosticStatus != .none)
    }

    public static func diagnosticTag(for status: RuntimeToolCallStatus) -> String? {
        switch status {
        case .none, .valid: nil
        case .invalidJSON: "invalid_json"
        case .budgetExceeded: "budget_exceeded"
        case .midTurnSkipped: "mid_turn_skipped"
        case .rewriteUnavailable: "rewrite_unavailable"
        }
    }

    static func isChannelDisabled(_ record: LiveToolCallRecord) -> Bool {
        record.state == .failed && (record.summary == "通道已关闭" || record.summary == "Channel disabled"
            || record.resultJSON?.contains(#""channel_disabled""#) == true)
    }

    static func needsPermission(_ record: LiveToolCallRecord) -> Bool {
        guard record.state == .failed, let json = record.resultJSON,
              let payload = try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
        else { return false }
        return payload["error"] as? String == "permission_denied"
    }

    public static func statusLabel(for record: LiveToolCallRecord) -> String {
        if isChannelDisabled(record) { return LS("已关闭") }
        if needsPermission(record) { return LS("需要授权") }
        if record.midTurnSkipped || record.diagnosticStatus == .midTurnSkipped {
            return LS("已跳过")
        }
        switch record.diagnosticStatus {
        case .midTurnSkipped:
            return LS("已跳过")
        case .invalidJSON, .budgetExceeded, .rewriteUnavailable:
            return LS("未执行")
        case .none, .valid:
            break
        }
        switch record.state {
        case .running: return LS("运行中…")
        case .completed: return LS("已完成")
        case .cancelled: return LS("已取消")
        case .failed: return LS("未完成")
        }
    }

    private static let genericStatusSummaries: Set<String> = [
        "通道已关闭", "Channel disabled", "已关闭", "Disabled",
        "已完成", "已跳过", "已取消", "已取消工具调用", "正在调用工具…", "执行失败",
        "Done", "Completed", "Skipped", "Cancelled", "Tool call cancelled", "Running tool…", "Failed",
    ]

    /// Plain one-line summary safe for display outside Developer Mode (never raw JSON or redundant status boilerplate).
    public static func conciseSummary(for record: LiveToolCallRecord) -> String? {
        if needsPermission(record) {
            switch record.name {
            case "capture_camera_still": return LS("请在「隐私与权限」中允许使用摄像头。")
            case "capture_screen_still": return LS("请允许屏幕录制。授权后可能需要重新打开应用。")
            default: return LS("请在「隐私与权限」中检查访问权限。")
            }
        }
        let status = statusLabel(for: record)
        let trimmed = record.summary.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty, trimmed != status, !genericStatusSummaries.contains(trimmed), !looksLikeRawJSON(trimmed) {
            return trimmed
        }
        // Channel errors are protocol diagnostics; the localized pill already explains the outcome.
        if isChannelDisabled(record) { return nil }
        if record.state == .failed || record.state == .cancelled,
           let error = record.errorMessage?.trimmingCharacters(in: .whitespacesAndNewlines),
           !error.isEmpty {
            return error
        }
        return nil
    }

    private static func looksLikeRawJSON(_ text: String) -> Bool {
        guard (text.hasPrefix("{") && text.hasSuffix("}")) || (text.hasPrefix("[") && text.hasSuffix("]")),
              let data = text.data(using: .utf8) else {
            return false
        }
        return (try? JSONSerialization.jsonObject(with: data)) != nil
    }
}

/// Async, downsampled thumbnail preview for a persisted boundary capture frame path.
/// Used inside Developer Mode timeline rows and `ToolInspectorView`.
public struct ToolCallKeyframeThumbnailView: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.displayScale) private var displayScale
    private let filePath: String
    private let maxPixelSize: CGFloat
    @State private var thumbnail: NSImage?
    @State private var fileSizeBytes: Int64?
    @State private var loadFailed = false
    @State private var showsFullPreview = false

    public init(filePath: String, maxPixelSize: CGFloat = 320) {
        self.filePath = filePath
        self.maxPixelSize = maxPixelSize
    }

    private var fileURL: URL { URL(fileURLWithPath: filePath) }

    public var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(L("边界帧快照"))
                .font(.caption2.weight(.medium))
                .foregroundStyle(theme.ink2)

            if let thumbnail {
                Button { showsFullPreview = true } label: {
                    Image(nsImage: thumbnail)
                        .resizable()
                        .scaledToFit()
                        .frame(maxWidth: 220, maxHeight: 132)
                        .clipShape(.rect(cornerRadius: 7, style: .continuous))
                        .overlay {
                            RoundedRectangle(cornerRadius: 7, style: .continuous)
                                .strokeBorder(theme.line, lineWidth: 1 / max(displayScale, 1))
                                .allowsHitTesting(false)
                        }
                }
                .buttonStyle(.plain)
                .help(L("查看完整边界帧"))
                .accessibilityLabel(L("边界帧快照 \(fileURL.lastPathComponent)"))
            } else if loadFailed {
                HStack(spacing: 5) {
                    Image(systemName: "photo.badge.exclamationmark")
                        .font(.caption2)
                        .foregroundStyle(theme.ink3)
                    Text(L("边界帧文件不可用"))
                        .font(.caption2)
                        .foregroundStyle(theme.ink3)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
                .background(theme.sunken, in: .rect(cornerRadius: 7, style: .continuous))
            } else {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.mini)
                    Text(L("正在加载缩略图…"))
                        .font(.caption2)
                        .foregroundStyle(theme.ink3)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
                .background(theme.sunken, in: .rect(cornerRadius: 7, style: .continuous))
            }

            HStack(spacing: 6) {
                Text(verbatim: fileURL.lastPathComponent)
                    .font(.caption2.monospaced())
                    .foregroundStyle(theme.ink3)
                    .lineLimit(1)
                    .truncationMode(.middle)
                if let fileSizeBytes {
                    Text(verbatim: ByteCountFormatter.string(fromByteCount: fileSizeBytes, countStyle: .file))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(theme.ink3)
                }
            }
            .textSelection(.enabled)
        }
        .task(id: filePath) {
            thumbnail = nil
            fileSizeBytes = nil
            loadFailed = false
            let path = filePath
            let limit = max(64, Int(maxPixelSize * max(displayScale, 1)))
            let loaded = await Task.detached(priority: .utility) { () -> (CGImage?, Int64?) in
                let url = URL(fileURLWithPath: path)
                let attrs = try? FileManager.default.attributesOfItem(atPath: path)
                let size = (attrs?[.size] as? NSNumber)?.int64Value
                guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
                    return (nil, size)
                }
                let options: [CFString: Any] = [
                    kCGImageSourceCreateThumbnailFromImageAlways: true,
                    kCGImageSourceCreateThumbnailWithTransform: true,
                    kCGImageSourceThumbnailMaxPixelSize: limit,
                ]
                return (CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary), size)
            }.value
            guard !Task.isCancelled else { return }
            fileSizeBytes = loaded.1
            if let cgImage = loaded.0 {
                thumbnail = NSImage(cgImage: cgImage, size: NSSize(width: cgImage.width, height: cgImage.height))
            } else {
                loadFailed = true
            }
        }
        .sheet(isPresented: $showsFullPreview) {
            BoundaryFramePreviewSheet(fileURL: fileURL)
        }
    }
}

private struct BoundaryFramePreviewSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.sidelampMetrics) private var metrics
    let fileURL: URL
    @State private var fullImage: NSImage?

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Text(L("边界帧快照"))
                    .font(.headline)
                Text(verbatim: fileURL.lastPathComponent)
                    .font(.caption.monospaced())
                    .foregroundStyle(theme.ink2)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: 8)
                Button(L("关闭")) { dismiss() }
                    .keyboardShortcut(.cancelAction)
            }

            if let fullImage {
                Image(nsImage: fullImage)
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: 960, maxHeight: 640)
                    .clipShape(.rect(cornerRadius: 8, style: .continuous))
            } else {
                Text(L("无法加载完整图片。"))
                    .font(.callout)
                    .foregroundStyle(theme.ink2)
                    .padding(24)
            }

            Text(verbatim: fileURL.path)
                .font(.caption2.monospaced())
                .foregroundStyle(theme.ink3)
                .textSelection(.enabled)
                .lineLimit(2)
                .truncationMode(.middle)
        }
        .padding(16)
        .frame(idealWidth: max(metrics.dialogIdealWidth, 640))
        .presentationSizing(.fitted)
        .task(id: fileURL) {
            let url = fileURL
            let cgImage = await Task.detached(priority: .userInitiated) { () -> CGImage? in
                guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
                return CGImageSourceCreateImageAtIndex(source, 0, nil)
            }.value
            guard !Task.isCancelled else { return }
            fullImage = cgImage.map { NSImage(cgImage: $0, size: NSSize(width: $0.width, height: $0.height)) }
        }
    }
}

/// Developer-mode detail inspector for a `LiveToolCallRecord`, shared by the timeline row and `ToolInspectorView`.
public struct ToolCallDetailContentView: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.displayScale) private var displayScale
    private let record: LiveToolCallRecord
    private let media: WorkspaceMediaAccess?
    private let onInspectAsset: ((MediaAssetRef) -> Void)?
    private let showsErrorMessage: Bool

    public init(record: LiveToolCallRecord) {
        self.init(record: record, media: nil, onInspectAsset: nil)
    }

    init(
        record: LiveToolCallRecord,
        media: WorkspaceMediaAccess?,
        onInspectAsset: ((MediaAssetRef) -> Void)?,
        showsErrorMessage: Bool = true
    ) {
        self.record = record
        self.showsErrorMessage = showsErrorMessage
        self.media = media
        self.onInspectAsset = onInspectAsset
    }

    private var metadataLine: String {
        var parts = ["call=\(record.callID)"]
        if let sid = record.sessionID, !sid.isEmpty { parts.append("session=\(String(sid.prefix(8)))") }
        parts.append("epoch=\(record.epoch)")
        parts.append("state=\(record.state.rawValue)")
        if let unit = record.originUnit { parts.append("unit=\(unit)") }
        if let ms = record.durationMs { parts.append(String(format: "%.1f ms", ms)) }
        if record.rewrittenToListen { parts.append("rewritten_to_listen") }
        if let tag = ToolCallPresentation.diagnosticTag(for: record.diagnosticStatus) {
            parts.append(tag)
        }
        return parts.joined(separator: " · ")
    }

    private var trimmedArgs: String { record.argumentsJSON.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var trimmedRaw: String { record.rawJSON.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var trimmedResult: String { (record.resultJSON ?? "").trimmingCharacters(in: .whitespacesAndNewlines) }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(verbatim: metadataLine)
                .font(.caption2.monospaced())
                .foregroundStyle(theme.ink3)
                .textSelection(.enabled)

            if showsErrorMessage, let error = record.errorMessage?.trimmingCharacters(in: .whitespacesAndNewlines), !error.isEmpty {
                Text(verbatim: error)
                    .font(.caption)
                    .foregroundStyle(record.state == .failed && !ToolCallPresentation.isChannelDisabled(record) ? theme.cinnabar : theme.amber)
                    .textSelection(.enabled)
            }

            if !trimmedArgs.isEmpty {
                jsonBlock(title: L("参数 JSON"), raw: trimmedArgs)
            }

            if !trimmedRaw.isEmpty, trimmedRaw != trimmedArgs {
                jsonBlock(title: L("原始调用 JSON"), raw: trimmedRaw)
            }

            if !trimmedResult.isEmpty {
                jsonBlock(title: L("返回结果 JSON"), raw: trimmedResult)
            }

            if let path = record.boundaryFramePath, !path.isEmpty {
                ToolCallKeyframeThumbnailView(filePath: path)
            } else if let asset = record.boundaryFrameAsset, let media {
                VStack(alignment: .leading, spacing: 4) {
                    Text(L("边界帧快照"))
                        .font(.caption2.weight(.medium))
                        .foregroundStyle(theme.ink2)
                    Button { onInspectAsset?(asset) } label: {
                        WorkspaceThumbnail(asset: asset, media: media, width: 140, height: 92)
                    }
                    .buttonStyle(.plain)
                    .help(L("查看完整边界帧"))
                }
            }
        }
    }

    private func jsonBlock(title: LocalizedStringResource, raw: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.caption2.weight(.medium))
                .foregroundStyle(theme.ink2)
            Text(verbatim: ToolCallJSONFormatter.pretty(raw))
                .font(.caption2.monospaced())
                .foregroundStyle(theme.ink)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
                .background(theme.sunken, in: .rect(cornerRadius: 7, style: .continuous))
                .overlay {
                    RoundedRectangle(cornerRadius: 7, style: .continuous)
                        .strokeBorder(theme.line, lineWidth: 1 / max(displayScale, 1))
                        .allowsHitTesting(false)
                }
        }
    }
}

/// Compact collapsible tool-call timeline row (Carrier 1: borderless hairline stream).
/// - Standard mode: plain summary and an explicitly expanded, conversation-scoped frame, never a raw path.
/// - Developer mode: verbatim name, diagnostic badges (`rewritten_to_listen`, `mid_turn_skipped`, ...),
///   expanded raw JSON, and persisted boundary keyframe thumbnail preview.
struct ToolCallTimelineRowView: View {
    let openPrivacy: (() -> Void)?
    @Environment(\.sidelampTheme) private var theme
    @ScaledMetric(relativeTo: .caption2) private var dotDiameter: CGFloat = 5
    let record: LiveToolCallRecord
    let isDeveloperMode: Bool
    let media: WorkspaceMediaAccess?
    let onInspectAsset: ((MediaAssetRef) -> Void)?
    let onOpenToolInspector: (() -> Void)?
    @State private var expanded: Bool

    init(
        record: LiveToolCallRecord,
        isDeveloperMode: Bool,
        media: WorkspaceMediaAccess? = nil,
        initiallyExpanded: Bool = false,
        onInspectAsset: ((MediaAssetRef) -> Void)? = nil,
        onOpenToolInspector: (() -> Void)? = nil,
        openPrivacy: (() -> Void)? = nil
    ) {
        self.record = record
        self.isDeveloperMode = isDeveloperMode
        self.media = media
        self._expanded = State(initialValue: initiallyExpanded)
        self.onInspectAsset = onInspectAsset
        self.onOpenToolInspector = onOpenToolInspector
        self.openPrivacy = openPrivacy
    }

    private var isVisible: Bool {
        isDeveloperMode || !ToolCallPresentation.isDiagnosticOnly(record)
    }

    private var historicalDenial: Bool {
        guard ToolCallPresentation.needsPermission(record), let media else { return false }
        return media.store.activeLiveSessionUUID?.uuidString != record.sessionID || !media.store.isLiveNonEnded
    }

    private var frame: MediaAssetRef? {
        guard record.state == .completed, media != nil, onInspectAsset != nil,
              record.name == "capture_screen_still" || record.name == "capture_camera_still" else { return nil }
        return record.boundaryFrameAsset
    }

    private var summary: String? {
        if historicalDenial { return nil }
        return ToolCallPresentation.conciseSummary(for: record)
    }

    private var canExpand: Bool {
        isDeveloperMode || summary != nil || frame != nil
    }

    private var indicatorColor: Color {
        if ToolCallPresentation.isChannelDisabled(record) || ToolCallPresentation.isDiagnosticOnly(record)
            || ToolCallPresentation.needsPermission(record) { return theme.amber }
        switch record.state {
        case .running, .completed: return theme.jade
        case .cancelled: return theme.amber
        case .failed: return theme.cinnabar
        }
    }

    private var statusText: String {
        historicalDenial ? LS("当时未授权") : ToolCallPresentation.statusLabel(for: record)
    }
    private var titleText: String { ToolCallPresentation.displayName(for: record.name) }

    var body: some View {
        if isVisible {
            VStack(alignment: .leading, spacing: 5) {
                Button {
                    guard canExpand else { return }
                    expanded.toggle()
                } label: {
                    HStack(spacing: 6) {
                        if record.state == .running, !ToolCallPresentation.isDiagnosticOnly(record) {
                            ProgressView()
                                .controlSize(.mini)
                        } else {
                            Circle()
                                .fill(indicatorColor)
                                .frame(width: dotDiameter, height: dotDiameter)
                                .accessibilityHidden(true)
                        }

                        Text(titleText)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(theme.ink2)
                            .lineLimit(1)

                        Text(statusText)
                            .font(.caption2)
                            .foregroundStyle(indicatorColor == theme.jade ? theme.ink3 : indicatorColor)
                            .fixedSize()

                        if isDeveloperMode {
                            Text(verbatim: record.name)
                                .font(.caption2.monospaced())
                                .foregroundStyle(theme.ink3)
                                .lineLimit(1)

                            if record.rewrittenToListen {
                                diagnosticPill("rewritten_to_listen", tint: theme.amber, fill: theme.amberSoft)
                            }
                            if let tag = ToolCallPresentation.diagnosticTag(for: record.diagnosticStatus) {
                                diagnosticPill(tag, tint: theme.amber, fill: theme.amberSoft)
                            } else if record.midTurnSkipped {
                                diagnosticPill("mid_turn_skipped", tint: theme.amber, fill: theme.amberSoft)
                            }
                            if let ms = record.durationMs {
                                Text(verbatim: String(format: "%.0f ms", ms))
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(theme.ink3)
                                    .fixedSize()
                            }
                        }

                        if !expanded, let summary {
                            Text("· \(summary)")
                                .font(.caption)
                                .foregroundStyle(theme.ink3)
                                .lineLimit(1)
                                .truncationMode(.tail)
                        }

                        if canExpand {
                            Image(systemName: expanded ? "chevron.down" : "chevron.right")
                                .font(.system(size: 9, weight: .medium))
                                .foregroundStyle(theme.ink3.opacity(0.85))
                        }

                        Spacer(minLength: 0)
                    }
                    .padding(.vertical, 2)
                    .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(L("\(titleText)，\(statusText)"))
                .accessibilityHint(canExpand ? (expanded ? LS("收起工具调用详情") : LS("展开查看工具调用详情")) : "")

                if expanded {
                    VStack(alignment: .leading, spacing: 6) {
                        if let summary {
                            Text(summary)
                                .font(.caption)
                                .foregroundStyle(theme.ink2)
                                .fixedSize(horizontal: false, vertical: true)
                                .textSelection(.enabled)
                        }
                        if !isDeveloperMode, let frame, let media, let onInspectAsset {
                            Button { onInspectAsset(frame) } label: {
                                WorkspaceThumbnail(asset: frame, media: media, width: 140, height: 92)
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel(LS("查看当时的画面"))
                            .help(L("查看当时的画面"))
                        }
                        if !historicalDenial, ToolCallPresentation.needsPermission(record), let openPrivacy {
                            Button(L("打开设置"), action: openPrivacy).sidelampTextAction(theme.jade).font(.caption)
                        }
                        if isDeveloperMode {
                            ToolCallDetailContentView(
                                record: record, media: media, onInspectAsset: onInspectAsset,
                                showsErrorMessage: summary != record.errorMessage?.trimmingCharacters(in: .whitespacesAndNewlines)
                            )
                            if let onOpenToolInspector {
                                Button(L("在工具测试中打开"), action: onOpenToolInspector)
                                    .sidelampTextAction(theme.jade)
                                    .font(.caption2)
                            }
                        }
                    }
                    .padding(.leading, 12)
                    .overlay(alignment: .leading) {
                        Rectangle()
                            .fill(theme.line2)
                            .frame(width: 2)
                            .padding(.leading, 2)
                    }
                }
            }
        }
    }

    private func diagnosticPill(_ text: String, tint: Color, fill: Color) -> some View {
        Text(verbatim: text)
            .font(.caption2.monospaced())
            .foregroundStyle(tint)
            .padding(.horizontal, 5)
            .padding(.vertical, 1)
            .background(fill, in: .capsule)
            .fixedSize()
    }
}

#if DEBUG
#Preview("工具调用行 · 普通 / 开发者模式", traits: .sizeThatFitsLayout) {
    let keyframe = PreviewFixtures.ensureSampleBoundaryFramePath()
    let records: [LiveToolCallRecord] = [
        LiveToolCallRecord(callID: "c1", name: "get_current_time", state: .completed, argumentsJSON: "{}", resultJSON: #"{"iso8601":"2026-12-16T15:00:00+08:00"}"#, summary: "15:00 · Asia/Shanghai", durationMs: 2.4),
        LiveToolCallRecord(callID: "c2", name: "capture_screen_still", state: .completed, argumentsJSON: #"{"display":"main"}"#, resultJSON: #"{"width":1440,"height":900}"#, summary: "主显示器 1440×900", sessionID: "sess-demo", originUnit: 4, epoch: 1, diagnosticStatus: .valid, rewrittenToListen: true, boundaryFramePath: keyframe, durationMs: 84.0),
        LiveToolCallRecord(callID: "c3", name: "read_calendar_events", state: .cancelled, argumentsJSON: #"{"days":1}"#, summary: "已取消", errorMessage: "用户发起了新提问"),
        LiveToolCallRecord(callID: "c4", name: "read_clipboard", state: .failed, diagnosticStatus: .midTurnSkipped, midTurnSkipped: true),
        LiveToolCallRecord(callID: "c5", name: "search_history", state: .running, argumentsJSON: #"{"query":"评审"}"#),
    ]
    VStack(alignment: .leading, spacing: 14) {
        Text(verbatim: "Standard").font(.caption.weight(.semibold))
        ForEach(records) { ToolCallTimelineRowView(record: $0, isDeveloperMode: false) }
        Divider()
        Text(verbatim: "Developer Mode").font(.caption.weight(.semibold))
        ForEach(records) { ToolCallTimelineRowView(record: $0, isDeveloperMode: true, initiallyExpanded: $0.callID == "c2") }
    }
    .padding(16)
    .frame(width: 560, alignment: .leading)
    .sidelampTheme(surfaceID: SurfaceCatalog.defaultID, accentID: ModelAccentCatalog.defaultID, appearance: .light)
}
#endif
