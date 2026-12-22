import AppKit
import Foundation
import SidelampDesign
import SwiftUI

/// macOS-only Markdown renderer supporting headings, nested lists, quotes, tables, and JetBrains Mono code blocks.
public struct MarkdownView: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.sidelampMetrics) private var metrics
    private let text: String
    private let replyFont: ReplyFont
    private let customReplyFontFamily: String?
    private let scale: Double
    private let isStreaming: Bool
    private let onCopyCode: ((String) -> Void)?

    public init(
        text: String,
        replyFont: ReplyFont = .system,
        customReplyFontFamily: String? = nil,
        scale: Double = 1,
        isStreaming: Bool = false,
        onCopyCode: ((String) -> Void)? = nil
    ) {
        self.text = text
        self.replyFont = replyFont
        self.customReplyFontFamily = customReplyFontFamily
        self.scale = scale
        self.isStreaming = isStreaming
        self.onCopyCode = onCopyCode
    }

    public var body: some View {
        let blocks = isStreaming ? MarkdownBlock.parse(text) : MarkdownBlock.cachedBlocks(for: text)
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                view(for: block)
            }
        }
        .font(FontRegistry.replyFont(replyFont, customFamily: customReplyFontFamily, size: 14 * scale))
        .foregroundStyle(theme.ink)
        .textSelection(.enabled)
    }

    @ViewBuilder
    private func view(for block: MarkdownBlock) -> some View {
        switch block {
        case .heading(let level, let content):
            Text(inline(content)).font(headingFont(level: level))
        case .paragraph(let content):
            Text(inline(content))
        case .item(let marker, let indent, let content):
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(marker).foregroundStyle(theme.ink2)
                Text(inline(content))
            }
            .padding(.leading, CGFloat(indent) * 14)
        case .quote(let content):
            Text(inline(content))
                .foregroundStyle(theme.ink2)
                .padding(.leading, 10)
                .overlay(alignment: .leading) { Rectangle().fill(theme.line2).frame(width: 2) }
        case .table(let rows):
            tableBlock(rows)
        case .code(let language, let content):
            CodeBlockView(language: language, content: content, scale: scale, onCopy: onCopyCode ?? Self.copyToPasteboard)
        }
    }

    private func headingFont(level: Int) -> Font {
        switch level {
        case 1: .title3.weight(.semibold)
        case 2: .headline
        default: .subheadline.weight(.semibold)
        }
    }

    private static func copyToPasteboard(_ code: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(code, forType: .string)
    }

    private func tableBlock(_ rows: [[String]]) -> some View {
        ScrollView(.horizontal) {
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 8) {
                ForEach(rows.indices, id: \.self) { row in
                    GridRow {
                        ForEach(rows[row].indices, id: \.self) { column in
                            Text(inline(rows[row][column]))
                                .font(row == 0 ? .subheadline.weight(.semibold) : .subheadline)
                                .frame(maxWidth: 220, alignment: .leading)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    if row == 0 && rows.count > 1 { theme.line2.frame(height: 1) }
                }
            }
            .padding(12)
        }
        .background(theme.sunken, in: .rect(cornerRadius: metrics.cardCornerRadius))
    }

    private func inline(_ content: String) -> AttributedString {
        let options = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        return (try? AttributedString(markdown: content, options: options)) ?? AttributedString(content)
    }
}

private struct CodeBlockView: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.sidelampMetrics) private var metrics
    @State private var copied = false
    let language: String?
    let content: String
    let scale: Double
    let onCopy: ((String) -> Void)?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if language != nil || onCopy != nil {
                HStack(spacing: 8) {
                    if let language {
                        Text(language)
                            .font(.caption2.monospaced())
                            .foregroundStyle(theme.ink3)
                            .padding(.leading, 10)
                    }
                    Spacer()
                    if let onCopy {
                        Button {
                            onCopy(content)
                            copied = true
                            Task {
                                try? await Task.sleep(for: .seconds(1.5))
                                copied = false
                            }
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: copied ? "checkmark" : "doc.on.doc")
                                if copied { Text(L("已复制")).font(.caption2) }
                            }
                            .foregroundStyle(copied ? theme.jade : theme.ink3)
                            .padding(.horizontal, 8)
                            .frame(minWidth: 32, minHeight: 28)
                            .sidelampHoverHighlight(cornerRadius: 6)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            ScrollView(.horizontal) {
                Text(content)
                    .font(FontRegistry.codeFont(size: 13 * scale))
                    .foregroundStyle(theme.ink)
                    .padding([.horizontal, .bottom], 10)
                    .padding(.top, (language == nil && onCopy == nil) ? 10 : 0)
            }
        }
        .background(theme.sunken, in: .rect(cornerRadius: metrics.cardCornerRadius))
    }
}

#if DEBUG
#Preview("Markdown 回复", traits: .fixedLayout(width: 560, height: 520)) {
    ScrollView {
        MarkdownView(text: """
        ## 今日要点

        评审确认了三处改动，**HUD 胶囊**只保留状态与捕获：

        1. 主窗口双栏布局不变
        2. 诊断窗通过 `⌥⌘P` 独立打开
        3. 设置页拆为八个分组

        > 所有推理都在本机完成。

        ```swift
        ControlWidthVStack {
            Text("内容驱动宽度").drivesStackWidth()
        }
        ```
        """)
        .padding()
    }
    .sidelampTheme(surfaceID: "xuan", accentID: ModelAccentCatalog.defaultID, appearance: .system)
    .sidelampPaperBackground()
}
#endif
