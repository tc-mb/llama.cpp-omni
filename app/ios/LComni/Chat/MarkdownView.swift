import SwiftUI

/// Renders the reply as blocks, because `Text` only understands inline markdown.
///
/// The typography follows the reference app's chat: a comfortable line height, real space between
/// paragraphs, headings that read as headings without shouting, one continuous bar for a quote that
/// spans several paragraphs, and list items tight against each other but spaced from the prose
/// around them. Block spacing is 14 so a wall of paragraphs reads as separate thoughts rather than
/// one run-on block; lists and quotes manage their own inner rhythm.
struct MarkdownView: View {
    let text: String

    /// At 17pt body this puts the line box near 1.6×, which is what makes a long Chinese paragraph
    /// readable: the characters are dense, so the air has to come from the leading.
    private static let lineSpacing: CGFloat = 6

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            ForEach(Array(MarkdownBlock.parse(text).enumerated()), id: \.offset) { _, block in
                view(for: block)
            }
        }
        .textSelection(.enabled)
    }

    @ViewBuilder
    private func view(for block: MarkdownBlock) -> some View {
        switch block {
        case .heading(let level, let content):
            Text(inline(content))
                .font(headingFont(level))
                .lineSpacing(3)
                // A heading belongs to the text under it, not to the text above: the gap that
                // separates sections has to be larger than the gap inside one.
                .padding(.top, level == 1 ? 12 : level == 2 ? 8 : 4)
        case .paragraph(let content):
            Text(inline(content))
                .font(.body)
                .lineSpacing(Self.lineSpacing)
        case .list(let items):
            // Items sit closer to each other than to the surrounding paragraphs: a list is one
            // thought with parts, not several thoughts.
            VStack(alignment: .leading, spacing: 8) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(item.marker)
                            .font(.body)
                            .foregroundStyle(.tertiary)
                            .frame(minWidth: 16, alignment: .trailing)
                        Text(inline(item.content))
                            .font(.body)
                            .lineSpacing(Self.lineSpacing)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
        case .quote(let paragraphs):
            // One bar for the whole quote, however many paragraphs it contains. A bar per paragraph
            // reads as a series of separate citations, which is not what a long quote is.
            HStack(alignment: .top, spacing: 12) {
                Capsule()
                    // A quote's bar is a reading aid, so it has to be visible on both themes;
                    // `.quaternary` disappears into a dark background.
                    .fill(.secondary.opacity(0.45))
                    .frame(width: 3)
                VStack(alignment: .leading, spacing: 12) {
                    ForEach(Array(paragraphs.enumerated()), id: \.offset) { _, paragraph in
                        Text(inline(paragraph))
                            .font(.body)
                            .lineSpacing(Self.lineSpacing)
                            .foregroundStyle(.primary.opacity(0.88))
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .fixedSize(horizontal: false, vertical: true)
        case .table(let rows):
            TableBlock(rows: rows, inline: inline)
        case .code(let content):
            ScrollView(.horizontal) {
                Text(content)
                    .font(.callout.monospaced())
                    .lineSpacing(2)
                    .padding(12)
            }
            .background(.fill.tertiary, in: .rect(cornerRadius: 10))
        }
    }

    private func headingFont(_ level: Int) -> Font {
        switch level {
        case 1: .system(.title2, design: .default, weight: .bold)
        case 2: .system(.title3, design: .default, weight: .semibold)
        default: .system(.headline, design: .default, weight: .semibold)
        }
    }

    private func inline(_ content: String) -> AttributedString {
        let options = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        guard var string = try? AttributedString(markdown: content, options: options) else {
            return AttributedString(content)
        }
        // `Text` already draws an inline code span monospaced; giving it a background is what makes
        // it read as code rather than as a word in a strange font.
        for run in string.runs where run.inlinePresentationIntent?.contains(.code) == true {
            string[run.range].backgroundColor = Color.secondary.opacity(0.18)
        }
        return string
    }
}

enum MarkdownBlock {
    case heading(level: Int, String)
    case paragraph(String)
    /// Consecutive list lines, so the whole list can space itself as one unit.
    case list([(marker: String, content: String)])
    /// A quote's paragraphs, split on blank `>` lines: one bar, several paragraphs.
    case quote([String])
    case code(String)
    /// The first row is the header. Rows are padded to the same number of cells.
    case table([[String]])

    static func parse(_ text: String) -> [MarkdownBlock] {
        var blocks: [MarkdownBlock] = []
        var paragraph: [String] = []
        var code: [String]?
        var table: [String] = []
        var items: [(marker: String, content: String)] = []
        var quote: [String] = []

        func flush() {
            if !paragraph.isEmpty { blocks.append(.paragraph(paragraph.joined(separator: "\n"))) }
            if !items.isEmpty { blocks.append(.list(items)) }
            if !quote.isEmpty { blocks.append(.quote(quote)) }
            if !table.isEmpty { blocks.append(.table(tableRows(table))) }
            paragraph = []
            items = []
            quote = []
            table = []
        }

        for raw in text.components(separatedBy: "\n") {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("```") {
                flush()
                if let lines = code {
                    blocks.append(.code(lines.joined(separator: "\n")))
                    code = nil
                } else {
                    code = []
                }
            } else if code != nil {
                code?.append(raw)
            } else if line.hasPrefix(">") {
                // A quote owns its blank separator lines (`>` alone), so a multi-paragraph quote
                // stays one block instead of breaking into three.
                if !paragraph.isEmpty || !items.isEmpty || !table.isEmpty {
                    flush()
                }
                let content = line.hasPrefix("> ") ? String(line.dropFirst(2)) : String(line.dropFirst())
                if content.isEmpty {
                    // Blank line inside the quote: a paragraph break, kept open.
                    if !quote.isEmpty { quote.append("") }
                } else {
                    quote.append(content)
                }
            } else if line.isEmpty {
                flush()
            } else if line.hasPrefix("|") {
                table.append(line)
            } else if let heading = line.prefixMatch(of: /^(#{1,3})\s+(.+)$/) {
                flush()
                blocks.append(.heading(level: heading.1.count, String(heading.2)))
            } else if let item = line.prefixMatch(of: /^(\d+\.|[-*])\s+(.+)$/) {
                if !paragraph.isEmpty || !quote.isEmpty || !table.isEmpty { flush() }
                items.append((item.1 == "-" || item.1 == "*" ? "•" : String(item.1), String(item.2)))
            } else {
                if !quote.isEmpty || !items.isEmpty { flush() }
                paragraph.append(line)
            }
        }
        // An open fence is normal while a reply streams.
        if let code { blocks.append(.code(code.joined(separator: "\n"))) }
        flush()
        return blocks
    }

    /// Drops the `|---|` rule, and pipes at both ends. A row still streaming in may have fewer cells.
    static func tableRows(_ lines: [String]) -> [[String]] {
        let rows = lines
            .filter { $0.wholeMatch(of: /\|?(\s*:?-+:?\s*\|)*\s*:?-+:?\s*\|?/) == nil }
            .map { line in
                var cells = line.split(separator: "|", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
                if cells.first == "" { cells.removeFirst() }
                if cells.last == "" { cells.removeLast() }
                return cells
            }
        let width = rows.map(\.count).max() ?? 0
        return rows.map { $0 + Array(repeating: "", count: width - $0.count) }
    }
}

private struct TableBlock: View {
    let rows: [[String]]
    let inline: (String) -> AttributedString
    @ScaledMetric(relativeTo: .subheadline) private var cellWidth = 220

    var body: some View {
        ScrollView(.horizontal) {
            Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 8) {
                ForEach(rows.indices, id: \.self) { row in
                    GridRow {
                        ForEach(rows[row].indices, id: \.self) { column in
                            cell(row, column)
                        }
                    }
                    if row == 0 && rows.count > 1 { Divider() }
                }
            }
            .padding(12)
        }
        .background(.fill.tertiary, in: .rect(cornerRadius: 10))
    }

    /// Wraps past `cellWidth`. Body cells read with their column name, since a screen reader meets them one by one.
    private func cell(_ row: Int, _ column: Int) -> some View {
        let value = inline(rows[row][column])
        let header = String(inline(rows[0][column]).characters)
        return Text(value)
            .font(row == 0 ? .subheadline.weight(.semibold) : .subheadline)
            .frame(maxWidth: cellWidth, alignment: .leading)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityLabel(row == 0 || header.isEmpty ? Text(value) : Text("\(header)：\(String(value.characters))", comment: "Table cell spoken by VoiceOver; placeholders are the column heading and cell content. Do not translate their values."))
            .accessibilityAddTraits(row == 0 ? .isHeader : [])
    }
}

#Preview {
    ScrollView {
        MarkdownView(text: "## 消失的第十三节车厢\n\n地铁末班车上，我数了数车厢，只有十二节。但我每天坐的都是十三节编组。\n\n> 今天，多出来的那节车厢里坐满了人，他们全都低着头，没有任何表情。\n>\n> 我壮着胆子走进去，发现每个座位上都拿着同一款手机，屏幕上显示着同一个倒计时：00:03:00。\n>\n> 三分钟后，列车到站，他们同时起身，整齐地走向车门。\n\n- 第一项\n- 第二项\n\n1. 有序一\n2. 有序二\n\n| 项目 | 结果 |\n|---|---|\n| 空腹血糖 | **6.4** |\n\n```\nlet a = 1\n```").padding()
    }
}
