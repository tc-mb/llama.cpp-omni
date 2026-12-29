import Foundation

enum MarkdownBlock: Sendable {
    case heading(level: Int, String)
    case paragraph(String)
    case item(marker: String, indent: Int, String)
    case quote(String)
    case code(language: String?, String)
    case table([[String]])

    private final class CachedBlocks: NSObject {
        let blocks: [MarkdownBlock]
        init(_ blocks: [MarkdownBlock]) { self.blocks = blocks }
    }

    private final class BlockCache: @unchecked Sendable {
        let cache: NSCache<NSString, CachedBlocks> = {
            let cache = NSCache<NSString, CachedBlocks>()
            cache.countLimit = 200
            return cache
        }()
    }

    private static let blockCache = BlockCache()

    static func cachedBlocks(for text: String) -> [MarkdownBlock] {
        let key = text as NSString
        if let hit = blockCache.cache.object(forKey: key) {
            return hit.blocks
        }
        let parsed = parse(text)
        blockCache.cache.setObject(CachedBlocks(parsed), forKey: key)
        return parsed
    }

    static func parse(_ text: String) -> [MarkdownBlock] {
        var blocks: [MarkdownBlock] = []
        var paragraph: [String] = []
        var code: [String]?
        var codeLanguage: String?
        var table: [String] = []

        func flush() {
            if !paragraph.isEmpty { blocks.append(.paragraph(paragraph.joined(separator: "\n"))) }
            if !table.isEmpty { blocks.append(.table(tableRows(table))) }
            paragraph = []
            table = []
        }

        for substring in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let raw = String(substring)
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("```") {
                flush()
                if let lines = code {
                    blocks.append(.code(language: codeLanguage, lines.joined(separator: "\n")))
                    code = nil
                    codeLanguage = nil
                } else {
                    let lang = line.dropFirst(3).trimmingCharacters(in: .whitespaces)
                    codeLanguage = lang.isEmpty ? nil : lang
                    code = []
                }
            } else if code != nil {
                code?.append(raw)
            } else if line.isEmpty {
                flush()
            } else if line.hasPrefix("|") {
                table.append(line)
            } else if let heading = line.prefixMatch(of: /^(#{1,6})\s+(.+)$/) {
                flush()
                blocks.append(.heading(level: heading.1.count, String(heading.2)))
            } else if let item = raw.prefixMatch(of: /^([ \t]*)(\d+\.|[-*])\s+(.+)$/) {
                flush()
                let indent = item.1.reduce(0) { $0 + ($1 == "\t" ? 2 : 1) } / 2
                let marker = item.2 == "-" || item.2 == "*" ? "•" : String(item.2)
                blocks.append(.item(marker: marker, indent: min(indent, 4), String(item.3)))
            } else if line.hasPrefix("> ") {
                flush()
                blocks.append(.quote(String(line.dropFirst(2))))
            } else {
                paragraph.append(line)
            }
        }
        if let code { blocks.append(.code(language: codeLanguage, code.joined(separator: "\n"))) }
        flush()
        return blocks
    }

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
