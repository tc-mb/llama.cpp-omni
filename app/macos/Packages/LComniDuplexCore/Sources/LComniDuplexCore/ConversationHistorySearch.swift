import Foundation

/// Only timeline text is searchable. A recording, a tool call or a document update is not a message.
public enum ConversationHistorySearch {
    public static let schema = #"{"type":"object","properties":{"query":{"type":"string"},"minutesAgo":{"type":"number"},"lastMinutes":{"type":"number"},"startTime":{"type":"string","description":"本地日期或ISO时间"},"endTime":{"type":"string"},"role":{"type":"string","enum":["user","assistant","all"]},"scope":{"type":"string","enum":["current","previous","all"],"description":"当前、上一或全部对话"},"limit":{"type":"integer","minimum":1,"maximum":20}},"additionalProperties":false}"#

    enum Scope: String, Decodable { case current, previous, all }
    enum Role: String, Decodable { case user, assistant, all }
    private struct Arguments: Decodable {
        let query: String?
        let minutesAgo, lastMinutes: Double?
        let startTime, endTime: String?
        let scope: Scope?
        let role: Role?
        let limit: Int?
    }

    struct Invalid: LocalizedError {
        let errorDescription: String?
        init(_ message: String) { errorDescription = message }
    }

    private struct Filter {
        let query: String
        let scope: Scope
        let role: Role
        let limit: Int
        let target: Date?
        let start, end: Date?

        init(_ json: String, now: Date, zone: TimeZone) throws {
            let data = Data(json.utf8)
            let decoder = JSONDecoder()
            let aliases = ["minutes_ago": "minutesAgo", "last_minutes": "lastMinutes", "start_time": "startTime", "end_time": "endTime"]
            let allowed: Set<String> = ["query", "minutesAgo", "lastMinutes", "startTime", "endTime", "role", "scope", "limit"]
            guard let raw = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw Invalid("历史查询需要 JSON 对象。")
            }
            var fields: [String: Any] = [:]
            for (key, value) in raw {
                let name = aliases[key] ?? key
                guard allowed.contains(name), fields[name] == nil, !(value is NSNull) else { throw Invalid("历史查询参数无效或重复。") }
                fields[name] = value
            }
            guard let args = try? decoder.decode(Arguments.self, from: JSONSerialization.data(withJSONObject: fields)) else {
                throw Invalid("历史查询参数格式不正确。")
            }
            query = args.query?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            guard query.utf8.count <= 256 else { throw Invalid("关键词过长。") }
            role = args.role ?? .all
            limit = args.limit ?? 5
            guard (1...100).contains(limit) else { throw Invalid("条数应在 1 到 100 之间。") }
            let absolute = args.startTime != nil || args.endTime != nil
            let modes = [args.minutesAgo != nil, args.lastMinutes != nil, absolute].filter { $0 }.count
            guard modes <= 1 else { throw Invalid("只选一个时间条件。") }
            guard !query.isEmpty || modes == 1 || args.scope == .previous ||
                    (args.scope != .all && (args.role != nil || args.limit != nil || args.scope == .current)) else {
                throw Invalid("请提供关键词、时间、对话范围或说话人。")
            }
            scope = args.scope ?? (modes == 0 && !query.isEmpty && args.role == nil ? .all : .current)
            if let minutes = args.minutesAgo ?? args.lastMinutes {
                guard (0...5_256_000).contains(minutes), args.lastMinutes != 0 else { throw Invalid("分钟数无效。") }
                let point = now.addingTimeInterval(-60 * minutes)
                target = args.minutesAgo == nil ? nil : point
                start = target == nil ? point : point.addingTimeInterval(-30)
                end = target == nil ? nil : point.addingTimeInterval(30)
            } else {
                target = nil
                start = try args.startTime.map { try Self.parse($0, zone: zone) }
                end = try args.endTime.map { try Self.parse($0, zone: zone) }
                if let start, let end, start >= end { throw Invalid("开始时间须早于结束时间。") }
            }
        }

        private static func parse(_ value: String, zone: TimeZone) throws -> Date {
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.timeZone = zone
            formatter.isLenient = false
            for format in ["yyyy-MM-dd'T'HH:mm:ss.SSSXXXXX", "yyyy-MM-dd'T'HH:mm:ssXXXXX", "yyyy-MM-dd'T'HH:mmXXXXX",
                           "yyyy-MM-dd'T'HH:mm:ss", "yyyy-MM-dd'T'HH:mm", "yyyy-MM-dd"] {
                formatter.dateFormat = format
                if let date = formatter.date(from: value) { return date }
            }
            throw Invalid("请提供日期或 ISO 时间。")
        }
    }

    private struct Match: Encodable {
        let conversationID: UUID
        let conversationTitle: String?
        enum CodingKeys: String, CodingKey { case conversationTitle, date, role, excerpt, partial }
        let date: Date?
        let role: String
        let excerpt: String
        let partial: Bool
    }

    private struct Result: Encodable {
        let query: String
        let scope: String
        let targetTime: Date?
        let startTime: Date?
        let endTime: Date?
        var matches: [Match] = []
        var truncated = false
        var totalReturned = 0
        var skippedUndated = false
        let coverage = "仅含文字和已有转写，未转写语音不可查。"

        mutating func encode(zone: TimeZone) throws -> String {
            let iso = Date.ISO8601FormatStyle(timeZone: zone)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            encoder.dateEncodingStrategy = .custom { date, encoder in
                var container = encoder.singleValueContainer()
                try container.encode(iso.format(date))
            }
            // Drop entire lower-ranked rows, never let the adapter replace JSON with a partial preview.
            let ranked = matches
            matches = []
            var bytes = try encoder.encode(self).count + 2 // totalReturned can grow to three digits.
            for match in ranked {
                bytes += try encoder.encode(match).count + 1
                guard bytes <= 2048 else {
                    truncated = true
                    break
                }
                matches.append(match)
            }
            totalReturned = matches.count
            return String(decoding: try encoder.encode(self), as: UTF8.self)
        }
    }

    private static func message(_ entry: TimelineEntry) -> (role: String, date: Date?, text: String)? {
        switch entry {
        case .turnMessage(let message): return (message.role.rawValue, message.createdAt, message.text)
        case .liveEntry(let live):
            switch live.kind {
            case .model(let text, _): return ("assistant", live.createdAt, text)
            case .userSpeech(let text): return ("user", live.createdAt, text)
            case .userNote(let label, let text, _, _):
                return ("user_note", live.createdAt, [label, text].filter { !$0.isEmpty }.joined(separator: ": "))
            case .gap, .toolCall: return nil
            }
        case .modelSwitch, .liveSessionCard: return nil
        }
    }

    @concurrent
    public static func search(_ json: String, in store: ConversationTimelineStore, now: Date = .now,
                              zone: TimeZone = .current, excluding: UUID? = nil) async throws -> String {
        let filter = try Filter(json, now: now, zone: zone)
        guard let snapshot = await store.historySnapshot() else {
            throw Invalid("临时对话不读取历史。")
        }
        let current = snapshot.current
        let persistence = store.persistence
        let ordered = snapshot.summaries.filter { summary in
            switch filter.scope {
            case .current: summary.id == current
            case .previous: summary.id != current
            case .all: true
            }
        }.sorted { $0.updatedAt > $1.updatedAt }
        var result = Result(query: filter.query, scope: filter.scope.rawValue, targetTime: filter.target,
                            startTime: filter.start, endTime: filter.end)
        func precedes(_ a: Match, _ b: Match) -> Bool {
            guard let left = a.date else { return false }
            guard let right = b.date else { return true }
            if let target = filter.target {
                let l = abs(left.timeIntervalSince(target)), r = abs(right.timeIntervalSince(target))
                if l != r { return l < r }
            }
            return left > right
        }
        for summary in ordered {
            try Task.checkCancellation()
            guard let doc = snapshot.cached[summary.id] ?? persistence.loadDocument(id: summary.id) else { continue }
            var hasMessages = false
            for entry in doc.timeline.reversed() {
                try Task.checkCancellation()
                guard entry.id != excluding, let row = message(entry), !row.text.isEmpty else { continue }
                hasMessages = true
                let role: Role = row.role == "assistant" ? .assistant : .user
                guard filter.role == .all || filter.role == role else { continue }
                if let date = row.date {
                    if date > now { continue }
                    if let start = filter.start, date < start { continue }
                    if let end = filter.end, date >= end { continue }
                } else if filter.start != nil || filter.end != nil {
                    result.skippedUndated = true
                    continue
                }
                let text = row.text
                let start: String.Index
                if filter.query.isEmpty {
                    start = text.startIndex
                } else {
                    guard let range = text.range(of: filter.query, options: [.caseInsensitive, .widthInsensitive]) else { continue }
                    start = text.index(range.lowerBound, offsetBy: -60, limitedBy: text.startIndex) ?? text.startIndex
                }
                let end = text.index(start, offsetBy: 240, limitedBy: text.endIndex) ?? text.endIndex
                let snippet = String(text[start..<end]).components(separatedBy: .controlCharacters).joined(separator: " ")
                let excerpt = LiveInputEvent.truncateUTF8(snippet, maxBytes: 512, marker: "…")
                let match = Match(conversationID: doc.id, conversationTitle: filter.scope == .current ? nil : LiveInputEvent.truncateUTF8(doc.title, maxBytes: 96, marker: "…"),
                                  date: row.date, role: role == .user ? "用户" : "助手", excerpt: excerpt,
                                  partial: start != text.startIndex || end != text.endIndex || excerpt != snippet)
                let index = result.matches.firstIndex { precedes(match, $0) } ?? result.matches.count
                result.matches.insert(match, at: index)
                if result.matches.count > filter.limit {
                    result.matches.removeLast()
                    result.truncated = true
                }
            }
            if filter.scope == .previous && hasMessages { break }
        }
        try Task.checkCancellation()
        let sources = Set(result.matches.map(\.conversationID))
        guard await MainActor.run(body: {
            guard !(store.liveConversationID == nil ? store.isTemporary : store.liveSessionIsTemporary),
                  (store.liveConversationID ?? store.activeConversationID) == current else { return false }
            return sources.isSubset(of: store.allConversations.map(\.id))
        }) else { throw CancellationError() }
        return try result.encode(zone: zone)
    }
}
