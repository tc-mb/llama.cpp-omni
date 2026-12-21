import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
struct ConversationHistorySearchTests {
    private let now = Date(timeIntervalSince1970: 3_600)
    private let zone = TimeZone(secondsFromGMT: 8 * 3600)!

    private struct Output: Decodable {
        struct Row: Decodable {
            let date: String?
            let excerpt: String
            let partial: Bool
        }
        let matches: [Row]
        let truncated: Bool
        let skippedUndated: Bool
        let totalReturned: Int
    }

    private func search(_ json: String, _ store: ConversationTimelineStore, excluding: UUID? = nil) async throws -> Output {
        let response = try await ConversationHistorySearch.search(json, in: store, now: now, zone: zone, excluding: excluding)
        #expect(response.utf8.count <= LiveInputEvent.maxToolResponseUTF8Bytes)
        let result = try JSONDecoder().decode(Output.self, from: Data(response.utf8))
        #expect(result.matches.count == result.totalReturned)
        return result
    }

    private func message(_ text: String, ago seconds: Double) -> TimelineEntry {
        .turnMessage(.init(role: .assistant, modelID: "test", modelShortName: "test", text: text,
                           createdAt: now.addingTimeInterval(-seconds)))
    }

    @Test func pointRangeRoleAndLocalTimeAreDifferent() async throws {
        let store = ConversationTimelineStore()
        let trigger = UUID()
        let current = ConversationDocument(timeline: [
            message("outside", ago: 331), message("LES", ago: 320),
            .liveEntry(.init(elapsedSeconds: 1, kind: .userNote(label: "", text: "les", hasSnapshot: false),
                             createdAt: now.addingTimeInterval(-300))),
            message("near", ago: 284), message("latest", ago: 1),
            .liveEntry(.init(id: trigger, elapsedSeconds: 2, kind: .userNote(label: "", text: "question", hasSnapshot: false), createdAt: now))
        ])
        store.seedInMemoryDocuments([current, ConversationDocument(timeline: [message("other", ago: 300)])])
        let point = try await search(#"{"minutesAgo":5,"limit":2}"#, store)
        #expect(point.matches.map(\.excerpt) == ["les", "near"])
        #expect(point.truncated)
        let recent = try await search(#"{"lastMinutes":5,"role":"assistant"}"#, store)
        #expect(recent.matches.map(\.excerpt) == ["latest", "near"])
        let user = try await search(#"{"role":"user","limit":1}"#, store, excluding: trigger)
        #expect(user.matches.map(\.excerpt) == ["les"])
        let absolute = try await search(#"{"start_time":"1970-01-01T08:54:40","end_time":"1970-01-01T00:55:00Z","query":"les"}"#, store)
        #expect(absolute.matches.map(\.excerpt) == ["LES"])
    }

    @Test func scopesFollowLiveOwnerNotSidebarAndNeverExposeTemporaryHistory() async throws {
        let store = ConversationTimelineStore()
        let live = ConversationDocument(timeline: [message("first", ago: 100)])
        let other = ConversationDocument(timeline: [message("second", ago: 50)])
        store.seedInMemoryDocuments([other, live])
        store.liveConversationID = live.id
        let current = try await search(#"{"scope":"current"}"#, store)
        #expect(current.matches.map(\.excerpt) == ["first"])
        let previous = try await search(#"{"scope":"previous"}"#, store)
        #expect(previous.matches.map(\.excerpt) == ["second"])
        let all = try await search(#"{"query":"S"}"#, store)
        #expect(all.matches.map(\.excerpt) == ["second", "first"])
        store.liveSessionIsTemporary = true
        await #expect(throws: ConversationHistorySearch.Invalid.self) { try await search(#"{"query":"first"}"#, store) }
    }

    @Test func transcriptUsesRecordingClockAndNeverDocumentUpdateTime() async throws {
        let store = ConversationTimelineStore()
        let session = UUID()
        let track = RecordingTrackIndex(microphoneSeconds: 10, modelSeconds: 0, microphoneActivity: [], microphoneAnchors: [
            .init(offset: 0, date: now.addingTimeInterval(-900)), .init(offset: 5, date: now.addingTimeInterval(-301))
        ])
        let recording = DualTrackRecordingRef(id: session, userTrackFilename: "mic", modelTrackFilename: "model",
                                              durationSeconds: 10, trackIndex: track)
        let doc = ConversationDocument(updatedAt: now, timeline: [
            .liveEntry(.init(elapsedSeconds: 0, kind: .userSpeech(text: "legacy"))), .liveSessionCard(recording)
        ], recordings: [recording])
        store.seedInMemoryDocuments([doc])
        store.applyUserTranscription(conversationID: doc.id, sessionID: session, segments: [
            .init(startSeconds: 1, endSeconds: 2, text: "before"), .init(startSeconds: 6, endSeconds: 7, text: "after")
        ])
        let point = try await search(#"{"minutes_ago":5,"role":"user"}"#, store)
        #expect(point.matches.map(\.excerpt) == ["after"])
        #expect(point.skippedUndated)
        let legacy = try await search(#"{"query":"legacy"}"#, store)
        #expect(legacy.matches.count == 1 && legacy.matches.first?.date == nil)
    }

    @Test("Invalid search queries cannot broaden scope", arguments: [
        #"{"minutesAgo":5,"minutes_ago":2}"#,
        "{}",
        #"{"scope":"all"}"#,
        #"{"minutes_ago":-1}"#,
        #"{"last_minutes":0}"#,
        #"{"minutes_ago":5,"last_minutes":5}"#,
        #"{"start_time":"yesterday"}"#,
        #"{"query":"test","minute_ago":5}"#,
        #"{"end_time":"2026-01-01","start_time":"2026-01-02"}"#,
    ])
    func invalidRequestsCannotBroadenSearch(_ json: String) async throws {
        let store = ConversationTimelineStore()
        await #expect(throws: ConversationHistorySearch.Invalid.self) { try await search(json, store) }
    }

    @Test func largeResultsKeepWholeRowsAndTruncateCleanly() async throws {
        let store = ConversationTimelineStore()
        let rows = (1...30).map { message(String(repeating: "长句", count: 250), ago: Double($0)) }
        store.seedInMemoryDocuments([ConversationDocument(timeline: rows)])
        let result = try await search(#"{"last_minutes":1,"limit":100}"#, store)
        #expect(result.truncated && !result.matches.isEmpty && result.matches.allSatisfy(\.partial))
    }
}
