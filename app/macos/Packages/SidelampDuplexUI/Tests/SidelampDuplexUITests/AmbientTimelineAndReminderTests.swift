import Foundation
import SidelampDuplexCore
@testable import SidelampDuplexUI
import Testing

@Suite("Ambient Timeline and Reminder Tests")
struct AmbientTimelineAndReminderTests {
    private static func makeDate(year: Int, month: Int, day: Int, hour: Int, minute: Int, calendar: Calendar) -> Date {
        let components = DateComponents(year: year, month: month, day: day, hour: hour, minute: minute)
        return calendar.date(from: components)!
    }

    @Test("Time-of-day rhythm dividers map 4 warm periods and stay off outside Ambient Stream")
    func timeOfDayRhythmDividers() {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(secondsFromGMT: 8 * 3600)!
        let now = Self.makeDate(year: 2026, month: 12, day: 11, hour: 21, minute: 0, calendar: calendar)

        let msgYesterdayAfternoon = TurnMessage(
            role: .user, modelID: "omni", modelShortName: "MiniCPM-o", text: "昨天下午",
            createdAt: Self.makeDate(year: 2026, month: 12, day: 10, hour: 15, minute: 10, calendar: calendar)
        )
        let msgMorning1 = TurnMessage(
            role: .user, modelID: "omni", modelShortName: "MiniCPM-o", text: "早安",
            createdAt: Self.makeDate(year: 2026, month: 12, day: 11, hour: 9, minute: 5, calendar: calendar)
        )
        let msgMorning2 = TurnMessage(
            role: .assistant, modelID: "omni", modelShortName: "MiniCPM-o", text: "早安回复",
            createdAt: Self.makeDate(year: 2026, month: 12, day: 11, hour: 9, minute: 30, calendar: calendar)
        )
        let msgNoon = TurnMessage(
            role: .user, modelID: "omni", modelShortName: "MiniCPM-o", text: "中午好",
            createdAt: Self.makeDate(year: 2026, month: 12, day: 11, hour: 12, minute: 15, calendar: calendar)
        )
        let undatedLive = LiveTranscriptEntry(elapsedSeconds: 5, kind: .userSpeech(text: "无日期"), createdAt: nil)
        let msgEvening = TurnMessage(
            role: .user, modelID: "omni", modelShortName: "MiniCPM-o", text: "晚间复盘",
            createdAt: Self.makeDate(year: 2026, month: 12, day: 11, hour: 20, minute: 40, calendar: calendar)
        )

        let timeline: [TimelineEntry] = [
            .turnMessage(msgYesterdayAfternoon),
            .turnMessage(msgMorning1),
            .turnMessage(msgMorning2),
            .turnMessage(msgNoon),
            .liveEntry(undatedLive),
            .turnMessage(msgEvening),
        ]

        let ambientDividers = AmbientRhythmTimelineBuilder.dividers(
            for: timeline,
            isAmbientStream: true,
            now: now,
            calendar: calendar
        )
        #expect(ambientDividers[msgYesterdayAfternoon.id] == AmbientRhythmDividerModel(label: "昨天 · 下午", timeTick: "15:10"))
        #expect(ambientDividers[msgMorning1.id] == AmbientRhythmDividerModel(label: "上午", timeTick: "09:05"))
        #expect(ambientDividers[msgMorning2.id] == nil)
        #expect(ambientDividers[msgNoon.id] == AmbientRhythmDividerModel(label: "中午", timeTick: "12:15"))
        #expect(ambientDividers[undatedLive.id] == nil)
        #expect(ambientDividers[msgEvening.id] == AmbientRhythmDividerModel(label: "晚间", timeTick: "20:40"))

        let topicDividers = AmbientRhythmTimelineBuilder.dividers(
            for: timeline,
            isAmbientStream: false,
            now: now,
            calendar: calendar
        )
        #expect(topicDividers.isEmpty)
    }

    @Test("Inline reminder filter strictly enforces I5 temp chat isolation and urgency ordering")
    func reminderFilteringAndI5Isolation() {
        let ambientID = UUID()
        let topicID = UUID()
        let now = Date(timeIntervalSince1970: 1_765_440_000)

        let pendingAmbient = ReminderItem(
            title: "下午看构建",
            tier: .shortContextual,
            fireAt: now.addingTimeInterval(1800),
            status: .pending,
            conversationID: ambientID,
            conversationIsAmbientStream: true
        )
        let triggeredAmbient = ReminderItem(
            title: "吃药",
            tier: .durableRecurring,
            fireAt: now.addingTimeInterval(-60),
            status: .triggered,
            conversationID: ambientID,
            conversationIsAmbientStream: true
        )
        let topicReminder = ReminderItem(
            title: "回复评审意见",
            tier: .shortContextual,
            fireAt: now.addingTimeInterval(600),
            status: .pending,
            conversationID: topicID,
            conversationIsAmbientStream: false
        )
        let completedAmbient = ReminderItem(
            title: "已完成项",
            tier: .shortContextual,
            fireAt: now.addingTimeInterval(-300),
            status: .completed,
            conversationID: ambientID,
            conversationIsAmbientStream: true
        )

        let all = [pendingAmbient, triggeredAmbient, topicReminder, completedAmbient]

        // I5: temporary chat must NEVER surface reminders.
        let tempFiltered = AmbientReminderFilter.activeLinkedReminders(
            from: all,
            activeConversationID: ambientID,
            ambientStreamID: ambientID,
            isViewingAmbientStream: false,
            isTemporary: true
        )
        #expect(tempFiltered.isEmpty)

        // Ambient stream gets triggered ahead of pending, excluding topic & completed items.
        let ambientFiltered = AmbientReminderFilter.activeLinkedReminders(
            from: all,
            activeConversationID: ambientID,
            ambientStreamID: ambientID,
            isViewingAmbientStream: true,
            isTemporary: false
        )
        #expect(ambientFiltered.map(\.id) == [triggeredAmbient.id, pendingAmbient.id])

        // Topic chat gets only its own active reminder.
        let topicFiltered = AmbientReminderFilter.activeLinkedReminders(
            from: all,
            activeConversationID: topicID,
            ambientStreamID: ambientID,
            isViewingAmbientStream: false,
            isTemporary: false
        )
        #expect(topicFiltered.map(\.id) == [topicReminder.id])
    }

    @MainActor
    @Test("Microphone activity rows stay in their session and yield to transcription")
    func microphoneRowsStayInTheirSessionAndYieldToTranscription() {
        let index = RecordingTrackIndex(microphoneSeconds: 12, modelSeconds: 12, microphoneActivity: [1.1..<2.2, 8..<9])
        let id = UUID()
        func ref(_ state: SessionTranscriptionState) -> DualTrackRecordingRef {
            DualTrackRecordingRef(id: id, userTrackFilename: "u", modelTrackFilename: "m", durationSeconds: 12,
                                  trackIndex: index, transcriptionState: state)
        }
        let reply = TimelineEntry.liveEntry(.init(elapsedSeconds: 4, kind: .model(text: "OK", interrupted: false),
                                                  sessionID: id, startSeconds: 4))
        let other = TimelineEntry.liveEntry(.init(elapsedSeconds: 10, kind: .userSpeech(text: "Hi"),
                                                  sessionID: UUID(), startSeconds: 10))
        let chat = [reply, other, TimelineEntry.liveSessionCard(ref(.idle))]
        let rows = LiveConversationTimeline.microphoneRows(in: chat, recordings: [id: ref(.idle)])
        #expect(rows[reply.id] == [1.1..<2.2])
        #expect(rows[id] == [8..<9] && rows[other.id] == nil)
        #expect(LiveConversationTimeline.microphoneRows(in: chat, recordings: [id: ref(.completed)]).isEmpty)
    }

    @MainActor
    @Test("Replay card follows its own last reply in chat order only")
    func replayCardFollowsItsOwnLastReplyInChatOnly() {
        let ref = DualTrackRecordingRef(userTrackFilename: "u", modelTrackFilename: "m", durationSeconds: 10)
        let card = TimelineEntry.liveSessionCard(ref)
        let reply = TimelineEntry.liveEntry(.init(elapsedSeconds: 4, kind: .model(text: "OK", interrupted: false), sessionID: ref.id))
        let next = TimelineEntry.liveEntry(.init(elapsedSeconds: 1, kind: .userSpeech(text: "Next"), sessionID: UUID()))
        #expect(LiveConversationTimeline.chatOrder([card, reply, next]) == [reply, card, next])
        #expect(LiveConversationTimeline.chatOrder([card, next]) == [card, next])
    }
}
