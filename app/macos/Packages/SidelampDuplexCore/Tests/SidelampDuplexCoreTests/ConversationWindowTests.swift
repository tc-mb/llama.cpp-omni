import Foundation
import Testing
@testable import SidelampDuplexCore

/// 正在想… and the visible conversation-active window (`live-session.md` §1, turn table).
@MainActor
@Suite("Thinking state and conversation-active window")
struct ConversationWindowTests {
    /// One utterance: voice above threshold, then enough quiet samples to outlast the speech hold.
    private func speakOnce(_ media: FakeMediaHost) {
        media.emitWave(you: 0.4)
        for _ in 0..<8 { media.emitWave(you: 0) }
    }

    @Test("Focused call: finishing a sentence shows 正在想… until the model speaks, despite per-unit listen decisions")
    func testThinkingUntilModelSpeaks() async throws {
        let (store, runtime, media) = try await makeLoadedStore()
        try await store.startLiveSession()
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil))
        #expect(store.turnState == .listening)

        media.emitWave(you: 0.4)
        #expect(store.turnState == .userSpeaking)
        for _ in 0..<8 { media.emitWave(you: 0) }
        #expect(store.turnState == .thinking)
        #expect(RuntimeCopy.turnStatus(store.turnState) == "正在想…")

        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil))
        #expect(store.turnState == .thinking)

        runtime.emit(.decision(kind: .speak, text: "好的。", kv: nil, metrics: nil))
        #expect(store.turnState == .responding)
        #expect(store.isConversationActive)
    }

    @Test("正在想… quietly returns to 聆听中 after the timeout when the model never speaks")
    func testThinkingTimesOut() async throws {
        let (store, _, media) = try await makeLoadedStore()
        store.live.thinkingTimeoutSeconds = 3
        try await store.startLiveSession()
        speakOnce(media)
        #expect(store.turnState == .thinking)
        store.advanceElapsedSecond()
        store.advanceElapsedSecond()
        #expect(store.turnState == .thinking)
        store.advanceElapsedSecond()
        #expect(store.turnState == .listening)
    }

    @Test("Ambient: speech outside the window stays 聆听中; after the model speaks, follow-ups show 正在想… until the window lapses")
    func testAmbientWindowGatesThinking() async throws {
        let (store, runtime, media) = try await makeLoadedStore()
        store.live.conversationActiveWindowSeconds = 5
        store.live.thinkingTimeoutSeconds = 3
        try await store.startAmbientListeningSession()
        #expect(!store.isConversationActive)

        speakOnce(media)
        #expect(store.turnState == .listening)

        runtime.emit(.decision(kind: .speak, text: "在的。", kv: nil, metrics: nil))
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil))
        #expect(store.isConversationActive)
        speakOnce(media)
        #expect(store.turnState == .thinking)

        for _ in 0..<5 { store.advanceElapsedSecond() }
        #expect(!store.isConversationActive)
        #expect(store.turnState == .listening)
        speakOnce(media)
        #expect(store.turnState == .listening)
    }

    @Test("A user follow-up inside the window keeps it open")
    func testFollowUpRefreshesWindow() async throws {
        let (store, runtime, media) = try await makeLoadedStore()
        store.live.conversationActiveWindowSeconds = 4
        try await store.startAmbientListeningSession()
        runtime.emit(.decision(kind: .speak, text: "在的。", kv: nil, metrics: nil))
        for _ in 0..<3 { store.advanceElapsedSecond() }
        media.emitWave(you: 0.4)
        for _ in 0..<3 { store.advanceElapsedSecond() }
        #expect(store.isConversationActive)
    }

    @Test("Push-to-listen release ends the user's turn into 正在想…; pausing clears the window")
    func testReleaseAndPause() async throws {
        let (store, runtime, media) = try await makeLoadedStore()
        try await store.startLiveSession()
        media.emitWave(you: 0.4)
        #expect(store.turnState == .userSpeaking)
        store.setMicMuted(true)
        #expect(store.turnState == .thinking)

        store.setMicMuted(false)
        runtime.emit(.decision(kind: .speak, text: "嗯。", kv: nil, metrics: nil))
        #expect(store.isConversationActive)
        await store.pauseForSystemReason(.userPaused)
        #expect(!store.isConversationActive)
        #expect(store.turnState == .paused)
    }

    @Test("Universal Push-to-Talk release in ambient mode enters 正在想… even outside the conversation window")
    func testUniversalPushToTalkReleaseEntersThinking() async throws {
        let (store, _, media) = try await makeLoadedStore()
        try await store.startAmbientListeningSession()
        #expect(!store.isConversationActive)

        try store.beginPushToTalk()
        media.emitWave(you: 0.4)
        #expect(store.turnState == .userSpeaking)
        store.endPushToTalk()
        #expect(store.turnState == .thinking)
    }

    @Test("持续倾听 captures even when calls are preset to 按住说话, and the preset survives for the next call")
    func testAmbientIgnoresPushToListenPreset() async throws {
        let (store, _, media) = try await makeLoadedStore()
        store.setPushToListen(true)
        try await store.startAmbientListeningSession()
        #expect(store.micOn)
        #expect(!store.live.usesPushToListen)
        #expect(media.startAudioCaptureCount == 1)

        // Toggling the call preset mid-ambient changes nothing about capture.
        store.setPushToListen(false)
        store.setPushToListen(true)
        #expect(store.micOn)

        await store.endLiveSession()
        #expect(store.live.usesPushToListen)
        try await store.startLiveSession()
        #expect(!store.micOn)
    }

    @Test("Interrupting mid-conversation keeps the ambient 对话中 window open")
    func testInterruptKeepsConversationWindowOpen() async throws {
        let (store, runtime, _) = try await makeLoadedStore()
        store.live.conversationActiveWindowSeconds = 10
        try await store.startAmbientListeningSession()
        runtime.emit(.decision(kind: .speak, text: "先给你讲第一步。", kv: nil, metrics: nil))
        #expect(store.isConversationActive)

        runtime.emit(.interrupted(newEpoch: 2))
        #expect(store.isConversationActive)
        #expect(store.turnState == .listening)
    }
}
