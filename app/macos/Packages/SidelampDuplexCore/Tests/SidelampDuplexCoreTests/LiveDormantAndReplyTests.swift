import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("Live Session Dormant Mode, Replies & Text Input", .timeLimit(.minutes(1)))
struct LiveDormantAndReplyTests {
    @Test("Mute preserves open audio reply (including in-flight mute race and draining promotion)")
    func mutePreservesOpenAudioReplyAndInFlightRace() async throws {
        let (store, runtime, _) = try await makeFiveTrackStore()
        try await store.startLiveSession()
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 1))

        // Open audio reply -> mute must keep driving it (`MutedReplyIsDriven`).
        runtime.emit(.decision(kind: .speak, text: "你好", kv: nil, metrics: nil, unitSeq: 1, epoch: 1, outputMode: .audio))
        #expect(store.activeReplyMode == .audio)
        store.setMicMuted(true)
        #expect(!store.micOn)
        #expect(store.live.releasedTurn == .startedSpeaking)
        #expect(store.activeReplyMode == .audio)

        // End of turn -> draining (only when !micOn || released != nil), then finishes on credit without playbackEnd.
        runtime.emit(.decision(kind: .listenWithTail, text: "！", kv: nil, metrics: nil, unitSeq: 2, epoch: 1, outputMode: .audio))
        #expect(store.live.releasedTurn == .draining)
        #expect(store.activeReplyMode == nil)

        // In-flight mute race while prior turn was draining: `.speak` arrives while muted -> arms `.startedSpeaking`.
        runtime.emit(.decision(kind: .speak, text: "补充", kv: nil, metrics: nil, unitSeq: 3, epoch: 1, outputMode: .audio))
        #expect(store.live.releasedTurn == .startedSpeaking)

        // In-flight mute race from `released == nil`: user unmutes, mute races before `.speak` returns.
        store.setMicMuted(false)
        #expect(store.live.releasedTurn == nil)
        store.live.activeReplyMode = nil
        store.setMicMuted(true)
        #expect(store.live.releasedTurn == nil)
        runtime.emit(.decision(kind: .speak, text: "继续", kv: nil, metrics: nil, unitSeq: 4, epoch: 1, outputMode: .audio))
        #expect(store.live.releasedTurn == .startedSpeaking)

        // Next 1 Hz tick drives a silent continuation unit when credit is available.
        runtime.emit(.inputCredit(nextUnitSeq: 5, prefetch: false, epoch: 1))
        #expect(runtime.pushedUnits.isEmpty)
        store.advanceElapsedSecond()
        #expect(await waitUntil { runtime.pushedUnits.count == 1 })
        #expect(runtime.pushedUnits[0].options.outputMode == .audio)

        await store.endLiveSession()
    }

    @Test("Overlap supplies one playback boundary to actual microphone input in the new epoch only")
    func overlapBoundaryIsNotAUserMessage() async throws {
        let (store, runtime, media) = try await makeFiveTrackStore()
        try await store.startLiveSession()
        try await store.interruptResponse(reason: .autoBargeInOverlap)
        #expect(runtime.pushedEvents.isEmpty && runtime.pushedUnits.isEmpty)
        #expect(!store.live.isInterrupting)
        for seq in UInt64(1)...2 {
            runtime.emit(.inputCredit(nextUnitSeq: seq, prefetch: false, epoch: runtime.epoch))
            media.simulateCapturedAudioUnit(Data(repeating: 1, count: 32_000))
            try await store.live.inputTask?.value
        }
        let events = runtime.pushedEvents.filter { $0.kind == .hostEvent }
        #expect(events.count == 1)
        #expect(events.first?.expectedEpoch == runtime.epoch)
        #expect(runtime.pushedUnits.count == 2 && store.transcript.isEmpty)
        try await store.interruptResponse(reason: .autoBargeInOverlap)
        try await store.interruptResponse()
        #expect(store.live.pendingBargeInEpoch == nil)
        await store.endLiveSession()
    }

    @Test("Recording timestamps exclude text-only lead-in")
    func recordingClockStartsAtCapture() async throws {
        let (store, runtime, _) = try await makeFiveTrackStore()
        try await store.startLiveSession(startMuted: true)
        for _ in 0..<12 { store.advanceElapsedSecond() }
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 1))
        try await store.submitUnifiedMessage(text: "before audio")
        let note = try #require(store.transcript.first)
        #expect(note.startSeconds == nil && note.elapsedSeconds == 12)
        store.setMicMuted(false)
        store.advanceElapsedSecond()
        runtime.emit(.decision(kind: .listenWithTail, text: "reply", kv: nil, metrics: nil, unitSeq: 1, epoch: 1))
        #expect(store.transcript.last?.startSeconds == 1)
        #expect(store.transcript.last?.outputMode == .audio)
        await store.endLiveSession()
    }

    @Test func historySkipsTheTypedQuestionThatTriggeredTheCall() async throws {
        let (store, runtime, _) = try await makeFiveTrackStore()
        try await store.startLiveSession(startMuted: true)
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 1))
        try await store.submitUnifiedMessage(text: "我刚才说了什么？")
        let session = try #require(runtime.sessionID)
        let invocation = LocalToolInvocation(
            envelope: .init(sessionID: session, epoch: 1, originUnit: 1, source: "live_runtime"),
            name: "search_history", argumentsJSON: #"{"role":"user","limit":1}"#
        )
        let result = try await store.searchHistory(for: invocation)
        #expect(result.contains(#""totalReturned":0"#))
        await store.endLiveSession()
    }

    @Test("Muted text-only reply uses rapid credit advance, WaitBudget >= 3, timestamp anchor, and post-accept ackText")
    func mutedTextReplyWaitBudgetAndPostAcceptAck() async throws {
        let (store, runtime, _) = try await makeFiveTrackStore()
        try await store.startLiveSession(startMuted: true)
        #expect(store.isDormant)
        // Enforce floor of >= 3 even if caller sets a smaller budget.
        store.live.postEventWaitBudget = 1
        #expect(store.live.effectivePostEventWaitBudget == 3)

        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 1))
        try await store.submitUnifiedMessage(text: "hello")
        #expect(runtime.pushedUnits.count == 1)
        #expect(runtime.pushedUnits[0].options.outputMode == .text)
        #expect(runtime.pushedUnits[0].options.skipStartupForceListen == true)
        // Dormant wake packed timestampAnchor before userText.
        #expect(runtime.pushedEvents.map(\.kind) == [.timestampAnchor, .userText])
        #expect(runtime.pushedEvents[1].payload == "hello")
        #expect(store.live.releasedTurn == .waiting(3))

        // Rapid credit-driven advance WITHOUT calling advanceElapsedSecond()!
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1))
        for seq in UInt64(2)...4 {
            runtime.emit(.inputCredit(nextUnitSeq: seq, prefetch: false, epoch: 1))
            try await store.live.inputTask?.value
            runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: seq, epoch: 1))
        }
        #expect(runtime.pushedUnits.count == 4) // 1 explicit + 3 WaitBudget silent units
        // Budget exhausted -> next credit returns to dormant without pushing another unit.
        runtime.emit(.inputCredit(nextUnitSeq: 5, prefetch: false, epoch: 1))
        try await store.live.inputTask?.value
        #expect(runtime.pushedUnits.count == 4)
        #expect(store.isDormant)
        #expect(store.nextCreditSeq == 5)

        // Second dormant wake emits a fresh timestamp anchor, transitions to `.writing`, and acks text ONLY after append.
        var transcriptCountAtAck: Int?
        runtime.onAckText = { _, _ in
            transcriptCountAtAck = store.transcript.filter {
                if case .model = $0.kind { return true }
                return false
            }.count
        }
        try await store.submitUnifiedMessage(text: "second")
        #expect(runtime.pushedUnits.count == 5)
        #expect(runtime.pushedEvents.filter { $0.kind == .timestampAnchor }.count == 2)

        runtime.emit(.decision(kind: .speak, text: "Part1 ", kv: nil, metrics: nil, unitSeq: 5, epoch: 1, outputMode: .text))
        #expect(store.isWriting)
        #expect(store.turnState == .writing)
        #expect(runtime.textAcks.isEmpty)

        runtime.emit(.decision(kind: .listenWithTail, text: "Part2", kv: nil, metrics: nil, unitSeq: 6, epoch: 1, outputMode: .text))
        #expect(await waitUntil { runtime.textAcks.count == 1 })
        #expect(transcriptCountAtAck == 1)
        #expect(runtime.textAcks[0].unitSeq == 6)
        #expect(store.isDormant)
        let modelText = store.transcript.compactMap { entry -> String? in
            if case .model(let text, _) = entry.kind { return text }
            return nil
        }.joined()
        #expect(modelText == "Part1 Part2")
        let reply = try #require(store.transcript.last)
        #expect(reply.outputMode == .text)
        let restored = try JSONDecoder().decode(LiveTranscriptEntry.self, from: JSONEncoder().encode(reply))
        #expect(restored.outputMode == .text)

        await store.endLiveSession()
    }

    @Test("Another app holding the microphone blocks voice but not typed questions, before or during a text session")
    func audioContentionLeavesTypedInputAvailable() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoReady = false
        let (store, _, media) = try await makeFiveTrackStore(runtime: runtime)
        store.handleAudioContentionChanged(active: true, sourceName: "Zoom")
        #expect(store.canSubmitUnifiedComposer)
        await #expect(throws: StoreActionRejection.self) { try await store.startLiveSession(startMuted: false) }

        try await store.submitUnifiedMessage(text: "会议前问一句")
        let sessionID = try #require(runtime.sessionID)
        runtime.emit(.sessionReady(sessionID: sessionID, kv: nil, helperFootprintBytes: nil, epoch: 1))
        #expect(store.lifecycle == .active)
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 1))
        try await store.live.inputTask?.value
        #expect(runtime.pushedEvents.last?.payload == "会议前问一句")
        #expect(media.startAudioCaptureCount == 0)

        // The microphone stays off while contended; typed follow-ups still go through.
        store.setMicMuted(false)
        #expect(!store.micOn)
        store.handleAudioContentionChanged(active: false)
        store.handleAudioContentionChanged(active: true, sourceName: "Zoom")
        #expect(store.lifecycle == .active)
        await store.endLiveSession()

        // A session that opened the microphone still hard-pauses.
        store.handleAudioContentionChanged(active: false)
        runtime.autoReady = true
        try await store.startLiveSession(startMuted: false)
        store.handleAudioContentionChanged(active: true, sourceName: "Zoom")
        #expect(await waitUntil { store.lifecycle == .paused })
        await store.endLiveSession()
    }

    @Test("Cold-start PendingFirstRequest starts muted without mic capture, survives resetPipeline, and drops on brake")
    func coldStartPendingFirstRequestNoMicAndBrakeDrop() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoReady = false
        let (store, _, media) = try await makeFiveTrackStore(runtime: runtime)

        let registry = LocalToolRegistry()
        registry.register(LocalToolDescriptor(name: "ping", description: "Ping.", parametersJSONSchema: #"{"type":"object"}"#)) { _ in
            .succeeded()
        }
        store.attachToolRegistry(registry)

        try await store.submitUnifiedMessage(text: "cold hi")
        #expect(store.lifecycle == .connecting)
        #expect(store.hasPendingFirstRequest)
        #expect(media.startAudioCaptureCount == 0)
        #expect(runtime.startRequests.first?.toolsJSON.contains("\"ping\"") == true)
        #expect(runtime.startRequests.first?.dateAnchor.count == 10)

        // Resetting pipeline must NOT erase the separate 1-slot PendingFirstRequest.
        store.live.resetPipeline(epoch: 0)
        #expect(store.hasPendingFirstRequest)

        let sessionID = try #require(runtime.sessionID)
        runtime.emit(.sessionReady(sessionID: sessionID, kv: nil, helperFootprintBytes: nil, epoch: 1))
        #expect(media.startAudioCaptureCount == 0) // Never requested mic TCC!
        #expect(!store.micOn)
        #expect(!store.hasPendingFirstRequest)

        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 1))
        try await store.live.inputTask?.value
        #expect(runtime.pushedUnits.count == 1)
        #expect(runtime.pushedUnits[0].options.skipStartupForceListen == true)
        #expect(runtime.pushedEvents.last?.payload == "cold hi")

        // Explicit unmute lazily opens mic capture.
        store.setMicMuted(false)
        #expect(media.startAudioCaptureCount == 1)
        #expect(store.micOn)
        await store.endLiveSession()

        // Brake during `.connecting` drops `PendingFirstRequest`.
        try await store.submitUnifiedMessage(text: "blocked")
        #expect(store.hasPendingFirstRequest)
        await store.handleScreenLocked()
        #expect(!store.hasPendingFirstRequest)
        let sid2 = try #require(runtime.sessionID)
        runtime.emit(.sessionReady(sessionID: sid2, kv: nil, helperFootprintBytes: nil, epoch: 1))
        #expect(await waitUntil { store.lifecycle == .paused })
        #expect(runtime.pushedUnits.count == 1)
    }

    @Test("LiveInputEvent.cappedPayload truncates user text with UTF-8 boundary safety and wraps oversized tool JSON")
    func inputEventCapping() throws {
        let longText = String(repeating: "你", count: 1000) // 3000 UTF-8 bytes
        let capped = LiveInputEvent(kind: .userText, payload: longText).cappedPayload()
        #expect(capped.utf8.count <= LiveInputEvent.maxUserTextUTF8Bytes)
        #expect(capped.hasSuffix(LiveInputEvent.truncationMarker))

        let bigJSON = #"{"data":""# + String(repeating: "a", count: 5000) + #""}"#
        let cappedTool = LiveInputEvent(kind: .toolResponse, payload: bigJSON, callID: "c1").cappedPayload()
        #expect(cappedTool.utf8.count <= LiveInputEvent.maxToolResponseUTF8Bytes)
        let parsed = try JSONSerialization.jsonObject(with: Data(cappedTool.utf8)) as? [String: Any]
        #expect(parsed?["status"] as? String == "truncated")
        #expect(parsed?["truncated"] as? Bool == true)

        // Heavy JSON escaping (quotes & backslashes) must still stay strictly within maxToolResponseUTF8Bytes.
        let escapedHeavy = String(repeating: "\"\\\n", count: 2000)
        let cappedEscaped = LiveInputEvent(kind: .toolResponse, payload: escapedHeavy, callID: "c2").cappedPayload()
        #expect(cappedEscaped.utf8.count <= LiveInputEvent.maxToolResponseUTF8Bytes)
        let parsedEscaped = try JSONSerialization.jsonObject(with: Data(cappedEscaped.utf8)) as? [String: Any]
        #expect(parsedEscaped?["status"] as? String == "truncated")
    }

    @Test("Failed performInterrupt does not invoke beforeResumePush or append ghost userNote")
    func failedInterruptDoesNotAppendGhostUserNote() async throws {
        struct InterruptBoom: Error {}
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        try await store.startLiveSession(startMuted: true)
        runtime.emit(.decision(kind: .speak, text: "talking", kv: nil, metrics: nil, unitSeq: 1, epoch: 1, outputMode: .text))
        #expect(store.activeReplyMode == .text)

        runtime.deferInterrupt = { throw InterruptBoom() }
        await #expect(throws: InterruptBoom.self) {
            try await store.submitUnifiedMessage(text: "ghost")
        }
        let hasGhost = store.transcript.contains {
            if case .userNote(_, let text, _, _) = $0.kind { return text == "ghost" }
            return false
        }
        #expect(!hasGhost)
        #expect(store.live.pendingDirectUnit == nil)
        runtime.deferInterrupt = nil
        await store.endLiveSession()
    }

    @Test("PTT is uniformly exempt from startup force_listen and unmute/PTT from dormant emits timestampAnchor")
    func pttExemptAndDormantWakeAnchor() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, media) = try await makeFiveTrackStore(runtime: runtime)
        try await store.startLiveSession(startMuted: true)

        // PTT from dormant: emits `[时间锚点]` and sets `skipStartupForceListen == true`.
        try store.beginPushToTalk()
        #expect(store.live.wasDormantSinceLastPush)
        media.simulateCapturedAudioUnit(Data(repeating: 0x05, count: 32_000))
        try await store.live.inputTask?.value
        #expect(runtime.pushedUnits.count == 1)
        #expect(runtime.pushedUnits[0].options.skipStartupForceListen == true)
        #expect(runtime.pushedEvents.filter { $0.kind == .timestampAnchor }.count == 1)
        // Second PTT unit while still held is also exempt.
        runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: false, epoch: 1))
        media.simulateCapturedAudioUnit(Data(repeating: 0x06, count: 32_000))
        try await store.live.inputTask?.value
        #expect(runtime.pushedUnits[1].options.skipStartupForceListen == true)
        store.cancelPushToTalk()

        // Continuous open-mic unmute from dormant: wake unit emits anchor and skips; next unit consumes startup_mic_units_seen.
        #expect(store.live.wasDormantSinceLastPush)
        store.setMicMuted(false)
        #expect(store.live.wasDormantSinceLastPush)
        runtime.emit(.inputCredit(nextUnitSeq: 3, prefetch: false, epoch: 1))
        media.simulateCapturedAudioUnit(Data(repeating: 0x07, count: 32_000))
        try await store.live.inputTask?.value
        #expect(runtime.pushedEvents.filter { $0.kind == .timestampAnchor }.count == 2)
        #expect(runtime.pushedUnits[2].options.skipStartupForceListen == true)

        runtime.emit(.inputCredit(nextUnitSeq: 4, prefetch: false, epoch: 1))
        media.simulateCapturedAudioUnit(Data(repeating: 0x08, count: 32_000))
        try await store.live.inputTask?.value
        #expect(runtime.pushedUnits[3].options.skipStartupForceListen == false)
        await store.endLiveSession()
    }

    @Test("submitUnifiedMessage returns after unit 1 even when rapid text continuation stalls on unit 2")
    func submitReturnsAfterSingleUnitPush() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        try await store.startLiveSession(startMuted: true)

        var unit2Gate: CheckedContinuation<Void, Never>?
        runtime.deferPush = { seq in
            if seq == 1 {
                runtime.emit(.decision(kind: .speak, text: "part1", kv: nil, metrics: nil, unitSeq: 1, epoch: 1, outputMode: .text))
                runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: false, epoch: 1))
            } else if seq == 2 {
                await withCheckedContinuation { unit2Gate = $0 }
            }
        }

        // Must return once unit 1 finishes, NOT deadlock waiting for unit 2's rapid-text continuation!
        try await store.submitUnifiedMessage(text: "hello")
        #expect(runtime.pushedUnits.count >= 1)
        #expect(await waitUntil { unit2Gate != nil })

        // Preempting while unit 2 is still running succeeds once unit 2 releases.
        runtime.deferPush = nil
        let preemptTask = Task { try await store.submitUnifiedMessage(text: "interrupt now") }
        await Task.yield()
        unit2Gate?.resume()
        unit2Gate = nil
        try await preemptTask.value
        #expect(runtime.interruptCount == 1)
        await store.endLiveSession()
    }

    @Test("Direct user text over 2048 UTF-8 bytes is explicitly rejected with textTooLong")
    func directTextRejectsOver2048Bytes() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        try await store.startLiveSession(startMuted: true)

        let exact = String(repeating: "a", count: LiveInputEvent.maxUserTextUTF8Bytes)
        try await store.submitUnifiedMessage(text: exact)
        #expect(runtime.pushedEvents.last?.payload.utf8.count == LiveInputEvent.maxUserTextUTF8Bytes)

        let tooLong = String(repeating: "a", count: LiveInputEvent.maxUserTextUTF8Bytes + 1)
        await #expect(throws: StoreActionRejection.textTooLong(maxBytes: LiveInputEvent.maxUserTextUTF8Bytes)) {
            try await store.submitUnifiedMessage(text: tooLong)
        }
        await store.endLiveSession()
    }

    @Test("beginSystemPause preserves pendingTextAcks and drains them before runtime.suspend()")
    func pauseDrainsPendingTextAcksBeforeSuspend() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        try await store.startLiveSession(startMuted: true)

        runtime.emit(.decision(kind: .speak, text: "done", kv: nil, metrics: nil, unitSeq: 1, epoch: 1, outputMode: .text))
        runtime.emit(.decision(kind: .listenWithTail, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1, outputMode: .text))
        // Immediately pause synchronously (before `textAckTask` gets a turn to run).
        var acksAtSuspend = -1
        runtime.onAckText = { _, _ in
            if runtime.suspendCount == 0 { acksAtSuspend = runtime.textAcks.count + 1 }
        }
        await store.pauseForSystemReason(.userPaused)
        #expect(await waitUntil { runtime.suspendCount == 1 })
        #expect(runtime.textAcks.contains(where: { $0.unitSeq == 1 && $0.epoch == 1 }))
        #expect(acksAtSuspend >= 1)
        await store.endLiveSession()
    }
}
