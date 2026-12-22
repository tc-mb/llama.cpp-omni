import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("Live Session Tool Closure & Preemption Races", .timeLimit(.minutes(1)))
struct LiveToolClosureAndPreemptionTests {
    @Test("Preemption cancels pending tool, injects single cancelled event for surviving ID, drops erased ID, and ignores late results")
    func preemptionSurvivingVsErasedToolClosure() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)

        let registry = LocalToolRegistry()
        var toolStarted = false
        var toolCancelled = false
        registry.registerSlowTool(
            name: "slow_tool",
            sleepDuration: .seconds(30),
            onStart: { toolStarted = true },
            onCancel: { toolCancelled = true }
        )
        store.attachToolRegistry(registry)
        try await store.startLiveSession(startMuted: true)

        let call = RuntimeToolCall(callID: "call-survive", name: "slow_tool", argumentsJSON: #"{"q":"x"}"#, originUnit: 1, epoch: 1)
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1, toolCall: call))
        #expect(await waitUntil { toolStarted && store.isToolRunning })
        #expect(store.live.releasedTurn == .waitingTool)

        // Preempt with explicit text while tool is running: replay says `call-survive` survived and `call-erased` was erased.
        runtime.nextInterruptSurviving = ["call-survive"]
        runtime.nextInterruptErased = ["call-erased"]
        try await store.submitUnifiedMessage(text: "cancel and ask something else")
        #expect(await waitUntil { toolCancelled && !store.isToolRunning })
        #expect(runtime.interruptCount == 1)
        let cancelEvents = runtime.pushedEvents.filter { $0.kind == .toolResponse && $0.isCancellation }
        #expect(cancelEvents.count == 1)
        #expect(cancelEvents[0].callID == "call-survive")
        #expect(cancelEvents[0].expectedEpoch == 2)
        #expect(cancelEvents[0].payload == #"{"status":"cancelled"}"#)
        #expect(!runtime.pushedEvents.contains(where: { $0.callID == "call-erased" }))
        let hasNewText = runtime.pushedEvents.contains {
            $0.kind == .userText && $0.payload == "cancel and ask something else" && $0.expectedEpoch == 2
        }
        #expect(hasNewText)

        // Re-reporting the same surviving call on a later interrupt must NOT emit a duplicate cancellation.
        runtime.nextInterruptSurviving = ["call-survive"]
        try await store.interruptResponse()
        try await store.live.inputTask?.value
        #expect(runtime.pushedEvents.filter { $0.callID == "call-survive" }.count == 1)

        await store.endLiveSession()
    }

    @Test func toolWaitNearCapacityClosesBeforeAnotherMicrophoneUnit() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, media) = try await makeFiveTrackStore(runtime: runtime)
        let registry = LocalToolRegistry()
        registry.registerSlowTool(description: "慢查询")
        store.attachToolRegistry(registry)
        try await store.startLiveSession(startMuted: false)
        let call = RuntimeToolCall(callID: "low", name: "slow", originUnit: 1, epoch: 1)
        runtime.emit(.decision(kind: .listen, text: "", kv: .init(used: 16_000, capacity: 16_384, systemPreserved: 1500),
                               metrics: nil, unitSeq: 1, epoch: 1, toolCall: call))
        media.simulateCapturedAudioUnit(Data(count: 32_000))
        #expect(await waitUntil { runtime.pushedEvents.contains(where: { $0.callID == "low" }) && !store.isToolRunning })
        let closures = runtime.pushedEvents.filter { $0.callID == "low" }
        #expect(closures.count == 1 && closures.first?.isCancellation == true)
        #expect(closures.first?.payload.contains("上下文") == true)
        await store.endLiveSession()
    }

    @Test("TimeoutTool preserves resumeMode, SilentToolWait suppresses speech on open mic, and diagnostic-only tool calls do not execute")
    func timeoutResumeModeSilentToolWaitAndDiagnosticOnly() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, media) = try await makeFiveTrackStore(runtime: runtime)
        store.live.toolTimeoutSeconds = 0.05

        let registry = LocalToolRegistry()
        var execCount = 0
        registry.registerSlowTool(name: "hang", description: "Hang.", onStart: { execCount += 1 })
        store.attachToolRegistry(registry)

        // Open mic -> resumeMode must be `.audio` on timeout, and open-mic unit during Pending passes `suppressSpeech = true`.
        try await store.startLiveSession(startMuted: false)
        // Diagnostic-only tool call must NOT execute.
        let skipped = RuntimeToolCall(callID: "diag-1", name: "hang", status: .midTurnSkipped, midTurnSkipped: true)
        runtime.emit(.decision(kind: .speak, text: "hi", kv: nil, metrics: nil, unitSeq: 1, epoch: 1, toolCall: skipped))
        await Task.yield()
        #expect(execCount == 0)
        #expect(!store.isToolRunning)
        runtime.emit(.decision(kind: .listenWithTail, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1))

        // Valid tool call on open mic.
        let call = RuntimeToolCall(callID: "c-audio", name: "hang", originUnit: 2, epoch: 1, rewrittenToListen: true)
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 2, epoch: 1, toolCall: call))
        #expect(store.live.releasedTurn == .waitingTool)

        // Open-mic audio while Pending gets `suppressSpeech = true`.
        media.simulateCapturedAudioUnit(Data(count: 32_000))
        try await store.live.inputTask?.value
        #expect(runtime.pushedUnits.first?.options.suppressSpeech == true)
        runtime.emit(.inputCredit(nextUnitSeq: 3, prefetch: false, epoch: 1))

        // Wait for timeout -> closes with `isCancellation = true`, preserves `resumeMode == .audio`,
        // and clears `.waitingTool` on open mic.
        #expect(await waitUntil(timeout: .seconds(2)) {
            runtime.pushedEvents.contains(where: { $0.callID == "c-audio" && $0.isCancellation })
                && runtime.pushedUnits.count >= 2
                && runtime.pushedUnits.last?.options.outputMode == .audio
                && store.live.releasedTurn == nil
        })

        // Muted -> resumeMode must be `.text` on timeout.
        let unitsBeforeText = runtime.pushedUnits.count
        store.setMicMuted(true)
        runtime.emit(.inputCredit(nextUnitSeq: 4, prefetch: false, epoch: 1))
        let call2 = RuntimeToolCall(callID: "c-text", name: "hang", originUnit: 4, epoch: 1)
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 4, epoch: 1, toolCall: call2))
        #expect(await waitUntil(timeout: .seconds(2)) {
            runtime.pushedEvents.contains(where: { $0.callID == "c-text" && $0.isCancellation })
                && runtime.pushedUnits.count > unitsBeforeText
                && runtime.pushedUnits.last?.options.outputMode == .text
        })

        await store.endLiveSession()
    }

    @Test func disabledChannelReturnsAnErrorInsteadOfCancellingTheReply() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        let registry = LocalToolRegistry()
        registry.register(.init(name: "capture_screen_still", description: "Capture.", parametersJSONSchema: "{}", requiredChannel: .screen)) { _ in
            Issue.record("Disabled channel executed")
            return .succeeded()
        }
        store.attachToolRegistry(registry)
        try await store.startLiveSession(startMuted: true)
        store.setToolChannelEnabled(.screen, enabled: false)
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1,
                               toolCall: RuntimeToolCall(callID: "disabled", name: "capture_screen_still", originUnit: 1, epoch: 1)))
        #expect(await waitUntil { runtime.pushedEvents.contains(where: { $0.callID == "disabled" }) })
        let response = try #require(runtime.pushedEvents.first { $0.callID == "disabled" })
        #expect(!response.isCancellation)
        let payload = try JSONDecoder().decode([String: String].self, from: Data(response.payload.utf8))
        #expect(payload["error"] == "channel_disabled" && payload["status"] == "error")
        #expect(store.live.releasedTurn == .waiting(store.live.effectivePostEventWaitBudget))
        await store.endLiveSession()
    }

    @Test("Tool returning JPEG persists boundary frame and forwards image alongside tool response")
    func boundaryFramePersistenceAndInjection() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        let jpeg = Data([0xFF, 0xD8, 0xAA, 0xBB, 0xFF, 0xD9])
        let registry = LocalToolRegistry()
        registry.register(LocalToolDescriptor(name: "capture_screen_still", description: "Capture.", parametersJSONSchema: #"{"type":"object"}"#, requiredChannel: .screen)) { _ in
            .succeeded(outputJSON: #"{"width":100,"height":80}"#, imageJPEG: jpeg)
        }
        store.attachToolRegistry(registry)
        store.onPersistBoundaryFrame = { data, name, _, _, _ in
            #expect(data == jpeg)
            #expect(name == "capture_screen_still")
            return PersistedBoundaryFrame(asset: nil, filePath: "/tmp/boundary-frames/test.jpg")
        }
        try await store.startLiveSession(startMuted: true)
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1,
                               toolCall: RuntimeToolCall(callID: "cap-1", name: "capture_screen_still", originUnit: 1, epoch: 1)))
        #expect(await waitUntil { runtime.pushedUnits.last?.image == jpeg })
        let row = store.transcript.compactMap { entry -> LiveToolCallRecord? in
            if case .toolCall(let rec) = entry.kind { return rec }
            return nil
        }.first
        #expect(row?.boundaryFramePath == "/tmp/boundary-frames/test.jpg")
        #expect(row?.state == .completed)
        await store.endLiveSession()
    }

    @Test("cancelOnly matches live.forceListen after setForceListen(true) and restores credit/IDs on non-fatal push rejection")
    func cancelOnlyForceListenAndCreditRecovery() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        runtime.enforceForceListenMatch = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        var pushedDiagnostics: [(forceListen: Bool, isDirect: Bool)] = []
        store.onDiagnosticEvent = { event in
            if case .unitPushed(_, let fl, _, let isDirect) = event.kind {
                pushedDiagnostics.append((fl, isDirect))
            }
        }
        let registry = LocalToolRegistry()
        registry.registerSlowTool()
        store.attachToolRegistry(registry)
        try await store.startLiveSession(startMuted: true)

        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1,
                               toolCall: RuntimeToolCall(callID: "fl-call", name: "slow", originUnit: 1, epoch: 1)))
        #expect(await waitUntil { store.isToolRunning })

        // First forceListen(true) triggers replay with surviving `fl-call`; force pushInputEvent to fail once.
        runtime.nextInterruptSurviving = ["fl-call"]
        runtime.failNextPushEvent = StoreActionRejection.invalidState
        try await store.setForceListen(true)
        try? await store.live.inputTask?.value
        // Failure must NOT mark `fl-call` closed/cancelled and must restore credit seq 1.
        #expect(!store.live.closedToolCallIDs.contains("fl-call"))
        #expect(store.live.pendingCancelToolCallIDs == ["fl-call"])
        #expect(store.nextCreditSeq == 1)

        // Reset credit and match forceListen == true so the next credit retries the cancelOnly push cleanly.
        store.live.nextCreditSeq = 1
        runtime.activeForceListen = true
        store.live.forceListen = true
        runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: false, epoch: 2))
        #expect(await waitUntil { runtime.pushedUnits.count == 1 })
        #expect(runtime.pushedUnits[0].forceListen == true)
        #expect(pushedDiagnostics.first?.forceListen == true)
        #expect(pushedDiagnostics.first?.isDirect == true)
        #expect(store.live.closedToolCallIDs.contains("fl-call"))
        #expect(runtime.pushedEvents.filter { $0.callID == "fl-call" && $0.isCancellation }.count == 1)
        await store.endLiveSession()
    }

    @Test("beginPushToTalk waits for in-flight playbackControl and blocks stale pendingToolResponses")
    func pttPreemptionWaitsForControlAndBlocksPendingToolResponse() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = false
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        let sid = try await { () -> String in
            try await store.startLiveSession(startMuted: true)
            return try #require(store.liveSessionID)
        }()

        // Hold an in-flight setForceListen(false) so playbackControlInProgress == true.
        var releaseForceListen: CheckedContinuation<Void, Never>?
        runtime.activeForceListen = true
        store.live.forceListen = true
        runtime.deferSetForceListen = { _ in
            await withCheckedContinuation { releaseForceListen = $0 }
        }
        let flTask = Task { try await store.setForceListen(false) }
        #expect(await waitUntil { releaseForceListen != nil })
        #expect(store.live.playbackControlInProgress)

        // Seed a completed pendingToolResponse waiting to be pushed and an active reply mode.
        store.live.pendingToolResponses.append(.init(
            callID: "stale-resp",
            sessionID: sid,
            epoch: store.currentEpoch,
            payloadJSON: #"{"ok":true}"#,
            isCancellation: false,
            imageJPEG: nil,
            resumeMode: .text
        ))
        store.live.activeReplyMode = .audio
        store.live.releasedTurn = .startedSpeaking
        runtime.emit(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 1))

        // Press PTT while playbackControlInProgress == true.
        try store.beginPushToTalk()
        // Must NOT have wiped activeReplyMode/releasedTurn before acquiring control.
        #expect(store.live.activeReplyMode == .audio)
        #expect(store.live.hasPendingPreemption)

        // Release the prior control op: stale `toolResp` must NOT be pushed before PTT's interrupt runs.
        releaseForceListen?.resume()
        try await flTask.value
        #expect(await waitUntil { runtime.interruptCount == 1 && !store.live.hasPendingPreemption })
        #expect(!runtime.pushedEvents.contains(where: { $0.callID == "stale-resp" }))
        #expect(store.live.pendingToolResponses.isEmpty)
        store.cancelPushToTalk()
        await store.endLiveSession()
    }

    @Test("userResumeFromPause flushes pendingCancelToolCallIDs queued by .suspended and returns to dormant")
    func resumeFlushesPendingCancellationAndReturnsDormant() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        let registry = LocalToolRegistry()
        registry.registerSlowTool()
        store.attachToolRegistry(registry)
        try await store.startLiveSession(startMuted: true)
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1,
                               toolCall: RuntimeToolCall(callID: "susp-1", name: "slow", originUnit: 1, epoch: 1)))
        #expect(await waitUntil { store.isToolRunning })

        runtime.nextSuspendSurviving = ["susp-1"]
        await store.pauseForSystemReason(.userPaused)
        #expect(store.lifecycle == .paused)
        #expect(store.live.pendingCancelToolCallIDs == ["susp-1"])

        // Resume while muted: `runtime.resume()` emits `.inputCredit` synchronously before `lifecycle` flips `.active`.
        try await store.userResumeFromPause()
        #expect(await waitUntil {
            runtime.pushedEvents.contains(where: { $0.callID == "susp-1" && $0.isCancellation && $0.expectedEpoch == 2 })
                && store.live.pendingCancelToolCallIDs.isEmpty
        })
        #expect(store.lifecycle == .active)
        #expect(store.isDormant)
        await store.endLiveSession()
    }

    @Test("Concurrent mute and interrupt during pushInputEvent await never crash and drop aborted mic audio")
    func concurrentMuteAndInterruptDuringPushInputEvent() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, media) = try await makeFiveTrackStore(runtime: runtime)
        try await store.startLiveSession(startMuted: false)

        // Go dormant, unmute (keeps `wasDormantSinceLastPush == true`), enqueue open-mic unit,
        // and mute while `pushInputEvent(timestampAnchor)` is suspended.
        store.setMicMuted(true)
        store.setMicMuted(false)
        var anchorGate: CheckedContinuation<Void, Never>?
        runtime.deferPushEvent = { event in
            if event.kind == .timestampAnchor {
                await withCheckedContinuation { anchorGate = $0 }
            }
        }
        media.simulateCapturedAudioUnit(Data(repeating: 0x11, count: 32_000))
        #expect(await waitUntil { anchorGate != nil })
        store.setMicMuted(true) // Clears `live.captured` while `pushNextInput` is suspended!
        anchorGate?.resume()
        anchorGate = nil
        try await store.live.inputTask?.value
        // Must NOT trap or push muted mic audio.
        #expect(runtime.pushedUnits.isEmpty)
        #expect(store.live.captured.isEmpty)
        #expect(store.nextCreditSeq == 1)

        // Now test interrupt while `pushInputEvent(toolResponse)` is suspended (note `timestampAnchor` is already staged for epoch 1).
        runtime.deferPushEvent = { event in
            if event.kind == .toolResponse && event.callID == "t-race" {
                await withCheckedContinuation { anchorGate = $0 }
            }
        }
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1,
                               toolCall: RuntimeToolCall(callID: "t-race", name: "missing", originUnit: 1, epoch: 1)))
        #expect(await waitUntil { anchorGate != nil })
        runtime.nextInterruptSurviving = ["t-race"]
        let interruptTask = Task { try await store.interruptResponse() }
        await Task.yield()
        runtime.deferPushEvent = nil
        anchorGate?.resume()
        anchorGate = nil
        try await interruptTask.value
        #expect(await waitUntil {
            runtime.pushedEvents.contains(where: { $0.callID == "t-race" && $0.isCancellation && $0.expectedEpoch == 2 })
        })
        await store.endLiveSession()
    }

    @Test("Pause or pushAudioUnit failure between pushInputEvent and process leaves closure uncommitted")
    func commitAfterProcessNotAfterPushInputEvent() async throws {
        struct ProcessBoom: Error {}
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        let registry = LocalToolRegistry()
        registry.registerSlowTool()
        store.attachToolRegistry(registry)
        try await store.startLiveSession(startMuted: true)
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1,
                               toolCall: RuntimeToolCall(callID: "c-h2", name: "slow", originUnit: 1, epoch: 1)))
        #expect(await waitUntil { store.isToolRunning })

        // 1) Pause between `pushInputEvent(cancel)` and `pushAudioUnit`.
        var gate: CheckedContinuation<Void, Never>?
        runtime.deferPushEvent = { event in
            if event.callID == "c-h2" {
                await withCheckedContinuation { gate = $0 }
            }
        }
        runtime.nextInterruptSurviving = ["c-h2"]
        try await store.interruptResponse()
        #expect(await waitUntil { gate != nil })
        #expect(!store.live.closedToolCallIDs.contains("c-h2"))
        runtime.nextSuspendSurviving = ["c-h2"]
        let pauseTask = Task { await store.pauseForSystemReason(.userPaused) }
        await Task.yield()
        runtime.deferPushEvent = nil
        gate?.resume()
        gate = nil
        await pauseTask.value
        try await store.live.inputTask?.value
        #expect(!store.live.closedToolCallIDs.contains("c-h2"))
        #expect(store.live.pendingCancelToolCallIDs == ["c-h2"])
        #expect(runtime.pushedUnits.isEmpty)

        // 2) Resume, then fail `pushAudioUnit` once: still uncommitted and re-queued with `expectedEpoch == 3`.
        runtime.failNextPushAudio = ProcessBoom()
        try await store.userResumeFromPause()
        try? await store.live.inputTask?.value
        #expect(!store.live.closedToolCallIDs.contains("c-h2"))
        #expect(store.live.pendingCancelToolCallIDs == ["c-h2"])

        // 3) Next credit succeeds -> committed with `expectedEpoch == 3`, without re-pushing already-staged
        //    `input_event`s on the same epoch (avoids `stream.cpp:330` "tool call already closed").
        runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: false, epoch: 3))
        #expect(await waitUntil { store.live.closedToolCallIDs.contains("c-h2") })
        #expect(runtime.pushedUnits.last?.options.expectedEpoch == 3)
        #expect(runtime.pushedEvents.filter { $0.callID == "c-h2" && $0.expectedEpoch == 3 }.count == 1)
        #expect(runtime.pushedEvents.filter { $0.kind == .timestampAnchor && $0.expectedEpoch == 3 }.count == 1)
        await store.endLiveSession()
    }

    @Test("setForceListen(false) waits for in-flight inputTask without rejecting its decision")
    func setForceListenFalseDrainsInFlightWithoutDroppingDecision() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        try await store.startLiveSession(startMuted: true)
        try await store.setForceListen(true)
        #expect(store.live.forceListen)

        var pushGate: CheckedContinuation<Void, Never>?
        runtime.deferPush = { _ in
            await withCheckedContinuation { pushGate = $0 }
        }
        var rejected = false
        store.onDiagnosticEvent = { ev in
            if case .decision(_, _, let accepted, let reason) = ev.kind, !accepted, reason == "playback_control_in_progress" {
                rejected = true
            }
        }
        let sendTask = Task { try await store.submitUnifiedMessage(text: "while forced") }
        #expect(await waitUntil { pushGate != nil })

        var forceListenCleared = false
        let clearTask = Task {
            try await store.setForceListen(false)
            forceListenCleared = true
        }
        await Task.yield()
        await Task.yield()
        // Must still be waiting on the in-flight push, and `playbackControlInProgress` must remain false so decision is accepted.
        #expect(!forceListenCleared)
        #expect(!store.live.playbackControlInProgress)
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 2))
        runtime.deferPush = nil
        pushGate?.resume()
        pushGate = nil
        try await clearTask.value
        try await sendTask.value
        #expect(!rejected)
        #expect(!store.live.forceListen)
        await store.endLiveSession()
    }

    @Test("setForceListen(false) while pushInputEvent(userText) is suspended does not drop directUnit")
    func setForceListenFalsePreservesStagedDirectUnit() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        try await store.startLiveSession(startMuted: true)
        try await store.setForceListen(true)

        var eventGate: CheckedContinuation<Void, Never>?
        runtime.deferPushEvent = { event in
            if event.kind == .userText {
                await withCheckedContinuation { eventGate = $0 }
            }
        }
        let sendTask = Task { try await store.submitUnifiedMessage(text: "keep me") }
        #expect(await waitUntil { eventGate != nil })

        var cleared = false
        let clearTask = Task {
            try await store.setForceListen(false)
            cleared = true
        }
        #expect(await waitUntil { store.live.hasPendingInputDrain })
        #expect(!cleared)
        #expect(!store.live.hasPendingPreemption)

        runtime.deferPushEvent = nil
        eventGate?.resume()
        eventGate = nil
        try await sendTask.value
        try await clearTask.value
        #expect(!store.live.forceListen)
        #expect(!store.live.hasPendingInputDrain)
        #expect(runtime.pushedEvents.filter { $0.kind == .userText && $0.payload == "keep me" }.count == 1)
        // The staged directUnit MUST have been consumed by `pushAudioUnit` (not dropped with orphaned `userText`).
        #expect(runtime.pushedUnits.count == 1)
        #expect(runtime.pushedUnits[0].forceListen == true)
        await store.endLiveSession()
    }

    @Test("Muting while an open-mic audio unit is in flight preserves .audio tool resumeMode")
    func muteDuringInFlightAudioUnitPreservesAudioResumeMode() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, media) = try await makeFiveTrackStore(runtime: runtime)
        let registry = LocalToolRegistry()
        registry.register(.init(name: "ping", description: "Ping.", parametersJSONSchema: #"{"type":"object"}"#)) { _ in
            .succeeded(outputJSON: #"{"ok":true}"#)
        }
        store.attachToolRegistry(registry)
        try await store.startLiveSession(startMuted: false)

        var pushGate: CheckedContinuation<Void, Never>?
        runtime.deferPush = { seq in
            if seq == 1 {
                await withCheckedContinuation { pushGate = $0 }
                // Emit `.decision` synchronously before `pushAudioUnit` returns (while `inFlightUnit` is still set).
                runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1,
                                       toolCall: RuntimeToolCall(callID: "race-tool", name: "ping", originUnit: 1, epoch: 1)))
                runtime.emit(.inputCredit(nextUnitSeq: 2, prefetch: false, epoch: 1))
            }
        }
        media.simulateCapturedAudioUnit(Data(repeating: 0x09, count: 32_000))
        #expect(await waitUntil { pushGate != nil })
        #expect(store.live.activeReplyMode == nil)
        store.setMicMuted(true)
        #expect(!store.micOn)

        runtime.deferPush = nil
        pushGate?.resume()
        pushGate = nil
        #expect(await waitUntil { runtime.pushedUnits.count == 2 })
        #expect(runtime.pushedUnits[1].options.outputMode == .audio)
        await store.endLiveSession()
    }

    @Test("Tool call arriving while muted after PTT release preserves locked .audio resumeMode")
    func toolCallPreservesLockedAudioResumeMode() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = true
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        let registry = LocalToolRegistry()
        registry.register(.init(name: "ping", description: "Ping.", parametersJSONSchema: #"{"type":"object"}"#)) { _ in
            .succeeded(outputJSON: #"{"ok":true}"#)
        }
        store.attachToolRegistry(registry)
        try await store.startLiveSession(startMuted: true)

        // Simulate a released PTT turn (muted, `activeReplyMode == .audio`).
        store.live.activeReplyMode = .audio
        store.live.releasedTurn = .waitingForSpeech
        runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: 1,
                               toolCall: RuntimeToolCall(callID: "ptt-tool", name: "ping", originUnit: 1, epoch: 1)))
        #expect(await waitUntil { runtime.pushedUnits.last?.options.outputMode == .audio })
        await store.endLiveSession()
    }

    @Test("L1: stale session beginPushToTalk task defer does not decrement new session pendingPreemptionCount")
    func l1StalePttDeferDoesNotDecrementNewSession() async throws {
        let runtime = FiveTrackFakeRuntime()
        runtime.autoCredit = false
        let (store, _, _) = try await makeFiveTrackStore(runtime: runtime)
        try await store.startLiveSession(startMuted: true)
        store.live.activeReplyMode = .audio
        store.live.playbackControlInProgress = true
        try store.beginPushToTalk()
        #expect(store.live.pendingPreemptionCount == 1)
        #expect(await waitUntil { !store.live.controlWaiters.isEmpty })

        // End session 1 while PTT task is parked on `controlWaiters`, then resume waiters on session 2.
        let parkedWaiters = store.live.controlWaiters
        store.live.controlWaiters.removeAll()
        store.live.playbackControlInProgress = false
        store.cancelPushToTalk()
        await store.endLiveSession()

        try await store.startLiveSession(startMuted: true)
        store.live.pendingPreemptionCount = 1
        for waiter in parkedWaiters { waiter.resume() }
        await Task.yield()
        await Task.yield()
        #expect(store.live.pendingPreemptionCount == 1)
        store.live.pendingPreemptionCount = 0
        await store.endLiveSession()
    }
}
