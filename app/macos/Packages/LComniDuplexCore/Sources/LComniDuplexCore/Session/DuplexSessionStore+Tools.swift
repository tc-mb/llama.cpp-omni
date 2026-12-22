import Foundation

extension DuplexSessionStore {
    // MARK: - Single-In-Flight Live Tool Execution (D32 / LiveSessionGate.tla)

    /// A typed question is already in the timeline when its own tool call arrives.
    public func searchHistory(for invocation: LocalToolInvocation) async throws -> String {
        let envelope = invocation.envelope
        let excluded = directHistoryOrigin.flatMap { origin -> UUID? in
            guard origin.session == envelope.sessionID, origin.epoch == envelope.epoch,
                  origin.unit == envelope.originUnit else { return nil }
            return origin.entry
        }
        return try await ConversationHistorySearch.search(invocation.argumentsJSON, in: conversation,
                                                          now: envelope.timestamp, excluding: excluded)
    }

    func recordDiagnosticOnlyToolCall(_ call: RuntimeToolCall, unitSeq: UInt64, epoch: UInt64) {
        emitDiagnostic(unitSeq: unitSeq, epoch: epoch,
                       .toolCallReceived(callID: call.callID, name: call.name, status: call.status,
                                         rewrittenToListen: call.rewrittenToListen, midTurnSkipped: call.midTurnSkipped))
        guard let sessionUUID = activeLiveSessionUUID else { return }
        let state: LiveToolCallState = (call.midTurnSkipped || call.status == .midTurnSkipped) ? .cancelled : .failed
        let record = LiveToolCallRecord(
            callID: call.callID.isEmpty ? UUID().uuidString : call.callID,
            name: call.name.isEmpty ? "tool" : call.name,
            state: state,
            argumentsJSON: call.argumentsJSON,
            rawJSON: call.rawJSON,
            summary: CoreL10n.string("已跳过"),
            errorMessage: call.status.rawValue,
            sessionID: live.liveSessionID,
            originUnit: unitSeq,
            epoch: epoch,
            diagnosticStatus: call.status,
            rewrittenToListen: call.rewrittenToListen,
            midTurnSkipped: call.midTurnSkipped,
            completedAt: .now
        )
        // Append directly without finalizing an open `.model` entry when a mid-turn call is skipped.
        conversation.appendLiveEntry(.init(
            elapsedSeconds: live.elapsedSeconds,
            kind: .toolCall(record),
            sessionID: sessionUUID,
            startSeconds: recordingOffset
        ))
    }

    func startLiveToolCall(_ call: RuntimeToolCall, unitSeq: UInt64, epoch: UInt64) {
        emitDiagnostic(unitSeq: unitSeq, epoch: epoch,
                       .toolCallReceived(callID: call.callID, name: call.name, status: call.status,
                                         rewrittenToListen: call.rewrittenToListen, midTurnSkipped: call.midTurnSkipped))
        guard let sessionID = live.liveSessionID, let sessionUUID = activeLiveSessionUUID else { return }
        guard !call.callID.isEmpty,
              !live.closedToolCallIDs.contains(call.callID),
              !live.erasedToolCallIDs.contains(call.callID),
              live.activeToolExecution == nil else {
            return
        }
        // Preserve a locked reply modality, or the in-flight unit's modality (e.g. user muted while an
        // open-mic audio unit was in flight before `.decision` ran), matching `LiveSessionGate.tla` (`M3` / `#90.3`).
        let resumeMode: LiveOutputMode = live.activeReplyMode
            ?? live.inFlightUnit?.mode
            ?? ((live.micOn || !runtime.supportsTextOutput) ? .audio : .text)
        live.pendingClockTick = false
        live.activeReplyMode = nil
        live.releasedTurn = .waitingTool
        live.setTurnState(.thinking)

        let record = LiveToolCallRecord(
            callID: call.callID,
            name: call.name,
            state: .running,
            argumentsJSON: call.argumentsJSON,
            rawJSON: call.rawJSON,
            summary: CoreL10n.string("正在调用工具…"),
            sessionID: sessionID,
            originUnit: unitSeq,
            epoch: epoch,
            diagnosticStatus: call.status,
            rewrittenToListen: call.rewrittenToListen,
            midTurnSkipped: call.midTurnSkipped
        )
        let entry = LiveTranscriptEntry(
            elapsedSeconds: live.elapsedSeconds,
            kind: .toolCall(record),
            sessionID: sessionUUID,
            startSeconds: recordingOffset
        )
        finalizeActiveLiveModelEntry(interrupted: false)
        conversation.appendLiveEntry(entry)

        let execution = LiveDuplexController.ActiveToolExecution(
            entryID: entry.id,
            callID: call.callID,
            name: call.name,
            sessionID: sessionID,
            originUnit: unitSeq,
            originEpoch: epoch,
            resumeMode: resumeMode,
            state: .running,
            task: nil,
            timeoutTask: nil,
            record: record
        )
        live.activeToolExecution = execution
        live.activeToolCallRecord = record

        guard let registry = toolRegistry else {
            let envelope = LocalToolEnvelope(
                sessionID: sessionID,
                epoch: epoch,
                callID: call.callID,
                originUnit: unitSeq,
                source: "live_runtime"
            )
            let missing = LocalToolOutcome(
                envelope: envelope,
                name: call.name,
                status: .notFound,
                outputJSON: #"{"status":"error","error":"tool_registry_unavailable"}"#,
                errorMessage: "Tool registry is not attached."
            )
            handleToolCallOutcome(missing, sessionID: sessionID, callID: call.callID, epoch: epoch)
            return
        }

        let envelope = LocalToolEnvelope(
            sessionID: sessionID,
            epoch: epoch,
            callID: call.callID,
            originUnit: unitSeq,
            source: "live_runtime"
        )
        let invocation = LocalToolInvocation(envelope: envelope, name: call.name, argumentsJSON: call.argumentsJSON)
        let context = makeToolExecutionContext()

        let execTask = Task { @MainActor [weak self] in
            let outcome = await registry.execute(invocation, context: context)
            guard let self else { return }
            self.handleToolCallOutcome(outcome, sessionID: sessionID, callID: call.callID, epoch: epoch)
        }
        live.activeToolExecution?.task = execTask

        let timeout = live.toolTimeoutSeconds
        if timeout > 0 {
            let timeoutTask = Task { @MainActor [weak self] in
                do { try await Task.sleep(for: .seconds(timeout)) } catch { return }
                self?.cancelWaitingTool(sessionID: sessionID, callID: call.callID, epoch: epoch, lowContext: false)
            }
            live.activeToolExecution?.timeoutTask = timeoutTask
        }
    }

    private func handleToolCallOutcome(_ outcome: LocalToolOutcome, sessionID: String, callID: String, epoch: UInt64) {
        guard let exec = live.activeToolExecution,
              exec.sessionID == sessionID,
              exec.callID == callID,
              exec.originEpoch == epoch else {
            return
        }
        exec.timeoutTask?.cancel()
        live.activeToolExecution = nil
        live.activeToolCallRecord = nil

        guard live.lifecycle == .active, !live.liveClosing,
              live.liveSessionID == sessionID, live.currentEpoch == epoch,
              live.pauseReason == nil, outcome.status != .staleEpoch,
              !live.closedToolCallIDs.contains(callID),
              !live.erasedToolCallIDs.contains(callID) else {
            var staleRecord = exec.record
            staleRecord.state = .cancelled
            staleRecord.summary = CoreL10n.string("已取消工具调用")
            staleRecord.completedAt = .now
            updateToolCallTimelineRecord(entryID: exec.entryID, record: staleRecord)
            return
        }

        // Persist boundary vision frames only (e.g. capture_*_still) for plaintext session storage.
        var persisted: PersistedBoundaryFrame?
        if let jpeg = outcome.imageJPEG, !jpeg.isEmpty,
           let convID = conversation.liveConversationID ?? Optional(conversation.activeConversationID),
           let sessUUID = activeLiveSessionUUID {
            persisted = onPersistBoundaryFrame?(jpeg, exec.name, convID, sessUUID, conversation.liveSessionIsTemporary)
        }

        let (state, isCancellation, summary, payloadJSON): (LiveToolCallState, Bool, String, String) = {
            switch outcome.status {
            case .succeeded:
                let body = outcome.outputJSON.trimmingCharacters(in: .whitespacesAndNewlines)
                return (.completed, false, CoreL10n.string("已完成"), body.isEmpty ? #"{"status":"ok"}"# : body)
            case .cancelled:
                return (.cancelled, true, CoreL10n.string("已取消工具调用"), #"{"status":"cancelled"}"#)
            case .channelDisabledByUser:
                return (.failed, false, CoreL10n.string("通道已关闭"), Self.encodeToolErrorJSON(code: "channel_disabled", message: "通道已关闭或暂停。"))
            case .permissionDenied:
                return (.failed, false, CoreL10n.string("执行失败"), Self.encodeToolErrorJSON(code: "permission_denied", message: outcome.errorMessage))
            case .notFound:
                return (.failed, false, CoreL10n.string("执行失败"), Self.encodeToolErrorJSON(code: "not_found", message: "没有这个工具。"))
            case .failed, .staleEpoch:
                return (.failed, false, CoreL10n.string("执行失败"), Self.encodeToolErrorJSON(code: "failed", message: outcome.errorMessage))
            }
        }()

        let cappedJSON = LiveInputEvent(kind: .toolResponse, payload: payloadJSON, callID: callID, isCancellation: isCancellation).cappedPayload()
        var updated = exec.record
        updated.state = state
        updated.resultJSON = cappedJSON
        updated.summary = summary
        updated.errorMessage = outcome.errorMessage
        updated.boundaryFramePath = persisted?.filePath ?? outcome.boundaryFramePath
        updated.boundaryFrameAsset = persisted?.asset
        updated.durationMs = outcome.durationMs
        updated.completedAt = .now
        updateToolCallTimelineRecord(entryID: exec.entryID, record: updated)

        emitDiagnostic(unitSeq: exec.originUnit, epoch: epoch,
                       .toolCallSettled(callID: callID, name: exec.name, state: state, isCancellation: isCancellation))

        live.pendingToolResponses.append(.init(
            callID: callID,
            sessionID: sessionID,
            epoch: epoch,
            payloadJSON: cappedJSON,
            isCancellation: isCancellation,
            imageJPEG: (outcome.status == .succeeded && modelSlot.capabilities.allows(.visionStillFrame)) ? outcome.imageJPEG : nil,
            resumeMode: exec.resumeMode
        ))
        scheduleInputPush()
    }

    func cancelWaitingTool(sessionID: String, callID: String, epoch: UInt64, lowContext: Bool) {
        guard let exec = live.activeToolExecution,
              exec.sessionID == sessionID,
              exec.callID == callID,
              exec.originEpoch == epoch else {
            return
        }
        exec.task?.cancel()
        exec.timeoutTask?.cancel()
        toolRegistry?.cancelAll()
        live.activeToolExecution = nil
        live.activeToolCallRecord = nil

        var updated = exec.record
        updated.state = .cancelled
        let payload = lowContext ? #"{"status":"cancelled","reason":"上下文空间不足"}"#
                                 : #"{"status":"cancelled","reason":"timeout"}"#
        updated.summary = lowContext ? CoreL10n.string("上下文空间不足，已取消查询") : CoreL10n.string("工具执行超时")
        updated.errorMessage = lowContext ? "context_limit" : "timeout"
        updated.resultJSON = payload
        updated.completedAt = .now
        updateToolCallTimelineRecord(entryID: exec.entryID, record: updated)

        guard live.lifecycle == .active, !live.liveClosing,
              live.liveSessionID == sessionID, live.currentEpoch == epoch,
              !live.closedToolCallIDs.contains(callID),
              !live.erasedToolCallIDs.contains(callID) else {
            return
        }
        emitDiagnostic(unitSeq: exec.originUnit, epoch: epoch,
                       .toolCallSettled(callID: callID, name: exec.name, state: .cancelled, isCancellation: true))
        // Preserve `exec.resumeMode` on timeout (never hardcode `.text`, `#14.3` / `TimeoutTool`).
        live.pendingToolResponses.append(.init(
            callID: callID,
            sessionID: sessionID,
            epoch: epoch,
            payloadJSON: payload,
            isCancellation: true,
            imageJPEG: nil,
            resumeMode: exec.resumeMode
        ))
        scheduleInputPush()
    }

    func cancelActiveToolAndRegistry(markCancelled: Bool = true) {
        _ = markCancelled
        if let exec = live.activeToolExecution {
            exec.task?.cancel()
            exec.timeoutTask?.cancel()
            live.activeToolExecution = nil
            live.activeToolCallRecord = nil
            live.pendingToolResponses.removeAll { $0.callID == exec.callID }
            if live.releasedTurn == .waitingTool {
                live.releasedTurn = nil
            }
            var updated = exec.record
            updated.state = .cancelled
            updated.summary = CoreL10n.string("已取消工具调用")
            updated.completedAt = .now
            updateToolCallTimelineRecord(entryID: exec.entryID, record: updated)
        }
        toolRegistry?.cancelAll()
    }

    func clearSessionToolTracking() {
        directHistoryOrigin = nil
        cancelActiveToolAndRegistry()
        live.pendingToolResponses.removeAll()
        live.pendingCancelToolCallIDs.removeAll()
        live.closedToolCallIDs.removeAll()
        live.cancelledToolCallIDs.removeAll()
        live.erasedToolCallIDs.removeAll()
        clearStagedRuntimeMarkers()
        live.directUnitFailures.removeAll()
    }

    func reconcileReplayToolCalls(_ replay: ReplayTrace?) {
        guard let replay else { return }
        for id in replay.erasedToolCallIDs where !id.isEmpty {
            live.erasedToolCallIDs.insert(id)
            live.pendingCancelToolCallIDs.removeAll { $0 == id }
            live.pendingToolResponses.removeAll { $0.callID == id }
        }
        for id in replay.survivingToolCallIDs where !id.isEmpty {
            guard !live.closedToolCallIDs.contains(id),
                  !live.cancelledToolCallIDs.contains(id),
                  !live.erasedToolCallIDs.contains(id),
                  !live.pendingCancelToolCallIDs.contains(id) else {
                continue
            }
            live.pendingCancelToolCallIDs.append(id)
        }
    }

    private func updateToolCallTimelineRecord(entryID: UUID, record: LiveToolCallRecord) {
        _ = conversation.mutateLiveEntry(id: entryID) { existing in
            LiveTranscriptEntry(
                id: existing.id,
                elapsedSeconds: existing.elapsedSeconds,
                kind: .toolCall(record),
                sessionID: existing.sessionID,
                startSeconds: existing.startSeconds,
                endSeconds: existing.endSeconds,
                createdAt: existing.createdAt
            )
        }
    }

    private static func encodeToolErrorJSON(code: String, message: String?) -> String {
        var obj: [String: String] = ["status": "error", "error": code]
        if let message, !message.isEmpty {
            obj["message"] = LiveInputEvent.truncateUTF8(message, maxBytes: 512, marker: "…")
        }
        if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys, .withoutEscapingSlashes]),
           let encoded = String(data: data, encoding: .utf8) {
            return encoded
        }
        return #"{"status":"error"}"#
    }
}
