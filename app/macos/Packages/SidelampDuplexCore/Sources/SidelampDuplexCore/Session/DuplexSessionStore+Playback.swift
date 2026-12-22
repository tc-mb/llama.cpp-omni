import Foundation

extension DuplexSessionStore {
    func observePlayedFrames(
        _ position: LiveDuplexController.PlaybackPosition,
        render: RenderAdvanceMetadata? = nil
    ) {
        if !live.isLiveNonEnded {
            emitDiagnostic(unitSeq: position.unitSeq, epoch: position.epoch,
                           .renderAdvanced(playedFrames: position.playedFrames, render: render,
                                           accepted: false, ignoredReason: "session_not_live"))
            return
        }
        if position.epoch != live.currentEpoch {
            emitDiagnostic(unitSeq: position.unitSeq, epoch: position.epoch,
                           .renderAdvanced(playedFrames: position.playedFrames, render: render,
                                           accepted: false, ignoredReason: "stale_epoch"))
            return
        }
        if position.playedFrames == 0 {
            emitDiagnostic(unitSeq: position.unitSeq, epoch: position.epoch,
                           .renderAdvanced(playedFrames: 0, render: render,
                                           accepted: false, ignoredReason: "zero_frames"))
            return
        }
        if let latest = live.latestPlayedPosition, !live.isLater(position, than: latest) {
            emitDiagnostic(unitSeq: position.unitSeq, epoch: position.epoch,
                           .renderAdvanced(playedFrames: position.playedFrames, render: render,
                                           accepted: false, ignoredReason: "non_monotonic"))
            return
        }
        live.latestPlayedPosition = position
        emitDiagnostic(unitSeq: position.unitSeq, epoch: position.epoch,
                       .renderAdvanced(playedFrames: position.playedFrames, render: render,
                                       accepted: true, ignoredReason: nil))
        if let last = live.pendingPlaybackAcks.last, last.unitSeq == position.unitSeq {
            live.pendingPlaybackAcks[live.pendingPlaybackAcks.count - 1] = position
        } else {
            live.pendingPlaybackAcks.append(position)
        }
        schedulePlaybackAcks()
    }

    func schedulePlaybackAcks() {
        guard live.playbackAckTask == nil, !live.playbackControlInProgress, !live.liveClosing,
              !live.pendingPlaybackAcks.isEmpty else { return }
        live.playbackAckTask = Task { [weak self] in
            guard let self else { return }
            defer { self.live.playbackAckTask = nil }
            do { try await self.drainPlaybackAcks() } catch { self.lastRuntimeError = error.localizedDescription }
        }
    }

    func drainPlaybackAcks() async throws {
        let session = live.liveSessionID
        while let position = live.pendingPlaybackAcks.first, session == live.liveSessionID {
            live.pendingPlaybackAcks.removeFirst()
            do {
                emitDiagnostic(unitSeq: position.unitSeq, epoch: position.epoch,
                               .playbackAckSent(playedFrames: position.playedFrames))
                try await runtime.ackPlayback(unitSeq: position.unitSeq, epoch: position.epoch, playedFrames: position.playedFrames)
                if session == live.liveSessionID { live.recordPlaybackAck(position) }
            } catch {
                if session == live.liveSessionID, position.epoch == live.currentEpoch,
                   live.pendingPlaybackAcks.first?.unitSeq != position.unitSeq {
                    live.pendingPlaybackAcks.insert(position, at: 0)
                }
                throw error
            }
        }
    }

    func flushMediaPlayback() {
        observedHostFlush = false
        let observable = mediaHost.reportsPlaybackFlush
        emitDiagnostic(.playbackFlushRequested(observableHost: observable))
        mediaHost.flushPlaybackImmediately()
        if observable && !observedHostFlush {
            emitDiagnostic(.playbackFlushNoOp(reason: "no_active_graph"))
        }
    }

    func emitDiagnostic(
        unitSeq: UInt64? = nil,
        epoch: UInt64? = nil,
        engineTicket: EngineTicket? = nil,
        _ kind: @autoclosure () -> DuplexDiagnosticEvent.Kind
    ) {
        guard let sink = onDiagnosticEvent else { return }
        let resolvedEpoch = epoch ?? live.currentEpoch
        let resolvedTicket = engineTicket ?? unitSeq.flatMap { live.unitTickets[$0] }
        let provenance = MeasurementProvenance(
            runtime: runtime.runtimeProvenance,
            capture: mediaHost.captureProvenance,
            render: mediaHost.renderProvenance
        )
        sink(DuplexDiagnosticEvent(
            sessionID: live.liveSessionID,
            epoch: resolvedEpoch,
            unitSeq: unitSeq,
            engineTicket: resolvedTicket,
            provenance: provenance,
            kind: kind()
        ))
    }

    func enqueueTextAck(unitSeq: UInt64, epoch: UInt64) {
        guard live.isLiveNonEnded, epoch == live.currentEpoch else { return }
        guard !live.pendingTextAcks.contains(where: { $0.unitSeq == unitSeq && $0.epoch == epoch }) else { return }
        live.pendingTextAcks.append((unitSeq, epoch))
        scheduleTextAcks()
    }

    func scheduleTextAcks() {
        guard live.textAckTask == nil, !live.playbackControlInProgress, !live.liveClosing,
              !live.pendingTextAcks.isEmpty else { return }
        live.textAckTask = Task { [weak self] in
            guard let self else { return }
            defer { self.live.textAckTask = nil }
            do { try await self.drainTextAcks() } catch { self.lastRuntimeError = error.localizedDescription }
        }
    }

    func drainTextAcks() async throws {
        let session = live.liveSessionID
        while let item = live.pendingTextAcks.first, session == live.liveSessionID {
            live.pendingTextAcks.removeFirst()
            guard item.epoch == live.currentEpoch else { continue }
            do {
                try await runtime.ackText(unitSeq: item.unitSeq, epoch: item.epoch)
            } catch {
                if session == live.liveSessionID, item.epoch == live.currentEpoch,
                   live.pendingTextAcks.first?.unitSeq != item.unitSeq {
                    live.pendingTextAcks.insert(item, at: 0)
                }
                throw error
            }
        }
    }

    func stopPlaybackAndFlushAcks() async throws {
        flushMediaPlayback()
        _ = await live.inputTask?.result
        await live.playbackAckTask?.value
        try await drainPlaybackAcks()
        await live.textAckTask?.value
        try await drainTextAcks()
    }

    func finishPlaybackControl(beforeSchedule: (@MainActor () -> Void)? = nil) {
        live.playbackControlInProgress = false
        beforeSchedule?()
        let waiters = live.controlWaiters
        live.controlWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
        scheduleInputPush()
        schedulePlaybackAcks()
        scheduleTextAcks()
    }

    func acceptMetricsUnit(_ seq: UInt64?) -> Bool {
        let prev = telemetry.currentMetricsUnit
        guard telemetry.acceptMetricsUnit(seq) else { return false }
        if let seq, seq != prev { live.currentVisionFrame = nil }
        return true
    }
}
