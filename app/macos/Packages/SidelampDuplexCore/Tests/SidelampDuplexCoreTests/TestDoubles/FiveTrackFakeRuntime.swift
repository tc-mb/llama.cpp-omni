import Foundation
@testable import SidelampDuplexCore

/// Deterministic five-track O5 runtime double supporting deferred input/control gates and replay traces.
@MainActor
final class FiveTrackFakeRuntime: AssistantRuntime {
    var capabilities: Set<RuntimeCapability> = [
        .liveVoice, .duplexTextInject, .visionStillFrame, .screenSharing, .autoBargeIn
    ]
    let pairsStillWithAudio = true
    var supportsFiveTrack = true
    var supportsTextOutput = true
    var onEvent: (@MainActor (RuntimeEvent) -> Void)?

    var autoReady = true
    var autoCredit = false
    var deferPush: (@MainActor (UInt64) async -> Void)?
    var deferPushEvent: (@MainActor (LiveInputEvent) async throws -> Void)?
    var deferSetForceListen: (@MainActor (Bool) async -> Void)?
    var deferInterrupt: (@MainActor () async throws -> Void)?
    var failNextPushEvent: (any Error)?
    var failNextPushAudio: (any Error)?
    var enforceForceListenMatch = false
    var activeForceListen = false
    var nextInterruptSurviving: [String] = []
    var nextInterruptErased: [String] = []
    var nextSuspendSurviving: [String] = []
    var onAckText: (@MainActor (UInt64, UInt64) -> Void)?

    private(set) var sessionID: String?
    private(set) var epoch: UInt64 = 1
    private(set) var startRequests: [SessionStartRequest] = []
    private(set) var pushedEvents: [LiveInputEvent] = []
    private(set) var pushedUnits: [(pcm: Data, image: Data?, forceListen: Bool, options: LiveUnitOptions)] = []
    private(set) var textAcks: [(unitSeq: UInt64, epoch: UInt64)] = []
    private(set) var interruptCount = 0
    private(set) var suspendCount = 0
    private(set) var finishCount = 0

    func loadBundle(_ request: BundleLoadRequest) async throws {
        onEvent?(.bundleReady(modelName: request.modelFilename, helperFootprintBytes: nil))
    }

    func unloadBundle() async throws {
        onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
    }

    func startLiveSession(_ request: SessionStartRequest) async throws {
        startRequests.append(request)
        sessionID = request.sessionID
        epoch = 1
        if autoReady {
            onEvent?(.sessionReady(sessionID: request.sessionID, kv: nil, helperFootprintBytes: nil, epoch: epoch))
            if autoCredit {
                onEvent?(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: epoch))
            }
        }
    }

    func pushInputEvent(_ event: LiveInputEvent) async throws {
        if let err = failNextPushEvent {
            failNextPushEvent = nil
            throw err
        }
        if let deferPushEvent {
            try await deferPushEvent(event)
        }
        pushedEvents.append(event)
    }

    func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool) async throws {
        try await pushAudioUnit(pcm16k, imageJPEG: imageJPEG, forceListen: forceListen, options: LiveUnitOptions())
    }

    func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool, options: LiveUnitOptions) async throws {
        if let err = failNextPushAudio {
            failNextPushAudio = nil
            throw err
        }
        if enforceForceListenMatch && forceListen != activeForceListen {
            throw StoreActionRejection.invalidState
        }
        let seq = UInt64(pushedUnits.count + 1)
        pushedUnits.append((pcm16k, imageJPEG, forceListen, options))
        if let deferPush {
            await deferPush(seq)
        }
    }

    func interrupt() async throws {
        interruptCount += 1
        if let deferInterrupt {
            try await deferInterrupt()
        }
        let prev = epoch
        epoch += 1
        let replay = ReplayTrace(
            mode: .checkpoint,
            confirmedThrough: 0,
            replayedUnits: 0,
            droppedSpeechUnits: 0,
            survivingToolCallIDs: nextInterruptSurviving,
            erasedToolCallIDs: nextInterruptErased
        )
        let trace = InterruptTrace(
            engineSession: 1,
            previousEngineEpoch: prev,
            newEngineEpoch: epoch,
            confirmedThrough: 0,
            interrupted: true,
            replay: replay
        )
        nextInterruptSurviving = []
        nextInterruptErased = []
        onEvent?(.interrupted(newEpoch: epoch, trace: trace))
        if autoCredit {
            onEvent?(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: epoch))
        }
    }

    func setForceListen(_ enabled: Bool) async throws {
        if let deferSetForceListen {
            await deferSetForceListen(enabled)
        }
        activeForceListen = enabled
        if enabled {
            let prev = epoch
            epoch += 1
            let replay = ReplayTrace(
                mode: .noop,
                confirmedThrough: 0,
                replayedUnits: 0,
                droppedSpeechUnits: 0,
                survivingToolCallIDs: nextInterruptSurviving,
                erasedToolCallIDs: nextInterruptErased
            )
            let trace = InterruptTrace(engineSession: 1, previousEngineEpoch: prev, newEngineEpoch: epoch, interrupted: true, replay: replay)
            nextInterruptSurviving = []
            nextInterruptErased = []
            onEvent?(.interrupted(newEpoch: epoch, trace: trace))
            if autoCredit {
                onEvent?(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: epoch))
            }
        }
    }

    func updateLiveParams(listenProbScale: Double) async throws {}

    func suspend() async throws {
        suspendCount += 1
        let prev = epoch
        epoch += 1
        let replay = ReplayTrace(
            mode: .noop,
            confirmedThrough: 0,
            replayedUnits: 0,
            droppedSpeechUnits: 0,
            survivingToolCallIDs: nextSuspendSurviving,
            erasedToolCallIDs: []
        )
        nextSuspendSurviving = []
        let trace = InterruptTrace(engineSession: 1, previousEngineEpoch: prev, newEngineEpoch: epoch, interrupted: true, replay: replay)
        onEvent?(.suspended(kv: nil, epoch: epoch, trace: trace))
    }

    func resume() async throws {
        onEvent?(.resumed(kv: nil, helperFootprintBytes: nil, epoch: epoch))
        if autoCredit {
            onEvent?(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: epoch))
        }
    }

    func finish() async throws {
        finishCount += 1
        if let id = sessionID {
            sessionID = nil
            onEvent?(.closed(sessionID: id, summary: nil, helperFootprintBytes: nil))
        }
    }

    func abortAndTerminate() async {}

    func ackText(unitSeq: UInt64, epoch: UInt64) async throws {
        textAcks.append((unitSeq, epoch))
        onAckText?(unitSeq, epoch)
        onEvent?(.textAcked(unitSeq: unitSeq, epoch: epoch))
    }

    func selectModelProfile(_ profile: ModelProfile) async throws {
        onEvent?(.bundleReady(modelName: profile.displayName, helperFootprintBytes: nil))
    }

    func emit(_ event: RuntimeEvent) { onEvent?(event) }
}
