import Foundation
@testable import SidelampDuplexCore

/// Deterministic runtime that stages still frames until paired with the next audio unit.
@MainActor
final class PairedStillFakeRuntime: AssistantRuntime {
    let capabilities: Set<RuntimeCapability> = [.liveVoice, .visionStillFrame, .turnBasedText]
    let pairsStillWithAudio = true
    var onEvent: (@MainActor (RuntimeEvent) -> Void)?
    var grantInitialCredit: Bool
    var autoGrantNextCredit: Bool
    private(set) var epoch: UInt64 = 0
    private(set) var nextSeq: UInt64 = 1
    private(set) var pushedAudio: [(pcm: Data, image: Data?, forceListen: Bool)] = []

    init(grantInitialCredit: Bool = true, autoGrantNextCredit: Bool = true) {
        self.grantInitialCredit = grantInitialCredit
        self.autoGrantNextCredit = autoGrantNextCredit
    }

    func loadBundle(_ request: BundleLoadRequest) async throws {
        onEvent?(.bundleReady(modelName: request.modelFilename, helperFootprintBytes: nil))
    }

    func unloadBundle() async throws {
        onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
    }

    func startLiveSession(_ request: SessionStartRequest) async throws {
        epoch = 0
        nextSeq = 1
        onEvent?(.sessionReady(sessionID: request.sessionID, kv: nil, helperFootprintBytes: nil, epoch: 0))
        if grantInitialCredit {
            onEvent?(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: 0))
        }
    }

    func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool) async throws {
        pushedAudio.append((pcm16k, imageJPEG, forceListen))
        let seq = nextSeq
        nextSeq += 1
        onEvent?(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: seq, epoch: epoch))
        if autoGrantNextCredit {
            onEvent?(.inputCredit(nextUnitSeq: nextSeq, prefetch: false, epoch: epoch))
        }
    }

    func interrupt() async throws {
        epoch += 1
        nextSeq = 1
        onEvent?(.interrupted(newEpoch: epoch))
        onEvent?(.inputCredit(nextUnitSeq: 1, prefetch: false, epoch: epoch))
    }

    func setForceListen(_ enabled: Bool) async throws {}
    func updateLiveParams(listenProbScale: Double) async throws {}
    func suspend() async throws { onEvent?(.suspended(kv: nil)) }
    func resume() async throws { onEvent?(.resumed(kv: nil, helperFootprintBytes: nil)) }
    func finish() async throws { onEvent?(.closed(sessionID: "paired", summary: nil, helperFootprintBytes: nil)) }
    func abortAndTerminate() {}

    func selectModelProfile(_ profile: ModelProfile) async throws {
        onEvent?(.bundleReady(modelName: profile.displayName, helperFootprintBytes: nil))
    }
}
