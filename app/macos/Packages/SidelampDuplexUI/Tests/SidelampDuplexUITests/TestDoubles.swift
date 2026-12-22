import AppKit
import Foundation
import SidelampDuplexCore
import SwiftUI
@testable import SidelampDuplexUI

@MainActor
final class UIStubRuntime: AssistantRuntime {
    var capabilities: Set<RuntimeCapability>
    var supportsCoResidentSpecialists: Bool
    var usesSeparateSpecialistProcess: Bool
    var supportsReminders: Bool
    var supportsDocumentAttachments: Bool
    var onEvent: (@MainActor (RuntimeEvent) -> Void)?

    init(
        capabilities: Set<RuntimeCapability> = [
            .localDirectoryImport, .liveVoice, .autoBargeIn,
            .turnBasedText, .turnBasedVisionDocs, .visionStillFrame,
        ],
        supportsCoResidentSpecialists: Bool = false,
        usesSeparateSpecialistProcess: Bool = false,
        supportsReminders: Bool = false,
        supportsDocumentAttachments: Bool = false
    ) {
        self.capabilities = capabilities
        self.supportsCoResidentSpecialists = supportsCoResidentSpecialists
        self.usesSeparateSpecialistProcess = usesSeparateSpecialistProcess
        self.supportsReminders = supportsReminders
        self.supportsDocumentAttachments = supportsDocumentAttachments
    }

    func loadBundle(_ request: BundleLoadRequest) async throws {
        onEvent?(.bundleReady(modelName: request.modelFilename, helperFootprintBytes: nil))
    }

    func unloadBundle() async throws {
        onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
    }

    func startLiveSession(_ request: SessionStartRequest) async throws {
        onEvent?(.sessionReady(sessionID: request.sessionID, kv: nil, helperFootprintBytes: nil, epoch: 1))
    }

    func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool) async throws {}
    func interrupt() async throws {}
    func setForceListen(_ enabled: Bool) async throws {}
    func updateLiveParams(listenProbScale: Double) async throws {}
    func suspend() async throws {}
    func resume() async throws {}
    func finish() async throws {}
    func abortAndTerminate() async {}

    func selectModelProfile(_ profile: ModelProfile) async throws {
        onEvent?(.bundleReady(modelName: profile.displayName, helperFootprintBytes: nil))
    }

    func sendTurnMessage(_ request: TurnMessageRequest) async throws {}
}

@MainActor
func measureHosted<V: View>(_ view: V, sizingOptions: NSHostingSizingOptions = []) -> CGSize {
    let host = NSHostingView(rootView: view)
    if !sizingOptions.isEmpty {
        host.sizingOptions = sizingOptions
    }
    return host.fittingSize
}
