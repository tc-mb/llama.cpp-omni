import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("Specialist Dispatch Trace (I12), Co-Residency & Sidelamp Copy")
struct SpecialistDispatchAndCoResidencyTests {
    @Test("I12: specialist dispatch trace is default-visible even when isDeveloperMode is false and omits unmeasured duration")
    func testDefaultVisibleSpecialistDispatchDecoupledFromDeveloperMode() async throws {
        try await withTempDirectory("sidelamp-dispatch") { dir in
            let runtime = FakeAssistantRuntime()
            runtime.supportsCoResidentSpecialists = true
            let store = DuplexSessionStore(
                runtime: runtime,
                mediaHost: FakeMediaHost(),
                platformVerified: runtime.capabilities,
                selectedModel: ModelCatalog.omni5,
                deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB,
                conversationsDirectory: dir
            )

            // Keep isDeveloperMode explicitly FALSE (default user view).
            #expect(store.isDeveloperMode == false)

            // Load Omni duplex model first.
            try await store.loadModel(
                BundleLoadRequest(
                    directoryURL: URL(fileURLWithPath: "/tmp/models"),
                    modelFilename: "MiniCPM-o-5-Q3mix-p45-LES.gguf",
                    params: store.params
                )
            )
            #expect(store.selectedModel == ModelCatalog.omni5)
            #expect(store.residentModelIDs.contains(ModelCatalog.omni5.id))

            // Dispatch MiniCPM-V 4.7 without unloading resident Omni!
            let attachment = TurnAttachment(filename: "screen-crop.png", kind: .image, byteCount: 8192)
            let dispatchedStep = try await store.dispatchSpecialistTurn(
                specialist: ModelCatalog.vision35B,
                taskDescription: "细看局部画面",
                prompt: "右上角这行报错写着什么？",
                attachments: [attachment]
            )

            // Resident Omni was NOT unloaded (co-resident 32 GiB+ path).
            #expect(runtime.unloadCount == 0)
            #expect(store.selectedModel == ModelCatalog.omni5)
            #expect(store.residentModelIDs.contains(ModelCatalog.omni5.id))
            #expect(runtime.dispatchedSpecialists.count == 1)
            #expect(runtime.dispatchedSpecialists[0].specialist.id == ModelCatalog.vision35B.id)

            // Streaming reply immediately exposes lightweight dispatch summary while isDeveloperMode == false.
            let streamingReply = try #require(store.messages.last)
            #expect(streamingReply.dispatchSteps.first?.id == dispatchedStep.id)
            #expect(streamingReply.dispatchSteps.first?.readiness == .running)
            #expect(streamingReply.visibleDispatchSummary == "正在请 MiniCPM-V 4.7 细看局部画面…")
            #expect(store.visibleDispatchTrace(for: streamingReply)?.isVisibleByDefault == true)

            // Complete the specialist turn with no timing numbers -> durationMs must stay nil (never padded with 0).
            runtime.emit(.turnTextDelta(messageID: streamingReply.id, delta: "报错为 EXC_BAD_INSTRUCTION。", isThinking: false))
            runtime.emit(.turnCompleted(messageID: streamingReply.id, metrics: TurnMetrics(), footprintBytes: nil))

            let completedReply = try #require(store.messages.last)
            let finalStep = try #require(completedReply.dispatchSteps.first)
            #expect(finalStep.readiness == .completed)
            #expect(finalStep.modelID == ModelCatalog.vision35B.id)
            #expect(finalStep.actionSummary == "已请 MiniCPM-V 4.7 细看局部画面")
            #expect(finalStep.durationMs == nil)
            #expect(completedReply.visibleDispatchSummary == "已请 MiniCPM-V 4.7 细看局部画面")
            #expect(store.visibleDispatchTrace(for: completedReply)?.displaySteps.count == 1)

            // Verify persistence round-trip & trace.jsonl recording.
            let convID = store.activeConversationID
            let reloaded = try #require(store.conversation.persistence.loadDocument(id: convID))
            let persistedReply = reloaded.timeline.compactMap { entry -> TurnMessage? in
                if case .turnMessage(let msg) = entry, msg.role == .assistant { return msg }
                return nil
            }.last
            #expect(persistedReply?.visibleDispatchSummary == "已请 MiniCPM-V 4.7 细看局部画面")
            #expect(persistedReply?.dispatchSteps.first?.durationMs == nil)

            let traceURL = try #require(store.conversation.persistence.traceURL(for: convID))
            let traceText = try String(contentsOf: traceURL, encoding: .utf8)
            #expect(traceText.contains("specialistDispatched"))
            #expect(traceText.contains(ModelCatalog.vision35B.id))
        }
    }

    @Test("Co-resident switchModel preserves resident Omni while single-slot runtime still unloads")
    func testCoResidentSwitchPreservesOmniWhileSingleSlotUnloads() async throws {
        // Co-resident runtime keeps Omni resident without calling unloadBundle().
        let coRuntime = FakeAssistantRuntime()
        coRuntime.supportsCoResidentSpecialists = true
        let coStore = DuplexSessionStore(
            runtime: coRuntime,
            mediaHost: FakeMediaHost(),
            platformVerified: coRuntime.capabilities,
            deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB
        )
        try await coStore.loadModel(.init(directoryURL: URL(fileURLWithPath: "/tmp/m"), modelFilename: "o.gguf", params: coStore.params))
        try await coStore.switchModel(to: ModelCatalog.text15B)
        #expect(coRuntime.unloadCount == 0)
        #expect(coStore.selectedModel == ModelCatalog.text15B)
        #expect(coStore.residentModelIDs.contains(ModelCatalog.omni5.id))
        #expect(coStore.residentModelIDs.contains(ModelCatalog.text15B.id))

        // Specialist -> Specialist switch must STILL preserve co-resident Omni without unloading it!
        try await coStore.switchModel(to: ModelCatalog.vision35B)
        #expect(coRuntime.unloadCount == 0)
        #expect(coStore.selectedModel == ModelCatalog.vision35B)
        #expect(coStore.residentModelIDs.contains(ModelCatalog.omni5.id))
        #expect(coStore.residentModelIDs.contains(ModelCatalog.vision35B.id))

        try await coStore.switchModel(to: ModelCatalog.ocr10)
        #expect(coRuntime.unloadCount == 0)
        #expect(coStore.selectedModel == ModelCatalog.ocr10)
        #expect(coStore.residentModelIDs.contains(ModelCatalog.omni5.id))
        #expect(coStore.residentModelIDs.contains(ModelCatalog.ocr10.id))
        coRuntime.emit(.residentModelReleased(id: ModelCatalog.omni5.id))
        #expect(coStore.residentModelIDs == [ModelCatalog.ocr10.id] && coStore.isModelLoaded)

        // Switching back to Omni keeps the co-resident specialist loaded.
        try await coStore.switchModel(to: ModelCatalog.omni5)
        #expect(coStore.selectedModel.id == ModelCatalog.omni5.id)
        #expect(coStore.residentModelIDs.contains(ModelCatalog.omni5.id))
        #expect(coStore.residentModelIDs.contains(ModelCatalog.ocr10.id))

        // Single-slot runtime (default) still enforces unloadBundle() before switching.
        let singleRuntime = FakeAssistantRuntime()
        #expect(singleRuntime.supportsCoResidentSpecialists == false)
        let singleStore = DuplexSessionStore(
            runtime: singleRuntime,
            mediaHost: FakeMediaHost(),
            platformVerified: singleRuntime.capabilities,
            deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB
        )
        try await singleStore.loadModel(.init(directoryURL: URL(fileURLWithPath: "/tmp/m"), modelFilename: "o.gguf", params: singleStore.params))
        try await singleStore.switchModel(to: ModelCatalog.ocr10)
        #expect(singleRuntime.unloadCount == 1)
        #expect(singleStore.residentModelIDs == [ModelCatalog.ocr10.id])
    }

    @Test("Cancelling a specialist turn marks step cancelled (I4) and temp chat keeps dispatch trace in memory only (I5)")
    func testSpecialistDispatchCancelAndI5Isolation() async throws {
        try await withTempDirectory("sidelamp-dispatch-i5") { dir in
            let runtime = FakeAssistantRuntime()
            runtime.supportsCoResidentSpecialists = true
            let store = DuplexSessionStore(
                runtime: runtime,
                mediaHost: FakeMediaHost(),
                platformVerified: runtime.capabilities,
                deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB,
                conversationsDirectory: dir
            )
            try await store.loadModel(.init(directoryURL: URL(fileURLWithPath: "/tmp/m"), modelFilename: "o.gguf", params: store.params))
            try store.toggleTemporaryConversation()

            _ = try await store.dispatchSpecialistTurn(
                specialist: ModelCatalog.ocr10,
                taskDescription: "提取表格",
                prompt: "把这张票据转成表格",
                attachments: [TurnAttachment(filename: "receipt.png", kind: .image, byteCount: 1024)]
            )
            await store.cancelTurnGeneration()
            let cancelled = try #require(store.messages.last)
            #expect(cancelled.wasCancelled)
            #expect(cancelled.dispatchSteps.first?.readiness == .cancelled)
            #expect(cancelled.visibleDispatchSummary == "已取消 MiniCPM-OCR 提取表格")
            #expect(!FileManager.default.fileExists(atPath: dir.path))
        }
    }

    @Test("Legacy TurnMessage JSON without dispatchSteps decodes cleanly")
    func testLegacyTurnMessageDecoding() throws {
        let json = """
        {"id":"\(UUID())","role":"assistant","modelID":"minicpm-omni-5","modelShortName":"O5",
         "text":"你好","attachments":[],"isStreaming":false,"wasCancelled":false,"createdAt":"2026-01-01T00:00:00Z"}
        """
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let decoded = try decoder.decode(TurnMessage.self, from: Data(json.utf8))
        #expect(decoded.dispatchSteps.isEmpty)
        #expect(decoded.actionTrace == nil)
        #expect(decoded.visibleDispatchSummary == nil)
    }

    @Test("Listen modes avoid the presence-mode name and turn status labels stay distinct")
    func testListenModeAndTurnStatusUniqueness() {
        let modes = [RuntimeCopy.liveListenModeTitle(pushToTalk: false), RuntimeCopy.liveListenModeTitle(pushToTalk: true)]
        #expect(!modes.contains(RuntimeCopy.presenceModeTitle(.continuousAmbient)))
        #expect(Set(LiveTurnState.allCases.map(RuntimeCopy.turnStatus)).count == LiveTurnState.allCases.count)
    }
}
