import Foundation
import SidelampDesign
import SidelampDuplexCore
@testable import SidelampDuplexUI
import Testing

@Suite("UI Telemetry and Presentation Tests")
struct UITelemetryAndPresentationTests {
    @Test("ActionTraceGroupView maps TurnActionTrace honestly without fabricating 0 ms")
    @MainActor
    func specialistDispatchRowMapping() {
        let visionStep = SpecialistDispatchStep.forProfile(
            ModelCatalog.vision35B,
            taskDescription: "细看局部画面",
            detail: "检查右侧终端报错细节",
            readiness: .completed,
            durationMs: nil
        )
        let fallbackStep = SpecialistDispatchStep.forProfile(
            ModelCatalog.ocr10,
            taskDescription: "提取表格",
            readiness: .fallback,
            durationMs: nil
        )
        let message = TurnMessage(
            role: .assistant,
            modelID: ModelCatalog.omni5.id,
            modelShortName: ModelCatalog.omni5.shortName,
            text: "已整理完细节。",
            dispatchSteps: [visionStep, fallbackStep]
        )

        let trace = message.effectiveActionTrace
        #expect(trace != nil)
        #expect(trace?.isVisibleByDefault == true)
        #expect(message.visibleDispatchSummary?.contains("MiniCPM-OCR") == true)

        let rows = ActionTraceGroupView.stepRows(from: trace!)
        #expect(rows.count == 2)
        #expect(rows[0].label.contains(visionStep.modelDisplayName))
        #expect(rows[0].label.contains("细看局部画面"))
        #expect(!rows[0].detail.isEmpty)
        #expect(!rows[0].detail.contains("0 ms"))
        #expect(rows[1].readiness == .fallback)
    }

    @Test("CompanionHUDView L1 capture channels track 4 channels and stay empty when not capturing")
    @MainActor
    func hudL1CaptureChannelTruth() throws {
        let runtime = UIStubRuntime()
        let media = PreviewMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media)

        // Standby: zero L1 channels.
        #expect(CompanionHUDView.activeCaptureChannels(for: store).isEmpty)

        // Standby + camera presence sensing -> L1 reports [.camera] honestly.
        try store.setPresenceSensingEnabled(true)
        media.captureTruth.cameraSending = true
        media.onCaptureTruthChanged?(media.captureTruth)
        #expect(CompanionHUDView.activeCaptureChannels(for: store) == [.camera])
        try store.setPresenceSensingEnabled(false)
        media.captureTruth.cameraSending = false
        media.onCaptureTruthChanged?(media.captureTruth)

        // Continuous ambient with active mic + system audio capture -> reports both cleanly.
        store.setPresenceMode(.continuousAmbient)
        media.captureTruth = HardwareCaptureTruth(micCapturing: true, screenSending: false, cameraSending: false, systemAudioCapturing: true)
        media.onCaptureTruthChanged?(media.captureTruth)
        #expect(CompanionHUDView.activeCaptureChannels(for: store) == [.microphone, .systemAudio])

        // Audio contention yield immediately extinguishes L1 capture signal.
        store.handleAudioContentionChanged(active: true, sourceName: "Zoom")
        #expect(CompanionHUDView.activeCaptureChannels(for: store).isEmpty)
    }

    @Test("GenerationSwitchGuard always confirms leaving non-empty temporary chats even when skipConfirmation is set")
    @MainActor
    func generationSwitchGuardProtectsNonEmptyTemporaryChat() throws {
        let suiteName = "sidelamp.test.guard.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set(true, forKey: GenerationSwitchGuard.skipConfirmationKey)

        let store = DuplexSessionStore(runtime: UIStubRuntime(), mediaHost: PreviewMediaHost())
        let guardObj = GenerationSwitchGuard(store: store, defaults: defaults)

        // Empty temporary chat leaves immediately without prompt.
        try store.createNewConversation(isTemporary: true)
        var navigated = false
        guardObj.perform { navigated = true }
        #expect(navigated)
        #expect(!guardObj.isConfirming)

        // Non-empty temporary chat ALWAYS prompts even when skipConfirmationKey == true.
        store.draftText = "敏感草稿"
        navigated = false
        guardObj.perform { navigated = true }
        #expect(!navigated)
        #expect(guardObj.confirmationKind == .leaveTemporary(alsoGenerating: false))
        guardObj.confirm(suppressFutureConfirmations: false)
        #expect(navigated)
        #expect(!guardObj.isConfirming)
    }

    @Test("InstrumentText uses measured in-process appBytes for loaded O5 instead of static estimate")
    @MainActor
    func inProcessOmni5UsesMeasuredAppFootprint() async throws {
        let runtime = UIStubRuntime()
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: PreviewMediaHost(),
            platformVerified: runtime.capabilities,
            deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB
        )
        #expect(store.selectedModel.id == ModelCatalog.omni5.id)
        // Simulate in-process O5 load (helperFootprintBytes == nil, real appBytes sampled from host process).
        runtime.onEvent?(.bundleReady(modelName: "MiniCPM-o-5-Q3mix-p45-LES.gguf", helperFootprintBytes: nil))

        let measured = InstrumentText.measuredResidentBytes(for: ModelCatalog.omni5, in: store)
        #expect(measured != nil)
        #expect(measured == store.footprint.appBytes)

        let summary = InstrumentText.loadSummary(in: store)
        #expect(summary.severity == .nominal)
        #expect((summary.fraction ?? 1.0) < 0.85)
    }

    @Test("Co-resident O5 + specialist exposes measured footprint per model and sums workload truthfully")
    @MainActor
    func coResidencyInstrumentTextAndDiagnosticsViews() async throws {
        let runtime = UIStubRuntime(
            supportsCoResidentSpecialists: true,
            usesSeparateSpecialistProcess: true
        )
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: PreviewMediaHost(),
            platformVerified: runtime.capabilities,
            deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB
        )
        runtime.onEvent?(.bundleReady(modelName: "MiniCPM-o-5-Q3mix-p45-LES.gguf", helperFootprintBytes: nil))
        let helperBytes: UInt64 = 2_000_000_000
        _ = try await store.dispatchSpecialistTurn(
            specialist: ModelCatalog.text15B,
            taskDescription: "总结",
            prompt: "简短总结"
        )
        let msgID = try #require(store.messages.last?.id)
        runtime.onEvent?(.specialistRuntimeUpdated(SpecialistRuntimeTelemetry(
            modelID: ModelCatalog.text15B.id,
            modelName: ModelCatalog.text15B.displayName,
            lesActive: true,
            moeSlotBank: 16,
            parkedExpertMemory: true
        )))
        runtime.onEvent?(.turnCompleted(
            messageID: msgID,
            metrics: TurnMetrics(prefillMs: 50, decodeMs: 150, ttftMs: 60, tokensPerSec: 40, outputTokens: 16),
            footprintBytes: helperBytes
        ))

        let o5Bytes = try #require(InstrumentText.measuredResidentBytes(for: ModelCatalog.omni5, in: store))
        let specBytes = try #require(InstrumentText.measuredResidentBytes(for: ModelCatalog.text15B, in: store))
        let totalBytes = try #require(InstrumentText.totalMeasuredWorkloadBytes(in: store))
        #expect(specBytes == helperBytes)
        #expect(totalBytes == o5Bytes + helperBytes)
    }

    @Test("Standalone non-live screenSending lights HUD L1 channels and composer status strip")
    @MainActor
    func nonLiveScreenSendingLightsComposerAndHUDL1() {
        let runtime = UIStubRuntime()
        let media = PreviewMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media)

        #expect(!store.isLiveNonEnded)
        #expect(CompanionHUDView.activeCaptureChannels(for: store).isEmpty)
        #expect(!UnifiedWorkspaceComposer.showsStatusStrip(for: store))

        media.captureTruth.screenSending = true
        media.onCaptureTruthChanged?(media.captureTruth)
        #expect(CompanionHUDView.activeCaptureChannels(for: store) == [.screen])
        #expect(UnifiedWorkspaceComposer.showsStatusStrip(for: store))
        #expect(!UnifiedWorkspaceComposer.showsPrimaryStatusBadge(for: store))

        media.captureTruth.screenSending = false
        media.onCaptureTruthChanged?(media.captureTruth)
        #expect(CompanionHUDView.activeCaptureChannels(for: store).isEmpty)
        #expect(!UnifiedWorkspaceComposer.showsStatusStrip(for: store))
    }

    @Test("PerformanceMonitorView formats active Token2Wav steps and pending reload state")
    @MainActor
    func performanceMonitorToken2WavReadout() {
        #expect(PerformanceMonitorView.token2WavStepsReadout(active: nil, configured: 10) == nil)
        #expect(PerformanceMonitorView.token2WavStepsReadout(active: 10, configured: nil) == "10-step")
        #expect(PerformanceMonitorView.token2WavStepsReadout(active: 10, configured: 10) == "10-step")
        #expect(PerformanceMonitorView.token2WavStepsReadout(active: 5, configured: 5) == "5-step")
        let pending = PerformanceMonitorView.token2WavStepsReadout(active: 10, configured: 5)
        #expect(pending != nil && pending != "10-step")
    }
}

/// Scoped `.serialized` because these two tests mutate the process-wide `CoreL10n` locale.
@Suite("UI Localization and Tool Presentation", .serialized)
struct UILocalizationAndPresentationTests {
    @Test("SidelampDuplexUI bundle switches localized strings and pluralization live between zh-Hans and en")
    func uiBundleLocalizationSwitchesLive() {
        let zhMorning = AmbientTimePeriod.morning.displayTitle
        let zhRemaining = DownloadText.remaining(30)
        let zhFinished = DownloadText.line(.finished)
        let zhOffline = DownloadText.line(.failed(.offline, received: 0, total: 100))
        let zhToolName = ToolCallPresentation.displayName(for: "get_current_time")

        CoreL10n.withLocale(Locale(identifier: "en")) {
            #expect(AmbientTimePeriod.morning.displayTitle != zhMorning)
            #expect(DownloadText.remaining(30) != zhRemaining)
            #expect(DownloadText.line(.finished) != zhFinished)
            #expect(DownloadText.line(.failed(.offline, received: 0, total: 100)) != zhOffline)
            #expect(ToolCallPresentation.displayName(for: "get_current_time") != zhToolName)
            #expect(LS("\(1) 段通话") != LS("\(2) 段通话"))
            #expect(LS("\(1) 张图") != LS("\(2) 张图"))
            #expect(LS("\(1) 份文档") != LS("\(2) 份文档"))
            #expect(LS("\(1) 条记录") != LS("\(2) 条记录"))
        }

        #expect(AmbientTimePeriod.morning.displayTitle == zhMorning)
        #expect(ToolCallPresentation.displayName(for: "get_current_time") == zhToolName)
    }

    @Test("ToolCallPresentation hides diagnostic-only rows outside dev mode, suppresses raw JSON and duplicate summaries, and formats JSON")
    func toolCallPresentationAndJSONFormatting() {
        let denied = LiveToolCallRecord(
            callID: "screen",
            name: "capture_screen_still",
            state: .failed,
            resultJSON: #"{"status":"error","error":"permission_denied"}"#,
            errorMessage: "Screen Recording permission is not granted."
        )
        let completedDup = LiveToolCallRecord(callID: "1", name: "get_current_time", state: .completed, summary: "已完成")
        #expect(!ToolCallPresentation.isDiagnosticOnly(completedDup))
        #expect(ToolCallPresentation.conciseSummary(for: completedDup) == nil)
        #expect(ToolCallPresentation.statusLabel(for: denied) != ToolCallPresentation.statusLabel(for: completedDup))
        #expect(ToolCallPresentation.conciseSummary(for: denied) != nil)

        let completedJSONSummary = LiveToolCallRecord(callID: "2", name: "get_current_time", state: .completed, summary: #"{"hour":15}"#)
        #expect(ToolCallPresentation.conciseSummary(for: completedJSONSummary) == nil)

        let completedPlain = LiveToolCallRecord(callID: "3", name: "get_current_time", state: .completed, summary: "15:00 · Asia/Shanghai")
        #expect(ToolCallPresentation.conciseSummary(for: completedPlain) == "15:00 · Asia/Shanghai")

        let cancelled = LiveToolCallRecord(
            callID: "4",
            name: "read_calendar_events",
            state: .cancelled,
            summary: "已取消工具调用",
            errorMessage: "新提问已打断"
        )
        #expect(ToolCallPresentation.statusLabel(for: cancelled) != ToolCallPresentation.statusLabel(for: denied))
        #expect(ToolCallPresentation.conciseSummary(for: cancelled) == "新提问已打断")

        let runningGeneric = LiveToolCallRecord(callID: "4b", name: "search_history", state: .running, summary: "正在调用工具…")
        #expect(ToolCallPresentation.conciseSummary(for: runningGeneric) == nil)

        let skipped = LiveToolCallRecord(
            callID: "5",
            name: "read_clipboard",
            state: .failed,
            diagnosticStatus: .midTurnSkipped,
            midTurnSkipped: true
        )
        #expect(ToolCallPresentation.isDiagnosticOnly(skipped))
        #expect(ToolCallPresentation.diagnosticTag(for: skipped.diagnosticStatus) == "mid_turn_skipped")

        let invalid = LiveToolCallRecord(callID: "6", name: "unknown_tool", state: .failed, diagnosticStatus: .invalidJSON)
        #expect(ToolCallPresentation.isDiagnosticOnly(invalid))
        #expect(ToolCallPresentation.diagnosticTag(for: invalid.diagnosticStatus) == "invalid_json")
        #expect(ToolCallPresentation.displayName(for: "unknown_tool") == "unknown_tool")

        let disabled = LiveToolCallRecord(
            callID: "7",
            name: "capture_screen_still",
            state: .failed,
            resultJSON: #"{"error":"channel_disabled"}"#
        )
        let zhDisabled = ToolCallPresentation.statusLabel(for: disabled)
        #expect(zhDisabled != ToolCallPresentation.statusLabel(for: denied))
        #expect(zhDisabled != ToolCallPresentation.statusLabel(for: cancelled))
        CoreL10n.withLocale(Locale(identifier: "en")) {
            #expect(ToolCallPresentation.statusLabel(for: disabled) != zhDisabled)
        }

        let archived = LiveToolCallRecord(
            callID: "8",
            name: "capture_screen_still",
            state: .failed,
            summary: "Channel disabled",
            errorMessage: "Channel 'screen' is disabled by the user in Settings."
        )
        #expect(ToolCallPresentation.statusLabel(for: archived) == zhDisabled)
        #expect(ToolCallPresentation.conciseSummary(for: archived) == nil)

        #expect(ToolCallJSONFormatter.pretty("{}") == "{}")
        #expect(ToolCallJSONFormatter.pretty("[]") == "[]")
        #expect(ToolCallJSONFormatter.pretty(#"{"arguments":{}}"#).contains("{}"))
        let pretty = ToolCallJSONFormatter.pretty(#"{"b":1,"a":"x/y"}"#)
        #expect(pretty.contains("\"a\" : \"x/y\""))
        #expect(pretty.contains("\"b\" : 1"))
        #expect(ToolCallJSONFormatter.pretty("not-json") == "not-json")
    }
}
