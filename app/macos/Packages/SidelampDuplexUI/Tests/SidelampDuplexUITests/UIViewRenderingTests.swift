import AppKit
import CoreGraphics
import Foundation
import SidelampDesign
import SidelampDuplexCore
@testable import SidelampDuplexUI
import SwiftUI
import Testing

@Suite("UI View Rendering Tests")
@MainActor
struct UIViewRenderingTests {
    @Test("LocalRedactionView normalizes masks relative to the aspect-fit image rect without letterbox drift")
    func localRedactionFittedRectNormalization() throws {
        // Portrait 400x800 image inside a 600x400 container -> aspect-fit image is 200x400 centered at x = 200.
        let imageRect = LocalRedactionView.fittedImageRect(
            imageSize: CGSize(width: 400, height: 800),
            in: CGSize(width: 600, height: 400)
        )
        #expect(imageRect == CGRect(x: 200, y: 0, width: 200, height: 400))

        // Dragging over the top-left quarter of the visible image maps exactly to (0, 0, 0.5, 0.25) in image space.
        let drag = CGRect(x: 200, y: 0, width: 100, height: 100)
        let normalized = try #require(LocalRedactionView.normalizeMaskRect(drag, inImageRect: imageRect))
        #expect(abs(normalized.minX - 0.0) < 0.001)
        #expect(abs(normalized.minY - 0.0) < 0.001)
        #expect(abs(normalized.width - 0.5) < 0.001)
        #expect(abs(normalized.height - 0.25) < 0.001)

        // Denormalizing round-trips back to the exact visible screen rect.
        let roundTrip = LocalRedactionView.denormalize(normalized, in: imageRect)
        #expect(abs(roundTrip.minX - 200) < 0.001)
        #expect(abs(roundTrip.width - 100) < 0.001)

        // Dragging completely inside the left letterbox margin produces nil (rejected).
        let letterboxOnly = CGRect(x: 10, y: 10, width: 80, height: 80)
        #expect(LocalRedactionView.normalizeMaskRect(letterboxOnly, inImageRect: imageRect) == nil)
    }

    @Test("Key Sidelamp views render cleanly without pinned container errors")
    func viewRenderSmokeCheck() {
        _ = NSApplication.shared
        let store = DuplexSessionStore(runtime: UIStubRuntime(), mediaHost: PreviewMediaHost())

        let trace = TurnActionTrace(specialistDispatches: [
            SpecialistDispatchStep.forProfile(ModelCatalog.vision35B, taskDescription: "细看局部画面", readiness: .completed)
        ])
        let reminder = ReminderItem(
            title: "10 分钟后检查构建结果",
            contextSnippet: "来自今日伴随流",
            tier: .shortContextual,
            fireAt: Date().addingTimeInterval(600),
            status: .pending,
            conversationID: store.ambientStreamID,
            conversationIsAmbientStream: true
        )

        // Pure SwiftUI views render directly via ImageRenderer.
        let pureViews = VStack(alignment: .leading, spacing: 12) {
            AmbientRhythmDividerView(model: AmbientRhythmDividerModel(label: "上午", timeTick: "09:30"))
            ActionTraceGroupView(trace: trace)
        }
        .padding(16)
        .frame(width: 480)
        .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: .light)

        let renderer = ImageRenderer(content: pureViews)
        renderer.scale = 2
        let image = renderer.cgImage
        #expect(image != nil)
        #expect((image?.width ?? 0) > 100)
        #expect((image?.height ?? 0) > 40)

        let collapsedSize = measureHosted(
            CompanionHUDView(store: store, isExpanded: .constant(false), onOpenMainWindow: {})
                .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: .light),
            sizingOptions: [.intrinsicContentSize]
        )
        #expect(collapsedSize.width > 100 && collapsedSize.width < 600)
        #expect(collapsedSize.height > 24 && collapsedSize.height < 100)

        let hudSize = measureHosted(
            CompanionHUDView(store: store, isExpanded: .constant(true), onOpenMainWindow: {})
                .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: .dark),
            sizingOptions: [.intrinsicContentSize]
        )
        #expect(hudSize.width > 180 && hudSize.width < 640)
        #expect(hudSize.height > 60 && hudSize.height < 420)

        let reminderSize = measureHosted(
            InlineReminderCardView(item: reminder, onSnoozeTenMinutes: {}, onComplete: {}, onCancel: {})
                .frame(width: 480)
                .sidelampTheme(surfaceID: "xuan", accentID: "celadon", appearance: .light)
        )
        #expect(reminderSize.width > 100)
        #expect(reminderSize.height > 40 && reminderSize.height < 220)

        let sidebarSize = measureHosted(
            ConversationSidebarView(store: store, onDeleteConversation: { _ in })
                .frame(width: 240, height: 520)
                .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: .light)
        )
        #expect(sidebarSize.width >= 200)
        #expect(sidebarSize.height >= 200)

        // Overlay strip + failed waiting/dispatch terminal states + retrievable collapsed confirmation strip.
        let now = Date.now
        store.presentOverlay(.attentionNoteProposal(note: "我分心刷手机时，轻声提醒我回到手头的事。"), at: now)
        _ = store.presentOverlay(
            .waitingTask(title: "正在整理要点", nextStepHint: "可以重试，或换用其他模型。"),
            timeoutSeconds: 5,
            at: now.addingTimeInterval(-10)
        )
        _ = store.presentOverlay(
            .reminderProposal(title: "提交周报", fireAt: now.addingTimeInterval(3600), tier: .shortContextual, contextSnippet: nil),
            timeoutSeconds: 5,
            at: now.addingTimeInterval(-10)
        )
        store.expireTimedOutOverlays(at: now)
        let failedTrace = TurnActionTrace(specialistDispatches: [
            SpecialistDispatchStep.forProfile(
                ModelCatalog.ocr10,
                taskDescription: "识别表格",
                detail: "等待超时，已停止等待。可以重试，或换用其他模型。",
                readiness: .failed
            )
        ])
        let overlaySize = measureHosted(
            VStack(alignment: .leading, spacing: 10) {
                ConversationOverlayStrip(store: store, onFailure: { _ in }, onOpenModelSwitcher: {})
                ActionTraceGroupView(trace: failedTrace, onOpenModelSwitcher: {})
                RetrievableCollapsedOverlaysStrip(store: store)
            }
            .padding(16)
            .frame(width: 520)
            .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: .light)
        )
        #expect(overlaySize.width > 200)
        #expect(overlaySize.height > 80)
    }

    @Test("UnifiedWorkspaceComposer and ToolCallTimelineRowView measure cleanly across O5 states")
    func unifiedComposerAndToolRowsRenderAcrossStates() async throws {
        _ = NSApplication.shared
        let scenarios: [PreviewScenario] = [.ready, .dormant, .writing, .live, .toolCalls, .toolCallsDev]
        for scenario in scenarios {
            let store = PreviewFixtures.makeStore(scenario)
            await PreviewFixtures.seedAsync(scenario, into: store)
            let scope = WorkspaceScope(store)
            let media = WorkspaceMediaAccess(bridge: .init(), store: store, scope: scope)
            let acquisition = ModelAcquisition(hasInstalledModels: true, hasDownloadSources: false, download: nil, importDirectory: nil, openSwitcher: {})
            let size = measureHosted(
                UnifiedWorkspaceComposer(
                    store: store,
                    media: media,
                    showImage: { _ in },
                    defaultDeepThinking: false,
                    showsContextRing: false,
                    quotedText: .constant(nil),
                    liveListenMode: nil,
                    onCaptureHDScreenFrame: nil,
                    onCaptureCameraFrame: nil,
                    onChooseHDImageFrame: { (Data(), "original.png") },
                    savedModelFolderName: nil,
                    acquisition: acquisition,
                    onLoadSavedModel: nil,
                    showsWaveform: true,
                    onFailure: { _ in }
                )
                .frame(width: 640)
                .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: .light)
            )
            #expect(size.width > 200)
            #expect(size.height > 48 && size.height < 260)
            await store.endLiveSession()
        }

        let keyframe = try #require(PreviewFixtures.ensureSampleBoundaryFramePath())
        let devRecord = LiveToolCallRecord(
            callID: "dev_1",
            name: "capture_screen_still",
            state: .completed,
            argumentsJSON: #"{"display":"main"}"#,
            resultJSON: #"{"width":240,"height":140}"#,
            sessionID: "sess-1234",
            originUnit: 3,
            epoch: 2,
            diagnosticStatus: .valid,
            rewrittenToListen: true,
            boundaryFramePath: keyframe,
            durationMs: 42.5
        )
        let rowSize = measureHosted(
            ToolCallTimelineRowView(record: devRecord, isDeveloperMode: true, initiallyExpanded: true)
                .frame(width: 520)
                .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: .light)
        )
        #expect(rowSize.width > 200)
        #expect(rowSize.height > 120)

        let stdSkipped = LiveToolCallRecord(callID: "skip_1", name: "read_clipboard", state: .failed, diagnosticStatus: .midTurnSkipped, midTurnSkipped: true)
        let hiddenSize = measureHosted(
            ToolCallTimelineRowView(record: stdSkipped, isDeveloperMode: false)
                .frame(width: 520)
                .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: .light)
        )
        #expect(hiddenSize.height == 0)
    }
}
