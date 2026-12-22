import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI
import Testing
import UniformTypeIdentifiers
@testable import SidelampDuplexUI

@MainActor
@Suite("UI Capability Gating & Inspector Honesty")
struct UICapabilityGatingTests {
    @Test("PerformanceMonitorView hides omni-turnbased-helper row when runtime is in-process")
    func performanceMonitorHelperRowGating() {
        let inProcessStore = DuplexSessionStore(
            runtime: UIStubRuntime(usesSeparateSpecialistProcess: false),
            mediaHost: PreviewMediaHost(),
            platformVerified: Set(RuntimeCapability.allCases)
        )
        #expect(PerformanceMonitorView.showsHelperProcessRow(in: inProcessStore) == false)

        let helperStore = DuplexSessionStore(
            runtime: UIStubRuntime(usesSeparateSpecialistProcess: true),
            mediaHost: PreviewMediaHost(),
            platformVerified: Set(RuntimeCapability.allCases)
        )
        #expect(PerformanceMonitorView.showsHelperProcessRow(in: helperStore) == true)
    }

    @Test("QuietInspectorView renders single honest wall-clock bar when only msUnitWall is measured")
    func inspectorWallClockOnlyFallback() {
        let theme = SidelampThemePalette.palette(surfaceID: "plain", accentID: "celadon")
        let wallOnly = LiveUnitMetrics(msUnitWall: 312.5, rtf: 0.3125)
        let result = InspectorWaterfallSection.liveStages(for: wallOnly, technical: true, theme: theme)
        #expect(result.isWallClockOnly == true)
        #expect(result.segments.count == 1)
        #expect(result.segments[0].value == 312.5)

        let staged = LiveUnitMetrics(msEncode: 40, msLlmDecode: 120, msTalker: 60, msWaveform: 50, msUnitWall: 270)
        let stagedResult = InspectorWaterfallSection.liveStages(for: staged, technical: true, theme: theme)
        #expect(stagedResult.isWallClockOnly == false)
        #expect(stagedResult.segments.count == 4)

        let empty = InspectorWaterfallSection.liveStages(for: LiveUnitMetrics(), technical: false, theme: theme)
        #expect(empty.segments.isEmpty)
    }

    @Test("UnifiedWorkspaceComposer gates PDF picker & drag-drop on supportsDocumentAttachments and surfaces needsContextReminder")
    func composerPDFAndContextReminderGating() async throws {
        #expect(UnifiedWorkspaceComposer.allowedAttachmentTypes(isTurnBasedMode: true, supportsDocumentAttachments: false) == [.image])
        #expect(UnifiedWorkspaceComposer.allowedAttachmentTypes(isTurnBasedMode: true, supportsDocumentAttachments: true) == [.image, .pdf])
        #expect(UnifiedWorkspaceComposer.allowedAttachmentTypes(isTurnBasedMode: false, supportsDocumentAttachments: true) == [.image])

        #expect(UnifiedWorkspaceComposer.acceptsDroppedType(.pdf, supportsDocumentAttachments: false) == false)
        #expect(UnifiedWorkspaceComposer.acceptsDroppedType(.png, supportsDocumentAttachments: false) == true)
        #expect(UnifiedWorkspaceComposer.acceptsDroppedType(.pdf, supportsDocumentAttachments: true) == true)

        let runtime = UIStubRuntime()
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: PreviewMediaHost(),
            platformVerified: Set(RuntimeCapability.allCases),
            deviceMemoryBytes: 32 << 30
        )
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        #expect(UnifiedWorkspaceComposer.showsContextReminderBanner(in: store) == false)

        runtime.onEvent?(.contextReset(epoch: 1))
        #expect(UnifiedWorkspaceComposer.showsContextReminderBanner(in: store) == true)

        runtime.onEvent?(.decision(kind: .speak, text: "收到", kv: nil, metrics: nil, unitSeq: 1, epoch: 1))
        #expect(UnifiedWorkspaceComposer.showsContextReminderBanner(in: store) == false)
    }

    @Test("LivePresenceStage switches barge-in hint on autoBargeInEnabled and gates away reminder copy on supportsReminders")
    func presenceStageBargeInAndReminderGating() async throws {
        func makeLiveStore(supportsReminders: Bool) async throws -> (UIStubRuntime, DuplexSessionStore) {
            let runtime = UIStubRuntime(supportsReminders: supportsReminders)
            let store = DuplexSessionStore(
                runtime: runtime,
                mediaHost: PreviewMediaHost(),
                platformVerified: Set(RuntimeCapability.allCases),
                deviceMemoryBytes: 32 << 30
            )
            try await store.switchModel(to: ModelCatalog.omni5)
            try await store.startLiveSession()
            return (runtime, store)
        }

        let (runtime, store) = try await makeLiveStore(supportsReminders: false)
        let (reminderRuntime, reminderStore) = try await makeLiveStore(supportsReminders: true)

        store.autoBargeInEnabled = true
        let listenAuto = LivePresenceStage.hint(for: store, isPushToListen: false, isMicOff: false)
        store.autoBargeInEnabled = false
        let listenManual = LivePresenceStage.hint(for: store, isPushToListen: false, isMicOff: false)
        #expect(listenAuto != nil && listenManual != nil && listenAuto != listenManual)

        runtime.onEvent?(.decision(kind: .speak, text: "你好", kv: nil, metrics: nil, unitSeq: 1, epoch: 1))
        let respondManual = LivePresenceStage.hint(for: store, isPushToListen: false, isMicOff: false)
        store.autoBargeInEnabled = true
        let respondAuto = LivePresenceStage.hint(for: store, isPushToListen: false, isMicOff: false)
        #expect(respondAuto != nil && respondManual != nil && respondAuto != respondManual)

        // Away state copy changes based on supportsReminders capability.
        let now = Date.now
        for (rt, target) in [(runtime, store), (reminderRuntime, reminderStore)] {
            rt.onEvent?(.decision(kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 2, epoch: 1))
            try target.setPresenceSensingEnabled(true)
            target.applyDeskPresenceObservation(DeskPresenceObservation(personDetected: false, observedAt: now.addingTimeInterval(-30)))
            target.applyDeskPresenceObservation(DeskPresenceObservation(personDetected: false, observedAt: now))
        }
        #expect(store.turnState == .away && reminderStore.turnState == .away)
        let awayNoReminders = LivePresenceStage.hint(for: store, isPushToListen: false, isMicOff: false)
        let awayWithReminders = LivePresenceStage.hint(for: reminderStore, isPushToListen: false, isMicOff: false)
        #expect(awayNoReminders != nil && awayWithReminders != nil && awayNoReminders != awayWithReminders)
    }

    @Test("WelcomeOnboardingSheet footer links follow AppLinks open-source and hidden configurations")
    func onboardingFooterLinksFollowAppLinks() {
        let repo = URL(string: "https://github.com/tc-mb/llama.cpp-omni")!
        let license = URL(string: "https://github.com/tc-mb/llama.cpp-omni/blob/main/LICENSE")!
        let openSource = AppLinks.Configuration.openSourceRepository(home: repo, license: license)
        let links = WelcomeOnboardingSheet.footerLinks(for: openSource)
        #expect(links.map(\.url) == [repo, license])
        #expect(links.allSatisfy { $0.url.host != "example.com" })

        #expect(WelcomeOnboardingSheet.footerLinks(for: .hidden).isEmpty)
        #expect(WelcomeOnboardingSheet.footerLinks(for: .placeholder).count == 2)
    }

    @Test("In-process specialist uses appBytes for totalMeasuredWorkloadBytes, measuredResidentBytes, and turn telemetry without helperBytes")
    func inProcessSpecialistMeasuredMemoryUsesAppBytes() async throws {
        let runtime = UIStubRuntime(usesSeparateSpecialistProcess: false)
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: PreviewMediaHost(),
            platformVerified: Set(RuntimeCapability.allCases),
            deviceMemoryBytes: 32 << 30
        )
        try await store.switchModel(to: ModelCatalog.vision1B)
        store.refreshAppFootprint()
        let appBytes = try #require(store.footprint.appBytes)
        #expect(store.footprint.helperBytes == nil)

        // Specialist runtime update must NOT populate helperBytes when in-process.
        runtime.onEvent?(.specialistRuntimeUpdated(SpecialistRuntimeTelemetry(
            modelID: ModelCatalog.vision1B.id,
            modelName: ModelCatalog.vision1B.displayName,
            lesActive: false,
            footprintAfterParkBytes: 999_999_999
        )))
        #expect(store.footprint.helperBytes == nil)

        // Solo in-process specialist reports appBytes for both total workload and model row.
        #expect(InstrumentText.totalMeasuredWorkloadBytes(in: store) == store.footprint.appBytes)
        #expect(InstrumentText.measuredResidentBytes(for: ModelCatalog.vision1B, in: store) == store.footprint.appBytes)
        #expect(InstrumentText.totalMeasuredWorkloadBytes(in: store) ?? 0 >= appBytes / 2)

        // Turn completion records appBytes in telemetryHistory without polluting helperBytes.
        store.draftText = "hi"
        try await store.sendDraftMessage()
        let assistantID = try #require(store.messages.last?.id)
        runtime.onEvent?(.turnCompleted(
            messageID: assistantID,
            metrics: TurnMetrics(ttftMs: 42, tokensPerSec: 38.5),
            footprintBytes: 888_888_888
        ))
        #expect(store.footprint.helperBytes == nil)
        #expect(store.telemetryHistory.last?.memoryBytes == store.footprint.appBytes)
    }
}
