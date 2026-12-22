import Foundation
import SidelampDuplexCore
@testable import SidelampDuplexUI
import Testing

/// Guards the Xcode Preview fixtures: if store gating changes, a scenario must fail here
/// instead of silently rendering an empty or wrong state in previews.
@MainActor
@Suite("Preview fixture scenarios reach their intended store states")
struct PreviewFixtureTests {
    private func seeded(_ scenario: PreviewScenario) async -> DuplexSessionStore {
        let store = PreviewFixtures.makeStore(scenario)
        await PreviewFixtures.seedAsync(scenario, into: store)
        return store
    }

    private static func isLoaded(_ store: DuplexSessionStore) -> Bool {
        if case .loaded = store.bundleState { return true }
        return false
    }

    private func waitUntil(
        timeout: Duration = .seconds(1),
        pollInterval: Duration = .milliseconds(5),
        _ condition: () -> Bool
    ) async -> Bool {
        let deadline = ContinuousClock.now + timeout
        while !condition(), ContinuousClock.now < deadline {
            try? await Task.sleep(for: pollInterval)
        }
        return condition()
    }

    nonisolated struct ScenarioExpectation: Sendable, CustomTestStringConvertible {
        let scenario: PreviewScenario
        let check: @MainActor @Sendable (DuplexSessionStore) -> Void

        var testDescription: String { scenario.rawValue }
    }

    nonisolated private static let scenarioMatrix: [ScenarioExpectation] = [
        .init(scenario: .noModel) { store in
            #expect(!isLoaded(store))
            #expect(store.timeline.isEmpty)
        },
        // Mirrors a real first launch: lands on the pinned Today stream with no topic chats.
        .init(scenario: .ready) { store in
            #expect(isLoaded(store))
            #expect(store.isViewingAmbientStream)
            #expect(store.conversations.isEmpty)
            #expect(store.timeline.isEmpty)
        },
        .init(scenario: .conversation) { store in
            #expect(isLoaded(store))
            #expect(store.isViewingAmbientStream)
            #expect(!store.messages.isEmpty)
            #expect(!store.conversations.isEmpty)
            #expect(!store.reminders.items.isEmpty)
            #expect(!store.isGeneratingTurn)
        },
        .init(scenario: .generating) { store in
            #expect(store.isGeneratingTurn)
            #expect(!store.isViewingAmbientStream)
            #expect(store.messages.last?.role == .assistant)
            #expect(store.messages.last?.isStreaming == true)
            #expect(store.messages.last?.text.isEmpty == false)
        },
        .init(scenario: .ambientConversation) { store in
            #expect(store.lifecycle == .active)
            #expect(store.liveSessionKind == .ambientListening)
            #expect(store.isConversationActive)
            #expect(store.turnState == .listening)
        },
        .init(scenario: .deskAway) { store in
            #expect(store.presenceSensingEnabled)
            #expect(store.hardwareCapture.cameraSending)
            #expect(store.deskPresence.isAway)
            #expect(store.turnState == .away)
        },
        .init(scenario: .dueReminder) { store in
            #expect(!store.activeDueReminderOverlays.isEmpty)
        },
        .init(scenario: .live) { store in
            #expect(store.lifecycle == .active)
            #expect(store.isLiveNonEnded)
        },
        .init(scenario: .dormant) { store in
            #expect(store.lifecycle == .active)
            #expect(!store.micOn)
            #expect(store.isDormant)
            #expect(!store.isWriting)
            #expect(!store.isToolRunning)
        },
        .init(scenario: .writing) { store in
            #expect(store.lifecycle == .active)
            #expect(!store.micOn)
            #expect(store.isWriting)
            #expect(store.turnState == .writing)
            #expect(!store.isDormant)
        },
        .init(scenario: .toolCalls) { store in
            #expect(!store.isDeveloperMode)
            #expect(store.isToolRunning)
            #expect(store.activeToolCall?.name == "search_history")
            let records = store.timeline.compactMap { item -> LiveToolCallRecord? in
                if case .liveEntry(let live) = item, case .toolCall(let rec) = live.kind { return rec }
                return nil
            }
            #expect(records.contains(where: { $0.state == .completed }))
            #expect(records.contains(where: { $0.rewrittenToListen && $0.boundaryFramePath != nil }))
            #expect(records.contains(where: { $0.state == .cancelled }))
            #expect(records.contains(where: { $0.midTurnSkipped }))
            #expect(records.contains(where: { $0.state == .running }))
        },
        .init(scenario: .toolCallsDev) { store in
            #expect(store.isDeveloperMode)
            #expect(store.isToolRunning)
        },
    ]

    @Test("Preview scenario reaches intended store state", arguments: scenarioMatrix)
    func scenarioReachesExpectedState(_ expectation: ScenarioExpectation) async {
        let store = await seeded(expectation.scenario)
        expectation.check(store)
        await store.endLiveSession()
    }

    /// Only the streaming topic is locked; the sidebar must not lock unrelated topics.
    @Test func sidebarDeletionLocksOnlyBusyConversations() async {
        let generating = await seeded(.generating)
        #expect(SidebarConversationList.deletionBlockedIDs(in: generating) == [generating.activeConversationID])
        #expect(generating.conversations.contains { $0.id != generating.activeConversationID })

        let live = await seeded(.live)
        #expect(live.liveConversationID != nil)
        #expect(SidebarConversationList.deletionBlockedIDs(in: live) == Set([live.liveConversationID].compactMap { $0 }))
        await live.endLiveSession()
    }

    @Test func previewDownloadMarksInstalledInMemory() async {
        let manifest = ModelDownloadManifest(
            profileID: ModelCatalog.ocr10.id,
            files: [ModelDownloadFile(path: "ocr.gguf", bytes: 100)],
            sources: [URL(string: "https://models.example/ocr")!]
        )
        let center = ModelDownloadCenter(
            manifests: [manifest],
            transport: PreviewDownloadTransport(step: 1.0),
            networkLog: NetworkActivityLog(),
            isOffline: { false }
        )
        #expect(!center.hasInMemoryInstalledModel(manifest.profileID))
        await center.start(manifest.profileID)
        let settled = await waitUntil { center.status(for: manifest.profileID)?.isActive == false }
        #expect(settled)
        #expect(center.status(for: manifest.profileID) == .finished)
        #expect(center.hasInMemoryInstalledModel(manifest.profileID))
    }
}
