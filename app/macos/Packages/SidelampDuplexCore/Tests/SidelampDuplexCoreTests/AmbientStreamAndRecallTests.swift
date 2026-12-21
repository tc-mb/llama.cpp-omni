import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("Pinned Today / Ambient Stream & 24h Text Recall Invariants")
struct AmbientStreamAndRecallTests {
    @Test("Pinned Ambient Stream always exists, stays pinned at index 0, and persists across restarts")
    func testAmbientStreamExistsPinnedAndPersists() async throws {
        try await withTempDirectory("sidelamp-ambient") { dir in

        let runtime1 = SimulationRuntime(deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB)
        let store1 = DuplexSessionStore(
            runtime: runtime1,
            mediaHost: FakeMediaHost(),
            platformVerified: runtime1.capabilities,
            deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB,
            conversationsDirectory: dir
        )

        #expect(store1.ambientStream.isAmbientStream)
        #expect(store1.ambientStream.title == ConversationDocument.defaultAmbientStreamTitle)
        #expect(store1.allConversations.first?.id == store1.ambientStreamID)

        // Write content to the pinned Ambient Stream.
        try store1.selectAmbientStream()
        #expect(store1.isViewingAmbientStream)
        try await store1.switchModel(to: ModelCatalog.text15B)
        store1.draftText = "下午三点看构建"
        try await store1.sendDraftMessage()
        let ambientID = store1.ambientStreamID
        // Auto-titling must never overwrite the canonical Ambient Stream title.
        #expect(store1.ambientStream.title == "今日伴随流")

        // Create a newer topic chat and send a message in it.
        try store1.createNewConversation()
        store1.draftText = "专题架构讨论"
        try await store1.sendDraftMessage()
        let topicID = store1.activeConversationID

        // Even though topic chat has a newer updatedAt, Ambient Stream stays pinned at index 0.
        #expect(store1.allConversations.map(\.id) == [ambientID, topicID])
        let persistedIndex = store1.conversation.persistence.loadIndex()
        #expect(persistedIndex.first?.id == ambientID)
        #expect(persistedIndex.first?.isAmbientStream == true)

        // Delete index.json to verify directory rebuild also pins Ambient Stream at index 0.
        try FileManager.default.removeItem(at: dir.appendingPathComponent("index.json"))
        let rebuiltIndex = store1.conversation.persistence.loadIndex()
        #expect(rebuiltIndex.first?.id == ambientID)

        // Restart store from disk and verify Ambient Stream restores intact.
        let store2 = DuplexSessionStore(
            runtime: SimulationRuntime(deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB),
            mediaHost: FakeMediaHost(),
            conversationsDirectory: dir
        )
        #expect(store2.ambientStreamID == ambientID)
        #expect(store2.ambientStream.isAmbientStream)
        #expect(store2.allConversations.first?.id == ambientID)
        try store2.selectAmbientStream()
        #expect(store2.messages.first?.text == "下午三点看构建")
        }
    }

    @Test("I9: Ambient Stream rejects ordinary deletion & rename, but supports explicit clear and prune")
    func testAmbientStreamProtectionClearAndPrune() async throws {
        try await withTempDirectory("sidelamp-ambient-i9") { dir in

        let runtime = SimulationRuntime(deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB)
        let media = FakeMediaHost()
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: media,
            platformVerified: runtime.capabilities,
            deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB,
            conversationsDirectory: dir
        )
        let ambientID = store.ambientStreamID

        // I9: Ordinary delete / immediate delete must throw cannotDeleteAmbientStream.
        #expect(throws: StoreActionRejection.cannotDeleteAmbientStream) {
            try store.deleteConversation(ambientID)
        }
        #expect(throws: StoreActionRejection.cannotDeleteAmbientStream) {
            try store.deleteConversationImmediately(ambientID)
        }
        #expect(store.pendingDeletionConversation == nil)

        // Renaming Ambient Stream is a no-op to protect canonical container identity.
        store.renameConversation(ambientID, title: "随便改名")
        #expect(store.ambientStream.title == "今日伴随流")

        // Seed older + newer entries into Ambient Stream and test explicit prune.
        let now = Date(timeIntervalSince1970: 1_760_000_000)
        let oldMessage = TurnMessage(
            role: .user,
            modelID: ModelCatalog.omni5.id,
            modelShortName: ModelCatalog.omni5.shortName,
            text: "昨天的提醒记录",
            createdAt: now.addingTimeInterval(-48 * 3600)
        )
        let freshMessage = TurnMessage(
            role: .user,
            modelID: ModelCatalog.omni5.id,
            modelShortName: ModelCatalog.omni5.shortName,
            text: "刚刚的新记录",
            createdAt: now.addingTimeInterval(-600)
        )
        store.conversation.appendToAmbientStream(oldMessage)
        store.conversation.appendToAmbientStream(freshMessage)
        try store.selectAmbientStream()
        #expect(store.messages.count == 2)

        let pruned = try store.pruneAmbientStream(olderThan: now.addingTimeInterval(-24 * 3600))
        #expect(pruned == 1)
        #expect(store.messages.map(\.text) == ["刚刚的新记录"])

        // L4 guard: cannot clear Ambient Stream while a live session is active on it.
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        #expect(throws: StoreActionRejection.liveSessionBlocksGlobalSwitch) {
            try store.clearAmbientStream()
        }
        await store.endLiveSession()
        let focusedRecording = try #require(store.lastRecording)

        // Explicit clear wipes content + workspace on disk, reclaims recordings, and keeps container alive.
        try store.clearAmbientStream()
        #expect(store.ambientStreamID == ambientID)
        #expect(store.ambientStream.isAmbientStream)
        #expect(store.timeline.isEmpty && store.recordings.isEmpty)
        #expect(media.reclaimedRecordings.contains(where: { $0.id == focusedRecording.id }))
        let workspace = try #require(store.conversation.persistence.workspaceDirectory(for: ambientID))
        #expect(!FileManager.default.fileExists(atPath: workspace.path))
        }
    }

    @Test("I5: Ambient Stream stays completely isolated from temporary chats")
    func testAmbientStreamIsolatedFromTemporaryChat() async throws {
        try await withTempDirectory("sidelamp-ambient-i5") { dir in

        let runtime = SimulationRuntime(deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB)
        let media = FakeMediaHost()
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: media,
            platformVerified: runtime.capabilities,
            deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB,
            conversationsDirectory: dir
        )

        try store.selectAmbientStream()
        let ambientID = store.ambientStreamID
        try store.toggleTemporaryConversation()
        #expect(store.isTemporary)
        #expect(!store.isViewingAmbientStream)
        #expect(store.activeConversationID != ambientID)

        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        runtime.onEvent?(.decision(kind: .speak, text: "临时私密回答", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
        await store.endLiveSession()

        // Attempting to push from a temporary context into Ambient Stream must be blocked.
        store.conversation.appendToAmbientStream(
            TurnMessage(role: .user, modelID: ModelCatalog.omni5.id, modelShortName: ModelCatalog.omni5.shortName, text: "不该写入"),
            isFromTemporaryContext: true
        )

        #expect(media.recorderOpenedCount == 0)
        #expect(!FileManager.default.fileExists(atPath: dir.path))

        // Exiting temporary mode returns cleanly to Ambient Stream with zero leakage.
        try store.toggleTemporaryConversation()
        #expect(!store.isTemporary)
        #expect(store.activeConversationID == ambientID)
        #expect(store.timeline.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: dir.path))
        }
    }

    @Test("24h text-only ambient recall: off by default, auto-expires after 24h, purges on disable, isolated from I5")
    func testAmbient24hTextRecallLifecycleAndI5Isolation() throws {
        try withTempDirectory("sidelamp-recall") { dir in
        let recallURL = dir.appendingPathComponent("ambient-recall-24h.json")

        let store = DuplexSessionStore(
            runtime: SimulationRuntime(),
            mediaHost: FakeMediaHost(),
            ambientRecallPersistenceURL: recallURL
        )

        // Off by default; recording does nothing and touches no disk.
        let t0 = Date(timeIntervalSince1970: 1_760_000_000)
        #expect(store.ambient24hTextRecall == false)
        #expect(store.recordAmbientRecallText("默认关闭不记录", now: t0) == nil)
        #expect(store.ambientRecallEntries(now: t0).isEmpty)
        #expect(!FileManager.default.fileExists(atPath: recallURL.path))

        // Enable geek switch and record entries at t0 and t0 + 12h.
        store.ambient24hTextRecall = true
        let e1 = store.recordAmbientRecallText("上午讨论了编译器报错", speaker: .user, now: t0)
        let e2 = store.recordAmbientRecallText("下午三点要核对构建", speaker: .contextSummary, now: t0.addingTimeInterval(12 * 3600))
        #expect(e1 != nil && e2 != nil)
        #expect(FileManager.default.fileExists(atPath: recallURL.path))
        #expect(store.ambientRecallEntries(now: t0.addingTimeInterval(13 * 3600)).count == 2)

        // I5: Entering temporary chat completely isolates 24h recall (no writes, no reads).
        try store.toggleTemporaryConversation()
        #expect(store.recordAmbientRecallText("临时对话机密", speaker: .user, now: t0.addingTimeInterval(13 * 3600)) == nil)
        #expect(store.ambientRecallEntries(now: t0.addingTimeInterval(13 * 3600)).isEmpty)
        try store.toggleTemporaryConversation()
        #expect(store.ambientRecallEntries(now: t0.addingTimeInterval(13 * 3600)).count == 2)

        // At t0 + 24h + 1s, e1 expires automatically while e2 remains active.
        let after24h = t0.addingTimeInterval(24 * 3600 + 1)
        let remaining = store.ambientRecallEntries(now: after24h)
        #expect(remaining.map(\.text) == ["下午三点要核对构建"])

        // Reloading a fresh Ambient24hRecallStore after 37h auto-expires e2 as well.
        let after37h = t0.addingTimeInterval(37 * 3600)
        let reloaded = Ambient24hRecallStore(isEnabled: true, persistenceURL: recallURL, now: after37h)
        #expect(reloaded.activeEntries(now: after37h).isEmpty)
        #expect(!FileManager.default.fileExists(atPath: recallURL.path))

        // Toggling the switch off immediately purges memory & backing disk file.
        _ = store.recordAmbientRecallText("新一条回顾", now: after37h)
        #expect(FileManager.default.fileExists(atPath: recallURL.path))
        store.ambient24hTextRecall = false
        #expect(store.ambientRecall.entries.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: recallURL.path))
        }
    }
}
