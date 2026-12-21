import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("Conversation Persistence & Multi-Conversation Invariants")
struct ConversationPersistenceTests {
    @Test("Ordinary conversation persists across store restarts")
    func testOrdinaryConversationRoundTrip() async throws {
        try await withTempDirectory("minicpm-conv") { dir in
            let runtime1 = SimulationRuntime()
            let media1 = FakeMediaHost()
            let store1 = DuplexSessionStore(runtime: runtime1, mediaHost: media1, platformVerified: runtime1.capabilities,
                                            conversationsDirectory: dir)
            try store1.createNewConversation()  // launch lands on Today; topic-scoped tests open a topic explicitly
            try await store1.switchModel(to: ModelCatalog.omni5)
            try await store1.startLiveSession()
            runtime1.onEvent?(.decision(kind: .speak, text: "已为你记录要点", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
            await store1.endLiveSession()

            let convID = store1.activeConversationID
            let recording = try #require(store1.lastRecording)
            let persistence = store1.conversation.persistence
            let workspace = try #require(persistence.workspaceDirectory(for: convID))
            let session = try #require(persistence.sessionDirectory(conversationID: convID, sessionID: recording.id))
            #expect(FileManager.default.fileExists(atPath: workspace.appendingPathComponent("conversation.json").path))
            #expect(FileManager.default.fileExists(atPath: workspace.appendingPathComponent("media").path))
            #expect(FileManager.default.fileExists(atPath: session.appendingPathComponent("session.json").path))
            store1.draftText = "待发草稿"
            try store1.createNewConversation()
            #expect(store1.conversations.count == 2)

            let runtime2 = SimulationRuntime()
            let store2 = DuplexSessionStore(runtime: runtime2, mediaHost: FakeMediaHost(), platformVerified: runtime2.capabilities,
                                            conversationsDirectory: dir)
            #expect(store2.conversations.count == 1)
            #expect(store2.isViewingAmbientStream)
            try store2.selectConversation(convID)
            #expect(store2.activeConversationID == convID)
            #expect(store2.transcript.count == 1)
            #expect(store2.lastRecording != nil)
            #expect(store2.draftText == "待发草稿")
        }
    }

    @Test("I9: conversation deletion supports undo and reclaims audio on commit")
    func testConversationDeleteUndoAndCommit() async throws {
        try await withTempDirectory("minicpm-conv-i9") { dir in
            let runtime = SimulationRuntime()
            let media = FakeMediaHost()
            let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                           conversationsDirectory: dir)
            try store.createNewConversation()  // launch lands on Today; topic-scoped tests open a topic explicitly
            try await store.switchModel(to: ModelCatalog.omni5)
            try await store.startLiveSession()
            runtime.onEvent?(.decision(kind: .speak, text: "通话内容", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
            await store.endLiveSession()
            let firstID = store.activeConversationID
            let recording = try #require(store.lastRecording)
            let workspace = try #require(store.conversation.persistence.workspaceDirectory(for: firstID))

            try store.deleteConversation(firstID)
            #expect(store.pendingDeletionConversation?.summary.id == firstID)
            #expect(store.activeConversationID != firstID)
            #expect(media.reclaimedRecordings.isEmpty)
            #expect(FileManager.default.fileExists(atPath: workspace.path))

            store.undoConversationDeletion()
            #expect(store.pendingDeletionConversation == nil)
            #expect(store.conversations.contains { $0.id == firstID })
            #expect(FileManager.default.fileExists(atPath: workspace.path))

            try store.deleteConversation(firstID)
            store.commitConversationDeletion()
            #expect(media.reclaimedRecordings == [recording])
            let deletedURL = try #require(store.conversation.persistence.workspaceDirectory(for: firstID))
            #expect(!FileManager.default.fileExists(atPath: deletedURL.path))
        }
    }

    @Test("Corrupt index and conversation files are skipped cleanly")
    func testCorruptJsonResilience() throws {
        try withTempDirectory("minicpm-conv-corrupt") { dir in
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

            let validID = UUID()
            let validDoc = ConversationDocument(
                id: validID,
                title: "完好对话",
                timeline: [.turnMessage(TurnMessage(role: .user, modelID: ModelCatalog.text15B.id,
                                                    modelShortName: ModelCatalog.text15B.shortName, text: "你好"))]
            )
            let persistence = ConversationPersistenceStore(directory: dir)
            try persistence.saveDocument(validDoc)

            let corruptID = UUID()
            try Data("{broken json".utf8).write(to: dir.appendingPathComponent("\(corruptID.uuidString.lowercased()).json"))
            try Data("not an array".utf8).write(to: dir.appendingPathComponent("index.json"))

            let store = DuplexSessionStore(runtime: SimulationRuntime(), mediaHost: FakeMediaHost(), conversationsDirectory: dir)
            #expect(store.conversations.map(\.id) == [validID])
            #expect(store.isViewingAmbientStream)
            try store.selectConversation(validID)
            #expect(store.activeConversationID == validID)
            #expect(store.messages.first?.text == "你好")
            #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("\(corruptID.uuidString.lowercased()).json").path))
        }
    }

    @Test("Sidebar preview is the latest message, flattened to one line; older indexes decode without it")
    func testLastMessagePreview() throws {
        func message(_ role: TurnMessage.Role, _ text: String) -> TimelineEntry {
            .turnMessage(TurnMessage(role: role, modelID: ModelCatalog.text15B.id,
                                     modelShortName: ModelCatalog.text15B.shortName, text: text))
        }
        let document = ConversationDocument(title: "周报", timeline: [
            message(.user, "帮我整理周报"),
            message(.assistant, "## 本周进展\n\n- **完成** 登录页改版\n- 修复 `crash`"),
            message(.assistant, "   \n"),
        ])
        #expect(document.summary.lastMessagePreview == "本周进展 完成 登录页改版 修复 crash")
        #expect(ConversationDocument(title: "空").summary.lastMessagePreview == nil)

        let long = ConversationSummary.makePreview(String(repeating: "长", count: 100), limit: 10)
        #expect(long == String(repeating: "长", count: 10) + "…")

        let legacy = #"{"id":"\#(UUID().uuidString)","title":"旧","createdAt":0,"updatedAt":0,"messageCount":2}"#
        let decoded = try JSONDecoder().decode(ConversationSummary.self, from: Data(legacy.utf8))
        #expect(decoded.lastMessagePreview == nil)
        let reencoded = try JSONDecoder().decode(ConversationSummary.self, from: JSONEncoder().encode(document.summary))
        #expect(reencoded.lastMessagePreview == document.summary.lastMessagePreview)
    }

    @Test("Typed O5 replies are messages, not calls; switching to voice counts the same session once")
    func typedSessionSummary() {
        let id = UUID()
        var document = ConversationDocument(title: "图文", timeline: [
            .liveEntry(.init(elapsedSeconds: 0, kind: .userNote(label: "图片", text: "什么颜色？", hasSnapshot: true), sessionID: id)),
            .liveEntry(.init(elapsedSeconds: 1, kind: .model(text: "蓝色。", interrupted: false), sessionID: id, outputMode: .text))
        ])
        #expect(document.summary.callCount == 0 && document.summary.imageCount == 1)
        #expect(document.summary.lastMessagePreview == "蓝色。")
        document.timeline.append(.liveEntry(.init(elapsedSeconds: 2, kind: .userSpeech(text: "语音"), sessionID: id)))
        document.timeline.append(.liveEntry(.init(elapsedSeconds: 3, kind: .model(text: "字幕", interrupted: false),
                                                   sessionID: id, startSeconds: 1, outputMode: .audio)))
        #expect(document.summary.callCount == 1)
        #expect(document.summary.lastMessagePreview == "蓝色。")
    }

    @Test("L4 & L5: browsing another conversation during live call stays read-only and routes live entries to live thread")
    func testCrossConversationLiveIsolation() async throws {
        try await withTempDirectory("minicpm-conv-l4") { dir in
            let runtime = SimulationRuntime()
            let store = DuplexSessionStore(runtime: runtime, mediaHost: FakeMediaHost(), platformVerified: runtime.capabilities,
                                           conversationsDirectory: dir)
            try await store.switchModel(to: ModelCatalog.text15B)
            store.draftText = "历史问题"
            try await store.sendDraftMessage()
            let historyID = store.activeConversationID

            try store.createNewConversation()
            let liveID = store.activeConversationID
            try await store.switchModel(to: ModelCatalog.omni5)
            try await store.startLiveSession()

            try store.selectConversation(historyID)
            #expect(store.isViewingOtherConversationDuringLive)
            #expect(store.liveConversationID == liveID)

            #expect(throws: StoreActionRejection.liveSessionBlocksGlobalSwitch) {
                try store.deleteConversation(liveID)
            }
            #expect(throws: StoreActionRejection.liveSessionBlocksGlobalSwitch) {
                try store.deleteConversationImmediately(liveID)
            }
            await #expect(throws: StoreActionRejection.liveSessionBlocksGlobalSwitch) {
                try await store.switchModel(to: ModelCatalog.text15B)
            }

            runtime.onEvent?(.decision(kind: .speak, text: "后台实时内容", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
            #expect(store.transcript.isEmpty)

            try store.returnToLiveConversation()
            #expect(!store.isViewingOtherConversationDuringLive)
            #expect(store.transcript.map(\.kind) == [.model(text: "后台实时内容", interrupted: false)])
            await store.endLiveSession()
        }
    }

    @Test("Clear all conversations wipes disk files, reclaims recordings, and respects L4 live guard")
    func testClearAllConversationsAndGuard() async throws {
        try await withTempDirectory("minicpm-conv-clear") { dir in
            let runtime = SimulationRuntime()
            let media = FakeMediaHost()
            let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                           conversationsDirectory: dir)
            try await store.switchModel(to: ModelCatalog.omni5)
            try await store.startLiveSession()
            runtime.onEvent?(.decision(kind: .speak, text: "第一段录音", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
            await store.endLiveSession()
            let firstRecording = try #require(store.lastRecording)

            try store.createNewConversation()
            try await store.startLiveSession()
            #expect(throws: StoreActionRejection.liveSessionBlocksGlobalSwitch) {
                try store.clearAllConversations()
            }
            await store.endLiveSession()
            let secondRecording = try #require(store.lastRecording)

            try store.clearAllConversations(makeTemporary: true)
            #expect(Set(media.reclaimedRecordings.map(\.id)) == Set([firstRecording.id, secondRecording.id]))
            #expect(store.isTemporary)
            #expect(store.timeline.isEmpty && store.lastRecording == nil)

            let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
            #expect(files.isEmpty)

            let reloaded = DuplexSessionStore(runtime: SimulationRuntime(), mediaHost: FakeMediaHost(), conversationsDirectory: dir)
            #expect(reloaded.conversations.isEmpty)
            #expect(reloaded.isViewingAmbientStream && reloaded.timeline.isEmpty)
        }
    }

    @Test("Temporary calls isolate global preferences without losing an explicit session override")
    func temporaryPromptBoundary() async throws {
        let runtime = SimulationRuntime()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: FakeMediaHost(), platformVerified: runtime.capabilities)
        try await store.switchModel(to: ModelCatalog.omni5)
        store.customSystemPrompt = "Global name and attention notes"
        for temporary in [false, true, false] {
            try store.createNewConversation(isTemporary: temporary)
            try await store.startLiveSession()
            #expect(runtime.lastStartedSessionRequest?.systemPrompt == (temporary ? "" : store.customSystemPrompt))
            await store.endLiveSession()
            if temporary {
                try await store.startLiveSession(systemPrompt: " Generic tutor ")
                #expect(runtime.lastStartedSessionRequest?.systemPrompt == "Generic tutor")
                await store.endLiveSession()
            }
        }
    }

    @Test("Custom system prompt & restored tuning parameters apply cleanly")
    func testCustomSystemPromptAndRestoredTuning() async throws {
        let runtime = SimulationRuntime()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: FakeMediaHost(), platformVerified: runtime.capabilities)
        try await store.switchModel(to: ModelCatalog.omni5)

        var saved = DuplexTuningParams.forPreset(.detailed)
        saved.nCtx = 2048
        store.restoreSavedTuning(preset: .detailed, params: saved)
        #expect(store.preset == .detailed)
        #expect(store.params.nCtx == 2048)
        #expect(!store.pendingReloadRequired)

        store.customSystemPrompt = "请保持简洁回答。"
        try await store.startLiveSession()
        #expect(runtime.lastStartedSessionRequest?.systemPrompt == "请保持简洁回答。")
        await store.endLiveSession()

        try await store.startLiveSession(systemPrompt: "临时覆盖提示词")
        #expect(runtime.lastStartedSessionRequest?.systemPrompt == "临时覆盖提示词")
        await store.endLiveSession()
    }
}
