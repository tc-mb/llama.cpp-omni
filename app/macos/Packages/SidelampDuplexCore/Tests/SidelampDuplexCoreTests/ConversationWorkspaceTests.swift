import Foundation
import Testing
@testable import SidelampDuplexCore

@MainActor
@Suite("Workspace, trace and offline transcription")
struct ConversationWorkspaceTests {
    @Test func firstLiveNoteNamesTopicWithoutOverwritingRenames() {
        let store = ConversationTimelineStore()
        store.createNewConversation()
        let id = store.activeConversationID
        store.liveConversationID = id
        store.recordLiveStart(sessionID: UUID())
        let note = LiveTranscriptEntry(elapsedSeconds: 0, kind: .userNote(label: "", text: "  春天\n去哪里  ", hasSnapshot: false))
        store.appendLiveEntry(note)
        #expect(store.readOrdinaryDocument(for: id)?.title == "春天 去哪里")
        store.renameConversation(id, title: "旅行")
        store.appendLiveEntry(note)
        #expect(store.readOrdinaryDocument(for: id)?.title == "旅行")
    }

    /// Saving a live reply chunk re-applies the whole active document; views of the draft and recordings must not
    /// rebuild for it (D36). Relies on `@Observable` skipping equal assignments, so keep these fields `Equatable`.
    @Test func savingALiveChunkOnlyNotifiesWhatChanged() {
        let store = ConversationTimelineStore()
        store.createNewConversation()
        let id = store.activeConversationID
        store.liveConversationID = id
        store.recordLiveStart(sessionID: UUID())
        store.draftText = "草稿"
        let entry = LiveTranscriptEntry(elapsedSeconds: 0, kind: .model(text: "第一", interrupted: false))
        store.appendLiveEntry(entry)

        final class Changes: @unchecked Sendable { var draft = false, recordings = false, timeline = false }
        let changed = Changes()
        withObservationTracking { _ = store.draftText; _ = store.draftAttachments } onChange: { changed.draft = true }
        withObservationTracking { _ = store.recordings } onChange: { changed.recordings = true }
        withObservationTracking { _ = store.timeline } onChange: { changed.timeline = true }

        store.mutateLiveEntry(id: entry.id) { existing in
            LiveTranscriptEntry(id: existing.id, elapsedSeconds: existing.elapsedSeconds,
                                kind: .model(text: "第一第二", interrupted: false), sessionID: existing.sessionID,
                                startSeconds: existing.startSeconds, createdAt: existing.createdAt)
        }

        #expect(changed.timeline)
        #expect(!changed.draft)
        #expect(!changed.recordings)
        #expect(store.draftText == "草稿")
    }

    @Test func temporaryConfirmedSnapshotStaysInVaultUntilLeavingTheConversation() async throws {
        try await withTempDirectory("minicpm-workspace") { dir in
            let runtime = SimulationRuntime()
            let media = FakeMediaHost()
            let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                           conversationsDirectory: dir)
            store.isTemporary = true
            try await store.switchModel(to: ModelCatalog.omni5)
            try await store.startLiveSession()
            let temporaryID = store.activeConversationID
            let jpeg = Data([0xff, 0xd8])
            let asset = MediaAssetRef(originalFilename: "截图.jpg", kind: .image, byteCount: 2)
            store.temporaryMedia[asset.id] = jpeg
            try await store.sendHDVisionFrame(jpeg, snapshotAsset: asset)
            #expect(store.conversation.containsLiveSnapshot(conversationID: temporaryID, assetID: asset.id))
            #expect(store.transcript.first?.kind == .userNote(label: "高清看图", text: "已发送高清画面", hasSnapshot: true, snapshotAsset: asset))
            await store.endLiveSession()
            store.draftText = "临时草稿"
            #expect(store.temporaryMedia[asset.id] == jpeg)
            try store.createNewConversation()
            #expect(!store.conversation.containsLiveSnapshot(conversationID: temporaryID, assetID: asset.id))
            #expect(store.temporaryMedia[asset.id] == nil && media.recorderOpenedCount == 0)
            #expect(store.draftText.isEmpty)
            #expect(!FileManager.default.fileExists(atPath: dir.path))
        }
    }

    @Test func playbackInterlocksRunBeforeLiveCaptureAndConversationSwitch() async throws {
        let runtime = SimulationRuntime()
        let media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media)
        let id = store.activeConversationID
        var observed: [UUID] = []
        store.onWillStartLiveSession = { [weak store, weak media] in
            #expect(store?.isLiveNonEnded == false && media?.captureTruth.micCapturing == false)
            if let store { observed.append(store.activeConversationID) }
        }
        store.conversation.onWillChangeActiveConversation = { [weak store] in
            if let store { observed.append(store.activeConversationID) }
        }
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        await store.endLiveSession()
        try store.createNewConversation()
        #expect(observed == [id, id] && store.activeConversationID != id)
    }

    @Test func multipleCallsKeepTheirOwnCardsAndAppendOnlyTrace() async throws {
        try await withTempDirectory("minicpm-workspace") { dir in
        let runtime = SimulationRuntime(deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB)
        let media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: media, platformVerified: runtime.capabilities,
                                       deviceMemoryBytes: 32 * UnifiedMemoryEstimator.bytesPerGiB, conversationsDirectory: dir)
        let id = store.activeConversationID
        let persistence = store.conversation.persistence
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601

        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        let first = try #require(store.activeLiveSessionUUID)
        #expect(runtime.lastStartedSessionRequest?.sessionID == first.uuidString)
        store.advanceElapsedSecond()
        runtime.onEvent?(.decision(kind: .speak, text: "第一通", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
        await store.endLiveSession()
        let traceURL = try #require(persistence.traceURL(for: id))
        let firstTrace = try Data(contentsOf: traceURL)

        try await store.switchModel(to: ModelCatalog.text15B)
        store.draftText = "整理上一通"
        store.draftAttachments = [.init(filename: "例图.jpg", kind: .image, byteCount: 1),
                                  .init(filename: "资料.pdf", kind: .document, byteCount: 2)]
        // Switch back to a vision-capable model for attachments.
        try await store.switchModel(to: ModelCatalog.testFullDuplex)
        try await store.sendDraftMessage()
        try await store.startLiveSession()
        let second = try #require(store.activeLiveSessionUUID)
        await store.endLiveSession() // A silent call still receives its own card at the end.

        let doc = try #require(persistence.loadDocument(id: id))
        try #require(doc.recordings.count == 2)
        #expect(first != second)
        #expect(doc.recordings.map(\.id) == [first, second])
        #expect(doc.recordings.map(\.conversationID) == [id, id])
        #expect(doc.timeline.first == .liveSessionCard(doc.recordings[0]))
        #expect(doc.timeline.last == .liveSessionCard(doc.recordings[1]))
        #expect(store.transcript.map(\.sessionID) == [first])
        #expect(store.transcript.map(\.startSeconds) == [1])
        #expect(doc.summary.callCount == 2 && doc.summary.imageCount == 1 && doc.summary.documentCount == 1)

        let firstDir = try #require(persistence.sessionDirectory(conversationID: id, sessionID: first))
        let secondDir = try #require(persistence.sessionDirectory(conversationID: id, sessionID: second))
        #expect(try decoder.decode(DualTrackRecordingRef.self, from: Data(contentsOf: firstDir.appendingPathComponent("session.json"))) == doc.recordings[0])
        #expect(try decoder.decode(DualTrackRecordingRef.self, from: Data(contentsOf: secondDir.appendingPathComponent("session.json"))) == doc.recordings[1])
        let trace = try Data(contentsOf: traceURL)
        #expect(trace.starts(with: firstTrace))
        #expect(trace.last == 0x0a)
        let events = try trace.split(separator: 0x0a).map { try decoder.decode(ConversationTraceEvent.self, from: Data($0)) }
        let names = events.map { event in
            switch event {
            case .turnCompleted(let id, _, _): "turn:\(id)"
            case .modelSwitched(let model): model.toModelID
            case .liveSessionStarted(let id, _, _): "start:\(id)"
            case .liveSessionEnded(let id, _, _): "end:\(id)"
            case .specialistDispatched(_, let step, _, _): "dispatch:\(step.modelID)"
            }
        }
        let reply = try #require(store.messages.last)
        #expect(names == ["start:\(first)", "end:\(first)", ModelCatalog.text15B.id, ModelCatalog.testFullDuplex.id,
                          "turn:\(reply.id)", "start:\(second)", "end:\(second)"])
        }
    }

    @Test func flowGroupsTextAndDoesNotExpandCallDetails() {
        let model = ModelCatalog.omni5
        let user = TurnMessage(role: .user, modelID: model.id, modelShortName: model.shortName, text: "你好")
        let reply = TurnMessage(role: .assistant, modelID: model.id, modelShortName: model.shortName, text: "你好")
        let recording = DualTrackRecordingRef(userTrackFilename: "user.pcm", modelTrackFilename: "model.pcm", durationSeconds: 5)
        let sessionID = recording.id
        let timeline: [TimelineEntry] = [
            .turnMessage(user), .turnMessage(reply), .liveSessionCard(recording),
            .liveEntry(.init(elapsedSeconds: 0, kind: .model(text: "回应", interrupted: true), sessionID: sessionID)),
            .liveEntry(.init(elapsedSeconds: 1, kind: .userNote(label: "看图", text: "截图", hasSnapshot: true), sessionID: sessionID)),
            .liveEntry(.init(elapsedSeconds: 3, kind: .gap(reason: .userPaused, durationSeconds: 2), sessionID: sessionID))
        ]
        #expect(ConversationFlowBuilder.build(from: timeline) == [.textBlock([user, reply]),
                                                                  .liveCallBlock(sessionID: sessionID, recording: recording)])
    }

    @Test func legacyRecordingsFillUntaggedCallBlocksInOrderAndKeepStandaloneAudio() {
        let first = DualTrackRecordingRef(userTrackFilename: "u1.pcm", modelTrackFilename: "m1.pcm", durationSeconds: 40)
        let second = DualTrackRecordingRef(userTrackFilename: "u2.pcm", modelTrackFilename: "m2.pcm", durationSeconds: 12)
        let modern = DualTrackRecordingRef(userTrackFilename: "user-16k.pcm", modelTrackFilename: "model-24k.pcm", durationSeconds: 16)
        let oldLine = TimelineEntry.liveEntry(.init(elapsedSeconds: 2, kind: .model(text: "旧通话", interrupted: false)))
        let otherLine = TimelineEntry.liveEntry(.init(elapsedSeconds: 3, kind: .model(text: "另一通旧通话", interrupted: false)))
        let timeline = [oldLine, .liveSessionCard(modern), otherLine]
        #expect(ConversationFlowBuilder.build(from: timeline, recordings: [first, modern, first, second]) == [
            .liveCallBlock(sessionID: nil, recording: first),
            .liveCallBlock(sessionID: modern.liveSessionID, recording: modern),
            .liveCallBlock(sessionID: nil, recording: second)
        ])
        #expect(ConversationFlowBuilder.build(from: [], recordings: [first]) == [.liveCallBlock(sessionID: nil, recording: first)])
    }

    @Test func newLiveSessionStartsWithMicrophoneOnAfterAMutedCall() async throws {
        try await withTempDirectory("minicpm-workspace") { dir in
        let media = FakeMediaHost()
        let store = DuplexSessionStore(runtime: SimulationRuntime(), mediaHost: media, conversationsDirectory: dir)
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        store.setMicMuted(true)
        #expect(!store.hardwareCapture.micCapturing)
        await store.endLiveSession()

        try await store.startLiveSession()
        #expect(store.micOn)
        #expect(store.hardwareCapture.micCapturing)
        await store.endLiveSession()
        }
    }

    @Test func backgroundTranscriptionTargetsOneCallAndDoesNotResurrectDeletedWorkspace() async throws {
        try await withTempDirectory("minicpm-workspace") { dir in
        let runtime = SimulationRuntime()
        let store = DuplexSessionStore(runtime: runtime, mediaHost: FakeMediaHost(),
                                       platformVerified: runtime.capabilities, conversationsDirectory: dir)
        try store.createNewConversation()  // launch lands on Today; topic-scoped tests open a topic explicitly
        let id = store.activeConversationID
        try await store.switchModel(to: ModelCatalog.omni5)
        try await store.startLiveSession()
        let first = try #require(store.activeLiveSessionUUID)
        store.advanceElapsedSecond()
        runtime.onEvent?(.decision(kind: .speak, text: "模型回复", kv: nil, metrics: nil, unitSeq: 1, epoch: 0))
        await store.endLiveSession()
        try await store.startLiveSession()
        let second = try #require(store.activeLiveSessionUUID)
        await store.endLiveSession()

        try store.createNewConversation()
        let other = store.activeConversationID
        store.draftText = "另一个会话的草稿"
        let title = "这是本次通话的第一段用户转写，用来验证默认标题只取前二十四个字符"
        let early = UserTranscriptSegment(startSeconds: 0.5, endSeconds: 0.8, text: "  \(title)\n")
        let tied = UserTranscriptSegment(startSeconds: 1, endSeconds: 1.4, text: "同秒补充")
        let late = UserTranscriptSegment(startSeconds: 2, endSeconds: 2.5, text: "随后补充")
        store.setTranscriptionState(conversationID: id, sessionID: first, state: .transcribing)
        let persistence = store.conversation.persistence
        #expect(persistence.loadDocument(id: id)?.recordings.first?.transcriptionState == .transcribing)
        store.applyUserTranscription(conversationID: id, sessionID: first, segments: [late, early, tied])
        store.applyUserTranscription(conversationID: id, sessionID: first, segments: [late, early, tied])
        let doc = try #require(persistence.loadDocument(id: id))
        #expect(doc.title == String(title.prefix(24)))
        #expect(doc.recordings.map(\.transcriptionState) == [.completed, .idle])
        let live = doc.timeline.compactMap { entry -> LiveTranscriptEntry? in
            if case .liveEntry(let value) = entry { return value }
            return nil
        }
        #expect(live.map(\.kind) == [.userSpeech(text: early.text), .model(text: "模型回复", interrupted: false),
                                     .userSpeech(text: tied.text), .userSpeech(text: late.text)])
        #expect(live.map(\.startSeconds) == [0.5, 1, 1, 2])
        #expect(live.map(\.endSeconds) == [0.8, nil, 1.4, 2.5])
        try #require(doc.recordings.count == 2)
        #expect(doc.timeline.first == .liveSessionCard(doc.recordings[0]))
        #expect(doc.timeline.last == .liveSessionCard(doc.recordings[1]))
        #expect(store.activeConversationID == other && store.draftText == "另一个会话的草稿" && store.timeline.isEmpty)

        try store.deleteConversationImmediately(id)
        store.applyUserTranscription(conversationID: id, sessionID: first, segments: [early])
        store.setTranscriptionState(conversationID: id, sessionID: second, state: .unavailable(reason: "已删除"))
        let workspace = try #require(persistence.workspaceDirectory(for: id))
        #expect(!FileManager.default.fileExists(atPath: workspace.path))
        #expect(persistence.loadDocument(id: id) == nil && store.pendingDeletionConversation == nil)
        }
    }

    @Test func legacyFilesDecodeWithoutSceneOrNewFieldsAndCoexistWithWorkspace() throws {
        try withTempDirectory("minicpm-workspace") { dir in
        let manager = FileManager.default
        try manager.createDirectory(at: dir, withIntermediateDirectories: true)
        let id = UUID()
        let recordingID = UUID()
        let recordingJSON = """
        {"id":"\(recordingID)","userTrackFilename":"user.pcm","modelTrackFilename":"model.pcm","durationSeconds":5}
        """
        let oldURL = dir.appendingPathComponent("\(id.uuidString.lowercased()).json")
        let indexURL = dir.appendingPathComponent("index.json")
        try Data("""
        {"id":"\(id)","title":"旧版","scene":"unknown-future-scene","createdAt":"2026-01-01T00:00:00Z",
         "updatedAt":"2026-01-01T00:00:00Z","draftText":"","draftAttachments":[{"id":"\(UUID())","filename":"图.jpg","kind":"image","byteCount":1}],
         "timeline":[{"liveEntry":{"_0":{"id":"\(UUID())","elapsedSeconds":1,"kind":{"userNote":{"label":"图片","text":"旧注记","hasSnapshot":true}}}}}],
         "lastRecording":\(recordingJSON)}
        """.utf8).write(to: oldURL)
        try Data("""
        [{"id":"\(id)","title":"旧版","scene":"unknown-future-scene","createdAt":"2026-01-01T00:00:00Z",
          "updatedAt":"2026-01-01T00:00:00Z","messageCount":1,"lastRecording":\(recordingJSON)}]
        """.utf8).write(to: indexURL)
        let persistence = ConversationPersistenceStore(directory: dir)
        let index = try #require(persistence.loadIndex().first)
        #expect(index.callCount == 1 && index.imageCount == 0 && index.documentCount == 0)
        var explicit = index
        explicit.callCount = 0
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        try encoder.encode([explicit]).write(to: indexURL)
        #expect(persistence.loadIndex().first?.callCount == 0)
        let legacy = try #require(persistence.loadDocument(id: id))
        let recording = try #require(legacy.lastRecording)
        #expect(legacy.recordings == [recording] && recording.id == recordingID)
        #expect(recording.conversationID == nil && recording.waveformPeaks == nil && recording.transcriptionState == .idle)
        #expect(legacy.draftAttachments.first?.asset == nil)
        guard case .liveEntry(let note) = legacy.timeline.first else { Issue.record("Missing legacy note"); return }
        #expect(note.kind == .userNote(label: "图片", text: "旧注记", hasSnapshot: true))
        #expect(note.sessionID == nil && note.startSeconds == nil && note.endSeconds == nil)

        let current = ConversationDocument(title: "Workspace")
        try persistence.saveDocument(current)
        try manager.removeItem(at: indexURL)
        #expect(Set(persistence.loadIndex().map(\.id)) == Set([id, current.id]))
        try persistence.saveDocument(legacy)
        #expect(persistence.loadIndex().filter { $0.id == id }.count == 1)
        let workspace = try #require(persistence.workspaceDirectory(for: id))
        let newJSON = try String(contentsOf: workspace.appendingPathComponent("conversation.json"), encoding: .utf8)
        #expect(!newJSON.contains("\"scene\""))
        try persistence.deleteWorkspace(id: id)
        #expect(persistence.loadDocument(id: id) == nil)
        #expect(!manager.fileExists(atPath: oldURL.path) && !manager.fileExists(atPath: workspace.path))
        }
    }

    @Test func renamePersistsAndTemporaryVaultClearsOnSelectAndClearAll() throws {
        try withTempDirectory("minicpm-workspace") { dir in
        let store = DuplexSessionStore(runtime: SimulationRuntime(), mediaHost: FakeMediaHost(), conversationsDirectory: dir)
        try store.createNewConversation()  // launch lands on Today; topic-scoped tests open a topic explicitly
        let id = store.activeConversationID
        store.renameConversation(id, title: "  我的工作区  ")
        store.renameConversation(id, title: "  ")
        let persistence = store.conversation.persistence
        #expect(persistence.loadDocument(id: id)?.title == "我的工作区")
        #expect(persistence.loadIndex().first?.title == "我的工作区")
        try store.createNewConversation(isTemporary: true)
        let temporaryID = store.activeConversationID
        let asset = UUID()
        store.temporaryMedia[asset] = Data([0x05])
        try store.selectConversation(id)
        #expect(store.temporaryMedia[asset] == nil)
        #expect(persistence.loadDocument(id: temporaryID) == nil)

        try store.createNewConversation(isTemporary: true)
        store.temporaryMedia[asset] = Data([0x05])
        try store.clearAllConversations(makeTemporary: true)
        #expect(store.temporaryMedia[asset] == nil)
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).isEmpty)
        }
    }

    @Test func undoWindowDetachesWholeWorkspaceAfterDelay() async throws {
        try await withTempDirectory("minicpm-workspace") { dir in
            let store = DuplexSessionStore(runtime: SimulationRuntime(), mediaHost: FakeMediaHost(),
                                           conversationsDirectory: dir, undoDeletionDelay: .milliseconds(40))
            try store.createNewConversation()  // launch lands on Today; topic-scoped tests open a topic explicitly
            let id = store.activeConversationID
            store.renameConversation(id, title: "等待撤销")
            let persistence = store.conversation.persistence
            let workspace = try #require(persistence.workspaceDirectory(for: id))
            let media = try #require(persistence.mediaDirectory(for: id))
            try Data([7]).write(to: media.appendingPathComponent("asset.bin"))

            try store.deleteConversation(id)
            #expect(store.pendingDeletionConversation?.summary.id == id)
            #expect(FileManager.default.fileExists(atPath: workspace.path))
            let worker = try #require(store.deletionTask)
            await worker.value
            #expect(!FileManager.default.fileExists(atPath: workspace.path))
            #expect(persistence.loadIndex().isEmpty && store.pendingDeletionConversation == nil)
        }
    }

    @Test func workspaceDoesNotFollowSymbolicLinksForAppendOrReclaim() throws {
        try withTempDirectory("minicpm-workspace") { dir in
        let manager = FileManager.default
        let external = dir.appendingPathComponent("outside")
        try manager.createDirectory(at: external, withIntermediateDirectories: true)
        let sentinel = external.appendingPathComponent("sentinel")
        let untouched = Data([0x09])
        try untouched.write(to: sentinel)
        let store = ConversationPersistenceStore(directory: dir.appendingPathComponent("Conversations"))
        let doc = ConversationDocument()
        try store.saveDocument(doc)
        let trace = try #require(store.traceURL(for: doc.id))
        try manager.removeItem(at: trace)
        try manager.createSymbolicLink(at: trace, withDestinationURL: sentinel)
        #expect(throws: CocoaError.self) {
            try store.appendTraceEvent(.liveSessionStarted(sessionID: UUID()), for: doc.id)
        }
        let media = try #require(store.mediaDirectory(for: doc.id))
        try manager.createSymbolicLink(at: media.appendingPathComponent("outside"), withDestinationURL: external)
        try store.deleteWorkspace(id: doc.id)
        #expect(try Data(contentsOf: sentinel) == untouched)
        }
    }

    @Test func toggleTemporaryConversationRestoresPreviousConversationAndClearsVault() throws {
        try withTempDirectory("minicpm-workspace") { dir in
        let store = DuplexSessionStore(runtime: SimulationRuntime(), mediaHost: FakeMediaHost(), conversationsDirectory: dir)
        let originalID = store.activeConversationID
        store.renameConversation(originalID, title: "常规工作区")

        try store.toggleTemporaryConversation()
        #expect(store.isTemporary)
        let tempAsset = UUID()
        store.temporaryMedia[tempAsset] = Data([0x01])

        try store.toggleTemporaryConversation()
        #expect(!store.isTemporary)
        #expect(store.activeConversationID == originalID)
        #expect(store.temporaryMedia[tempAsset] == nil)

        try store.createNewConversation(isTemporary: false)
        let emptyOrdinaryID = store.activeConversationID
        try store.toggleTemporaryConversation()
        #expect(store.isTemporary)
        try store.toggleTemporaryConversation()
        #expect(!store.isTemporary)
        #expect(store.activeConversationID != emptyOrdinaryID)
        #expect(store.timeline.isEmpty)
        }
    }
}
