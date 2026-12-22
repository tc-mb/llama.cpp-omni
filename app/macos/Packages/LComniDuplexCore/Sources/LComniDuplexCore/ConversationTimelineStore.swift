import Foundation
import Observation

public enum ConversationDateGroup: String, CaseIterable, Identifiable, Sendable {
    case today = "今天"
    case yesterday = "昨天"
    case earlier = "更早"

    public var id: String { rawValue }

    public var displayTitle: String {
        switch self {
        case .today: CoreL10n.string("今天")
        case .yesterday: CoreL10n.string("昨天")
        case .earlier: CoreL10n.string("更早")
        }
    }
}

@MainActor
@Observable
public final class ConversationTimelineStore {
    public struct PendingConversationDeletion: Equatable, Sendable {
        public let summary: ConversationSummary
        let document: ConversationDocument
        let index: Int
    }

    @ObservationIgnored public let persistence: ConversationPersistenceStore
    @ObservationIgnored public let temporaryMedia = TemporaryMediaVault()
    @ObservationIgnored public var onWillChangeActiveConversation: (@MainActor () -> Void)?
    @ObservationIgnored public var onDidDeleteConversation: (@MainActor (UUID) -> Void)?
    @ObservationIgnored var onDidDeleteConversationInternal: (@MainActor (UUID) -> Void)?

    /// Always-present pinned Today / Ambient Stream container (`information-architecture.md`, `I9`).
    public private(set) var ambientStream: ConversationSummary
    public var ambientStreamID: UUID { ambientStream.id }
    public var isViewingAmbientStream: Bool { !isTemporary && activeConversationID == ambientStream.id }

    /// Ordinary topic conversations (excluding the pinned Ambient Stream).
    public private(set) var conversations: [ConversationSummary] = []
    /// Unified sidebar list with the pinned Ambient Stream guaranteed at index 0.
    public var allConversations: [ConversationSummary] { [ambientStream] + conversations }
    public private(set) var activeConversationID: UUID
    public internal(set) var liveConversationID: UUID?
    var liveSessionIsTemporary = false
    public var searchQuery: String = ""

    public private(set) var isTemporary = false
    public var draftText: String = ""
    public var draftAttachments: [TurnAttachment] = []
    public private(set) var timeline: [TimelineEntry] = []
    public private(set) var recordings: [DualTrackRecordingRef] = []
    public var lastRecording: DualTrackRecordingRef? { recordings.last }
    /// Includes drafts of deletion still eligible for undo and data awaiting persistence.
    public var retainedRecordings: [DualTrackRecordingRef] {
        let ambientRecordings = (!isTemporary && activeConversationID == ambientStream.id) ? [] : ambientStreamDocument.recordings
        return recordings + ambientRecordings + inMemoryDocuments.values.flatMap(\.recordings) +
            (pendingDeletionConversation?.document.recordings ?? []) + conversations.compactMap(\.lastRecording)
    }
    public private(set) var pendingDeletionConversation: PendingConversationDeletion?
    public private(set) var persistenceError: String?

    var activeTurnID: UUID?
    var isCancellingTurn = false
    @ObservationIgnored private var activeTitle: String = "新对话"
    @ObservationIgnored private var activeKind: ConversationKind = .topic
    @ObservationIgnored private var activeCreatedAt: Date = .now
    @ObservationIgnored private var activeUpdatedAt: Date = .now
    @ObservationIgnored private var activeLastSummary: LiveSessionSummary?
    @ObservationIgnored private var ambientStreamDocument: ConversationDocument
    private enum TemporaryReturnTarget {
        case conversation(UUID)
        case freshOrdinary
    }

    @ObservationIgnored private var persistedIDs: Set<UUID> = []
    @ObservationIgnored private var inMemoryDocuments: [UUID: ConversationDocument] = [:]
    /// RAM-only snapshot of an active temporary live session while viewing another conversation (`I5` / `L4`).
    /// Never added to `conversations` or written to disk; cleared immediately once the live session ends.
    @ObservationIgnored private var liveTemporaryDocument: ConversationDocument?
    @ObservationIgnored private var temporaryReturnTarget: TemporaryReturnTarget?

    public init(persistenceDirectory: URL? = nil) {
        let persistence = ConversationPersistenceStore(directory: persistenceDirectory)
        self.persistence = persistence
        let index = persistence.loadIndex()
        let persistedAmbientSummary = index.first(where: \.isAmbientStream)
        let topicIndex = index.filter { !$0.isAmbientStream }

        let loadedAmbientDoc: ConversationDocument
        if let summary = persistedAmbientSummary {
            if let doc = persistence.loadDocument(id: summary.id) {
                var normalized = doc
                normalized.kind = .ambientStream
                loadedAmbientDoc = normalized
            } else {
                loadedAmbientDoc = ConversationDocument(
                    id: summary.id, title: summary.title, createdAt: summary.createdAt,
                    updatedAt: summary.updatedAt, lastRecording: summary.lastRecording, kind: .ambientStream
                )
            }
        } else {
            loadedAmbientDoc = ConversationDocument.makeAmbientStream()
        }
        ambientStreamDocument = loadedAmbientDoc
        ambientStream = loadedAmbientDoc.summary

        conversations = topicIndex
        persistedIDs = Set(topicIndex.map(\.id))
        if persistedAmbientSummary != nil {
            persistedIDs.insert(loadedAmbientDoc.id)
            inMemoryDocuments[loadedAmbientDoc.id] = loadedAmbientDoc
        }

        // Cold launch always lands on the pinned Today / Ambient Stream (desktop-surfaces spec):
        // topic chats stay in the sidebar and no blank topic is created.
        activeConversationID = loadedAmbientDoc.id
        apply(document: loadedAmbientDoc)
    }

    public var messages: [TurnMessage] {
        timeline.compactMap {
            if case .turnMessage(let msg) = $0 { return msg }
            return nil
        }
    }

    public var transcript: [LiveTranscriptEntry] {
        timeline.compactMap {
            if case .liveEntry(let entry) = $0 { return entry }
            return nil
        }
    }

    public var isGeneratingTurn: Bool { activeTurnID != nil || isCancellingTurn }

    public var isViewingOtherConversationDuringLive: Bool {
        liveConversationID != nil && liveConversationID != activeConversationID
    }

    /// True when the active conversation is temporary and holds unsent text/attachments, messages, or an active live session (`I5`).
    public var hasNonEmptyTemporaryContent: Bool {
        guard isTemporary else { return false }
        return !timeline.isEmpty
            || !draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || !draftAttachments.isEmpty
            || (liveSessionIsTemporary && liveConversationID == activeConversationID)
    }

    public var filteredConversations: [ConversationSummary] {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return conversations }
        return conversations.filter { $0.title.localizedCaseInsensitiveContains(q) }
    }

    public var filteredAllConversations: [ConversationSummary] {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return allConversations }
        return allConversations.filter { $0.title.localizedCaseInsensitiveContains(q) }
    }

    public func groupedFilteredConversations(now: Date = .now) -> [(group: ConversationDateGroup, items: [ConversationSummary])] {
        let calendar = Calendar.current
        var buckets: [ConversationDateGroup: [ConversationSummary]] = [:]
        for item in filteredConversations {
            let group: ConversationDateGroup
            if calendar.isDateInToday(item.updatedAt) || item.updatedAt > now {
                group = .today
            } else if calendar.isDateInYesterday(item.updatedAt) {
                group = .yesterday
            } else {
                group = .earlier
            }
            buckets[group, default: []].append(item)
        }
        return ConversationDateGroup.allCases.compactMap { group in
            guard let items = buckets[group], !items.isEmpty else { return nil }
            return (group, items)
        }
    }

    public func setTemporary(_ temporary: Bool) {
        guard isTemporary != temporary, liveConversationID == nil, !isGeneratingTurn else { return }
        createNewConversation(isTemporary: temporary)
    }

    public func createNewConversation(isTemporary: Bool = false) {
        if isTemporary {
            if !self.isTemporary {
                let current = currentDocumentSnapshot()
                let survives = current.isAmbientStream || !current.isEmptyContent ||
                    persistedIDs.contains(current.id) || liveConversationID == current.id
                temporaryReturnTarget = survives ? .conversation(current.id) : .freshOrdinary
            }
        } else {
            temporaryReturnTarget = nil
        }
        commitCurrentBeforeSwitch()
        activateFreshConversation(isTemporary: isTemporary)
    }

    /// Exits an active temporary conversation, restoring the previous ordinary conversation (or a fresh ordinary one).
    public func exitTemporaryConversation() {
        guard isTemporary, liveConversationID == nil, !isGeneratingTurn else { return }
        let target = temporaryReturnTarget
        temporaryReturnTarget = nil
        switch target {
        case .conversation(let id):
            if let doc = document(for: id) {
                activate(doc)
                return
            }
        case .freshOrdinary:
            activateFreshConversation(isTemporary: false)
            return
        case nil:
            break
        }
        if let first = conversations.first, let doc = document(for: first.id) {
            activate(doc)
        } else {
            activateFreshConversation(isTemporary: false)
        }
    }

    public func clearAllConversations(
        makeTemporary: Bool = false, reclaimRecording: (DualTrackRecordingRef) -> Void
    ) throws {
        guard liveConversationID == nil else { throw StoreActionRejection.liveSessionBlocksGlobalSwitch }
        let deletedIDs = Array(Set(
            [ambientStream.id] + conversations.map(\.id) + (pendingDeletionConversation.map { [$0.summary.id] } ?? [])
        ))
        var refs = conversations.flatMap { document(for: $0.id)?.recordings ?? [] }
        refs += (activeConversationID == ambientStream.id && !isTemporary) ? recordings : ambientStreamDocument.recordings
        refs += pendingDeletionConversation?.document.recordings ?? []
        try persistence.deleteAllDocuments()
        var reclaimed: Set<UUID> = []
        for ref in refs where reclaimed.insert(ref.id).inserted { reclaimRecording(ref) }

        temporaryMedia.clear()
        temporaryReturnTarget = nil
        pendingDeletionConversation = nil
        persistedIDs.removeAll()
        inMemoryDocuments.removeAll()
        conversations.removeAll()
        // Pinned Ambient Stream always exists, reset cleanly to an empty in-memory container.
        let freshAmbient = ConversationDocument.makeAmbientStream(id: ambientStream.id)
        ambientStreamDocument = freshAmbient
        ambientStream = freshAmbient.summary
        activateFreshConversation(isTemporary: makeTemporary)
        for id in deletedIDs {
            onDidDeleteConversationInternal?(id)
        }
    }

    /// Selects the pinned Today / Ambient Stream container (exiting temporary mode if active, `I5`).
    public func selectAmbientStream() {
        selectConversation(ambientStream.id)
    }

    /// Explicitly clears all content inside the pinned Today / Ambient Stream while keeping the container alive (`I9`).
    public func clearAmbientStream(reclaimRecording: (DualTrackRecordingRef) -> Void) throws {
        guard liveConversationID != ambientStream.id else { throw StoreActionRejection.liveSessionBlocksGlobalSwitch }
        if !isTemporary && activeConversationID == ambientStream.id && isGeneratingTurn {
            throw StoreActionRejection.invalidState
        }
        let current = document(for: ambientStream.id) ?? ambientStreamDocument
        var reclaimed: Set<UUID> = []
        for ref in current.recordings where reclaimed.insert(ref.id).inserted { reclaimRecording(ref) }
        if persistedIDs.contains(ambientStream.id) {
            try persistence.deleteWorkspace(id: ambientStream.id)
            persistedIDs.remove(ambientStream.id)
        }
        inMemoryDocuments.removeValue(forKey: ambientStream.id)
        let cleared = ConversationDocument.makeAmbientStream(id: ambientStream.id, createdAt: current.createdAt)
        ambientStreamDocument = cleared
        ambientStream = cleared.summary
        if !isTemporary && activeConversationID == ambientStream.id {
            apply(document: cleared)
        }
        savePersistedIndex()
    }

    /// Explicitly prunes entries inside the pinned Today / Ambient Stream older than `cutoffDate` (`I9`).
    @discardableResult
    public func pruneAmbientStream(
        olderThan cutoffDate: Date,
        reclaimRecording: (DualTrackRecordingRef) -> Void
    ) throws -> Int {
        guard liveConversationID != ambientStream.id else { throw StoreActionRejection.liveSessionBlocksGlobalSwitch }
        if !isTemporary && activeConversationID == ambientStream.id && isGeneratingTurn {
            throw StoreActionRejection.invalidState
        }
        var doc = document(for: ambientStream.id) ?? ambientStreamDocument
        let originalCount = doc.timeline.count
        var prunedSessionIDs: Set<UUID> = []
        var keptTimeline: [TimelineEntry] = []
        for entry in doc.timeline {
            let entryDate: Date
            switch entry {
            case .turnMessage(let msg): entryDate = msg.createdAt
            case .modelSwitch(let ev): entryDate = ev.timestamp
            case .liveSessionCard(let rec): entryDate = rec.createdAt ?? doc.updatedAt
            case .liveEntry(let live): entryDate = live.createdAt ?? doc.updatedAt
            }
            if entryDate < cutoffDate {
                if case .liveSessionCard(let rec) = entry { prunedSessionIDs.insert(rec.liveSessionID) }
                else if case .liveEntry(let live) = entry, let sid = live.sessionID { prunedSessionIDs.insert(sid) }
            } else {
                keptTimeline.append(entry)
            }
        }
        var keptRecordings: [DualTrackRecordingRef] = []
        var reclaimed: Set<UUID> = []
        for rec in doc.recordings {
            let recDate = rec.createdAt ?? doc.updatedAt
            if recDate < cutoffDate || prunedSessionIDs.contains(rec.liveSessionID) {
                if reclaimed.insert(rec.id).inserted { reclaimRecording(rec) }
            } else {
                keptRecordings.append(rec)
            }
        }
        doc.timeline = keptTimeline
        doc.recordings = keptRecordings
        let removedCount = originalCount - keptTimeline.count
        if doc.isEmptyContent {
            if persistedIDs.contains(doc.id) {
                try persistence.deleteWorkspace(id: doc.id)
                persistedIDs.remove(doc.id)
            }
            inMemoryDocuments.removeValue(forKey: doc.id)
            ambientStreamDocument = doc
            ambientStream = doc.summary
            if !isTemporary && activeConversationID == doc.id { apply(document: doc) }
            savePersistedIndex()
        } else if removedCount > 0 || !reclaimed.isEmpty {
            saveOrdinary(doc, touch: false)
        }
        return removedCount
    }

    /// Appends a non-temporary turn message directly into the pinned Today / Ambient Stream (`I5` isolated).
    public func appendToAmbientStream(_ message: TurnMessage, isFromTemporaryContext: Bool = false) {
        guard !isFromTemporaryContext else { return }
        var doc = document(for: ambientStream.id) ?? ambientStreamDocument
        doc.timeline.append(.turnMessage(message))
        saveOrdinary(doc, touch: true)
    }

    /// Appends a non-temporary live entry directly into the pinned Today / Ambient Stream (`I5` isolated).
    public func appendToAmbientStream(_ entry: LiveTranscriptEntry, isFromTemporaryContext: Bool = false) {
        guard !isFromTemporaryContext else { return }
        var doc = document(for: ambientStream.id) ?? ambientStreamDocument
        doc.timeline.append(.liveEntry(entry))
        saveOrdinary(doc, touch: true)
    }

    public func selectConversation(_ id: UUID) {
        if let tempLive = liveTemporaryDocument, id == tempLive.id {
            temporaryReturnTarget = nil
            commitCurrentBeforeSwitch()
            liveTemporaryDocument = nil
            activate(tempLive, isTemporary: true)
            return
        }
        guard id != activeConversationID || isTemporary, let document = document(for: id) else { return }
        temporaryReturnTarget = nil
        commitCurrentBeforeSwitch()
        activate(document)
    }

    public func returnToLiveConversation() {
        guard let liveConversationID else { return }
        selectConversation(liveConversationID)
    }

    public func renameConversation(_ id: UUID, title: String) {
        guard id != ambientStream.id else { return }
        let title = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty, var doc = document(for: id), doc.title != title else { return }
        doc.title = title
        saveOrdinary(doc, touch: true)
    }

    public func deleteConversation(_ id: UUID, reclaimRecording: (DualTrackRecordingRef) -> Void) throws {
        try checkDeletion(id)
        guard let index = conversations.firstIndex(where: { $0.id == id }), let doc = document(for: id) else { return }
        try commitConversationDeletion(reclaimRecording: reclaimRecording)
        pendingDeletionConversation = PendingConversationDeletion(summary: conversations.remove(at: index), document: doc, index: index)
        replaceActiveIfDeleted(id)
        // Keep the durable index unchanged during undo. A restart before commit cancels the deletion.
    }

    public func undoConversationDeletion() {
        guard let pending = pendingDeletionConversation else { return }
        pendingDeletionConversation = nil
        inMemoryDocuments[pending.document.id] = pending.document
        conversations.insert(pending.summary, at: min(pending.index, conversations.count))
    }

    public func commitConversationDeletion(reclaimRecording: (DualTrackRecordingRef) -> Void) throws {
        guard let pending = pendingDeletionConversation else { return }
        try deleteConversationImmediately(pending.summary.id, reclaimRecording: reclaimRecording)
    }

    public func deleteConversationImmediately(_ id: UUID, reclaimRecording: (DualTrackRecordingRef) -> Void) throws {
        try checkDeletion(id)
        let pending = pendingDeletionConversation?.summary.id == id ? pendingDeletionConversation : nil
        guard let doc = pending?.document ?? document(for: id) else { return }
        try persistence.deleteWorkspace(id: id)
        doc.recordings.forEach(reclaimRecording)
        if pending != nil { pendingDeletionConversation = nil }
        persistedIDs.remove(id)
        inMemoryDocuments.removeValue(forKey: id)
        conversations.removeAll { $0.id == id }
        replaceActiveIfDeleted(id)
        savePersistedIndex()
        onDidDeleteConversationInternal?(id)
        onDidDeleteConversation?(id)
    }

    // MARK: - Timeline mutations

    func appendTurnMessage(_ message: TurnMessage) {
        timeline.append(.turnMessage(message))
        if message.role == .user, activeKind != .ambientStream, activeTitle == "新对话" {
            let title = message.text.trimmingCharacters(in: .whitespacesAndNewlines)
            if !title.isEmpty { activeTitle = String(title.prefix(28)) }
        }
        persistActiveIfOrdinary()
    }

    func mutateTurnMessage(at index: Int, _ body: (inout TurnMessage) -> Void) {
        guard timeline.indices.contains(index), case .turnMessage(var message) = timeline[index] else { return }
        body(&message)
        timeline[index] = .turnMessage(message)
        if !message.isStreaming { persistActiveIfOrdinary() }
    }

    @discardableResult
    func upsertSpecialistDispatch(_ step: SpecialistDispatchStep, forMessageID messageID: UUID) -> Bool {
        guard let index = timeline.lastIndex(where: {
            if case .turnMessage(let message) = $0 { return message.id == messageID }
            return false
        }) else { return false }
        mutateTurnMessage(at: index) { msg in
            if let existing = msg.dispatchSteps.firstIndex(where: { $0.id == step.id }) {
                msg.dispatchSteps[existing] = step
            } else {
                msg.dispatchSteps.append(step)
            }
        }
        if !isTemporary && (step.readiness == .completed || step.readiness == .fallback) {
            appendTrace(.specialistDispatched(messageID: messageID, step: step), for: activeConversationID)
        }
        return true
    }

    @discardableResult
    func appendActionTraceItem(_ item: ActionTraceItem, forMessageID messageID: UUID) -> Bool {
        guard let index = timeline.lastIndex(where: {
            if case .turnMessage(let message) = $0 { return message.id == messageID }
            return false
        }) else { return false }
        mutateTurnMessage(at: index) { msg in
            var trace = msg.actionTrace ?? TurnActionTrace()
            if let existing = trace.actionItems.firstIndex(where: { $0.id == item.id }) {
                trace.actionItems[existing] = item
            } else {
                trace.actionItems.append(item)
            }
            msg.actionTrace = trace
        }
        return true
    }

    func removeTurnPair(endingAt index: Int) {
        timeline.removeSubrange((index - 1)...index)
        persistActiveIfOrdinary()
    }

    func activeTurnIndex(for id: UUID) -> Int? {
        guard id == activeTurnID else { return nil }
        return timeline.lastIndex {
            if case .turnMessage(let message) = $0 { return message.id == id }
            return false
        }
    }

    func recordTurnCompletion(id: UUID) {
        guard !isTemporary else { return }
        appendTrace(.turnCompleted(messageID: id), for: activeConversationID)
    }

    func recordModelSwitch(_ event: ModelSwitchEvent, conversationID: UUID) {
        guard var doc = document(for: conversationID), !doc.isEmptyContent else { return }
        doc.timeline.append(.modelSwitch(event))
        saveOrdinary(doc, touch: true)
        appendTrace(.modelSwitched(event), for: conversationID)
    }

    func recordLiveStart(sessionID: UUID) {
        guard !liveSessionIsTemporary, let id = liveConversationID, let doc = document(for: id) else { return }
        saveOrdinary(doc, touch: true)
        appendTrace(.liveSessionStarted(sessionID: sessionID), for: id)
    }

    func appendLiveEntry(_ entry: LiveTranscriptEntry) {
        guard let id = liveConversationID else { return }
        if liveSessionIsTemporary {
            // I5: temporary live entries stay RAM-only (zero disk files/index), visible while active and wiped on leave.
            if case .userNote(_, _, _, let asset?) = entry.kind {
                guard asset.storedFilename == nil, asset.thumbnailFilename == nil, temporaryMedia[asset.id] != nil else { return }
            }
            if case .toolCall(let record) = entry.kind, record.boundaryFramePath != nil {
                return
            }
            if id == activeConversationID && isTemporary {
                timeline.append(.liveEntry(entry))
            } else if liveTemporaryDocument?.id == id {
                liveTemporaryDocument?.timeline.append(.liveEntry(entry))
            }
            return
        }
        guard var doc = document(for: id) else { return }
        if !doc.isAmbientStream, doc.title == "新对话" || doc.title == "实时对话",
           case .userNote(_, let text, _, _) = entry.kind {
            let title = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            if !title.isEmpty { doc.title = String(title.prefix(28)) }
        }
        doc.timeline.append(.liveEntry(entry))
        saveOrdinary(doc, touch: true)
    }

    @discardableResult
    func mutateLiveEntry(id entryID: UUID, _ transform: (LiveTranscriptEntry) -> LiveTranscriptEntry) -> Bool {
        guard let id = liveConversationID else { return false }
        if liveSessionIsTemporary {
            if id == activeConversationID && isTemporary {
                guard let index = timeline.lastIndex(where: { $0.id == entryID }),
                      case .liveEntry(let existing) = timeline[index] else { return false }
                let updated = transform(existing)
                guard updated != existing else { return true }
                timeline[index] = .liveEntry(updated)
                return true
            } else if var tempDoc = liveTemporaryDocument, tempDoc.id == id {
                guard let index = tempDoc.timeline.lastIndex(where: { $0.id == entryID }),
                      case .liveEntry(let existing) = tempDoc.timeline[index] else { return false }
                let updated = transform(existing)
                guard updated != existing else { return true }
                tempDoc.timeline[index] = .liveEntry(updated)
                liveTemporaryDocument = tempDoc
                return true
            }
            return false
        }
        guard var doc = document(for: id),
              let index = doc.timeline.lastIndex(where: { $0.id == entryID }),
              case .liveEntry(let existing) = doc.timeline[index] else { return false }
        let updated = transform(existing)
        guard updated != existing else { return true }
        doc.timeline[index] = .liveEntry(updated)
        saveOrdinary(doc, touch: true)
        return true
    }

    public func containsLiveSnapshot(conversationID: UUID, assetID: UUID) -> Bool {
        let entries: [TimelineEntry]
        if conversationID == activeConversationID { entries = timeline }
        else if liveTemporaryDocument?.id == conversationID { entries = liveTemporaryDocument?.timeline ?? [] }
        else if let pending = pendingDeletionConversation, pending.document.id == conversationID { entries = pending.document.timeline }
        else { entries = document(for: conversationID)?.timeline ?? [] }
        return entries.contains {
            guard case .liveEntry(let entry) = $0 else { return false }
            switch entry.kind {
            case .userNote(_, _, _, let asset?): return asset.id == assetID
            case .toolCall(let record): return record.boundaryFrameAsset?.id == assetID
            default: return false
            }
        }
    }

    /// Discards the RAM-only temporary live container if the live session ended while viewing another conversation (`I5`).
    func discardEndedBackgroundTemporaryLive() {
        guard liveSessionIsTemporary else { return }
        if liveTemporaryDocument != nil {
            liveTemporaryDocument = nil
            if !isTemporary { temporaryMedia.clear() }
        }
    }

    func recordLiveCompletion(sessionID: UUID, recording: DualTrackRecordingRef?, summary: LiveSessionSummary?) {
        guard !liveSessionIsTemporary, let id = liveConversationID, var doc = document(for: id) else { return }
        var recording = recording
        if recording?.id != sessionID { recording?.sessionID = sessionID }
        recording?.summary = summary
        if let recording {
            doc.recordings.append(recording)
            let position = doc.timeline.firstIndex { $0.belongsToLiveSession(sessionID) } ?? doc.timeline.endIndex
            doc.timeline.insert(.liveSessionCard(recording), at: position)
        }
        if let summary { doc.lastSummary = summary }
        saveOrdinary(doc, touch: true)
        if let recording { saveSession(recording, for: id) }
        appendTrace(.liveSessionEnded(sessionID: sessionID), for: id)
    }

    // MARK: - Transcription writeback

    public func setTranscriptionState(conversationID: UUID, sessionID: UUID, state: SessionTranscriptionState) {
        updateTranscription(conversationID: conversationID, sessionID: sessionID, state: state)
    }

    public func applyUserTranscription(conversationID: UUID, sessionID: UUID, segments: [UserTranscriptSegment]) {
        updateTranscription(conversationID: conversationID, sessionID: sessionID, state: .completed) { doc in
            doc.timeline.removeAll {
                guard case .liveEntry(let entry) = $0, entry.sessionID == sessionID,
                      case .userSpeech = entry.kind else { return false }
                return true
            }
            var ids: Set<UUID> = []
            let track = doc.recordings.first { $0.liveSessionID == sessionID }?.trackIndex
            let speech = segments.compactMap { segment -> TimelineEntry? in
                guard let elapsed = Int(exactly: segment.startSeconds.rounded(.down)), segment.startSeconds >= 0,
                      segment.endSeconds.isFinite, segment.endSeconds >= segment.startSeconds,
                      ids.insert(segment.id).inserted else { return nil }
                return .liveEntry(.init(id: segment.id, elapsedSeconds: elapsed, kind: .userSpeech(text: segment.text),
                                        sessionID: sessionID, startSeconds: segment.startSeconds, endSeconds: segment.endSeconds,
                                        createdAt: track?.microphoneDate(at: segment.startSeconds)))
            }
            let indices = doc.timeline.indices.filter { doc.timeline[$0].belongsToLiveSession(sessionID) }
            // Swift's stable sort keeps existing entries first on ties, then the input segment order.
            let merged = (indices.map { doc.timeline[$0] } + speech).sorted { $0.liveOffset < $1.liveOffset }
            for (index, entry) in zip(indices, merged) { doc.timeline[index] = entry }
            let anchor = indices.last ?? doc.timeline.firstIndex {
                if case .liveSessionCard(let recording) = $0 { return recording.liveSessionID == sessionID }
                return false
            }
            doc.timeline.insert(contentsOf: merged.dropFirst(indices.count), at: anchor.map { $0 + 1 } ?? doc.timeline.endIndex)
            if !doc.isAmbientStream && (doc.title == "新对话" || doc.title == "实时对话") {
                for item in merged {
                    guard case .liveEntry(let entry) = item, case .userSpeech(let text) = entry.kind else { continue }
                    let title = text.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !title.isEmpty { doc.title = String(title.prefix(24)); break }
                }
            }
            return merged.compactMap { item in
                guard case .liveEntry(let entry) = item, case .userSpeech(let text) = entry.kind,
                      let start = entry.startSeconds, let end = entry.endSeconds else { return nil }
                return UserTranscriptSegment(id: entry.id, startSeconds: start, endSeconds: end, text: text)
            }
        }
    }

    private func updateTranscription(conversationID: UUID, sessionID: UUID, state: SessionTranscriptionState,
                                     merge: (inout ConversationDocument) -> [UserTranscriptSegment]? = { _ in nil }) {
        // Only a visible ordinary conversation with a matching finalized recording admits writeback.
        guard var doc = document(for: conversationID),
              persistence.directory == nil || persistence.hasStoredDocument(id: conversationID),
              let index = doc.recordings.firstIndex(where: { $0.liveSessionID == sessionID }) else { return }
        doc.recordings[index].transcriptionState = state
        let recording = doc.recordings[index]
        if let card = doc.timeline.firstIndex(where: {
            if case .liveSessionCard(let ref) = $0 { return ref.liveSessionID == sessionID }
            return false
        }) {
            doc.timeline[card] = .liveSessionCard(recording)
        }
        let segments = merge(&doc)
        // Background processing should not reorder the user's sidebar history.
        saveOrdinary(doc)
        saveSession(recording, for: conversationID, transcriptionSegments: segments)
    }

    // MARK: - Persistence and activation

    private func checkDeletion(_ id: UUID) throws {
        guard id != ambientStream.id else { throw StoreActionRejection.cannotDeleteAmbientStream }
        guard liveConversationID != id else { throw StoreActionRejection.liveSessionBlocksGlobalSwitch }
        if activeConversationID == id, isGeneratingTurn { throw StoreActionRejection.invalidState }
    }

    private func replaceActiveIfDeleted(_ id: UUID) {
        guard activeConversationID == id else { return }
        if let next = conversations.first, let doc = document(for: next.id) { activate(doc) }
        else { activateFreshConversation(isTemporary: false) }
    }

    private func activateFreshConversation(isTemporary: Bool) {
        let fresh = ConversationDocument()
        activate(fresh, isTemporary: isTemporary)
        if !isTemporary { conversations.insert(fresh.summary, at: 0) }
    }

    private func activate(_ doc: ConversationDocument, isTemporary: Bool = false) {
        if doc.id != activeConversationID { onWillChangeActiveConversation?() }
        // Preserve in-memory temporary media while a temporary live session is still active (`A-C1`);
        // wipe immediately on all ordinary switches once no temporary live session is alive (`I5`).
        if !(liveSessionIsTemporary && liveConversationID != nil) {
            temporaryMedia.clear()
        }
        activeConversationID = doc.id
        self.isTemporary = isTemporary
        apply(document: doc)
    }

    func seedInMemoryDocuments(_ documents: [ConversationDocument]) {
        guard persistence.directory == nil, let first = documents.first else { return }
        inMemoryDocuments = Dictionary(uniqueKeysWithValues: documents.map { ($0.id, $0) })
        conversations = documents.map(\.summary)
        activate(first)
    }

    private func commitCurrentBeforeSwitch() {
        if isTemporary {
            if liveSessionIsTemporary && liveConversationID == activeConversationID {
                liveTemporaryDocument = currentDocumentSnapshot()
            }
            return
        }
        let doc = currentDocumentSnapshot()
        if doc.isAmbientStream {
            ambientStreamDocument = doc
            ambientStream = doc.summary
            if !doc.isEmptyContent || persistedIDs.contains(doc.id) || liveConversationID == doc.id {
                saveOrdinary(doc)
            }
            return
        }
        if !doc.isEmptyContent || persistedIDs.contains(doc.id) || liveConversationID == doc.id {
            saveOrdinary(doc)
        } else {
            conversations.removeAll { $0.id == doc.id }
        }
    }

    /// Returns a read-only snapshot of an ordinary (non-temporary) conversation document (`I5`).
    public func readOrdinaryDocument(for id: UUID) -> ConversationDocument? {
        document(for: id)
    }

    /// History queries take a value snapshot; cold documents are read by the search worker.
    func historySnapshot() -> (current: UUID, summaries: [ConversationSummary], cached: [UUID: ConversationDocument])? {
        guard !(liveConversationID == nil ? isTemporary : liveSessionIsTemporary) else { return nil }
        var cached = inMemoryDocuments
        cached[ambientStream.id] = ambientStreamDocument
        if !isTemporary { cached[activeConversationID] = currentDocumentSnapshot() }
        return (liveConversationID ?? activeConversationID, allConversations, cached)
    }

    private func document(for id: UUID) -> ConversationDocument? {
        if id == ambientStream.id {
            if !isTemporary && activeConversationID == id { return currentDocumentSnapshot() }
            return inMemoryDocuments[id] ?? persistence.loadDocument(id: id) ?? ambientStreamDocument
        }
        guard let summary = conversations.first(where: { $0.id == id }) else { return nil }
        if activeConversationID == id { return isTemporary ? nil : currentDocumentSnapshot() }
        return inMemoryDocuments[id] ?? persistence.loadDocument(id: id) ??
            ConversationDocument(id: id, title: summary.title, createdAt: summary.createdAt,
                                 updatedAt: summary.updatedAt, lastRecording: summary.lastRecording, kind: summary.kind)
    }

    private func apply(document: ConversationDocument) {
        activeTitle = document.title
        activeKind = document.kind
        activeCreatedAt = document.createdAt
        activeUpdatedAt = document.updatedAt
        timeline = document.timeline
        draftText = document.draftText
        draftAttachments = document.draftAttachments
        recordings = document.recordings
        activeLastSummary = document.lastSummary
    }

    private func currentDocumentSnapshot() -> ConversationDocument {
        ConversationDocument(id: activeConversationID, title: activeTitle, createdAt: activeCreatedAt, updatedAt: activeUpdatedAt,
                             timeline: timeline, draftText: draftText, draftAttachments: draftAttachments,
                             recordings: recordings, lastSummary: activeLastSummary, kind: activeKind)
    }

    private func persistActiveIfOrdinary() {
        guard !isTemporary else { return }
        saveOrdinary(currentDocumentSnapshot(), touch: true)
    }

    private func saveOrdinary(_ document: ConversationDocument, touch: Bool = false) {
        var doc = document
        if touch { doc.updatedAt = .now }
        inMemoryDocuments[doc.id] = doc
        if doc.isAmbientStream {
            ambientStreamDocument = doc
            ambientStream = doc.summary
            if !isTemporary && doc.id == activeConversationID { apply(document: doc) }
        } else {
            if !isTemporary && doc.id == activeConversationID { apply(document: doc) }
            if let idx = conversations.firstIndex(where: { $0.id == doc.id }) { conversations[idx] = doc.summary }
            else { conversations.insert(doc.summary, at: 0) }
            conversations.sort { $0.updatedAt > $1.updatedAt }
        }
        do {
            try persistence.saveDocument(doc)
            persistedIDs.insert(doc.id)
            savePersistedIndex()
        } catch { persistenceError = error.localizedDescription }
    }

    private func savePersistedIndex() {
        var summaries: [ConversationSummary] = []
        if persistedIDs.contains(ambientStream.id) {
            summaries.append(ambientStream)
        }
        summaries.append(contentsOf: conversations.filter { persistedIDs.contains($0.id) })
        if let pending = pendingDeletionConversation, persistedIDs.contains(pending.summary.id) {
            summaries.append(pending.summary)
        }
        summaries = ConversationPersistenceStore.sortIndex(summaries)
        do { try persistence.saveIndex(summaries) }
        catch { persistenceError = error.localizedDescription }
    }

    private func appendTrace(_ event: ConversationTraceEvent, for id: UUID) {
        do { try persistence.appendTraceEvent(event, for: id) }
        catch { persistenceError = error.localizedDescription }
    }

    private func saveSession(_ recording: DualTrackRecordingRef, for id: UUID, transcriptionSegments: [UserTranscriptSegment]? = nil) {
        do { try persistence.saveSession(recording, conversationID: id, transcriptionSegments: transcriptionSegments) }
        catch { persistenceError = error.localizedDescription }
    }
}

private extension TimelineEntry {
    func belongsToLiveSession(_ id: UUID) -> Bool {
        if case .liveEntry(let entry) = self { return entry.sessionID == id }
        return false
    }

    var liveOffset: Double {
        // Notes without a recording offset precede the first recorded sample. Stable sort keeps their order.
        if case .liveEntry(let entry) = self { return entry.startSeconds ?? 0 }
        return 0
    }
}
