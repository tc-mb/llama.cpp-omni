import Foundation
import Observation

// State and rules of the client. Words live in the app layer: everything here that reaches
// the screen is a typed value, so the rules can be tested and the copy can be translated.
// The product rules are docs/03-structure.md, docs/05-states.md and docs/08-privacy.md.

public enum BackendState: Sendable {
    case noGPU, notResponding, noModel, ready
}

/// The answer to "where does my content go", wherever the UI states it.
/// The answer to "where does my content go". There is one answer now: nowhere.
public enum PrivacyStatement: Hashable, Sendable {
    case onDevice
}

public enum OnboardingStep: Sendable {
    case welcome, model, download
}

public enum SettingsPage: String, Hashable, Identifiable, Sendable {
    case index, general, reply, models, generation, parameters, privacy
    public var id: String { rawValue }
}

public struct DownloadState: Hashable, Sendable {
    public var optionID: String
    public var fraction: Double
    public var status: DownloadStatus
}

public struct DraftAttachment: Identifiable, Hashable, Sendable {
    public var attachment: Attachment
    public var isProcessing: Bool
    public var id: UUID { attachment.id }
}

public struct Draft: Hashable, Sendable {
    public var text = ""
    public var attachments: [DraftAttachment] = []
    public var hasContent: Bool {
        !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !attachments.isEmpty
    }
}

public struct SwapFailure: Hashable, Sendable {
    public var optionID: String
    /// What the app went back to. nil means nothing is in memory and the wait stays until a retry.
    public var restoredTo: String?
}

public enum PermissionKind: Sendable {
    case camera
}

/// In priority order, see `AppModel.banner`.
public enum Banner: Hashable, Sendable {
    case permissionDenied(PermissionKind)
    case noModel, noGPU
    case notResponding
    case downloading(DownloadState, ModelOption)
    case swapFailed(ModelOption, restoredTo: ModelOption?)
    case crashedLoading(ModelOption)
    case preparing(ModelOption)
    case switching(ModelOption)
}

public enum Notice: Hashable, Sendable {
    case deleted(title: String)
    case deletedSeveral(count: Int)
    case pinned(count: Int)
    case unpinned(count: Int)
    case temporaryCleared
    case modelReady(name: String)
    case modelRemoved(name: String)
    case loadCancelled(backTo: String)
    case replyNotFinished
    case replyInOtherConversation
    case paramsReset
    case notConnectedYet
    case actionFailed
    case imported(added: Int, skipped: Int)
    case modelCannotSeeImages(name: String)
    case imageUnreadable(name: String, reason: String)
}

public struct ToastAction {
    public enum Kind: Sendable { case undo }

    public var kind: Kind
    public var run: @MainActor () -> Void
}

public struct Toast: Identifiable {
    public var id = UUID()
    public var notice: Notice
    public var action: ToastAction?
}

public struct ExportedFile: Identifiable, Hashable, Sendable {
    public var id: URL { url }
    public var url: URL

    public init(url: URL) { self.url = url }
}

public struct ReplyState: Hashable, Sendable {
    public var conversationID: UUID
    public var itemID: UUID
}

@MainActor
@Observable
public final class AppModel {
    @ObservationIgnored private let localEngine: any Engine
    @ObservationIgnored private let modelStore: any ModelStore
    @ObservationIgnored private let persistence: any Persistence
    @ObservationIgnored private let services: AppServices

    public private(set) var onboarding: OnboardingStep?
    public private(set) var conversations: [Conversation]
    public private(set) var currentID: UUID
    public private(set) var drafts: [UUID: Draft] = [:]

    public private(set) var device: DeviceProfile?
    public private(set) var catalog: [ModelOption] = []
    public private(set) var installed: Set<String> = []
    /// Bytes already on disk for models that were never finished, per model id. Surfaced so a row
    /// can offer to resume or to reclaim the space, instead of hiding a multi-gigabyte file that
    /// nothing in the UI mentioned.
    public private(set) var partials: [String: Int64] = [:]
    public private(set) var download: DownloadState?

    /// The app's one current model. It belongs to the app, not to a conversation.
    public private(set) var currentOptionID: String?
    /// What the on-device engine holds. nil before the first load and after a release.
    public private(set) var loadedOptionID: String?
    public private(set) var loadingOptionID: String?
    public private(set) var swapFailure: SwapFailure?
    public private(set) var crashedLoadOptionID: String?

    public private(set) var isResponding = true

    public private(set) var reply: ReplyState?
    /// A sent message waiting for the model. One at a time: a second send during the wait stays in the box.
    public private(set) var isQueued = false
    public private(set) var toast: Toast?
    public var permissionDenied: PermissionKind?
    /// 思考模式. Kept for a model that actually reasons; the shipped GGUFs close the think block,
    /// so nothing in the UI turns it on yet.
    public var thinking = false
    public var settingsRoute: SettingsPage?

    public var prefs: Prefs { didSet { persist() } }
    public var persona: String { didSet { persist() } }
    public private(set) var memories: [String]
    public private(set) var preset: Preset
    public private(set) var params: GenerationParams
    /// The picked file could not be read. Shown in settings; conversations stay as they were.
    public private(set) var importFailed = false
    public var exportFile: ExportedFile?
    public var isPickingImport = false
    public private(set) var isLocked = false
    public private(set) var isScreenCaptured = false
    public private(set) var thermal = ThermalLevel.nominal

    @ObservationIgnored private var onboarded: Bool
    @ObservationIgnored private var startTask: Task<Void, Never>?
    @ObservationIgnored private var loadTask: Task<Void, Never>?
    @ObservationIgnored private var replyTask: Task<Void, Never>?
    @ObservationIgnored private var pendingAfterLoad: [@MainActor () -> Void] = []
    @ObservationIgnored private var downloadHandle: (any DownloadHandle)?
    @ObservationIgnored private var prepareTasks: [UUID: Task<PreparedImage?, Never>] = [:]
    @ObservationIgnored private var leftAt: Date?

    public init(localEngine: any Engine, modelStore: any ModelStore, persistence: any Persistence, services: AppServices = .unconnected) {
        self.localEngine = localEngine
        self.modelStore = modelStore
        self.persistence = persistence
        self.services = services

        let saved = persistence.load() ?? Snapshot()
        onboarded = saved.onboarded
        prefs = saved.prefs
        persona = saved.persona
        memories = saved.memories
        preset = saved.preset
        params = saved.params
        currentOptionID = saved.optionID

        let blank = Conversation()
        if saved.prefs.openTo == .last, let last = saved.currentID, saved.conversations.contains(where: { $0.id == last }) {
            conversations = saved.conversations
            currentID = last
        } else {
            conversations = [blank] + saved.conversations
            currentID = blank.id
        }
    }

    /// The stubbed app. Swap the engines and store here when the real ones exist.
    public static func stubbed(arguments: [String] = []) -> AppModel {
        let options = StubOptions(arguments: arguments)
        let persistence = JSONFilePersistence()
        return AppModel(
            localEngine: StubEngine(options: options),
            modelStore: StubModelStore(file: AppPaths.root.appendingPathComponent("stub-installed.json")),
            persistence: persistence,
            services: options.demoServices ? .demo(conditions: options.conditions, lockPasses: options.lockPasses) : .unconnected
        )
    }

    /// Reads the device and starts preparing the model right away: the wait passes while the user types.
    /// Safe to call from more than one place: later callers wait for the same startup instead of
    /// returning while `catalog` and `installed` are still empty.
    public func start() async {
        if let startTask {
            await startTask.value
            return
        }
        let task = Task { @MainActor in await self.performStart() }
        startTask = task
        await task.value
    }

    private func performStart() async {
        // Before anything renders, so content never flashes ahead of the lock.
        isLocked = prefs.appLock && services.lock.isAvailable
        watchConditions()
        let profile = await localEngine.probe()
        device = profile
        isResponding = profile.isResponding
        catalog = await modelStore.catalog(device: profile)
        installed = Set(await modelStore.installed())
        await refreshPartials()
        if currentOptionID == nil || option(currentOptionID) == nil {
            // Prefer a model the app itself offers: a leftover folder from development must not be
            // chosen for the user, and must not be what gets loaded before the first frame.
            currentOptionID = (catalog.first { $0.isListed && installed.contains($0.id) }
                ?? catalog.first { $0.isRecommended }
                ?? catalog.first)?.id
        }
        guard onboarded else {
            onboarding = .welcome
            return
        }
        // A model too big for the device would crash every launch, so a load that died is not retried by itself.
        if let marker = persistence.loadMarker {
            crashedLoadOptionID = marker
            persistence.setLoadMarker(nil)
            return
        }
        // Load without being asked only for a model the app offers. A folder discovered in the
        // container is still selectable, but mapping gigabytes of someone's stale experiment before
        // the first frame is not something to do on their behalf.
        if currentOption?.isListed == true {
            loadModel()
        }
    }

    // MARK: Derived state

    public var current: Conversation { conversations.first { $0.id == currentID } ?? conversations[0] }
    public var currentOption: ModelOption? { option(currentOptionID) }
    public var isReplyingHere: Bool { reply?.conversationID == currentID }
    public var canRemember: Bool { prefs.memory && !current.isTemporary }
    public func option(_ id: String?) -> ModelOption? { catalog.first { $0.id == id } }

    /// One row per model: the spec on disk, or the one to suggest. Only one spec of a model stays on disk.
    public var modelChoices: [ModelOption] {
        var seen = Set<String>()
        return catalog
            .sorted { lhs, rhs in installed.contains(lhs.id) && !installed.contains(rhs.id) }
            .filter { seen.insert($0.modelID).inserted }
    }

    public func can(_ capability: Capability) -> Bool { currentOption?.capabilities.contains(capability) ?? false }

    public var backendState: BackendState {
        if device?.canRun == false { return .noGPU }
        if !isResponding { return .notResponding }
        if !installed.contains(currentOptionID ?? "") { return .noModel }
        return .ready
    }

    public var backendReady: Bool { backendState == .ready }

    /// Blocks the send button. In the other failed states the message stays in the thread with a retry.
    public var cannotSend: Bool {
        switch backendState {
        case .noModel, .noGPU: true
        default: false
        }
    }

    public var privacy: PrivacyStatement { .onDevice }

    public var banner: Banner? {
        if let permissionDenied { return .permissionDenied(permissionDenied) }
        switch backendState {
        case .noGPU: return .noGPU
        case .notResponding: return .notResponding
        case .noModel:
            // Downloading supersedes it; otherwise say what is missing. Onboarding can be skipped
            // now, so "no model" is a state someone can sit in on purpose, and a silent one would
            // leave the send button disabled with nothing explaining why.
            if let model = currentOption, let download, download.optionID == model.id {
                return .downloading(download, model)
            }
            return noModelHintDismissed ? nil : .noModel
        case .ready: break
        }
        if let swapFailure, let failed = option(swapFailure.optionID) {
            return .swapFailed(failed, restoredTo: option(swapFailure.restoredTo))
        }
        if let crashed = option(crashedLoadOptionID) { return .crashedLoading(crashed) }
        if let loading = option(loadingOptionID) {
            return loadedOptionID == nil ? .preparing(loading) : .switching(loading)
        }
        return nil
    }

    // MARK: Onboarding

    public func finishWelcome() { onboarding = .model }

    public func chooseOnboardingModel(_ id: String) {
        currentOptionID = id
        // A model already on disk — side-loaded for testing, or left from a previous install —
        // needs no download; asking for one would fetch 15 GB that is already there.
        if installed.contains(id) {
            leaveOnboarding()
            loadModel()
            return
        }
        onboarding = .download
        startDownload(id)
    }

    /// Said "知道了" to the no-model hint. Per session rather than persisted: the next launch should
    /// still mention it once, and a model that goes missing mid-session should not nag twice.
    public private(set) var noModelHintDismissed = false
    public func dismissNoModelHint() { noModelHintDismissed = true }

    /// Enters the app, model or not. A download already running goes on and the banner above the
    /// composer tracks it; with no model at all, the thread says so and offers the model page, so
    /// skipping is a detour rather than a dead end.
    public func leaveOnboarding() {
        onboarding = nil
        onboarded = true
        persist()
    }

    // MARK: Conversations

    public func select(_ id: UUID) {
        guard conversations.contains(where: { $0.id == id }) else { return }
        leaveTemporary(next: id)
        currentID = id
        edit(id) { $0.hasUnread = false }
        persist()
    }

    public func newConversation() {
        if let blank = conversations.first(where: \.isFresh) {
            select(blank.id)
            return
        }
        let fresh = Conversation()
        conversations.insert(fresh, at: 0)
        select(fresh.id)
    }

    public func rename(_ id: UUID, to title: String) {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        edit(id) {
            $0.title = trimmed
            $0.autoTitle = false
        }
        persist()
    }

    /// The history list's order: pinned first, then newest. Fresh blank chats are not listed.
    public var historyOrder: [Conversation] {
        conversations
            .filter { !$0.isFresh }
            .sorted { lhs, rhs in
                if lhs.isPinned != rhs.isPinned { return lhs.isPinned }
                return lhs.updatedAt > rhs.updatedAt
            }
    }

    /// Pins or unpins several chats at once. A pinned chat sorts above the day groups.
    public func setPinned(_ ids: Set<UUID>, pinned: Bool) {
        guard !ids.isEmpty else { return }
        for id in ids {
            edit(id) { $0.isPinned = pinned }
        }
        persist()
        let count = ids.count
        show(pinned ? .pinned(count: count) : .unpinned(count: count))
    }

    /// Deletes several chats, with one undo for the whole batch.
    public func delete(_ ids: Set<UUID>) {
        guard !ids.isEmpty else { return }
        if let replying = reply?.conversationID, ids.contains(replying) { stopReply() }

        // Remembered by index so undo puts them back where they were.
        var removed: [(offset: Int, conversation: Conversation)] = []
        for index in conversations.indices.reversed() where ids.contains(conversations[index].id) {
            removed.append((index, conversations.remove(at: index)))
        }
        guard !removed.isEmpty else { return }

        if conversations.isEmpty { conversations = [Conversation()] }
        if ids.contains(currentID) {
            currentID = conversations.first { !$0.isFresh }?.id ?? conversations[0].id
        }
        persist()

        let restored = removed.sorted { $0.offset < $1.offset }
        show(.deletedSeveral(count: restored.count), action: ToastAction(kind: .undo) { [weak self] in
            guard let self else { return }
            for entry in restored {
                self.conversations.insert(entry.conversation, at: min(entry.offset, self.conversations.count))
            }
            self.persist()
        })
    }

    public func delete(_ id: UUID) {
        guard let index = conversations.firstIndex(where: { $0.id == id }) else { return }
        if reply?.conversationID == id { stopReply() }
        let removed = conversations.remove(at: index)
        if conversations.isEmpty { conversations = [Conversation()] }
        if currentID == id { currentID = conversations[min(index, conversations.count - 1)].id }
        persist()
        show(.deleted(title: removed.title), action: ToastAction(kind: .undo) { [weak self] in
            guard let self else { return }
            self.conversations.insert(removed, at: min(index, self.conversations.count))
            self.persist()
        })
    }

    public func clearAll() {
        stopReply()
        let fresh = Conversation()
        conversations = [fresh]
        currentID = fresh.id
        drafts = [:]
        try? FileManager.default.removeItem(at: AppPaths.attachments)
        persist()
    }

    /// Temporary conversations leave nothing behind, so there is no undo here.
    private func leaveTemporary(next: UUID) {
        let leaving = current
        guard leaving.isTemporary, leaving.id != next, !leaving.isBlank else { return }
        if reply?.conversationID == leaving.id { stopReply() }
        conversations.removeAll { $0.id == leaving.id }
        drafts[leaving.id] = nil
        show(.temporaryCleared)
    }

    // MARK: Composer

    public var draft: Draft { drafts[currentID] ?? Draft() }

    public var draftText: String {
        get { draft.text }
        set { drafts[currentID, default: Draft()].text = newValue }
    }

    /// Images start processing the moment they arrive, so the wait passes while the user types.
    public func addAttachment(_ attachment: Attachment) {
        // A text model cannot read a picture. Saying so beats attaching it and quietly sending a
        // question about nothing.
        if attachment.kind == .image || attachment.kind == .video, !can(.image) {
            show(.modelCannotSeeImages(name: currentOption?.name ?? ""))
            return
        }
        let needsWork = attachment.kind == .image && attachment.fileURL != nil
        let conversationID = currentID
        drafts[conversationID, default: Draft()].attachments.append(DraftAttachment(attachment: attachment, isProcessing: needsWork))
        guard needsWork, let file = attachment.fileURL else { return }
        let engine = localEngine
        prepareTasks[attachment.id] = Task { [weak self] in
            do {
                let handle = try await engine.prepareImage(file)
                self?.finishPreparing(attachment.id, in: conversationID)
                return handle
            } catch {
                // One picture failing must not leave a silent gap in a batch: the draft keeps the
                // chip, the message says which one did not make it.
                self?.failPreparing(attachment.id, in: conversationID, reason: error)
                return nil
            }
        }
    }

    public func removeAttachment(_ id: UUID) {
        drafts[currentID]?.attachments.removeAll { $0.id == id }
        prepareTasks[id]?.cancel()
        prepareTasks[id] = nil
    }

    private func finishPreparing(_ id: UUID, in conversationID: UUID) {
        guard let index = drafts[conversationID]?.attachments.firstIndex(where: { $0.id == id }) else { return }
        drafts[conversationID]?.attachments[index].isProcessing = false
    }

    /// An image the engine could not prepare. The chip is dropped from the draft so it cannot be sent
    /// as text with nothing behind it.
    private func failPreparing(_ id: UUID, in conversationID: UUID, reason: any Error) {
        guard let index = drafts[conversationID]?.attachments.firstIndex(where: { $0.id == id }) else { return }
        let name = drafts[conversationID]?.attachments[index].attachment.name ?? ""
        drafts[conversationID]?.attachments.remove(at: index)
        prepareTasks[id] = nil
        show(.imageUnreadable(name: name, reason: "\(reason)"))
    }

    public func send() {
        if isReplyingHere {
            stopReply()
            return
        }
        guard !cannotSend, !isQueued, draft.hasContent else { return }
        guard reply == nil else {
            show(.replyInOtherConversation)
            return
        }
        let text = draft.text.trimmingCharacters(in: .whitespacesAndNewlines)
        let attachments = draft.attachments.map(\.attachment)
        let failed = !backendReady
        let id = currentID
        edit(id) { conversation in
            if conversation.isFresh {
                conversation.title = String((text.isEmpty ? attachments.first?.name ?? "" : text).prefix(24))
                conversation.autoTitle = false
            }
            conversation.sources += attachments.map(\.name)
            conversation.updatedAt = Date()
        }
        edit(id) { $0.items.append(.user(UserMessage(text: text, attachments: attachments, failed: failed))) }
        drafts[id] = nil
        persist()
        if !failed { queueReply(in: id) }
    }

    private func queueReply(in id: UUID, continuing itemID: UUID? = nil) {
        isQueued = true
        loadModel { [weak self] in
            self?.isQueued = false
            self?.startReply(in: id, continuing: itemID)
        }
    }

    public func retrySend(_ itemID: UUID) {
        guard backendReady, reply == nil, !isQueued else { return }
        let id = currentID
        edit(id) { conversation in
            guard let index = conversation.items.firstIndex(where: { $0.id == itemID }), case .user(var message) = conversation.items[index] else { return }
            message.failed = false
            conversation.items[index] = .user(message)
        }
        queueReply(in: id)
    }

    // MARK: Replies

    /// The language and length the user asked for, as one line of system prompt.
    ///
    /// These two settings existed but never reached the model, so changing them only changed the
    /// settings screen. The prompt itself is Chinese — the model follows a Chinese instruction
    /// whatever language it then answers in, and that keeps one wording to maintain.
    private var replyGuidance: String? {
        var parts: [String] = []
        switch prefs.replyLanguage {
        case .ui: parts.append("用\(interfaceLanguageName)回答。")
        case .speech: parts.append("用用户提问时所用的语言回答。")
        case .zhHans: parts.append("用简体中文回答。")
        case .zhHantTW: parts.append("用繁體中文（台灣）回答。")
        case .zhHantHK: parts.append("用繁體中文（香港）回答。")
        case .en: parts.append("用英文回答。")
        }
        switch prefs.replyLength {
        case .short: parts.append("尽量简短，先给结论。")
        case .normal: break
        case .long: parts.append("回答完整一些，必要时分点说明。")
        }
        return parts.isEmpty ? nil : parts.joined(separator: "")
    }

    /// The language the interface is actually drawn in: the override if there is one, otherwise
    /// whatever the app was launched with. Read here rather than from `Bundle.main` alone so the
    /// .ui case follows the setting the user picked.
    private var interfaceLanguageName: String {
        if prefs.uiLanguage != .system { return prefs.uiLanguage.nativeName }
        let code = Bundle.main.preferredLocalizations.first ?? "en"
        if code.hasPrefix("zh-Hans") { return "简体中文" }
        if code.hasPrefix("zh-Hant") { return "繁體中文" }
        return "English"
    }

    private func makeRequest(for conversation: Conversation, images: [PreparedImage], continuing: Bool) -> GenerateRequest {
        var system = persona
        if let guidance = replyGuidance { system += "\n\n" + guidance }
        if !prefs.callName.isEmpty { system += "\n\n称呼用户：\(prefs.callName)" }
        let canRemember = prefs.memory && !conversation.isTemporary
        if canRemember, !memories.isEmpty {
            system += "\n\n关于用户：\n" + memories.joined(separator: "\n")
        }
        var messages: [GenerateRequest.Message] = conversation.items.compactMap { item in
            switch item {
            case .user(let m): GenerateRequest.Message(role: .user, text: m.text)
            case .assistant(let m) where !m.text.isEmpty: GenerateRequest.Message(role: .assistant, text: m.text)
            default: nil
            }
        }
        if continuing {
            messages.append(GenerateRequest.Message(role: .user, text: "接着写"))
        } else if let last = messages.indices.last {
            messages[last].images = images
        }
        return GenerateRequest(
            modelID: currentOption?.modelID ?? "",
            system: system,
            messages: messages,
            params: params,
            thinking: thinking,
            highDetail: prefs.highDetail,
            canRemember: canRemember
        )
    }

    private func startReply(in conversationID: UUID, continuing itemID: UUID? = nil) {
        guard reply == nil else { return }
        let targetID: UUID
        if let itemID {
            targetID = itemID
            editAssistant(conversationID, itemID) { $0.cut = nil }
        } else {
            let message = AssistantMessage(modelName: currentOption?.name)
            targetID = message.id
            edit(conversationID) { $0.items.append(.assistant(message)) }
        }
        reply = ReplyState(conversationID: conversationID, itemID: targetID)
        let engine = localEngine
        replyTask = Task { [weak self] in
            await self?.runReply(engine, conversationID, targetID, continuing: itemID != nil)
        }
    }

    private func runReply(_ engine: any Engine, _ conversationID: UUID, _ itemID: UUID, continuing: Bool) async {
        guard let conversation = conversations.first(where: { $0.id == conversationID }) else { return }
        // Sending before an image finished processing just queues behind it.
        var images: [PreparedImage] = []
        if case .user(let message)? = conversation.items.last(where: { if case .user = $0 { true } else { false } }) {
            for attachment in message.attachments {
                if let handle = await prepareTasks[attachment.id]?.value { images.append(handle) }
                prepareTasks[attachment.id] = nil
            }
        }
        var memory: String?
        do {
            let request = makeRequest(for: conversation, images: images, continuing: continuing)
            for try await event in engine.generate(request) {
                switch event {
                case .text(let delta): editAssistant(conversationID, itemID) { $0.text += delta }
                case .reasoning(let delta):
                    editAssistant(conversationID, itemID) { message in
                        message.reasoning = (message.reasoning ?? "") + delta
                    }
                case .memory(let text): memory = text
                case .action(let kind, let when, let text): appendCard(.action(ActionCard(kind: kind, when: when, text: text)), to: conversationID, enabled: true)
                case .cut(let reason): editAssistant(conversationID, itemID) { $0.cut = reason }
                case .speed(let rate):
                    editAssistant(conversationID, itemID) { $0.liveSpeed = rate }
                case .done(let speed, let seconds):
                    editAssistant(conversationID, itemID) { message in
                        message.liveSpeed = nil
                        message.stats = ReplyStats(tokensPerSecond: speed, seconds: seconds)
                    }
                }
            }
        } catch is CancellationError {
            memory = nil
        } catch {
            memory = nil
            failReply(conversationID, itemID, error: error)
        }
        // A model that never closes its `<think>` block leaves the conclusion inside the trace.
        // Showing that as the answer beats showing an empty reply.
        editAssistant(conversationID, itemID) { message in
            if message.text.isEmpty, let trace = message.reasoning, !trace.isEmpty {
                message.text = trace
                message.reasoning = nil
            }
        }
        guard reply?.itemID == itemID else { return }
        reply = nil
        if let memory, prefs.memory, conversations.first(where: { $0.id == conversationID })?.isTemporary == false {
            remember(memory)
            edit(conversationID) { $0.items.append(.memory(MemoryLine(text: memory))) }
        }
        if conversationID != currentID { edit(conversationID) { $0.hasUnread = true } }
        persist()
    }

    private func appendCard(_ item: ThreadItem, to conversationID: UUID, enabled: Bool) {
        if enabled { edit(conversationID) { $0.items.append(item) } }
    }

    /// Keeps what was written. The place stays as it is; moving content elsewhere is the user's decision.
    private func failReply(_ conversationID: UUID, _ itemID: UUID, error: any Error) {
        if let error = error as? EngineError, error == .unavailable || error == .network { isResponding = false }
        if let error = error as? EngineError, error == .unreadableImage {
            show(.imageUnreadable(name: "", reason: ""))
        }
        edit(conversationID) { conversation in
            guard let index = conversation.items.firstIndex(where: { $0.id == itemID }), case .assistant(var message) = conversation.items[index] else { return }
            if message.text.isEmpty {
                conversation.items.remove(at: index)
                if let user = conversation.items.lastIndex(where: { if case .user = $0 { true } else { false } }), case .user(var sent) = conversation.items[user] {
                    sent.failed = true
                    conversation.items[user] = .user(sent)
                }
            } else {
                message.cut = .interrupted
                conversation.items[index] = .assistant(message)
            }
        }
    }

    public func stopReply() {
        guard let reply else { return }
        replyTask?.cancel()
        editAssistant(reply.conversationID, reply.itemID) { $0.stopped = true }
        self.reply = nil
        persist()
    }

    public func regenerate(_ itemID: UUID) {
        guard reply == nil, !isQueued else { return }
        let id = currentID
        edit(id) { conversation in
            if let index = conversation.items.firstIndex(where: { $0.id == itemID }) { conversation.items.removeSubrange(index...) }
        }
        queueReply(in: id)
    }

    public func continueReply(_ itemID: UUID) {
        guard reply == nil, !isQueued, backendReady else { return }
        let id = currentID
        queueReply(in: id, continuing: itemID)
    }

    /// Models do not run in the background, so leaving the app ends the reply and keeps what was written.
    public func didEnterBackground() {
        stopReply()
        leftAt = Date()
    }

    /// Locks when the app was away longer than the chosen time. Sheets close first, since they would sit above the lock.
    public func didBecomeActive(now: Date = Date()) {
        defer { leftAt = nil }
        guard prefs.appLock, services.lock.isAvailable, let leftAt, let limit = prefs.autoLock.seconds else { return }
        if now.timeIntervalSince(leftAt) >= limit {
            settingsRoute = nil
            isLocked = true
        }
    }

    public func unlock() async {
        if await services.lock.authenticate() { isLocked = false }
    }

    private func watchConditions() {
        let updates = services.conditions.updates
        Task { [weak self] in
            for await condition in updates {
                guard let self else { return }
                switch condition {
                case .screenCaptured(let on): isScreenCaptured = on
                case .thermal(let level): thermal = level
                }
            }
        }
    }

    // MARK: Cards

    public func answerAction(_ itemID: UUID, accept: Bool) {
        guard accept else { return setAction(itemID, .declined) }
        guard let card = actionCard(itemID) else { return }
        let id = currentID
        Task {
            do {
                switch card.kind {
                case .notify: try await services.actions.scheduleNotification(when: card.when, text: card.text, conversationID: id)
                case .memo: try await services.actions.writeMemo(card.text)
                }
                setAction(itemID, .accepted)
            } catch ServiceError.notConnected {
                show(.notConnectedYet)
            } catch {
                show(.actionFailed)
            }
        }
    }

    private func actionCard(_ itemID: UUID) -> ActionCard? {
        for case .action(let card) in current.items where card.id == itemID { return card }
        return nil
    }

    private func setAction(_ itemID: UUID, _ state: CardState) {
        edit(currentID) { conversation in
            guard let index = conversation.items.firstIndex(where: { $0.id == itemID }), case .action(var card) = conversation.items[index] else { return }
            card.state = state
            conversation.items[index] = .action(card)
        }
        persist()
    }

    // MARK: Files

    public var exportableCount: Int { conversations.filter { !$0.isTemporary && !$0.isBlank }.count }

    /// `nil` exports every conversation that is kept. Temporary ones are never written out.
    public func export(_ id: UUID? = nil) {
        let chosen = conversations.filter { !$0.isTemporary && !$0.isBlank && (id == nil || $0.id == id) }
        Task {
            do {
                exportFile = ExportedFile(url: try await services.archive.export(chosen))
            } catch ServiceError.notConnected {
                show(.notConnectedYet)
            } catch {
                show(.actionFailed)
            }
        }
    }

    public func beginImport() {
        guard services.archive.isConnected else { return show(.notConnectedYet) }
        importFailed = false
        isPickingImport = true
    }

    /// Duplicates are skipped and existing conversations stay as they are, so a bad file changes nothing.
    public func importFile(_ url: URL) async {
        do {
            let found = try await services.archive.read(url)
            let added = merge(found)
            show(.imported(added: added.count, skipped: found.count - added.count), action: added.isEmpty ? nil : ToastAction(kind: .undo) { [weak self] in
                guard let self else { return }
                let ids = Set(added.map(\.id))
                conversations.removeAll { ids.contains($0.id) }
                persist()
            })
        } catch ServiceError.notConnected {
            show(.notConnectedYet)
        } catch {
            importFailed = true
        }
    }

    public func dismissImportFailure() { importFailed = false }

    private func merge(_ found: [Conversation]) -> [Conversation] {
        let known = Set(conversations.map(\.id))
        let added = found.filter { !known.contains($0.id) }
        conversations.append(contentsOf: added)
        persist()
        return added
    }

    // MARK: Memory

    public func remember(_ text: String) {
        if !memories.contains(text) { memories.append(text) }
        persist()
    }

    /// The line in the thread reads `memories`, so a deletion anywhere takes the words with it.
    public func forget(_ text: String) {
        memories.removeAll { $0 == text }
        persist()
    }

    // MARK: Models

    public func releaseLoadedModelForDuplex() async {
        if let task = loadTask {
            task.cancel()
            await task.value
            loadTask = nil
        }
        pendingAfterLoad.removeAll()
        await localEngine.unload()
        loadedOptionID = nil
        loadingOptionID = nil
        swapFailure = nil
        persistence.setLoadMarker(nil)
    }

    /// Prepares the current model, then runs `then`. Sent messages wait here instead of being refused.
    public func loadModel(then: (@MainActor () -> Void)? = nil) {
        guard let id = currentOptionID, loadedOptionID != id, installed.contains(id) else {
            then?()
            return
        }
        if let then { pendingAfterLoad.append(then) }
        if loadingOptionID == id { return }
        startLoad(id, fallback: loadedOptionID)
    }

    private func startLoad(_ id: String, fallback: String?) {
        let previous = loadTask
        previous?.cancel()
        loadingOptionID = id
        crashedLoadOptionID = nil
        persistence.setLoadMarker(id)
        let engine = localEngine
        let contextLength = params.nCtx
        loadTask = Task { [weak self] in
            _ = await previous?.value
            do {
                // One model fits at a time, so the old one goes first.
                await engine.unload()
                await (engine as? any ContextSizedEngine)?.setContextLength(contextLength)
                try await engine.load(optionID: id)
                self?.loadSucceeded(id)
            } catch is CancellationError {
                return
            } catch {
                self?.loadFailed(id, fallback: fallback)
            }
        }
    }

    private func loadSucceeded(_ id: String) {
        if swapFailure?.restoredTo == nil { swapFailure = nil }
        loadedOptionID = id
        loadingOptionID = nil
        persistence.setLoadMarker(nil)
        let waiting = pendingAfterLoad
        pendingAfterLoad = []
        waiting.forEach { $0() }
    }

    private func loadFailed(_ id: String, fallback: String?) {
        loadedOptionID = nil
        if let fallback {
            swapFailure = SwapFailure(optionID: id, restoredTo: fallback)
            currentOptionID = fallback
            startLoad(fallback, fallback: nil)
            return
        }
        // With nothing to fall back on, whatever was waiting keeps waiting for a retry.
        swapFailure = SwapFailure(optionID: swapFailure?.optionID ?? id, restoredTo: nil)
        loadingOptionID = nil
        persistence.setLoadMarker(nil)
    }

    public func retryLoad() {
        swapFailure = nil
        crashedLoadOptionID = nil
        loadModel()
    }

    public func dismissSwapFailure() { swapFailure = nil }

    /// Switches every conversation to this model. The UI confirms first, in place, because a mistap costs a wait.
    public func setModel(_ id: String) {
        guard currentOptionID != id else { return }
        if reply != nil {
            show(.replyNotFinished, action: ToastAction(kind: .undo) { [weak self] in
                self?.stopReply()
                self?.setModel(id)
            })
            return
        }
        swapFailure = nil
        currentOptionID = id
        persist()
        loadModel()
    }

    /// Goes back to the previous model, which can also take a moment because it was released first.
    public func cancelLoad() {
        guard let back = loadedOptionID, loadingOptionID != nil else { return }
        loadedOptionID = nil
        currentOptionID = back
        startLoad(back, fallback: nil)
        persist()
        if let name = option(back)?.name { show(.loadCancelled(backTo: name)) }
    }

    public func removeModel(_ id: String) {
        guard let removed = option(id) else { return }
        // Somewhere to go before the bytes disappear. nil means this was the last model, which is a
        // state the app already handles: `backendState` becomes `.noModel` and the banner says so.
        let fallback = catalog.first { installed.contains($0.id) && $0.id != id }?.id

        if id == currentOptionID {
            // A generation reading this file has to stop first, and so does a load that is still in
            // flight — `loadModel` cancels whatever was loading and unloads the engine before it
            // starts the next one, so pointing at the fallback is enough.
            if reply != nil { stopReply() }
            currentOptionID = fallback
            loadedOptionID = nil
            persist()
            if fallback == nil {
                loadTask?.cancel()
                loadTask = nil
                loadingOptionID = nil
                let engine = localEngine
                Task { await engine.unload() }
            } else {
                loadModel()
            }
        }

        installed.remove(id)
        partials[id] = nil
        let store = modelStore
        Task { await store.remove(optionID: id) }
        show(.modelRemoved(name: removed.name))
    }

    /// Reads the unfinished download sizes. One directory listing per model, no file is opened.
    public func refreshPartials() async {
        var found: [String: Int64] = [:]
        for entry in catalog {
            let bytes = await modelStore.partial(optionID: entry.id)
            if bytes > 0 { found[entry.id] = bytes }
        }
        partials = found
    }

    /// Throws away a half-finished download and keeps an installed copy, if there is one.
    public func discardPartial(_ id: String) {
        partials[id] = nil
        let store = modelStore
        Task { await store.discardPartial(optionID: id) }
    }

    public func startDownload(_ id: String) {
        guard download == nil else { return }
        download = DownloadState(optionID: id, fraction: 0, status: .running)
        let store = modelStore
        let allowsCellular = !prefs.wifiOnly
        Task { [weak self] in
            let handle = await store.download(optionID: id, allowsCellular: allowsCellular)
            self?.downloadHandle = handle
            for await update in handle.updates {
                self?.download?.fraction = update.fraction
                self?.download?.status = update.status
                if update.status == .finished { self?.finishDownload(id) }
            }
            // A download that stopped short left bytes behind; a finished one left none.
            await self?.refreshPartials()
        }
    }

    public func pauseDownload() {
        guard let handle = downloadHandle else { return }
        Task { await handle.pause() }
    }

    public func resumeDownload(allowsCellular: Bool = false) {
        guard let handle = downloadHandle else { return }
        let cellular = allowsCellular || !prefs.wifiOnly
        download?.status = .running
        Task { await handle.resume(allowsCellular: cellular) }
    }

    public func cancelDownload() {
        let cancelled = download?.optionID
        guard let handle = downloadHandle else { return }
        Task { await handle.cancel() }
        download = nil
        downloadHandle = nil
        if onboarding == .download { onboarding = .model }
        // `cancel` deletes the partial folder, so the row goes back to a plain "download".
        if let cancelled { partials[cancelled] = nil }
    }

    private func finishDownload(_ id: String) {
        // One spec per model: the new file replaces the old one.
        let replaced = installed.first { option($0)?.modelID == option(id)?.modelID && $0 != id }
        installed.insert(id)
        if let replaced {
            installed.remove(replaced)
            let store = modelStore
            Task { await store.remove(optionID: replaced) }
            if currentOptionID == replaced { currentOptionID = id }
            if loadedOptionID == replaced { loadedOptionID = nil }
        }
        download = nil
        downloadHandle = nil
        if onboarding != nil { leaveOnboarding() }
        persist()
        if let name = option(id)?.name { show(.modelReady(name: name)) }
        loadModel()
    }

    // MARK: Parameters

    public func setPreset(_ next: Preset) {
        guard let values = next.params else { return }
        preset = next
        params = values
        persist()
    }

    public func setParams(_ next: GenerationParams) {
        params = next
        preset = Preset.allCases.first { $0.params == next } ?? .custom
        persist()
    }

    public func resetParams() {
        setPreset(.balanced)
        show(.paramsReset)
    }

    // MARK: Toast

    public func show(_ notice: Notice, action: ToastAction? = nil) { toast = Toast(notice: notice, action: action) }
    public func dismissToast() { toast = nil }

    public func runToastAction() {
        let action = toast?.action
        toast = nil
        action?.run()
    }

    // MARK: Helpers

    private func edit(_ id: UUID, _ change: (inout Conversation) -> Void) {
        guard let index = conversations.firstIndex(where: { $0.id == id }) else { return }
        change(&conversations[index])
    }

    private func editAssistant(_ conversationID: UUID, _ itemID: UUID, _ change: (inout AssistantMessage) -> Void) {
        edit(conversationID) { conversation in
            guard let index = conversation.items.firstIndex(where: { $0.id == itemID }), case .assistant(var message) = conversation.items[index] else { return }
            change(&message)
            conversation.items[index] = .assistant(message)
        }
    }

    private func persist() { persistence.save(makeSnapshot()) }

    private func makeSnapshot() -> Snapshot {
        var snapshot = Snapshot()
        snapshot.onboarded = onboarded
        // Blank conversations are free to recreate. Temporary ones must never reach the disk.
        snapshot.conversations = prefs.keepHistory ? conversations.filter { !$0.isTemporary && !$0.isBlank } : []
        snapshot.currentID = currentID
        snapshot.prefs = prefs
        snapshot.memories = memories
        snapshot.persona = persona
        snapshot.preset = preset
        snapshot.params = params
        snapshot.optionID = currentOptionID
        return snapshot
    }
}
