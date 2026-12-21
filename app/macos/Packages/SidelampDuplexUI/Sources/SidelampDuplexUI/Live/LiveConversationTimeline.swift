import AppKit
import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

struct LiveConversationTimeline: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    let acquisition: ModelAcquisition
    let onOpenModelSwitcher: () -> Void
    let onQuoteText: (String) -> Void
    var replyFont: ReplyFont = .system
    var customReplyFontFamily: String? = nil
    var savedModelFolderName: String? = nil
    var onLoadSavedModel: (() -> Void)? = nil
    let replay: WorkspaceReplayPresentation
    let media: WorkspaceMediaAccess
    let showImage: (MediaAssetRef) -> Void
    var onOpenToolInspector: (() -> Void)? = nil
    var openPrivacy: (() -> Void)? = nil
    let onFailure: (String) -> Void

    @State private var alternateReplies: [UUID: (modelName: String, text: String, showingAlternate: Bool)] = [:]
    @State private var hoveredMessageID: UUID?
    @State private var hoveredTranscriptID: UUID?
    @State private var busyReminderIDs: Set<UUID> = []

    /// Per-message actions stay visible on the latest question/answer and reveal on hover elsewhere,
    /// so long histories are not a wall of buttons. They keep their space to avoid layout jumps.
    private var latestMessageIDs: Set<UUID> {
        let messages = store.messages
        return Set([messages.last { $0.role == .user }?.id, messages.last { $0.role == .assistant }?.id].compactMap { $0 })
    }

    private var latestTranscriptIDs: Set<UUID> {
        let entries = store.transcript
        let latestModel = entries.last {
            if case .model(let text, _) = $0.kind { return !text.isEmpty }
            return false
        }?.id
        let latestUser = entries.last {
            switch $0.kind {
            case .userSpeech(let text), .userNote(_, let text, _, _): return !text.isEmpty
            case .model, .gap, .toolCall: return false
            }
        }?.id
        return Set([latestModel, latestUser].compactMap { $0 })
    }

    private func revealsActions(_ message: TurnMessage) -> Bool {
        hoveredMessageID == message.id || latestMessageIDs.contains(message.id)
    }

    private func revealsTranscriptActions(_ entry: LiveTranscriptEntry) -> Bool {
        hoveredTranscriptID == entry.id || latestTranscriptIDs.contains(entry.id)
    }

    private func trackHover(_ message: TurnMessage, _ hovering: Bool) {
        if hovering { hoveredMessageID = message.id } else if hoveredMessageID == message.id { hoveredMessageID = nil }
    }

    private func trackTranscriptHover(_ entry: LiveTranscriptEntry, _ hovering: Bool) {
        if hovering { hoveredTranscriptID = entry.id } else if hoveredTranscriptID == entry.id { hoveredTranscriptID = nil }
    }

    // The persisted card starts the session for flow grouping. In chat it follows the last reply.
    static func chatOrder(_ timeline: [TimelineEntry]) -> [TimelineEntry] {
        var last: [UUID: UUID] = [:]
        for case .liveEntry(let entry) in timeline {
            if let id = entry.sessionID { last[id] = entry.id }
        }
        var cards: [UUID: TimelineEntry] = [:]
        for case .liveSessionCard(let recording) in timeline where last[recording.liveSessionID] != nil {
            cards[recording.liveSessionID] = .liveSessionCard(recording)
        }
        var result: [TimelineEntry] = []
        for item in timeline {
            if case .liveSessionCard(let recording) = item, cards[recording.liveSessionID] != nil { continue }
            result.append(item)
            if case .liveEntry(let entry) = item, let id = entry.sessionID,
               last[id] == entry.id, let card = cards[id] { result.append(card) }
        }
        return result
    }

    // Presentation only. Never put a noise estimate into history, search, or model context as user text.
    static func microphoneRows(in chat: [TimelineEntry], recordings: [UUID: DualTrackRecordingRef]) -> [UUID: [Range<Double>]] {
        var next: [UUID: Int] = [:]
        var rows: [UUID: [Range<Double>]] = [:]
        for item in chat {
            let session: UUID
            let through: Double
            switch item {
            case .liveEntry(let entry):
                guard let id = entry.sessionID, let start = entry.startSeconds else { continue }
                session = id
                through = start
            case .liveSessionCard(let ref):
                session = ref.liveSessionID
                through = .infinity
            default: continue
            }
            guard let ref = recordings[session], ref.transcriptionState != .completed, let index = ref.trackIndex else { continue }
            var cursor = next[session, default: 0]
            let clips = index.microphoneActivity
            while cursor < clips.count, clips[cursor].lowerBound <= through {
                let clip = clips[cursor]
                if !clip.isEmpty, clip.lowerBound >= 0, clip.upperBound <= index.microphoneSeconds {
                    rows[item.id, default: []].append(clip)
                }
                cursor += 1
            }
            next[session] = cursor
        }
        return rows
    }

    var body: some View {
        let chat = store.recordings.isEmpty ? store.timeline : Self.chatOrder(store.timeline)
        let bySession = Dictionary(store.recordings.map { ($0.liveSessionID, $0) }, uniquingKeysWith: { _, newer in newer })
        let microphoneRows = Self.microphoneRows(in: chat, recordings: bySession)
        let highlightedID = highlightedEntryID()
        let cardIDs = Set(store.timeline.compactMap { item -> UUID? in
            if case .liveSessionCard(let recording) = item { return recording.id }
            return nil
        })
        let rhythmDividers = AmbientRhythmTimelineBuilder.dividers(
            for: chat,
            isAmbientStream: store.isViewingAmbientStream
        )
        let overlayDueReminderIDs = Set(store.visibleOverlays.compactMap { card -> UUID? in
            if case .dueReminder(let reminderID, _) = card.kind { return reminderID }
            return nil
        })
        let activeReminders = AmbientReminderFilter.activeLinkedReminders(
            from: store.reminders.activeReminders,
            activeConversationID: store.activeConversationID,
            ambientStreamID: store.ambientStreamID,
            isViewingAmbientStream: store.isViewingAmbientStream,
            isTemporary: store.isTemporary
        ).filter { !overlayDueReminderIDs.contains($0.id) }

        return LazyVStack(alignment: .leading, spacing: 16) {
            PresenceTimelineBannerStrip(store: store, onFailure: onFailure)

            if !store.isTemporary {
                RetrievableCollapsedOverlaysStrip(store: store)
            }

            if !store.isTemporary, !activeReminders.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(activeReminders) { reminder in
                        InlineReminderCardView(
                            item: reminder,
                            isBusy: busyReminderIDs.contains(reminder.id),
                            onSnoozeTenMinutes: { performReminderAction(reminder.id) { try await store.reminders.snoozeReminder(id: reminder.id, by: 600) } },
                            onComplete: { performReminderAction(reminder.id) { try await store.reminders.completeReminder(id: reminder.id) } },
                            onCancel: {
                                performReminderAction(reminder.id) {
                                    await store.reminders.cancelReminder(id: reminder.id)
                                }
                            }
                        )
                    }
                }
            }

            if store.timeline.isEmpty, !store.isLiveNonEnded { modelStatusHero }
            ForEach(chat) { item in
                VStack(alignment: .leading, spacing: 12) {
                    if let divider = rhythmDividers[item.id] {
                        AmbientRhythmDividerView(model: divider)
                    }
                    switch item {
                    case .turnMessage(let message):
                        messageRow(message)
                    case .liveEntry(let entry):
                        let recording = entry.sessionID.flatMap { bySession[$0] }
                        if let recording, let clips = microphoneRows[item.id] {
                            microphoneStrip(clips, recording: recording)
                        }
                        transcriptRow(entry, recording: recording, isHighlighted: highlightedID == entry.id)
                    case .liveSessionCard(let recording):
                        if let clips = microphoneRows[item.id] { microphoneStrip(clips, recording: recording) }
                        replayCard(recording)
                    case .modelSwitch(let event):
                        modelSwitch(event)
                    }
                }
                .id(item.id)
            }

            ForEach(store.recordings.filter { !cardIDs.contains($0.id) }) { recording in
                replayCard(recording).id(recording.id)
            }
        }
    }

    private func performReminderAction(_ id: UUID, action: @escaping @MainActor () async throws -> Void) {
        guard !busyReminderIDs.contains(id) else { return }
        busyReminderIDs.insert(id)
        Task {
            defer { busyReminderIDs.remove(id) }
            do { try await action() }
            catch { onFailure(error.localizedDescription) }
        }
    }

    private var modelStatusHero: some View {
        VStack(spacing: 12) {
            VStack(spacing: 6) {
                BrandMark().frame(width: 44, height: 44)
                Text(RuntimeCopy.brandFullTitle)
                    .font(.caption)
                    .foregroundStyle(theme.ink3)
            }
            switch store.bundleState {
            case .unloaded:
                // The empty state is the single place that explains a missing model.
                Text(RuntimeCopy.readiness(.unloaded, hasInstalledModels: acquisition.hasInstalledModels))
                    .font(.title3.weight(.semibold))
                if !acquisition.hasInstalledModels {
                    Text(L("安装模型后即可开始对话。")).font(.callout).foregroundStyle(theme.ink2)
                }
                modelLoadButtons
            case .failed(let reason):
                Text(L("\(store.selectedModel.displayName) 载入失败")).font(.title3.weight(.semibold))
                // Amber: a recoverable configuration problem; cinnabar stays reserved for capture (L1).
                Text(RuntimeCopy.faultReason(reason, technical: store.isDeveloperMode))
                    .font(.callout).foregroundStyle(theme.amber)
                    .multilineTextAlignment(.center)
                modelLoadButtons
            case .loading(let stage, let progress):
                ProgressView(value: progress).frame(maxWidth: 260)
                Text("\(RuntimeCopy.loadingStage(stage, technical: store.isDeveloperMode))…")
                    .font(.callout).foregroundStyle(theme.ink2)
            case .unloading:
                ProgressView(LS("正在释放模型内存…"))
            case .quarantined(let reason, let waiting):
                Text(waiting
                     ? LS("模型服务正在重启（\(RuntimeCopy.faultReason(reason, technical: store.isDeveloperMode))）…")
                     : LS("模型服务已重启，请重新载入模型。"))
                    .font(.callout).foregroundStyle(theme.amber)
                if !waiting { modelLoadButtons }
            case .loaded:
                Text(
                    store.isTemporary
                        ? LS("这段对话不会留下记录")
                        : (store.isViewingAmbientStream ? LS("今天想一起做点什么？") : LS("想一起做点什么？"))
                )
                .font(.title2.weight(.semibold))
                if store.isViewingAmbientStream, !store.isTemporary {
                    Text(store.supportsReminders
                         ? L("全天候伴随互动、时间提醒与随手提问会按时段自然沉淀在这里")
                         : L("可以打字、发图，或点「通话」接着聊。"))
                        .font(.callout)
                        .foregroundStyle(theme.ink2)
                }
                if store.isDeveloperMode {
                    Text(L("\(store.selectedModel.displayName) · 已就绪")).font(.footnote).foregroundStyle(theme.ink2)
                }
                // Open and talk: scenes are switched from the toolbar's scene menu, not offered here.
                if store.isTemporary {
                    Text(L("不保存记录和录音，也不使用你的个人偏好"))
                        .font(.caption2).foregroundStyle(theme.ink3)
                        .padding(.top, 2)
                }
            }
            Text(L("你在和 AI 模型对话，它可能出错，重要信息请核实。"))
                .font(.caption)
                .foregroundStyle(theme.ink3)
                .padding(.top, 6)
        }
        .foregroundStyle(theme.ink)
        .frame(maxWidth: .infinity)
        .padding(.vertical, 32)
    }

    @ViewBuilder
    private var modelLoadButtons: some View {
        let disabled = !store.canReloadOrStartModel || store.isGeneratingTurn
        HStack(spacing: 10) {
            if store.selectedModel.id == ModelCatalog.omni5.id,
               let folder = savedModelFolderName, let loadSaved = onLoadSavedModel {
                Button(L("载入"), action: loadSaved)
                    .sidelampProminentPill()
                    .help(folder)
            } else {
                acquisition.primaryButton()
                    .sidelampProminentPill()
            }
            if acquisition.hasInstalledModels || acquisition.hasDownloadSources,
               let importDirectory = acquisition.importDirectory {
                Button(acquisition.hasInstalledModels ? LS("更换目录…") : LS("从本地目录导入…"), action: importDirectory)
                    .sidelampSecondaryPill()
            }
        }
        .controlSize(.regular)
        .disabled(disabled)
    }

    private func microphoneStrip(_ clips: [Range<Double>], recording: DualTrackRecordingRef) -> some View {
        VStack(alignment: .trailing, spacing: 5) {
            ForEach(clips, id: \.lowerBound) { clip in
                let active = replay.progress.map { $0.recordingID == recording.id && clip.contains($0.elapsedSeconds) } ?? false
                Button {
                    replay.bridge.seekReplay?(recording, max(0, clip.lowerBound - 0.25), true)
                } label: {
                    HStack(spacing: 6) {
                        Label(L("麦克风片段"), systemImage: "waveform")
                        Text(verbatim: "\(workspaceClock(clip.lowerBound)) – \(workspaceClock(clip.upperBound.rounded(.up)))")
                            .monospacedDigit()
                        Image(systemName: "play.fill")
                    }
                }
                .buttonStyle(.plain).font(.caption)
                .foregroundStyle(active ? theme.jade : theme.ink2)
                .disabled(store.isLiveNonEnded || replay.bridge.seekReplay == nil)
                .help(L("从这里回听。片段按音量标记，可能包含环境声。"))
            }
        }
        .frame(maxWidth: .infinity, alignment: .trailing)
    }

    private func replayCard(_ recording: DualTrackRecordingRef) -> some View {
        WorkspaceReplayCard(
            recording: recording,
            conversationID: media.scope.conversationID,
            replay: replay,
            isLive: store.isLiveNonEnded,
            isDeveloperMode: store.isDeveloperMode
        )
    }

    private func modelSwitch(_ event: ModelSwitchEvent) -> some View {
        HStack(spacing: 8) {
            SidelampHairline()
            Text(L("已切换至 \(event.toModelName)"))
                .font(.caption).foregroundStyle(theme.ink2).lineLimit(1)
                .padding(.horizontal, 9).padding(.vertical, 4).background(theme.sunken, in: .capsule)
            SidelampHairline()
        }
    }

    private func highlightedEntryID() -> UUID? {
        guard !store.isLiveNonEnded, let progress = replay.progress,
              let session = store.recordings.first(where: { $0.id == progress.recordingID })?.liveSessionID else { return nil }
        var latest: LiveTranscriptEntry?
        var time = -Double.infinity
        for entry in store.transcript where entry.sessionID == session {
            guard let start = entry.startSeconds, start >= time, start <= progress.elapsedSeconds else { continue }
            latest = entry
            time = start
        }
        guard let latest, latest.endSeconds.map({ progress.elapsedSeconds <= $0 }) ?? true else { return nil }
        if case .gap = latest.kind { return nil }
        if case .toolCall = latest.kind { return nil }
        return latest.id
    }

    @ViewBuilder
    private func messageRow(_ message: TurnMessage) -> some View {
        if message.role == .user {
            VStack(alignment: .trailing, spacing: 6) {
                VStack(alignment: .trailing, spacing: 8) {
                    if !message.text.isEmpty { Text(message.text).textSelection(.enabled) }
                    attachments(message.attachments)
                }
                .font(.callout).foregroundStyle(theme.ink).padding(12)
                .background(theme.userBubble, in: .rect(cornerRadius: 14, style: .continuous))

                if !message.text.isEmpty, !store.isGeneratingTurn {
                    Button {
                        store.draftText = message.text
                    } label: {
                        Label(L("编辑重问"), systemImage: "pencil")
                            .font(.caption2)
                            .foregroundStyle(theme.ink3)
                    }
                    .buttonStyle(.plain)
                    .help(L("把原问题放回输入框修改后重发"))
                    .opacity(revealsActions(message) ? 1 : 0)
                    .allowsHitTesting(revealsActions(message))
                }
            }
            .padding(.leading, 48).frame(maxWidth: .infinity, alignment: .trailing)
            .contentShape(.rect)
            .onHover { trackHover(message, $0) }
            .accessibilityAction(named: LS("编辑重问")) { store.draftText = message.text }
        } else {
            let alt = alternateReplies[message.id]
            let shownText = (alt?.showingAlternate == true) ? (alt?.text ?? message.text) : message.text
            let shownModel = (alt?.showingAlternate == true) ? (alt?.modelName ?? message.modelShortName) : message.modelShortName

            // Participating models are disclosed in step rows; the per-answer model name is technical small print (I12).
            let showsHeader = store.isDeveloperMode || alt != nil || message.wasCancelled || message.isStreaming

            VStack(alignment: .leading, spacing: 6) {
                if showsHeader { HStack(spacing: 8) {
                    if store.isDeveloperMode || alt != nil {
                        Text(ModelCatalog.all.first { $0.shortName == shownModel }?.displayName ?? shownModel)
                            .font(.caption.weight(.semibold)).foregroundStyle(theme.jade)
                    }
                    if let alt {
                        Button(alt.showingAlternate ? LS("对照 2/2 · 切回原回答") : LS("对照 1/2 · 看换模重答")) {
                            alternateReplies[message.id]?.showingAlternate.toggle()
                        }
                        .sidelampTextAction(theme.jade)
                        .font(.caption2)
                    }
                    if message.wasCancelled { Text(L("已停止")).font(.caption2).foregroundStyle(theme.ink2) }
                    else if message.isStreaming { ProgressView().controlSize(.mini) }
                } }
                // Default-visible single-line collapsed specialist dispatch row (I12, decoupled from isDeveloperMode).
                if let trace = message.effectiveActionTrace, trace.isVisibleByDefault,
                   let summary = message.visibleDispatchSummary {
                    ActionTraceGroupView(
                        trace: trace,
                        summary: summary,
                        onOpenModelSwitcher: store.isLiveNonEnded ? nil : onOpenModelSwitcher
                    )
                }
                if let thinking = message.thinkingText, !thinking.isEmpty {
                    DisclosureGroup(L("已思考")) {
                        MarkdownView(text: thinking, replyFont: replyFont, customReplyFontFamily: customReplyFontFamily, isStreaming: message.isStreaming)
                            .padding(.leading, 10)
                            .overlay(alignment: .leading) {
                                Rectangle().fill(theme.line2).frame(width: 2)
                            }
                            .padding(.top, 4)
                    }
                    .font(.caption).foregroundStyle(theme.ink2)
                }
                MarkdownView(text: shownText, replyFont: replyFont, customReplyFontFamily: customReplyFontFamily, isStreaming: message.isStreaming)
                    .accessibilityLabel(L("AI 回答：\(shownText)"))

                HStack(spacing: 10) {
                    if !message.isStreaming, !shownText.isEmpty {
                        HStack(spacing: 10) {
                            CopyReplyButton(text: shownText)

                            Button {
                                onQuoteText(String(shownText.prefix(64)))
                            } label: {
                                Label(L("引用追问"), systemImage: "quote.opening").font(.caption2).foregroundStyle(theme.ink3)
                            }
                            .buttonStyle(.plain)

                            Menu {
                                Button(L("换用其他模型重新生成"), systemImage: "arrow.triangle.2.circlepath") {
                                    onOpenModelSwitcher()
                                }
                                .disabled(store.isLiveNonEnded)

                                if !store.isTemporary {
                                    Button(L("另存为…"), systemImage: "square.and.arrow.down") {
                                        let panel = NSSavePanel()
                                        panel.nameFieldStringValue = "sidelamp-reply.md"
                                        if panel.runModal() == .OK, let url = panel.url {
                                            try? shownText.write(to: url, atomically: true, encoding: .utf8)
                                        }
                                    }
                                }
                            } label: {
                                Image(systemName: "ellipsis").font(.caption2).foregroundStyle(theme.ink3)
                            }
                            .menuStyle(.button)
                            .buttonStyle(.plain)
                            .menuIndicator(.hidden)
                            .fixedSize()
                            .help(L("更多操作"))
                            .accessibilityLabel(L("更多操作"))
                        }
                        .opacity(revealsActions(message) ? 1 : 0)
                        .allowsHitTesting(revealsActions(message))
                    }
                    if store.isDeveloperMode, let metrics = message.metrics {
                        let values = [metrics.ttftMs.map { LS("首字 \(InstrumentText.ms($0))") },
                                      metrics.tokensPerSec.map(InstrumentText.rate),
                                      metrics.visionEncodeMs.map { LS("视觉 \(InstrumentText.ms($0))") },
                                      metrics.prefillMs.map { LS("预填充 \(InstrumentText.ms($0))") },
                                      metrics.decodeMs.map { LS("解码 \(InstrumentText.ms($0))") },
                                      metrics.peakMemoryBytes.map { LS("峰值 \(InstrumentText.gib($0))") }].compactMap { $0 }
                        if !values.isEmpty {
                            let details = values.joined(separator: " · ")
                            Text(details).font(.caption.monospaced()).monospacedDigit().lineLimit(1)
                                .foregroundStyle(theme.ink2).help(details)
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(.rect)
            .onHover { trackHover(message, $0) }
            .accessibilityAction(named: LS("引用追问")) { onQuoteText(String(shownText.prefix(64))) }
        }
    }

    @ViewBuilder
    private func transcriptRow(_ entry: LiveTranscriptEntry, recording: DualTrackRecordingRef?, isHighlighted: Bool) -> some View {
        switch entry.kind {
        case .model(let text, let interrupted):
            let isStreaming = store.activeLiveModelEntryID == entry.id
            let showsCopy = !text.isEmpty
            let reveal = showsCopy && revealsTranscriptActions(entry)
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    let isVoiceSession = entry.outputMode != .text && entry.startSeconds != nil && (recording != nil || (store.isLiveNonEnded
                        && entry.sessionID == store.activeLiveSessionUUID && store.live.startedWithMicrophone))
                    (isVoiceSession ? Text(L("\(RuntimeCopy.brandName) · 通话")) : Text(verbatim: RuntimeCopy.brandName))
                        .font(.caption.weight(.semibold)).foregroundStyle(theme.jade)
                    if isStreaming && store.isWriting && text.isEmpty {
                        ProgressView().controlSize(.mini)
                    }
                    if interrupted { Text(L("被你打断")).font(.caption2).foregroundStyle(theme.amber) }
                    timestamp(entry, recording: recording)
                    if entry.outputMode == .audio, !store.isLiveNonEnded, let recording, recording.trackIndex == nil,
                       recording.transcriptionState != .completed,
                       let seconds = entry.startSeconds, seconds >= 1, seconds <= Double(recording.durationSeconds),
                       let seek = replay.bridge.seekReplay {
                        Button { seek(recording, max(0, seconds - 5), true) } label: {
                            Label(L("回听上一段"), systemImage: "gobackward.5")
                        }
                        .buttonStyle(.plain).font(.caption2).foregroundStyle(theme.ink2)
                    }
                    Spacer(minLength: 0)
                    if showsCopy {
                        if !isStreaming && reveal {
                            Button {
                                onQuoteText(String(text.prefix(64)))
                            } label: {
                                Label(L("引用追问"), systemImage: "quote.opening")
                            }
                            .buttonStyle(.plain)
                            .font(.caption2)
                            .foregroundStyle(theme.ink3)
                            .disabled(store.isViewingOtherConversationDuringLive)
                        }
                        CopyReplyButton(text: text)
                            .opacity(reveal ? 1 : 0)
                            .allowsHitTesting(reveal)
                    }
                }
                MarkdownView(text: text, replyFont: replyFont, customReplyFontFamily: customReplyFontFamily, isStreaming: isStreaming)
            }
            .padding(5).frame(maxWidth: .infinity, alignment: .leading)
            .background {
                if isHighlighted {
                    RoundedRectangle(cornerRadius: 10, style: .continuous).fill(theme.jadeSoft)
                        .strokeBorder(theme.jade.opacity(0.35), lineWidth: 0.5)
                }
            }
            .contentShape(.rect)
            .onHover { trackTranscriptHover(entry, $0) }
            .accessibilityAction(named: LS("复制这条消息")) {
                guard showsCopy else { return }
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(text, forType: .string)
            }
        case .gap(let reason, let seconds):
            HStack(spacing: 8) {
                SidelampHairline()
                Text(L("\(pauseLabel(reason)) · 暂停了 \(seconds) 秒")).font(.caption).monospacedDigit()
                    .foregroundStyle(theme.ink2).fixedSize()
                SidelampHairline()
            }
        case .userNote(let label, let text, let hasSnapshot, let asset):
            userEntry(text, entry: entry, timestamp: timestamp(entry, recording: recording), isHighlighted: isHighlighted,
                      contentAlignment: asset == nil ? .trailing : .leading) {
                // A typed message reads like any chat bubble; only images get a caption.
                if hasSnapshot || asset != nil {
                    Label(localizedNoteLabel(label), systemImage: "photo").font(.caption2).foregroundStyle(theme.ink2)
                }
                if let asset { imageButton(asset) }
            }
        case .userSpeech(let text):
            userEntry(text, entry: entry, timestamp: timestamp(entry, recording: recording), isHighlighted: isHighlighted) { EmptyView() }
        case .toolCall(let record):
            ToolCallTimelineRowView(
                record: record,
                isDeveloperMode: store.isDeveloperMode,
                media: media,
                onInspectAsset: showImage,
                onOpenToolInspector: onOpenToolInspector,
                openPrivacy: openPrivacy
            )
        }
    }

    private func localizedNoteLabel(_ label: String) -> String {
        switch label {
        case "文字补充", "Text note": LS("文字补充")
        case "图片", "Image": LS("图片")
        default: label
        }
    }

    @ViewBuilder private func attachments(_ attachments: [TurnAttachment]) -> some View {
        let images = attachments.compactMap { $0.kind == .image ? $0.asset : nil }
        if !images.isEmpty {
            let cols = min(3, images.count)
            let gridWidth = CGFloat(cols) * 96 + CGFloat(max(0, cols - 1)) * 6
            LazyVGrid(columns: Array(repeating: GridItem(.fixed(96), spacing: 6), count: cols), spacing: 6) {
                ForEach(images) { imageButton($0) }
            }
            .frame(width: gridWidth)
        }
        ForEach(attachments.filter { $0.kind == .document || $0.asset == nil }) { attachment in
            let open: (() -> Void)? = if !media.scope.isTemporary, let handler = media.bridge.openPDF,
                                         attachment.kind == .document, let asset = attachment.asset {
                { do { try handler(media.scope.conversationID, asset) } catch { onFailure(error.localizedDescription) } }
            } else { nil }
            WorkspaceDocumentCard(attachment: attachment, open: open)
        }
    }

    private func imageButton(_ asset: MediaAssetRef) -> some View {
        Button { showImage(asset) } label: { WorkspaceThumbnail(asset: asset, media: media) }
            .buttonStyle(.plain).accessibilityHint(L("预览原图"))
    }

    @ViewBuilder private func timestamp(_ entry: LiveTranscriptEntry, recording: DualTrackRecordingRef?) -> some View {
        if entry.outputMode != .text, !store.isLiveNonEnded, let recording,
           entry.outputMode != .audio || recording.trackIndex?.modelSeconds != 0,
           let seek = replay.bridge.seekReplay, let seconds = entry.startSeconds,
           seconds >= 0, seconds <= Double(recording.durationSeconds) {
            // Label with the wall clock like every other entry; the recording offset only seeks.
            let offset = workspaceClock(seconds)
            Button(entry.createdAt?.formatted(date: .omitted, time: .shortened) ?? offset) { seek(recording, seconds, true) }
                .buttonStyle(.plain).font(.caption2.monospacedDigit()).foregroundStyle(theme.ink2)
                .padding(.horizontal, 4).padding(.vertical, 2).sidelampHoverHighlight(cornerRadius: 4)
                .help(L("从通话录音 \(offset) 处开始播放"))
        } else if let createdAt = entry.createdAt {
            let clock = Text(createdAt.formatted(date: .omitted, time: .shortened))
                .font(.caption2.monospacedDigit()).foregroundStyle(theme.ink2)
            if entry.outputMode != .text, let seconds = entry.startSeconds,
               recording != nil || (store.isLiveNonEnded && entry.sessionID == store.activeLiveSessionUUID && store.live.startedWithMicrophone) {
                clock.help(workspaceClock(seconds))
            } else {
                clock
            }
        } else if let seconds = entry.startSeconds {
            Text(workspaceClock(seconds)).font(.caption2.monospacedDigit()).foregroundStyle(theme.ink2)
        }
    }

    private func userEntry<Timestamp: View, Leading: View>(_ text: String, entry: LiveTranscriptEntry,
                                                          timestamp: Timestamp, isHighlighted: Bool,
                                                          contentAlignment: HorizontalAlignment = .trailing,
                                                          @ViewBuilder leading: () -> Leading) -> some View {
        let showsCopy = !text.isEmpty
        let reveal = showsCopy && revealsTranscriptActions(entry)
        return VStack(alignment: .trailing, spacing: 5) {
            VStack(alignment: contentAlignment, spacing: 5) {
                leading()
                Text(text).font(.callout).foregroundStyle(theme.ink).textSelection(.enabled)
            }
            HStack(spacing: 6) {
                if reveal {
                    if case .userNote(_, _, false, _) = entry.kind {
                        Button { store.draftText = text } label: {
                            Label(L("编辑重问"), systemImage: "pencil")
                        }
                        .buttonStyle(.plain)
                        .font(.caption2)
                        .foregroundStyle(theme.ink3)
                        .help(L("把原问题放回输入框修改后重发"))
                        .disabled(!store.draftText.isEmpty || store.isViewingOtherConversationDuringLive || store.isGeneratingTurn)
                    }
                    CopyReplyButton(text: text)
                }
                timestamp
            }
        }
        .padding(10)
        .background {
            let bubble = RoundedRectangle(cornerRadius: 10, style: .continuous)
            bubble.fill(theme.userBubble)
            if isHighlighted { bubble.fill(theme.jadeSoft.opacity(0.45)).strokeBorder(theme.jade.opacity(0.42), lineWidth: 0.75) }
        }
        .padding(4).frame(maxWidth: .infinity, alignment: .trailing)
        .contentShape(.rect)
        .onHover { trackTranscriptHover(entry, $0) }
        .accessibilityAction(named: LS("复制这条消息")) {
            guard showsCopy else { return }
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
        }
    }

    private func pauseLabel(_ reason: LivePauseReason) -> String {
        switch reason {
        case .headphoneUnplugged: LS("耳机已拔出")
        case .thermalCritical: LS("设备过热")
        case .lowBattery: LS("电池电量低")
        case .idleTimeout: LS("会话闲置")
        case .screenLocked: LS("屏幕已锁定")
        case .appInterrupted: LS("会话被中断")
        case .userPaused: LS("手动暂停")
        }
    }
}

private struct CopyReplyButton: View {
    @Environment(\.sidelampTheme) private var theme
    @State private var copied = false
    @State private var isHovered = false
    let text: String

    var body: some View {
        Button {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
            copied = true
            Task {
                try? await Task.sleep(for: .seconds(1.4))
                copied = false
            }
        } label: {
            HStack(spacing: 3) {
                Image(systemName: copied ? "checkmark" : "doc.on.doc")
                if copied { Text(L("已复制")) }
            }
            .font(.caption2)
            .foregroundStyle(copied ? theme.jade : theme.ink3)
            .padding(.horizontal, 5).padding(.vertical, 2)
            .sidelampHoverHighlight(cornerRadius: 5)
        }
        .buttonStyle(.plain)
        .opacity(isHovered || copied ? 1 : 0.85)
        .onHover { isHovered = $0 }
        .accessibilityLabel(L("复制这条消息"))
        .help(L("复制这条消息"))
    }
}
