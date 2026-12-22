import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

public enum WorkspaceDisplayMode: String, Hashable, Sendable {
    case conversation
    case flow
}

/// The main minimalist two-column conversation workspace (no right-side inspector, no duplicate second header bar;
/// single native macOS 26 Toolbar lives in `MacMainWindowView`, deep metrics live in `⌥⌘P`).
public struct LiveWorkspaceView: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.sidelampMetrics) private var metrics
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Binding private var displayMode: WorkspaceDisplayMode
    @Binding private var showsModelSwitcher: Bool
    @State private var showsPermissionPrePrompt = false
    @State private var quotedText: String?
    @State private var failure: String?
    @State private var scrollTarget: UUID?
    @State private var isPinnedToBottom = true
    @State private var isBrowsingHistory = false
    @State private var lightbox: MediaLightboxSelection?

    private static let bottomAnchorID = "conversation-bottom"
    @Environment(\.modelDownloads) private var downloads

    private let store: DuplexSessionStore
    /// `nil` imports any supported model; a profile makes the import validate the folder against it.
    private let onChooseModelDirectory: (ModelProfile?) -> Void
    private let onOpenModelLibrary: (() -> Void)?
    private let onCaptureHDScreenFrame: (() async throws -> Data)?
    private let onCaptureCameraFrame: (() async throws -> Data)?
    private let onChooseHDImageFrame: (() async throws -> (Data, String))?
    private let replyFont: ReplyFont
    private let customReplyFontFamily: String?
    private let defaultDeepThinking: Bool
    private let liveListenMode: Binding<String>?
    private let savedModelFolderName: String?
    private let onLoadSavedModel: (() -> Void)?
    private let onReloadModel: (() -> Void)?
    private let replayProgress: RecordingPlaybackProgress?
    private let replaySamples: [WaveBarSample]
    private let mediaBridge: WorkspaceMediaBridge
    private let replayBridge: WorkspaceReplayBridge
    private let modelSwitcherDirectories: ModelSwitcherDirectoryAccess
    private let showsContextRing: Bool
    private let onOpenToolInspector: (() -> Void)?
    private let openPrivacy: (() -> Void)?
    private let visionSharing: ContinuousVisionSharing?

    public init(
        store: DuplexSessionStore,
        displayMode: Binding<WorkspaceDisplayMode> = .constant(.conversation),
        showsModelSwitcher: Binding<Bool> = .constant(false),
        onChooseModelDirectory: @escaping (ModelProfile?) -> Void,
        onOpenModelLibrary: (() -> Void)? = nil,
        onCaptureHDScreenFrame: (() async throws -> Data)? = nil,
        onCaptureCameraFrame: (() async throws -> Data)? = nil,
        onChooseHDImageFrame: (() async throws -> (Data, String))? = nil,
        replyFont: ReplyFont = .system,
        customReplyFontFamily: String? = nil,
        defaultDeepThinking: Bool = false,
        liveListenMode: Binding<String>? = nil,
        savedModelFolderName: String? = nil,
        onLoadSavedModel: (() -> Void)? = nil,
        onReloadModel: (() -> Void)? = nil,
        replayProgress: RecordingPlaybackProgress? = nil,
        replaySamples: [WaveBarSample] = [],
        onToggleReplay: (@MainActor (DualTrackRecordingRef) -> Void)? = nil,
        mediaBridge: WorkspaceMediaBridge = .init(),
        replayBridge: WorkspaceReplayBridge = .init(),
        modelSwitcherDirectories: ModelSwitcherDirectoryAccess = .init(),
        showsContextRing: Bool = false,
        onOpenToolInspector: (() -> Void)? = nil,
        openPrivacy: (() -> Void)? = nil,
        visionSharing: ContinuousVisionSharing? = nil
    ) {
        self.store = store
        self._displayMode = displayMode
        self._showsModelSwitcher = showsModelSwitcher
        self.onChooseModelDirectory = onChooseModelDirectory
        self.onOpenModelLibrary = onOpenModelLibrary
        self.onCaptureHDScreenFrame = onCaptureHDScreenFrame
        self.onCaptureCameraFrame = onCaptureCameraFrame
        self.onChooseHDImageFrame = onChooseHDImageFrame
        self.replyFont = replyFont
        self.customReplyFontFamily = customReplyFontFamily
        self.defaultDeepThinking = defaultDeepThinking
        self.liveListenMode = liveListenMode
        self.savedModelFolderName = savedModelFolderName
        self.onLoadSavedModel = onLoadSavedModel
        self.onReloadModel = onReloadModel
        self.replayProgress = replayProgress
        self.replaySamples = replaySamples
        self.mediaBridge = mediaBridge
        var replay = replayBridge
        if replay.toggleReplay == nil { replay.toggleReplay = onToggleReplay }
        self.replayBridge = replay
        self.modelSwitcherDirectories = modelSwitcherDirectories
        self.showsContextRing = showsContextRing
        self.onOpenToolInspector = onOpenToolInspector
        self.openPrivacy = openPrivacy
        self.visionSharing = visionSharing
    }

    /// D31: expose local directory import directly while hosted download URLs are unavailable.
    private var acquisition: ModelAcquisition {
        let imports = store.capabilities.allows(.localDirectoryImport)
        _ = downloads?.installRevision
        return ModelAcquisition(
            hasInstalledModels: savedModelFolderName != nil || !modelSwitcherDirectories.readFiles().isEmpty,
            hasDownloadSources: downloads?.manifests.values.contains(where: \.hasSources) ?? false,
            download: onOpenModelLibrary,
            importDirectory: imports ? { onChooseModelDirectory(nil) } : nil,
            openSwitcher: {
                guard !store.isLiveNonEnded else { return }
                showsModelSwitcher = true
            }
        )
    }

    public var body: some View {
        let scope = WorkspaceScope(store)
        let media = WorkspaceMediaAccess(bridge: mediaBridge, store: store, scope: scope)
        let replay = WorkspaceReplayPresentation(
            bridge: replayBridge,
            progress: replayProgress,
            fallbackRecordingID: replayProgress?.recordingID ?? store.lastRecording?.id,
            fallbackSamples: replaySamples
        )

        let showsPresenceStage = store.isVoiceSession && !store.isViewingOtherConversationDuringLive
            && displayMode == .conversation && !LivePresenceStage.sessionHasContent(store)
            && !store.hasPendingFirstRequest && store.activeReplyMode != .text
        let isPushToListen = store.live.usesPushToListen

        VStack(spacing: 0) {
            if showsPresenceStage, store.timeline.isEmpty {
                LivePresenceStage(store: store, isPushToListen: isPushToListen)
                    .frame(maxWidth: metrics.readingMaxWidth, minHeight: 160, maxHeight: .infinity)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .transition(.opacity)
            } else {
                conversationScroll(media: media, replay: replay,
                                   presenceStage: showsPresenceStage ? isPushToListen : nil)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .id(scope)
            }

            VStack(alignment: .leading, spacing: 8) {
                if !store.isLiveNonEnded, let progress = replayProgress,
                   let recording = store.recordings.first(where: { $0.id == progress.recordingID }),
                   let toggle = replayBridge.toggleReplay {
                    HStack(spacing: 10) {
                        Button { toggle(recording) } label: {
                            Label(progress.isPlaying ? LS("暂停通话录音") : LS("播放通话录音"),
                                  systemImage: progress.isPlaying ? "pause.fill" : "play.fill")
                        }
                        .labelStyle(.iconOnly)
                        .sidelampSecondaryPill()
                        Button {
                            displayMode = .conversation
                            isPinnedToBottom = false
                            scrollTarget = recording.id
                        } label: {
                            Label(L("通话录音"), systemImage: "waveform")
                        }
                        .buttonStyle(.plain)
                        ReplayMiniScrubber(progress: progress) { seconds in
                            replayBridge.seekReplay?(recording, seconds, nil)
                        }
                        if let stop = replayBridge.stopReplay {
                            Button(action: stop) { Label(L("停止回放"), systemImage: "xmark") }
                                .labelStyle(.iconOnly)
                        }
                    }
                    .font(.caption)
                    .controlSize(.small)
                }
                WorkspaceStatusBanner(
                    store: store,
                    failure: $failure,
                    savedModelFolderName: savedModelFolderName,
                    acquisition: acquisition,
                    onLoadSavedModel: onLoadSavedModel,
                    onReloadModel: onReloadModel
                )

                ConversationOverlayStrip(
                    store: store,
                    onFailure: { failure = $0 },
                    onOpenModelSwitcher: {
                        guard !store.isLiveNonEnded else { return }
                        showsModelSwitcher = true
                    }
                )

                if store.isViewingOtherConversationDuringLive {
                    ReadOnlyOtherLiveBar(store: store) { failure = $0 }
                } else {
                    UnifiedWorkspaceComposer(
                        store: store,
                        media: media,
                        showImage: { openLightbox($0, in: media) },
                        defaultDeepThinking: defaultDeepThinking,
                        showsContextRing: showsContextRing,
                        quotedText: $quotedText,
                        liveListenMode: liveListenMode,
                        onCaptureHDScreenFrame: onCaptureHDScreenFrame,
                        onCaptureCameraFrame: onCaptureCameraFrame,
                        onChooseHDImageFrame: onChooseHDImageFrame,
                        savedModelFolderName: savedModelFolderName,
                        acquisition: acquisition,
                        onLoadSavedModel: onLoadSavedModel,
                        showsWaveform: !showsPresenceStage,
                        onFailure: { failure = $0 },
                        directories: modelSwitcherDirectories,
                        visionSharing: visionSharing
                    )
                }
            }
            .padding(.horizontal, 24)
            .padding(.top, 6)
            .padding(.bottom, 14)
            .frame(maxWidth: metrics.readingMaxWidth)
            .frame(maxWidth: .infinity)
            .id(scope)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .sidelampPaperBackground()
        .sheet(isPresented: $showsModelSwitcher) {
            ModelSwitcherSheet(
                store: store,
                directoryAccess: modelSwitcherDirectories,
                onChooseModelDirectory: onChooseModelDirectory,
                onOpenModelLibrary: onOpenModelLibrary
            )
        }
        .sheet(isPresented: $showsPermissionPrePrompt) {
            PermissionPrePromptSheet()
        }
        .sheet(item: $lightbox) { selection in
            MediaLightboxView(selection: selection, media: .init(bridge: mediaBridge, store: store, scope: selection.scope))
        }
        .onChange(of: scope) {
            lightbox = nil
            quotedText = nil
            displayMode = .conversation
            scrollTarget = nil
            isPinnedToBottom = true
            isBrowsingHistory = false
            failure = nil
            replayBridge.stopReplay?()
        }
        .onChange(of: store.isLiveNonEnded) { _, live in
            if live { replayBridge.stopReplay?() }
        }
    }

    private struct BottomScrollKey: Equatable {
        let count: Int
        let activeModelID: UUID?
        let latest: TimelineEntry?
        let pending: Bool
        let toolRunning: Bool
        let lifecycle: LiveLifecycle
        let runtimeError: Bool
        let workspaceError: Bool
        let presence: Bool
        let mode: WorkspaceDisplayMode

        var endsWithUserMessage: Bool {
            switch latest {
            case .turnMessage(let message): return message.role == .user
            case .liveEntry(let entry):
                switch entry.kind {
                case .userNote, .userSpeech: return true
                default: return false
                }
            default: return false
            }
        }
    }

    /// - Parameter presenceStage: push-to-listen flag when the live presence stage follows earlier content; `nil` hides it.
    private func conversationScroll(media: WorkspaceMediaAccess, replay: WorkspaceReplayPresentation,
                                    presenceStage: Bool?) -> some View {
        GeometryReader { geo in
            conversationScrollContent(media: media, replay: replay, presenceStage: presenceStage, height: geo.size.height)
        }
    }

    private func conversationScrollContent(media: WorkspaceMediaAccess, replay: WorkspaceReplayPresentation,
                                           presenceStage: Bool?, height: CGFloat) -> some View {
        let centerEmpty = store.timeline.isEmpty && !store.isLiveNonEnded && displayMode == .conversation && presenceStage == nil
        let bottomScrollKey = BottomScrollKey(
            count: store.timeline.count, activeModelID: store.activeLiveModelEntryID, latest: store.timeline.last,
            pending: store.hasPendingFirstRequest, toolRunning: store.isToolRunning, lifecycle: store.lifecycle,
            runtimeError: store.lastRuntimeError != nil, workspaceError: failure != nil,
            presence: presenceStage != nil, mode: displayMode
        )
        return ScrollViewReader { reader in
            ScrollView {
                Group {
                    if displayMode == .flow, hasFlowHistory {
                        ConversationFlowTraceView(
                            timeline: store.timeline,
                            recordings: store.recordings,
                            media: media,
                            replay: replay,
                            isLive: store.isLiveNonEnded,
                            isDeveloperMode: store.isDeveloperMode
                        ) { id in
                            displayMode = .conversation
                            scrollTarget = id
                            isPinnedToBottom = false
                        }
                    } else {
                        VStack(alignment: .leading, spacing: 0) {
                            LiveConversationTimeline(
                                store: store,
                                acquisition: acquisition,
                                onOpenModelSwitcher: {
                                    guard !store.isLiveNonEnded else { return }
                                    showsModelSwitcher = true
                                },
                                onQuoteText: { text in
                                    quotedText = text
                                },
                                replyFont: replyFont,
                                customReplyFontFamily: customReplyFontFamily,
                                savedModelFolderName: savedModelFolderName,
                                onLoadSavedModel: onLoadSavedModel,
                                replay: replay,
                                media: media,
                                showImage: { openLightbox($0, in: media) },
                                onOpenToolInspector: onOpenToolInspector,
                                openPrivacy: openPrivacy,
                                onFailure: { failure = $0 }
                            )
                            .padding(.bottom, centerEmpty ? 32 : 0)
                            .frame(minHeight: centerEmpty ? max(0, height - 40) : nil, alignment: .center)
                            if let isPushToListen = presenceStage {
                                LivePresenceStage(store: store, isPushToListen: isPushToListen)
                                    .padding(.vertical, 40)
                                    .transition(.opacity)
                            }
                            Color.clear.frame(height: 1).id(Self.bottomAnchorID)
                                .padding(.top, centerEmpty ? 0 : 24)
                        }
                    }
                }
                .padding(.horizontal, 24)
                .padding(.top, 20)
                .padding(.bottom, displayMode == .flow ? 20 : (centerEmpty ? 19 : 0))
                .frame(maxWidth: metrics.readingMaxWidth, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
            // Only user scrolling changes follow mode. Growing content can move the bottom
            // out of view before the next layout pass, even though the user never scrolled.
            .onScrollPhaseChange { _, phase, context in
                guard displayMode == .conversation, scrollTarget == nil else { return }
                if isBrowsingHistory && phase == .idle {
                    let geometry = context.geometry
                    isPinnedToBottom = geometry.contentSize.height - geometry.visibleRect.maxY <= 48
                }
                isBrowsingHistory = phase == .interacting || phase == .decelerating
            }
            .onScrollGeometryChange(for: Bool.self) { geometry in
                geometry.contentSize.height - geometry.visibleRect.maxY <= 48
            } action: { _, nearBottom in
                if isBrowsingHistory && displayMode == .conversation && scrollTarget == nil {
                    isPinnedToBottom = nearBottom
                }
            }
            .task(id: scrollTarget) {
                guard let target = scrollTarget, displayMode == .conversation else { return }
                await Task.yield()
                guard !Task.isCancelled, media.isCurrent else { return }
                withAnimation(reduceMotion ? nil : .easeInOut(duration: 0.2)) { reader.scrollTo(target, anchor: .top) }
                scrollTarget = nil
            }
            .onChange(of: bottomScrollKey) { old, new in
                if (!old.pending && new.pending) || (new.count > old.count && new.endsWithUserMessage) {
                    isPinnedToBottom = true
                }
            }
            .task(id: bottomScrollKey) {
                await Task.yield()
                guard !Task.isCancelled, media.isCurrent, isPinnedToBottom,
                      displayMode == .conversation, scrollTarget == nil, !centerEmpty else { return }
                reader.scrollTo(Self.bottomAnchorID, anchor: .bottom)
            }
        }
    }

    private func openLightbox(_ asset: MediaAssetRef, in media: WorkspaceMediaAccess) {
        guard media.isCurrent else { return }
        let history = store.timeline.flatMap { entry -> [MediaAssetRef] in
            switch entry {
            case .turnMessage(let message): message.attachments.compactMap(\.asset)
            case .liveEntry(let live):
                switch live.kind {
                case .userNote(_, _, _, let asset?): [asset]
                case .toolCall(let record): record.boundaryFrameAsset.map { [$0] } ?? []
                case .model, .userSpeech, .gap, .userNote: []
                }
            case .liveSessionCard, .modelSwitch: []
            }
        }
        var seen: Set<UUID> = []
        let assets = (history + store.draftAttachments.compactMap(\.asset) + [asset])
            .filter { $0.kind == .image && seen.insert($0.id).inserted }
        guard !assets.isEmpty else { return }
        lightbox = .init(scope: media.scope, assets: assets, initiallySelected: asset.id)
    }

    private var hasFlowHistory: Bool { !store.timeline.isEmpty || !store.recordings.isEmpty }
}

/// Complete priority status banner (`docs/product/state-and-invariants.md`), showing strictly one top item.
private struct WorkspaceStatusBanner: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    @Binding var failure: String?
    let savedModelFolderName: String?
    let acquisition: ModelAcquisition
    let onLoadSavedModel: (() -> Void)?
    let onReloadModel: (() -> Void)?

    var body: some View {
        if store.isViewingOtherConversationDuringLive {
            bannerRow(
                icon: "waveform",
                tint: theme.jade,
                background: theme.jadeSoft,
                border: theme.jade.opacity(0.35),
                text: store.isVoiceSession
                    ? LS("另一个对话正在通话。切换模型前请先结束原通话。")
                    : LS("另一个对话仍在进行。切换模型前请先结束它。")
            ) {
                Button(store.isVoiceSession ? L("返回通话") : L("返回对话")) { try? store.returnToLiveConversation() }
                    .sidelampSecondaryPill()
                    .controlSize(.small)
                Button(store.isVoiceSession ? L("结束原通话并切换") : L("结束并切换")) {
                    Task { await store.endLiveSession() }
                }
                .sidelampEndPill()
                .controlSize(.small)
            }
        } else if case .quarantined(let reason, let waiting) = store.bundleState {
            // Amber: recoverable faults; cinnabar stays reserved for capture (`L1`).
            bannerRow(
                icon: "exclamationmark.triangle.fill",
                tint: theme.amber,
                background: theme.amberSoft,
                border: theme.amber.opacity(0.4),
                text: waiting
                    ? LS("模型服务正在重启（\(RuntimeCopy.faultReason(reason, technical: store.isDeveloperMode))）…")
                    : LS("模型服务已重启，请重新载入模型。")
            ) {
                if !waiting {
                    Button(L("重新载入"), action: onLoadSavedModel ?? acquisition.openSwitcher)
                        .sidelampProminentPill()
                        .controlSize(.small)
                }
            }
        } else if let err = failure ?? store.lastRuntimeError {
            bannerRow(
                icon: "exclamationmark.triangle",
                tint: theme.amber,
                background: theme.amberSoft,
                border: theme.amber.opacity(0.4),
                text: err
            ) {
                Button(L("知道了")) {
                    failure = nil
                    store.dismissRuntimeError()
                }
                .sidelampSecondaryPill()
                .controlSize(.small)
            }
        } else if case .failed(let reason) = store.bundleState, !store.timeline.isEmpty {
            bannerRow(
                icon: "exclamationmark.triangle",
                tint: theme.amber,
                background: theme.amberSoft,
                border: theme.amber.opacity(0.4),
                text: RuntimeCopy.faultReason(reason, technical: store.isDeveloperMode)
            ) {
                Button(L("重新载入"), action: onLoadSavedModel ?? acquisition.openSwitcher)
                    .sidelampProminentPill()
                    .controlSize(.small)
            }
        } else if case .loading(let stage, let progress) = store.bundleState, !store.timeline.isEmpty {
            HStack(spacing: 10) {
                ProgressView(value: progress).frame(width: 96)
                Text("\(RuntimeCopy.loadingStage(stage, technical: store.isDeveloperMode))…")
                    .font(.caption).foregroundStyle(theme.ink2)
                Spacer()
            }
            .padding(10)
            .sidelampCard()
        } else if case .unloading = store.bundleState, !store.timeline.isEmpty {
            bannerRow(icon: "arrow.triangle.2.circlepath", tint: theme.ink2, background: theme.raised, border: theme.line, text: LS("正在释放模型内存…")) {
                EmptyView()
            }
        } else if let remaining = store.idleCountdownSeconds, store.lifecycle == .active {
            bannerRow(
                icon: "clock",
                tint: theme.amber,
                background: theme.amberSoft,
                border: theme.amber.opacity(0.4),
                text: LS("长时间未听到声音，将在 \(remaining) 秒后自动暂停。")
            ) {
                Button(L("继续聊")) { store.keepLiveSessionAlive() }
                    .sidelampProminentPill()
                    .controlSize(.small)
            }
        } else if !store.isModelLoaded, !store.timeline.isEmpty, !store.isLiveNonEnded {
            bannerRow(icon: "cube", tint: theme.ink2, background: theme.raised, border: theme.line, text: LS("当前未载入模型，草稿已保留。")) {
                if let folder = savedModelFolderName, let load = onLoadSavedModel {
                    Button(L("载入上次模型（\(folder)）"), action: load)
                        .sidelampProminentPill()
                        .controlSize(.small)
                } else {
                    acquisition.primaryButton()
                        .sidelampProminentPill()
                        .controlSize(.small)
                }
            }
        } else if store.pendingReloadRequired, !store.isLiveNonEnded {
            bannerRow(icon: "arrow.clockwise", tint: theme.amber, background: theme.amberSoft, border: theme.amber.opacity(0.4), text: LS("参数已改动，将在重新载入模型后生效。")) {
                if let reload = onReloadModel {
                    Button(L("立即重载"), action: reload)
                        .sidelampProminentPill()
                        .controlSize(.small)
                        .disabled(store.isGeneratingTurn)
                }
            }
        } else if !store.isLiveNonEnded {
            CapabilityGapBanner(store: store) { failure = $0 }
        }
    }

    private func bannerRow<Trailing: View>(
        icon: String,
        tint: Color,
        background: Color,
        border: Color,
        text: String,
        @ViewBuilder trailing: () -> Trailing
    ) -> some View {
        HStack(spacing: 8) {
            Image(systemName: icon).foregroundStyle(tint)
            Text(text)
                .font(.caption)
                .foregroundStyle(theme.ink)
                .lineLimit(3)
                .frame(maxWidth: .infinity, alignment: .leading)
                .layoutPriority(1)
            HStack(spacing: 6) { trailing() }
                .fixedSize()
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .sidelampCard(fill: background, borderColor: border)
    }
}

private struct ReadOnlyOtherLiveBar: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    let onFailure: (String?) -> Void

    var body: some View {
        HStack(spacing: 10) {
            LiveTurnBadge(store: store)
            Spacer(minLength: 8)
            Button(store.isVoiceSession ? L("返回通话") : L("返回对话")) {
                do { try store.returnToLiveConversation() }
                catch { onFailure(error.localizedDescription) }
            }
            .sidelampProminentPill()
            Button(store.isVoiceSession ? L("结束通话") : L("结束")) {
                Task { await store.endLiveSession() }
            }
            .sidelampEndPill()
        }
        .controlSize(.small)
        .padding(12)
        .glassEffect(.regular, in: .rect(cornerRadius: 18, style: .continuous))
    }
}

#if DEBUG
#Preview("主窗口 · 今日流", traits: .fixedLayout(width: 1180, height: 760)) {
    PreviewStage(.conversation) { PreviewMainWindow(store: $0) }
}

#Preview("主窗口 · 首次启动（未加载模型）", traits: .fixedLayout(width: 1180, height: 760)) {
    PreviewStage(.noModel) { PreviewMainWindow(store: $0) }
}

#Preview("已记住本机模型 · 载入并发送", traits: .fixedLayout(width: 870, height: 580)) {
    PreviewStage(.noModel) { store in
        LiveWorkspaceView(
            store: store, onChooseModelDirectory: { _ in }, savedModelFolderName: "MiniCPM-Omni-5",
            onLoadSavedModel: {}, modelSwitcherDirectories: .init(
                readFiles: { [ModelCatalog.omni5.id: .remembered(folderName: "MiniCPM-Omni-5", revision: 1)] },
                load: { _, _ in LS("未发送，草稿已保留。请检查模型和会话状态。") }
            )
        )
        .onAppear { store.draftText = "帮我整理一下今天的安排。" }
    }
}

#Preview("主窗口 · 就绪空态", traits: .fixedLayout(width: 1180, height: 760)) {
    PreviewStage(.ready) { PreviewMainWindow(store: $0) }
}

#Preview("主窗口 · 回复生成中", traits: .fixedLayout(width: 1180, height: 760)) {
    PreviewStage(.generating) { PreviewMainWindow(store: $0) }
}

#Preview("主窗口 · 实时语音", traits: .fixedLayout(width: 1180, height: 760)) {
    PreviewStage(.live) { PreviewMainWindow(store: $0) }
}

#Preview("主窗口 · 按住说话 · 松开待命", traits: .fixedLayout(width: 980, height: 680)) {
    PreviewStage(.live) { store in
        PreviewMainWindow(store: store).onAppear { store.setPushToListen(true) }
    }
}

#Preview("主窗口 · 宣纸 × 靛蓝 · 深色", traits: .fixedLayout(width: 1180, height: 760)) {
    PreviewStage(.conversation, surface: "xuan", accent: "indigo", appearance: .dark) { PreviewMainWindow(store: $0) }
}

#Preview("主窗口 · 静止待命（已静音）", traits: .fixedLayout(width: 1180, height: 760)) {
    PreviewStage(.dormant) { PreviewMainWindow(store: $0) }
}

#Preview("主窗口 · 纯文字回复（Writing）", traits: .fixedLayout(width: 1180, height: 760)) {
    PreviewStage(.writing) { PreviewMainWindow(store: $0) }
}

#Preview("主窗口 · 工具调用行（普通）", traits: .fixedLayout(width: 1180, height: 760)) {
    PreviewStage(.toolCalls) { PreviewMainWindow(store: $0) }
}

#Preview("主窗口 · 工具调用行（开发者模式）", traits: .fixedLayout(width: 1180, height: 760)) {
    PreviewStage(.toolCallsDev) { PreviewMainWindow(store: $0) }
}
#endif

/// App-provided continuous camera/screen sharing for a live call; the composer's 「+」 menu offers it beside one-off
/// captures. `chooseScreen` presents the system picker; stopping goes through `store.stopVisionSharing()`.
public struct ContinuousVisionSharing {
    public let shareCamera: () -> Void
    public let chooseScreen: () -> Void
    public let sourceName: () -> String?

    public init(shareCamera: @escaping () -> Void, chooseScreen: @escaping () -> Void,
                sourceName: @escaping () -> String?) {
        self.shareCamera = shareCamera
        self.chooseScreen = chooseScreen
        self.sourceName = sourceName
    }
}

/// How the workspace offers a missing model: 「下载模型」 opens Settings › 模型; local directory import
/// local directory import; installed-but-unloaded models open the model panel instead.
struct ModelAcquisition {
    let hasInstalledModels: Bool
    let hasDownloadSources: Bool
    let download: (() -> Void)?
    let importDirectory: (() -> Void)?
    let openSwitcher: () -> Void

    /// Prefer a local import when no hosted download can start.
    @ViewBuilder
    func primaryButton() -> some View {
        if hasInstalledModels {
            Button(L("载入…"), action: openSwitcher)
        } else if !hasDownloadSources, let importDirectory {
            Button(L("从本地目录导入…"), action: importDirectory)
        } else if let download {
            Button(L("下载模型"), action: download)
        } else if let importDirectory {
            Button(L("选择模型目录…"), action: importDirectory)
        } else {
            Button(L("选择模型…"), action: openSwitcher)
        }
    }
}
