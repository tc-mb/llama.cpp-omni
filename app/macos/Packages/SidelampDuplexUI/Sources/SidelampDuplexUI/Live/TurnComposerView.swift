import AppKit
import Foundation
import ImageIO
import SidelampDesign
import SidelampDuplexCore
import SwiftUI
import UniformTypeIdentifiers

/// Single stable bottom composer for `LiveWorkspaceView` (D32 `S1.5c`).
/// Replaces the separate `LiveControlsBar`, `TurnComposerView`, and `LiveLaunchBar` so transitioning
/// idle O5-only → cold-start `PendingFirstRequest` → dormant muted → `Writing` → active voice never swaps
/// bars or drops focus/draft text. Keeps explicit "End session" separated from mic mute (Q4-A).
struct UnifiedWorkspaceComposer: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.displayScale) private var displayScale
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Bindable var store: DuplexSessionStore
    let media: WorkspaceMediaAccess
    let showImage: (MediaAssetRef) -> Void
    let defaultDeepThinking: Bool
    let showsContextRing: Bool
    let quotedText: Binding<String?>?
    let liveListenMode: Binding<String>?
    let onCaptureHDScreenFrame: (() async throws -> Data)?
    let onCaptureCameraFrame: (() async throws -> Data)?
    let onChooseHDImageFrame: (() async throws -> (Data, String))?
    let savedModelFolderName: String?
    let acquisition: ModelAcquisition
    let onLoadSavedModel: (() -> Void)?
    /// Off while the main window's presence stage already draws the large waveform.
    let showsWaveform: Bool
    let onFailure: (String?) -> Void
    var directories = ModelSwitcherDirectoryAccess()
    var visionSharing: ContinuousVisionSharing?

    @State private var loadSendID: UUID?
    @State private var showsAttachmentPicker = false
    @State private var attachmentTask: Task<Void, Never>?
    @State private var frameSlot = TaskTokenSlot()
    @State private var sendSlot = TaskTokenSlot()
    @State private var sendTaskEnteredColdStartSubmit = false
    @State private var isSubmitting = false
    @State private var pendingFrame: PendingFrame?
    /// Per-conversation override (the composer is re-identified per conversation); seeded from the settings default.
    @State private var deepThinkingOverride: Bool?

    private struct PendingFrame: Equatable {
        let id = UUID()
        let bytes: Data
        let name: String
        let preview: NSImage

        static func == (lhs: PendingFrame, rhs: PendingFrame) -> Bool { lhs.id == rhs.id }
    }

    struct PendingFramePayload: Sendable {
        let bytes: Data
        let name: String
    }

    /// Token-guarded task slot (`C9` / `M6`) so a cancelled or superseded task's `defer`
    /// never clears a newer replacement task.
    struct TaskTokenSlot {
        private(set) var task: Task<Void, Never>?
        private(set) var token: UUID?

        var isRunning: Bool { task != nil }

        mutating func begin(_ makeTask: (UUID) -> Task<Void, Never>) {
            task?.cancel()
            let next = UUID()
            token = next
            task = makeTask(next)
        }

        mutating func finish(_ completed: UUID) {
            guard token == completed else { return }
            task = nil
            token = nil
        }

        mutating func cancel() {
            task?.cancel()
            task = nil
            token = nil
        }
    }

    private var isDeepThinking: Bool { deepThinkingOverride ?? defaultDeepThinking }

    /// Turn-based specialist mode (non-live, non-O5, model supports `.turnBasedText`).
    /// O5-only idle and all active/connecting live sessions use the unified O5/live path.
    private var isTurnBasedMode: Bool {
        !store.isLiveNonEnded && store.selectedModel.family != .omniDuplex && store.capabilities.allows(.turnBasedText)
    }

    private var canUseLiveVoice: Bool {
        store.capabilities.engine.contains(.liveVoice) && store.capabilities.platformVerified.contains(.liveVoice)
    }

    /// A typed exchange shows no session status (it is not a call); only progress (starting, a running tool) is shown.
    @MainActor
    static func showsPrimaryStatusBadge(for store: DuplexSessionStore) -> Bool {
        store.isVoiceSession || store.hasPendingFirstRequest || store.isToolRunning
    }

    @MainActor
    static func showsStatusStrip(for store: DuplexSessionStore) -> Bool {
        showsPrimaryStatusBadge(for: store) || !CompanionHUDView.activeCaptureChannels(for: store).isEmpty
    }

    private var showsLiveStatusStrip: Bool {
        Self.showsStatusStrip(for: store)
    }

    private var isLiveModelBusy: Bool { Self.isLiveModelBusy(store) }

    /// The listen mode belongs to a call, so during one it sits in the status strip; 持续倾听 always listens.
    private var showsListenModeInStrip: Bool {
        store.isVoiceSession && store.liveSessionKind == .focusedCall
    }

    @MainActor
    static func isLiveModelBusy(_ store: DuplexSessionStore) -> Bool {
        store.isLiveNonEnded && (
            store.turnState == .responding
                || store.turnState == .overlap
                || store.isWriting
                || store.isToolRunning
                || store.hasPendingFirstRequest
        )
    }

    private var listenModeBinding: Binding<String> {
        Binding(
            get: { store.live.usesPushToListen ? "pushToListen" : "freeTalk" },
            set: { mode in
                store.setPushToListen(mode == "pushToListen")
                liveListenMode?.wrappedValue = mode
            }
        )
    }

    private var editorHeight: CGFloat {
        let lines = max(1, min(5, store.draftText.split(separator: "\n", omittingEmptySubsequences: false).count))
        return CGFloat(lines) * 19 + 8
    }

    static func allowedAttachmentTypes(isTurnBasedMode: Bool, supportsDocumentAttachments: Bool) -> [UTType] {
        isTurnBasedMode && supportsDocumentAttachments ? [.image, .pdf] : [.image]
    }

    static func acceptsDroppedType(_ type: UTType, supportsDocumentAttachments: Bool) -> Bool {
        type.conforms(to: .image) || (supportsDocumentAttachments && type.conforms(to: .pdf))
    }

    static func showsContextReminderBanner(in store: DuplexSessionStore) -> Bool {
        store.isLiveNonEnded && store.lifecycle != .paused && store.live.needsContextReminder
    }

    private var allowsDocumentAttachments: Bool {
        isTurnBasedMode && store.supportsDocumentAttachments
    }

    private var placeholderText: String {
        if canLoadForSend { return LS("输入问题，回车载入模型并发送") }
        if !store.isModelLoaded { return LS("载入模型后即可对话，草稿会保留") }
        if store.lifecycle == .paused { return LS("继续后可输入…") }
        if store.isTemporary { return LS("临时对话，不会留下记录") }
        if pendingFrame != nil { return LS("补充说明（可选），回车发送") }
        // Voice is unavailable while another app records; say so where the user is about to type.
        if store.isYieldedForAudioContention, store.isLiveNonEnded || !isTurnBasedMode {
            return LS("麦克风被占用，可以先打字提问")
        }
        if store.isVoiceSession {
            if store.micOn { return LS("输入文字补充，或直接开口") }
            return store.live.usesPushToListen && store.liveSessionKind == .focusedCall
                ? LS("输入问题，或按住说话")
                : LS("已静音，可以打字，或取消静音后开口")
        }
        // A typed exchange reads like idle: no session to mention, just how to start talking.
        if store.isLiveNonEnded || !isTurnBasedMode {
            return LS("输入问题（纯文字回复），或点「通话」开口")
        }
        return allowsDocumentAttachments ? LS("输入问题，或拖入图片、PDF") : LS("输入问题，或拖入图片")
    }

    private var isEditorEnabled: Bool {
        !store.isGeneratingTurn && (!store.isLiveNonEnded || store.lifecycle != .paused)
    }

    private var hasDraftOrFrameContent: Bool {
        !store.draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || !store.draftAttachments.isEmpty
            || pendingFrame != nil
    }

    private var canPrepareLiveFrame: Bool {
        media.isCurrent
            && !frameSlot.isRunning
            && !isSubmitting
            && !store.isScreenLocked
            && !store.isAppLocked
            && store.capabilities.allows(.visionStillFrame)
            && (!store.isLiveNonEnded || store.lifecycle == .active)
    }

    private var canSend: Bool {
        guard loadSendID == nil, attachmentTask == nil, !frameSlot.isRunning, !isSubmitting, hasDraftOrFrameContent else { return false }
        if canLoadForSend { return true }
        if isTurnBasedMode {
            return store.isModelLoaded && store.canReloadOrStartModel && !store.isGeneratingTurn
        }
        guard store.canSubmitUnifiedComposer, !store.isLiveNonEnded || store.lifecycle != .paused else { return false }
        // Connecting accepts at most one queued `PendingFirstRequest`.
        if store.lifecycle == .connecting && store.hasPendingFirstRequest { return false }
        let hasText = !store.draftText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || !(quotedText?.wrappedValue?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        let hasImage = pendingFrame != nil || store.draftAttachments.contains(where: { $0.kind == .image && $0.asset != nil })
        if hasText && !store.capabilities.allows(.duplexTextInject) { return false }
        if hasImage && !store.capabilities.allows(.visionStillFrame) { return false }
        return hasText || hasImage
    }

    private var canStartCall: Bool {
        canRequestLive || (store.isLiveNonEnded && store.lifecycle == .active && !store.isYieldedForAudioContention
            && loadSendID == nil && attachmentTask == nil && !frameSlot.isRunning)
    }

    private var canRequestLive: Bool {
        loadSendID == nil && attachmentTask == nil
            && !frameSlot.isRunning
            && store.canReloadOrStartModel
            && !store.isGeneratingTurn
            && store.currentPressure != .critical
            && !store.isYieldedForAudioContention
            && (store.isModelLoaded || !store.capabilities.model.contains(.liveVoice))
    }

    private var transitionAnimation: Animation? {
        reduceMotion ? nil : .snappy(duration: 0.18)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if showsLiveStatusStrip {
                HStack(spacing: 8) {
                    ComposerLiveStatusStrip(store: store, showsWaveform: showsWaveform)
                    if showsListenModeInStrip {
                        listenModeMenu
                            .controlSize(.small)
                    }
                }
                .transition(.opacity)
            }

            if store.isLiveNonEnded, store.lifecycle == .paused {
                LivePauseBanner(store: store, compact: false) { onFailure($0) }
            } else if Self.showsContextReminderBanner(in: store) {
                Text(L("模型已忘记之前的对话，请重新说明。"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else if store.isLiveNonEnded, store.live.inputDelayed {
                Text(L("正在处理先前的语音，回复可能延迟。"))
                    .font(.caption)
                    .foregroundStyle(theme.amber)
            }

            if let quote = quotedText?.wrappedValue, !quote.isEmpty {
                quoteStrip(quote)
            }

            if pendingFrame != nil || !store.draftAttachments.isEmpty {
                ScrollView(.horizontal) {
                    HStack(spacing: 7) {
                        if let pendingFrame {
                            pendingFrameChip(pendingFrame)
                        }
                        ForEach(store.draftAttachments) { attachment in
                            draftCard(attachment)
                        }
                    }
                }
                .scrollIndicators(.hidden)
            }

            if store.hasPendingPairedStillFrame {
                stagedStillFrameStrip
            }

            if store.visionChannel.isSendingFrames {
                visionSharingChip
            }

            MultilineComposerEditor(
                text: $store.draftText,
                placeholder: placeholderText,
                isEnabled: isEditorEnabled,
                onSubmit: send,
                onPasteImage: handlePastedImage
            )
            .frame(height: editorHeight)

            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) {
                    leadingControls
                    Spacer(minLength: 8)
                    trailingControls(compactEnd: false)
                }
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 6) {
                        leadingControls
                        Spacer(minLength: 0)
                    }
                    HStack(spacing: 8) {
                        Spacer(minLength: 0)
                        trailingControls(compactEnd: true)
                    }
                }
            }
            .controlSize(.small)
        }
        .font(.callout)
        .foregroundStyle(theme.ink)
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        // macOS 26+ Liquid Glass rule: never overlay an outer hard cinnabar stroke border on glass;
        // L1 capture state is communicated cleanly via interior L1CapturePill + solid cinnabar End button.
        .glassEffect(.regular, in: .rect(cornerRadius: 18, style: .continuous))
        .overlay {
            if store.isTemporary {
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .strokeBorder(theme.amber.opacity(0.75), style: StrokeStyle(lineWidth: 1, dash: [6, 4]))
                    .allowsHitTesting(false)
            }
        }
        .animation(transitionAnimation, value: showsLiveStatusStrip)
        .animation(transitionAnimation, value: pendingFrame?.id)
        .background {
            WorkspaceImagePaste(composerHasFocus: false) { bytes in
                guard !isTurnBasedMode, canPrepareLiveFrame else { return false }
                stageFrame(bytes, name: LS("粘贴图片"))
                return true
            }
        }
        .fileImporter(
            isPresented: $showsAttachmentPicker,
            allowedContentTypes: Self.allowedAttachmentTypes(
                isTurnBasedMode: isTurnBasedMode,
                supportsDocumentAttachments: store.supportsDocumentAttachments
            ),
            allowsMultipleSelection: isTurnBasedMode
        ) { result in
            switch result {
            case .success(let urls): _ = handleDroppedOrPickedURLs(urls)
            case .failure(let error): onFailure(error.localizedDescription)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in handleDroppedOrPickedURLs(urls) }
        .onChange(of: store.draftText) { loadSendID = nil }
        .onChange(of: store.draftAttachments) { loadSendID = nil }
        .onChange(of: pendingFrame?.id) { loadSendID = nil }
        .onChange(of: quotedText?.wrappedValue) { loadSendID = nil }
        .onChange(of: store.activeLiveSessionUUID) { old, next in
            loadSendID = nil
            if old != nil {
                // A failed cold load can cross nil → session → nil before the send task catches.
                if next == nil && sendTaskEnteredColdStartSubmit { return }
                clearPendingFrame()
                cancelSendTask()
            } else if next != nil, !sendTaskEnteredColdStartSubmit {
                cancelSendTask()
            }
        }
        .onChange(of: store.lifecycle) { _, next in
            if next == .paused || next == .ended { frameSlot.cancel() }
        }
        .onChange(of: store.isScreenLocked) { _, locked in
            if locked { frameSlot.cancel(); loadSendID = nil }
        }
        .onChange(of: store.isAppLocked) { _, locked in
            if locked { frameSlot.cancel(); loadSendID = nil }
        }
        .onDisappear {
            loadSendID = nil
            attachmentTask?.cancel()
            frameSlot.cancel()
            cancelSendTask()
            pendingFrame = nil
        }
    }

    // MARK: - Controls

    @ViewBuilder
    private var leadingControls: some View {
        if isTurnBasedMode || store.capabilities.allows(.visionStillFrame) { attachMenuOrButton }

        if isTurnBasedMode {
            Button(L("深度思考")) {
                deepThinkingOverride = !isDeepThinking
            }
            .sidelampSecondaryPill(highlighted: isDeepThinking)
            .disabled(!store.isModelLoaded)
            .help(isDeepThinking ? LS("已开启深度思考（关闭后直接回答）") : LS("开启深度思考（回答更细致）"))
        }

        if store.isVoiceSession {
            liveVoiceControls
        } else if !store.isLiveNonEnded && !store.isModelLoaded {
            if loadSendID == nil && !store.timeline.isEmpty && !(canLoadForSend && hasDraftOrFrameContent) {
                loadModelControl
            }
        } else {
            // A typed exchange is not a call: it offers the same 「通话 ▾」 as idle, which keeps its context.
            if canUseLiveVoice {
                // The pill starts a call; the adjoining arrow presets how the call listens.
                let listenMode = RuntimeCopy.liveListenModeTitle(pushToTalk: store.live.usesPushToListen)
                SidelampPillMenu(
                    menuTitle: Text(L("倾听方式")),
                    menuHelp: Text(L("倾听方式：免提或按住说话")),
                    menuValue: Text(verbatim: listenMode)
                ) {
                    listenModePicker
                } label: {
                    Label(L("通话"), systemImage: "phone")
                        .help(store.isYieldedForAudioContention
                            ? LS("麦克风被占用：对方结束后才能开始通话，在这里打字不受影响")
                            : LS("开始语音通话（\(listenMode)）；点箭头选择免提或按住说话"))
                } primaryAction: {
                    startLiveVoice()
                }
                .disabled(!canStartCall)
            }
            if store.isLiveNonEnded {
                ComposerStopReplyButton(store: store, showsWhenIdle: false) {
                    run { try await store.interruptResponse() }
                }
            }
        }

        if attachmentTask != nil || frameSlot.isRunning || isSubmitting {
            ProgressView()
                .controlSize(.mini)
                .accessibilityLabel(L("正在处理"))
        }
    }

    @ViewBuilder
    private var attachMenuOrButton: some View {
        let captureScreen = store.capabilities.allows(.screenSharing) ? onCaptureHDScreenFrame : nil
        let captureCamera = store.capabilities.allows(.visionStillFrame) ? onCaptureCameraFrame : nil
        let chooseImage = store.capabilities.allows(.visionStillFrame) ? onChooseHDImageFrame : nil
        let hasLiveCaptureOptions = !isTurnBasedMode && (captureScreen != nil || captureCamera != nil || chooseImage != nil)
        let sharing = store.isLiveNonEnded ? visionSharing : nil

        if hasLiveCaptureOptions || sharing != nil {
            Menu {
                Section(L("附一张画面")) {
                    if let captureScreen {
                        Button(L("截取当前屏幕"), systemImage: "macwindow") {
                            acquireFrame { (try await captureScreen(), LS("屏幕截图.jpg")) }
                        }
                        .disabled(!canPrepareLiveFrame || !store.isToolChannelUserEnabled(.screen) || store.visionChannel.isSendingFrames)
                    }
                    if let captureCamera {
                        Button(L("拍摄一张照片"), systemImage: "camera") {
                            acquireFrame { (try await captureCamera(), LS("摄像头照片.jpg")) }
                        }
                        .disabled(!canPrepareLiveFrame || !store.isToolChannelUserEnabled(.camera) || store.visionChannel.isSendingFrames)
                    }
                    if let chooseImage {
                        Button(L("选取图片"), systemImage: "photo") {
                            acquireFrame(chooseImage)
                        }
                        .disabled(!canPrepareLiveFrame)
                    }
                }
                if let sharing {
                    continuousSharingSection(sharing)
                }
            } label: {
                Image(systemName: "plus")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(theme.ink)
                    .modifier(CircleChrome(stroke: theme.line.opacity(0.8), lineWidth: 1 / max(displayScale, 1)))
                    .contentShape(.circle)
            }
            .menuStyle(.button)
            .buttonStyle(.plain)
            .menuIndicator(.hidden)
            .fixedSize()
            .disabled(!canPrepareLiveFrame && !(sharing != nil && store.canShareVision))
            .help(sharing == nil ? LS("截屏、拍照或选取图片，确认后随消息发送") : LS("附一张画面，或在通话中持续共享摄像头、窗口或显示器"))
            .accessibilityLabel(L("添加画面或图片"))
        } else {
            Button { showsAttachmentPicker = true } label: {
                Image(systemName: "plus")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(theme.ink)
                    .modifier(CircleChrome(stroke: theme.line.opacity(0.8), lineWidth: 1 / max(displayScale, 1)))
                    .contentShape(.circle)
            }
            .buttonStyle(.plain)
            .disabled(attachmentTask != nil || store.isGeneratingTurn || (!isTurnBasedMode && !canPrepareLiveFrame))
            .help(allowsDocumentAttachments ? LS("添加图片或 PDF") : LS("选取图片"))
            .accessibilityLabel(L("添加附件"))
        }
    }

    @ViewBuilder
    private func continuousSharingSection(_ sharing: ContinuousVisionSharing) -> some View {
        let cameraAllowed = store.canShareVision && store.isToolChannelEnabled(.camera)
            && store.capabilities.allows(.visionStillFrame) && !store.isCameraBorrowedByTool
            && store.visionChannel != .camera
        let screenAllowed = store.canShareVision && store.isToolChannelEnabled(.screen)
            && store.capabilities.allows(.screenSharing)
        Section(store.live.usesPushToListen ? L("持续共享（按住说话时才送出画面）") : L("持续共享（仅在开麦时，关麦即停止）")) {
            Button(L("共享摄像头画面"), systemImage: "video", action: sharing.shareCamera)
                .disabled(!cameraAllowed)
            Button(L("共享窗口或显示器…"), systemImage: "rectangle.on.rectangle", action: sharing.chooseScreen)
                .disabled(!screenAllowed)
            if store.visionChannel.isSendingFrames {
                Button(L("停止共享"), systemImage: "stop.circle", action: store.stopVisionSharing)
            }
            if !store.isToolChannelUserEnabled(.camera) || !store.isToolChannelUserEnabled(.screen) {
                Text(L("可在「隐私与权限」中开启已关闭的通道。"))
            }
        }
    }

    /// Neutral, not cinnabar: the `L1` capture pill in the status strip already marks the screen/camera channel.
    private var visionSharingChip: some View {
        let isCamera = store.visionChannel == .camera
        let source = visionSharing?.sourceName() ?? (isCamera ? LS("摄像头") : LS("屏幕"))
        return HStack(spacing: 6) {
            Image(systemName: isCamera ? "video" : "rectangle.on.rectangle")
                .font(.caption)
                .foregroundStyle(theme.ink2)
            Text(LS("正在共享：\(source)"))
                .font(.caption)
                .foregroundStyle(theme.ink2)
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer(minLength: 8)
            Button(L("停止共享"), action: store.stopVisionSharing)
                .sidelampTextAction(theme.ink)
                .font(.caption)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(.fill.quaternary, in: .rect(cornerRadius: 8, style: .continuous))
        .accessibilityElement(children: .combine)
    }

    /// Controls of a running call or 持续倾听 (a typed exchange never gets here). The listen mode sits in the status strip.
    @ViewBuilder
    private var liveVoiceControls: some View {
        if store.live.usesPushToListen && store.liveSessionKind == .focusedCall {
            if store.forceListen {
                letMeFinishButton
            }
            PushToListenButton(store: store, onFailure: onFailure)
        } else {
            Button {
                store.setMicMuted(store.micOn)
            } label: {
                Label(store.micOn ? LS("静音") : LS("取消静音"), systemImage: store.micOn ? "mic" : "mic.slash.fill")
                    .labelStyle(.iconOnly)
                    .foregroundStyle(store.micOn ? theme.ink : theme.amber)
            }
            .sidelampSecondaryPill()
            .disabled(store.lifecycle != .active)
            .help(store.micOn ? LS("静音麦克风（不结束通话，已开口的回答会说完）") : LS("取消静音"))

            // 持续倾听 answers only when called, so 「等我说完」 belongs to calls.
            if store.liveSessionKind == .focusedCall && (store.micOn || store.forceListen) {
                letMeFinishButton
            }
        }

        ComposerStopReplyButton(store: store, showsWhenIdle: true) {
            run { try await store.interruptResponse() }
        }
    }

    /// Fixed label so the row does not jump; the highlighted pill carries the state.
    private var letMeFinishButton: some View {
        Button(L("等我说完")) {
            run { try await store.setForceListen(!store.forceListen) }
        }
        .sidelampSecondaryPill(highlighted: store.forceListen)
        .accessibilityValue(store.forceListen ? LS("已开启") : "")
        .help(store.forceListen ? LS("说完前它不会开口；再点一次恢复") : LS("让它先等你说完再回应"))
        .disabled(store.lifecycle != .active)
    }

    private var listenModePicker: some View {
        Picker(L("倾听方式"), selection: listenModeBinding) {
            Text(RuntimeCopy.liveListenModeTitle(pushToTalk: false)).tag("freeTalk")
            Text(RuntimeCopy.liveListenModeTitle(pushToTalk: true)).tag("pushToListen")
        }
        .pickerStyle(.inline)
    }

    /// Shows the current mode on its face; the menu switches between 免提 and 按住说话.
    private var listenModeMenu: some View {
        SidelampPillMenu {
            listenModePicker
        } label: {
            Text(RuntimeCopy.liveListenModeTitle(pushToTalk: store.live.usesPushToListen))
        }
        .disabled(store.lifecycle != .active || store.pushToTalk.isActive || store.live.isInterrupting)
        .accessibilityLabel(L("倾听方式"))
        .accessibilityValue(RuntimeCopy.liveListenModeTitle(pushToTalk: store.live.usesPushToListen))
        .help(L("倾听方式：免提或按住说话"))
    }

    @ViewBuilder
    private var loadModelControl: some View {
        if let folder = savedModelFolderName, let loadSaved = onLoadSavedModel {
            Button(L("载入模型（\(folder)）"), action: loadSaved)
                .sidelampProminentPill()
                .disabled(!store.canReloadOrStartModel)
            if let importDirectory = acquisition.importDirectory {
                Button(L("更换目录"), action: importDirectory)
                    .sidelampSecondaryPill()
                    .disabled(!store.canReloadOrStartModel)
            }
        } else {
            acquisition.primaryButton()
                .sidelampProminentPill()
                .disabled(!store.canReloadOrStartModel)
        }
    }

    @ViewBuilder
    private func trailingControls(compactEnd: Bool) -> some View {
        HStack(spacing: 6) {
            if showsContextRing {
                ComposerContextRing(store: store)
            }

            primarySendOrStopButton

            // 「结束通话」 sits apart from mute (left group). A typed exchange is not a call and has none (it ends by
            // itself), and 持续倾听 is closed from its own switch. Pauses come only from the system, with 「继续」.
            if store.isVoiceSession && store.liveSessionKind == .focusedCall {
                Divider()
                    .frame(height: 16)
                    .padding(.horizontal, 2)

                Button(compactEnd ? L("结束") : L("结束通话")) {
                    Task { await store.endLiveSession() }
                }
                .sidelampEndPill()
                .help(L("结束通话并封存录音（模型保留在内存中，不同于静音）"))
                .accessibilityLabel(L("结束通话"))
            }
        }
    }

    @ViewBuilder
    private var primarySendOrStopButton: some View {
        if store.isGeneratingTurn {
            Button {
                Task { await store.cancelTurnGeneration() }
            } label: {
                // Stopping is a pause, not an error or capture: neutral ink, never cinnabar.
                Image(systemName: "stop.fill")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(theme.surface)
                    .frame(width: 26, height: 26)
                    .background(theme.ink, in: .circle)
            }
            .buttonStyle(.plain)
            .help(L("停止生成"))
            .accessibilityLabel(L("停止生成"))
        } else if loadSendID != nil {
            Button(L("取消发送")) { loadSendID = nil }
                .sidelampSecondaryPill()
                .help(L("继续载入模型，保留草稿但不发送"))
        } else if canLoadForSend && hasDraftOrFrameContent {
            Button(L("载入并发送"), action: send)
                .sidelampProminentPill()
                .disabled(!canSend)
                .help(L("载入本机模型后发送，不开启麦克风"))
        } else {
            Button(action: send) {
                Image(systemName: "arrow.up")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(hasDraftOrFrameContent ? Color.white : theme.ink3)
                    .frame(width: 26, height: 26)
                    .background(
                        hasDraftOrFrameContent
                            ? (canSend ? theme.jadeFill : theme.jadeFill.opacity(0.42))
                            : Color.primary.opacity(0.06),
                        in: .circle
                    )
                    .contentShape(.circle)
            }
            .buttonStyle(.plain)
            .disabled(!canSend)
            .animation(transitionAnimation, value: hasDraftOrFrameContent)
            .help(sendHelp)
            .accessibilityLabel(L("发送"))
        }
    }

    private var sendHelp: String {
        if !hasDraftOrFrameContent { return LS("输入内容后发送（↩）") }
        if !store.isModelLoaded { return LS("请先载入模型") }
        if store.isLiveNonEnded && store.lifecycle == .paused { return LS("请先点击继续恢复会话") }
        if isLiveModelBusy { return LS("发送并打断当前回应（↩）") }
        return LS("发送（↩）")
    }

    // MARK: - Attachment & Quote Strips

    private func quoteStrip(_ quote: String) -> some View {
        HStack(spacing: 8) {
            Rectangle().fill(theme.jade).frame(width: 2, height: 14)
            Text(L("引用追问：\(quote)"))
                .font(.caption)
                .foregroundStyle(theme.ink2)
                .lineLimit(1)
            Spacer(minLength: 4)
            Button { quotedText?.wrappedValue = nil } label: {
                Image(systemName: "xmark").font(.caption2)
            }
            .buttonStyle(.plain)
            .foregroundStyle(theme.ink3)
            .accessibilityLabel(L("清除引用"))
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 5)
        .background(theme.sunken, in: .rect(cornerRadius: 8, style: .continuous))
    }

    private func pendingFrameChip(_ frame: PendingFrame) -> some View {
        HStack(spacing: 6) {
            Image(nsImage: frame.preview)
                .resizable()
                .scaledToFill()
                .frame(width: 44, height: 34)
                .clipShape(.rect(cornerRadius: 6, style: .continuous))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 1) {
                Text(frame.name)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(theme.ink)
                    .lineLimit(1)
                    .frame(maxWidth: 140, alignment: .leading)
                Text(L("待发预览 · 发送后交给模型"))
                    .font(.caption2)
                    .foregroundStyle(theme.ink3)
                    .lineLimit(1)
            }
            Button(L("取消待发图片"), systemImage: "xmark") { pendingFrame = nil }
                .sidelampIconButton()
                .controlSize(.small)
                .disabled(frameSlot.isRunning || isSubmitting)
        }
        .padding(4)
        .background(theme.sunken, in: .rect(cornerRadius: 8, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(theme.line, lineWidth: 1 / max(displayScale, 1))
                .allowsHitTesting(false)
        }
    }

    private var stagedStillFrameStrip: some View {
        HStack(spacing: 8) {
            Image(systemName: "photo.badge.checkmark")
                .foregroundStyle(theme.jade)
            Text(
                store.live.usesPushToListen
                    ? L("画面已暂存，按住说话时将随语音发送")
                    : (store.micOn ? L("画面已暂存，将随下一秒语音发送") : L("画面已暂存，取消静音说话后将随语音发送"))
            )
            .font(.caption)
            .foregroundStyle(theme.ink2)
            Spacer(minLength: 4)
            Button(L("取消暂存画面"), systemImage: "xmark") {
                store.cancelPendingStillFrame()
            }
            .sidelampIconButton()
            .controlSize(.small)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .sidelampCard()
    }

    private func draftCard(_ attachment: TurnAttachment) -> some View {
        HStack(spacing: 6) {
            if attachment.kind == .image, let asset = attachment.asset {
                Button { showImage(asset) } label: {
                    WorkspaceThumbnail(asset: asset, media: media, width: 44, height: 34)
                }
                .buttonStyle(.plain)
                .accessibilityHint(L("发出前预览原图"))
                Text(attachment.filename)
                    .font(.caption)
                    .foregroundStyle(theme.ink2)
                    .lineLimit(1)
                    .frame(maxWidth: 110, alignment: .leading)
            } else {
                WorkspaceDocumentCard(attachment: attachment)
            }
            Button(L("移除 \(attachment.filename)"), systemImage: "xmark") {
                removeAttachment(attachment)
            }
            .sidelampIconButton()
            .controlSize(.small)
            .disabled(store.isGeneratingTurn || isSubmitting)
        }
        .padding(4)
        .background(theme.sunken, in: .rect(cornerRadius: 8, style: .continuous))
    }

    // MARK: - Actions

    private var canLoadForSend: Bool {
        guard store.bundleState == .unloaded, store.selectedModel.id == ModelCatalog.omni5.id,
              store.canReloadOrStartModel, !store.isGeneratingTurn, !store.isScreenLocked, !store.isAppLocked,
              directories.load != nil, savedModelFolderName != nil else { return false }
        return store.draftAttachments.isEmpty || (store.draftAttachments.count == 1 && pendingFrame == nil
            && store.draftAttachments.first?.kind == .image && store.draftAttachments.first?.asset != nil)
    }

    // Loading is shared by the app; only the intent to send belongs to this composer.
    // Never clear or re-read a different draft into a delayed request.
    private func loadAndSend() {
        let profile = store.selectedModel
        guard let load = directories.load, let source = directories.readFiles()[profile.id],
              case .remembered = source else {
            onFailure(LS("模型目录已变更，请重新选择。"))
            return
        }
        let token = UUID()
        let draft = store.draftText, quote = quotedText?.wrappedValue
        let attachments = store.draftAttachments, frameID = pendingFrame?.id
        loadSendID = token
        onFailure(nil)
        Task { @MainActor in
            guard loadSendID == token, media.isCurrent, canLoadForSend else {
                if loadSendID == token { loadSendID = nil }
                return
            }
            let error = await load(profile, source)
            guard loadSendID == token else { return }
            loadSendID = nil
            guard media.isCurrent, !store.isLiveNonEnded, !store.isScreenLocked, !store.isAppLocked,
                  store.selectedModel.id == profile.id, store.draftText == draft,
                  store.draftAttachments == attachments, pendingFrame?.id == frameID,
                  quotedText?.wrappedValue == quote else { return }
            if let error { onFailure(error); return }
            guard directories.readFiles()[profile.id] == source, store.canStartColdTextSession, canSend else {
                onFailure(LS("未发送，草稿已保留。请检查模型和会话状态。"))
                return
            }
            send()
        }
    }

    private func send() {
        guard canSend else { return }
        if canLoadForSend { loadAndSend(); return }
        let rawDraft = store.draftText
        let trimmedDraft = rawDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        let activeQuote = quotedText?.wrappedValue
        let composedText: String
        if let quote = activeQuote?.trimmingCharacters(in: .whitespacesAndNewlines), !quote.isEmpty {
            let block = quote.split(separator: "\n", omittingEmptySubsequences: false)
                .map { "> \($0)" }
                .joined(separator: "\n")
            composedText = trimmedDraft.isEmpty ? block : "\(block)\n\n\(trimmedDraft)"
        } else {
            composedText = trimmedDraft
        }

        if isTurnBasedMode {
            if activeQuote != nil {
                store.draftText = composedText
                quotedText?.wrappedValue = nil
            }
            let deepThinking = isDeepThinking
            run { try await store.sendDraftMessage(deepThinking: deepThinking) }
            return
        }

        let frameToSend = pendingFrame
        let firstDraftImage = frameToSend == nil
            ? store.draftAttachments.first(where: { $0.kind == .image && $0.asset != nil })
            : nil

        let sendMedia = media.bound(toLiveSession: store.activeLiveSessionUUID)
        let framePayload = frameToSend.map { PendingFramePayload(bytes: $0.bytes, name: $0.name) }
        isSubmitting = true
        sendTaskEnteredColdStartSubmit = false
        onFailure(nil)
        store.draftText = ""
        quotedText?.wrappedValue = nil
        pendingFrame = nil

        sendSlot.begin { token in
            Task {
                defer {
                    if sendSlot.token == token {
                        isSubmitting = false
                        sendTaskEnteredColdStartSubmit = false
                    }
                    sendSlot.finish(token)
                }
                let note = composedText.isEmpty ? nil : composedText
                do {
                    _ = try await Self.performUnifiedSend(
                        note: note,
                        frame: framePayload,
                        firstDraftImage: firstDraftImage,
                        store: store,
                        sendMedia: sendMedia,
                        onWillSubmit: {
                            if sendSlot.token == token, sendMedia.liveSessionBinding == .exact(nil) {
                                sendTaskEnteredColdStartSubmit = true
                            }
                        }
                    )
                } catch is CancellationError {
                    restoreDraftIfEmpty(
                        rawDraft,
                        quote: activeQuote,
                        frame: frameToSend,
                        sendMedia: sendMedia,
                        tokenMatches: sendSlot.token == token
                    )
                } catch {
                    let stillOwnsSend = sendSlot.token == token
                    restoreDraftIfEmpty(
                        rawDraft,
                        quote: activeQuote,
                        frame: frameToSend,
                        sendMedia: sendMedia,
                        tokenMatches: stillOwnsSend
                    )
                    if stillOwnsSend, sendMedia.isCurrent, store.capabilityGapPrompt == nil {
                        onFailure(error.localizedDescription)
                    }
                }
            }
        }
    }

    /// Executes the async unified O5/live send bound to `sendMedia`'s conversation and live session (`M6`).
    /// Returns `false` without delivering when the conversation or live session changed mid-flight.
    @MainActor
    @discardableResult
    static func performUnifiedSend(
        note: String?,
        frame: PendingFramePayload?,
        firstDraftImage: TurnAttachment?,
        store: DuplexSessionStore,
        sendMedia: WorkspaceMediaAccess,
        onWillSubmit: (() -> Void)? = nil
    ) async throws -> Bool {
        try Task.checkCancellation()
        guard sendMedia.isCurrent else { return false }
        if let frame {
            let jpeg = try await encodeLiveJPEG(
                from: frame.bytes,
                prepareLiveJPEG: sendMedia.bridge.prepareLiveJPEG
            )
            try Task.checkCancellation()
            guard sendMedia.isCurrent else { return false }
            _ = try await deliverPendingFrame(
                bytes: frame.bytes,
                jpeg: jpeg,
                filename: frame.name,
                note: note,
                store: store,
                media: sendMedia,
                onWillSubmit: onWillSubmit
            )
            return true
        }

        var jpeg: Data?
        var assetRef: MediaAssetRef?
        if let attachment = firstDraftImage, let asset = attachment.asset {
            guard let bytes = try await sendMedia.load(asset, thumbnail: false) else {
                throw AttachmentFailure.attachmentLoadFailed
            }
            try Task.checkCancellation()
            guard sendMedia.isCurrent else { return false }
            jpeg = try await encodeLiveJPEG(
                from: bytes,
                prepareLiveJPEG: sendMedia.bridge.prepareLiveJPEG
            )
            assetRef = asset
        }
        try Task.checkCancellation()
        guard sendMedia.isCurrent else { return false }
        onWillSubmit?()
        try await store.submitUnifiedMessage(
            text: note,
            imageJPEG: jpeg,
            snapshotAsset: assetRef
        )
        if let attachment = firstDraftImage, sendMedia.isSameConversation {
            store.draftAttachments.removeAll { $0.id == attachment.id }
        }
        return true
    }

    /// Archives/prepares a pending live image frame so `.userNote` retains its thumbnail and lightbox asset,
    /// returning any newly created `MediaAssetRef` only when the caller owns cleanup on failure.
    /// - Active live with `media.bridge.sendLiveFrame`: delegates archiving, delivery, cleanup, and atomic
    ///   preempting PTT muted image-only advance (`M2`) to the host (falling back to the preempting
    ///   `advancePendingMutedVisionFrame()` only if a custom bridge still leaves `hasPendingPairedStillFrame`).
    /// - Temporary chats (`I5`): prepares strictly in memory via `prepareTemporaryImage`.
    /// - Idle O5 cold-start (ordinary): archives via `media.bridge.archive` before `submitUnifiedMessage`
    ///   Connecting sessions use the same archive path, pinned to their conversation and session.
    @MainActor
    @discardableResult
    static func deliverPendingFrame(
        bytes: Data,
        jpeg: Data,
        filename: String,
        note: String?,
        store: DuplexSessionStore,
        media: WorkspaceMediaAccess,
        onWillSubmit: (() -> Void)? = nil
    ) async throws -> MediaAssetRef? {
        try Task.checkCancellation()
        guard media.isCurrent else { throw CancellationError() }
        let cleanNote = note.flatMap {
            let trimmed = $0.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : trimmed
        }
        let source = WorkspaceAttachmentSource.image(bytes, filename: filename)
        if store.lifecycle == .active,
           let sendLive = media.bridge.sendLiveFrame,
           let session = store.activeLiveSessionUUID {
            let shouldAdvancePTT = store.live.usesPushToListen && !store.micOn && cleanNote == nil
            try await sendLive(jpeg, source, cleanNote, media.scope.conversationID, session)
            if shouldAdvancePTT && store.hasPendingPairedStillFrame {
                try Task.checkCancellation()
                guard media.isCurrent else { throw CancellationError() }
                try await store.advancePendingMutedVisionFrame()
            }
            return nil
        }

        let createdAsset: MediaAssetRef?
        if media.scope.isTemporary {
            if let prepareTemp = media.bridge.prepareTemporaryImage {
                let prepared = try await prepareTemp(source)
                try Task.checkCancellation()
                guard media.isCurrent else { throw CancellationError() }
                guard prepared.asset.storedFilename == nil, prepared.asset.thumbnailFilename == nil else {
                    throw AttachmentFailure.mediaUnavailable
                }
                store.temporaryMedia[prepared.asset.id] = prepared.data
                createdAsset = prepared.asset
            } else {
                createdAsset = nil
            }
        } else if (!store.isLiveNonEnded || store.lifecycle == .connecting) && media.canArchive {
            let archived = try await media.bridge.archive?(media.scope.conversationID, source)
            if let archived { try await media.discardIfStale(archived) }
            createdAsset = archived
        } else {
            createdAsset = nil
        }

        do {
            try Task.checkCancellation()
            guard media.isCurrent else { throw CancellationError() }
            onWillSubmit?()
            try await store.submitUnifiedMessage(
                text: cleanNote,
                imageJPEG: jpeg,
                snapshotAsset: createdAsset
            )
            return createdAsset
        } catch {
            if let createdAsset,
               !store.conversation.containsLiveSnapshot(conversationID: media.scope.conversationID, assetID: createdAsset.id) {
                try? await media.remove(createdAsset)
            }
            throw error
        }
    }

    @MainActor
    static func restoreDraftTextIfEmpty(
        _ draft: String,
        in store: DuplexSessionStore,
        sendMedia: WorkspaceMediaAccess,
        tokenMatches: Bool
    ) -> Bool {
        guard tokenMatches, sendMedia.isCurrent else { return false }
        if store.draftText.isEmpty { store.draftText = draft }
        return true
    }

    private func restoreDraftIfEmpty(
        _ draft: String,
        quote: String?,
        frame: PendingFrame?,
        sendMedia: WorkspaceMediaAccess,
        tokenMatches: Bool
    ) {
        guard Self.restoreDraftTextIfEmpty(draft, in: store, sendMedia: sendMedia, tokenMatches: tokenMatches) else {
            return
        }
        if quotedText?.wrappedValue == nil, let quote { quotedText?.wrappedValue = quote }
        if pendingFrame == nil, let frame { pendingFrame = frame }
    }

    private func cancelSendTask() {
        sendSlot.cancel()
        isSubmitting = false
        sendTaskEnteredColdStartSubmit = false
    }

    static let maxLiveImageDimension = LiveImageBounds.maxDimension
    static let maxLiveImagePixels = LiveImageBounds.maxPixels
    static let maxLiveJPEGBytes = LiveImageBounds.maxBytes
    static let maxSourceImageBytes = 64 * 1024 * 1024

    enum ImageInspection: Equatable {
        case valid(isJPEG: Bool, width: Int, height: Int)
        case invalid

        var isWithinLiveBounds: Bool {
            guard case .valid(_, let width, let height) = self else { return false }
            return LiveImageBounds.isWithinBounds(width: width, height: height)
        }
    }

    static func inspectImage(_ bytes: Data) -> (source: CGImageSource, inspection: ImageInspection)? {
        guard bytes.count <= maxSourceImageBytes,
              let source = CGImageSourceCreateWithData(bytes as CFData, nil),
              let type = CGImageSourceGetType(source),
              UTType(type as String)?.conforms(to: .image) == true else {
            return nil
        }
        let options = [kCGImageSourceShouldCache: false] as CFDictionary
        guard let props = CGImageSourceCopyPropertiesAtIndex(source, 0, options) as? [CFString: Any],
              let width = (props[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
              let height = (props[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue,
              width > 0, height > 0 else {
            return (source, .invalid)
        }
        let isJPEG = type == UTType.jpeg.identifier as CFString
        return (source, .valid(isJPEG: isJPEG, width: width, height: height))
    }

    /// Validates image container type and pixel dimensions via ImageIO (`M12`) rather than magic bytes or byte size alone.
    /// Oversized or non-JPEG inputs are delegated to `prepareLiveJPEG` (and the output is re-validated) or rejected.
    @MainActor
    static func encodeLiveJPEG(
        from bytes: Data,
        prepareLiveJPEG: (@MainActor (Data) async throws -> Data)?
    ) async throws -> Data {
        guard let (_, inspection) = inspectImage(bytes),
              case .valid(let isJPEG, _, _) = inspection else {
            throw AttachmentFailure.invalidImage
        }
        if isJPEG, bytes.count <= maxLiveJPEGBytes, inspection.isWithinLiveBounds {
            return bytes
        }
        if let prepare = prepareLiveJPEG {
            let prepared = try await prepare(bytes)
            try Task.checkCancellation()
            guard let (_, outInspection) = inspectImage(prepared),
                  case .valid(let outIsJPEG, _, _) = outInspection,
                  outIsJPEG else {
                throw AttachmentFailure.invalidImage
            }
            guard prepared.count <= maxLiveJPEGBytes, outInspection.isWithinLiveBounds else {
                throw AttachmentFailure.imageTooLarge
            }
            return prepared
        }
        throw inspection.isWithinLiveBounds ? AttachmentFailure.livePreparationUnavailable : AttachmentFailure.imageTooLarge
    }

    private func startLiveVoice() {
        run { try await store.startVoiceCall() }
    }

    private func handlePastedImage(_ bytes: Data) {
        if isTurnBasedMode {
            _ = attachTurnBased([.image(bytes, filename: LS("粘贴图片"))])
        } else if canPrepareLiveFrame {
            stageFrame(bytes, name: LS("粘贴图片"))
        }
    }

    @discardableResult
    private func handleDroppedOrPickedURLs(_ urls: [URL]) -> Bool {
        guard !urls.isEmpty else { return false }
        if isTurnBasedMode {
            return attachTurnBased(urls.map(WorkspaceAttachmentSource.file))
        }
        guard canPrepareLiveFrame, let url = urls.first else { return false }
        let taskMedia = media.bound(toLiveSession: store.activeLiveSessionUUID)
        frameSlot.begin { token in
            run(media: taskMedia, onFinish: { frameSlot.finish(token) }) {
                let (bytes, name) = try await loadImageFile(url)
                try Task.checkCancellation()
                guard taskMedia.isCurrent, !store.isAppLocked, !store.isScreenLocked else { throw CancellationError() }
                stageFrame(bytes, name: name)
            }
        }
        return true
    }

    private func loadImageFile(_ url: URL) async throws -> (Data, String) {
        guard url.isFileURL else { throw AttachmentFailure.invalidImage }
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let values = try url.resourceValues(forKeys: [.contentTypeKey, .fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey])
        guard values.isRegularFile == true, values.isSymbolicLink != true,
              let size = values.fileSize, size > 0, size <= 64 * 1024 * 1024,
              let type = values.contentType, type.conforms(to: .image) else {
            throw AttachmentFailure.invalidImage
        }
        let data = try Data(contentsOf: url)
        return (data, url.lastPathComponent)
    }

    private func stageFrame(_ bytes: Data, name: String) {
        guard let (source, inspection) = Self.inspectImage(bytes),
              case .valid = inspection else {
            onFailure(LS("无法预览此图片，请选择常规图片文件。"))
            return
        }
        if !inspection.isWithinLiveBounds && media.bridge.prepareLiveJPEG == nil {
            onFailure(AttachmentFailure.imageTooLarge.localizedDescription)
            return
        }
        // Decode only a bounded thumbnail on @MainActor so oversized JPEGs do not expand full-resolution here.
        let thumbOptions = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 320
        ] as CFDictionary
        let preview: NSImage
        if let cgThumb = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbOptions) {
            preview = NSImage(cgImage: cgThumb, size: NSSize(width: cgThumb.width, height: cgThumb.height))
        } else if inspection.isWithinLiveBounds, let fallback = NSImage(data: bytes) {
            preview = fallback
        } else {
            onFailure(LS("无法预览此图片，请选择常规图片文件。"))
            return
        }
        onFailure(nil)
        pendingFrame = PendingFrame(bytes: bytes, name: name, preview: preview)
    }

    private func acquireFrame(_ acquire: @escaping () async throws -> (Data, String)) {
        guard canPrepareLiveFrame else { return }
        let taskMedia = media.bound(toLiveSession: store.activeLiveSessionUUID)
        frameSlot.begin { token in
            run(media: taskMedia, onFinish: { frameSlot.finish(token) }) {
                let (bytes, name) = try await acquire()
                try Task.checkCancellation()
                guard taskMedia.isCurrent, !store.isAppLocked, !store.isScreenLocked else { throw CancellationError() }
                stageFrame(bytes, name: name.isEmpty ? LS("高清图片.jpg") : name)
            }
        }
    }

    private func clearPendingFrame() {
        frameSlot.cancel()
        pendingFrame = nil
    }

    @discardableResult
    private func run(
        media targetMedia: WorkspaceMediaAccess? = nil,
        onFinish: (@MainActor () -> Void)? = nil,
        _ operation: @escaping @MainActor () async throws -> Void
    ) -> Task<Void, Never> {
        let checkMedia = targetMedia ?? media
        onFailure(nil)
        return Task {
            defer { onFinish?() }
            guard checkMedia.isCurrent else { return }
            do { try await operation() } catch is CancellationError {} catch {
                if checkMedia.isCurrent, store.capabilityGapPrompt == nil { onFailure(error.localizedDescription) }
            }
        }
    }

    @discardableResult
    private func attachTurnBased(_ inputs: [WorkspaceAttachmentSource]) -> Bool {
        guard !inputs.isEmpty, media.isCurrent, attachmentTask == nil, !store.isGeneratingTurn else { return false }
        onFailure(nil)
        attachmentTask = Task {
            defer { attachmentTask = nil }
            for input in inputs {
                guard !Task.isCancelled, media.isCurrent, !store.isLiveNonEnded else { return }
                do {
                    let attachment = try await makeAttachment(input)
                    if let asset = attachment.asset { try await media.discardIfStale(asset) }
                    try Task.checkCancellation()
                    guard media.isCurrent else { return }
                    store.attachDraftItemOrPrompt(attachment)
                } catch is CancellationError { return } catch {
                    if media.isCurrent { onFailure(error.localizedDescription) }
                }
            }
        }
        return true
    }

    private func makeAttachment(_ input: WorkspaceAttachmentSource) async throws -> TurnAttachment {
        switch input {
        case .image(_, let filename):
            guard let asset = try await prepare(input, kind: .image) else { throw AttachmentFailure.mediaUnavailable }
            return .init(filename: filename, kind: .image, byteCount: asset.byteCount, asset: asset)
        case .file(let url):
            guard url.isFileURL else { throw AttachmentFailure.invalidFile }
            let scoped = url.startAccessingSecurityScopedResource()
            defer { if scoped { url.stopAccessingSecurityScopedResource() } }
            let values = try url.resourceValues(forKeys: [.contentTypeKey, .fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey])
            guard values.isRegularFile == true, values.isSymbolicLink != true, let type = values.contentType,
                  let bytes = values.fileSize, bytes >= 0,
                  Self.acceptsDroppedType(type, supportsDocumentAttachments: store.supportsDocumentAttachments) else {
                throw store.supportsDocumentAttachments ? AttachmentFailure.invalidFile : AttachmentFailure.invalidImage
            }
            let kind: TurnAttachment.Kind = type.conforms(to: .image) ? .image : .document
            let asset = try await prepare(input, kind: kind)
            return .init(filename: url.lastPathComponent, kind: kind, byteCount: asset?.byteCount ?? UInt64(bytes), asset: asset)
        }
    }

    private func prepare(_ input: WorkspaceAttachmentSource, kind: TurnAttachment.Kind) async throws -> MediaAssetRef? {
        if media.scope.isTemporary {
            guard kind == .image, let prepare = media.bridge.prepareTemporaryImage else { return nil }
            let prepared = try await prepare(input)
            try Task.checkCancellation()
            guard media.isCurrent else { throw CancellationError() }
            guard prepared.asset.storedFilename == nil, prepared.asset.thumbnailFilename == nil else {
                throw AttachmentFailure.mediaUnavailable
            }
            store.temporaryMedia[prepared.asset.id] = prepared.data
            return prepared.asset
        }
        guard media.canArchive else { return nil }
        return try await media.bridge.archive?(media.scope.conversationID, input)
    }

    private func removeAttachment(_ attachment: TurnAttachment) {
        guard media.isCurrent else { return }
        store.draftAttachments.removeAll { $0.id == attachment.id }
        if store.capabilityGapPrompt?.pendingAttachment?.id == attachment.id { store.dismissCapabilityGapPrompt() }
        guard let asset = attachment.asset else { return }
        Task {
            do { try await media.remove(asset) }
            catch { if media.isCurrent { onFailure(error.localizedDescription) } }
        }
    }

    enum AttachmentFailure: LocalizedError, Equatable {
        case invalidFile, invalidImage, imageTooLarge, attachmentLoadFailed, mediaUnavailable, livePreparationUnavailable
        var errorDescription: String? {
            switch self {
            case .invalidFile: LS("请选择常规图片或 PDF 文件。")
            case .invalidImage: LS("请选择常规图片文件。")
            case .imageTooLarge: LS("图片尺寸过大（需不超过 8192×8192 且总像素不超过 1600 万），请缩小后重试。")
            case .attachmentLoadFailed: LS("无法读取附件图片，已保留草稿，请重试或重新添加。")
            case .mediaUnavailable: LS("当前未接入图片处理，无法粘贴图片。")
            case .livePreparationUnavailable: LS("暂时无法直接转换剪贴板图片，请改用「选取图片」。")
            }
        }
    }
}

private struct CircleChrome: ViewModifier {
    let stroke: Color
    let lineWidth: CGFloat

    func body(content: Content) -> some View {
        content
            .frame(width: 24, height: 24)
            .background(Color.primary.opacity(0.06), in: .circle)
            .overlay { Circle().strokeBorder(stroke, lineWidth: lineWidth).allowsHitTesting(false) }
    }
}

// Leaves of the composer that follow per-unit state (turn state, KV usage), so the editor, attachment strip and
// control rows are not rebuilt on every live unit.

/// Turn badge, capture pill and compact waveform above the editor.
private struct ComposerLiveStatusStrip: View {
    let store: DuplexSessionStore
    let showsWaveform: Bool

    private var showsCompactWaveform: Bool {
        showsWaveform && store.isLiveNonEnded && (
            store.micOn
                || store.hardwareCapture.micCapturing
                || store.turnState == .responding
                || store.turnState == .overlap
        )
    }

    var body: some View {
        let channels = CompanionHUDView.activeCaptureChannels(for: store)
        HStack(spacing: 8) {
            if UnifiedWorkspaceComposer.showsPrimaryStatusBadge(for: store) {
                LiveTurnBadge(store: store, showsCaptureDot: channels.isEmpty, showsElapsed: store.isVoiceSession)
            }
            L1CapturePill(channels: channels)
            if showsCompactWaveform {
                LiveWaveformStrip(store: store, style: .regular, dimsWhenMuted: true)
            } else {
                Spacer(minLength: 0)
            }
        }
    }
}

/// 停下: shown for voice calls and whenever the model is busy; enabled only while it is.
private struct ComposerStopReplyButton: View {
    let store: DuplexSessionStore
    let showsWhenIdle: Bool
    let action: () -> Void

    var body: some View {
        let busy = UnifiedWorkspaceComposer.isLiveModelBusy(store)
        if showsWhenIdle || busy {
            Button(L("停下"), action: action)
                .sidelampSecondaryPill()
                .disabled(store.lifecycle != .active || !busy || store.live.isInterrupting)
        }
    }
}

/// Only a real engine reading is shown; without one the ring is omitted rather than estimated.
private struct ComposerContextRing: View {
    let store: DuplexSessionStore

    var body: some View {
        if let kv = store.latestKv, kv.capacity > 0 {
            let fraction = min(1, max(0, Double(kv.used) / Double(kv.capacity)))
            let pct = Int((fraction * 100).rounded())
            let ratio = "\(InstrumentText.compactTokens(kv.used))/\(InstrumentText.compactTokens(kv.capacity))(\(pct)%)"
            ContextUsageRing(fraction: fraction, compactLabel: ratio, tooltip: LS("对话容量 \(ratio)"))
        }
    }
}
