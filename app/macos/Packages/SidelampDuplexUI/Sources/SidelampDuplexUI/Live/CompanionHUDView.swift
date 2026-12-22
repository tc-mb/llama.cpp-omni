import SidelampDesign
import SidelampDuplexCore
import SwiftUI

/// Minimal non-activating Status & Capture HUD (functional layer: border-free Liquid Glass).
///
/// One structure in both states: the status bar is the whole collapsed HUD and the top row of the expanded one,
/// and expanding only adds rows below it. The status bar carries the status and generic icons only (mute during a
/// voice session, main window, expand); every action that depends on the state is a labelled pill in the action row,
/// one fixed row per state (call, push to talk, 持续倾听, idle, no model).
///
/// The width is the larger of the status bar and the state's action row, and neither depends on transient state —
/// status words reserve their widest vocabulary entry and the collapsed HUD reserves the (hidden) action row — so
/// status changes and expand/collapse never move the HUD sideways.
///
/// A session opened by typing is not a call: until the microphone opens the HUD shows the idle layout, so it never
/// offers 「结束通话」 for a text exchange. Pauses come only from the system and always carry a reason and 「继续」.
/// Zero composer, zero `⌘K` model switcher, zero memory/performance numbers, zero redaction entry.
public struct CompanionHUDView: View {
    @Environment(\.sidelampTheme) private var theme
    private let store: DuplexSessionStore
    @Binding private var isExpanded: Bool
    @State private var hudNotice: String?
    @State private var isResumingHardBrake = false
    @State private var isHovering = false

    private var isPushToListen: Bool { store.live.usesPushToListen }
    private let onOpenMainWindow: () -> Void
    private let onCloseHUD: (() -> Void)?
    /// Continuous camera/screen sharing for the running call; one-off captures stay in the main window's 「+」.
    private let visionSharing: ContinuousVisionSharing?
    private let onSelectPresenceMode: ((PresenceMode) -> Void)?
    private let onConfirmAmbientReturn: (() throws -> Void)?
    /// The saved listen-mode preference, so a mode picked here is the one the main window and Settings show.
    private let liveListenMode: Binding<String>?
    private let expandsUpward: Bool
    /// Pointer-inside state from a host that tracks it even while the app is inactive (the HUD panel).
    private let hostReportsHover: Bool?

    public init(
        store: DuplexSessionStore,
        isExpanded: Binding<Bool>,
        onOpenMainWindow: @escaping () -> Void,
        onCloseHUD: (() -> Void)? = nil,
        visionSharing: ContinuousVisionSharing? = nil,
        onSelectPresenceMode: ((PresenceMode) -> Void)? = nil,
        onConfirmAmbientReturn: (() throws -> Void)? = nil,
        liveListenMode: Binding<String>? = nil,
        expandsUpward: Bool = false,
        isPointerInside: Bool? = nil
    ) {
        self.store = store
        self._isExpanded = isExpanded
        self.onOpenMainWindow = onOpenMainWindow
        self.onCloseHUD = onCloseHUD
        self.visionSharing = visionSharing
        self.onSelectPresenceMode = onSelectPresenceMode
        self.onConfirmAmbientReturn = onConfirmAmbientReturn
        self.liveListenMode = liveListenMode
        self.expandsUpward = expandsUpward
        self.hostReportsHover = isPointerInside
    }

    static func activeCaptureChannels(for store: DuplexSessionStore) -> [CaptureChannel] {
        guard store.isActivelyCapturing else { return [] }
        var channels: [CaptureChannel] = []
        if store.hardwareCapture.micCapturing { channels.append(.microphone) }
        if store.hardwareCapture.cameraSending { channels.append(.camera) }
        if store.hardwareCapture.screenSending { channels.append(.screen) }
        if store.hardwareCapture.systemAudioCapturing { channels.append(.systemAudio) }
        return channels
    }

    private var activeCaptureChannels: [CaptureChannel] {
        Self.activeCaptureChannels(for: store)
    }

    /// A call or 持续倾听 is running (a typed exchange is not one).
    private var inVoiceSession: Bool { store.isVoiceSession }
    private var isAmbientSession: Bool { inVoiceSession && store.liveSessionKind == .ambientListening }

    /// The end of a reply, whole sentences first: the HUD follows what is being said now, not how it began.
    static func subtitleTail(_ text: String, limit: Int = 48) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count > limit else { return trimmed }
        var sentences: [Substring] = []
        var start = trimmed.startIndex
        for index in trimmed.indices where "。！？!?；;\n".contains(trimmed[index]) {
            let end = trimmed.index(after: index)
            sentences.append(trimmed[start..<end])
            start = end
        }
        if start < trimmed.endIndex { sentences.append(trimmed[start...]) }
        var tail = ""
        for sentence in sentences.reversed() {
            let piece = sentence.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !piece.isEmpty else { continue }
            if !tail.isEmpty, piece.count + tail.count > limit { break }
            tail = piece + tail
        }
        return tail.count > limit ? "…" + String(tail.suffix(limit)) : tail
    }

    // MARK: - Idle status vocabulary

    /// The single status word outside a call, most urgent first. A typed exchange reports its reply here.
    @MainActor
    static func idleStatusWord(for store: DuplexSessionStore) -> String {
        if !store.activeDueReminderOverlays.isEmpty { return LS("提醒到点") }
        if store.pushToTalk.isActive { return LS("按住说话") }
        if store.requiresManualPresenceResume { return LS("已暂停") }
        if store.isLiveNonEnded || store.isGeneratingTurn {
            if store.isToolRunning { return ToolCallPresentation.runningStatus(for: store.activeToolCall) }
            if isTextReplyBusy(store) { return RuntimeCopy.turnStatus(.writing) }
        }
        if store.deskPresence.isAway { return LS("离开桌前") }
        if store.isYieldedForAudioContention { return LS("麦克风被占用") }
        if store.pendingAmbientReturnPrompt != nil { return LS("可继续倾听") }
        if case .loaded = store.bundleState { return RuntimeCopy.presenceModeTitle(store.presenceMode) }
        return RuntimeCopy.readiness(store.bundleState)
    }

    /// Every word `idleStatusWord` can show, so the status bar reserves the widest one. Per-tool progress lines
    /// truncate to this reservation.
    static var idleStatusVocabulary: [String] {
        LocalizedVocabularyCache.list("CompanionHUD.idleStatus") {
            [LS("提醒到点"), LS("按住说话"), LS("已暂停"), LS("离开桌前"), LS("麦克风被占用"), LS("可继续倾听"),
             RuntimeCopy.turnStatus(.writing), ToolCallPresentation.runningStatus(for: nil)]
                + PresenceMode.allCases.map(RuntimeCopy.presenceModeTitle)
                + [
                    ModelBundleState.unloaded, .loading(stage: "", progress: nil), .unloading,
                    .quarantined(reason: "", waitingForReap: false), .failed(reason: ""),
                ].map { RuntimeCopy.readiness($0) }
                + [RuntimeCopy.readiness(.unloaded, hasInstalledModels: false)]
        }
    }

    /// The model is replying, writing or running a tool, in a typed exchange or a turn-based chat.
    @MainActor
    static func isTextReplyBusy(_ store: DuplexSessionStore) -> Bool {
        store.isGeneratingTurn || UnifiedWorkspaceComposer.isLiveModelBusy(store)
    }

    private var isPresenceBlocked: Bool {
        store.isScreenLocked || store.isAppLocked || store.currentPressure == .critical
    }

    // MARK: - Body

    public var body: some View {
        ControlWidthVStack(spacing: 8) {
            statusBarReservation
            if expandsUpward {
                // Docked to the bottom of the screen: mirror the rows so the status bar stays where it was clicked.
                hudNoticeRow
                expandedRows
                statusBar.drivesStackWidth()
            } else {
                statusBar.drivesStackWidth()
                expandedRows
                hudNoticeRow
            }
        }
        .controlSize(.small)
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        // Border-free macOS 26+ Liquid Glass: no outer strokeBorder overlay. Cinnabar marks real capture only (L1 pill).
        // At status-bar height this radius reads as a capsule; expanded it reads as a rounded panel.
        .glassEffect(.regular, in: .rect(cornerRadius: 20, style: .continuous))
        .overlay(alignment: .topLeading) { hoverCloseButton }
        .onHover { isHovering = $0 }
        .contextMenu { hudContextMenu }
        .onChange(of: store.lifecycle) { _, _ in
            hudNotice = nil
        }
    }

    /// Detail and action rows below (or above) the status bar. Collapsed, the action row is still measured
    /// (hidden, zero height) so the HUD keeps the expanded width and expanding only grows it vertically.
    @ViewBuilder
    private var expandedRows: some View {
        if isExpanded {
            if expandsUpward {
                actionRow.drivesStackWidth()
                if inVoiceSession { liveDetailRows } else { idleDetailRows }
            } else {
                if inVoiceSession { liveDetailRows } else { idleDetailRows }
                actionRow.drivesStackWidth()
            }
        } else {
            actionRow
                .hidden()
                .frame(height: 0)
                .clipped()
                .accessibilityHidden(true)
                .drivesStackWidth()
        }
    }

    // MARK: - Status bar (identical collapsed and expanded)

    /// The status bar as wide as it can get (every capture channel lit), measured but never shown: muting or
    /// sharing a screen changes the `L1` pill, and that must not change the HUD width.
    private var statusBarReservation: some View {
        statusBar(channels: [.microphone, .camera, .screen, .systemAudio], isReservation: true)
            .hidden()
            .frame(height: 0)
            .clipped()
            .accessibilityHidden(true)
            .drivesStackWidth()
    }

    private var statusBar: some View {
        statusBar(channels: activeCaptureChannels, isReservation: false)
    }

    private func statusBar(channels: [CaptureChannel], isReservation: Bool) -> some View {
        HStack(spacing: 8) {
            Button(action: toggleExpanded) { statusSummary(channels: channels, isReservation: isReservation) }
                .buttonStyle(.plain)
                .help(isExpanded ? L("收起伴侣浮条") : L("展开伴侣浮条"))
                .accessibilityHint(isExpanded ? L("收起伴侣浮条") : L("展开伴侣浮条"))

            Spacer(minLength: 8)

            if inVoiceSession && !isPushToListen { muteButton }

            Button(L("打开主对话窗"), systemImage: "macwindow", action: onOpenMainWindow)
                .sidelampIconButton()
                .help(L("打开主对话窗"))

            // Points to where the rows open (down, or up when docked to the bottom); flips once open.
            Button(isExpanded ? LS("收起伴侣浮条") : LS("展开伴侣浮条"), systemImage: "chevron.down", action: toggleExpanded)
                .sidelampIconButton()
                .rotationEffect(.degrees(isExpanded != expandsUpward ? 180 : 0))
                .help(isExpanded ? L("收起伴侣浮条") : L("展开伴侣浮条"))
        }
    }

    private func statusSummary(channels: [CaptureChannel], isReservation: Bool) -> some View {
        HStack(spacing: 8) {
            if inVoiceSession {
                // The reserved-width status word goes last so its slack merges into the spacer after it.
                L1CapturePill(channels: channels)
                Group {
                    // The measured-only copy skips the waveform's per-frame updates.
                    if isReservation { Color.clear } else { LiveWaveformStrip(store: store, style: .compact, dimsWhenMuted: true) }
                }
                .frame(width: 64)
                LiveTurnBadge(store: store, showsCaptureDot: channels.isEmpty, showsElapsed: false, reservesWidth: true)
            } else {
                BrandMark()
                    .frame(width: 14, height: 14)
                if !channels.isEmpty { L1CapturePill(channels: channels) }
                HUDIdleStatus(store: store, showsDot: channels.isEmpty)
            }
        }
        .contentShape(.rect)
    }

    /// The one generic icon that changes: mute keeps the call (or 持续倾听) running with the microphone closed.
    private var muteButton: some View {
        Button { store.setMicMuted(store.micOn) } label: {
            Label(store.micOn ? LS("静音") : LS("取消静音"), systemImage: store.micOn ? "mic" : "mic.slash.fill")
                .foregroundStyle(store.micOn ? theme.ink2 : theme.amber)
        }
        .sidelampIconButton()
        .disabled(store.lifecycle != .active)
        .help(store.micOn ? LS("静音麦克风（不结束通话，已开口的回答会说完）") : LS("取消静音"))
    }

    /// SwiftUI hover only fires in the active app; the HUD panel tracks the pointer itself and passes it in.
    private var showsHoverControls: Bool { hostReportsHover ?? isHovering }

    /// Notification-style close affordance: appears on hover outside the layout, so it never changes the width.
    @ViewBuilder
    private var hoverCloseButton: some View {
        if let onCloseHUD {
            Button(action: onCloseHUD) {
                Image(systemName: "xmark")
                    .font(.system(size: 8, weight: .bold))
                    .foregroundStyle(theme.ink2)
                    .frame(width: 18, height: 18)
                    .background(.regularMaterial, in: .circle)
                    .overlay { Circle().strokeBorder(theme.line.opacity(0.8), lineWidth: 0.5) }
                    .contentShape(.circle)
            }
            .buttonStyle(.plain)
            .help(L("隐藏伴侣浮条"))
            .accessibilityLabel(L("隐藏伴侣浮条"))
            .offset(x: -6, y: -6)
            .opacity(showsHoverControls ? 1 : 0)
            .allowsHitTesting(showsHoverControls)
            .animation(.easeOut(duration: 0.15), value: showsHoverControls)
        }
    }

    @ViewBuilder
    private var hudContextMenu: some View {
        Button(isExpanded ? L("收起伴侣浮条") : L("展开伴侣浮条"), action: toggleExpanded)
        Button(L("打开主对话窗"), action: onOpenMainWindow)
        if let onCloseHUD {
            Divider()
            Button(L("隐藏伴侣浮条"), action: onCloseHUD)
        }
    }

    // MARK: - Expanded detail rows (flexible width: they wrap to the status bar / action row)

    @ViewBuilder
    private var liveDetailRows: some View {
        if store.lifecycle == .paused {
            LivePauseBanner(store: store, compact: true) { hudNotice = $0 }
        } else if let prompt = store.pendingAmbientReturnPrompt {
            ambientReturnPromptRow(prompt)
        }
        if let dueCard = store.activeDueReminderOverlays.first {
            dueReminderCardRow(dueCard)
        }
        HUDSubtitle(store: store)
    }

    @ViewBuilder
    private var idleDetailRows: some View {
        if let dueCard = store.activeDueReminderOverlays.first {
            dueReminderCardRow(dueCard)
        }
        if store.requiresManualPresenceResume {
            hardBrakeResumeRow
        } else if let prompt = store.pendingAmbientReturnPrompt {
            ambientReturnPromptRow(prompt)
        } else if store.isYieldedForAudioContention {
            contentionNoticeRow
        }
    }

    // MARK: - Action rows (fixed structure per state; they set the width with the status bar)

    @ViewBuilder
    private var actionRow: some View {
        if isAmbientSession {
            ambientActionRow
        } else if inVoiceSession {
            callActionRow
        } else if !store.isModelLoaded {
            loadModelActionRow
        } else {
            idleActionRow
        }
    }

    /// No model: the HUD cannot load one, so it offers the way to where that happens instead of greyed-out controls.
    private var loadModelActionRow: some View {
        let isBusy: Bool = switch store.bundleState {
        case .loading, .unloading, .quarantined: true
        default: false
        }
        return HStack(spacing: 6) {
            Button(action: onOpenMainWindow) {
                Label(L("载入模型"), systemImage: "arrow.down.circle")
            }
            .sidelampProminentPill()
            .disabled(isBusy)
            .help(isBusy ? LS("模型正在准备，完成后即可开始通话或持续倾听")
                : LS("打开主窗选择并载入模型；载入后可开始通话或持续倾听"))
            Spacer(minLength: 0)
        }
    }

    /// Not in a call: the two ways to talk, each with its own labelled entry. 「停下」 keeps its slot (invisible
    /// until a typed reply is running) so the row never changes width.
    private var idleActionRow: some View {
        HStack(spacing: 6) {
            startCallControl
            continuousListeningToggle
            Spacer(minLength: 4)
            HUDStopButton(store: store, hidesWhenIdle: true) { runHUDAction(stopReply) }
        }
    }

    private var canStartCall: Bool {
        store.capabilities.allows(.liveVoice) && store.isModelLoaded && !store.isGeneratingTurn && !isPresenceBlocked
            && !store.isYieldedForAudioContention
            && (store.isLiveNonEnded ? store.lifecycle == .active : store.canReloadOrStartModel)
    }

    private var startCallHelp: String {
        if !store.capabilities.allows(.liveVoice) { return LS("当前模型不支持语音，请在主窗换用支持语音的模型") }
        if store.isYieldedForAudioContention { return LS("麦克风被占用：对方结束后才能开始通话，在主窗打字不受影响") }
        if store.isScreenLocked || store.isAppLocked { return LS("解锁后才能开始通话") }
        if store.currentPressure == .critical { return LS("设备太热，降温后才能开始通话") }
        if store.isGeneratingTurn || (store.isLiveNonEnded && store.lifecycle != .active) {
            return LS("等当前回答结束后再开始通话")
        }
        let mode = RuntimeCopy.liveListenModeTitle(pushToTalk: store.live.usesPushToListen)
        return LS("开始语音通话（\(mode)）；点箭头选择免提或按住说话")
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

    /// 「开始通话 ▾」: the pill starts a call; the arrow presets how it listens (免提 or 按住说话).
    private var startCallControl: some View {
        let listenMode = RuntimeCopy.liveListenModeTitle(pushToTalk: store.live.usesPushToListen)
        return SidelampPillMenu(
            menuTitle: Text(L("倾听方式")),
            menuHelp: Text(L("倾听方式：免提或按住说话")),
            menuValue: Text(verbatim: listenMode)
        ) {
            Picker(L("倾听方式"), selection: listenModeBinding) {
                Text(RuntimeCopy.liveListenModeTitle(pushToTalk: false)).tag("freeTalk")
                Text(RuntimeCopy.liveListenModeTitle(pushToTalk: true)).tag("pushToListen")
            }
            .pickerStyle(.inline)
        } label: {
            Label(L("开始通话"), systemImage: "phone")
                .help(startCallHelp)
        } primaryAction: {
            runHUDAction { try await store.startVoiceCall() }
        }
        .disabled(!canStartCall)
    }

    /// The same two-state 持续倾听 switch as the toolbar and menu bar, with its name on it.
    private var continuousListeningToggle: some View {
        let isOn = store.presenceMode == .continuousAmbient
        let block = store.continuousListeningBlock
        // Paused (`L2`): still on, so the pill turns it off; amber like the resume row, which is what resumes.
        let suspension = store.continuousListeningSuspension
        return Button(action: toggleContinuousListening) {
            Label(L("持续倾听"), systemImage: isOn ? "ear.fill" : "ear")
                .foregroundStyle(suspension != nil ? theme.amber : (isOn ? theme.jade : theme.ink))
        }
        .sidelampSecondaryPill(highlighted: isOn)
        .disabled(block != nil)
        .accessibilityValue(isOn ? LS("已开启") : LS("已关闭"))
        .help(block.map(RuntimeCopy.continuousListeningBlocked)
              ?? suspension.map(RuntimeCopy.continuousListeningSuspended)
              ?? (isOn ? LS("关闭持续倾听") : RuntimeCopy.presenceModeSubtitle(.continuousAmbient)))
    }

    /// 持续倾听 is not a call: no 「等我说完」 (it only answers when called), and closing it turns listening off.
    private var ambientActionRow: some View {
        HStack(spacing: 6) {
            HUDStopButton(store: store) { runHUDAction(stopReply) }
            if let visionSharing { sharingControl(visionSharing) }
            Spacer(minLength: 4)
            Button {
                applyPresenceMode(.standby)
            } label: {
                Text(L("关闭持续倾听"))
            }
            .sidelampEndPill()
            .help(store.supportsReminders ? L("关闭持续倾听，提醒保持在线") : L("关闭持续倾听"))
        }
    }

    /// Every control keeps its slot for the whole call (disabled instead of removed), so the row never resizes.
    private var callActionRow: some View {
        HStack(spacing: 6) {
            if isPushToListen {
                // 等我说完 means nothing while the microphone opens only on hold; shown only to turn a leftover one off.
                if store.forceListen { letMeFinishButton }
                PushToListenButton(store: store) { hudNotice = $0 }
                HUDStopButton(store: store) { runHUDAction(stopReply) }
            } else {
                HUDStopButton(store: store) { runHUDAction(stopReply) }
                letMeFinishButton
            }

            if let visionSharing { sharingControl(visionSharing) }

            Spacer(minLength: 4)

            Button {
                hudNotice = nil
                Task { await store.endLiveSession() }
            } label: {
                Text(L("结束通话"))
            }
            .sidelampEndPill()
            .help(L("结束通话并封存录音（模型保留在内存中，不同于静音）"))
        }
    }

    private var letMeFinishButton: some View {
        Button { runHUDAction { try await store.setForceListen(!store.forceListen) } } label: {
            Label(L("等我说完"), systemImage: "hand.raised")
        }
        .sidelampSecondaryPill(highlighted: store.forceListen)
        .accessibilityValue(store.forceListen ? LS("已开启") : "")
        .help(store.forceListen ? LS("说完前它不会开口；再点一次恢复") : LS("让它先等你说完再回应"))
        .disabled(store.lifecycle != .active)
    }

    /// 「共享 ▾」: one labelled slot for continuous sharing. While sharing it reads 「共享中」 and its menu stops it;
    /// the `L1` capture pill in the status bar still marks the channel.
    private func sharingControl(_ sharing: ContinuousVisionSharing) -> some View {
        let isSharing = store.visionChannel.isSendingFrames
        let isCamera = store.visionChannel == .camera
        let source = sharing.sourceName() ?? (isCamera ? LS("摄像头") : LS("屏幕"))
        let canShare = store.canShareVision
        let cameraAllowed = canShare && store.isToolChannelEnabled(.camera)
            && store.capabilities.allows(.visionStillFrame) && !store.isCameraBorrowedByTool && store.visionChannel != .camera
        let screenAllowed = canShare && store.isToolChannelEnabled(.screen)
            && store.capabilities.allows(.screenSharing)
        return SidelampPillMenu(highlighted: isSharing) {
            if isSharing {
                Button(L("停止共享"), systemImage: "stop.circle", action: store.stopVisionSharing)
                Divider()
            }
            Button(L("共享窗口或显示器…"), systemImage: "rectangle.on.rectangle", action: sharing.chooseScreen)
                .disabled(!screenAllowed)
            Button(L("共享摄像头画面"), systemImage: "video", action: sharing.shareCamera)
                .disabled(!cameraAllowed)
        } label: {
            Label {
                ReservedWidthText(isSharing ? LS("共享中") : LS("共享"), reserving: [LS("共享"), LS("共享中")])
            } icon: {
                Image(systemName: isSharing && isCamera ? "video.fill" : "rectangle.on.rectangle")
            }
        }
        .disabled(!isSharing && !cameraAllowed && !screenAllowed)
        .help(isSharing ? LS("正在共享：\(source)。点开可停止或换来源") : sharingHelp)
        .accessibilityLabel(L("共享画面"))
        .accessibilityValue(isSharing ? LS("正在共享：\(source)") : "")
    }

    private var sharingHelp: String {
        if store.live.usesPushToListen { return LS("持续共享摄像头、窗口或显示器，按住说话时才送出画面") }
        if !store.micOn { return LS("开麦后可持续共享摄像头、窗口或显示器") }
        return LS("持续共享摄像头、窗口或显示器，关麦即停止")
    }

    private func dueReminderCardRow(_ card: ConversationOverlayCard) -> some View {
        let title: String = if case .dueReminder(_, let t) = card.kind { t } else { card.kind.headline }
        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "bell.badge.fill")
                    .font(.caption)
                    .foregroundStyle(theme.amber)
                Text(L("提醒到点：\(title)"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.primary)
                    .fixedSize(horizontal: false, vertical: true)
                    .layoutPriority(1)
                Spacer(minLength: 0)
            }
            WrappingFlowLayout(spacing: 6, lineSpacing: 6, alignment: .leading) {
                Button(L("延后 10 分钟")) {
                    runHUDAction { try await store.snoozeDueReminderOverlay(id: card.id) }
                }
                .sidelampSecondaryPill()
                Button(L("完成")) {
                    runHUDAction { try await store.confirmOverlay(id: card.id) }
                }
                .sidelampProminentPill()
                Button(L("取消提醒")) {
                    runHUDAction {
                        if case .dueReminder(let reminderID, _) = card.kind {
                            await store.reminders.cancelReminder(id: reminderID)
                        }
                        store.dismissOverlay(id: card.id)
                    }
                }
                .sidelampTextAction(theme.ink3)
            }
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background(theme.amberSoft.opacity(0.9), in: .rect(cornerRadius: 10, style: .continuous))
        .accessibilityHint(L("也可以直接口头说“完成”或“延后 10 分钟”"))
    }

    private var hardBrakeResumeRow: some View {
        let message = store.stepDownReason.map(RuntimeCopy.stepDownMessage)
            ?? LS("已暂停监听，请由你手动确认后再继续。")
        let actionTitle = store.stepDownReason == .headphoneUnplugged ? LS("外放继续") : LS("继续")

        return HStack(spacing: 8) {
            Image(systemName: "pause.circle.fill")
                .foregroundStyle(theme.amber)
            Text(message)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 4)
            Button(isResumingHardBrake ? LS("正在恢复…") : actionTitle) {
                guard !isResumingHardBrake else { return }
                isResumingHardBrake = true
                runHUDAction {
                    defer { isResumingHardBrake = false }
                    try await store.confirmResumePresenceAfterHardBrake()
                }
            }
            .sidelampProminentPill()
            .disabled(isResumingHardBrake || isPresenceBlocked)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 6)
        .background(theme.amberSoft, in: .rect(cornerRadius: 10, style: .continuous))
    }

    private func ambientReturnPromptRow(_ prompt: AmbientReturnPrompt) -> some View {
        HStack(spacing: 6) {
            Image(systemName: "ear")
                .font(.caption2)
                .foregroundStyle(theme.jade)
            Text(prompt.headline)
                .font(.caption2)
                .foregroundStyle(.primary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 4)
            Button(prompt.actionLabel) {
                confirmAmbientReturn()
            }
            .sidelampProminentPill()
            Button(L("关闭提示"), systemImage: "xmark") {
                store.dismissAmbientReturnPrompt()
            }
            .sidelampIconButton()
            .help(L("稍后再说"))
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 6)
        .background(theme.jadeSoft.opacity(0.8), in: .rect(cornerRadius: 10, style: .continuous))
    }

    private var contentionNoticeRow: some View {
        HStack(spacing: 6) {
            Image(systemName: "mic.slash")
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(RuntimeCopy.stepDownMessage(.audioContention(source: store.audioContentionSource)))
                .font(.caption2)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 5)
        .background(.primary.opacity(0.05), in: .rect(cornerRadius: 8, style: .continuous))
    }

    @ViewBuilder
    private var hudNoticeRow: some View {
        if let notice = hudNotice {
            HStack(spacing: 6) {
                Image(systemName: "info.circle").foregroundStyle(theme.amber)
                Text(notice).font(.caption2).foregroundStyle(.secondary).lineLimit(2)
                Spacer(minLength: 4)
                Button { hudNotice = nil } label: {
                    Image(systemName: "xmark").font(.caption2)
                }
                .buttonStyle(.plain).foregroundStyle(.secondary)
            }
        }
    }

    private func applyPresenceMode(_ mode: PresenceMode) {
        hudNotice = nil
        if let onSelectPresenceMode {
            onSelectPresenceMode(mode)
        } else {
            store.setPresenceMode(mode)
        }
    }

    /// Same two-state switch as the toolbar and menu bar: 持续倾听 on ↔ 未在听.
    private func toggleContinuousListening() {
        let isOn = store.presenceMode == .continuousAmbient
        guard isOn || store.continuousListeningBlock == nil else { return }
        applyPresenceMode(isOn ? .standby : .continuousAmbient)
    }

    private func confirmAmbientReturn() {
        hudNotice = nil
        do {
            if let onConfirmAmbientReturn {
                try onConfirmAmbientReturn()
            } else {
                try store.confirmReturnToContinuousAmbient()
            }
        } catch {
            hudNotice = error.localizedDescription
        }
    }

    /// 「停下」: cancels a turn-based reply, or interrupts the live reply (spoken or typed).
    private func stopReply() async throws {
        if store.isGeneratingTurn {
            await store.cancelTurnGeneration()
        } else {
            try await store.interruptResponse()
        }
    }

    private func runHUDAction(_ action: @escaping @MainActor () async throws -> Void) {
        hudNotice = nil
        Task {
            do { try await action() }
            catch is CancellationError {}
            catch { hudNotice = error.localizedDescription }
        }
    }

    private func toggleExpanded() {
        isExpanded.toggle()
    }
}

// Leaves that follow per-turn state (turn state, transcript), so the HUD body is not rebuilt on every live unit.

/// Status light and word outside a call.
private struct HUDIdleStatus: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    let showsDot: Bool

    private var isTextBusy: Bool {
        (store.isLiveNonEnded || store.isGeneratingTurn) && CompanionHUDView.isTextReplyBusy(store)
    }

    private var dotColor: Color {
        if store.requiresManualPresenceResume { return theme.amber }
        if isTextBusy { return theme.jade }
        if store.deskPresence.isAway { return theme.jade.opacity(0.55) }
        if store.isYieldedForAudioContention { return theme.ink3 }
        if case .loading = store.bundleState { return theme.amber }
        switch store.presenceMode {
        case .continuousAmbient, .wake:
            return store.isModelLoaded ? theme.jade : theme.ink3
        case .standby:
            return theme.ink3
        }
    }

    private var wordColor: Color {
        if !store.activeDueReminderOverlays.isEmpty || store.requiresManualPresenceResume { return theme.amber }
        return .primary
    }

    var body: some View {
        HStack(spacing: 8) {
            if showsDot { StatusDot(dotColor) }
            ReservedWidthText(CompanionHUDView.idleStatusWord(for: store), reserving: CompanionHUDView.idleStatusVocabulary)
                .font(.caption.weight(.medium))
                .foregroundStyle(wordColor)
        }
    }
}

/// 「停下」 for every state that can reply: enabled only while the model is replying, writing or running a tool.
private struct HUDStopButton: View {
    let store: DuplexSessionStore
    /// Outside a call: invisible (but still measured) until a typed reply runs, so the row never resizes.
    var hidesWhenIdle = false
    let action: () -> Void

    var body: some View {
        let busy = CompanionHUDView.isTextReplyBusy(store)
        let hidden = hidesWhenIdle && !busy
        Button(action: action) {
            Label(L("停下"), systemImage: "stop.fill")
        }
        .sidelampSecondaryPill()
        .disabled(!busy || store.live.isInterrupting || (store.isLiveNonEnded && store.lifecycle != .active))
        .help(L("停下当前回答（会话不结束）"))
        .opacity(hidden ? 0 : 1)
        .allowsHitTesting(!hidden)
        .accessibilityHidden(hidden)
    }
}

/// The latest reply of this call. Only what the model actually said carries its name; an operating hint is plain,
/// secondary text, so it never reads as something Sidelamp said. Two lines are always reserved so a short reply
/// after a long one never changes the HUD height.
private struct HUDSubtitle: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore

    private var latestReply: String? {
        guard !store.live.needsContextReminder else { return nil }
        // Only this call's replies: earlier sessions of the same conversation are not what is being said now.
        let session = store.activeLiveSessionUUID
        for entry in store.transcript.reversed() where entry.sessionID == session {
            if case .model(let text, _) = entry.kind { return CompanionHUDView.subtitleTail(text) }
        }
        return nil
    }

    private var hint: String {
        if store.live.needsContextReminder { return LS("模型已忘记之前的对话，请重新说明。") }
        if store.live.usesPushToListen { return LS("按住说话，或回主窗继续。") }
        return store.micOn ? LS("可直接开口，或回主窗继续。") : LS("已静音，点麦克风图标恢复，或回主窗打字。")
    }

    /// 对话中 marks the ambient conversation-active window: follow-ups need no addressing until it fades.
    private var showsConversationMarker: Bool {
        store.lifecycle == .active && store.liveSessionKind == .ambientListening && store.isConversationActive
    }

    var body: some View {
        let reply = latestReply
        HStack(alignment: .top, spacing: 6) {
            if reply != nil || showsConversationMarker {
                VStack(alignment: .leading, spacing: 3) {
                    if reply != nil {
                        Text(RuntimeCopy.brandName)
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(theme.jade)
                    }
                    if showsConversationMarker {
                        Text(L("对话中"))
                            .font(.caption2.weight(.medium))
                            .foregroundStyle(theme.jade)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(theme.jadeSoft.opacity(0.8), in: .capsule)
                            .help(L("这段时间内接着说不用叫它"))
                            .transition(.opacity)
                    }
                }
                .fixedSize()
                .padding(.top, 1)
            }
            Text(reply ?? hint)
                .font(reply == nil ? .caption : .callout)
                .foregroundStyle(reply == nil ? AnyShapeStyle(.secondary) : AnyShapeStyle(.primary))
                .lineLimit(2, reservesSpace: true)
                .truncationMode(.head)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .animation(.easeOut(duration: 0.6), value: showsConversationMarker)
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .background(.primary.opacity(0.05), in: .rect(cornerRadius: 8, style: .continuous))
    }
}

#if DEBUG
#Preview("HUD · 未在听 · 收起", traits: .sizeThatFitsLayout) {
    @Previewable @State var expanded = false
    PreviewStage(.ready) { CompanionHUDView(store: $0, isExpanded: $expanded, onOpenMainWindow: {}, onCloseHUD: {}) }
        .padding()
}

#Preview("HUD · 未在听 · 展开", traits: .sizeThatFitsLayout) {
    @Previewable @State var expanded = true
    PreviewStage(.ready) { CompanionHUDView(store: $0, isExpanded: $expanded, onOpenMainWindow: {}, onCloseHUD: {}) }
        .padding()
}

#Preview("HUD · 模型未载入", traits: .sizeThatFitsLayout) {
    @Previewable @State var expanded = true
    PreviewStage(.noModel) { CompanionHUDView(store: $0, isExpanded: $expanded, onOpenMainWindow: {}) }
        .padding()
}

#Preview("HUD · 打字会话（不是通话）", traits: .sizeThatFitsLayout) {
    @Previewable @State var expanded = true
    PreviewStage(.dormant) { CompanionHUDView(store: $0, isExpanded: $expanded, onOpenMainWindow: {}) }
        .padding()
}

#Preview("HUD · 通话 · 收起/展开", traits: .sizeThatFitsLayout) {
    PreviewStage(.live) { store in
        VStack(alignment: .trailing, spacing: 12) {
            CompanionHUDView(store: store, isExpanded: .constant(false), onOpenMainWindow: {})
            CompanionHUDView(store: store, isExpanded: .constant(true), onOpenMainWindow: {})
        }
    }
    .padding()
}

#Preview("HUD · 通话 · 按住说话", traits: .sizeThatFitsLayout) {
    PreviewStage(.live) { store in
        CompanionHUDView(store: store, isExpanded: .constant(true), onOpenMainWindow: {})
            .onAppear { store.setPushToListen(true) }
    }.padding()
}

#Preview("HUD · 通话 · 安全暂停（拔耳机）", traits: .sizeThatFitsLayout) {
    PreviewStage(.live) { store in
        CompanionHUDView(store: store, isExpanded: .constant(true), onOpenMainWindow: {})
            .task { await store.pauseForSystemReason(.headphoneUnplugged) }
    }.padding()
}

#Preview("HUD · 持续倾听 · 对话中", traits: .sizeThatFitsLayout) {
    @Previewable @State var expanded = true
    PreviewStage(.ambientConversation) { CompanionHUDView(store: $0, isExpanded: $expanded, onOpenMainWindow: {}) }
        .padding()
}

#Preview("HUD · 离开桌前（桌前感知）", traits: .sizeThatFitsLayout) {
    @Previewable @State var expanded = true
    PreviewStage(.deskAway) { CompanionHUDView(store: $0, isExpanded: $expanded, onOpenMainWindow: {}) }
        .padding()
}

#Preview("HUD · 到点提醒卡", traits: .sizeThatFitsLayout) {
    @Previewable @State var expanded = true
    PreviewStage(.dueReminder) { CompanionHUDView(store: $0, isExpanded: $expanded, onOpenMainWindow: {}) }
        .padding()
}

#Preview("HUD · 主题矩阵 · 浅色", traits: .sizeThatFitsLayout) {
    PreviewStage(.live) { store in
        PreviewThemeMatrix(.light) { CompanionHUDView(store: store, isExpanded: .constant(false), onOpenMainWindow: {}) }
    }
}

#Preview("HUD · 主题矩阵 · 深色", traits: .sizeThatFitsLayout) {
    PreviewStage(.live) { store in
        PreviewThemeMatrix(.dark) { CompanionHUDView(store: store, isExpanded: .constant(false), onOpenMainWindow: {}) }
    }
}
#endif
