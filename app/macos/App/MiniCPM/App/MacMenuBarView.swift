import AppKit
import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import SwiftUI

struct MacMenuBarView: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.openWindow) private var openWindow
    @Environment(\.openSettings) private var openSettings
    @Environment(\.generationSwitchGuard) private var switchGuard
    @Environment(\.companionHotKey) private var hotKeys
    let store: DuplexSessionStore
    let companion: MacCompanionPanelController
    let prefs: AppPreferences
    let workspace: MacWorkspaceController

    private var statusSummary: String {
        if store.deskPresence.isAway {
            return AppLS("离开桌前")
        }
        if store.isActivelyCapturing {
            if !store.isLiveNonEnded && !store.hardwareCapture.micCapturing {
                if store.hardwareCapture.screenSending {
                    return AppLS("正在截取屏幕")
                }
                if store.hardwareCapture.cameraSending {
                    return store.live.isCameraStillRunning ? AppLS("正在拍摄画面") : AppLS("桌前感知中")
                }
            }
            if !store.hardwareCapture.micCapturing && store.hardwareCapture.cameraSending {
                return AppLS("桌前感知中")
            }
            return store.liveSessionKind == .ambientListening ? AppLS("持续倾听中") : AppLS("通话中")
        }
        if store.isLiveNonEnded {
            if store.lifecycle == .paused { return AppLS("已暂停") }
            if store.isWriting { return RuntimeCopy.turnStatus(.writing) }
            // A typed exchange is not a call: no microphone state to report, so it falls through to the presence word.
            if store.isVoiceSession, !store.micOn {
                return store.live.usesPushToListen && store.liveSessionKind == .focusedCall
                    ? RuntimeCopy.liveListenModeTitle(pushToTalk: true) : AppLS("已静音")
            }
        }
        if store.isYieldedForAudioContention {
            return AppLS("麦克风被占用")
        }
        if store.continuousListeningSuspension != nil {
            return AppLS("已暂停")
        }
        if store.isModelLoaded {
            return RuntimeCopy.presenceModeTitle(store.presenceMode)
        }
        return RuntimeCopy.readiness(store.bundleState)
    }

    private func memorySize(_ bytes: UInt64) -> String {
        let mib = Double(bytes) / (1024 * 1024)
        let format = FloatingPointFormatStyle<Double>.number.precision(.fractionLength(0...1))
        return mib >= 1024 ? "\((mib / 1024).formatted(format)) GiB" : "\(mib.formatted(format)) MiB"
    }

    private func navigate(_ action: @escaping @MainActor () -> Void) {
        if let switchGuard { switchGuard.perform(action) } else { action() }
    }

    var body: some View {
        ControlWidthVStack(spacing: 4) {
            header
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .drivesStackWidth()

            presenceControls
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .drivesStackWidth()

            if let prompt = store.pendingAmbientReturnPrompt {
                ambientReturnBanner(prompt)
                    .padding(.horizontal, 6)
            } else if store.requiresManualPresenceResume, let reason = store.stepDownReason {
                hardBrakeResumeBanner(reason)
                    .padding(.horizontal, 6)
            } else if store.isYieldedForAudioContention {
                Text(RuntimeCopy.stepDownMessage(
                    .audioContention(source: store.audioContentionSource),
                    supportsReminders: store.supportsReminders
                ))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 8)
            }

            if store.supportsReminders, let reminder = store.reminders.nextUpcomingReminder {
                Divider().padding(.vertical, 2)
                if store.isAppLocked || store.isScreenLocked {
                    HStack(spacing: 6) {
                        Image(systemName: "lock.fill")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Text("已锁定，解锁后查看提醒")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 8)
                    .padding(.vertical, 6)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(.fill.quaternary, in: .rect(cornerRadius: 8, style: .continuous))
                    .padding(.horizontal, 6)
                } else {
                    nextReminderCard(reminder)
                        .padding(.horizontal, 6)
                        .drivesStackWidth()
                }
            }

            Divider().padding(.vertical, 2)

            VStack(alignment: .leading, spacing: 2) {
                if store.visionChannel.isSendingFrames {
                    row(store.visionChannel == .camera ? "停止共享摄像头" : "停止共享屏幕",
                        systemImage: "stop.circle.fill") { store.stopVisionSharing() }
                }
                row(
                    companion.isVisible ? LocalizedStringKey("隐藏伴侣浮条") : LocalizedStringKey("显示伴侣浮条"),
                    systemImage: "capsule",
                    shortcut: hotKeys?.combo.displayString
                ) {
                    configureCompanion()
                    companion.toggle()
                }

                row("打开主对话窗", systemImage: "macwindow") {
                    openMainWindow()
                }

                row("新建对话", systemImage: "square.and.pencil", shortcut: "⌘N") {
                    // The stop-and-switch confirmation shows on the main window, so open it first.
                    openMainWindow()
                    navigate { try? store.createNewConversation(isTemporary: false) }
                }

                if store.isDeveloperMode {
                    let load = InstrumentText.loadSummary(in: store)
                    row("诊断与性能", shortcut: "⌥⌘P", action: {
                        openWindow(id: "performance-monitor")
                        NSApp.activate()
                    }) {
                        LoadGaugeSymbol(fraction: load.fraction, severity: load.severity)
                    }
                }

                row("释放内存", systemImage: "memorychip") {
                    Task { try? await store.unloadModel() }
                }
                .disabled(!store.canModifyLoadedModel)
            }
            .drivesStackWidth()

            Divider().padding(.vertical, 2)

            VStack(alignment: .leading, spacing: 2) {
                row("设置…", systemImage: "gearshape", shortcut: "⌘,") {
                    openSettings()
                    NSApp.activate()
                }

                row("退出 SideLamp", systemImage: "power") {
                    NSApp.terminate(nil)
                }
            }
            .drivesStackWidth()
        }
        .padding(8)
        .onAppear {
            configureCompanion()
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                BrandMark().frame(width: 20, height: 20)
                VStack(alignment: .leading, spacing: 1) {
                    Text("SideLamp").font(.headline)
                    if store.isDeveloperMode {
                        Text(store.selectedModel.displayName).font(.caption2).foregroundStyle(.secondary)
                    }
                }
                Spacer(minLength: 16)
                HStack(spacing: 5) {
                    if store.isActivelyCapturing {
                        StatusDot(theme.cinnabar)
                    }
                    // `L1`: the cinnabar dot marks real capture; the words stay secondary so the header does not shout.
                    Text(statusSummary)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            // Memory readings stay gated behind `isDeveloperMode`; default header remains quiet.
            if store.isDeveloperMode, let bytes = store.footprint.appBytes {
                Text("App \(memorySize(bytes))")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
    }

    /// The shared 持续倾听 switch, plus mute and 「结束通话」 while a call runs (`L1`: stoppable from here). A typed
    /// exchange is not a call and shows nothing here; 持续倾听 is closed with its own switch.
    private var presenceControls: some View {
        VStack(alignment: .leading, spacing: 6) {
            ContinuousListeningToggle(store: store, workspace: workspace, companion: companion, style: .menuBar)

            if store.isVoiceSession {
                let isCall = store.liveSessionKind == .focusedCall
                HStack(spacing: 6) {
                    Text(isCall ? AppLS("通话中") : AppLS("持续倾听中"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer(minLength: 8)

                    Button {
                        store.setMicMuted(store.micOn)
                    } label: {
                        Image(systemName: store.micOn ? "mic" : "mic.slash.fill")
                            .foregroundStyle(store.micOn ? theme.ink : theme.amber)
                    }
                    .sidelampIconButton()
                    .controlSize(.small)
                    .disabled(store.lifecycle != .active || (store.live.usesPushToListen && !store.micOn))
                    .help(quickMuteHelpText)
                    .accessibilityLabel(quickMuteHelpText)

                    if isCall {
                        Button(AppLS("结束通话")) {
                            Task { await store.endLiveSession() }
                        }
                        .sidelampEndPill()
                        .controlSize(.small)
                    }
                }
            }
        }
    }

    private var quickMuteHelpText: String {
        if store.live.usesPushToListen && !store.micOn { return RuntimeCopy.liveListenModeTitle(pushToTalk: true) }
        return store.micOn ? AppLS("静音") : AppLS("取消静音")
    }

    private func ambientReturnBanner(_ prompt: AmbientReturnPrompt) -> some View {
        HStack(spacing: 8) {
            Text(prompt.headline)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 4)
            Button(prompt.actionLabel) {
                try? workspace.confirmReturnToContinuousAmbient()
                companion.noteExplicitPresenceModeChange(.continuousAmbient)
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
            Button("忽略") {
                store.dismissAmbientReturnPrompt()
            }
            .sidelampTextAction(theme.ink2)
            .font(.caption2)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(theme.jadeSoft.opacity(0.65), in: .rect(cornerRadius: 8, style: .continuous))
    }

    private func hardBrakeResumeBanner(_ reason: PresenceStepDownReason) -> some View {
        HStack(spacing: 8) {
            Text(RuntimeCopy.stepDownMessage(reason, supportsReminders: store.supportsReminders))
                .font(.caption2)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 4)
            Button("继续") {
                Task { try? await store.confirmResumePresenceAfterHardBrake() }
            }
            .buttonStyle(.bordered)
            .controlSize(.mini)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(theme.amberSoft.opacity(0.75), in: .rect(cornerRadius: 8, style: .continuous))
    }

    private func nextReminderCard(_ reminder: ReminderItem) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: reminder.recurrence.isRecurring ? "bell.badge" : "bell")
                    .font(.caption)
                    .foregroundStyle(theme.jade)
                Text(reminder.title)
                    .font(.caption.weight(.medium))
                    .lineLimit(1)
                Spacer(minLength: 8)
                Text(reminder.fireAt.formatted(date: .omitted, time: .shortened))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 6) {
                Text(reminder.tier == .durableRecurring ? AppLS("长期提醒") : AppLS("短时本机"))
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
                Spacer(minLength: 8)
                Button("延后 10 分钟") {
                    Task {
                        _ = try? await store.reminders.snoozeReminder(id: reminder.id, by: 600)
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)

                Button("完成") {
                    Task {
                        _ = try? await store.reminders.completeReminder(id: reminder.id)
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)

                Button("打开") {
                    openReminder(reminder)
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 7)
        .background(.fill.quaternary, in: .rect(cornerRadius: 8, style: .continuous))
    }

    private func openReminder(_ reminder: ReminderItem) {
        let decision = store.handleReminderNotificationTap(reminderID: reminder.id)
        switch decision {
        case .openConversation(_, let targetConversationID):
            openMainWindow()
            navigate {
                if let targetConversationID {
                    try? store.selectConversation(targetConversationID)
                } else {
                    try? store.selectAmbientStream()
                }
            }
        case .requireUnlockFirst:
            openMainWindow()
        case .ignoredNotFound:
            break
        }
    }

    private func configureCompanion() {
        companion.configure(
            store: store,
            prefs: prefs,
            workspace: workspace,
            openMainWindow: openMainWindow
        )
    }

    private func openMainWindow() {
        openWindow(id: "main")
        NSApp.activate()
    }

    private func row(
        _ title: LocalizedStringKey,
        systemImage: String,
        shortcut: String? = nil,
        action: @escaping () -> Void
    ) -> some View {
        row(title, shortcut: shortcut, action: action) {
            Image(systemName: systemImage)
        }
    }

    private func row<Icon: View>(
        _ title: LocalizedStringKey,
        shortcut: String? = nil,
        action: @escaping () -> Void,
        @ViewBuilder icon: () -> Icon
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 8) {
                MenuRowLabel(title: title, icon: icon())
                Spacer(minLength: 16)
                if let shortcut {
                    Text(verbatim: shortcut).foregroundStyle(.secondary)
                }
            }
        }
        .buttonStyle(MenuRowButtonStyle())
    }
}

/// Aligns row titles on one leading edge regardless of icon widths, like native menus.
private struct MenuRowLabel<Icon: View>: View {
    @ScaledMetric(relativeTo: .body) private var iconColumn: CGFloat = 18
    let title: LocalizedStringKey
    let icon: Icon

    var body: some View {
        HStack(spacing: 8) {
            icon.frame(width: iconColumn)
            Text(title)
        }
    }
}

private struct MenuRowButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        MenuRowBody(configuration: configuration)
    }
}

private struct MenuRowBody: View {
    @Environment(\.isEnabled) private var isEnabled
    @State private var isHovered = false
    let configuration: ButtonStyleConfiguration

    var body: some View {
        configuration.label
            .foregroundStyle(isEnabled ? HierarchicalShapeStyle.primary : .tertiary)
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background {
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(.fill.tertiary)
                    .opacity(isEnabled && (isHovered || configuration.isPressed) ? 1 : 0)
            }
            .contentShape(.rect)
            .onHover { isHovered = $0 }
    }
}
