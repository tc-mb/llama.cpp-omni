import AppKit
import SidelampDesign
import SidelampDuplexCore
import SidelampMacMedia
import SwiftUI

struct VoiceAndDevicesSettingsPage: View {
    @Environment(\.sidelampTheme) private var theme
    @Bindable var prefs: AppPreferences
    let store: DuplexSessionStore
    let companion: MacCompanionPanelController
    let workspace: MacWorkspaceController

    @State private var cameraDevices: [MediaDeviceDescriptor] = []
    @State private var defaultInputName: String?
    @State private var defaultOutputName: String?
    @State private var presenceSensingError: String?

    private static var idleOptions: [(label: String, seconds: Int)] {
        [
            (AppLS("不自动暂停（默认）"), 0),
            (AppLS("5 分钟"), 300),
            (AppLS("10 分钟"), 600),
            (AppLS("30 分钟"), 1800)
        ]
    }

    var body: some View {
        Form {
            Section {
                ContinuousListeningToggle(store: store, workspace: workspace, companion: companion, style: .form)

                Picker("倾听方式", selection: $prefs.liveListenMode) {
                    Text(RuntimeCopy.liveListenModeTitle(pushToTalk: false)).tag("freeTalk")
                    Text(RuntimeCopy.liveListenModeTitle(pushToTalk: true)).tag("pushToListen")
                }

                Toggle("会议与通话时自动退让静音", isOn: $prefs.autoYieldOnMeetingContention)

                PresenceHealthRowsLeaf(store: store, companion: companion, workspace: workspace)
            } header: {
                Text("在场与倾听")
            } footer: {
                Text("通话中可随时切换倾听方式。拔出耳机、锁屏、麦克风被占用、严重过热或电量低于 5% 时，通话会暂停，需手动继续。")
            }

            Section {
                Toggle("桌前感知（摄像头）", isOn: Binding(
                    get: { store.presenceSensingEnabled },
                    set: { enabled in
                        presenceSensingError = nil
                        do {
                            try store.setPresenceSensingEnabled(enabled, deviceUniqueID: prefs.preferredCameraDeviceID)
                            prefs.presenceSensingEnabled = store.presenceSensingEnabled
                        } catch {
                            prefs.presenceSensingEnabled = store.presenceSensingEnabled
                            presenceSensingError = error.localizedDescription
                        }
                    }
                ))
                .disabled(store.isAppLocked || store.isScreenLocked || store.currentPressure == .critical)

                if store.presenceSensingEnabled {
                    DeskPresenceStatusLeaf(store: store)
                }

                if let error = presenceSensingError {
                    LabeledContent {
                        Button("系统设置") {
                            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera") {
                                NSWorkspace.shared.open(url)
                            }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    } label: {
                        Text(error)
                            .font(.caption)
                            .foregroundStyle(theme.amber)
                    }
                }

                Picker("摄像头", selection: Binding(
                    get: { prefs.preferredCameraDeviceID },
                    set: { next in
                        prefs.preferredCameraDeviceID = next
                        presenceSensingError = nil
                        do {
                            try store.selectCameraDevice(next)
                        } catch {
                            presenceSensingError = error.localizedDescription
                        }
                    }
                )) {
                    Text("跟随系统默认").tag("")
                    ForEach(cameraDevices) { device in
                        Text(device.isDefault ? AppLS("\(device.name)（默认）") : device.name).tag(device.id)
                    }
                }

                LabeledContent("麦克风") {
                    Text(defaultDeviceLabel(defaultInputName))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                LabeledContent("扬声器") {
                    Text(defaultDeviceLabel(defaultOutputName))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } header: {
                Text("桌前感知与设备")
            } footer: {
                Text("摄像头仅在这台 Mac 上判断你是否在桌前，不保存画面，也不把画面发给模型。采集时会显示摄像头提示；锁屏、会议退让或过热保护时会自动停止。")
            }

            Section {
                Picker("无语音自动暂停", selection: Binding(
                    get: { store.idleTimeoutSeconds ?? 0 },
                    set: { raw in
                        let resolved: Int? = raw > 0 ? raw : nil
                        store.idleTimeoutSeconds = resolved
                        prefs.idleTimeoutSeconds = resolved
                    }
                )) {
                    ForEach(Self.idleOptions, id: \.seconds) { option in
                        Text(option.label).tag(option.seconds)
                    }
                }

                Toggle("实时与持续倾听期间保持屏幕常亮", isOn: $prefs.preventDisplaySleepDuringLive)
            } header: {
                Text("暂停与休眠")
            } footer: {
                Text("默认不因静默自动暂停会话；如需自动暂停可在此选择时长（前 30 秒提示，暂停后需手动继续）。")
            }
        }
        .formStyle(.grouped)
        .task { refreshDevices() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            refreshDevices()
        }
    }

    private func defaultDeviceLabel(_ name: String?) -> String {
        guard let name, !name.isEmpty else { return AppLS("系统默认") }
        return AppLS("\(name)（系统默认）")
    }

    private func refreshDevices() {
        cameraDevices = MediaDeviceCatalog.cameraDevices()
        defaultInputName = MediaDeviceCatalog.audioInputDevices().first(where: \.isDefault)?.name
        let output = CoreAudioRouteInspector.currentDefaultOutput()
        defaultOutputName = (output.name.isEmpty || output.name == "Unknown") ? nil : output.name
    }
}

/// Leaf view for runtime contention, power/thermal and step-down status (`D36`).
private struct PresenceHealthRowsLeaf: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    let companion: MacCompanionPanelController
    let workspace: MacWorkspaceController

    private var powerSourceSummary: String {
        switch store.hardwareProfile.powerSource {
        case .acPower: AppLS("已接通电源")
        case .battery(let percent?): AppLS("电池供电（\(percent)%）")
        case .battery(nil): AppLS("电池供电")
        case .unknown: AppLS("桌面供电 / 未检测电池")
        }
    }

    private var thermalSummary: String {
        switch store.currentPressure {
        case .nominal: AppLS("温度正常")
        case .fair: AppLS("略微发热")
        case .serious: AppLS("明显发热")
        case .critical: AppLS("温度过高")
        }
    }

    var body: some View {
        if store.isYieldedForAudioContention {
            Label(
                RuntimeCopy.stepDownMessage(
                    .audioContention(source: store.audioContentionSource),
                    supportsReminders: store.supportsReminders
                ),
                systemImage: "phone.fill"
            )
            .font(.caption)
            .foregroundStyle(theme.amber)
        }

        LabeledContent("当前供电与温控状态") {
            Text("\(powerSourceSummary) · \(thermalSummary)")
                .font(.caption)
                .foregroundStyle(store.currentPressure == .nominal ? Color.secondary : theme.amber)
        }

        if let reason = store.stepDownReason {
            LabeledContent {
                if store.pendingAmbientReturnPrompt != nil {
                    Button("回到持续倾听") {
                        try? workspace.confirmReturnToContinuousAmbient()
                        companion.noteExplicitPresenceModeChange(.continuousAmbient)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                } else if store.requiresManualPresenceResume {
                    Button(reason == .headphoneUnplugged ? AppLS("外放继续") : AppLS("继续")) {
                        Task { try? await store.confirmResumePresenceAfterHardBrake() }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            } label: {
                Text(RuntimeCopy.stepDownMessage(reason, supportsReminders: store.supportsReminders))
                    .font(.caption)
                    .foregroundStyle(theme.amber)
            }
        }
    }
}

/// Leaf view for camera capture and desk-presence telemetry (`D36`).
private struct DeskPresenceStatusLeaf: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore

    private var summary: String {
        if !store.isToolChannelUserEnabled(.camera) {
            return AppLS("摄像头通道已手动关闭")
        }
        if store.isCameraBorrowedByTool {
            return AppLS("临时借用中（单帧抓拍）")
        }
        if !store.isCameraPresenceRunning {
            return AppLS("已暂停感知")
        }
        if store.deskPresence.isAway {
            return AppLS("离开桌前（回到桌前自动恢复）")
        }
        switch store.faceOrientation {
        case .facingScreen: return AppLS("在桌前 · 面向屏幕")
        case .turnedAway: return AppLS("在桌前 · 未面向屏幕")
        case .unknown: return store.hardwareCapture.cameraSending ? AppLS("在桌前 · 感知中") : AppLS("已暂停感知")
        }
    }

    var body: some View {
        LabeledContent("当前桌前状态") {
            HStack(spacing: 6) {
                if store.hardwareCapture.cameraSending && !store.isCameraBorrowedByTool {
                    StatusDot(theme.cinnabar)
                } else if store.isCameraBorrowedByTool {
                    StatusDot(theme.amber)
                }
                Text(summary)
                    .font(.caption)
                    .foregroundStyle(store.isCameraBorrowedByTool ? theme.amber : (store.deskPresence.isAway ? theme.jade : .secondary))
            }
        }

        if !store.isToolChannelUserEnabled(.camera) {
            Text("摄像头已在「隐私与权限 → 画面共享」中关闭。")
                .font(.caption)
                .foregroundStyle(theme.amber)
        } else if store.isCameraBorrowedByTool {
            Text("正在临时借用摄像头执行单帧拍照，你的桌前感知偏好仍保持开启，拍完后自动恢复。")
                .font(.caption)
                .foregroundStyle(theme.amber)
        }
    }
}
