import AppKit
import AVFoundation
import CoreGraphics
import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import SwiftUI

struct PrivacySettingsPage: View {
    @Environment(\.sidelampTheme) private var theme
    @Bindable var prefs: AppPreferences
    let store: DuplexSessionStore
    var isPreviewScenario = false

    @State private var previewPermissionKind: PermissionPrePromptSheet.PermissionKind?
    @State private var permissions = PermissionSnapshot()
    @State private var onboardingTask: Task<Void, Never>?
    @State private var activeOnboardingStep: OnboardingStep?
    @State private var screenRestartHintVisible = false

    private static let activeToolChannels: [LocalToolChannel] = [.camera, .screen]

    private enum OnboardingStep {
        case microphone, camera, screenRecording
    }

    private var isPreviewOrHeadless: Bool {
        isPreviewScenario
            || Bundle.main.bundleURL.pathExtension != "app"
            || Bundle.main.bundleIdentifier == nil
    }

    fileprivate enum PermissionBadge {
        case granted, notRequested, denied

        var label: String {
            switch self {
            case .granted: AppLS("已授权")
            case .notRequested: AppLS("未申请")
            case .denied: AppLS("未授权")
            }
        }
    }

    /// Read-only TCC status queries (never prompt).
    fileprivate struct PermissionSnapshot {
        var microphone: PermissionBadge = .notRequested
        var camera: PermissionBadge = .notRequested
        var screen: PermissionBadge = .notRequested

        static func read() -> PermissionSnapshot {
            func badge(_ status: AVAuthorizationStatus) -> PermissionBadge {
                switch status {
                case .authorized: .granted
                case .notDetermined: .notRequested
                default: .denied
                }
            }
            return PermissionSnapshot(
                microphone: badge(AVCaptureDevice.authorizationStatus(for: .audio)),
                camera: badge(AVCaptureDevice.authorizationStatus(for: .video)),
                screen: CGPreflightScreenCaptureAccess() ? .granted : .notRequested
            )
        }
    }

    private var trustHeadline: String {
        prefs.offlineMode
            ? AppLS("离线模式已开启，已阻断联网")
            : AppLS("只在这台 Mac 上处理，内容不会离开")
    }

    private var trustSubtitle: String {
        prefs.offlineMode
            ? AppLS("对话、语音和画面理解都在这台 Mac 上完成，已阻断全部外部网络请求。")
            : AppLS("对话、语音和画面理解都在这台 Mac 上完成，不会上传服务器。")
    }

    var body: some View {
        Form {
            Section {
                Label {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(trustHeadline)
                            .font(.headline)
                        Text(trustSubtitle)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                } icon: {
                    Image(systemName: prefs.offlineMode ? "wifi.slash" : "checkmark.shield.fill")
                        .foregroundStyle(theme.jade)
                        .font(.title2)
                }
                .padding(.vertical, 4)
            } header: {
                Text("本地处理")
            }

            Section {
                Toggle("保存我的麦克风原声", isOn: $prefs.retainUserMicAudio)
                Toggle("保存模型回答原声", isOn: $prefs.retainModelVoiceAudio)
            } header: {
                Text("实时会话原声留存")
            } footer: {
                if store.isDeveloperMode {
                    Text("默认保留麦克风与模型回答原声，用于会话回放与本机离线转写；关闭后不再写入对应音轨。诊断追踪可在「开发者」页单独开启。")
                } else {
                    Text("默认保留麦克风与模型回答原声，用于会话回放与本机离线转写；关闭后不再写入对应音轨。")
                }
            }

            Section {
                ForEach(Self.activeToolChannels) { channel in
                    ToolChannelRowLeaf(store: store, channel: channel, cameraDenied: permissions.camera == .denied)
                }
            } header: {
                Text("画面共享")
            } footer: {
                Text("关闭后将停止该来源的共享，直到你重新允许。")
            }

            Section {
                LabeledContent {
                    HStack(spacing: 8) {
                        if onboardingTask != nil {
                            ProgressView()
                                .controlSize(.small)
                            Button("停止") {
                                onboardingTask?.cancel()
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        } else {
                            Button("依次申请") {
                                startSequentialPermissionOnboarding()
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                            .disabled(isPreviewOrHeadless)
                        }
                    }
                } label: {
                    Text("依次申请常用权限")
                    Text("依次申请麦克风、摄像头和屏幕录制权限。")
                }

                if screenRestartHintVisible {
                    Text("已触发屏幕录制授权请求。授权后，macOS 可能需要重启 SideLamp 才会生效。")
                        .font(.caption)
                        .foregroundStyle(theme.amber)
                }

                permissionRow(title: "麦克风", detail: "用于实时语音通话。", status: permissions.microphone, anchor: "Privacy_Microphone", previewKind: nil, isRequesting: activeOnboardingStep == .microphone)
                permissionRow(title: "摄像头", detail: "用于拍照、共享摄像头画面和可选的桌前感知。", status: permissions.camera, anchor: "Privacy_Camera", previewKind: .camera, isRequesting: activeOnboardingStep == .camera)
                permissionRow(title: "屏幕与系统音频录制", detail: "用于截取屏幕或共享窗口、显示器，不采集系统声音。", status: permissions.screen, anchor: "Privacy_ScreenCapture", previewKind: .screenRecording, isRequesting: activeOnboardingStep == .screenRecording)
            } header: {
                Text("系统权限")
            } footer: {
                Text("屏幕录制排在最后，授权后 macOS 可能需要重启 SideLamp 才会生效。")
            }
        }
        .formStyle(.grouped)
        .task { permissions = .read() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            permissions = .read()
        }
        .onDisappear {
            onboardingTask?.cancel()
            onboardingTask = nil
        }
        .sheet(item: $previewPermissionKind) { kind in
            PermissionPrePromptSheet(kind: kind)
        }
    }

    private func startSequentialPermissionOnboarding() {
        guard onboardingTask == nil, !isPreviewOrHeadless else { return }
        screenRestartHintVisible = false
        onboardingTask = Task {
            defer {
                activeOnboardingStep = nil
                onboardingTask = nil
                permissions = .read()
            }

            guard !Task.isCancelled else { return }
            activeOnboardingStep = .microphone
            if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined,
               Bundle.main.object(forInfoDictionaryKey: "NSMicrophoneUsageDescription") != nil {
                _ = await AVCaptureDevice.requestAccess(for: .audio)
            }
            permissions = .read()

            guard !Task.isCancelled else { return }
            activeOnboardingStep = .camera
            if AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined,
               Bundle.main.object(forInfoDictionaryKey: "NSCameraUsageDescription") != nil {
                _ = await AVCaptureDevice.requestAccess(for: .video)
            }
            permissions = .read()

            guard !Task.isCancelled else { return }
            activeOnboardingStep = .screenRecording
            if !CGPreflightScreenCaptureAccess() {
                _ = CGRequestScreenCaptureAccess()
                screenRestartHintVisible = true
            }
            permissions = .read()
        }
    }

    private func statusPill(_ badge: PermissionBadge) -> some View {
        let tint: Color = switch badge {
        case .granted: theme.jade
        case .denied: theme.amber
        case .notRequested: theme.ink2
        }
        let fill: Color = switch badge {
        case .granted: theme.jadeSoft
        case .denied: theme.amberSoft
        case .notRequested: theme.sunken
        }
        return Text(badge.label)
            .font(.caption2.weight(.medium))
            .foregroundStyle(tint)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(fill, in: .capsule)
    }

    private func permissionRow(
        title: LocalizedStringResource,
        detail: LocalizedStringResource,
        status: PermissionBadge,
        anchor: String,
        previewKind: PermissionPrePromptSheet.PermissionKind?,
        isRequesting: Bool
    ) -> some View {
        LabeledContent {
            HStack(spacing: 8) {
                if isRequesting {
                    Text("申请中…")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                statusPill(status)

                if let previewKind, status == .notRequested || status == .denied {
                    Button("说明") {
                        previewPermissionKind = previewKind
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }

                Button("系统设置") {
                    if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)") {
                        NSWorkspace.shared.open(url)
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
        } label: {
            Text(title)
            Text(detail)
        }
    }
}

/// Leaf view for runtime tool-channel status pills (`D36`).
private struct ToolChannelRowLeaf: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    let channel: LocalToolChannel
    let cameraDenied: Bool

    var body: some View {
        let userEnabled = store.isToolChannelUserEnabled(channel)
        let runtimeNote = runtimeStatus(userEnabled: userEnabled)
        Toggle(isOn: Binding(
            get: { store.isToolChannelUserEnabled(channel) },
            set: { store.setToolChannelEnabled(channel, enabled: $0) }
        )) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(title)
                    if let runtimeNote {
                        Text(runtimeNote.label)
                            .font(.caption2.weight(.medium))
                            .foregroundStyle(runtimeNote.tint)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 1)
                            .background(runtimeNote.fill, in: .capsule)
                    }
                }
                Text(userEnabled ? detail : AppLS("已关闭"))
                    .font(.caption)
                    .foregroundStyle(userEnabled ? Color.secondary : theme.ink2)
            }
        }
    }

    private var title: String {
        switch channel {
        case .camera: AppLS("摄像头")
        case .screen: AppLS("屏幕")
        case .microphone: AppLS("麦克风")
        case .systemAudio: AppLS("系统声音")
        }
    }

    private var detail: String {
        switch channel {
        case .camera: AppLS("用于拍照、共享摄像头画面和可选的桌前感知。")
        case .screen: AppLS("用于截取屏幕或共享窗口、显示器，不采集系统声音。")
        case .microphone: AppLS("仅控制工具主动调用麦克风；不会静音或阻止手动语音通话与按住说话。")
        case .systemAudio: AppLS("允许工具使用系统共听音频。")
        }
    }

    private func runtimeStatus(userEnabled: Bool) -> (label: String, tint: Color, fill: Color)? {
        guard userEnabled else {
            return (AppLS("已手动关闭"), theme.ink2, theme.sunken)
        }
        if store.isScreenLocked || store.isAppLocked || store.isToolExecutionLockedOrHardPaused {
            return (AppLS("临时暂停（锁定或暂停）"), theme.amber, theme.amberSoft)
        }
        if store.isYieldedForAudioContention {
            return (AppLS("临时暂停（音频争用）"), theme.amber, theme.amberSoft)
        }
        if channel == .camera && store.isCameraBorrowedByTool {
            return (AppLS("临时借用中（单帧抓拍）"), theme.amber, theme.amberSoft)
        }
        if store.currentPressure == .critical {
            return (AppLS("临时停用（过热保护）"), theme.amber, theme.amberSoft)
        }
        if store.isModelLoaded,
           store.selectedModel.family == .omniDuplex,
           !store.capabilities.allows(.visionStillFrame) {
            return (AppLS("当前模型不含视觉"), theme.ink2, theme.sunken)
        }
        if channel == .camera && cameraDenied {
            return (AppLS("系统未授权"), theme.amber, theme.amberSoft)
        }
        return nil
    }
}
