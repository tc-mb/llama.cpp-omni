import SidelampDesign
import SidelampDuplexCore
import SwiftUI

/// First-run Onboarding sheet matching `docs/product/information-architecture.md` & `privacy-and-compliance.md`.
/// Never requests system permissions upfront; explains on-device guarantees and recommends models by UMA budget.
public struct WelcomeOnboardingSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.sidelampMetrics) private var metrics

    @Environment(\.modelDownloads) private var downloads

    private let store: DuplexSessionStore
    private let directoryAccess: ModelSwitcherDirectoryAccess
    /// Receives the row's profile so the import validates the folder against it (`expectedProfile`).
    private let onChooseModelDirectory: (ModelProfile?) -> Void
    private let onComplete: () -> Void

    @State private var step = 0
    @State private var localFiles: [String: ModelWeightFiles] = [:]
    @State private var usingID: String?
    @State private var failure: String?

    public init(
        store: DuplexSessionStore,
        directoryAccess: ModelSwitcherDirectoryAccess = .init(),
        onChooseModelDirectory: @escaping (ModelProfile?) -> Void,
        onComplete: @escaping () -> Void
    ) {
        self.store = store
        self.directoryAccess = directoryAccess
        self.onChooseModelDirectory = onChooseModelDirectory
        self.onComplete = onComplete
    }

    private var hasActiveDownload: Bool {
        downloads?.statuses.values.contains { $0.isActive } ?? false
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            // Both steps share one layout so the fitted sheet is sized for the taller one at presentation;
            // a sheet does not grow when its content changes.
            ZStack(alignment: .topLeading) {
                promiseStep
                    .frame(maxHeight: .infinity, alignment: .center)
                    .stepVisibility(step == 0)
                modelStep.stepVisibility(step == 1)
            }
            SidelampHairline()
            footer
        }
        .padding(24)
        .frame(idealWidth: metrics.dialogIdealWidth)
        .presentationSizing(.fitted)
        .background(theme.surface)
        .foregroundStyle(theme.ink)
    }

    private var promiseStep: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                BrandMark().frame(width: 42, height: 42)
                VStack(alignment: .leading, spacing: 3) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(L("欢迎使用 \(RuntimeCopy.brandName)"))
                            .font(.title2.weight(.semibold))
                        Text(RuntimeCopy.brandSubtitle)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(theme.ink3)
                    }
                    Text(L("你的 Mac 全天候桌面伴侣"))
                        .font(.callout)
                        .foregroundStyle(theme.ink2)
                }
            }

            VStack(alignment: .leading, spacing: 10) {
                promiseRow(
                    icon: "lock.shield",
                    title: LS("内容只在这台 Mac 上处理"),
                    detail: LS("语音、画面、屏幕内容和个人文件都在这台设备上处理，不会上传到外部服务器。")
                )
                promiseRow(
                    icon: "wifi.slash",
                    title: LS("断网也能照常使用"),
                    detail: LS("模型就绪后，对话、实时语音和看屏都不依赖网络。")
                )
                promiseRow(
                    icon: "slider.horizontal.3",
                    title: LS("一切去向由你掌控"),
                    detail: LS("正在采集什么、参考了什么，全部清晰可见，随时可停。")
                )
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .sidelampCard(cornerRadius: 12)

            Text(L("你在和 AI 模型对话，它可能出错，重要信息请核实。"))
                .font(.caption)
                .foregroundStyle(theme.ink3)
        }
    }

    private var modelStep: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                Text(L("选择模型"))
                    .font(.title3.weight(.semibold))
                Text(deviceLine)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(theme.ink2)
                Text(L("可以先进入界面，下载会在后台继续。系统权限会在首次使用时再说明并请求。"))
                    .font(.caption)
                    .foregroundStyle(theme.ink2)
            }

            VStack(spacing: 8) {
                ForEach(store.availableModels.filter(store.capabilities.supportsLoading).prefix(4)) { model in
                    starterRow(model)
                }
            }

            if let failure {
                Text(failure).font(.caption).foregroundStyle(theme.amber)
            }
        }
        .task {
            localFiles = directoryAccess.readFiles()
            await downloads?.refreshDiskSpace()
        }
        .onChange(of: downloads?.installRevision) { localFiles = directoryAccess.readFiles() }
    }

    /// 「这台设备 · 统一内存 32 GB · 可用空间 84.5 GB」
    private var deviceLine: String {
        var parts = [LS("这台设备"), LS("统一内存 \(ByteCountFormatter.string(fromByteCount: Int64(clamping: store.hardwareProfile.physicalMemoryBytes), countStyle: .memory))")]
        if let free = downloads?.availableDiskBytes {
            parts.append(LS("可用空间 \(ByteCountFormatter.string(fromByteCount: free, countStyle: .file))"))
        }
        return parts.joined(separator: " · ")
    }

    private func starterRow(_ model: ModelProfile) -> some View {
        let fit = store.memoryFit(for: model)
        let files = localFiles[model.id] ?? (downloads?.hasInMemoryInstalledModel(model.id) == true ? .downloaded : nil)
        let resident = store.residentModelIDs.contains(model.id)
        return HStack(alignment: .top, spacing: 10) {
            Image(systemName: model.family.symbolName)
                .foregroundStyle(theme.ink2)
                .frame(width: 20)
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(model.displayName).font(.callout.weight(.medium))
                    Text(model.family.roleTitle(supportsDocumentAttachments: store.supportsDocumentAttachments))
                        .font(.caption2).foregroundStyle(theme.ink2)
                }
                Text(model.summary(supportsDocumentAttachments: store.supportsDocumentAttachments))
                    .font(.caption).foregroundStyle(theme.ink2)
                if fit.level != .fits {
                    Text(fit.summaryText).font(.caption).foregroundStyle(theme.amber)
                }
                if files == nil && !resident {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        ModelDownloadControl(profile: model)
                        if store.capabilities.allows(.localDirectoryImport) {
                            Spacer(minLength: 8)
                            Button(L("从本地目录导入…")) { onChooseModelDirectory(model) }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                        }
                    }
                    .padding(.top, 2)
                }
            }
            Spacer(minLength: 8)
            if resident {
                Text(L("运行中")).font(.caption).foregroundStyle(theme.jade)
            } else if let files {
                VStack(alignment: .trailing, spacing: 4) {
                    Text(L("已在这台设备上")).font(.caption).foregroundStyle(theme.ink2)
                    Button(usingID == model.id ? LS("正在载入…") : LS("直接使用")) { use(model, files: files) }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(usingID != nil || directoryAccess.load == nil
                                  || !(fit.level == .fits || fit.level == .tight))
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .sidelampCard(fill: theme.raised, borderColor: theme.line)
    }

    private func use(_ model: ModelProfile, files: ModelWeightFiles) {
        guard let load = directoryAccess.load else { return }
        usingID = model.id
        failure = nil
        Task {
            defer { usingID = nil }
            if let message = await load(model, files) {
                failure = message
            } else {
                onComplete()
                dismiss()
            }
        }
    }

    static func footerLinks(for config: AppLinks.Configuration = AppLinks.current) -> [(title: String, url: URL)] {
        if config.privacyURL != nil || config.termsURL != nil {
            var items: [(String, URL)] = []
            if let privacy = config.privacyURL { items.append((LS("隐私政策"), privacy)) }
            if let terms = config.termsURL {
                let label = (config.licenseURL == terms && config.privacyURL == nil) ? LS("开源许可") : LS("使用条款")
                items.append((label, terms))
            }
            if config.privacyURL == nil, let home = config.homeURL {
                items.insert((LS("项目主页"), home), at: 0)
            }
            return items
        }
        var items: [(String, URL)] = []
        if let home = config.homeURL { items.append((LS("项目主页"), home)) }
        if let license = config.licenseURL { items.append((LS("开源许可"), license)) }
        if let issues = config.issuesURL { items.append((LS("问题反馈"), issues)) }
        return items
    }

    private var footer: some View {
        let links = Self.footerLinks()
        return HStack(spacing: 10) {
            if !links.isEmpty {
                HStack(spacing: 6) {
                    ForEach(Array(links.enumerated()), id: \.offset) { index, item in
                        if index > 0 { Text("·").foregroundStyle(theme.ink3) }
                        Link(item.title, destination: item.url)
                    }
                }
                .font(.caption)
                .foregroundStyle(theme.ink3)
            }
            Spacer()
            if step == 0 {
                Button(L("下一步：选择模型")) { step = 1 }
                    .sidelampProminentPill()
                    .controlSize(.regular)
            } else {
                Button(L("上一步")) { step = 0 }
                    .buttonStyle(.bordered)
                    .controlSize(.regular)
                // Never blocks on a download: 先不下载 always enters; once one runs, entering keeps it going.
                Button(hasActiveDownload ? LS("进入主窗口") : LS("先不下载")) {
                    onComplete()
                    dismiss()
                }
                .sidelampProminentPill()
                .controlSize(.regular)
            }
        }
    }

    private func promiseRow(icon: String, title: String, detail: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: icon)
                .font(.callout)
                .foregroundStyle(theme.jade)
                .frame(width: 20, height: 20)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.callout.weight(.semibold))
                Text(detail).font(.caption).foregroundStyle(theme.ink2).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

/// Invariant I8 full-window privacy lock overlay: masks content and hides underlying accessibility tree.
public struct AppLockOverlayView: View {
    @Environment(\.sidelampTheme) private var theme
    private let onUnlock: () -> Void

    public init(onUnlock: @escaping () -> Void) {
        self.onUnlock = onUnlock
    }

    public var body: some View {
        VStack(spacing: 16) {
            VStack(spacing: 6) {
                BrandMark().frame(width: 48, height: 48)
                Text(RuntimeCopy.brandFullTitle)
                    .font(.caption)
                    .foregroundStyle(theme.ink3)
            }
            Text(L("\(RuntimeCopy.brandName) 已锁定"))
                .font(.title2.weight(.semibold))
            Text(L("对话内容和附件已隐藏，隐私脱敏对照表也已清空。"))
                .font(.callout)
                .foregroundStyle(theme.ink2)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 380)

            HStack(spacing: 10) {
                Button {
                    onUnlock()
                } label: {
                    Label(L("使用触控 ID / Apple Watch 解锁"), systemImage: "touchid")
                }
                .sidelampProminentPill()
                .controlSize(.large)

                Button(L("密码解锁")) {
                    onUnlock()
                }
                .buttonStyle(.bordered)
                .controlSize(.large)
            }
            .padding(.top, 4)

            Text(L("锁定期间已暂停正在进行的回复。"))
                .font(.caption)
                .foregroundStyle(theme.ink3)
        }
        .padding(32)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(theme.usesThemePaper ? theme.surface : Color(nsColor: .windowBackgroundColor))
        .foregroundStyle(theme.ink)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(L("\(RuntimeCopy.brandName) 已锁定"))
    }
}

/// Pre-permission plain-language explanation modal shown before invoking macOS TCC dialogs.
public struct PermissionPrePromptSheet: View {
    public enum PermissionKind: String, CaseIterable, Identifiable, Sendable {
        case camera = "摄像头"
        case accessibility = "辅助功能"
        case screenRecording = "屏幕录制"
        case photos = "照片图库"
        case calendarReminders = "日历与提醒事项"

        static var activeCases: [PermissionKind] {
            [.camera, .accessibility, .screenRecording, .calendarReminders]
        }

        public var id: String { rawValue }

        public var displayTitle: String {
            switch self {
            case .camera: LS("摄像头")
            case .accessibility: LS("辅助功能")
            case .screenRecording: LS("屏幕录制")
            case .photos: LS("照片图库")
            case .calendarReminders: LS("日历与提醒事项")
            }
        }

        var icon: String {
            switch self {
            case .camera: "camera.fill"
            case .accessibility: "macwindow.on.rectangle"
            case .screenRecording: "rectangle.inset.filled.and.person.filled"
            case .photos: "photo.on.rectangle.angled"
            case .calendarReminders: "calendar"
            }
        }

        var explanation: String {
            switch self {
            case .camera:
                LS("用于桌前感知、单次拍照和开麦时共享摄像头。桌前感知与持续画面仅在本机处理，不保存；主动发送的单张照片可随会话保存。")
            case .accessibility:
                LS("开启后，它可以在你需要时读取当前窗口的文字，并自动跳过密码框。内容只在这台 Mac 上处理。")
            case .screenRecording:
                LS("开启后，它可以查看你指定的窗口或屏幕区域，采集中界面会持续亮起红点提示。")
            case .photos:
                LS("开启后，它可以帮你找图、分拣截屏或从连拍中选出最清晰的一张。照片不会离开这台 Mac，清理仅移入“最近删除”。")
            case .calendarReminders:
                LS("开启后，它可以帮你查看日程或起草待办，任何改动前都会先让你确认。")
            }
        }

        var settingsAnchor: String {
            switch self {
            case .camera: "Privacy_Camera"
            case .accessibility: "Privacy_Accessibility"
            case .screenRecording: "Privacy_ScreenCapture"
            case .photos: "Privacy_Photos"
            case .calendarReminders: "Privacy_Calendars"
            }
        }
    }

    @Environment(\.dismiss) private var dismiss
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.sidelampMetrics) private var metrics
    private let allowsSwitching: Bool
    @State private var kind: PermissionKind

    public init(kind: PermissionKind = .accessibility, allowsSwitching: Bool = false) {
        self.allowsSwitching = allowsSwitching
        _kind = State(initialValue: kind)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Image(systemName: kind.icon)
                    .font(.title3)
                    .foregroundStyle(theme.jade)
                VStack(alignment: .leading, spacing: 2) {
                    Text(L("首次使用前说明 · \(kind.displayTitle)"))
                        .font(.headline)
                    Text(L("只在这台 Mac 上处理，暂不开启不影响其他功能"))
                        .font(.caption)
                        .foregroundStyle(theme.ink2)
                }
                Spacer()
            }

            if allowsSwitching {
                Picker(L("权限类型"), selection: $kind) {
                    ForEach(PermissionKind.activeCases) { item in
                        Text(item.displayTitle).tag(item)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }

            Text(kind.explanation)
                .font(.callout)
                .foregroundStyle(theme.ink)
                .fixedSize(horizontal: false, vertical: true)
                .padding(12)
                .frame(maxWidth: .infinity, alignment: .leading)
                .sidelampCard()

            HStack(spacing: 10) {
                Spacer()
                Button(L("暂不开启")) { dismiss() }
                    .buttonStyle(.bordered)
                    .controlSize(.regular)
                    .keyboardShortcut(.cancelAction)
                Button(L("前往系统设置授权")) {
                    if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(kind.settingsAnchor)") {
                        NSWorkspace.shared.open(url)
                    }
                    dismiss()
                }
                .sidelampProminentPill()
                .controlSize(.regular)
            }
        }
        .padding(20)
        .frame(idealWidth: metrics.dialogIdealWidth)
        .presentationSizing(.fitted)
        .background(theme.surface)
        .foregroundStyle(theme.ink)
    }
}

#if DEBUG
#Preview("首次引导", traits: .sizeThatFitsLayout) {
    PreviewStage(.noModel) { WelcomeOnboardingSheet(store: $0, directoryAccess: .preview, onChooseModelDirectory: { _ in }, onComplete: {}) }
}

#Preview("应用锁", traits: .fixedLayout(width: 720, height: 480)) {
    PreviewStage(.ready) { _ in AppLockOverlayView(onUnlock: {}) }
}

#Preview("权限预提示", traits: .sizeThatFitsLayout) {
    PreviewStage(.ready) { _ in PermissionPrePromptSheet() }
}
#endif

private extension View {
    /// Keeps a hidden onboarding step in the layout (for sheet sizing) but out of sight, hit testing and VoiceOver.
    func stepVisibility(_ visible: Bool) -> some View {
        opacity(visible ? 1 : 0)
            .allowsHitTesting(visible)
            .accessibilityHidden(!visible)
    }
}
