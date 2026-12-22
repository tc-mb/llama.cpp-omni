import AppKit
import ServiceManagement
import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import SidelampMacMedia
import SwiftUI

struct MacSettingsView: View {
    enum Page: String, CaseIterable, Identifiable {
        case general = "通用"
        case appearance = "外观"
        case conversation = "对话与场景"
        case voiceAndDevices = "语音与设备"
        case models = "模型"
        case privacy = "隐私与权限"
        case storage = "存储与数据"
        case developer = "开发者"
        case about = "关于"

        var id: String { rawValue }

        static func visiblePages(isDeveloperMode: Bool) -> [Page] {
            isDeveloperMode ? allCases : allCases.filter { $0 != .developer }
        }

        static func fromLaunchFlag(_ raw: String?) -> Page? {
            guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
                  !raw.isEmpty, !raw.hasPrefix("-") else { return nil }
            switch raw {
            case "general": return .general
            case "appearance": return .appearance
            case "conversation", "personalization": return .conversation
            case "voice", "voiceanddevices", "live": return .voiceAndDevices
            case "models", "model": return .models
            case "privacy", "permissions": return .privacy
            case "storage", "data": return .storage
            case "developer", "dev": return .developer
            case "about": return .about
            default: return nil
            }
        }

        var displayTitle: LocalizedStringResource {
            switch self {
            case .general: "通用"
            case .appearance: "外观"
            case .conversation: "对话与场景"
            case .voiceAndDevices: "语音与设备"
            case .models: "模型"
            case .privacy: "隐私与权限"
            case .storage: "存储与数据"
            case .developer: "开发者"
            case .about: "关于"
            }
        }

        var localizedTitle: String {
            switch self {
            case .general: AppLS("通用")
            case .appearance: AppLS("外观")
            case .conversation: AppLS("对话与场景")
            case .voiceAndDevices: AppLS("语音与设备")
            case .models: AppLS("模型")
            case .privacy: AppLS("隐私与权限")
            case .storage: AppLS("存储与数据")
            case .developer: AppLS("开发者")
            case .about: AppLS("关于")
            }
        }

        var symbolName: String {
            switch self {
            case .general: "gearshape"
            case .appearance: "paintpalette"
            case .conversation: "text.bubble"
            case .voiceAndDevices: "waveform"
            case .models: "cpu"
            case .privacy: "checkmark.shield"
            case .storage: "externaldrive"
            case .developer: "hammer"
            case .about: "info.circle"
            }
        }
    }

    @Environment(\.openWindow) private var openWindow
    @Environment(\.modelDownloads) private var downloads
    @Environment(\.companionHotKey) private var hotKeys
    @State private var actionErrorMessage: String?
    @State private var resetRevision = 0

    @Bindable var prefs: AppPreferences
    @Bindable var store: DuplexSessionStore
    let savedModels: SavedModelDirectoryStore
    let companion: MacCompanionPanelController
    let lifecycleMonitor: MacSystemLifecycleMonitor
    let workspace: MacWorkspaceController
    @Bindable var settingsRouter: SettingsNavigationRouter
    var isPreviewScenario = false
    var onKeepInMenuBarChanged: ((Bool) -> Void)? = nil

    var body: some View {
        NavigationSplitView(columnVisibility: .constant(.all)) {
            List(Page.visiblePages(isDeveloperMode: store.isDeveloperMode), selection: $settingsRouter.selectedPage) { item in
                Label(item.displayTitle, systemImage: item.symbolName)
                    .tag(item)
            }
            .listStyle(.sidebar)
            .frame(minWidth: 224)
            .navigationSplitViewColumnWidth(min: 224, ideal: 240, max: 264)
            .toolbar(removing: .sidebarToggle)
        } detail: {
            detailContent
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .navigationTitle(settingsRouter.selectedPage.localizedTitle)
        }
        .id(prefs.appLanguage)
        .frame(minWidth: 760, idealWidth: 824, maxWidth: 960, minHeight: 620, idealHeight: 660)
        .alert("操作未完成", isPresented: Binding(
            get: { actionErrorMessage != nil },
            set: { if !$0 { actionErrorMessage = nil } }
        ), presenting: actionErrorMessage) { _ in
            Button("好", role: .cancel) {}
        } message: { message in
            Text(message)
        }
        .onAppear {
            applyRequestedPageIfNeeded()
            clampSelectionIfNeeded(isDeveloperMode: store.isDeveloperMode)
        }
        .onChange(of: settingsRouter.requestedPage) { _, _ in
            applyRequestedPageIfNeeded()
            clampSelectionIfNeeded(isDeveloperMode: store.isDeveloperMode)
        }
        .onChange(of: store.isDeveloperMode) { _, isDev in
            clampSelectionIfNeeded(isDeveloperMode: isDev)
        }
    }

    private func applyRequestedPageIfNeeded() {
        if let target = settingsRouter.requestedPage {
            settingsRouter.selectedPage = target
            settingsRouter.requestedPage = nil
        }
    }

    private func clampSelectionIfNeeded(isDeveloperMode: Bool) {
        if !isDeveloperMode, settingsRouter.selectedPage == .developer {
            settingsRouter.selectedPage = .general
        }
    }

    @ViewBuilder
    private var detailContent: some View {
        switch settingsRouter.selectedPage {
        case .general:
            GeneralSettingsPage(prefs: prefs, store: store, resetRevision: resetRevision)
        case .appearance:
            AppearanceSettingsPage(prefs: prefs)
        case .conversation:
            ConversationSettingsPage(
                prefs: prefs,
                store: store,
                onReportError: { actionErrorMessage = $0 }
            )
        case .voiceAndDevices:
            VoiceAndDevicesSettingsPage(
                prefs: prefs,
                store: store,
                companion: companion,
                workspace: workspace
            )
        case .models:
            ModelSettingsPage(
                prefs: prefs,
                store: store,
                savedModels: savedModels,
                onChooseModelDirectory: { chooseModelDirectory(expectedProfile: nil) },
                onChooseModelDirectoryForProfile: { chooseModelDirectory(expectedProfile: $0) },
                onLoadSavedModel: loadSavedModel,
                onReloadModel: reloadModel,
                onUnloadModel: unloadModel,
                onOpenPerformanceMonitor: openPerformanceMonitor,
                onReportError: { actionErrorMessage = $0 }
            )
        case .privacy:
            PrivacySettingsPage(
                prefs: prefs,
                store: store,
                isPreviewScenario: isPreviewScenario
            )
        case .storage:
            StorageAndDataSettingsPage(
                prefs: prefs,
                store: store,
                savedModels: savedModels,
                onDeleteConversation: { try workspace.deleteConversation($0, immediately: true) },
                onClearAmbientStream: { try workspace.clearAmbientStream() },
                onClearAllConversations: clearAllConversations,
                onResetAllSettings: resetAllSettings
            )
        case .developer:
            DeveloperSettingsPage(
                prefs: prefs,
                store: store,
                workspace: workspace,
                onOpenPerformanceMonitor: openPerformanceMonitor
            )
        case .about:
            AboutSettingsPage()
        }
    }

    private func chooseModelDirectory(expectedProfile: ModelProfile? = nil) {
        Task {
            if let message = await MacDesktopActions.pickModelDirectory(
                store: store,
                savedStore: savedModels,
                expectedProfile: expectedProfile
            ) {
                actionErrorMessage = message
            }
        }
    }

    private func loadSavedModel() {
        Task {
            if let message = await MacDesktopActions.loadSavedDirectory(store: store, savedStore: savedModels) {
                actionErrorMessage = message
            }
        }
    }

    private func reloadModel() {
        Task {
            if let message = await MacDesktopActions.reloadCurrentDirectory(store: store, savedStore: savedModels) {
                actionErrorMessage = message
            }
        }
    }

    private func unloadModel() {
        Task {
            do {
                try await store.unloadModel()
            } catch {
                actionErrorMessage = error.localizedDescription
            }
        }
    }

    private func openPerformanceMonitor() {
        openWindow(id: "performance-monitor")
        NSApp.activate()
    }

    private func clearAllConversations() throws {
        try workspace.clearAllConversations(makeTemporary: false)
        downloads?.networkLog.clear()
        prefs.pinnedConversationIDs.removeAll()
        prefs.globalPreferences = []
    }

    private func resetAllSettings() {
        guard !store.isLiveNonEnded, !store.isGeneratingTurn else { return }
        prefs.resetToDefaults()
        if !isPreviewScenario {
            savedModels.clearAll()
            if let hotKeys, hotKeys.combo != .companionDefault {
                hotKeys.rebind(to: .companionDefault)
            }
            if Bundle.main.bundleURL.pathExtension == "app", SMAppService.mainApp.status == .enabled {
                try? SMAppService.mainApp.unregister()
            }
        }
        store.isDeveloperMode = prefs.savedDeveloperMode()
        store.idleTimeoutSeconds = prefs.idleTimeoutSeconds
        store.customSystemPrompt = prefs.effectiveLiveSystemPrompt
        store.liveSceneTitle = prefs.activePersonaTitle
        store.offlineMode = prefs.offlineMode
        if prefs.offlineMode { downloads?.pauseAll() }
        store.backupOn = prefs.iCloudSyncEnabled
        store.proactivityLevel = prefs.proactivityLevel
        workspace.syncAudioRetention(prefs.audioRetentionPolicy)
        store.autoBargeInEnabled = prefs.autoBargeInEnabled
        store.autoBargeInThreshold = prefs.autoBargeInThreshold
        workspace.refreshFiveStepToken2WavAvailability()
        workspace.diagnosticTraceEnabled = !isPreviewScenario && (DuplexTraceCapturePolicy.environmentOverride() ?? prefs.diagnosticTraceEnabled)
        workspace.syncAutoYieldOnContention(prefs.autoYieldOnMeetingContention)
        store.idleAutoUnloadPolicy = prefs.idleAutoUnloadPolicy
        store.ambient24hTextRecall = prefs.ambient24hTextRecall
        store.setPushToListen(prefs.liveListenMode == "pushToListen")
        try? store.setPresenceSensingEnabled(false)
        for channel in LocalToolChannel.allCases {
            store.setToolChannelEnabled(channel, enabled: true)
        }
        store.setPresenceMode(.standby)
        store.restoreSavedTuning(preset: prefs.preset, params: prefs.tuningParams)
        companion.autoShowInBackground = prefs.autoShowCompanionInBackground
        companion.updateTheme(surfaceID: prefs.surfaceID, accentID: prefs.accentID, appearance: prefs.appearance)
        onKeepInMenuBarChanged?(prefs.keepInMenuBar)
        lifecycleMonitor.preventDisplaySleep = prefs.preventDisplaySleepDuringLive
        resetRevision &+= 1
    }
}

#if DEBUG
private struct MacSettingsPreviewHost: View {
    @State private var prefs = AppPreferences(launch: LaunchArguments(arguments: []), defaults: nil)
    @State private var savedModels = SavedModelDirectoryStore(defaults: nil)
    @State private var companion = MacCompanionPanelController()
    @State private var lifecycleMonitor = MacSystemLifecycleMonitor()
    @State private var router: SettingsNavigationRouter
    let store: DuplexSessionStore
    let workspace: MacWorkspaceController
    let isDeveloperMode: Bool

    init(store: DuplexSessionStore, initialPage: MacSettingsView.Page, isDeveloperMode: Bool) {
        self.store = store
        let nav = SettingsNavigationRouter()
        nav.selectedPage = initialPage
        _router = State(initialValue: nav)
        self.isDeveloperMode = isDeveloperMode
        self.workspace = MacWorkspaceController(
            store: store,
            audioHost: MacAudioHost(recordingsDirectory: FileManager.default.temporaryDirectory),
            diagnosticTraceEnabled: false
        )
    }

    var body: some View {
        MacSettingsView(
            prefs: prefs,
            store: store,
            savedModels: savedModels,
            companion: companion,
            lifecycleMonitor: lifecycleMonitor,
            workspace: workspace,
            settingsRouter: router,
            isPreviewScenario: true
        )
        .onAppear {
            store.isDeveloperMode = isDeveloperMode
        }
    }
}

#Preview("设置 · 通用", traits: .fixedLayout(width: 824, height: 660)) {
    PreviewStage(.ready) { MacSettingsPreviewHost(store: $0, initialPage: .general, isDeveloperMode: false) }
}

#Preview("设置 · 对话与场景", traits: .fixedLayout(width: 824, height: 660)) {
    PreviewStage(.ready) { MacSettingsPreviewHost(store: $0, initialPage: .conversation, isDeveloperMode: false) }
}

#Preview("设置 · 开发者", traits: .fixedLayout(width: 824, height: 660)) {
    PreviewStage(.ready) { MacSettingsPreviewHost(store: $0, initialPage: .developer, isDeveloperMode: true) }
}
#endif
