import AppKit
import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import SidelampMacMedia
import SwiftUI

struct MacMainWindowView: View {
    @Environment(\.openWindow) private var openWindow
    @Environment(\.dismissWindow) private var dismissWindow
    @Environment(\.openSettings) private var openSettings
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.companionHotKey) private var hotKeys
    @Environment(\.modelDownloads) private var downloads
    @State private var columnVisibility: NavigationSplitViewVisibility = .automatic
    @State private var displayMode: WorkspaceDisplayMode = .conversation
    @State private var showsModelSwitcher = false
    @State private var showsOnboarding = false
    @State private var actionErrorMessage: String?

    let launch: LaunchArguments
    @Bindable var prefs: AppPreferences
    let store: DuplexSessionStore
    let savedModels: SavedModelDirectoryStore
    let companion: MacCompanionPanelController
    @Bindable var workspace: MacWorkspaceController
    let settingsRouter: SettingsNavigationRouter

    var body: some View {
        NavigationSplitView(columnVisibility: $columnVisibility) {
            ConversationSidebarView(
                store: store,
                pinnedIDs: $prefs.pinnedConversationIDs,
                onOpenPerformanceMonitor: openPerformanceMonitor,
                onOpenModelLibrary: { openSettingsPage(.models) },
                onOpenSettings: { openSettingsPage(.general) },
                onNewConversation: { isTemporary in
                    // D31: temporary chat UI is frozen; ordinary ⌘N / sidebar button creates a topic conversation.
                    if isTemporary && store.isLiveNonEnded {
                        actionErrorMessage = AppLS("对话进行中无法新建临时对话，请先结束当前通话或等回答结束。")
                        return
                    }
                    do {
                        try store.createNewConversation(isTemporary: isTemporary)
                    } catch {
                        actionErrorMessage = error.localizedDescription
                    }
                },
                onToggleTemporary: {
                    try? store.toggleTemporaryConversation()
                },
                onDeleteConversation: deleteConversation,
                mediaBridge: workspace.mediaBridge,
                installedModels: modelSwitcherDirectories,
                showsTemporaryChat: false
            )
            .id(prefs.appLanguage)
            .navigationSplitViewColumnWidth(min: 208, ideal: 236, max: 280)
        } detail: {
            LiveWorkspaceView(
                store: store,
                displayMode: $displayMode,
                showsModelSwitcher: $showsModelSwitcher,
                onChooseModelDirectory: chooseModelDirectory,
                onOpenModelLibrary: { openSettingsPage(.models) },
                onCaptureHDScreenFrame: {
                    guard !store.isAppLocked, !store.isScreenLocked else {
                        throw StoreActionRejection.appLocked
                    }
                    guard launch.flagValue("-preview-scenario") == nil,
                          store.isToolChannelUserEnabled(.screen) else { throw CancellationError() }
                    let jpeg = try await workspace.audioHost.captureLiveScreenJPEG(requireActiveSession: false)
                    try Task.checkCancellation()
                    guard !store.isAppLocked, !store.isScreenLocked else {
                        throw StoreActionRejection.appLocked
                    }
                    return jpeg
                },
                onCaptureCameraFrame: {
                    // D32: borrow the camera temporarily without flipping the user's desk-presence preference off.
                    guard launch.flagValue("-preview-scenario") == nil else { throw CancellationError() }
                    return try await workspace.captureCameraFrameWithBorrow()
                },
                onChooseHDImageFrame: {
                    try await MacDesktopActions.chooseHDImageFrame()
                },
                replyFont: prefs.replyFont,
                customReplyFontFamily: prefs.customReplyFontName.isEmpty ? nil : prefs.customReplyFontName,
                defaultDeepThinking: prefs.defaultDeepThinking,
                liveListenMode: $prefs.liveListenMode,
                savedModelFolderName: savedModels.savedO5?.folderName,
                onLoadSavedModel: {
                    Task {
                        let message: String?
                        if savedModels.savedO5 != nil {
                            message = await MacDesktopActions.loadSavedDirectory(store: store, savedStore: savedModels)
                        } else if MacDesktopActions.managedModelDirectory(for: ModelCatalog.omni5) != nil {
                            message = await MacDesktopActions.loadManagedModel(ModelCatalog.omni5, store: store)
                        } else {
                            message = await MacDesktopActions.pickModelDirectory(store: store, savedStore: savedModels)
                        }
                        if let message {
                            actionErrorMessage = message
                        }
                    }
                },
                onReloadModel: {
                    Task {
                        if let message = await MacDesktopActions.reloadCurrentDirectory(store: store, savedStore: savedModels) {
                            actionErrorMessage = message
                        }
                    }
                },
                replayProgress: workspace.progress,
                mediaBridge: workspace.mediaBridge,
                replayBridge: workspace.replayBridge { actionErrorMessage = $0 },
                modelSwitcherDirectories: modelSwitcherDirectories,
                showsContextRing: prefs.showsContextRing,
                openPrivacy: { openSettingsPage(.privacy) },
                visionSharing: visionSharing
            )
            .id(prefs.appLanguage)
            .navigationSplitViewColumnWidth(min: 520, ideal: 940)
        }
        .frame(minWidth: 820, minHeight: 540)
        .modifier(MainWindowTitle(store: store))
        .focusedSceneValue(\.showsModelSwitcher, $showsModelSwitcher)
        .background(MainWindowVisibilityObserver { visible in
            companion.setMainWindowVisible(visible)
        })
        // Single native macOS 26 Toolbar (zero duplicate New/Temp/Redaction buttons; no secondary quietBar).
        .toolbar {
            ToolbarItem(placement: .principal) {
                HStack(spacing: 10) {
                    WorkspaceStatusMenu(
                        store: store,
                        installedModels: modelSwitcherDirectories,
                        activeSceneTitle: prefs.activePersonaTitle,
                        sceneTitles: prefs.personaPresets.map(\.localizedTitle),
                        onSelectScene: { prefs.applyPersonaByTitle($0) },
                        onManageScenes: { openSettingsPage(.conversation) }
                    ) {
                        guard !store.isLiveNonEnded, !store.isGeneratingTurn else { return }
                        showsModelSwitcher = true
                    }
                    WorkspaceDisplayModePicker(store: store, displayMode: $displayMode)
                }
            }

            ToolbarItemGroup(placement: .primaryAction) {
                ContinuousListeningToggle(store: store, workspace: workspace, companion: companion, style: .toolbar)

                // A plain button with a filled/outline icon: a toggle-styled toolbar button fills with the system accent
                // when on, which made a show/hide control the loudest thing in the toolbar.
                Button(action: toggleCompanion) {
                    Label(companion.isVisible ? AppLS("隐藏伴侣浮条") : AppLS("显示伴侣浮条"),
                          systemImage: companion.isVisible ? "pip.fill" : "pip")
                }
                .accessibilityValue(companion.isVisible ? AppLS("已开启") : AppLS("已关闭"))
                .accessibilityAddTraits(companion.isVisible ? .isSelected : [])
                .help("伴侣浮条 (\(hotKeys?.combo.displayString ?? HotKeyCombo.companionDefault.displayString))")

                if store.isDeveloperMode {
                    DiagnosticsLoadButton(store: store, action: openPerformanceMonitor)
                }
            }
        }
        .alert("操作未完成", isPresented: Binding(
            get: { actionErrorMessage != nil },
            set: { if !$0 { actionErrorMessage = nil } }
        ), presenting: actionErrorMessage) { _ in
            Button("好", role: .cancel) {}
        } message: { message in
            Text(message)
        }
        .sheet(isPresented: $showsOnboarding) {
            WelcomeOnboardingSheet(
                store: store,
                directoryAccess: modelSwitcherDirectories,
                onChooseModelDirectory: chooseModelDirectory,
                onComplete: {
                    prefs.hasCompletedOnboarding = true
                    showsOnboarding = false
                }
            )
        }
        .onChange(of: workspace.actionError) { _, error in
            guard let error else { return }
            actionErrorMessage = error
            workspace.actionError = nil
        }
        .onDisappear { store.stopVisionSharing() }
        .onChange(of: store.isLiveNonEnded) { _, _ in
            companion.syncAutoPresence()
        }
        .onChange(of: store.presenceMode) { _, _ in
            companion.syncAutoPresence()
        }
        .onChange(of: store.isDeveloperMode) { _, isDev in
            if !isDev {
                if displayMode == .flow { displayMode = .conversation }
                dismissWindow(id: "performance-monitor")
            }
        }
        .onChange(of: store.activeConversationID) { workspace.reconcileActiveTranscriptionState() }
        .task {
            workspace.reconcileActiveTranscriptionState()
            configureCompanion()
            if launch.contains("-onboarding") || !prefs.hasCompletedOnboarding {
                showsOnboarding = true
            }
            if launch.contains("-perf") { openPerformanceMonitor() }
            #if DEBUG
            if launch.contains("-settings") {
                let requested = MacSettingsView.Page.fromLaunchFlag(launch.flagValue("-settings")) ?? .general
                openSettingsPage(requested == .developer && !store.isDeveloperMode ? .general : requested)
            }
            if launch.contains("-menubar-panel") { openWindow(id: "debug-menubar-panel") }
            #endif
            if let mode = launch.flagValue("-companion") {
                if mode == "collapsed" { companion.show(expanded: false, summonedByUser: true) }
                if mode == "expanded" { companion.show(expanded: true, summonedByUser: true) }
            }
            if prefs.claimModelAutoloadOnLaunch(store: store, hasSavedDirectory: savedModels.savedO5 != nil) {
                if let message = await MacDesktopActions.loadSavedDirectory(store: store, savedStore: savedModels) {
                    actionErrorMessage = message
                }
            } else if prefs.interruptedModelLoad {
                prefs.interruptedModelLoad = false
                actionErrorMessage = AppLS("上次载入模型时应用意外退出。已暂停自动载入，请手动重试或更换模型。")
            }
        }
    }

    private var visionSharing: ContinuousVisionSharing {
        return workspace.continuousVisionSharing(sampling: { prefs.visionSampling },
                                                 report: { actionErrorMessage = $0 })
    }

    private var modelSwitcherDirectories: ModelSwitcherDirectoryAccess {
        ModelSwitcherDirectoryAccess(readFiles: {
            var files: [String: ModelWeightFiles] = [:]
            for profile in store.availableModels {
                if MacDesktopActions.managedModelDirectory(for: profile) != nil
                    || downloads?.hasInMemoryInstalledModel(profile.id) == true {
                    files[profile.id] = .downloaded
                }
            }
            if let saved = savedModels.savedO5 {
                files[ModelCatalog.omni5.id] = .remembered(folderName: saved.folderName, revision: savedModels.associationRevision)
            }
            for (profileID, info) in savedModels.savedSpecialists {
                files[profileID] = .remembered(folderName: info.folderName, revision: savedModels.associationRevision)
            }
            return files
        }, load: { profile, source in
            switch source {
            case .remembered(let folder, let revision):
                if store.residentModelIDs.contains(profile.id) {
                    guard profile.id != store.selectedModel.id else { return nil }
                    do {
                        try await store.switchModel(to: profile)
                        return nil
                    } catch { return error.localizedDescription }
                }
                guard savedModels.associationRevision == revision else {
                    return AppLS("记住的模型目录已变更，请重新选择。")
                }
                if profile.id == ModelCatalog.omni5.id {
                    guard savedModels.savedO5?.folderName == folder else {
                        return AppLS("记住的模型目录已变更，请重新选择。")
                    }
                    return await MacDesktopActions.loadSavedDirectory(store: store, savedStore: savedModels)
                }
                guard savedModels.savedSpecialists[profile.id]?.folderName == folder else {
                    return AppLS("记住的模型目录已变更，请重新选择。")
                }
                return await MacDesktopActions.loadSavedSpecialist(profile, store: store, savedStore: savedModels)
            case .downloaded:
                return await MacDesktopActions.loadManagedModel(profile, store: store)
            }
        })
    }

    private func chooseModelDirectory(expectedProfile: ModelProfile?) {
        Task {
            if let message = await MacDesktopActions.pickModelDirectory(
                store: store, savedStore: savedModels, expectedProfile: expectedProfile) {
                actionErrorMessage = message
            }
        }
    }

    private func openSettingsPage(_ page: MacSettingsView.Page) {
        settingsRouter.requestedPage = page
        openSettings()
        NSApp.activate()
    }

    private func openPerformanceMonitor() {
        openWindow(id: "performance-monitor")
        NSApp.activate()
    }

    private func configureCompanion() {
        companion.configure(
            store: store,
            prefs: prefs,
            workspace: workspace,
            openMainWindow: {
                openWindow(id: "main")
                NSApp.activate()
            },
            onError: { actionErrorMessage = $0 }
        )
    }

    private func deleteConversation(_ id: UUID) {
        do {
            try workspace.deleteConversation(id)
            prefs.pinnedConversationIDs.remove(id)
        } catch {
            actionErrorMessage = error.localizedDescription
        }
    }

    private func toggleCompanion() {
        configureCompanion()
        companion.toggle()
    }
}

// Per-unit state (conversation summaries, the timeline, telemetry) is read only inside these small views.
// When `MacMainWindowView.body` read it directly, every live unit rebuilt the window body and, through its fresh
// closures, re-evaluated the whole sidebar and workspace.

/// The window title follows the open conversation: 今日, 临时对话 or the topic title.
private struct MainWindowTitle: ViewModifier {
    let store: DuplexSessionStore

    private var title: String {
        if store.isViewingAmbientStream { return AppLS("今日") }
        if store.isTemporary { return AppLS("临时对话") }
        let raw = store.conversations.first { $0.id == store.activeConversationID }?.title
        if raw == "新对话" { return AppLS("新对话") }
        if raw == "实时对话" { return AppLS("实时对话") }
        return raw ?? "SideLamp"
    }

    func body(content: Content) -> some View {
        content.navigationTitle(title)
    }
}

/// Developer Mode switch between the conversation and the flow graph, shown once the conversation has history.
private struct WorkspaceDisplayModePicker: View {
    let store: DuplexSessionStore
    @Binding var displayMode: WorkspaceDisplayMode

    var body: some View {
        if store.isDeveloperMode && (!store.timeline.isEmpty || !store.recordings.isEmpty) {
            Picker("工作区视图", selection: $displayMode) {
                Text("对话").tag(WorkspaceDisplayMode.conversation)
                Text("流图").tag(WorkspaceDisplayMode.flow)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .fixedSize()
        }
    }
}

/// Developer Mode toolbar button whose icon is the live load gauge.
private struct DiagnosticsLoadButton: View {
    let store: DuplexSessionStore
    let action: () -> Void

    var body: some View {
        let load = InstrumentText.loadSummary(in: store)
        Button(action: action) {
            LoadGaugeSymbol(fraction: load.fraction, severity: load.severity)
        }
        .help("\(load.help(isDeveloperMode: store.isDeveloperMode)) · 诊断与性能 (⌥⌘P)")
        .accessibilityLabel("诊断与性能")
        .accessibilityValue(load.plainStatus)
    }
}

private struct MainWindowVisibilityObserver: NSViewRepresentable {
    let onChange: @MainActor (Bool) -> Void

    func makeNSView(context: Context) -> ObserverView {
        let view = ObserverView()
        view.onChange = onChange
        return view
    }

    func updateNSView(_ nsView: ObserverView, context: Context) {
        nsView.onChange = onChange
    }

    final class ObserverView: NSView {
        var onChange: (@MainActor (Bool) -> Void)?
        private var observers: [NSObjectProtocol] = []
        private weak var observedWindow: NSWindow?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            clearObservers()
            guard let window else {
                Task { @MainActor in onChange?(false) }
                return
            }
            observedWindow = window
            let center = NotificationCenter.default
            let names: [Notification.Name] = [
                NSWindow.didBecomeKeyNotification,
                NSWindow.didMiniaturizeNotification,
                NSWindow.didDeminiaturizeNotification,
                NSWindow.willCloseNotification
            ]
            for name in names {
                observers.append(center.addObserver(forName: name, object: window, queue: .main) { [weak self] notification in
                    let isVisible = notification.name != NSWindow.didMiniaturizeNotification &&
                        notification.name != NSWindow.willCloseNotification
                    Task { @MainActor in self?.onChange?(isVisible) }
                })
            }
            let visibleNow = window.isVisible && !window.isMiniaturized
            Task { @MainActor in onChange?(visibleNow) }
        }

        private func clearObservers() {
            for observer in observers {
                NotificationCenter.default.removeObserver(observer)
            }
            observers.removeAll()
        }

        isolated deinit {
            for observer in observers {
                NotificationCenter.default.removeObserver(observer)
            }
        }
    }
}
