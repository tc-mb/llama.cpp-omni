import AppKit
import Foundation
import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import SidelampMacMedia
import Observation
import OSLog
import SwiftUI

struct LaunchArguments {
    let arguments: [String]

    init(arguments: [String] = ProcessInfo.processInfo.arguments) {
        self.arguments = arguments
    }

    func flagValue(_ flag: String) -> String? {
        guard let index = arguments.firstIndex(of: flag), arguments.indices.contains(index + 1) else { return nil }
        return arguments[index + 1]
    }

    func contains(_ flag: String) -> Bool {
        arguments.contains(flag)
    }
}

@MainActor
@Observable
final class SettingsNavigationRouter {
    var selectedPage: MacSettingsView.Page = .general
    var requestedPage: MacSettingsView.Page?
}

final class SidelampAppDelegate: NSObject, NSApplicationDelegate {
    static var keepsRunningInMenuBar = true
    static var onWillTerminate: (@MainActor () -> Void)?
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        !Self.keepsRunningInMenuBar
    }
    func applicationWillTerminate(_ notification: Notification) {
        Self.onWillTerminate?()
    }
}

#if !SIDELAMP_BRIDGE_CHECK
@main
#endif
struct SidelampApp: App {
    @NSApplicationDelegateAdaptor(SidelampAppDelegate.self) private var delegate
    private let launch = LaunchArguments()
    private let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "dev.icebluesakura.sidelamp.macos",
        category: "App"
    )
    @State private var prefs: AppPreferences
    @State private var store: DuplexSessionStore
    @State private var savedModels: SavedModelDirectoryStore
    @State private var workspace: MacWorkspaceController
    @State private var companion = MacCompanionPanelController()
    @State private var lifecycleMonitor = MacSystemLifecycleMonitor()
    @State private var settingsRouter = SettingsNavigationRouter()
    @State private var switchGuard: GenerationSwitchGuard
    @State private var hotKeys: GlobalHotKeyCenter
    @State private var downloads: ModelDownloadCenter
    @State private var showsMenuBarItem = true

    /// Application Support/Sidelamp directory excluded from whole-machine backups (`system-integration.md`).
    private static func prepareSupportDirectory() -> URL {
        var directory = MacDesktopActions.appSupportDirectory()
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? directory.setResourceValues(values)
        return directory
    }

    private static let verifiedCapabilities: Set<RuntimeCapability> = [
        .liveVoice, .duplexTextInject, .autoBargeIn, .visionStillFrame, .screenSharing,
        .turnBasedText, .turnBasedVisionDocs, .localDirectoryImport
    ]

    init() {
        AppLinks.configure(.openSourceRepository(
            home: URL(string: "https://github.com/tc-mb/llama.cpp-omni")!,
            issues: URL(string: "https://github.com/tc-mb/llama.cpp-omni/issues")!,
            license: URL(string: "https://github.com/tc-mb/llama.cpp-omni/blob/master/LICENSE")!
        ))
        let launch = LaunchArguments()
        #if DEBUG
        // Cocoa reads launch arguments as `-key value` pairs and opens any argument left over as a file, which skips the
        // default main window: `-dev -settings voice` pairs `-dev` with `-settings` and leaves `voice` as a "file".
        // Sidelamp opens no documents, so the DEBUG flags never mean files.
        UserDefaults.standard.register(defaults: ["NSTreatUnknownArgumentsAsOpen": "NO"])
        // `-preview-scenario <name>`: seed the real app from the preview fixtures (in-memory store, no
        // persistence, no saved-preference writes) so window chrome, HUD and menu bar can be checked per state.
        let previewScenario = launch.flagValue("-preview-scenario").flatMap(PreviewScenario.init(rawValue:))
        let isPreviewScenario = previewScenario != nil
        let preferenceDefaults: UserDefaults? = isPreviewScenario ? nil : .standard
        #else
        let isPreviewScenario = false
        let preferenceDefaults = UserDefaults.standard
        #endif
        let initialPrefs = AppPreferences(launch: launch, defaults: preferenceDefaults)
        let omniAdapter = OmniDuplexAdapter()
        let turnBasedAdapter = LlamaTurnBasedAdapter()
        let runtime = DualEngineRuntimeRouter(omni: omniAdapter, turnBased: turnBasedAdapter)
        if !isPreviewScenario {
            let omniInterrupted = OmniDuplexAdapter.loadMarker.consume()
            let specialistInterrupted = !turnBasedAdapter.consumeInterruptedLoadTags().isEmpty
            initialPrefs.interruptedModelLoad = omniInterrupted || specialistInterrupted
        }
        #if DEBUG
        if isPreviewScenario {
            initialPrefs.autoLoadLastModelOnLaunch = false
            if !launch.contains("-onboarding") { initialPrefs.hasCompletedOnboarding = true }
        }
        #endif
        _prefs = State(initialValue: initialPrefs)
        let initialSavedModels = SavedModelDirectoryStore(defaults: preferenceDefaults)
        _savedModels = State(initialValue: initialSavedModels)

        let initialCompanion = MacCompanionPanelController()
        initialCompanion.autoShowInBackground = initialPrefs.autoShowCompanionInBackground
        _companion = State(initialValue: initialCompanion)

        let initialMonitor = MacSystemLifecycleMonitor()
        initialMonitor.preventDisplaySleep = initialPrefs.preventDisplaySleepDuringLive
        _lifecycleMonitor = State(initialValue: initialMonitor)

        let conversationsDirectory = MacDesktopActions.conversationsDirectory()
        let supportDirectory = Self.prepareSupportDirectory()
        let ambientRecallURL = supportDirectory.appendingPathComponent("ambient-recall.json", isDirectory: false)

        let audioHost = MacAudioHost(
            recordingsDirectory: MacDesktopActions.recordingsDirectory(),
            conversationsDirectory: conversationsDirectory,
            trackRetentionPolicy: MacAudioHostAdapter.mapRetention(initialPrefs.audioRetentionPolicy)
        )
        audioHost.autoYieldAmbientOnContention = initialPrefs.autoYieldOnMeetingContention
        let mediaHostAdapter = MacAudioHostAdapter(audioHost: audioHost)

        func makeProductionStore() -> DuplexSessionStore {
            DuplexSessionStore(
                runtime: runtime,
                mediaHost: mediaHostAdapter,
                platformVerified: Self.verifiedCapabilities,
                conversationsDirectory: conversationsDirectory,
                remindersPersistenceURL: nil,
                systemReminderSync: nil,
                ambientRecallPersistenceURL: ambientRecallURL
            )
        }
        #if DEBUG
        let createdStore = previewScenario.map {
            PreviewFixtures.makeStore($0, platformVerified: Self.verifiedCapabilities)
        } ?? makeProductionStore()
        if let previewScenario {
            Task { await PreviewFixtures.seedAsync(previewScenario, into: createdStore) }
        }
        #else
        let createdStore = makeProductionStore()
        #endif
        createdStore.isDeveloperMode = initialPrefs.savedDeveloperMode()
        #if DEBUG
        if launch.contains("-dev") {
            createdStore.isDeveloperMode = true
        }
        #endif
        createdStore.idleTimeoutSeconds = initialPrefs.idleTimeoutSeconds
        createdStore.customSystemPrompt = initialPrefs.effectiveLiveSystemPrompt
        createdStore.liveSceneTitle = initialPrefs.activePersonaTitle
        createdStore.offlineMode = initialPrefs.offlineMode
        createdStore.backupOn = initialPrefs.iCloudSyncEnabled
        createdStore.proactivityLevel = initialPrefs.proactivityLevel
        createdStore.audioRetention = initialPrefs.audioRetentionPolicy
        createdStore.autoBargeInEnabled = initialPrefs.autoBargeInEnabled
        createdStore.autoBargeInThreshold = initialPrefs.autoBargeInThreshold
        createdStore.setPushToListen(initialPrefs.liveListenMode == "pushToListen")
        createdStore.idleAutoUnloadPolicy = initialPrefs.idleAutoUnloadPolicy
        createdStore.ambient24hTextRecall = initialPrefs.ambient24hTextRecall
        createdStore.onAttentionNoteConfirmed = { [weak initialPrefs] note in
            initialPrefs?.appendAttentionNoteToActivePersona(note)
        }
        createdStore.onPreferenceConfirmed = { [weak initialPrefs] pref in
            guard let initialPrefs, !initialPrefs.globalPreferences.contains(pref) else { return }
            initialPrefs.globalPreferences.append(pref)
        }
        createdStore.restoreSavedTuning(preset: initialPrefs.preset, params: initialPrefs.tuningParams)
        if !isPreviewScenario {
            for channel in initialPrefs.userDisabledToolChannels {
                createdStore.setToolChannelEnabled(channel, enabled: false)
            }
        }
        if !isPreviewScenario, initialPrefs.presenceSensingEnabled {
            do {
                try createdStore.setPresenceSensingEnabled(true, deviceUniqueID: initialPrefs.preferredCameraDeviceID)
            } catch {
                initialPrefs.presenceSensingEnabled = false
            }
        }

        if !isPreviewScenario {
            initialMonitor.hardwareProbe.startObserving(store: createdStore)
        }
        if !isPreviewScenario {
            initialMonitor.startObserving(store: createdStore, audioHost: audioHost)
        }

        runtime.onSystemPressureChanged = { [weak createdStore] level in
            Task { await createdStore?.applySystemPressure(level) }
        }
        turnBasedAdapter.weightResolver = { [weak initialSavedModels] profile in
            if let remembered = initialSavedModels?.peekSpecialistLocation(for: profile.id) {
                return remembered
            }
            if let managed = MacDesktopActions.managedModelDirectory(for: profile) {
                return LlamaTurnBasedAdapter.discoverWeights(in: managed, for: profile)
            }
            return nil
        }
        turnBasedAdapter.tuningParamsProvider = { [weak createdStore] in
            createdStore?.params ?? .forPreset(.balanced)
        }
        runtime.o5LoadOptionsProvider = { [weak initialPrefs] in
            initialPrefs?.o5LoadOptions ?? .init()
        }
        runtime.omniBundleRequestProvider = { [weak createdStore, weak initialSavedModels] in
            guard let createdStore else { return nil }
            if let initialSavedModels, initialSavedModels.savedO5 != nil,
               let directory = try? initialSavedModels.resolveDirectoryURL() {
                if let validation = try? OmniDuplexAdapter.validateOmniDirectory(directory) {
                    return BundleLoadRequest(
                        directoryURL: directory,
                        modelFilename: validation.modelFilename,
                        params: createdStore.params,
                        enableVision: validation.hasVisionWeights
                    )
                }
                directory.stopAccessingSecurityScopedResource()
            }
            if let managed = MacDesktopActions.managedModelDirectory(for: ModelCatalog.omni5),
               let validation = try? OmniDuplexAdapter.validateOmniDirectory(managed) {
                return BundleLoadRequest(
                    directoryURL: managed,
                    modelFilename: validation.modelFilename,
                    params: createdStore.params,
                    enableVision: validation.hasVisionWeights
                )
            }
            return nil
        }

        let diagnosticTraceEnabled = !isPreviewScenario && (DuplexTraceCapturePolicy.environmentOverride() ?? initialPrefs.diagnosticTraceEnabled)
        let createdWorkspace = MacWorkspaceController(
            store: createdStore,
            audioHost: audioHost,
            diagnosticTraceEnabled: diagnosticTraceEnabled
        )
        createdWorkspace.hasPersonaOverrideProvider = { [weak initialPrefs] in
            guard let initialPrefs else { return false }
            let defaultID = PersonaPresetItem.defaults.first?.id
            let nonDefaultPersona = initialPrefs.selectedPersonaID != defaultID
            return nonDefaultPersona || initialPrefs.effectiveLiveSystemPrompt != PersonaPresetItem.composeLiveSystemPrompt()
        }
        createdWorkspace.preferredCameraDeviceIDProvider = { [weak initialPrefs] in
            initialPrefs?.preferredCameraDeviceID
        }
        createdWorkspace.checkToken2WavAvailability = { [weak runtime, weak initialSavedModels] in
            guard !isPreviewScenario else {
                return O5Token2WavAvailability(fiveStep: false, tenStep: true, directPromptCacheSteps: nil)
            }
            if let loadedDir = runtime?.omni.loadedRequest?.directoryURL {
                return OmniLiveEngine.token2WavAvailability(in: loadedDir)
            }
            if let initialSavedModels, initialSavedModels.savedO5 != nil,
               let dir = try? initialSavedModels.resolveDirectoryURL() {
                defer { dir.stopAccessingSecurityScopedResource() }
                return OmniLiveEngine.token2WavAvailability(in: dir)
            }
            if let managed = MacDesktopActions.managedModelDirectory(for: ModelCatalog.omni5) {
                return OmniLiveEngine.token2WavAvailability(in: managed)
            }
            return O5Token2WavAvailability(fiveStep: false, tenStep: true, directPromptCacheSteps: nil)
        }
        createdWorkspace.refreshFiveStepToken2WavAvailability()
        turnBasedAdapter.attachmentDataProvider = { [weak createdWorkspace] attachment in
            guard let asset = attachment.asset else { return nil }
            return createdWorkspace?.loadAttachmentImageData(asset)
        }
        initialMonitor.onWillLock = { [weak createdWorkspace] in
            createdWorkspace?.suppressDiagnosticsImmediatelyForSecurityBoundary()
        }
        initialMonitor.onDidStopHardwareForLock = { [weak createdWorkspace] in
            createdWorkspace?.flushDiagnosticsAfterSecurityBoundary()
        }
        SidelampAppDelegate.onWillTerminate = { [weak createdWorkspace, runtime] in
            createdWorkspace?.flushDiagnosticsForTermination()
            // Serialize native teardown/destroy off the main thread without blocking UI (serial inference executor).
            Task { await runtime.abortAndTerminate() }
        }
        // Pre-configure companion HUD before registering the global hotkey so cold-start presses never show an empty panel.
        initialCompanion.configure(
            store: createdStore,
            prefs: initialPrefs,
            workspace: createdWorkspace,
            openMainWindow: {
                NSApp.activate()
            }
        )
        _workspace = State(initialValue: createdWorkspace)
        _store = State(initialValue: createdStore)
        _switchGuard = State(initialValue: GenerationSwitchGuard(
            store: createdStore, defaults: preferenceDefaults
        ))
        let initialHotKeys = GlobalHotKeyCenter(defaults: preferenceDefaults)
        initialHotKeys.onPress = { [weak initialCompanion] in initialCompanion?.toggle() }
        _hotKeys = State(initialValue: initialHotKeys)

        // Managed downloads: 3-host verified catalog, offline-blocked (`I3`), logged (`I7`).
        #if DEBUG
        let previewDownloads = isPreviewScenario ? PreviewFixtures.makeDownloadCenter(store: createdStore) : nil
        if let previewDownloads { Task { await PreviewFixtures.seedDownloads(previewDownloads) } }
        #else
        let previewDownloads: ModelDownloadCenter? = nil
        #endif
        _downloads = State(initialValue: previewDownloads ?? ModelDownloadCenter(
            manifests: ModelDownloadCatalog.manifests,
            transport: URLSessionModelDownloadTransport(modelsRoot: MacDesktopActions.managedModelsDirectory()),
            networkLog: NetworkActivityLog(persistenceURL: supportDirectory.appendingPathComponent("network-log.json")),
            isOffline: { [weak createdStore] in createdStore?.offlineMode ?? true }
        ))
    }

    private var menuBarPresenceState: SidelampMenuBarIcon.PresenceState {
        // L1 invariant: drive the menu bar icon from authoritative `isActivelyCapturing` (`A-H10`).
        // A focused call keeps its own state, also while muted or paused, so VoiceOver does not call it listening or standby.
        if store.isVoiceSession, store.liveSessionKind == .focusedCall {
            return .liveCall(isCapturing: store.isActivelyCapturing)
        }
        if store.isActivelyCapturing {
            return .continuous(isCapturing: true)
        }
        switch store.presenceMode {
        case .standby:
            return .standby
        case .wake:
            return .wake
        case .continuousAmbient:
            return .continuous(isCapturing: false)
        }
    }

    private var isPreviewScenario: Bool {
        #if DEBUG
        return launch.flagValue("-preview-scenario").flatMap(PreviewScenario.init(rawValue:)) != nil
        #else
        return false
        #endif
    }

    private func setKeepInMenuBar(_ keeps: Bool) {
        showsMenuBarItem = keeps
        SidelampAppDelegate.keepsRunningInMenuBar = keeps
    }

    var body: some Scene {
        Window("SideLamp", id: "main") {
            MacMainWindowView(
                launch: launch,
                prefs: prefs,
                store: store,
                savedModels: savedModels,
                companion: companion,
                workspace: workspace,
                settingsRouter: settingsRouter
            )
            .sidelampTheme(surfaceID: prefs.surfaceID, accentID: prefs.accentID, appearance: prefs.appearance)
            .environment(\.locale, prefs.effectiveLocale)
            .generationSwitchConfirmation(switchGuard)
            .environment(\.companionHotKey, hotKeys)
            .environment(\.modelDownloads, downloads)
            .task { await downloads.refreshKeptPartials() }
            .modifier(SettingsPreferenceSync(
                prefs: prefs,
                store: store,
                savedModels: savedModels,
                companion: companion,
                lifecycleMonitor: lifecycleMonitor,
                workspace: workspace,
                downloads: downloads,
                isPreviewScenario: isPreviewScenario,
                syncInitial: true,
                onKeepInMenuBarChanged: setKeepInMenuBar
            ))
            .onChange(of: store.isTemporary) { _, isTemp in
                if isTemp {
                    workspace.audioHost.clearAmbientBuffer()
                }
            }
            .onChange(of: store.isScreenLocked) { _, locked in
                if locked { workspace.syncLockStateForDiagnostics() }
            }
            .onChange(of: store.isAppLocked) { _, locked in
                if locked { workspace.syncLockStateForDiagnostics() }
            }
            .onChange(of: store.lifecycle, initial: true) { _, _ in
                lifecycleMonitor.syncSleepAssertion(for: store)
                lifecycleMonitor.noteUserActivity()
            }
            .onChange(of: store.presenceMode, initial: true) { _, _ in
                lifecycleMonitor.syncSleepAssertion(for: store)
                lifecycleMonitor.noteUserActivity()
            }
            .onChange(of: store.activeConversationID) { _, _ in lifecycleMonitor.noteUserActivity() }
            .onChange(of: store.draftText) { _, _ in lifecycleMonitor.noteUserActivity() }
            .onChange(of: store.timeline.count) { _, _ in lifecycleMonitor.noteUserActivity() }
            .onChange(of: store.selectedModel.id) { _, _ in lifecycleMonitor.noteUserActivity() }
            .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
                lifecycleMonitor.noteUserActivity()
            }
        }
        .defaultSize(width: 1200, height: 780)
        .defaultLaunchBehavior(.presented)
        .restorationBehavior(.disabled)
        .commands {
            SidelampCommands(
                companion: companion, store: store, prefs: prefs, workspace: workspace,
                switchGuard: switchGuard, hotKeys: hotKeys
            )
        }

        Window("诊断与性能", id: "performance-monitor") {
            PerformanceMonitorView(
                store: store,
                configuredToken2WavSteps: store.runtime.o5LoadingPolicy
                    .resolve(
                        prefs.o5LoadOptions,
                        fiveStepAvailable: workspace.isFiveStepToken2WavAvailable,
                        tenStepAvailable: workspace.isTenStepToken2WavAvailable
                    )
                    .token2WavSteps
            )
                .id(prefs.appLanguage)
                .navigationTitle(AppLS("诊断与性能"))
                .sidelampTheme(surfaceID: prefs.surfaceID, accentID: prefs.accentID, appearance: prefs.appearance)
                .environment(\.locale, prefs.effectiveLocale)
        }
        .defaultSize(width: 860, height: 740)
        .defaultLaunchBehavior(.suppressed)
        .restorationBehavior(.disabled)

        Settings {
            MacSettingsView(
                prefs: prefs,
                store: store,
                savedModels: savedModels,
                companion: companion,
                lifecycleMonitor: lifecycleMonitor,
                workspace: workspace,
                settingsRouter: settingsRouter,
                isPreviewScenario: isPreviewScenario,
                onKeepInMenuBarChanged: setKeepInMenuBar
            )
            .modifier(SettingsPreferenceSync(
                prefs: prefs,
                store: store,
                savedModels: savedModels,
                companion: companion,
                lifecycleMonitor: lifecycleMonitor,
                workspace: workspace,
                downloads: downloads,
                isPreviewScenario: isPreviewScenario,
                syncInitial: false,
                onKeepInMenuBarChanged: setKeepInMenuBar
            ))
            .environment(\.companionHotKey, hotKeys)
            .environment(\.modelDownloads, downloads)
            .sidelampTheme(surfaceID: prefs.surfaceID, accentID: prefs.accentID, appearance: prefs.appearance)
            .environment(\.locale, prefs.effectiveLocale)
        }

        MenuBarExtra(isInserted: $showsMenuBarItem) {
            menuBarPanel
        } label: {
            let label = menuBarPresenceState.localizedAccessibilityDescription(locale: prefs.effectiveLocale)
            SidelampMenuBarIcon(state: menuBarPresenceState)
                .id(prefs.appLanguage)
                .accessibilityLabel(Text(verbatim: label))
                .sidelampTheme(surfaceID: prefs.surfaceID, accentID: prefs.accentID, appearance: prefs.appearance)
                .environment(\.locale, prefs.effectiveLocale)
        }
        .menuBarExtraStyle(.window)

        #if DEBUG
        // `-menubar-panel`: the same panel in an ordinary window, so verification can read it through accessibility.
        // A `MenuBarExtra` has no API to open it, and its status button ignores synthesized clicks.
        Window("菜单栏面板（调试）", id: "debug-menubar-panel") {
            menuBarPanel.fixedSize() // a MenuBarExtra panel takes its ideal size
        }
        .windowResizability(.contentSize)
        .defaultLaunchBehavior(.suppressed)
        .restorationBehavior(.disabled)
        #endif
    }

    private var menuBarPanel: some View {
        MacMenuBarView(store: store, companion: companion, prefs: prefs, workspace: workspace)
            .id(prefs.appLanguage)
            .environment(\.generationSwitchGuard, switchGuard)
            .environment(\.companionHotKey, hotKeys)
            .sidelampTheme(surfaceID: prefs.surfaceID, accentID: prefs.accentID, appearance: prefs.appearance)
            .environment(\.locale, prefs.effectiveLocale)
    }

}

/// Single preference-to-runtime sync attached to both the main window and the Settings scene
/// so edits made from Settings still propagate and persist when the main window is closed.
/// Reads only low-frequency preference/configuration fields (never hot per-unit live state, `D36`).
private struct SettingsPreferenceSync: ViewModifier {
    let prefs: AppPreferences
    let store: DuplexSessionStore
    let savedModels: SavedModelDirectoryStore
    let companion: MacCompanionPanelController
    let lifecycleMonitor: MacSystemLifecycleMonitor
    let workspace: MacWorkspaceController
    let downloads: ModelDownloadCenter
    let isPreviewScenario: Bool
    let syncInitial: Bool
    let onKeepInMenuBarChanged: (Bool) -> Void

    private func syncCompanionTheme() {
        companion.updateTheme(surfaceID: prefs.surfaceID, accentID: prefs.accentID, appearance: prefs.appearance)
    }

    func body(content: Content) -> some View {
        content
            .onChange(of: prefs.appLanguage, initial: syncInitial) { _, next in
                CoreL10n.setLocaleOverride(next.effectiveLocale)
                syncCompanionTheme()
            }
            .onChange(of: prefs.keepInMenuBar, initial: syncInitial) { _, keeps in
                onKeepInMenuBarChanged(keeps)
            }
            .onChange(of: prefs.surfaceID, initial: syncInitial) { _, _ in syncCompanionTheme() }
            .onChange(of: prefs.accentID, initial: syncInitial) { _, _ in syncCompanionTheme() }
            .onChange(of: prefs.appearance, initial: syncInitial) { _, _ in syncCompanionTheme() }
            .onChange(of: store.isDeveloperMode) { _, next in
                prefs.saveDeveloperMode(next)
                if next { workspace.refreshFiveStepToken2WavAvailability() }
            }
            .onChange(of: savedModels.associationRevision) { _, _ in
                workspace.refreshFiveStepToken2WavAvailability()
            }
            .onChange(of: store.isModelLoaded) { _, _ in
                workspace.refreshFiveStepToken2WavAvailability()
            }
            .onChange(of: store.userDisabledToolChannels) { _, next in
                guard !isPreviewScenario else { return }
                if prefs.userDisabledToolChannels != next {
                    prefs.userDisabledToolChannels = next
                }
            }
            .onChange(of: store.presenceSensingEnabled) { _, next in
                if !isPreviewScenario { prefs.presenceSensingEnabled = next }
            }
            .onChange(of: prefs.autoShowCompanionInBackground, initial: syncInitial) { _, next in
                companion.autoShowInBackground = next
            }
            .onChange(of: prefs.preventDisplaySleepDuringLive, initial: syncInitial) { _, next in
                lifecycleMonitor.preventDisplaySleep = next
            }
            .onChange(of: prefs.effectiveLiveSystemPrompt, initial: syncInitial) { _, next in
                store.customSystemPrompt = next
            }
            .onChange(of: prefs.activePersonaTitle, initial: syncInitial) { _, next in
                store.liveSceneTitle = next
            }
            .onChange(of: prefs.offlineMode, initial: syncInitial) { _, next in
                store.offlineMode = next
                if next { downloads.pauseAll() }
            }
            .onChange(of: prefs.iCloudSyncEnabled, initial: syncInitial) { _, next in
                store.backupOn = next
            }
            .onChange(of: prefs.proactivityLevel, initial: syncInitial) { _, next in
                store.proactivityLevel = next
            }
            .onChange(of: prefs.autoYieldOnMeetingContention, initial: syncInitial) { _, next in
                workspace.syncAutoYieldOnContention(next)
            }
            .onChange(of: prefs.audioRetentionPolicy, initial: syncInitial) { _, next in
                workspace.syncAudioRetention(next)
            }
            .onChange(of: prefs.autoBargeInEnabled, initial: syncInitial) { _, next in
                store.autoBargeInEnabled = next
            }
            .onChange(of: prefs.autoBargeInThreshold, initial: syncInitial) { _, next in
                store.autoBargeInThreshold = next
            }
            .onChange(of: prefs.diagnosticTraceEnabled, initial: syncInitial) { _, next in
                workspace.diagnosticTraceEnabled = !isPreviewScenario && (DuplexTraceCapturePolicy.environmentOverride() ?? next)
            }
            .onChange(of: prefs.liveListenMode) { _, next in
                store.setPushToListen(next == "pushToListen")
            }
            .onChange(of: prefs.idleAutoUnloadPolicy, initial: syncInitial) { _, next in
                store.idleAutoUnloadPolicy = next
            }
            .onChange(of: prefs.ambient24hTextRecall, initial: syncInitial) { _, next in
                store.ambient24hTextRecall = next
            }
            .onChange(of: store.idleTimeoutSeconds) { _, next in
                if prefs.idleTimeoutSeconds != next { prefs.idleTimeoutSeconds = next }
            }
            .onChange(of: store.preset) { _, next in
                if prefs.preset != next { prefs.preset = next }
            }
            .onChange(of: store.params) { _, next in
                if prefs.tuningParams != next { prefs.tuningParams = next }
            }
    }
}

extension FocusedValues {
    /// Main-window model panel presentation, so the low-prominence manual entry can live in the app menu (⌘K).
    @Entry var showsModelSwitcher: Binding<Bool>?
}

private struct SidelampCommands: Commands {
    @Environment(\.openWindow) private var openWindow
    @FocusedBinding(\.showsModelSwitcher) private var showsModelSwitcher
    let companion: MacCompanionPanelController
    let store: DuplexSessionStore
    let prefs: AppPreferences
    let workspace: MacWorkspaceController
    let switchGuard: GenerationSwitchGuard
    let hotKeys: GlobalHotKeyCenter

    var body: some Commands {
        CommandGroup(after: .newItem) {
            Button("新建对话") {
                openWindow(id: "main")
                NSApp.activate()
                switchGuard.perform {
                    try? store.createNewConversation(isTemporary: false)
                }
            }
            .keyboardShortcut("n", modifiers: .command)
        }

        CommandGroup(before: .sidebar) {
            Button(companion.isVisible ? AppLS("隐藏伴侣浮条") : AppLS("显示伴侣浮条")) {
                companion.configure(
                    store: store,
                    prefs: prefs,
                    workspace: workspace,
                    openMainWindow: {
                        openWindow(id: "main")
                        NSApp.activate()
                    }
                )
                companion.toggle()
            }
            // Mirrors the global hotkey so the menu shows it; the Carbon registration handles the press.
            .keyboardShortcut(hotKeys.combo.keyboardShortcut)

            if store.isDeveloperMode {
                Button("诊断与性能") {
                    openWindow(id: "performance-monitor")
                    NSApp.activate()
                }
                .keyboardShortcut("p", modifiers: [.command, .option])
            }

            Button("选择模型…") { showsModelSwitcher = true }
                .keyboardShortcut("k", modifiers: .command)
                .disabled(showsModelSwitcher == nil || store.isLiveNonEnded || store.isGeneratingTurn)
        }
    }
}
