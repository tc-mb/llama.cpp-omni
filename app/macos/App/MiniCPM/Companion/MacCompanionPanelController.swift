import AppKit
import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import Observation
import SwiftUI

/// Non-activating floating NSPanel hosting the on-demand Status & Capture HUD capsule.
///
/// Surfacing rules (Sidelamp v0.5):
/// - Stays hidden when idle in `.standby` or `.wake` unless explicitly summoned via `⇧⌘L`.
/// - Gently surfaces when working outside the foreground main window during `.continuousAmbient`,
///   active live sessions (`L1` blur/minimize/close guard), active reply/Push-to-Talk speech,
///   or triggered reminder alerts.
/// - Immediately hides when locked (`I8`), and preserves user drag-docking and manual dismissal.
///
/// Geometry: the controller is the panel frame's only authority. SwiftUI reports the HUD's ideal size and the
/// panel resizes around the corner nearest the screen edge the user docked it to (`anchor`), so growth never
/// pushes the docked edge — or the status bar along it — sideways. The docked corner persists across launches.
@MainActor
@Observable
final class MacCompanionPanelController {
    private(set) var isVisible = false
    var isExpanded = true
    var autoShowInBackground = true {
        didSet { syncAutoPresence() }
    }

    private var pinnedByUser = false
    private var explicitlySummoned = false
    private var dismissedByUserForCurrentActivity = false
    private var isAppActive = true
    private var isMainWindowVisible = true
    private var lastForegroundMain = true

    /// The panel corner that stays fixed when the HUD resizes; follows where the user drags the panel.
    private(set) var anchor = CompanionPanelAnchor.topTrailing
    /// Tracked by the panel itself (`.activeAlways`): the HUD mostly shows while Sidelamp is in the background.
    fileprivate(set) var isPointerInside = false

    @ObservationIgnored private var panel: CompanionFloatingPanel?
    @ObservationIgnored private var hostingView: CompanionHostingView?
    @ObservationIgnored private var contentSize: CGSize = .zero
    @ObservationIgnored private var isApplyingFrame = false
    @ObservationIgnored private var panelMoveObserver: NSObjectProtocol?
    @ObservationIgnored private var observationToken: UInt64 = 0
    @ObservationIgnored private var reminderSurfaceTask: Task<Void, Never>?
    @ObservationIgnored private var reminderSurfaceActive = false
    @ObservationIgnored private weak var store: DuplexSessionStore?
    @ObservationIgnored private weak var prefs: AppPreferences?
    @ObservationIgnored private var onOpenMainWindow: (@MainActor () -> Void)?
    @ObservationIgnored private var visionSharing: ContinuousVisionSharing?
    @ObservationIgnored private var onError: (@MainActor (String) -> Void)?
    @ObservationIgnored private var onSelectPresenceMode: (@MainActor (PresenceMode) -> Void)?
    @ObservationIgnored private var onConfirmAmbientReturn: (@MainActor () throws -> Void)?
    @ObservationIgnored private var appObservers: [NSObjectProtocol] = []

    private var surfaceID = SurfaceCatalog.defaultID
    private var accentID = ModelAccentCatalog.defaultID
    private var appearance: AppAppearance = .system

    init() {
        isAppActive = NSApp?.isActive ?? true
        lastForegroundMain = isAppActive && isMainWindowVisible
        let center = NotificationCenter.default
        appObservers.append(center.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in
                self?.isAppActive = true
                self?.syncAutoPresence()
            }
        })
        appObservers.append(center.addObserver(forName: NSApplication.didResignActiveNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in
                self?.isAppActive = false
                self?.syncAutoPresence()
            }
        })
    }

    isolated deinit {
        observationToken &+= 1
        reminderSurfaceTask?.cancel()
        for observer in appObservers {
            NotificationCenter.default.removeObserver(observer)
        }
        if let panelMoveObserver {
            NotificationCenter.default.removeObserver(panelMoveObserver)
        }
    }

    func configure(
        store: DuplexSessionStore,
        prefs: AppPreferences? = nil,
        onOpenMainWindow: @escaping @MainActor () -> Void,
        visionSharing: ContinuousVisionSharing? = nil,
        onSelectPresenceMode: (@MainActor (PresenceMode) -> Void)? = nil,
        onConfirmAmbientReturn: (@MainActor () throws -> Void)? = nil
    ) {
        let storeChanged = self.store !== store || self.prefs !== prefs
        self.store = store
        if let prefs {
            self.prefs = prefs
            self.surfaceID = prefs.surfaceID
            self.accentID = prefs.accentID
            self.appearance = prefs.appearance
        }
        self.onOpenMainWindow = onOpenMainWindow
        if let visionSharing { self.visionSharing = visionSharing }
        if let onSelectPresenceMode { self.onSelectPresenceMode = onSelectPresenceMode }
        if let onConfirmAmbientReturn { self.onConfirmAmbientReturn = onConfirmAmbientReturn }
        refreshPanelContent(rebuildRoot: storeChanged)
        if storeChanged {
            startStoreObservation()
        }
        syncAutoPresence()
    }

    func configure(
        store: DuplexSessionStore,
        prefs: AppPreferences,
        workspace: MacWorkspaceController,
        openMainWindow: @escaping @MainActor () -> Void,
        onError: (@MainActor (String) -> Void)? = nil
    ) {
        if let onError { self.onError = onError }
        let sharing = workspace.continuousVisionSharing(sampling: { prefs.visionSampling }) { [weak self] message in
            if let handler = self?.onError {
                handler(message)
            } else {
                _ = store.presentOverlay(.informationalNotice(headline: AppLS("共享未开始"), detail: message))
            }
        }
        let selectPresence: @MainActor (PresenceMode) -> Void = { [weak self] mode in
            workspace.selectPresenceMode(mode, companion: self)
        }
        let confirmAmbientReturn: @MainActor () throws -> Void = { [weak self] in
            try workspace.confirmReturnToContinuousAmbient()
            self?.noteExplicitPresenceModeChange(.continuousAmbient)
        }
        configure(
            store: store,
            prefs: prefs,
            onOpenMainWindow: openMainWindow,
            visionSharing: sharing,
            onSelectPresenceMode: selectPresence,
            onConfirmAmbientReturn: confirmAmbientReturn
        )
    }

    func updateTheme(surfaceID: String, accentID: String, appearance: AppAppearance) {
        self.surfaceID = surfaceID
        self.accentID = accentID
        self.appearance = appearance
        panel?.appearance = appearance.nsAppearance
    }

    func setMainWindowVisible(_ visible: Bool) {
        guard isMainWindowVisible != visible else { return }
        isMainWindowVisible = visible
        syncAutoPresence()
    }

    /// Gently surfaces the HUD when a reminder fires while the user is at the desk and outside the main window.
    /// Never surfaces when away from desk or locked (those deliver via system notifications instead).
    func surfaceForReminderTrigger() {
        guard let store, !store.isScreenLocked, !store.isAppLocked, !store.deskPresence.isAway else { return }
        dismissedByUserForCurrentActivity = false
        reminderSurfaceActive = true
        reminderSurfaceTask?.cancel()
        reminderSurfaceTask = Task { @MainActor [weak self] in
            do { try await Task.sleep(for: .seconds(12)) } catch { return }
            guard let self else { return }
            self.reminderSurfaceActive = false
            self.syncAutoPresence()
        }
        syncAutoPresence()
    }

    /// Clears prior dismissal when the user explicitly enters continuous ambient presence.
    func noteExplicitPresenceModeChange(_ mode: PresenceMode) {
        if mode == .continuousAmbient {
            dismissedByUserForCurrentActivity = false
        }
        syncAutoPresence()
    }

    func syncAutoPresence() {
        guard let store else { return }
        let foregroundMain = isAppActive && isMainWindowVisible
        let leftForegroundMain = lastForegroundMain && !foregroundMain
        lastForegroundMain = foregroundMain

        // I8: Never display the HUD while screen-locked or app-locked.
        if store.isScreenLocked || store.isAppLocked {
            if isVisible { hide(byUser: false) }
            return
        }

        let isLive = store.isLiveNonEnded
        let isContinuousAmbient = store.presenceMode == .continuousAmbient &&
            !store.requiresManualPresenceResume &&
            !store.isYieldedForAudioContention
        let isActiveSpeechOrReply = store.isGeneratingTurn ||
            store.turnState == .responding ||
            store.turnState == .overlap ||
            store.isWriting ||
            store.isToolRunning ||
            store.pushToTalk.isActive
        let hasTriggeredReminder = !store.deskPresence.isAway && (
            reminderSurfaceActive ||
            !store.activeDueReminderOverlays.isEmpty ||
            store.reminders.items.contains { $0.status == .triggered }
        )

        let hasLiveL1Guard = autoShowInBackground && isLive && (
            !store.isDormant || store.hardwareCapture.isAnyCapturing || store.isActivelyCapturing
        )
        let hasAmbientOrSpeechTrigger = autoShowInBackground && (isContinuousAmbient || isActiveSpeechOrReply)
        let hasAutoTrigger = hasLiveL1Guard || hasAmbientOrSpeechTrigger || hasTriggeredReminder

        if !hasAutoTrigger {
            dismissedByUserForCurrentActivity = false
        } else if leftForegroundMain && isLive {
            // L1 guard: blurring, minimizing, or closing the main window during a live call always surfaces the capsule.
            dismissedByUserForCurrentActivity = false
        }

        if hasAutoTrigger && !foregroundMain {
            if !dismissedByUserForCurrentActivity && !isVisible {
                // Card-first: open expanded when surfacing for a due reminder so the card is immediately actionable.
                show(expanded: hasTriggeredReminder, summonedByUser: false)
            } else if hasTriggeredReminder && !isExpanded {
                isExpanded = true
            }
        } else if !pinnedByUser && isVisible {
            hide(byUser: false)
        }

        syncSpaceBehavior()
    }

    func toggle() {
        if isVisible {
            hide(byUser: true)
        } else {
            show(summonedByUser: true)
        }
    }

    func show(expanded: Bool? = nil, summonedByUser: Bool = true) {
        guard store != nil else { return }
        if let expanded { isExpanded = expanded }
        if summonedByUser {
            pinnedByUser = true
            explicitlySummoned = true
            dismissedByUserForCurrentActivity = false
        } else {
            explicitlySummoned = false
        }
        let panel = ensurePanel()
        syncSpaceBehavior()
        refreshPanelFrame()
        panel.orderFrontRegardless()
        isVisible = true
    }

    func hide(byUser: Bool = true) {
        pinnedByUser = false
        explicitlySummoned = false
        if byUser {
            dismissedByUserForCurrentActivity = true
            reminderSurfaceActive = false
            reminderSurfaceTask?.cancel()
        }
        panel?.orderOut(nil)
        isVisible = false
        isPointerInside = false
    }

    func syncSpaceBehavior() {
        guard let panel else { return }
        let capturing = (store?.hardwareCapture.isAnyCapturing ?? false) || (store?.isActivelyCapturing ?? false)
        if capturing || explicitlySummoned || reminderSurfaceActive {
            panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        } else {
            panel.collectionBehavior = [.moveToActiveSpace]
        }
    }

    private func startStoreObservation() {
        observationToken &+= 1
        let token = observationToken
        observeNextStoreChange(token: token)
    }

    private func observeNextStoreChange(token: UInt64) {
        guard observationToken == token, let store else { return }
        withObservationTracking {
            _ = store.presenceMode
            _ = store.isLiveNonEnded
            _ = store.hardwareCapture
            _ = store.isActivelyCapturing
            _ = store.turnState
            _ = store.isWriting
            _ = store.isDormant
            _ = store.isToolRunning
            _ = store.isGeneratingTurn
            _ = store.pushToTalk.isActive
            _ = store.isScreenLocked
            _ = store.isAppLocked
            _ = store.requiresManualPresenceResume
            _ = store.isYieldedForAudioContention
            _ = store.deskPresence
            _ = store.reminders.items
            _ = store.overlays.cards
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, self.observationToken == token else { return }
                self.syncAutoPresence()
                self.observeNextStoreChange(token: token)
            }
        }
    }

    /// Lays out pending SwiftUI changes (a hidden panel may not have reported them yet) and fits the frame.
    func refreshPanelFrame() {
        guard let panel, let hostingView else { return }
        hostingView.layoutSubtreeIfNeeded()
        if contentSize.width < 1 || contentSize.height < 1 {
            contentSize = hostingView.fittingSize
        }
        applyContentSize(to: panel)
    }

    /// Called by the root view whenever the HUD's ideal size changes.
    fileprivate func contentSizeDidChange(_ size: CGSize) {
        guard size.width >= 1, size.height >= 1 else { return }
        contentSize = size
        guard let panel else { return }
        applyContentSize(to: panel)
    }

    /// Resizes around the anchored corner, then keeps the panel inside the visible screen.
    private func applyContentSize(to panel: NSPanel) {
        let size = CGSize(width: contentSize.width.rounded(.up), height: contentSize.height.rounded(.up))
        guard size.width >= 1, size.height >= 1 else { return }
        let current = panel.frame
        var frame = NSRect(origin: current.origin, size: size)
        if anchor.isTrailing { frame.origin.x = current.maxX - size.width }
        if anchor.isTop { frame.origin.y = current.maxY - size.height }
        frame = clampedToVisibleScreen(frame, screen: panel.screen)
        guard frame.integral != current.integral else { return }
        setPanelFrame(frame)
    }

    private func clampedToVisibleScreen(_ frame: NSRect, screen: NSScreen?) -> NSRect {
        guard let screen = screen ?? NSScreen.main ?? NSScreen.screens.first else { return frame }
        let visible = screen.visibleFrame
        let margin: CGFloat = 4
        var clamped = frame
        clamped.origin.x = min(max(frame.minX, visible.minX + margin), max(visible.minX + margin, visible.maxX - frame.width - margin))
        clamped.origin.y = min(max(frame.minY, visible.minY + margin), max(visible.minY + margin, visible.maxY - frame.height - margin))
        return clamped
    }

    private func setPanelFrame(_ frame: NSRect) {
        guard let panel else { return }
        isApplyingFrame = true
        defer { isApplyingFrame = false }
        panel.setFrame(frame, display: true, animate: false)
    }

    /// The user docked the panel somewhere new: anchor the corner nearest that part of the screen.
    private func panelDidMove() {
        guard !isApplyingFrame, let panel, let screen = panel.screen ?? NSScreen.main else { return }
        let next = CompanionPanelAnchor(frame: panel.frame, in: screen.visibleFrame)
        if next != anchor { anchor = next }
        next.dock(of: panel.frame).save()
    }

    private func ensurePanel() -> CompanionFloatingPanel {
        if let panel { return panel }
        let created = CompanionFloatingPanel(
            contentRect: .zero,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        created.isFloatingPanel = true
        created.level = .floating
        created.isOpaque = false
        created.backgroundColor = .clear
        created.hasShadow = true
        created.isMovableByWindowBackground = true
        created.hidesOnDeactivate = false
        created.title = AppLS("SideLamp 伴侣浮条")
        created.titleVisibility = .hidden
        created.titlebarAppearsTransparent = true
        created.appearance = appearance.nsAppearance

        // No sizing constraints: AppKit must never resize the panel around a corner of its own choosing.
        let host = CompanionHostingView(rootView: makeRootView())
        host.sizingOptions = []
        host.onPointerInsideChanged = { [weak self] inside in self?.isPointerInside = inside }
        created.contentView = host
        hostingView = host
        panel = created

        positionInitialFrame(created)
        panelMoveObserver = NotificationCenter.default.addObserver(
            forName: NSWindow.didMoveNotification, object: created, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.panelDidMove() }
        }
        return created
    }

    /// Restores the last docked corner, or docks to the top-right corner the first time.
    private func positionInitialFrame(_ panel: NSPanel) {
        if let dock = CompanionPanelDock.load(),
           NSScreen.screens.contains(where: { $0.visibleFrame.insetBy(dx: -1, dy: -1).contains(dock.corner) }) {
            anchor = dock.anchor
            setPanelFrame(NSRect(origin: dock.corner, size: .zero))
        } else if let screen = NSScreen.main ?? NSScreen.screens.first {
            let visible = screen.visibleFrame
            anchor = .topTrailing
            setPanelFrame(NSRect(x: visible.maxX - 16, y: visible.maxY - 10, width: 0, height: 0))
        }
        refreshPanelFrame()
    }

    private func refreshPanelContent(rebuildRoot: Bool) {
        guard let panel, let hostingView else { return }
        panel.appearance = appearance.nsAppearance
        if rebuildRoot { hostingView.rootView = makeRootView() }
        syncSpaceBehavior()
        refreshPanelFrame()
    }

    private func makeRootView() -> CompanionPanelRootView {
        CompanionPanelRootView(controller: self, store: store, prefs: prefs)
    }

    fileprivate var contentAlignment: Alignment {
        Alignment(horizontal: anchor.isTrailing ? .trailing : .leading, vertical: anchor.isTop ? .top : .bottom)
    }
    fileprivate var currentSurfaceID: String { surfaceID }
    fileprivate var currentAccentID: String { accentID }
    fileprivate var currentAppearance: AppAppearance { appearance }
    fileprivate func openMainWindow() { onOpenMainWindow?() }
    fileprivate var currentVisionSharing: ContinuousVisionSharing? { visionSharing }
    fileprivate func invokeSelectPresenceMode(_ mode: PresenceMode) {
        if let onSelectPresenceMode {
            onSelectPresenceMode(mode)
        } else {
            store?.setPresenceMode(mode)
            noteExplicitPresenceModeChange(mode)
        }
    }
    fileprivate func invokeConfirmAmbientReturn() throws {
        if let onConfirmAmbientReturn {
            try onConfirmAmbientReturn()
        } else {
            try store?.confirmReturnToContinuousAmbient()
        }
    }
}

private struct CompanionPanelRootView: View {
    let controller: MacCompanionPanelController
    let store: DuplexSessionStore?
    let prefs: AppPreferences?

    var body: some View {
        if let store {
            CompanionHUDView(
                store: store,
                isExpanded: Binding(
                    get: { controller.isExpanded },
                    set: { controller.isExpanded = $0 }
                ),
                onOpenMainWindow: { controller.openMainWindow() },
                onCloseHUD: { controller.hide(byUser: true) },
                visionSharing: controller.currentVisionSharing,
                onSelectPresenceMode: { controller.invokeSelectPresenceMode($0) },
                onConfirmAmbientReturn: { try controller.invokeConfirmAmbientReturn() },
                liveListenMode: prefs.map { prefs in
                    Binding(get: { prefs.liveListenMode }, set: { prefs.liveListenMode = $0 })
                },
                expandsUpward: !controller.anchor.isTop,
                isPointerInside: controller.isPointerInside
            )
            // Room for the glass shadow and the hover close button.
            .padding(12)
            .id(prefs?.appLanguage ?? .zhHans)
            .sidelampTheme(
                surfaceID: controller.currentSurfaceID,
                accentID: controller.currentAccentID,
                appearance: controller.currentAppearance
            )
            .environment(\.locale, prefs?.effectiveLocale ?? CoreL10n.effectiveLocale)
            .fixedSize()
            .onGeometryChange(for: CGSize.self, of: \.size) { size in
                controller.contentSizeDidChange(size)
            }
            // Pinned to the anchored corner, so the content never shifts while the panel catches up.
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: controller.contentAlignment)
            .onChange(of: store.isActivelyCapturing) { _, _ in
                controller.syncSpaceBehavior()
            }
            .onChange(of: store.isLiveNonEnded) { _, _ in
                controller.syncAutoPresence()
            }
            .onChange(of: store.presenceMode) { _, _ in
                controller.syncAutoPresence()
            }
        }
    }
}

/// Panel corner that stays fixed while the HUD resizes.
struct CompanionPanelAnchor: Equatable {
    var isTrailing: Bool
    var isTop: Bool

    static let topTrailing = CompanionPanelAnchor(isTrailing: true, isTop: true)

    init(isTrailing: Bool, isTop: Bool) {
        self.isTrailing = isTrailing
        self.isTop = isTop
    }

    /// The corner nearest the screen edges the frame sits closest to.
    init(frame: NSRect, in visible: NSRect) {
        isTrailing = frame.midX >= visible.midX
        isTop = frame.midY >= visible.midY
    }

    func dock(of frame: NSRect) -> CompanionPanelDock {
        CompanionPanelDock(anchor: self, corner: CGPoint(x: isTrailing ? frame.maxX : frame.minX, y: isTop ? frame.maxY : frame.minY))
    }
}

/// Where the user last docked the HUD: the anchored corner in screen coordinates. Window state, not a preference.
struct CompanionPanelDock: Equatable {
    var anchor: CompanionPanelAnchor
    var corner: CGPoint

    private static let key = "sidelamp.window.companionHUDDock"

    static func load(from defaults: UserDefaults = .standard) -> CompanionPanelDock? {
        guard let values = defaults.array(forKey: key) as? [Double], values.count == 4 else { return nil }
        return CompanionPanelDock(
            anchor: CompanionPanelAnchor(isTrailing: values[2] != 0, isTop: values[3] != 0),
            corner: CGPoint(x: values[0], y: values[1])
        )
    }

    func save(to defaults: UserDefaults = .standard) {
        defaults.set([corner.x, corner.y, anchor.isTrailing ? 1 : 0, anchor.isTop ? 1 : 0], forKey: Self.key)
    }
}

/// Tracks the pointer regardless of app activation, unlike SwiftUI `onHover`.
private final class CompanionHostingView: NSHostingView<CompanionPanelRootView> {
    var onPointerInsideChanged: ((Bool) -> Void)?
    private var pointerTrackingArea: NSTrackingArea?

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let pointerTrackingArea { removeTrackingArea(pointerTrackingArea) }
        let area = NSTrackingArea(rect: .zero, options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect], owner: self)
        addTrackingArea(area)
        pointerTrackingArea = area
    }

    override func mouseEntered(with event: NSEvent) {
        super.mouseEntered(with: event)
        onPointerInsideChanged?(true)
    }

    override func mouseExited(with event: NSEvent) {
        super.mouseExited(with: event)
        onPointerInsideChanged?(false)
    }
}

private final class CompanionFloatingPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}
