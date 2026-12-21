import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

/// Toolbar status capsule: a readiness dot plus the active scene, so both stay readable once the conversation has
/// history. The menu switches scenes (they apply from the next session) and keeps the low-prominence manual model
/// actions (I12): the ⌘K panel and releasing memory. Model names stay in the menu and tooltip, not the label.
public struct WorkspaceStatusMenu: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.modelDownloads) private var downloads
    private let store: DuplexSessionStore
    private let installedModels: ModelSwitcherDirectoryAccess?
    private let activeSceneTitle: String?
    private let sceneTitles: [String]
    private let onSelectScene: (@MainActor (String) -> Void)?
    private let onManageScenes: (() -> Void)?
    private let onOpenModelSwitcher: () -> Void

    public init(
        store: DuplexSessionStore,
        installedModels: ModelSwitcherDirectoryAccess? = nil,
        activeSceneTitle: String? = nil,
        sceneTitles: [String] = [],
        onSelectScene: (@MainActor (String) -> Void)? = nil,
        onManageScenes: (() -> Void)? = nil,
        onOpenModelSwitcher: @escaping () -> Void
    ) {
        self.store = store
        self.installedModels = installedModels
        self.activeSceneTitle = activeSceneTitle
        self.sceneTitles = sceneTitles
        self.onSelectScene = onSelectScene
        self.onManageScenes = onManageScenes
        self.onOpenModelSwitcher = onOpenModelSwitcher
    }

    private enum Readiness { case ready, preparing, answering, live, unavailable }

    private var readiness: Readiness {
        // A typed exchange is not a call: it reads as the model's own readiness.
        if store.isVoiceSession { return .live }
        switch store.bundleState {
        case .loading, .unloading: return .preparing
        case .loaded: return store.isGeneratingTurn ? .answering : .ready
        case .unloaded, .quarantined, .failed: return .unavailable
        }
    }

    private var dotColor: Color {
        switch readiness {
        case .ready, .answering, .live: theme.jade
        case .preparing: theme.amber
        case .unavailable: theme.ink3
        }
    }

    private var statusText: String {
        switch readiness {
        case .answering: return LS("正在回答")
        case .live: return store.liveSessionKind == .ambientListening ? LS("持续倾听中") : LS("通话中")
        case .ready, .preparing, .unavailable:
            _ = downloads?.installRevision
            let installed = installedModels.map { !$0.readFiles().isEmpty } ?? true
            return RuntimeCopy.readiness(store.bundleState, hasInstalledModels: installed)
        }
    }

    /// A scene picked during a session applies from the next one, so while it runs the label keeps the scene it
    /// started with (`I13`: show what is in effect, not what was requested).
    private var sceneInEffect: String? {
        store.isLiveNonEnded ? store.activeLiveSessionSceneTitle : activeSceneTitle
    }

    /// The menu's selection when it differs from the running session's scene.
    private var nextSessionScene: String? {
        guard store.isLiveNonEnded, let activeSceneTitle, activeSceneTitle != store.activeLiveSessionSceneTitle else { return nil }
        return activeSceneTitle
    }

    /// Always the scene: the dot carries readiness, and the sidebar footer and the empty state already spell out a
    /// missing or loading model, so the toolbar does not repeat it. The readiness word stays in the menu, tooltip and AX value.
    private var labelText: String { sceneInEffect ?? statusText }

    private var canChooseModel: Bool { !store.isVoiceSession && !store.isGeneratingTurn }

    private var helpText: String {
        var lines = ["\(statusText) · \(store.selectedModel.displayName)"]
        if store.isLiveNonEnded {
            if let current = store.activeLiveSessionSceneTitle { lines.append(LS("本次会话：\(current)")) }
            if let next = nextSessionScene { lines.append(LS("下次会话：\(next)")) }
        } else if let activeSceneTitle {
            lines.append(LS("场景：\(activeSceneTitle)"))
        }
        lines.append(canChooseModel ? LS("点击切换场景或选择模型 (⌘K)") : LS("结束通话或关闭持续倾听后才能更换模型"))
        return lines.joined(separator: "\n")
    }

    public var body: some View {
        Menu {
            if let onSelectScene, !sceneTitles.isEmpty {
                Section(L("场景")) {
                    Picker(L("场景"), selection: Binding(get: { activeSceneTitle ?? "" }, set: onSelectScene)) {
                        ForEach(sceneTitles, id: \.self) { Text(verbatim: $0).tag($0) }
                    }
                    .pickerStyle(.inline)
                    .labelsHidden()
                    if store.isLiveNonEnded {
                        if let current = store.activeLiveSessionSceneTitle {
                            Text(verbatim: LS("本次会话：\(current)"))
                        }
                        Text(L("新场景在下次开始会话时生效"))
                    }
                    if let onManageScenes {
                        Button(L("管理场景…"), action: onManageScenes)
                    }
                }
            }
            Section(L("模型")) {
                Text(verbatim: "\(statusText) · \(store.selectedModel.displayName)")
                Button(L("选择模型…"), action: onOpenModelSwitcher)
                    .disabled(!canChooseModel)
                if store.canModifyLoadedModel {
                    Button(L("释放内存")) { Task { try? await store.unloadModel() } }
                }
            }
        } label: {
            HStack(spacing: 6) {
                StatusDot(dotColor)
                Text(verbatim: labelText)
                    .lineLimit(1)
            }
        }
        .menuIndicator(.visible)
        .fixedSize()
        .help(helpText)
        .accessibilityLabel(L("场景与模型状态"))
        .accessibilityValue([sceneInEffect, statusText, nextSessionScene.map { LS("下次会话：\($0)") }]
            .compactMap { $0 }.joined(separator: ", "))
    }
}

#if DEBUG
#Preview("工具栏状态 · 各场景", traits: .sizeThatFitsLayout) {
    VStack(alignment: .leading, spacing: 12) {
        ForEach(PreviewScenario.allCases) { scenario in
            HStack {
                Text(scenario.rawValue).font(.caption.monospaced()).foregroundStyle(.secondary)
                Spacer()
                PreviewStage(scenario) { store in
                    WorkspaceStatusMenu(store: store, activeSceneTitle: LS("日常伴侣"),
                                        sceneTitles: PersonaPresetItem.defaults.map(\.localizedTitle),
                                        onSelectScene: { _ in }, onOpenModelSwitcher: {})
                }
            }
        }
    }
    .padding()
}
#endif
