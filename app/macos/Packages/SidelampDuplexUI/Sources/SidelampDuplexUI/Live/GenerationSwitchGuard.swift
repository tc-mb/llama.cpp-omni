import Foundation
import SidelampDuplexCore
import Observation
import SwiftUI

/// Navigation guard for leaving a streaming reply or a non-empty temporary conversation (`I5`).
/// - Leaving a non-empty temporary conversation (without an active temporary live call that stays alive in RAM)
///   ALWAYS asks for confirmation and is NEVER bypassed by 「不再询问」 (`skipConfirmationKey`).
/// - Leaving an ordinary conversation while a reply is streaming asks 「停止生成并切换？」 (with 「不再询问」).
@MainActor
@Observable
public final class GenerationSwitchGuard {
    public enum ConfirmationKind: Equatable {
        case stopGeneration
        case leaveTemporary(alsoGenerating: Bool)
    }

    /// `UserDefaults` key; `true` skips the ordinary stop-generation confirmation only (never skips temporary wipe).
    public static let skipConfirmationKey = "sidelamp.prefs.skipStopGenerationConfirmation"

    private let store: DuplexSessionStore
    private let defaults: UserDefaults?
    /// Navigation waiting for the user's answer; non-nil presents the confirmation.
    private(set) var pendingAction: (@MainActor () -> Void)?
    public private(set) var confirmationKind: ConfirmationKind?

    public init(store: DuplexSessionStore, defaults: UserDefaults? = .standard) {
        self.store = store
        self.defaults = defaults
    }

    public var isConfirming: Bool { pendingAction != nil && confirmationKind != nil }
    var isConfirmingStopGeneration: Bool { confirmationKind == .stopGeneration && pendingAction != nil }
    var isConfirmingTemporaryLeave: Bool {
        if case .leaveTemporary = confirmationKind { return pendingAction != nil }
        return false
    }

    /// Runs `action` immediately when safe; otherwise prompts before stopping generation and/or wiping temporary chat.
    public func perform(_ action: @escaping @MainActor () -> Void) {
        let isActiveTempLiveStayingInRAM = store.liveSessionIsTemporary && store.liveConversationID == store.activeConversationID
        if store.hasNonEmptyTemporaryContent && !isActiveTempLiveStayingInRAM {
            // I5: leaving a non-empty temporary conversation permanently clears it — always confirm independently of "不再询问".
            confirmationKind = .leaveTemporary(alsoGenerating: store.isGeneratingTurn)
            pendingAction = action
            return
        }
        guard store.isGeneratingTurn else {
            action()
            return
        }
        if defaults?.bool(forKey: Self.skipConfirmationKey) == true {
            stopThen(action)
        } else {
            confirmationKind = .stopGeneration
            pendingAction = action
        }
    }

    public func confirm(suppressFutureConfirmations: Bool) {
        let kind = confirmationKind
        guard let action = pendingAction else { return }
        pendingAction = nil
        confirmationKind = nil
        switch kind {
        case .stopGeneration:
            if suppressFutureConfirmations { defaults?.set(true, forKey: Self.skipConfirmationKey) }
            stopThen(action)
        case .leaveTemporary(let alsoGenerating):
            if alsoGenerating {
                stopThen(action)
            } else {
                action()
            }
        case nil:
            break
        }
    }

    public func cancel() {
        pendingAction = nil
        confirmationKind = nil
    }

    private func stopThen(_ action: @escaping @MainActor () -> Void) {
        Task {
            await store.cancelTurnGeneration()
            action()
        }
    }
}

extension EnvironmentValues {
    /// Shared guard for navigation during generation or leaving non-empty temporary chats; `nil` (previews) runs directly.
    @Entry public var generationSwitchGuard: GenerationSwitchGuard?
}

extension View {
    /// Presents the stop-and-switch and temporary-leave confirmations for `guard` on this window.
    public func generationSwitchConfirmation(_ switchGuard: GenerationSwitchGuard) -> some View {
        modifier(GenerationSwitchConfirmation(switchGuard: switchGuard))
    }
}

private struct GenerationSwitchConfirmation: ViewModifier {
    let switchGuard: GenerationSwitchGuard
    @State private var suppress = false

    func body(content: Content) -> some View {
        let tempTitle: LocalizedStringResource = if case .leaveTemporary(true) = switchGuard.confirmationKind {
            L("停止生成并离开临时对话？")
        } else {
            L("离开临时对话？")
        }
        content
            .environment(\.generationSwitchGuard, switchGuard)
            .confirmationDialog(
                L("停止生成并切换？"),
                isPresented: Binding(
                    get: { switchGuard.isConfirmingStopGeneration },
                    set: { presented in if !presented { switchGuard.cancel() } }
                )
            ) {
                Button(L("停止并切换")) {
                    switchGuard.confirm(suppressFutureConfirmations: suppress)
                    suppress = false
                }
                Button(L("继续生成"), role: .cancel) { switchGuard.cancel() }
            } message: {
                Text(L("已生成的内容会保留。"))
            }
            .dialogSuppressionToggle(LS("不再询问"), isSuppressed: $suppress)
            .confirmationDialog(
                tempTitle,
                isPresented: Binding(
                    get: { switchGuard.isConfirmingTemporaryLeave },
                    set: { presented in if !presented { switchGuard.cancel() } }
                )
            ) {
                Button(L("离开并清空"), role: .destructive) {
                    switchGuard.confirm(suppressFutureConfirmations: false)
                }
                Button(L("留在当前对话"), role: .cancel) { switchGuard.cancel() }
            } message: {
                Text(L("临时对话不保存记录，离开后会立即清空当前内容且无法撤销。"))
            }
    }
}
