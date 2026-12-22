import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

/// Hold-to-speak capsule shared by `UnifiedWorkspaceComposer` and `CompanionHUDView`.
struct PushToListenButton: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.displayScale) private var displayScale
    let store: DuplexSessionStore
    let onFailure: (String?) -> Void
    @State private var ownsPress = false

    private var isHolding: Bool { store.pushToTalk.isActive && store.hardwareCapture.micCapturing }
    private var isEnabled: Bool {
        store.lifecycle == .active && !store.forceListen && !store.live.isYieldedForAudioContention
            && (!store.pushToTalk.isActive || ownsPress)
    }

    var body: some View {
        // Both labels occupy one slot so holding never resizes the row (or a content-sized HUD around it).
        ZStack(alignment: .leading) {
            Label(LS("正在聆听…"), systemImage: "mic.fill").hidden()
            Label(LS("按住说话"), systemImage: "mic").hidden()
            Label(isHolding ? LS("正在聆听…") : LS("按住说话"), systemImage: isHolding ? "mic.fill" : "mic")
        }
            .font(.caption.weight(.medium))
            .foregroundStyle(!isEnabled ? theme.ink3 : (isHolding ? theme.jade : theme.ink))
            .padding(.horizontal, 10)
            .frame(minHeight: 22)
            .background(isHolding ? theme.jadeSoft : Color.primary.opacity(0.06), in: .capsule)
            .overlay {
                Capsule()
                    .strokeBorder(
                        isHolding ? theme.jade.opacity(0.45) : theme.line.opacity(0.8),
                        lineWidth: 1 / max(displayScale, 1)
                    )
                    .allowsHitTesting(false)
            }
            .scaleEffect(ownsPress ? 0.97 : 1.0)
            .contentShape(.capsule)
            // DragGesture(minimumDistance: 0) keeps tracking the press until actual mouse-up even if the
            // pointer drifts outside the capsule bounds, avoiding premature turn submission (`A-H2`).
            .highPriorityGesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in
                        guard isEnabled, !ownsPress else { return }
                        beginHold()
                    }
                    .onEnded { _ in
                        endHoldIfOwned()
                    }
            )
            .focusable(isEnabled)
            .onKeyPress(.space) {
                toggleAccessibleHold()
                return .handled
            }
            .onKeyPress(.return) {
                toggleAccessibleHold()
                return .handled
            }
            .onChange(of: store.pushToTalk.isActive) { if !store.pushToTalk.isActive { ownsPress = false } }
            .onDisappear {
                if ownsPress { store.cancelPushToTalk(); ownsPress = false }
            }
            .allowsHitTesting(isEnabled)
            .opacity(isEnabled ? 1 : 0.55)
            .disabled(!isEnabled)
            .accessibilityElement(children: .ignore)
            .accessibilityAddTraits(.isButton)
            .help(L("按住按键期间才收听你说话；松开后不听，但它仍会继续说完"))
            .accessibilityLabel(isHolding ? LS("正在聆听") : LS("按住说话"))
            .accessibilityHint(store.live.isYieldedForAudioContention
                ? LS("其他应用正在使用麦克风，结束后才能按住说话")
                : LS("按住说话，松开发送；键盘或旁白可按空格切换开始与结束"))
            .accessibilityAction { toggleAccessibleHold() }
    }

    private func beginHold() {
        guard isEnabled, !store.pushToTalk.isActive else { return }
        do {
            try store.beginPushToTalk()
            ownsPress = true
        } catch { onFailure(error.localizedDescription) }
    }

    private func endHoldIfOwned() {
        guard ownsPress else { return }
        ownsPress = false
        store.endPushToTalk()
    }

    private func toggleAccessibleHold() {
        guard isEnabled else { return }
        if ownsPress {
            endHoldIfOwned()
        } else {
            beginHold()
        }
    }
}
