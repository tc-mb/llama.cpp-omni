import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import SwiftUI

/// The one presence control: 持续倾听 on (`continuousAmbient`) or off (`standby`). The main window toolbar, the menu
/// bar and Settings › 语音与设备 show it; the companion HUD's 「持续倾听」 pill flips the same state. Every surface goes through
/// `MacWorkspaceController.selectPresenceMode`, which ends an ambient session or starts one when the model is ready.
struct ContinuousListeningToggle: View {
    enum Style { case toolbar, menuBar, form }

    @Environment(\.sidelampTheme) private var theme

    let store: DuplexSessionStore
    let workspace: MacWorkspaceController
    let companion: MacCompanionPanelController?
    let style: Style

    private var isOn: Bool { store.presenceMode == .continuousAmbient }

    /// Shared with the HUD: locks, a pending 「继续」 after a hard brake (`L2`), critical heat or battery, no voice model, a
    /// running call. Off is never blocked.
    private var block: ContinuousListeningBlock? { store.continuousListeningBlock }
    private var isBlocked: Bool { block != nil }

    /// On but not listening after a hard brake, a pause or audio contention (`L2`). The switch stays on so turning it off
    /// still works; 「继续」 in the notice is what resumes.
    private var suspension: ContinuousListeningSuspension? { store.continuousListeningSuspension }

    /// When disabled, say why and what brings it back; when paused, say so; otherwise what the switch does.
    private var helpText: String {
        if let block { return RuntimeCopy.continuousListeningBlocked(block) }
        if let suspension { return RuntimeCopy.continuousListeningSuspended(suspension) }
        return isOn ? AppLS("关闭持续倾听") : RuntimeCopy.presenceModeSubtitle(.continuousAmbient)
    }

    /// Menu bar and Settings rarely surface tooltips, so there the reason replaces the subtitle while disabled or paused.
    private var subtitle: String {
        block.map(RuntimeCopy.continuousListeningBlocked)
            ?? suspension.map(RuntimeCopy.continuousListeningSuspended)
            ?? RuntimeCopy.presenceModeSubtitle(isOn ? .continuousAmbient : .standby)
    }

    private var stateValue: String {
        if suspension != nil { return AppLS("已暂停") }
        return isOn ? AppLS("已开启") : AppLS("已关闭")
    }

    private var binding: Binding<Bool> {
        Binding(get: { isOn }, set: { on in
            workspace.selectPresenceMode(on ? .continuousAmbient : .standby, companion: companion)
        })
    }

    private var title: String { RuntimeCopy.presenceModeTitle(.continuousAmbient) }

    var body: some View {
        switch style {
        case .toolbar:
            // Not a toggle-styled button: that fills with the system accent when on. The filled jade ear matches the HUD's
            // listening microphone; paused shows an amber outline like the pause notices; real capture keeps its own
            // cinnabar indicator (`L1`).
            Button {
                workspace.selectPresenceMode(isOn ? .standby : .continuousAmbient, companion: companion)
            } label: {
                Label(title, systemImage: isOn && suspension == nil ? "ear.fill" : "ear")
                    .foregroundStyle(suspension != nil ? theme.amber : (isOn ? theme.jade : Color.primary))
            }
            .accessibilityAddTraits(isOn ? .isSelected : [])
            .disabled(isBlocked)
            .help(helpText)
            .accessibilityValue(stateValue)
        case .menuBar:
            // Text leading, switch trailing so it lines up with the shortcut column below; the switch keeps the title for VoiceOver.
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 1) {
                    Text(verbatim: title).font(.callout)
                    Text(verbatim: subtitle)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityHidden(true)
                Spacer(minLength: 0)
                Toggle(title, isOn: binding)
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .accessibilityHint(subtitle)
            }
            .disabled(isBlocked)
            .help(helpText)
        case .form:
            Toggle(isOn: binding) {
                Text(verbatim: title)
                Text(verbatim: subtitle)
            }
            .disabled(isBlocked)
        }
    }
}
