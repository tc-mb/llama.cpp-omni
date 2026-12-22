import SidelampDesign
import SidelampDuplexCore
import SwiftUI

public struct CapabilityGapBanner: View {
    @Environment(\.sidelampTheme) private var theme
    @State private var isSwitching = false
    @State private var failure: String?
    private let store: DuplexSessionStore
    private let onFailure: ((String) -> Void)?

    public init(store: DuplexSessionStore, onFailure: ((String) -> Void)? = nil) {
        self.store = store
        self.onFailure = onFailure
    }

    public var body: some View {
        if let prompt = store.capabilityGapPrompt {
            VStack(alignment: .leading, spacing: 8) {
                Text(prompt.headline).font(.callout.weight(.medium)).foregroundStyle(theme.ink)
                Text(L("建议切换到 \(prompt.suggestedModel.displayName) · 草稿和附件会保留"))
                    .foregroundStyle(theme.ink2)
                if let failure { Text(failure).foregroundStyle(theme.ink) }
                HStack(spacing: 10) {
                    Button(prompt.actionLabel, action: confirm).sidelampProminentPill()
                        .disabled(!store.canReloadOrStartModel)
                    Button(L("取消")) {
                        failure = nil
                        store.dismissCapabilityGapPrompt()
                    }
                    .sidelampTextAction(theme.ink2)
                    if isSwitching { ProgressView().controlSize(.small) }
                }
                .disabled(isSwitching)
            }
            .font(.caption)
            .padding(12).frame(maxWidth: .infinity, alignment: .leading)
            .background(theme.raised, in: .rect(cornerRadius: 10))
            .onChange(of: prompt.id) { failure = nil }
        }
    }

    private func confirm() {
        isSwitching = true
        failure = nil
        Task {
            defer { isSwitching = false }
            do { try await store.confirmCapabilityGapSwitch() } catch {
                let message = error.localizedDescription
                // A successful switch can clear the prompt before starting live, which can still fail.
                if store.capabilityGapPrompt == nil { onFailure?(message) }
                else { failure = message }
            }
        }
    }
}
