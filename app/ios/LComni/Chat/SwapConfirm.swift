import LComniCore
import SwiftUI

/// The one sentence a model switch costs, and the row that asks for it in place.
enum Swap {
    @MainActor
    static func message(_ option: ModelOption) -> String {
        String(localized: "所有对话都会改用 \(option.name)，要等约 \(Copy.duration(option.loadSeconds))。", comment: "Model switch confirmation; placeholders are the model name and system-formatted duration.")
    }
}

struct SwapConfirmRow: View {
    @Environment(AppModel.self) private var model
    let option: ModelOption
    let close: @MainActor () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(Swap.message(option)).font(.footnote)
            HStack {
                Button("换用") {
                    model.setModel(option.id)
                    close()
                }
                .prominentButton()
                Button("先不换") { close() }.buttonStyle(.bordered)
            }
        }
    }
}
