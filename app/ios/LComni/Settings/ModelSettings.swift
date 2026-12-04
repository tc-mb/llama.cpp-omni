import LComniCore
import SwiftUI

/// Model management, organised the way community runners do it once there are many models: a
/// capability filter above a compact list, grouped by what the model can do.
///
/// LM Studio puts Vision / Reasoning / Tool use chips over one list; LLMxRay lists capabilities on
/// each row and filters by them. Both keep the row scannable — name, one line of specs, one action —
/// instead of a card per model. This page does the same: filter chips, then sections for 视觉 /
/// 文本, and a single row per model with size and quant visible at a glance.
struct ModelSettings: View {
    @Environment(AppModel.self) private var model
    @State private var filter: Filter = .all
    @State private var removing: ModelOption?
    @State private var asking: ModelOption?

    /// Only what this build can actually run. There is no embedding or tool-use support yet, so
    /// those chips would promise nothing.
    enum Filter: String, CaseIterable, Identifiable {
        case all, vision, text

        var id: String { rawValue }

        var title: LocalizedStringKey {
            switch self {
            case .all: "全部"
            case .vision: "视觉"
            case .text: "文本"
            }
        }

        func matches(_ option: ModelOption) -> Bool {
            switch self {
            case .all: true
            case .vision: option.kind == .vision
            case .text: option.kind == .text
            }
        }
    }

    private var filtered: [ModelOption] {
        model.catalog.filter(filter.matches)
    }

    private var visionModels: [ModelOption] { filtered.filter { $0.kind == .vision } }
    private var textModels: [ModelOption] { filtered.filter { $0.kind == .text } }
    private var otherModels: [ModelOption] { filtered.filter { $0.kind == .omni } }

    var body: some View {
        Form {
            if !model.catalog.isEmpty {
                Section {
                    filterRow
                        .listRowInsets(EdgeInsets(top: 8, leading: 12, bottom: 8, trailing: 12))
                } footer: {
                    Text("这台设备一次只运行一个模型，所有对话共用。换模型要等它重新载入。")
                }
            }

            if !visionModels.isEmpty {
                Section {
                    ForEach(visionModels) { option in
                        row(option)
                        if asking == option {
                            SwapConfirmRow(option: option) { asking = nil }
                        }
                    }
                } header: {
                    Text("视觉模型")
                } footer: {
                    Text("能看图、读文档，用文字回答。")
                }
            }

            if !textModels.isEmpty {
                Section {
                    ForEach(textModels) { option in
                        row(option)
                        if asking == option {
                            SwapConfirmRow(option: option) { asking = nil }
                        }
                    }
                } header: {
                    Text("文本模型")
                } footer: {
                    Text("只处理文字，更快也更省电。")
                }
            }

            if !otherModels.isEmpty {
                Section("其他") {
                    ForEach(otherModels) { option in
                        row(option)
                        if asking == option {
                            SwapConfirmRow(option: option) { asking = nil }
                        }
                    }
                }
            }

            if filtered.isEmpty {
                Section {
                    ContentUnavailableView {
                        Label("没有这类模型", systemImage: "cpu")
                    } description: {
                        Text("换个筛选看看，或者等模型下载完。")
                    }
                }
            }

        }
        .navigationTitle("模型")
        .confirmationDialog("移除这个模型？", item: $removing, titleVisibility: .visible) { option in
            Button("移除", role: .destructive) { model.removeModel(option.id) }
        } message: { option in
            Text("释放 \(Copy.size(option.sizeGB))，再用要重新下载。")
        }
    }

    /// Chips, not a segmented control: the counts differ a lot and a chip can carry its number.
    private var filterRow: some View {
        ScrollView(.horizontal) {
            HStack(spacing: 8) {
                ForEach(Filter.allCases) { item in
                    let count = model.catalog.filter(item.matches).count
                    Button {
                        withAnimation(.snappy(duration: 0.18)) { filter = item }
                    } label: {
                        HStack(spacing: 5) {
                            Text(item.title)
                            Text("\(count)")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.tertiary)
                        }
                        .font(.footnote.weight(.medium))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 7)
                        .background(
                            filter == item ? AnyShapeStyle(.tint.opacity(0.14)) : AnyShapeStyle(.fill.quaternary),
                            in: .capsule
                        )
                        .overlay {
                            Capsule().strokeBorder(
                                filter == item ? AnyShapeStyle(.tint.opacity(0.5)) : AnyShapeStyle(.separator),
                                lineWidth: 0.75
                            )
                        }
                        .foregroundStyle(filter == item ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(filter == item ? [.isButton, .isSelected] : .isButton)
                }
            }
            .padding(.horizontal, 4)
        }
        .scrollIndicators(.hidden)
    }

    /// Two lines and one action. The state of a row is its trailing control, so the row never grows
    /// a second button row just to say "installed".
    private func row(_ option: ModelOption) -> some View {
        let isCurrent = option.id == model.currentOptionID
        let isInstalled = model.installed.contains(option.id)
        let isDownloading = model.download?.optionID == option.id

        return VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Label {
                    Text(option.name)
                } icon: {
                    Image(systemName: option.kind == .vision ? "eye" : "text.alignleft")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Spacer(minLength: 4)
                control(option, isCurrent: isCurrent, isInstalled: isInstalled, isDownloading: isDownloading)
            }

            Text("\(Copy.size(option.sizeGB)) · \(Copy.capabilities(option))")
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)

            if isDownloading, let state = model.download {
                ProgressView(value: state.fraction)
                HStack {
                    Text(Copy.downloadText(state)).font(.caption2).foregroundStyle(.secondary)
                    Spacer()
                    DownloadActions(state: state).buttonStyle(.borderless).font(.caption2)
                }
            }
        }
        .padding(.vertical, 2)
    }

    @ViewBuilder
    private func control(_ option: ModelOption, isCurrent: Bool, isInstalled: Bool, isDownloading: Bool) -> some View {
        if isDownloading {
            ProgressView().controlSize(.small)
        } else if !isInstalled {
            Button("下载") { model.startDownload(option.id) }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(model.download != nil)
        } else if isCurrent {
            HStack(spacing: 4) {
                Image(systemName: "checkmark").font(.caption2.weight(.semibold))
                Text(model.loadingOptionID == option.id ? "载入中" : "使用中").font(.caption)
            }
            .foregroundStyle(.tint)
        } else {
            Button("换用") {
                if model.reply != nil {
                    model.setModel(option.id)
                } else {
                    asking = option
                }
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(model.loadingOptionID != nil)
            .contextMenu {
                Button("移除", systemImage: "trash", role: .destructive) { removing = option }
            }
        }
    }
}
