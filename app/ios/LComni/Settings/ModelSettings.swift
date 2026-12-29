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
    @State private var install: InstallFilter = .all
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

    /// The other half of the question: what can this phone run, and what is already here. Two rows
    /// rather than one, because a capability and a state are not alternatives — "视觉" and "已下载"
    /// are both true of an installed VLM, and a single row of chips would have to drop one of them.
    enum InstallFilter: String, CaseIterable, Identifiable {
        case all, installed, missing

        var id: String { rawValue }

        var title: LocalizedStringKey {
            switch self {
            case .all: "不限"
            case .installed: "已下载"
            case .missing: "未下载"
            }
        }

        func matches(_ option: ModelOption, installed: Set<String>) -> Bool {
            switch self {
            case .all: true
            case .installed: installed.contains(option.id)
            case .missing: !installed.contains(option.id)
            }
        }
    }

    private var filtered: [ModelOption] {
        model.catalog.filter {
            filter.matches($0) && install.matches($0, installed: model.installed)
        }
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
                        Label(emptyTitle, systemImage: "cpu")
                    } description: {
                        Text(emptyHint)
                    }
                }
            }

        }
        // Re-read the leftover sizes on the way in: the page must not claim "未下载" while a
        // multi-gigabyte partial file is sitting in the container from an interrupted download.
        .task { await model.refreshPartials() }
        .navigationTitle("模型")
        .confirmationDialog("移除这个模型？", item: $removing, titleVisibility: .visible) { option in
            Button("移除", role: .destructive) { model.removeModel(option.id) }
        } message: { option in
            Text("释放 \(Copy.size(option.sizeGB))，再用要重新下载。")
        }
    }

    /// Chips, not a segmented control: the counts differ a lot and a chip can carry its number.
    ///
    /// Two rows. The counts in each row already account for the other row, so the number next to
    /// 「视觉」 tells you how many vision models survive the 「已下载」 choice, and picking a chip
    /// never lands on an empty list with no explanation.
    private var filterRow: some View {
        VStack(alignment: .leading, spacing: 8) {
            chips(Filter.allCases, selection: filter) { item in
                let count = model.catalog.filter {
                    item.matches($0) && install.matches($0, installed: model.installed)
                }.count
                return (item.title, count)
            } action: { item in
                withAnimation(.snappy(duration: 0.18)) { filter = item }
            }

            chips(InstallFilter.allCases, selection: install) { item in
                let count = model.catalog.filter {
                    filter.matches($0) && item.matches($0, installed: model.installed)
                }.count
                return (item.title, count)
            } action: { item in
                withAnimation(.snappy(duration: 0.18)) { install = item }
            }
        }
    }

    private func chips<Item: Identifiable & Equatable>(
        _ items: [Item],
        selection: Item,
        label: @escaping (Item) -> (LocalizedStringKey, Int),
        action: @escaping (Item) -> Void
    ) -> some View {
        ScrollView(.horizontal) {
            HStack(spacing: 8) {
                ForEach(items) { item in
                    let (title, count) = label(item)
                    let isSelected = selection == item
                    Button {
                        action(item)
                    } label: {
                        HStack(spacing: 5) {
                            Text(title)
                            Text("\(count)")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.tertiary)
                        }
                        .font(.footnote.weight(.medium))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 7)
                        .background(
                            isSelected ? AnyShapeStyle(.tint.opacity(0.14)) : AnyShapeStyle(.fill.quaternary),
                            in: .capsule
                        )
                        .overlay {
                            Capsule().strokeBorder(
                                isSelected ? AnyShapeStyle(.tint.opacity(0.5)) : AnyShapeStyle(.separator),
                                lineWidth: 0.75
                            )
                        }
                        .foregroundStyle(isSelected ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)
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
        let partial = isInstalled ? 0 : (model.partials[option.id] ?? 0)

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
                control(
                    option,
                    isCurrent: isCurrent,
                    isInstalled: isInstalled,
                    isDownloading: isDownloading,
                    partial: partial
                )
            }

            Text(subtitle(option, partial: partial))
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
        .swipeActions(edge: .trailing) {
            // The shortcut for people who expect it; the visible menu below is for everyone else.
            if isInstalled || partial > 0 {
                Button("移除", systemImage: "trash", role: .destructive) { askToRemove(option) }
            }
        }
    }

    /// One line of specs, plus where a half-finished download got to. The size of the leftover is
    /// the only explanation for why a model that is not installed is still using storage.
    private func subtitle(_ option: ModelOption, partial: Int64) -> String {
        let spec = "\(Copy.size(option.sizeGB)) · \(Copy.capabilities(option))"
        guard partial > 0 else { return spec }
        let got = Copy.size(Double(partial) / 1_000_000_000)
        return "\(spec) · 已下载 \(got)"
    }

    @ViewBuilder
    private func control(
        _ option: ModelOption,
        isCurrent: Bool,
        isInstalled: Bool,
        isDownloading: Bool,
        partial: Int64
    ) -> some View {
        if isDownloading {
            ProgressView().controlSize(.small)
        } else if !isInstalled {
            HStack(spacing: 10) {
                Button(partial > 0 ? "继续下载" : "下载") { model.startDownload(option.id) }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(model.download != nil)
                if partial > 0 {
                    // Its own visible control: the leftover can be several gigabytes, and finding
                    // out how to reclaim it should not require starting a download to cancel it.
                    Button("清理", role: .destructive) { model.discardPartial(option.id) }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                }
            }
        } else {
            HStack(spacing: 10) {
                if isCurrent {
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
                }
                // Remove used to live behind a long press on "换用", which nobody finds. A menu is
                // one tap away and applies to the model in use too.
                Menu {
                    Button("移除模型", systemImage: "trash", role: .destructive) { askToRemove(option) }
                } label: {
                    Image(systemName: "ellipsis.circle")
                        .font(.body)
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.borderless)
                .accessibilityLabel(Text("更多操作"))
            }
        }
    }

    private func askToRemove(_ option: ModelOption) {
        removing = option
    }

    /// The empty state says which filter emptied the list, so the way out is obvious.
    private var emptyTitle: LocalizedStringKey {
        switch install {
        case .installed: "还没有下载的模型"
        case .missing: "都下载好了"
        case .all: "没有这类模型"
        }
    }

    private var emptyHint: LocalizedStringKey {
        switch install {
        case .installed: "下面的「未下载」里挑一个下载。"
        case .missing: "切到「已下载」看已经装好的。"
        case .all: "换个筛选看看，或者等模型下载完。"
        }
    }
}
