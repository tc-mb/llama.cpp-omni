import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

/// From the App's read-only file inventory; never implies that weights are resident.
public enum ModelWeightFiles: Equatable, Sendable {
    case remembered(folderName: String, revision: UInt64)
    case downloaded
}

public struct ModelSwitcherDirectoryAccess {
    public let readFiles: @MainActor () -> [String: ModelWeightFiles]
    public let load: (@MainActor (ModelProfile, ModelWeightFiles) async -> String?)?

    public init(readFiles: @escaping @MainActor () -> [String: ModelWeightFiles] = { [:] },
                load: (@MainActor (ModelProfile, ModelWeightFiles) async -> String?)? = nil) {
        self.readFiles = readFiles
        self.load = load
    }
}

public struct ModelSwitcherSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.sidelampMetrics) private var metrics
    @Environment(\.modelDownloads) private var downloads
    @FocusState private var listFocused: Bool
    @State private var keyboardID: String?
    @State private var hoveredID: String?
    @State private var operation: Operation?
    @State private var localFiles: [String: ModelWeightFiles] = [:]
    @State private var failure: String?
    private let store: DuplexSessionStore
    private let directoryAccess: ModelSwitcherDirectoryAccess
    /// Receives the row's profile so the import validates the folder against it (`expectedProfile`).
    private let onChooseModelDirectory: (ModelProfile?) -> Void
    private let onOpenModelLibrary: (() -> Void)?

    private enum Operation: Equatable { case load(String), release }
    private enum Activation { case dismiss, chooseDirectory, loadFiles(ModelWeightFiles), switchProfile }

    public init(store: DuplexSessionStore, directoryAccess: ModelSwitcherDirectoryAccess = .init(),
                onChooseModelDirectory: @escaping (ModelProfile?) -> Void,
                onOpenModelLibrary: (() -> Void)? = nil) {
        self.store = store
        self.directoryAccess = directoryAccess
        self.onChooseModelDirectory = onChooseModelDirectory
        self.onOpenModelLibrary = onOpenModelLibrary
    }

    private var supportedModels: [ModelProfile] { store.availableModels.filter(store.capabilities.supportsLoading) }
    private var unavailableModels: [ModelProfile] { store.availableModels.filter { !store.capabilities.supportsLoading($0) } }
    private var keyboardTargets: [ModelProfile] { supportedModels.filter { activation(for: $0) != nil } }
    private var preview: ModelProfile {
        store.availableModels.first { $0.id == (hoveredID ?? keyboardID) } ?? store.selectedModel
    }
    private var isBusy: Bool {
        if operation != nil { return true }
        switch store.bundleState {
        case .loading, .unloading: return true
        default: return false
        }
    }
    private var canActivate: Bool {
        !isBusy && !store.isGeneratingTurn && store.canReloadOrStartModel
    }
    /// D31: expose local directory import directly while hosted download URLs are unavailable.
    private var canChooseDirectory: Bool {
        store.capabilities.allows(.localDirectoryImport)
    }

    /// Files are on this Mac (managed download or remembered import), or the model is already resident.
    private func hasFiles(_ profile: ModelProfile) -> Bool {
        store.residentModelIDs.contains(profile.id)
            || localFiles[profile.id] != nil
            || downloads?.hasInMemoryInstalledModel(profile.id) == true
    }

    private func activation(for profile: ModelProfile) -> Activation? {
        guard store.capabilities.supportsLoading(profile) else { return nil }
        if store.isModelLoaded, store.residentModelIDs.contains(profile.id) {
            return profile.id == store.selectedModel.id ? .dismiss : .switchProfile
        }
        guard hasFiles(profile) else { return nil }
        let level = store.memoryFit(for: profile).level
        guard level == .fits || level == .tight else { return nil }
        if let files = localFiles[profile.id], directoryAccess.load != nil {
            return .loadFiles(files)
        }
        // The real Omni adapter needs a directory, not a catalog profile command.
        if profile.family == .omniDuplex,
           (!store.capabilities.engine.contains(.turnBasedText) || directoryAccess.load != nil) {
            return canChooseDirectory ? .chooseDirectory : nil
        }
        return .switchProfile
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(L("选择模型")).font(.title3.weight(.semibold))
            Text(L("切换时保留当前对话与草稿。方向键选择，回车确认。"))
                .font(.callout).foregroundStyle(theme.ink2)
            // Memory readings are technical small print; the plain list keeps the fit badge only.
            if store.isDeveloperMode { ModelBudgetRuler(store: store, profile: preview) }
            modelList
            if let failure {
                Label(failure, systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(theme.amber).accessibilityAddTraits(.updatesFrequently)
            }
            actions
        }
        .padding(22)
        .frame(idealWidth: metrics.dialogIdealWidth)
        .presentationSizing(.fitted)
        .foregroundStyle(theme.ink)
        .background(theme.surface)
        .defaultFocus($listFocused, true)
        .interactiveDismissDisabled(operation != nil)
        .task {
            localFiles = directoryAccess.readFiles()
            listFocused = true
        }
        .onChange(of: downloads?.installRevision) {
            localFiles = directoryAccess.readFiles()
        }
        .onChange(of: keyboardTargets.map(\.id), initial: true) { _, ids in
            if let keyboardID, ids.contains(keyboardID) { return }
            keyboardID = ids.first { $0 == store.selectedModel.id } ?? ids.first
        }
        .onChange(of: store.bundleState) { _, state in
            if case .failed(let reason) = state {
                failure = RuntimeCopy.faultReason(reason, technical: store.isDeveloperMode)
            }
        }
    }

    private var modelList: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    if !supportedModels.isEmpty {
                        sectionHeader(LS("可用模型"))
                        ForEach(supportedModels) { profile in
                            InstrumentHairline()
                            modelRow(profile, available: true).id(profile.id)
                        }
                        InstrumentHairline()
                    }
                    if !unavailableModels.isEmpty {
                        sectionHeader(LS("暂不可用"))
                            .padding(.top, supportedModels.isEmpty ? 0 : 14)
                        ForEach(unavailableModels) { profile in
                            InstrumentHairline()
                            modelRow(profile, available: false).id(profile.id)
                        }
                        InstrumentHairline()
                    }
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 6)
                // The model contents, not the scroll view, own the keyboard focus.
                .focusable(interactions: .edit)
                .focused($listFocused)
                .focusEffectDisabled()
                .padding(3)
                .onMoveCommand { direction in
                    guard listFocused, canActivate else { return }
                    switch direction {
                    case .up: moveSelection(-1)
                    case .down: moveSelection(1)
                    default: break
                    }
                }
                .onKeyPress(.return, phases: .down) { press in
                    guard listFocused, press.modifiers.isEmpty, canActivate,
                          let profile = keyboardTargets.first(where: { $0.id == keyboardID }) else { return .ignored }
                    activate(profile)
                    return .handled
                }
            }
            .frame(maxHeight: 460)
            .onChange(of: keyboardID) { _, id in
                if let id { proxy.scrollTo(id) }
            }
        }
    }

    private func moveSelection(_ delta: Int) {
        let targets = keyboardTargets
        guard !targets.isEmpty else { return }
        let index = targets.firstIndex { $0.id == keyboardID } ?? (delta > 0 ? -1 : targets.count)
        keyboardID = targets[max(0, min(targets.count - 1, index + delta))].id
        hoveredID = nil
    }

    @ViewBuilder private var actions: some View {
        HStack(spacing: 12) {
            if let profile = supportedModels.first(where: { $0.id == ModelCatalog.omni5.id }),
               case .remembered(let folder, _) = localFiles[profile.id], !store.residentModelIDs.contains(profile.id) {
                Button(L("载入上次目录（\(folder)）")) { activate(profile) }
                    .lineLimit(1).help(folder)
                    .disabled(!canActivate || activation(for: profile) == nil)
            }
            Spacer(minLength: 0)
            if let onOpenModelLibrary {
                Button(L("模型库管理")) {
                    dismiss()
                    onOpenModelLibrary()
                }
                .sidelampTextAction(theme.jade)
                .disabled(isBusy)
            }
            if store.isModelLoaded || operation == .release {
                Button(operation == .release ? LS("释放中…") : LS("释放内存"), action: releaseModel)
                    .sidelampTextAction(theme.ink2)
                    .disabled(isBusy || !store.canModifyLoadedModel)
            }
            Button(L("完成")) { dismiss() }
                .keyboardShortcut(.cancelAction)
                .disabled(operation != nil)
        }
    }

    private func sectionHeader(_ title: String) -> some View {
        Text(title).font(.caption.weight(.medium)).foregroundStyle(theme.ink2).padding(.bottom, 6)
    }

    private func slotStatus(_ profile: ModelProfile, resident: Bool) -> String {
        if operation == .load(profile.id) { return LS("载入中") }
        if store.selectedModel.id == profile.id {
            if case .loading = store.bundleState { return LS("载入中") }
            if case .unloading = store.bundleState { return LS("释放中") }
        }
        return resident ? LS("运行中") : LS("未加载")
    }

    @ViewBuilder private func modelRow(_ profile: ModelProfile, available: Bool) -> some View {
        let fit = store.memoryFit(for: profile)
        let resident = store.isModelLoaded && store.residentModelIDs.contains(profile.id)
        let selected = store.selectedModel.id == profile.id
        let highlighted = preview.id == profile.id
        let installed = hasFiles(profile)
        let slot = slotStatus(profile, resident: resident)
        let rowContent = HStack(alignment: .top, spacing: 12) {
            Image(systemName: profile.family.symbolName).foregroundStyle(theme.ink2).frame(width: 24)
            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .firstTextBaseline) {
                    Text(profile.displayName).font(.callout.weight(.semibold))
                    if fit.level != .fits {
                        Text(fit.badgeLabel).font(.caption).foregroundStyle(theme.amber).help(fit.summaryText)
                    }
                }
                Text(profile.summary(supportsDocumentAttachments: store.supportsDocumentAttachments))
                    .font(.caption).foregroundStyle(theme.ink2)
                if store.isDeveloperMode {
                    Text("\(profile.parameterLabel) · \(profile.quantizationLabel)")
                        .font(.caption2).monospacedDigit().foregroundStyle(theme.ink3)
                }
                if available && !installed {
                    ModelDownloadControl(profile: profile).padding(.top, 2)
                }
            }
            Spacer(minLength: 8)
            // One status marker per row; the fit note appears only when the hardware does not fit.
            VStack(alignment: .trailing, spacing: 5) {
                if available && installed {
                    Label(slot, systemImage: resident ? "circle.fill" : "circle")
                        .foregroundStyle(resident ? theme.jade : theme.ink2)
                }
                if store.isDeveloperMode {
                    Text(InstrumentText.modelMemoryLabel(for: profile, fit: fit, in: store)).monospacedDigit()
                }
                if available && !installed && canChooseDirectory {
                    Button(L("从本地目录导入…")) { chooseDirectory(for: profile) }
                        .accessibilityLabel(LS("从本地目录导入 \(profile.displayName)"))
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(!canActivate)
                }
            }
            .font(.caption)
            if operation == .load(profile.id) { ProgressView().controlSize(.small) }
            else if selected && (installed || resident) { Image(systemName: "checkmark").foregroundStyle(theme.jade) }
        }
        .padding(.horizontal, 8).padding(.vertical, 9)
        .background(highlighted ? Color.primary.opacity(0.07) : selected ? theme.raised : Color.clear, in: .rect(cornerRadius: 6))
        .contentShape(Rectangle())

        Group {
            if available && installed {
                Button { activate(profile) } label: { rowContent }
                    .buttonStyle(.plain)
                    .disabled(!canActivate || activation(for: profile) == nil)
                    .accessibilityAddTraits(highlighted ? .isSelected : [])
            } else if available {
                rowContent
            } else {
                rowContent.opacity(0.66).accessibilityElement(children: .combine)
                    .accessibilityHint(profile.availabilityNote ?? LS("当前暂不可用"))
            }
        }
        .onHover { hovering in
            if hovering { hoveredID = profile.id }
            else if hoveredID == profile.id { hoveredID = nil }
        }
    }

    private func chooseDirectory(for profile: ModelProfile) {
        guard canActivate, canChooseDirectory else { return }
        dismiss()
        onChooseModelDirectory(profile)
    }

    private func activate(_ profile: ModelProfile) {
        guard canActivate, let action = activation(for: profile) else { return }
        failure = nil
        switch action {
        case .dismiss: dismiss()
        case .chooseDirectory: chooseDirectory(for: profile)
        case .loadFiles(let files):
            guard let load = directoryAccess.load else { return }
            operation = .load(profile.id)
            Task {
                defer { operation = nil }
                if let message = await load(profile, files) {
                    failure = message
                } else if store.residentModelIDs.contains(profile.id) {
                    dismiss()
                }
                localFiles = directoryAccess.readFiles()
            }
        case .switchProfile:
            operation = .load(profile.id)
            Task {
                defer { operation = nil }
                do { try await store.switchModel(to: profile); dismiss() }
                catch { failure = error.localizedDescription }
            }
        }
    }

    private func releaseModel() {
        guard !isBusy, store.canModifyLoadedModel else { return }
        operation = .release
        failure = nil
        Task {
            defer { operation = nil }
            do { try await store.unloadModel() }
            catch { failure = error.localizedDescription }
        }
    }
}

private struct ModelBudgetRuler: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    let profile: ModelProfile

    var body: some View {
        let fit = store.memoryFit(for: profile)
        let resident = InstrumentText.measuredResidentBytes(for: store.selectedModel, in: store)
        let measured = InstrumentText.measuredResidentBytes(for: profile, in: store)
        let previewLabel = measured.map { LS("实测 \(InstrumentText.memory($0))") }
            ?? LS("预计 \(InstrumentText.memory(fit.estimatedTotalBytes))")
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Text(L("\(InstrumentText.gib(fit.deviceMemoryBytes)) · 安全上限 \(InstrumentText.gib(fit.safeBudgetBytes))"))
                    .foregroundStyle(theme.ink2)
                Spacer(minLength: 8)
                Text(previewLabel).foregroundStyle(waterColor(fit.level))
            }
            .font(.caption.monospacedDigit()).lineLimit(1)
            GeometryReader { proxy in
                let width = proxy.size.width
                let water = width * fit.deviceFraction(for: measured ?? fit.estimatedTotalBytes)
                let threshold = width * fit.deviceFraction(for: fit.safeBudgetBytes)
                ZStack(alignment: .leading) {
                    Capsule().fill(theme.line.opacity(0.5))
                    if let resident {
                        Capsule().fill(theme.jade.opacity(0.45)).frame(width: width * fit.deviceFraction(for: resident))
                    }
                    if water > 0 {
                        Capsule().fill(waterColor(fit.level).opacity(measured == nil ? 0.26 : 0.5)).frame(width: water)
                        Rectangle().fill(waterColor(fit.level)).frame(width: 1.5)
                            .offset(x: max(0, water - 1.5))
                    }
                    if threshold > 0 {
                        Rectangle().fill(theme.ink2.opacity(0.7)).frame(width: 1)
                            .offset(x: max(0, threshold - 0.5))
                    }
                }
                .clipShape(.capsule)
            }
            .frame(height: 6).accessibilityHidden(true)
            if let detail = explanation(fit) {
                Text(detail).font(.caption2.monospacedDigit()).foregroundStyle(theme.ink2).lineLimit(1).help(detail)
            }
        }
        .accessibilityElement(children: .combine)
        .help(L("\(profile.displayName) · \(previewLabel) · \(fit.badgeLabel)\n细线表示建议上限，浅色底条表示当前已占用的内存。"))
    }

    private func waterColor(_ level: MemoryFitLevel) -> Color {
        switch level {
        case .fits: theme.jade
        case .tight: theme.amber
        case .contextTooLong, .modelTooLarge: theme.cinnabar
        }
    }

    private func explanation(_ fit: MemoryFitAssessment) -> String? {
        guard let constraint = fit.constraint else { return nil }
        let length = store.params.nCtx.formatted()
        let kv = InstrumentText.memory(fit.breakdown.kvCacheBytes)
        let estimated = InstrumentText.memory(fit.estimatedTotalBytes)
        let budget = InstrumentText.memory(fit.safeBudgetBytes)
        switch constraint {
        case .lowHeadroom:
            let advice = store.params.nCtx > 1 ? LS("；可调低 n_ctx 留出余量") : ""
            return LS("n_ctx \(length) · KV 预估 \(kv) · 预计 \(estimated) 接近 \(budget) 上限\(advice)")
        case .contextExceedsBudget, .modelContextLimit:
            let reason = if case .modelContextLimit(let maxTokens) = constraint { LS("超过模型上限 \(maxTokens.formatted())") }
                         else { LS("预计 \(estimated) 超过安全上限 \(budget)") }
            let advice = fit.contextTokensWithinBudget > 0 ? LS("可调低 n_ctx") : LS("调低 n_ctx 也无法适配")
            return LS("n_ctx \(length) · KV 预估 \(kv) · \(reason)；\(advice)")
        case .fixedMemoryExceedsBudget:
            return LS("预计 \(estimated) · 不含 KV 的基础占用已超 \(budget)；调低 n_ctx 无法适配")
        case .invalidContextLength:
            return LS("n_ctx \(length) 无效；请改用有效的对话记忆长度。")
        }
    }
}

#if DEBUG
#Preview("模型切换面板", traits: .sizeThatFitsLayout) {
    PreviewStage(.ready) { ModelSwitcherSheet(store: $0, directoryAccess: .preview, onChooseModelDirectory: { _ in }) }
}
#endif
