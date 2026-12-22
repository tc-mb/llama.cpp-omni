import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import SidelampMacMedia
import SwiftUI

struct ModelSettingsPage: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.modelDownloads) private var downloads
    @State private var switchingID: String?
    @State private var savedDirectorySize: DirectorySize = .estimating

    @Bindable var prefs: AppPreferences
    @Bindable var store: DuplexSessionStore
    let savedModels: SavedModelDirectoryStore
    let onChooseModelDirectory: () -> Void
    var onChooseModelDirectoryForProfile: ((ModelProfile) -> Void)? = nil
    let onLoadSavedModel: () -> Void
    let onReloadModel: () -> Void
    let onUnloadModel: () -> Void
    let onOpenPerformanceMonitor: () -> Void
    let onReportError: (String) -> Void

    private enum DirectorySize {
        case estimating, available(UInt64), unavailable

        var label: String {
            switch self {
            case .estimating: AppLS("正在估算磁盘体积…")
            case .available(let bytes): InstrumentText.disk(bytes)
            case .unavailable: AppLS("无法估算磁盘体积")
            }
        }
    }

    var body: some View {
        Form {
            currentSlotSection
            catalogSection
            savedDirectorySection
            parametersSection
            launchSection
        }
        .formStyle(.grouped)
    }

    private var currentSlotSection: some View {
        Section {
            LabeledContent("当前服务模型") {
                Text(store.selectedModel.displayName)
                    .fontWeight(.medium)
            }
            if store.isDeveloperMode {
                LabeledContent("能力角色") {
                    Text(store.selectedModel.family.roleTitle)
                        .foregroundStyle(.secondary)
                }
            }
            LabeledContent("模型状态") {
                Text(bundleStatusText)
                    .foregroundStyle(store.isModelLoaded ? theme.jade : .secondary)
            }
            if store.isModelLoaded, store.isDeveloperMode {
                ModelResidentMemoryRowLeaf(store: store)
            }
            let showsLoadedOmniAction = savedModels.savedO5 != nil && !store.residentModelIDs.contains(ModelCatalog.omni5.id)
            if canImportDirectories || showsLoadedOmniAction || store.isModelLoaded || store.pendingReloadRequired {
                HStack(spacing: 10) {
                    if canImportDirectories {
                        Button(savedModels.savedO5 == nil ? AppLS("导入本地模型…") : AppLS("导入其他模型…"), action: onChooseModelDirectory)
                            .disabled(store.isGeneratingTurn || !store.canReloadOrStartModel)
                    }
                    if showsLoadedOmniAction {
                        Button("载入上次 Omni", action: onLoadSavedModel)
                            .disabled(store.isGeneratingTurn || !store.canReloadOrStartModel)
                    }
                    if store.isModelLoaded || store.pendingReloadRequired {
                        Button("立即重载", action: onReloadModel)
                            .disabled(store.isGeneratingTurn || !store.canReloadOrStartModel)
                    }
                    if store.isModelLoaded {
                        Button("释放内存", action: onUnloadModel)
                            .disabled(!store.canModifyLoadedModel)
                    }
                }
            }
        } header: {
            Text("当前模型")
        } footer: {
            if store.isVoiceSession {
                Text("通话或持续倾听中无法切换或释放模型，结束后可再操作。")
            } else if canImportDirectories {
                Text("导入模型不会改动原文件。")
            }
        }
    }

    private static var idleAutoUnloadOptions: [(label: String, minutes: Int)] {
        [
            (AppLS("15 分钟"), 15),
            (AppLS("30 分钟（默认）"), 30),
            (AppLS("60 分钟"), 60),
            (AppLS("从不自动释放"), 0)
        ]
    }

    private var launchSection: some View {
        Section {
            Toggle("启动时自动载入上次模型", isOn: $prefs.autoLoadLastModelOnLaunch)

            Picker("空闲自动释放统一内存", selection: $prefs.idleAutoUnloadMinutes) {
                ForEach(Self.idleAutoUnloadOptions, id: \.minutes) { option in
                    Text(option.label).tag(option.minutes)
                }
            }
        } header: {
            Text("启动与内存回收")
        } footer: {
            Text("空闲超时后自动释放统一内存；插电处于「持续倾听」常驻态时不会强制卸载模型，离电或切回待命后按此规则生效。")
        }
    }

    private var savedDirectorySection: some View {
        let rememberedSpecialists = store.availableModels.compactMap { profile -> (ModelProfile, SavedSpecialistModelInfo)? in
            guard let info = savedModels.savedSpecialists[profile.id] else { return nil }
            return (profile, info)
        }
        let hasAssociations = savedModels.savedO5 != nil || !rememberedSpecialists.isEmpty
        return Section {
            if let info = savedModels.savedO5 {
                LabeledContent("Omni 已关联目录") {
                    Text(info.folderName).foregroundStyle(.secondary)
                }
                LabeledContent("外部目录占用") {
                    Text(savedDirectorySize.label).monospacedDigit().foregroundStyle(.secondary)
                }
                if store.isDeveloperMode {
                    LabeledContent("模型文件") {
                        Text(info.modelFilename)
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                    }
                }
                HStack(spacing: 12) {
                    if canImportDirectories {
                        Button("导入或更换…", action: onChooseModelDirectory)
                            .disabled(store.isGeneratingTurn || !store.canReloadOrStartModel)
                    }
                    Button("取消关联", role: .destructive) {
                        savedModels.clear()
                    }
                    .tint(theme.cinnabar)
                }
            }
            ForEach(rememberedSpecialists, id: \.0.id) { profile, info in
                LabeledContent(profile.displayName) {
                    HStack(spacing: 8) {
                        Text(info.folderName)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Button("取消关联", role: .destructive) {
                            savedModels.clearSpecialist(profileID: profile.id)
                            (store.runtime as? any ModelImportRuntime)?.unregisterSpecialistWeights(forProfileID: profile.id)
                        }
                        .buttonStyle(.borderless)
                        .tint(theme.cinnabar)
                    }
                }
            }
            if canImportDirectories && !hasAssociations {
                Text("可选择 MiniCPM-Omni-5 完整目录或其中的主模型文件，也可导入 MiniCPM5、MiniCPM-V 4.7 或 MiniCPM-OCR 1.0 专才模型。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        } header: {
            if canImportDirectories || hasAssociations { Text("已关联的本地模型目录") }
        } footer: {
            if hasAssociations {
                Text("取消关联仅移除记录，不会删除磁盘上的原文件夹。")
            }
        }
        .task(id: savedModels.associationRevision) { await estimateSavedDirectorySize() }
    }

    @ViewBuilder
    private var parametersSection: some View {
        if store.selectedModel.id == ModelCatalog.omni5.id {
            Section("模型参数") {
                Text("MiniCPM-Omni-5 使用内置参考音色与默认 4K 实时上下文窗口；若目录包含视觉组件，将随模型一并载入。")
                    .foregroundStyle(.secondary)
                if store.isDeveloperMode {
                    Text("专家加载方式、Token2Wav 步数与开口倾向位于「开发者」页。")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button("打开诊断与性能 (⌥⌘P)", action: onOpenPerformanceMonitor)
                }
            }
        } else {
            specialistParametersSection
        }
    }

    /// Exposes only parameters that `LlamaTurnBasedAdapter` actually reads (`nCtx`, `nGpuLayers`,
    /// and `defaultDeepThinking` for text-code specialists), never mutating co-resident O5's `listenProbScale`.
    private var specialistParametersSection: some View {
        let tech = store.isDeveloperMode
        let fit = store.memoryFit(for: store.selectedModel)
        let defaults = DuplexTuningParams()
        let isModified = store.params.nCtx != defaults.nCtx || store.params.nGpuLayers != defaults.nGpuLayers

        return Section {
            if store.selectedModel.family == .textCode {
                Toggle("文字回答默认开启深度思考", isOn: $prefs.defaultDeepThinking)
            }

            Picker(tech ? AppLS("对话记忆长度 (n_ctx)") : AppLS("对话记忆长度"), selection: Binding(
                get: { store.params.nCtx },
                set: { store.updateContextLength($0) }
            )) {
                ForEach(contextLengths, id: \.self) { length in
                    Text(tech ? "\(length.formatted()) token" : AppLS("\(length.formatted()) 字容量")).tag(length)
                }
            }

            LabeledContent("内存评估") {
                HStack(spacing: 8) {
                    Text(fit.summaryText)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    MemoryFitBadge(fit: fit)
                }
            }

            LabeledContent(tech ? AppLS("GPU 加速层数 (n_gpu_layers)") : AppLS("GPU 加速层数")) {
                HStack(spacing: 8) {
                    Text("\(store.params.nGpuLayers)")
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                    Stepper("", value: Binding(
                        get: { store.params.nGpuLayers },
                        set: { next in store.updateTuningParams { $0.nGpuLayers = next } }
                    ), in: 0...99)
                    .labelsHidden()
                    .accessibilityLabel("GPU 加速层数")
                }
            }

            if isModified {
                Button("恢复专才默认参数") {
                    store.updateTuningParams {
                        $0.nCtx = defaults.nCtx
                        $0.nGpuLayers = defaults.nGpuLayers
                    }
                }
            }

            if store.pendingReloadRequired {
                LabeledContent {
                    Button("立即重载", action: onReloadModel)
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(store.isGeneratingTurn || !store.canReloadOrStartModel)
                } label: {
                    Text("参数已修改，重新载入模型后生效。")
                        .font(.caption)
                        .foregroundStyle(theme.amber)
                }
            }

            if store.isDeveloperMode {
                Button("打开诊断与性能 (⌥⌘P)", action: onOpenPerformanceMonitor)
            }
        } header: {
            Text("专才模型参数")
        } footer: {
            Text("仅显示当前专才模型实际生效的参数；更改上下文长度或 GPU 加速层数需重新载入后生效。")
        }
    }

    private var canImportDirectories: Bool {
        store.capabilities.allows(.localDirectoryImport)
    }

    /// Weights are on this Mac: a managed download, a remembered import, or already resident.
    private func hasFiles(_ profile: ModelProfile) -> Bool {
        _ = downloads?.installRevision
        if store.residentModelIDs.contains(profile.id) { return true }
        if downloads?.hasInMemoryInstalledModel(profile.id) == true { return true }
        if MacDesktopActions.managedModelDirectory(for: profile) != nil { return true }
        if profile.id == ModelCatalog.omni5.id { return savedModels.savedO5 != nil }
        return savedModels.savedSpecialists[profile.id] != nil
    }

    private func estimateSavedDirectorySize() async {
        savedDirectorySize = .estimating
        guard savedModels.savedO5 != nil else { return }
        do {
            let directory = try savedModels.inventoryDirectoryURL()
            let bytes = try await LocalStorageInventory.estimateExternalDirectoryBytes(at: directory)
            if !Task.isCancelled { savedDirectorySize = .available(bytes) }
        } catch {
            if !Task.isCancelled { savedDirectorySize = .unavailable }
        }
    }

    private var supportedModels: [ModelProfile] {
        store.availableModels.filter(store.capabilities.supportsLoading)
    }

    private var unavailableModels: [ModelProfile] {
        store.availableModels.filter { !store.capabilities.supportsLoading($0) }
    }

    private var contextLengths: [Int] {
        let standard = [2048, 4096, 8192, 16384, 32768, 65536, 131072]
        return Set(standard.filter { $0 <= store.selectedModel.contextLengthMax } + [store.params.nCtx]).sorted()
    }

    private var bundleStatusText: String {
        if store.pendingReloadRequired { return AppLS("需重载") }
        switch store.bundleState {
        case .loading(let stage, _): return RuntimeCopy.loadingStage(stage, technical: store.isDeveloperMode)
        case .quarantined(_, let waiting): return waiting ? AppLS("正在重置服务") : AppLS("服务已重置")
        case .unloaded, .loaded, .unloading, .failed: return RuntimeCopy.readiness(store.bundleState)
        }
    }

    private var catalogSection: some View {
        Section {
            ForEach(supportedModels) { profile in
                catalogRow(profile, available: true)
            }
            ForEach(unavailableModels) { profile in
                catalogRow(profile, available: false)
            }
        } header: {
            Text("模型库")
        } footer: {
            Text("本机模型保存在这台 Mac，不会进入 Time Machine 备份；已根据这台 Mac 的内存自动评估可运行性。")
        }
    }

    @ViewBuilder
    private func catalogRow(_ profile: ModelProfile, available: Bool) -> some View {
        let fit = store.memoryFit(for: profile)
        let selected = store.selectedModel.id == profile.id
        let resident = store.residentModelIDs.contains(profile.id)
        let installed = hasFiles(profile)

        HStack(alignment: .top, spacing: 10) {
            Image(systemName: profile.family.symbolName)
                .foregroundStyle(available ? theme.ink2 : theme.ink3)
                .frame(width: 20)

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(profile.displayName)
                        .fontWeight(selected ? .semibold : .regular)
                    if let note = profile.availabilityNote {
                        Text(note)
                            .font(.caption2)
                            .foregroundStyle(theme.amber)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(theme.amberSoft, in: .capsule)
                    } else if !available {
                        Text("暂不可用")
                            .font(.caption2)
                            .foregroundStyle(theme.ink2)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(theme.sunken, in: .capsule)
                    } else if resident {
                        Text("运行中")
                            .font(.caption2)
                            .foregroundStyle(theme.jade)
                    }
                }
                Text(profile.summary)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                if store.isDeveloperMode {
                    Text("\(profile.family.roleTitle) · \(profile.parameterLabel) · \(profile.quantizationLabel)")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.tertiary)
                }
                if available && !installed {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        ModelDownloadControl(profile: profile)
                        if canImportDirectories {
                            Button("从本地目录导入…") {
                                if let onChooseModelDirectoryForProfile {
                                    onChooseModelDirectoryForProfile(profile)
                                } else {
                                    onChooseModelDirectory()
                                }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(store.isGeneratingTurn || !store.canReloadOrStartModel)
                        }
                    }
                    .padding(.top, 4)
                }
            }

            Spacer()

            VStack(alignment: .trailing, spacing: 4) {
                if store.isDeveloperMode {
                    Text(InstrumentText.modelMemoryLabel(for: profile, fit: fit, in: store))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(available ? .primary : .secondary)
                }
                if fit.level != .fits {
                    MemoryFitBadge(fit: fit)
                }
            }

            // The hidden 「切换」 reserves the widest state, so checkmarks, buttons and blanks share one column.
            ZStack(alignment: .trailing) {
                Button("切换") {}
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .hidden()
                    .accessibilityHidden(true)
                if available && installed {
                    if switchingID == profile.id {
                        ProgressView().controlSize(.small)
                    } else if selected {
                        Image(systemName: "checkmark.circle.fill")
                            .foregroundStyle(theme.jade)
                    } else {
                        Button("切换") {
                            switchModel(profile)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(switchingID != nil || !store.canReloadOrStartModel)
                    }
                }
            }
        }
        .opacity(available ? 1 : 0.68)
    }

    private func switchModel(_ profile: ModelProfile) {
        let fit = store.memoryFit(for: profile)
        guard fit.level == .fits || fit.level == .tight else {
            onReportError(fit.summaryText)
            return
        }
        switchingID = profile.id
        Task {
            defer { switchingID = nil }
            if !store.residentModelIDs.contains(profile.id) {
                if profile.id == ModelCatalog.omni5.id, savedModels.savedO5 != nil {
                    if let message = await MacDesktopActions.loadSavedDirectory(store: store, savedStore: savedModels) {
                        onReportError(message)
                    }
                    return
                }
                if profile.id != ModelCatalog.omni5.id, savedModels.savedSpecialists[profile.id] != nil {
                    if let message = await MacDesktopActions.loadSavedSpecialist(profile, store: store, savedStore: savedModels) {
                        onReportError(message)
                    }
                    return
                }
                if MacDesktopActions.managedModelDirectory(for: profile) != nil {
                    if let message = await MacDesktopActions.loadManagedModel(profile, store: store) {
                        onReportError(message)
                    }
                    return
                }
            }
            do {
                try await store.switchModel(to: profile)
            } catch {
                onReportError(error.localizedDescription)
            }
        }
    }
}

/// Leaf view for live resident memory reading (`D36`).
private struct ModelResidentMemoryRowLeaf: View {
    let store: DuplexSessionStore

    var body: some View {
        let profile = store.selectedModel
        LabeledContent("运行内存") {
            Text(InstrumentText.modelMemoryLabel(for: profile, fit: store.memoryFit(for: profile), in: store))
                .monospacedDigit()
                .foregroundStyle(.secondary)
        }
    }
}
