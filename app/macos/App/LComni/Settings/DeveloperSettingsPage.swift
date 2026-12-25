import AppKit
import LComniDesign
import LComniDuplexCore
import LComniDuplexUI
import LComniMacMedia
import SwiftUI

struct DeveloperSettingsPage: View {
    @Environment(\.lcomniTheme) private var theme
    @Environment(\.modelDownloads) private var downloads
    @Bindable var prefs: AppPreferences
    let store: DuplexSessionStore
    let workspace: MacWorkspaceController
    let onOpenPerformanceMonitor: () -> Void

    @State private var isReloadingO5 = false
    @State private var o5ReloadError: String?

    private static var auditedCapabilities: [(capability: RuntimeCapability, label: String)] {
        [
            (.liveVoice, AppLS("实时语音通话")),
            (.duplexTextInject, AppLS("实时通话文字插话")),
            (.visionStillFrame, AppLS("实时视觉画面与高清图片")),
            (.screenSharing, AppLS("看屏幕")),
            (.turnBasedText, AppLS("单工文字专才")),
            (.turnBasedVisionDocs, AppLS("单工视觉与 OCR 专才")),
            (.localDirectoryImport, AppLS("导入模型文件夹"))
        ]
    }

    private var traceEnvOverride: Bool? {
        DuplexTraceCapturePolicy.environmentOverride()
    }

    var body: some View {
        Form {
            Section {
                Button("打开诊断与性能 (⌥⌘P)", action: onOpenPerformanceMonitor)

                Toggle("保存诊断追踪（三轨 PCM 与事件日志）", isOn: $prefs.diagnosticTraceEnabled)
                    .disabled(traceEnvOverride != nil)
            } header: {
                Text("诊断与追踪")
            } footer: {
                if let override = traceEnvOverride {
                    Text(override
                         ? AppLS("当前由环境变量 LCOMNI_DIAGNOSTIC_TRACE 强制开启。")
                         : AppLS("当前由环境变量 LCOMNI_DIAGNOSTIC_TRACE 强制关闭。"))
                } else {
                    Text("默认关闭。开启后将三轨 PCM 与事件日志写入会话目录的 diagnostics 子目录；底层推理引擎本身始终零落盘。")
                }
            }

            Section {
                O5LoadControlsLeaf(
                    prefs: prefs,
                    store: store,
                    workspace: workspace,
                    isReloadingO5: isReloadingO5,
                    reloadError: $o5ReloadError,
                    onReload: reloadO5
                )
            } header: {
                Text("MiniCPM-o-5_5 模型加载")
            } footer: {
                Text("LES 模型使用 256 槽按需加载专家权重，支持 5-step / 10-step Token2Wav 声码器；修改后需重新加载 MiniCPM-o-5_5 生效。")
            }

            Section {
                ListenProbScaleRow(store: store)

                Toggle("自动语音打断", isOn: $prefs.autoBargeInEnabled)

                if prefs.autoBargeInEnabled {
                    LabeledContent("打断音量阈值") {
                        HStack(spacing: 8) {
                            Text(prefs.autoBargeInThreshold.formatted(.number.precision(.fractionLength(3))))
                                .monospacedDigit()
                                .foregroundStyle(.secondary)
                            Stepper("", value: $prefs.autoBargeInThreshold, in: 0.01...0.20, step: 0.005)
                                .labelsHidden()
                                .accessibilityLabel("打断音量阈值")
                        }
                    }
                }
            } header: {
                Text("实时交互调参（MiniCPM-o-5_5）")
            }

            Section {
                Picker("采样间隔", selection: $prefs.visionSeconds) {
                    ForEach(VisionSampling.intervals, id: \.self) { Text("每 \($0) 秒一帧").tag($0) }
                }
                Picker("画面长边上限", selection: $prefs.visionEdge) {
                    ForEach(VisionSampling.edges, id: \.self) { Text("\($0) 像素").tag($0) }
                }
            } header: {
                Text("持续视觉采样")
            } footer: {
                Text("下次共享摄像头或屏幕时生效。间隔越长，画面变化越容易漏掉；分辨率越低，小字越难辨认。")
            }

            Section {
                Toggle("离线模式（阻断外部网络）", isOn: $prefs.offlineMode)
                if let log = downloads?.networkLog {
                    NetworkLogList(log: log)
                }
            } header: {
                Text("网络与审计")
            } footer: {
                Text("对话与记忆始终只在这台 Mac 上处理。联网记录只列出真正发出的请求（如模型下载），被离线模式阻断或取消的请求不会出现。")
            }

            Section {
                DisclosureGroup("查看新会话提示词") {
                    if store.isTemporary {
                        Text("当前为临时对话，不会注入个人偏好或自定义提示词。")
                            .font(.caption)
                            .foregroundStyle(theme.amber)
                    }
                    Text(verbatim: store.isTemporary ? "" : prefs.effectiveLiveSystemPrompt)
                        .font(.callout)
                        .textSelection(.enabled)
                }

                DisclosureGroup("能力就绪状态") {
                    ForEach(Self.auditedCapabilities, id: \.capability) { item in
                        let ready = store.capabilities.allows(item.capability)
                        LabeledContent(item.label) {
                            Text(ready ? AppLS("已就绪") : AppLS("暂未开放"))
                                .font(.caption.weight(.medium))
                                .foregroundStyle(ready ? theme.jade : theme.ink3)
                        }
                    }
                }
            } header: {
                Text("提示词与能力")
            }
        }
        .formStyle(.grouped)
        .task { workspace.refreshFiveStepToken2WavAvailability() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            workspace.refreshFiveStepToken2WavAvailability()
        }
        .onChange(of: store.isModelLoaded) { _, _ in
            workspace.refreshFiveStepToken2WavAvailability()
        }
    }

    private func reloadO5() {
        guard !isReloadingO5, !store.isLiveNonEnded, !store.isGeneratingTurn else { return }
        o5ReloadError = nil
        isReloadingO5 = true
        Task {
            defer {
                isReloadingO5 = false
                workspace.refreshFiveStepToken2WavAvailability()
            }
            do {
                try await workspace.reloadResidentO5()
            } catch is CancellationError {
            } catch {
                o5ReloadError = error.localizedDescription
            }
        }
    }
}

private struct O5LoadControlsLeaf: View {
    @Environment(\.lcomniTheme) private var theme
    @Bindable var prefs: AppPreferences
    let store: DuplexSessionStore
    let workspace: MacWorkspaceController
    let isReloadingO5: Bool
    @Binding var reloadError: String?
    let onReload: () -> Void

    var body: some View {
        let fiveStepAvailable = workspace.isFiveStepToken2WavAvailable
        let tenStepAvailable = workspace.isTenStepToken2WavAvailable
        let policy = store.runtime.o5LoadingPolicy
        let target = policy.resolve(
            prefs.o5LoadOptions,
            fiveStepAvailable: fiveStepAvailable,
            tenStepAvailable: tenStepAvailable
        )
        let active = store.engineRuntime.omni
        let needsReload = active?.activeToken2WavSteps.map { $0 != target.token2WavSteps } == true
            || active?.expertSlots.map { $0 != target.expertSlots } == true
        let cannotReload = store.isLiveNonEnded || store.isGeneratingTurn || isReloadingO5

        Toggle("使用 mmap 加载 MiniCPM-o-5_5 专家权重", isOn: Binding(
            get: { policy.allowsMmapToggle ? prefs.o5UseMmap : false },
            set: { next in
                guard policy.allowsMmapToggle else { return }
                prefs.o5UseMmap = next
                reloadError = nil
            }
        ))
        .disabled(isReloadingO5 || !policy.allowsMmapToggle)

        if let restrictionNote = policy.restrictionNote {
            Text(restrictionNote)
                .font(.caption)
                .foregroundStyle(.secondary)
        }

        Picker("Token2Wav 采样步数", selection: $prefs.o5Token2WavSteps) {
            Text("5-step（默认）").tag(5)
            Text("10-step").tag(10)
        }
        .pickerStyle(.segmented)
        .disabled(isReloadingO5)
        .onChange(of: prefs.o5Token2WavSteps) { _, _ in reloadError = nil }

        if prefs.o5Token2WavSteps == 5 && !fiveStepAvailable && tenStepAvailable {
            Text("模型目录没有 5-step 缓存时，自动使用 10-step。")
                .font(.caption)
                .foregroundStyle(theme.amber)
        } else if prefs.o5Token2WavSteps == 10 && !tenStepAvailable && fiveStepAvailable {
            Text("模型目录没有 10-step 缓存时，自动使用 5-step。")
                .font(.caption)
                .foregroundStyle(theme.amber)
        }

        if needsReload {
            LabeledContent {
                Button(action: onReload) {
                    if isReloadingO5 {
                        ProgressView().controlSize(.mini)
                    } else {
                        Text("重新加载 MiniCPM-o-5_5")
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(cannotReload)
                .help(store.isLiveNonEnded ? AppLS("请先结束当前实时会话再重新加载 MiniCPM-o-5_5") : AppLS("重新加载 MiniCPM-o-5_5 以应用模型设置"))
            } label: {
                Text("重新加载 MiniCPM-o-5_5 后生效")
                    .font(.caption)
                    .foregroundStyle(theme.amber)
            }
        }

        if let error = reloadError {
            Text(error)
                .font(.caption)
                .foregroundStyle(theme.cinnabar)
        }
    }
}

private struct ListenProbScaleRow: View {
    let store: DuplexSessionStore
    private let defaultScale = DuplexTuningParams().listenProbScale

    var body: some View {
        let value = store.params.listenProbScale
        let isModified = abs(value - defaultScale) > 0.001
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("开口倾向 (listen_prob_scale)")
                Spacer(minLength: 8)
                if isModified {
                    Button("恢复默认") {
                        Task { await store.updateListenProbScale(defaultScale) }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }
            // The slider runs reversed: right is a smaller scale, which speaks up more readily.
            HStack(spacing: 10) {
                Slider(
                    value: Binding(
                        get: { 2.5 - store.params.listenProbScale },
                        set: { raw in
                            let target = ((2.5 - raw) * 10).rounded() / 10
                            Task { await store.updateListenProbScale(target) }
                        }
                    ),
                    in: 0.5...2.0,
                    step: 0.1
                ) {
                    Text("开口倾向")
                } minimumValueLabel: {
                    Text("更克制").font(.caption).foregroundStyle(.secondary)
                } maximumValueLabel: {
                    Text("更积极").font(.caption).foregroundStyle(.secondary)
                }
                .labelsHidden()
                .accessibilityValue(value.formatted(.number.precision(.fractionLength(1))))
                Text(value.formatted(.number.precision(.fractionLength(1))))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
            Text("实时生效，数值越小越积极开口，默认 1.0。")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(.vertical, 2)
    }
}

/// `I7` network log: one row per download task with purpose, hosts, files and bytes actually transferred.
private struct NetworkLogList: View {
    let log: NetworkActivityLog
    @State private var expanded = false

    var body: some View {
        DisclosureGroup(isExpanded: $expanded) {
            if log.entries.isEmpty {
                Text("尚无联网记录。").font(.caption).foregroundStyle(.secondary)
            } else {
                ForEach(log.entries) { entry in
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text(title(entry)).font(.callout)
                            Spacer()
                            Text(entry.updatedAt.formatted(date: .abbreviated, time: .shortened))
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        Text("\(entry.purposes.map(\.label).joined(separator: "、")) · \(entry.hosts.joined(separator: "、"))")
                            .font(.caption).foregroundStyle(.secondary)
                        Text("\(entry.files.joined(separator: "、")) · \(ByteCountFormatter.string(fromByteCount: entry.bytes, countStyle: .file))")
                            .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                            .lineLimit(2).truncationMode(.middle)
                    }
                    .accessibilityElement(children: .combine)
                }
                Button("清除记录", role: .destructive) { log.clear() }
                    .buttonStyle(.link)
                    .font(.caption)
            }
        } label: {
            LabeledContent("联网记录") {
                Text(log.entries.isEmpty ? AppLS("无") : AppLS("\(log.entries.count) 项"))
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func title(_ entry: NetworkLogEntry) -> String {
        ModelCatalog.all.first { $0.id == entry.subject }.map { AppLS("下载 \($0.displayName)") } ?? entry.subject
    }
}
