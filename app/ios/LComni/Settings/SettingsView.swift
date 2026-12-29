import AVFoundation
import LComniCore
import SwiftUI
import Photos
import UniformTypeIdentifiers

/// The list: what people want to do, not a mirror of the internal page enum.
struct SettingsIndex: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Form {
            Section {
                NavigationLink(value: SettingsPage.models) {
                    HStack(spacing: 12) {
                        Image(systemName: "cpu").foregroundStyle(.tint).frame(width: 24)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("模型")
                            Text(model.currentOption.map { "\($0.name) · \(Copy.size($0.sizeGB))" } ?? String(localized: "还没选模型"))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            } header: {
                Text("这台设备")
            }

            // Three bands, in the order a reader thinks about them: which model, how it answers,
            // then the app around it. 通用 is about LComni itself (language, what opens on launch),
            // so it belongs with 隐私 rather than above the model.
            Section {
                link(.reply, "回答与人设", "text.bubble")
                link(.generation, "生成与性能", "speedometer")
                link(.parameters, "生成参数", "slider.horizontal.3")
            } header: {
                Text("回答")
            }

            Section {
                link(.general, "通用", "gearshape")
                link(.privacy, "隐私与数据", "checkmark.shield")
            } header: {
                Text("LComni")
            } footer: {
                Text("模型和对话都在这台设备上。下载模型时会联网，其余时候不联网。")
            }
        }
        .navigationTitle("设置")
        .navigationBarTitleDisplayMode(.inline)
    }

    private func link(_ page: SettingsPage, _ title: LocalizedStringKey, _ image: String) -> some View {
        NavigationLink(value: page) { Label(title, systemImage: image) }
    }
}

/// One settings page, by route.
struct SettingsDestination: View {
    let page: SettingsPage

    var body: some View {
        switch page {
        case .index: SettingsIndex()
        case .general: GeneralSettings()
        case .reply: ReplySettings()
        case .models: ModelSettings()
        case .generation: GenerationSettings()
        case .privacy: PrivacySettings()
        case .parameters: ParameterSettings()
        }
    }
}

/// A switch with one line of consequence under it.
struct SettingToggle: View {
    let title: LocalizedStringKey
    var detail: LocalizedStringKey?
    @Binding var isOn: Bool

    var body: some View {
        Toggle(isOn: $isOn) {
            Text(title)
            if let detail { Text(detail) }
        }
    }
}

/// A title, a line of consequence, and a control. Accessibility sizes put the control below the text.
struct ActionRow<Control: View>: View {
    @Environment(\.dynamicTypeSize) private var typeSize
    let title: LocalizedStringKey
    let detail: LocalizedStringKey
    @ViewBuilder let control: Control

    var body: some View {
        let layout = typeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 8))
            : AnyLayout(HStackLayout())
        layout {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                Text(detail).font(.subheadline).foregroundStyle(.secondary)
            }
            if !typeSize.isAccessibilitySize { Spacer(minLength: 8) }
            control.fixedSize(horizontal: !typeSize.isAccessibilitySize, vertical: true)
        }
    }
}

private struct GeneralSettings: View {
    @Environment(AppModel.self) private var model
    @State private var asksRestart = false

    /// Marketing version and build, e.g. `0.1 (1)`. Both matter for a beta: the first is what a
    /// reader recognises, the second is what tells two builds of the same version apart.
    static var version: String {
        let info = Bundle.main.infoDictionary
        let short = info?["CFBundleShortVersionString"] as? String ?? "0"
        let build = info?["CFBundleVersion"] as? String ?? "0"
        return "\(short) (\(build))"
    }

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                Picker("界面语言", selection: $model.prefs.uiLanguage) {
                    Text("跟随系统").tag(AppLanguage.system)
                    ForEach(AppLanguage.allCases.filter { $0 != .system }, id: \.self) { language in
                        // Named in its own language: no translation, and the reader recognises it.
                        Text(verbatim: language.nativeName).tag(language)
                    }
                }
            } footer: {
                Text("改完需要重新打开 LComni 才会生效。")
            }
            Section("打开时") {
                Picker("打开时进入", selection: $model.prefs.openTo) {
                    Text("新对话").tag(OpenTo.new)
                    Text("上次的对话").tag(OpenTo.last)
                }
            }

            // Network policy, not a model fact: it applies to every download whichever model is
            // picked. It used to sit at the bottom of 模型, inside a `catalog.isEmpty` guard — which
            // meant that with the catalog unreachable (offline, endpoint down) the setting could not
            // be reached at all, exactly when a reader would want to look for it.
            Section {
                SettingToggle(
                    title: "只在 Wi-Fi 下下载",
                    detail: "用蜂窝网络下载会消耗流量：模型从几百 MB 到十几 GB。",
                    isOn: $model.prefs.wifiOnly
                )
            } header: {
                Text("下载")
            }

            // A beta needs this: a tester reporting a problem has to be able to say which build it
            // was, and TestFlight shows the version in the app switcher but not the build number.
            Section {
                LabeledContent("版本") {
                    Text(verbatim: Self.version)
                        .foregroundStyle(.secondary)
                        .accessibilityLabel(String(localized: "版本 \(Self.version)", comment: "Version line in settings; placeholder is a version number."))
                }
            } header: {
                Text("关于")
            } footer: {
                Text("测试版：这个版本还不完整，功能会变。")
            }
        }
        .navigationTitle("通用")
        .onChange(of: model.prefs.uiLanguage) { _, language in
            // The OS reads `AppleLanguages` when the process starts, so this lands on the next
            // launch. `系统` removes the override rather than writing an empty array, which would
            // leave the app with no language at all.
            language.apply()
            asksRestart = true
        }
        .alert("界面语言已更改", isPresented: $asksRestart) {
            Button("好") {}
        } message: {
            Text("重新打开 LComni 后生效。")
        }
    }
}

private struct ReplySettings: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                Picker("回答语言", selection: $model.prefs.replyLanguage) {
                    Text("跟随界面语言").tag(ReplyLanguage.ui)
                    Text("跟随我说的语言").tag(ReplyLanguage.speech)
                    Text(verbatim: "简体中文").tag(ReplyLanguage.zhHans)
                    Text(verbatim: "繁體中文（台灣）").tag(ReplyLanguage.zhHantTW)
                    Text(verbatim: "繁體中文（香港）").tag(ReplyLanguage.zhHantHK)
                    Text(verbatim: "English").tag(ReplyLanguage.en)
                }
                Picker("回答长度", selection: $model.prefs.replyLength) {
                    Text("简短").tag(ReplyLength.short)
                    Text("适中").tag(ReplyLength.normal)
                    Text("详细").tag(ReplyLength.long)
                }
                TextField("怎么称呼你", text: $model.prefs.callName, prompt: Text("可不填"))
            } header: {
                Text("回答")
            } footer: {
                Text("下一条消息生效。")
            }
            Section("人设") {
                TextEditor(text: $model.persona)
                    .frame(minHeight: 120)
                    .accessibilityLabel("系统提示词")
            }
        }
        .navigationTitle("回答与人设")
    }
}

private struct PrivacySettings: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openURL) private var openURL
    @Environment(\.dynamicTypeSize) private var typeSize
    @State private var confirmsClear = false
    @State private var camera = AVCaptureDevice.authorizationStatus(for: .video)
    @State private var photos = PHPhotoLibrary.authorizationStatus(for: .readWrite)

    var body: some View {
        @Bindable var model = model
        let summary = Copy.privacySummary(model.privacy)
        Form {
            Section {
                Label {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(summary.title).font(.headline)
                        Text(summary.detail).font(.subheadline).foregroundStyle(.secondary)
                    }
                } icon: {
                    Image(systemName: "checkmark.shield").foregroundStyle(.tint)
                }
            }

            Section("对话记录") {
                SettingToggle(title: "保存对话记录", detail: "关闭后，对话只在打开期间存在。", isOn: $model.prefs.keepHistory)
            }

            Section("设备权限") {
                permission("摄像头", "拍照提问", label(camera))
                permission("相册", "选图提问", label(photos))
            }

            Section {
                SettingToggle(title: "切到后台时隐藏内容", detail: "在最近使用的应用里显示空白。", isOn: $model.prefs.hidePreview)
                SettingToggle(title: "录屏时遮盖内容", isOn: $model.prefs.coverWhileRecording)
            } header: {
                Text("访问")
            } footer: {
                Text("应用锁还没做：打开 LComni 不需要验证。")
            }

            Section {
                Button("清除全部对话", role: .destructive) { confirmsClear = true }
            } header: {
                Text("数据")
            } footer: {
                Text("对话、图片和文件全部保存在这台设备上。只有下载模型时会联网，回答不联网。")
            }
        }
        .navigationTitle("隐私与数据")
        .confirmationDialog("清除全部对话？", isPresented: $confirmsClear, titleVisibility: .visible) {
            Button("清除", role: .destructive) { model.clearAll() }
        } message: {
            Text("对话和材料都会从这台设备上删除。")
        }
        .task {
            photos = PHPhotoLibrary.authorizationStatus(for: .readWrite)
        }
    }

    private func permission(_ title: LocalizedStringKey, _ detail: LocalizedStringKey, _ status: LocalizedStringKey) -> some View {
        LabeledContent {
            HStack {
                Text(status)
                Button("管理") { openURL(SystemSettings.url) }.buttonStyle(.borderless)
            }
        } label: {
            Text(title)
            Text(detail)
        }
    }

    private func label(_ status: PHAuthorizationStatus) -> LocalizedStringKey {
        switch status {
        case .authorized, .limited: "已允许"
        case .denied, .restricted: "已拒绝"
        default: "未决定"
        }
    }

    private func label(_ status: AVAuthorizationStatus) -> LocalizedStringKey {
        switch status {
        case .authorized: "已允许"
        case .denied, .restricted: "已拒绝"
        default: "未决定"
        }
    }

}


private struct ParameterSettings: View {
    @Environment(AppModel.self) private var model

    private func param(_ key: WritableKeyPath<GenerationParams, Double>) -> Binding<Double> {
        Binding { model.params[keyPath: key] } set: { value in
            var next = model.params
            next[keyPath: key] = value
            model.setParams(next)
        }
    }

    private func param(_ key: WritableKeyPath<GenerationParams, Int>) -> Binding<Double> {
        Binding { Double(model.params[keyPath: key]) } set: { value in
            var next = model.params
            next[keyPath: key] = Int(value)
            model.setParams(next)
        }
    }

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                ParamSlider(title: "回答长度上限", key: "max_tokens", detail: "回答最长能写多少。", value: param(\.maxTokens), range: 256...4096, step: 256)
                ParamSlider(title: "随机程度", key: "temperature", detail: "越高越有变化，越低越稳定。", value: param(\.temperature), range: 0...1.5, step: 0.05)
                ParamSlider(title: "选词范围", key: "top_p", detail: "越小用词越保守。", value: param(\.topP), range: 0.1...1, step: 0.05)
                ParamSlider(title: "候选词数量", key: "top_k", detail: "每一步考虑多少个候选词。", value: param(\.topK), range: 1...100, step: 1)
                ParamSlider(title: "避免重复", key: "repeat_penalty", detail: "越高越不容易重复同样的话。", value: param(\.repeatPenalty), range: 1...1.5, step: 0.01)
            } header: {
                Text("采样")
            } footer: {
                Text("一步生成里怎么挑下一个词。大多数情况下不用改；改动后，运行方式会显示为“自定义”。")
            }

            Section {
                Picker("上下文长度", selection: Binding { model.params.nCtx } set: { value in
                    var next = model.params
                    next.nCtx = value
                    model.setParams(next)
                }) {
                    ForEach([2048, 4096, 8192, 16384], id: \.self) { Text(verbatim: "\($0)").tag($0) }
                }
                ParamSlider(title: "GPU 加速层数", key: "n_gpu_layers", detail: "0 表示只用 CPU。层数越多越快，占用内存也越多。", value: param(\.nGPULayers), range: 0...99, step: 1)
            } header: {
                Text("上下文与设备")
            } footer: {
                Text("上下文越长，能记住的对话越多，占用的内存也越多。")
            }

            Section {
                Button("恢复默认") { model.resetParams() }
            } footer: {
                Text("所有参数回到“均衡”的取值。")
            }

        }
        .navigationTitle("生成参数")
    }
}

private struct ParamSlider: View {
    let title: LocalizedStringKey
    let key: String
    let detail: LocalizedStringKey
    @Binding var value: Double
    let range: ClosedRange<Double>
    let step: Double

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                Text(verbatim: key).font(.caption.monospaced()).foregroundStyle(.secondary)
                Spacer()
                Text(value.formatted(.number.precision(.fractionLength(0...2)))).monospacedDigit()
            }
            Slider(value: $value, in: range, step: step) { Text(title) }
            Text(detail).font(.caption).foregroundStyle(.secondary)
        }
    }
}

#Preview {
    NavigationStack { SettingsIndex() }.environment(PreviewData.model())
}
