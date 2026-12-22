import AppKit
import ServiceManagement
import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import SwiftUI

struct GeneralSettingsPage: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.companionHotKey) private var hotKeys
    @Bindable var prefs: AppPreferences
    @Bindable var store: DuplexSessionStore
    var resetRevision: Int = 0
    @State private var launchAtLogin = SMAppService.mainApp.status == .enabled
    @State private var launchAtLoginError: String?
    @AppStorage(GenerationSwitchGuard.skipConfirmationKey) private var skipsStopGenerationConfirmation = false

    private var companionKeys: String {
        (hotKeys?.combo ?? .companionDefault).displayString
    }

    /// In-window app shortcuts, read-only; standard macOS ones (⌘V, ⌘,) are not repeated here.
    private var shortcuts: [(key: String, label: LocalizedStringResource)] {
        var items: [(String, LocalizedStringResource)] = [
            ("⌘N", "新建对话"),
            ("⌘K", "手动选择模型")
        ]
        if store.isDeveloperMode { items.append(("⌥⌘P", "诊断与性能")) }
        return items
    }

    var body: some View {
        Form {
            Section {
                Picker("界面语言", selection: $prefs.appLanguage) {
                    ForEach(AppInterfaceLanguage.allCases) { language in
                        Text(language.nativeDisplayName).tag(language)
                    }
                }
            } header: {
                Text("语言")
            } footer: {
                Text("界面语言会立即生效，与模型的回答语言分开设置。")
            }

            Section {
                Toggle("在菜单栏保留图标", isOn: $prefs.keepInMenuBar)
                Toggle("登录 Mac 时自动启动", isOn: Binding(get: { launchAtLogin }, set: setLaunchAtLogin))
                Toggle("后台持续倾听或通话时自动显示伴侣浮条", isOn: $prefs.autoShowCompanionInBackground)
            } header: {
                Text("桌面常驻与启动")
            } footer: {
                if let launchAtLoginError {
                    Text(launchAtLoginError)
                } else {
                    Text("关闭主窗口后 SideLamp 仍留在菜单栏保持待命，随时按 \(companionKeys) 或点击菜单栏图标继续。")
                }
            }

            Section {
                Toggle("对话容量圆环", isOn: $prefs.showsContextRing)
                Toggle("切换对话前确认停止生成", isOn: Binding(
                    get: { !skipsStopGenerationConfirmation },
                    set: { skipsStopGenerationConfirmation = !$0 }
                ))
            } header: {
                Text("界面提示")
            } footer: {
                if store.isDeveloperMode {
                    Text("默认保持安静。容量圆环显示在输入框里；运行负载可在工具栏右侧仪表图标查看。")
                } else {
                    Text("容量圆环显示在输入框里。")
                }
            }

            Section {
                if let hotKeys {
                    LabeledContent("显示或隐藏伴侣浮条（全局）") {
                        HotKeyRecorderButton(center: hotKeys)
                    }
                }
                ForEach(shortcuts, id: \.key) { item in
                    LabeledContent {
                        Text(item.key)
                            .font(.body.monospaced())
                            .foregroundStyle(.secondary)
                    } label: {
                        Text(item.label)
                    }
                }
            } header: {
                Text("快捷键")
            } footer: {
                if let error = hotKeys?.registrationError {
                    Text(error).foregroundStyle(theme.amber)
                } else {
                    Text("全局只绑定这一组快捷键，点按可改；其余为窗口内快捷键。")
                }
            }

            Section {
                Toggle("开发者模式", isOn: $store.isDeveloperMode)
            } header: {
                Text("开发者")
            } footer: {
                Text("显示内存明细、技术旁注、流图和诊断与性能窗（⌥⌘P）。")
            }
        }
        .formStyle(.grouped)
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            launchAtLogin = SMAppService.mainApp.status == .enabled
        }
        .onChange(of: resetRevision) { _, _ in
            launchAtLogin = SMAppService.mainApp.status == .enabled
        }
    }

    private func setLaunchAtLogin(_ enabled: Bool) {
        launchAtLoginError = nil
        do {
            if enabled { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
        } catch {
            launchAtLoginError = AppLS("无法更改登录启动：\(error.localizedDescription)")
        }
        launchAtLogin = SMAppService.mainApp.status == .enabled
    }
}

struct AppearanceSettingsPage: View {
    @Bindable var prefs: AppPreferences
    @State private var installedFamilies = FontRegistry.installedFontFamilies()

    var body: some View {
        Form {
            Section("外观与排版") {
                Picker("外观", selection: $prefs.appearance) {
                    ForEach(AppAppearance.allCases) { Text($0.localizedLabel).tag($0) }
                }
                .pickerStyle(.segmented)

                Picker("回答正文字体", selection: $prefs.replyFont) {
                    ForEach(ReplyFont.allCases) { item in
                        Text(item.localizedLabel).tag(item)
                    }
                }

                if prefs.replyFont == .custom {
                    Picker("选用已安装字体", selection: $prefs.customReplyFontName) {
                        Text("未选择（回退系统无衬线）").tag("")
                        ForEach(installedFamilies, id: \.self) { family in
                            Text(family).tag(family)
                        }
                    }
                }
            }

            Section {
                ThemeSwatchGrid(surfaceID: $prefs.surfaceID, accentID: $prefs.accentID)
            } header: {
                Text("表面与模型强调色")
            } footer: {
                Text("默认使用「原生」，与 macOS 侧栏保持一致；长时间阅读或夜间可选「宣纸」。强调色仅用于 SideLamp 主要按钮与波形，系统控件仍跟随 macOS 强调色。")
            }
        }
        .formStyle(.grouped)
    }
}
