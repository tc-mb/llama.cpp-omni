import LComniCore
import SwiftUI

/// Everything that changes how the model generates, on its own page so the model list stays a list.
///
/// These were sections under 模型. They are not about which model is installed, so keeping them
/// there meant scrolling past five unrelated pickers to reach a model row.
struct GenerationSettings: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                Picker("运行方式", selection: Binding { model.preset } set: { model.setPreset($0) }) {
                    Text("省电").tag(Preset.saver)
                    Text("均衡").tag(Preset.balanced)
                    Text("细致").tag(Preset.detail)
                    if model.preset == .custom {
                        Text("自定义").tag(Preset.custom)
                    }
                }
            } footer: {
                Text(presetDetail)
            }

            Section {
                SettingToggle(title: "高清细节", detail: "一张图最多切成 9 块逐块细看，小字和细节更清楚，但更慢、更吃内存。关闭只送整图。", isOn: $model.prefs.highDetail)
            } header: {
                Text("看图")
            } footer: {
                Text("对话里有图片时生效。九块加整图是模型的上限，不是每次都切满：方图切 3×3，长条图按比例切。")
            }

            Section {
                SettingToggle(title: "显示技术信息", detail: "在每一条回答下面显示速度、模型名和耗时。", isOn: $model.prefs.showTechInfo)
            } header: {
                Text("显示")
            }
        }
        .navigationTitle("生成与性能")
    }

    private var presetDetail: LocalizedStringKey {
        switch model.preset {
        case .saver: "回答更短，更省电"
        case .balanced: "默认，适合大多数情况"
        case .detail: "回答更完整，响应更慢"
        case .custom: "当前使用自定义参数，可以在“生成参数”里查看。"
        }
    }
}
