import SidelampDesign
import SidelampDuplexCore
import SwiftUI

struct AboutSettingsPage: View {
    private var versionString: String {
        let short = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0.1"
        let build = Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? "1"
        return "\(short) (\(build))"
    }

    var body: some View {
        Form {
            Section {
                HStack(spacing: 14) {
                    BrandMark()
                        .frame(width: 40, height: 40)
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(alignment: .firstTextBaseline, spacing: 6) {
                            Text("SideLamp")
                                .font(.title2.weight(.semibold))
                            Text(RuntimeCopy.brandSubtitle)
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                        }
                        Text("版本 \(versionString)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                        Text("由 OpenBMB 模型驱动的全天候 Mac 桌面伴侣，内容全部在这台设备上处理。")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, 6)
            }

            Section("AI 使用告知") {
                Text("内容由本机 AI 模型生成，可能出错或遗漏；重要医疗、法律和财务决策请核实专业意见。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            if hasExternalLinks {
                Section("项目与支持") {
                    if let home = AppLinks.homeURL {
                        linkRow("项目主页", destination: home)
                    }
                    if let issues = AppLinks.issuesURL {
                        linkRow("问题反馈", destination: issues)
                    }
                    if let license = AppLinks.licenseURL {
                        linkRow("开源许可", destination: license)
                    }
                    if let privacy = AppLinks.configuredPrivacyURL {
                        linkRow("隐私政策", destination: privacy)
                    }
                    if let accessibility = AppLinks.configuredAccessibilityURL {
                        linkRow("无障碍说明", destination: accessibility)
                    }
                    if let email = AppLinks.configuredContactEmail, !email.isEmpty {
                        LabeledContent("联系邮箱") {
                            Text(email)
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }

            Section("开源许可") {
                LabeledContent("模型生态") {
                    Text("OpenBMB / MiniCPM Model License")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                LabeledContent("底层计算库") {
                    Text("llama.cpp (MIT License)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
    }

    private var hasExternalLinks: Bool {
        AppLinks.homeURL != nil
            || AppLinks.issuesURL != nil
            || AppLinks.licenseURL != nil
            || AppLinks.configuredPrivacyURL != nil
            || AppLinks.configuredAccessibilityURL != nil
            || (AppLinks.configuredContactEmail?.isEmpty == false)
    }

    private func linkRow(_ title: LocalizedStringResource, destination: URL) -> some View {
        Link(destination: destination) {
            Text(title)
        }
    }
}
