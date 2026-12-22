import AppKit
import SidelampDesign
import SidelampDuplexCore
import SwiftUI
import UniformTypeIdentifiers

struct ConversationSettingsPage: View {
    @Environment(\.sidelampTheme) private var theme
    @Bindable var prefs: AppPreferences
    let store: DuplexSessionStore
    let onReportError: (String) -> Void

    @State private var newPresetTitle = ""
    @State private var newPresetPrompt = ""
    @State private var newAttentionNote = ""
    @State private var showsImportPreset = false
    @State private var showsNewPreset = false

    var body: some View {
        Form {
            Section {
                TextField("怎么称呼你", text: $prefs.userCallName, prompt: Text("留空则不指定"))
                Picker("回答语言偏好", selection: $prefs.replyLanguagePreference) {
                    Text("简体中文优先").tag("简体中文")
                    Text("跟随用户输入").tag("跟随输入")
                    Text("英文优先").tag("英文优先")
                }
                Picker("回答详略", selection: $prefs.replyStyle) {
                    Text("简洁").tag(PersonaPresetItem.ReplyStyle.concise)
                    Text("自然").tag(PersonaPresetItem.ReplyStyle.natural)
                    Text("详细").tag(PersonaPresetItem.ReplyStyle.detailed)
                }
                .pickerStyle(.segmented)
            } header: {
                Text("回答偏好")
            } footer: {
                if store.isLiveNonEnded {
                    Text("已保存。结束当前会话后，新会话将使用这些设置；关麦或暂停不会重置当前会话。")
                } else {
                    Text("新会话生效；关麦或暂停不会重置当前会话。")
                }
            }

            Section {
                TextField("额外偏好", text: $prefs.personalNote,
                          prompt: Text("例如：我熟悉编程，可以直接用技术术语。"), axis: .vertical)
                    .labelsHidden()
                    .lineLimit(3...6)
            } header: {
                Text("额外偏好")
            } footer: {
                Text("建议控制在 150 字以内。切换场景时保留，不随场景导出。")
            }

            Section {
                Picker("主动参与程度", selection: $prefs.proactivityLevel) {
                    Text("静默观察（默认）").tag(ProactivityLevel.quietObserver)
                    Text("主动参与").tag(ProactivityLevel.proactive)
                }
                Text(prefs.proactivityLevel == .proactive
                     ? AppLS("结合下方条件在合适时机简短主动开口。仅写入新会话系统提示词，不控制麦克风开关。")
                     : AppLS("请模型只在你发问时回应。此偏好只写入新会话提示词，不控制麦克风。"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } header: {
                Text("主动参与")
            }

            attentionNotesSection
            scenePresetsSection

            Section {
                Button("恢复默认对话偏好") { prefs.resetPersonalization() }
            } footer: {
                Text("重置称谓、回答偏好、额外偏好与主动参与程度，并切回默认场景；不会删除已保存的自定义场景。")
            }
        }
        .formStyle(.grouped)
        .fileImporter(isPresented: $showsImportPreset, allowedContentTypes: [.json], allowsMultipleSelection: false) { result in
            importPreset(result)
        }
    }

    private var attentionNotesSection: some View {
        Section {
            if prefs.activeAttentionNotes.isEmpty {
                Text("尚未添加条件。可点下方默认模板快速加入，或写下希望它主动开口的情况。")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(prefs.activeAttentionNotes, id: \.self) { note in
                    LabeledContent {
                        Button {
                            prefs.removeAttentionNote(note)
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                        .help("移除这条说明")
                        .accessibilityLabel("移除：\(note)")
                    } label: {
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Image(systemName: "sparkles")
                                .font(.caption2)
                                .foregroundStyle(theme.jade)
                                .accessibilityHidden(true)
                            Text(note)
                                .font(.callout)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
            }

            HStack(spacing: 8) {
                TextField(
                    "添加一条自然语言说明",
                    text: $newAttentionNote,
                    prompt: Text("例如：我分心刷手机时，轻声提醒我")
                )
                .labelsHidden()
                .onSubmit(addDraftAttentionNote)
                Button("添加", action: addDraftAttentionNote)
                    .disabled(newAttentionNote.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }

            LabeledContent("默认模板") {
                WrappingFlowLayout(spacing: 6, lineSpacing: 6, alignment: .trailing) {
                    ForEach(AttentionNoteTemplate.defaults) { template in
                        let included = prefs.activeAttentionNotes.contains(template.text)
                        Button {
                            prefs.toggleAttentionNoteTemplate(template)
                        } label: {
                            Label(template.label, systemImage: included ? "checkmark" : "plus")
                                .font(.caption)
                        }
                        .sidelampSecondaryPill(highlighted: included)
                        .controlSize(.small)
                        .help(template.text)
                    }
                }
            }
        } header: {
            Text("可以主动开口的情况（\(prefs.activePersonaTitle)）")
        } footer: {
            Text(attentionNotesFooterText)
        }
    }

    private var scenePresetsSection: some View {
        Section {
            ForEach(prefs.personaPresets) { item in
                let isSelected = prefs.selectedPersonaID == item.id
                LabeledContent {
                    Menu {
                        sceneActions(item)
                    } label: {
                        Image(systemName: "ellipsis")
                    }
                    .menuStyle(.borderlessButton)
                    .menuIndicator(.hidden)
                    .fixedSize()
                    .accessibilityLabel("\(item.localizedTitle) 的更多操作")
                } label: {
                    Button {
                        prefs.applyPersona(item)
                    } label: {
                        HStack(spacing: 10) {
                            Image(systemName: "checkmark")
                                .foregroundStyle(theme.jade)
                                .opacity(isSelected ? 1 : 0)
                                .accessibilityHidden(true)
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 6) {
                                    Text(item.localizedTitle)
                                        .fontWeight(isSelected ? .semibold : .regular)
                                        .foregroundStyle(.primary)
                                    if !item.attentionNotes.isEmpty {
                                        Text("含 \(item.attentionNotes.count) 条关注说明")
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                    }
                                }
                                if !item.systemPrompt.isEmpty {
                                    Text(item.localizedSystemPromptPreview)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                }
                            }
                            Spacer(minLength: 0)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .contentShape(.rect)
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(isSelected ? .isSelected : [])
                }
                .contextMenu { sceneActions(item) }
            }

            if showsNewPreset {
                TextField("场景名称", text: $newPresetTitle)
                TextField("场景说明（选填）", text: $newPresetPrompt)
            }

            HStack(spacing: 8) {
                if showsNewPreset {
                    Button("取消") {
                        showsNewPreset = false
                        newPresetTitle = ""
                        newPresetPrompt = ""
                    }
                }
                Button(showsNewPreset ? AppLS("保存场景") : AppLS("新建场景…")) {
                    guard showsNewPreset else {
                        showsNewPreset = true
                        return
                    }
                    let title = newPresetTitle.trimmingCharacters(in: .whitespacesAndNewlines)
                    let prompt = newPresetPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !title.isEmpty else { return }
                    let created = PersonaPresetItem(
                        id: UUID().uuidString,
                        title: title,
                        callName: "",
                        systemPrompt: prompt,
                        replyLanguage: prefs.replyLanguagePreference,
                        defaultVoice: prefs.selectedPresetVoice,
                        proactiveCooldownSeconds: prefs.proactiveCooldownSeconds,
                        routingPreference: prefs.routingMode,
                        attentionNotes: prefs.activeAttentionNotes
                    )
                    prefs.personaPresets.append(created)
                    prefs.applyPersona(created)
                    newPresetTitle = ""
                    newPresetPrompt = ""
                    showsNewPreset = false
                }
                .disabled(showsNewPreset && newPresetTitle.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                Spacer()
                if !showsNewPreset {
                    Button("导入场景…") { showsImportPreset = true }
                }
            }
        } header: {
            Text("场景预设")
        } footer: {
            Text("导出内容仅含场景说明、关注条件与偏好设置，不含个人称谓、对话与额外偏好。")
        }
    }

    private func importPreset(_ result: Result<[URL], any Error>) {
        guard case .success(let urls) = result, let url = urls.first else { return }
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        do {
            let data = try Data(contentsOf: url)
            let imported = try JSONDecoder().decode(PersonaPresetItem.self, from: data).sanitizedForImport()
            prefs.personaPresets.append(imported)
            prefs.applyPersona(imported)
        } catch {
            onReportError(AppLS("无法读取场景文件：\(error.localizedDescription)"))
        }
    }

    private var attentionNotesFooterText: String {
        switch prefs.proactivityLevel {
        case .proactive:
            AppLS("当前为「主动参与」，以上说明会写入新会话提示词，并随场景导出。")
        case .quietObserver:
            AppLS("当前为「静默观察」，以上说明不会发给模型；切换为「主动参与」后生效。")
        }
    }

    private func addDraftAttentionNote() {
        let trimmed = newAttentionNote.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        prefs.appendAttentionNoteToActivePersona(trimmed)
        newAttentionNote = ""
    }

    @ViewBuilder private func sceneActions(_ item: PersonaPresetItem) -> some View {
        Button("导出…") { exportScenePreset(item) }
        if item.id != "companion" {
            Button("删除场景", role: .destructive) {
                prefs.personaPresets.removeAll { $0.id == item.id }
                if prefs.selectedPersonaID == item.id, let first = prefs.personaPresets.first {
                    prefs.applyPersona(first)
                }
            }
        }
    }

    private func exportScenePreset(_ item: PersonaPresetItem) {
        // Strictly exclude personal call name, conversations, global preferences, and custom voices (I10).
        let sanitized = item.sanitizedForExport()
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(item.title)-preset.json"
        panel.title = AppLS("导出场景预设（不含个人称谓与对话）")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(sanitized)
            try data.write(to: url, options: .atomic)
        } catch {
            onReportError(AppLS("导出失败：\(error.localizedDescription)"))
        }
    }
}
