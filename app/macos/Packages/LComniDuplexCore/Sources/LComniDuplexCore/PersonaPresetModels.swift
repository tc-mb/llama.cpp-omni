import Foundation

// MARK: - Persona Presets & Natural-Language Attention Notes (`live-session.md` §1 & §声音库与场景人设体系)

/// Built-in default template for natural-language attention notes ("可以主动开口的情况").
public struct AttentionNoteTemplate: Identifiable, Sendable, Equatable {
    public let id: String
    public let label: String
    public let text: String

    public init(id: String, label: String, text: String) {
        self.id = id
        self.label = label
        self.text = text
    }

    /// Default templates defined in `live-session.md` §1 and `copy-i18n.md`.
    public static var defaults: [AttentionNoteTemplate] {
        [
            AttentionNoteTemplate(
                id: "sedentary-fatigue",
                label: CoreL10n.string("久坐与疲惫"),
                text: "连续坐了很久或看起来很疲惫时，提醒我休息。"
            ),
            AttentionNoteTemplate(
                id: "gestures-and-objects",
                label: CoreL10n.string("手势与实物"),
                text: "我对着镜头比划或举起东西时，直接回应。"
            )
        ]
    }

    public static var defaultTexts: [String] {
        defaults.map(\.text)
    }
}

/// Lightweight shareable persona preset (`PersonaPreset` in `information-architecture.md`).
/// Exported JSON carries only instructions and preset preferences — never conversations,
/// global user preferences, personal call names, or custom reference voices (`I10`).
public struct PersonaPresetItem: Identifiable, Codable, Equatable, Sendable {
    public var id: String
    public var title: String
    public var callName: String
    public var systemPrompt: String
    public var replyLanguage: String
    public var defaultVoice: String
    public var proactiveCooldownSeconds: Int
    public var routingPreference: String
    /// Natural-language conditions describing when the companion may speak up ("可以主动开口的情况").
    public var attentionNotes: [String]

    public init(
        id: String,
        title: String,
        callName: String = "",
        systemPrompt: String,
        replyLanguage: String = "跟随输入",
        defaultVoice: String = "温和自然",
        proactiveCooldownSeconds: Int = 45,
        routingPreference: String = "auto",
        attentionNotes: [String] = []
    ) {
        self.id = id
        self.title = title
        self.callName = callName
        self.systemPrompt = systemPrompt
        self.replyLanguage = replyLanguage
        self.defaultVoice = defaultVoice
        self.proactiveCooldownSeconds = proactiveCooldownSeconds
        self.routingPreference = routingPreference
        self.attentionNotes = Self.normalizedNotes(attentionNotes)
    }

    private enum CodingKeys: String, CodingKey {
        case id, title, callName, systemPrompt, replyLanguage, defaultVoice
        case proactiveCooldownSeconds, routingPreference, attentionNotes
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let id = try c.decode(String.self, forKey: .id)
        let decodedNotes = try c.decodeIfPresent([String].self, forKey: .attentionNotes)
        let fallbackNotes = id == "companion" ? AttentionNoteTemplate.defaultTexts : []
        self.init(
            id: id,
            title: try c.decode(String.self, forKey: .title),
            callName: try c.decodeIfPresent(String.self, forKey: .callName) ?? "",
            systemPrompt: try c.decodeIfPresent(String.self, forKey: .systemPrompt) ?? "",
            replyLanguage: try c.decodeIfPresent(String.self, forKey: .replyLanguage) ?? "跟随输入",
            defaultVoice: try c.decodeIfPresent(String.self, forKey: .defaultVoice) ?? "温和自然",
            proactiveCooldownSeconds: try c.decodeIfPresent(Int.self, forKey: .proactiveCooldownSeconds) ?? 45,
            routingPreference: try c.decodeIfPresent(String.self, forKey: .routingPreference) ?? "auto",
            attentionNotes: decodedNotes ?? fallbackNotes
        )
    }

    public static func normalizedNotes(_ notes: [String]) -> [String] {
        var seen: Set<String> = []
        var cleaned: [String] = []
        for note in notes {
            let trimmed = note.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seen.insert(trimmed).inserted else { continue }
            cleaned.append(trimmed)
        }
        return cleaned
    }

    /// Localized display title for built-in presets; user-created or renamed presets keep their exact title.
    public var localizedTitle: String {
        if let builtin = Self.defaults.first(where: { $0.id == id && $0.title == title }) {
            return CoreL10n.string(String.LocalizationValue(stringLiteral: builtin.title))
        }
        return title
    }

    /// Display text for the scene prompt. The model always receives the Chinese `systemPrompt`; an unedited
    /// built-in prompt is shown in the interface language, while custom or edited prompts show verbatim.
    public var localizedSystemPromptPreview: String {
        if let builtin = Self.defaults.first(where: { $0.id == id && $0.systemPrompt == systemPrompt }),
           !builtin.systemPrompt.isEmpty {
            return CoreL10n.string(String.LocalizationValue(stringLiteral: builtin.systemPrompt))
        }
        return systemPrompt
    }

    /// Returns a copy with an additional natural-language attention note appended (trimmed and deduplicated).
    public func addingAttentionNote(_ note: String) -> PersonaPresetItem {
        var copy = self
        copy.attentionNotes = Self.normalizedNotes(copy.attentionNotes + [note])
        return copy
    }

    /// Strips personal call names while keeping instructions and attention notes for safe single-file export (`I10`).
    public func sanitizedForExport() -> PersonaPresetItem {
        var copy = self
        copy.callName = ""
        copy.attentionNotes = Self.normalizedNotes(copy.attentionNotes)
        return copy
    }

    /// Assigns a fresh identifier and strips any personal call name on import.
    public func sanitizedForImport(newID: String = UUID().uuidString) -> PersonaPresetItem {
        var copy = sanitizedForExport()
        copy.id = newID
        return copy
    }

    public enum ReplyStyle: String, Sendable {
        case concise, natural, detailed
    }

    /// The template is always Chinese, independent of the UI locale and requested answer language.
    public static func composeLiveSystemPrompt(
        callName: String = "",
        replyLanguagePreference: String = "简体中文",
        systemPrompt: String = "",
        attentionNotes: [String] = [],
        proactivityLevel: ProactivityLevel = .quietObserver,
        replyStyle: ReplyStyle = .concise,
        scene: String = ""
    ) -> String {
        let language = switch replyLanguagePreference {
        case "英文优先": "优先用英文"
        case "跟随输入": "用用户最近的语言"
        default: "优先用简体中文"
        }
        let style = switch replyStyle {
        case .concise: "简短回答"
        case .natural: "自然交流"
        case .detailed: "详细解释"
        }
        let name = callName.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        var parts = ["\(language)\(style)。"]
        if !name.isEmpty { parts.append("称呼用户为「\(name)」。") }
        if proactivityLevel == .proactive {
            let notes = normalizedNotes(attentionNotes)
            parts.append(notes.isEmpty ? "可适时主动开口。" : "可以主动开口的情况：" + notes.joined(separator: "；"))
        } else {
            parts.append("只回应用户，不要主动搭话。")
        }
        // Personal instructions are never copied into a shareable preset.
        return ([parts.joined()] + normalizedNotes([scene, systemPrompt])).joined(separator: "\n")
    }

    public static let defaults: [PersonaPresetItem] = [
        PersonaPresetItem(
            id: "companion",
            title: "日常伴侣",
            callName: "",
            systemPrompt: "",
            replyLanguage: "简体中文",
            defaultVoice: "温和自然",
            proactiveCooldownSeconds: 45,
            routingPreference: "auto",
            attentionNotes: AttentionNoteTemplate.defaultTexts
        ),
        PersonaPresetItem(
            id: "focus",
            title: "专注陪伴",
            callName: "",
            systemPrompt: "优先帮我专注于眼前的工作。",
            replyLanguage: "跟随输入",
            defaultVoice: "温和自然",
            proactiveCooldownSeconds: 120,
            routingPreference: "auto",
            attentionNotes: [
                "我分心刷手机时，轻声提醒我回到手头的事。",
                AttentionNoteTemplate.defaults[0].text
            ]
        ),
        PersonaPresetItem(
            id: "tutor",
            title: "口语陪练",
            callName: "",
            systemPrompt: "陪我练口语，指出关键表达后让我继续说。",
            replyLanguage: "英文优先",
            defaultVoice: "清澈明亮",
            proactiveCooldownSeconds: 12,
            routingPreference: "omni"
        ),
        PersonaPresetItem(
            id: "doc",
            title: "文档导读",
            callName: "",
            systemPrompt: "请重点提炼文档结构、关键条款、数字差异与需人工复核的条目。",
            replyLanguage: "简体中文",
            defaultVoice: "沉稳播报",
            proactiveCooldownSeconds: 0,
            routingPreference: "text"
        ),
        PersonaPresetItem(
            id: "screen",
            title: "看屏讨论搭档",
            callName: "",
            systemPrompt: "围绕我共享或圈注的画面局部直接给诊断建议，不确定就先问清范围。",
            replyLanguage: "跟随输入",
            defaultVoice: "温和自然",
            proactiveCooldownSeconds: 45,
            routingPreference: "vision",
            attentionNotes: [AttentionNoteTemplate.defaults[1].text]
        ),
        PersonaPresetItem(
            id: "direct",
            title: "简洁直答",
            callName: "",
            systemPrompt: "先给结论和可执行的步骤。",
            replyLanguage: "简体中文",
            defaultVoice: "沉稳播报",
            proactiveCooldownSeconds: 0,
            routingPreference: "auto"
        )
    ]
}
