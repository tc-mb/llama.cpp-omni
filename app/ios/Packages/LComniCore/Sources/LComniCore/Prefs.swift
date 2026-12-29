import Foundation

/// Field names match the engine's request fields; only advanced settings show them.
public struct GenerationParams: Codable, Hashable, Sendable {
    public var maxTokens: Int
    public var temperature: Double
    public var topP: Double
    public var topK: Int
    public var repeatPenalty: Double
    public var nCtx: Int
    public var nGPULayers: Int

    private enum CodingKeys: String, CodingKey {
        case maxTokens = "max_tokens", temperature, topP = "top_p", topK = "top_k"
        case repeatPenalty = "repeat_penalty", nCtx = "n_ctx", nGPULayers = "n_gpu_layers"
    }
}

/// The three common trade-offs. Values are placeholders until tuned on devices.
public enum Preset: String, Codable, CaseIterable, Identifiable, Sendable {
    case saver, balanced, detail, custom
    public var id: String { rawValue }

    public var params: GenerationParams? {
        let base = GenerationParams(maxTokens: 1024, temperature: 0.7, topP: 0.9, topK: 40, repeatPenalty: 1.05, nCtx: 4096, nGPULayers: 99)
        switch self {
        case .saver:
            var p = base
            p.maxTokens = 512
            p.nCtx = 2048
            return p
        case .balanced:
            return base
        case .detail:
            var p = base
            p.maxTokens = 2048
            p.nCtx = 8192
            return p
        case .custom:
            return nil
        }
    }
}

public enum OpenTo: String, Codable, CaseIterable, Sendable { case new, last }

/// The language the interface is drawn in. Separate from the reply language: a reader who wants
/// English answers may still want a Chinese interface, and the reverse.
///
/// `system` means "whatever the device is set to". The other cases are the four localizations the
/// String Catalog ships, named by their own codes so nothing has to translate a language name.
public enum AppLanguage: String, Codable, CaseIterable, Sendable {
    case system, zhHans, zhHantTW, zhHantHK, en

    /// The `AppleLanguages` value this maps to. nil means "drop the override and follow the device".
    public var code: String? {
        switch self {
        case .system: nil
        case .zhHans: "zh-Hans"
        case .zhHantTW: "zh-Hant-TW"
        case .zhHantHK: "zh-Hant-HK"
        case .en: "en"
        }
    }

    /// The language name as its speakers write it, so the picker needs no translation.
    public var nativeName: String {
        switch self {
        case .system: ""
        case .zhHans: "简体中文"
        case .zhHantTW: "繁體中文（台灣）"
        case .zhHantHK: "繁體中文（香港）"
        case .en: "English"
        }
    }
}
public enum ReplyLanguage: String, Codable, CaseIterable, Sendable { case ui, speech, zhHans, zhHantTW, zhHantHK, en }
public enum ReplyLength: String, Codable, CaseIterable, Sendable { case short, normal, long }
public enum AutoLock: String, Codable, CaseIterable, Sendable {
    case immediately, m1, m5, never

    /// nil never locks.
    public var seconds: TimeInterval? {
        switch self {
        case .immediately: 0
        case .m1: 60
        case .m5: 300
        case .never: nil
        }
    }
}

/// Settings that only exist for the next stage (live, voice, nudges) join here when that stage lands.
public struct Prefs: Hashable, Sendable {
    public var openTo = OpenTo.new
    public var uiLanguage = AppLanguage.system

    public var replyLanguage = ReplyLanguage.ui
    public var replyLength = ReplyLength.normal
    public var callName = ""

    /// Read images at up to 9 slices instead of the overview only. On by default because that is
    /// what the engine always did; turning it off is the power/memory saving.
    public var highDetail = true
    public var wifiOnly = true

    public var keepHistory = true
    public var memory = true
    public var appLock = false
    public var autoLock = AutoLock.m1
    public var hidePreview = true
    public var coverWhileRecording = false

    public var showTechInfo = false

    public init() {}
}

// Written by hand so a pref added later reads its default from an older file instead of failing it.
extension Prefs: Codable {
    private enum Key: String, CodingKey {
        case openTo, uiLanguage, replyLanguage, replyLength, callName, highDetail, wifiOnly
        case keepHistory, memory
        case appLock, autoLock, hidePreview, coverWhileRecording, showTechInfo
    }

    public init(from decoder: any Decoder) throws {
        self.init()
        let c = try decoder.container(keyedBy: Key.self)
        func read<T: Decodable>(_ key: Key, _ value: inout T) { if let v = try? c.decode(T.self, forKey: key) { value = v } }
        read(.openTo, &openTo)
        read(.uiLanguage, &uiLanguage)
        read(.replyLanguage, &replyLanguage)
        read(.replyLength, &replyLength)
        read(.callName, &callName)
        read(.highDetail, &highDetail)
        read(.wifiOnly, &wifiOnly)
        read(.keepHistory, &keepHistory)
        read(.memory, &memory)
        read(.appLock, &appLock)
        read(.autoLock, &autoLock)
        read(.hidePreview, &hidePreview)
        read(.coverWhileRecording, &coverWhileRecording)
        read(.showTechInfo, &showTechInfo)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: Key.self)
        try c.encode(openTo, forKey: .openTo)
        try c.encode(uiLanguage, forKey: .uiLanguage)
        try c.encode(replyLanguage, forKey: .replyLanguage)
        try c.encode(replyLength, forKey: .replyLength)
        try c.encode(callName, forKey: .callName)
        try c.encode(highDetail, forKey: .highDetail)
        try c.encode(wifiOnly, forKey: .wifiOnly)
        try c.encode(keepHistory, forKey: .keepHistory)
        try c.encode(memory, forKey: .memory)
        try c.encode(appLock, forKey: .appLock)
        try c.encode(autoLock, forKey: .autoLock)
        try c.encode(hidePreview, forKey: .hidePreview)
        try c.encode(coverWhileRecording, forKey: .coverWhileRecording)
        try c.encode(showTechInfo, forKey: .showTechInfo)
    }
}
