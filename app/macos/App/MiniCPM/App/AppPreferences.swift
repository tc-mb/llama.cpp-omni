import AppKit
import Foundation
import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import SidelampMacMedia
import Observation
import OSLog
import SwiftUI

@MainActor
@Observable
final class AppPreferences {
    private enum Keys {
        static let surfaceID = "sidelamp.prefs.surfaceID"
        static let accentID = "sidelamp.prefs.accentID"
        static let appearance = "sidelamp.prefs.appearance"
        static let keepInMenuBar = "sidelamp.prefs.keepInMenuBar"
        static let appLanguage = "sidelamp.prefs.appLanguage"
        static let replyFont = "sidelamp.prefs.replyFont"
        static let customReplyFontName = "sidelamp.prefs.customReplyFontName"
        static let developerMode = "sidelamp.prefs.developerMode"
        static let showsContextRing = "sidelamp.prefs.showsContextRing"
        static let customContextShortcut = "sidelamp.prefs.customContextShortcut"
        static let defaultTemporary = "sidelamp.prefs.defaultTemporary"
        static let autoLoadLastModelOnLaunch = "sidelamp.prefs.autoLoadLastModelOnLaunch"
        static let autoShowCompanionInBackground = "sidelamp.prefs.autoShowCompanionInBackground"
        static let preventDisplaySleepDuringLive = "sidelamp.prefs.preventDisplaySleepDuringLive"
        static let idleTimeoutSeconds = "sidelamp.prefs.idleTimeoutSeconds"
        static let userCallName = "sidelamp.prefs.userCallName"
        static let legacyPrompt = "sidelamp.prefs.customSystemPrompt"
        static let personalNote = "sidelamp.prefs.personalNote"
        static let replyLanguagePreference = "sidelamp.prefs.replyLanguage"
        static let replyStyle = "sidelamp.prefs.replyStyle"
        static let selectedPresetVoice = "sidelamp.prefs.selectedPresetVoice"
        static let selectedPersonaID = "sidelamp.prefs.selectedPersonaID"
        static let personaPresets = "sidelamp.prefs.personaPresets"
        static let liveListenMode = "sidelamp.prefs.liveListenMode"
        static let autoBargeInEnabled = "sidelamp.prefs.autoBargeInEnabled"
        static let autoBargeInThreshold = "sidelamp.prefs.autoBargeInThreshold"
        static let diagnosticTraceEnabled = "sidelamp.prefs.publicDiagnosticTraceEnabled"
        static let proactiveCooldownSeconds = "sidelamp.prefs.proactiveCooldownSeconds"
        static let proactivityLevel = "sidelamp.prefs.proactivityLevel"
        static let presenceSensingEnabled = "sidelamp.prefs.presenceSensingEnabled"
        static let preferredCameraDeviceID = "sidelamp.prefs.preferredCameraDeviceID"
        static let userDisabledToolChannels = "sidelamp.prefs.userDisabledToolChannels"
        static let autoYieldOnMeetingContention = "sidelamp.prefs.autoYieldOnMeetingContention"
        static let ambient24hTextRecall = "sidelamp.prefs.ambient24hTextRecall"
        static let syncDurableToAppleReminders = "sidelamp.prefs.syncDurableToAppleReminders"
        static let systemAudioCoListenMode = "sidelamp.prefs.systemAudioCoListenMode"
        static let idleAutoUnloadMinutes = "sidelamp.prefs.idleAutoUnloadMinutes"
        static let batteryPowerSaveOnUnplugged = "sidelamp.prefs.batteryPowerSaveOnUnplugged"
        static let routingMode = "sidelamp.prefs.routingMode"
        static let defaultDeepThinking = "sidelamp.prefs.defaultDeepThinking"
        static let offlineMode = "sidelamp.prefs.offlineMode"
        static let appLockEnabled = "sidelamp.prefs.appLockEnabled"
        static let appLockTimeoutMinutes = "sidelamp.prefs.appLockTimeoutMinutes"
        static let retainUserMicAudio = "sidelamp.prefs.retainUserMicAudio"
        static let retainModelVoiceAudio = "sidelamp.prefs.retainModelVoiceAudio"
        static let retainSystemCoListenAudio = "sidelamp.prefs.retainSystemCoListenAudio"
        static let privacyWindowBlacklist = "sidelamp.prefs.privacyWindowBlacklist"
        static let saveHistory = "sidelamp.prefs.saveHistory"
        static let autoCleanDays = "sidelamp.prefs.autoCleanDays"
        static let autoRememberPreferences = "sidelamp.prefs.autoRememberPreferences"
        static let globalPreferences = "sidelamp.prefs.globalPreferences"
        static let spotlightIndexEnabled = "sidelamp.prefs.spotlightIndexEnabled"
        static let iCloudSyncEnabled = "sidelamp.prefs.iCloudSyncEnabled"
        static let iCloudSyncScope = "sidelamp.prefs.iCloudSyncScope"
        static let pinnedConversationIDs = "sidelamp.prefs.pinnedConversationIDs"
        static let hasCompletedOnboarding = "sidelamp.prefs.hasCompletedOnboarding"
        static let preset = "sidelamp.prefs.preset"
        static let tuningParams = "sidelamp.prefs.tuningParams"
        static let o5Token2WavSteps = "sidelamp.prefs.o5Token2WavSteps"
        static let o5UseMmap = "sidelamp.prefs.o5UseMmap"
        static let visionSeconds = "sidelamp.prefs.visionSeconds"
        static let visionEdge = "sidelamp.prefs.visionEdge"
    }

    @ObservationIgnored private let defaults: UserDefaults?
    @ObservationIgnored private var surfaceFromLaunch = false
    @ObservationIgnored private var accentColorFromLaunch = false
    @ObservationIgnored private var appearanceFromLaunch = false
    @ObservationIgnored private var appLanguageFromLaunch = false
    @ObservationIgnored private var modelAutoloadGate = ModelLaunchAutoloadGate()
    @ObservationIgnored var interruptedModelLoad = false

    var surfaceID: String { didSet { if !surfaceFromLaunch { defaults?.set(surfaceID, forKey: Keys.surfaceID) } } }
    var accentID: String { didSet { if !accentColorFromLaunch { defaults?.set(accentID, forKey: Keys.accentID) } } }
    var appearance: AppAppearance { didSet { if !appearanceFromLaunch { defaults?.set(appearance.rawValue, forKey: Keys.appearance) } } }
    var keepInMenuBar: Bool { didSet { defaults?.set(keepInMenuBar, forKey: Keys.keepInMenuBar) } }
    var appLanguage: AppInterfaceLanguage {
        didSet {
            CoreL10n.setLocaleOverride(appLanguage.effectiveLocale)
            guard !appLanguageFromLaunch else { return }
            defaults?.set(appLanguage.rawValue, forKey: Keys.appLanguage)
            if let defaults {
                switch appLanguage {
                case .system: defaults.removeObject(forKey: "AppleLanguages")
                case .zhHans: defaults.set(["zh-Hans"], forKey: "AppleLanguages")
                case .en: defaults.set(["en"], forKey: "AppleLanguages")
                }
            }
        }
    }
    var effectiveLocale: Locale { appLanguage.effectiveLocale }
    var replyFont: ReplyFont { didSet { defaults?.set(replyFont.rawValue, forKey: Keys.replyFont) } }
    var customReplyFontName: String { didSet { defaults?.set(customReplyFontName, forKey: Keys.customReplyFontName) } }
    var showsContextRing: Bool { didSet { defaults?.set(showsContextRing, forKey: Keys.showsContextRing) } }
    var customContextShortcut: String { didSet { defaults?.set(customContextShortcut, forKey: Keys.customContextShortcut) } }
    var defaultTemporary: Bool { didSet { defaults?.set(defaultTemporary, forKey: Keys.defaultTemporary) } }
    var autoLoadLastModelOnLaunch: Bool { didSet { defaults?.set(autoLoadLastModelOnLaunch, forKey: Keys.autoLoadLastModelOnLaunch) } }
    var autoShowCompanionInBackground: Bool { didSet { defaults?.set(autoShowCompanionInBackground, forKey: Keys.autoShowCompanionInBackground) } }
    var preventDisplaySleepDuringLive: Bool { didSet { defaults?.set(preventDisplaySleepDuringLive, forKey: Keys.preventDisplaySleepDuringLive) } }
    var idleTimeoutSeconds: Int? { didSet { defaults?.set(idleTimeoutSeconds ?? 0, forKey: Keys.idleTimeoutSeconds) } }
    var userCallName: String { didSet { defaults?.set(userCallName, forKey: Keys.userCallName) } }
    var personalNote: String { didSet { defaults?.set(personalNote, forKey: Keys.personalNote) } }
    var replyLanguagePreference: String { didSet { defaults?.set(replyLanguagePreference, forKey: Keys.replyLanguagePreference) } }
    var replyStyle: PersonaPresetItem.ReplyStyle { didSet { defaults?.set(replyStyle.rawValue, forKey: Keys.replyStyle) } }
    var selectedPresetVoice: String { didSet { defaults?.set(selectedPresetVoice, forKey: Keys.selectedPresetVoice) } }
    var selectedPersonaID: String { didSet { defaults?.set(selectedPersonaID, forKey: Keys.selectedPersonaID) } }
    var personaPresets: [PersonaPresetItem] {
        didSet {
            if let data = try? JSONEncoder().encode(personaPresets) {
                defaults?.set(data, forKey: Keys.personaPresets)
            }
        }
    }
    var liveListenMode: String { didSet { defaults?.set(liveListenMode, forKey: Keys.liveListenMode) } }
    var autoBargeInEnabled: Bool { didSet { defaults?.set(autoBargeInEnabled, forKey: Keys.autoBargeInEnabled) } }
    var autoBargeInThreshold: Double { didSet { defaults?.set(autoBargeInThreshold, forKey: Keys.autoBargeInThreshold) } }
    var diagnosticTraceEnabled: Bool { didSet { defaults?.set(diagnosticTraceEnabled, forKey: Keys.diagnosticTraceEnabled) } }
    var proactiveCooldownSeconds: Int { didSet { defaults?.set(proactiveCooldownSeconds, forKey: Keys.proactiveCooldownSeconds) } }
    var proactivityLevel: ProactivityLevel { didSet { defaults?.set(proactivityLevel.rawValue, forKey: Keys.proactivityLevel) } }
    var presenceSensingEnabled: Bool { didSet { defaults?.set(presenceSensingEnabled, forKey: Keys.presenceSensingEnabled) } }
    var preferredCameraDeviceID: String { didSet { defaults?.set(preferredCameraDeviceID, forKey: Keys.preferredCameraDeviceID) } }
    var userDisabledToolChannels: Set<LocalToolChannel> {
        didSet {
            defaults?.set(userDisabledToolChannels.map(\.rawValue).sorted(), forKey: Keys.userDisabledToolChannels)
        }
    }
    var autoYieldOnMeetingContention: Bool { didSet { defaults?.set(autoYieldOnMeetingContention, forKey: Keys.autoYieldOnMeetingContention) } }
    var ambient24hTextRecall: Bool { didSet { defaults?.set(ambient24hTextRecall, forKey: Keys.ambient24hTextRecall) } }
    var syncDurableToAppleReminders: Bool { didSet { defaults?.set(syncDurableToAppleReminders, forKey: Keys.syncDurableToAppleReminders) } }
    var systemAudioCoListenMode: String { didSet { defaults?.set(systemAudioCoListenMode, forKey: Keys.systemAudioCoListenMode) } }
    var idleAutoUnloadMinutes: Int { didSet { defaults?.set(idleAutoUnloadMinutes, forKey: Keys.idleAutoUnloadMinutes) } }
    var batteryPowerSaveOnUnplugged: Bool { didSet { defaults?.set(batteryPowerSaveOnUnplugged, forKey: Keys.batteryPowerSaveOnUnplugged) } }
    var routingMode: String { didSet { defaults?.set(routingMode, forKey: Keys.routingMode) } }
    var defaultDeepThinking: Bool { didSet { defaults?.set(defaultDeepThinking, forKey: Keys.defaultDeepThinking) } }
    var offlineMode: Bool { didSet { defaults?.set(offlineMode, forKey: Keys.offlineMode) } }
    var appLockEnabled: Bool { didSet { defaults?.set(appLockEnabled, forKey: Keys.appLockEnabled) } }
    var appLockTimeoutMinutes: Int { didSet { defaults?.set(appLockTimeoutMinutes, forKey: Keys.appLockTimeoutMinutes) } }
    var isAppLocked: Bool = false
    var retainUserMicAudio: Bool { didSet { defaults?.set(retainUserMicAudio, forKey: Keys.retainUserMicAudio) } }
    var retainModelVoiceAudio: Bool { didSet { defaults?.set(retainModelVoiceAudio, forKey: Keys.retainModelVoiceAudio) } }
    var retainSystemCoListenAudio: Bool { didSet { defaults?.set(retainSystemCoListenAudio, forKey: Keys.retainSystemCoListenAudio) } }
    var privacyWindowBlacklist: [String] { didSet { defaults?.set(privacyWindowBlacklist, forKey: Keys.privacyWindowBlacklist) } }
    var saveHistory: Bool { didSet { defaults?.set(saveHistory, forKey: Keys.saveHistory) } }
    var autoCleanDays: Int { didSet { defaults?.set(autoCleanDays, forKey: Keys.autoCleanDays) } }
    var autoRememberPreferences: Bool { didSet { defaults?.set(autoRememberPreferences, forKey: Keys.autoRememberPreferences) } }
    var globalPreferences: [String] { didSet { defaults?.set(globalPreferences, forKey: Keys.globalPreferences) } }
    var spotlightIndexEnabled: Bool { didSet { defaults?.set(spotlightIndexEnabled, forKey: Keys.spotlightIndexEnabled) } }
    var iCloudSyncEnabled: Bool { didSet { defaults?.set(iCloudSyncEnabled, forKey: Keys.iCloudSyncEnabled) } }
    var iCloudSyncScope: String { didSet { defaults?.set(iCloudSyncScope, forKey: Keys.iCloudSyncScope) } }
    var pinnedConversationIDs: Set<UUID> {
        didSet {
            defaults?.set(pinnedConversationIDs.map(\.uuidString), forKey: Keys.pinnedConversationIDs)
        }
    }
    var hasCompletedOnboarding: Bool { didSet { defaults?.set(hasCompletedOnboarding, forKey: Keys.hasCompletedOnboarding) } }

    var preset: RunPreset { didSet { defaults?.set(preset.rawValue, forKey: Keys.preset) } }
    var tuningParams: DuplexTuningParams {
        didSet {
            if let data = try? JSONEncoder().encode(tuningParams) {
                defaults?.set(data, forKey: Keys.tuningParams)
            }
        }
    }
    var o5Token2WavSteps: Int {
        didSet { defaults?.set(o5Token2WavSteps, forKey: Keys.o5Token2WavSteps) }
    }
    var o5UseMmap: Bool {
        didSet { defaults?.set(o5UseMmap, forKey: Keys.o5UseMmap) }
    }
    var visionSeconds: Int {
        didSet { defaults?.set(visionSeconds, forKey: Keys.visionSeconds) }
    }
    var visionEdge: Int {
        didSet { defaults?.set(visionEdge, forKey: Keys.visionEdge) }
    }
    var visionSampling: VisionSampling { VisionSampling(seconds: visionSeconds, edge: visionEdge) }
    var o5LoadOptions: O5LoadOptions {
        O5LoadOptions(token2WavSteps: o5Token2WavSteps, useMmap: o5UseMmap)
    }

    var audioRetentionPolicy: AudioRetentionPolicy {
        AudioRetentionPolicy(
            userMic: retainUserMicAudio,
            modelVoice: retainModelVoiceAudio,
            systemAudio: retainSystemCoListenAudio
        )
    }

    var idleAutoUnloadPolicy: IdleAutoUnloadPolicy {
        idleAutoUnloadMinutes > 0
            ? IdleAutoUnloadPolicy(enabled: true, minutes: idleAutoUnloadMinutes)
            : .never
    }

    var activePersonaTitle: String {
        personaPresets.first { $0.id == selectedPersonaID }?.localizedTitle ?? AppLS("日常伴侣")
    }

    private var activePersonaIndex: Int? {
        personaPresets.firstIndex { $0.id == selectedPersonaID } ?? personaPresets.indices.first
    }

    /// Natural-language attention notes ("可以主动开口的情况") owned by the active persona preset.
    var activeAttentionNotes: [String] {
        get {
            guard let index = activePersonaIndex else { return [] }
            return personaPresets[index].attentionNotes
        }
        set {
            guard let index = activePersonaIndex else { return }
            personaPresets[index].attentionNotes = PersonaPresetItem.normalizedNotes(newValue)
        }
    }

    func appendAttentionNoteToActivePersona(_ note: String) {
        let trimmed = note.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let index = activePersonaIndex else { return }
        personaPresets[index] = personaPresets[index].addingAttentionNote(trimmed)
    }

    func toggleAttentionNoteTemplate(_ template: AttentionNoteTemplate) {
        guard let index = activePersonaIndex else { return }
        if personaPresets[index].attentionNotes.contains(template.text) {
            personaPresets[index].attentionNotes.removeAll { $0 == template.text }
        } else {
            personaPresets[index] = personaPresets[index].addingAttentionNote(template.text)
        }
    }

    func removeAttentionNote(_ note: String) {
        guard let index = activePersonaIndex else { return }
        personaPresets[index].attentionNotes.removeAll { $0 == note }
    }

    var effectiveLiveSystemPrompt: String {
        PersonaPresetItem.composeLiveSystemPrompt(
            callName: userCallName,
            replyLanguagePreference: replyLanguagePreference,
            systemPrompt: personalNote,
            attentionNotes: activeAttentionNotes,
            proactivityLevel: proactivityLevel,
            replyStyle: replyStyle,
            scene: activePersonaIndex.map { personaPresets[$0].systemPrompt } ?? ""
        )
    }

    func applyPersonaByTitle(_ title: String) {
        guard let item = personaPresets.first(where: { $0.localizedTitle == title || $0.title == title }) else { return }
        applyPersona(item)
    }

    func applyPersona(_ item: PersonaPresetItem) {
        selectedPersonaID = item.id
        proactiveCooldownSeconds = item.proactiveCooldownSeconds
    }

    func resetPersonalization() {
        userCallName = ""
        personalNote = ""
        defaults?.removeObject(forKey: Keys.legacyPrompt)
        replyLanguagePreference = "简体中文"
        replyStyle = .concise
        proactivityLevel = .quietObserver
        if let companion = personaPresets.first(where: { $0.id == "companion" }) { applyPersona(companion) }
    }

    init(launch: LaunchArguments = LaunchArguments(), defaults: UserDefaults? = .standard) {
        self.defaults = defaults
        let savedSurface = defaults?.string(forKey: Keys.surfaceID).map { SurfaceCatalog.resolve($0).id } ?? SurfaceCatalog.defaultID
        let savedAccentID = defaults?.string(forKey: Keys.accentID).map { ModelAccentCatalog.resolve($0).id } ?? ModelAccentCatalog.defaultID
        let savedAppearance = defaults?.string(forKey: Keys.appearance).flatMap(AppAppearance.init(rawValue:)) ?? .system
        let savedKeep = defaults?.object(forKey: Keys.keepInMenuBar) as? Bool ?? true
        let savedFont = defaults?.string(forKey: Keys.replyFont).map(ReplyFont.init(persistedRawValue:)) ?? .system
        let savedCustomFont = defaults?.string(forKey: Keys.customReplyFontName) ?? ""
        let savedTemporary = defaults?.object(forKey: Keys.defaultTemporary) as? Bool ?? false
        let savedAutoCompanion = defaults?.object(forKey: Keys.autoShowCompanionInBackground) as? Bool ?? true
        let savedPreventSleep = defaults?.object(forKey: Keys.preventDisplaySleepDuringLive) as? Bool ?? true
        let savedIdleTimeout: Int?
        if let rawTimeout = defaults?.object(forKey: Keys.idleTimeoutSeconds) as? Int {
            savedIdleTimeout = rawTimeout > 0 ? rawTimeout : nil
        } else {
            savedIdleTimeout = nil
        }
        let savedPreset = defaults?.string(forKey: Keys.preset).flatMap(RunPreset.init(rawValue:)) ?? .balanced
        let savedTuning = defaults?.data(forKey: Keys.tuningParams)
            .flatMap { try? JSONDecoder().decode(DuplexTuningParams.self, from: $0) }
            ?? .forPreset(savedPreset)

        if let s = launch.flagValue("-surface") ?? launch.flagValue("-theme") {
            surfaceFromLaunch = true
            let resolved = SurfaceCatalog.all.contains { $0.id == s } ? s : ThemeCatalog.migrateLegacyThemeID(s).surfaceID
            self.surfaceID = SurfaceCatalog.resolve(resolved).id
        } else {
            self.surfaceID = savedSurface
        }
        if let c = launch.flagValue("-accent-color") {
            accentColorFromLaunch = true
            self.accentID = ModelAccentCatalog.resolve(c).id
        } else {
            self.accentID = savedAccentID
        }
        if let a = launch.flagValue("-appearance").flatMap(AppAppearance.init(rawValue:)) {
            appearanceFromLaunch = true
            self.appearance = a
        } else {
            self.appearance = savedAppearance
        }

        self.keepInMenuBar = savedKeep
        let initialLanguage: AppInterfaceLanguage
        if let rawLang = launch.flagValue("-app-language") {
            appLanguageFromLaunch = true
            initialLanguage = AppInterfaceLanguage(persistedRawValue: rawLang)
        } else if defaults == nil {
            // Preview scenarios without an explicit `-app-language` flag default to the zh-Hans source locale.
            initialLanguage = .zhHans
        } else {
            initialLanguage = AppInterfaceLanguage(persistedRawValue: defaults?.string(forKey: Keys.appLanguage))
        }
        self.appLanguage = initialLanguage
        CoreL10n.setLocaleOverride(initialLanguage.effectiveLocale)
        self.replyFont = savedFont
        self.customReplyFontName = savedCustomFont
        self.showsContextRing = defaults?.object(forKey: Keys.showsContextRing) as? Bool ?? false
        self.customContextShortcut = defaults?.string(forKey: Keys.customContextShortcut) ?? ""
        self.defaultTemporary = savedTemporary
        self.autoLoadLastModelOnLaunch = defaults?.bool(forKey: Keys.autoLoadLastModelOnLaunch) ?? false
        self.autoShowCompanionInBackground = savedAutoCompanion
        self.preventDisplaySleepDuringLive = savedPreventSleep
        self.idleTimeoutSeconds = savedIdleTimeout
        self.userCallName = defaults?.string(forKey: Keys.userCallName) ?? ""
        self.replyLanguagePreference = defaults?.string(forKey: Keys.replyLanguagePreference) ?? "简体中文"
        self.replyStyle = defaults?.string(forKey: Keys.replyStyle).flatMap(PersonaPresetItem.ReplyStyle.init(rawValue:)) ?? .concise
        self.selectedPresetVoice = defaults?.string(forKey: Keys.selectedPresetVoice) ?? "温和自然"
        let selectedID = defaults?.string(forKey: Keys.selectedPersonaID) ?? "companion"
        var presets = defaults?.data(forKey: Keys.personaPresets)
            .flatMap { try? JSONDecoder().decode([PersonaPresetItem].self, from: $0) }
            ?? PersonaPresetItem.defaults
        let inherited = presets.first(where: { $0.id == selectedID })?.systemPrompt
        let oldCompanion = "请以克制自然、清晰有用的中文陪我处理日常问题与桌面事务。"
        if let index = presets.firstIndex(where: { $0.id == "companion" }),
           presets[index].systemPrompt == oldCompanion {
            presets[index].systemPrompt = ""
        }
        self.selectedPersonaID = selectedID
        self.personaPresets = presets
        // Older builds copied the selected preset into the editable prompt. Separate it once,
        // keeping any distinct user text and never exporting it as part of a scene.
        if let note = defaults?.string(forKey: Keys.personalNote) {
            self.personalNote = note
        } else {
            let legacy = defaults?.string(forKey: Keys.legacyPrompt) ?? ""
            let note = legacy == inherited || (selectedID == "companion" && legacy == oldCompanion) ? "" : legacy
            self.personalNote = note
            defaults?.set(note, forKey: Keys.personalNote)
        }
        self.liveListenMode = defaults?.string(forKey: Keys.liveListenMode) ?? "freeTalk"
        self.autoBargeInEnabled = defaults?.object(forKey: Keys.autoBargeInEnabled) as? Bool ?? false
        self.autoBargeInThreshold = defaults?.object(forKey: Keys.autoBargeInThreshold) as? Double ?? 0.045
        self.diagnosticTraceEnabled = defaults?.object(forKey: Keys.diagnosticTraceEnabled) as? Bool ?? false
        self.proactiveCooldownSeconds = defaults?.object(forKey: Keys.proactiveCooldownSeconds) as? Int ?? 45
        self.proactivityLevel = defaults?.string(forKey: Keys.proactivityLevel)
            .flatMap(ProactivityLevel.init(rawValue:)) ?? .quietObserver
        self.presenceSensingEnabled = defaults?.object(forKey: Keys.presenceSensingEnabled) as? Bool ?? false
        self.preferredCameraDeviceID = defaults?.string(forKey: Keys.preferredCameraDeviceID) ?? ""
        let savedDisabledChannels = defaults?.stringArray(forKey: Keys.userDisabledToolChannels) ?? []
        self.userDisabledToolChannels = Set(savedDisabledChannels.compactMap(LocalToolChannel.init(rawValue:)))
        self.autoYieldOnMeetingContention = defaults?.object(forKey: Keys.autoYieldOnMeetingContention) as? Bool ?? true
        // Hidden under D31 (no UI to inspect or disable); never restore a stale persisted "on" value.
        self.ambient24hTextRecall = false
        self.syncDurableToAppleReminders = false
        self.systemAudioCoListenMode = defaults?.string(forKey: Keys.systemAudioCoListenMode) ?? "app"
        self.idleAutoUnloadMinutes = defaults?.object(forKey: Keys.idleAutoUnloadMinutes) as? Int ?? 30
        self.batteryPowerSaveOnUnplugged = defaults?.object(forKey: Keys.batteryPowerSaveOnUnplugged) as? Bool ?? false
        self.routingMode = defaults?.string(forKey: Keys.routingMode) ?? "auto"
        self.defaultDeepThinking = defaults?.object(forKey: Keys.defaultDeepThinking) as? Bool ?? false
        self.offlineMode = defaults?.object(forKey: Keys.offlineMode) as? Bool ?? false
        let savedAppLock = defaults?.object(forKey: Keys.appLockEnabled) as? Bool ?? false
        self.appLockEnabled = savedAppLock
        self.appLockTimeoutMinutes = defaults?.object(forKey: Keys.appLockTimeoutMinutes) as? Int ?? 5
        // The lock screen has no LocalAuthentication yet; never restore a persisted lock at launch.
        self.isAppLocked = false
        self.retainUserMicAudio = defaults?.object(forKey: Keys.retainUserMicAudio) as? Bool ?? true
        self.retainModelVoiceAudio = defaults?.object(forKey: Keys.retainModelVoiceAudio) as? Bool ?? true
        // System audio co-listen capture is not enabled; never restore a stale persisted "on" value.
        self.retainSystemCoListenAudio = false
        self.privacyWindowBlacklist = defaults?.stringArray(forKey: Keys.privacyWindowBlacklist) ?? ["1Password", "钥匙串访问", "系统设置"]
        self.saveHistory = defaults?.object(forKey: Keys.saveHistory) as? Bool ?? true
        self.autoCleanDays = defaults?.object(forKey: Keys.autoCleanDays) as? Int ?? 0
        self.autoRememberPreferences = defaults?.object(forKey: Keys.autoRememberPreferences) as? Bool ?? true
        self.globalPreferences = defaults?.stringArray(forKey: Keys.globalPreferences) ?? []
        self.spotlightIndexEnabled = defaults?.object(forKey: Keys.spotlightIndexEnabled) as? Bool ?? false
        // CloudKit sync is not implemented yet; never restore a persisted "on" state that would claim syncing.
        self.iCloudSyncEnabled = false
        self.iCloudSyncScope = defaults?.string(forKey: Keys.iCloudSyncScope) ?? "lightweight"
        let savedPins = defaults?.stringArray(forKey: Keys.pinnedConversationIDs) ?? []
        self.pinnedConversationIDs = Set(savedPins.compactMap(UUID.init(uuidString:)))
        self.hasCompletedOnboarding = launch.contains("-onboarding")
            ? false
            : (defaults?.bool(forKey: Keys.hasCompletedOnboarding) ?? false)
        self.preset = savedPreset
        self.tuningParams = savedTuning
        let savedSteps = defaults?.integer(forKey: Keys.o5Token2WavSteps) ?? 0
        self.o5Token2WavSteps = O5LoadOptions(token2WavSteps: savedSteps).token2WavSteps
        self.o5UseMmap = defaults?.bool(forKey: Keys.o5UseMmap) ?? false
        let sampling = VisionSampling(seconds: defaults?.integer(forKey: Keys.visionSeconds) ?? 1,
                                      edge: defaults?.integer(forKey: Keys.visionEdge) ?? 1280)
        self.visionSeconds = sampling.seconds
        self.visionEdge = sampling.edge
    }

    func claimModelAutoloadOnLaunch(store: DuplexSessionStore, hasSavedDirectory: Bool) -> Bool {
        modelAutoloadGate.claim(enabled: autoLoadLastModelOnLaunch && !interruptedModelLoad,
                                hasSavedDirectory: hasSavedDirectory, bundleState: store.bundleState)
    }

    func savedDeveloperMode() -> Bool {
        defaults?.object(forKey: Keys.developerMode) as? Bool ?? false
    }

    func saveDeveloperMode(_ value: Bool) {
        defaults?.set(value, forKey: Keys.developerMode)
    }

    func resetToDefaults() {
        surfaceFromLaunch = false
        accentColorFromLaunch = false
        appearanceFromLaunch = false
        appLanguageFromLaunch = false
        surfaceID = SurfaceCatalog.defaultID
        accentID = ModelAccentCatalog.defaultID
        appearance = .system
        keepInMenuBar = true
        appLanguage = .system
        defaults?.removeObject(forKey: "sidelamp.prefs.launchAtLogin")
        defaults?.removeObject(forKey: GenerationSwitchGuard.skipConfirmationKey)
        replyFont = .system
        customReplyFontName = ""
        showsContextRing = false
        customContextShortcut = ""
        defaultTemporary = false
        autoLoadLastModelOnLaunch = false
        autoShowCompanionInBackground = true
        preventDisplaySleepDuringLive = true
        idleTimeoutSeconds = nil
        selectedPresetVoice = "温和自然"
        personaPresets = PersonaPresetItem.defaults
        resetPersonalization()
        liveListenMode = "freeTalk"
        autoBargeInEnabled = false
        autoBargeInThreshold = 0.045
        diagnosticTraceEnabled = false
        proactiveCooldownSeconds = 45
        proactivityLevel = .quietObserver
        presenceSensingEnabled = false
        preferredCameraDeviceID = ""
        userDisabledToolChannels = []
        autoYieldOnMeetingContention = true
        ambient24hTextRecall = false
        syncDurableToAppleReminders = false
        systemAudioCoListenMode = "app"
        idleAutoUnloadMinutes = 30
        batteryPowerSaveOnUnplugged = false
        routingMode = "auto"
        defaultDeepThinking = false
        offlineMode = false
        appLockEnabled = false
        appLockTimeoutMinutes = 5
        isAppLocked = false
        retainUserMicAudio = true
        retainModelVoiceAudio = true
        retainSystemCoListenAudio = false
        privacyWindowBlacklist = ["1Password", "钥匙串访问", "系统设置"]
        saveHistory = true
        autoCleanDays = 0
        autoRememberPreferences = true
        globalPreferences = []
        spotlightIndexEnabled = false
        iCloudSyncEnabled = false
        iCloudSyncScope = "lightweight"
        pinnedConversationIDs = []
        preset = .balanced
        tuningParams = .forPreset(.balanced)
        o5Token2WavSteps = O5LoadOptions().token2WavSteps
        o5UseMmap = false
        visionSeconds = VisionSampling().seconds
        visionEdge = VisionSampling().edge
        saveDeveloperMode(false)
    }
}
