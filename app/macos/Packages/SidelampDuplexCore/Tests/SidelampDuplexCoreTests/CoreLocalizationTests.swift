import Foundation
import Testing
@testable import SidelampDuplexCore

@Suite("Core Localization & Interface Language Switching", .serialized)
struct CoreLocalizationTests {
    @Test("CoreL10n resolves copy-i18n.md terminology in both zh-Hans and en")
    func switchesLiveBetweenChineseAndEnglish() {
        #expect(RuntimeCopy.turnStatus(.thinking) == "正在想…")
        #expect(RuntimeCopy.turnStatus(.away) == "离开桌前")
        #expect(RuntimeCopy.presenceModeTitle(.continuousAmbient) == "持续倾听")
        #expect(RuntimeCopy.readiness(.unloaded, hasInstalledModels: false) == "尚未安装模型")
        #expect(RuntimeCopy.liveListenModeTitle(pushToTalk: false) == "免提")
        #expect(RuntimeCopy.liveListenModeTitle(pushToTalk: true) == "按住说话")
        #expect(ModelCatalog.omni5.summary.contains("本机实时语音对话"))

        CoreL10n.withLocale(Locale(identifier: "en")) {
            #expect(RuntimeCopy.turnStatus(.thinking) == "Thinking…")
            #expect(RuntimeCopy.turnStatus(.away) == "Away")
            #expect(RuntimeCopy.turnStatus(.listening) == "Listening")
            #expect(RuntimeCopy.turnStatus(.responding) == "Replying")
            #expect(RuntimeCopy.presenceModeTitle(.standby) == "Not listening")
            #expect(RuntimeCopy.presenceModeTitle(.wake) == "Wake")
            #expect(RuntimeCopy.presenceModeTitle(.continuousAmbient) == "Continuous listening")
            #expect(RuntimeCopy.readiness(.loaded(modelName: "o", helperFootprintBytes: nil)) == "Ready")
            #expect(RuntimeCopy.readiness(.unloaded, hasInstalledModels: false) == "No model installed")
            #expect(RuntimeCopy.readiness(.unloaded, hasInstalledModels: true) == "Model not loaded")
            #expect(RuntimeCopy.liveListenModeTitle(pushToTalk: false) == "Hands-free")
            #expect(RuntimeCopy.liveListenModeTitle(pushToTalk: true) == "Push to talk")
            #expect(RuntimeCopy.proactivityLevelTitle(.quietObserver) == "Quiet observer")
            #expect(RuntimeCopy.proactivityLevelTitle(.proactive) == "Proactive")
            #expect(ModelCatalog.omni5.summary == "On-device live voice conversations with still-frame vision.")
            #expect(ModelCatalog.sala9B.availabilityNote == "Coming in a future release")
            #expect(ConversationOverlayKind.dueReminder(reminderID: UUID(), title: "Check build").primaryActionTitle == "Done")
            #expect(ConversationOverlayKind.dueReminder(reminderID: UUID(), title: "Check build").secondaryActionTitle == "Cancel reminder")
            #expect(AppInterfaceLanguage.system.nativeDisplayName == "System")
            #expect(AppInterfaceLanguage.zhHans.nativeDisplayName == "简体中文")
            #expect(AppInterfaceLanguage.en.nativeDisplayName == "English")
        }

        // Restores cleanly to zh-Hans after scoped override.
        #expect(RuntimeCopy.turnStatus(.thinking) == "正在想…")
    }

    @Test("Cached .lproj lookup matches Foundation's locale-resolved resource, including format arguments")
    func cachedLookupMatchesResourceResolution() {
        func resource(_ key: String.LocalizationValue, _ locale: Locale) -> String {
            var resource = LocalizedStringResource(key, bundle: .atURL(Bundle.module.bundleURL))
            resource.locale = locale
            return String(localized: resource)
        }
        for identifier in ["zh-Hans", "en"] {
            let locale = Locale(identifier: identifier)
            CoreL10n.withLocale(locale) {
                let minutes = 5, hours = 2
                #expect(CoreL10n.string("\(minutes) 分钟") == resource("\(minutes) 分钟", locale))
                #expect(CoreL10n.string("\(hours) 小时 \(minutes) 分钟") == resource("\(hours) 小时 \(minutes) 分钟", locale))
                #expect(CoreL10n.string("没有这条译文") == "没有这条译文")
            }
        }
        CoreL10n.withLocale(Locale(identifier: "en")) {
            #expect(CoreL10n.string("\(2) 小时 \(5) 分钟") == "2 hr 5 min")
        }
    }

    @Test("AppInterfaceLanguage resolves system preferred languages cleanly")
    func systemLanguageResolution() {
        #expect(AppInterfaceLanguage(persistedRawValue: nil) == .system)
        #expect(AppInterfaceLanguage(persistedRawValue: "zh-Hans") == .zhHans)
        #expect(AppInterfaceLanguage(persistedRawValue: "en") == .en)
        #expect(AppInterfaceLanguage(persistedRawValue: "en-US") == .en)
        #expect(AppInterfaceLanguage.resolveSystemLocale(preferredLanguages: ["en-US", "zh-Hans-CN"]).identifier == "en")
        #expect(AppInterfaceLanguage.resolveSystemLocale(preferredLanguages: ["zh-Hans-CN", "en-US"]).identifier == "zh-Hans")
    }
}
