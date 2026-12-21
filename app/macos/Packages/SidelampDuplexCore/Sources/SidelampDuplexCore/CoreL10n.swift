import Foundation

/// Supported interface languages (`copy-i18n.md`: `zh-Hans` source + `en`; traditional variants left for community).
public enum AppInterfaceLanguage: String, CaseIterable, Identifiable, Codable, Sendable {
    case system = "system"
    case zhHans = "zh-Hans"
    case en = "en"

    public var id: String { rawValue }

    /// Language list displays each language in its own name (`copy-i18n.md`).
    public var nativeDisplayName: String {
        switch self {
        case .system: CoreL10n.string("跟随系统")
        case .zhHans: "简体中文"
        case .en: "English"
        }
    }

    /// Resolves to the active `Locale` (`zh-Hans` or `en`), reading macOS global preferred languages for `.system`
    /// so switching back to `.system` live ignores any app-domain `AppleLanguages` value saved earlier in the run.
    public var effectiveLocale: Locale {
        switch self {
        case .zhHans:
            return Locale(identifier: "zh-Hans")
        case .en:
            return Locale(identifier: "en")
        case .system:
            return Self.resolveSystemLocale()
        }
    }

    /// Parses launch flags or persisted values gracefully (accepting `"zh"`, `"zh-CN"`, `"en-US"`, etc.).
    public init(persistedRawValue: String?) {
        guard let raw = persistedRawValue?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            self = .system
            return
        }
        let lower = raw.lowercased()
        if lower == "system" || lower == "auto" {
            self = .system
        } else if lower.hasPrefix("en") {
            self = .en
        } else if lower.hasPrefix("zh") {
            self = .zhHans
        } else {
            self = .system
        }
    }

    public static func resolveSystemLocale(
        preferredLanguages: [String]? = nil
    ) -> Locale {
        let langs = preferredLanguages
            ?? (UserDefaults.standard.persistentDomain(forName: UserDefaults.globalDomain)?["AppleLanguages"] as? [String])
            ?? Locale.preferredLanguages
        for tag in langs {
            let lower = tag.lowercased()
            if lower.hasPrefix("zh") { return Locale(identifier: "zh-Hans") }
            if lower.hasPrefix("en") { return Locale(identifier: "en") }
        }
        return Locale(identifier: "zh-Hans")
    }
}

/// Thread-safe localization helper for `String`-returning Core / Media / UI / App helpers.
/// Defaults to `zh-Hans` (the package `defaultLocalization`) so headless unit tests are deterministic on any host;
/// `SidelampApp` synchronizes it with `AppPreferences.appLanguage` on launch and on every live change.
public enum CoreL10n: Sendable {
    @TaskLocal private static var taskLocaleOverride: Locale?
    private nonisolated(unsafe) static var _localeOverride: Locale = Locale(identifier: "zh-Hans")
    private static let lock = NSLock()

    public static var effectiveLocale: Locale {
        taskLocaleOverride ?? lock.withLock { _localeOverride }
    }

    public static func setLocaleOverride(_ locale: Locale) {
        lock.withLock { _localeOverride = locale }
    }

    /// Task-local scoped override for parallel-safe testing and formatting without mutating global app locale.
    public static func withLocale<T>(_ locale: Locale, _ body: () throws -> T) rethrows -> T {
        try $taskLocaleOverride.withValue(locale, operation: body)
    }

    /// Resolves a localized string from `bundle` (defaults to `SidelampDuplexCore`'s `.module`).
    ///
    /// Looks the key up in the bundle's `<language>.lproj` sub-bundle, whose string tables `NSBundle` caches.
    /// A `LocalizedStringResource` with an explicit locale takes Foundation's uncached path and re-parses the
    /// whole strings table on every call (≈0.5 ms each), which dominated main-thread time during live calls.
    public static func string(
        _ keyAndValue: String.LocalizationValue,
        bundle: Bundle? = nil,
        comment: StaticString? = nil
    ) -> String {
        let resolvedBundle = bundle ?? .module
        let locale = effectiveLocale
        if let table = localizationBundle(of: resolvedBundle, for: locale) {
            return String(localized: keyAndValue, bundle: table, locale: locale, comment: comment)
        }
        var resource = LocalizedStringResource(
            keyAndValue,
            bundle: .atURL(resolvedBundle.bundleURL),
            comment: comment
        )
        resource.locale = locale
        return String(localized: resource)
    }

    private nonisolated(unsafe) static var localizationBundles: [String: Bundle?] = [:]

    /// The `.lproj` bundle of `bundle` that best matches `locale`, memoized per bundle and locale.
    private static func localizationBundle(of bundle: Bundle, for locale: Locale) -> Bundle? {
        let cacheKey = bundle.bundleURL.path + "|" + locale.identifier
        if let cached = lock.withLock({ localizationBundles[cacheKey] }) { return cached }
        let language = Bundle.preferredLocalizations(from: bundle.localizations, forPreferences: [locale.identifier]).first
        let table = language
            .flatMap { bundle.path(forResource: $0, ofType: "lproj") }
            .flatMap(Bundle.init(path:))
        lock.withLock { localizationBundles[cacheKey] = table }
        return table
    }
}
