import Foundation
import SidelampDuplexCore

/// Package-scoped `LocalizedStringResource` (`Bundle.module`) for SwiftUI views.
/// Automatically tracks SwiftUI's `@Environment(\.locale)` for live language switching.
func L(_ key: String.LocalizationValue, comment: StaticString? = nil) -> LocalizedStringResource {
    LocalizedStringResource(key, bundle: .atURL(Bundle.module.bundleURL), comment: comment)
}

/// Package-scoped `String` (`Bundle.module`) resolved through `CoreL10n.effectiveLocale`
/// for `String`-returning helpers, tooltips, accessibility values, and enum labels.
@usableFromInline
func LS(_ key: String.LocalizationValue, comment: StaticString? = nil) -> String {
    CoreL10n.string(key, bundle: .module, comment: comment)
}

/// Memoizes a list of localized strings per interface locale, for vocabularies that views read on every body pass.
@MainActor
enum LocalizedVocabularyCache {
    private static var lists: [String: [String]] = [:]

    static func list(_ name: String, build: () -> [String]) -> [String] {
        let key = name + "|" + CoreL10n.effectiveLocale.identifier
        if let cached = lists[key] { return cached }
        let built = build()
        lists[key] = built
        return built
    }
}
