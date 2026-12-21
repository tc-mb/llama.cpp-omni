import Foundation
import SidelampDuplexCore

/// App-bundle (`Bundle.main`) localized string resolved through `CoreL10n.effectiveLocale`
/// so `String`-returning helpers, alerts, window titles, and adapters switch live with SwiftUI.
nonisolated func AppLS(_ key: String.LocalizationValue, comment: StaticString? = nil) -> String {
    CoreL10n.string(key, bundle: .main, comment: comment)
}
