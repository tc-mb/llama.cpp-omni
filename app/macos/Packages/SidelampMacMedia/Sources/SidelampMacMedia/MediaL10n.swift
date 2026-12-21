import Foundation
import SidelampDuplexCore

enum MediaL10n {
    static func string(_ keyAndValue: String.LocalizationValue, comment: StaticString? = nil) -> String {
        CoreL10n.string(keyAndValue, bundle: .module, comment: comment)
    }
}
