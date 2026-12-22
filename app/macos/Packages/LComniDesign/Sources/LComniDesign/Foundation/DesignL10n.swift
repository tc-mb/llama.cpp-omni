import Foundation

func L(_ key: String.LocalizationValue, comment: StaticString? = nil) -> LocalizedStringResource {
    LocalizedStringResource(key, bundle: .atURL(Bundle.module.bundleURL), comment: comment)
}
