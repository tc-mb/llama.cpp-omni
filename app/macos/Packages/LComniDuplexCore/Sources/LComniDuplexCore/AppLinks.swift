import Foundation
import os

/// External legal, repository, and support links.
/// Defaults preserve placeholder links until the host app calls `AppLinks.configure(...)` at startup.
public enum AppLinks {
    public struct Configuration: Sendable, Equatable {
        public let isPlaceholder: Bool
        public let homeURL: URL?
        public let privacyURL: URL?
        public let termsURL: URL?
        public let supportURL: URL?
        public let issuesURL: URL?
        public let licenseURL: URL?
        public let accessibilityURL: URL?
        public let contactEmail: String?

        public static let placeholder = Configuration(
            isPlaceholder: true,
            homeURL: nil,
            privacyURL: URL(string: "https://example.com/minicpm/privacy"),
            termsURL: URL(string: "https://example.com/minicpm/terms"),
            supportURL: URL(string: "https://example.com/minicpm/support"),
            issuesURL: nil,
            licenseURL: nil,
            accessibilityURL: URL(string: "https://example.com/minicpm/accessibility"),
            contactEmail: "support@example.com"
        )

        /// Hides all external links and placeholder notices.
        public static let hidden = Configuration(isPlaceholder: false)

        public init(
            isPlaceholder: Bool = false,
            homeURL: URL? = nil,
            privacyURL: URL? = nil,
            termsURL: URL? = nil,
            supportURL: URL? = nil,
            issuesURL: URL? = nil,
            licenseURL: URL? = nil,
            accessibilityURL: URL? = nil,
            contactEmail: String? = nil
        ) {
            self.isPlaceholder = isPlaceholder
            self.homeURL = homeURL
            self.privacyURL = privacyURL
            self.termsURL = termsURL
            self.supportURL = supportURL
            self.issuesURL = issuesURL
            self.licenseURL = licenseURL
            self.accessibilityURL = accessibilityURL
            self.contactEmail = contactEmail
        }

        public static func openSourceRepository(
            home: URL,
            issues: URL? = nil,
            license: URL? = nil,
            privacy: URL? = nil,
            accessibility: URL? = nil,
            contactEmail: String? = nil
        ) -> Configuration {
            Configuration(
                isPlaceholder: false,
                homeURL: home,
                privacyURL: privacy,
                termsURL: license,
                supportURL: issues ?? home,
                issuesURL: issues,
                licenseURL: license,
                accessibilityURL: accessibility,
                contactEmail: contactEmail
            )
        }
    }

    private static let storage = OSAllocatedUnfairLock(initialState: Configuration.placeholder)

    public static var current: Configuration {
        storage.withLock { $0 }
    }

    public static func configure(_ configuration: Configuration) {
        storage.withLock { $0 = configuration }
    }

    public static func configure(
        home: URL? = nil,
        issues: URL? = nil,
        license: URL? = nil,
        privacy: URL? = nil,
        terms: URL? = nil,
        support: URL? = nil,
        accessibility: URL? = nil,
        contactEmail: String? = nil,
        isPlaceholder: Bool = false
    ) {
        configure(Configuration(
            isPlaceholder: isPlaceholder,
            homeURL: home,
            privacyURL: privacy,
            termsURL: terms ?? license,
            supportURL: support ?? issues ?? home,
            issuesURL: issues,
            licenseURL: license,
            accessibilityURL: accessibility,
            contactEmail: contactEmail
        ))
    }

    public static func resetToDefaults() {
        configure(.placeholder)
    }

    public static var isPlaceholder: Bool { current.isPlaceholder }
    public static var homeURL: URL? { current.homeURL }
    public static var issuesURL: URL? { current.issuesURL }
    public static var licenseURL: URL? { current.licenseURL }

    public static var configuredPrivacyURL: URL? { current.privacyURL }
    public static var configuredTermsURL: URL? { current.termsURL }
    public static var configuredSupportURL: URL? { current.supportURL }
    public static var configuredAccessibilityURL: URL? { current.accessibilityURL }
    public static var configuredContactEmail: String? { current.contactEmail }

    public static var privacyURL: URL { current.privacyURL ?? Configuration.placeholder.privacyURL! }
    public static var termsURL: URL { current.termsURL ?? Configuration.placeholder.termsURL! }
    public static var supportURL: URL { current.supportURL ?? Configuration.placeholder.supportURL! }
    public static var accessibilityURL: URL { current.accessibilityURL ?? Configuration.placeholder.accessibilityURL! }
    public static var contactEmail: String { current.contactEmail ?? "" }
}
