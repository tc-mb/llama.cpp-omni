import CoreText
import Foundation
import SwiftUI

public enum ReplyFont: String, CaseIterable, Identifiable, Codable, Sendable {
    case system
    case serif
    case custom

    public var id: String { rawValue }

    public init(persistedRawValue: String) {
        switch persistedRawValue {
        case "sarasa", "system": self = .system
        case "notoSerif", "serif": self = .serif
        case "custom": self = .custom
        default: self = .system
        }
    }

    public var localizedLabel: LocalizedStringResource {
        switch self {
        case .system: L("原生无衬线")
        case .serif: L("原生衬线")
        case .custom: L("本机已装字体")
        }
    }

    public var label: String {
        switch self {
        case .system: "原生无衬线"
        case .serif: "原生衬线"
        case .custom: "本机已装字体"
        }
    }
}

/// Resolves macOS system sans/serif fonts, user-installed fonts, and bundled JetBrains Mono for code blocks.
public enum FontRegistry {
    private static let availableFamiliesList: [String] = {
        let families = (CTFontManagerCopyAvailableFontFamilyNames() as? [String]) ?? []
        return Array(Set(families)).sorted { $0.localizedCaseInsensitiveCompare($1) == .orderedAscending }
    }()

    private static let availableFamiliesLowercased: Set<String> = Set(availableFamiliesList.map { $0.lowercased() })

    public static func installedFontFamilies() -> [String] {
        availableFamiliesList
    }

    public static func replyFont(_ pref: ReplyFont, customFamily: String? = nil, size: CGFloat) -> Font {
        switch pref {
        case .system:
            return .system(size: size)
        case .serif:
            return .system(size: size, design: .serif)
        case .custom:
            let trimmed = customFamily?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if !trimmed.isEmpty, availableFamiliesLowercased.contains(trimmed.lowercased()) {
                return .custom(trimmed, size: size)
            }
            return .system(size: size)
        }
    }

    public static func codeFont(size: CGFloat = 13) -> Font {
        if availableFamiliesLowercased.contains("jetbrains mono") {
            return .custom("JetBrains Mono", size: size)
        }
        return .system(size: size, design: .monospaced)
    }
}
