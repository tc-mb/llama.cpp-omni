import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

public enum InstrumentText {
    public static func number(_ value: Double, digits: Int = 2) -> String {
        value.formatted(.number.precision(.fractionLength(0...digits)))
    }

    public static func ms(_ value: Double) -> String { "\(number(value)) ms" }
    public static func rate(_ value: Double) -> String { "\(number(value)) tok/s" }
    public static func rtf(_ value: Double) -> String { "\(number(value))×" }
    public static func gib(_ bytes: UInt64) -> String { "\(number(inGiB(bytes))) GiB" }
    public static func memory(_ bytes: UInt64) -> String {
        let mib = Double(bytes) / (1024 * 1024)
        return mib >= 1024 ? gib(bytes) : "\(number(mib, digits: 1)) MiB"
    }
    public static func inGiB(_ bytes: UInt64) -> Double { Double(bytes) / Double(UnifiedMemoryEstimator.bytesPerGiB) }
    public static func disk(_ bytes: UInt64) -> String {
        LS("磁盘 \(ByteCountFormatter.string(fromByteCount: Int64(clamping: bytes), countStyle: .file))")
    }

    public static func compactTokens(_ count: Int) -> String {
        let clamped = max(0, count)
        if clamped >= 1024, clamped.isMultiple(of: 1024) {
            return "\(clamped / 1024)K"
        }
        if clamped >= 10_000 {
            return "\(Int((Double(clamped) / 1000).rounded()))K"
        }
        if clamped >= 1_000 {
            let k = (Double(clamped) / 100).rounded() / 10
            return k == floor(k) ? "\(Int(k))K" : "\(number(k, digits: 1))K"
        }
        return "\(clamped)"
    }

    public struct LoadSummary: Sendable {
        /// Share of the safe memory budget in use; `nil` when nothing is loaded.
        public let fraction: Double?
        public let severity: LoadSeverity
        /// One plain sentence for the hover help.
        public let plainStatus: String
        /// Memory reading for technical mode; omitted when there is nothing honest to show.
        public let technicalDetail: String?

        public func help(isDeveloperMode: Bool) -> String {
            guard isDeveloperMode, let technicalDetail else { return plainStatus }
            return "\(plainStatus) · \(technicalDetail)"
        }
    }

    @MainActor
    public static func loadSummary(in store: DuplexSessionStore) -> LoadSummary {
        if case .loading(_, let progress) = store.bundleState {
            return LoadSummary(fraction: progress.map { min(1, max(0, $0)) }, severity: .nominal,
                               plainStatus: LS("正在载入模型…"), technicalDetail: nil)
        }
        guard store.isModelLoaded else {
            return LoadSummary(fraction: nil, severity: .nominal, plainStatus: LS("模型未载入"), technicalDetail: nil)
        }
        let fit = store.memoryFit(for: store.selectedModel)
        let measured = totalMeasuredWorkloadBytes(in: store)
        let used = measured ?? fit.estimatedTotalBytes
        let budget = fit.safeBudgetBytes
        let ratio = budget > 0 ? Double(used) / Double(budget) : 0
        let severity: LoadSeverity = switch store.currentPressure {
        case .critical: .critical
        case .serious, .fair: .elevated
        case .nominal: ratio > 1 ? .critical : (ratio >= 0.85 ? .elevated : .nominal)
        }
        let plain = switch severity {
        case .nominal: LS("负载正常")
        case .elevated: LS("负载偏高，回答可能变慢")
        case .critical: LS("内存紧张，可以释放内存或换用更小的模型")
        }
        let usedLabel = "\(measured == nil ? LS("预估") : LS("实测")) \(memory(used))"
        let budgetLabel = budget > 0 ? LS(" / 安全上限 \(memory(budget))（\(Int((min(1, ratio) * 100).rounded()))%）") : ""
        return LoadSummary(fraction: budget > 0 ? min(1, ratio) : nil, severity: severity, plainStatus: plain,
                           technicalDetail: LS("\(usedLabel)\(budgetLabel) · 负载\(store.currentPressure.instrumentLabel)"))
    }

    @MainActor
    public static func isInProcessModel(_ profile: ModelProfile) -> Bool {
        profile.id == ModelCatalog.omni5.id
    }

    @MainActor
    public static func totalMeasuredWorkloadBytes(in store: DuplexSessionStore) -> UInt64? {
        guard store.isModelLoaded else { return nil }
        let inProcessOmni = store.residentModelIDs.contains(ModelCatalog.omni5.id)
            || (isInProcessModel(store.selectedModel) && store.footprint.helperBytes == nil)
        let inProcessSpecialist = !store.usesSeparateSpecialistProcess
            && (!store.residentModelIDs.isEmpty || store.selectedModel.family != .omniDuplex)
        if inProcessOmni || inProcessSpecialist {
            guard let appBytes = store.footprint.appBytes else { return store.footprint.helperBytes }
            let helperBytes = store.usesSeparateSpecialistProcess ? (store.footprint.helperBytes ?? 0) : 0
            return appBytes &+ helperBytes
        }
        return store.footprint.helperBytes
    }

    @MainActor
    public static func measuredResidentBytes(for profile: ModelProfile, in store: DuplexSessionStore) -> UInt64? {
        guard store.residentModelIDs.contains(profile.id) else { return nil }
        if isInProcessModel(profile) {
            return store.footprint.appBytes
        }
        if !store.usesSeparateSpecialistProcess {
            return store.residentModelIDs == [profile.id] ? store.footprint.appBytes : nil
        }
        return store.footprint.helperBytes
    }

    @MainActor
    static func residentHelperBytes(for profile: ModelProfile, in store: DuplexSessionStore) -> UInt64? {
        guard store.isModelLoaded, store.selectedModel.id == profile.id, store.residentModelIDs.contains(profile.id) else { return nil }
        return store.footprint.helperBytes
    }

    @MainActor
    public static func modelMemoryLabel(for profile: ModelProfile, fit: MemoryFitAssessment, in store: DuplexSessionStore) -> String {
        guard let bytes = measuredResidentBytes(for: profile, in: store) else { return LS("预估 \(memory(fit.estimatedTotalBytes))") }
        return LS("实测 \(memory(bytes))")
    }

    static func processFootprintTitle(isDeveloperMode: Bool) -> String {
        isDeveloperMode ? LS("实测进程占用 · phys_footprint") : LS("实测进程占用")
    }
}

struct InstrumentHairline: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.displayScale) private var scale

    var body: some View { theme.line.frame(height: 1 / scale).accessibilityHidden(true) }
}

struct InstrumentSection<Content: View>: View {
    @Environment(\.sidelampTheme) private var theme
    let title: String
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            InstrumentHairline()
            Text(title).font(.subheadline.weight(.semibold)).foregroundStyle(theme.ink)
                .accessibilityAddTraits(.isHeader)
            content
        }
    }
}

public struct MemoryFitBadge: View {
    @Environment(\.sidelampTheme) private var theme
    let fit: MemoryFitAssessment

    public init(fit: MemoryFitAssessment) {
        self.fit = fit
    }

    private var color: Color {
        switch fit.level {
        // Cinnabar stays reserved for capture (`L1`); every limit reads amber.
        case .fits: theme.jade
        case .tight, .contextTooLong, .modelTooLarge: theme.amber
        }
    }

    public var body: some View {
        Text(fit.badgeLabel).font(.caption.weight(.medium)).foregroundStyle(color)
            .padding(.horizontal, 7).padding(.vertical, 3)
            .background(theme.sunken, in: .capsule)
            .help(fit.summaryText)
    }
}

extension PressureLevel {
    var instrumentLabel: String {
        switch self {
        case .nominal: LS("正常")
        case .fair: LS("升高")
        case .serious: LS("严重")
        case .critical: LS("临界")
        }
    }

    func instrumentColor(_ theme: SidelampThemePalette) -> Color {
        switch self {
        case .nominal: theme.ink2
        case .fair: theme.chartSlate
        case .serious: theme.amber
        case .critical: theme.cinnabar
        }
    }
}
