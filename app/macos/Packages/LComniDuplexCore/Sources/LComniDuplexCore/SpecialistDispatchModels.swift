import Foundation

// MARK: - Default-Visible Specialist Dispatch & Action Trace Models (Invariant I12)

/// Execution / readiness state of a specialist model dispatched by the companion.
public enum SpecialistReadinessState: String, Codable, Sendable, Equatable {
    /// Specialist weights or experts are warming up.
    case preparing
    /// Specialist is actively processing the delegated subtask.
    case running
    /// Specialist finished the delegated subtask.
    case completed
    /// Specialist was unavailable or failed; companion fell back honestly (`I12`).
    case fallback
    /// Subtask failed or timed out without fallback; shows reason and next step.
    case failed
    /// Subtask was cancelled (`I4` / user stop).
    case cancelled
}

/// Per-turn specialist dispatch metadata always available for lightweight collapsed rendering
/// above assistant replies (intentionally decoupled from `isDeveloperMode`, `I12`).
public struct SpecialistDispatchStep: Identifiable, Codable, Sendable, Equatable {
    public let id: UUID
    /// Participating OpenBMB specialist model identifier (e.g. `"minicpm-v-4.7-35b-a3b"`).
    public let modelID: String
    /// Plain display name shown in the collapsed row (e.g. `"MiniCPM-V 4.7"`).
    public let modelDisplayName: String
    /// Plain-language action summary (e.g. `"已请 MiniCPM-V 4.7 细看局部画面"`).
    public var actionSummary: String
    /// Optional expanded detail explaining what the specialist inspected or produced.
    public var detail: String?
    /// Readiness / execution state of this dispatch step.
    public var readiness: SpecialistReadinessState
    /// Optional measured duration in milliseconds (`nil` when unavailable; never padded with `0`).
    public var durationMs: Double?
    /// SF Symbol name hint for UI rendering (pure data string).
    public var iconName: String
    public let startedAt: Date
    public var completedAt: Date?

    public init(
        id: UUID = UUID(),
        modelID: String,
        modelDisplayName: String,
        actionSummary: String,
        detail: String? = nil,
        readiness: SpecialistReadinessState = .completed,
        durationMs: Double? = nil,
        iconName: String = "sparkles",
        startedAt: Date = .now,
        completedAt: Date? = nil
    ) {
        self.id = id
        self.modelID = modelID
        self.modelDisplayName = modelDisplayName
        self.actionSummary = actionSummary
        self.detail = detail
        self.readiness = readiness
        self.durationMs = durationMs
        self.iconName = iconName
        self.startedAt = startedAt
        self.completedAt = completedAt
    }

    /// Still waiting (正在准备 / 正在请…). Every pending step must reach a terminal state (`information-architecture.md`
    /// 对话拉起的浮层与卡片终态, rule 3).
    public var isPending: Bool { readiness == .preparing || readiness == .running }

    /// Whether this step ended in a non-happy path that should be highlighted in amber.
    public var isFallbackOrFailed: Bool { readiness == .fallback || readiness == .failed }

    /// Moves a pending step to a terminal state with a matching summary.
    public mutating func settle(as terminal: SpecialistReadinessState, taskDescription: String, detail: String? = nil) {
        guard isPending, terminal != .preparing, terminal != .running else { return }
        readiness = terminal
        actionSummary = Self.makeSummary(modelDisplayName: modelDisplayName, taskDescription: taskDescription, readiness: terminal)
        if let detail { self.detail = detail }
        completedAt = completedAt ?? .now
    }

    /// Formats a calm plain-Chinese summary matching `I12` copy conventions
    /// (e.g. `"已请 MiniCPM-V 4.7 细看局部画面"`).
    public static func makeSummary(
        modelDisplayName: String,
        taskDescription: String,
        readiness: SpecialistReadinessState
    ) -> String {
        let task = taskDescription.trimmingCharacters(in: .whitespacesAndNewlines)
        switch readiness {
        case .preparing:
            return task.isEmpty
                ? CoreL10n.string("正在准备 \(modelDisplayName)…")
                : CoreL10n.string("正在准备 \(modelDisplayName) \(task)…")
        case .running:
            return task.isEmpty
                ? CoreL10n.string("正在请 \(modelDisplayName) 协助…")
                : CoreL10n.string("正在请 \(modelDisplayName) \(task)…")
        case .completed:
            return task.isEmpty
                ? CoreL10n.string("已请 \(modelDisplayName) 协助处理")
                : CoreL10n.string("已请 \(modelDisplayName) \(task)")
        case .fallback:
            return CoreL10n.string("\(modelDisplayName) 暂不可用，已由当前伴侣继续处理")
        case .failed:
            return task.isEmpty
                ? CoreL10n.string("\(modelDisplayName) 未能完成")
                : CoreL10n.string("\(modelDisplayName) 未能\(task)")
        case .cancelled:
            return task.isEmpty
                ? CoreL10n.string("已取消 \(modelDisplayName) 协助")
                : CoreL10n.string("已取消 \(modelDisplayName) \(task)")
        }
    }

    /// Convenience factory using a `ModelProfile` to derive default symbol and display name.
    public static func forProfile(
        _ profile: ModelProfile,
        taskDescription: String,
        detail: String? = nil,
        readiness: SpecialistReadinessState = .preparing,
        durationMs: Double? = nil,
        startedAt: Date = .now,
        completedAt: Date? = nil
    ) -> SpecialistDispatchStep {
        let compactName = compactDisplayName(for: profile)
        return SpecialistDispatchStep(
            modelID: profile.id,
            modelDisplayName: compactName,
            actionSummary: makeSummary(modelDisplayName: compactName, taskDescription: taskDescription, readiness: readiness),
            detail: detail,
            readiness: readiness,
            durationMs: durationMs,
            iconName: profile.family.symbolName,
            startedAt: startedAt,
            completedAt: completedAt
        )
    }

    private static func compactDisplayName(for profile: ModelProfile) -> String {
        switch profile.id {
        case ModelCatalog.vision35B.id, ModelCatalog.vision1B.id:
            return "MiniCPM-V 4.7"
        case ModelCatalog.ocr10.id:
            return "MiniCPM-OCR"
        case ModelCatalog.text15B.id:
            return "MiniCPM5"
        case ModelCatalog.sala9B.id:
            return "MiniCPM-SALA"
        case ModelCatalog.omni5.id:
            return "MiniCPM-o"
        default:
            return profile.displayName
        }
    }
}

/// Transparent companion action trace item (`ActionTrace` in `information-architecture.md`).
public struct ActionTraceItem: Identifiable, Codable, Sendable, Equatable {
    public enum Kind: String, Codable, Sendable, Equatable {
        case specialistDispatch
        case localContextRead
        case conversationRecall
        case preferenceApplied
        case confirmedWebSearch
        case personalProposal
    }

    public let id: UUID
    public let kind: Kind
    public let iconName: String
    public let label: String
    public let detail: String
    public let modelID: String?
    public let readiness: SpecialistReadinessState
    public let durationMs: Double?
    public let timestamp: Date

    public init(
        id: UUID = UUID(),
        kind: Kind,
        iconName: String,
        label: String,
        detail: String,
        modelID: String? = nil,
        readiness: SpecialistReadinessState = .completed,
        durationMs: Double? = nil,
        timestamp: Date = .now
    ) {
        self.id = id
        self.kind = kind
        self.iconName = iconName
        self.label = label
        self.detail = detail
        self.modelID = modelID
        self.readiness = readiness
        self.durationMs = durationMs
        self.timestamp = timestamp
    }

    public init(from step: SpecialistDispatchStep) {
        let statusDetail: String = switch step.readiness {
        case .preparing: CoreL10n.string("准备中")
        case .running: CoreL10n.string("处理中")
        case .completed:
            if let durationMs = step.durationMs, durationMs.isFinite, durationMs > 0 {
                CoreL10n.string("\(String(format: "%.1f", durationMs / 1000)) 秒")
            } else {
                CoreL10n.string("已完成")
            }
        case .fallback: CoreL10n.string("已回退")
        case .failed: CoreL10n.string("未完成")
        case .cancelled: CoreL10n.string("已取消")
        }
        let resolvedDetail: String
        if let detail = step.detail, !detail.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            resolvedDetail = "\(detail) · \(statusDetail)"
        } else {
            resolvedDetail = statusDetail
        }
        self.init(
            id: step.id,
            kind: .specialistDispatch,
            iconName: step.iconName,
            label: step.actionSummary,
            detail: resolvedDetail,
            modelID: step.modelID,
            readiness: step.readiness,
            durationMs: step.durationMs,
            timestamp: step.completedAt ?? step.startedAt
        )
    }
}

/// Per-turn transparent dispatch and action trace container.
/// Always visible by default when non-empty, decoupled from `isDeveloperMode` (`I12`).
public struct TurnActionTrace: Codable, Sendable, Equatable {
    public var specialistDispatches: [SpecialistDispatchStep]
    public var actionItems: [ActionTraceItem]

    public init(specialistDispatches: [SpecialistDispatchStep] = [], actionItems: [ActionTraceItem] = []) {
        self.specialistDispatches = specialistDispatches
        self.actionItems = actionItems
    }

    public var isEmpty: Bool {
        specialistDispatches.isEmpty && actionItems.isEmpty
    }

    /// Always `true` whenever a specialist dispatch or companion action occurred, regardless of `isDeveloperMode`.
    public var isVisibleByDefault: Bool { !isEmpty }

    /// Single-line collapsed summary rendered above the assistant reply (`I12`).
    public var collapsedSummary: String? {
        if let primary = specialistDispatches.last {
            let extraCount = specialistDispatches.count - 1 + actionItems.count
            if extraCount > 0 {
                let total = extraCount + 1
                return CoreL10n.string("\(primary.actionSummary) · 等 \(total) 步")
            }
            return primary.actionSummary
        }
        guard let firstAction = actionItems.first else { return nil }
        if actionItems.count == 1 { return firstAction.label }
        let total = actionItems.count
        return CoreL10n.string("\(firstAction.label) · 等 \(total) 步")
    }

    /// Expanded rows suitable for lightweight trace views (e.g. `ActionTraceGroupView`).
    public var displaySteps: [ActionTraceItem] {
        specialistDispatches.map(ActionTraceItem.init(from:)) + actionItems
    }
}
