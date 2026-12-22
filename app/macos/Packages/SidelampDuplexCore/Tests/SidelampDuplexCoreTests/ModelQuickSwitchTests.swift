import Testing
@testable import SidelampDuplexCore

@Suite("Model quick switch and startup loading")
struct ModelQuickSwitchTests {
    @Test func o5CacheFallbackDoesNotChangeExpertPlacementOrPreference() {
        let defaults = O5LoadOptions()
        #expect(defaults.expertSlots == 256)
        #expect(defaults.token2WavSteps == 5)
        #expect(O5LoadOptions(token2WavSteps: 0) == defaults)
        for mmap in [false, true] {
            let preferred = O5LoadOptions(useMmap: mmap)
            let ten = O5LoadOptions(token2WavSteps: 10, useMmap: mmap)
            #expect(preferred.expertSlots == (mmap ? 0 : 256))
            #expect(preferred.resolved(fiveStepAvailable: false) == ten)
            #expect(preferred.resolved(fiveStepAvailable: true) == preferred)
            #expect(ten.resolved(fiveStepAvailable: true) == ten)
        }
    }

    @Test func o5LoadDoesNotImplyLivePermissionsOrLegacyFeatures() {
        let model = ModelCatalog.omni5
        #expect(ModelCatalog.all.filter { $0.family == .omniDuplex } == [model])
        let available = CapabilityIntersection(model: model.capabilities, engine: [.localDirectoryImport],
                                               platformVerified: Set(RuntimeCapability.allCases))
        #expect(available.supportsLoading(model))
        #expect(available.effective == [.localDirectoryImport])
        #expect(model.capabilities.contains(.duplexTextInject))
        #expect(!model.capabilities.contains(.voiceCloning))
    }

    @Test func memoryRulerUsesEffectiveCapacityAndClampsThePhysicalScale() {
        let gib: UInt64 = 1 << 30
        let thirtyTwo = UnifiedMemoryEstimator.assess(profile: ModelCatalog.omni5, deviceMemoryBytes: 32 * gib)
        let sixteen = UnifiedMemoryEstimator.assess(profile: ModelCatalog.omni5, deviceMemoryBytes: 16 * gib)
        #expect(thirtyTwo.deviceMemoryBytes == 32 * gib)
        #expect(sixteen.deviceMemoryBytes == 16 * gib)
        #expect(abs(thirtyTwo.deviceFraction(for: thirtyTwo.safeBudgetBytes) - 0.70) < 0.000_001)
        #expect(abs(sixteen.deviceFraction(for: sixteen.safeBudgetBytes) - 0.65) < 0.000_001)
        #expect(sixteen.deviceFraction(for: 4 * gib) == 0.25)
        #expect(sixteen.deviceFraction(for: 40 * gib) == 1)
        let unavailable = UnifiedMemoryEstimator.assess(profile: ModelCatalog.omni5, deviceMemoryBytes: 0)
        #expect(unavailable.deviceFraction(for: gib) == 0)
    }

    @Test func budgetExplanationSeparatesContextFromFixedWeightsAndModelLimit() {
        let tight = UnifiedMemoryEstimator.assess(profile: ModelCatalog.text15B, nCtx: 4_096, deviceMemoryBytes: 16 << 30)
        #expect(tight.constraint == .lowHeadroom)
        let context = UnifiedMemoryEstimator.assess(profile: ModelCatalog.text15B, nCtx: 48_000, deviceMemoryBytes: 16 << 30)
        #expect(context.constraint == .contextExceedsBudget && context.estimatedTotalBytes > context.safeBudgetBytes)
        #expect(context.contextTokensWithinBudget > 0 && context.contextTokensWithinBudget < 48_000)
        let reduced = UnifiedMemoryEstimator.assess(profile: ModelCatalog.text15B, nCtx: context.contextTokensWithinBudget, deviceMemoryBytes: 16 << 30)
        #expect(reduced.estimatedTotalBytes <= reduced.safeBudgetBytes)
        let oneMore = UnifiedMemoryEstimator.assess(profile: ModelCatalog.text15B, nCtx: context.contextTokensWithinBudget + 1, deviceMemoryBytes: 16 << 30)
        #expect(oneMore.constraint == .contextExceedsBudget)

        let fixed = UnifiedMemoryEstimator.assess(profile: ModelCatalog.vision35B, nCtx: 1, deviceMemoryBytes: 16 << 30)
        #expect(fixed.constraint == .fixedMemoryExceedsBudget && fixed.contextTokensWithinBudget == 0)
        let limit = UnifiedMemoryEstimator.assess(profile: ModelCatalog.omni5, nCtx: 20_000, deviceMemoryBytes: 32 << 30)
        #expect(limit.constraint == .modelContextLimit(maxTokens: 16_384) && limit.contextTokensWithinBudget == 16_384)
    }

    @Test func eligibleLocalStartupCanOnlyClaimOneLoad() {
        var gate = ModelLaunchAutoloadGate()
        let first = gate.claim(enabled: true, hasSavedDirectory: true, bundleState: .unloaded)
        let reopened = gate.claim(enabled: true, hasSavedDirectory: true, bundleState: .unloaded)
        #expect(first && !reopened)
    }

    enum Blocker: CaseIterable { case disabled, missingDirectory, alreadyLoading, alreadyLoaded }

    @Test(arguments: Blocker.allCases)
    func ineligibleStartupDoesNotLoadOrRetryWhenReopening(_ blocker: Blocker) {
        var gate = ModelLaunchAutoloadGate()
        let state: ModelBundleState = switch blocker {
        case .alreadyLoaded: .loaded(modelName: "resident", helperFootprintBytes: nil)
        case .alreadyLoading: .loading(stage: "validating", progress: nil)
        default: .unloaded
        }
        let first = gate.claim(enabled: blocker != .disabled,
                               hasSavedDirectory: blocker != .missingDirectory, bundleState: state)
        let reopened = gate.claim(enabled: true, hasSavedDirectory: true, bundleState: .unloaded)
        #expect(!first && !reopened)
    }
}
