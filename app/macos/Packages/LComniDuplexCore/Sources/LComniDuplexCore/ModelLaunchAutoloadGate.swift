/// A process-lifetime decision, not a setting. Reopening a window cannot start another load.
public struct ModelLaunchAutoloadGate: Sendable {
    private var evaluated = false

    public init() {}

    public mutating func claim(enabled: Bool, hasSavedDirectory: Bool,
                               bundleState: ModelBundleState) -> Bool {
        guard !evaluated else { return false }
        evaluated = true
        guard enabled, hasSavedDirectory, case .unloaded = bundleState else { return false }
        return true
    }
}
