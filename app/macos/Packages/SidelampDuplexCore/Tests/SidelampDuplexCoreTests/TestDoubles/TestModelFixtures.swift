import Foundation
@testable import SidelampDuplexCore

extension ModelCatalog {
    /// Generic test-only duplex profile for unit tests exercising full-capability runtime doubles
    /// without inflating `ModelCatalog.omni5`.
    static let testFullDuplex = ModelProfile(
        id: "test-omni-full",
        displayName: "Test Omni Full",
        shortName: "TestOmni",
        family: .omniDuplex,
        summary: "Test-only full-capability duplex profile.",
        parameterLabel: "Test",
        quantizationLabel: "Q4_K_M",
        estimatedWeightBytes: 4_000_000_000,
        estimatedVisionEncoderBytes: 1_000_000_000,
        contextLengthMax: 16_384,
        capabilities: Set(RuntimeCapability.allCases)
    )
}
