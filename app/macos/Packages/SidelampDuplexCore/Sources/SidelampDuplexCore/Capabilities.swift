import Foundation

/// Truthful privacy projection (Invariant I1).
public enum PrivacyStatement: Sendable, Equatable {
    case onDevice(capabilities: Set<RuntimeCapability>)
    case onDeviceBackedUp(capabilities: Set<RuntimeCapability>)
}

/// Product capabilities gated strictly by `model ∩ engine ∩ platformVerified`.
public enum RuntimeCapability: String, CaseIterable, Hashable, Codable, Sendable {
    case liveVoice
    case visionStillFrame
    case visionLiveStream
    case screenSharing
    case autoBargeIn
    case voiceCloning
    case duplexTextInject
    case turnBasedText
    case turnBasedVisionDocs
    case localDirectoryImport
    case resumableDownload
}

public struct CapabilityIntersection: Sendable, Equatable {
    public var model: Set<RuntimeCapability>
    public var engine: Set<RuntimeCapability>
    public var platformVerified: Set<RuntimeCapability>

    public init(
        model: Set<RuntimeCapability>,
        engine: Set<RuntimeCapability>,
        platformVerified: Set<RuntimeCapability>
    ) {
        self.model = model
        self.engine = engine
        self.platformVerified = platformVerified
    }

    public var effective: Set<RuntimeCapability> {
        model.intersection(engine).intersection(platformVerified)
    }

    public func allows(_ capability: RuntimeCapability) -> Bool {
        effective.contains(capability)
    }

    /// Catalog eligibility is independent of the selected model and of live capture authorization.
    public func supportsLoading(_ profile: ModelProfile) -> Bool {
        guard profile.availabilityNote == nil else { return false }
        let capability: RuntimeCapability = switch profile.family {
        case .omniDuplex: .localDirectoryImport
        case .textCode: .turnBasedText
        case .visionDocs, .ocrDocs: .turnBasedVisionDocs
        }
        return engine.contains(capability) && platformVerified.contains(capability)
    }
}
