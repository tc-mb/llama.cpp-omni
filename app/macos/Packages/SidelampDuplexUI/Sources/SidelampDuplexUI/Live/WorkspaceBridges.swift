import Foundation
import SidelampDesign
import SidelampDuplexCore

public enum WorkspaceAttachmentSource: Sendable {
    case image(Data, filename: String)
    case file(URL)
}

/// Archive/load/PDF actions are scoped to the supplied ordinary conversation ID. Temporary
/// images use only `prepareTemporaryImage` (no writes) and the Core vault, never the archive callbacks.
/// Supply `archive` and `removeArchivedAsset` together so interrupted attachment operations can be reclaimed.
public struct WorkspaceMediaBridge {
    public typealias LoadAsset = @MainActor (UUID, MediaAssetRef) async throws -> Data?
    public var loadThumbnail: LoadAsset?
    public var loadOriginal: LoadAsset?
    public var archive: (@MainActor (UUID, WorkspaceAttachmentSource) async throws -> MediaAssetRef)?
    public var prepareTemporaryImage: (@MainActor (WorkspaceAttachmentSource) async throws -> (asset: MediaAssetRef, data: Data))?
    public var removeArchivedAsset: (@MainActor (UUID, MediaAssetRef) async throws -> Void)?
    public var openPDF: (@MainActor (UUID, MediaAssetRef) throws -> Void)?
    /// Validate/encode clipboard image bytes as a bounded in-memory JPEG for live input, with no side effects.
    public var prepareLiveJPEG: (@MainActor (Data) async throws -> Data)?
    /// The host owns archival and delivery to this exact conversation and live session.
    public var sendLiveFrame: (@MainActor (Data, WorkspaceAttachmentSource, String?, UUID, UUID) async throws -> Void)?
    public var allowsExport: Bool
    /// The host supplies both Finder callbacks; eligibility must not create a workspace.
    public var hasWorkspace: (@MainActor (UUID) -> Bool)?
    public var revealWorkspace: (@MainActor (UUID) throws -> Void)?

    public init(loadThumbnail: LoadAsset? = nil, loadOriginal: LoadAsset? = nil,
                archive: (@MainActor (UUID, WorkspaceAttachmentSource) async throws -> MediaAssetRef)? = nil,
                prepareTemporaryImage: (@MainActor (WorkspaceAttachmentSource) async throws -> (asset: MediaAssetRef, data: Data))? = nil,
                removeArchivedAsset: (@MainActor (UUID, MediaAssetRef) async throws -> Void)? = nil,
                openPDF: (@MainActor (UUID, MediaAssetRef) throws -> Void)? = nil,
                prepareLiveJPEG: (@MainActor (Data) async throws -> Data)? = nil,
                sendLiveFrame: (@MainActor (Data, WorkspaceAttachmentSource, String?, UUID, UUID) async throws -> Void)? = nil,
                allowsExport: Bool = true,
                hasWorkspace: (@MainActor (UUID) -> Bool)? = nil, revealWorkspace: (@MainActor (UUID) throws -> Void)? = nil) {
        self.loadThumbnail = loadThumbnail
        self.loadOriginal = loadOriginal
        self.archive = archive
        self.prepareTemporaryImage = prepareTemporaryImage
        self.removeArchivedAsset = removeArchivedAsset
        self.openPDF = openPDF
        self.prepareLiveJPEG = prepareLiveJPEG
        self.sendLiveFrame = sendLiveFrame
        self.allowsExport = allowsExport
        self.hasWorkspace = hasWorkspace
        self.revealWorkspace = revealWorkspace
    }
}

/// The host owns playback progress and writes transcription state/results back into Core.
public struct WorkspaceReplayBridge {
    public var toggleReplay: (@MainActor (DualTrackRecordingRef) -> Void)?
    public var seekReplay: (@MainActor (DualTrackRecordingRef, Double, Bool?) -> Void)?
    public var stopReplay: (@MainActor () -> Void)?
    public var waveformSamples: (@MainActor (DualTrackRecordingRef) async -> [WaveBarSample])?
    public var transcribeRecording: (@MainActor (UUID, DualTrackRecordingRef) -> Void)?

    public init(toggleReplay: (@MainActor (DualTrackRecordingRef) -> Void)? = nil,
                seekReplay: (@MainActor (DualTrackRecordingRef, Double, Bool?) -> Void)? = nil,
                stopReplay: (@MainActor () -> Void)? = nil,
                waveformSamples: (@MainActor (DualTrackRecordingRef) async -> [WaveBarSample])? = nil,
                transcribeRecording: (@MainActor (UUID, DualTrackRecordingRef) -> Void)? = nil) {
        self.toggleReplay = toggleReplay
        self.seekReplay = seekReplay
        self.stopReplay = stopReplay
        self.waveformSamples = waveformSamples
        self.transcribeRecording = transcribeRecording
    }
}

struct WorkspaceScope: Hashable {
    let conversationID: UUID
    let isTemporary: Bool

    @MainActor init(_ store: DuplexSessionStore) {
        conversationID = store.activeConversationID
        isTemporary = store.isTemporary
    }
}

/// Optional live-session pin for `WorkspaceMediaAccess` (kept separate from `WorkspaceScope` so
/// `.id(scope)` does not recreate the composer or scroll view when starting/ending a live session).
enum WorkspaceLiveSessionBinding: Hashable {
    case any
    case exact(UUID?)

    @MainActor func matches(_ store: DuplexSessionStore) -> Bool {
        switch self {
        case .any: true
        case .exact(let sessionID): store.activeLiveSessionUUID == sessionID
        }
    }
}

@MainActor
struct WorkspaceMediaAccess {
    let bridge: WorkspaceMediaBridge
    let store: DuplexSessionStore
    let scope: WorkspaceScope
    let liveSessionBinding: WorkspaceLiveSessionBinding

    init(
        bridge: WorkspaceMediaBridge,
        store: DuplexSessionStore,
        scope: WorkspaceScope,
        liveSessionBinding: WorkspaceLiveSessionBinding = .any
    ) {
        self.bridge = bridge
        self.store = store
        self.scope = scope
        self.liveSessionBinding = liveSessionBinding
    }

    var isSameConversation: Bool { WorkspaceScope(store) == scope }
    var isCurrent: Bool { isSameConversation && liveSessionBinding.matches(store) }
    var canArchive: Bool { !scope.isTemporary && bridge.archive != nil && bridge.removeArchivedAsset != nil }

    func bound(toLiveSession sessionID: UUID?) -> WorkspaceMediaAccess {
        WorkspaceMediaAccess(bridge: bridge, store: store, scope: scope, liveSessionBinding: .exact(sessionID))
    }

    func load(_ asset: MediaAssetRef, thumbnail: Bool) async throws -> Data? {
        guard isCurrent else { throw CancellationError() }
        if scope.isTemporary { return store.temporaryMedia[asset.id] }
        let bytes: Data?
        if thumbnail, let load = bridge.loadThumbnail {
            bytes = try await load(scope.conversationID, asset)
        } else if thumbnail {
            // Do not decode full local files just to draw cells when a thumbnail is unavailable.
            bytes = nil
        } else {
            bytes = try await bridge.loadOriginal?(scope.conversationID, asset)
        }
        try Task.checkCancellation()
        guard isCurrent else { throw CancellationError() }
        return bytes
    }

    func remove(_ asset: MediaAssetRef) async throws {
        if scope.isTemporary {
            // Check conversation scope (not live session) so ending a session never leaks staged temp bytes.
            if isSameConversation { store.temporaryMedia[asset.id] = nil }
        } else {
            try await bridge.removeArchivedAsset?(scope.conversationID, asset)
        }
    }

    func discardIfStale(_ asset: MediaAssetRef) async throws {
        guard Task.isCancelled || !isCurrent else { return }
        try await remove(asset)
        throw CancellationError()
    }
}

func workspaceClock(_ seconds: Double) -> String {
    let value = max(0, Int(exactly: seconds.rounded(.down)) ?? 0)
    return String(format: "%02d:%02d", value / 60, value % 60)
}
