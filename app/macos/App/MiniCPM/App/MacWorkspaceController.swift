import AppKit
import Foundation
import SidelampDesign
import SidelampDuplexCore
import SidelampDuplexUI
import SidelampMacMedia
import Observation
import OSLog

/// App-owned resources shared by the main window, Settings, MenuBar, and companion HUD.
@MainActor
@Observable
final class MacWorkspaceController {
    private struct LiveTarget: Equatable {
        let conversationID: UUID
        let sessionID: UUID
        let isTemporary: Bool
    }

    private struct TranscriptionKey: Hashable {
        let conversationID: UUID
        let sessionID: UUID
    }

    private static let traceLogger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "dev.icebluesakura.sidelamp.macos",
        category: "MacWorkspaceController"
    )
    private let store: DuplexSessionStore
    let audioHost: MacAudioHost
    var diagnosticTraceEnabled: Bool
    /// `true` when the active/saved O5 directory exposes a valid 5-step Token2Wav prompt cache (`.gguf` or `.tar.gz`, `#76`).
    private(set) var isFiveStepToken2WavAvailable: Bool = false
    /// `true` when the active/saved O5 directory exposes a valid 10-step Token2Wav prompt cache.
    private(set) var isTenStepToken2WavAvailable: Bool = true
    @ObservationIgnored var hasPersonaOverrideProvider: (@MainActor () -> Bool)?
    @ObservationIgnored var preferredCameraDeviceIDProvider: (@MainActor () -> String?)?
    @ObservationIgnored private var visionTask: Task<Void, Never>?
    private(set) var sharedSourceName: String?
    var actionError: String?
    @ObservationIgnored var checkToken2WavAvailability: (@MainActor () -> O5Token2WavAvailability)?
    @ObservationIgnored private let traceRecorder = DuplexTraceRecorder()
    private let player: DualTrackAudioPlayer?
    private let archiver: ConversationMediaArchiver?
    private let transcriber: OfflineSpeechTranscriber?
    @ObservationIgnored private var transcriptions: [TranscriptionKey: (token: UUID, task: Task<Void, Never>)] = [:]

    init(
        store: DuplexSessionStore,
        audioHost: MacAudioHost,
        diagnosticTraceEnabled: Bool = false
    ) {
        self.store = store
        self.audioHost = audioHost
        self.diagnosticTraceEnabled = diagnosticTraceEnabled
        if let conversations = store.conversation.persistence.directory {
            let recordings = MacDesktopActions.recordingsDirectory()
            player = DualTrackAudioPlayer(recordingsDirectory: recordings, conversationsDirectory: conversations)
            archiver = ConversationMediaArchiver(conversationsDirectory: conversations)
            transcriber = OfflineSpeechTranscriber(recordingsDirectory: recordings, conversationsDirectory: conversations)
        } else {
            player = nil
            archiver = nil
            transcriber = nil
        }
        store.onWillStartLiveSession = { [weak self] in self?.stopReplay() }
        store.onToolChannelDisabled = { [weak audioHost] channel in
            if channel == .screen { audioHost?.cancelScreenCapture() }
        }
        store.onVisionStopped = { [weak self] in
            self?.visionTask?.cancel()
            self?.sharedSourceName = nil
        }
        store.conversation.onWillChangeActiveConversation = { [weak self] in
            self?.stopReplay()
        }
        store.conversation.onDidDeleteConversation = { [weak self] id in
            self?.cancelTranscriptions(for: id)
        }
        audioHost.hasUnconfirmedPlaybackProvider = { [weak store] in
            store?.hasUnconfirmedPlayback ?? false
        }
        audioHost.canCaptureScreen = { [weak store] in
            guard let store else { return false }
            return !store.live.isTerminating
                && !store.isScreenLocked && !store.isAppLocked
                && !store.isToolExecutionLockedOrHardPaused
                && store.currentPressure != .critical
                && store.isToolChannelUserEnabled(.screen)
        }
        audioHost.onWillHandleSecurityBoundary = { [weak self] reason in
            if reason == .screenLocked || reason == .appLocked || reason == .sessionPaused
                || reason == .sessionStopped || reason == .audioContention {
                self?.suppressDiagnosticsImmediatelyForSecurityBoundary()
            }
        }
        if store.conversation.persistence.directory != nil {
            store.onDiagnosticEvent = { [weak self] event in
                self?.handleDiagnosticEvent(event)
            }
            store.onDiagnosticAudioPayload = { [weak self] channel, sessionID, epoch, unitSeq, accepted, data in
                self?.handleDiagnosticAudio(channel: channel, sessionID: sessionID, epoch: epoch,
                                            unitSeq: unitSeq, accepted: accepted, data: data)
            }
            audioHost.onRenderedAudioChunk = { [weak self] data in
                self?.handleRenderedAudio(data)
            }
            store.onListenProbScaleChangedMidCall = { [weak self] in
                self?.traceRecorder.markListenProbScaleChangedMidCall()
            }
        }
        syncAudioRetention(store.audioRetention)
    }

    /// Synchronously suppresses new diagnostic PCM enqueue without blocking on the disk writer queue.
    /// Must run before hardware capture/playback are paused or flushed at lock/security boundaries.
    func suppressDiagnosticsImmediatelyForSecurityBoundary() {
        audioHost.cancelScreenCapture()
        store.cancelToolsAndCameraBorrow()
        traceRecorder.setLockedSuppressed(true, flush: false)
    }

    /// Flushes previously queued diagnostic writes after hardware capture/playback have been stopped/flushed.
    func flushDiagnosticsAfterSecurityBoundary() {
        traceRecorder.flush()
    }

    func syncLockStateForDiagnostics() {
        if store.isScreenLocked || store.isAppLocked {
            audioHost.cancelScreenCapture()
            store.cancelToolsAndCameraBorrow()
            traceRecorder.setLockedSuppressed(true, flush: false)
            traceRecorder.flush()
        }
    }

    func flushDiagnosticsForTermination() {
        audioHost.cancelScreenCapture()
        store.beginTermination()
        traceRecorder.flushAndClose(clean: false)
    }

    /// Refreshes Token2Wav 5-step and 10-step availability from the currently loaded or saved O5 directory without mutating disk.
    func refreshFiveStepToken2WavAvailability() {
        let availability = checkToken2WavAvailability?()
            ?? O5Token2WavAvailability(fiveStep: false, tenStep: true, directPromptCacheSteps: nil)
        isFiveStepToken2WavAvailable = availability.fiveStep
        isTenStepToken2WavAvailable = availability.tenStep
    }

    /// Reload with the current preferences without interrupting live sessions or generation.
    func reloadResidentO5() async throws {
        guard !store.isLiveNonEnded, !store.isGeneratingTurn else {
            throw StoreActionRejection.liveSessionBlocksGlobalSwitch
        }
        guard let router = store.runtime as? DualEngineRuntimeRouter else {
            throw StoreActionRejection.invalidState
        }
        let baseRequest: BundleLoadRequest
        if let loaded = router.omni.loadedRequest {
            _ = loaded.directoryURL.startAccessingSecurityScopedResource()
            baseRequest = loaded
        } else if let resolved = router.omniBundleRequestProvider?() {
            baseRequest = resolved
        } else {
            throw StoreActionRejection.invalidState
        }
        let request = BundleLoadRequest(
            directoryURL: baseRequest.directoryURL,
            modelFilename: baseRequest.modelFilename,
            params: store.params,
            enableVision: baseRequest.enableVision
        )
        defer { refreshFiveStepToken2WavAvailability() }
        if store.selectedModel.family == .omniDuplex {
            do {
                try await store.loadModel(request)
            } catch {
                if error is StoreActionRejection {
                    request.directoryURL.stopAccessingSecurityScopedResource()
                }
                throw error
            }
        } else {
            try await router.reloadResidentOmniPreservingActive(request)
        }
    }

    func shareVision(screen: SharedScreen?, sampling: VisionSampling) {
        guard store.canShareVision else { return }
        let channel: LiveVisionChannel = screen == nil ? .camera : .screen
        let previous = visionTask
        store.stopVisionSharing()
        do { try store.setVisionChannel(channel) } catch {
            actionError = error.localizedDescription
            return
        }
        let preferred = preferredCameraDeviceIDProvider?()
        let device = preferred?.isEmpty == false ? preferred : store.selectedCameraDeviceID
        sharedSourceName = screen?.label ?? AppLS("摄像头")
        visionTask = Task { [weak self, store, audioHost] in
            await previous?.value
            guard !Task.isCancelled else { return }
            defer { if !Task.isCancelled { store.stopVisionSharing() } }
            guard store.canShareVision else { return }
            let deliver: @MainActor (Data) -> Void = { store.updateVisionFrame($0, from: channel) }
            do {
                if let screen {
                    try await audioHost.shareScreen(screen, sampling: sampling, deliver: deliver)
                } else {
                    try await audioHost.shareCamera(deviceID: device, sampling: sampling, deliver: deliver)
                }
            } catch {
                guard !Task.isCancelled else { return }
                self?.actionError = error is CancellationError ? AppLS("画面采集中断，请重新开启共享。") : error.localizedDescription
            }
        }
    }

    /// Captures a one-shot camera frame using `DuplexSessionStore`'s tokenized `CameraBorrowLease`
    /// without permanently mutating `presenceDesired` (`CameraBorrowSafe`).
    func captureCameraFrameWithBorrow() async throws -> Data {
        guard !store.isAppLocked, !store.isScreenLocked else { throw StoreActionRejection.appLocked }
        guard let lease = store.acquireCameraBorrow(requireActiveSession: store.isLiveNonEnded) else {
            throw StoreActionRejection.invalidState
        }
        defer { store.releaseCameraBorrow(lease) }
        guard store.beginCameraStill(with: lease) else {
            throw CancellationError()
        }
        let preferred = preferredCameraDeviceIDProvider?()
        let deviceID = (preferred?.isEmpty == false) ? preferred : store.selectedCameraDeviceID
        let jpeg = try await audioHost.captureCameraJPEG(
            deviceID: deviceID,
            requireActiveSession: false,
            allowPermissionPrompt: true,
            shouldContinue: { [weak store] in
                guard let store else { return false }
                return store.isCameraBorrowValid(lease) && !store.isAppLocked && !store.isScreenLocked
            }
        )
        guard store.isCameraBorrowValid(lease) else {
            throw CancellationError()
        }
        return jpeg
    }

    private func handleDiagnosticEvent(_ event: DuplexDiagnosticEvent) {
        if store.isScreenLocked || store.isAppLocked {
            traceRecorder.setLockedSuppressed(true, flush: false)
        }
        switch event.kind {
        case .sessionStarted(let isTemporary, let isAmbient):
            let allowed = DuplexTraceCapturePolicy.shouldRecordSession(
                policyEnabled: diagnosticTraceEnabled,
                hasPersistenceDirectory: store.conversation.persistence.directory != nil,
                isPreviewScenario: false,
                isTemporary: isTemporary,
                isAmbient: isAmbient,
                isScreenLocked: store.isScreenLocked,
                isAppLocked: store.isAppLocked
            )
            if allowed, let conversationID = store.liveConversationID, let sessionID = store.activeLiveSessionUUID {
                let modelName: String? = if case .loaded(let name, _) = store.bundleState { name } else { nil }
                let config = DuplexTraceSessionConfiguration(
                    sessionID: sessionID,
                    conversationID: conversationID,
                    provenance: event.provenance,
                    executor: store.engineRuntime.omni?.executor,
                    modelFilename: modelName,
                    listenProbScale: store.params.listenProbScale,
                    hasCustomSystemPrompt: store.activeLiveSessionHasCustomPrompt,
                    hasPersonaOverride: hasPersonaOverrideProvider?() ?? false,
                    retention: DuplexTraceTrackRetention(audioRetention: store.audioRetention),
                    note: "model-24k.pcm reflects AVAudioSourceNode callback output (including idle silence), not physical DAC output."
                )
                do {
                    _ = try traceRecorder.beginInWorkspace(
                        persistence: store.conversation.persistence,
                        conversationID: conversationID,
                        configuration: config
                    )
                } catch {
                    let nsError = error as NSError
                    Self.traceLogger.warning("Failed to open diagnostic trace bundle (domain=\(nsError.domain, privacy: .public), code=\(nsError.code, privacy: .public)): \(error.localizedDescription, privacy: .private)")
                }
            }
            traceRecorder.record(event: event)
        case .sessionReady:
            // Sync effective retention right when DuplexSessionStore opens formal DualTrackRecorder,
            // so toggles made during `.connecting` (even directly on `store.audioRetention`) stay aligned.
            if traceRecorder.hasActiveSession {
                traceRecorder.updateRetention(effectiveDiagnosticRetention())
            }
            traceRecorder.record(event: event)
        case .sessionResumed:
            if !store.isScreenLocked, !store.isAppLocked {
                traceRecorder.setLockedSuppressed(false)
            }
            if traceRecorder.hasActiveSession {
                traceRecorder.updateRetention(effectiveDiagnosticRetention())
            }
            traceRecorder.record(event: event)
        case .appIntervention(.pause(.screenLocked)):
            traceRecorder.setLockedSuppressed(true, flush: false)
            traceRecorder.record(event: event)
        case .suspended(_, true):
            // .appIntervention precedes graph.stop(); only wait for disk after stopping capture.
            traceRecorder.record(event: event)
            traceRecorder.flush()
        case .sessionEnded:
            traceRecorder.record(event: event)
            let linked = store.activeLiveSessionUUID.flatMap { id in
                store.conversation.retainedRecordings.contains(where: { $0.liveSessionID == id }) ? id : nil
            }
            traceRecorder.flushAndClose(clean: true, linkedRecordingSessionID: linked)
        default:
            traceRecorder.record(event: event)
        }
    }

    private func effectiveDiagnosticRetention() -> DuplexTraceTrackRetention {
        if store.liveSessionIsTemporary {
            return DuplexTraceTrackRetention(userInput: false, generated: false, rendered: false)
        }
        return DuplexTraceTrackRetention(audioRetention: store.audioRetention)
    }

    private func handleDiagnosticAudio(
        channel: DiagnosticAudioChannel,
        sessionID: String?,
        epoch: UInt64,
        unitSeq: UInt64?,
        accepted: Bool,
        data: Data
    ) {
        guard traceRecorder.hasActiveSession else { return }
        if let activeID = traceRecorder.activeSessionID?.uuidString, let sessionID, sessionID != activeID { return }
        traceRecorder.updateRetention(effectiveDiagnosticRetention())
        if store.isScreenLocked || store.isAppLocked {
            traceRecorder.setLockedSuppressed(true, flush: false)
        }
        traceRecorder.recordAudio(data, channel: channel, sessionID: sessionID, epoch: epoch, unitSeq: unitSeq, accepted: accepted)
    }

    private func handleRenderedAudio(_ data: Data) {
        guard traceRecorder.hasActiveSession else { return }
        traceRecorder.updateRetention(effectiveDiagnosticRetention())
        if store.isScreenLocked || store.isAppLocked {
            traceRecorder.setLockedSuppressed(true, flush: false)
        }
        traceRecorder.recordAudio(
            data,
            channel: .rendered24k,
            sessionID: traceRecorder.activeSessionID?.uuidString,
            epoch: store.currentEpoch,
            unitSeq: nil,
            accepted: true
        )
    }

    var progress: RecordingPlaybackProgress? { player?.currentProgress }

    /// Synchronizes 3-track focused-call audio retention settings to both `DuplexSessionStore` and `MacAudioHost`.
    func syncAudioRetention(_ policy: AudioRetentionPolicy) {
        if store.audioRetention != policy {
            store.audioRetention = policy
        }
        audioHost.trackRetentionPolicy = MacAudioHostAdapter.mapRetention(policy)
        if traceRecorder.hasActiveSession {
            traceRecorder.updateRetention(effectiveDiagnosticRetention())
        }
    }

    /// Synchronizes meeting/call audio contention auto-yield policy to `MacAudioHost`.
    func syncAutoYieldOnContention(_ enabled: Bool) {
        audioHost.autoYieldAmbientOnContention = enabled
        if !enabled && store.isYieldedForAudioContention {
            store.handleAudioContentionChanged(active: false, sourceName: nil)
        }
    }

    /// Unified 3-tier presence mode transition handler shared by MenuBar, Settings, and Companion HUD:
    /// - Cleanly ends an active `.ambientListening` live session when stepping out of `.continuousAmbient`.
    /// - Resumes `MacAudioHost` after contention yield when explicitly returning to `.continuousAmbient`.
    /// - Starts ambient listening under the same retention policy as calls.
    /// - Refuses to turn on while `continuousListeningBlock` says why (no voice model, a running call, locks…), so no
    ///   surface shows 持续倾听 on while nothing listens; a typed exchange is not a call and is ended first.
    func selectPresenceMode(_ mode: PresenceMode, companion: MacCompanionPanelController? = nil) {
        if mode != .continuousAmbient, store.isLiveNonEnded, store.liveSessionKind == .ambientListening {
            Task {
                await store.endLiveSession()
                store.setPresenceMode(mode)
                companion?.noteExplicitPresenceModeChange(mode)
            }
            return
        }
        if mode == .continuousAmbient, store.presenceMode != .continuousAmbient {
            guard store.continuousListeningBlock == nil else { return }
            if store.isLiveNonEnded, !store.isVoiceSession {
                Task {
                    await store.endLiveSession()
                    if !store.isLiveNonEnded { selectPresenceMode(mode, companion: companion) }
                }
                return
            }
        }
        store.setPresenceMode(mode)
        companion?.noteExplicitPresenceModeChange(mode)
        if mode == .continuousAmbient {
            if audioHost.isYieldedForContention {
                _ = try? audioHost.resumeAfterContention()
            }
            if store.isModelLoaded,
               !store.isLiveNonEnded,
               !store.isGeneratingTurn,
               store.capabilities.allows(.liveVoice) {
                Task {
                    guard store.presenceMode == .continuousAmbient else { return }
                    do { try await store.startAmbientListeningSession() }
                    catch {
                        store.setPresenceMode(.standby)
                        actionError = error.localizedDescription
                    }
                }
            }
        }
    }

    /// 1-click return to `.continuousAmbient` after an operational step-down or contention yield,
    /// resuming `MacAudioHost`'s hardware capture graph if it had yielded for audio contention.
    func confirmReturnToContinuousAmbient() throws {
        try store.confirmReturnToContinuousAmbient()
        if audioHost.isYieldedForContention {
            _ = try audioHost.resumeAfterContention()
        }
    }
    /// Reads original image attachment bytes strictly in memory for turn-based Vision/OCR specialists.
    /// Honors `supportsDocumentAttachments == false` by returning `nil` for non-image assets.
    func loadAttachmentImageData(_ asset: MediaAssetRef) -> Data? {
        guard asset.kind == .image else { return nil }
        if let tempData = store.temporaryMedia[asset.id] {
            return tempData
        }
        guard !store.isTemporary, let archiver else { return nil }
        return try? archiver.readMediaData(asset, conversationID: store.activeConversationID)
    }

    var mediaBridge: WorkspaceMediaBridge {
        WorkspaceMediaBridge(loadThumbnail: { id, asset in try self.loadMedia(asset, for: id, thumbnail: true) },
                             loadOriginal: { id, asset in try self.loadMedia(asset, for: id, thumbnail: false) },
                             archive: archiveDraft, prepareTemporaryImage: Self.prepareInMemory,
                             removeArchivedAsset: { id, asset in try self.removeMedia(asset, for: id) },
                             openPDF: openPDF, prepareLiveJPEG: MacDesktopActions.prepareLiveJPEG,
                             sendLiveFrame: { jpeg, source, note, id, session in
                                 guard let target = self.liveTarget, target.conversationID == id, target.sessionID == session else {
                                     throw CancellationError()
                                 }
                                 let cleanNote = note?.trimmingCharacters(in: .whitespacesAndNewlines)
                                 let isPureImage = cleanNote == nil || cleanNote?.isEmpty == true
                                 let advanceMuted: Bool? = (self.store.live.usesPushToListen && !self.store.micOn && isPureImage) ? true : nil
                                 try await self.sendFrame(jpeg, source: source, note: note, to: target, advanceMutedVisionFrame: advanceMuted)
                             }, allowsExport: true, hasWorkspace: hasWorkspace, revealWorkspace: revealWorkspace)
    }

    func replayBridge(report: @escaping @MainActor (String) -> Void) -> WorkspaceReplayBridge {
        WorkspaceReplayBridge(toggleReplay: { ref in
            self.runReplay(ref, report: report) {
                try self.player?.togglePlayPause(ref)
            }
        }, seekReplay: { ref, seconds, play in
            self.runReplay(ref, report: report) {
                try self.player?.seek(to: seconds, for: ref, startPlaying: play)
            }
        }, stopReplay: stopReplay, waveformSamples: waveformSamples, transcribeRecording: startTranscription)
    }

    func stopReplay() {
        player?.stop()
    }

    private func runReplay(_ ref: DualTrackRecordingRef, report: (String) -> Void, action: () throws -> Void) {
        guard !store.isLiveNonEnded, !store.isTemporary, store.recordings.contains(where: { $0.id == ref.id }) else { return }
        do { try action() } catch { report(error.localizedDescription) }
    }

    private func waveformSamples(for ref: DualTrackRecordingRef) async -> [WaveBarSample] {
        let peaks: [WaveLevelSample]
        if let cached = ref.waveformPeaks, !cached.isEmpty { peaks = cached }
        else { peaks = await player?.loadWaveformSamples(for: ref) ?? [] }
        return peaks.map { WaveBarSample(you: $0.you, model: $0.model, overlap: $0.overlap, frameTick: $0.frameTick) }
    }

    private func loadMedia(_ asset: MediaAssetRef, for id: UUID, thumbnail: Bool) throws -> Data? {
        guard store.activeConversationID == id, !store.isTemporary else { throw CancellationError() }
        guard let archiver else { return nil }
        return thumbnail ? try archiver.readThumbnailData(asset, conversationID: id) : try archiver.readMediaData(asset, conversationID: id)
    }

    private func archiveDraft(conversationID: UUID, source: WorkspaceAttachmentSource) throws -> MediaAssetRef {
        guard store.activeConversationID == conversationID, !store.isTemporary,
              !store.isLiveNonEnded || (store.lifecycle == .connecting && store.liveConversationID == conversationID)
        else { throw CancellationError() }
        return try archive(conversationID: conversationID, source: source)
    }

    private func archive(conversationID: UUID, source: WorkspaceAttachmentSource) throws -> MediaAssetRef {
        guard let archiver else { throw WorkspaceError.mediaUnavailable }
        switch source {
        case .image(let bytes, let name): return try archiver.archiveImage(bytes, originalFilename: name, conversationID: conversationID)
        case .file(let url): return try archiver.archiveFile(at: url, conversationID: conversationID)
        }
    }

    private func removeMedia(_ asset: MediaAssetRef, for id: UUID) throws {
        try archiver?.removeArchivedAsset(asset, conversationID: id)
    }

    @concurrent
    private static func prepareInMemory(_ source: WorkspaceAttachmentSource) async throws -> (asset: MediaAssetRef, data: Data) {
        try Task.checkCancellation()
        return try inMemoryMedia(source)
    }

    private nonisolated static func inMemoryMedia(_ source: WorkspaceAttachmentSource) throws -> (asset: MediaAssetRef, data: Data) {
        switch source {
        case .image(let bytes, let name): return try ConversationMediaArchiver.prepareTemporaryImage(bytes, originalFilename: name)
        case .file(let url): return try ConversationMediaArchiver.prepareInMemoryAttachment(at: url)
        }
    }

    private func openPDF(_ id: UUID, _ asset: MediaAssetRef) throws {
        guard asset.kind == .document, store.activeConversationID == id, !store.isTemporary, let archiver else {
            throw WorkspaceError.mediaUnavailable
        }
        let url = try archiver.mediaFileURL(asset, conversationID: id)
        guard NSWorkspace.shared.open(url) else { throw WorkspaceError.openFailed }
    }

    private func workspaceURL(_ id: UUID) -> URL? {
        guard store.allConversations.contains(where: { $0.id == id }),
              let url = store.conversation.persistence.workspaceDirectory(for: id),
              (try? FileManager.default.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType) == .typeDirectory else { return nil }
        return url
    }

    private func hasWorkspace(_ id: UUID) -> Bool { workspaceURL(id) != nil }

    private func revealWorkspace(_ id: UUID) throws {
        guard let url = workspaceURL(id), NSWorkspace.shared.open(url) else { throw WorkspaceError.openFailed }
    }

    private var liveTarget: LiveTarget? {
        guard store.lifecycle == .active, let id = store.liveConversationID, let session = store.activeLiveSessionUUID else { return nil }
        return LiveTarget(conversationID: id, sessionID: session, isTemporary: store.liveSessionIsTemporary)
    }

    /// Continuous sharing actions used by the main window's 「+」 menu and the companion HUD alike.
    func continuousVisionSharing(sampling: @escaping @MainActor () -> VisionSampling,
                                 report: @escaping @MainActor (String) -> Void) -> ContinuousVisionSharing {
        #if DEBUG
        if store.runtime is PreviewRuntime {
            return ContinuousVisionSharing(shareCamera: {}, chooseScreen: {}, sourceName: { nil })
        }
        #endif
        return ContinuousVisionSharing(
            shareCamera: { [weak self] in self?.shareVision(screen: nil, sampling: sampling()) },
            chooseScreen: { [weak self] in
                Task { @MainActor [weak self] in
                    do {
                        guard let screen = try await SharedScreen.pickWithSystemPicker() else { return }
                        self?.shareVision(screen: screen, sampling: sampling())
                    } catch {
                        report(error.localizedDescription)
                    }
                }
            },
            sourceName: { [weak self] in self?.sharedSourceName }
        )
    }


    private func sendFrame(
        _ jpeg: Data,
        source: WorkspaceAttachmentSource,
        note: String?,
        to target: LiveTarget,
        advanceMutedVisionFrame: Bool? = nil
    ) async throws {
        try Task.checkCancellation()
        guard liveTarget == target else { throw CancellationError() }
        let asset: MediaAssetRef
        if target.isTemporary {
            let prepared = try await Self.prepareInMemory(source)
            try Task.checkCancellation()
            guard liveTarget == target else { throw CancellationError() }
            asset = prepared.asset
            store.temporaryMedia[asset.id] = prepared.data
        } else {
            guard target.conversationID == store.ambientStreamID || hasWorkspace(target.conversationID) else {
                throw WorkspaceError.mediaUnavailable
            }
            asset = try archive(conversationID: target.conversationID, source: source)
        }
        do {
            try await store.sendHDVisionFrame(
                jpeg,
                note: note,
                snapshotAsset: asset,
                advanceMutedVisionFrame: advanceMutedVisionFrame
            )
        } catch {
            if !store.conversation.containsLiveSnapshot(conversationID: target.conversationID, assetID: asset.id) {
                if target.isTemporary { store.temporaryMedia[asset.id] = nil }
                else { try removeMedia(asset, for: target.conversationID) }
            }
            throw error
        }
    }

    // MARK: - Background transcription and deletion

    private func startTranscription(conversationID: UUID, ref: DualTrackRecordingRef) {
        let key = TranscriptionKey(conversationID: conversationID, sessionID: ref.liveSessionID)
        guard !store.isLiveNonEnded, !store.isTemporary, store.activeConversationID == conversationID,
              store.recordings.contains(where: { $0.liveSessionID == key.sessionID }), transcriptions[key] == nil else { return }
        let token = UUID()
        store.setTranscriptionState(conversationID: conversationID, sessionID: key.sessionID, state: .transcribing)
        let task = Task { [weak self, transcriber] in
            let result: Result<[UserTranscriptSegment], any Error>
            do {
                if let transcriber {
                    result = .success(try await transcriber.transcribe(ref))
                } else { throw WorkspaceError.mediaUnavailable }
            } catch { result = .failure(error) }
            guard !Task.isCancelled else { return }
            self?.finishTranscription(key, token: token, result: result)
        }
        transcriptions[key] = (token, task)
    }

    private func finishTranscription(_ key: TranscriptionKey, token: UUID, result: Result<[UserTranscriptSegment], any Error>) {
        guard transcriptions[key]?.token == token else { return }
        transcriptions.removeValue(forKey: key)
        guard store.allConversations.contains(where: { $0.id == key.conversationID }) else { return }
        switch result {
        case .success(let segments) where segments.allSatisfy({ $0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }):
            store.setTranscriptionState(conversationID: key.conversationID, sessionID: key.sessionID,
                                        state: .unavailable(reason: AppLS("没有识别到清晰的语音，仍可回听录音。")))
        case .success(let segments):
            store.applyUserTranscription(conversationID: key.conversationID, sessionID: key.sessionID, segments: segments)
        case .failure(let error):
            store.setTranscriptionState(conversationID: key.conversationID, sessionID: key.sessionID,
                                        state: .unavailable(reason: error.localizedDescription))
        }
    }

    func reconcileActiveTranscriptionState() {
        let id = store.activeConversationID
        for ref in store.recordings where ref.transcriptionState == .transcribing {
            if transcriptions[.init(conversationID: id, sessionID: ref.liveSessionID)] == nil {
                store.setTranscriptionState(conversationID: id, sessionID: ref.liveSessionID, state: .idle)
            }
        }
    }

    private func cancelTranscriptions(for id: UUID, resetForUndo: Bool = false) {
        for key in transcriptions.keys.filter({ $0.conversationID == id }) {
            transcriptions.removeValue(forKey: key)?.task.cancel()
            if resetForUndo { store.setTranscriptionState(conversationID: id, sessionID: key.sessionID, state: .idle) }
        }
    }

    func deleteConversation(_ id: UUID, immediately: Bool = false) throws {
        guard store.liveConversationID != id else { throw StoreActionRejection.liveSessionBlocksGlobalSwitch }
        guard store.activeConversationID != id || !store.isGeneratingTurn else { throw StoreActionRejection.invalidState }
        if store.activeConversationID == id { stopReplay() }
        if immediately {
            try store.deleteConversationImmediately(id)
        } else {
            // Reset before Core snapshots the pending conversation; undo must not restore a dead spinner.
            cancelTranscriptions(for: id, resetForUndo: true)
            try store.deleteConversation(id)
        }
    }

    func clearAmbientStream() throws {
        if store.isViewingAmbientStream { stopReplay() }
        cancelTranscriptions(for: store.ambientStreamID)
        try store.clearAmbientStream()
    }

    func clearAllConversations(makeTemporary: Bool) throws {
        try store.clearAllConversations(makeTemporary: makeTemporary)
        for job in transcriptions.values { job.task.cancel() }
        transcriptions.removeAll()
        audioHost.clearAmbientBuffer()
        // I9: clear local custom reference voice cache as part of full privacy wipe (`A-H9`).
        if store.supportsReminders {
            store.reminders.clearAllRemindersSchedulingSystemCleanup()
        }
        let voiceDir = MacDesktopActions.voiceCacheDirectory()
        if FileManager.default.fileExists(atPath: voiceDir.path) {
            try? FileManager.default.removeItem(at: voiceDir)
        }
    }

    private enum WorkspaceError: LocalizedError {
        case mediaUnavailable, openFailed
        var errorDescription: String? {
            switch self {
            case .mediaUnavailable: AppLS("当前对话的附件无法读取。")
            case .openFailed: AppLS("无法打开此文件或工作区。")
            }
        }
    }
}
