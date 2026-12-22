import AppKit
import CoreGraphics
import Foundation
import ImageIO
import SidelampDuplexCore
import SidelampMacMedia
import UniformTypeIdentifiers

enum MacDesktopActions {
    private enum ActionError: LocalizedError {
        case invalidImage

        var errorDescription: String? {
            switch self {
            case .invalidImage: AppLS("无法读取或转换这张图片。")
            }
        }
    }

    @MainActor
    static func chooseHDImageFrame() async throws -> (Data, String) {
        let url = try await chooseFile(title: AppLS("选取高清图片"), allowedContentTypes: [.png, .jpeg])
        defer { url.stopAccessingSecurityScopedResource() }
        try Task.checkCancellation()
        return (try await loadHDImage(url), url.lastPathComponent)
    }

    @concurrent
    private static func loadHDImage(_ url: URL) async throws -> Data {
        let (_, data) = try ConversationMediaArchiver.prepareInMemoryAttachment(at: url)
        return try await prepareLiveJPEG(data)
    }

    @concurrent
    static func prepareLiveJPEG(_ data: Data) async throws -> Data {
        try Task.checkCancellation()
        guard data.count <= 64 * 1024 * 1024, let source = CGImageSourceCreateWithData(data as CFData, nil),
              let type = CGImageSourceGetType(source), UTType(type as String)?.conforms(to: .image) == true else {
            throw ActionError.invalidImage
        }
        if type == UTType.jpeg.identifier as CFString, data.count <= LiveImageBounds.maxBytes,
           let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
           let width = props[kCGImagePropertyPixelWidth] as? Int,
           let height = props[kCGImagePropertyPixelHeight] as? Int,
           LiveImageBounds.isWithinBounds(width: width, height: height) {
            return data
        }
        // Match the capture encoder's long edge without decoding an oversized image at full resolution.
        let options = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                       kCGImageSourceCreateThumbnailWithTransform: true,
                       kCGImageSourceThumbnailMaxPixelSize: 1600] as CFDictionary
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options) else {
            throw ActionError.invalidImage
        }
        return try ScreenFrameCapture.encodeBoundedJPEG(image)
    }

    @MainActor
    private static func chooseFile(title: String, allowedContentTypes: [UTType]) async throws -> URL {
        let panel = NSOpenPanel()
        panel.title = title
        panel.allowedContentTypes = allowedContentTypes
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        let response = await withCheckedContinuation { continuation in
            panel.begin { continuation.resume(returning: $0) }
        }
        guard response == .OK, let url = panel.url else { throw CancellationError() }
        return url
    }

    @MainActor
    static func pickModelDirectory(
        store: DuplexSessionStore,
        savedStore: SavedModelDirectoryStore? = nil,
        expectedProfile: ModelProfile? = nil
    ) async -> String? {
        let panel = NSOpenPanel()
        panel.title = AppLS("选择本地模型目录或 GGUF 文件")
        panel.prompt = AppLS("导入")
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        if let ggufType = UTType(filenameExtension: "gguf") {
            panel.allowedContentTypes = [.folder, ggufType]
        }
        let response = await withCheckedContinuation { continuation in
            panel.begin { continuation.resume(returning: $0) }
        }
        guard response == .OK, let selectedURL = panel.url else { return nil }
        guard let importRuntime = store.runtime as? any ModelImportRuntime else {
            selectedURL.stopAccessingSecurityScopedResource()
            return AppLS("当前版本暂不支持导入此模型。")
        }

        let importKind: LocalModelImportValidation
        do {
            importKind = try importRuntime.validateLocalModelImport(selectedURL, expectedProfile: expectedProfile)
        } catch {
            selectedURL.stopAccessingSecurityScopedResource()
            return error.localizedDescription
        }

        switch importKind {
        case .omni(let directory, let validation):
            let appBookmark = try? savedStore?.createBookmarkData(for: directory)
            if store.selectedModel.id == ModelCatalog.omni5.id {
                do {
                    try await store.loadModel(BundleLoadRequest(
                        directoryURL: directory,
                        modelFilename: validation.modelFilename,
                        params: store.params,
                        enableVision: validation.hasVisionWeights
                    ))
                    if selectedURL.standardizedFileURL != directory.standardizedFileURL {
                        selectedURL.stopAccessingSecurityScopedResource()
                    }
                    if let appBookmark {
                        savedStore?.save(bookmarkData: appBookmark, directoryURL: directory, modelFilename: validation.modelFilename)
                    }
                    return nil
                } catch {
                    if error is StoreActionRejection || selectedURL.standardizedFileURL != directory.standardizedFileURL {
                        selectedURL.stopAccessingSecurityScopedResource()
                    }
                    return error.localizedDescription
                }
            } else {
                if selectedURL.standardizedFileURL != directory.standardizedFileURL {
                    selectedURL.stopAccessingSecurityScopedResource()
                }
                let overrideRequest = BundleLoadRequest(
                    directoryURL: directory,
                    modelFilename: validation.modelFilename,
                    params: store.params,
                    enableVision: validation.hasVisionWeights
                )
                importRuntime.stageOmniBundleOverride(overrideRequest)
                defer { importRuntime.stageOmniBundleOverride(nil) }
                do {
                    try await store.switchModel(to: ModelCatalog.omni5)
                    if let appBookmark {
                        savedStore?.save(bookmarkData: appBookmark, directoryURL: directory, modelFilename: validation.modelFilename)
                    }
                    return nil
                } catch {
                    return error.localizedDescription
                }
            }

        case .specialist(let validation):
            defer { selectedURL.stopAccessingSecurityScopedResource() }
            let isSingleFile = (try? selectedURL.resolvingSymlinksInPath().resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
            let appBookmark = try? savedStore?.createBookmarkData(for: selectedURL)
            let previousRegistered = importRuntime.registeredSpecialistWeights(forProfileID: validation.profile.id)
            importRuntime.registerSpecialistWeights(validation)
            do {
                if store.selectedModel.id == validation.profile.id && store.residentModelIDs.contains(validation.profile.id) {
                    try await store.loadModel(BundleLoadRequest(
                        directoryURL: validation.directoryURL,
                        modelFilename: validation.modelFilename,
                        params: store.params,
                        enableVision: validation.mmprojURL != nil
                    ))
                } else {
                    try await store.switchModel(to: validation.profile)
                }
                if let appBookmark {
                    savedStore?.saveSpecialist(
                        profileID: validation.profile.id,
                        bookmarkData: appBookmark,
                        sourceURL: selectedURL,
                        modelFilename: validation.modelFilename,
                        mmprojFilename: validation.mmprojFilename,
                        isSingleFile: isSingleFile
                    )
                }
                return nil
            } catch {
                importRuntime.restoreSpecialistWeights(previousRegistered, forProfileID: validation.profile.id)
                return error.localizedDescription
            }
        }
    }

    @MainActor
    static func loadSavedDirectory(store: DuplexSessionStore, savedStore: SavedModelDirectoryStore) async -> String? {
        guard let importRuntime = store.runtime as? any ModelImportRuntime else {
            return AppLS("当前版本暂不支持载入已保存目录。")
        }
        if store.selectedModel.id != ModelCatalog.omni5.id {
            do {
                try await store.switchModel(to: ModelCatalog.omni5)
                return nil
            } catch {
                return error.localizedDescription
            }
        }
        let directory: URL
        do {
            directory = try savedStore.resolveDirectoryURL()
        } catch {
            return error.localizedDescription
        }
        let validation: OmniModelDirectoryValidation
        do {
            validation = try importRuntime.validateOmniModelDirectory(directory)
        } catch {
            directory.stopAccessingSecurityScopedResource()
            return error.localizedDescription
        }
        do {
            try await store.loadModel(BundleLoadRequest(
                directoryURL: directory,
                modelFilename: validation.modelFilename,
                params: store.params,
                enableVision: validation.hasVisionWeights
            ))
            return nil
        } catch {
            if error is StoreActionRejection {
                directory.stopAccessingSecurityScopedResource()
            }
            return error.localizedDescription
        }
    }

    @MainActor
    static func loadSavedSpecialist(
        _ profile: ModelProfile,
        store: DuplexSessionStore,
        savedStore: SavedModelDirectoryStore
    ) async -> String? {
        guard let importRuntime = store.runtime as? any ModelImportRuntime, profile.family != .omniDuplex else {
            return AppLS("当前版本暂不支持载入此专才模型。")
        }
        do {
            let location = try savedStore.resolveSpecialistLocation(for: profile.id)
            let validation = LlamaTurnBasedAdapter.TurnBasedModelValidation(
                profile: profile,
                directoryURL: location.modelURL.deletingLastPathComponent(),
                modelURL: location.modelURL,
                mmprojURL: location.mmprojURL
            )
            importRuntime.registerSpecialistWeights(validation)
            try await store.switchModel(to: profile)
            return nil
        } catch {
            return error.localizedDescription
        }
    }

    @MainActor
    static func reloadCurrentDirectory(store: DuplexSessionStore, savedStore: SavedModelDirectoryStore) async -> String? {
        if store.selectedModel.family != .omniDuplex {
            let target = store.selectedModel
            guard let importRuntime = store.runtime as? any ModelImportRuntime else {
                return AppLS("当前版本暂不支持重载此专才模型。")
            }
            let location: LlamaTurnBasedAdapter.SpecialistWeightLocation
            if let resolved = importRuntime.resolveSpecialistWeights(for: target) {
                location = resolved
            } else if savedStore.savedSpecialists[target.id] != nil {
                do {
                    location = try savedStore.resolveSpecialistLocation(for: target.id)
                } catch {
                    return error.localizedDescription
                }
            } else if let managed = managedModelDirectory(for: target),
                      let discovered = LlamaTurnBasedAdapter.discoverWeights(in: managed, for: target) {
                location = discovered
            } else {
                return await pickModelDirectory(store: store, savedStore: savedStore, expectedProfile: target)
            }
            do {
                if store.isModelLoaded { try await store.unloadModel() }
                // Reload through `store.loadModel` so updated `store.params` (`nCtx` / `nGpuLayers`) apply
                // and `store.pendingReloadRequired` clears cleanly.
                try await store.loadModel(BundleLoadRequest(
                    directoryURL: location.modelURL.deletingLastPathComponent(),
                    modelFilename: location.modelURL.lastPathComponent,
                    params: store.params,
                    enableVision: location.mmprojURL != nil
                ))
                return nil
            } catch {
                return error.localizedDescription
            }
        }
        guard savedStore.savedO5 != nil else {
            return await pickModelDirectory(store: store, savedStore: savedStore, expectedProfile: ModelCatalog.omni5)
        }
        do {
            if store.isModelLoaded { try await store.unloadModel() }
        } catch {
            return error.localizedDescription
        }
        return await loadSavedDirectory(store: store, savedStore: savedStore)
    }

    static func appSupportDirectory() -> URL {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return appSupport.appendingPathComponent("Sidelamp", isDirectory: true)
    }

    static func conversationsDirectory() -> URL { appSupportDirectory().appendingPathComponent("Conversations", isDirectory: true) }
    static func managedModelsDirectory() -> URL { appSupportDirectory().appendingPathComponent("Models", isDirectory: true) }

    /// Managed folders are keyed by the catalog ID. Merely checking readiness never creates them.
    static func managedModelDirectory(for profile: ModelProfile) -> URL? {
        guard (try? DualTrackRecorder.validateRelativeFilename(profile.id)) != nil else { return nil }
        let root = managedModelsDirectory()
        let folder = root.appendingPathComponent(profile.id, isDirectory: true)
        guard [appSupportDirectory(), root, folder].allSatisfy({ url in
            (try? FileManager.default.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType) == .typeDirectory
        }) else { return nil }
        return folder
    }

    @MainActor
    static func loadManagedModel(_ profile: ModelProfile, store: DuplexSessionStore) async -> String? {
        if store.residentModelIDs.contains(profile.id) {
            guard profile.id != store.selectedModel.id else { return nil }
            do {
                try await store.switchModel(to: profile)
                return nil
            } catch { return error.localizedDescription }
        }
        guard let importRuntime = store.runtime as? any ModelImportRuntime else { return AppLS("当前无法载入此模型。") }
        guard let directory = managedModelDirectory(for: profile) else { return AppLS("找不到已下载的模型文件夹，请重新选择。") }
        do {
            if profile.id == ModelCatalog.omni5.id {
                let validated = try importRuntime.validateOmniModelDirectory(directory)
                if store.selectedModel.id == profile.id {
                    try await store.loadModel(.init(directoryURL: directory, modelFilename: validated.modelFilename,
                                                    params: store.params, enableVision: validated.hasVisionWeights))
                } else {
                    try await store.switchModel(to: profile)
                }
                return nil
            }
            guard let location = LlamaTurnBasedAdapter.discoverWeights(in: directory, for: profile) else {
                return AppLS("托管目录中未找到 \(profile.displayName) 的完整模型文件。")
            }
            importRuntime.registerSpecialistWeights(.init(
                profile: profile,
                directoryURL: directory,
                modelURL: location.modelURL,
                mmprojURL: location.mmprojURL
            ))
            try await store.switchModel(to: profile)
            return nil
        } catch { return error.localizedDescription }
    }

    static func voiceCacheDirectory() -> URL { appSupportDirectory().appendingPathComponent("VoiceCache", isDirectory: true) }
    static func recordingsDirectory() -> URL { appSupportDirectory().appendingPathComponent("Recordings", isDirectory: true) }
}
