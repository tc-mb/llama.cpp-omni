import CoreGraphics
import Foundation
import ImageIO
import SidelampDuplexCore
@testable import SidelampDuplexUI
import Testing
import UniformTypeIdentifiers

@Suite("Unified Workspace Composer Tests")
@MainActor
struct UnifiedWorkspaceComposerTests {
    private static func makeSolidImage(width: Int, height: Int, type: UTType) throws -> Data {
        let colorSpace = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else {
            throw CocoaError(.fileWriteUnknown)
        }
        ctx.setFillColor(gray: 0.5, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        guard let cgImage = ctx.makeImage(),
              let data = CFDataCreateMutable(nil, 0),
              let dest = CGImageDestinationCreateWithData(data, type.identifier as CFString, 1, nil) else {
            throw CocoaError(.fileWriteUnknown)
        }
        CGImageDestinationAddImage(dest, cgImage, [kCGImageDestinationLossyCompressionQuality: 0.2] as CFDictionary)
        guard CGImageDestinationFinalize(dest) else {
            throw CocoaError(.fileWriteUnknown)
        }
        return data as Data
    }

    @Test("UnifiedWorkspaceComposer.deliverPendingFrame archives on cold start, cleans up on failure, preserves I5 temp isolation, and uses sendLiveFrame when active")
    func deliverPendingFrameArchivingAndCleanup() async throws {
        let sampleBytes = Data([0xff, 0xd8, 0xff, 0xd9])

        // 1. Active live session delegates archiving + delivery to media.bridge.sendLiveFrame.
        do {
            let store = PreviewFixtures.makeStore(.dormant)
            await PreviewFixtures.seedAsync(.dormant, into: store)
            var sendLiveCount = 0
            var archivedCount = 0
            var capturedSession: UUID?
            let bridge = WorkspaceMediaBridge(
                archive: { _, _ in archivedCount += 1; return MediaAssetRef(originalFilename: "a.jpg", kind: .image, byteCount: 4) },
                removeArchivedAsset: { _, _ in },
                sendLiveFrame: { _, _, note, _, session in
                    sendLiveCount += 1
                    capturedSession = session
                    #expect(note == "看看这个")
                }
            )
            let media = WorkspaceMediaAccess(bridge: bridge, store: store, scope: WorkspaceScope(store))
            let returned = try await UnifiedWorkspaceComposer.deliverPendingFrame(
                bytes: sampleBytes, jpeg: sampleBytes, filename: "s.jpg", note: "看看这个", store: store, media: media
            )
            #expect(returned == nil)
            #expect(sendLiveCount == 1)
            #expect(archivedCount == 0)
            #expect(capturedSession == store.activeLiveSessionUUID)
            await store.endLiveSession()
        }

        // 2. Idle O5 cold start archives via bridge.archive and passes snapshotAsset.
        do {
            let store = PreviewFixtures.makeStore(.ready)
            let expectedAsset = MediaAssetRef(originalFilename: "cold.jpg", storedFilename: "cold.jpg", kind: .image, byteCount: 4)
            var archivedCount = 0
            var removedCount = 0
            let bridge = WorkspaceMediaBridge(
                archive: { _, _ in archivedCount += 1; return expectedAsset },
                removeArchivedAsset: { _, _ in removedCount += 1 }
            )
            let media = WorkspaceMediaAccess(bridge: bridge, store: store, scope: WorkspaceScope(store))
            let returned = try await UnifiedWorkspaceComposer.deliverPendingFrame(
                bytes: sampleBytes, jpeg: sampleBytes, filename: "cold.jpg", note: "冷启动", store: store, media: media
            )
            #expect(archivedCount == 1)
            #expect(removedCount == 0)
            #expect(returned == expectedAsset)
            await store.endLiveSession()
        }

        // 3. Idle O5 cold start failure removes newly archived asset when unused in timeline.
        do {
            let store = PreviewFixtures.makeStore(.ready)
            await store.setAppLocked(true)
            let orphan = MediaAssetRef(originalFilename: "fail.jpg", storedFilename: "fail.jpg", kind: .image, byteCount: 4)
            var removedIDs: [UUID] = []
            let bridge = WorkspaceMediaBridge(
                archive: { _, _ in orphan },
                removeArchivedAsset: { _, asset in removedIDs.append(asset.id) }
            )
            let media = WorkspaceMediaAccess(bridge: bridge, store: store, scope: WorkspaceScope(store))
            var threw = false
            do {
                _ = try await UnifiedWorkspaceComposer.deliverPendingFrame(
                    bytes: sampleBytes, jpeg: sampleBytes, filename: "fail.jpg", note: nil, store: store, media: media
                )
            } catch {
                threw = true
            }
            #expect(threw)
            #expect(removedIDs == [orphan.id])
            await store.setAppLocked(false)
        }

        // 4. Temporary conversation (I5) uses prepareTemporaryImage strictly in memory and never calls archive.
        do {
            let store = PreviewFixtures.makeStore(.ready)
            try store.createNewConversation(isTemporary: true)
            let tempAsset = MediaAssetRef(originalFilename: "tmp.jpg", kind: .image, byteCount: 4)
            var archiveCalled = false
            var tempCalled = false
            let bridge = WorkspaceMediaBridge(
                archive: { _, _ in archiveCalled = true; return tempAsset },
                prepareTemporaryImage: { _ in tempCalled = true; return (tempAsset, sampleBytes) },
                removeArchivedAsset: { _, _ in }
            )
            let media = WorkspaceMediaAccess(bridge: bridge, store: store, scope: WorkspaceScope(store))
            let returned = try await UnifiedWorkspaceComposer.deliverPendingFrame(
                bytes: sampleBytes, jpeg: sampleBytes, filename: "tmp.jpg", note: "临时", store: store, media: media
            )
            #expect(tempCalled)
            #expect(!archiveCalled)
            #expect(returned == tempAsset)
            #expect(store.temporaryMedia[tempAsset.id] == sampleBytes)
            await store.endLiveSession()
        }
    }

    @Test("encodeLiveJPEG validates actual JPEG type and pixel dimensions via ImageIO")
    func encodeLiveJPEGValidatesPixelDimensionsAndType() async throws {
        let smallJPEG = try Self.makeSolidImage(width: 32, height: 32, type: .jpeg)
        let smallPNG = try Self.makeSolidImage(width: 32, height: 32, type: .png)
        let wideJPEG = try Self.makeSolidImage(width: 8200, height: 8, type: .jpeg)
        let denseJPEG = try Self.makeSolidImage(width: 4001, height: 4000, type: .jpeg)
        #expect(wideJPEG.count <= LiveImageBounds.maxBytes)
        #expect(denseJPEG.count <= LiveImageBounds.maxBytes)

        // Valid bounded JPEG fast-paths without invoking prepareLiveJPEG.
        var prepareCalls = 0
        let fast = try await UnifiedWorkspaceComposer.encodeLiveJPEG(from: smallJPEG) { _ in
            prepareCalls += 1
            return smallJPEG
        }
        #expect(fast == smallJPEG)
        #expect(prepareCalls == 0)

        // Magic-byte-only payload without valid dimensions is rejected as invalidImage.
        let fakeMagic = Data([0xff, 0xd8, 0xff, 0xd9])
        await #expect(throws: UnifiedWorkspaceComposer.AttachmentFailure.invalidImage) {
            _ = try await UnifiedWorkspaceComposer.encodeLiveJPEG(from: fakeMagic, prepareLiveJPEG: nil)
        }

        // Oversized JPEGs under 4 MiB never fast-path; without a helper they reject with imageTooLarge.
        await #expect(throws: UnifiedWorkspaceComposer.AttachmentFailure.imageTooLarge) {
            _ = try await UnifiedWorkspaceComposer.encodeLiveJPEG(from: wideJPEG, prepareLiveJPEG: nil)
        }
        await #expect(throws: UnifiedWorkspaceComposer.AttachmentFailure.imageTooLarge) {
            _ = try await UnifiedWorkspaceComposer.encodeLiveJPEG(from: denseJPEG, prepareLiveJPEG: nil)
        }

        // Valid bounded PNG without a helper reports livePreparationUnavailable (not imageTooLarge).
        await #expect(throws: UnifiedWorkspaceComposer.AttachmentFailure.livePreparationUnavailable) {
            _ = try await UnifiedWorkspaceComposer.encodeLiveJPEG(from: smallPNG, prepareLiveJPEG: nil)
        }

        // With a helper that downscales to a bounded JPEG, oversized JPEGs succeed.
        prepareCalls = 0
        let downscaled = try await UnifiedWorkspaceComposer.encodeLiveJPEG(from: denseJPEG) { _ in
            prepareCalls += 1
            return smallJPEG
        }
        #expect(prepareCalls == 1)
        #expect(downscaled == smallJPEG)

        // A helper returning an oversized JPEG is still rejected.
        await #expect(throws: UnifiedWorkspaceComposer.AttachmentFailure.imageTooLarge) {
            _ = try await UnifiedWorkspaceComposer.encodeLiveJPEG(from: wideJPEG) { _ in wideJPEG }
        }
    }

    @Test("Nil draft image load aborts send without dropping attachment or starting a text-only turn")
    func nilDraftImageLoadAbortsSendAndPreservesAttachment() async throws {
        let store = PreviewFixtures.makeStore(.ready)
        let asset = MediaAssetRef(originalFilename: "missing.jpg", storedFilename: "missing.jpg", kind: .image, byteCount: 128)
        let attachment = TurnAttachment(filename: "missing.jpg", kind: .image, byteCount: 128, asset: asset)
        store.draftAttachments = [attachment]

        let bridge = WorkspaceMediaBridge(loadOriginal: { _, _ in nil })
        let sendMedia = WorkspaceMediaAccess(bridge: bridge, store: store, scope: WorkspaceScope(store))
            .bound(toLiveSession: store.activeLiveSessionUUID)

        await #expect(throws: UnifiedWorkspaceComposer.AttachmentFailure.attachmentLoadFailed) {
            _ = try await UnifiedWorkspaceComposer.performUnifiedSend(
                note: "帮我看图",
                frame: nil,
                firstDraftImage: attachment,
                store: store,
                sendMedia: sendMedia
            )
        }
        #expect(!store.isLiveNonEnded)
        #expect(store.draftAttachments.map(\.id) == [attachment.id])
    }

    @Test("Async unified send is bound to live session and never overwrites a new session draft")
    func sessionBoundAsyncSendAndDraftRestore() async throws {
        let smallPNG = try Self.makeSolidImage(width: 16, height: 16, type: .png)
        let smallJPEG = try Self.makeSolidImage(width: 16, height: 16, type: .jpeg)

        // 1. Ending Session A during async transcode aborts without sending or cold-starting.
        do {
            let store = PreviewFixtures.makeStore(.dormant)
            await PreviewFixtures.seedAsync(.dormant, into: store)
            let sessionA = try #require(store.activeLiveSessionUUID)
            var sendLiveCount = 0
            var continuation: CheckedContinuation<Data, Error>?
            let bridge = WorkspaceMediaBridge(
                prepareLiveJPEG: { _ in
                    try await withCheckedThrowingContinuation { continuation = $0 }
                },
                sendLiveFrame: { _, _, _, _, _ in sendLiveCount += 1 }
            )
            let sendMedia = WorkspaceMediaAccess(bridge: bridge, store: store, scope: WorkspaceScope(store))
                .bound(toLiveSession: sessionA)
            let task = Task { @MainActor in
                try await UnifiedWorkspaceComposer.performUnifiedSend(
                    note: "session A",
                    frame: .init(bytes: smallPNG, name: "a.png"),
                    firstDraftImage: nil,
                    store: store,
                    sendMedia: sendMedia
                )
            }
            while continuation == nil { await Task.yield() }
            await store.endLiveSession()
            #expect(store.activeLiveSessionUUID == nil)
            continuation?.resume(returning: smallJPEG)
            let delivered = try await task.value
            #expect(!delivered)
            #expect(sendLiveCount == 0)
            #expect(!store.isLiveNonEnded)

            // Draft restore refuses to write back after session ended, or on ABA token mismatch.
            let restoredStale = UnifiedWorkspaceComposer.restoreDraftTextIfEmpty(
                "old draft", in: store, sendMedia: sendMedia, tokenMatches: true
            )
            #expect(!restoredStale)
            #expect(store.draftText.isEmpty)

            let idleMedia = WorkspaceMediaAccess(bridge: bridge, store: store, scope: WorkspaceScope(store))
                .bound(toLiveSession: nil)
            let restoredABA = UnifiedWorkspaceComposer.restoreDraftTextIfEmpty(
                "aba draft", in: store, sendMedia: idleMedia, tokenMatches: false
            )
            #expect(!restoredABA)
            #expect(store.draftText.isEmpty)

            let restoredValid = UnifiedWorkspaceComposer.restoreDraftTextIfEmpty(
                "current draft", in: store, sendMedia: idleMedia, tokenMatches: true
            )
            #expect(restoredValid)
            #expect(store.draftText == "current draft")
        }

        // 2. Starting Session B during an idle transcode aborts without delivering into Session B.
        do {
            let store = PreviewFixtures.makeStore(.ready)
            #expect(store.activeLiveSessionUUID == nil)
            var sendLiveCount = 0
            var continuation: CheckedContinuation<Data, Error>?
            let bridge = WorkspaceMediaBridge(
                prepareLiveJPEG: { _ in
                    try await withCheckedThrowingContinuation { continuation = $0 }
                },
                sendLiveFrame: { _, _, _, _, _ in sendLiveCount += 1 }
            )
            let sendMedia = WorkspaceMediaAccess(bridge: bridge, store: store, scope: WorkspaceScope(store))
                .bound(toLiveSession: nil)
            let task = Task { @MainActor in
                try await UnifiedWorkspaceComposer.performUnifiedSend(
                    note: "stale idle",
                    frame: .init(bytes: smallPNG, name: "idle.png"),
                    firstDraftImage: nil,
                    store: store,
                    sendMedia: sendMedia
                )
            }
            while continuation == nil { await Task.yield() }
            try await store.startLiveSession(startMuted: true)
            #expect(store.activeLiveSessionUUID != nil)
            store.draftText = ""
            continuation?.resume(returning: smallJPEG)
            let delivered = try await task.value
            #expect(!delivered)
            #expect(sendLiveCount == 0)
            #expect(!UnifiedWorkspaceComposer.restoreDraftTextIfEmpty("stale idle", in: store, sendMedia: sendMedia, tokenMatches: true))
            #expect(store.draftText.isEmpty)
            await store.endLiveSession()
        }

        // 3. Ending a session inside the same temporary conversation still cleans up staged temp bytes.
        do {
            let store = PreviewFixtures.makeStore(.ready)
            try store.createNewConversation(isTemporary: true)
            try await store.startLiveSession(startMuted: true)
            let sessionA = try #require(store.activeLiveSessionUUID)
            let tempAsset = MediaAssetRef(originalFilename: "tmp.jpg", kind: .image, byteCount: 4)
            store.temporaryMedia[tempAsset.id] = smallJPEG
            let bound = WorkspaceMediaAccess(bridge: .init(), store: store, scope: WorkspaceScope(store))
                .bound(toLiveSession: sessionA)
            await store.endLiveSession()
            #expect(!bound.isCurrent)
            #expect(bound.isSameConversation)
            try await bound.remove(tempAsset)
            #expect(store.temporaryMedia[tempAsset.id] == nil)
        }
    }

    @Test("TaskTokenSlot ignores stale completion from superseded task")
    func taskTokenSlotIgnoresStaleCompletion() {
        var slot = UnifiedWorkspaceComposer.TaskTokenSlot()
        var firstToken: UUID?
        var secondToken: UUID?
        var tasks: [Task<Void, Never>] = []
        defer { tasks.forEach { $0.cancel() } }
        func makePendingTask() -> Task<Void, Never> {
            let task: Task<Void, Never> = Task { try? await Task.sleep(for: .seconds(60)) }
            tasks.append(task)
            return task
        }

        slot.begin { token in
            firstToken = token
            return makePendingTask()
        }
        let firstTask = slot.task
        #expect(slot.isRunning)

        slot.begin { token in
            secondToken = token
            return makePendingTask()
        }
        #expect(firstTask?.isCancelled == true)
        #expect(firstToken != secondToken)

        if let firstToken { slot.finish(firstToken) }
        #expect(slot.isRunning)
        #expect(slot.token == secondToken)

        if let secondToken { slot.finish(secondToken) }
        #expect(!slot.isRunning)
        #expect(slot.token == nil)

        slot.begin { _ in makePendingTask() }
        let thirdTask = slot.task
        slot.cancel()
        #expect(thirdTask?.isCancelled == true)
        #expect(!slot.isRunning)
    }
}
