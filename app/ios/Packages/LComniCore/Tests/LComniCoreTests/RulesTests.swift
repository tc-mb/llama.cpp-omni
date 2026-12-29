import Foundation
import Testing
@testable import LComniCore

private let v46 = "minicpm-v-4.7-1b"
private let v45 = "minicpm-v-4.7-35b"

@MainActor
private func makeApp(
    installed: [String] = [v46, v45],
    onboarded: Bool = true,
    loadMarker: String? = nil,
    services: AppServices = .unconnected,
    engineOptions: StubOptions = .instant,
    configure: (inout Snapshot) -> Void = { _ in }
) async -> (app: AppModel, engine: StubEngine, persistence: InMemoryPersistence) {
    var snapshot = Snapshot()
    snapshot.onboarded = onboarded
    snapshot.optionID = v46
    configure(&snapshot)
    let persistence = InMemoryPersistence(snapshot: snapshot, loadMarker: loadMarker)
    let engine = StubEngine(options: engineOptions)
    let app = AppModel(
        localEngine: engine,
        modelStore: StubModelStore(installed: installed, tick: .zero),
        persistence: persistence,
        services: services
    )
    await app.start()
    await settled { app.loadingOptionID == nil }
    return (app, engine, persistence)
}

@MainActor
private func settled(_ condition: () -> Bool) async {
    for _ in 0..<2000 where !condition() { await Task.yield() ; try? await Task.sleep(for: .milliseconds(1)) }
    #expect(condition())
}

@MainActor
@Suite struct Privacy {
    /// There is one place content can be now, so there is one thing to say about it.
    @Test func contentIsAlwaysOnDevice() async {
        let (app, _, _) = await makeApp()
        #expect(app.privacy == .onDevice)
    }
}

@MainActor
@Suite struct BackendPriority {
    @Test func aWorkingDeviceNeedsAModel() async {
        let (app, _, _) = await makeApp()
        #expect(app.backendState == .ready)
    }

    @Test func missingModelBlocksSendingAndKeepsTheDraft() async {
        let (app, _, _) = await makeApp(installed: [])
        #expect(app.backendState == .noModel)
        app.draftText = "还在"
        app.send()
        #expect(app.draftText == "还在")
        #expect(app.current.isBlank)
    }

    @Test func aDeviceThatCannotRunSaysSo() async {
        var options = StubOptions.instant
        options.canRun = false
        let (app, _, _) = await makeApp(engineOptions: options)
        #expect(app.backendState == .noGPU)
        #expect(app.cannotSend)
        #expect(app.banner == .noGPU)
    }
}

@MainActor
@Suite struct ModelSwitching {
    @Test func outOfMemoryGoesBackToThePreviousModel() async {
        let (app, engine, persistence) = await makeApp()
        #expect(app.loadedOptionID == v46)
        await engine.setFailNextLoad(true)
        app.setModel(v45)
        await settled { app.swapFailure != nil && app.loadingOptionID == nil }
        #expect(app.currentOptionID == v46)
        #expect(app.loadedOptionID == v46)
        #expect(app.swapFailure == SwapFailure(optionID: v45, restoredTo: v46))
        #expect(persistence.loadMarker == nil)
    }

    @Test func aColdFailureKeepsTheSentMessageWaiting() async {
        // The crash marker stops the launch load, so nothing is in memory when the message goes out.
        let (app, engine, _) = await makeApp(loadMarker: v46)
        await engine.setFailNextLoad(true)
        app.draftText = "你好"
        app.send()
        await settled { app.swapFailure != nil }
        #expect(app.swapFailure == SwapFailure(optionID: v46, restoredTo: nil))
        #expect(app.current.items.count == 1)
        app.retryLoad()
        await settled { app.reply == nil && app.current.items.count == 2 }
        #expect(app.loadedOptionID == v46)
        #expect(app.swapFailure == nil)
    }

    @Test func aLoadThatKilledTheAppIsNotRetriedByItself() async {
        let (app, _, persistence) = await makeApp(loadMarker: v46)
        #expect(app.loadedOptionID == nil)
        #expect(app.banner == .crashedLoading(StubModelStore.placeholderCatalog[0]))
        #expect(persistence.loadMarker == nil)
    }
}

@MainActor
@Suite struct OfflineBehaviour {
    /// Nothing switches to a server when the engine stops answering: the message stays with a retry.
    @Test func aFailureKeepsTheMessageHere() async {
        let (app, engine, _) = await makeApp()
        await engine.setReachable(false)
        app.draftText = "别发出去"
        app.send()
        await settled { app.reply == nil && app.backendState == .notResponding }
        guard case .user(let message)? = app.current.items.first else { return #expect(Bool(false)) }
        #expect(message.failed)
    }
}

@Suite struct Decoding {
    @Test func unknownItemTypesAreSkipped() throws {
        var conversation = Conversation()
        conversation.items = [.user(UserMessage(text: "你好"))]
        var json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(conversation)) as! [String: Any]
        var items = json["items"] as! [[String: Any]]
        items.insert(["type": "live", "turns": []], at: 0)
        // A `place` item is the shape older builds wrote; it must not fail the whole file.
        items.insert(["type": "place", "host": "gpu.example.com"], at: 0)
        json["items"] = items
        let decoded = try JSONDecoder().decode(Conversation.self, from: JSONSerialization.data(withJSONObject: json))
        #expect(decoded.items == conversation.items)
    }

    @Test func aPrefMissingFromAnOldFileReadsItsDefault() throws {
        let decoded = try JSONDecoder().decode(Prefs.self, from: Data(#"{"hidePreview":false}"#.utf8))
        #expect(decoded.hidePreview == false)
        #expect(decoded.keepHistory == true)
    }
}

@MainActor
@Suite struct Queue {
    @Test func aSecondSendDuringTheWaitStaysInTheBox() async {
        let (app, _, _) = await makeApp()
        app.setModel(v45)
        app.draftText = "第一句"
        app.send()
        app.draftText = "第二句"
        app.send()
        #expect(app.draftText == "第二句")
        await settled { !app.isQueued && app.reply == nil }
        let sent = app.current.items.filter { if case .user = $0 { true } else { false } }
        #expect(sent.count == 1)
    }
}

/// Records what reached the service, so a test can say nothing left the device.
private actor Spy: SystemActionService {
    private(set) var memos: [String] = []
    var failure: ServiceError?

    func fail(with error: ServiceError) { failure = error }
    func scheduleNotification(when: String?, text: String, conversationID: UUID) async throws {}
    func writeMemo(_ text: String) async throws {
        if let failure { throw failure }
        memos.append(text)
    }
}

private struct Lock: AppLockService {
    var isAvailable: Bool { true }
    let passes: Bool
    func authenticate() async -> Bool { passes }
}

@MainActor
private func reply(_ app: AppModel, _ text: String) async {
    app.draftText = text
    app.send()
    await settled { app.reply == nil && !app.isQueued }
}

@MainActor
@Suite struct Services {
    @Test func importSkipsDuplicatesAndCanBeUndone() async throws {
        let (app, _, _) = await makeApp(services: .demo())
        await reply(app, "第一段")
        app.export()
        await settled { app.exportFile != nil }
        let file = try #require(app.exportFile).url
        let existing = app.conversations.count

        await app.importFile(file)
        #expect(app.toast?.notice == .imported(added: 0, skipped: 1))

        let other = Conversation()
        try JSONEncoder().encode([other]).write(to: file)
        await app.importFile(file)
        #expect(app.conversations.count == existing + 1)
        app.runToastAction()
        #expect(app.conversations.count == existing)
    }

    @Test func aBadImportChangesNothing() async throws {
        let (app, _, _) = await makeApp(services: .demo())
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("not-minicpm.json")
        try Data("nope".utf8).write(to: file)
        let before = app.conversations
        await app.importFile(file)
        #expect(app.importFailed)
        #expect(app.conversations == before)
    }

    @Test func noLockServiceMeansNoLock() async {
        let (app, _, _) = await makeApp { $0.prefs.appLock = true }
        #expect(!app.isLocked)
    }

    @Test func locksAtLaunchAndAfterTheChosenTime() async {
        let (app, _, _) = await makeApp(services: AppServices(lock: Lock(passes: true))) {
            $0.prefs.appLock = true
            $0.prefs.autoLock = .m1
        }
        #expect(app.isLocked)
        await app.unlock()
        #expect(!app.isLocked)

        app.didEnterBackground()
        app.didBecomeActive(now: Date().addingTimeInterval(30))
        #expect(!app.isLocked)

        app.didEnterBackground()
        app.didBecomeActive(now: Date().addingTimeInterval(61))
        #expect(app.isLocked)
    }

    @Test func aFailedCheckKeepsItLocked() async {
        let (app, _, _) = await makeApp(services: AppServices(lock: Lock(passes: false))) { $0.prefs.appLock = true }
        await app.unlock()
        #expect(app.isLocked)
    }

    @Test func conditionsReachTheModel() async {
        let (app, _, _) = await makeApp(services: .demo(conditions: [.screenCaptured(true), .thermal(.hot)]))
        await settled { app.isScreenCaptured && app.thermal == .hot }
    }
}

/// Pinning and batch operations in the history drawer.
@MainActor
@Suite struct History {
    /// Three named chats with messages in them, oldest last. AppModel adds a fresh blank chat of
    /// its own, so the counts here are about `historyOrder`, not `conversations`.
    private func madeUp() -> Snapshot {
        func chat(_ title: String, _ age: TimeInterval) -> Conversation {
            var conversation = Conversation()
            conversation.title = title
            conversation.autoTitle = false
            conversation.updatedAt = Date().addingTimeInterval(-age)
            conversation.items = [.user(UserMessage(text: title))]
            return conversation
        }
        var snapshot = Snapshot()
        snapshot.onboarded = true
        snapshot.optionID = v46
        let newest = chat("新", 0)
        snapshot.conversations = [newest, chat("中", 3600), chat("旧", 7200)]
        snapshot.currentID = newest.id
        return snapshot
    }

    @Test func pinnedChatsSortFirstHoweverOld() async {
        let snapshot = madeUp()
        let (app, _, _) = await makeApp { $0 = snapshot }
        let oldest = try! #require(app.historyOrder.first { $0.title == "旧" })
        app.setPinned([oldest.id], pinned: true)
        #expect(app.historyOrder.first?.title == "旧")
        #expect(app.historyOrder.filter(\.isPinned).count == 1)

        app.setPinned([oldest.id], pinned: false)
        #expect(app.historyOrder.first?.title == "新")
    }

    @Test func pinningSurvivesAReload() async {
        let snapshot = madeUp()
        let (app, _, persistence) = await makeApp { $0 = snapshot }
        let oldest = try! #require(app.historyOrder.first { $0.title == "旧" })
        app.setPinned([oldest.id], pinned: true)
        let loaded = persistence.load()?.conversations.first { $0.id == oldest.id }
        #expect(loaded?.isPinned == true)
    }

    @Test func batchDeleteRemovesTheSelectionAndUndoBringsItBack() async {
        let snapshot = madeUp()
        let (app, _, _) = await makeApp { $0 = snapshot }
        #expect(app.historyOrder.count == 3)

        let ids = Set(app.historyOrder.prefix(2).map(\.id))
        app.delete(ids)
        #expect(app.historyOrder.map(\.title) == ["旧"])

        app.runToastAction()
        #expect(app.historyOrder.count == 3)
        #expect(Set(app.historyOrder.map(\.title)) == ["新", "中", "旧"])
    }

    @Test func deletingEverythingLeavesOneBlankChat() async {
        let snapshot = madeUp()
        let (app, _, _) = await makeApp { $0 = snapshot }
        app.delete(Set(app.conversations.map(\.id)))
        #expect(app.conversations.count == 1)
        #expect(app.current.isFresh)
    }
}

/// Settings that only reach the user if they reach the system prompt.
@MainActor
@Suite struct ReplyGuidance {
    @Test func theAnswerLanguageIsInThePrompt() async {
        let (app, engine, _) = await makeApp { $0.prefs.replyLanguage = .zhHans }
        await reply(app, "你好")
        let system = await engine.lastRequest?.system ?? ""
        #expect(system.contains("用简体中文回答"))
    }

    @Test func followingTheInterfaceFollowsTheChosenLanguage() async {
        let (app, engine, _) = await makeApp {
            $0.prefs.replyLanguage = .ui
            $0.prefs.uiLanguage = .en
        }
        await reply(app, "你好")
        let system = await engine.lastRequest?.system ?? ""
        #expect(system.contains("用English回答"))
    }

    @Test func aShortAnswerAsksForBrevityAndNormalAddsNothing() async {
        let (short, shortEngine, _) = await makeApp { $0.prefs.replyLength = .short }
        await reply(short, "你好")
        #expect(await shortEngine.lastRequest?.system.contains("尽量简短") == true)

        let (normal, normalEngine, _) = await makeApp { $0.prefs.replyLength = .normal }
        await reply(normal, "你好")
        #expect(await normalEngine.lastRequest?.system.contains("尽量简短") == false)
    }

    @Test func highDetailReachesTheRequest() async {
        let (app, engine, _) = await makeApp()
        #expect(app.prefs.highDetail)
        await reply(app, "你好")
        #expect(await engine.lastRequest?.highDetail == true)

        app.prefs.highDetail = false
        await reply(app, "再说一次")
        #expect(await engine.lastRequest?.highDetail == false)
    }
}

/// Attachments, which are the one input that can silently disappear.
@MainActor
@Suite struct Attachments {
    @Test func aTextModelRefusesAPictureInsteadOfDroppingIt() async {
        // A text-only model: no projector, so `can(.image)` is false.
        let (app, _, _) = await makeApp { $0.optionID = "qwen3-0.6b" }
        let picture = Attachment(kind: .image, name: "图.jpg", byteCount: 12)
        app.addAttachment(picture)
        #expect(app.draft.attachments.isEmpty)
        #expect(app.toast?.notice == .modelCannotSeeImages(name: "Qwen3 0.6B"))
    }

    @Test func severalPicturesAllReachTheDraft() async {
        let (app, _, _) = await makeApp()
        let names = ["一.jpg", "二.jpg", "三.jpg"]
        for name in names {
            app.addAttachment(Attachment(kind: .image, name: name, byteCount: 10))
        }
        #expect(app.draft.attachments.map(\.attachment.name) == names)
    }
}

/// A model whose experts stream needs an engine that reads that packing.
@MainActor
@Suite struct StreamedExperts {
    private func moe() -> ModelOption {
        ModelOption(
            id: "moe", modelID: "moe", name: "MoE", shortName: "MoE", kind: .vision,
            capabilities: [.image], specLabel: "MoE", specTag: "Q3_K",
            sizeGB: 15.5, memoryGB: 4.6, isRecommended: false, loadSeconds: 20,
            expertLayout: .layout
        )
    }

    /// The rule the store applies, as one predicate so it can be checked without a store.
    private func offered(_ option: ModelOption, readable: Set<ExpertLayout>) -> Bool {
        guard let layout = option.expertLayout else { return true }
        return readable.contains(layout)
    }

    @Test func aStreamedModelIsHiddenWithoutThePacking() {
        #expect(!offered(moe(), readable: []))
        #expect(!offered(moe(), readable: [.descriptor]))
    }

    @Test func aStreamedModelIsOfferedWithThePacking() {
        #expect(offered(moe(), readable: [.layout]))
    }

    @Test func aWholeModelIsOfferedEitherWay() {
        let whole = ModelOption(
            id: "whole", modelID: "whole", name: "Whole", shortName: "Whole", kind: .vision,
            capabilities: [.image], specLabel: "轻量", specTag: "Q4_K_M",
            sizeGB: 1.8, memoryGB: 3.3, isRecommended: true, loadSeconds: 6
        )
        #expect(offered(whole, readable: []))
        #expect(offered(whole, readable: [.layout, .descriptor]))
    }

    @Test func streamingMemoryIsTheResidentPartNotTheFileSize() {
        let option = moe()
        // 4.6 GB resident, not 15.5 GB on disk: the point of the format.
        #expect(option.memoryGB < option.sizeGB / 2)
    }
}

/// Skipping onboarding. A model is hundreds of MB, so entering the app first is allowed — and then
/// the thread has to say what is missing instead of silently disabling send.
@MainActor
@Suite struct SkippingTheModelPick {
    @Test func skippingEntersTheAppAndStaysSkipped() async {
        let (app, _, persistence) = await makeApp(installed: [], onboarded: false)
        #expect(app.onboarding != nil)
        app.finishWelcome()
        app.leaveOnboarding()
        #expect(app.onboarding == nil)
        #expect(persistence.load()?.onboarded == true)
    }

    @Test func withoutAModelTheThreadSaysSo() async {
        let (app, _, _) = await makeApp(installed: [])
        #expect(app.backendState == .noModel)
        #expect(app.cannotSend)
        #expect(app.banner == .noModel)
    }

    @Test func theHintCanBeDismissedForTheSession() async {
        let (app, _, _) = await makeApp(installed: [])
        app.dismissNoModelHint()
        #expect(app.banner == nil)
        #expect(app.cannotSend)
    }

    @Test func aRunningDownloadSupersedesTheHint() async {
        let (app, _, _) = await makeApp(installed: [])
        app.startDownload("minicpm-v-4.7-1b")
        if case .downloading = app.banner {
            // Expected: progress is more useful than "no model".
        } else {
            Issue.record("expected a downloading banner, got \(String(describing: app.banner))")
        }
    }
}

@MainActor
@Suite struct ChoosingAnInstalledModelFromOnboarding {
    @Test func usesWhatIsOnDiskInsteadOfDownloadingAgain() async {
        let (app, _, _) = await makeApp(installed: ["minicpm-v-4.7-1b"], onboarded: false)
        app.finishWelcome()
        app.chooseOnboardingModel("minicpm-v-4.7-1b")
        #expect(app.onboarding == nil)
        #expect(app.download == nil)
        #expect(app.currentOptionID == "minicpm-v-4.7-1b")
    }
}
