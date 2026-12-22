#if DEBUG
import AppKit
import Foundation
import ImageIO
import SidelampDesign
import SidelampDuplexCore
import SwiftUI
import UniformTypeIdentifiers

// Xcode Preview harness (DEBUG only, stripped from Release).
// The store is driven through its real public API and real `RuntimeEvent`s emitted by a scripted runtime,
// so previews exercise the production state machine instead of hand-assembled view state.
// Everything stays in memory: nil persistence directories/URLs keep `I3`/zero-disk-write guarantees.

/// Scripted in-memory runtime: every command succeeds instantly and answers with deterministic events.
@MainActor
public final class PreviewRuntime: AssistantRuntime {
    public var capabilities: Set<RuntimeCapability> = Set(RuntimeCapability.allCases)
    public var supportsFiveTrack: Bool = true
    public var supportsTextOutput: Bool = true
    public var onEvent: (@MainActor (RuntimeEvent) -> Void)?
    /// Replies consumed in order by `sendTurnMessage`; falls back to a short canned answer.
    public var scriptedReplies: [String] = []
    /// Leaves the next reply streaming (no `turnCompleted`) to preview the generating state.
    public var holdsNextTurnOpen = false

    public init() {}

    public func emit(_ event: RuntimeEvent) { onEvent?(event) }

    public func loadBundle(_ request: BundleLoadRequest) async throws {
        emit(.bundleReady(modelName: request.modelFilename, helperFootprintBytes: nil))
    }

    public func unloadBundle() async throws { emit(.bundleUnloaded(helperFootprintBytes: nil)) }

    public func startLiveSession(_ request: SessionStartRequest) async throws {
        emit(.sessionReady(sessionID: request.sessionID, kv: nil, helperFootprintBytes: nil))
    }

    public func configureLiveSession(_ config: LiveSessionSystemConfig) async throws {}
    public func pushInputEvent(_ event: LiveInputEvent) async throws {}

    public func sendTurnMessage(_ request: TurnMessageRequest) async throws {
        let reply = scriptedReplies.isEmpty ? "好的，我在本机上处理完了。" : scriptedReplies.removeFirst()
        emit(.turnTextDelta(messageID: request.messageID, delta: reply, isThinking: false))
        if holdsNextTurnOpen {
            holdsNextTurnOpen = false
            return
        }
        emit(.turnCompleted(
            messageID: request.messageID,
            metrics: TurnMetrics(ttftMs: 180, tokensPerSec: 42, outputTokens: 96),
            footprintBytes: nil
        ))
    }

    public func pushAudioUnit(_ pcm16k: Data, imageJPEG: Data?, forceListen: Bool) async throws {}
    public func interrupt() async throws {}
    public func setForceListen(_ enabled: Bool) async throws {}
    public func updateLiveParams(listenProbScale: Double) async throws {}
    public func suspend() async throws {}
    public func resume() async throws {}
    public func finish() async throws {}
    public func abortAndTerminate() async {}
}

/// In-memory media host: reports capture truth changes, never touches hardware or disk.
@MainActor
public final class PreviewMediaHost: MediaHost {
    public var captureTruth = HardwareCaptureTruth()
    public var currentOutputRoute: AudioOutputRoute = .privateHeadphones
    public var onCaptureTruthChanged: (@MainActor (HardwareCaptureTruth) -> Void)?
    public var onRouteTransition: (@MainActor (AudioRouteTransition) -> Void)?
    public var onWaveSample: (@MainActor (WaveLevelSample) -> Void)?
    public var onCapturedAudioUnit: (@MainActor (Data) -> Void)?
    public var onPlayedFramesAdvanced: (@MainActor (_ unitSeq: UInt64, _ epoch: UInt64, _ playedFrames: UInt64) -> Void)?
    public var onDeskPresenceObservation: (@MainActor (DeskPresenceObservation) -> Void)?

    public init() {}

    private func setMic(_ on: Bool) {
        captureTruth.micCapturing = on
        onCaptureTruthChanged?(captureTruth)
    }

    private func setCamera(_ on: Bool) {
        captureTruth.cameraSending = on
        onCaptureTruthChanged?(captureTruth)
    }

    public func startAudioCapture(isTemporary: Bool) throws { setMic(true) }
    public func setMicMuted(_ muted: Bool) { setMic(!muted) }
    public func pauseAudioCapture() { setMic(false) }
    public func resumeAudioCapture() throws { setMic(true) }
    public func stopAudioCapture() { setMic(false) }
    public func enqueueModelPlayback(_ pcm24k: Data, unitSeq: UInt64, epoch: UInt64, isFinal: Bool) {}
    public func flushPlaybackImmediately() {}
    public func finalizeRecording() -> DualTrackRecordingRef? { nil }
    public func reclaimRecording(_ ref: DualTrackRecordingRef) {}
    public func startCameraPresenceSensing(deviceUniqueID: String?) throws { setCamera(true) }
    public func stopCameraPresenceSensing() { setCamera(false) }
}

/// Named product states a preview can start from.
public enum PreviewScenario: String, CaseIterable, Identifiable, Sendable {
    /// First launch: no model bundle loaded.
    case noModel
    /// Model loaded, first launch: empty Today / Ambient Stream, no topic chats.
    case ready
    /// Model loaded, Today stream with a day of history, topic chats and an inline reminder.
    case conversation
    /// `conversation` plus a topic reply still streaming.
    case generating
    /// Model loaded and a focused live voice session active.
    case live
    /// Continuous ambient listening right after the companion answered: the 对话中 window is open.
    case ambientConversation
    /// Continuous ambient listening with camera presence sensing active and user temporarily away from desk.
    case deskAway
    /// Ready state with a deterministic card-first due reminder active in the HUD and Today stream.
    case dueReminder
    /// O5 live session muted and dormant (zero idle ticking) after a text reply.
    case dormant
    /// O5 live session muted and actively streaming a text-only (`Writing`) reply.
    case writing
    /// O5 live session with completed, cancelled, diagnostic-only, and running tool-call rows (standard mode).
    case toolCalls
    /// Same as `toolCalls` with Developer Mode enabled (expanded diagnostics & boundary keyframe preview).
    case toolCallsDev

    public var id: String { rawValue }
}

@MainActor
public enum PreviewFixtures {
    /// 64 GiB keeps every memory-fit gate open (32 GiB+ UMA baseline).
    public static let deviceMemoryBytes: UInt64 = 64 << 30

    /// Builds a store whose synchronous state already matches `scenario`;
    /// run `seedAsync(_:into:)` afterwards for the parts that need the async store API.
    public static func makeStore(_ scenario: PreviewScenario) -> DuplexSessionStore {
        makeStore(scenario, platformVerified: Set(RuntimeCapability.allCases))
    }

    public static func makeStore(
        _ scenario: PreviewScenario,
        platformVerified: Set<RuntimeCapability>
    ) -> DuplexSessionStore {
        let runtime = PreviewRuntime()
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: PreviewMediaHost(),
            platformVerified: platformVerified,
            selectedModel: scenario == .generating || scenario == .conversation ? ModelCatalog.text15B : ModelCatalog.omni5,
            deviceMemoryBytes: deviceMemoryBytes
        )
        store.hardwareProfile = DeviceHardwareProfile(chipName: "Apple M5 Max", physicalMemoryBytes: deviceMemoryBytes)
        if scenario == .toolCallsDev {
            store.isDeveloperMode = true
        }
        guard scenario != .noModel else { return store }
        runtime.emit(.bundleReady(modelName: store.selectedModel.displayName, helperFootprintBytes: nil))
        if scenario == .conversation || scenario == .generating {
            seedAmbientHistory(into: store)
        }
        return store
    }

    /// Async part of a scenario (topic chats, reminders, live session). Idempotent per fresh store.
    public static func seedAsync(_ scenario: PreviewScenario, into store: DuplexSessionStore) async {
        guard let runtime = store.runtime as? PreviewRuntime else { return }
        switch scenario {
        case .noModel, .ready:
            return
        case .conversation, .generating:
            await seedTopicChats(into: store, runtime: runtime, leaveStreaming: scenario == .generating)
            _ = try? await store.reminders.scheduleReminder(
                title: "把评审意见同步给设计组",
                contextSnippet: "下午评审会提到的三处改动",
                tier: .shortContextual,
                fireAt: .now.addingTimeInterval(20 * 60),
                conversationID: store.ambientStreamID,
                conversationIsAmbientStream: true
            )
        case .live:
            try? await store.startLiveSession()
        case .ambientConversation:
            try? await store.startAmbientListeningSession()
            runtime.emit(.decision(kind: .speak, text: "在的，你说。", kv: nil, metrics: nil))
            runtime.emit(.decision(kind: .listen, text: "", kv: nil, metrics: nil))
        case .deskAway:
            try? await store.startAmbientListeningSession()
            try? store.setPresenceSensingEnabled(true)
            let now = Date.now
            store.applyDeskPresenceObservation(DeskPresenceObservation(personDetected: false, observedAt: now.addingTimeInterval(-30)))
            store.applyDeskPresenceObservation(DeskPresenceObservation(personDetected: false, observedAt: now))
        case .dueReminder:
            let now = Date.now
            _ = try? await store.scheduleReminder(
                title: "看构建结果",
                contextSnippet: "刚才说 5 分钟后提醒",
                tier: .shortContextual,
                fireAt: now.addingTimeInterval(-5),
                conversationID: store.ambientStreamID,
                now: now.addingTimeInterval(-300)
            )
            _ = store.evaluateDueRemindersWithDelivery(now: now)
        case .dormant:
            try? await store.startLiveSession(startMuted: true)
            runtime.emit(.decision(
                kind: .listenWithTail,
                text: "好的，麦克风已静音待命。随时输入文字，我会直接回复文字。",
                kv: nil,
                metrics: nil,
                unitSeq: 1,
                epoch: store.currentEpoch,
                outputMode: .text
            ))
        case .writing:
            try? await store.startLiveSession(startMuted: true)
            runtime.emit(.decision(
                kind: .speak,
                text: "已收到你的文字提问。正在整理今天的重点事项：\n\n1. 主窗口底部输入框已合并为单一容器\n2. 关麦后默认仅返回纯文字，不开启麦克风",
                kv: nil,
                metrics: nil,
                unitSeq: 1,
                epoch: store.currentEpoch,
                outputMode: .text
            ))
        case .toolCalls, .toolCallsDev:
            store.isDeveloperMode = (scenario == .toolCallsDev)
            await seedToolCalls(into: store, runtime: runtime)
        }
    }

    private static func seedToolCalls(into store: DuplexSessionStore, runtime: PreviewRuntime) async {
        let keyframePath = ensureSampleBoundaryFramePath()
        let keyframeData = keyframePath.flatMap { try? Data(contentsOf: URL(fileURLWithPath: $0)) }
        let registry = LocalToolRegistry()
        registry.register(LocalToolDescriptor(
            name: "get_current_time",
            description: "Return local time.",
            parametersJSONSchema: #"{"type":"object","properties":{}}"#
        )) { _ in
            .succeeded(outputJSON: #"{"iso8601":"2026-12-16T15:00:00+08:00","timezone":"Asia/Shanghai","weekday":"Wednesday"}"#)
        }
        registry.register(LocalToolDescriptor(
            name: "capture_screen_still",
            description: "Capture main display frame.",
            parametersJSONSchema: #"{"type":"object","properties":{"display":{"type":"string"}}}"#,
            requiredChannel: .screen
        )) { _ in
            .succeeded(outputJSON: #"{"display":"main","width":1440,"height":900}"#, imageJPEG: keyframeData)
        }
        registry.register(LocalToolDescriptor(
            name: "read_calendar_events",
            description: "Read upcoming calendar events.",
            parametersJSONSchema: #"{"type":"object","properties":{"days":{"type":"integer"}}}"#
        )) { _ in
            LocalToolResult(status: .cancelled, errorMessage: "用户发起了新提问。")
        }
        registry.register(LocalToolDescriptor(
            name: "search_history",
            description: "Search earlier conversation history.",
            parametersJSONSchema: #"{"type":"object","properties":{"query":{"type":"string"}}}"#
        )) { _ in
            try await Task.sleep(for: .seconds(120))
            return .succeeded(outputJSON: #"{"matches":[]}"#)
        }
        store.attachToolRegistry(registry)
        store.onPersistBoundaryFrame = { _, _, _, _, _ in
            keyframePath.map { PersistedBoundaryFrame(asset: nil, filePath: $0) }
        }
        try? await store.startLiveSession(startMuted: true)
        let epoch = store.currentEpoch

        runtime.emit(.decision(
            kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 1, epoch: epoch, outputMode: .text,
            toolCall: RuntimeToolCall(
                callID: "call_time_1", name: "get_current_time",
                argumentsJSON: "{}", rawJSON: #"{"name":"get_current_time","arguments":{}}"#,
                originUnit: 1, epoch: epoch, status: .valid, midTurnSkipped: false, rewrittenToListen: false
            )
        ))
        await waitForToolSettled(store)

        runtime.emit(.decision(
            kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 2, epoch: epoch, outputMode: .text,
            toolCall: RuntimeToolCall(
                callID: "call_screen_2", name: "capture_screen_still",
                argumentsJSON: #"{"display":"main"}"#, rawJSON: #"{"name":"capture_screen_still","arguments":{"display":"main"}}"#,
                originUnit: 2, epoch: epoch, status: .valid, midTurnSkipped: false, rewrittenToListen: true
            )
        ))
        await waitForToolSettled(store)

        runtime.emit(.decision(
            kind: .listenWithTail,
            text: "现在是下午三点，已查看你的主屏幕内容。",
            kv: nil, metrics: nil, unitSeq: 3, epoch: epoch, outputMode: .text
        ))

        runtime.emit(.decision(
            kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 4, epoch: epoch, outputMode: .text,
            toolCall: RuntimeToolCall(
                callID: "call_cal_3", name: "read_calendar_events",
                argumentsJSON: #"{"days":1}"#, rawJSON: #"{"name":"read_calendar_events","arguments":{"days":1}}"#,
                originUnit: 4, epoch: epoch, status: .valid, midTurnSkipped: false, rewrittenToListen: false
            )
        ))
        await waitForToolSettled(store)

        runtime.emit(.decision(
            kind: .speak, text: "正在继续核对历史记录。", kv: nil, metrics: nil, unitSeq: 5, epoch: epoch, outputMode: .text,
            toolCall: RuntimeToolCall(
                callID: "call_skip_4", name: "read_clipboard",
                argumentsJSON: "{}", rawJSON: #"{"name":"read_clipboard","arguments":{}}"#,
                originUnit: 5, epoch: epoch, status: .midTurnSkipped, midTurnSkipped: true, rewrittenToListen: false
            )
        ))
        runtime.emit(.decision(kind: .listenWithTail, text: "", kv: nil, metrics: nil, unitSeq: 6, epoch: epoch, outputMode: .text))

        runtime.emit(.decision(
            kind: .listen, text: "", kv: nil, metrics: nil, unitSeq: 7, epoch: epoch, outputMode: .text,
            toolCall: RuntimeToolCall(
                callID: "call_hist_5", name: "search_history",
                argumentsJSON: #"{"query":"评审"}"#, rawJSON: #"{"name":"search_history","arguments":{"query":"评审"}}"#,
                originUnit: 7, epoch: epoch, status: .valid, midTurnSkipped: false, rewrittenToListen: false
            )
        ))
    }

    private static func waitForToolSettled(_ store: DuplexSessionStore) async {
        for _ in 0..<100 where store.isToolRunning {
            try? await Task.sleep(for: .milliseconds(5))
        }
    }

    /// Writes a tiny synthetic boundary keyframe image in the ephemeral temp directory for preview/test rendering.
    public static func ensureSampleBoundaryFramePath() -> String? {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("sidelamp-preview-boundary-frame.jpg")
        if FileManager.default.fileExists(atPath: url.path) {
            return url.path
        }
        let width = 240
        let height = 140
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        ctx.setFillColor(CGColor(red: 0.95, green: 0.94, blue: 0.91, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        ctx.setFillColor(CGColor(red: 0.16, green: 0.45, blue: 0.40, alpha: 0.85))
        ctx.fill(CGRect(x: 18, y: 88, width: 120, height: 26))
        ctx.setFillColor(CGColor(red: 0.25, green: 0.27, blue: 0.30, alpha: 0.25))
        ctx.fill(CGRect(x: 18, y: 60, width: 196, height: 14))
        ctx.fill(CGRect(x: 18, y: 38, width: 152, height: 12))
        guard let cgImage = ctx.makeImage(),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else {
            return nil
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return url.path
    }

    private static func seedAmbientHistory(into store: DuplexSessionStore) {
        let model = store.selectedModel
        let calendar = Calendar.current
        func today(_ hour: Int, _ minute: Int) -> Date {
            calendar.date(bySettingHour: hour, minute: minute, second: 0, of: .now) ?? .now
        }
        let exchanges: [(TurnMessage.Role, String, Date)] = [
            (.user, "早上好，帮我看一下今天的安排。", today(9, 5)),
            (.assistant, "早上好。今天上午有一个设计评审，下午三点和工程组对齐发布节奏。要我先把评审要点整理出来吗？", today(9, 6)),
            (.user, "好，顺便提醒我午饭后回邮件。", today(11, 40)),
            (.assistant, "已记下：**午饭后回邮件**。评审要点：\n\n1. 主窗口双栏布局保持不变\n2. HUD 胶囊只显示状态与捕获\n3. 诊断窗独立于主窗口", today(11, 41)),
        ]
        for (role, text, date) in exchanges {
            store.conversation.appendToAmbientStream(TurnMessage(
                role: role, modelID: model.id, modelShortName: model.shortName, text: text, createdAt: date
            ))
        }
    }

    private static func seedTopicChats(into store: DuplexSessionStore, runtime: PreviewRuntime, leaveStreaming: Bool) async {
        let topics: [(prompt: String, reply: String)] = [
            ("SwiftUI 里怎么让浮动面板按内容自适应宽度？",
             "用 `ControlWidthVStack` 包裹内容，再给可变宽度的子视图加 `drivesStackWidth()`，面板就会跟随最宽的控件，而不必写死尺寸。"),
            ("帮我把这段会议纪要压成三条要点。",
             "1. 发布推迟一周，优先修复语音中断\n2. HUD 去掉输入框\n3. 下周三前完成设置页八个分组"),
        ]
        for (index, topic) in topics.enumerated() {
            try? store.createNewConversation()
            runtime.scriptedReplies = [topic.reply]
            runtime.holdsNextTurnOpen = leaveStreaming && index == topics.count - 1
            store.draftText = topic.prompt
            try? await store.sendDraftMessage()
        }
        if !leaveStreaming {
            try? store.selectAmbientStream()
        }
    }
}

/// Simulated download transport: kept partials and verification results per profile, progress over time.
public final class PreviewDownloadTransport: ModelDownloadTransport, @unchecked Sendable {
    private let lock = NSLock()
    private var partial: [String: Int64]
    private var failingVerifications: [String: Int]
    private var installed: Set<String>
    /// Fraction of the file streamed per 100 ms tick.
    private let step: Double

    public init(
        partial: [String: Int64] = [:],
        failingVerifications: [String: Int] = [:],
        installed: Set<String> = [],
        step: Double = 0.01
    ) {
        self.partial = partial
        self.failingVerifications = failingVerifications
        self.installed = installed
        self.step = step
    }

    public var inMemoryInstalledProfileIDs: Set<String> {
        lock.withLock { installed }
    }

    public func partialBytes(for manifest: ModelDownloadManifest) async -> Int64 {
        lock.withLock { partial[manifest.profileID] ?? 0 }
    }

    public func availableDiskBytes() async -> Int64? { 84_500_000_000 }

    public func download(
        _ manifest: ModelDownloadManifest,
        progress: @escaping @Sendable (Int64) -> Void,
        record: @escaping @Sendable (NetworkTransferRecord) -> Void
    ) async throws {
        let id = manifest.profileID
        let total = manifest.totalBytes
        let stride = max(1, Int64(Double(total) * step))
        record(NetworkTransferRecord(purpose: .sourceProbe, host: "models.example", file: id, bytes: 0))
        while true {
            let received = lock.withLock { () -> Int64 in
                let next = min(total, (partial[id] ?? 0) + stride)
                partial[id] = next
                return next
            }
            progress(received)
            if received >= total { break }
            do {
                try await Task.sleep(for: .milliseconds(100))
            } catch {
                throw CancellationError()
            }
        }
        record(NetworkTransferRecord(purpose: .modelDownload, host: "models.example", file: id, bytes: total))
    }

    public func verify(_ manifest: ModelDownloadManifest) async throws -> Bool {
        lock.withLock {
            let remaining = failingVerifications[manifest.profileID] ?? 0
            failingVerifications[manifest.profileID] = max(0, remaining - 1)
            return remaining == 0
        }
    }

    public func install(_ manifest: ModelDownloadManifest) async throws {
        lock.withLock {
            partial[manifest.profileID] = nil
            installed.insert(manifest.profileID)
        }
    }

    public func removePartial(_ manifest: ModelDownloadManifest) async {
        lock.withLock { partial[manifest.profileID] = nil }
    }
}

extension ModelSwitcherDirectoryAccess {
    /// Preview inventory: MiniCPM-Omni-5 and MiniCPM-V 4.7 35B on disk; the rest download.
    @MainActor public static var preview: ModelSwitcherDirectoryAccess { ModelSwitcherDirectoryAccess(readFiles: {
        [ModelCatalog.omni5.id: .downloaded, ModelCatalog.vision35B.id: .downloaded]
    }) }
}

extension PreviewFixtures {
    /// Manifests sized from the catalog estimates, with a placeholder source so downloads can run.
    public static var downloadManifests: [ModelDownloadManifest] {
        ModelCatalog.all.filter { $0.availabilityNote == nil }.map { profile in
            ModelDownloadManifest(
                profileID: profile.id,
                files: [ModelDownloadFile(path: "\(profile.id).gguf",
                                          bytes: Int64(profile.totalDiskSizeBytes))],
                sources: [URL(string: "https://models.example/\(profile.id)")!]
            )
        }
    }

    /// A download center showing the main states: OCR paused with a kept partial, MiniCPM5 running,
    /// MiniCPM-V 4.7 1B after a first failed verification.
    public static func makeDownloadCenter(store: DuplexSessionStore) -> ModelDownloadCenter {
        ModelDownloadCenter(
            manifests: downloadManifests,
            transport: PreviewDownloadTransport(
                partial: [ModelCatalog.ocr10.id: 420_000_000, ModelCatalog.text15B.id: 3_480_000_000,
                          ModelCatalog.vision1B.id: 2_000_000_000],
                failingVerifications: [ModelCatalog.vision1B.id: 1],
                step: 0.002
            ),
            networkLog: NetworkActivityLog(),
            isOffline: { [weak store] in store?.offlineMode ?? false }
        )
    }

    public static func seedDownloads(_ center: ModelDownloadCenter) async {
        await center.refreshKeptPartials()
        await center.start(ModelCatalog.text15B.id)
        await center.start(ModelCatalog.vision1B.id)
    }
}

/// Hosts preview content on a scenario-seeded store with an explicit theme.
public struct PreviewStage<Content: View>: View {
    @State private var store: DuplexSessionStore
    @State private var downloads: ModelDownloadCenter
    @State private var seeded = false
    private let scenario: PreviewScenario
    private let surfaceID: String
    private let accentID: String
    private let appearance: AppAppearance
    private let content: (DuplexSessionStore) -> Content

    public init(
        _ scenario: PreviewScenario = .conversation,
        surface surfaceID: String = SurfaceCatalog.defaultID,
        accent accentID: String = ModelAccentCatalog.defaultID,
        appearance: AppAppearance = .system,
        @ViewBuilder content: @escaping (DuplexSessionStore) -> Content
    ) {
        let store = PreviewFixtures.makeStore(scenario)
        _store = State(initialValue: store)
        _downloads = State(initialValue: PreviewFixtures.makeDownloadCenter(store: store))
        self.scenario = scenario
        self.surfaceID = surfaceID
        self.accentID = accentID
        self.appearance = appearance
        self.content = content
    }

    public var body: some View {
        content(store)
            .environment(\.modelDownloads, downloads)
            .sidelampTheme(surfaceID: surfaceID, accentID: accentID, appearance: appearance)
            .task {
                guard !seeded else { return }
                seeded = true
                await PreviewFixtures.seedAsync(scenario, into: store)
                await PreviewFixtures.seedDownloads(downloads)
            }
    }
}

/// Renders `content` once per surface × model accent for one color scheme.
/// Uses per-cell environment values (not `preferredColorScheme`, which is window-wide).
public struct PreviewThemeMatrix<Content: View>: View {
    private let colorScheme: ColorScheme
    private let content: () -> Content

    public init(_ colorScheme: ColorScheme = .light, @ViewBuilder content: @escaping () -> Content) {
        self.colorScheme = colorScheme
        self.content = content
    }

    public var body: some View {
        Grid(horizontalSpacing: 12, verticalSpacing: 12) {
            GridRow {
                Color.clear.gridCellUnsizedAxes([.horizontal, .vertical])
                ForEach(ModelAccentCatalog.all) { accent in
                    Text(accent.name).font(.caption).foregroundStyle(.secondary)
                }
            }
            ForEach(SurfaceCatalog.all) { surface in
                GridRow {
                    Text(surface.name).font(.caption).foregroundStyle(.secondary)
                    ForEach(ModelAccentCatalog.all) { accent in
                        content()
                            .padding(10)
                            .sidelampPaperBackground()
                            .environment(\.sidelampTheme, .palette(surfaceID: surface.id, accentID: accent.id))
                    }
                }
            }
        }
        .padding(16)
        .environment(\.colorScheme, colorScheme)
    }
}

/// Preview-only stand-in for the App's `MacMainWindowView`: same two-column split and principal toolbar item,
/// without App-target controllers (model directories, companion panel, settings routing).
public struct PreviewMainWindow: View {
    @State private var displayMode: WorkspaceDisplayMode = .conversation
    @State private var showsModelSwitcher = false
    @State private var pinnedIDs: Set<UUID> = []
    private let store: DuplexSessionStore

    public init(store: DuplexSessionStore) { self.store = store }

    public var body: some View {
        NavigationSplitView {
            ConversationSidebarView(
                store: store,
                pinnedIDs: $pinnedIDs,
                // No-op routes keep the sidebar footer (settings gear, resource popover) identical to the App.
                onOpenPerformanceMonitor: {},
                onOpenModelLibrary: {},
                onOpenSettings: {},
                onNewConversation: { isTemporary in try? store.createNewConversation(isTemporary: isTemporary) },
                onToggleTemporary: { try? store.toggleTemporaryConversation() },
                onDeleteConversation: { _ in }
            )
            .navigationSplitViewColumnWidth(min: 208, ideal: 236, max: 280)
        } detail: {
            LiveWorkspaceView(
                store: store,
                displayMode: $displayMode,
                showsModelSwitcher: $showsModelSwitcher,
                onChooseModelDirectory: { _ in }
            )
            .navigationSplitViewColumnWidth(min: 520, ideal: 940)
        }
        .frame(minWidth: 820, minHeight: 540)
        .toolbar {
            ToolbarItem(placement: .principal) {
                WorkspaceStatusMenu(store: store, activeSceneTitle: LS("日常伴侣"),
                                    sceneTitles: PersonaPresetItem.defaults.map(\.localizedTitle),
                                    onSelectScene: { _ in }) { showsModelSwitcher = true }
            }
        }
    }
}
#endif
