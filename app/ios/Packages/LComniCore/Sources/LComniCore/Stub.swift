import Foundation

/// Runs no model. It behaves like a real engine (loading waits, replies stream and cancel),
/// so every UI path works now and stays unchanged when the real engine replaces it.
public struct StubOptions: Sendable {
    public var canRun = true
    public var reachable = true
    /// The next load of anything fails with `outOfMemory`.
    public var failNextLoad = false
    public var loadDelay = Duration.seconds(2)
    public var tokenDelay = Duration.milliseconds(36)
    /// Swaps the unconnected services for the demo ones, so the screens behind them can be walked.
    public var demoServices = false
    public var conditions: [DeviceCondition] = []
    public var lockPasses = true

    public init() {}

    /// `-stub nogpu,offline,oom` as a launch argument opens those states. `services` connects the demo
    /// services, and `capture`, `hot`, `lockfail` add their states to it.
    public init(arguments: [String]) {
        guard let flag = arguments.firstIndex(of: "-stub"), arguments.indices.contains(flag + 1) else { return }
        let names = arguments[flag + 1].split(separator: ",")
        canRun = !names.contains("nogpu")
        reachable = !names.contains("offline")
        failNextLoad = names.contains("oom")
        demoServices = names.contains("services")
        if names.contains("capture") { conditions.append(.screenCaptured(true)) }
        if names.contains("hot") { conditions.append(.thermal(.hot)) }
        // `slow` stretches each token so a mid-reply screen can be photographed: at the default
        // 36 ms a stub reply is over before a screenshot can be taken.
        if names.contains("slow") { tokenDelay = .milliseconds(400) }
        lockPasses = !names.contains("lockfail")
    }

    public static let instant: StubOptions = {
        var options = StubOptions()
        options.loadDelay = .zero
        options.tokenDelay = .zero
        return options
    }()
}

public actor StubEngine: Engine {
    private var options: StubOptions

    /// The last request it was asked to answer. The stub is already a test double; recording the
    /// request is what lets the rules tests check what actually reaches the model.
    public private(set) var lastRequest: GenerateRequest?

    public init(options: StubOptions = StubOptions()) { self.options = options }

    public func setFailNextLoad(_ fail: Bool) { options.failNextLoad = fail }
    public func setReachable(_ reachable: Bool) { options.reachable = reachable }

    public func probe() -> DeviceProfile {
        DeviceProfile(canRun: options.canRun, isResponding: options.reachable, memoryGB: 8, freeStorageGB: 38)
    }

    public func load(optionID: String) async throws {
        try await Task.sleep(for: options.loadDelay)
        if options.failNextLoad {
            options.failNextLoad = false
            throw EngineError.outOfMemory
        }
    }

    public func unload() {}

    private func record(_ request: GenerateRequest) { lastRequest = request }

    public func prepareImage(_ file: URL) async throws -> PreparedImage {
        try await Task.sleep(for: options.loadDelay / 2)
        return PreparedImage()
    }

    public nonisolated func generate(_ request: GenerateRequest) -> AsyncThrowingStream<GenerationEvent, any Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                await self.record(request)
                let options = await self.options
                guard options.reachable else {
                    continuation.finish(throwing: EngineError.unavailable)
                    return
                }
                let asked = request.messages.last?.text ?? ""
                let started = ContinuousClock.now
                do {
                    let refused = asked.hasPrefix("记住") && !request.canRemember
                    for word in refused ? "现在不能写入记忆，这条我记不下来。" : Self.placeholder(for: asked) {
                        try await Task.sleep(for: options.tokenDelay)
                        continuation.yield(.text(delta: String(word)))
                    }
                    if !refused { for event in Self.cards(for: asked) { continuation.yield(event) } }
                    let seconds = (ContinuousClock.now - started) / .seconds(1)
                    continuation.yield(.done(tokensPerSecond: 40, seconds: seconds))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private static func placeholder(for asked: String) -> String {
        "这是占位回答，推理后端还没接入。\n\n你刚才说的是：**\(asked.prefix(40))**"
    }

    /// Phrases that open the event paths a real model would decide on by itself.
    private static func cards(for asked: String) -> [GenerationEvent] {
        if asked.hasPrefix("记住") { return [.memory(text: String(asked.dropFirst(2)))] }
        if asked.contains("提醒我") { return [.action(kind: .notify, when: "每天 09:00", text: asked)] }
        if asked.contains("备忘") { return [.action(kind: .memo, when: nil, text: asked)] }
        if asked.contains("写长点") { return [.cut(reason: .length)] }
        return []
    }
}

public actor StubModelStore: ModelStore {
    private var saved: Set<String>
    private let file: URL?
    private let tick: Duration

    /// Sizes are placeholders; the real store reads the hardware and returns what fits. One entry
    /// per model, like the real catalog: a quantization is not something the user picks.
    public static let placeholderCatalog = [
        ModelOption(id: "minicpm-v-4.7-1b", modelID: "minicpm-v-4.7-1b", name: "MiniCPM-V 4.7 1B", shortName: "V 4.7 1B", kind: .vision, capabilities: [.image, .video], specLabel: "轻量", specTag: "Q4_K_M", sizeGB: 1.8, memoryGB: 3.3, isRecommended: true, loadSeconds: 6),
        ModelOption(id: "minicpm-v-4.7-35b", modelID: "minicpm-v-4.7-35b", name: "MiniCPM-V 4.7 35B", shortName: "V 4.7 35B", kind: .vision, capabilities: [.image, .video], specLabel: "完整", specTag: "Q4_K_M", sizeGB: 21, memoryGB: 29, isRecommended: false, loadSeconds: 30),
        ModelOption(id: "qwen3-0.6b", modelID: "qwen3-0.6b", name: "Qwen3 0.6B", shortName: "Qwen3 0.6B", kind: .text, capabilities: [], specLabel: "轻量", specTag: "Q8_0", sizeGB: 0.64, memoryGB: 1.8, isRecommended: false, loadSeconds: 3),
    ]

    public init(file: URL? = nil, installed: [String] = [], tick: Duration = .milliseconds(120)) {
        self.file = file
        self.tick = tick
        let stored = file.flatMap { try? Data(contentsOf: $0) }.flatMap { try? JSONDecoder().decode([String].self, from: $0) }
        saved = Set(stored ?? installed)
    }

    public func catalog(device: DeviceProfile) -> [ModelOption] {
        guard let memory = device.memoryGB else { return Self.placeholderCatalog }
        return Self.placeholderCatalog.filter { $0.memoryGB <= memory }
    }

    public func installed() -> [String] { saved.sorted() }

    public func download(optionID: String, allowsCellular: Bool) -> any DownloadHandle {
        let handle = StubDownload(tick: tick) { [weak self] in await self?.finish(optionID) }
        Task { await handle.run() }
        return handle
    }

    public func remove(optionID: String) {
        saved.remove(optionID)
        store()
    }

    /// The stub has no files on disk, so nothing is ever half-downloaded.
    public func partial(optionID: String) -> Int64 { 0 }

    public func discardPartial(optionID: String) {}

    private func finish(_ optionID: String) {
        saved.insert(optionID)
        store()
    }

    private func store() {
        guard let file, let data = try? JSONEncoder().encode(saved.sorted()) else { return }
        try? data.write(to: file, options: .atomic)
    }
}

actor StubDownload: DownloadHandle {
    nonisolated let updates: AsyncStream<DownloadUpdate>
    private let continuation: AsyncStream<DownloadUpdate>.Continuation
    private let tick: Duration
    private let onFinish: @Sendable () async -> Void
    private var fraction = 0.0
    private var task: Task<Void, Never>?

    init(tick: Duration, onFinish: @escaping @Sendable () async -> Void) {
        (updates, continuation) = AsyncStream.makeStream()
        self.tick = tick
        self.onFinish = onFinish
    }

    func run() {
        task?.cancel()
        task = Task {
            while fraction < 1, !Task.isCancelled {
                try? await Task.sleep(for: tick)
                guard !Task.isCancelled else { return }
                fraction = min(1, fraction + 0.01)
                continuation.yield(DownloadUpdate(fraction: fraction, status: .running))
            }
            guard !Task.isCancelled else { return }
            continuation.yield(DownloadUpdate(fraction: 1, status: .verifying))
            try? await Task.sleep(for: tick * 8)
            await onFinish()
            continuation.yield(DownloadUpdate(fraction: 1, status: .finished))
            continuation.finish()
        }
    }

    func pause() {
        task?.cancel()
        continuation.yield(DownloadUpdate(fraction: fraction, status: .paused))
    }

    func resume(allowsCellular: Bool) { run() }

    func cancel() {
        task?.cancel()
        continuation.finish()
    }
}
