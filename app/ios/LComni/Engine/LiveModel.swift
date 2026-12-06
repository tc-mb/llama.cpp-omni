import Foundation
import LComniCore
import SwiftUI
import UIKit

extension AppModel {
    /// The real engine, unless `-stub` asks for the design placeholder.
    ///
    /// With no model installed the app lands on onboarding and downloads one. `-model-dir` adds a
    /// folder to read from in place, which is how the simulator runs a model off the Mac without
    /// copying it into the container.
    static func launching(arguments: [String] = ProcessInfo.processInfo.arguments) -> AppModel {
        if arguments.contains("-stub") { return .stubbed(arguments: arguments) }

        let dirs = modelRoots(arguments: arguments)
        var store = LocalModelStore(extraRoots: dirs.roots, exactDirs: dirs.exact)
        store.expertLayouts = LlamaEngine.expertLayouts
        let engine = LlamaEngine(store: store)
        return AppModel(
            localEngine: engine,
            modelStore: store,
            persistence: JSONFilePersistence()
        )
    }

    /// `-model-dir <path>` naming a folder of `.gguf` files adds exactly that folder; naming a
    /// folder of such folders scans inside it. Repeating the flag is allowed.
    struct ModelDirs {
        var exact: [URL] = []
        var roots: [URL] = []
    }

    static func modelRoots(arguments: [String]) -> ModelDirs {
        var dirs = ModelDirs()
        var index = arguments.startIndex
        while index < arguments.endIndex {
            if arguments[index] == "-model-dir", arguments.indices.contains(index + 1) {
                let url = URL(fileURLWithPath: arguments[index + 1], isDirectory: true)
                let contents = (try? FileManager.default.contentsOfDirectory(atPath: url.path(percentEncoded: false))) ?? []
                if contents.contains(where: { $0.lowercased().hasSuffix(".gguf") }) {
                    dirs.exact.append(url)
                } else {
                    dirs.roots.append(url)
                }
                index += 2
            } else {
                index += 1
            }
        }
        return dirs
    }
}

/// Command-line hooks so the engine and the downloader can be checked from
/// `simctl launch --console-pty` without tapping through the UI.
enum EngineSelfTest {
    /// Whether any step logged a failure, so `-selftest-exit` can turn that into an exit status.
    /// Every failure path in this type already writes a line beginning `FAIL`, so watching the
    /// log is enough and no call site has to remember to set a flag.
    nonisolated(unsafe) private(set) static var failureSeen = false

    private static func log(_ line: String) {
        if line.hasPrefix("FAIL") { failureSeen = true }
        // fputs, not FileHandle: a closed stderr would throw an ObjC exception and abort the app.
        fputs("SELFTEST \(line)\n", stderr)
    }

    /// The same store the app builds, so `-model-dir` works in the hooks too.
    private static func store(arguments: [String]) -> LocalModelStore {
        let dirs = AppModel.modelRoots(arguments: arguments)
        return LocalModelStore(extraRoots: dirs.roots, exactDirs: dirs.exact)
    }

    /// `-engine-selftest`: load the first (or named) installed model and generate one answer.
    static func run(arguments: [String]) async {
        // A benchmark outlives the display's idle timer: a Vision burn runs for minutes and a
        // Power Profiler recording needs the device awake for the whole run. Letting the screen
        // lock here does not slow the test down, it suspends the app and silently loses the
        // samples.
        await MainActor.run { UIApplication.shared.isIdleTimerDisabled = true }
        let store = store(arguments: arguments)
        let installed = await store.installed()
        log("models: \(installed)")
        // The smallest installed one by default: the catalog also lists models that were never fetched.
        let present = Set(installed)
        let smallest = await store.catalog(device: DeviceProfile(canRun: true))
            .filter { present.contains($0.id) }
            .min { $0.sizeGB < $1.sizeGB }?.id
        let id = SelfTestPrompt.model(arguments: arguments) ?? smallest ?? installed.first
        guard let id else {
            log("FAIL no model under \(LocalModelStore.defaultRoot.path(percentEncoded: false))")
            return
        }

        let engine = LlamaEngine(store: store)
        do {
            await engine.setContextLength(Preset.balanced.params!.nCtx)
            try await engine.load(optionID: id)
            log("loaded \(id)")
        } catch {
            log("FAIL load \(error)")
            return
        }

        var images: [PreparedImage] = []
        // `-engine-selftest-image` may repeat. A repeated flag is the only way to exercise what
        // happens with two or three pictures in one message.
        for path in SelfTestPrompt.imagePaths(arguments: arguments) {
            do {
                images.append(try await engine.prepareImage(URL(fileURLWithPath: path)))
                log("image \(path)")
            } catch {
                log("FAIL image \(error)")
                return
            }
        }
        log("images=\(images.count)")

        // `-vision-burn <rounds>`: price the ViT on its own, before anything else loads. Running it
        // after the LLM has warmed up leaves no headroom for the tower on a 12 GB phone, and jetsam
        // kills the process before the first sample.
        if let rounds = SelfTestPrompt.visionBurnRounds(arguments: arguments), rounds > 0,
           let image = SelfTestPrompt.imagePaths(arguments: arguments).first {
            do {
                let samples = try await engine.visionEncodeRounds(
                    image: URL(fileURLWithPath: image), rounds: rounds,
                    highDetail: arguments.contains("-high-detail"))
                if !samples.isEmpty {
                    let mean = samples.reduce(0, +) / Double(samples.count)
                    log(String(format: "vision burn summary: %d rounds, mean %.1f ms, min %.1f, max %.1f",
                               samples.count, mean, samples.min() ?? 0, samples.max() ?? 0))
                }
            } catch {
                log("FAIL vision burn \(error)")
            }
            // The caller asked for the ViT only; skip the LLM answer so memory stays bounded.
            if arguments.contains("-vision-only") { return }
        }

        let request = GenerateRequest(
            modelID: id,
            system: "你是一个耐心、直接的助手。回答简短，先说结论。",
            messages: [.init(role: .user, text: SelfTestPrompt.text(arguments: arguments), images: images)],
            params: Preset.balanced.params!,
            thinking: arguments.contains("-thinking"),
            highDetail: arguments.contains("-high-detail"),
            canRemember: false
        )

        var answer = ""
        do {
            var trace = ""
            for try await event in engine.generate(request) {
                switch event {
                case .text(let delta):
                    answer += delta
                case .reasoning(let delta):
                    trace += delta
                case .speed(let rate):
                    log(String(format: "speed %.1f tok/s", rate))
                case .done(let rate, let seconds):
                    log(String(format: "done %.1f tok/s in %.2fs", rate, seconds))
                default:
                    break
                }
            }
            if !trace.isEmpty { log("trace: \(trace.prefix(400))") }
            log("answer: \(answer)")
        } catch {
            log("FAIL generate \(error)")
        }
    }

    /// `-les-selftest <gguf>`: read a streamed-expert header through the engine, before trusting a
    /// 15 GB download. Prints whether the runtime is present and what the file declares.
    static func lesProbe(arguments: [String]) async {
        log("engine expert layouts=\(LlamaEngine.expertLayouts.map(\.rawValue).sorted())")
        guard let path = SelfTestPrompt.lesPath(arguments: arguments) else {
            log("FAIL no -les-selftest path")
            return
        }
        let streamed = LlamaEngine.streamsExperts(path)
        log("file declares streamed experts=\(streamed)")
        guard streamed else { return }
        // Load through the real path, so the slot bank, the packed-region take and the resident-only
        // mapping are all exercised — not just the header read.
        // The folder holding the file must look like an installed model: `model.gguf` + `mmproj.gguf`.
        let folder = URL(fileURLWithPath: path).deletingLastPathComponent()
        var store = LocalModelStore(extraRoots: [folder.deletingLastPathComponent()])
        store.expertLayouts = LlamaEngine.expertLayouts
        let engine = LlamaEngine(store: store)
        let optionID = folder.lastPathComponent
        do {
            try await engine.load(optionID: optionID)
            log("loaded \(optionID) with streamed experts")
        } catch {
            log("FAIL load \(optionID): \(error)")
        }
        await engine.unload()
    }

    /// `-attach-selftest N`: attaches N synthesised pictures through the same path the tray uses,
    /// then sends. Logs what reached the draft, the message, and the engine's own diagnostics (which
    /// print `images=N`), so a multi-image failure can be located in the right layer.
    @MainActor
    /// `-use-model <option-id>`: switch to an installed model and answer once. Used to prove a
    /// hand-dropped model actually runs, without tapping through the model list.
    static func useModel(_ model: AppModel, arguments: [String]) async {
        await model.start()
        guard let id = SelfTestPrompt.model(arguments: arguments) ?? SelfTestPrompt.useModel(arguments: arguments) else {
            log("FAIL no -use-model")
            return
        }
        log("switching to \(id) installed=\(model.installed.sorted())")
        let started = ContinuousClock.now
        model.setModel(id)
        for _ in 0..<1200 {
            try? await Task.sleep(for: .milliseconds(250))
            if model.loadedOptionID == id { break }
            if model.swapFailure != nil { log("FAIL load \(model.swapFailure!)"); return }
        }
        let waited = (ContinuousClock.now - started) / .seconds(1)
        log(String(format: "loaded=%@ in %.1fs banner=%@", model.loadedOptionID ?? "nil", waited, String(describing: model.banner)))
        guard model.loadedOptionID == id else { return }
        model.draftText = SelfTestPrompt.text(arguments: arguments)
        model.send()
        for _ in 0..<1800 {
            try? await Task.sleep(for: .milliseconds(250))
            if model.reply == nil, !model.isQueued { break }
        }
        let answer = model.current.items.compactMap { item -> String? in
            if case .assistant(let m) = item { return m.text } else { return nil }
        }.last ?? ""
        log("answer: \(answer)")
    }

    static func attach(_ model: AppModel, arguments: [String]) async {
        await model.start()
        if model.onboarding != nil {
            model.finishWelcome()
            model.leaveOnboarding()
        }
        let count = SelfTestPrompt.attachCount(arguments: arguments)
        let send = !arguments.contains("-attach-draft")
        log("attach count=\(count) send=\(send) installed=\(model.installed.sorted())")

        // Real files exercise the format problem the library has (HEIC); synthesised squares keep
        // the check runnable without any fixture on disk.
        let files = SelfTestPrompt.imagePaths(arguments: arguments)
        if !files.isEmpty {
            for path in files {
                do {
                    let attachment = try Files.store(pickedFile: URL(fileURLWithPath: path))
                    model.addAttachment(attachment)
                    log("added \(path) as \(attachment.name) bytes=\(attachment.byteCount) draft=\(model.draft.attachments.count)")
                } catch {
                    log("FAIL store \(path): \(error)")
                    return
                }
            }
        } else {
            for index in 0..<count {
                let name = "attach-\(index).png"
                guard let data = Self.square(index: index) else {
                    log("FAIL render \(name)")
                    return
                }
                guard let attachment = try? Files.storeImage(data: data, name: name) else {
                    log("FAIL store \(name)")
                    return
                }
                model.addAttachment(attachment)
                log("added \(name) bytes=\(data.count) draft=\(model.draft.attachments.count)")
            }
        }
        log("draft attachments=\(model.draft.attachments.count) processing=\(model.draft.attachments.filter(\.isProcessing).count)")
        guard send else { return }

        model.draftText = SelfTestPrompt.text(arguments: arguments)
        model.send()
        log("sent with attachments=\(model.current.items.last.flatMap { item -> Int? in if case .user(let m) = item { m.attachments.count } else { nil } } ?? -1)")

        for _ in 0..<600 {
            try? await Task.sleep(for: .milliseconds(200))
            if model.reply == nil, !model.isQueued { break }
        }
        let answer = model.current.items.compactMap { item -> String? in
            if case .assistant(let m) = item { return m.text } else { return nil }
        }.last ?? ""
        log("answer: \(answer)")
    }

    /// A numbered square, so a wrong number of pictures is visible in the answer, not just in logs.
    private static func square(index: Int) -> Data? {
        let side: CGFloat = 320
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: side, height: side))
        let image = renderer.image { context in
            let hues: [UIColor] = [.systemGreen, .systemOrange, .systemBlue, .systemPink, .systemPurple]
            hues[index % hues.count].setFill()
            context.fill(CGRect(x: 0, y: 0, width: side, height: side))
            let label = "\(index + 1)"
            let attributes: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 200, weight: .bold),
                .foregroundColor: UIColor.white,
            ]
            let size = label.size(withAttributes: attributes)
            label.draw(at: CGPoint(x: (side - size.width) / 2, y: (side - size.height) / 2), withAttributes: attributes)
        }
        return image.pngData()
    }

    /// Prints the live UIKit tree: the quickest way to tell whether a system bar actually exists.
    @MainActor
    private static func dumpWindows() {
        for scene in UIApplication.shared.connectedScenes {
            guard let windowScene = scene as? UIWindowScene else { continue }
            for window in windowScene.windows {
                walk(window, depth: 0)
            }
        }
    }

    @MainActor
    private static func walk(_ view: UIView, depth: Int) {
        guard depth < 14 else { return }
        let name = String(describing: type(of: view))
        guard depth < 4 || name.contains("TabBar") || name.contains("Toolbar") || name.contains("Button") || name.contains("Label") else {
            for child in view.subviews { walk(child, depth: depth + 1) }
            return
        }
        log("view \(String(repeating: "  ", count: depth))\(name) \(Int(view.frame.origin.x)),\(Int(view.frame.origin.y)) \(Int(view.frame.width))x\(Int(view.frame.height))")
        for child in view.subviews { walk(child, depth: depth + 1) }
    }

    /// `-dump-state`: what the rules layer actually loaded, for checking UI work headlessly.
    @MainActor
    static func dumpState(_ model: AppModel) async {
        await model.start()
        log("state onboarded=\(model.onboarding != nil ? "pending" : "done") device=\(model.device == nil ? "nil" : "ok")")
        log("state catalog=\(model.catalog.count) installed=\(model.installed.sorted()) current=\(model.currentOptionID ?? "-")")
        log("state conversations=\(model.conversations.count) currentID=\(model.currentID) items=\(model.current.items.count)")
        for option in model.catalog {
            log("state option \(option.id) name=\(option.name) kind=\(option.kind.rawValue) size=\(option.sizeGB)")
        }
        dumpWindows()
    }

    /// `-autosend`: drives the real `AppModel` once, so the rules layer → engine → streaming path
    /// is checked without tapping. Prints the reply text and the conversation item count.
    @MainActor
    static func autoSend(_ model: AppModel, arguments: [String]) async {
        await model.start()
        if model.onboarding != nil {
            model.finishWelcome()
            model.leaveOnboarding()
        }
        log("onboarded, model=\(model.currentOptionID ?? "nil") installed=\(model.installed.sorted())")

        model.draftText = SelfTestPrompt.text(arguments: arguments)
        model.send()
        log("sent, waiting")

        // The rules layer loads the model on demand, so a send first waits on `loadModel`. Poll
        // until a reply has actually started and then stopped, not just until `reply` is nil.
        // A reply can start and finish between two polls, so the end condition is "not answering
        // and the text stopped growing", not a transition of `reply`.
        var lastLength = -1
        var stableSteps = 0
        for step in 0..<1200 {
            let length = model.current.items.compactMap { item -> Int? in
                if case .assistant(let message) = item { return message.text.count }
                return nil
            }.last ?? 0
            if length > 0, length == lastLength { stableSteps += 1 } else { stableSteps = 0 }
            lastLength = length
            if model.reply == nil, length > 0, stableSteps >= 8 { break }
            if step % 40 == 0 {
                log("wait \(step): loaded=\(model.loadedOptionID ?? "-") queued=\(model.isQueued) reply=\(model.reply != nil) items=\(model.current.items.count) len=\(length)")
            }
            try? await Task.sleep(for: .milliseconds(250))
        }

        for item in model.current.items {
            switch item {
            case .user(let message):
                log("item user failed=\(message.failed) text=\(message.text.prefix(24))")
            case .assistant(let message):
                log("item assistant len=\(message.text.count) cut=\(String(describing: message.cut)) stopped=\(message.stopped) stats=\(message.stats != nil) model=\(message.modelName ?? "-")")
            default:
                log("item other")
            }
        }
        let answer = model.current.items.compactMap { item -> String? in
            if case .assistant(let message) = item { return message.text }
            return nil
        }.last ?? ""
        log("banner=\(model.backendState) items=\(model.current.items.count)")
        log("reply: \(answer)")
    }

    /// `-download-selftest <option-id>`: real download with a pause and resume in the middle.
    static func download(arguments: [String]) async {
        guard let id = SelfTestPrompt.download(arguments: arguments) else {
            log("FAIL -download-selftest needs an option id")
            return
        }
        // Probe first: separates "the app has no network" from "the downloader is wrong".
        if let probe = URL(string: "https://hf-mirror.com/api/models/Qwen/Qwen3-0.6B-GGUF") {
            do {
                let (data, response) = try await URLSession.shared.data(from: probe)
                log("probe \((response as? HTTPURLResponse)?.statusCode ?? -1) bytes=\(data.count)")
            } catch {
                log("probe FAILED \(error)")
            }
        }

        if let base = SelfTestPrompt.downloadBase(arguments: arguments) {
            // The path shape differs per host, so the kind has to be inferred from the URL rather
            // than assumed: a base pointed at a local `Range` server wants the Hub shape.
            let kind: DownloadHost.Kind = base.contains("modelscope.cn") ? .modelScope : .official
            ModelCatalog.hosts = [DownloadHost(base: base, kind: kind)]
            log("endpoint overridden to \(base) kind=\(kind)")
        }

        var store = LocalModelStore()
        store.bypassProxy = arguments.contains("-direct-network")
        log("downloading \(id) to \(LocalModelStore.defaultRoot.path(percentEncoded: false))")

        let handle = await store.download(optionID: id, allowsCellular: true)
        var lastPercent = -1
        var didPause = false
        for await update in handle.updates {
            let percent = Int(update.fraction * 100)
            if percent != lastPercent {
                log("\(percent)% \(update.status.rawValue)")
                lastPercent = percent
            }
            if update.status == .finished || update.status == .failed || update.status == .badFile { break }
            // One pause and resume proves the partial file is picked up again.
            if !didPause, update.status == .running, update.fraction > 0.15 {
                didPause = true
                log("pausing at \(percent)%")
                await handle.pause()
                try? await Task.sleep(for: .seconds(1))
                log("resuming")
                await handle.resume(allowsCellular: true)
            }
        }
        log("installed: \(await store.installed())")
    }
}
