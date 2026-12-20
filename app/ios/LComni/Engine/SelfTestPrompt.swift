import Foundation

/// Reads the `-engine-selftest` arguments. Kept apart from the engine so the test hook is obvious.
enum SelfTestPrompt {
    static func imagePath(arguments: [String]) -> String? {
        value(after: "-engine-selftest-image", in: arguments)
    }

    /// Every `-engine-selftest-image`, in order.
    ///
    /// A bare name is resolved against the app's Documents folder. The container path changes with
    /// every install, so passing an absolute one from a shell means looking it up first — and a test
    /// harness that is annoying to invoke is a test harness that stops being run.
    static func imagePaths(arguments: [String]) -> [String] {
        var found: [String] = []
        for (index, argument) in arguments.enumerated() where argument == "-engine-selftest-image" {
            guard arguments.indices.contains(index + 1) else { continue }
            let value = arguments[index + 1]
            if value.hasPrefix("-") { continue }
            found.append(value.hasPrefix("/") ? value : documentsFolder.appendingPathComponent(value).path(percentEncoded: false))
        }
        return found
    }

    private static var documentsFolder: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    /// Which installed model to run; the first one otherwise.
    static func model(arguments: [String]) -> String? {
        value(after: "-engine-selftest-model", in: arguments)
    }

    static func text(arguments: [String]) -> String {
        value(after: "-engine-selftest-text", in: arguments)
            ?? (imagePath(arguments: arguments) == nil ? "用一句话介绍你自己。" : "这张图里有什么？用一句话回答。")
    }

    /// `-vision-burn <rounds>`: encode one image N times with no LLM work, to price the ViT alone.
    static func visionBurnRounds(arguments: [String]) -> Int? {
        Int(value(after: "-vision-burn", in: arguments) ?? "")
    }

    /// `-engine-burn <seconds>`: keep generating until the deadline. A single short answer never
    /// heats the phone enough to throttle, so sustained load has to be asked for explicitly.
    static func burnSeconds(arguments: [String]) -> Int? {
        Int(value(after: "-engine-burn", in: arguments) ?? "")
    }

    /// `-engine-burn-tokens <n>`: per-round cap for the burn loop. Short rounds sample the rate
    /// more often, which is what makes the throttling curve visible.
    static func burnTokens(arguments: [String]) -> Int {
        Int(value(after: "-engine-burn-tokens", in: arguments) ?? "128") ?? 128
    }

    /// `-moe-bank <n>`: override the resident expert slot count. The app otherwise sizes the bank
    /// for prefill fan-out (`n_expert`), which hides what a smaller bank costs.
    ///
    /// Read straight from `ProcessInfo` rather than through `value(after:)`: the engine calls this
    /// off the main actor, and the whole type is main-actor isolated by the project's default.
    nonisolated static func moeBank(arguments: [String]) -> Int32? {
        guard let index = arguments.firstIndex(of: "-moe-bank"),
              arguments.indices.contains(index + 1) else { return nil }
        return Int32(arguments[index + 1])
    }

    /// `-moe-window <n>`: override the decode-cache slots per layer. The app's own estimate sizes for
    /// the mapped case and can overshoot the GPU wired limit on a 12 GB phone, so the cache has to be
    /// dialled from outside when measuring what it is worth.
    nonisolated static func moeWindow(arguments: [String]) -> Int32? {
        guard let index = arguments.firstIndex(of: "-moe-window"),
              arguments.indices.contains(index + 1) else { return nil }
        return Int32(arguments[index + 1])
    }

    /// `-moe-resident <n>`: after each layer's prefill, carry up to n of the experts it just
    /// used into that layer's decode window, so the next frame binds them from memory
    /// instead of reading the SSD again. Adjacent duplex frames share about two thirds of
    /// their routed experts, which is what makes this the single biggest prefill win.
    /// Requires a non-zero window; 0 (or absent) keeps the old behaviour.
    nonisolated static func moeResident(arguments: [String]) -> Int32? {
        guard let index = arguments.firstIndex(of: "-moe-resident"),
              arguments.indices.contains(index + 1) else { return nil }
        return Int32(arguments[index + 1])
    }

    /// `-moe-layers "31:192,18:192"`: per-layer window width, the format
    /// `llama_model::moe_layer_windows()` parses. Setting a layer's width to its full expert
    /// count makes that whole layer resident, so it never reads the SSD again.
    nonisolated static func moeLayers(arguments: [String]) -> String? {
        guard let index = arguments.firstIndex(of: "-moe-layers"),
              arguments.indices.contains(index + 1) else { return nil }
        return arguments[index + 1]
    }

    /// `-moe-profile`: print per-layer cumulative read volume, to decide which layers to
    /// make resident.
    nonisolated static func moeProfile(arguments: [String]) -> Bool {
        arguments.contains("-moe-profile")
    }

    /// `-moe-topk <n>`: cap the decode top-k uniformly, overriding the per-layer table for measurement.
    nonisolated static func moeTopK(arguments: [String]) -> Int32? {
        guard let index = arguments.firstIndex(of: "-moe-topk"),
              arguments.indices.contains(index + 1) else { return nil }
        return Int32(arguments[index + 1])
    }

    /// `-moe-topk-sweep 0,8,4,2`: rotate the decode top-k once per burn round. `0` means "leave the
    /// file's own per-layer table alone". Rotating inside one session is what makes the comparison
    /// survive thermal drift, which moves the same config by ~10% between back-to-back runs.
    nonisolated static func moeTopKSweep(arguments: [String]) -> [Int32] {
        guard let index = arguments.firstIndex(of: "-moe-topk-sweep"),
              arguments.indices.contains(index + 1) else { return [] }
        return arguments[index + 1]
            .split(separator: ",")
            .compactMap { Int32($0.trimmingCharacters(in: .whitespaces)) }
    }

    /// `-duplex-selftest <seconds>`: run the real-time duplex loop off the microphone for N seconds.
    /// Logs one line per 1-second unit (LISTEN/SPEAK + timing), which is the only honest way to tell
    /// whether the streaming pipeline keeps up with a 1-second clock.
    nonisolated static func duplexSeconds(arguments: [String]) -> Int? {
        guard let index = arguments.firstIndex(of: "-duplex-selftest"),
              arguments.indices.contains(index + 1) else { return nil }
        return Int(arguments[index + 1])
    }

    /// `-duplex-fixture <prefix> <n>`: feed N wav files instead of the microphone.
    /// Same `push_pcm` path as the live loop, but the content is fixed, so SPEAK units appear.
    ///
    nonisolated static func duplexFixture(arguments: [String]) -> (prefix: String, count: Int)? {
        guard let index = arguments.firstIndex(of: "-duplex-fixture"),
              arguments.indices.contains(index + 1) else { return nil }
        let raw = arguments[index + 1]
        var count = 36
        if arguments.indices.contains(index + 2), let n = Int(arguments[index + 2]) {
            count = n
        }
        let prefix: String
        if raw.hasPrefix("/") {
            prefix = raw
        } else {
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            prefix = (docs?.path ?? NSHomeDirectory()) + "/" + raw
        }
        return (prefix, count)
    }

    /// `-thinking` runs the selftest with 思考模式 on.
    static func thinking(arguments: [String] = ProcessInfo.processInfo.arguments) -> Bool {
        arguments.contains("-thinking")
    }

    /// `-download-base <url>` points the downloader at one host while debugging.
    static func downloadBase(arguments: [String]) -> String? {
        value(after: "-download-base", in: arguments)
    }

    /// `-download-selftest <option-id>` exercises the real downloader.
    static func download(arguments: [String]) -> String? {
        value(after: "-download-selftest", in: arguments)
    }

    /// `-onboarding <welcome|model|skip>`: land on a step of the first-run flow.
    static func onboarding(arguments: [String]) -> String? {
        value(after: "-onboarding", in: arguments)
    }

    /// `-remove-model <option-id>` deletes one installed model from the app container.
    static func removeModel(arguments: [String]) -> String? {
        value(after: "-remove-model", in: arguments)
    }

    /// `-use-model <option-id>` picks the model to switch to and answer with.
    static func useModel(arguments: [String]) -> String? {
        value(after: "-use-model", in: arguments)
    }

    /// `-les-selftest <gguf>` points the streamed-expert probe at a file.
    static func lesPath(arguments: [String]) -> String? {
        value(after: "-les-selftest", in: arguments)
    }

    /// `-attach-selftest N` attaches N pictures through the tray's path before sending.
    static func attachCount(arguments: [String]) -> Int {
        Int(value(after: "-attach-selftest", in: arguments) ?? "2") ?? 2
    }

    /// `-draft <text>` fills the composer, so its states can be screenshotted without typing.
    static func draft(arguments: [String]) -> String? {
        value(after: "-draft", in: arguments)
    }

    static func value(after flag: String, in arguments: [String]) -> String? {
        guard let index = arguments.firstIndex(of: flag), arguments.indices.contains(index + 1) else { return nil }
        let value = arguments[index + 1]
        return value.hasPrefix("-") ? nil : value
    }
}
