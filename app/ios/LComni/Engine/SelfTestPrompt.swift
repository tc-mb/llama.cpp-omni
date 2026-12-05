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
