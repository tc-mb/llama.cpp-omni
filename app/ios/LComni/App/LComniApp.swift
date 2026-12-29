import LComniCore
import SwiftUI

@main
struct LComniApp: App {
    // Live engine when a model is installed, the design stub otherwise. See LComni/Engine/.
    @State private var model = AppModel.launching()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(model)
                .task {
                    // The stored preference is the source of truth; `AppleLanguages` is the copy the
                    // OS reads. Writing it here keeps them together even after a reinstall.
                    model.prefs.uiLanguage.apply()
                    let arguments = ProcessInfo.processInfo.arguments
                    // QA hook: land on a settings page without tapping through the app.
                    // `-open-settings` lands where the gear goes; the others go one level in.
                    // `-open-settings privacy` (any `SettingsPage` raw value) lands one level in.
                    let opened: SettingsPage? = if arguments.contains("-open-models") {
                        .models
                    } else if let i = arguments.firstIndex(of: "-open-settings") {
                        arguments.indices.contains(i + 1) ? SettingsPage(rawValue: arguments[i + 1]) ?? .index : .index
                    } else {
                        nil
                    }
                    if let opened {
                        await model.start()
                        model.settingsRoute = opened
                    }
                    // `-onboarding model` jumps to the model step, `-onboarding skip` does what the
                    // skip button does. Both exist so the flow can be screenshotted from a clean
                    // install without tapping.
                    if let step = SelfTestPrompt.onboarding(arguments: arguments) {
                        await model.start()
                        switch step {
                        case "model": model.finishWelcome()
                        case "skip":
                            model.finishWelcome()
                            model.leaveOnboarding()
                        case "choose":
                            model.finishWelcome()
                            if let id = model.currentOptionID { model.chooseOnboardingModel(id) }
                        default: break
                        }
                    }
                    // Every launch-argument hook below drives the engine with a canned prompt or
                    // edits the container. None of it belongs in a shop build, so the whole block
                    // is compiled out of Release rather than left reachable behind a flag.
                    #if DEBUG
                    if arguments.contains("-dump-state") {
                        await EngineSelfTest.dumpState(model)
                    } else if let text = SelfTestPrompt.draft(arguments: arguments) {
                        // `-draft <text>` fills the composer, so its filled/enabled states can be
                        // screenshotted without typing into the simulator.
                        await model.start()
                        model.draftText = text
                    } else if SelfTestPrompt.download(arguments: arguments) != nil {
                        await EngineSelfTest.download(arguments: arguments)
                    } else if arguments.contains("-autosend") {
                        await EngineSelfTest.autoSend(model, arguments: arguments)
                    } else if let id = SelfTestPrompt.removeModel(arguments: arguments) {
                        // `-remove-model <option-id>`: delete an installed model from the container.
                        // The same path the 模型 page's 移除 uses, so nothing is left half-deleted.
                        await model.start()
                        model.removeModel(id)
                        try? await Task.sleep(for: .seconds(2))
                    } else if arguments.contains("-use-model") {
                        await EngineSelfTest.useModel(model, arguments: arguments)
                    } else if arguments.contains("-les-selftest") {
                        await EngineSelfTest.lesProbe(arguments: arguments)
                    } else if arguments.contains("-mem-ceiling") {
                        let args = arguments
                        Task.detached(priority: .userInitiated) {
                            await EngineSelfTest.memoryCeiling(arguments: args)
                        }
                    } else if arguments.contains("-mem-report") {
                        let args = arguments
                        Task.detached(priority: .userInitiated) {
                            await EngineSelfTest.memoryReport(arguments: args)
                        }
                    } else if arguments.contains("-read-bw") {
                        let args = arguments
                        Task.detached(priority: .userInitiated) {
                            await EngineSelfTest.readBandwidth(arguments: args)
                        }
                    } else if arguments.contains("-dit-probe") {
                        let args = arguments
                        Task.detached(priority: .userInitiated) {
                            await EngineSelfTest.ditProbe(arguments: args)
                        }
                    } else if arguments.contains("-ane-probe") {
                        let args = arguments
                        Task.detached(priority: .userInitiated) {
                            await EngineSelfTest.aneProbe(arguments: args)
                        }
                    } else if arguments.contains("-duplex-selftest") {
                        let args = arguments
                        Task.detached(priority: .userInitiated) {
                            await EngineSelfTest.duplexRun(arguments: args)
                        }
                    } else if arguments.contains("-mic-probe") {
                        let args = arguments
                        Task.detached(priority: .userInitiated) {
                            await EngineSelfTest.micProbe(arguments: args)
                        }
                    } else if await attachSelfTest(model, arguments: arguments) {
                        // its own body is `#if DEBUG`
                    } else if await photoSelfTest(model, arguments: arguments) {
                        // same
                    } else if await composerSelfTest(model, arguments: arguments) {
                        // same
                    } else if arguments.contains("-engine-selftest") {
                        await EngineSelfTest.run(arguments: arguments)
                    }
                    #endif
                }
        }
    }
}

/// `-enter-selftest` drives the composer's Return path. Debug only: the body is what gets compiled
/// out, so a Release build never references `ComposerSelfTest`.
@MainActor
private func composerSelfTest(_ model: AppModel, arguments: [String]) async -> Bool {
    #if DEBUG
    guard arguments.contains("-enter-selftest") else { return false }
    await ComposerSelfTest.run(model)
    return true
    #else
    return false
    #endif
}

/// `-photos-selftest` drives the recent-photos strip's data path. Debug only.
@MainActor
private func photoSelfTest(_ model: AppModel, arguments: [String]) async -> Bool {
    #if DEBUG
    guard arguments.contains("-photos-selftest") else { return false }
    await ComposerSelfTest.photos(model)
    return true
    #else
    return false
    #endif
}

/// `-attach-selftest N` drives the multi-image path end to end. Debug only.
@MainActor
private func attachSelfTest(_ model: AppModel, arguments: [String]) async -> Bool {
    #if DEBUG
    guard arguments.contains("-attach-selftest") || arguments.contains("-attach-draft") else { return false }
    await EngineSelfTest.attach(model, arguments: arguments)
    return true
    #else
    return false
    #endif
}
