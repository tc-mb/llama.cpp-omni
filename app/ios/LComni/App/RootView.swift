import LComniCore
import SwiftUI

struct RootView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.scenePhase) private var scenePhase
    @State private var duplexPreview: DuplexController?

    var body: some View {
        @Bindable var model = model
        ZStack {
            // Locked, the content is not built at all. Covering it would hide the pixels only: VoiceOver could still
            // read and tap the conversation underneath. This also closes panels that were open on it.
            if model.isLocked {
                LockView()
            } else if model.device == nil {
                Color.clear
            } else if ProcessInfo.processInfo.arguments.contains("-markdown-selftest") {
                // QA: the reply typography, with no model and no download. Screenshot this to check
                // block spacing, quote bars and list rhythm against the reference app.
                MarkdownSelftest()
            } else if (ProcessInfo.processInfo.arguments.contains("-duplex")
                      || ProcessInfo.processInfo.arguments.contains("-duplex-live")),
                      let controller = duplexPreview {
                // QA: land straight on the duplex screen, so its layout and states can be
                DuplexVoiceView().environment(controller)
            } else if model.onboarding != nil {
                OnboardingView()
            } else {
                MainView()
            }
        }
        .privacyCovered()
        .overlay(alignment: .bottom) {
            if model.onboarding != nil { ToastView() }
        }
        .sheet(item: $model.exportFile) { file in
            ShareSheet(url: file.url)
        }
        .task {
            // `-engine-selftest` drives the engine on its own. Starting the app's model here would
            // load a second model into the same process, and the two loads race on the
            // process-global MoE env (`LLAMA_MOE_DECODE_WINDOW` / prefetch) — the symptom is a
            // selftest that silently runs with the decode window off, or an OOM when both fit their
            // own windows into one budget.
            if !ProcessInfo.processInfo.arguments.contains("-engine-selftest"),
               !ProcessInfo.processInfo.arguments.contains("-duplex-selftest"),
               !ProcessInfo.processInfo.arguments.contains("-mic-probe"),
               !ProcessInfo.processInfo.arguments.contains("-ane-probe") {
                await model.start()
            }
            if (ProcessInfo.processInfo.arguments.contains("-duplex")
                || ProcessInfo.processInfo.arguments.contains("-duplex-live")),
               duplexPreview == nil {
                let controller = DuplexController()
                duplexPreview = controller
                if ProcessInfo.processInfo.arguments.contains("-duplex-live") {
                    let preferred = model.loadedOptionID ?? model.currentOptionID
                    Task { await DuplexLauncher.start(controller, model: model, preferredID: preferred) }
                }
            }
            if ProcessInfo.processInfo.arguments.contains("-duplex-shot") {
                DuplexShot.run()
            }
            if ProcessInfo.processInfo.arguments.contains("-camera-selftest") { CameraCapture.selfTest() }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background {
                model.didEnterBackground()
            } else if phase == .active {
                model.didBecomeActive()
            }
        }
    }
}

/// Keeps content out of the app switcher and out of recordings when those settings are on.
/// Sheets sit above the root, so each one carries this too; there it also stands in for the lock.
private struct PrivacyCover: ViewModifier {
    @Environment(AppModel.self) private var model
    @Environment(\.scenePhase) private var scenePhase
    let coversLock: Bool

    private var isCovered: Bool {
        (scenePhase != .active && model.prefs.hidePreview) || (model.isScreenCaptured && model.prefs.coverWhileRecording) || (coversLock && model.isLocked)
    }

    func body(content: Content) -> some View {
        content.overlay {
            if isCovered {
                ZStack {
                    Rectangle().fill(.background)
                    BrandMark().frame(width: 56, height: 56)
                }
                .ignoresSafeArea()
                .accessibilityHidden(true)
            }
        }
    }
}

extension View {
    func privacyCovered(inSheet: Bool = false) -> some View {
        modifier(PrivacyCover(coversLock: inSheet))
    }
}

/// Only the mark and the way in, per the privacy design. Asks by itself once, then waits for the button.
private struct LockView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        ZStack {
            Rectangle().fill(.background)
            VStack(spacing: 24) {
                BrandMark().frame(width: 56, height: 56)
                Button("解锁") { Task { await model.unlock() } }
                    .prominentGlassButton()
                    .controlSize(.large)
            }
        }
        .ignoresSafeArea()
        .task { await model.unlock() }
    }
}

#Preview {
    RootView().environment(PreviewData.model())
}
