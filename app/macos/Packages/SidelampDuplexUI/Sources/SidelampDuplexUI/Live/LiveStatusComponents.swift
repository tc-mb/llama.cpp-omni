import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

struct LiveTurnBadge: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    var showsCaptureDot: Bool = true
    var showsElapsed: Bool = true
    /// Content-sized hosts (the companion HUD) keep a constant badge width: the status word reserves the widest
    /// entry of `statusVocabulary`, the light/spinner shares one slot, and the 对话中 marker is left to the host.
    var reservesWidth: Bool = false

    /// Every status word `statusWord` can produce for the current locale, except per-tool progress lines,
    /// which truncate to this reservation.
    static var statusVocabulary: [String] {
        LocalizedVocabularyCache.list("LiveTurnBadge.status") {
            LiveTurnState.allCases.map(RuntimeCopy.turnStatus) + [
                LS("正在准备…"), LS("未在听"), LS("正在停下…"), LS("已静音"),
                LS("按住说话"), RuntimeCopy.presenceModeTitle(.continuousAmbient), ToolCallPresentation.runningStatus(for: nil),
            ]
        }
    }

    private var statusWord: String {
        if !store.isLiveNonEnded {
            return store.hasPendingFirstRequest ? LS("正在准备…") : LS("未在听")
        }
        if store.lifecycle == .active && store.live.isInterrupting { return LS("正在停下…") }
        if store.isToolRunning {
            return ToolCallPresentation.runningStatus(for: store.activeToolCall)
        }
        if store.isWriting || store.turnState == .writing {
            return RuntimeCopy.turnStatus(.writing)
        }
        let isAmbient = store.liveSessionKind == .ambientListening
        if store.isDormant {
            return store.live.usesPushToListen && !isAmbient ? LS("按住说话") : LS("已静音")
        }
        if store.turnState == .listening && !store.micOn && !store.visionChannel.isSendingFrames {
            return store.live.usesPushToListen && !isAmbient ? LS("按住说话") : LS("已静音")
        }
        // 持续倾听 answers only when called; its listening state keeps its own name, distinct from a call's 聆听中.
        if isAmbient && store.turnState == .listening { return RuntimeCopy.presenceModeTitle(.continuousAmbient) }
        return RuntimeCopy.turnStatus(store.turnState)
    }

    private var turnLightColor: Color {
        if !store.isLiveNonEnded {
            return store.hasPendingFirstRequest ? theme.amber : theme.ink3
        }
        if store.isToolRunning || store.isWriting { return theme.jade }
        if store.isDormant { return theme.ink3 }
        switch store.turnState {
        case .preparing, .paused, .restarting: return theme.amber
        case .userSpeaking, .overlap: return theme.ink
        case .listening, .thinking, .writing, .responding, .forceListen: return theme.jade
        case .away: return theme.jade.opacity(0.55)
        }
    }

    /// 对话中 marks the ambient conversation-active window: follow-ups need no addressing until it fades.
    /// A focused call is a conversation throughout, so it carries no marker.
    private var showsConversationMarker: Bool {
        !reservesWidth && store.lifecycle == .active && store.liveSessionKind == .ambientListening && store.isConversationActive
    }

    private var showsSpinner: Bool {
        store.isToolRunning || store.hasPendingFirstRequest || store.live.isInterrupting
    }

    private var formattedElapsed: String {
        String(format: "%02d:%02d", store.elapsedSeconds / 60, store.elapsedSeconds % 60)
    }

    var body: some View {
        HStack(spacing: 6) {
            if showsCaptureDot && store.isActivelyCapturing {
                StatusDot(theme.cinnabar)
            }
            if reservesWidth {
                // One slot for light and spinner, sized by the spinner, so neither swap moves the word.
                ZStack {
                    ProgressView()
                        .controlSize(.mini)
                        .opacity(showsSpinner ? 1 : 0)
                    if !showsSpinner { StatusDot(turnLightColor) }
                }
                ReservedWidthText(statusWord, reserving: Self.statusVocabulary)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.primary)
            } else {
                if showsSpinner {
                    ProgressView()
                        .controlSize(.mini)
                } else {
                    StatusDot(turnLightColor)
                }
                Text(statusWord).font(.caption.weight(.medium)).foregroundStyle(.primary)
            }
            if showsConversationMarker {
                Text(L("对话中"))
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(theme.jade)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 1)
                    .background(theme.jadeSoft.opacity(0.8), in: .capsule)
                    .help(L("这段时间内接着说不用叫它"))
                    .transition(.opacity)
            }
            if store.isLiveNonEnded && showsElapsed {
                Text(formattedElapsed).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
        .animation(.easeOut(duration: 0.6), value: showsConversationMarker)
        .fixedSize(horizontal: true, vertical: false)
    }
}

struct LiveWaveformStrip: View {
    private static let idleBars = Array(repeating: WaveBarSample(you: 0.06, model: 0.06), count: 160)
    let store: DuplexSessionStore
    let style: DualTrackWaveformView.Style
    /// Calm (dimmed) baseline while the microphone is off, not only while paused.
    var dimsWhenMuted = false

    var body: some View {
        let raw = store.waveSamples
        let bars = raw.isEmpty
            ? Self.idleBars
            : raw.map { WaveBarSample(you: $0.you, model: $0.model, overlap: $0.overlap, frameTick: $0.frameTick) }
        DualTrackWaveformView(samples: bars, style: style,
                              isPaused: store.lifecycle != .active
                                  || store.turnState == .away
                                  || store.isDormant
                                  || store.isWriting
                                  || (dimsWhenMuted && !store.micOn && store.turnState != .thinking && store.turnState != .responding))
    }
}

/// Fills the main window while a live call has no transcript yet: a large dual-track waveform,
/// one plain status sentence and at most one hint about what the user can do right now.
struct LivePresenceStage: View {
    @Environment(\.sidelampTheme) private var theme
    @Environment(\.sidelampMetrics) private var metrics
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let store: DuplexSessionStore
    let isPushToListen: Bool

    /// Whether the active live session already has something to show in the conversation flow.
    static func sessionHasContent(_ store: DuplexSessionStore) -> Bool {
        guard let session = store.activeLiveSessionUUID else { return false }
        return store.timeline.contains { item in
            guard case .liveEntry(let entry) = item, entry.sessionID == session else { return false }
            switch entry.kind {
            case .gap:
                return false
            case .toolCall(let record):
                return store.isDeveloperMode || !ToolCallPresentation.isDiagnosticOnly(record)
            case .model, .userSpeech, .userNote:
                return true
            }
        }
    }

    private var isMicOff: Bool { (store.turnState == .listening || store.isDormant) && !store.micOn }

    /// Only an attentive, open microphone breathes; muted, dormant, writing, or paused stays still.
    private var isBreathing: Bool {
        store.lifecycle == .active && !store.isDormant && !store.isWriting
            && (store.turnState == .thinking || (store.turnState == .listening && store.micOn))
    }

    private var headline: String {
        if store.lifecycle == .paused { return LS("已暂停") }
        if store.live.isInterrupting { return LS("正在停下…") }
        if store.isToolRunning { return ToolCallPresentation.runningStatus(for: store.activeToolCall) }
        if store.isWriting || store.turnState == .writing { return RuntimeCopy.turnStatus(.writing) }
        if store.isDormant { return isPushToListen ? LS("按住说话") : LS("已静音") }
        if isMicOff { return isPushToListen ? LS("按住说话") : LS("已静音") }
        return RuntimeCopy.turnStatus(store.turnState)
    }

    static func hint(for store: DuplexSessionStore, isPushToListen: Bool, isMicOff: Bool) -> String? {
        if store.lifecycle == .paused { return nil } // The pause banner in the control bar explains why.
        if store.isToolRunning || store.isWriting { return nil }
        if store.isDormant {
            return isPushToListen
                ? LS("松开后停止收音，回答会继续播放。")
                : LS("输入问题即可纯文字回复，或点击麦克风开口。")
        }
        if isMicOff {
            return isPushToListen ? LS("松开后停止收音，回答会继续播放。") : LS("点击麦克风图标恢复。")
        }
        return switch store.turnState {
        case .listening:
            if isPushToListen { LS("说完就松开。") }
            else { store.autoBargeInEnabled ? LS("说完后自动回应，可随时打断。") : LS("说完后自动回应。") }
        case .responding:
            if isPushToListen { nil }
            else { store.autoBargeInEnabled ? LS("可直接开口打断。") : LS("点「停下」可打断回答。") }
        case .forceListen: LS("说完后再回应。")
        case .away:
            store.supportsReminders
                ? LS("回到桌前会自动恢复，到点提醒改走系统通知。")
                : LS("回到桌前会自动恢复。")
        default: nil
        }
    }

    private var hint: String? {
        Self.hint(for: store, isPushToListen: isPushToListen, isMicOff: isMicOff)
    }

    var body: some View {
        VStack(spacing: 10) {
            // Narrowed to about half the reading column so the stage reads as a calm presence, not a meter.
            LiveWaveformStrip(store: store, style: .stage, dimsWhenMuted: true)
                .frame(maxWidth: metrics.readingMaxWidth / 2)
                .modifier(BreathingModifier(isActive: isBreathing && !reduceMotion))
            VStack(spacing: 6) {
                Text(headline)
                    .font(.title3.weight(.semibold))
                    .foregroundStyle(theme.ink)
                    .contentTransition(.opacity)
                if let hint {
                    Text(hint)
                        .font(.callout)
                        .foregroundStyle(theme.ink2)
                        .transition(.opacity)
                }
            }
            .multilineTextAlignment(.center)
            .animation(.smooth, value: headline)
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.updatesFrequently)
        }
        .padding(.horizontal, 40)
        .frame(maxWidth: .infinity)
    }
}

/// A slow, slight vertical swell (about 4 s per breath). Callers turn it off for Reduce Motion.
private struct BreathingModifier: ViewModifier {
    let isActive: Bool

    func body(content: Content) -> some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30, paused: !isActive)) { context in
            // 0…1 on a 4 s sine: inhale → exhale.
            let phase = (sin(context.date.timeIntervalSinceReferenceDate * .pi / 2) + 1) / 2
            content
                .scaleEffect(x: 1, y: isActive ? 1 + 0.15 * phase : 1, anchor: .center)
                .opacity(isActive ? 0.75 + 0.25 * phase : 1)
        }
    }
}

struct LivePauseBanner: View {
    @Environment(\.sidelampTheme) private var theme
    let store: DuplexSessionStore
    var compact: Bool = false
    let onFailure: ((String) -> Void)?
    @State private var isResuming = false

    private var message: String {
        switch store.pauseReason {
        case .headphoneUnplugged:
            LS("耳机断开了，已暂停。回答不会突然外放，确认后再继续。")
        case .thermalCritical:
            LS("设备太热，已暂停。等它降温后再继续。")
        case .lowBattery:
            LS("电量快用完了，已暂停。接上电源后可点继续。")
        case .screenLocked:
            LS("屏幕锁定了，已暂停。点继续恢复。")
        case .idleTimeout:
            LS("很久没听到声音，已暂停。点继续后才会重新开始。")
        case .appInterrupted:
            LS("通话被打断，已暂停。点继续恢复。")
        case .userPaused, nil:
            if store.liveSessionKind == .ambientListening { LS("持续倾听已暂停，点继续恢复。") }
            else if store.isVoiceSession { LS("通话已暂停，点继续恢复。") }
            else { LS("已暂停，点继续后可接着输入。") }
        }
    }

    private var actionTitle: String {
        store.pauseReason == .headphoneUnplugged ? LS("外放继续") : LS("继续")
    }

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "pause.circle.fill").foregroundStyle(theme.amber)
            Text(message)
                .font(.caption)
                .foregroundStyle(compact ? AnyShapeStyle(.secondary) : AnyShapeStyle(theme.ink))
                .lineLimit(3)
                .frame(maxWidth: .infinity, alignment: .leading)
                .layoutPriority(1)
            Button(isResuming ? LS("正在恢复…") : actionTitle) {
                guard !isResuming else { return }
                isResuming = true
                Task {
                    defer { isResuming = false }
                    do {
                        if store.requiresManualPresenceResume {
                            try await store.confirmResumePresenceAfterHardBrake()
                        } else {
                            try await store.userResumeFromPause()
                        }
                    } catch {
                        onFailure?(error.localizedDescription)
                    }
                }
            }
            .sidelampProminentPill()
            .controlSize(.small)
            .disabled(isResuming || store.currentPressure == .critical)
        }
        .padding(compact ? 8 : 10)
        .sidelampCard(fill: theme.amberSoft, borderColor: theme.amber.opacity(0.4))
    }
}
