import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

struct WorkspaceReplayPresentation {
    let bridge: WorkspaceReplayBridge
    let progress: RecordingPlaybackProgress?
    let fallbackRecordingID: DualTrackRecordingRef.ID?
    let fallbackSamples: [WaveBarSample]
}

/// Replay card for one live session. Labels describe the tracks this recording actually holds (you + Sidelamp),
/// never the current retention settings.
struct WorkspaceReplayCard: View {
    @Environment(\.sidelampTheme) private var theme
    let recording: DualTrackRecordingRef
    let conversationID: ConversationSummary.ID
    let replay: WorkspaceReplayPresentation
    let isLive: Bool
    let isDeveloperMode: Bool

    private var active: RecordingPlaybackProgress? { replay.progress?.recordingID == recording.id ? replay.progress : nil }
    private var isPlaying: Bool { active?.isPlaying == true }
    private var duration: Double { active?.durationSeconds ?? Double(recording.durationSeconds) }

    private var headerTitle: String { LS("通话录音 · \(workspaceClock(Double(recording.durationSeconds)))") }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Label(headerTitle, systemImage: "waveform")
                    .font(.subheadline.weight(.medium)).monospacedDigit().foregroundStyle(theme.ink)
                Spacer(minLength: 6)
                if recording.trackIndex?.microphoneSeconds != 0 { transcriptionControl }
            }

            Text(trackDescription)
                .font(.caption)
                .foregroundStyle(theme.ink2)

            if case .unavailable(let reason) = recording.transcriptionState {
                Text(reason).font(.caption).foregroundStyle(theme.ink2).fixedSize(horizontal: false, vertical: true)
            }

            HStack(spacing: 10) {
                if let toggle = replay.bridge.toggleReplay {
                    Button { toggle(recording) } label: {
                        Image(systemName: isPlaying ? "pause.fill" : "play.fill").frame(width: 12, height: 12)
                    }
                    .sidelampProminentPill()
                    .controlSize(.small)
                    .accessibilityLabel(isPlaying ? LS("暂停通话录音") : LS("播放通话录音"))
                    .disabled(isLive)
                }
                WorkspaceReplayWaveform(
                    recording: recording,
                    replay: replay,
                    progress: active?.progress ?? 0,
                    duration: duration,
                    onSeek: seek
                )
                Text("\(workspaceClock(active?.elapsedSeconds ?? 0)) / \(workspaceClock(duration))")
                    .font(.caption.monospacedDigit()).foregroundStyle(theme.ink2).fixedSize()
            }

            if let brief = technicalBrief {
                Text(brief).font(.caption2.monospaced()).monospacedDigit().foregroundStyle(theme.ink2)
                    .lineLimit(1).help(brief)
            }
        }
        .padding(12)
        .sidelampCard()
    }

    private var technicalBrief: String? {
        guard isDeveloperMode, let summary = recording.summary else { return nil }
        let latency = summary.unitTotalP50Ms.map { LS("单元 P50 \(InstrumentText.ms($0))") }
            ?? summary.decisionP50Ms.map { LS("决策 P50 \(InstrumentText.ms($0))") }
        let metrics = [summary.firstAudioMs.map { LS("首音 \(InstrumentText.ms($0))") }, latency,
                       summary.kvPeakUsed.map { LS("KV 峰值 \($0.formatted())") },
                       summary.unitTotalP95Ms.map { LS("单元 P95 \(InstrumentText.ms($0))") },
                       summary.decisionP95Ms.map { LS("决策 P95 \(InstrumentText.ms($0))") },
                       summary.totalUnits.map { LS("实时单元 \($0.formatted())") },
                       summary.speakUnits.map { LS("回应单元 \($0.formatted())") },
                       summary.listenUnits.map { LS("倾听单元 \($0.formatted())") },
                       summary.listenWithTailUnits.map { LS("带尾音倾听 \($0.formatted())") },
                       summary.droppedTurns.map { LS("丢弃轮次 \($0.formatted())") }]
        let fields = Array(metrics.compactMap { $0 }.prefix(3))
        guard !fields.isEmpty else { return nil }
        return fields.joined(separator: " · ")
    }

    private var seek: ((Double) -> Void)? {
        guard !isLive, let seek = replay.bridge.seekReplay else { return nil }
        return { seek(recording, $0, nil) }
    }

    private var trackDescription: String {
        guard let index = recording.trackIndex else { return LS("本机录音") }
        switch (index.microphoneSeconds > 0, index.modelSeconds > 0) {
        case (true, true): return LS("已保存麦克风与模型音轨")
        case (true, false): return LS("仅保存了麦克风音轨")
        case (false, true): return LS("仅保存了模型音轨")
        case (false, false): return LS("未保存麦克风或模型音轨")
        }
    }

    @ViewBuilder private var transcriptionControl: some View {
        switch recording.transcriptionState {
        case .idle: transcriptionButton(LS("转写我的语音"))
        case .transcribing:
            HStack(spacing: 5) {
                ProgressView().controlSize(.small)
                Text(L("转写中…")).font(.caption).foregroundStyle(theme.ink2)
            }
        case .completed:
            Text(L("已转写")).font(.caption).foregroundStyle(theme.ink2)
        case .unavailable:
            transcriptionButton(LS("重试转写"))
        }
    }

    private func transcriptionButton(_ title: String) -> some View {
        let isDisabled = isLive || replay.bridge.transcribeRecording == nil
        return Button(title) { replay.bridge.transcribeRecording?(conversationID, recording) }
            .buttonStyle(.plain).font(.caption).foregroundStyle(isDisabled ? theme.ink3 : theme.jade)
            .padding(.horizontal, 4).padding(.vertical, 2).sidelampHoverHighlight(cornerRadius: 5)
            .disabled(isDisabled)
    }
}

struct WorkspaceReplayWaveform: View {
    let recording: DualTrackRecordingRef
    let replay: WorkspaceReplayPresentation
    var progress: Double = 0
    var duration: Double? = nil
    var onSeek: ((Double) -> Void)? = nil
    @State private var loaded: [WaveBarSample] = []

    private var samples: [WaveBarSample] {
        let raw: [WaveBarSample]
        if let peaks = recording.waveformPeaks, !peaks.isEmpty {
            raw = peaks.map { .init(you: $0.you, model: $0.model, overlap: $0.overlap, frameTick: $0.frameTick) }
        } else if replay.fallbackRecordingID == recording.id, !replay.fallbackSamples.isEmpty {
            raw = replay.fallbackSamples
        } else {
            raw = loaded
        }
        return raw
    }

    var body: some View {
        DualTrackWaveformView(samples: samples, style: .replay(progress: progress), durationSeconds: duration, onSeek: onSeek)
            .task(id: recording.id) {
                loaded = []
                if samples.isEmpty, let load = replay.bridge.waveformSamples {
                    let result = await load(recording)
                    if !Task.isCancelled { loaded = result }
                }
            }
    }
}

/// The pinned replay bar's position: drag or click anywhere to jump there, including stretches without
/// transcript. Seeks once on release so playback does not stutter while dragging.
struct ReplayMiniScrubber: View {
    @Environment(\.sidelampTheme) private var theme
    let progress: RecordingPlaybackProgress
    let onSeek: (Double) -> Void
    @State private var isDragging = false
    @State private var dragFraction: Double?

    private var duration: Double { max(progress.durationSeconds, 0) }

    var body: some View {
        let fraction = dragFraction ?? progress.progress
        HStack(spacing: 10) {
            // Keyboard and VoiceOver steps arrive without an editing phase, so they seek at once.
            Slider(value: Binding(get: { fraction }, set: { value in
                if isDragging { dragFraction = value } else { onSeek(value * duration) }
            }), in: 0...1) { editing in
                isDragging = editing
                guard !editing, let target = dragFraction else { return }
                onSeek(target * duration)
                dragFraction = nil
            }
            .tint(theme.jade)
            .disabled(duration <= 0)
            .accessibilityLabel(Text(L("回放位置")))
            .accessibilityValue(Text(verbatim: "\(workspaceClock(fraction * duration)) / \(workspaceClock(duration))"))
            Text(verbatim: "\(workspaceClock(fraction * duration)) / \(workspaceClock(duration))")
                .monospacedDigit()
        }
    }
}
