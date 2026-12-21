import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

struct ConversationFlowTraceView: View {
    @Environment(\.sidelampTheme) private var theme
    let timeline: [TimelineEntry]
    let recordings: [DualTrackRecordingRef]
    let media: WorkspaceMediaAccess
    let replay: WorkspaceReplayPresentation
    let isLive: Bool
    /// Model badges and cross-model handoff nodes are technical small print (I12).
    let isDeveloperMode: Bool
    let locate: (UUID) -> Void

    private struct Node: Identifiable {
        let id: UUID
        let stage: ConversationFlowStage
        var preview: String? = nil
    }

    /// The first thing said or typed in a call, so calls without a recording can still be told apart.
    private static func previewText(_ kind: LiveTranscriptEntry.Kind) -> String? {
        let text: String
        switch kind {
        case .userSpeech(let spoken): text = spoken
        case .userNote(_, let typed, _, _): text = typed
        default: return nil
        }
        return text.split(whereSeparator: \.isNewline).lazy
            .map { $0.trimmingCharacters(in: .whitespaces) }.first { !$0.isEmpty }
    }

    private var nodes: [Node] {
        var anchors: [UUID: UUID] = [:]
        var previews: [UUID: String] = [:]
        var legacyAnchors: [UUID] = []
        var previousWasLegacy = false
        for item in timeline {
            if case .liveEntry(let entry) = item {
                if let session = entry.sessionID {
                    if anchors[session] == nil { anchors[session] = entry.id }
                    if previews[session] == nil, let text = Self.previewText(entry.kind) { previews[session] = text }
                }
                else if !previousWasLegacy { legacyAnchors.append(entry.id) }
                previousWasLegacy = entry.sessionID == nil
            } else { previousWasLegacy = false }
        }
        var remainingLegacy = legacyAnchors.makeIterator()
        return ConversationFlowBuilder.build(from: timeline, recordings: recordings).compactMap { stage in
            let anchor: UUID?
            switch stage {
            case .textBlock(let messages): anchor = messages.first?.id
            case .modelSwitch(let event): anchor = event.id
            case .liveCallBlock(let session?, let recording): anchor = recording?.id ?? anchors[session]
            case .liveCallBlock(nil, let recording):
                let transcriptAnchor = remainingLegacy.next()
                anchor = recording?.id ?? transcriptAnchor
            }
            var preview: String?
            if case .liveCallBlock(let session?, _) = stage { preview = previews[session] }
            return anchor.map { Node(id: $0, stage: stage, preview: preview) }
        }
    }

    var body: some View {
        LazyVStack(alignment: .leading, spacing: 9) {
            ForEach(nodes) { node in
                switch node.stage {
                case .textBlock(let messages): textBlock(messages, anchor: node.id)
                case .modelSwitch(let event): if isDeveloperMode { modelSwitch(event) }
                case .liveCallBlock(_, let recording): liveBlock(recording, preview: node.preview, anchor: node.id)
                }
            }
        }
    }

    private func textBlock(_ messages: [TurnMessage], anchor: UUID) -> some View {
        let assets = messages.flatMap(\.attachments).compactMap(\.asset).filter { $0.kind == .image }
        let turns = messages.filter { $0.role == .user }.count
        let firstLine = messages.lazy.map(\.text).flatMap { $0.split(whereSeparator: \.isNewline) }
            .first(where: { !$0.trimmingCharacters(in: .whitespaces).isEmpty }).map(String.init) ?? LS("附件对话")
        let dispatchSummaries = messages.compactMap(\.visibleDispatchSummary)
        return Button { locate(anchor) } label: {
            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 8) {
                    Label(L("文字对话"), systemImage: "text.bubble").font(.callout.weight(.medium)).foregroundStyle(theme.ink)
                    if isDeveloperMode, let model = messages.first?.modelShortName { badge(model) }
                    Spacer(minLength: 8)
                    Text(L("\(turns) 轮")).font(.caption.monospacedDigit()).foregroundStyle(theme.ink2)
                }
                Text(firstLine).lineLimit(2).font(.caption).foregroundStyle(theme.ink2)
                if let primaryDispatch = dispatchSummaries.last {
                    HStack(spacing: 5) {
                        Circle()
                            .fill(theme.jade)
                            .frame(width: 4.5, height: 4.5)
                            .accessibilityHidden(true)
                        Text(dispatchSummaries.count > 1 ? LS("\(primaryDispatch) 等 \(dispatchSummaries.count) 次协作") : primaryDispatch)
                            .font(.caption2)
                            .foregroundStyle(theme.ink3)
                            .lineLimit(1)
                    }
                }
                if !assets.isEmpty {
                    HStack(spacing: 5) {
                        ForEach(Array(assets.prefix(4).enumerated()), id: \.offset) { _, asset in
                            WorkspaceThumbnail(asset: asset, media: media, width: 42, height: 30)
                        }
                        if assets.count > 4 { Text("+\(assets.count - 4)").font(.caption.monospacedDigit()).foregroundStyle(theme.ink2) }
                    }
                    .accessibilityHidden(true)
                }
            }
            .padding(11).frame(maxWidth: .infinity, alignment: .leading)
            .background(theme.raised, in: .rect(cornerRadius: 9)).contentShape(.rect)
        }
        .buttonStyle(.plain).sidelampHoverHighlight(cornerRadius: 9)
        .help(L("回到对话中的这一段"))
        .accessibilityHint(L("切回对话并定位到这段的开头"))
    }

    private func modelSwitch(_ event: ModelSwitchEvent) -> some View {
        HStack(spacing: 8) {
            InstrumentHairline()
            Button { locate(event.id) } label: {
                HStack(spacing: 7) {
                    Text("\(event.fromModelName) → \(event.toModelName)").lineLimit(1)
                    Text(event.timestamp.formatted(date: .omitted, time: .shortened)).monospacedDigit().fixedSize()
                }
                .font(.caption).foregroundStyle(theme.ink2).padding(.horizontal, 9).padding(.vertical, 4)
                .background(theme.sunken, in: .capsule).contentShape(.capsule)
            }
            .buttonStyle(.plain).accessibilityHint(L("切回对话并定位到这次模型切换"))
            InstrumentHairline()
        }
    }

    private func liveBlock(_ recording: DualTrackRecordingRef?, preview: String?, anchor: UUID) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 8) {
                Label(L("通话"), systemImage: "waveform").font(.callout.weight(.medium)).foregroundStyle(theme.jade)
                if let recording {
                    Text(workspaceClock(Double(recording.durationSeconds))).font(.caption.monospacedDigit()).foregroundStyle(theme.ink)
                    if let transcription = transcriptionLabel(recording.transcriptionState) {
                        Text(transcription).font(.caption).foregroundStyle(theme.ink2)
                    }
                } else {
                    Text(L("无可回放录音")).font(.caption).foregroundStyle(theme.ink2)
                }
                Spacer(minLength: 0)
            }
            if let preview { Text(preview).lineLimit(2).font(.caption).foregroundStyle(theme.ink2) }
            if let recording { WorkspaceReplayWaveform(recording: recording, replay: replay) }
            HStack(spacing: 12) {
                Button(L("定位对话")) { locate(anchor) }
                    .buttonStyle(.plain).foregroundStyle(theme.jade)
                    .padding(.horizontal, 4).padding(.vertical, 2).sidelampHoverHighlight(cornerRadius: 5)
                if let recording, replay.bridge.seekReplay != nil || replay.bridge.toggleReplay != nil {
                    Button(L("直接播放"), systemImage: "play") {
                        if let seek = replay.bridge.seekReplay { seek(recording, 0, true) }
                        else if replay.progress?.recordingID != recording.id || replay.progress?.isPlaying != true {
                            replay.bridge.toggleReplay?(recording)
                        }
                    }
                    .buttonStyle(.plain).foregroundStyle(isLive ? theme.ink3 : theme.jade)
                    .padding(.horizontal, 4).padding(.vertical, 2).sidelampHoverHighlight(cornerRadius: 5)
                    .disabled(isLive)
                }
            }
            .font(.caption)
        }
        .padding(11).frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.raised, in: .rect(cornerRadius: 9))
    }

    private func badge(_ text: String) -> some View {
        Text(text).font(.caption2).foregroundStyle(theme.ink2).lineLimit(1)
            .padding(.horizontal, 6).padding(.vertical, 3).background(theme.sunken, in: .capsule)
    }

    private func transcriptionLabel(_ state: SessionTranscriptionState) -> String? {
        switch state {
        case .idle: nil
        case .transcribing: LS("转写中…")
        case .completed: LS("已转写")
        case .unavailable: LS("转写不可用")
        }
    }
}
