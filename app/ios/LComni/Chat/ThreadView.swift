import LComniCore
import SwiftUI
import UIKit

struct ThreadView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dynamicTypeSize) private var typeSize
    @State private var position = ScrollPosition(edge: .bottom)
    @State private var isNearEnd = true

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 24) {
                ForEach(model.current.items) { item in
                    ThreadItemView(item: item)
                }
                if typeSize.isAccessibilitySize { BannerView() }
            }
            // 20pt of side air, the same measure the reference app reads at: 16 made a long reply
            // feel like it was touching both edges, which reads as dense however good the line
            // height is.
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
            .frame(maxWidth: 760)
            .frame(maxWidth: .infinity)
        }
        .scrollPosition($position)
        // A short thread reads from the top; once it fills the screen it opens on and follows the newest.
        .defaultScrollAnchor(.top, for: .alignment)
        .defaultScrollAnchor(.bottom, for: .initialOffset)
        .defaultScrollAnchor(.bottom, for: .sizeChanges)
        .scrollDismissesKeyboard(.interactively)
        // The input is glass with gaps around it; a soft edge leaves text readable through them.
        .scrollEdgeEffectStyle(.hard, for: .bottom)
        .onScrollGeometryChange(for: Bool.self) { geometry in
            geometry.contentSize.height - geometry.visibleRect.maxY < 80
        } action: { _, near in
            isNearEnd = near
        }
        .overlay(alignment: .bottom) {
            if !isNearEnd {
                Button("回到最新", systemImage: "arrow.down") {
                    withAnimation { position.scrollTo(edge: .bottom) }
                }
                .buttonStyle(.glass)
                .padding(.bottom, 8)
            }
        }
        .accessibilityLabel("对话记录")
    }
}

private struct ThreadItemView: View {
    let item: ThreadItem

    var body: some View {
        switch item {
        case .user(let message): UserMessageView(message: message)
        case .assistant(let message): AssistantMessageView(message: message)
        case .memory(let line): MemoryLineView(line: line)
        case .action(let card): ActionCardView(card: card)
        }
    }
}

private struct UserMessageView: View {
    @Environment(AppModel.self) private var model
    let message: UserMessage

    /// Three round corners and a tight one at the bottom-right, pointing back at the sender.
    private let bubble = UnevenRoundedRectangle(
        topLeadingRadius: 18,
        bottomLeadingRadius: 18,
        bottomTrailingRadius: 4,
        topTrailingRadius: 18,
        style: .continuous
    )

    var body: some View {
        VStack(alignment: .trailing, spacing: 6) {
            // Photos are shown at size — they are the question. Everything else stays a chip, so a
            // document does not push the caption off the screen.
            let images = message.attachments.filter { $0.kind == .image }
            let others = message.attachments.filter { $0.kind != .image }
            if !images.isEmpty {
                UserImageGallery(images: images)
            }
            if !others.isEmpty {
                AttachmentStrip(attachments: others)
            }
            if !message.text.isEmpty {
                Text(message.text)
                    .font(.body)
                    .lineSpacing(4)
                    .textSelection(.enabled)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 11)
                    .background(.userBubble, in: bubble)
                    .contextMenu {
                        Button("复制", systemImage: "doc.on.doc") { Pasteboard.copy(message.text) }
                    }
            }
            if message.failed {
                HStack(spacing: 8) {
                    Label("没有发出去", systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.red)
                    Button("重试") { model.retrySend(message.id) }.inlineTarget()
                }
                .font(.footnote)
            }
        }
        .frame(maxWidth: .infinity, alignment: .trailing)
        .padding(.leading, 48)
    }
}

private struct AssistantMessageView: View {
    @Environment(AppModel.self) private var model
    let message: AssistantMessage

    private var isStreaming: Bool { model.reply?.itemID == message.id }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            // Assistant replies carry no bubble: a small mark and the model name, then full-width text.
            HStack(spacing: 6) {
                BrandMark().frame(width: 18, height: 18)
                Text(message.modelName ?? "LComni")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            .accessibilityElement(children: .combine)

            if let reasoning = message.reasoning, !reasoning.isEmpty {
                ReasoningPanel(text: reasoning, isLive: isStreaming && message.text.isEmpty)
            }

            if message.text.isEmpty {
                if isStreaming {
                    ProgressView().accessibilityLabel("正在回应")
                } else if message.stopped {
                    Text("已停止。").foregroundStyle(.secondary)
                }
            } else {
                MarkdownView(text: message.stopped ? message.text + " …" : message.text)
            }
            if let cut = message.cut {
                HStack(spacing: 8) {
                    Text(cut == .length ? "回答太长，到这里停了" : "模型中断了，回答到这里")
                        .foregroundStyle(.secondary)
                    Button("接着写") { model.continueReply(message.id) }.inlineTarget()
                }
                .font(.footnote)
            }
            if !isStreaming && !message.text.isEmpty {
                tools
            }
            // Decode speed while it is being produced. Always on: it costs one line, and seeing the
            // number move is the only way to tell whether the phone is generating or stuck.
            if isStreaming, let speed = message.liveSpeed {
                Text("\(Int(speed.rounded())) tok/s")
                    .font(.caption.monospaced())
                    .foregroundStyle(.tertiary)
                    .accessibilityLabel("生成速度 \(Int(speed.rounded())) 字每秒")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .contextMenu {
            if !isStreaming { actions }
        }
    }

    private var tools: some View {
        HStack(spacing: 2) {
            actions
                .labelStyle(.iconOnly)
                .buttonStyle(.plain)
                .font(.footnote)
                .foregroundStyle(.tertiary)
                .frame(width: 36, height: 36)
                .contentShape(.rect)
            if model.prefs.showTechInfo, let stats = message.stats {
                Text("\(message.modelName ?? "") · \(Int(stats.tokensPerSecond)) tok/s · \(Duration.seconds(stats.seconds).formatted(.units(allowed: [.seconds], width: .abbreviated, fractionalPart: .show(length: 1))))")
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
            }
        }
        // The icons line up with the text; their targets reach past it.
        .padding(.leading, -10)
        .padding(.vertical, -8)
    }

    @ViewBuilder
    private var actions: some View {
        Button("复制", systemImage: "doc.on.doc") { Pasteboard.copy(message.text) }
        Button("重新生成", systemImage: "arrow.clockwise") { model.regenerate(message.id) }
    }
}

/// The trace, in the reference app's shape: a recessed panel with an accent edge, dimmed italic
/// text, and a header that collapses it. Collapsed once the answer starts, because the answer is
/// what the user came for.
private struct ReasoningPanel: View {
    let text: String
    let isLive: Bool
    @State private var expanded = true
    @State private var wasLive = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.snappy(duration: 0.2)) { expanded.toggle() }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "brain").font(.caption2)
                    Text(isLive ? "正在思考…" : "思考过程")
                        .font(.caption.weight(.semibold))
                    Image(systemName: "chevron.right")
                        .font(.system(size: 9, weight: .semibold))
                        .rotationEffect(.degrees(expanded ? 90 : 0))
                    Spacer(minLength: 0)
                }
                .foregroundStyle(.secondary)
                .padding(.horizontal, 12)
                .padding(.vertical, 9)
                .contentShape(.rect)
            }
            .buttonStyle(.plain)

            if expanded {
                Text(text)
                    .font(.footnote.italic())
                    .foregroundStyle(.secondary)
                    .lineSpacing(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 10)
                    .textSelection(.enabled)
            }
        }
        .background(.fill.quaternary, in: .rect(cornerRadius: 10))
        .overlay(alignment: .leading) {
            // The accent edge marks the trace as the model's own voice, not the answer.
            UnevenRoundedRectangle(topLeadingRadius: 10, bottomLeadingRadius: 10, bottomTrailingRadius: 0, topTrailingRadius: 0)
                .fill(.tint)
                .frame(width: 2)
        }
        .onChange(of: isLive) { _, live in
            // Collapse as soon as the answer starts, like the reference app does.
            if wasLive, !live { withAnimation(.snappy(duration: 0.2)) { expanded = false } }
            if live { wasLive = true }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("思考过程")
    }
}

/// Reads `memories`, so a deletion in settings reaches this line and takes the words with it.
private struct MemoryLineView: View {
    @Environment(AppModel.self) private var model
    let line: MemoryLine

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "lightbulb").foregroundStyle(.secondary).accessibilityHidden(true)
            if model.memories.contains(line.text) {
                Text("已记住：\(line.text)").foregroundStyle(.secondary)
                Button("撤销") { model.forget(line.text) }.inlineTarget()
            } else {
                Text("已忘掉这条").foregroundStyle(.secondary)
                if model.prefs.memory {
                    Button("重新记住") { model.remember(line.text) }.inlineTarget()
                }
            }
        }
        .font(.footnote)
    }
}

private struct ActionCardView: View {
    @Environment(AppModel.self) private var model
    let card: ActionCard

    private var isNotification: Bool { card.kind == .notify }
    private var line: String { [card.when, card.text].compactMap(\.self).joined(separator: " · ") }

    var body: some View {
        switch card.state {
        case .accepted:
            Label(isNotification ? "已添加定时通知：\(line)" : "已写到备忘录：\(line)", systemImage: isNotification ? "clock" : "doc.text")
                .font(.footnote).foregroundStyle(.secondary)
        case .declined:
            Label(isNotification ? "没有添加定时通知" : "没有写到备忘录", systemImage: isNotification ? "clock" : "doc.text")
                .font(.footnote).foregroundStyle(.secondary)
        case .pending:
            AskCard(
                systemImage: isNotification ? "clock" : "doc.text",
                title: isNotification ? "加一个定时通知？" : "写到备忘录？",
                detail: isNotification ? "到点发一条通知，点开后回到这里。它不在后台运行。" : "写到系统备忘录里，之后可以在那里修改。",
                quote: line
            ) {
                Button(isNotification ? "添加" : "写入") { model.answerAction(card.id, accept: true) }.prominentButton()
                Button("不用") { model.answerAction(card.id, accept: false) }.buttonStyle(.bordered)
            }
        }
    }
}

private struct AskCard<Actions: View>: View {
    let systemImage: String
    let title: LocalizedStringKey
    let detail: LocalizedStringKey
    let quote: String
    @ViewBuilder let actions: Actions

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label(title, systemImage: systemImage).font(.subheadline.weight(.semibold))
            Text(detail).font(.subheadline).foregroundStyle(.secondary)
            Text(quote).font(.subheadline).padding(8).frame(maxWidth: .infinity, alignment: .leading).background(.fill.tertiary, in: .rect(cornerRadius: 8))
            HStack { actions }
        }
        .padding(12)
        .background(.fill.quaternary, in: .rect(cornerRadius: 14))
    }
}
