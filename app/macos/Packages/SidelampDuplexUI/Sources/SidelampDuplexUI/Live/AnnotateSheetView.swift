import AppKit
import SidelampDesign
import SwiftUI

/// Minimal Annotate-to-Ask Sheet: strictly three lightweight actions (rectangle box, freehand brush, undo/clear).
public struct AnnotateSheetView: View {
    private enum Tool: String, CaseIterable, Identifiable {
        case rectangle = "矩形框选"
        case freehand = "自由画笔"
        var id: String { rawValue }
        var displayTitle: LocalizedStringResource {
            switch self {
            case .rectangle: L("矩形框选")
            case .freehand: L("自由画笔")
            }
        }
    }

    private enum StrokeItem {
        case box(CGRect)
        case freehand([CGPoint])
    }

    @Environment(\.dismiss) private var dismiss
    @Environment(\.sidelampTheme) private var theme

    private let title: String
    private let previewImage: NSImage?
    private let onApply: ((Int) -> Void)?

    @State private var tool: Tool = .rectangle
    @State private var strokes: [StrokeItem] = []
    @State private var activeStart: CGPoint?
    @State private var activeCurrent: CGPoint?
    @State private var activePoints: [CGPoint] = []

    public init(
        title: String = LS("圈注"),
        previewImage: NSImage? = nil,
        onApply: ((Int) -> Void)? = nil
    ) {
        self.title = title
        self.previewImage = previewImage
        self.onApply = onApply
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                Text(title)
                    .font(.headline)
                Spacer()
                Picker(L("标注工具"), selection: $tool) {
                    ForEach(Tool.allCases) { item in
                        Text(item.displayTitle).tag(item)
                    }
                }
                .pickerStyle(.segmented)
                .controlSize(.small)
                .labelsHidden()
                .fixedSize()

                Button(L("撤销")) {
                    if !strokes.isEmpty { strokes.removeLast() }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(strokes.isEmpty)

                Button(L("清空")) {
                    strokes.removeAll()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(strokes.isEmpty)
            }

            ZStack {
                if let previewImage {
                    Image(nsImage: previewImage)
                        .resizable()
                        .scaledToFit()
                } else {
                    placeholderBackdrop
                }

                Canvas { context, _ in
                    for item in strokes {
                        draw(item, in: &context)
                    }
                    switch tool {
                    case .rectangle:
                        if let s = activeStart, let c = activeCurrent {
                            let r = CGRect(x: min(s.x, c.x), y: min(s.y, c.y), width: abs(c.x - s.x), height: abs(c.y - s.y))
                            draw(.box(r), in: &context)
                        }
                    case .freehand:
                        if activePoints.count > 1 {
                            draw(.freehand(activePoints), in: &context)
                        }
                    }
                }
            }
            .frame(minWidth: 540, minHeight: 340)
            .sidelampCard(fill: theme.raised, borderColor: theme.line)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 2)
                    .onChanged { value in
                        switch tool {
                        case .rectangle:
                            if activeStart == nil { activeStart = value.startLocation }
                            activeCurrent = value.location
                        case .freehand:
                            activePoints.append(value.location)
                        }
                    }
                    .onEnded { value in
                        switch tool {
                        case .rectangle:
                            if let s = activeStart {
                                let r = CGRect(x: min(s.x, value.location.x), y: min(s.y, value.location.y),
                                               width: abs(value.location.x - s.x), height: abs(value.location.y - s.y))
                                if r.width >= 8, r.height >= 8 { strokes.append(.box(r)) }
                            }
                            activeStart = nil
                            activeCurrent = nil
                        case .freehand:
                            if activePoints.count > 1 {
                                strokes.append(.freehand(activePoints))
                            }
                            activePoints = []
                        }
                    }
            )

            HStack {
                Text(L("圈出局部细节供模型聚焦，未发送前可随时取消。"))
                    .font(.caption)
                    .foregroundStyle(theme.ink2)
                Spacer()
                Button(L("取消")) { dismiss() }
                    .buttonStyle(.bordered)
                    .controlSize(.regular)
                    .keyboardShortcut(.cancelAction)
                Button(L("应用圈注（\(strokes.count) 处）")) {
                    onApply?(strokes.count)
                    dismiss()
                }
                .sidelampProminentPill()
                .controlSize(.regular)
            }
        }
        .padding(18)
        .background(theme.surface)
        .foregroundStyle(theme.ink)
    }

    private var placeholderBackdrop: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(L("画面圈注"))
                .font(.subheadline.weight(.medium))
                .foregroundStyle(theme.ink2)
            Text(L("拖拽框选或涂画重点区域。"))
                .font(.caption)
                .foregroundStyle(theme.ink3)
        }
        .padding(28)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private func draw(_ item: StrokeItem, in context: inout GraphicsContext) {
        let strokeColor = theme.cinnabar
        let style = StrokeStyle(lineWidth: 2.5, lineCap: .round, lineJoin: .round)
        switch item {
        case .box(let rect):
            let path = Path(roundedRect: rect, cornerRadius: 4)
            context.fill(path, with: .color(strokeColor.opacity(0.08)))
            context.stroke(path, with: .color(strokeColor), style: style)
        case .freehand(let points):
            guard let first = points.first else { return }
            var path = Path()
            path.move(to: first)
            for point in points.dropFirst() { path.addLine(to: point) }
            context.stroke(path, with: .color(strokeColor), style: style)
        }
    }
}
