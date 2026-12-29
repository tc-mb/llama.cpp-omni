import SwiftUI

///
///
struct DuplexVoiceView: View {
    @Environment(DuplexController.self) private var duplex
    @Environment(\.dismiss) private var dismiss

    @State private var showsTranscript = false
    @State private var cameraToken = 0

    private var cameraActive: Bool { duplex.visionEnabled && duplex.cameraRunning }

    var body: some View {
        ZStack {
            if cameraActive {
                DuplexCameraPreview(camera: duplex.camera, token: cameraToken)
                    .ignoresSafeArea()
                cameraScrim
            } else {
                background
            }

            VStack(spacing: 0) {
                topBar
                Spacer(minLength: 0)
                stage
                Spacer(minLength: 0)
                controls
            }
            .padding(.horizontal, 20)
            .padding(.top, 14)
            .padding(.bottom, 10)

            if showsTranscript {
                transcriptOverlay
            }
        }
        .preferredColorScheme(.dark)
        .interactiveDismissDisabled()
        .alert("无法打开摄像头", isPresented: Binding(
            get: { duplex.cameraError != nil },
            set: { if !$0 { duplex.cameraError = nil } }
        )) {
            Button("好") { duplex.cameraError = nil }
        } message: {
            Text(duplex.cameraError ?? "")
        }
        .onDisappear { duplex.stop() }
    }

    private var cameraScrim: some View {
        ZStack {
            LinearGradient(colors: [.black.opacity(0.55), .clear], startPoint: .top, endPoint: .center)
            LinearGradient(colors: [.clear, .black.opacity(0.65)], startPoint: .center, endPoint: .bottom)
        }
        .ignoresSafeArea()
        .allowsHitTesting(false)
    }


    private var background: some View {
        ZStack {
            LinearGradient(
                stops: [
                    .init(color: Palette.bgTop, location: 0.0),
                    .init(color: Palette.bgMid, location: 0.6),
                    .init(color: Palette.bgBottom, location: 1.0),
                ],
                startPoint: .top,
                endPoint: .bottom
            )
            RadialGradient(
                colors: [Color(red: 0.12, green: 0.24, blue: 0.45).opacity(0.55), .clear],
                center: .init(x: 0.5, y: 0.04),
                startRadius: 0,
                endRadius: 480
            )
        }
        .ignoresSafeArea()
    }


    private var topBar: some View {
        ZStack {
            VStack(spacing: 2) {
                Text("全双工对话")
                    .font(.system(size: 16, weight: .semibold))
                    .tracking(0.2)
                    .foregroundStyle(Palette.text)
                Text(subtitle)
                    .font(.system(size: 11))
                    .foregroundStyle(Palette.subtle)
                    .lineLimit(1)
            }

            HStack {
                circleButton("chevron.left", label: "结束对话") { close() }
                Spacer()
                if cameraActive {
                    circleButton("camera.rotate", label: "切换摄像头") {
                        duplex.flipCamera {
                            cameraToken += 1
                        }
                    }
                }
                circleButton(showsTranscript ? "captions.bubble.fill" : "captions.bubble",
                             label: "通话字幕",
                             active: showsTranscript) {
                    withAnimation(.easeOut(duration: 0.2)) { showsTranscript.toggle() }
                }
            }
        }
    }

    private func circleButton(_ systemName: String,
                              label: String,
                              active: Bool = false,
                              action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(active ? Palette.blue : Palette.subtle)
                .frame(width: 36, height: 36)
                .background(active ? Palette.blue.opacity(0.22) : Color.white.opacity(0.06),
                            in: .circle)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }


    private var stage: some View {
        VStack(spacing: 26) {
            statePill

            WaveformCanvas(level: duplex.level, tint: waveTint)
                .frame(width: 320, height: 132)
                .animation(.easeOut(duration: 0.16), value: duplex.level)

            Text(liveText)
                .font(.system(size: 18, weight: .medium))
                .foregroundStyle(Palette.text)
                .multilineTextAlignment(.center)
                .lineLimit(4)
                .frame(maxWidth: 340, minHeight: 100, alignment: .top)
                .animation(.easeInOut(duration: 0.25), value: liveText)
        }
    }

    private var statePill: some View {
        Text(pillText)
            .font(.system(size: 12, weight: .medium))
            .tracking(0.4)
            .foregroundStyle(pillForeground)
            .padding(.horizontal, 14)
            .padding(.vertical, 6)
            .background(pillBackground, in: .capsule)
    }


    private var controls: some View {
        HStack(alignment: .center, spacing: cameraActive ? 38 : 46) {
            CircleControl(systemName: "ear",
                          label: duplex.phase == .speaking ? "打断" : "收听",
                          disabled: duplex.phase != .speaking,
                          active: false) {
                duplex.interrupt()
            }

            callButton

            CircleControl(systemName: duplex.visionEnabled ? "video.fill" : "video",
                          label: "视觉",
                          disabled: !duplex.isRunning || !duplex.supportsVision,
                          active: duplex.visionEnabled) {
                duplex.visionEnabled.toggle()
            }
        }
        .padding(.bottom, 18)
    }

    private var callButton: some View {
        Button { close() } label: {
            Image(systemName: "phone.down.fill")
                .font(.system(size: 27, weight: .semibold))
                .foregroundStyle(.white)
                .frame(width: 76, height: 76)
                .background(
                    LinearGradient(
                        colors: [Color(red: 1.0, green: 0.42, blue: 0.42),
                                 Color(red: 0.851, green: 0.227, blue: 0.227)],
                        startPoint: .top,
                        endPoint: .bottom
                    ),
                    in: .circle
                )
                .shadow(color: Color(red: 0.851, green: 0.227, blue: 0.227).opacity(0.5),
                        radius: 14, y: 8)
        }
        .buttonStyle(.plain)
        .accessibilityLabel("结束对话")
    }


    private var transcriptOverlay: some View {
        ZStack(alignment: .bottom) {
            Color.black.opacity(0.55)
                .ignoresSafeArea()
                .onTapGesture {
                    withAnimation(.easeOut(duration: 0.2)) { showsTranscript = false }
                }

            VStack(spacing: 0) {
                HStack {
                    Text("通话字幕")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(Palette.text)
                    Spacer()
                    Button {
                        withAnimation(.easeOut(duration: 0.2)) { showsTranscript = false }
                    } label: {
                        Image(systemName: "xmark")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(Palette.subtle)
                            .frame(width: 32, height: 32)
                            .contentShape(.rect)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("关闭字幕")
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 12)

                Divider().overlay(Color.white.opacity(0.08))

                ScrollView {
                    VStack(alignment: .leading, spacing: 8) {
                        if duplex.captions.isEmpty {
                            Text("通话开始后这里会显示完整字幕。")
                                .font(.system(size: 13))
                                .foregroundStyle(Palette.subtle)
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 22)
                        } else {
                            ForEach(Array(duplex.captions.enumerated()), id: \.offset) { _, line in
                                Text(line)
                                    .font(.system(size: 15))
                                    .foregroundStyle(Palette.text)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 9)
                                    .background(Color.white.opacity(0.06),
                                                in: .rect(cornerRadius: 12))
                            }
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.top, 12)
                    .padding(.bottom, 24)
                }
                .scrollIndicators(.hidden)
            }
            .frame(maxHeight: 480)
            .background(Palette.panel)
            .clipShape(UnevenRoundedRectangle(topLeadingRadius: 18, topTrailingRadius: 18))
            .shadow(color: .black.opacity(0.5), radius: 30, y: -8)
            .transition(.move(edge: .bottom))
        }
    }


    private func close() {
        dismiss()
        duplex.stop()
    }

    private var subtitle: String {
        switch duplex.phase {
        case .idle: return "未开始"
        case .loading: return "正在准备模型…"
        case .ready: return "准备就绪"
        case .listening: return "正在聆听"
        case .thinking: return "正在思考"
        case .speaking: return "正在回答"
        case .failed: return "连接未完成"
        }
    }

    private var pillText: String {
        switch duplex.phase {
        case .idle: return "未连接"
        case .loading: return "准备中"
        case .ready: return "准备中"
        case .listening: return "正在聆听"
        case .thinking: return "正在思考"
        case .speaking: return "正在回答"
        case .failed: return "出错"
        }
    }

    private var pillForeground: Color {
        switch duplex.phase {
        case .listening: return Palette.live
        case .speaking: return Palette.amber
        case .loading, .thinking, .ready: return Palette.amber
        case .failed: return Palette.red
        case .idle: return Palette.subtle
        }
    }

    private var pillBackground: Color {
        switch duplex.phase {
        case .listening: return Palette.liveBg
        case .speaking, .loading, .thinking, .ready: return Palette.amberBg
        case .failed: return Palette.redBg
        case .idle: return Color.white.opacity(0.06)
        }
    }

    private var waveTint: Color {
        switch duplex.phase {
        case .speaking: return Palette.amber
        case .failed: return Palette.red.opacity(0.8)
        case .loading, .thinking, .ready: return Palette.blue.opacity(0.55)
        default: return Palette.blue
        }
    }

    private var liveText: String {
        if let last = duplex.captions.last, !last.isEmpty {
            return last
        }
        switch duplex.phase {
        case .loading: return "正在加载模型…（首次约 20–30 秒）"
        case .failed(let reason): return reason
        case .idle: return "准备就绪"
        default: return "直接说话就行，不用按任何键"
        }
    }
}


private enum Palette {
    static let bgTop = Color(red: 0.059, green: 0.110, blue: 0.227)        // #0f1c3a
    static let bgMid = Color(red: 0.024, green: 0.039, blue: 0.102)        // #060a1a
    static let bgBottom = Color(red: 0.012, green: 0.020, blue: 0.051)     // #03050d
    static let panel = Color(red: 0.051, green: 0.086, blue: 0.192)        // #0d1631
    static let text = Color(red: 0.902, green: 0.925, blue: 1.0)           // #e6ecff
    static let subtle = Color(red: 0.804, green: 0.843, blue: 0.941).opacity(0.65)
    static let live = Color(red: 0.608, green: 0.949, blue: 0.722)         // #9bf2b8
    static let liveBg = Color(red: 0.314, green: 0.667, blue: 0.431).opacity(0.22)
    static let amber = Color(red: 1.0, green: 0.835, blue: 0.565)          // #ffd590
    static let amberBg = Color(red: 1.0, green: 0.769, blue: 0.376).opacity(0.18)
    static let red = Color(red: 1.0, green: 0.722, blue: 0.722)            // #ffb8b8
    static let redBg = Color(red: 1.0, green: 0.431, blue: 0.431).opacity(0.20)
    static let blue = Color(red: 0.667, green: 0.776, blue: 1.0)           // #aac6ff
}


private struct WaveformCanvas: View {
    let level: Double
    let tint: Color

    var body: some View {
        Canvas { context, size in
            let barCount = 48
            let gap = max(2, size.width / CGFloat(barCount) / 4)
            let barWidth = (size.width - gap * CGFloat(barCount + 1)) / CGFloat(barCount)
            let centerY = size.height / 2
            let amount = min(1.0, max(0.0, level))

            for i in 0..<barCount {
                let t = Double(i) / Double(barCount - 1)
                let centerBias = 1.0 - abs(t - 0.5) * 2.0
                let shape = 0.3 + 0.7 * centerBias
                let wobble = 0.7 + 0.3 * abs(sin(t * 9.2 + amount * 6.0 + 0.4))
                let amp = 0.05 + 0.95 * amount * shape * wobble
                let h = max(2, CGFloat(amp) * size.height * 0.9)
                let x = gap + CGFloat(i) * (barWidth + gap)
                let rect = CGRect(x: x, y: centerY - h / 2, width: barWidth, height: h)
                let path = Path(roundedRect: rect, cornerRadius: min(barWidth / 2, 6))
                context.fill(path, with: .color(tint))
            }
        }
        .accessibilityHidden(true)
    }
}


private struct CircleControl: View {
    let systemName: String
    let label: String
    let disabled: Bool
    let active: Bool
    let action: () -> Void

    var body: some View {
        VStack(spacing: 8) {
            Button(action: action) {
                Image(systemName: systemName)
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundStyle(active ? Palette.amber : Palette.subtle.opacity(disabled ? 0.5 : 1))
                    .frame(width: 60, height: 60)
                    .background(active ? Palette.amberBg : Color.white.opacity(0.08), in: .circle)
            }
            .buttonStyle(.plain)
            .disabled(disabled)
            .accessibilityLabel(label)

            Text(label)
                .font(.system(size: 11))
                .foregroundStyle(Palette.subtle.opacity(disabled ? 0.6 : 1))
        }
    }
}
