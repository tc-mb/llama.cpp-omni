import Foundation
import SidelampDesign
import SidelampDuplexCore
import SwiftUI

extension EnvironmentValues {
    /// The app's managed downloads; `nil` hides download controls.
    @Entry public var modelDownloads: ModelDownloadCenter?
}

enum DownloadText {
    static func size(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: max(0, bytes), countStyle: .file)
    }

    /// 「32.5 MB/s · 剩余约 4 分钟」
    static func rate(_ rate: ModelDownloadRate) -> String {
        let speed = "\(ByteCountFormatter.string(fromByteCount: Int64(rate.bytesPerSecond), countStyle: .file))/s"
        guard let seconds = rate.secondsRemaining, seconds.isFinite else { return speed }
        return "\(speed) · \(remaining(seconds))"
    }

    static func remaining(_ seconds: TimeInterval) -> String {
        let minutes = Int((seconds / 60).rounded(.up))
        switch minutes {
        case ...1: return LS("剩余不到 1 分钟")
        case ..<60: return LS("剩余约 \(minutes) 分钟")
        default:
            let hours = minutes / 60, rest = minutes % 60
            return rest == 0 ? LS("剩余约 \(hours) 小时") : LS("剩余约 \(hours) 小时 \(rest) 分钟")
        }
    }

    /// One plain-language line for a status; `nil` when the actions say enough.
    static func line(_ status: ModelDownloadStatus, rate: ModelDownloadRate? = nil) -> String? {
        switch status {
        case .running(let received, let total):
            [LS("正在下载 · \(size(received)) / \(size(total))"), rate.map(Self.rate)].compactMap(\.self).joined(separator: " · ")
        case .paused(let received, _): LS("已暂停 · 已下载 \(size(received))")
        case .failed(.offline, _, _): LS("离线模式已开启，无法下载。")
        case .failed(.noSource, _, _): LS("暂时无法连接下载来源，请稍后重试。")
        case .failed(.interrupted, _, _): LS("下载中断。已下载的部分会保留，可以继续下载。")
        case .failed(.insufficientSpace(let short), _, _): LS("磁盘空间不足，还需 \(size(short))。清理后可继续，或改选较小的模型。")
        case .verifying: LS("正在校验文件…")
        case .badFile(1, _): LS("文件校验未通过。可以重新校验，或重新下载。")
        case .badFile: LS("文件校验未通过，需要重新下载。")
        case .finished: LS("下载完成")
        }
    }

    static func isWarning(_ status: ModelDownloadStatus) -> Bool {
        switch status {
        case .failed, .badFile: true
        default: false
        }
    }
}

/// Download state and actions for a model whose files are not on this Mac: 「下载 6.0 GB」 when idle,
/// progress with 暂停 while running, and kept partial files with 继续下载 / 清理.
public struct ModelDownloadControl: View {
    @Environment(\.modelDownloads) private var center
    @Environment(\.sidelampTheme) private var theme
    private let profile: ModelProfile

    public init(profile: ModelProfile) {
        self.profile = profile
    }

    public var body: some View {
        if let center, let manifest = center.manifests[profile.id] {
            let status = center.status(for: profile.id)
            VStack(alignment: .leading, spacing: 6) {
                if let status, let line = DownloadText.line(status, rate: center.rate(for: profile.id)) {
                    HStack(spacing: 6) {
                        if case .running(let received, let total) = status {
                            ProgressView(value: Double(received), total: Double(max(total, 1)))
                                .progressViewStyle(.circular)
                                .controlSize(.mini)
                        } else if case .verifying = status {
                            ProgressView().controlSize(.mini)
                        }
                        Text(line)
                            .font(.caption)
                            .foregroundStyle(DownloadText.isWarning(status) ? theme.amber : theme.ink2)
                            .monospacedDigit()
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .accessibilityElement(children: .combine)
                }
                actions(center, manifest: manifest, status: status)
                    .controlSize(.small)
            }
        }
    }

    @ViewBuilder
    private func actions(_ center: ModelDownloadCenter, manifest: ModelDownloadManifest,
                         status: ModelDownloadStatus?) -> some View {
        let id = profile.id
        HStack(spacing: 8) {
            switch status {
            case nil:
                if let short = center.diskShortfall(for: id) {
                    Text(L("磁盘空间不足，还需 \(DownloadText.size(short))。"))
                        .font(.caption)
                        .foregroundStyle(theme.amber)
                } else if manifest.hasSources {
                    Button(L("下载 \(DownloadText.size(manifest.totalBytes))")) { Task { await center.start(id) } }
                        .buttonStyle(.bordered)
                } else {
                    Text(L("下载暂未开放 · \(DownloadText.size(manifest.totalBytes))"))
                        .font(.caption)
                        .foregroundStyle(theme.ink3)
                }
            case .running:
                Button(L("暂停")) { center.pause(id) }
            case .paused, .failed(.interrupted, _, _):
                Button(L("继续下载")) { Task { await center.start(id) } }
                    .buttonStyle(.bordered)
                Button(L("清理")) { Task { await center.discard(id) } }
            case .failed(_, let received, _):
                Button(L("重试")) { Task { await center.start(id) } }
                if received > 0 {
                    Button(L("清理")) { Task { await center.discard(id) } }
                }
            case .verifying, .finished:
                EmptyView()
            case .badFile(1, _):
                Button(L("重新校验")) { Task { await center.reverify(id) } }
                Button(L("重新下载")) { Task { await center.restart(id) } }
            case .badFile:
                Button(L("重新下载")) { Task { await center.restart(id) } }
                    .buttonStyle(.bordered)
            }
        }
    }
}
