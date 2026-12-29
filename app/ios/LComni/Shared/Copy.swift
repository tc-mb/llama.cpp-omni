import Foundation
import LComniCore

/// Turns the typed values of `LComniCore` into words. `String(localized:)` keeps them in the String Catalog.
enum Copy {
    static func privacyLine(_ statement: PrivacyStatement) -> String {
        switch statement {
        case .onDevice: String(localized: "只在这台设备上处理，内容不会离开")
        }
    }

    static func privacySummary(_ statement: PrivacyStatement) -> (title: String, detail: String) {
        switch statement {
        case .onDevice:
            (String(localized: "你的内容留在这台设备上"), String(localized: "图片、文件和对话都在本机处理，断网也能用。"))
        }
    }

    struct BannerText {
        var title: String
        var detail: String
        var isProblem = true
    }

    static func banner(_ banner: Banner) -> BannerText {
        let kept = String(localized: "你写的内容会留在这里。")
        switch banner {
        case .permissionDenied(let kind):
            let title = String(localized: "没有摄像头权限")
            return BannerText(title: title, detail: String(localized: "在系统设置里允许后重试，或者先用文字继续。"))
        case .noModel:
            return BannerText(title: String(localized: "还没有模型"), detail: String(localized: "选一个模型下载到这台设备后就能开始对话。"))
        case .noGPU:
            return BannerText(title: String(localized: "这台设备跑不了本机模型"), detail: String(localized: "需要支持 Metal 的 iPhone 或 iPad。\(kept)"))
        case .notResponding:
            return BannerText(title: String(localized: "模型没有响应"), detail: String(localized: "可以再试一次。\(kept)"))
        case .downloading(let state, let option):
            return BannerText(title: option.name, detail: downloadText(state), isProblem: false)
        case .swapFailed(let option, let restored?):
            return BannerText(title: String(localized: "载不下 \(option.name)"), detail: String(localized: "内存不够，已换回 \(restored.name)。关掉其他应用后可以重试。"))
        case .swapFailed(let option, nil):
            return BannerText(title: String(localized: "载不下 \(option.name)"), detail: String(localized: "内存不够。关掉其他应用后可以重试。\(kept)"))
        case .crashedLoading(let option):
            return BannerText(title: String(localized: "上次载入 \(option.name) 时应用退出了"), detail: String(localized: "可能是内存不够，这次没有自动载入。\(kept)"))
        case .preparing(let option):
            return BannerText(title: String(localized: "正在准备 \(option.name)"), detail: String(localized: "约 \(duration(option.loadSeconds))。可以先写，发送后会自动接上。", comment: "Model load estimate; placeholder is a system-formatted duration, including its unit."), isProblem: false)
        case .switching(let option):
            return BannerText(title: String(localized: "正在换到 \(option.name)"), detail: String(localized: "约 \(duration(option.loadSeconds))。可以先写，发送后会自动接上。", comment: "Model load estimate; placeholder is a system-formatted duration, including its unit."), isProblem: false)
        }
    }

    static func downloadText(_ state: DownloadState) -> String {
        let done = percent(state.fraction)
        switch state.status {
        case .running: return done
        case .paused: return String(localized: "已暂停 · \(done)")
        case .waitingForWiFi: return String(localized: "等待 Wi-Fi · \(done)")
        case .failed: return String(localized: "下载中断 · \(done)，已下载的部分还在")
        case .verifying, .finished: return String(localized: "正在检查文件…")
        case .badFile: return String(localized: "文件不完整，要重新下载")
        }
    }

    static func notice(_ notice: Notice) -> String {
        switch notice {
        case .deleted(title: let title): String(localized: "已删除“\(title)”")
        case .deletedSeveral(count: let count): String(localized: "已删除 \(count) 个对话")
        case .pinned(let count): String(localized: "已置顶 \(count) 个对话")
        case .unpinned(let count): String(localized: "已取消置顶 \(count) 个对话")
        case .temporaryCleared: String(localized: "临时对话已清除")
        case .modelReady(let name): String(localized: "\(name) 准备好了")
        case .modelRemoved(let name): String(localized: "已移除 \(name)")
        case .loadCancelled(let name): String(localized: "已取消，继续用 \(name)")
        case .replyNotFinished: String(localized: "这条回答还没结束")
        case .replyInOtherConversation: String(localized: "另一个对话正在回答，结束后才能发送")
        case .paramsReset: String(localized: "已恢复默认")
        case .notConnectedYet: String(localized: "这项还没接入")
        case .actionFailed: String(localized: "没有成功，可以再试一次")
        case .modelCannotSeeImages(let name): name.isEmpty
            ? String(localized: "当前模型看不了图片，换一个视觉模型再试")
            : String(localized: "\(name) 看不了图片，换一个视觉模型再试")
        case .imageUnreadable(let name, _): name.isEmpty
            ? String(localized: "有图片读不出来，这条没有发出去")
            : String(localized: "\(name) 读不出来，已从待发送里移除")
        case .imported(let added, 0): String(localized: "导入了 \(added) 个对话")
        case .imported(let added, let skipped): String(localized: "导入了 \(added) 个对话，跳过 \(skipped) 个重复")
        }
    }

    static func toastAction(_ kind: ToastAction.Kind) -> String {
        switch kind {
        case .undo: String(localized: "撤销")
        }
    }

    static func kindSubtitle(_ kind: ModelKind) -> String {
        switch kind {
        case .omni: String(localized: "能听、能说、能看，可以实时对话")
        case .vision: String(localized: "看图、读文档，用文字回答")
        case .text: String(localized: "只处理文字，更快也更省电")
        }
    }

    static func capabilities(_ option: ModelOption) -> String {
        option.capabilities.map { capability in
            switch capability {
            case .image: String(localized: "看图")
            case .video: String(localized: "看视频")
            case .audio: String(localized: "听语音")
            case .speech: String(localized: "说话")
            case .live: String(localized: "实时对话")
            }
        }.joined(separator: " · ")
    }

    /// Model sizes are decimal GB, not GiB.
    static func size(_ gb: Double) -> String {
        Int64((gb * 1_000_000_000).rounded()).formatted(.byteCount(style: .file, allowedUnits: .gb, spellsOutZero: false))
    }

    static func duration(_ seconds: Int) -> String {
        Duration.seconds(seconds).formatted(.units(allowed: [.seconds], width: .wide))
    }

    static func percent(_ fraction: Double) -> String { fraction.formatted(.percent.precision(.fractionLength(0))) }
}
