import AppKit
import SidelampDesign
import SidelampDuplexCore
import SwiftUI
import Testing
@testable import SidelampDuplexUI

/// The HUD panel resizes around its docked corner, so any width change moves the status bar sideways.
/// These tests pin the contract that the width depends only on structure (idle vs live), never on
/// expand/collapse, status words or mirrored (bottom-docked) layout.
@Suite("Companion HUD layout", .serialized)
@MainActor
struct CompanionHUDLayoutTests {
    private func measure(_ store: DuplexSessionStore, expanded: Bool, upward: Bool = false) -> CGSize {
        let host = NSHostingView(
            rootView: CompanionHUDView(
                store: store,
                isExpanded: .constant(expanded),
                onOpenMainWindow: {},
                onCloseHUD: {},
                expandsUpward: upward
            )
            .sidelampTheme(surfaceID: "plain", accentID: "celadon", appearance: .light)
        )
        host.sizingOptions = [.intrinsicContentSize]
        return host.fittingSize
    }

    @Test("Expanding, collapsing and mirroring never change the HUD width", arguments: [
        PreviewScenario.ready, .live, .ambientConversation, .deskAway, .dueReminder, .dormant, .writing,
    ])
    func widthIgnoresExpansion(_ scenario: PreviewScenario) async {
        _ = NSApplication.shared
        let store = PreviewFixtures.makeStore(scenario)
        await PreviewFixtures.seedAsync(scenario, into: store)

        let collapsed = measure(store, expanded: false)
        let expanded = measure(store, expanded: true)
        let expandedUpward = measure(store, expanded: true, upward: true)

        #expect(collapsed.width > 100)
        #expect(expanded.width == collapsed.width)
        #expect(expandedUpward == expanded)
        #expect(expanded.height > collapsed.height)
    }

    @Test("Live status words (聆听中 → 已静音待命) keep the HUD width")
    func liveStatusChangeKeepsWidth() async {
        _ = NSApplication.shared
        let store = PreviewFixtures.makeStore(.live)
        await PreviewFixtures.seedAsync(.live, into: store)
        let listening = measure(store, expanded: false)

        store.setMicMuted(true)
        let muted = measure(store, expanded: false)

        #expect(muted.width == listening.width)
    }

    @Test("Status vocabularies cover every word the HUD can show")
    func vocabulariesCoverStatusWords() {
        let live = Set(LiveTurnBadge.statusVocabulary)
        for state in LiveTurnState.allCases {
            #expect(live.contains(RuntimeCopy.turnStatus(state)))
        }
        let idle = Set(CompanionHUDView.idleStatusVocabulary)
        for mode in PresenceMode.allCases {
            #expect(idle.contains(RuntimeCopy.presenceModeTitle(mode)))
        }
        #expect(idle.contains(RuntimeCopy.readiness(.unloaded)))
    }
}

@Suite("Companion HUD subtitle")
struct CompanionHUDSubtitleTests {
    @Test("Short replies stay whole")
    func shortReplyIsUnchanged() {
        #expect(CompanionHUDView.subtitleTail("  今天是星期五。 ") == "今天是星期五。")
    }

    @Test("Long replies show their last whole sentences")
    func longReplyKeepsTrailingSentences() {
        let reply = "秋天天气转凉，树叶变黄变红，景色特别美。昼夜温差变大，早晚需要添衣保暖。这也是收获的季节，各种农作物都成熟了。"
        #expect(CompanionHUDView.subtitleTail(reply, limit: 48) == "昼夜温差变大，早晚需要添衣保暖。这也是收获的季节，各种农作物都成熟了。")
        #expect(CompanionHUDView.subtitleTail(reply, limit: 20) == "这也是收获的季节，各种农作物都成熟了。")
    }

    @Test("A single overlong sentence keeps its end")
    func overlongSentenceKeepsSuffix() {
        let reply = String(repeating: "很", count: 60) + "好"
        let tail = CompanionHUDView.subtitleTail(reply, limit: 10)
        #expect(tail.hasPrefix("…"))
        #expect(tail.hasSuffix("很好"))
        #expect(tail.count == 11)
    }
}
