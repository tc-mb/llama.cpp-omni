import AppKit
import SwiftUI
import Testing
@testable import SidelampDesign

@Suite("ReservedWidthText")
@MainActor
struct ReservedWidthTextTests {
    private func idealWidth(_ text: String, reserving candidates: [String]) -> CGFloat {
        let host = NSHostingView(rootView: ReservedWidthText(text, reserving: candidates).font(.caption))
        host.sizingOptions = [.intrinsicContentSize]
        return host.fittingSize.width
    }

    @Test("Width is the widest candidate, whichever candidate is shown")
    func widthFollowsVocabulary() {
        let vocabulary = ["聆听中", "检测到同时说话", "正在回应"]
        let widths = vocabulary.map { idealWidth($0, reserving: vocabulary) }
        #expect(Set(widths).count == 1)
        #expect(widths[0] >= idealWidth("检测到同时说话", reserving: []))
    }

    @Test("A string longer than every candidate truncates instead of widening")
    func longerTextTruncates() {
        let vocabulary = ["聆听中", "正在回应"]
        let reserved = idealWidth("聆听中", reserving: vocabulary)
        #expect(idealWidth("正在查看常见目录文件内容…", reserving: vocabulary) == reserved)
    }
}
