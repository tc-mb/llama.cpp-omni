import SwiftUI
import UIKit

///
///
enum DuplexShot {
    @MainActor
    static func run() {
        let states: [(String, DuplexController)] = [
            ("listening", make(phase: .listening, captions: [])),
            ("thinking",  make(phase: .thinking,  captions: [])),
            ("speaking",  make(phase: .speaking,  captions: [
                "好的，我看一下这张图片。",
                "画面里是一份账单，总金额三百二十元。",
            ])),
        ]
        for (name, controller) in states {
            render(name: name, controller: controller)
        }
    }

    @MainActor
    private static func make(phase: DuplexController.Phase, captions: [String]) -> DuplexController {
        let c = DuplexController()
        c.applyPreview(phase: phase, captions: captions, level: 0.42, unitMs: 620)
        return c
    }

    @MainActor
    private static func render(name: String, controller: DuplexController) {
        let view = DuplexVoiceView()
            .environment(controller)
            .frame(width: 393, height: 852)
        let renderer = ImageRenderer(content: view)
        renderer.scale = 3
        guard let image = renderer.uiImage,
              let data = image.pngData() else {
            NSLog("duplex-shot: render failed for %@", name)
            return
        }
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let url = dir.appendingPathComponent("duplex-\(name).png")
        try? data.write(to: url)
        NSLog("duplex-shot: wrote %@", url.path)
    }
}
