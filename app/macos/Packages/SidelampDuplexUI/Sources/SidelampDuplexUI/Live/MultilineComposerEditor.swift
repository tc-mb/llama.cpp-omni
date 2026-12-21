import AppKit
import SwiftUI

/// Single-point main-window multi-line composer bridge (`NSTextView`) that preserves CJK IME composition
/// (`hasMarkedText()`) on Return and intercepts image pastes cleanly (never used inside the HUD).
public struct MultilineComposerEditor: NSViewRepresentable {
    @Binding private var text: String
    private let placeholder: String
    private let textColor: NSColor
    private let placeholderColor: NSColor
    private let isEnabled: Bool
    private let onSubmit: () -> Void
    private let onPasteImage: ((Data) -> Void)?

    public init(
        text: Binding<String>,
        placeholder: String,
        textColor: NSColor = .labelColor,
        placeholderColor: NSColor = .placeholderTextColor,
        isEnabled: Bool = true,
        onSubmit: @escaping () -> Void,
        onPasteImage: ((Data) -> Void)? = nil
    ) {
        _text = text
        self.placeholder = placeholder
        self.textColor = textColor
        self.placeholderColor = placeholderColor
        self.isEnabled = isEnabled
        self.onSubmit = onSubmit
        self.onPasteImage = onPasteImage
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator(self)
    }

    public func makeNSView(context: Context) -> NSScrollView {
        let scrollView = NSScrollView()
        scrollView.hasVerticalScroller = true
        scrollView.autohidesScrollers = true
        scrollView.drawsBackground = false
        scrollView.borderType = .noBorder

        let textView = ComposerNSTextView()
        textView.delegate = context.coordinator
        textView.isRichText = false
        textView.importsGraphics = false
        textView.allowsUndo = true
        textView.isAutomaticQuoteSubstitutionEnabled = false
        textView.isAutomaticDashSubstitutionEnabled = false
        textView.drawsBackground = false
        textView.font = NSFont.systemFont(ofSize: NSFont.systemFontSize)
        textView.textColor = textColor
        textView.insertionPointColor = textColor
        textView.textContainerInset = NSSize(width: 0, height: 3)
        textView.textContainer?.lineFragmentPadding = 2
        textView.textContainer?.widthTracksTextView = true
        textView.isVerticallyResizable = true
        textView.isHorizontallyResizable = false
        textView.autoresizingMask = [.width]
        textView.placeholderString = placeholder
        textView.placeholderColor = placeholderColor
        textView.onSubmit = { [weak coordinator = context.coordinator] in
            coordinator?.parent.onSubmit()
        }
        textView.onPasteImage = { [weak coordinator = context.coordinator] data in
            coordinator?.parent.onPasteImage?(data)
        }
        textView.string = text
        textView.isEditable = isEnabled

        scrollView.documentView = textView
        context.coordinator.textView = textView
        return scrollView
    }

    public func updateNSView(_ scrollView: NSScrollView, context: Context) {
        context.coordinator.parent = self
        guard let textView = context.coordinator.textView else { return }
        textView.isEditable = isEnabled
        textView.textColor = textColor
        textView.insertionPointColor = textColor
        textView.placeholderString = placeholder
        textView.placeholderColor = placeholderColor
        // Never overwrite while user is actively composing IME marked text.
        if !textView.hasMarkedText(), textView.string != text {
            textView.string = text
        }
        textView.needsDisplay = true
    }

    public final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: MultilineComposerEditor
        weak var textView: ComposerNSTextView?

        init(_ parent: MultilineComposerEditor) {
            self.parent = parent
        }

        public func textDidChange(_ notification: Notification) {
            guard let tv = textView else { return }
            if !tv.hasMarkedText(), parent.text != tv.string {
                parent.text = tv.string
            }
            tv.needsDisplay = true
        }
    }
}

final class ComposerNSTextView: NSTextView {
    var placeholderString: String = "" {
        didSet { if placeholderString != oldValue { needsDisplay = true } }
    }
    var placeholderColor: NSColor = .placeholderTextColor {
        didSet { if placeholderColor != oldValue { needsDisplay = true } }
    }
    var onSubmit: (() -> Void)?
    var onPasteImage: ((Data) -> Void)?

    override func keyDown(with event: NSEvent) {
        let isReturn = event.keyCode == 36 || event.keyCode == 76
        if isReturn, !hasMarkedText() {
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            if !flags.contains(.shift) && !flags.contains(.option) && !flags.contains(.control) {
                onSubmit?()
                return
            }
        }
        super.keyDown(with: event)
    }

    override func paste(_ sender: Any?) {
        if let onPasteImage, !hasMarkedText(), let imageData = readPasteboardImageData() {
            onPasteImage(imageData)
            return
        }
        super.paste(sender)
    }

    private func readPasteboardImageData() -> Data? {
        let pb = NSPasteboard.general
        // If clipboard carries plain text, prefer standard text paste.
        if let str = pb.string(forType: .string), !str.isEmpty { return nil }
        for type in [NSPasteboard.PasteboardType.png, .tiff] {
            if let data = pb.data(forType: type), !data.isEmpty {
                return data
            }
        }
        return nil
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard string.isEmpty, !hasMarkedText(), !placeholderString.isEmpty else { return }
        let attrs: [NSAttributedString.Key: Any] = [
            .font: font ?? NSFont.systemFont(ofSize: NSFont.systemFontSize),
            .foregroundColor: placeholderColor
        ]
        let rect = NSRect(
            x: textContainerInset.width + (textContainer?.lineFragmentPadding ?? 2) + 2,
            y: textContainerInset.height,
            width: max(0, bounds.width - 14),
            height: bounds.height
        )
        (placeholderString as NSString).draw(in: rect, withAttributes: attrs)
    }
}
