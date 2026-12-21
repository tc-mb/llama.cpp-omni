import AppKit
import Carbon.HIToolbox
import Observation
import SwiftUI

/// A global key combination: Carbon virtual key code, Cocoa modifiers and the unshifted key label.
struct HotKeyCombo: Codable, Equatable, Sendable {
    var keyCode: UInt16
    var modifiers: UInt
    var key: String

    static let companionDefault = HotKeyCombo(
        keyCode: UInt16(kVK_ANSI_L),
        modifiers: NSEvent.ModifierFlags([.command, .shift]).rawValue,
        key: "L"
    )

    var modifierFlags: NSEvent.ModifierFlags { NSEvent.ModifierFlags(rawValue: modifiers) }

    /// Standard macOS notation, modifiers in ⌃⌥⇧⌘ order, such as `⇧⌘L`.
    var displayString: String {
        let flags = modifierFlags
        var result = ""
        if flags.contains(.control) { result += "⌃" }
        if flags.contains(.option) { result += "⌥" }
        if flags.contains(.shift) { result += "⇧" }
        if flags.contains(.command) { result += "⌘" }
        return result + key
    }

    var carbonModifiers: UInt32 {
        let flags = modifierFlags
        var result: UInt32 = 0
        if flags.contains(.command) { result |= UInt32(cmdKey) }
        if flags.contains(.option) { result |= UInt32(optionKey) }
        if flags.contains(.control) { result |= UInt32(controlKey) }
        if flags.contains(.shift) { result |= UInt32(shiftKey) }
        return result
    }

    /// The menu-item equivalent of this combination, so the menu shows the same keys.
    var keyboardShortcut: KeyboardShortcut? {
        let equivalent: KeyEquivalent
        if let special = Self.specialKeys[Int(keyCode)] {
            equivalent = special.equivalent
        } else if key.count == 1, let character = key.lowercased().first {
            equivalent = KeyEquivalent(character)
        } else {
            return nil
        }
        let flags = modifierFlags
        var eventModifiers: SwiftUI.EventModifiers = []
        if flags.contains(.command) { eventModifiers.insert(.command) }
        if flags.contains(.option) { eventModifiers.insert(.option) }
        if flags.contains(.control) { eventModifiers.insert(.control) }
        if flags.contains(.shift) { eventModifiers.insert(.shift) }
        return KeyboardShortcut(equivalent, modifiers: eventModifiers)
    }

    /// A combination from a recorded key press; `nil` without ⌘, ⌥ or ⌃, so plain typing never becomes global.
    init?(event: NSEvent) {
        let flags = event.modifierFlags.intersection([.command, .option, .control, .shift])
        guard !flags.isDisjoint(with: [.command, .option, .control]) else { return nil }
        let label: String
        if let special = Self.specialKeys[Int(event.keyCode)] {
            label = special.label
        } else if let character = event.characters(byApplyingModifiers: [])?.uppercased(),
                  character.count == 1, character.unicodeScalars.allSatisfy({ !CharacterSet.controlCharacters.contains($0) }) {
            label = character
        } else {
            return nil
        }
        self.init(keyCode: event.keyCode, modifiers: flags.rawValue, key: label)
    }

    init(keyCode: UInt16, modifiers: UInt, key: String) {
        self.keyCode = keyCode
        self.modifiers = modifiers
        self.key = key
    }

    private static let specialKeys: [Int: (label: String, equivalent: KeyEquivalent)] = [
        kVK_Space: ("Space", .space),
        kVK_Return: ("↩", .return),
        kVK_Tab: ("⇥", .tab),
        kVK_LeftArrow: ("←", .leftArrow),
        kVK_RightArrow: ("→", .rightArrow),
        kVK_UpArrow: ("↑", .upArrow),
        kVK_DownArrow: ("↓", .downArrow),
        kVK_Home: ("↖", .home),
        kVK_End: ("↘", .end),
        kVK_PageUp: ("⇞", .pageUp),
        kVK_PageDown: ("⇟", .pageDown),
        kVK_F1: ("F1", KeyEquivalent(Character(UnicodeScalar(NSF1FunctionKey)!))),
        kVK_F2: ("F2", KeyEquivalent(Character(UnicodeScalar(NSF2FunctionKey)!))),
        kVK_F3: ("F3", KeyEquivalent(Character(UnicodeScalar(NSF3FunctionKey)!))),
        kVK_F4: ("F4", KeyEquivalent(Character(UnicodeScalar(NSF4FunctionKey)!))),
        kVK_F5: ("F5", KeyEquivalent(Character(UnicodeScalar(NSF5FunctionKey)!))),
        kVK_F6: ("F6", KeyEquivalent(Character(UnicodeScalar(NSF6FunctionKey)!))),
        kVK_F7: ("F7", KeyEquivalent(Character(UnicodeScalar(NSF7FunctionKey)!))),
        kVK_F8: ("F8", KeyEquivalent(Character(UnicodeScalar(NSF8FunctionKey)!))),
        kVK_F9: ("F9", KeyEquivalent(Character(UnicodeScalar(NSF9FunctionKey)!))),
        kVK_F10: ("F10", KeyEquivalent(Character(UnicodeScalar(NSF10FunctionKey)!))),
        kVK_F11: ("F11", KeyEquivalent(Character(UnicodeScalar(NSF11FunctionKey)!))),
        kVK_F12: ("F12", KeyEquivalent(Character(UnicodeScalar(NSF12FunctionKey)!))),
    ]
}

/// The one global hotkey (show or hide the companion bar), registered through Carbon `RegisterEventHotKey`:
/// it needs no Accessibility permission and never observes other keystrokes.
@MainActor
@Observable
final class GlobalHotKeyCenter {
    static let defaultsKey = "sidelamp.prefs.companionHotKey"
    private static let signature: OSType = 0x534C_4D50 // 'SLMP'

    private(set) var combo: HotKeyCombo
    /// Plain-language reason the last registration failed, such as a combination another app holds.
    private(set) var registrationError: String?
    @ObservationIgnored var onPress: (@MainActor () -> Void)?

    @ObservationIgnored private let defaults: UserDefaults?
    @ObservationIgnored private var hotKeyRef: EventHotKeyRef?
    @ObservationIgnored private var handlerRef: EventHandlerRef?

    init(defaults: UserDefaults? = .standard) {
        self.defaults = defaults
        combo = defaults?.data(forKey: Self.defaultsKey)
            .flatMap { try? JSONDecoder().decode(HotKeyCombo.self, from: $0) } ?? .companionDefault
        installHandler()
        registrationError = register(combo)
    }

    isolated deinit {
        unregister()
        if let handlerRef { RemoveEventHandler(handlerRef) }
    }

    /// Rebinds to `newCombo`; when the system refuses it, the previous binding stays and the reason is kept.
    @discardableResult
    func rebind(to newCombo: HotKeyCombo) -> Bool {
        unregister()
        if let error = register(newCombo) {
            registrationError = error
            register(combo)
            return false
        }
        combo = newCombo
        registrationError = nil
        if newCombo == .companionDefault {
            defaults?.removeObject(forKey: Self.defaultsKey)
        } else if let data = try? JSONEncoder().encode(newCombo) {
            defaults?.set(data, forKey: Self.defaultsKey)
        }
        return true
    }

    /// Releases the binding while a new combination is being recorded, so pressing the current one is captured.
    func suspend() {
        unregister()
    }

    func resume() {
        guard hotKeyRef == nil else { return }
        registrationError = register(combo)
    }

    fileprivate func handlePress() {
        onPress?()
    }

    @discardableResult
    private func register(_ combo: HotKeyCombo) -> String? {
        var ref: EventHotKeyRef?
        let status = RegisterEventHotKey(
            UInt32(combo.keyCode), combo.carbonModifiers,
            EventHotKeyID(signature: Self.signature, id: 1),
            GetApplicationEventTarget(), 0, &ref
        )
        guard status == noErr, let ref else {
            return status == eventHotKeyExistsErr
                ? AppLS("\(combo.displayString) 已被其他应用占用，请换一个组合。")
                : AppLS("无法注册 \(combo.displayString)（错误 \(status)）。")
        }
        hotKeyRef = ref
        return nil
    }

    private func unregister() {
        if let hotKeyRef { UnregisterEventHotKey(hotKeyRef) }
        hotKeyRef = nil
    }

    private func installHandler() {
        var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        InstallEventHandler(
            GetApplicationEventTarget(), globalHotKeyHandler, 1, &spec,
            Unmanaged.passUnretained(self).toOpaque(), &handlerRef
        )
    }
}

/// Carbon delivers hotkey events on the main thread's event loop.
nonisolated private func globalHotKeyHandler(_: EventHandlerCallRef?, _: EventRef?, _ userData: UnsafeMutableRawPointer?) -> OSStatus {
    guard let userData else { return OSStatus(eventNotHandledErr) }
    let center = Unmanaged<GlobalHotKeyCenter>.fromOpaque(userData).takeUnretainedValue()
    MainActor.assumeIsolated { center.handlePress() }
    return noErr
}

extension EnvironmentValues {
    /// The app's global hotkey registration; `nil` outside the app scenes.
    @Entry var companionHotKey: GlobalHotKeyCenter?
}

/// Shows the global combination and records a new one: click, press the keys, Esc cancels.
struct HotKeyRecorderButton: View {
    @Bindable var center: GlobalHotKeyCenter
    @State private var isRecording = false
    @State private var monitor: Any?

    var body: some View {
        HStack(spacing: 8) {
            Button {
                isRecording ? stopRecording() : startRecording()
            } label: {
                Text(isRecording ? AppLS("请按下新组合…") : center.combo.displayString)
                    .font(isRecording ? .body : .body.monospaced())
                    .frame(minWidth: 72)
            }
            .help(isRecording ? AppLS("按 Esc 取消") : AppLS("点按后按下新的快捷键组合"))
            .accessibilityLabel(isRecording ? AppLS("正在录制快捷键") : AppLS("快捷键 \(center.combo.displayString)，点按以更改"))

            if !isRecording && center.combo != .companionDefault {
                Button("恢复默认") { center.rebind(to: .companionDefault) }
            }
        }
        .onDisappear(perform: stopRecording)
    }

    private func startRecording() {
        center.suspend()
        isRecording = true
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            if event.keyCode == UInt16(kVK_Escape) {
                stopRecording()
            } else if let combo = HotKeyCombo(event: event) {
                stopRecording(applying: combo)
            } else {
                NSSound.beep()
            }
            return nil
        }
    }

    private func stopRecording(applying combo: HotKeyCombo?) {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
        guard isRecording else { return }
        isRecording = false
        if let combo, center.rebind(to: combo) { return }
        center.resume()
    }

    private func stopRecording() {
        stopRecording(applying: nil)
    }
}
