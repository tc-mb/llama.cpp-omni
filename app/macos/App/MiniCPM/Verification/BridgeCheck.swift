#if SIDELAMP_BRIDGE_CHECK
import AppKit
import Foundation
import SidelampDuplexCore
import SidelampDuplexUI
import SidelampMacMedia
import llama

/// Run only via scripts/check-bridge.sh. No app state, TCC requests, recordings or audio device.
@main @MainActor
struct BridgeCheck {
    private static func makeRouterContext(
        workDirectory: URL,
        markerName: String,
        deviceMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> (marker: O5LoadMarker, omni: OmniDuplexAdapter, turnBased: LlamaTurnBasedAdapter, router: DualEngineRuntimeRouter) {
        let marker = O5LoadMarker(url: workDirectory.appendingPathComponent(markerName))
        let omni = OmniDuplexAdapter(marker: marker)
        let turnBased = LlamaTurnBasedAdapter(markerDirectoryURL: workDirectory)
        let router = DualEngineRuntimeRouter(omni: omni, turnBased: turnBased, deviceMemoryBytes: deviceMemoryBytes)
        return (marker, omni, turnBased, router)
    }

    private static func makeTemporaryStore(runtime: AssistantRuntime, media: PreviewMediaHost) -> DuplexSessionStore {
        let store = DuplexSessionStore(
            runtime: runtime,
            mediaHost: media,
            platformVerified: OmniDuplexAdapter.callCapabilities.union([.turnBasedText, .turnBasedVisionDocs]),
            remindersPersistenceURL: nil,
            systemReminderSync: nil
        )
        store.isTemporary = true
        return store
    }

    private static func touchFile(
        _ relativePath: String,
        in root: URL,
        bytes: Data = Data("GGUF".utf8)
    ) throws -> URL {
        let fileURL = root.appendingPathComponent(relativePath)
        try FileManager.default.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try bytes.write(to: fileURL)
        return fileURL
    }

    private static func touchOmniBundle(
        in root: URL,
        name: String,
        token2WavDir: String,
        promptCacheFile: String
    ) throws -> URL {
        _ = try touchFile("\(name)/MiniCPM-o-5-CustomQuant-LES.gguf", in: root)
        for part in [
            "audio/MiniCPM-o-5-audio-F16.gguf",
            "tts/MiniCPM-o-5-tts-F16.gguf",
            "tts/MiniCPM-o-5-projector-F16.gguf",
            "\(token2WavDir)/\(promptCacheFile)",
            "\(token2WavDir)/encoder.gguf",
            "\(token2WavDir)/flow_matching.gguf",
            "\(token2WavDir)/flow_extra.gguf",
            "\(token2WavDir)/causal_hift.gguf",
        ] {
            _ = try touchFile("\(name)/\(part)", in: root)
        }
        return root.appendingPathComponent(name, isDirectory: true)
    }

    static func main() async throws {
        let args = CommandLine.arguments
        let directory = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        let ctx = makeRouterContext(workDirectory: directory, markerName: "check-loading")
        ctx.turnBased.weightResolver = { _ in nil }
        let omni = ctx.omni
        let router = ctx.router

        // Model-free native bridge & router contract assertions.
        precondition(omni_ios_sample_rate() == 16_000 && omni.runtimeProvenance == .native)
        precondition(!omni.supportsFiveTrack && omni.supportsTextOutput && !omni.usesSeparateSpecialistProcess)
        precondition(router.supportsCoResidentSpecialists && !router.usesSeparateSpecialistProcess)
        precondition(!router.supportsReminders && !router.supportsDocumentAttachments && router.aggregatedFootprintBytes == nil)
        precondition(omni.capabilities.contains(.autoBargeIn) && omni.capabilities.contains(.duplexTextInject))
        precondition(router.capabilities.contains(.turnBasedText) && router.capabilities.contains(.turnBasedVisionDocs))
        do {
            _ = try OmniDuplexAdapter.validateImport(directory)
            preconditionFailure("An empty directory was accepted")
        } catch OmniDuplexAdapter.AdapterError.invalidModelDirectory { }
        precondition(omni_ios_create_live(nil, nil, nil, nil, nil, 5, 4096, 256, nil, 0) == nil)

        try await runRouterContractChecks(workDirectory: directory)
        print("check: model-free bridge, import, and router contract checks passed")

        guard args.count > 1 else { return }

        if args[1] == "--multi-model", args.count >= 3 {
            try await runMultiModelCoResidencyCheck(modelsRoot: URL(fileURLWithPath: args[2], isDirectory: true),
                                                    workDirectory: directory)
            return
        }

        try await runLiveOmniCheck(
            modelURL: URL(fileURLWithPath: args[1]),
            fixturePrefix: args[2],
            unitCount: Int(args[3])!,
            marker: ctx.marker,
            omni: omni,
            router: router
        )
    }

    // MARK: - Live Single-Model Duplex E2E Check

    private static func runLiveOmniCheck(
        modelURL: URL,
        fixturePrefix: String,
        unitCount count: Int,
        marker: O5LoadMarker,
        omni: OmniDuplexAdapter,
        router: DualEngineRuntimeRouter
    ) async throws {
        let (root, assets) = try OmniDuplexAdapter.validateImport(modelURL)
        let media = PreviewMediaHost()
        let store = makeTemporaryStore(runtime: router, media: media)
        store.onVisionStopped = {
            media.captureTruth.cameraSending = false
            media.captureTruth.screenSending = false
            media.onCaptureTruthChanged?(media.captureTruth)
        }
        let deliver = router.onEvent!
        var epoch: UInt64 = 0
        var credit: UInt64 = 0
        var decisions = 0, captions = 0, voiced = 0, finals = 0, images = 0, closed = 0
        var playbackAckCount = 0, textAckCount = 0, contextResetCount = 0
        var lastSummary: LiveSessionSummary?
        var sawRealKVWithExtraCells = false
        var sawRealRTF = false
        var lastAudioEpoch: UInt64 = 0
        var textFinals = 0, audioPackets = 0
        var answer = "", spoken = ""
        var lastAudio: (seq: UInt64, epoch: UInt64, frames: UInt64)?

        store.onDiagnosticAudioPayload = { channel, _, e, seq, accepted, data in
            if channel == .generated24k {
                precondition(accepted && e == epoch && seq == credit && !data.isEmpty)
                lastAudioEpoch = e
            }
        }
        router.onEvent = { event in
            deliver(event)
            switch event {
            case .sessionReady(_, _, _, let e), .interrupted(let e, _):
                precondition(e > epoch)
                epoch = e
            case .suspended(_, let e, _):
                precondition((e ?? 0) > epoch)
                epoch = e!
            case .contextReset(let e):
                precondition(e == epoch)
                contextResetCount += 1
            case .inputCredit(let seq, _, let e):
                precondition(e == epoch)
                credit = seq
            case .decision(let kind, let text, let kv, let metrics, let seq, let e, _, _, let mode, _):
                precondition(e == epoch && seq == credit)
                if let kv {
                    precondition(kv.used > 0 && kv.capacity > 0 && kv.systemPreserved > 0)
                    if let pos = kv.nextPosition, kv.used > pos {
                        sawRealKVWithExtraCells = true
                    }
                }
                if let metrics {
                    precondition(metrics.msLlmPrefill == nil, "Unmeasured msLlmPrefill must stay nil")
                    if let rtf = metrics.rtf, rtf > 0 { sawRealRTF = true }
                }
                if mode == .audio { spoken += text }
                if mode == .text {
                    answer += text
                    if kind == .listenWithTail { textFinals += 1 }
                }
                if store.forceListen { precondition(kind == .listen && text.isEmpty) }
                decisions += 1
                if !text.isEmpty { captions += 1 }
            case .unitMetrics(let metrics, _, _, _):
                precondition(metrics.msLlmPrefill == nil)
                if metrics.rtf != nil { sawRealRTF = true }
                if metrics.visionFrame == .encoded { images += 1 }
            case .audioPCM24k(let seq, let e, let data, let final):
                audioPackets += 1
                precondition(e == epoch && seq == credit && !data.isEmpty && data.count.isMultiple(of: 2))
                if data.contains(where: { $0 != 0 }) { voiced += 1 }
                if final { finals += 1 }
                lastAudio = (seq, e, UInt64(data.count / 2))
            case .playbackAcked:
                playbackAckCount += 1
            case .textAcked:
                textAckCount += 1
            case .closed(_, let summary, _):
                closed += 1
                lastSummary = summary
            case .faulted(_, let reason):
                preconditionFailure("Unexpected bridge fault: \(reason)")
            default:
                break
            }
        }

        let request = BundleLoadRequest(directoryURL: root, modelFilename: assets.modelFilename,
                                        params: store.params, enableVision: assets.hasVisionWeights)
        try await store.loadModel(request)
        precondition(!marker.consume())
        precondition(store.engineRuntime.omni?.executor == "llama.cpp-omni")
        precondition(store.engineRuntime.omni?.loadingPolicy == .requiredStreaming(slots: 256))
        precondition(store.engineRuntime.omni?.activeUseMmap == false)
        precondition(store.engineRuntime.omni?.visionLoadMode == (assets.hasVisionWeights ? VisionLoadMode.eager : VisionLoadMode.none))
        print("check: loaded O5 vision=\(assets.hasVisionWeights) policy=\(String(describing: store.engineRuntime.omni?.loadingPolicy))")

        let silence = Data(count: 32_000)
        func start() async throws {
            try await store.startLiveSession()
            precondition(credit == 1 && store.hasInputCredit && store.hardwareCapture.micCapturing)
            precondition(store.visionState?.visionLoaded == assets.hasVisionWeights)
            precondition(!store.live.needsContextReminder)
            precondition((store.latestKv?.used ?? 0) > 0, "Expected real initial KV telemetry after begin_live")
        }
        func submit(_ pcm: Data) async throws {
            let expected = credit + 1
            let priorError = store.lastRuntimeError
            media.onCapturedAudioUnit?(pcm)
            let deadline = ContinuousClock.now + .seconds(65)
            while credit < expected, ContinuousClock.now < deadline, store.lastRuntimeError == priorError {
                try await Task.sleep(for: .milliseconds(10))
            }
            precondition(credit == expected && store.hasInputCredit, "Missing input credit")
        }
        func input(_ i: Int) -> Data {
            var pcm = [Float](repeating: 0, count: 16_000)
            let n = omni_ios_decode_wav(fixturePrefix + String(format: "%04d.wav", i), &pcm, Int32(pcm.count))
            precondition(n > 0)
            return pcm.map { Int16(clamping: Int($0 * 32768)) }.withUnsafeBytes { Data($0) }
        }
        func image(_ i: Int) throws -> Data {
            try Data(contentsOf: URL(fileURLWithPath: fixturePrefix + String(format: "%04d.jpg", i)))
        }

        try await start()
        for i in 0..<count {
            if assets.hasVisionWeights {
                let channel: LiveVisionChannel = i % 4 < 2 ? .camera : .screen
                try store.setVisionChannel(channel)
                media.captureTruth.cameraSending = channel == .camera
                media.captureTruth.screenSending = channel == .screen
                media.onCaptureTruthChanged?(media.captureTruth)
                store.updateVisionFrame(try image(i), from: channel)
                if !i.isMultiple(of: 2) { store.stopVisionSharing() }
            }
            try await submit(input(i))
            precondition(decisions == i + 1 && credit == UInt64(i + 2))
            precondition(images == (assets.hasVisionWeights ? i / 2 + 1 : 0))
            print("check: units=\(decisions) images=\(images) captions=\(captions) voiced=\(voiced) finals=\(finals) kv=\(store.latestKv?.used ?? 0)/\(store.latestKv?.capacity ?? 0)")
        }
        if count >= 12 && assets.hasVisionWeights {
            precondition(captions > 0 && voiced > 0 && finals > 0, "Fixture did not produce a complete audible reply")
            precondition(sawRealKVWithExtraCells, "Expected live_cells > n_past for vision units (M-RoPE extra cells)")
        }
        precondition(sawRealRTF && (store.latestKv?.used ?? 0) > 0)

        let oldEpoch = epoch
        await store.pauseForSystemReason(.userPaused)
        precondition(!store.isAnyCaptureActive && store.lifecycle == .paused)
        try await store.userResumeFromPause()
        if voiced > 0 {
            precondition(lastAudioEpoch == oldEpoch)
            if count == 12 { precondition(!store.live.needsContextReminder, "Failed to restore the reply boundary") }
        }
        do {
            try await router.pushAudioUnit(silence, imageJPEG: nil, forceListen: false, options: .init(expectedEpoch: oldEpoch))
            preconditionFailure("Stale input was accepted")
        } catch OmniDuplexAdapter.AdapterError.staleEpoch { }

        // Verify router refuses active-call O5 eviction & background specialist dispatch during active call.
        do {
            try await router.dispatchSpecialistTurn(
                TurnMessageRequest(messageID: UUID(), modelID: ModelCatalog.ocr10.id, prompt: "test",
                                   attachments: [], nCtx: 4096, history: []),
                specialist: ModelCatalog.ocr10
            )
            preconditionFailure("Expected specialist dispatch to be rejected during active O5 call")
        } catch DualEngineRuntimeRouter.RouterError.specialistBlockedDuringActiveCall { }

        try await store.setForceListen(true)
        try await submit(silence)
        try await submit(silence)
        try await store.setForceListen(false)
        await store.endLiveSession()
        precondition(lastSummary != nil && (lastSummary?.totalUnits ?? 0) >= UInt64(count + 2),
                     "Expected non-nil LiveSessionSummary on session close")

        try await start()
        try await submit(silence)
        precondition(lastAudioEpoch <= oldEpoch, "Previous speech replayed after a cut")
        await store.pauseForSystemReason(.userPaused)
        try await store.userResumeFromPause()
        precondition(!store.live.needsContextReminder, "Idle pause lost the context")
        await store.endLiveSession()
        precondition(decisions == count + 3 && closed == 2 && !store.isAnyCaptureActive)
        print("check: reply rollback, force listen, stale epoch, summary, and clean pause passed")

        store.setPushToListen(true)
        try await store.startLiveSession(systemPrompt: "请简短回答。")
        precondition(!store.micOn && !store.hardwareCapture.micCapturing)
        try store.beginPushToTalk()
        let beforeStill = images
        if assets.hasVisionWeights {
            try await store.sendHDVisionFrame(image(0))
            precondition(store.hasPendingPairedStillFrame)
        }
        try await submit(silence)
        store.endPushToTalk()
        precondition(!store.micOn && !store.hardwareCapture.micCapturing)
        try await store.interruptResponse()
        if assets.hasVisionWeights {
            precondition(images == beforeStill + 1 && !store.hasPendingPairedStillFrame)
            try await store.sendHDVisionFrame(image(1), advanceMutedVisionFrame: true)
            precondition(images == beforeStill + 2 && !store.hardwareCapture.micCapturing)
            print("check: still paired with PTT and muted still without microphone passed")
        }
        await store.endLiveSession()

        try await store.startAmbientListeningSession()
        precondition(store.micOn && store.hardwareCapture.micCapturing && !store.live.usesPushToListen)
        try await submit(silence)
        await store.endLiveSession()
        store.setPushToListen(false)
        try store.setPresenceSensingEnabled(true)
        precondition(store.hardwareCapture.cameraSending)
        store.setToolChannelEnabled(.camera, enabled: false)
        precondition(!store.hardwareCapture.cameraSending)
        try store.setPresenceSensingEnabled(false)
        store.setToolChannelEnabled(.camera, enabled: true)
        precondition(!store.hardwareCapture.cameraSending && closed == 4)

        if count >= 12 && assets.hasVisionWeights {
            try await start()
            let beforeReply = voiced
            for i in 0..<12 {
                if i.isMultiple(of: 2) { try await store.sendHDVisionFrame(image(i)) }
                try await submit(input(i))
                if voiced > beforeReply { break }
            }
            precondition(voiced > beforeReply)
            let speakingEpoch = epoch
            try await store.interruptResponse()
            precondition(epoch > speakingEpoch && !store.live.needsContextReminder)
            try await store.setForceListen(true)
            try await submit(silence)
            precondition(lastAudioEpoch == speakingEpoch)
            await store.endLiveSession()
            print("check: manual cut retained earlier context; no stale PCM after cut")
        }

        func ask(_ prompt: String, image: Data? = nil) async throws {
            answer = ""
            let priorError = store.lastRuntimeError
            let before = (finals: textFinals, audio: audioPackets, decisions: decisions, images: images)
            try await store.submitUnifiedMessage(text: prompt, imageJPEG: image)
            let deadline = ContinuousClock.now + .seconds(30)
            while textFinals == before.finals && ContinuousClock.now < deadline && store.lastRuntimeError == priorError {
                try await Task.sleep(for: .milliseconds(20))
                if decisions > before.decisions && !store.isWriting && store.hasInputCredit && textFinals > before.finals { break }
            }
            precondition(textFinals == before.finals + 1 && !answer.isEmpty && !store.isWriting)
            guard let entry = store.transcript.last, case .model(let delivered, false) = entry.kind,
                  entry.outputMode == .text, delivered == answer else { preconditionFailure("Missing text delivery") }
            precondition(!store.hardwareCapture.micCapturing && !store.micOn && audioPackets == before.audio)
            precondition(images == before.images + (image == nil ? 0 : 1))
        }

        do {
            try await store.submitUnifiedMessage(text: String(repeating: "字", count: 683))
            preconditionFailure("Oversized UTF-8 input started a session")
        } catch StoreActionRejection.textTooLong { }
        precondition(!store.isLiveNonEnded && !store.isAnyCaptureActive)

        try await ask("17加26等于多少？只回答数字。")
        precondition(answer.contains("43") || answer.contains("四十三"))
        precondition(textAckCount > 0, "Expected .textAcked event")
        print("check: cold silent answer 43, no microphone or PCM")
        let textSession = store.liveSessionID

        if assets.hasVisionWeights {
            for channel in [0, 2] {
                let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 336, pixelsHigh: 336,
                                              bitsPerSample: 8, samplesPerPixel: 3, hasAlpha: false, isPlanar: false,
                                              colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
                let pixels = bitmap.bitmapData!
                pixels.initialize(repeating: 0, count: bitmap.bytesPerPlane)
                for y in 0..<bitmap.pixelsHigh {
                    for x in 0..<bitmap.pixelsWide { pixels[y * bitmap.bytesPerRow + 3 * x + channel] = 255 }
                }
                try await ask("这张图片是什么颜色？只说颜色。", image: bitmap.representation(using: .jpeg, properties: [:])!)
                precondition(answer.contains(channel == 0 ? "红" : "蓝"))
            }

            // State 1 (`-2`): lossless bad-image rejection via real Store path keeps weights, session, credit, and follow-up intact.
            let epochBeforeBad = epoch
            let kvBeforeBad = store.latestKv?.used
            do {
                try await store.submitUnifiedMessage(text: "这张坏图是什么颜色？", imageJPEG: Data([0, 1, 2]))
                preconditionFailure("Invalid image was accepted")
            } catch OmniDuplexAdapter.AdapterError.invalidInput { }
            precondition(router.isOmniLoaded && store.isModelLoaded && store.liveSessionID == textSession)
            precondition(epoch == epochBeforeBad && store.hasInputCredit && !store.live.needsContextReminder)
            precondition(store.latestKv?.used == kvBeforeBad)
            try await ask("刚才我们聊的最后一张正常图片是什么颜色？只说颜色。")
            precondition(answer.contains("蓝"), "Expected lossless continuation after -2 bad image, got: \(answer)")
            print("check: State 1 bad-image (-2) lossless rejection preserved session, credit, and context")
        }

        let previousEpoch = epoch
        try await store.startVoiceCall()
        precondition(textSession != nil && store.liveSessionID == textSession && store.hardwareCapture.micCapturing)
        let beforeSpoken = (voiced, finals, textFinals)
        spoken = ""
        try await store.submitUnifiedMessage(text: assets.hasVisionWeights ? "刚才最后一张图是什么颜色？只说颜色。" : "刚才算出的答案是多少？")
        for _ in 0..<10 where finals == beforeSpoken.1 { try await submit(silence) }
        precondition(epoch == previousEpoch && store.liveSessionID == textSession)
        precondition(voiced > beforeSpoken.0 && finals == beforeSpoken.1 + 1 && textFinals == beforeSpoken.2)
        precondition(assets.hasVisionWeights ? spoken.contains("蓝") : spoken.contains("43") || spoken.contains("四十三"))
        print("check: promoted in-place; typed follow-up recalled previous answer with voiced PCM")
        guard let played = lastAudio, played.epoch == epoch else { preconditionFailure("Missing spoken reply") }
        media.onPlayedFramesAdvanced?(played.seq, played.epoch, played.frames)
        // Bounded poll for async ackPlayback task to deliver `.playbackAcked`.
        let ackDeadline = ContinuousClock.now + .seconds(2)
        while playbackAckCount == 0 && ContinuousClock.now < ackDeadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        precondition(playbackAckCount > 0, "Expected .playbackAcked event")
        store.setMicMuted(true)
        try await ask("请用一句话问好。")
        precondition(store.liveSessionID == textSession && store.isVoiceSession && !store.live.needsContextReminder)
        print("check: muted call returned to text without restarting capture")

        // State 2: post-enqueue failure preserves weights, rebuilds session (`end -> begin_live`), emits `.contextReset`, and recovers cleanly.
        let epochBeforeReset = epoch
        let resetsBefore = contextResetCount
        await omni.injectNextUnitPostEnqueueFailureOnce()
        // Store resolves the interrupted direct-unit waiter cleanly when the runtime emits `.interrupted` + `.contextReset` on a new epoch.
        try await store.submitUnifiedMessage(text: "触发一次入队后异常恢复。")
        precondition(router.isOmniLoaded && store.isModelLoaded)
        precondition(epoch > epochBeforeReset && contextResetCount == resetsBefore + 1)
        precondition(store.live.needsContextReminder, "Expected needsContextReminder == true after .contextReset")
        precondition(store.hasInputCredit)
        try await ask("恢复后请问 6 加 7 等于多少？只回答数字。")
        precondition(answer.contains("13") || answer.contains("十三"))
        print("check: State 2 post-enqueue contextReset preserved weights, signaled needsContextReminder, and recovered")

        await store.endLiveSession()
        store.isTemporary = false
        store.customSystemPrompt = PersonaPresetItem.composeLiveSystemPrompt()
        try await ask("我叫小雪，请重复一次我的名字。")
        precondition(answer.contains("小雪"))
        let beforeInterrupt = epoch
        try await store.submitUnifiedMessage(text: "请从一开始数到一百，一个一个数。")
        let deadline = ContinuousClock.now + .seconds(12)
        while store.activeLiveModelEntryID == nil && store.isWriting && ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        precondition(store.isWriting && store.activeLiveModelEntryID != nil)
        try await store.interruptResponse()
        precondition(epoch > beforeInterrupt && !store.isWriting && !store.live.needsContextReminder)
        guard case .model(_, true) = store.transcript.last?.kind else { preconditionFailure("Missing interruption") }
        try await ask("不用数了。请问我叫什么名字？")
        precondition(answer.contains("小雪"))
        print("check: interrupted partial writing; default persona recalled the name from before the cut")
        await store.endLiveSession()
        try await store.unloadModel()
        precondition(!store.isAnyCaptureActive && !store.isModelLoaded)
        print("check: custom prompt, push-to-talk, continuous listening, and unload passed")
    }

    // MARK: - Model-Free Router & Store Contract Checks

    private static func runRouterContractChecks(workDirectory: URL) async throws {
        // 1. No silent fallback to uninstalled text15B (ported from ModelChecks.swift).
        let isolated = makeRouterContext(workDirectory: workDirectory, markerName: "m-isolated")
        isolated.turnBased.weightResolver = { _ in nil }
        let isolatedTB = isolated.turnBased
        let isolatedRouter = isolated.router
        let textReq = TurnMessageRequest(
            messageID: UUID(),
            modelID: ModelCatalog.omni5.id,
            prompt: "hello",
            attachments: [],
            nCtx: 4096,
            history: []
        )
        precondition(isolatedRouter.selectCoResidentSpecialist(for: textReq) == nil,
                     "Expected nil specialist when no weights are installed")
        do {
            try await isolatedRouter.sendTurnMessage(textReq)
            preconditionFailure("Expected sendTurnMessage to reject when no specialist weights exist")
        } catch StoreActionRejection.capabilityUnavailable(.turnBasedText) { }

        // 2. Document attachment rejected honestly since supportsDocumentAttachments == false.
        do {
            let docReq = TurnMessageRequest(
                messageID: UUID(),
                modelID: ModelCatalog.ocr10.id,
                prompt: "read pdf",
                attachments: [TurnAttachment(filename: "doc.pdf", kind: .document, byteCount: 128)],
                nCtx: 4096,
                history: []
            )
            try await isolatedTB.dispatchSpecialistTurn(docReq, specialist: ModelCatalog.ocr10)
            preconditionFailure("Expected document attachment to be rejected")
        } catch LlamaTurnBasedAdapter.AdapterError.unsupportedDocumentAttachment { }

        // 3. O5 import structure validation (non-hardcoded O5 filename + rejection of incomplete/duplicate/4.5 dirs).
        let fm = FileManager.default
        let importRoot = workDirectory.appendingPathComponent("import-check", isDirectory: true)
        defer { try? fm.removeItem(at: importRoot) }
        let customO5Dir = try touchOmniBundle(
            in: importRoot,
            name: "o5-custom",
            token2WavDir: "token2wav",
            promptCacheFile: "prompt_cache.gguf"
        )
        let validatedNoVis = try OmniDuplexAdapter.validateOmniDirectory(customO5Dir)
        precondition(validatedNoVis.modelFilename == "MiniCPM-o-5-CustomQuant-LES.gguf" && !validatedNoVis.hasVisionWeights)
        _ = try touchFile("o5-custom/vision/MiniCPM-o-5-vision-F16.gguf", in: importRoot)
        let validatedVis = try OmniDuplexAdapter.validateOmniDirectory(customO5Dir)
        precondition(validatedVis.hasVisionWeights)
        let o45 = try touchFile("o45/MiniCPM-o-4_5-Q4_K_M.gguf", in: importRoot)
        do {
            _ = try OmniDuplexAdapter.validateOmniDirectory(o45.deletingLastPathComponent())
            preconditionFailure("O4.5 must be rejected")
        } catch OmniDuplexAdapter.AdapterError.invalidModelDirectory { }

        // 3a. token2wav-gguf/ fallback layout and placeholder GGUF step inspection.
        let t2wFallbackDir = try touchOmniBundle(
            in: importRoot,
            name: "o5-t2w-gguf",
            token2WavDir: "token2wav-gguf",
            promptCacheFile: "prompt_cache.gguf"
        )
        let validatedFallback = try OmniDuplexAdapter.validateOmniDirectory(t2wFallbackDir)
        precondition(validatedFallback.modelFilename == "MiniCPM-o-5-CustomQuant-LES.gguf" && !validatedFallback.hasVisionWeights)
        precondition(GGUFModelInspector.token2WavPromptCacheSteps(
            at: t2wFallbackDir.appendingPathComponent("token2wav-gguf/prompt_cache.gguf")
        ) == nil)
        precondition(GGUFModelInspector.token2WavPromptCacheSteps(
            at: t2wFallbackDir.appendingPathComponent("token2wav-gguf/missing.gguf")
        ) == nil)
        let fallbackAvail = OmniLiveEngine.token2WavAvailability(in: t2wFallbackDir)
        precondition(!fallbackAvail.fiveStep && fallbackAvail.tenStep && fallbackAvail.directPromptCacheSteps == nil)

        // 5-step-only fallback directory (no prompt_cache.gguf) resolves to 5-step.
        let t2wFiveOnlyDir = try touchOmniBundle(
            in: importRoot,
            name: "o5-t2w-5step",
            token2WavDir: "token2wav-gguf",
            promptCacheFile: "prompt_cache.5step.gguf"
        )
        _ = try OmniDuplexAdapter.validateOmniDirectory(t2wFiveOnlyDir)
        let fiveOnlyAvail = OmniLiveEngine.token2WavAvailability(in: t2wFiveOnlyDir)
        precondition(fiveOnlyAvail.fiveStep && !fiveOnlyAvail.tenStep && fiveOnlyAvail.directPromptCacheSteps == nil)
        let fiveOnlyResolved = O5LoadingPolicy.requiredStreaming(slots: 256).resolve(
            O5LoadOptions(token2WavSteps: 10),
            fiveStepAvailable: fiveOnlyAvail.fiveStep,
            tenStepAvailable: fiveOnlyAvail.tenStep
        )
        precondition(fiveOnlyResolved.token2WavSteps == 5)

        // 4. DualEngineRuntimeRouter emits .residentModelReleased(id:) cleanly while O5 is resident (no double-emit).
        let co = makeRouterContext(workDirectory: workDirectory, markerName: "m-coresident")
        let coOmni = co.omni
        let coTB = co.turnBased
        let coRouter = co.router
        coOmni.setLoadedRequestForTesting(BundleLoadRequest(
            directoryURL: t2wFallbackDir,
            modelFilename: "MiniCPM-o-5-CustomQuant-LES.gguf",
            params: DuplexTuningParams(),
            enableVision: false
        ))
        defer { coOmni.setLoadedRequestForTesting(nil) }

        var releasedIDs: [String] = []
        var sawBundleUnloaded = false
        coRouter.onEvent = { event in
            switch event {
            case .residentModelReleased(let id):
                releasedIDs.append(id)
            case .bundleUnloaded:
                sawBundleUnloaded = true
            default:
                break
            }
        }
        let ocrTelemetry = SpecialistRuntimeTelemetry(
            modelID: ModelCatalog.ocr10.id,
            modelName: ModelCatalog.ocr10.displayName,
            lesActive: false
        )
        let v1BTelemetry = SpecialistRuntimeTelemetry(
            modelID: ModelCatalog.vision1B.id,
            modelName: ModelCatalog.vision1B.displayName,
            lesActive: false
        )

        // (a) Unload co-resident specialist (.specialistRuntimeUpdated(nil) followed by .bundleUnloaded).
        coTB.onEvent?(.specialistRuntimeUpdated(ocrTelemetry))
        coTB.onEvent?(.specialistRuntimeUpdated(nil))
        coTB.onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
        precondition(releasedIDs == [ModelCatalog.ocr10.id] && !sawBundleUnloaded,
                     "Expected exactly one .residentModelReleased for co-resident unload, got \(releasedIDs)")

        // (b) Replace specialist A with B while O5 is resident.
        releasedIDs.removeAll()
        coTB.onEvent?(.specialistRuntimeUpdated(ocrTelemetry))
        coTB.onEvent?(.specialistRuntimeUpdated(v1BTelemetry))
        precondition(releasedIDs == [ModelCatalog.ocr10.id],
                     "Expected .residentModelReleased for replaced specialist, got \(releasedIDs)")

        // (c) Failed switch B -> C after unloadLocked() emits only .specialistRuntimeUpdated(nil).
        releasedIDs.removeAll()
        coTB.onEvent?(.specialistRuntimeUpdated(nil))
        precondition(releasedIDs == [ModelCatalog.vision1B.id],
                     "Expected .residentModelReleased after failed replacement, got \(releasedIDs)")

        // (d) Direct .bundleUnloaded without preceding .specialistRuntimeUpdated(nil) emits once and never doubles.
        releasedIDs.removeAll()
        coTB.onEvent?(.specialistRuntimeUpdated(ocrTelemetry))
        coTB.onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
        coTB.onEvent?(.bundleUnloaded(helperFootprintBytes: nil))
        precondition(releasedIDs == [ModelCatalog.ocr10.id] && !sawBundleUnloaded,
                     "Expected single .residentModelReleased on direct .bundleUnloaded, got \(releasedIDs)")

        // (e) Standalone specialist unloadBundle() emits .specialistRuntimeUpdated(nil) -> .bundleUnloaded without .residentModelReleased.
        coOmni.setLoadedRequestForTesting(nil)
        var standaloneEvents: [String] = []
        coRouter.onEvent = { event in
            switch event {
            case .residentModelReleased(let id):
                releasedIDs.append(id)
                standaloneEvents.append("released:\(id)")
            case .specialistRuntimeUpdated(let telemetry):
                standaloneEvents.append(telemetry == nil ? "specialist:nil" : "specialist:\(telemetry!.modelID)")
            case .bundleUnloaded:
                standaloneEvents.append("bundleUnloaded")
            default:
                break
            }
        }
        let fakeLocation = LlamaTurnBasedAdapter.SpecialistWeightLocation(
            modelURL: t2wFallbackDir.appendingPathComponent("MiniCPM-o-5-CustomQuant-LES.gguf"),
            mmprojURL: nil
        )
        coTB.setLoadedProfileForTesting(ModelCatalog.ocr10, location: fakeLocation)
        coTB.onEvent?(.specialistRuntimeUpdated(ocrTelemetry))
        releasedIDs.removeAll()
        standaloneEvents.removeAll()
        try await coRouter.unloadBundle()
        precondition(releasedIDs.isEmpty && standaloneEvents == ["specialist:nil", "bundleUnloaded"],
                     "Expected standalone unloadBundle() to emit [specialist:nil, bundleUnloaded] without residentModelReleased, got \(standaloneEvents)")

        // (f) Standalone specialist .specialistRuntimeUpdated(nil) outside unloadBundle (abort/failed load) still emits .residentModelReleased.
        coTB.setLoadedProfileForTesting(ModelCatalog.ocr10, location: fakeLocation)
        coTB.onEvent?(.specialistRuntimeUpdated(ocrTelemetry))
        releasedIDs.removeAll()
        standaloneEvents.removeAll()
        coTB.onEvent?(.specialistRuntimeUpdated(nil))
        precondition(releasedIDs == [ModelCatalog.ocr10.id] && standaloneEvents == ["released:\(ModelCatalog.ocr10.id)", "specialist:nil"],
                     "Expected standalone .specialistRuntimeUpdated(nil) to still emit residentModelReleased, got \(standaloneEvents)")
        coTB.setLoadedProfileForTesting(nil, location: nil)

        // 5. Pre-cancelled EngineCancellationToken stays cancelled across LlamaTurnBasedEngine.generate entry.
        let preCancelled = EngineCancellationToken()
        preCancelled.cancel()
        precondition(preCancelled.isCancelled)
        let isolatedEngine = LlamaTurnBasedEngine()
        do {
            _ = try await isolatedEngine.generate(
                TurnGenerationRequest(userPrompt: "noop"),
                cancelToken: preCancelled
            )
            preconditionFailure("Expected unloaded engine to throw .modelNotLoaded")
        } catch LlamaTurnBasedEngineError.modelNotLoaded { }
        precondition(preCancelled.isCancelled, "Pre-cancelled EngineCancellationToken must not be reset")
        let callbackAborted = withExtendedLifetime(preCancelled) {
            EngineCancellationToken.cAbortCallback(Unmanaged.passUnretained(preCancelled).toOpaque())
        }
        precondition(callbackAborted, "cAbortCallback must observe pre-cancelled token")
        await isolatedTB.cancelTurnGeneration()
    }

    // MARK: - Live Multi-Model Co-Residency & Mutual-Eviction Check

    private static func runMultiModelCoResidencyCheck(modelsRoot: URL, workDirectory: URL) async throws {
        let o5Dir = modelsRoot.appendingPathComponent("MiniCPM-Omni-5", isDirectory: true)
        let ocrDir = modelsRoot.appendingPathComponent("MiniCPM-OCR-1.0-gguf", isDirectory: true)
        let v35Dir = modelsRoot.appendingPathComponent("MiniCPM-V-4.7-35B-A3B-gguf", isDirectory: true)

        let gib: UInt64 = 1 << 30
        // Simulate 32 GB Mac budget so O5 + OCR co-reside while O5 + 35B must mutually evict.
        let mm = makeRouterContext(workDirectory: workDirectory, markerName: "o5-mm-loading", deviceMemoryBytes: 32 * gib)
        let tb = mm.turnBased
        let router = mm.router

        let (_, o5Assets) = try OmniDuplexAdapter.validateImport(o5Dir)
        let ocrVal = try LlamaTurnBasedAdapter.validateImportURL(ocrDir)
        let v35Val = try LlamaTurnBasedAdapter.validateImportURL(v35Dir)
        router.registerSpecialistWeights(ocrVal)
        router.registerSpecialistWeights(v35Val)
        router.omniBundleRequestProvider = {
            BundleLoadRequest(directoryURL: o5Dir, modelFilename: o5Assets.modelFilename,
                              params: DuplexTuningParams(), enableVision: o5Assets.hasVisionWeights)
        }

        let media = PreviewMediaHost()
        let store = makeTemporaryStore(runtime: router, media: media)

        // A. Load O5, then switch to OCR 1.0 under 32 GB budget -> BOTH stay co-resident!
        try await store.loadModel(BundleLoadRequest(
            directoryURL: o5Dir,
            modelFilename: o5Assets.modelFilename,
            params: store.params,
            enableVision: o5Assets.hasVisionWeights
        ))
        precondition(router.isOmniLoaded && !router.isSpecialistLoaded)

        try await store.switchModel(to: ModelCatalog.ocr10)
        precondition(router.isOmniLoaded && router.isSpecialistLoaded,
                     "32 GB: O5 + OCR 1.0 must co-reside in-process")
        // Instant switch back to O5 (zero reload).
        let t0 = ContinuousClock.now
        try await store.switchModel(to: ModelCatalog.omni5)
        let dt = ContinuousClock.now - t0
        let switchMs = Double(dt.components.seconds) * 1000.0 + Double(dt.components.attoseconds) / 1e15
        precondition(router.isOmniLoaded && router.isSpecialistLoaded && switchMs < 200,
                     "Expected instant co-resident switch back to O5, took \(switchMs)ms")
        print(String(format: "check[multi]: O5 + OCR 1.0 co-resident switch ok (%.1f ms)", switchMs))

        // B. Under 16 GB budget, background dispatch of OCR must REFUSE without silently evicting O5.
        router.deviceMemoryBytes = 16 * gib
        try await tb.unloadBundle()
        precondition(router.isOmniLoaded && !router.isSpecialistLoaded)
        do {
            try await router.dispatchSpecialistTurn(
                TurnMessageRequest(messageID: UUID(), modelID: ModelCatalog.ocr10.id, prompt: "read",
                                   attachments: [], nCtx: 4096, history: []),
                specialist: ModelCatalog.ocr10
            )
            preconditionFailure("16 GB background dispatch must reject without silently evicting O5")
        } catch DualEngineRuntimeRouter.RouterError.coResidencyBudgetExceeded { }
        precondition(router.isOmniLoaded, "Background dispatch must NEVER silently evict O5")
        print("check[multi]: 16 GB background dispatch refused without evicting O5")

        // C. Under 16 GB budget (where O5 + 35B LES requires eviction), active-call O5 must refuse manual switch to 35B LES.
        router.deviceMemoryBytes = 16 * gib
        try await store.startLiveSession()
        do {
            try await router.selectModelProfile(ModelCatalog.vision35B)
            preconditionFailure("Expected active O5 call to block evicting O5 for 35B")
        } catch DualEngineRuntimeRouter.RouterError.cannotEvictActiveOmniCall { }
        precondition(router.isOmniLoaded)
        await store.endLiveSession()
        print("check[multi]: active O5 call refused eviction for 35B")

        // D. Manual switch from idle O5 -> 35B LES must safely evict O5 and load 35B,
        //    and switching back 35B -> O5 must safely evict 35B and reload O5.
        try await store.switchModel(to: ModelCatalog.vision35B)
        precondition(!router.isOmniLoaded && router.isSpecialistLoaded && tb.loadedProfile?.id == ModelCatalog.vision35B.id,
                     "Expected manual switch to 35B LES to evict idle O5 and load 35B")
        print("check[multi]: O5 -> 35B LES mutual-eviction switch ok")

        try await store.switchModel(to: ModelCatalog.omni5)
        precondition(router.isOmniLoaded && !router.isSpecialistLoaded,
                     "Expected manual switch back to O5 to evict idle 35B and reload O5")
        print("check[multi]: 35B LES -> O5 mutual-eviction switch ok")

        try await store.unloadModel()
        precondition(!router.isOmniLoaded && !router.isSpecialistLoaded && !store.isModelLoaded)
        print("check[multi]: ALL MULTI-MODEL CO-RESIDENCY & EVICTION CHECKS PASSED")
    }
}
#endif
