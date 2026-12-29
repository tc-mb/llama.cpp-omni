# LComni · macOS

Native Apple Silicon macOS client for `llama.cpp-omni`. LComni runs **MiniCPM-o-5_5** full-duplex voice, vision, and text alongside in-process **MiniCPM** turn-based specialists (`MiniCPM-V 4.7 1B`, `MiniCPM5 15B-A2.5B`, `MiniCPM-V 4.7 35B-A3B`, and `MiniCPM-OCR 1.0`) through a single static `llama.xcframework`—no local server CLI or separate helper process required.

## Prerequisites

- **Hardware:** Apple Silicon Mac (`arm64`)
- **OS:** macOS 26.0 or later
- **Toolchain:** Xcode with macOS 26+ SDK and Swift 6.3+ toolchain
- **Build tools:** CMake (Ninja recommended; `build-xcframework.sh` supports both Ninja and Make in isolated build directories)

## Build from Source

Run all commands from the repository root:

```sh
# 1. Build the static macOS llama.xcframework and Config/Engine.xcconfig
app/macos/scripts/build-xcframework.sh

# 2. Build LComni (Debug)
xcodebuild -project app/macos/App/LComni.xcodeproj -scheme LComni \
  -configuration Debug -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath app/macos/build/Debug CODE_SIGNING_ALLOWED=NO ENABLE_DEBUG_DYLIB=NO build

# 3. Launch
open -n app/macos/build/Debug/Build/Products/Debug/LComni.app
```

For a Release build:

```sh
xcodebuild -project app/macos/App/LComni.xcodeproj -scheme LComni \
  -configuration Release -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath app/macos/build/Release CODE_SIGNING_ALLOWED=NO build
```

Rebuild `app/macos/thirdparty/llama.xcframework` whenever you change C/C++ engine code under `src/` or `tools/omni/`. The framework contains only a native macOS `arm64` static slice built directly from this repository. Default reference voice assets come from `tools/omni/assets/default_ref_audio/`.

The checked-in Xcode project intentionally leaves `DEVELOPMENT_TEAM` unset. If you want stable macOS TCC permission grants (microphone, camera, screen recording) across rebuilds, select your own signing team in Xcode or run `app/macos/scripts/build-signed-app.sh --no-timestamp` with a local development certificate.

## Acquiring Models

No model weights are bundled in the app.

### In-App Managed Downloads (3-Host Racing)

LComni includes verified download manifests with SHA-256 verification for:

- **MiniCPM-V 4.7 1B** (`MiniCPM-V-4_7-1B-Q4_K_M.gguf` + `mmproj-model-f16.gguf`)
- **MiniCPM5 15B-A2.5B** (`MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf`, LES expert streaming)
- **MiniCPM-V 4.7 35B-A3B** (`LCO-MiniCPM-V-4_7-35B-A3B-mix_q3gud_im.gguf` + `mmproj-model-f16.gguf`, LES expert streaming)

Downloads probe `huggingface.co`, `hf-mirror.com`, and `modelscope.cn` concurrently with a header-only 1-byte `Range: bytes=0-0` request, stream from the fastest reachable host with strict `206 Content-Range` resume validation, verify SHA-256 checksums, and swap verified weights into place atomically.

### Local Folder Import

- **MiniCPM-o-5_5:** Select the model directory (or its GGUF file) containing the LLM GGUF along with `audio/`, `tts/` (including projector), `token2wav/`, and optional `vision/` (camera/screen sharing is enabled when vision weights are present). When supported, [Token2WavCacheStager](Packages/LComniMacMedia/Sources/LComniMacMedia/Token2WavCacheStager.swift) stages the 5-step cache inside the app's cache directory without modifying source weights.
- **MiniCPM-OCR 1.0:** Import a local folder containing the OCR GGUF and matching `mmproj` file for high-precision document/table OCR with numeric confidence checks.

## Verification & Tests

```sh
# 1. Run unit tests across all four local Swift packages
for pkg in app/macos/Packages/*; do swift test --package-path "$pkg" || break; done

# 2. Verify C bridge, invalid-import rejection, and capability bounds (no weights needed)
app/macos/scripts/check-bridge.sh

# 3. End-to-end MiniCPM-o-5_5 duplex replay with local weights (default 12 frames, max 36)
app/macos/scripts/check-bridge.sh "$OMNI_O5_MODELS" 12

# 4. Native CLI text & solid-color vision smoke test against the same weights
python3 app/macos/scripts/check-chat.py "$OMNI_O5_MODELS"
```

`check-bridge.sh` exercises the real `DuplexSessionStore` and native engine with `PreviewMediaHost` standing in for hardware capture/playback. It does not request system permissions and does not substitute for manual hardware testing of speaker/headphone AEC, TCC permission denial recovery, or 16 GB unified-memory devices.

## Privacy & Local-Only Defaults

- **100% on-device inference:** All text, image, camera, and voice processing stays on your Mac. There is no analytics SDK, no crash reporting service, no user account, and no remote inference fallback.
- **Explicit network boundaries:** Offline mode blocks every outbound request before any socket is opened. When online, the only outbound traffic is user-initiated model downloads and their host probes, recorded in the local network activity log.
- **User-controlled retention & diagnostics:** Diagnostic traces are disabled by default. Microphone/camera/screen permissions, optional desk presence detection (local Vision framework only; frames are never sent to the model), and local audio retention can be toggled in Settings.

## Usage & Session Architecture

- **Unified text, image, and voice:** Type in the main window for silent text replies (with quote-reply and edit-last-prompt support), attach or paste images, or start a live voice call in the same session without resetting context. Switch between MiniCPM-o-5_5 and specialists with `⌘K`.
- **Hands-free, push-to-talk, and continuous listening:** Live calls support hands-free mode (with "wait for me to finish" hold) and push-to-talk. Continuous listening can be toggled independently from the toolbar, floating companion bar, menu bar, or Settings.
- **In-process runtime routing:** [DualEngineRuntimeRouter](App/LComni/Adapter/DualEngineRuntimeRouter.swift) coordinates [OmniDuplexAdapter](App/LComni/Adapter/OmniDuplexAdapter.swift) (MiniCPM-o-5_5) and [LlamaTurnBasedAdapter](App/LComni/Adapter/LlamaTurnBasedAdapter.swift) (`llama` + `mtmd`) inside the app process, allowing lightweight co-residency on 32 GB+ Macs and safe idle eviction on tighter memory budgets.
- **MiniCPM-o-5_5 duplex semantics:** Text turns advance MiniCPM-o-5_5 using a silence frame with a single `<input_event_slot>` tokenized as plain text (no special-token injection). `omni_ios_cut_reply` rolls back an interrupted reply cleanly to its pre-speech checkpoint, or resets context with a user notice if the rolling window has already evicted that checkpoint.

## Known v1 Boundaries

- **Images only (no PDF input yet):** Vision and OCR specialists accept image attachments, screenshots, and camera frames; native PDF parsing is not enabled in v1.
- **No Apple Reminders sync:** Apple Reminders integration is intentionally disabled in this release.
- **Fixed reference voice:** MiniCPM-o-5_5 uses the bundled reference voice assets (`tools/omni/assets/default_ref_audio/`); custom voice cloning is not exposed.
- **No remote fallback:** LComni is strictly local-only and does not connect to remote inference endpoints.
