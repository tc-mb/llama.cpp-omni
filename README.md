# llama.cpp-omni

> **MiniCPM-o 5.5 realtime experiments** · [版本索引与复现说明](realtime/README.md) · Windows + WSL / CPU + CUDA

<p align="center">
  <img src="docs/media/minicpm-o5-banner.png" alt="MiniCPM-o 5.5" width="100%">
</p>

llama.cpp-omni is an omni-modal inference engine built on [llama.cpp](https://github.com/ggml-org/llama.cpp). It runs the full Omni-Flow pipeline — vision encoder, audio encoder, LLM, TTS and Token2Wav — as separate GGUF modules in one C++ process, for both dense models (MiniCPM-o 4.5, 9B) and MoE models (MiniCPM-o 5.5, 35B-A3B). It supports full-duplex streaming, native tool calling, and on-device MoE inference via LES.

License: [MIT](LICENSE) · Upstream: [llama.cpp](https://github.com/ggml-org/llama.cpp)

---

## News

- **2026-02** — MiniCPM-o 4.5 open-sourced; llama.cpp-omni released for the full-duplex Omni-Flow pipeline. Early work brought it to macOS (Metal, CoreML vision), Windows, and NVIDIA Jetson Orin.
- **2026-04 ~ 06** — Duplex engine hardening and performance rounds: standalone `llama-omni-server` (HTTP streaming + WebSocket `/backend`), TTS / Token2Wav and Metal / CUDA optimizations, Android and HarmonyOS demos.
- **2026-10** — MiniCPM-V 4.7 released. LES 1.0 brings the 35B-A3B MoE model to phones. MiniCPM-OCR 1.0 support added.
- **2026-12** — LES 2.0 extends lookahead scheduling to prefill. MiniCPM-o 5.5 open-sourced with full-duplex tool calling (OmniAgent-Flow), FC server protocol, CoreML / ANE acceleration, and the native LComni apps for macOS and iOS. The official MiniCPM-o 5.5 cloud API is served by `llama-omni-server`.

---

## On-device cases

The cases below come from the MiniCPM-o 5.5 and MiniCPM-V 4.7 releases and are powered by this engine.

| Case | Model | Device | Result |
| --- | --- | --- | --- |
| Real-time local full-duplex | MiniCPM-o 5.5 (35B-A3B) | iPad Pro 11-inch M4 | Memory 42.4 → 7.58 GiB (-82%), P95 decision latency 2.28 s → 0.88 s (LES 2.0) |
| On-device MoE understanding | MiniCPM-V 4.7 35B-A3B | iPhone 18 Pro Max (12 GB) | 20.51 token/s, 6.07× over SSD-only baseline |
| On-device MoE understanding | MiniCPM-V 4.7 35B-A3B | iPad Pro 11-inch M4 (16 GB) | 17.39 token/s, 5.86× over baseline |
| Low-memory on-device MoE | MiniCPM-V 4.7 35B-A3B | iPhone 17 Pro Max | 13+ token/s with 3 GB memory |
| Native apps | MiniCPM-o 5.5 + turn-based MiniCPM specialists | Apple Silicon Mac, iPhone, iPad | LComni in [`app/macos`](app/macos/README.md), [`app/ios`](app/ios/README.md) |
| Mobile demos | MiniCPM-V / MiniCPM-o | Android, HarmonyOS | [MiniCPM-V-Apps](https://github.com/OpenBMB/MiniCPM-V-Apps) |

<details>
<summary>Benchmark details</summary>

**MiniCPM-V 4.7 35B-A3B — iPhone 18 Pro Max (12 GB)**

| Stage | Decode speed | vs baseline |
| --- | ---: | ---: |
| Baseline: experts loaded from SSD | 3.38 token/s | 1.00× |
| LES lookahead scheduling | 6.57 token/s | 1.94× |
| + load optimization (layout, fewer reads, GPU-visible writes) | 11.34 token/s | 3.36× |
| + layer-wise mixed-precision quantization | 17.16 token/s | 5.08× |
| + DSpark speculative sampling | 20.51 token/s | 6.07× |

**MiniCPM-V 4.7 35B-A3B — iPad Pro 11-inch M4 (16 GB)**

| Stage | Decode speed | vs baseline |
| --- | ---: | ---: |
| Baseline: experts loaded from SSD | 2.97 token/s | 1.00× |
| LES lookahead scheduling + load optimization | 9.81 token/s | 3.30× |
| + layer-wise mixed-precision quantization | 14.92 token/s | 5.02× |
| + DSpark speculative sampling | 17.39 token/s | 5.86× |

**MiniCPM-o 4.5 reference latency (F16)**

| Stage | RTX 4090 | Apple M4 Max (Metal) |
| --- | ---: | ---: |
| Time to first token | < 550 ms | < 650 ms |
| Prefill (vision + audio) | ~65 ms (audio-only ~21 ms) | ~30 ms (audio-only) |
| LLM decode | ~38 ms/token | ~12 ms/token |
| TTS generation | ~8.5 ms/token | ~10 ms/token |
| Token2Wav | RTF ~0.15× | ~450 ms/chunk (RTF ~0.47×) |

**MiniCPM-o 4.5 memory footprint**

| Config | Quant | Model size | RTX GPU VRAM | Apple unified memory |
| --- | --- | ---: | ---: | ---: |
| Full omni | F16 | ~18 GB | ~20 GB | ~19 GB |
| Full omni | Q8_0 | ~11 GB | ~13 GB | ~12 GB |
| Full omni | Q4_K_M | ~8 GB | ~9 GB | ~8.5 GB |

See [docs/les/lookahead-expert-scheduling.md](docs/les/lookahead-expert-scheduling.md) for the full LES evaluation.

</details>

---

## Models

| Model | Architecture | Capabilities | Weights |
| --- | --- | --- | --- |
| MiniCPM-o 5.5 | 35B-A3B MoE | Full-duplex omni, OmniAgent-Flow tool calling, DuFlex, LES 2.0 | [HF](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf) · [ModelScope](https://modelscope.cn/models/OpenBMB/MiniCPM-o-5_5-gguf) |
| MiniCPM-o 4.5 | 9B dense | Full-duplex omni, voice cloning | [HF](https://huggingface.co/openbmb/MiniCPM-o-4_5-gguf) · [ModelScope](https://modelscope.cn/models/OpenBMB/MiniCPM-o-4_5-gguf) |
| MiniCPM-V 4.7 | 35B-A3B MoE / 1B | Image / document / video understanding, LES single-file GGUF | [1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf) · [35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf) · [LES repack](https://huggingface.co/LComni/LCO-MiniCPM-V-4.7-35B-A3B-gguf) |
| MiniCPM5 15B-A2.5B | MoE | Text / reasoning, LES expert streaming | [GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF) |
| MiniCPM-OCR 1.0 | MiniCPM-V 4.6 based | Document / table OCR | [GitHub](https://github.com/OpenBMB/MiniCPM-OCR) |
| DSpark heads | — | Speculative decoding drafts for MiniCPM-V 4.7 | [1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-DSpark-gguf) · [35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-DSpark-gguf) |

Earlier MiniCPM-V models (4.6, 4.5, …) and standard llama.cpp models remain supported through `mtmd` and the upstream CLI / server.

---

## Architecture

```text
image/video ──► VPM (SigLIP2 ViT + resampler) ─┐
audio       ──► APM (Whisper encoder + proj)  ─┤
                                                ▼
                        LLM (9B dense / 35B-A3B MoE) ──► text tokens
                                                │ hidden states
                                                ▼
                        TTS (autoregressive talker) ──► audio tokens
                                                │
                                                ▼
                        Token2Wav (Conformer + DiT + vocoder) ──► 24 kHz PCM
```

<details>
<summary>Pipeline modules</summary>

| Module | GGUF path | Role |
| --- | --- | --- |
| VPM | `vision/*-vision-F16.gguf` | SigLIP2 ViT + resampler, overview + detail slices. MiniCPM-o 5.5 uses a packed VPM graph with flash attention and optional device preprocessing. |
| APM | `audio/*-audio-F16.gguf` | Streaming audio encoder, 1 s chunks, projected to LLM hidden space. |
| LLM | `*-Q4_K_M.gguf`, `*-Q8_0.gguf`, `*-F16.gguf` | Qwen3-based backbone; MiniCPM-o 4.5 is 9B dense, MiniCPM-o 5.5 is 35B-A3B MoE. |
| TTS | `tts/*-tts-F16.gguf`, `tts/*-projector-F16.gguf` | Talker + projector semantic + condition graph, 25 Hz audio tokens. |
| Token2Wav | `token2wav-gguf/*` | Conformer + DiT flow matching + vocoder (HiFi-GAN2 for MiniCPM-o 4.5, causal HiFT for MiniCPM-o 5.5). |

</details>

<details>
<summary>Full-duplex streaming</summary>

Audio is sliced into 1 s chunks for the APM and video frames are encoded one by one by the VPM. The LLM interleaves periodic video / audio input and text / speech output through time-division multiplexing (TDM). TTS consumes LLM hidden states and emits text and speech tokens interleaved, and Token2Wav synthesizes audio in sliding windows (28 tokens in, 25-token hop). Every second the model makes a listen / speak decision, so it can speak proactively, stop on barge-in, or stay silent.

MiniCPM-o 5.5 also supports configurable KV window management (`capacity` / `kv_surgery`) for long-lived calls.

</details>

<details>
<summary>MiniCPM-o 5.5 tool calling (FC mode)</summary>

OmniAgent-Flow interleaves audio / video perception, speech, reasoning and tool execution on one timeline, and keeps responding to barge-in while tools run. DuFlex lets developers configure what is monitored, when tools run, and whether results are spoken or rendered as UI.

Server side this is exposed as FC mode:

- HTTP `POST /v1/stream/omni_init` with `"fc_mode": true`
- WebSocket `/backend` with `session.init`: `payload.fc_duplex: true`, `input_mode: "audio" | "omni"`, and `system: { "segments": [...], "tools": [...] }`

FC sessions support `decoding_policy: "constrained_decoding"` (default), `decode_mode: "greedy" | "sampling"`, `max_spoken_tokens`, and per-Unit non-spoken step budgets (defaults 45 while listening, 25 while speaking). See [`tools/omni/test/test_fc_ws.py`](tools/omni/test/test_fc_ws.py) for a complete client and edge-case tests.

</details>

<details>
<summary>Shared weights and sessions</summary>

`omni_models` loads LLM, VPM, APM, TTS and Token2Wav weights once per process and shares them through `shared_ptr`. Each session owns its own llama contexts, samplers, encoder backends, graph caches and stream caches. This is what allows LComni to host several models in one process, and it is the basis for multi-session serving. `llama-omni-server` currently runs one active `/backend` session per process.

</details>

---

## LES: Lookahead Expert Scheduling

LES keeps all MoE experts in storage and streams them from SSD while decoding at interactive speed, without dropping experts or changing model output. LES 2.0 extends lookahead scheduling from decode to prefill.

```bash
./build/bin/llama-mtmd-cli \
  -m  /path/to/LCO-MiniCPM-V-4_7-35B-A3B-mix_q3gud_im.gguf \
  --mmproj /path/to/mmproj-model-f16.gguf \
  --moe-slot-bank 256 --moe-decode-window 48 \
  -c 4096 --jinja --image image.jpg -p "Describe this image."
```

<details>
<summary>How LES works</summary>

- **Packed GGUF**: each layer's routed experts are stored expert-major so one expert's `gate`, `up` and `down` tensors are byte-adjacent and read with a single `preadv`. Resident tensors stay mmap'd; the expert region is never mapped. The layout is described by `les.moe.*` metadata.
- **Lookahead prefetch**: cross-layer prediction loads likely experts of the next layer early; resident experts compute first while misses load in parallel. Routing itself is unchanged, so prediction never affects output. A trained predictor can be packed in with `--moe-predictor`.
- **Resident windows**: `--moe-slot-bank N` streams through N slots per layer, `--moe-decode-window N` keeps slots across steps and units, `--moe-prefill-resident N` promotes experts seen in prefill.
- **Quantization and DSpark**: page-aligned expert layout, layer-wise mixed precision, I/O thread pool, and adapted DSpark speculative decoding (`-md`, `--spec-type draft-dspark`).

Packed GGUFs are built with [`tools/moe/convert_les_gguf.py`](tools/moe/convert_les_gguf.py) (`pack` / `attach` / `verify` / `probe`). See [LES](docs/les/lookahead-expert-scheduling.md), [LES 2.0](docs/les/lookahead-expert-scheduling-2.0.md) and [GGUF layout](docs/les/les-gguf-format.md).

</details>

---

## Quick Start

```bash
git clone https://github.com/tc-mb/llama.cpp-omni.git
cd llama.cpp-omni

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-omni-cli llama-omni-server -j

# CLI (MiniCPM-o)
./build/bin/llama-omni-cli -m /path/to/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf

# Server
./build/bin/llama-omni-server -m /path/to/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf \
  --host 0.0.0.0 --port 8080
```

- NVIDIA GPU: add `-DGGML_CUDA=ON`.
- Huawei Ascend: add `-DGGML_CANN=ON` ([docs/backend/CANN.md](docs/backend/CANN.md)).
- macOS: Metal is on by default.

<details>
<summary>Model file layout</summary>

Point `-m` at the LLM GGUF; component files are resolved from the surrounding directory.

```text
MiniCPM-o-5_5-gguf/
├── MiniCPM-o-5_5-Q4_K_M.gguf          # LLM (Q8_0 / BF16 also available)
├── audio/MiniCPM-o-5_5-audio-F16.gguf
├── tts/MiniCPM-o-5_5-tts-F16.gguf
├── tts/MiniCPM-o-5_5-projector-F16.gguf
├── token2wav-gguf/
│   ├── encoder.gguf
│   ├── flow_matching.gguf
│   ├── flow_extra.gguf
│   ├── causal_hift.gguf               # MiniCPM-o 5.5 vocoder (MiniCPM-o 4.5 uses hifigan2.gguf)
│   └── prompt_cache.gguf
└── vision/MiniCPM-o-5_5-vision-F16.gguf
```

The `token2wav-gguf/` directory name is required, and `prompt_cache.gguf` must match the configured DiT step count (default 5). MiniCPM-o 4.5 uses the same layout with `MiniCPM-o-4_5` names.

</details>

<details>
<summary>CLI options</summary>

| Option | Description |
| --- | --- |
| `-m <path>` | LLM GGUF path, required |
| `--vision`, `--audio`, `--tts`, `--projector <path>` | Override component paths |
| `--ref-audio <wav>` | Reference audio for voice cloning |
| `--no-tts` | Disable speech synthesis |
| `--omni` | Enable audio + vision mode |
| `--o5` | Force the MiniCPM-o 5.5 pipeline (auto-detected by default) |
| `-c, --ctx-size <n>`, `-ngl <n>` | Context size and GPU layers |
| `--vision-backend metal\|coreml\|trt` | Vision compute backend |
| `--vision-coreml <path>`, `--vision-trt <path>` | CoreML `.mlmodelc` / TensorRT `.plan` engine (`auto` finds `<vision>.plan`) |
| `--vision-preprocess cpu\|gpu` | Image preprocessing backend |
| `--t2w-coreml <path>`, `--t2w-trt <path>` | Token2Wav CoreML DiT / TensorRT vocoder |
| `--moe-slot-bank`, `--moe-decode-window`, `--moe-prefill-resident` | LES expert streaming |

</details>

<details>
<summary>MiniCPM-o 5.5 server on Apple Silicon</summary>

For a 32 GB Mac with LES expert streaming:

```bash
./build/bin/llama-omni-server \
  -m /path/to/MiniCPM-o-5_5-gguf/LCO-MiniCPM-o-5_5-Q4_K_M.gguf \
  --moe-slot-bank 256 --moe-decode-window 48 \
  -ngl 99 -c 16384 -b 2048 -ub 512 \
  --host 127.0.0.1 --port 19095
```

The inference context is created lazily when `POST /v1/stream/omni_init` succeeds. A full setup with the web frontend and recommended environment variables is in [docs/SKILL.md](docs/SKILL.md) ([中文](docs/SKILL_cn.md)).

</details>

<details>
<summary>Build the native apps</summary>

```bash
# macOS (LComni)
app/macos/scripts/build-xcframework.sh
# iOS (LComni)
app/ios/scripts/build-xcframework.sh
```

See [`app/macos/README.md`](app/macos/README.md) and [`app/ios/README.md`](app/ios/README.md).

</details>

---

## Server API

`llama-omni-server` provides streaming HTTP endpoints for MiniCPM-o and a WebSocket backend protocol for MiniCPM-o 5.5, turn-based and FC sessions.

<details>
<summary>HTTP endpoints and streaming sequence</summary>

| Endpoint | Purpose |
| --- | --- |
| `GET /health`, `GET /v1/health` | Process liveness |
| `GET /live` | Stall probe, returns 503 if an active session stops making progress (`OMNI_STALL_TIMEOUT_MS`, default 30 s) |
| `POST /v1/stream/omni_init` | Initialize the omni context (`media_type`, `use_tts`, `duplex_mode`, `fc_mode`, `vision_backend`, `output_dir`, `voice_audio`, …). Also performs the `cnt = 0` system-prompt prefill |
| `POST /v1/stream/prefill` | Feed a unit: `audio_path_prefix`, `img_path_prefix`, `text`, `cnt` (start at 1), `max_slice_nums` |
| `POST /v1/stream/decode` | SSE stream of `{"content", "is_listen", "stop", "end_of_turn"}`, ends with `[DONE]` |
| `POST /v1/stream/break` | Abort the current generation |
| `POST /v1/stream/update_session_config` | Update `media_type` and sliding-window thresholds |
| `POST /sessions/:session_id/close` | Close an active `/backend` session |
| `WebSocket /backend` | Session protocol |

Typical HTTP flow:

1. Poll `GET /health` until it returns 200 (model loading takes 10–60 s).
2. Call `POST /v1/stream/omni_init` once, e.g. `{"media_type": 2, "use_tts": true, "duplex_mode": true, "output_dir": "/path/to/output"}`. Do not send a separate `cnt = 0` prefill afterwards.
3. Every ~1 s, call `POST /v1/stream/prefill` with one audio unit (a silence chunk when muted) and an optional frame image, incrementing `cnt`, then `POST /v1/stream/decode`. TTS WAV files are written under `output_dir/round_XXX/tts_wav/`.

</details>

<details>
<summary>WebSocket /backend protocol</summary>

1. Connect to `ws://<host>:<port>/backend` and send `session.init`, e.g. `{"type": "session.init", "payload": {"mode": "full_duplex", "use_tts": true}}`. The server replies `session.created`.
2. Send one `input.append` per 1 s unit:

   ```json
   {"type": "input.append",
    "input": {"input_id": "unit-0",
              "audio": {"source": "base64", "format": "wav", "data": "<base64>"},
              "video_frames": ["<base64 JPEG>"],
              "max_slice_nums": 9}}
   ```

3. The server streams `response.output.delta` (`kind`: `text`, `audio` as base64 float32 PCM, `listen`), then `response.done`. Events echo `input_id` and `unit_index`.
4. Close with `{"type": "session.close"}` or `POST /sessions/<id>/close`; the server emits `session.closed`.

For FC sessions, set `payload.fc_duplex: true`, `input_mode` and `system`, and send tool results as `input.tool_result` (or `.delta` / `.done`). See [`tools/omni/test/test_fc_ws.py`](tools/omni/test/test_fc_ws.py).

</details>

---

## Cloud API & demo deployment

The official MiniCPM-o 5.5 cloud API on the OpenBMB platform ([platform.modelbest.ai](https://platform.modelbest.ai/playground/duplex) / [platform.modelbest.cn](https://platform.modelbest.cn/playground/duplex), [API guide](https://platform.modelbest.ai/console/docs/api/o5_5)) is served by `llama-omni-server`. The same server can be self-hosted with the OpenBMB `MiniCPM-o-Demo` stack to run a service equivalent to the official one:

```text
Browser / app ──► frontend + gateway + worker ──► llama-omni-server
                  OpenBMB/MiniCPM-o-Demo o5.5      this repository
```

- **Engine** — `llama-omni-server` exposes the HTTP streaming API and the WebSocket `/backend` protocol above, including MiniCPM-o 5.5 FC sessions that follow the Semantic Realtime API v5 shape (`fc_duplex`, `system`, `input_mode`, `input.tool_result`, …).
- **Gateway + worker** — `cpp/gateway.py` and `cpp/worker.py` from the [`o5.5` branch of OpenBMB/MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo/tree/o5.5) register the engine as a `MiniCPM-o-5.5` worker and route client sessions to it.
- **Frontend** — the same branch's web app (`app/start.sh`), or any client that speaks the `/backend` protocol.

<details>
<summary>Self-host in three steps</summary>

```bash
# 1. Build and start the engine (see Quick Start; initialize once after startup)
./build/bin/llama-omni-server -m /path/to/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf \
  --host 127.0.0.1 --port 19095
curl -fsS -H 'Content-Type: application/json' \
  -d '{"media_type":2,"duplex_mode":true,"use_tts":true,"fc_mode":false,"output_dir":"/path/to/output"}' \
  http://127.0.0.1:19095/v1/stream/omni_init

# 2. Gateway + worker (OpenBMB/MiniCPM-o-Demo, o5.5 branch)
git clone -b o5.5 https://github.com/OpenBMB/MiniCPM-o-Demo.git
cd MiniCPM-o-Demo
python3.12 -m venv cpp/.venv && cpp/.venv/bin/pip install -r cpp/requirements.txt
cpp/.venv/bin/python cpp/gateway.py --host 127.0.0.1 --port 8066 \
  --internal-host 127.0.0.1 --internal-port 8067 &
cpp/.venv/bin/python cpp/worker.py --host 127.0.0.1 --port 22465 \
  --backend-server-url http://127.0.0.1:19095 --gateway-url http://127.0.0.1:8067 &

# 3. Frontend
cd app && bash scripts/prepare-gallery.sh
cd playground && npm ci && cd ..
./start.sh local 9529 ws://127.0.0.1:8066/v1/realtime
```

`cpp/worker.py` registers with the gateway using `model_id` `MiniCPM-o-5.5` and capabilities `chat`, `streaming`, `half_duplex_audio`, `audio_duplex`, `omni_duplex`; add `omni_fc` for FC-capable hardware. The worker is single-session per engine process.

The full walkthrough — weights layout, engine environment variables, FC option and troubleshooting — is in [docs/SKILL.md](docs/SKILL.md) ([中文](docs/SKILL_cn.md)).
</details>

---

## Platforms

| Platform | Status | Notes |
| --- | --- | --- |
| Linux / Windows | Supported | CPU, CUDA, CANN (Ascend); Vulkan / SYCL / OpenVINO from llama.cpp |
| macOS (Apple Silicon) | Supported | Metal; optional CoreML / ANE and TensorRT; LComni app |
| iOS / iPadOS | Supported | `llama.xcframework`; CoreML vision; LComni app |
| Android / HarmonyOS | Demos | [MiniCPM-V-Apps](https://github.com/OpenBMB/MiniCPM-V-Apps) |

Acceleration switches: `--vision-backend coreml` (ANE), `--vision-backend trt` (TensorRT, build with `-DENABLE_TRT_VISION=ON`), `--vision-preprocess gpu` (CUDA preprocessing), `--t2w-coreml` (MiniCPM-o 5.5 DiT on CoreML), `--t2w-trt` (TensorRT vocoder, build with `-DENABLE_TRT_VOCODER=ON`).

---

## Apps & ecosystem

| Project | What it provides |
| --- | --- |
| [`app/macos`](app/macos/README.md) | LComni for macOS: MiniCPM-o 5.5 live full-duplex plus turn-based MiniCPM-V 4.7, MiniCPM5 15B-A2.5B and MiniCPM-OCR 1.0 |
| [`app/ios`](app/ios/README.md) | LComni for iOS: full-duplex MiniCPM-o 5.5 and on-device vision / text models |
| [MiniCPM-V-Apps](https://github.com/OpenBMB/MiniCPM-V-Apps) | Android and HarmonyOS demos |
| [MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo) | Web frontend + gateway / worker stack; the `o5.5` branch drives `llama-omni-server` |
| [MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o) · [MiniCPM-V](https://github.com/OpenBMB/MiniCPM-V) | Model weights, release notes and deployment guides |
| [MiniCPM-V-CookBook](https://github.com/OpenSQZ/MiniCPM-V-CookBook) | Community deployment recipes |

---

## License

[MIT](LICENSE) for the engine code. MiniCPM model weights are distributed under their own model licenses.

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp). MiniCPM-o and MiniCPM-V models are developed by [OpenBMB](https://github.com/OpenBMB), ModelBest and Tsinghua University.
