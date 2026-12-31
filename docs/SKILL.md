---
name: llama-cpp-omni-minicpmo-5-5-deploy
description: Deploy the public llama.cpp-omni inference engine on Apple Silicon Macs and run the full MiniCPM-o 5.5 stack — download and verify GGUF weights, build the engine, start the engine/gateway/frontend layers, choose the FC mode, run health checks and troubleshoot common issues.
---

# llama.cpp-omni public deployment — running MiniCPM-o 5.5

[中文](./SKILL_cn.md) · [Back to README](../README.md)

The inference path has three layers, **deployed in order**:

```
Browser → MiniCPM-o 5.5 frontend (page + proxy) → gateway/worker (scheduling) → llama-omni-server (engine)
```

| Layer | Source | Default port |
|---|---|---|
| Engine | This repository, built into `llama-omni-server` | 19095 |
| Gateway + worker | `OpenBMB/MiniCPM-o-Demo`, `o5.5` branch, `cpp/` (`gateway.py` + `worker.py`) | 8066/8067, 22465 |
| Frontend | `OpenBMB/MiniCPM-o-Demo`, `o5.5` branch, `app/start.sh` | 9529 (configurable) |

Convention: examples use `<work>` as the deployment working directory, with this repository at its root. Ports can be changed, but keep the three layers consistent.

## 1. Prerequisites

- Apple Silicon Mac (tested on M5 32GB; the Q4_K_M weights are ~20GB, ≥32GB RAM recommended, **one engine instance at a time**).
- Xcode Command Line Tools, CMake + Ninja, Node.js ≥24.
- ≥35GB disk (weights + build).
- A Python 3.12 venv (`cpp/.venv` for the gateway/worker bridge and `app/gallery/.venv` created by `scripts/prepare-gallery.sh`, or a single shared venv).

Version alignment (verify before deploying; the repository's own declarations take precedence):

| Component | Current source / version |
|---|---|
| Engine | This repository (includes decode expert-cache reuse, duplex speech priority, mid-turn `<|listen|>` handling, and KV surgery token thresholds) |
| Gateway + worker / Frontend | `OpenBMB/MiniCPM-o-Demo` `o5.5` branch `696cd1f`+ (includes the lightweight `cpp/` bridge, PR #75 worker close race fix, and `--disable-fc`) |
| Weights | MiniCPM-o 5.5 GGUF release (ModelScope / HuggingFace), layout in section 2 |

## 2. Weights: download, verify and layout

Download the MiniCPM-o 5.5 GGUF weights from the official ModelScope / HuggingFace release page into `<work>/models/` with the layout below. **The directory must be named `token2wav-gguf/`**; `prompt_cache.gguf` must match the 5-step DiT configuration (a 10-step cache fails with `incompatible prompt cache for 5 DiT steps`):

```
<work>/models/
├── MiniCPM-o-5_5-Q4_K_M.gguf           # LLM weights (~20GB; Q8_0 / BF16 also available)
├── audio/MiniCPM-o-5_5-audio-F16.gguf
├── vision/MiniCPM-o-5_5-vision-F16.gguf
├── tts/MiniCPM-o-5_5-tts-F16.gguf
├── tts/MiniCPM-o-5_5-projector-F16.gguf
└── token2wav-gguf/
    ├── encoder.gguf
    ├── flow_matching.gguf
    ├── flow_extra.gguf
    ├── causal_hift.gguf
    └── prompt_cache.gguf               # 5-step default voice cache
```

Use GGUF + Metal for vision. The CoreML/ANE packages on ModelScope measured slower on this machine and ANE compilation fails — not needed.

Use the 5-step `prompt_cache.gguf` that matches the 5-step DiT model. A 10-step cache fails at initialization with `incompatible prompt cache for 5 DiT steps`.

## 3. Build the engine

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build          # artifacts: build/bin/llama-omni-server, libomni.dylib, ...
```

## 4. Start the engine (19095)

```bash
./build/bin/llama-omni-server -m <work>/models/MiniCPM-o-5_5-Q4_K_M.gguf \
  -ngl 99 -c 16384 -b 2048 -ub 512 \
  -t 4 --seed 123 --host 127.0.0.1 --port 19095
```

For LES, use `LCO-MiniCPM-o-5_5-Q4_K_M.gguf` and add `--moe-slot-bank 256 --moe-decode-window 48`. The plain Q4 file above lacks the required `les.moe.layout` metadata.

Recommended environment variables (the `LLAMA_MOE_*` settings apply to LES):

| Variable | Value | Purpose |
|---|---|---|
| `OMNI_TTS_RETRY_FIRST` | 1 | First-voice optimization: flush a short first window at the second unit boundary; first voice 2.1s→0.9s, **do not disable** |
| `LLAMA_MOE_KEEP_DECODE` | 1 | Decode-expert cross-frame cache reuse (hit rate 77%→93%) |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH` / `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` | 1 / 8 | Cross-layer expert prediction and prefetch (the depth variable keeps `_PREFETCH_` in its name) |
| `LLAMA_MOE_IO_THREADS` | 8 | Expert read threads |
| `LLAMA_MOE_F_NOCACHE` | 0 | Pairs with the cache reuse above |
| `OMNI_O5_WINDOW_MODE` | capacity | Sliding-window mode; set `kv_surgery` with the two variables below for token-threshold triggering (the cross-session residue is fixed) |
| `OMNI_O5_CONTEXT_MAX_TOKENS` / `OMNI_O5_CONTEXT_LOW_TOKENS` | both default 0 (= unit-count trigger) | Token thresholds for `kv_surgery`: slide when live KV cells exceed MAX and drop down to LOW; leave room in `n_ctx` |
| `OMNI_O5_EAGER_PCM` | 1 | Send full-second PCM early |
| `OMNI_O5_AUDIO_GRACE_MS` | 120 | Audio grace period |
| `OMNI_O5_REQUIRE_PROMPT_CACHE` | 1 | Require the 5-step voice cache |
| `OMNI_VOC_DEVICE` | `gpu:0` | Keep O5 Causal HiFT vocoder on Metal GPU (`MTL0`); non-CUDA shared preload otherwise defaults it to CPU (5–7× slower `t2w_ms`, triggering 120ms `grace_ms` stalls) |

Once the server is up you **must POST omni_init once** — the engine does not create its inference context otherwise (model loading takes 1-2 minutes; the call returns `"success": true`):

```bash
curl -fsS --max-time 300 -H 'Content-Type: application/json' \
  -d '{"media_type":2,"duplex_mode":true,"use_tts":true,"fc_mode":false,"vision_backend":"metal","vision_coreml_model_path":"","output_dir":"<work>/output"}' \
  http://127.0.0.1:19095/v1/stream/omni_init
# success marker: "=== omni_init success" in the log
```

### macOS Process Priority & Jitter Optimization

- **Avoid zsh background priority downgrade (`BG_NICE` → `NI=+5`)**: On macOS default `zsh`, launching `llama-omni-server`, `gateway.py`, or `worker.py` with `&` (including `nohup ... &`) automatically lowers process priority to `NI=+5`, causing intermittent latency spikes when background macOS tasks compete for CPU/GPU. Run `setopt NO_BG_NICE` before `&`, start processes in a detached session (e.g. Python `subprocess.Popen(..., start_new_session=True, close_fds=True)`), or manage the engine with `launchd` to keep all processes at `NI=0, PRI=31`. Where `sudo` is available, the engine priority can be raised further with `sudo renice -n -5 <engine_pid>`.
- **`launchd` interactive scheduling**: When running `llama-omni-server` via a LaunchAgent plist, include the following keys to prevent macOS from throttling CPU scheduling or GGUF expert I/O as a low-priority background job:

  ```xml
  <key>ProcessType</key><string>Interactive</string>
  <key>LowPriorityIO</key><false/>
  <key>LowPriorityBackgroundIO</key><false/>
  ```

- **Exclude `<work>` from Spotlight indexing**: Run `touch <work>/.metadata_never_index` and add `<work>` to **System Settings → Spotlight → Search Privacy** so `mds_stores` does not scan GGUF weights, logs, or temporary audio/video frames during live duplex sessions.
- **Verify scheduling priority**: Confirm `NI <= 0` and `PRI >= 31` (not `NI=5`):

  ```bash
  ps -o pid,ni,pri,comm -p <engine_pid> <gateway_pid> <worker_pid>
  ```

## 5. Start the gateway/worker (8066/8067 + 22465)

Use the lightweight `cpp/` bridge (`cpp/gateway.py` + `cpp/worker.py`) included in the **`o5.5` branch of `OpenBMB/MiniCPM-o-Demo`** — no `config.json` or `O5_DEMO_CONFIG_PATH` is needed:

```bash
git clone -b o5.5 https://github.com/OpenBMB/MiniCPM-o-Demo.git
cd MiniCPM-o-Demo
python3.12 -m venv cpp/.venv
cpp/.venv/bin/pip install -r cpp/requirements.txt

cpp/.venv/bin/python cpp/gateway.py \
  --host 127.0.0.1 --port 8066 \
  --internal-host 127.0.0.1 --internal-port 8067 &

cpp/.venv/bin/python cpp/worker.py \
  --host 127.0.0.1 --port 22465 \
  --backend-server-url http://127.0.0.1:19095 \
  --gateway-url http://127.0.0.1:8067 &
```

> **Tip (macOS zsh):** Run `setopt NO_BG_NICE` before using `&` (or launch in a detached session via Python `subprocess.Popen(..., start_new_session=True, close_fds=True)`) so `gateway.py` and `worker.py` stay at `NI=0` instead of being downgraded to `NI=+5`.

Notes:

- When `--gateway-url http://127.0.0.1:8067` is passed, `cpp/worker.py` **automatically and periodically registers** with the gateway's internal port using default `model_id` `MiniCPM-o-5.5` (matching the name hard-coded in the frontend) and default `capabilities` `["chat","streaming","half_duplex_audio","audio_duplex","omni_duplex"]`.
- For custom registration (e.g. adding `omni_fc` on FC-capable hardware), send a manual `PUT http://127.0.0.1:8067/internal/workers/<worker-name>` with the same JSON shape.
- The worker is single-session: it serves one call at a time; an open browser tab keeps it occupied.

## 6. Start the frontend (MiniCPM-o 5.5; the FC choice lives here)

Reuse the **OpenBMB/MiniCPM-o-Demo `o5.5` branch** cloned in section 5: https://github.com/OpenBMB/MiniCPM-o-Demo/tree/o5.5

```bash
cd MiniCPM-o-Demo/app
bash scripts/prepare-gallery.sh        # scene-service deps (creates .venv)
cd playground && npm ci && cd ..
./start.sh local 9529 ws://127.0.0.1:8066/v1/realtime              # full mode
./start.sh local 9529 ws://127.0.0.1:8066/v1/realtime --disable-fc  # no-FC mode
```

- `--disable-fc` is a **command-line option** (injected at build time as `VITE_PLAYGROUND_ALLOW_FC=0`): the tools toggle and the FC gallery scenes are hidden; only natural conversation / video duplex remain.
- **On this Mac you must use `--disable-fc`**: an FC session needs ~1.25s of compute per second — 25% over the realtime budget, speech stutters; the plain duplex path costs ~0.8s/s and stays smooth.
- Without a gateway URL, fill it in the page's connection settings; with one, the page proxies to that gateway (the page can be https even if the gateway is ws).
- The launcher handles: port selection (increments when busy), the scene service (default 10032), `vite build`, `vite preview`.

## 7. Verification

```bash
curl -s http://127.0.0.1:19095/health       # {"engine":"comni","status":"ok"}
curl -s http://127.0.0.1:22465/health       # "worker_status":"idle"
curl -s http://127.0.0.1:8066/health        # "available_workers":1
curl -s http://127.0.0.1:8066/v1/models     # id=MiniCPM-o-5.5, capabilities.request_types
curl -s http://127.0.0.1:9529/v1/models     # proxied by frontend, id=MiniCPM-o-5.5
curl -s http://127.0.0.1:9529/              # page loads
```

After starting a conversation in the browser, the engine log should show `create_session_octx: ... duplex=1, fc=0`; model replies carry audio (`response.output.delta` kind=audio).

## 8. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `incompatible prompt cache for 5 DiT steps` | 10-step cache; use the 5-step version (section 2) |
| Frontend: "当前只支持 MiniCPM-o-5.5" (only MiniCPM-o-5.5 supported) | `cpp/worker.py` is missing `--gateway-url` or a custom registration uses another `model_id`; check section 5 (default is `MiniCPM-o-5.5`) |
| Speech stutters | ① Is the session on FC? (engine log `fc=1` → use the `--disable-fc` frontend) ② Missing engine env vars (section 4), especially `OMNI_VOC_DEVICE=gpu:0` on macOS (check engine log for `causal HiFT on cpu` / `t2w_ms` > 400ms) ③ Is the prompt cache 5-step? |
| Intermittent latency spikes / micro-stutter on macOS | Check `ps -o pid,ni,pri,comm -p <pids>` for `NI=+5` caused by zsh `BG_NICE` (use `setopt NO_BG_NICE`, detached session, or `launchd` `ProcessType=Interactive`), and exclude `<work>` from Spotlight via `.metadata_never_index` and Search Privacy (section 4) |
| New sessions queue forever | Worker occupied: `curl :22465/health` shows `duplex_active`; have the occupant close the tab, or restart the gateway stack |
| Engine env vars invisible in `ps eww` | macOS truncates the display; trust the launch script/plist |
| Not enough memory for a second engine | A 32GB machine runs one engine instance |
