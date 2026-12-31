---
name: llama-cpp-omni-minicpmo-5-5-deploy
description: 在 Apple Silicon Mac 上部署 llama.cpp-omni 公开版推理引擎并跑通 MiniCPM-o 5.5 全栈:下载与校验 GGUF 权重、编译引擎、启动引擎/网关/前端三层服务,以及 FC 模式选择、健康检查与常见问题排错。
---

# llama.cpp-omni 公开版部署与运行 MiniCPM-o 5.5

[English](./SKILL.md)

推理链路三层,**按顺序部署**:

```
浏览器 → MiniCPM-o 5.5 前端(页面+代理) → 网关/worker(调度) → llama-omni-server(引擎)
```

| 层 | 来源 | 默认端口 |
|---|---|---|
| 引擎 | 本仓库,编译出 `llama-omni-server` | 19095 |
| 网关+worker | `OpenBMB/MiniCPM-o-Demo` 的 `o5.5` 分支,`cpp/`(`gateway.py` + `worker.py`) | 8066/8067, 22465 |
| 前端 | `OpenBMB/MiniCPM-o-Demo` 的 `o5.5` 分支,`app/start.sh` | 9529(可指定) |

约定:示例命令以 `<work>` 为部署工作目录,引擎仓库在本仓库根目录。三层的实际端口可改,但要互相一致。

## 1. 前置条件

- Apple Silicon Mac(实测 M5 32GB;Q4_K_M 权重约 20GB,内存建议 ≥32GB,**同时只能跑一个引擎实例**)。
- Xcode Command Line Tools、CMake+Ninja、Node.js ≥24。
- 磁盘 ≥35GB(权重 + 构建)。
- Python 3.12 venv(网关/worker 用 `cpp/.venv`,前端场景服务用 `scripts/prepare-gallery.sh` 创建的 `app/gallery/.venv`,也可共用)。

版本对齐(部署前核对,以仓库实际声明为准):

| 组件 | 当前来源 / 版本 |
|---|---|
| 引擎 | 本仓库(含 decode 专家缓存跨帧复用、duplex 语音优先、句中 `<|listen|>` 支持与 KV surgery token 阈值补丁) |
| 网关+worker / 前端 | `OpenBMB/MiniCPM-o-Demo` `o5.5` 分支 `696cd1f`+(含 `cpp/` 轻量桥接、PR #75 worker 关闭竞态修复与 `--disable-fc` 启动项) |
| 权重 | MiniCPM-o 5.5 GGUF 权重(ModelScope / HuggingFace 官方发布页),布局见第 2 节 |

## 2. 权重:下载、校验与目录布局

从 ModelScope / HuggingFace 的官方发布页下载 MiniCPM-o 5.5 GGUF 权重,按下述布局放到 `<work>/models/`。**目录名必须是 `token2wav-gguf/`**;`prompt_cache.gguf` 必须与 5-step DiT 配置匹配(10-step 缓存会报 `incompatible prompt cache for 5 DiT steps`):

```
<work>/models/
├── MiniCPM-o-5_5-Q4_K_M.gguf           # LLM 权重(约 20GB;另有 Q8_0 / BF16)
├── audio/MiniCPM-o-5_5-audio-F16.gguf
├── vision/MiniCPM-o-5_5-vision-F16.gguf
├── tts/MiniCPM-o-5_5-tts-F16.gguf
├── tts/MiniCPM-o-5_5-projector-F16.gguf
└── token2wav-gguf/
    ├── encoder.gguf
    ├── flow_matching.gguf
    ├── flow_extra.gguf
    ├── causal_hift.gguf
    └── prompt_cache.gguf               # 5-step 默认音色缓存
```

视觉直接用 GGUF + Metal;ModelScope 的 CoreML/ANE 包在本机实测更慢且 ANE 编译失败,不必使用。

使用与 5-step DiT 模型匹配的 5-step `prompt_cache.gguf`;10-step 缓存会在初始化时报 `incompatible prompt cache for 5 DiT steps`。

## 3. 编译引擎

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build          # 产物: build/bin/llama-omni-server, libomni.dylib 等
```

## 4. 启动引擎(19095)

```bash
./build/bin/llama-omni-server -m <work>/models/MiniCPM-o-5_5-Q4_K_M.gguf \
  -ngl 99 -c 16384 -b 2048 -ub 512 \
  -t 4 --seed 123 --host 127.0.0.1 --port 19095
```

如需使用 LES，请改用 `LCO-MiniCPM-o-5_5-Q4_K_M.gguf` 并添加 `--moe-slot-bank 256 --moe-decode-window 48`。上面的普通 Q4 文件不含 LES 所需的 `les.moe.layout` 元数据。

推荐的环境变量（其中 `LLAMA_MOE_*` 仅用于 LES）：

| 变量 | 值 | 作用 |
|---|---|---|
| `OMNI_TTS_RETRY_FIRST` | 1 | 首音优化:首个语音单元 token 不足时在第二单元边界提前开窗,首音 2.1s→0.9s,**勿关** |
| `LLAMA_MOE_KEEP_DECODE` | 1 | decode 专家跨帧缓存复用(命中率 77%→93%) |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH` / `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` | 1 / 8 | 专家跨层预测预取(深度变量名带 `_PREFETCH_`) |
| `LLAMA_MOE_IO_THREADS` | 8 | 专家读取线程 |
| `LLAMA_MOE_F_NOCACHE` | 0 | 配合缓存复用 |
| `OMNI_O5_WINDOW_MODE` | capacity | 滑窗模式;需要按 token 阈值触发时设 `kv_surgery` 并配合下面两个变量(跨会话残留已修复) |
| `OMNI_O5_CONTEXT_MAX_TOKENS` / `OMNI_O5_CONTEXT_LOW_TOKENS` | 均默认 0(= 用 unit 计数) | `kv_surgery` 的 token 触发阈值:存活 KV cells 超过 MAX 时触发滑动并降到 LOW,按 `n_ctx` 留足余量 |
| `OMNI_O5_EAGER_PCM` | 1 | 整秒 PCM 提前发送 |
| `OMNI_O5_AUDIO_GRACE_MS` | 120 | 音频宽限期 |
| `OMNI_O5_REQUIRE_PROMPT_CACHE` | 1 | 强制使用 5-step 音色缓存 |
| `OMNI_VOC_DEVICE` | `gpu:0` | 强制 O5 Causal HiFT 声码器跑在 Metal GPU(`MTL0`);非 CUDA 构建的共享预加载默认会回落到 CPU(导致 `t2w_ms` 慢 5–7 倍并每帧打满 120ms `grace_ms` 等待) |

服务起来后**必须显式发一次 omni_init**,否则引擎不会创建推理上下文(模型加载约 1-2 分钟,返回 `"success": true`):

```bash
curl -fsS --max-time 300 -H 'Content-Type: application/json' \
  -d '{"media_type":2,"duplex_mode":true,"use_tts":true,"fc_mode":false,"vision_backend":"metal","vision_coreml_model_path":"","output_dir":"<work>/output"}' \
  http://127.0.0.1:19095/v1/stream/omni_init
# 成功标志: 日志出现 "=== omni_init success"
```

### macOS 进程优先级与抗抖动优化

- **避免 zsh 后台降权(`BG_NICE` → `NI=+5`)**:macOS 默认 `zsh` 下直接用 `&`(包括 `nohup ... &`)启动 `llama-omni-server`、`gateway.py`、`worker.py`,会自动把进程优先级降到 `NI=+5`,在后台任务争抢 CPU/GPU 时容易引发间歇性延迟抖动。启动前应先执行 `setopt NO_BG_NICE`,或通过独立会话启动(如 Python `subprocess.Popen(..., start_new_session=True, close_fds=True)`),或由 `launchd` 管理引擎,保持所有进程在 `NI=0, PRI=31`。有 `sudo` 权限时还可对引擎执行 `sudo renice -n -5 <engine_pid>` 进一步提权。
- **`launchd` 交互级调度**:用 LaunchAgent plist 管理 `llama-omni-server` 时,加入以下配置避免 macOS 将常驻服务当作低优先级后台任务降速或限制 GGUF 专家 I/O:

  ```xml
  <key>ProcessType</key><string>Interactive</string>
  <key>LowPriorityIO</key><false/>
  <key>LowPriorityBackgroundIO</key><false/>
  ```

- **隔离 Spotlight 实时索引**:执行 `touch <work>/.metadata_never_index`,并建议将 `<work>` 加入 **系统设置 → Spotlight → 搜索隐私**,避免 `mds_stores` 在全双工通话期间扫描 GGUF 权重、日志和临时音视频帧。
- **校验调度优先级**:确认 `NI <= 0` 且 `PRI >= 31`(而非 `NI=5`):

  ```bash
  ps -o pid,ni,pri,comm -p <engine_pid> <gateway_pid> <worker_pid>
  ```

## 5. 启动网关/worker(8066/8067 + 22465)

直接使用 **OpenBMB/MiniCPM-o-Demo 的 `o5.5` 分支**内置的 `cpp/` 轻量桥接(`cpp/gateway.py` + `cpp/worker.py`),无需 `config.json` 或 `O5_DEMO_CONFIG_PATH`:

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

> **提示(macOS zsh):** 使用 `&` 后台启动前先执行 `setopt NO_BG_NICE`(或通过 Python `subprocess.Popen(..., start_new_session=True, close_fds=True)` 独立会话启动),避免 `gateway.py` 和 `worker.py` 被降权到 `NI=+5`。

说明:

- 传入 `--gateway-url http://127.0.0.1:8067` 后,`cpp/worker.py` 会**自动定期注册**到网关内部口,默认 `model_id` 为 `MiniCPM-o-5.5`(与前端写死的模型名一致),默认 `capabilities` 为 `["chat","streaming","half_duplex_audio","audio_duplex","omni_duplex"]`。
- 若需要自定义注册信息(如在支持 FC 的设备上额外声明 `omni_fc`),可手动 `PUT http://127.0.0.1:8067/internal/workers/<worker名>`,payload 与上述默认值同构。
- worker 是单会话:同一时刻只服务一路通话;浏览器标签页不关会一直占用。

## 6. 启动前端(MiniCPM-o 5.5,FC 选择在这里)

复用第 5 节克隆的 **OpenBMB/MiniCPM-o-Demo `o5.5` 分支**:https://github.com/OpenBMB/MiniCPM-o-Demo/tree/o5.5

```bash
cd MiniCPM-o-Demo/app
bash scripts/prepare-gallery.sh        # 场景服务依赖(建 .venv)
cd playground && npm ci && cd ..
./start.sh local 9529 ws://127.0.0.1:8066/v1/realtime            # 完整模式
./start.sh local 9529 ws://127.0.0.1:8066/v1/realtime --disable-fc   # 无 FC 模式
```

- `--disable-fc` 是**命令行参数**(构建时注入 `VITE_PLAYGROUND_ALLOW_FC=0`):工具开关和 Gallery 的 FC 场景不显示,只保留自然对话/视频双工。
- **本机 Mac 必须用 `--disable-fc`**:FC 会话每秒计算约 1.25s,超实时预算 25%,语音必卡;普通 duplex 路径约 0.8s/秒,流畅。
- 不传网关地址时可在页面"连接设置"里填;传了则页面代理到该网关(页面可以 https,网关是 ws 也行)。
- 启动器会自动:选端口(占用时递增)、起场景服务(默认 10032)、`vite build`、`vite preview`。

## 7. 验证

```bash
curl -s http://127.0.0.1:19095/health       # {"engine":"comni","status":"ok"}
curl -s http://127.0.0.1:22465/health       # "worker_status":"idle"
curl -s http://127.0.0.1:8066/health        # "available_workers":1
curl -s http://127.0.0.1:8066/v1/models     # id=MiniCPM-o-5.5, capabilities.request_types
curl -s http://127.0.0.1:9529/v1/models     # 前端代理透传,id=MiniCPM-o-5.5
curl -s http://127.0.0.1:9529/              # 页面可打开
```

浏览器打开前端,开始对话后引擎日志应显示 `create_session_octx: ... duplex=1, fc=0`;模型回复带音频(`response.output.delta` kind=audio)。

## 8. 常见问题

| 现象 | 原因与处理 |
|---|---|
| `incompatible prompt cache for 5 DiT steps` | 用了 10-step 缓存;换 5-step 版(见第 2 节) |
| 前端报"当前只支持 MiniCPM-o-5.5" | `cpp/worker.py` 未传 `--gateway-url` 或自定义注册的 `model_id` 不是 `MiniCPM-o-5.5`;检查第 5 节注册(默认 `MiniCPM-o-5.5`) |
| 语音卡顿 | ①会话是否走了 FC(引擎日志 `fc=1`→用 `--disable-fc` 前端)②引擎环境变量缺项(第 4 节),尤其是 macOS 漏设 `OMNI_VOC_DEVICE=gpu:0`(检查引擎日志是否出现 `causal HiFT on cpu` 或 `t2w_ms` > 400ms)③prompt cache 是否 5-step |
| macOS 上偶发延迟尖峰 / 轻微卡顿 | 用 `ps -o pid,ni,pri,comm -p <pids>` 检查是否被 zsh `BG_NICE` 降权到 `NI=+5`(改用 `setopt NO_BG_NICE`、独立会话启动或 `launchd` `ProcessType=Interactive`),并确认 `<work>` 已加 `.metadata_never_index` 及 Spotlight 搜索隐私排除(见第 4 节) |
| 新会话一直排队 | worker 被占用:`curl :22465/health` 看 `duplex_active`;让占用方关页,或重启网关栈 |
| `ps eww` 看不到引擎环境变量 | macOS 会截断显示;以启动脚本/plist 为准 |
| 内存不够起第二个引擎 | 32GB 只能跑一个引擎实例 |
