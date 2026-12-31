# Token2Wav

Token2Wav 将 TTS 模型生成的 audio token 转换为 24 kHz、单声道的 FP32 PCM，支持 O45 和 O5 的流式输出。模块包含 token-to-mel、声码器和流式会话管理；LLM、TTS token 生成及播放由上层负责。

## 总体设计

```text
audio tokens + speaker + prompt cache
                  |
                  v
       Token2Mel: encoder -> DiT CFM
                  |
                  v
             80-channel mel
                  |
          +-------+-------+
          |               |
     O45 HiFi-GAN2    O5 causal HiFT
          |               |
          +-------+-------+
                  |
                  v
              24 kHz PCM
```

两版共用 Conformer encoder、speaker 条件和 DiT flow matching。encoder 包含 6 个 token-rate 层和 4 个 mel-rate 层，将 25 Hz token 转为 50 Hz mel 特征；16 层 DiT 使用条件/无条件双 batch 的 CFG、cosine 时间序列和 Euler 积分生成 mel。声码器每个 mel frame 对应 480 个音频样本。

`Token2WavSession` 提供初始化、窗口输入及 PCM 输出接口，`Token2Wav` 组合 Token2Mel 和声码器。GGUF model runner 负责权重、计算图与设备 buffer。Token2Mel 和声码器可分别选择设备，mel 通过现有 host vector 接口传递。

| 文件 | 职责 |
| --- | --- |
| [token2wav.h](token2wav.h)、[token2wav.cpp](token2wav.cpp) | 会话接口、输入缓冲和 callback/vector 输出 |
| [token2wav-impl.h](token2wav-impl.h)、[token2wav-impl.cpp](token2wav-impl.cpp) | Token2Mel、DiT/Conformer、GGUF runner 和 O45 声码器 |
| [causal-vocoder.h](causal-vocoder.h)、[causal-vocoder.cpp](causal-vocoder.cpp) | O5 causal HiFT、F0/source 生成和有界流式状态 |
| [t2w-config.h](t2w-config.h) | 版本、DiT 步数和 temperature |
| [token2wav-example.cpp](token2wav-example.cpp) | 独立推理示例和 WAV 输出 |
| [token2wav-profile.h](token2wav-profile.h) | 分阶段计时、分位数和 RTF 统计 |

## 配置与模型文件

初始化使用 `T2WConfig`，配置在模型加载时保存。`version` 选择实现，`n_timesteps` 和 `temperature` 控制 flow 推理。

| 配置 | O45 | O5 |
| --- | --- | --- |
| Python 参考默认 DiT 步数 | 10 | 10 |
| `T2WConfig::deployment_defaults(version)` | 5 步 | 10 步 |
| 默认 temperature | 1.0 | 1.0 |
| 声码器文件 | `hifigan2.gguf` | `causal_hift.gguf` |

`T2WConfig{}` 使用参考默认值；部署入口 `omni_init` 和独立示例使用 `deployment_defaults`。需要调整步数时，在初始化前修改 `config.n_timesteps`，并准备对应步数的 prompt cache。

模型目录包含：

```text
encoder.gguf
flow_matching.gguf
flow_extra.gguf
prompt_cache.gguf
hifigan2.gguf       # O45
causal_hift.gguf    # O5
```

prompt cache 保存 speaker 和 Conformer/DiT 初始状态，用于指定参考声音并省去在线 prompt 计算。两版共用张量读取和 cache 初始化入口，通过 `config.version` 分派状态实现，按实际 packed slots 匹配 DiT 步数。

O5 权重和参考音频 prompt 可由 [convert_o5_t2w.py](../convert/convert_o5_t2w.py) 制备：

```bash
python tools/omni/convert/convert_o5_t2w.py \
    /path/to/token2wav_causal_vocoder /path/to/token2wav-gguf \
    --reference /path/to/o5-reference \
    --prompt-wav /path/to/prompt.wav
```

声码器转换使用 [convert_causal_hift.py](../convert/convert_causal_hift.py)，在 FP32 中合并 weight norm，导出权重和计算参数。

## 接口与使用

### 初始化

| 接口 | 用途 |
| --- | --- |
| `init_from_prompt_cache_gguf()` | 常规入口：加载模型并导入预计算 prompt cache |
| `init_from_prompt_bundle()` | 从 speaker、prompt token 和 mel 重新计算初始 cache，用于更换参考声音 |

prompt bundle 的文件为 `spk_f32.bin`、`prompt_tokens_i32.bin` 和 `prompt_mel_btc_f32.bin`。在线计算后可通过 `T2W_EXPORT_CACHE_DIR` 指定目录，保存 `prompt_cache.gguf` 供后续加载。

### 流式输入与输出

| 接口 | 输入与输出 |
| --- | --- |
| `feed_window()` | 上层已切好窗口，执行一次推理；支持 vector 或 callback 输出 |
| `feed_tokens()` | 追加任意数量 token，由会话凑窗并按 25-token 步进消费；支持 vector 或 callback 输出 |
| `feed_unit()` | O5 unit 输入，接收 `force_flush` 和 `final`，用于 HF 双工边界处理；输出 PCM vector |
| `begin_turn()` / `abort_turn()` | O5 恢复基础 prompt 并重置本轮流式状态 |
| `snapshot()` / `restore()` | O5 保存和恢复 flow、声码器、pending token 及随机状态 |
| `reset()` | 清空流式状态；继续推理前重新初始化 prompt |

上层已经完成窗口切分时，使用 `init_from_prompt_cache_gguf()` + `feed_window()`。正常窗口为 28 个 token，其中 25 个用于当前输出、3 个提供 lookahead，下一窗按 25-token 步进移动。最后一次调用提交剩余 token，并设置 `is_final=true`。

`feed_tokens()` 是上层未切窗时的备用入口，会增加输入缓存与拼接操作。O5 的 `feed_unit()` 和 `feed_tokens()` 共用 pending；一个流中采用一种窗口组织方式。PCM 指针在 callback 执行期间有效，需要异步使用时由调用方持有副本。

以下示例使用窗口接口，两版调用方式相同：

```cpp
#include "token2wav.h"

using omni::flow::T2WConfig;
using omni::flow::Token2WavSession;

bool synthesize(const std::string & model_dir,
                const std::vector<int32_t> & tokens,
                const T2WConfig & config,
                const Token2WavSession::audio_chunk_callback & on_audio) {
    Token2WavSession session;
    const auto vocoder = config.version == omni::flow::T2WVersion::O5
        ? "/causal_hift.gguf" : "/hifigan2.gguf";
    if (!session.init_from_prompt_cache_gguf(
            model_dir + "/encoder.gguf", model_dir + "/flow_matching.gguf",
            model_dir + "/flow_extra.gguf", model_dir + "/prompt_cache.gguf",
            model_dir + vocoder, "gpu:0", "gpu:0", config)) {
        return false;
    }
    size_t offset = 0;
    while (offset + 28 <= tokens.size()) {
        if (!session.feed_window(tokens.data() + offset, 28, false, on_audio)) {
            return false;
        }
        offset += 25;
    }
    const size_t remaining = tokens.size() - offset;
    return session.feed_window(remaining ? tokens.data() + offset : nullptr,
                               remaining, true, on_audio);
}
```

O5 HF 双工由 `omni.cpp` 的 T2W worker 消费 FIFO 事件：`is_chunk_end` 触发 unit flush，`is_final` 结束本轮。非 final unit 合并 PCM 后左补到至少 24000 samples，final unit 保留实际长度。单工按语音轮次输出。当前 O5 接入采用 HF 普通双工协议，FC 尚未实现。

## 两版实现

### O45

Token2Mel 使用固定 28-token 窗口和预建的常规/final 图。尾窗补 token `4218`，按实际输入长度裁剪 mel。Conformer 和 DiT cache 沿用原有 packed 格式与更新路径。

声码器使用 HiFi-GAN2，保留 8 帧 mel、对应的 source 历史及 speech overlap。相邻块通过窗口交叠处理衔接，final 调用输出剩余音频。O45 也保留 CoreML DiT 接口，encoder/projector 仍由 GGUF runner 执行。

### O5

O5 根据输入窗口长度构图。非 final 的 `n` 个 token 生成 `2*(n-3)` 帧 mel，final 生成 `2*n` 帧；final lookahead 使用零 embedding。HF force flush 的最小窗口为 10 个 token，普通窗口仍为 28 个。

Flow state 按 prompt 长度和 100 帧历史分配容量，分别维护有效的 Conformer 与 estimator 长度。每个 DiT 步结束后，各层 cache 直接写回持久 slot，整张图完成后更新有效长度。稳态图复用，启动、短窗口和 final 使用对应形状的图。

causal HiFT 按最多 16 帧 mel 的内部块执行。F0、谐波/噪声 source、phase 更新、decoder 和 cache copy 在 GGML 图中完成。运行时保留最多 39 帧 mel、36 帧 source 和 9 个 FP32 phase 值；GPU 推理中这些状态留在设备侧。首个非 final PCM 块添加 3840 个零样本作为流式前缀，仅 final 的短句直接输出音频。

F0/source/phase 使用 GGML FP32 计算，F0 卷积和 classifier 通过 `mul + sum_rows` 完成归约。source 噪声由会话 RNG 生成，跨块连续消费；flow 噪声沿用参考的 cache-length 索引方式。

### 状态与 CUDA Graph

CUDA Graph 由 GGML backend 管理。O45/O5 共用 `omni_set_cuda_disable_graph` 控制 final 等 eager 调用；O45 沿用后端的 warmup/capture 路径，O5 复用稳态图，启动、短尾和 final 使用 eager。同步 GGML 后端时需保留该接口及对应注册。

O5 新轮和 abort 恢复基础 prompt，清空 pending、vocoder 及输出缓冲，重置 RNG。worker 采用现有 `break_event` 协作式打断，清队列并完成状态恢复后继续处理输入。

## 构建、示例与 Profile

以下命令在仓库根目录执行。

```bash
cmake -S . -B build-cuda -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target token2wav-example -j 8

OMNI_T2W_VERSION=o5 \
OMNI_T2W_MODEL_DIR=/path/to/token2wav-gguf \
OMNI_T2W_DEVICE=gpu:0 OMNI_VOC_DEVICE=gpu:0 \
OMNI_T2W_OUT_WAV=/tmp/t2w.wav \
./build-cuda/bin/token2wav-example
```

| 环境变量 | 用途 |
| --- | --- |
| `OMNI_T2W_VERSION` | `o45` 或 `o5`，默认 `o45` |
| `OMNI_T2W_MODEL_DIR` | 模型和 prompt cache 目录 |
| `OMNI_T2W_PROMPT_BUNDLE_DIR` | 可选，自定义参考音 prompt bundle 目录（走 `init_from_prompt_bundle()`，用于更换音色） |
| `T2W_EXPORT_CACHE_DIR` | 可选，配合 `OMNI_T2W_PROMPT_BUNDLE_DIR` 将计算好的初始 cache 导出为 `prompt_cache.gguf` |
| `OMNI_T2W_EXPORT_ONLY=1` | 仅初始化并导出 `prompt_cache.gguf` 后直接退出，不运行示例合成 |
| `OMNI_T2W_DEVICE` / `OMNI_VOC_DEVICE` | Token2Mel / 声码器设备，如 `cpu`、`gpu:0` |
| `OMNI_T2W_N_TIMESTEPS` | 覆盖部署默认步数 |
| `OMNI_T2W_OUT_WAV` | 合并 WAV 路径 |
| `OMNI_T2W_OUT_CHUNK_DIR` | 每次 callback 的 WAV 输出目录 |
| `OMNI_T2W_REPEAT` | 重复示例 token 序列，用于连续流测试 |
| `OMNI_T2W_PROFILE=1` | 收集统计，结束时输出阶段时延和 RTF |
| `OMNI_T2W_PROFILE=2` | 在汇总基础上输出已有计时点的阶段/callback 日志 |
| `OMNI_T2W_PRINT_GRAPH=1` | 打印首次使用的 O45 Token2Mel 和声码器计算图 |

Profile 默认关闭。汇总包含初始化耗时，token2mel、vocoder、total 和 callback 的 min/P50/P95/P99/max/mean，以及输出音频时长和 RTF。对比不同配置时保持输入和目标硬件一致，重复运行并单独统计预热后的窗口。

```bash
OMNI_T2W_VERSION=o45 \
OMNI_T2W_MODEL_DIR=/path/to/token2wav-gguf \
OMNI_T2W_DEVICE=gpu:0 OMNI_VOC_DEVICE=gpu:0 \
OMNI_T2W_REPEAT=9 OMNI_T2W_PROFILE=1 \
./build-cuda/bin/token2wav-example 2> /tmp/t2w_profile.log

nsys profile --trace=cuda,nvtx,osrt -o t2w \
    env OMNI_T2W_PROFILE=2 OMNI_T2W_PRINT_GRAPH=1 \
    OMNI_T2W_MODEL_DIR=/path/to/token2wav-gguf \
    OMNI_T2W_DEVICE=gpu:0 OMNI_VOC_DEVICE=gpu:0 \
    ./build-cuda/bin/token2wav-example
```

O5 组件、会话和 CUDA Graph 测试位于 [test_t2w_o5.cpp](../test/test_t2w_o5.cpp) 与 [test_t2w_o5_session.cpp](../test/test_t2w_o5_session.cpp)。使用 `OMNI_O5_TEST_DATA` 指定模型和参考 fixture 后运行：

```bash
cmake -S . -B build-cuda -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON \
    -DOMNI_O5_TEST_DATA=/path/to/t2w-test-data
cmake --build build-cuda --target test-t2w-o5 test-t2w-o5-session -j 8
ctest --test-dir build-cuda -R '^(t2w-o5-|t2w-config-|t2w-cuda-graph-control)' \
    --output-on-failure
```

精度测试使用固定输入和噪声，覆盖 flow/cache、声码器、短尾、snapshot、单工/HF 双工及打断恢复。CPU GELU 沿用 O45 的 FP16 查表实现。

## 更换 C++ TTS 音色（纯 GGUF 用户，无需 PyTorch 大权重）

`llama-omni-cli` / `llama-omni-server` 默认加载 `token2wav-gguf/prompt_cache.gguf` 中的预计算音色缓存。若仅下载了 GGUF 权重、希望将后端 C++ TTS 更换为自定义参考音色（3–10 秒干净干声 WAV），可按以下两步直接生成匹配当前 DiT 步数（如 O5 的 5 步或 10 步）的新 `prompt_cache.gguf`，无需下载完整 PyTorch Token2Wav 权重：

1. **提取 prompt bundle**（仅依赖 `campplus.onnx` 与 `speech_tokenizer_v2_25hz.onnx`，两者均可从 HuggingFace / ModelScope 的 `FunAudioLLM/CosyVoice2-0.5B` 仓库获取；Python 依赖：`pip install numpy onnxruntime torch torchaudio`）：

```bash
python3 tools/omni/convert/extract_prompt_bundle.py \
    --wav /path/to/my_voice.wav \
    --campplus /path/to/campplus.onnx \
    --speech-tokenizer-v2 /path/to/speech_tokenizer_v2_25hz.onnx \
    --output-dir /tmp/my_voice_bundle
```

2. **调用 `token2wav-example` 烘培并导出 `prompt_cache.gguf`**（`T2W_EXPORT_CACHE_DIR` 需指向空目录或不含旧 `prompt_cache.gguf` 的目录，否则导出前会直接报错以防误留旧缓存）：

```bash
OMNI_T2W_VERSION=o5 \
OMNI_T2W_MODEL_DIR=/path/to/MiniCPM-o-5_5-gguf/token2wav-gguf \
OMNI_T2W_PROMPT_BUNDLE_DIR=/tmp/my_voice_bundle \
T2W_EXPORT_CACHE_DIR=/tmp/my_voice_cache \
OMNI_T2W_EXPORT_ONLY=1 \
OMNI_T2W_DEVICE=gpu:0 \
./build/bin/token2wav-example
```

> 若服务端运行 5-step DiT（如 Apple Silicon / 移动端或开启 `OMNI_O5_REQUIRE_PROMPT_CACHE=1`），导出时加上 `OMNI_T2W_N_TIMESTEPS=5` 即可生成严格匹配的 5-step `prompt_cache.gguf`。

3. **替换并启用**：将导出的 `/tmp/my_voice_cache/prompt_cache.gguf` 替换（或通过软链接镜像目录指向）`token2wav-gguf/prompt_cache.gguf`，同时在启动参数中传入相同的 `--ref-audio` / `voice_audio` 即可实现端到端音色克隆。
