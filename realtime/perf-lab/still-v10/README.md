# MiniCPM-o 5.5 静止视频帧处理

在现有完整版 v7 的全双工编码线程加一层会话内缓存。WSL 单独构建 libomni，原 v7 与 v9 文件不变。只影响本机 19095 后端，Desktop 到网关的音视频协议不变。

## 使用

v10 的 [启动脚本](start.sh) 默认采用 cache。适合会调用工具、需要尽量保持生成行为一致的会话。原先启动 v7 的命令仍指向原版 v7。以下命令在 PowerShell 使用，每次只选一个启动入口，先确认 19095 没有正在使用的会话。

```powershell
Invoke-RestMethod http://127.0.0.1:19095/live
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/perf-lab/still-v10/stop.sh
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/perf-lab/still-v10/start.sh
```

上面的停止命令只适用于已有的 v10 磁盘服务，会验证 PID、可执行文件、模型路径、启动标记、活动会话和连接。首次启动不需要停止 v10。若当前是 v7，先使用 [v7 停止脚本](../hot-v7/stop.sh)。8066 网关和 8000 向量服务不需要改动。

需要测试省掉视觉预填充时，用下面一行替换上面的启动命令。此模式会改变模型输入，应先在没有真实工具执行的场景中验证。

```powershell
wsl -d Ubuntu --exec env OMNI_STILL_VIDEO=guard OMNI_STILL_REFRESH=8 bash /mnt/d/llama-omni-models/perf-lab/still-v10/start.sh
```

| OMNI_STILL_VIDEO | 画面重复时的行为 |
| --- | --- |
| cache | 复用视觉编码器输出和空间网格。视觉位置、预填充和音频处理照常运行 |
| guard | 只在安静时跳过视觉预填充。有声单元与紧随的一个单元使用缓存视觉特征 |
| skip | 跳过重复画面的视觉预填充，直到画面变化或到达刷新周期 |
| off | 关闭该层，每帧运行原有流程 |

[核心逻辑](still.inc) 以编码线程为作用域。仅在 O5 全双工 FC、无 TTS、非 HD、有效切片数为 1、有音频的路径生效。对相邻视频帧的完整 JPEG 字节做精确比较。首帧、新图、索引不连续或切片发生变化时重新编码。跨会话不共享缓存。超过 8 MiB 的图片、预解码输入和不满足条件的布局走原路径。最多保留上一张图、单块视觉向量和网格。相同画面如果使用不同 JPEG 编码或元数据，会被当作新图。

跳图只省掉当前单元的视觉输入。音频编码、输入事件、工具回执和每秒一次的提交仍按原顺序进行。历史图像仍在原时间位置。不能把上次整段 LLM 的 KV 拷到新位置，因为历史、语音、位置和递归状态都已改变。跳图会改变 KV 长度和后续输出。OMNI_STILL_REFRESH 允许 1 至 60，默认 8 表示最多连续跳 7 帧，第 8 帧复用缓存视觉特征。guard 在 16 kHz PCM 上按 10 毫秒窗口检查 RMS 和峰值，阈值分别为 0.001 和 0.005，只用于决定是否重送视觉。嘈杂环境可能减少命中。不调用独立语音识别，不丢弃音频。

Desktop 仍每秒发送一张图。节省发生在后端，不能减少上行带宽。开启 OMNI_STILL_TRACE=1 可查看每个单元的模式、缓存动作和视觉、音频 token 数。跳过时网关的 vision_tokens 可能缺省，测量以编码器实数和融合预填充日志为准。

## 测量结果

同一台 9900X 和 RTX 4060 Ti 16 GiB，通过 Windows 8066 网关每秒发送一个输入单元。测试用已校验的内存盘完整 Q4_K_M 权重，32768 上下文，41 层 GPU 放置，29 层路由专家 CPU 加动态热槽，10 线程。没有启用逐 token 路由 CSV、独立 ASR、TTS、token2wav 或真实工具执行。生成的调用只用于比较事件、时序和参数。与上一轮 v9 解码试验相互独立。

[匹配帧汇总](results/matched.csv) 选取短坐标、文字、绿屏和静止长提示四项测试中同一批 33 张重复帧。排除每段首帧及红转绿的第一张新画面，保留周期刷新和语音帧。每种模式每个场景一次，数值为实测中位数，吞吐仍由每秒一帧的发送节奏限制。

| 模式 | 跳过视觉预填充 | 编码 ms | 预填充 token | 预填充 ms | 发送到提交 ms | 超过 1 秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 0 | 43.9 | 84 | 193.0 | 315.6 | 3 |
| cache | 0 | 15.7 | 84 | 197.6 | 301.9 | 2 |
| guard | 25 | 24.6 | 17 | 89.3 | 186.7 | 2 |
| skip | 32 | 19.5 | 17 | 91.3 | 212.3 | 1 |

单个常规重复帧省掉 63 个视觉向量与 4 个视觉边界 token。33 帧融合预填充总量从 2814 降到 guard 的 1139 或 skip 的 667。cache 保持 2814。不同模式的解码内容和系统负载可能不同，不能按表中差值断言 guard 总比 skip 快。每帧画面都变化的 16 帧 Desktop 回放没有发生误跳。

### 行为变化

- Desktop 长提示下，画面静止 5 秒后开口。原版与缓存及保护模式在第 6 号输入单元发出同一个 click_button。直接跳图把参数改成 click_me。模型给出的工具名和参数不代表实际点击命中。
- 变色测试从第 7 号单元开始变绿，各模式都在第一张绿色画面时生成一次 press_button。原版和 guard 的变色至调用耗时分别为 655 和 701 毫秒，输出文本有变化。全红对照 15 帧，off、guard、skip 均无调用。
- 短提示延迟 5 秒开口的反例中，原版在第 3、6 号单元发出点击，跳图和保护模式均只在第 4 号单元发出点击，坐标也不同。语音输入在第 5 号单元才开始，原版同样存在提前调用。保护模式不能保证工具等价。
- 上述差异是选择 cache 作为日常默认值的原因。任何跳图模式都可能改变模型行为，尤其是跨帧推理、持续时间判断和自动操作。测试没有覆盖全部 128 题。

[逐会话校验](results/validation.csv) · [第一轮汇总](results/av1_summary.csv) · [第二轮汇总](results/av2_summary.csv) · [第一轮逐帧](results/av1_frames.csv) · [第二轮逐帧](results/av2_frames.csv)

## 重建和复测

依赖本机 WSL ~/minicpm55 的 perf-hot-v6/omni.cpp、v7 运行时和原编译目录。构建脚本只在 perf-still-v10 私有目录内产出库和测试程序。原始日志在该目录，当前实验库的 [SHA256](results/runtime.sha256) 也相对此目录。

第一轮编译时只支持 off、cache、skip。第二轮增加 guard，复测了缓存和变动场景。两轮合计 27 个会话，299 个单元。六次 cache 测试共 62 个单元，完整输出、工具参数与所属单元、事件顺序和 KV 均与相应基线一致。此结果不保证所有输入的行为。

在 WSL 运行下列复现步骤。需要 19095 空闲、Windows 8066 网关没有活动连接、已有内存盘完整权重和本地 Windows Python。test.sh 默认拒绝覆盖同名结果，重跑时使用新标签。每个 case.mode 对应独立会话，模式在编码线程创建时读入。日常启动脚本清除测试选择器。

```bash
cd /mnt/d/llama-omni-models/perf-lab/still-v10
bash build.sh
bash test.sh repeat1 short.off short.skip short.cache green.skip green.off green.cache static.off static.skip static.cache late.skip late.off text.off text.skip text.cache red.skip desk.skip
bash test.sh repeat2 short.guard static.guard green.guard late.guard text.guard red.guard desk.guard red.off desk.off static.cache late.cache
python3 -B score.py repeat1 repeat2
python3 -B compare.py repeat1 repeat2
```

重新分析本次原始结果只需执行以下两行。compare.py 对比缓存及动态图像的输出，核对首帧和变色帧是否传入视觉，并要求绿屏只发一次 press_button、红屏不发工具。每次分析会覆盖相应 CSV。

```bash
python3 -B score.py av1 av2
python3 -B compare.py
```

[单元测试](test.cpp) 覆盖首帧、单字节差异、不连续索引、跨会话、切片、尺寸上限、深拷贝、周期刷新、静音判定和有声保护。[磁盘服务验证脚本](smoke.sh) 用于已启动的 v10 cache 入口，另给一个未用过的结果标签即可重跑短指令。

[日常 D 盘验证](results/disk1.json) 首次初始化 114.04 秒。4 个单元依次命中 new、cache、cache、cache，[视觉阶段](results/disk1.log) 从首帧 42.5 ms 降到每张重复帧 0.1 ms。4 帧音频全部处理。输出 click(x=158,y=850)，整段输出、事件顺序和 KV 与基准相同，未执行点击。第二帧提交仍需 1131.4 ms。
