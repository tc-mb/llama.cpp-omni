# MiniCPM-o 5.5 剪枝版全双工回放与 v3 配置

当前默认入口已切换到 [v4](../duplex/README.md)。下面的 v3 实测和重建命令保留供复验。

2027-01-01 在 Ryzen 9 9900X、RTX 4060 Ti 16 GiB、Windows + WSL Ubuntu 上测试。日常入口为 [run_realtime.sh](../../pruned-lt05/run_realtime.sh)，网关沿用 8066，剪枝后端为 19095。沿用原先的向量服务 8000、32768 上下文和 7038 专家 GGUF。未开启动态专家路由记录，未启用独立 ASR，未加载 TTS 或 token2wav 权重。

## 结果口径

[回放客户端](check.py) 经 8066 发送单声道 16 kHz 语音和 JPEG。独立线程每秒送一次，不等上一帧提交。接收线程核对序号、提交、指标、工具 ID、响应状态和 TTS 数量。按本机单调时钟计算延迟，起点为发送对应单元之前，终点分别为收到 `response.tool_call.begin`、`response.tool_call.done` 和 `response.unit.committed`。调用完成与帧提交分别计时。p95 用升序第 ceil(0.95 × n) 项。初始化不算入帧延迟。

长提示使用 [Desktop 策略快照](../fc/desktop-policy.json)，初始 KV 5323，轮换 6 张测试图，前 3 秒静音，此后每 7 秒播放同一条语音。主对照 30 帧，不回传工具结果，以免调用跨过整秒时改变后续输入次序。未修改默认输出预算。另测模拟回传和无工具翻译。短提示只提供一个工具，首帧后 KV 443。所有调用只接收或回传 `executed=false`，没有执行点击。有效调用不能表明实际命中，也不能代表完整 128 题准确率。此处是通过网关回放固定素材，不包括前台 Desktop 的截图、录音或执行延迟。

## 每秒一帧的长提示对照

| 回放 | 帧提交中位数 | 提交 p95 | 最慢帧 | 超过 1 秒 | 工具完成中位数 | 紧接工具的下一帧中位数 |
|---|---:|---:|---:|---:|---:|---:|
| [v2，30 帧](results/v2long.json) | 384 ms | 1121 ms | 1140 ms | 4 / 30 | 1078 ms | 603 ms |
| [v3，首次长提示](results/dailyLong.json) | 385 ms | 989 ms | 1020 ms | 1 / 30 | 978 ms | 485 ms |
| [v3，切换会话后](results/dailySecond.json) | 364 ms | 973 ms | 980 ms | 0 / 30 | 939 ms | 480 ms |
| v3 两次合并 | 377 ms | 980 ms | 1020 ms | 1 / 60 | 962 ms | 481 ms |
| [v3，带模拟回传](results/dailyReply.json) | 361 ms | 1067 ms | 1067 ms | 1 / 16 | 979 ms | 485 ms |

两次 30 帧回放均在从零开始编号的 4、11、18、25 帧返回 `card_event(action_id=click_button)`。与 v2 的事件内容、顺序和每帧 KV 长度一致，最终 KV 6459。第一轮与第二轮之间插入短提示、模拟回传和翻译会话，未复现明显的热会话降速。两轮合并的工具开始中位数从 v2 的 519 ms 降到 506 ms，工具完成减少约 115 ms。每次在调用帧内收到 20 个工具增量事件，首末间隔换算的中位频率从 37.7 增至 49.0 次/秒。协议核验会使增量成组到达。此处没有测模型独立解码的 token/s。

v3 正式回放从 D 盘加载。v2 的 30 帧重测使用同一 SHA-256 的临时内存盘副本。都先用短提示加载模型，再用长提示热测，不比较两者冷启动。另有 [D 盘 v2 的 16 帧回放](results/refcycle.json)，工具完成中位数为 1165 ms，2 帧超过 1 秒。长提示预填充所需的会话初始化仍较慢，v2 为 10.04 秒，v3 两轮为 9.83 和 9.65 秒。样本少、后台负载和时钟有波动，不能据此承诺连续长时运行无超时。[整卡采样](results/daily-gpu.csv) 每秒一次，覆盖正式冷启动期间至第二轮长提示结束，已用显存最高 14846 MiB、最低可用 1262 MiB，含其他进程，不能排除采样间隔内更高的峰值。

模拟回传轮收到两次有效调用，第一条结果在第 5 帧发送后，第二条在第 12 帧发送前返回。均按序提交，未出现重复或丢帧。回传会改变 KV，不用其 KV 与无回传对照。

## 短提示与文字输出

- [短提示首次加载](results/dailyCold.json)初始化 86.59 秒，[短提示热会话](results/dailyWarm.json)初始化 1.20 秒。从开始输入到完成调用分别 2.283 和 2.351 秒，均为 `click(158,850)`。调用跨两帧，第二帧提交分别为 1288 和 1356 ms，后一帧分别为 694 和 775 ms。与 [D 盘 v2 短样本](results/refshort.json)的 2.347 秒相比，热会话调用没有提速。回放中的模拟结果没有抢到已经发出的帧之前。
- [默认无工具翻译](results/dailyText.json)返回“点击按钮。”，第二帧起算 938 ms 收到译文。前 3 帧耗时 1534、1619、1091 ms，同时出现重复空白非语音片段。使用既有 [translate-fast 策略](../fixtures/translate-fast.json)的单步预算后，[同样 8 帧](results/dailyTextFast.json)返回相同译文，第二帧起算 443 ms 收到，最长提交 524 ms，0 帧超时。只有这一条语音对照，缩小预算可能影响其他任务，未改默认策略或 Desktop 工具配置。

## 运行时改动

- v3 保留 v2 的 GPU 主干、10 线程 CPU 池、MMQ16、CUTLASS109 和 top-8 路由。前 16 层的路由专家留在 CPU，原先为前 19 层。CUDA Graph 变体上限从 64 调至 128，给完整词表、控制词表和多个核验长度留空间。未改变 GGUF、专家选择数、注意力或工具预算。
- 启用[下一帧预编码](../pipeline/README.md)。当前单元的 LLM 解码跨过下一帧到达时间时，音视频编码可以提前排队。LLM 的预填充和解码按共享 KV 和循环状态的因果关系串行执行。客户端若每次等提交后才发，流水线无法提前接收下一帧。提前入队时间包含等待，不能直接作为节省时间。
- [词表投影](dense4.cuh) 只对匹配的受限贪心单行输出启用。[掩码检查](guard.inc) 确认协议 ID 落在词表最后 128 项，且阶段仅允许控制符时，投影这 128 行。允许普通 token 时保留完整 Q6_K 投影，在 GPU 上[归约普通候选](compact.cuh)并保留协议候选。主机接收 1536 或 512 字节，完整词表需要 992672 字节。原始 logits 调试器应设 `OMNI_DENSE4=0`。单步验证见[词表实测](results/head.log)。
- [协议核验](wire.inc) 在工具标签中只尝试固定分隔符，单次最多 4 个位置，包含已采样的首个 token。不猜工具名、参数名或值。逐位置执行真实状态机和贪心采样。拒绝时恢复设备上的循环状态、截掉未提交 KV、重放已接受前缀并处理实际采样结果。只在预算足够、上下文有余量、无滑窗、无 TTS 且符合协议时进入。非语音 EOS 可沿用空闲结束标记的延后写入逻辑。需要严格按 v2 的计算顺序回退时使用 `PRUNED_RT_VERSION=2`。
- 量化模型合并前向可能改变舍入，无法保证任意输入逐 token 等价。较长的协议预测曾把短样本从 `click(158,850)` 改成 [click(150,850)](results/Bshort.json)，已淘汰。缩短版[正常输出](results/Cshort.json)以及[强制三次不匹配](results/Cmiss.json)均复现 v2 的短样本事件和 KV 序列，参见[核验记录](results/wire.log)。强制拒绝和运行时切换用的临时测试代码未编入正式库。

## 稀疏乘法的取舍

单层候选将 top-8 路由的 Q4_K gate、up 和 SwiGLU 合并，复用激活量化和路由排序。[第 33 层数据](results/s33.csv) 使用真实权重和合成路由，含 81、84、97 和 100 token，W16 与 MMQ16 输出按位一致。该微基准只覆盖一部分专家层的计算。

两轮各 16 帧的同库开关对照，启用时 84 token 预填充中位数 177.6 ms，关闭时 180.25 ms。32 帧提交中位数分别为 381.35 和 377.60 ms。再各看一次 30 帧回放，启用组还覆盖了 100 token，启动后预热次数不同。合看是描述性统计，不能从几毫秒的波动推断因果。

| 候选 | 84 token 预填充中位数 | 提交中位数 | 8 次工具完成中位数 | 超过 1 秒 |
|---|---:|---:|---:|---:|
| 关闭 | 181.0 ms | 381.75 ms | 939.16 ms | 1 / 62 |
| 开启 | 175.5 ms | 368.75 ms | 941.54 ms | 2 / 62 |

依据全双工工具输出和超时帧的表现，正式库未加入该稀疏内核。原始数据在 [预填充记录](results/prefill.csv) 和 [回放目录](results/)，关闭组为 NScycle、NSmatch、NSlong，开启组为 Ccycle、Cmatch、SLlong。其他比较参数为前 16 层 CPU 专家、预编码开启、协议短片段核验和压缩词表开启。实验使用哈希一致的临时内存盘 GGUF，之后清理。

## 复测与回退

在已完成 v2 构建的本机执行。生成物放在 `~/minicpm55/perf-stream`，编译时使用原有 CMake 参数和 v2 对象，不覆盖 v2 动态库。如果缺少 v2 前置项，先参照 [v2 文档](../V2.md)构建。只在前台无会话时切换单实例后端，端口和上下文不变时保留网关。

```powershell
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/perf-lab/stream/build.sh
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/pruned-lt05/stop_realtime.sh
wsl -d Ubuntu --exec env PRUNED_RT_VERSION=3 bash /mnt/d/llama-omni-models/pruned-lt05/run_realtime.sh
```

如需回退，停止空闲后端后改用以下命令。

```powershell
wsl -d Ubuntu --exec env PRUNED_RT_VERSION=2 bash /mnt/d/llama-omni-models/pruned-lt05/run_realtime.sh
```

Windows PowerShell 在项目根目录执行。仅 `--run` 连接服务，脚本遇到已有客户端或活动会话会退出。回放输出为 JSON，写入文件时用 UTF-8。查看归档统计可以执行最后一行。

```powershell
python -B perf-lab/stream/check.py --self-test
python -B perf-lab/stream/check.py --run --expect-pipeline --seconds 7
python -B perf-lab/stream/check.py --run --expect-pipeline --desktop --cycle --silent 3 --repeat 7 --seconds 30 --no-reply
python -B perf-lab/stream/check.py --run --expect-pipeline --desktop --cycle --silent 3 --repeat 7 --seconds 16
python -B perf-lab/stream/check.py --run --expect-pipeline --seconds 8 --text
python -B perf-lab/stream/check.py --run --expect-pipeline --seconds 8 --text --budgets 1 1
python -B perf-lab/stream/verify_results.py
python -B perf-lab/stream/metrics.py perf-lab/stream/results/v2long.json perf-lab/stream/results/dailyLong.json perf-lab/stream/results/dailySecond.json
```

复测 v2 时省略 `--expect-pipeline`。统计脚本中三元数组依次为中位数、p95 和最大值，时间单位为毫秒，`init_s`、`first_done_s` 使用秒。工具 delta 频率只统计同一帧内首末 delta 之间的事件间隔，不能直接换算为模型的整体 token/s。
