# v4 全双工工具核验

2027-01-01 在本机部署。剪枝版[实时入口](../../pruned-lt05/run_realtime.sh)默认使用 v4，后端端口 19095，网关 8066，向量服务仍为 localhost:8000。

**收益集中在工具调用完成阶段。** 固定 Desktop 长提示的两轮 1 Hz 回放中，8 次工具完成的中位延迟从 v3 的 962 ms 降到 805 ms，减少约 16%。60 帧全部在 1 秒内提交，最慢 838 ms。普通帧占多数，整体提交中位数只降低约 2 ms。纯文字、坐标点击和多步操作仍有帧超过 1 秒。

另见[绿屏反应测试](../reaction/README.md)和[逐轮时间线](../reaction/index.html)。这组测试把视觉信号出现时间、工具启动、完整参数和误点分开统计。

## 验收方法

本机 Ryzen 9 9900X、RTX 4060 Ti 16 GiB，WSL Ubuntu 读取 D 盘 7038 专家剪枝 GGUF，32768 上下文。沿用 [v3](../stream/README.md) 的前 16 层 CPU 专家和 10 个 CPU 线程、MMQ16、CUTLASS109、下一帧音视频预编码。动态专家路由记录关闭，独立 ASR 关闭，`generate_audio` 和 `use_tts` 都设为 false。没有加载 TTS 或 token2wav 权重，也未启用 W4A16 或稀疏矩阵乘试验库。

使用 [1 Hz 客户端](../stream/check.py) 在已有 8066 网关上逐秒发送音视频，生产线程不等上一帧提交。按各次发送到收到对应帧事件的单调时钟差计时，包含排队。工具开始、完成和帧提交各自计时。长提示是 Desktop 策略快照，初始 KV 5323、六张轮换图片、3 秒静音、每 7 秒一条语音。短提示只提供单个工具，首帧后 KV 443。未更改生成预算。热测不含会话初始化。p95 取升序第 ceil(0.95 × n) 项。测的是本地回放，未接入真实相机、麦克风或点击操作。

## 正式版实测

主对照使用 [Desktop 七工具策略](../fc/desktop-policy.json)。沿用 v3 客户端的 `non_spoken_scheduling=latency` 字段。每轮不回传工具结果，避免回执跨过下一帧的发送时刻而改变模型输入。表中时间均为毫秒，工具开始和完成分别对应 `response.tool_call.begin` 和 `response.tool_call.done`。事件可能成组到达，不能用其频率推算整模型 token/s。

| 回放 | 帧提交中位数 | 提交 p95 | 最慢帧 | 超过 1 秒 | 工具开始中位数 | 工具完成中位数 | 工具后下一帧提交中位数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v3 [首轮](../stream/results/dailyLong.json)与[次轮](../stream/results/dailySecond.json)存档合并 | 376.5 | 979.5 | 1019.5 | 1 / 60 | 506.3 | 962.4 | 480.7 |
| [v4 首轮](results/v4_Long.json) | 384.4 | 829.2 | 837.4 | 0 / 30 | 515.0 | 821.3 | 508.8 |
| [v4 切换会话后](results/v4_Again.json) | 366.9 | 794.9 | 838.3 | 0 / 30 | 488.9 | 788.5 | 492.7 |
| v4 合并 | 374.9 | 814.4 | 838.3 | 0 / 60 | 504.2 | 805.4 | 503.2 |

两版均在从零开始编号的第 4、11、18、25 帧返回 `card_event(action_id=click_button)`。四轮的输出事件、输入顺序和每帧 KV 长度一致，最终 KV 6459。工具开始的时间接近，工具后下一帧反而慢了约 22 ms。v4 两轮之间穿插了 F048、F051、F127、短语音翻译和带回执的会话。两轮长提示初始化分别需要 9.604 和 9.697 秒。切换会话后未观察到持续降速，样本不足以排除长时间运行时的抖动。

- [即时模拟回传](results/v4_Reply.json)的 16 帧全部在 1 秒内提交，最慢 849 ms，2 次工具完成中位数 830 ms。[v3 存档](../stream/results/dailyReply.json)为 1 帧超时、最慢 1067 ms、工具完成中位数 979 ms。v4 首个回执在第 5 帧发出前送入，v3 在第 5 帧发出后送入。虽然输出事件一致，输入顺序和最终 KV 长度已改变，分别为 5975 和 5977，不合入主对照。
- 另用 `--native-schedule` 保留快照的 `quality` 字段。[v4 单轮](results/v4_Native.json)最慢 778 ms，0 / 16 帧超时，2 次工具完成中位数 773 ms。[本轮 v3 对照](results/refNative.json)最慢 1333 ms，3 / 16 帧超时，工具完成中位数 1310 ms。输出与 KV 相同。单轮观测无法区分后台负载、预热等因素，也无法据此判定该字段影响性能。
- [整卡采样](results/v4gpu.csv)每秒一次，覆盖正式版短提示冷加载中段至第二轮长提示结束。采样最高已用 14720 MiB，最低可用 1388 MiB，包含其他进程。采样可能错过短峰值，无法借此判断显存带宽竞争。

### 坐标工具和无工具翻译

| v4 回放 | 帧数 | 超过 1 秒 | 最慢提交 | 从对应帧发出到调用完成 |
|---|---:|---:|---:|---|
| [短提示点击](results/v4_Short.json) | 7 | 1 | 1265 ms | 1256 ms |
| [F051 拖拽](results/v4_Grid.json) | 9 | 2 | 1626 ms | 1339 ms |
| [F127 点击、输入、点击](results/v4_Count.json) | 12 | 3 | 1944 ms | 1291、1241、1931 ms |
| [短语音翻译](results/v4_Plain.json) | 8 | 3 | 1580 ms | 无工具 |
| [F048 翻译](results/v4_DragText.json) | 9 | 3 | 1987 ms | 无工具 |
| [F051 翻译](results/v4_GridText.json) | 9 | 3 | 1825 ms | 无工具 |
| [F127 翻译](results/v4_CountText.json) | 9 | 6 | 2364 ms | 无工具 |

短提示冷加载需要 84.636 秒。首个调用跨两帧，从开始输入到收到 `click(158,850)` 用时 2.260 秒。F051、F127 的工具测试用[独立回放脚本](cases.py)发送原始截图、Kokoro 合成的语音指令和六工具策略。F127 用 `--hold-like` 等待至少发出与 [v3 记录](results/refCount.json)相同数量的帧再回传模拟结果，模型仍须自行输出三次调用。后两次调用都在第 4 帧完成，表内两个时间从同一帧起算，不能累加。

以上七组对应的 v3 与 v4 输出事件、输入次序和每帧 KV 长度均相同。无工具翻译共 15 / 35 帧超过 1 秒。F051 和 F127 共 4 个有效调用通过截图区域或输入内容检查，只用于推进模拟画面。未执行实际操作，未取得新环境奖励，不能推断真实命中率。未重跑完整 128 题。

## 实现与限制

[增量构建](build.py) 基于本机 v3 的生成源码，只生成独立的 `~/minicpm55/perf-duplex/libomni.so`。新增的[核验逻辑](wire.inc)只在贪心、受协议约束、无 TTS、无滑窗、预算和上下文余量充足时生效。

1. 当前非语音段必须以新工具调用开头。模型已生成名称的首个片段，且它只能对应本次会话的一项工具定义，这项工具也必须恰有一个必填字段。
2. 提出剩余工具名与字段标签，长度最多 12 个位置，包含已采样的首个 token。参数值仍由模型生成。检查结束标签时可以一起核验调用结束符。未在运行时写入样本名称、坐标或答案。
3. 每个候选都按真实 logits 和当前状态机逐一核验，只有实际采样结果进入历史和事件流。失配时恢复循环状态、移除未提交 KV，再将已确认部分与实际修正项一起重算。取不到 logits 时返回协议错误。一个单元后续的调用、跨单元的续写和多必填字段调用继续使用原有短分隔符路径。
4. 合并计算可能改变浮点归约和量化舍入。逐位置核验无法保证新输入未来的每一步都和 v3 完全等价。额外的可选参数也可能导致关闭标签预测不符，回退会增加耗时。该改动没有让共享 KV 的预填充和解码并行运行。

## 失配回退与淘汰的实验

下表用于核对修正后的回退逻辑。每轮使用相同的 16 帧，不回传工具结果。测试库在正常分支使用与正式版相同的核验逻辑，另可强制改错候选。正式库不包含故障注入代码。

| 运行顺序 | 强制失配 | 超过 1 秒 | 最慢帧 | 两次工具完成中位数 |
|---|---:|---:|---:|---:|
| [本轮 v3](results/refDesk.json) | 无 | 1 / 16 | 1021 ms | 963 ms |
| [测试库正常](results/a_Desk.json) | 无 | 0 / 16 | 832 ms | 824 ms |
| [候选末位失配](results/late_Desk.json) | 6 次 | 1 / 16 | 1161 ms | 1061 ms |
| [首个已采样位置后失配](results/early_Desk.json) | 8 次 | 2 / 16 | 1381 ms | 1324 ms |
| [恢复正常](results/end_Desk.json) | 无 | 0 / 16 | 816 ms | 803 ms |

[核验记录](results/verify.log)中 14 次强制失配均触发回退。四轮测试库的事件、输入次序和 KV 长度都与本轮 v3 一致。失配重算的时间成本足以让部分帧超过 1 秒。[修复前的旧实现](results/reject_Desk.json)在失配后把两次 `click_button` 改成了 `click_me`，已排除。

放宽跨调用限制时，F127 最后一次点击的横坐标从 660 变成 [679](results/tCount.json)、[673](results/x_Count.json) 或 [664](results/y_Count.json)。[另一版](results/hold_Count.json)保持了回执顺序与坐标，后续文字仍改变。重复空白合并实验在 [F051](results/w3_GridText.json) 漏掉整句译文。正式版均未采用这些尝试。

## 复验、构建与回退

在 Windows PowerShell 的项目根目录核验存档，不需要模型或网络。不要使用 Python 的 `-O`，它会禁用断言。

```powershell
Set-Location D:\llama-omni-models
python -B perf-lab/duplex/verify.py
python -B perf-lab/duplex/compare.py perf-lab/duplex/results/v4_Native.json
```

本机已具备 [v3 构建产物](../stream/README.md)以及原 CMake 构建目录。重建 v4 使用以下命令。切换版本前需结束活动会话，停止空闲的单实例后端。端口和上下文不变时可沿用正在运行的网关。

```powershell
wsl -d Ubuntu --exec python3 /mnt/d/llama-omni-models/perf-lab/duplex/build.py
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/pruned-lt05/stop_realtime.sh
wsl -d Ubuntu --exec env PRUNED_RT_VERSION=4 bash /mnt/d/llama-omni-models/pruned-lt05/run_realtime.sh
```

在另一个 PowerShell 窗口复测。仅带 `--run` 的回放会连接服务，遇到活动会话或已有网关客户端会退出。各命令在标准输出写入本次结果。按下面的顺序可重复正式版两轮长提示之间的会话切换。F 系列需要本机已有的 `outputs/full` 素材，路径见 [cases.py](cases.py)。

```powershell
Set-Location D:\llama-omni-models
python -B perf-lab/stream/check.py --run --expect-pipeline --seconds 7
python -B perf-lab/stream/check.py --run --expect-pipeline --desktop --cycle --seconds 30 --silent 3 --repeat 7 --no-reply
python -B perf-lab/duplex/cases.py F051 --run --expect-pipeline --text
python -B perf-lab/duplex/cases.py F127 --run --expect-pipeline --hold-like perf-lab/duplex/results/refCount.json
python -B perf-lab/duplex/cases.py F051 --run --expect-pipeline
python -B perf-lab/stream/check.py --run --expect-pipeline --text --seconds 8
python -B perf-lab/duplex/cases.py F048 --run --expect-pipeline --text
python -B perf-lab/duplex/cases.py F127 --run --expect-pipeline --text --seconds 9
python -B perf-lab/stream/check.py --run --expect-pipeline --desktop --cycle --seconds 16 --silent 3 --repeat 7
python -B perf-lab/stream/check.py --run --expect-pipeline --desktop --cycle --seconds 30 --silent 3 --repeat 7 --no-reply
python -B perf-lab/stream/check.py --run --expect-pipeline --desktop --cycle --seconds 16 --silent 3 --repeat 7 --no-reply --native-schedule
```

回退至 v3 时，关闭活动会话后运行以下命令。环境变量仅影响本次启动。

```powershell
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/pruned-lt05/stop_realtime.sh
wsl -d Ubuntu --exec env PRUNED_RT_VERSION=3 bash /mnt/d/llama-omni-models/pruned-lt05/run_realtime.sh
```
