# MiniCPM-o 5.5 全双工交接试验 v9

本机完整 Q4_K_M，单张 RTX 4060 Ti 16 GiB 与 9900X，WSL Ubuntu。对照是 v8。原 v7 和 v8 启动脚本保持独立。没有改剪枝 GGUF，也没有用这组数据评估剪枝版。当前实验入口默认模式 5，常用入口保持 v7。D 盘入口做了脚本和模型路径检查，实际性能回放用内存盘副本。

## 负载与计时

通过 Windows 8066 网关向 19095 发送音频和图像，每秒一个单元。全双工模型继续运行 spoken 和 non-spoken 两阶段，即使关闭声音输出也需要生成协议控制符。单 token 的 29 次 CPU 专家交接集中在连续采样。工具协议中还有多 token 分组核验，不能按单步加速比例外推。Desktop 46 帧中 40 帧无工具回调，主要时间花在编码、预填充和短控制段。

内存盘只用于缩短加载，权重为此前核验过的同一份完整模型。模型使用 32768 上下文、41 层 GPU 放置、29 层路由专家走 CPU 和动态热槽、10 线程。保持 H6_MIN=2、H7_PACK=0、H8_CPU=1、OMNI_RT8_FLAGS=3。按 token 记录路由的 CSV 关闭，热槽更新开启。没有启用独立 ASR、TTS 或 token2wav。没有修改采样预算、提示词、每秒帧数或驱动设置。工具仅收集事件，没有执行真实桌面操作。本轮没有跑 128 题正式评测。

- 解码计时取后端每帧两个解码段之和，排除初始化、编码和预填充。文字首段包含 48 个内部 token 和 45 步，含控制符。速率为 48000 除以该段毫秒数。
- 提交和工具延迟从对应帧实际发出算起，含排队，工具先于提交到达也单独计时。短指令第二帧完成工具调用，从第一帧起另有约一秒输入间隔。
- 五个会话依次为 Desktop 16 帧、变绿测试 12 帧、Desktop 30 帧、短指令 4 帧和文字 8 帧。Desktop 起始约 5300 token，短指令首单元结束约 443。冷启动和会话初始化单列，不计入每帧时间。
- 交叉试验每组保持同一进程，先预热一次并排除，之后逐会话原子切换模式。核对调用参数、配置、事件顺序、KV、完整输出和结束状态。重复数有限，观察值仅代表这些输入。

## 各实现

| 模式 | 单步路径 |
| --- | --- |
| 0 | 原有的异步传输，三次下载和一次结果上传 |
| 1 | 一次打包内核将 8192、32、32 字节写至锁页暂存区，等待后在 CPU 散开 |
| 2 | 将后续 CUDA 图前 7 个共享专家节点提前提交，第 8 个 ADD 仍等待 CPU 结果 |
| 4 | 直接将锁页内存的 cudaMemcpyAsync 捕获到计算图 |
| 6 | 4 加共享专家提前执行 |
| 5 | 在计算图头尾放置读写锁页内存的 CUDA 内核，其他合格的下载走 1 |
| D | 5 加 CPU 单线程独立完成一个专家，交叉表里记为 13 |

[调度器](runtime/scheduler.py) 在相邻拆分、连续布局、大小、设备、主机锁页类型等条件通过后才构建计划。[图内核](graph/mapped.inc) 对合格的 CUDA_Host 指针获取映射别名。[图缓存](graph/inject.py) 将传输地址与执行方式混入原缓存键，并在复用前逐项核对。结果上传、计算和下一层下载在同一流上顺序执行，CPU 读取之前仍等流完成。未进入计划的层继续执行常规上传或单独的[合并回传](mapped/pull.cu)。设备与主机间仍有实际数据流量。

[CPU](cpu/single.h) 在 10 线程池中由 8 个工作线程各自算完一名专家，两名线程等待聚合。中间值保存在栈上。若输入或路由与输出复用内存，先等待所有线程读完输入。保留聚合及图完成同步。另测了两种动态分块，均未显示稳定的冷权重优势。


## Nsight 对照

采集短指令与文字会话，排除初始化后，两侧都保留 92 个单 token 步和 2668 段 CPU 专家图。带追踪的时间只用于定位。下表按单 token 计算平均值。

| 项目 | [v8](profile/handV9a/summary.csv) | [v9 模式 5](profile/handV9b/summary.csv) |
| --- | ---: | ---: |
| CPU 专家图 ms | 9.12 | 9.08 |
| 显式 D2H 次数 | 87 | 0 |
| 显式 H2D 专家结果次数 | 29 | 2 |
| H2D 其他次数 | 5 | 5 |
| 双向 memcpy API ms | 1.62 | 0.14 |
| 交接空闲 ms | 2.19 | 1.88 |
| CUDA 图提交期间空闲 ms | 3.24 | 3.42 |
| 主机函数 ms | 20.71 | 20.73 |

交接空闲是该进程内观测到的 GPU 工作与 CPU 图之外的空隙。API、CPU、GPU 时间有重叠。原始两方向显式复制引擎约 0.23 ms。候选用 [27 次读和 27 次写、另 2 次打包](profile/handV9b/mapped.csv)，这三类内核累计约 0.129 ms，仍保留流同步。采集期间首段 48 个内部 token 的实际跨度为 [1131.69](profile/handV9a/runs.csv) 和 [1110.66](profile/handV9b/runs.csv) 毫秒，不能把主机函数耗时的倒数直接当作吞吐。两组追踪的输出、KV 与严格参考相同。

## 无追踪回放

| 同进程热会话中位数 | 原路径 | 模式 5 | 模式 5 加 CPU 独立专家 |
| --- | ---: | ---: | ---: |
| 文字 48 个内部 token ms | 1070.35 | 994.75 | 未测 |
| 内部 tok/s | 44.85 | 48.25 | 未测 |
| 文字首帧提交 ms | 1359.25 | 1281.70 | 未测 |
| 短指令第二帧至工具 ms | 807.68 | 776.64 | 777.73 |
| 短指令四帧解码合计 ms | 983.30 | 987.60 | 1011.30 |

[交叉汇总](results/crossover.csv) 中 direct1 按 05505005 测文字，xshort2 按 0D55D0D0550D 测短指令，每种各 4 次。文字的四对均提速，耗时中位数下降 7.06%。短指令调用提前，四帧总解码略增。另一组初筛 xtext1 每种 2 次，单独打包、提前提交共享专家、图内普通拷贝、二者联用都没超过同批基线。CPU [微测](cpu/summary.csv) 中两轮冷权重第 0 层 Q6_K 与第 5 层 Q4_K 的中位耗时分别下降 2.28% 和 2.39%，包含输入复用、掩码与多 token 回退的逐位比对通过。实际短指令无额外收益，保持默认关闭。

| 五会话依次回放 | v8 base1 | 单独合并回传 pull1 | v9 directfull |
| --- | ---: | ---: | ---: |
| 70 帧解码总计 ms | 12040.5 | 11923.5 | 11789.2 |
| 提交超过一秒的帧数 | 3 | 1 | 1 |
| Desktop 46 帧提交 P50 ms | 344.0 | 349.2 | 350.6 |
| Desktop 提交 P95 ms | 793.1 | 827.4 | 793.0 |
| Desktop 6 次工具事件 P50 ms | 791.32 | 816.54 | 790.45 |
| 绿屏变色至调用 ms | 633.75 | 660.14 | 683.85 |
| 文字首帧提交 ms | 1434.1 | 1270.1 | 1229.3 |
| 整卡最小空闲 MiB | 1418 | 1469 | 1540 |

各组一轮。直接读写版总解码耗时降 2.09%，Desktop 46 帧总解码从 6766.4 升到 6839.2 毫秒，绿屏仅一次。文字首帧仍超过一秒。单次结果可能受 GPU 时钟、CPU 排程和队列状态影响。早期 graph1 只跑完第一会话，第二会话前 GPU 忙碌检查中止，未混入五会话统计。

[分帧计时](results/frames.csv) · [按负载汇总](results/compare.csv) · [解码](results/decode.csv) · [校验](results/validation.csv) · [工具时间线](results/tools.csv)

## 长提示交叉验证

[xdesk1 汇总](results/xdesk1_summary.csv) · [逐帧记录](results/xdesk1_frames.csv)

同一进程预热一次后按 0、5、5、0 的顺序重新建会话。每会话 16 帧，逐帧计时，每种共 32 帧和 4 个工具事件。两边的提交时间均低于 1 秒。

| 指标 | 原路径 | 模式 5 |
| --- | ---: | ---: |
| 提交 P50 ms | 341.0 | 322.1 |
| 提交 P95 ms | 797.4 | 794.7 |
| 最大提交 ms | 853.7 | 799.3 |
| 预填充 P50 ms | 204.7 | 202.45 |
| 解码 P50 ms | 74.25 | 65.2 |
| 32 帧解码总计 ms | 4603.1 | 4450.5 |
| 工具事件 P50 ms | 771.56 | 788.62 |

长提示解码总耗时下降 3.32%，但五会话混合回放的 Desktop 子集没有复现这一优势。工具事件仅有 4 对，原路径两次会话的工具中位数分别为 732 和 825 毫秒，组内差异超过组间差异。保留可选的连续解码方案，暂不替换常用入口。下一步优先检查长提示触发工具时的多个短 token 组，拆开预填充、协议核验、共享专家与路由专家计时。

## 本机复现

已有服务占用 19095 时保持原服务。切换前先确认没有会话和正在连接的客户端，使用对应版本的空闲检查停止脚本。下面是可选的 D 盘完整模型实验入口，默认只开模式 5，不开独立专家。也可在启动前传 H9_MODE=0。日常网关和向量服务入口保持不变。

```powershell
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/perf-lab/handoff-v9/start.sh
```

在另一个 PowerShell 中关闭此实验入口。

```powershell
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/perf-lab/handoff-v9/stop.sh
```

下列命令供 WSL 复现，依赖本机 v6 至 v8 产物、CUDA 12.8、已有内存盘模型和空闲网关。每次使用新标签，避免覆盖历史数据。各轮采用同一份 base1 作为输出参考。交叉脚本先运行一个不纳入统计的预热会话。使用现有结果重新汇总时只需执行 Python 部分。

```bash
cd /mnt/d/llama-omni-models/perf-lab/handoff-v9
bash build.sh
export OMNI_WIRE_TRACE=1 H8_COUNT=1
bash replay.sh repeatbase base
H9_TRACE=1 H9_MODE=5 bash replay.sh repeatdirect trial
bash cross.sh repeattext trial text 05505005
bash cross.sh repeatshort trial short 0D55D0D0550D
bash cross.sh xdeskrepeat trial desk 0550
python3 -B score.py base1 pull1 directfull
python3 -B breakdown.py
python3 -B decode.py base1 pull1 directfull
python3 -B validate.py base1 pull1 directfull
python3 -B summarize.py
python3 -B desktop.py
python3 -B cpu/report.py
```

[构建脚本](build.sh) 仅向 WSL 私有目录 ~/minicpm55/perf-handoff-v9 写入独立构建产物。[库校验值](results/runtime.sha256) 相对此目录。Nsight 原始报告在 ~/minicpm55/perf-nsys/handV9a 和 handV9b 同名前缀文件中。[重算说明](profile/README.md) 适用于两组，模式 5 另用 [direct.py](profile/direct.py) 统计访问主机内存的内核。
