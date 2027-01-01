# 剪枝版 26 层和 v4 全双工性能剖析

2027-01-01，Ryzen 9 9900X、RTX 4060 Ti 16 GiB，Windows 网关 8066，WSL Ubuntu 后端 19095。D 盘剪枝权重 7038 专家，32768 上下文，批量 1024、微批 512、CPU 10 线程。未开启专家路由记录，未启用独立 ASR，模型没有加载 TTS 或 token2wav。每秒发送一张 JPEG 和 1 秒 16 kHz 单声道音频，独立生产线程不等提交。关闭音频输出。只接收工具事件，不执行操作，也不给模型回填工具结果。

## 开始时的进程与配置

开始时 19095 在运行 `build/bin/llama-omni-server -ngl 26`，映射常规 `build/bin/libomni.so`、OpenMP CPU 库和普通 CUDA 库。这个进程已经热加载。当前 [v4](../duplex/README.md) 由 [run_realtime.sh](../../pruned-lt05/run_realtime.sh) 启动，`-ngl 41 -ncmoe 16 --no-op-offload`，GPU 主干、前 16 层 CPU 路由专家、持久线程池、流水线和协议核验。两者有多处变化，整机对比不能单独归功于某一个算子。

## 26 层慢在 CPU 子图

| 热会话 | 首帧提交 | 第 2 帧提交 | 开始输入到工具完成 |
|---|---:|---:|---:|
| [无探针](results/clean1.json) | 2.344 s | 9.558 s | 9.998 s |
| [带线程采样](results/scoped.json) | 2.411 s | 9.826 s | 10.262 s |
| [跟踪缓冲不足，保留客户端时间](results/scoped2.json) | 2.417 s | 9.682 s | 10.068 s |
| [完整跟踪](results/scoped3.json) | 2.340 s | 9.636 s | 10.084 s |

当前前台进程已运行，无法追溯启动前的 CUDA 跟踪。使用 WSL [tracefs 函数计时](scopes.py)，独立实例限定本机唯一的 llama-omni-serv，采后已移除。首次按命名空间 PID 筛选没有记录，下一次缓冲区溢出，均未用于函数计时。放大缓冲后完整保留 81156 条 [入口与退出事件](results/trace263.txt)。下述单步均指一次单 token 的 `llama_decode` 主机函数，不是对用户输出的 token/s。

- 四个音视频单元中 67 个单步平均 185.63 ms。每步 13 个 CPU 子图累计 166.35 ms，占 89.61%。第 2 帧单独就有 41 个单步，CPU 子图耗时 6812 ms，后端总耗时 8318 ms。客户端从该帧发出到收到提交为 9636 ms，还包含上一帧的排队。
- 四帧后端合计 14.81 s，编码跨度约 0.145 s，预填充 1.882 s，文字输出槽 4.516 s，非语音槽 8.256 s。预填充平均每次请求 H2D 3102 MiB，异步复制 API 主机时间约 326 ms。这里统计的是调用参数，不能当作实际显存读带宽。
- [另轮线程采样](results/stock_sched.csv)的 27.9 秒窗口含初始化和空闲。主动切换最多的 10 个线程合计主动切换 668442 次、内核态 14.11 个 CPU 秒、等待运行队列 85.7 ms。结合[此前的同配置 Nsight 对照](../nsight/REPORT.md)，支持 OpenMP 同步等待是首要嫌疑。当前采样无法逐帧分解锁等待，也没有把所有 CPU 图时间都算成同步。
- [逐帧](results/stock_frames.csv)、[逐步](results/stock_steps.csv)和[汇总](results/stock.txt)。函数统计仅取完整轮。

## v4 的 CPU 与 GPU

在 v4 冷加载后启动 Nsight Systems 2025.6.3 采集，使用 CUDA 节点跟踪和 [NVTX 标记](../nsight/marks.cpp)，关闭 CPU IP 采样和系统上下文切换跟踪。四个会话共 40 帧，按 LLM 线程第一批 81 token 的多模态 embedding 起算，排除 37 次初始化前向。290 次前向均关联到 GPU 内核。[调用统计](results/cuda/groups.csv)的各列是均值，单位 ms。

| 每次前向 | 次数 | 主机函数 | CPU 子图 | GPU 活动并集 | 从函数开始到主机和关联设备工作均完成 |
|---|---:|---:|---:|---:|---:|
| 84 token 预填充 | 29 | 181.93 | 109.03 | 113.83 | 240.77 |
| 单 token 解码 | 203 | 20.29 | 5.93 | 17.49 | 33.21 |

CPU、GPU、API、函数和同步存在包含关系，不能横向求和。GPU 并集包含内核、复制与 memset，最后一列考虑了主机返回后的异步尾部。没有测 DRAM 峰值或 SM 占用率。

- [设备时间线交集](results/cuda/overlap.txt)表明 LLM 预填充内核并集 4349.8 ms，解码内核并集 4719.8 ms，交集 0 ms。含复制也为 0。6 帧主机提前进入解码函数，并不等于设备已经并行。CPU 图总计 6152.4 ms，与这些 LLM GPU 活动重叠仅 4.93 ms。这里不含音视频编码器，下一帧预编码仍可和解码重叠。
- [运行时 API](results/cuda/runtime.csv)中每次单 token 前向平均有 40 次 `cudaStreamSynchronize`，函数内共约 9.55 ms，内含等待 GPU 计算或传输的时间。不能把这段时间都算成可消除的开销。
- [单 token 内核](results/cuda/kernels.csv)累计 17.08 ms。除词表外的 `mul_mat_vec_q` 约 6.28 ms，词表投影 2.58 ms，`cpm_top8` 约 2.26 ms，取行 1.01 ms，RMSNorm 0.80 ms，量化 0.76 ms。每次有约 1563 个节点，其中许多由 CUDA Graph 重放。优先检查普通量化投影与跨设备同步。
- 84 token 预填充中，GPU 内核累计 111.62 ms，`minicpm_mmq` 约 40.46 ms，`mul_mat_q` 约 21.79 ms，`gated_delta_net_cuda` 约 20.39 ms。CPU 和 GPU 子图几乎不重叠，前 16 层的 CPU 专家也在关键路径上。

## 正常 v4 复测与瓶颈验证

关闭 Nsight 和 NVTX 标记后重新加载 D 盘权重，冷初始化 83.97 s。以下是普通运行时[逐帧计时](results/normal_stages.csv)，单位 ms，从 0 开始编号。AV 取音视频并行区间墙钟，文字槽包含 listen 和控制标记，非语音槽含工具及内部生成。分段来自主机日志，预填充异步尾部可能计入下一段。客户端提交包含积压，下一帧提前编码也可与上一帧解码重叠，各列不能简单相加。

| 样本 | AV | 预填充 | 文字槽 | 非语音槽 | 提交 | 非语音步数 |
|---|---:|---:|---:|---:|---:|---:|
| Desktop 普通等待帧，11 帧中位数 | 80.6 | 175.4 | 85.7 | 17.0 | 370.8 | 1 |
| Desktop 第 4 帧，卡片调用 | 79.2 | 176.7 | 205.4 | 392.6 | 882.4 | 23 |
| 绿屏测试第 3 帧，指令结束 | 78.5 | 176.2 | 291.7 | 603.1 | 1149.1 | 25 |
| 绿屏测试第 7 帧，首次变绿 | 79.4 | 172.3 | 85.1 | 358.7 | 704.2 | 23 |
| 短提示第 1 帧，坐标调用 | 78.0 | 168.4 | 257.8 | 618.8 | 1140.9 | 29 |
| 纯文字第 0 帧 | 76.3 | 146.6 | 69.7 | 1163.6 | 1475.9 | 45 |
| 纯文字第 1 帧 | 63.7 | 177.9 | 238.9 | 662.0 | 1547.2 | 25 |

普通等待帧取 84 token、文字槽位置增量 3、非语音 1 步且未提前排队的帧。16 帧 Desktop 回放起始 KV 5323，7 个工具，提交中位数 372.65 ms，最慢 882.4 ms，2 次卡片调用完成分别 881.79、819.13 ms。切换多次会话前后短提示的输入起点至调用完成分别为 2.1446、2.1557 s，均为 `click(158,850)`。当前 v4 未复现原 26 层热会话的严重降速。

四组默认配置在 [Nsight 采集期间](results/ns_stages.csv)与正常运行的输出事件、每帧 KV 长度、请求次序一致。计时存在波动。采集时绿屏指令结束帧提交 1385.6 ms，正常为 1149.1 ms。Nsight 用来拆分耗时，用户延迟取关闭采集的实测。完整[验证输出](results/phases.txt)可离线重算。

### 只改单次请求的非语音预算

1. [纯文字默认设置](results/run_text.json)前两帧刚好达到 45、25 步上限，收到的 15、8 个内部文字片段均为空白。第 2 帧虽已降至 9 步，但排队约 545 ms，提交仍要 999 ms。[改为 1、1 步](results/cap_text.json)后最慢帧从 1547 降至 574 ms，超时从 2/8 降至 0/8。两次译文均为“点击按钮。”，由第 1 帧发出至首个文字事件从 884 降至 478 ms。
2. [绿屏卡片默认设置](results/run_green.json)用相同的[测试素材](../reaction/README.md)试次 1。[仅将说话时的非语音预算从 25 缩为 4](results/cap_green.json)，聆听时保留 45 步。指令结束帧提交从 1149 降到 719 ms，但第 3 至 6 帧连续用满 4 步，绿帧非语音从 23 增至 37 步。首绿帧到工具开始从 374 增至 732 ms，完整调用从 704 增至 1209 ms。两次都没有抢跑，均为 `card_event(action_id=press_button)`。卡片验证不代表像素定位成功。

两项诊断各一组，改变了内部事件和 KV。**没有把预算调整应用到 Desktop 或日常后端。** 建议优先针对纯文字的重复空白与多步解码做正确性验证，带工具场景保留完整的跨帧语义。再优化主干量化投影和分层 CPU/GPU 的交接，按超时帧和完整调用延迟验收。

## 复验

在 WSL Ubuntu 中进入 `/mnt/d/llama-omni-models/perf-lab/live26`。以下为离线分析，原始 CUDA 时间线位于 `~/minicpm55/perf-nsys/duplexCurrent.nsys-rep` 和同名 SQLite 文件。

```bash
python3 -B stock.py
python3 -B phases.py
python3 -B gpu.py ~/minicpm55/perf-nsys/duplexCurrent.sqlite --out results/cuda --anchors 81
python3 -B framegpu.py
python3 -B overlap.py ~/minicpm55/perf-nsys/duplexCurrent.sqlite
```

Windows PowerShell 在项目根目录执行以下在线回放，已有会话时会退出。仅最后两行是预算实验。脚本会向标准输出写完整测试事件。

```powershell
python -B perf-lab/live26/replay.py short --run --pipeline
python -B perf-lab/live26/replay.py green --run --pipeline
python -B perf-lab/live26/replay.py text --run --pipeline
python -B perf-lab/live26/replay.py desk --run --pipeline
python -B perf-lab/live26/replay.py text --run --pipeline --limit 1
python -B perf-lab/live26/replay.py green --run --pipeline --limit 4
```
