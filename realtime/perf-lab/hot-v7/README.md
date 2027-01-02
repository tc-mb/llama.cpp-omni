# MiniCPM-o 5.5 完整版 v7

这是本机完整版 Q4_K_M 的独立实验入口。依赖已有 v6 构建，要求每层 256 个专家。剪枝版的专家数随层变化，不能加载这里的库。不要把这些库加入全局搜索路径。

**默认开启 Q4_K、Q6_K 新内核，关闭回传合并。** 精确合并可以减少传输量，在这台机器上没有测到稳定的整帧收益。需要降低 D2H 流量时，在启动命令的 --exec 后加入 env H7_PACK=1。使用前先检查工具输出一致性和业务帧延迟。

[逐帧结果](results/frames.csv) · [分阶段中位数](results/breakdown.csv) · [汇总](results/compare.csv) · [输出验证](results/validation.csv) · [诊断读数](results/diag1_events.csv) · [WSL 构建摘要](results/current-sha256.txt)

## 实测口径

2027-01-01 本机通过 8066 的 WebSocket 顺序回放 5 段会话。Desktop 提示约 5300 token，短提示约 440 token。音视频由独立线程按每秒一帧发送，延迟从实际发送该帧算起。所有组关闭语音输出、独立 ASR 与逐 token 专家路由 CSV，开启每帧汇总，不加载 TTS 和 token2wav。客户端校验工具调用只接收事件，不执行点击。时间单位为毫秒。

| 配置 | Desktop 提交中位 | P95 | 最慢 | 预填中位 | 工具回调中位 | 绿屏至调用 | 每帧结果 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| v6 本次基线 base1 | 353.75 | 821.1 | 864.1 | 216.15 | 811.00 | 673.70 | 67.18 |
| v7 CPU，原样回传 raw1 | 325.65 | 784.9 | 823.6 | 213.80 | 782.77 | 652.92 | 67.19 |
| v7 CPU，精确合并 fast1 | 344.75 | 797.2 | 878.5 | 211.90 | 792.24 | 648.71 | 50.68 |

以上三组每组使用同一个完整模型的内存盘副本，取两段 Desktop 回放共 46 帧，工具列共 6 次，绿屏来自另一个 12 帧会话的 1 次触发。Desktop 三组都没有超过一秒的帧。再计入绿屏、短指令和文字输出，三组均有 4/70 帧超过一秒。每组仅一次会话序列，工具调用样本少，时钟和解码时间有波动。

### 从 D 盘使用日常入口

[同路径对照](results/disk_compare.csv) 引用的是 [v6 既有 D 盘记录](../hot-v6/results/compare.csv) 与本轮 v7 默认启动的实测。已核验两组 5 场输入配置、输出内容、事件顺序、KV 长度、工具参数一致。两轮不在同一时间测量，缓存和系统负载会影响结果。D 盘首场初始化含权重加载，不能全归因于内核。

| 版本 | 首场初始化 s | 接下来两场 s | Desktop 提交中位 | P95 | 预填中位 | 工具回调中位 | 变绿至回调 | 全部超过 1 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v6 既有记录 | 155.95 | 11.69 / 11.88 | 335.50 | 813.1 | 215.75 | 802.68 | 717.48 | 4 / 70 |
| v7 本次默认 | 123.60 | 9.79 / 9.61 | 340.65 | 792.0 | 205.55 | 785.39 | 687.90 | 2 / 70 |

两次测试均有 46/46 个 Desktop 帧在 1 秒内提交。v7 这次的 Desktop 中位慢 5.15 毫秒，P95 快 21.1 毫秒。内存盘和 D 盘两次对照的中位数方向不同，不能下结论说所有场景都提速。v7 全程采样最低剩余显存 1478 MiB。第一段 Desktop 的提交中位 326.1 毫秒，第二段 347.7 毫秒。超时帧分别是绿屏任务中的第 3 号帧和文字输出第 0 号帧，实际变绿为第 7 号帧。文字首帧的 1315.3 毫秒中，连续 45 步非语音解码用了 1027.9 毫秒，预填 182.3 毫秒，等待热专家 GPU 流约 0.91 毫秒。

### 回传与单层微测

**回传测量。** fast1 的原始热专家结果每帧约 67.17 MiB，实际提交给 cudaMemcpyAsync 的结果为 50.68 MiB，节省 24.55%。统计不包括其他 PCIe 流量。在单独的 diag1 诊断中使用按行量化初版 CPU，按帧交替关和开，58 帧各 29 帧。预填充回传阶段的 CUDA 事件读数中位从 6.723 降至 5.184 毫秒，合并阶段从空事件间隔 0.051 增至 0.269 毫秒。两组帧内容有差异，传输与 CPU 执行重叠。raw1 和 fast1 的 Desktop 每帧 CPU 同步等待中位约 0.90 和 0.96 毫秒，解码第一阶段中位约 59.65 和 69.55 毫秒。差异不能全部归因于回传。

**CPU 微测。** 以下是 10 线程、84 token、真实完整模型第 0 和第 5 层权重、历史路由直方图重构、混合冷热分工下的单层算子结果。重复读取相同权重，不能直接相加推算整帧。Q4_K 表使用 3 批各 17 次交错中位数，比较已开启按行量化时的 1 和 13 两个设置，Q6_K 另用 3 批各 41 次交错对照。最终版补了全零块保护，并在 5 段实际回放中复验。

| 内核 | 原耗时 μs | 优化后 μs | 降幅 |
|---|---:|---:|---:|
| [Q4_K gate](cpu/packed/summary.csv) | 973 | 772 | 20.6% |
| [Q4_K up](cpu/packed/summary.csv) | 1017 | 762 | 25.1% |
| [Q4_K down](cpu/packed/summary.csv) | 1207 | 1101 | 8.7% |
| [Q6_K down](cpu-alt/summary.csv) | 1973 | 1521 | 22.9% |

## 使用

确认 19095 后端已经停止，保留现有的 8066 网关和 localhost:8000 向量服务。在 PowerShell 启动下面这条命令。日常入口使用 D 盘原始权重，首次会话才加载模型。

~~~powershell
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/perf-lab/hot-v7/start.sh
~~~

结束会话后可在原窗口按 Ctrl+C，或使用空闲检查脚本。

~~~powershell
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/perf-lab/hot-v7/stop.sh
~~~

切回 v6 时先停 v7，再按原来的 [v6 说明](../hot-v6/README.md) 启动。v5、v6、剪枝模型和网关的脚本都没有被替换。

## 实现与边界

- 沿用 v6 动态热表 two.tsv、每帧最多更换 8 个热槽、单 token 跳过混合路径。40 层中 11 层的专家常驻 GPU，前 27 层按热表混合计算，另有 2 层的专家留在 CPU。热表约占 930 MiB。上下文 32768，10 个 CPU 线程，关闭 flash attention，保留双工和音视频流水线。
- [回传布局](runtime/layout.h) 在至少 32 token 的融合图中，仅把从 top-8 第一个位置开始的连续两个及以上热专家合并。[CUDA 内核](gpu/hot_kernel.cu) 在原计算流中复用临时显存，FP32 乘法、加法分开执行。[CPU 归约](runtime/scheduler.inc) 保留剩余冷热结果的次序。未调整门控权重、专家选择或输出精度。
- [CPU 路径](cpu/packed/build.py) 按行并行量化，Q4_K 路径一次重排 Q8_K 临时激活，最多四列共享权重解包。[Q6_K](cpu-alt/q6-vnni.h) 对 512×2048 down 投影使用两列 AVX-512 VNNI，保留浮点累加顺序。全零块显式清理分组和。代码按本机 Zen 5 和 sm_89 编译。
- 设 H7_PACK=0 可关闭回传合并，H7_Q6=0 可关闭新 Q6_K 内核。OMNI_V7_CPU=13 启用按行量化、重排、四列复用，1 只保留按行量化，0 关闭这三项。原始基线请直接用 v6 重跑。H7_PACK=2 会改变累加顺序，启动脚本拒绝该选项。
- [按位检查](check/combined.csv) 用同一库把普通模式的原始 CPU 算法与新版掩码算法对比，包含 1、3、84 token，随机输入混入整行和分块全零值。核对了 36,044,800 个输出，两路逐位一致。[GPU 检查](check/return.csv) 覆盖 256 种掩码，精确模式的 524,288 个 FP32 元素均一致。激进模式有 242,795 个不一致。以上是特定输入的实测。

## 复验

以下命令在 WSL Ubuntu 中运行。重建用到了本机已有的 v6 源文件和运行库、ggml 构建目录以及 CUDA 12.8。先停后端，确认没有其他 GPU 任务。重建会更新本机的 v7 实验库。

~~~bash
cd /mnt/d/llama-omni-models/perf-lab/hot-v7
bash build.sh
bash check/cpu.sh
bash check/return.sh
~~~

回放要求本机已有 8066 网关和 Windows Python，自动启动并空闲停止测试后端。使用新标签避免覆盖先前结果。base 和 trial 使用已校验的内存盘副本，disk 使用 D 盘。重新启动 WSL 后内存盘副本可能不存在。五段会话按顺序运行，工具只记录，不执行系统操作。

~~~bash
bash replay.sh repeat6 base
bash replay.sh repeat7 trial
H7_PACK=1 bash replay.sh repeatpack trial
python3 -B score.py base1 raw1 fast1 diag1 disk1 repeat6 repeat7 repeatpack
python3 -B validate.py base1 raw1 fast1 diag1 disk1 repeat6 repeat7 repeatpack
python3 -B breakdown.py
python3 -B disk_compare.py
~~~

score.py 和 validate.py 相对本目录 base1 检查，重新生成 results 下的汇总表。诊断使用 H7_PACK=1 H7_PROFILE=1 H7_SWEEP=1 和 trial 入口，每帧交替开关回传合并。用 python3 -B diagnose.py diag1 查看本次诊断。CUDA 事件仅覆盖音视频预填充，单帧字节数包含尾段。H2D 列记录热槽换入，不能当作全部 PCIe 流量。
