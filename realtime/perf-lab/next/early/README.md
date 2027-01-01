# 下一帧预填充可用窗口

从项目根目录运行以下命令。脚本使用 Python 标准库，仅读取已有日志和可选的 Nsight 数据库。不会访问运行中的服务或 GPU。

```powershell
python -B perf-lab/next/early/windows.py
wsl -d Ubuntu --exec bash -lc 'cd /mnt/d/llama-omni-models/perf-lab/next/early && python3 -B windows.py --sqlite ~/minicpm55/perf-nsys/duplexCurrent.sqlite --csv windows.csv > summary.txt'
```

第一条命令可独立运行。第二条命令增加 GPU 核时间分析，并重建逐帧明细及摘要。只适用于与 `live26/results/cuda/calls.csv` 对应的已完成快照。

## 读数

- 每个数据集取 short、green、text、desk 四个会话。共 40 帧，其中 36 次同会话切换。按帧序、编码索引、预填充 token 数、KV 位置及各阶段时长校验日志。普通运行与 Nsight 运行分开统计。
- 可用窗口取上一单元非语音解码结束与本单元编码完成的时间差，下限为零，上限为网关记录的提前提交时间。日志粒度 1 ms。编码日志先于入队，计算结果偏乐观。只有 JSON 的 reaction、stream、duplex 样本单列提前提交次数，不能证明编码已完成。
- 普通运行仅有 4 个可用窗口。即使整段预填充可以免费重叠，这 4 个窗口内最多覆盖约 480 ms。该估算忽略上下文依赖和资源竞争，不能作为端到端提速。预填充日志中的 rest 还包含其他开销，窗口内总计仅 0.8 ms。事件准备发生于计时前，未计入 rest。
- 通过运行时调用与 CUDA 核的进程及 correlation ID 匹配，逐帧核对 kernel 数。取各次预填充中第一个 ssm_conv 和 gated_delta_net 之前的 GPU 核时长之和，包含部分已依赖前态的操作。首个 GDN 之前的中位值为 0.566 ms。测得的 5 个可用窗口中，这部分核时间共 2.30 ms。该统计不包括 CPU 调度、空闲时间和拷贝。
- `extra_ns_positions` 等于非语音位置增量减采样步数。值为 3 时检查上一单元末四个前向是否均为单 token，且本单元编码已就绪。两个符合条件的 text 样本从末四个前向开始至下一次预填充间隔为 91.76 和 96.49 ms。这个间隔包含调度等开销，合批后的净收益需实测。

## 因果边界

该模型首层即使用卷积与 GDN 递归状态。同一会话的下帧可以提前编码，也可以先做输入归一化和独立投影。整层前向需要上一帧的最终状态。将已确定的预算收尾 token 按原顺序与下帧合批可以避免多次单 token 前向。需要保留历史、位置、协议、工具结果顺序和中断语义，并复测量化批形状变化是否影响输出。
