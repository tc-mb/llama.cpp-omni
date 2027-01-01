# MiniCPM-o 5.5 剪枝版算子与调度实验

适用于本机 Ubuntu 中的 `~/minicpm55/partial` 和同版本 `build`，目标为 SM89 与 Ryzen 9 9900X。所有脚本只读取原工程和原编译对象，生成的覆盖库位于 `~/minicpm55/perf-kernels`。原始 GGUF 及 `libllama.so.0` 不变。代码由 AI 辅助编写，供本机测试。

## 三个独立开关

| 构建脚本 | 在 LD_LIBRARY_PATH 前置的目录 | 开关 | 作用 |
|---|---|---|---|
| `build.py` | `~/minicpm55/perf-kernels` | `GGML_CUDA_MINICPM_MMQ=16` | CUDA 分组矩阵乘，另可用 8、32 |
| `build_cpu.py` | `~/minicpm55/perf-kernels/cpu` | `GGML_CPU_MINICPM_VNNI=1` | 原 OpenMP 线程模型下的 CPU VNNI 算子 |
| `build_sched.py` | `~/minicpm55/perf-kernels/sched` | `GGML_MINICPM_HOST_MOE=1` | 仅让 CPU 常驻专家在 CPU 计算，其他算子仍可卸载 |

所有开关默认关闭。主运行时的 `../build_pool.py` 也包含同一份 VNNI 实现，应优先加载其 `~/minicpm55/perf-pool/libggml-cpu.so.0`。若将这里的独立 `cpu` 路径放在前面，将重新使用 OpenMP。调度开关在进程首次遇到匹配算子时读取。比较调度策略时保留原始 `GGML_OP_OFFLOAD_MIN_BATCH=32`，若设置为 513，最多 512 token 的全部算子都会受到更宽泛的阈值限制。

CUDA 实现按每个专家实际收到的 token 范围划分工作。若排序后的前缀为 `bounds[e]`，宽度为 W，给专家 e 分配的第一个块为 `e + floor(bounds[e] / W)`。相邻两个起点的差足以覆盖该专家全部 token，最多多分配一个空块。每个 warp 通过两次 ballot 找到对应的专家。该实现复用 GGML 的 Q4_K/Q6_K 解包、Tensor Core 点积及输出重排，保留原路由，不引入 CPU 回读。仅匹配 128–256 个候选专家、top-8、2048↔512、9–512 token 的 SM89 运算。单 token 解码沿用原 MMVQ。

CPU 版本针对同样形状下的 Q4_K 权重和 F32 输入，将 Q8_K 激活两列配对，共用权重解包。AVX512-VNNI 的两半整数累加先合并，再沿用原 8 路 FP32 求和顺序。Q6_K、其他形状及不支持的 CPU 保留原路径。

## 复现方法

先核对 `/live`、GPU 及 CPU 负载，选择没有活跃用户和其他模型测试的时间运行。以下为 WSL Bash 命令，运行在子 shell 内，环境变量只影响测试进程。无需启动网关或加载完整模型。

```bash
(
set -eu
cd ~/minicpm55
k=/mnt/d/llama-omni-models/perf-lab/kernels
model=/mnt/d/llama-omni-models/pruned-lt05/MiniCPM-o-5_5-Q4_K_M-pruned-lt05-7038.gguf
python3 "$k/build.py"
python3 "$k/build_cpu.py"
python3 "$k/build_sched.py"
export LD_LIBRARY_PATH="$PWD/perf-kernels:$PWD/perf-kernels/cpu:$PWD/build/bin:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
ldd -r perf-kernels/moe_check
ldd -r perf-kernels/cpu/cpu_check
perf-kernels/moe_check "$model" list
perf-kernels/moe_check "$model" full > perf-kernels/gpu-check.csv
perf-kernels/cpu/cpu_check "$model" full > perf-kernels/cpu/cpu-check.csv
)
```

CUDA 运行时应出现 Q4_K 和 Q6_K 各三个宽度的 `minicpm_mmq` 日志。CPU 运行前检查 `ldd` 确认加载 `perf-kernels/cpu` 下的库，`objdump -d perf-kernels/cpu/ggml-cpu.c.o | grep vpdpwssd` 可验证编译出来的指令。未启用覆盖库时，同一程序会跑原路径，无法说明候选算子的正确性。

## 实测结果

从剪枝 GGUF 各取一个代表性张量，逐个加载，合成固定种子的 F32 激活与 top-8 路由。测试不记录动态路由，不涉及语音、视觉、工具或 KV 缓存。宽度 0 走原始代码，GPU 另测 8、16、32，CPU 以 1 标识开启。禁用 CUDA Graph 以在同一进程切换内核。每轮轮换测试顺序，每次同步前连续执行五次算子，计入调度与同步开销。均匀分布取九轮中位数，极端集中分布取三轮中位数。

在 RTX 4060 Ti 与 10 线程 CPU 上，84 token、均匀随机 top-8 的单次耗时如下，单位为微秒。

| 算子 | 原始 | 候选 | 耗时下降 |
|---|---:|---:|---:|
| CUDA Q4_K gate，W=16 | 743.75 | 442.71 | 40.5% |
| CUDA Q4_K down，W=16 | 830.22 | 455.21 | 45.2% |
| CUDA Q6_K down，W=16 | 989.87 | 637.00 | 35.6% |
| CPU Q4_K gate，VNNI | 3050.41 | 2345.28 | 23.1% |
| CPU Q4_K down，VNNI | 3796.95 | 3014.65 | 20.6% |

覆盖 1、8、9、17、31、32、64、84、100、127、256、512 token，并在 84 和 512 token 加测所有 token 都走相同 8 个专家的极端情况。GPU 的 9–512 token 候选共 202,162,176 个输出值，CPU 候选共 37,621,760 个输出值，均与各自基线逐元素相等。详见 `gpu-check.csv` 和 `cpu-check.csv`。两类设备之间未做逐元素等价假设。

收益随路由分布变化。当 84 个 token 全部选中相同的 8 个专家时，CUDA Q4_K gate 的 W=16 耗时从 88.78 上升到 99.80 微秒，512 token 时从 255.14 上升到 386.32 微秒。端到端取舍应以实际音视频链路为准。

## 热门专家的历史分布

可在 Windows 工作区根目录用 `python perf-lab/kernels/route_profile.py <原版测试的 routes 目录>` 重算 `route-summary.json`。读取原版 F000–F099 排名，F100–F127 统计，各批次大小独立计算。仅允许缓存剪枝后仍存的专家。原始槽位中被删除的专家记为未命中，未模拟重新路由。剪枝本身使用过 128 题全量记录，因此这套分析无法证明剪枝版泛化质量。

按 26 层 GPU 放置，CPU 包含第 0–14 层。以这 15 层每层再驻留 GPU 16 个热点计算，单是专家权重就需要 438 MiB。在后 28 题的 4926 个单 token 批次中，覆盖 45.42% 的槽位，每个 token 每层所选 8 个专家同时命中的比例仅 2.43%。增加到每层 32 个需 876 MiB，槽位覆盖率 64.19%，全部命中率 13.41%。单 token 批次也可能包括控制输入。每次只判断 8 个专家是否全部在 GPU 的策略，仍会频繁调用 CPU。

在同一统计区间的 146 个 81-token 批次中，原路由选中过且保留的每层活跃专家数中位数为 99，活跃专家各自收到 token 数的中位数为 3，P90 为 15。该分布支持试验窄分块。它未计入剪枝造成的重新路由，也无法直接推出端到端提速。
