# MiniCPM-o 5.5 剪枝版 GPU 指令核查

用 [离线脚本](check_sass.py) 将已有 `~/minicpm55/perf-nsys/v2nsight.sqlite` 的 NVTX 前向范围、同线程 CUDA API、相关 ID 和内核符号配对，包含 CUDA Graph 重放与异步完成。只选有 81 token 音视频输入的三个线程，排除初始化。用 CUDA 12.8 的 cuobjdump 检查当前部署库对应符号的 SM89 汇编，同时核对两个专家目标文件。详见[按调用平均的统计、库哈希及指令](evidence.txt)。

该跟踪来自 [v2 中间版](../V2.md)，CUTLASS 掩码 45，未启用动态专家记录。检查时 19095 进程映射 `perf-cutlass/libggml-cuda.so.0`，运行值为 CUTLASS 109、MMQ 16、CPU 专家层 19、TOPK 1。时间属于中间版。静态汇编说明同名内核具备哪些指令，不能推断 Tensor Core 占用率或实际发射指令条数。

| 负载 | 前向次数 | GPU 内核时间之和 | 21 层 GPU 路由专家投影 | 其他主要 GPU 计算 | CPU 子图 |
|---|---:|---:|---|---|---:|
| 音视频 81 token | 6 | 93.48 ms | 34.32 ms（36.7%）IMMA | 主干 IMMA 18.69 ms，GDN 15.80 ms | 131.18 ms |
| 单 token | 126 | 18.76 ms | 2.51 ms（13.4%）DP4A | 其余量化向量乘 7.46 ms，词表 3.07 ms，均为 DP4A | 7.16 ms |
| 合批 3 token | 9 | 25.46 ms | 5.07 ms（19.9%）DP4A | 其余量化向量乘 8.85 ms，词表 3.00 ms，均为 DP4A | 13.85 ms |

占比的分母是该行 GPU 内核耗时和。CPU 与 GPU 可重叠。独立 ASR、TTS、编码和端到端网关延迟不在统计中。每步的 CPU 子图包含前 19 层的 CPU 专家工作。投影之外的路由、量化与加权归约单独计入 GPU 总和。

- 81 token 的 63 次 `minicpm_mmq` 均为宽度 16。Q4_K 的 42 次 gate/up 和 10 次 down 使用 `IMMA.16832.S8.S8`，Q6_K 的 11 次 down 使用 `IMMA.16816.S8.S8`。这部分已经用到整数 Tensor Core。
- 单 token 的 21 次融合 gate/up 和 21 次 down 使用 `cpm_top8`。3 token 合批的 gate/up 同样使用它，down 回退到 `mul_mat_vec_q_moe`。两种内核的点积都是 `IDP.4A.S8.S8`。
- 单 token 的非专家量化计算中，gridX=8192 的 26 次 Q4_K 和 14 次 Q6_K 合计 3.55 ms。gridX=248168 的 Q6_K 词表投影每步一次。单独加速小批量专家覆盖不了上述 6.62 ms。
- 单 token 每步出现 40 次 `minicpm_topk8`，3 token 出现 16 次，81 token 没有出现。后两种负载分别还有 24 和 40 次独立 argsort。

在 WSL 执行 `python3 /mnt/d/llama-omni-models/perf-lab/profile3/check_sass.py` 可重算。脚本以只读模式打开 SQLite，无需运行推理或重启服务。
