# MiniCPM-o 5.5 剪枝版连续会话 Nsight 实测

2026-12-31 至 2027-01-01，Windows 上的 WSL Ubuntu 24.04，Ryzen 9 9900X，24 个逻辑 CPU，RTX 4060 Ti 16 GiB。Nsight Systems 2025.6.3，WSL libgomp1 14.2.0。

**热会话主要慢在 CPU 图的同步等待。** 在同一进程的第 2、第 3 次会话，单 token 推理里的 13 个 CPU 子图平均多耗 152、151 毫秒。两轮各 51 步，CPU 图累计多耗 7.77、7.68 秒。另一组探针显示，10 线程没有减为单线程，每步却多出约 9906 次主动上下文切换。CPU 线程池的生命周期是第一项应修复的因素。另一个独立瓶颈出现在音视频预填充，每个 81 token 单元上传约 2.93 GiB，其中约 2.57 GiB 来自专家权重。

## 测量范围

- 经 Windows 8066 网关向 19095 发两段语音和图片。简短系统提示与一个工具，初始 KV 407，第一单元后 KV 443。测试仅接收工具调用，没有执行点击。两次跟踪共 5 轮均返回 `click(158,850)`。这项测试未核验真实点击命中，也未覆盖约 5300 token 的完整 Desktop 提示。
- 参数为 26 层 GPU、上下文 32768、批量 1024、微批 512、CPU 10 线程。使用 7038 专家剪枝权重。关闭音频输出，未加载 TTS 或 token2wav。没有开启动态专家路由记录。探针只记函数区间、张量名或传输量，不记录路由索引。
- 第一组 `base26` 使用原始 OpenMP CPU 库和 D 盘权重。第二组 `cpu26` 从 tmpfs 读取相同权重，以本机编译参数重编原 CPU 算子循环，加 NVTX 与进程计数。两组都出现相同降速。切换存储会改变加载时间，各组只在组内比较首轮和后续轮。
- 仅启用 CUDA 和 NVTX 时间线，关闭 CPU IP 采样与系统上下文切换采集。NVTX 标记不额外执行 GPU 同步。统计 CPU 子图时取同一 `llama_decode` 调用线程上的 CPU graph 执行区间并集。CUDA API、GPU 活动与 CPU 调度可能重叠，时间列不能直接相加。工具调用完成事件可能先于后端最后几个内部 token，所以服务端完整 51 步和客户端工具返回时刻的区间不同。

## 第一组跟踪

以下仅统计每轮首次音视频输入后的 51 个 `llama_decode(1)` 调用。排除了下一轮系统提示的起始 token。P95 用最近秩法。

| 指标 | 第一轮 | 第二轮 | 第三轮 |
|---|---:|---:|---:|
| 客户端首单元提交，秒 | 1.133 | 3.002 | 2.782 |
| 从输入到收到调用，秒 | 3.764 | 12.098 | 11.715 |
| 单步函数平均耗时，毫秒 | 41.57 | 196.94 | 191.86 |
| 单步 CPU 图均值，毫秒 | 18.78 | 171.04 | 169.43 |
| 单步 CPU 图 P50，毫秒 | 18.66 | 168.43 | 167.83 |
| 单步 CPU 图 P95，毫秒 | 21.55 | 184.37 | 183.89 |
| 每轮 CPU 图合计，秒 | 0.958 | 8.723 | 8.641 |
| CPU 子图数 / 步 | 13 | 13 | 13 |
| CUDA kernel 数 / 步 | 1188 | 1188 | 1188 |

首轮至第二轮这 51 次函数的总耗时从 2.120 秒增至 10.044 秒，其中 CPU 图增量占 98.0%。第三轮该比值略超 100%，因其余阶段合计有少量抵消。单步 CPU 图每次调用平均耗时如下。

| 子图节点数 | 每步次数 | 第一轮，毫秒 | 第二轮，毫秒 | 第三轮，毫秒 |
|---|---:|---:|---:|---:|
| 53 | 1 | 0.93 | 5.81 | 5.79 |
| 101 | 8 | 1.29 | 11.98 | 11.90 |
| 176 | 3 | 2.27 | 20.97 | 20.67 |
| 47 | 1 | 0.70 | 6.48 | 6.47 |

第 2 轮系统提示末尾的单步 CPU 图仅 19.87 毫秒，转入双工输入后的首个单步已到 176.01 毫秒。不同规模的 CPU 子图同步变慢，GPU kernel 次数保持稳定。诊断优先级应放在 CPU 等待与任务分派。

### 预填充的独立瓶颈

6 个 81 token 音视频单元中，每单元包含 40 个 CPU 子图、280 个 GPU 子图、2558 次 CUDA kernel。下表为中位数。

| 指标 | 每单元 |
|---|---:|
| `llama_decode(81)` 主机函数 | 512.97 ms |
| H2D 数据量 | 2999.67 MiB |
| H2D 中来源为 pageable 内存的数据量 | 2973.81 MiB |
| 按上传张量名识别的专家权重 | 2631.87 MiB |
| H2D 设备传输区间并集 | 251.08 ms |
| CUDA 拷贝 API 时间，含其他方向 | 314.21 ms |
| GPU kernel 区间并集 | 175.33 ms |

在基准的 81 token 单元，专家上传约占全部 H2D 字节的 87.7%。`ggml-backend.cpp` 为 `MUL_MAT_ID` 收集批内专家并按连续编号区间分组上传。固定 CPU 上的专家计算、减少跨设备拆图或缓存常用专家可以直接针对这部分成本。对比需同时看预填充总耗时和上传量，避免把 PCIe 等待换成更长的 CPU 计算。此次采集没有 Windows 显存换页事件，无法用它证明或排除 WDDM 换页。

## 第二组跟踪和独立复现

第一、二轮各 663 个自回归 CPU 子图都请求并实际得到 10 个 OpenMP 线程。每个被观察到的 worker 都可使用 24 个逻辑 CPU。ggml 没有显式持久池。两轮分别由不同的初始化线程和双工线程建立 OpenMP 团队。

| 每个单步的测量值 | 第一轮 | 第二轮 |
|---|---:|---:|
| CPU 图墙钟耗时，毫秒 | 20.95 | 179.57 |
| 进程用户态 CPU 时间，毫秒 | 184.78 | 120.55 |
| 进程内核态 CPU 时间，毫秒 | 0.48 | 200.60 |
| 进程自愿上下文切换次数 | 1.37 | 9907.10 |
| 进程非自愿上下文切换次数 | 0.41 | 0.41 |
| MUL_MAT，毫秒 | 8.67 | 47.85 |
| MUL_MAT_ID，毫秒 | 5.62 | 15.56 |
| ADD，毫秒 | 0.34 | 24.48 |
| RMS_NORM，毫秒 | 0.18 | 9.43 |
| GET_ROWS，毫秒 | 1.52 | 11.20 |

进程计数通过 CPU 图入口与出口的 `getrusage(RUSAGE_SELF)` 差值取得，包含同进程并发线程，多线程 CPU 时间可能超过墙钟时间。算子时间来自主 worker 标记，含原有图内同步，融合算子按首个算子计。第二轮 `/proc` 采样也显示，9 个辅助线程各发生约 4.5 万次调度，而每个线程的运行队列等待总和仅约 5 至 7 毫秒。线程频繁休眠和唤醒比抢不到 CPU 更符合观测。

本机 ggml 在启用 OpenMP 时使用 `#pragma omp barrier`。GCC 文档说明，OpenMP 线程数超过可用 CPU 数时，默认自旋次数会从 300000 降到 100。[GNU libgomp 的 GOMP_SPINCOUNT 说明](https://gcc.gnu.org/onlinedocs/libgomp/GOMP_005fSPINCOUNT.html)

为单独验证线程池影响，`omp_reuse.cpp` 模拟多个长期存活的请求线程，分别调用 10 线程初始化，再在新线程执行 1200 次 OpenMP 屏障。这个实验不加载模型，也不调用 GPU。每个场景各执行一组 4 轮。

| 初始化线程的处理方式 | 第一轮 | 第二轮 | 第三轮 | 第四轮 |
|---|---:|---:|---:|---:|
| 保留 OpenMP 资源，毫秒 | 0.794 | 196.859 | 196.009 | 198.058 |
| 保留时的自愿切换次数 | 0 | 10794 | 10801 | 10772 |
| 初始化后释放 OpenMP 资源，毫秒 | 0.877 | 0.906 | 1.687 | 0.889 |
| 释放后的自愿切换次数 | 0 | 0 | 0 | 0 |

上述对照支持 OpenMP 团队累积造成等待方式改变的解释。采集未直接读取 libgomp 内部限流计数器。主线用原生持久池处理同一个短样本，独立的无跟踪测试 `pool26` 四轮输入至调用用时 3.676、3.426、3.618、4.394 秒，未出现原先约 12 秒的热轮。它和 CPU 屏障实验属于两个不同的验证。

## 优化版复查

第三组 `optimized19` 使用同一批输入和校验后的 tmpfs 权重。启用后端持久线程池、AVX512-VNNI、CUDA 窄分块和 FC 边界合并。参数为 `-ngl 41 -ncmoe 19 --no-op-offload`，CPU 保留前 19 层的路由专家。在这组测试中只使用通用 NVTX 标记和 CUDA 采集，没有加载 OpenMP 逐算子探针。

| 观测项 | 原版 26 层 | 优化版 |
|---|---:|---:|
| 6 次音视频预填充 H2D 中位数 | 2999.67 MiB | 96.92 MiB |
| 其中能通过名称识别的专家权重 | 2631.87 MiB | 0 MiB |
| 81 token 函数耗时中位数 | 512.97 ms | 196.67 ms |
| 每轮首个音视频输入之后的单 token 前向次数 | 51 | 42 |
| 每轮新增 3 token 前向次数 | 0 | 3 |
| 单 token 的 CPU 子图平均耗时，首轮 | 18.78 ms | 7.93 ms |
| 同口径，第二轮 | 171.04 ms | 7.75 ms |
| 同口径，第三轮 | 169.43 ms | 8.95 ms |

每轮内部 token 总数均为 51。优化后三轮输入至调用分别是 2.940、2.899、2.987 秒。普通 NVTX 探针仍有开销，使用体验以无跟踪部署数据为准。这里同时改变了任务分配、算子和前向批次，不能把整组收益归给某一个内核。单 token 平均 CPU 时间的比较也受到批次组成变化的影响。

[优化版每步记录](results/optimized19.csv)、[CPU 子图汇总](results/optimized19.cpu.csv)、[网关记录](../results/fasttrace/sessions.jsonl)。原始报告在 WSL 的 `~/minicpm55/perf-nsys/optimized19.nsys-rep` 与同名 SQLite 文件。

## 文件和复测

- [首组每次 decode 明细](results/base26.csv)、[分图统计](results/base26.cpu.csv)、[网关结果](../results/trace26/sessions.jsonl)
- [第二组每次 decode 明细](results/cpu26.csv)、[分图统计](results/cpu26.cpu.csv)、[算子与线程计数](results/cpu26.cpu.ops.csv)、[网关结果](../results/cpuprobe/sessions.jsonl)
- [WSL 调度采样](results/sched223344.csv)、[独立屏障实验](results/omp_reuse.csv)、[持久池网关结果](../results/pool26/sessions.jsonl)
- 两组完整的 `.nsys-rep`、`.sqlite` 在 WSL 的 `~/minicpm55/perf-nsys/`，文件前缀为 `base26`、`cpu26`。

在 WSL 下运行，先检查服务空闲和显存余量，避免启动第二个模型实例。以下命令仅供已安排的独占测试窗口使用。启动命令显式选择基准库。需要原版逐算子探针时在启动命令额外设置 `OMNI_NSYS_CPU=1`。该库使用原始 OpenMP 路径，不适用于原生持久池或改良调度器。测试改良库仅用普通 NVTX 探针。

```bash
cd /mnt/d/llama-omni-models/perf-lab/nsight
bash trace.sh build
python3 build_cpu_probe.py
PRUNED_POOL=0 PRUNED_HOST_MOE=0 PRUNED_FC=0 PRUNED_MMQ=0 PRUNED_PORT=19095 PRUNED_NGL=26 \
  bash trace.sh launch bash ../../pruned-lt05/run_pruned.sh
```

在另一个 WSL 窗口按需开始采集，执行网关压测后结束并导出。每次使用新的名称。

```bash
cd /mnt/d/llama-omni-models/perf-lab/nsight
name=run_$(date +%s)
bash trace.sh begin "$name"
# 等待 Windows 端运行 python perf-lab/bench.py <新标签> -n 3 并完成
bash trace.sh end
bash trace.sh report "$name"
python3 cpu_report.py "$HOME/minicpm55/perf-nsys/$name.sqlite"
```

`cpu_report.py` 根据本次样本中的 76 token 系统段和 81 token 多模态段划分轮次。其它负载应先检查 `analyze.py` 输出，再根据实际批大小或业务事件划分。
