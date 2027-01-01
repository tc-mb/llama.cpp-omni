# v7 CPU 基础库实验

下文仅描述第一阶段 CPU 库。日常 v7 使用组合版 cpu/packed6，开关为 OMNI_V7_CPU=13 和 H7_Q6=1，见 [v7 入口](../README.md)。

本版从 `~/minicpm55/perf-hot-v6/cpu` 已生成的 C/C++ 源和 VNNI 头文件重建，输出到 `~/minicpm55/perf-hot-v7/cpu`。沿用 v6 的 `hot_v6_cpu_ready()==6` 和 `v6_cold_ids` 协议。只处理原有 Q4_K/Q6_K 权重，不修改量化方式和路由规则。

## 开关

单测第一阶段库时显式传入 `OMNI_V7_CPU=1`。这版初始库的无环境变量默认值仍为 3，后续实测表明应关闭第 2 位。

- 0 使用原来的量化与切分。作为同二进制 v6 算法对照。
- 1 将每个激活行完整分给一个线程进行 Q8_K 转换。原实现让十个线程共同切分每行的两个或八个 256 元素块，部分线程会反复执行空转换。只在行数至少为线程数时切换。GPU 负责的 down 行仍跳过。
- 2 仅为 Q4_K 按输出行做对齐分块并轮换分块所属线程，取消专家内部的动态分块。测试中 gate 和 up 出现退化。
- 3 同时开启两项实验。

## 实测口径

10 线程。使用完整 GGUF 的第 0 层 gate、up、down 与第 5 层 down。输入激活从固定种子产生。[routes.py](routes.py) 取 30 帧 Desktop 记录中间的一个 84-token 批次，使用第 0、5 层的真实专家频数构造一组满足频数的可行 top-8 ID 分配，token 和 rank 的对应关系为合成。按 v6 two.tsv 初始热集分别屏蔽 237 和 254 个槽位。每项配置在同一个进程内交叉轮换，通过未计时的结果逐位校验后计时 21 次。3 个独立进程各自取中位数，再对 3 组取中位数。单位 µs。

| 屏蔽热专家后 | v6 逻辑 | 仅整行量化 | 整行量化与固定分块 |
|---|---:|---:|---:|
| 第 0 层 Q6_K down | 2346.5 | 2215.4 | 2175.1 |
| 第 0 层 Q4_K gate | 1094.7 | 1056.9 | 1146.5 |
| 第 0 层 Q4_K up | 1104.1 | 1059.1 | 1146.1 |
| 第 5 层 Q4_K down | 1432.9 | 1313.0 | 1278.0 |

[汇总](summary.csv)中的 mode 0 表示不屏蔽任何专家，mode 2 为屏蔽热集。第 0 层 gate 在 mode 0 整行量化慢约 1%。单算子微基准没有模拟 GPU 并发、合并和同步。最早的 first.csv 用随机专家集合每三 token 重复的简化样本，当时固定分块也用于 Q6_K，和本版分派条件不同。

[正确性测试](check.csv)覆盖 1、3、84 token，VNNI 开关、混合、全跳、全留、每 token 仅留一个专家。96 个组合的 28,835,840 个 FP32 结果均逐位通过。已保留所有已测配置的交叉检测。

## 重建与复验

在本目录 WSL 环境下，先确认没有其他 CPU 负载。脚本可接受完整 GGUF 绝对路径，本机实测使用已核验的内存副本。

~~~bash
python3 -B build.py
model=/dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf
OMNI_V7_CPU=1 bash check.sh "$model"
python3 -B routes.py
for run in 1 2 3; do bash bench_trace.sh "$model" > "/tmp/v7-trace-$run.csv"; done
python3 -B summary.py /tmp/v7-trace-{1,2,3}.csv
~~~
