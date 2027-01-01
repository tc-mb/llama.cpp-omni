# v6 热专家数值对照

检查器从完整 GGUF 抽取第 18 层及第 2 层各 16 个真实专家。分别检查全 Q4_K 以及 down 为 Q6_K 的组合。用固定随机种子生成不同幅度的输入、全零行和每个 token 的 8 个互异专家 ID。批大小为 1、3、84、100 和 128。CPU 参考调用 v5 的 perf-pool 及 perf-glue/fusion 库，以 10 线程和 VNNI 跑完整的 gate、up、SwiGLU、down，激活按 GGML 的 Q8_K 路径处理。

在本目录使用 WSL Bash 运行。命令输出到标准输出。第一次使用时先编译。

~~~bash
bash run.sh build
bash run.sh cpu
~~~

确认显卡没有其他重负载且模型服务空闲后，由统一测试进程运行 GPU 校验。默认读取本机 `~/minicpm55/perf-hot-v6/libhot_v6.so`，也可通过 `HOT_LIB` 指定单独链接的 CUDA 动态库。权重优先使用 `/dev/shm/minicpm-fa6` 中的完整模型，缺失时使用 D 盘原件。支持通过 `HOT_MODEL` 指定相同格式的完整 GGUF。

~~~bash
set -o pipefail
bash run.sh gpu 20 | tee gpu.csv
~~~

每个批大小都有三种子集，分别是单个 pair、打乱顺序且跳过部分 token 的稀疏集合、打乱顺序的全部 top-8。每个 pair 由 token 编号和该层的物理权重槽号组成，参考值按相应 token 和 rank 排列。检查器要求两种 scratch 初始填充下 GPU 输出逐位一致，所有输出有限，零输入行输出零，CPU 参考连续两次逐位一致。GPU 的最大行相对 L2 误差超过 0.15 或最小行余弦低于 0.98 时检查器会提前报错，此阈值仅筛查明显异常。判断数值质量应直接核对 CSV 中的逐值差异数量、绝对误差、全局及逐行最坏相对 L2 和余弦。

时间单位为微秒。cpu_all8_us 包括 8 路完整前向的第二次 CPU 调用。gpu_selected_us 在三次预热后用同一条非阻塞 CUDA 流的事件测量指定子集平均耗时，不含权重换入、激活传输、路由、按 rank 合并及其他模型算子。仅 all8 行的 CPU 和 GPU 计算量相同。这里的输入是合成激活，不是实际对话隐藏状态。
