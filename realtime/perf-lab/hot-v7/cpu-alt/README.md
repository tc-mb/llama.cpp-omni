# Q6_K 冷专家 down CPU 候选

在 WSL Ubuntu 下从此目录操作。构建脚本读取对应已生成的 ggml-cpu.c、ggml-cpu.cpp 及 minicpm-vnni.h，不改动原库。

```sh
python3 build.py --base v7
bash check.sh v7
bash bench.sh v7
python3 summarize.py
```

生成库位于 ~/minicpm55/perf-hot-v7/cpu-alt/v7，可前置于 LD_LIBRARY_PATH。H7_Q6=1 仅在 F32 输入、Q6_K 权重、Q8_K dot、512×2048、128~256 专家且 top-8 时启用 AVX512 VNNI 分支。缺省或 H7_Q6=0 走原实现。V7 基线另设 OMNI_V7_CPU=1，GGML_CPU_MINICPM_VNNI=1。基于旧库时把上面的 v7 改为 v6。

bench.sh 仅在 CPU 空闲时运行。真实权重从 /dev/shm/minicpm-fa6 读取完整 Q4_K_M 的第 0 层 down，激活使用固定种子正态分布。trace 用 ../cpu/routes.py 根据 v5 的 84-token 专家直方图、v6 two.tsv 的冷热配置构造一组可行路由，短序列取其前缀。random 每 3 token 换一组随机 top-8 专家。mode=0 表示全部交由 CPU，mode=2 将命中热专家的位置设为 -1。每组首先逐位比较两条路径输出，随后各交替计时 41 次，summary 的结果为 3 批各自中位数的中位数。测量覆盖单个 down 算子和 GGML 调度，重复读取相同权重，不能代表整机延迟或实时吞吐。

Q6_K 权重按原有 2×256 布局直接加载。交叉处理两列时共用解包与尺度。每一对字节点积先用 maddubs 转 16 位，随后用 dpwssd 乘尺度累加。按原 AVX2 实现将 16 路整数和折叠为 8 路，再扣除 bsums 校正并应用 FP32 FMA。浮点累加和末尾加法顺序保持不变。
