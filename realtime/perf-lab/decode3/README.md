# SM89 单 token 的 DP4A 布局与线程调度对照

该微基准不加载模型服务。只从剪枝版 GGUF 读 `blk.5` 的 gate、up 和 down 各前 96 个专家，共 162 MiB。原始权重和重排副本同时保留，共 324 MiB。激活是固定种子合成的 Q8_1 块。每次 graph 重放有 12 个单 token 的 top-8 请求，专家组互不相交，完整遍历这 96 个专家。此设置避免只对一组常驻 L2 的权重反复计时。

## 变体

- `cpm_top8` 直接使用现有 CUTLASS 内核中针对单 token 的实现，每个线程块 4 个 warp。
- `orig_w2` 和 `orig_w8` 仍按 GGUF 原始布局访问，每个线程块分别 2 和 8 个 warp，每个 warp 一行。
- `packed_w2`、`packed_w4`、`packed_w8` 在一次性准备阶段把相邻的两个 Q4_K 块变为一个 288 字节的 `Pair`。前 256 字节存该 warp 的 32 个 `int2`，每个 lane 的两个 32 位量化片段连续排放。最后 32 字节连续存放两个块的 DM 与原始 scales。两种布局字节数完全相同。新内核采用无分支的尺度解包表达式，沿用原来的 CUTLASS SIMT DP4A 原语与 FP32 规约次序。

按位比较基线与每个候选的全部输出，同时检查无穷和 NaN。结果若不一致程序立即失败。SwiGLU 一次含 gate、up、SiLU 和乘法，down 另作单项测试。计时不含激活量化、路由、重排和加载。每组先预热，再循环轮换变体顺序，CUDA Event 测 12 个请求的总时长除以 12，报告这些均值的中位数和 P95。首次重排及随后 7 次重排中位耗时单列在标准错误。

## 本机结果

RTX 4060 Ti，41 轮。5 种候选、2 项测试合计 1,228,800 个 FP32 输出与原版逐位相同。表中为微秒中位数，详见 [results.csv](results.csv) 和 [info.log](info.log)。

| 变体 | SwiGLU | down |
|---|---:|---:|
| cpm_top8 | 34.560 | 17.835 |
| 原布局 2 warp | 33.792 | 17.749 |
| 原布局 8 warp | 34.133 | 17.808 |
| 重排 2 warp | 34.611 | 17.749 |
| 重排 4 warp | 34.731 | 17.749 |
| 重排 8 warp | 34.987 | 17.741 |

该负载单次读取的权重为 SwiGLU 9 MiB、down 4.5 MiB。按原版中位耗时折算的有效权重带宽为 273 和 265 GB/s，此处仅计算字节数与耗时之比，未测物理 DRAM 读写。反汇编确认重排使 SwiGLU 每线程新增 8 条 64 位加载，DP4A 指令数仍为 48 条。重排这 96 个专家的三组投影，分别耗时中位数 446.46、436.06、426.94 微秒。重排没有改善 SwiGLU，down 的最优差距也只有 0.53%。原布局的 2 warp 版本在本轮 SwiGLU 快 2.27%，仍需重复测量评估波动。此次未改正式运行时。

## 在 WSL 复现

依赖原 SM89 CMake 工程及已生成的 `perf-cutlass/dots.cuh` 和 CUTLASS 头文件。编译只写 `~/minicpm55/perf-decode3`。运行前确认没有占用中的会话和其他 GPU 测试。

```bash
cd ~/minicpm55
p=/mnt/d/llama-omni-models/perf-lab/decode3
python3 "$p/build.py"
set -o pipefail
flock -n pruned-lt05/runtime.lock bash "$p/run.sh" 41 2>perf-decode3/info.log | tee perf-decode3/results.csv
```

## 集成限制

重排仅改变数据布局，未减少模型参数。现有 MMQ16 预填充仍要求原始 Q4_K 格式。若部署重排方案，要么让 MMQ 同时识别新布局，要么为有限的热专家保留额外副本。本程序只运行单 token 的专家投影，不代表完整会话端到端的解码速度。
