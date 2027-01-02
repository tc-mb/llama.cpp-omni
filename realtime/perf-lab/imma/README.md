# RTX 4060 Ti 上的 DP4A 与 INT8 Tensor Core 对照

本机 2027-01-01。用于选择不同形状的计算路径。实验库独立位于 `~/minicpm55/perf-imma`，没有修改运行中的后端。所用权重来自同一份 7038 专家剪枝 GGUF，激活和 top-8 编号使用固定随机种子。没有启用业务会话路由记录。

## 结论

保留单 token 的融合 DP4A、保留 81-token 预填充的 Tensor Core MMQ16。多行共享权重时可以考虑分形状选择 MMQ，但单元中有几行不代表每个专家都收到了这么多行。当前 8-token 的密集注意力投影和高度集中的 8-token down 值得单独考虑，常见的 1、3、81 token 形状没有支持全局改派的证据。

[Nsight 和指令核对](../profile3/README.md)使用 v2 中间版的跟踪与部署库的同名内核。单 token 平均 GPU 内核耗时加总 18.76 ms，主干量化投影占 7.46 ms，独立词表占 3.07 ms，路由专家投影占 2.51 ms。该分母未计入完整的 CPU 计算、排队与同步。81-token GPU 专家已经走 IMMA，Q4_K 使用 16×8×32，Q6_K 使用 16×8×16。

## 三次独立进程的中位数

表中单位均为微秒。详见[完整数据](summary.csv)。小批量专家的第一列为 v2 实际调度，第二列固定为分组 MMQ8。81-token 的第一列已经是 MMQ16。密集矩阵的两列分别为 GGML MMVQ 和 MMQ。

| 运算 | token 数 | 可选专家数 | 当前路径 | Tensor Core 对照 |
|---|---:|---:|---:|---:|
| Q4_K gate、up 和 SwiGLU | 1 | 212 | 36.52 | 83.10 |
| Q4_K gate、up 和 SwiGLU | 3 | 212 | 93.27 | 132.26 |
| Q4_K gate、up 和 SwiGLU | 8 | 212 | 233.58 | 266.51 |
| Q4_K gate、up 和 SwiGLU | 81 | 100 | 508.95 | 513.34 |
| Q4_K down，所有行命中相同八个专家 | 8 | 8 | 70.80 | 40.41 |
| Q4_K 注意力 Q 投影 | 3 | — | 42.52 | 42.74 |
| Q4_K 注意力 Q 投影 | 8 | — | 81.93 | 51.50 |
| Q6_K 注意力 QKV 投影 | 8 | — | 75.03 | 59.18 |
| Q4_K SSM 输出投影 | 8 | — | 47.05 | 72.34 |
| Q6_K 完整词表投影 | 1 | — | 1457.50 | 1476.22 |

词表矩阵 416922240 字节，折算单 token 权重读取量约 286 GB/s。独立算子比连续运行有不同的缓存命中和 GPU 频率。数字不外推到整机 tok/s。另有[重排、线程块数对照](../decode3/README.md)验证约 123 万个值逐位相同，但权重重排没有带来稳定收益。

## 方法与局限

- [check.cpp](check.cpp) 的小批量跑 12 组轮换 ID，81-token 跑 3 组，21 次交替计时，计入激活量化、路由分组和算子提交。通过计数器检查实际执行的路径。gate/up 在 DP4A 使用一次量化与融合内核，对照 MMQ 使用两个投影再做激活。结果衡量当前两种实现的总成本，不能隔离一条点积指令的速度或排除另一种融合 IMMA 内核。
- [dense.cpp](dense.cpp) 对同一矩阵直接调用两个 GGML 入口。31 次交替计时。除词表外循环读 12 份相同权重的独立显存副本，避免只在 L2 重读一份。每个形状用 8 组激活检查误差。仅采用 dense1 至 dense3 汇总，dense-cache 为只用一份矩阵的初次探索。
- 计时都不含模型文件读盘。按每个进程中位数再取三次中位数，summary.csv 的 median_speedup 列为每进程速度比的中位数。实测时钟有波动。使用同一批输入校验相对 L2 误差，即输出差向量的二范数除以基线输出二范数。替换小批量投影出现非零误差，单 token gate/up 约 0.096%。81-token 专家 MMQ8 与 MMQ16 在所测数据上逐值一致。尚未做改派后端的输出质量评估。

## 复测

要求已有本机 v2 构建。确认 8066 没有前台连接，显存空闲后从 WSL 运行。run.sh 在启动前检查 GPU 与后端。只读取权重，不接收实际屏幕、录音或执行工具。

```bash
cd /mnt/d/llama-omni-models/perf-lab/imma
python3 build.py
for i in 1 2 3; do
    bash run.sh dense > "dense$i.csv" || break
    suffix=$i
    if [ "$i" = 1 ]; then suffix=''; fi
    bash run.sh check > "test$suffix.csv" || break
done
python3 summarize.py
```
