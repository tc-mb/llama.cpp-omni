# v6 CPU 路由专家

只读使用 WSL 的 `~/minicpm55/perf-pool` 源文件和既有构建目录。生成库与差异文件写入 `~/minicpm55/perf-hot-v6/cpu`，保留 v5 原生线程池和 VNNI 分支。运行时可检查导出函数 `hot_v6_cpu_ready()` 的返回值是否为 6。

调度器应只在普通 CPU 权重的 MUL_MAT_ID 路径上提供私有 I32 张量 `v6_cold_ids`，其尺寸为 8 × T。每个 GPU 命中的条目置为 -1，其他 ID 保持不变。CPU 原生线程在已有分组屏障之前将这些输出行置零，防止 GLU 读到旧值，down 投影也跳过被遮蔽行的 Q8_K 转换。保留原始路由和权重以便在归约前按原始 rank 合并。其他 ID 张量沿用 v5 的行为。

在本目录从 WSL 运行以下命令即可重建并验证。

```bash
python3 -B build.py
bash check.sh
```

可为 check.sh 传入完整 Q4_K_M 模型绝对路径。本轮使用已核验的 /dev/shm/minicpm-fa6 内存副本。实际读取第 0 层 gate、up、down 和第 5 层 down。对照取同一库的常规 CPU 算子，CPU 10 线程，VNNI 禁用及启用，输入为 1、3 和 84 token。输出先填充 NaN，再逐位验证跳过条目为正零、其余条目与常规算子一致。

[原始对照](results.csv)共 24 组基准和 96 组测试，测试 28,835,840 个 FP32 值均一致。mode 0 为原路径，1 为标记但全留 CPU，2 为混合，3 为全跳，4 为每 token 仅留第 2 个 rank。本项不涉及 CUDA 或 CPU/GPU 合并结果。
