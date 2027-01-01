# MiniCPM-o CPU 专家与 CUDA 主干的交界

这组补丁只重编 `ggml-backend.cpp` 并重新链接 `libggml-base.so.0`。使用原版构建目录的编译命令和其余对象文件，构建时不改源码树、现有构建、服务或模型。CPU 后端仍可选用 `perf-pool`，CUDA 后端可独立切换。不要与另一份替换 `libggml-base.so.0` 的 `PRUNED_HOST_MOE=1` 叠加。

## 在 WSL 重建与复测

```bash
cd /mnt/d/llama-omni-models/perf-lab/glue
python3 build.py
python3 build.py --fusion
bash check_reduce.sh
python3 transfers.py ~/minicpm55/perf-nsys/optimized19.sqlite
```

默认构建目录是 `~/minicpm55/perf-glue/`，带 `--fusion` 则写入 `~/minicpm55/perf-glue/fusion/`。每个目录都有补丁 `scheduler.diff` 和私有库。两版只选其一，令它在新进程的 `LD_LIBRARY_PATH` 中排在其他库之前。启动脚本会重置此变量，需核对实际脚本与进程的 `/proc/<pid>/maps`。原始调度策略是两个版本关闭各开关时的默认值。

| 环境变量 | 设为 1 时启用的行为 |
| --- | --- |
| `GGML_MINICPM_ASYNC` | 在 CUDA 计算流上排队下载激活、专家编号及可选权重，CPU 计算前统一等待一次。CPU 结果上传到同一流，允许直接跟随 GPU 图提交。 |
| `GGML_MINICPM_REDUCE` | 仅对 2048 通道、top-8 且 down 在 CPU 上的匹配子图，将权重乘和 7 次有序加法移至 CPU，从每 token 上传 65536 字节降至 8192 字节。 |
| `GGML_MINICPM_FUSE` | 需要带 `--fusion` 的库且启用了 `REDUCE`。CPU 按 64 个通道分块，使用原线程池执行一次有序 FP32 归约，省去 7 次额外算子调度和中间读写。 |
| `GGML_MINICPM_GLUE_TRACE` | 限量打印子图匹配数量、拷贝方向和字节数。融合版本还输出 `CPU fused=1` 或回退标记 `CPU fused=0`。 |

异步路径仅处理单副本、无评估回调、无流水事件、标准 CPU 和 CUDA 内存布局的目标专家子图。用户输入、模型权重及其余情形使用上游路径。上传占用的 CPU 缓冲区直到同一流上的下一次下载完成才允许复用。遇到后端变化、回退、计算错误和图结束都会清空未完成的传输。融合时检查中间结果的引用次数及输出标记，并在输出地址与 down 或权重重叠时回退。

## 证据与口径

- 原始 `optimized19.sqlite` 中，138 次单 token 调用每次的 CUDA Runtime 同步 API 次数中位数是 151，等待时长中位数是 8.083 ms。6 次 81-token 输入的对应数为 150 次和 30.421 ms。等待期间 GPU 仍可能在计算，不能将全部等待时长当成可节省的时间。此前的 185 次是 GGML 同步函数标记，口径不同。
- 每次 81-token 输入都出现了 19 个 5308416 字节上传。CPU 先归约可将它们改为每个 663552 字节，19 层合计少传约 84.16 MiB。另需下传每层每 token 8 个浮点权重。这里给出按布局计算的流量差，整图实际流量以对应版本的 Nsight 抓取为准。
- `check_reduce.sh` 仅加载 CPU 与 base 库，用 1、10 线程分别对照 1、3、81、512 token 的随机 FP32 张量，8 组结果同原始 GGML 逐字节一致。还验证了输出覆盖权重或 down 以及中间视图有额外消费者时会回退。测试不覆盖整模型语义。
- 主线 `results/v2graph` 与 `results/v2both` 单工具短提示各三次，从首段输入到收到调用的中位数分别为 2.1896 和 2.1360 秒。两组均重复返回相同坐标，不执行点击。相应 `v2graphdesk` 与 `v2bothdesk` 的十个 Desktop 静音单元中位数为 0.4281 和 0.42335 秒。后者增加传输与 CPU 归约，未包含 CPU 融合。不同进程顺序运行、样本有限，不能用这些差值推断稳定收益，也不能用静音耗时代表工具调用耗时。
