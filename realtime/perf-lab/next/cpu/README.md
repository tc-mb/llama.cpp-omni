# MiniCPM-o 多输入上传实验

本目录只改动 v4 的调度器，在 CPU 和 CUDA 混合放置的专家层前后，将同一分片的多张量上传排到目标 CUDA 流中，最后统一同步。单张量传输和 CPU 归约沿用 v4。关闭实验开关可恢复原有路径。实验不修改部署文件。

## 离线复验

在本机 WSL Ubuntu 运行以下命令。编译读取现有 `~/minicpm55/perf-glue/fusion/ggml-backend.cpp`、`build/compile_commands.json` 和其余已编译的 GGML 对象。每次只运行一个编译器。

```bash
cd /mnt/d/llama-omni-models/perf-lab/next/cpu
python3 build.py
python3 check.py
python3 build.py --empty-state
python3 check.py --empty-state
python3 gaps.py
python3 shared.py
```

默认构建产物为 `~/minicpm55/perf-cpu5/libggml-base.so.0`。额外的空状态输入实验写入 `~/minicpm55/perf-cpu5/empty-state/libggml-base.so.0`，两版均不更改原版 CMake 产物。要启用其中一版，在试验进程的 `LD_LIBRARY_PATH` 中将对应目录放在 v4 调度库之前，保留其余 v4 参数。以该进程映射的库路径为准。

| 设置 | 行为 |
| --- | --- |
| `GGML_MINICPM_GROUP_UPLOAD=0` 或未设置 | 沿用 v4，不读取试验文件 |
| `GGML_MINICPM_GROUP_UPLOAD=1` | 启用多输入上传，不读取试验文件 |
| `GGML_MINICPM_GROUP_UPLOAD=lab` | 每次调度开始读取一次 `/tmp/rt5live/cpu` 首字节，只有字符 1 表示开启 |
| `GGML_MINICPM_GROUP_TRACE=1` | 实际命中时每线程最多打印 24 行 |

所有张量先完成预检再提交。必须为单副本、无评估回调、无相关事件、无上次待完成的上传、标准同步 CPU 后端、目标 CUDA 默认缓冲区、相同源和目标布局。每组最多 12 项、合计最多 16 MiB，不处理模型权重。普通路径不会跳过调用方输入的完成屏障。CPU 模拟设备测试复用了真实 GGML 哈希表、布局检查和拷贝入口，5 种环境变量取值下均通过。2、3、5 输入的组各同步 1 次，7 类不支持条件在发起拷贝前回退。该测试未使用 GPU。

默认版遇到零长度输入回退。另一个版本只允许第 1 号分片中长度为零的 I32 输入视图免拷贝，且要求源和目标布局一致、均为零字节。对应的 `s_copy_extra` 在 `partial/src/llama-graph.cpp` 的长度为 `n_rs - n_seqs`。额外离线测试覆盖了该情况和无关空张量回退。该版本尚未验证真实模型是否命中。

## v4 Nsight Systems 分析

两份脚本以只读方式读取 `~/minicpm55/perf-nsys/duplexCurrent.sqlite`，按同线程第一次 81 token 的多模态前向筛选有效调用。每项均为该次前向内的平均时长，单位为毫秒。数据来自旧版 [v4 采集](../../live26/README.md)，不代表新库速度。

| 前向 | 调用数 | 同步总计 | GPU 输出交给 CPU 专家的 16 次同步 | 多输入上传同步 | 其中首次上传的第一次同步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 token | 203 | 9.549 | 5.975 | 3.574 | 3.234 |
| 3 token | 36 | 8.266 | 7.923 | 0.342 | 0.012 |
| 84 token | 29 | 29.120 | 28.448 | 0.672 | 0.014 |

[逐段统计](gaps-v4.csv)显示，单步首分片的第一次同步平均 3.234 ms、中位数 0.006 ms，可能包含前次调用仍在执行的 GPU 工作。其余 23 次多输入上传同步合计平均 0.339 ms。不能将同步时间当作可节省时间。首轮试验日志的限量打印确认第 7、33 号分片命中，旧版对应的 11 次和 5 次同步改为各一次。首分片尚未观察到命中。按此路径推算单步为 26 次，需重新采集 Nsight 核实。

本地 GGUF 的架构字段为 `qwen35moe`。模型源码中共享专家和路由专家都读取同一层的归一化输入，有可能交叠。为估计收益，按图启动关联 ID 和具体核函数序列识别 CPU 专家之后的 GPU 共享专家前缀。只纳入前 15 个分片全部匹配且有图重放的调用。第 16 个分片还带有整个 GPU 主干尾部，未纳入。由[结果](shared-v4.csv)可见，201 个单步前向的共享专家 GPU 核合计平均约 0.483 ms，当前 15 次图提交 API 平均 1.270 ms。15 个 84-token 前向对应为 2.211 ms 和 3.051 ms。实际拆图后的新增启动成本仍未知，不能直接用两列相减预测提速。实验库没有拆分 CUDA 图。
