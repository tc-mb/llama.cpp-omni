# 单 token CPU 与 GPU 交接分析

在 WSL 读取已完成导出的 Nsight Systems SQLite 文件。脚本只依赖 Python 3 标准库，只读打开数据库，输出到指定目录。

~~~bash
cd ~/minicpm55
lab=/mnt/d/llama-omni-models/perf-lab
nice -n 19 python3 -B "$lab/handoff-v9/profile/handoff.py" \
    perf-nsys/handV9a.sqlite --layers 29 --anchors 81,84,100 \
    --out perf-handoff-v9/profile/handV9a
~~~

采集应使用 perf-lab/nsight/trace.sh 及配套 marks.so，设置 OMNI_NSYS_GRAPH=node:host-only 和 OMNI_NSYS_CPU=0。节点追踪会改变性能，正式测速应另跑无追踪基准。

默认选择每个线程出现 16 至 128 行嵌入后、下一次 60 行参考音频前的 decode/tokens/1，排除提示初始化。可用 --anchors 限定起点尺寸，--all-tokens 纳入初始化，--limit 3 做抽样验证。设备默认 0，历史 16 层 CPU 专家使用 --layers 16。此脚本专用于本工程的单 GPU 拓扑。--bytes 默认为 8192，对应 2048 个 float 的结果向量。

## 输出与时间口径

- tokens.csv 每个单 token 一行，summary.csv 记录均值、中位数和最近秩 P95，by_thread.csv 按线程给均值。一个线程可能复用多个会话。
- runs.csv 将同一线程连续的单 token 调用合并为一段。遇到其他 decode 形状即断开。span_ms 从首次进入到最后一次主机返回及该段关联 GPU 结束两者较晚的时点，含采样间隔。internal_tok_s 为调用数除以该时间，只代表该段内部 token 速率，无法换算成用户可见文字或每秒处理音视频帧数。
- layers.csv 为每个 CPU 专家段一行，by_layer.csv 是按从 0 开始的交接顺序取均值。排除 graph/CPU/1 的初始嵌入。要求 CPU 专家前后各有一个 CUDA 图提交，层数与 --layers 一致。
- host_ms 为 llama_decode 主机时长，等于 gpu_ms + cpu_only_ms + bubble_ms。gpu_ms 是该窗口同进程同设备 CUPTI 内核、复制、清零事件的时间并集，含之前提交的 GPU 尾部和并行编码。cpu_only_ms 只计没有 GPU 工作时的 CPU 图 NVTX 区间，包含 CPU 等待。bubble_ms 表示没看到上述 GPU 事件和 CPU 图的时间，主机仍可能提交或调度，不代表整个系统空闲。以上指标不等于 SM 利用率。
- bubble_ms 分成 submit_idle_ms、handoff_idle_ms 和 other_idle_ms。第一项为主机提交 CUDA 图时设备没有同进程任务的部分。graphlaunch_idle_ms 表示其中 CUDA Graph Launch API 空闲时间。第二项按上一图提交返回到 CPU 图开始、CPU 图结束到下一图提交开始分别计为 d2h_idle_ms、h2d_idle_ms。时间窗口内的同步可能等待上游内核，不应将 sync_ms 当作额外可优化耗时。
- linked_gpu_ms 根据进程号与 CUPTI correlationId 关联本次调用线程提交的 GPU 工作，包含返回之后的执行。tail_ms 表示这些工作超出主机返回时刻的部分，可能重叠下一次调用。vocab_full_count 和 vocab_small_count 根据本机 mul_mat_vec_q 的 gridX 为 248168 或 128 区分两种输出头，vocab_ms 只计这些投影内核。
- 每层 D2H 取 GPU 图提交后、CPU 图开始前发起的下载。H2D 取 CPU 图完成后、后续 CUDA 图提交前发起的上传。复制次数与字节数来自实际 CUPTI 活动，包含同一窗口中的辅助张量。result_count 仅选择符合结果向量字节数的 H2D。before_cpu_gap_ms 是最后一次下载结束到 CPU 图开始，after_cpu_gap_ms 是 CPU 图完成到结果上传在设备真正开始。它们是带符号的间隔，后者可能跨入下次 CUDA 图提交。若无对应传输则留空，汇总的 n 是有效计数。
- 以上 host、API、GPU 时长相互重叠。只有明确分解出的互斥部分可以相加。

## handV9a 实测记录

短指令 23 次，文字 69 次。合计 92 次单 token、2668 个 CPU 专家段。主机平均每次 20.709 ms，含 GPU 活跃 5.956 ms、仅 CPU 图 8.970 ms、其余 5.783 ms。其余部分中提交占 3.241 ms，交接占 2.186 ms，其他占 0.356 ms。每次关联的 GPU 工作共 8.584 ms，尾部平均 3.566 ms。文字首段 48 次单 token 耗时 1131.69 ms，折合 42.41 内部 token/s。

每次 87 个 D2H、34 个 H2D，其中 29 个 H2D 符合 8192 字节。实际复制设备活动平均合计约 0.230 ms。29 层 CPU 专家共 9.111 ms。现有采集提示值得比较减少提交、同步和 CPU 计算的收益，但无法单由这份 trace 推断显存带宽竞争或无追踪加速幅度。
