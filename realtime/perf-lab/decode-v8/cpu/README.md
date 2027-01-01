# v8 单 token CPU 专家实验

仅在本机 v7 组合库已构建时使用。构建输出为 ~/minicpm55/perf-decode-v8/cpu/libggml-cpu.so.0。以本次实测为准，该库 SHA256 为 dc50151f84dac681545140583c2929204757a44a2e8e83645557a1936fc8d6d3。v7 的动态热专家调度器和原权重均未修改。

## 观察和实现

v7 处理单个 token 时，gate、up 和 down 都会创建含 256 个专家的分组表，实际每次只有 8 个被选中。原始四节点各有一次节点间或最终屏障，三个乘法还各有一次内部屏障。将四个节点一次调度，内部屏障减为两次，完成时保留一次原图屏障。

[实现](single.h) 要求 8×1 路由、普通 CPU 张量、Q4_K gate 和 up、Q4_K 或 Q6_K down，且前三个输出仅有一个使用者且不外露。仅处理图开头的四个节点，可能跟着原有的加权聚合算子。显式跳过 v6_cold_ids、非单 token、分组不匹配、带 abort_callback 的图和参考计算路径。

每个工作线程对共享激活自行量化一次，gate 与 up 共用临时数据。按连续 16 行切片处理所选的 8 个专家，调用相同的 GGML SwiGLU 函数，使用 cplan 原有空间临时保存 4096 个 FP32 值和 16 个 Q8_K 块。down 按 16 行对齐分给所有线程。未改变 FP32 累加顺序或权重存储格式。

在 v7 的 LD_LIBRARY_PATH 前加入本库目录，保留 OMNI_V7_CPU=13、H7_Q6=1、GGML_CPU_MINICPM_VNNI=1。H8_CPU=1 打开连续切片，0 或未设置则关闭。设置 H8_COUNT=1 可在后端日志检查 [cpu8] 命中次数，输出前两次和每千次记录。无需计数时请取消 H8_COUNT 变量。另有 H8_CPU=2 和 3 作为开发中的两种交错切片实验，未纳入候选。

## 单层测试

见 [汇总](summary.csv)。采用 10 个线程，读取内存盘中完整模型第 0 和 5 层的真实权重。输入来自固定随机种子，包含正常值、整行全零及局部全零。每次只执行完整 CPU 专家四节点图，既无 CUDA，也不含专家加权聚合。每批每层 151 对单 token 输入，分别比较以下两种读取方式。

- uncached 分两遍交叉运行，同一帧两次访问之间间隔 151 次算子调用。每帧从 256 个专家中随机选 8 个。未手动清空缓存。五批的耗时中位数，Q6_K down 层 350.70 降至 341.54 μs，Q4_K down 层 300.52 降至 289.62 μs。Q4_K 层 P95 从 413.15 上升到 432.88 μs。
- paired 相邻执行同一帧的两种实现，每帧交换执行顺序。三批的耗时中位数，Q6_K 层下降 3.27%，Q4_K 层下降 4.88%。

每批另外包含 3 token、v6_cold_ids 混合掩码或全跳过等回退检查，单批检查 9,895,936 个 FP32 元素，逐位通过。多批使用相同种子。上述微测不等于实时链路表现。trial0.csv 与 cold1 至 cold3 仅供开发诊断，未加入汇总。

## 复现方法

在 WSL Ubuntu 中，其他测试停止后运行。确保 v7 组合库、原构建文件和内存盘 GGUF 仍在。以下命令会重建候选库和微测结果。

~~~bash
cd /mnt/d/llama-omni-models/perf-lab/decode-v8/cpu
python3 -B build.py
bash bench.sh build
for i in 1 2 3 4 5; do
    if (( i % 2 == 0 )); then
        FLIP=1 COLD=1 bash bench.sh >uncached$i.csv
    else
        COLD=1 bash bench.sh >uncached$i.csv
    fi
done
for i in 1 2 3; do bash bench.sh >paired$i.csv; done
python3 -B report.py >summary.csv
~~~
