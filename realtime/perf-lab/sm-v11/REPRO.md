# SM89 局部优化复现

所有命令在 WSL Ubuntu 执行。基准程序连接本机 /live 只读检查，推理在独立进程进行，不启动或重启服务器。使用已存在的 /dev/shm/minicpm-fa6/MiniCPM-o-5_5-Q4_K_M.gguf 全量模型缓存，CUDA 12.8，以及本机 ~/minicpm55 的带补丁构建。测试前应保证 19095 服务已在空闲状态、8066 无客户连接、GPU 空闲。测试启动时需至少 10500 MiB 空闲显存，用来识别其他任务。完整模型对照程序会间隔检查 19095 的连接，发现正在使用时退出。

```bash
cd /mnt/d/llama-omni-models/perf-lab/sm-v11
set -euo pipefail
x="$HOME/minicpm55/perf-sm-v11"
mkdir -p "$x"
SM11_OUT=$(mktemp -d "$x/rerun-XXXXXXXX")
export SM11_OUT
bash build.sh
bash runtime.sh
python3 -B gdn/build.py
bash gdn/check.sh build
bash layout_test.sh > "$SM11_OUT/layout.log"
bash sass.sh > "$SM11_OUT/sass.csv"
bash run.sh 1 2 3 4 5 6
bash run.sh mixed 1 2 3 4 5 6
python3 report.py
bash run.sh gdn > "$SM11_OUT/gdn.log"
bash probe.sh base
bash probe.sh both
bash abba.sh
python3 verify.py
python3 -B interleave.py
bash "$x/interleave/run.sh" both
SM11_REVERSE=1 python3 -B interleave.py
bash "$x/reverse/run.sh" both
python3 interleave_report.py
```

编译和模型探针会复用 WSL 的 perf-sm-v11 私有临时目录。不要同时运行多份。SM11_OUT 指定新的汇总目录，避免覆盖这次的 results。原始结果存档包含测试输入形状、统计量、输出摘要和计时，不含模型权重。中间 logits 为对照用的临时文件。当前主服务不会加载这里的任何新库。

## 构建与分流

- pair.cu 引用 v7 的 hot_kernel.cu，在同一 warp 内为同槽的两个 token 计算 gate、up 和 down，保留每个输出的量化、非线性和浮点累加顺序。尾行只写一次。layout.hpp 按当前已发布的热槽配对，反向映射到原有输出行。冷路由、权重、顺序和返回字节数保持原样。
- runtime.py 从原本 cache.cpp 生成私有副本。H11_PAIR=1 仅在预填阶段、H7_PACK=0、32 至 128 token、至少 64 行热路由且至少 80% 热行成对时启用。小批次、尾部解码及不满足覆盖率时退回旧内核。H11_TRACE=1 仅供检查命中。
- gdn/build.py 复用现有 CMake 构建的其余对象，只在私有 libllama.so.0 里改 Qwen35MoE 的状态输入。OMNI_GDN_VIEW=1 仅对单序列、单 token、单物理槽、无回滚快照、无需清零的 FP32 状态生效。保持卷积索引和输出写回，OMNI_GDN_VIEW_TRACE=1 记录构图条件。两种功能默认都关，主进程的库路径保持不变。
- interleave.py 另造仅供实验的变体，在每次预填起点及计算图创建时再读取开关，以便在一个进程里切换。正式候选库不会这样切换。各变体使用同一编译选项。
- profile/README.md 记录旧 Nsight 报告的来源和口径，不需要另行运行 Nsight 即可复核。
