# SM89 的 CUTLASS 稀疏 MoE 试验

适配当前 MiniCPM-o 5.5 剪枝 GGUF 与 WSL 工程。编译只写入 `~/minicpm55/perf-cutlass`。不改上游源码、不替换已安装库，也不自动启停任何服务。

## 加速范围

`GGML_CUDA_MINICPM_CUTLASS` 为十进制位掩码，默认 0。各项可相加。常用组合 5 启用多 token SwiGLU 与加权求和，15 再加上单 token SwiGLU 和 down。与既有 `GGML_CUDA_MINICPM_MMQ=16` 独立。重启测试进程切换开关，禁止在复用 CUDA Graph 时切换。

| 值 | 匹配路径 |
|---|---|
| 1 | 2–8 token 的 gate、up 和 SiLU，一次量化和一次 CUDA 计算 |
| 2 | 1–8 token 的 down 专家投影 |
| 4 | 1–512 token 的八路加权规约。把第一次乘法、8 个视图和后面 7 个加法合为一次 CUDA 计算 |
| 8 | 单 token 的 gate、up 和 SiLU。原版单 token 也有融合，此处对照每行一个 warp 的专用实现 |
| 16 | 未与 SiLU 融合的 1–8 token gate 或 up |
| 32 | 仅 1 token down。可与 1、4、8 相加得到 45，避开多 token down 退化 |
| 64 | 仅 1 token 且 y 复用权重 w 的存储空间。可与 45 组合得到 109 |

如需排查加权规约未命中，设置 `GGML_CUDA_MINICPM_SUM_TRACE=1`。每个线程仅报告前 4 次输入为 2048×8×n 的回退原因。单 token 输出若恰好覆盖任一完整专家行，每个线程只读写自己的列，允许原位执行。真实调度中，输出 y 也可能覆盖已经用完的 8 个路由权重 w。仅在 bit 64 开启、单 token、y 与 x 完全分离时，允许这类权重复用。此时由单个 512 线程块把 8 个 w 全部载入共享内存，完成块内同步，每个线程按原顺序规约并写回 4 列。多 token 重叠、错行重叠和同时覆盖两种源数据时回退。

`check.sh quick` 另查 8 个完整行原位执行、错行和多 token 回退。权重复用在 y 的首部、中间及尾部三处进行对照。CSV 的 `alias_w_scale` 行是 bit 64 对照。为在计时期间每轮都恢复被 y 覆盖的 w，基线和候选各包含同一个 SCALE 操作。该行不能与没有 SCALE 的 bit 4 行直接比较。

只对 SM89、top-8、128–256 个专家、2048 与 512 维之间的 Q4_K 或 Q6_K 路由投影生效。其它投影保留原实现。加权规约独立匹配 2048 维、8 路、连续 FP32 输入，检查计算图、使用计数和地址重叠。原顺序的 FP32 乘法与加法显式分开，避免 FMA 改变结果。用 `GGML_CUDA_MINICPM_CUTLASS_LOG=1` 记录每个执行线程首次遇到的路径。未出现的路径不计为覆盖。

`cpm.cu` 实例化 NVIDIA CUTLASS 3.9.2 的 `cutlass::arch::Mma<GemmShape<1,1,4>, ...>`。对应 SIMT DP4A 整数点积，未宣称使用 Tensor Core。构建时从原版 `vecdotq.cuh` 截取四个 Q4_K/Q6_K 解包函数，替换整数点积，包括 Q4_K 零点修正。新内核每个 warp 处理一个输出行，复用 Q8_1 激活。单 token 按原 SM89 四个 warp 的局部求和次序在寄存器累加，省去共享内存和线程块同步。9 token 以上的矩阵乘沿用之前的 MMQ16，主要音视频预填充中的变化来自独立加权规约。

## 构建

在 WSL 内执行。当前 WSL 已有 CUTLASS 头文件和 `perf-kernels/mmq.cu.o`。首次安装可使用如下命令取得 NVIDIA 官方头文件，许可随压缩包解出。

```bash
set -eu
cd ~/minicpm55
mkdir -p perf-cutlass
cd perf-cutlass
curl -fL https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v3.9.2 -o v3.9.2.tgz
echo '4b97bd6cece9701664eec3a634a1f2f2061d85bf76d843fa5799e1a692b4db0d  v3.9.2.tgz' | sha256sum -c -
tar -xzf v3.9.2.tgz cutlass-3.9.2/include cutlass-3.9.2/LICENSE.txt
ln -s cutlass-3.9.2 cutlass
```

```bash
cd ~/minicpm55
p=/mnt/d/llama-omni-models/perf-lab
test -f perf-kernels/mmq.cu.o || python3 "$p/kernels/build.py"
CPM_GRAPH_SRC="$PWD/perf-graph/ggml-cuda.cu" python3 "$p/cutlass/build.py"
```

不设置 `CPM_GRAPH_SRC` 会取上游原版 `ggml-cuda.cu`。上游依赖或头文件更新后使用 `CPM_FORCE_BUILD=1` 强制重编。可通过 `CUTLASS_INCLUDE` 指定其他本机头文件目录。将 `$HOME/minicpm55/perf-cutlass` 前置于测试进程的 `LD_LIBRARY_PATH`，进程退出即不再使用，回退只需移除该前置目录。

如与剪枝 top-k 联合使用，先运行 `python3 "$p/topk/build.py"`，再在上述 CUTLASS 构建命令前加 `CPM_TOPK=1`。此开关只决定链接对象，运行时还需设置 `GGML_CUDA_MINICPM_TOPK=1`。可用 `nm -D perf-cutlass/libggml-cuda.so.0 | grep -E 'ggml_minicpm_topk_launch_count|cpm_test_reset'` 检查两个导出符号。

## 独立验证

不占用 GPU 的布局验证为 `python3 "$p/cutlass/verify_layout.py"`。在本机检查了 1024 种 lane、K、权重类型和输入长度组合，覆盖的量化块及非空规约分组与原实现一致。对生成的 SM89 对象执行 `cuobjdump --dump-sass`，12 个投影特化均含 IDP.4A 指令。这两项检查不能给出实际数值误差或耗时。

先检查服务会话和显卡状态，等待空闲窗口。脚本仅取 GGUF 相匹配的少数专家张量，激活和路由使用固定随机种子，不加载完整模型。关闭 CUDA Graph，轮换基线与候选执行顺序，每轮调用五次取均值，再取各轮中位数。单位为微秒。权重乘加使用独立的确定性随机张量。检查结果有限、误差范围以及本次调用是否真的命中目标路径。

```bash
p=/mnt/d/llama-omni-models/perf-lab
bash "$p/cutlass/check.sh" quick
bash "$p/cutlass/check.sh" full > ~/minicpm55/perf-cutlass/full.csv
```

数值对照的基线为相同编译产物中关闭 CUTLASS 各项的 GGML 运算。小规模计时不含权重加载、网关、编码器和跨设备传输，也不推断端到端速度。

## 本机结果

[recheck.csv](recheck.csv) 的 39 组候选覆盖 2,887,680 个输出，逐元素比较均无差异。下表是每组交替计时的中位数，单位为微秒。CUDA Graph 在本次单算子验证中关闭。

| 测试路径 | token | 基线 | 候选 |
|---|---:|---:|---:|
| Q4_K gate、up 与 SwiGLU | 1 | 28.29 | 26.42 |
| Q4_K gate、up 与 SwiGLU | 3 | 64.03 | 40.17 |
| Q4_K gate、up 与 SwiGLU | 8 | 236.12 | 226.21 |
| Q6_K down | 1 | 24.98 | 21.22 |
| Q4_K down | 1 | 27.10 | 31.27 |
| Q4_K down | 3 | 49.38 | 51.91 |
| 单 token 路由权重复用，含恢复权重的 SCALE | 1 | 20.93 | 12.53 |

单 token Q4_K down 的改善方向在不同轮次间有变化，不能据此断定稳定加速。多 token down 原实现更合适。真实后端的 Nsight 轨迹中多个加法原本就能合成一次 CUDA 启动，因此权重乘与求和整合主要减少一次 kernel 启动和中间结果读写。
