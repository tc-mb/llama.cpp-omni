# MiniCPM-o 5.5 实时推理构建指南

适用于 `tc-mb/llama.cpp-omni` 的 `realtime/`，上游基线为 `de250a94`。本文按现有脚本、CMake 缓存和实际编译命令整理。**尚未在空白环境从头编译并验证全部版本。** 构建会复用上游目标文件和早期版本生成的源码，单独复制某一版的目录无法重建。

目标为 v12 时，依次执行下文基础构建、v1 至 v8 和 v12。v9、v10 独立库与 v11 双行内核属于可选实验。请在同一 WSL Ubuntu Bash 会话中运行，先停止使用这些库的后端，保留已有模型文件。以下命令不会启动推理服务。

## 目录与工具

- 将包含 `realtime/` 的完整 fork 检出到 `~/minicpm55/partial`，保持 LF 换行。脚本使用固定绝对路径匹配 `compile_commands.json`。保留同级的 `build/` 和 `perf-*/`。历史文档中的 `D:\llama-omni-models` 对应 `realtime/`，也可以将该路径联接到 Windows 工作副本的 `realtime/`，保持两侧源码一致。
- 参考环境为 RTX 4060 Ti（SM89）、Ryzen 9 9900X、CUDA Toolkit 12.8（`/usr/local/cuda-12.8`）、GCC/G++ 13.3 和 CMake 3.28.3。CPU 快速路径用 AVX-512 VNNI、BW 和 F16C。多处脚本直接指定 SM89，换硬件需检查 CUDA 编译参数与指令集。
- 安装 GNU Make、binutils、patch、OpenMP、ASan/UBSan、flock、ss、Python 3 和 NumPy。保持 Python 断言开启。按 [CUTLASS 安装说明](perf-lab/cutlass/README.md#构建)准备 NVIDIA CUTLASS 3.9.2 头文件。v5 直接引用下文的默认目录。

## 基础构建

使用 Unix Makefiles、Release、共享库、CUDA 和原生 CPU 优化。后续脚本直接读取 `flags.make`、`link.txt`、`objects1.rsp` 和编译数据库。不要在版本之间清理构建目录。

```bash
set -euo pipefail
r="$HOME/minicpm55"
rt="$r/partial/realtime"
export PATH="/usr/local/cuda-12.8/bin:$PATH"
export CMAKE_GENERATOR="Unix Makefiles"
export CMAKE_EXPORT_COMPILE_COMMANDS=ON
cd "$rt"
bash bootstrap/build.sh
test -x "$r/build/bin/llama-omni-server"
test -s "$r/build/compile_commands.json"
test -s "$r/build/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/objects1.rsp"

# v1 和 v2 的 ldd 校验会检查剪枝库路径，即使最终只运行完整版也要准备此库。
bash pruned-lt05/tools/ragged_build.sh
cp "$r/pruned-lt05/libllama.so.0" "$rt/pruned-lt05/libllama.so.0"
```

剪枝库独立存放，不覆盖 `build/bin/libllama.so.0`。脚本预期上游链接目标名为 `libllama.so.0.0.1`，请保留基础脚本的 `LLAMA_BUILD_NUMBER=1`。若 Windows 使用另一份 `realtime/`，还需将该库同步到对应的 `pruned-lt05/`。编译库不生成剪枝 GGUF。若要另行裁剪，`pruned-lt05/tools/prune_gguf.py` 还依赖原始 GGUF、Python gguf 包和 `outputs/full/activity/media.npz` 中的 128 题统计。下文的 100 题先验不适用于这一步。

## v1 至 v5

```bash
cd "$rt/perf-lab"
bash build.sh                                      # v1 持久池、MMQ、FC
python3 -B fc/build_http.py                        # 生成流水线所需的 ws_handler.cpp
test -f "$r/perf-cutlass/cutlass/include/cutlass/arch/mma_sm61.h"
BUILD_AV_PIPELINE=1 bash build-v2.sh               # v2 图、路由、融合、预编码服务
python3 -B pipeline/test_cpu.py
bash stream/build.sh                               # v3
python3 -B duplex/build.py                         # v4
python3 -B next/head.py                            # v5 正式解码库
python3 -B next/gpu/release.py                     # v5 正式 GDN 库
python3 -B next/gpu/verify_release.py
```

`next/build.py` 用于提前拼接等试验。完整版 v5 入口复用 `perf-head5` 和 `perf-gdn5`，无需另编 `full-v5/attention` 或 `hot-v5` 的探针。

## v6 至 v8

v6 的 `plans.py` 同时读取 CSV 和 NPY。若缺少 NPY，下面从已发布的聚合计数生成它。该转换仅恢复数据格式，不能独立验证原始逐 token 记录。

```bash
cd "$rt/perf-lab"
python3 -B - <<'PY'
from pathlib import Path
import csv
import numpy as np

dst = Path("hot-v5/results/prior.npy")
if not dst.exists():
    with open("hot-v5/history/prior.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40 * 256
    assert all(divmod(i, 256) == (int(a["layer"]), int(a["expert"]))
               for i, a in enumerate(rows))
    counts = np.array([int(a["hits"]) for a in rows], dtype=np.int64).reshape(40, 256)
    assert np.all(counts.sum(axis=1) == 89552 * 8)
    dst.parent.mkdir(exist_ok=True)
    np.save(dst, counts, allow_pickle=False)
PY
mkdir -p "$r/pruned-lt05"
bash hot-v6/build.sh                               # 热槽计划、运行时与核查程序
bash hot-v7/build.sh                               # CPU packed6、GPU 热专家及调度
bash decode-v8/build.sh                            # 单步 CPU 与工具解码
```

v8 可加 `--gpu` 构建额外 CUDA 实验库。v12 沿用 v7 的热专家 CUDA 对象。

## 可选的 v9 至 v11 独立实验

```bash
cd "$rt/perf-lab"
bash handoff-v9/build.sh
bash still-v10/build.sh
bash sm-v11/build.sh
bash sm-v11/runtime.sh
python3 -B sm-v11/gdn/build.py
bash sm-v11/gdn/check.sh build
```

v9 使用 v8 和 v7。v10 直接基于 v6 解码源码与 v7 运行时。v11 的双行热专家与单槽 GDN 状态直读可以分开构建。

## v12

```bash
cd "$rt/perf-lab"
bash rt-v12/rebuild.sh
test -s "$r/perf-rt-v12/libomni.so"
test -s "$r/perf-rt-v12/libhot_v6.so"
test -s "$r/perf-rt-v12/wide.tsv"
test -s "$r/perf-sm-v11/gdn/libllama.so.0"
```

该脚本把 v10 静帧处理应用到 v8 解码源码，重编 v11 的 GDN 库，复用 v6 的 `two.tsv`、v7 的 CUDA 对象和 v8 的 CPU 库，并执行热槽预算测试。若遇到源码匹配、时间戳或链接检查失败，请先核对上游基线、编译选项和前置产物。切换上游版本或工具链后需重建依赖链。

## 运行边界

- [剪枝版 v1 至 v5](pruned-lt05/README.md)使用单独的剪枝权重和分层专家库。完整版 v5 起使用未剪枝 Q4_K_M。冷热专家路径假定每层 256 个专家。
- [v12 启动与回放](perf-lab/rt-v12/README.md)需要 `realtime/MiniCPM-o-5_5-gguf/` 下的 `MiniCPM-o-5_5-Q4_K_M.gguf`、`audio/` 和 `vision/`。在 `~/minicpm55/cua-run/weights/` 为这三项分别建立同名符号链接，不放入 TTS 或 token2wav 目录。启动脚本核对文件身份及 32768 上下文。
- Windows 网关另需安装兼容的 CPM-o Desktop 和提供 `node:module` 的 `registerHooks` 接口的 Node.js。首次 `session.init` 才加载权重。请用真实音视频回放核验输出与帧延迟，构建成功和 `/live` 响应只能确认相应环节。
