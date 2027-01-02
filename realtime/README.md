# MiniCPM-o 5.5 实时推理 · v12

本目录是 [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni/tree/de250a94fbeb31711891e702b12963002bf676a7) 的下游实验。目标是每秒连续接收一段语音和一帧视频，返回文字或工具调用。测试机使用 Ryzen 9 9900X、RTX 4060 Ti 16 GiB、Windows 与 WSL Ubuntu。

历史按保存的源码、实验记录和依赖关系重新整理。标签表示可追溯的阶段快照。部分公共脚本仅保留后期兼容版本，无法保证与当时机器上的逐字节状态一致。下表列出截至本标签的各阶段，其中包含未部署的候选方案。

## 从这里开始

1. 阅读[构建顺序及先决条件](BUILD.md)。单独执行 v12 的 rebuild.sh 需要早期构建产物。
2. 按 [v12 启停指南](perf-lab/rt-v12/README.md) 配置完整 Q4_K_M、音频与视觉编码器和 32768 上下文。日常入口为 [start.sh](perf-lab/rt-v12/start.sh) 与 [stop.sh](perf-lab/rt-v12/stop.sh)。
3. [回放说明](perf-lab/rt-v12/client/README.md) 和 [计时汇总](perf-lab/rt-v12/results/summary.csv) 分别说明输入条件与测量口径。工具用例只记录模型输出。延迟取决于显存预算、提示、输入节奏和平台。

v12 的热槽只覆盖前 27 层中一部分路由专家。初始布局取自历史路由计数，实际槽数在初始化时按显存预算裁减，运行中再按帧更新槽位内容。其余必要权重由 CPU 或常驻 GPU 层提供。没有启用独立 ASR、TTS 和 token2wav。v9 的交接试验和 v11 的双行实验不在默认路径。

## 各版本

| 标签 | 本阶段内容 | 说明 |
|---|---|---|
| [v1](https://github.com/TriDefender/llama.cpp-omni/tree/v1/realtime) | 剪枝模型分层加载、MMQ、VNNI、持久 CPU 线程池、工具边界处理及早期 Nsight 分析 | [记录](perf-lab/README.md) |
| [v2](https://github.com/TriDefender/llama.cpp-omni/tree/v2/realtime) | CUDA Graph、CUTLASS 内核、top-8 路由、跨设备传输和融合归并 | [记录](perf-lab/V2.md) |
| [v3](https://github.com/TriDefender/llama.cpp-omni/tree/v3/realtime) | 流式预编码、词表压缩、小批次解码及整数矩阵乘试验 | [记录](perf-lab/stream/README.md) |
| [v4](https://github.com/TriDefender/llama.cpp-omni/tree/v4/realtime) | 全双工工具校验、绿屏反应回放、长提示与实时性能分析 | [记录](perf-lab/duplex/README.md) |
| [v5](https://github.com/TriDefender/llama.cpp-omni/tree/v5/realtime) | 支持完整 Q4_K_M、GDN 专用内核、边界输出头和专家统计 | [记录](perf-lab/next/README.md) |
| [v6](https://github.com/TriDefender/llama.cpp-omni/tree/v6/realtime) | 按实测路由初始化热槽，CPU 冷专家和 GPU 热专家协同计算 | [记录](perf-lab/hot-v6/README.md) |
| [v7](https://github.com/TriDefender/llama.cpp-omni/tree/v7/realtime) | CPU 权重打包、GPU 热专家内核、按原路由顺序合并返回值 | [记录](perf-lab/hot-v7/README.md) |
| [v8](https://github.com/TriDefender/llama.cpp-omni/tree/v8/realtime) | 实时单步解码与工具候选验证，保留未采用的对照实验 | [记录](perf-lab/decode-v8/README.md) |
| [v9](https://github.com/TriDefender/llama.cpp-omni/tree/v9/realtime) | 跨设备交接、异步传输与等待测量，实验入口独立 | [记录](perf-lab/handoff-v9/README.md) |
| [v10](https://github.com/TriDefender/llama.cpp-omni/tree/v10/realtime) | 静止视频帧复用与跳帧保护，保留语音输入及定期刷新 | [记录](perf-lab/still-v10/README.md) |
| [v11](https://github.com/TriDefender/llama.cpp-omni/tree/v11/realtime) | 单 token GDN 状态直读、双行 CUDA 热专家对照 | [记录](perf-lab/sm-v11/README.md) |
| [v12](https://github.com/TriDefender/llama.cpp-omni/tree/v12/realtime) | 按可用显存分配 522 至 797 个热槽，整合 v8、v10 和 v11 的已选路径 | [记录](perf-lab/rt-v12/README.md) |

## 复现范围

- 代码布局沿用本地工作目录。示例中的 `D:\llama-omni-models` 对应本目录，WSL 上游源码与目标文件分别放在 `~/minicpm55/partial` 和 `~/minicpm55/build`。历史路径仅用于说明运行布局。
- [基础构建](bootstrap/build.sh) 和 [剪枝工具](pruned-lt05/tools/) 随源码提供。剪枝按每层专家活跃率筛选，保留 7038 个候选专家和 top-8。缺少原始路由记录时，可使用 [expert-ids.csv](pruned-lt05/expert-ids.csv) 恢复筛选计数。剪枝版和完整版的库路径与模型配置必须匹配。
- [网关](runtime/gateway.cjs) 依赖本地 CPM-o Desktop 的兼容安装。它读取自行提供的 `runtime/reference.wav`。历史完整模型启动器和运行时所需的 WSL 入口在 [runtime/wsl](runtime/wsl/) 中。主网关端口为 8066，推理后端为 19095。
- 仓库不分发模型权重、音视频样本、桌面应用、个人配置、原始会话、二进制库或第三方依赖。部分历史报告引用仅本地保留的原始数据。公开结果包括测量表、校验摘要及早期去除事件内容的 metrics.jsonl。需要原始请求和媒体的重放用例需自行准备输入。Desktop 工具定义可按 [生成说明](perf-lab/fc/README.md) 在本地导出。
- 需要额外用例时设置 `OMNI_CUA_FULL` 和 `OMNI_CUA_WORK` 指向本地评测输出与工具目录。WSL 调用 Windows Python 时可用 `WIN_PYTHON` 指定可执行文件。使用历史脚本前核对端口和活动会话。

另见[完整版 v5](perf-lab/full-v5/README.md)、[历史路由统计](perf-lab/hot-v5/history/README.md)及[剪枝版切换说明](pruned-lt05/README.md)。
