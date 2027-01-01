# MiniCPM-o 5.5 Q4_K_M · 分层物理剪枝实验版

本机文件位于 `D:/llama-omni-models/pruned-lt05/MiniCPM-o-5_5-Q4_K_M-pruned-lt05-7038.gguf`。原权重与原网关配置保持独立。此版用于本地验证体积、专家路由和模型质量。尚未对剪枝权重重跑 128 个 MiniWoB++ 环境。

## 连续会话优化版

本机的 `run_realtime.sh` 默认启用 [v5 全双工配置](../perf-lab/next/README.md)，沿用剪枝 GGUF、音视频输入编码器和 `context.txt`。使用 10 线程持久池、GPU 主干、前 16 层 CPU 路由专家、AVX512-VNNI 和 SM89 专用 CUDA 算子。此处 `-ngl 41` 配合 `-ncmoe 16`，需要 CPU 和 GPU 共同推理。直接运行 `run_pruned.sh` 的默认参数保留。

单实例空闲并停止后，在 PowerShell 运行下列命令。若 8066 已在监听且上下文没变，无需重启网关。

```powershell
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/pruned-lt05/run_realtime.sh
```

前台运行时用 Ctrl+C 停止。对于本次已在后台启动的优化版，先结束 Desktop 会话，再运行以下命令。它会核对进程、模型目录、端口、空闲状态，只停止优化版后端。

```powershell
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/pruned-lt05/stop_realtime.sh
```

回退至 v4 使用 `wsl -d Ubuntu --exec env PRUNED_RT_VERSION=4 bash /mnt/d/llama-omni-models/pruned-lt05/run_realtime.sh`。回退至 v3 使用 `wsl -d Ubuntu --exec env PRUNED_RT_VERSION=3 bash /mnt/d/llama-omni-models/pruned-lt05/run_realtime.sh`。恢复交接时的 26 层配置使用 `wsl -d Ubuntu --exec env PRUNED_PORT=19095 PRUNED_NGL=26 bash /mnt/d/llama-omni-models/pruned-lt05/run_pruned.sh`。不要同时启动两个模型实例。参见[实测报告和重建说明](../perf-lab/README.md)。

## 原有入口

本机使用 WSL Ubuntu 和已编译的 llama-omni。保留 GGUF、libllama.so.0、chat、run_pruned.sh、Start-Pruned.ps1 在同一文件夹。原版引擎以全局 expert_count 初始化所有层，会遇到形状不符。应使用本目录的加载脚本。加载库只在这个进程中生效。当前变体不适配 LES 专家缓存。

在 PowerShell 中到模型所在目录运行。第一条命令做 CPU 文本测试，第二条在独立进程前台启动推理后端，按 Ctrl+C 退出。按需执行其中一条。服务启动依赖本机 Ubuntu 原有的 build/bin、CUDA 12.8 和视觉、音频输入编码器。脚本依赖本机安装路径，不能单独复制 GGUF 到原版引擎。

```powershell
cd 'D:/llama-omni-models/pruned-lt05'
./Start-Pruned.ps1 -Mode text -Prompt '17 + 25 = ?'
./Start-Pruned.ps1
```

剪枝版服务的上下文由同目录的 `context.txt` 控制，填一个 8192 到 131072 之间的 256 的倍数，保存后重启后端和网关。默认卸载 8 层到 GPU。

Desktop 使用 19095。在第一个 PowerShell 窗口执行 `wsl -d Ubuntu --exec env PRUNED_PORT=19095 bash /mnt/d/llama-omni-models/pruned-lt05/run_pruned.sh`，在第二个窗口用 `Invoke-RestMethod http://127.0.0.1:19095/live` 确认 status 为 ok，再执行 `node D:\llama-omni-models\runtime\gateway.cjs`。核对 Ready 行的 context 和模型窗口一致。停服务时先在网关窗口按 Ctrl+C，再在模型窗口按 Ctrl+C。

上面的 Start-Pruned.ps1 默认监听测试端口 127.0.0.1:19096。此处为引擎直接接口。原网关端口和 Desktop 连接按原配置使用。音视频测试时需在请求中设置 use_tts=false 并沿用原来的 Omni 初始化流程。可参考 test_omni.py，其 init 和测试样本路径为本机 WSL 环境。脚本在 pruned-lt05/weights 下引用本机已有的 audio、vision，未加载 TTS。

## 剪枝和验收

- 统计 128 题排除固定提示后的 115,433 个前向位置。每层删除被选中次数乘以 200 小于 115,433 的专家，等价于最多 577 次，含零次。分层统计，旧 ID 保持升序，重新紧凑编号。
- 路由专家总数从 10,240 减至 7,038，每层 133～237。每个位置每层仍选 8 个专家，共享专家保留。每层同步压缩路由矩阵的输出行和三个 routed FFN 张量的专家轴，保留已有量化块。无重训练或重新量化。主 GGUF 从 21,166,323,776 减到 15,060,928,416 字节。所有 160 个修改张量逐专家比较，573 个其余张量逐字节比较，元数据、对齐和文件校验完成。
- GGUF 元数据保留 qwen35moe 架构，expert_count 设为每层数量的上界。pruning.experts_per_layer 存各层真实宽度。加载库依据这些宽度加载每层张量并构建 MoE 算子。补丁与源码在配套包中，未替换原安装目录中的库。SHA-256 为 `39da7dddef765bf4af929a220ce96f4685f81f980653bfb4c578b50fd618e3f6`。
- CPU 校验包含 13 个位置、40 层，每组八个 ID 互不重复且归一化权重和接近 1，4,160 次选择均可映射到保留的原始 ID。映射详见 expert-ids.csv 和 mapping.json。route-check.csv 同时保存新旧 ID。
- 同一加载库、CPU、贪心、相同问句及模板下，原版与剪枝版都正确回答 Paris 和 42。地球介绍题原版在 10 个 token 后正常结束，剪枝版出现循环重复，到 48 个 token 上限才停。详见 reference.out 和 qa.out。原有路由记录中，本次删除的专家占任务阶段路由权重的 1.59%，占固定提示预填充权重的 9.62%。这一分布仅反映用于决定删除名单的原始轨迹。
- 独立 CUDA 混合推理接受了图像和 Kokoro 英文指令，视觉生成 5 组输入，语音生成 18 个位置，模型返回文本。测试验证了载入与解码通路。未测速度提升、准确率保持率或长期稳定性。
