# v5 加载未剪枝版 MiniCPM-o 5.5

本机独立启动入口，保留现有剪枝版的默认配置。完整版指原始 Q4_K_M 语言权重（21,166,323,776 字节，约 19.71 GiB），40 层各 256 个候选专家，每 token 每层激活 8 个。使用配套的音频和视觉输入编码器。未开启专家路由记录、独立 ASR、TTS 或 token2wav。没有进行全 GPU 放置、全精度或语音输出测试。

## 切换方法

沿用本机 WSL Ubuntu 现有目录和编译产物。两套配置共享 19095 端口、32768 上下文和 8066 网关，不能同时运行。先结束使用中的会话。下面的停止命令只接受目标配置且服务空闲。若返回错误，先核对当前运行的版本。

从当前剪枝版切到完整版，在 PowerShell 运行以下命令。

~~~powershell
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/pruned-lt05/stop_realtime.sh
if ($LASTEXITCODE -eq 0) {
    wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/perf-lab/full-v5/start.sh
}
~~~

如果已经没有运行中的后端，直接运行 [start.sh](start.sh) 对应的 wsl 命令。保持启动窗口打开。首次 session.init 才加载模型，服务就绪后需要等待首次初始化。保留已在运行的网关。网关未运行时，在后端就绪后用另一个 PowerShell 窗口执行 `node D:\llama-omni-models\runtime\gateway.cjs`。

从完整版切回剪枝版，在另一个窗口执行下列命令。

~~~powershell
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/perf-lab/full-v5/stop.sh
if ($LASTEXITCODE -eq 0) {
    wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/pruned-lt05/run_realtime.sh
}
~~~

## 配置与故障排查

- 未剪枝权重由原版 `build/bin/libllama.so.0` 加载，使用 `~/minicpm55/cua-run/weights` 中指向 D 盘的 GGUF、audio、vision 三个链接。启动脚本核对这些路径，使用 v5 的 perf-head5、perf-gdn5、perf-glue/fusion、perf-pool 和 perf-pipeline，不启动原来的路由采集器。
- GPU 主干，`-ngl 41 -ncmoe 27 -t 10 -c 32768 -b 1024 -ub 512 --no-op-offload`。前 27 层的路由专家放在 CPU。按 GGUF 张量大小估计，若沿用剪枝版前 16 层的分配，GPU 权重会增加约 4 GiB。27 层是本机验证的分配，未经全参数扫描。
- **完整版额外使用 `-fa off`**。原有配置完成短指令和翻译后，约 5400 初始位置的绿屏回放遇到 CUDA 非法内存访问。[最初日志](results/initial/run1.log)及[关闭 CUDA Graph 后的日志](results/initial/nograph.log)均报错。同步启动将报错点定位至 [launch_fattn<256, 4, 8>](results/initial/blocking.log)。关闭 Flash Attention 后保留 CUDA Graph。没有确定底层越界的具体机制，也没有改动剪枝版的注意力路径。
- 临时排查用的内存副本与源文件的 SHA-256 一致，已清理。实验性回放 `faoff_*` 和 `ng_*` 使用该副本，不用于正式启动延迟对比。

## 2027-01-01 正式回放

RTX 4060 Ti 16 GiB、Ryzen 9 9900X，Windows 8066 网关连接 WSL 19095。以正式脚本从 D 盘加载，7 个连续会话共 78 帧，先后为短指令、无工具翻译、绿屏、16 帧 Desktop、两次短指令和 30 帧 Desktop。1 Hz 独立发送 JPEG 与音频，关闭音频输出，不等待上帧提交。工具回放未回填结果，也没有执行真实点击。使用先前剪枝版 v5 同样的 7 个输入作参照。两边的运行时间、GPU 放置、注意力路径与模型返回内容有差异，不能把时延变化只归因于剪枝。

| 指标 | 完整版，10240 专家 | 剪枝版，7038 专家 |
|---|---:|---:|
| 首次会话初始化 | 112.86 秒 | 84.46 秒 |
| 短指令，输入到完整坐标调用，3 次中位 | 2.14 秒 | 2.27 秒 |
| 绿屏变色到 press_button | 781 ms | 712 ms |
| Desktop 46 帧，提交中位数 | 409 ms | 381 ms |
| Desktop 46 帧，提交 P95 | 905 ms | 797 ms |
| Desktop 46 帧，最慢提交 | 944 ms | 819 ms |
| Desktop 6 次工具完成中位数 | 899 ms | 789 ms |

- 7 个会话均完成。6 帧提交超过 1 秒，包括三次短指令的第 2 帧、翻译前两帧以及绿屏会话第 4 帧。日常 Desktop 的 16+30 帧全部在一秒内完成。完整 30 帧会话初始为 5323 个位置，最终为 6487 个位置。没有测试接近 32768 上限的情形。
- 完整版 3 次坐标调用均为 click(158,850)。英译中通过 response.spoken.delta 产生“点击按钮。”，对应结束事件本身没有带完整文本。绿屏第 8 帧首次出现绿色，当帧收到唯一的 press_button。Desktop 回放中完整版返回 click_me，剪枝版返回 click_button。这些调用用于计时，不能证明动作会实际命中或模型精度优劣。未重跑 128 题。
- 每 500 ms 采样整卡显存，峰值已用 14997 MiB，最低剩余 1111 MiB。数字含桌面和其他应用，无法排除采样间的短时波动。
- [每会话对照表](results/compare.csv)、[后端逐帧耗时](results/normal.log)、[显存记录](results/gpu.csv)。可在本目录用 `python3 -B compare.py` 离线重建对照表。

### 复测命令

确认完整版后端启动、网关无活动连接、显卡没有其他重负载后，从本目录在 PowerShell 运行下列命令。要保存记录，输出到单独文件，保留原始测试数据。

~~~powershell
foreach ($sample in 'short','text','green','desk','short','short') {
    python -B ../live26/replay.py $sample --run --pipeline
    if ($LASTEXITCODE -ne 0) { throw "Replay failed" }
}
python -B ../stream/check.py --run --expect-pipeline --desktop --cycle --silent 3 --repeat 7 --seconds 30 --no-reply
~~~
