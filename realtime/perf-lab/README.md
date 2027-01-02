# MiniCPM-o 5.5 剪枝版实时运行时

[未剪枝 Q4_K_M 的 v5 启动和复测](full-v5/README.md)使用前 27 层 CPU 路由专家，关闭 Flash Attention。剪枝版默认配置不变。

[本机 26 层与 v4 最新瓶颈实测](live26/README.md)包含 Nsight 内核时间、串行等待、绿屏和翻译的非语音预算对照。

**实时入口默认使用 v5**。请先看[全双工预填充与解码、Nsight 和回退](next/README.md)。第四版记录[全双工工具核验、回放与回退](duplex/README.md)。[第三版](stream/README.md) 记录下一帧预编码、词表压缩和稀疏内核对照。[第二版](V2.md) 记录 CUDA Graph、CUTLASS、top-8 路由和专家传输。下文记录第一版，重现下面的启动配置请加 `PRUNED_RT_VERSION=1`。

本机实测于 2026-12-31 至 2027-01-01。环境为 Windows、WSL Ubuntu、Ryzen 9 9900X、RTX 4060 Ti 16 GiB。所有运行均使用相同的 7038 专家剪枝 GGUF、修改过的分层专家加载库、32768 上下文和 10 个 CPU 线程。性能测试未开启专家路由记录，未操作真实桌面。

## 第一版部署验收

最后一次更新在受限解码且工具列表为空时移除了工具调用起始标记，保留文字和思考选项。正常有工具时不改变选项。切换前后均使用 D 盘剪枝权重，未加载独立 ASR、TTS 或 token2wav。Desktop 前台模型和搜索开关保留为关闭，向量服务 `http://localhost:8000/v1/embeddings` 已用合成文本验证，Jina 返回 1024 维向量。

| 最终复验 | 结果 |
|---|---|
| [单工具，显式关闭 TTS](results/final-short/sessions.jsonl) | 冷启动 84.17 s，首次输入到调用 2.53 s。后续 4 次初始化中位数 1.42 s，首单元 0.623 s，输入到调用 2.513 s，合计 5/5 返回相同坐标。整卡峰值 14272 MiB。 |
| [无工具翻译](results/final-text/sessions.jsonl) | 两次都收到“点击按钮。”，无工具事件。默认非语音预算下，前两单元分别需要约 2.6–2.7 和 1.9–2.1 秒，随后恢复。 |
| [7 工具 Desktop 轮换图片](results/final-desktop/sessions.jsonl) | 初始化 11.29 s，12 个静音单元均在一秒内完成，耗时中位数 0.460 s，最大 0.784 s。 |
| [恢复单工具](results/final-return/sessions.jsonl) | 客户端省略 use_tts，仍只返回文字和调用，两轮输入至调用 2.446、2.496 s，坐标均为 (158,850)。 |
| [纯文字预算试验](results/text-budget1/sessions.jsonl) | 只在该请求把两类非语音预算都设为 1。两轮仍都返回“点击按钮。”，无工具事件。14 个单元最长 0.853 s。 |

相对交接配置的 11.342 s，最终 4 次短热会话的中位数为 2.513 s，约快 4.51 倍。纯文字[低预算示例](fixtures/translate-fast.json)仅在这条英译中指令上验证。它可能影响复杂回答，不能用于推断其他任务的质量。没有缩短 Desktop 工具会话的预算。旧的 60 单元和 12 秒有声数据采集于加入空工具保护前，保护对非空工具列表直接返回。

## 第一轮部署与交接配置的对照

短提示通过现有 8066 网关送入一张 640×840 截图和一段 16 kHz 语音。初始 KV 407，首单元后 443，工具调用出现在第二个单元。计时从第一次发送前持续到收到 `response.tool_call.done`，不含初始化。两组均从 D 盘相同模型加载，无 Nsight 或逐 token 跟踪。原进程已加载，优化版的首次初始化单列。原组显式传递 `use_tts=false`，优化版省略该字段，验证网关自动补全。

| 热会话指标 | 交接配置，3 次 | 优化配置，5 次 |
|---|---:|---:|
| 初始化中位数 | 3.013 s | 1.494 s |
| 首单元中位数 | 2.556 s | 0.677 s |
| 输入到调用中位数 | 11.342 s | 2.637 s |
| 从输入到调用的范围 | 11.321–11.673 s | 2.539–2.768 s |
| 整卡显存峰值，含其他应用 | 15432 MiB | 14271 MiB |

优化版冷启动 84.38 s，首次输入到调用 2.650 s，首次和后续 5 次均收到 `click(x=158,y=850)`。单个工具指令热会话中位耗时下降 76.7%，相当于约 4.30 倍速度。首次从 Windows 盘加载模型仍慢。整卡占用受其他桌面进程影响，显存数值包含冷启动采样。明细见[原进程](results/live26/sessions.jsonl)、[优化版](results/deployed/sessions.jsonl)和[汇总 CSV](results/summary.csv)。

## Desktop 提示和实时输入

用安装包自带的前台提示构造函数生成中文离线样本，含 7 个工具，固定时间和会话 ID，仅使用默认信息，未接入个人记忆或真实屏幕。按本机配置设置为 latency 和 constrained_decoding。起始 KV 5323，后端提示预填充包含在初始化内。该模板不含 click。

| 运行 | 输入 | 初始化 | 收到提交的耗时 |
|---|---|---|---|
| [desktop-paced](results/desktop-paced/sessions.jsonl) | 2 轮 × 30 秒静音，每秒轮换 6 张图中的一张 | 11.51 / 10.90 s | 中位 0.473 s，P95 0.600 s，最大 1.462 s |
| [desktop-speech](results/desktop-speech/sessions.jsonl) | 12 秒，含一句 Kokoro 英语指令和同一张图 | 11.22 s | 中位 0.471 s，最大 1.377 s |
| [after-long](results/after-long/sessions.jsonl) | 长提示后切回短提示，3 轮 | 中位 1.47 s | 输入至调用中位 2.773 s |

60 个静默单元中，59 个在一秒内完成。每次均收到 64 个视觉 token、0 个 TTS token，状态为 listen 和 no_action。后端 metrics 中位数 470 ms，最大 553 ms。客户端最高的 1.462 秒对应后端 535 ms，下一次提交晚了 462 ms，再下一次已追平。12 秒含语音样本另有一次客户端 1.377 秒、后端 456 ms 的延迟。两次额外等待均未定位到具体环节，不能保证每个单元都实时。测试客户端按一秒节拍串行提交，落后时等待上一条完成，未模拟并发发送或实际捕获桌面视频。

带语音的 Desktop 样本中模型说“点击按钮已触发。”，并未发出任何工具调用。短工具指令批次只代表服务延迟，真实任务效果还需另测。另两个简短无工具提示分别出现过不完整文本和没有文字响应，模板和模型质量都会影响表现。

## 降速定位与实现

1. 同一个模型复用时，系统提示在不同 HTTP 线程执行。原版的 OpenMP 工作组会在请求结束后保留。连续三次会话中，进程的推理期线程数从 52 增至 61、70。Nsight 诊断中，每个 OpenMP 组仍有 10 个线程，但单步 CPU 图段的进程自愿切换从 1.37 次升至约 9907 次。在不加载 GPU 的屏障实验中也可复现这一变化。详见 [Nsight 报告](nsight/REPORT.md)。
2. [持久池构建脚本](build_pool.py)为每个 CPU 后端维护一个 ggml 原生工作池，按需扩容，随后端释放。调用者如果已提供线程池则优先复用。HTTP 线程变化不再引发工作组累积。只换线程池的 26 层试验，四次调用依次为 3.676、3.426、3.618、4.394 秒。同样使用临时内存盘的原 OpenMP 版本仍从 3.902 秒降速到 12.131 秒。
3. 稠密主干和注意力放 GPU。通过 `-ngl 41 -ncmoe 19 --no-op-offload` 让前 19 层的路由专家在 CPU 常驻并就地计算，其他层由 GPU 处理。单个 81 token 输入的主机到显卡传输中位数从 2999.67 降至 96.92 MiB。原有 top-8 路由、候选专家、量化块和上下文均保持。历史路由统计下每层缓存 16 个热点专家的全命中率仅 2.43%，本版没有额外复制热点专家。
4. CPU 上的 Q4_K 专家使用 AVX512-VNNI。GPU 对 top-8、2048 与 512 之间的 Q4_K/Q6_K 分组矩阵乘使用 SM89 的 16 列窄分块，复用 ggml 的解包和 Tensor Core 运算。单算子对照和适用范围见[内核说明](kernels/README.md)。没有引入 CUTLASS 或推测不同轮次可以共享注意力状态。
5. FC 受限解码在无 TTS、上下文余量足够时，将明确决定的结束符和两个固定协议 token 一起前向。保持原协议顺序和历史更新。静默监听的 6 个 token 分为两个批次，仍按同一条因果序列计算。详见[协议与回归测试](fc/README.md)。有普通自回归内容的单元仍然需要逐步生成。

## 性能比较与边界

测试不同调度方案时临时使用了相同 SHA-256 的 WSL 内存盘副本，以减少重载时间。各方案按顺序单实例运行，不能将临时副本的 11–13 秒加载时间当成日常启动速度。下表为短样本的第 2、3 轮中位数，样本量只够选择部署候选。实验版本开启了 FC 诊断日志，和正式部署分开统计。

| 运行目录 | 主要差异 | 输入到调用 |
|---|---|---:|
| hybrid26 | 26 层、持久池、CPU/CUDA 专用算子、FC 合并，默认算子卸载 | 3.154 s |
| local26 | 26 层，关闭 CPU 算子临时卸载 | 2.872 s |
| moe26 | 26 层，只让 CPU 专家就地计算 | 2.866 s |
| moeplain | 同 moe26，关闭 FC 合并 | 3.044 s |
| trunk19 | GPU 主干，前 19 层专家在 CPU，开启合并 | 2.648 s |

数值和行为有边界。独立算子测试与各自基线逐元素相等。改变 CPU/GPU 分配或批量会改变舍入和生成结果，例如 moeplain 三次返回 x=161。强制点击的单工具提示在部分静音对照中也发起调用，见带 listen 后缀的实验目录。测试只记录调用，没有执行点击、没有统计真实命中，不能推断语音理解准确率。未重跑 128 题正式基准。

## 启动和复现

日常启停和恢复原配置见[运行说明](../pruned-lt05/README.md)。原始 WSL 源码和 build 目录保持不变。构建脚本使用现有编译参数和对象文件，只生成独立库。仅在需要重建时运行以下命令。若原有 llama.cpp-omni 版本改变，须一并检查分层剪枝库和扩展库的 ABI。

```powershell
wsl -d Ubuntu --exec bash /mnt/d/llama-omni-models/perf-lab/build.sh
```

以下脚本从 D 盘工作区根目录运行，依赖本机 Python 的 numpy、requests、websocket-client 和 psutil。需要 8066 网关与 19095 后端已启动且没有其他会话。每轮使用新目录名。样本复制自交接工作区，已逐文件比对。所有工具调用只接收不执行。

```powershell
python perf-lab/bench.py check1 -n 6 --omit-tts
python perf-lab/bench.py check2 -n 2 --policy perf-lab/fc/desktop-policy.json --latency --omit-tts --silent 30 --listen-only --cycle --pace
python perf-lab/bench.py check3 -n 2 --policy perf-lab/fixtures/translate.json --omit-tts --tail 5
python perf-lab/bench.py check4 -n 2 --policy perf-lab/fixtures/translate-fast.json --omit-tts --tail 5
python perf-lab/report.py
python perf-lab/verify_results.py
```

`verify_results.py` 对本次留存结果执行离线检查，不启动服务。`compare.py` 用于单独安排的后端切换实验，运行前应让 19095 空闲且无人监听，并保留 8066。它只停止自己启动且带随机试验标记的进程。临时内存盘已释放，复跑将从 D 盘加载。若使用 moe26 或 moeplain 变体，额外执行 `python3 kernels/build_sched.py` 构建专用调度库。

汇总中的 mean_s 与 p95_s 以单元为单位。工具样本含首次 committed 单元与第二段到提前返回调用的时间，不能与纯监听单元直接比较。每个 session 的完整输入到调用耗时见 sessions.jsonl。前期脚本在最后一次 committed 后立即关闭，可能缺最后一个 metrics，后期监听测试已保留末条指标。metrics 通过 input_id 对应，避免异步 unit_index 偏一。
