# MiniCPM-o 5.5 双工工具调用实验

## 纯文本会话的工具限制

在 FC 受限解码路径，如果本轮解析出的工具列表为空，[no-tools.h](no-tools.h) 在采样之前移除 `ToolCallStart`。它保留普通文字、思考、无动作、结束符，以及所有框架选项。有工具列表的会话原样通过。这一改动只阻止空列表下产生虚构调用，工具非空时仍需由客户端核查工具名、参数和任务目标。

旧版本收到不含工具的英译中任务，两个回合均输出“点击按钮。”，同时产生无效的 `response.tool_call.done`。两次均解析失败，不能列为有效调用。原记录位于 [translate](../results/translate/sessions.jsonl)，更新后的结果位于 [final-text](../results/final-text/sessions.jsonl)。

## 释放 HTTP 初始化线程的 OpenMP 工作组

`build_http.py` 只重新编译 `ws_handler.cpp`，把独立可执行文件放在 `~/minicpm55/perf-fc/http/llama-omni-server`。它可以单独使用，和下方的边界合并补丁互相独立。

原有请求处理线程会在连接结束后返回 HTTP 池，后续请求可能分配给另一个线程。每个执行系统预填充的线程都可能留存一个 OpenMP 工作组。此变体只在 FC 且关闭 TTS 的会话，在系统预填充后、激活会话前，从原请求处理线程调用 `omp_pause_resource(omp_pause_hard, omp_initial_device)`，也覆盖初始化失败的提前返回路径。未改模型、KV、采样或解码逻辑。

WSL 本机 libgomp1 14.2.0 的宿主端实现读取当前线程的工作组，退出并回收其工作线程，同时更新全局线程计数。参见 [GCC 14.2.0 的 gomp_pause_host](https://github.com/gcc-mirror/gcc/blob/releases/gcc-14.2.0/libgomp/team.c#L1006-L1052)。不同 OpenMP 实现需要另测。

```bash
cd /mnt/d/llama-omni-models/perf-lab/fc
python3 build_http.py
c++ -O2 -fopenmp -pthread -std=c++17 test_http.cpp -o ~/minicpm55/perf-fc/http/test-http
OMP_DYNAMIC=false OMNI_HTTP_OMP_TRACE=1 ~/minicpm55/perf-fc/http/test-http
```

本机纯 CPU 隔离测试逐个检查系统线程 ID。连续 12 次创建并释放的 9 个本组 worker 均退出，另一个常驻 pthread 的 4 个 worker 原线程 ID 保持不变且能再次执行并行区。该测试不加载模型。

下面的纯 CPU 微基准用独立的常驻请求线程模拟每轮预填充，再在新线程上测 10 线程并行区的同步耗时。每轮测 5 批，每批循环 200 次，报告每次同步的中位耗时，包含摊薄后的并行区起止开销。

```bash
cd /mnt/d/llama-omni-models/perf-lab/fc
c++ -O2 -fopenmp -pthread -std=c++17 barrier.cpp -o ~/minicpm55/perf-fc/http/barrier
for i in 0 1 0 1; do
    OMP_DYNAMIC=false OMNI_HTTP_OMP_RELEASE=$i ~/minicpm55/perf-fc/http/barrier
done
```

| 本机 24 vCPU 测试 | 第 1 轮 μs | 第 2 轮 μs | 第 3 轮 μs |
|---|---:|---:|---:|
| 保留工作组 A | 0.976 | 187.036 | 162.600 |
| 释放工作组 A | 0.493 | 0.684 | 0.533 |
| 保留工作组 B | 0.623 | 218.702 | 177.172 |
| 释放工作组 B | 0.734 | 0.736 | 0.535 |

这里没有载入模型或使用 CUDA，只能量化线程组保留对同步成本的影响。整机推理延迟请以音视频基准为准。

使用时只更换启动命令最终的后端可执行文件路径，继续沿用原有剪枝模型目录、工作目录、参数、锁和依赖库搜索顺序。该独立可执行文件默认启用清理。设置 `OMNI_HTTP_OMP_RELEASE=0` 可对照原行为，`OMNI_HTTP_OMP_TRACE=1` 输出线程 ID 和返回值，`rc=0` 表示调用成功。若要单独评估这个方案，使用原版 OpenMP 构建的 `libggml-cpu`。

## 合并协议边界

模型在受约束的工具调用模式下采样到 Listen 或 SpokenSlotEos 时，接下来的两个 token 由协议唯一确定，依次为 AiSpokenSlotEnd 和 AiNonSpokenSlotStart。NoAction 或 NonSpokenEos 后也有两个固定 token，依次为 AiNonSpokenSlotEnd 和 UnitEnd。补丁将采样结果和对应的边界合成一次三 token 因果前向，只请求最后一个位置的 logits。模型每次要作选择时仍照常采样。

实际 KV 一次写完，逻辑位置、协议历史、窗口记账和事件依旧按原来的顺序推进。没有跨单元或跨会话的待处理 token。仅在禁用 TTS、受约束 FC 解码且批量上限和上下文余量足够时启用。预算耗尽强制终止的分支保留原逻辑。

WSL Ubuntu 内执行以下命令编译和测试。依赖已有的 `~/minicpm55/partial` 与 `build`，脚本只重编译一个源文件，再链接原有对象，输出在 `~/minicpm55/perf-fc`。请保持现有工程与编译产物匹配。

```bash
cd /mnt/d/llama-omni-models/perf-lab/fc
python3 build.py
python3 test_cpu.py
```

原生 `test_fc_protocol` 套件和基于真实状态机、模拟 KV 的回归检查会分别跑关闭和开启两种情况。它们验证 token 顺序、请求 logits 的位置、前向调用次数、状态机和回退，未检验真实浮点结果。三 token 批量与单 token 的数值舍入可能不同，需在实机另做工具调用和耗时对照。

使用本工程 `pruned-lt05/run_pruned.sh` 时可通过 `PRUNED_FC=1` 选择该库。手动启动则把 `$HOME/minicpm55/perf-fc` 放在既有 `LD_LIBRARY_PATH` 开头，设置 `OMNI_FC_BATCH_CLOSE=1`。保持 D 盘剪枝库的查找优先级高于 `build/bin`。未设置或设为 0 时实验库使用原逐 token 调度。诊断时可用 `OMNI_FC_TRACE=1` 查看 `[fc-batch]` 标记，计时前关掉该跟踪以免日志开销干扰。

## 离线生成 Desktop 提示与工具

`desktop-policy.json` 由 0.2.75 安装包的默认配置生成。生成脚本只用安装包的 `composeForegroundPrompt`、`buildInit`、`SemanticV5Codec.encode` 等组装函数，不建立连接或执行工具。下面命令使用本机 Node 26 的权限限制，在工作区根目录运行。

```powershell
$app = Join-Path $env:LOCALAPPDATA 'Programs\CPM-o Desktop\resources\app'
$script = (Resolve-Path .\perf-lab\fc\desktop-policy.cjs).Path
$payload = node --permission --allow-fs-read="$app" --allow-fs-read="$script" "$script" "$app"
if ($LASTEXITCODE -eq 0) {
    $payload | Set-Content -Encoding utf8NoBOM .\perf-lab\fc\desktop-policy.json
}
```

固定合成会话 ID 与时间，中文普通前台默认 full 档位，视频输入、纯文本或工具输出，调度为 quality。初始任务文本为 3220 个字符，7 个内置工具为 show_card、get_current_time、web_search、calculate、delegate_task、card_event 和 open_url。没有读取用户设置、动态工具、记忆或上一会话的上下文。模板里没有 click，适合测长提示初始化和静默音视频单元，无法与单工具 click 的目标命中率或工具调用延迟直接比较。

在基准中使用 `--policy perf-lab/fc/desktop-policy.json --omit-tts --silent 6` 可复现客户端省略 use_tts 的路径。初始 KV 长度以原生后端日志为准。只对比开头 6 个静默单元，另计之后的语音和模型响应。
