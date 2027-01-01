# 完整版 v5 的 Force P2 复测

2027-01-01，时间均为 UTC。用户确认先关闭 Force P2 后已恢复开启。本次保留该设置和所有显卡调校，没有再次关掉 Force P2，没有重置驱动或改动 Afterburner。结论适用于本机未剪枝 Q4_K_M 与 v5。

**恢复 Force P2 后，普通版开启 Flash Attention 仍在第三场绿屏会话的首帧失败。** 故障当时实测 P2。关闭 Flash Attention 后同一位置两次通过。建议继续使用[完整版现有启动脚本](../start.sh)的 `-fa off`。数据支持优先排查这条计算路径。尚不能从这次复测认定具体的内核错误，也不能完全排除显卡调校、驱动或偶发硬件不稳。

## 对照条件和观测

- [显卡](results/gpu.csv)为 RTX 4060 Ti 16 GiB，驱动 617.14。NVAPI 只读查询 0x50166C5E 在基础和全局配置中[前](results/drs-before.json)、[后](results/drs-after.json)皆为 1。按约 200 ms 间隔采集显卡状态。旧故障没有同等的 P-state 和显存频率采样，无法据此量化关闭 Force P2 对故障率的影响。
- [同一套二进制和模型](results/versions.txt)，原始 GGUF 的已核验内存副本，音视频输入、无独立 ASR、无 TTS/token2wav，未记录专家路由。配置 `-ngl 41 -ncmoe 27 --no-op-offload -c 32768 -b 1024 -ub 512 -t 10`，保留 CUDA Graph 和流水线。冷加载时间不可与 D 盘启动直接比较。
- 普通版两次均新起后端，固定次序为短指令、翻译、绿屏，唯一主动改变的启动参数为 `-fa on/off`。同一网关 8066 和后端 19095，1 Hz 独立发送图像和音频，未执行点击。采样列依次为 UTC 时间、P-state、SM MHz、显存 MHz、已用和剩余 MiB、GPU 利用率百分比、温度 °C、功耗 W。
- [开启记录](results/on1.log)前两场通过共 12 帧，12:36:30.890 首帧 81 个 token 预填充完成，位置 5417 → 5443，开始解码后出现 CUDA illegal memory access。[同毫秒显卡采样](results/on1.csv) 12:36:30.958 处于 P2，2610 / 9751 MHz，48 °C，剩余 1764 MiB。[Windows 事件](results/events.json) 3511443–47 报 Out Of Range Address、Multiple Warp Errors 和事件 153，对应[同一份 LiveKernelEvent 141](results/wer.json)。12:37 到 12:46 未见新增 nvlddmkm、Display 或 WHEA-Logger 事件。旧[同步定位记录](../results/initial/blocking.log)将错误定位到 launch_fattn<256,4,8>。本次异步报错在同步点出现，无法直接指认具体出错指令。
- [关闭记录](results/off1.log)相同位置两次完成 3 token 收尾，分别用时 67.8 和 73.8 ms。[显卡采样](results/off1.csv)显示两次该阶段附近均为 P2，显存 9751 MHz。整个对照的整卡显存占用峰值 15363 MiB，最低剩余 745 MiB。
- [单独的插桩回放](results/mem_green.json)使用带行号的 CUDA 库、关闭 CUDA Graph、启用形状记录，只跑绿屏一场。Compute Sanitizer memcheck 过滤 `flash_attn_ext_f16ILi256ELi256ELi4ELi8E` 且最多检查 50 次匹配启动，[报告](results/memcheck-337459.log)为 0 错误，未给出命中数。时序和会话历史与普通版不同，不能证明该路径没有问题，不纳入性能统计。

## 关闭 Flash Attention 时的实测

| 场景 | 帧数 | 提交中位 ms | P95 ms | 最大 ms | 超过 1 秒 |
|---|---:|---:|---:|---:|---:|
| Desktop 16 + 30 帧 | 46 | 408.0 | 878.6 | 913.1 | 0 |
| 全部 6 场 | 82 | 407.5 | 1056.8 | 1415.9 | 5 |

绿屏首次变绿为第 8 帧，两次均在这一帧收到唯一的 press_button，[第一次](results/off1_green.json) 732.25 ms、[第二次](results/off1_green2.json) 704.20 ms。以该帧实际发出至 response.tool_call.done 计时。Desktop 的 6 次调用中位 876.3 ms。超过 1 秒的 5 帧分别来自短指令 1 帧、翻译 2 帧、两次绿屏各 1 帧。初始长提示约 5300 个位置，长提示热初始化仍需约 11 秒，未计入逐帧耗时。调用仅计时，未验证真实点击命中。未重跑 128 题。

原始回放使用 [replay.py](../../live26/replay.py) 和 [check.py](../../stream/check.py)，见[汇总数据](results/summary.json)。在本目录运行 `python -B summarize.py` 可离线重新汇总，P95 取排序后第 ceil(0.95 N) 个值。

## 独立正确性短测

- [显存校验](memory_check.cu)分配 10 GiB，用 CUDA 分别写入 12 种常量、地址及变化模式，逐块读回 CPU 核对所有 32 位字。[累计 120 GiB](results/memory.log)无差异，历时 15.26 秒。[78 个采样中 77 个处于 P2](results/memory.csv)。同一缓冲区反复使用，未覆盖所有物理显存。
- [矩阵校验](matrix_check.py)使用四种形状，输入为小整数，点积可被 FP16 精确表示。[36.06 秒内 12408 次批量矩阵乘](results/matrix.log)与 CPU FP32 参考逐项相同。该项[主要在 P3](results/matrix.csv)运行，也采到 P2。未直接测试模型的 Flash Attention。
- [驱动状态表](results/pstates.json)中显存 P0 为 10001 MHz，P2 为 9751 MHz。[NVML](results/clock.json)和 NVAPI 的 offset 字段为 0，但 nvidia-smi 报告最大显存时钟为 9001 MHz，功率上限 216 W、默认 165 W，Afterburner 启动配置也记录了显存加频。不能把当前环境视作已验证的出厂频率，或只凭启动配置确定实际偏移。若要进一步区分超频与软件，需要在确认显卡恢复默认频率后保持 Force P2 开启，再用同一套普通版重复对照。由于已出现驱动超时，本次未反复触发故障。
- 只读查询脚本依据 NVIDIA 的 [NVAPI 数据结构](https://github.com/NVIDIA/nvapi/blob/main/nvapi.h)和[接口表](https://github.com/NVIDIA/nvapi/blob/main/nvapi_interface.h)，以及本机 CUDA 12.8 的 nvml.h。结果中保留了驱动报告的原始数值。
