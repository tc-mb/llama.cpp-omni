# O5 FC 音视频预编码流水线

该实验把下一单元的音视频编码提交到现有的异步编码队列，与本单元的双工解码重叠。共享 KV 的 LLM 预填充仍然等待上一个单元结束。适用于可独立定时发送音视频的客户端，若客户端等待 `response.unit.committed` 再发送，下一个单元到得太晚，无法利用这部分并行。

## 构建与回退

在本机 WSL Ubuntu 执行下列命令。前两步沿用已有的 FC 动态库和 HTTP 初始化线程修复，生成文件均在 `~/minicpm55/perf-fc` 和 `~/minicpm55/perf-pipeline`，不替换公共源码和 build 产物。

```bash
cd /mnt/d/llama-omni-models/perf-lab
python3 fc/build.py
python3 fc/build_http.py
python3 pipeline/build.py
python3 pipeline/test_cpu.py
```

- 启动时加入 `OMNI_AV_PIPELINE=1`，`pruned-lt05/run_pruned.sh` 会选用 `~/minicpm55/perf-pipeline/llama-omni-server`。可与已有 `PRUNED_FC=1` 等开关搭配。移除 `OMNI_AV_PIPELINE` 即恢复原服务二进制。已有实例运行时不要启动另一个。
- 设置 `OMNI_AV_TRACE=1` 输出每个单元的提交提前量。关闭日志时移除此变量。响应中的 `response.unit.metrics.av_submit_lead_ms` 是上一个解码结束时间减本次编码入队完成时间，负数取零。它包含队列等待，不能直接当作延迟改善量。预读时 `wall_clock_ms` 从收到帧开始计时，`queue_wait_ms` 包含等待前一单元完成的时间。
- 使用 `bench.py --stream` 进行 1 Hz 独立发送，持续接收全部提交与 metrics。点击指令只检查调用结果。比较开关前后时应保持其余配置、提示、采样、输入间隔和工具返回一致。

## 顺序与异常处理

仅 O5 FC、omni 视频模式、音视频编码器均存在、TTS 和音频输出关闭、双工异步队列就绪且未启用 HD 策略时开启预读。主线程提交当前帧后，通过独立读线程最多预读一条 WebSocket 消息。带单张视频帧和音频的合法输入才会提前入队，控制消息、工具结果、异常输入由主线程按原顺序处理。队列按 FIFO 编码，spoken 段消费一个结果，non-spoken 段继续当前单元。下一单元的输入 ID、工具事件、KV 和解码仍在串行路径上交接。指标改为解码完成后读取 `fc_unit_index`，避免异步预填充尚未增加计数时取到上一单元的编号。

读线程创建失败时本次回落到串行读取。进入编码入队函数后若失败，直接关闭会话以免重复摄入。异常关闭时专用 WebSocket 关闭路径发送 Close 帧后关闭本端读方向，唤醒等待中的读线程。先回收该线程，再清理会话和媒体文件。

## 本机检查记录

`test_cpu.py` 使用进程内 Unix socket 对、实际 WebSocket 帧处理与输入解析，媒体落盘和推理入队使用桩。覆盖顺序、控制事件屏障、无效媒体、入队失败和关闭时解除阻塞。无需加载模型或监听网络端口。

主线已有 `results/v2pipefps` 两次 8 单元短提示流中，每次均按顺序提交 8 个单元，指标的 `input_id` 与 `unit_index` 一一对应，KV 均为 443、510、562、594、626、658、690、722。两次均在第 2 单元收到 click(158, 850)，未执行点击。对照 `results/v2pipe.log`，第 3 单元（日志中的 frame=4）编码耗时 90.7 和 94.9 ms，分别在前一单元 non-spoken 解码结束前 402 和 408 ms 完成。该时间关系证明主机侧的阶段重叠。GPU 上实际 kernel 的并发情况需查看 Nsight 时间线。

在 `results/v2mergeddesk/0.jsonl` 的长提示流中，12 个单元全部按顺序提交，无正的提前量。该样本没有显示下一单元提前到达时的收益，不能据此推断 Desktop 普遍提速。
