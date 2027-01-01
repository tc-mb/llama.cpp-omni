# 本机 v12 语音视频回放

Windows PowerShell 在 D:\llama-omni-models 运行。默认只生成样本并读取 v10 guard 的历史结果检查评分逻辑。加 --run 才访问本机网关 8067 和后端 19096 的 /live。脚本不会启停服务。用 --output 保存完整 JSON 时请指定新的文件名。

```powershell
python -B perf-lab/rt-v12/client/replay.py short
python -B perf-lab/rt-v12/client/replay.py short --run --gateway 8067 --port 19096 --output perf-lab/rt-v12/client/run1.json
```

沿用 stream/check.py 独立 1 Hz 发送线程，收到全部 committed 和 metrics 后退出。输入是 16 kHz 单声道语音和 JPEG，未采用独立 ASR，generate_audio 和 use_tts 均为 false。只记录模型返回的事件，不执行点击、不发送工具回执、不访问外部服务。需要后端开启 AV pipeline。实验者另行核对空闲显存和进程。

| 样本 | 秒 | 内容 |
|---|---:|---|
| short | 4 | 短提示，语音要求点击固定画面按钮 |
| late | 10 | 同任务，前 5 秒静音 |
| desk | 16 | Desktop 提示、六张界面轮换，两次语音 |
| static | 14 | Desktop 提示、静止画面、前 5 秒静音 |
| green | 12 | 第 8 张画面首次变绿，期望一次 press_button |
| red | 15 | 全红，期望无工具调用 |
| text | 8 | 语音输入、文字输出 |

summary 的 median_ms、p95_ms 和 over_1s 使用发送至 committed 的墙钟延时。tool_done_ms 从对应输入单元发送起算，calls[].at_s 从回放起点算，green_to_done_ms 从第一张绿色帧实际发送起算。init_s 单列。valid_calls 仅检查样本对应的调用名及必要参数。short 和 late 的 inside_button_bbox 按已核对的 640×840 原图中可见按钮矩形判断，范围为 x∈[92,232)、y∈[680,820)。green_hit 仅表示调用的 action_id、时序和次数符合指令。所有样本均未实际执行工具，不能推断页面任务成功。v10_same_output 和 v10_same_calls 比较历史 guard 样本，仅用于观察输出是否变化。
