# 完整版 v6 实现与复验

本机单模型、单路全双工实验，目标硬件为 RTX 4060 Ti SM89 和 Ryzen 9 9900X。独立于 v5 和剪枝版。使用原始 10240 个专家的 GGUF，未改变每层 top-8。与完整版 v5 一样使用 `-fa off -ngl 41 -c 32768 -b 1024 -ub 512 -t 10 --no-op-offload` 和 CUDA Graph，保留音视频编码器、关闭独立 ASR、TTS、token2wav。未开启原 benchmark 的全量路由回调。v6 另做逐层计数和逐帧日志，计时包含这部分成本。

## 工作路径

1. [plans.py](plans.py)读取[历史前 100 题](../hot-v5/history/README.md)的媒体路由频率和 GGUF 张量字节数。初始按单位字节路由次数选择，按层固定槽数。默认 two 档将末尾 13 个完整 GPU 专家层改成 11 个，0–28 层的权重原件均在 CPU。第 27、28 层让出 930 MiB，0–26 层热集占 929.602 MiB，共 522 个槽。路由专家权重的 GPU 总量约 6143.60 MiB，3338 个常驻专家。额外有约 25 MiB GPU 工作区和约 40 MiB 主机锁页区，整卡占用还受 KV、编码器和其他程序影响。
2. [head.py](runtime/head.py)在音视频预填充、双工解码和帧结束处标记阶段。模型首次前向分层预热槽池，提示阶段不改变热度。结束一帧后对各专家以 0.5 平滑系数更新频率，按预期新增命中除以权重字节数排序，同层交换。默认每帧至多 8 个。只读权重在 CPU 有原件，作废槽位不回写。换入时先撤销旧 ID，再通过独立 CUDA 流异步上传三个矩阵，事件完成才发布新映射。未就绪按冷专家处理。正常会话复用可以保留热度，最后一个模型引用释放时清理。仅支持该启动脚本中的单模型串行服务。
3. [调度器](runtime/scheduler.inc)复用 v5 原有的路由 ID 与激活下载同步点。仅匹配 2048→512→2048 的原版 256 专家 SwiGLU，并检查 CPU 私有库 ABI、权重量化和布局。仅对帧内且不超过 128 token 的匹配分片做混算。没有用 callback_eval。原始图和 ID 不被覆写。选中的热行打包为 (token,slot)，交给 [GPU 算子](gpu/README.md)。[CPU 算子](cpu/README.md)仅在私有 ID 张量中识别跳过标记，冷行仍执行原专家。归约按原始 rank 对应的热、冷输出依次 FP32 加权相加，避免重新排序改变归约顺序。GPU 的单层结果传回锁页缓冲区，汇合后才复用。
4. 新 CUDA 算子使用与原 CPU 路径匹配的 Q8_K 激活和 Q4_K/Q6_K 权重。仍在完整 GPU 层使用原 v5 调度。27、28 层从 GPU 移到 CPU 后，激活量化与 v5 有差异，不能保证任意输入逐位等价。只验证了 [30 组 GPU 算子](check/gpu.csv)、[96 组 CPU 跳过行](cpu/results.csv)与本文的会话回放。聚合数据不代表 128 题精度。

## 运行与参数

见 [README](README.md)。本机二进制在 WSL 的 `~/minicpm55/perf-hot-v6`。不直接用 `run_pruned.sh` 启动 v6。可在启动时传环境变量。以下参数仅影响本进程。

| 参数 | 含义 |
|---|---|
| H6_LAYOUT=two | 29 个 CPU 专家层、11 个 GPU 专家层，522 个热槽。其他实验布局见 plans.py，未全面复验 |
| H6_LIMIT=8 | 每帧最大换入数，范围 0–16。0 为静态热集 |
| H6_MIN=2 | 至少 2 token 的分片才对 CPU 层启用热行拆分。1 允许单 token 也拆分，129 仅统计、不运行混算 |
| H6_MIN_ROUTES=1 | 至少有多少个热路由行才拆分 |
| H6_BALANCED=0 | 按帧内每个位置计数。1 表示预填与后续前向各占一半，仅供实验 |
| H6_TRACE=1 | 打印每帧的路由与耗时概要，0 关闭输出 |

`[hot6]` 日志中的 pf/tail 分母是前 27 层观测范围。主表按完整常驻 GPU 层数加上混算的实际热行占比折算。tail 包含单步解码、收尾和工具相关小批次。H2D 只计热专家换入字节。热行结果 D2H 字节按每行 2048 个 float 估算，另有激活、索引、KV 和原后端传输。wait_us 是调度器等待该流结束的时间，未独立测量内核总时长或与 CPU 并行的比例。

## 复验方法

如需重建，在后端停用后从本目录用 WSL 执行。依赖本机已有的 v5 编译树、perf-pool、perf-head5、perf-glue/fusion、CUDA 12.8 和 Python NumPy。不要在运行中替换库。

~~~bash
bash build.sh
bash cpu/check.sh
bash check/run.sh cpu
# 确认 GPU 空闲后
bash check/run.sh gpu 20
~~~

测试使用 Windows 8066 网关和 WSL 19095。回放以 1 Hz 独立发送历史 JPEG 和语音，不等待上一帧提交。顺序为 16 帧 Desktop、12 帧绿屏、30 帧 Desktop、4 帧短指令、8 帧翻译。6 次 Desktop 调用和两类短调用只接收，不实际执行、不回填点击结果。初始化不计入逐帧统计。绿屏为第 8 帧实际发出至 press_button 完成事件。P95 为排序后第 ceil(0.95 N) 项。

已启动目标服务且没有活动会话时，在 Windows PowerShell 本目录执行下列命令可复验。每次应等待上一次会话结束。保存时按顺序使用独立文件。

~~~powershell
python -B ../live26/replay.py desk --run --pipeline
python -B ../live26/replay.py green --run --pipeline
python -B ../stream/check.py --run --expect-pipeline --desktop --cycle --silent 3 --repeat 7 --seconds 30 --no-reply
python -B ../live26/replay.py short --run --pipeline
python -B ../live26/replay.py text --run --pipeline
~~~

[score.py](score.py) 汇总终端时序和客户端耗时，[validate.py](validate.py) 逐场核对完整输出、事件顺序、KV 长度、工具名和参数。GPU 采样间隔约 200 ms。日志只归档分析需要的行，省略原始模型提示。

## 本轮实验版本

- base1 使用完整版 v5 正式二进制和 27 层 CPU 专家，测试模型路径指向此前校验过的 tmpfs 同内容副本。
- mix1 保留最后 11 层 GPU 专家并使用 522 槽。H6_MIN=1、H6_LIMIT=8，所有批次均可尝试混算。此为首轮，随后对模型释放、异常帧取消和无热槽层的计数做了生命周期修订。正常完成帧的分配策略不变。
- static1 与 mix1 使用同一套初始热集，H6_MIN=1、H6_LIMIT=0，禁用替换。static1 和 mix1 都使用与 base1 相同的 tmpfs 副本，均执行混合计算。
- disk1 使用当前 [start.sh](start.sh) 的默认参数，D 盘真实模型文件，H6_MIN=2、H6_LIMIT=8。模型加载和首场初始化的耗时包含磁盘路径开销。单 token 前向保留 v6 的 29 层 CPU、11 层 GPU 专家布局，跳过冷热拆分，与 v5 的 27 层 CPU 放置仍有区别。
- [build.sh](build.sh) 不会重建或删除临时模型副本。使用者日常启动无需该副本，base.sh、trial.sh、series.sh、stop_trial.sh 和 base_stop.sh 是临时实验的复现记录，不是正式启动入口。
- mix2 是 disk1 策略的同路径复测，使用与 base1、mix1、static1 一致的内存副本，参数 H6_LAYOUT=two H6_MIN=2 H6_LIMIT=8。对比不同进程的回放不能消除 GPU 动态时钟、文件缓存和 Windows 后台负载造成的波动。

以下命令只读已有测试结果，再生成统计表，不占用 GPU。

~~~bash
python3 -B score.py base1 static1 mix1 disk1 mix2
python3 -B validate.py base1 static1 mix1 disk1 mix2
~~~

表中的计数是明确标记为热且实际提交给热专家 CUDA 算子的行数。CPU 原件驻留、缓存和启用混算的判断彼此独立。例如 H6_MIN=2 会继续统计单 token 热度，但单 token 前向中前 29 层的路由专家仍全部在 CPU 计算。它们不算作 GPU 热行。每轮实验结束后都验证了服务进入无会话状态，才发送 SIGINT。实验没有切换驱动设置、没有改变网关或向量服务。

[当前编译产物摘要](results/current-sha256.txt)供本机核验。CPU 跳行校验的 96 组结果中含跳过和全部保留配置。GPU 单层校验比较专家的完整 gate/up、SwiGLU 和 down，未按权重先行归约。端到端对照采用独立进程，每组各一次相同顺序回放。前台真实连续摄像头、不同工具集合和接近 32768 上限时的时延仍需另测。
