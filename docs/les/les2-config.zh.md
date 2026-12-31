# LES 2.0 decode 阶段配置格式

本文说明 `llama.cpp-omni` 内置的 LES 2.0 decode 配置格式，用于按层设置 MoE
top-k 剪枝和 LES 2.0 的 decode 开关。

配置表**编译进引擎**（`src/les2/`），切换 profile 不需要重写 GGUF 文件。

## 1. 层级

```
系列 (series) -> 模型 (model) -> 预设 (preset)
minicpm-o            5.5            d-k4
```

* **series**：模型系列（如 `minicpm-o`），每个系列一个源文件放在 `src/les2/`。
* **model**：具体模型，带两类匹配条件：
  * `general.name` / `general.basename` 别名（小写并去掉非字母数字后比较）；
  * 结构指纹：架构、`n_layer`、`n_embd`、`n_expert`、`n_expert_used`，
    所有非零字段必须全部匹配。
* **preset**：一组命名的 decode 配置：逐层 top-k 表，以及可选的 LES 2.0
  开关（stale 路由、filter、保护层、折叠层组、interleave）。

结构指纹用于防止一个预设误用到同架构的其他模型上。

## 2. 选择器语法

选择器用 `/` 分隔：

```
<series>/<model>/<preset>     完整形式，如 minicpm-o/5.5/d-k4
<series>/<model>              使用模型的默认预设，如 minicpm-o/5.5
<preset>                      当前已识别模型上的预设，如 d-k4
off | none                    关闭 LES 2.0 剪枝
```

名称不区分大小写。解析优先级：

| 来源 | 示例 | 优先级 |
| --- | --- | --- |
| API / CLI / 环境变量 | `--les2-profile minicpm-o/5.5/d-k4`、`LLAMA_LES2_PROFILE=...` | 1 |
| GGUF 元数据 | `les2.profile = "minicpm-o/5.5/d-k4"` | 2 |
| 旧版 GGUF 表 | `{arch}.moe_expert_prun` / `{arch}.moe_expert_prun_prefill` | 3 |
| 引擎注册表默认值 | 按别名 + 结构指纹匹配模型 | 4 |
| 无 | 使用模型默认 top-k | 5 |

显式选择器非法会直接报错；GGUF 里的 `les2.profile` 非法时打印警告并忽略，
继续向下匹配。

已有的运行期环境变量继续作为逐字段实验覆盖，优先级高于 profile：

```
LLAMA_MOE_DECODE_TOPK_LAYERS / LLAMA_MOE_DECODE_TOPK
LLAMA_MOE_PREFILL_TOPK_LAYERS / LLAMA_MOE_PREFILL_TOPK
LLAMA_MOE_PRUN_ALL
LLAMA_LES2_STALE / LLAMA_LES2_STALE_EXCEPT
LLAMA_LES2_FILTER / LLAMA_LES2_INTERLEAVE
LLAMA_LES2_FOLD
```

### 2.1 预设命名

一个 preset ID 描述完整的剪枝组合。LES decode 剪枝、prefill top-k 剪枝、
prefill 专家池剪枝是互相正交的维度，可以一起使用，因此 preset ID 由若干
组件用 `+` 连接：

```text
<preset>    := "off" | <component> { "+" <component> }
<component> := <phase> "-" <op> <value> [ "-v" <N> ]
<phase>     := "d" | "p" | "pd"
<op>        := "k" | "pool"
<value>     := 整数或一位小数
```

各组件含义：

| 组件 | 作用阶段 | 含义 |
| --- | --- | --- |
| `d-k<M>` | decode | 逐层 MoE top-k 表；`M` 为所有层 top-k 的平均值 |
| `p-k<M>` | prefill | 逐层 MoE top-k 表；`M` 为所有层 top-k 的平均值 |
| `p-pool<K>` | prefill（模型级） | 专家池大小；`K` 为每层保留专家数的平均值（总池为 `n_expert`） |
| `pd-k<M>` | prefill + decode | 两个阶段共用同一张表（可选简写） |

规则：

* `M` / `K` 是表本身的不变量（保留一位小数），不依赖评测集或 I/O 测量口径。
* 组件规范顺序为 `d` -> `p` -> `pd`，同一阶段内 `k` 在 `pool` 之前；
  组合预设按这个顺序书写。
* `off` 只能单独出现。
* 只有当两张不同的表具有相同的 phase/op/value 时，才在该组件末尾加 `-v<N>`
  区分，例如 `p-pool176-v2`。
* 内部数据来源只写在源码注释里，不进入 preset ID。

示例：

```text
off                          不剪枝
d-k4                         仅 decode top-k，平均 k=4（当前默认）
p-k6                         仅 prefill top-k，平均 k=6
p-pool192                    prefill 专家池保留 192/256
d-k4+p-k6                    decode top-k + prefill top-k
d-k4+p-pool192               decode top-k + prefill 专家池
d-k4+p-k6+p-pool192          三个维度同时启用
```

`p-pool` 会物理删除权重里的专家，从而改变 GGUF 的专家数和常驻体积；
其余维度只在加载时改路由表。无论哪种情况，preset ID 都完整记录当前组合。

## 3. 注册表数据格式

C++ 类型定义在 `src/les2/les2.h`：

```cpp
struct llama_les2_preset {
    const char * name;
    const char * description;

    const int16_t * decode_topk;   // 长度 n_layer；null 表示模型默认
    uint32_t        decode_topk_len;
    const int16_t * prefill_topk;  // 长度 n_layer；null 表示模型默认
    uint32_t        prefill_topk_len;

    uint32_t flags;                // STALE | FILTER | INTERLEAVE

    const uint16_t * stale_except;
    uint32_t         stale_except_len;

    const llama_les2_fold_range * fold_ranges; // 闭区间 [first, last]
    uint32_t                      fold_ranges_len;
};
```

每个系列文件（如 `src/les2/minicpm-o.cpp`）按以下方式声明数据：

```cpp
static const int16_t k_d_k4[40] = { ... };

static const llama_les2_preset k_presets[] = {
    { "d-k4", "decode top-k pruning (default)",
      k_d_k4, 40, nullptr, 0, LLAMA_LES2_FLAG_NONE,
      nullptr, 0, nullptr, 0 },
};
```

约定：

* `decode_topk` / `prefill_topk` 按层号 `0 .. n_layer-1` 索引；值为 `0`
  表示该层使用模型的 `n_expert_used`。
* `stale_except` 列出保持真实路由的层号。
* `fold_ranges` 使用闭区间 `[first, last]`，与 `LLAMA_LES2_FOLD=a-b` 一致。
* 既没有表也没有开关的 preset 等价于 `off`。

## 4. MiniCPM-o 5.5 预设

当前注册两个预设：

| preset | 说明 |
| --- | --- |
| `off` | 不剪枝（模型默认 top-k） |
| `d-k4` | decode top-k 剪枝，平均 k = 4.00（默认） |

两个预设都只做 decode 剪枝：prefill 保持模型默认 top-k，
LES 2.0 的 stale/filter/fold 开关默认关闭，后续有验证过的组合可以再开。

## 5. 新增预设 / 模型

1. 在 `src/les2/` 对应系列文件里加入模型/preset 数据；
2. 表长度必须等于模型的 `n_layer`；
3. 新增系列时在 `src/les2/les2-series.h` 声明 provider，并在
   `src/les2/les2.cpp` 的列表里登记；
4. 在 `src/CMakeLists.txt` 的 `llama` 源列表里加入源文件；
5. 用 `--les2-profile <series>/<model>/<preset>` 选择，或把它设为模型的
   `default_preset`。
