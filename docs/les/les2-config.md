# LES 2.0 decode-time configuration

This document describes the in-engine LES 2.0 decode profile format used by
`llama.cpp-omni` to apply per-layer MoE top-k pruning and the decode-time LES 2.0
switches.

The tables are **compiled into the engine** (`src/les2/`). A GGUF file is not
rewritten when a profile changes.

## 1. Hierarchy

```
series  ->  model  ->  preset
minicpm-o       5.5        d-k4
```

* **series** — model family (`minicpm-o`). One source file per series under
  `src/les2/`.
* **model** — one concrete member with:
  * `general.name` / `general.basename` aliases (compared after lowercasing and
    dropping non-alphanumeric characters);
  * a structural fingerprint: architecture, `n_layer`, `n_embd`, `n_expert`,
    `n_expert_used`. Every non-zero fingerprint field must match.
* **preset** — a named decode-time configuration: a per-layer top-k table plus
  optional LES 2.0 switches (stale routing, filter mode, protected layers,
  folded layer groups, interleave).

The fingerprint check prevents a preset from being applied to another model that
happens to share the same architecture.

## 2. Selector syntax

A selector is a slash-separated string:

```
<series>/<model>/<preset>     full form, e.g. minicpm-o/5.5/d-k4
<series>/<model>              use the model's default preset, e.g. minicpm-o/5.5
<preset>                      preset on the detected model, e.g. d-k4
off | none                    disable LES 2.0 pruning
```

Names are matched case-insensitively. A preset may be selected in four ways:

| source | example | priority |
| --- | --- | --- |
| API / CLI / env | `--les2-profile minicpm-o/5.5/d-k4`, `LLAMA_LES2_PROFILE=...` | 1 |
| GGUF metadata | `les2.profile = "minicpm-o/5.5/d-k4"` | 2 |
| legacy GGUF tables | `{arch}.moe_expert_prun` / `{arch}.moe_expert_prun_prefill` | 3 |
| engine registry default | model match by alias + fingerprint | 4 |
| none | model default top-k | 5 |

An invalid explicit selector is an error. An invalid `les2.profile` hint is
logged as a warning and ignored, then resolution falls through to the next level.

Existing runtime environment variables remain as per-field experiment overrides
and take precedence over the profile values:

```
LLAMA_MOE_DECODE_TOPK_LAYERS / LLAMA_MOE_DECODE_TOPK
LLAMA_MOE_PREFILL_TOPK_LAYERS / LLAMA_MOE_PREFILL_TOPK
LLAMA_MOE_PRUN_ALL
LLAMA_LES2_STALE / LLAMA_LES2_STALE_EXCEPT
LLAMA_LES2_FILTER / LLAMA_LES2_INTERLEAVE
LLAMA_LES2_FOLD
```

### 2.1 Preset naming

A preset ID describes the complete pruning configuration. LES decode pruning,
prefill top-k pruning, and prefill expert-pool pruning are independent axes and
may be combined freely, so the preset ID is a `+`-joined list of components:

```text
<preset>    := "off" | <component> { "+" <component> }
<component> := <phase> "-" <op> <value> [ "-v" <N> ]
<phase>     := "d" | "p" | "pd"
<op>        := "k" | "pool"
<value>     := integer or one-decimal number
```

Axis meanings:

| component | phase | meaning |
| --- | --- | --- |
| `d-k<M>` | decode | per-layer MoE top-k table; `M` = mean top-k across layers |
| `p-k<M>` | prefill | per-layer MoE top-k table; `M` = mean top-k across layers |
| `p-pool<K>` | prefill (model-level) | expert pool size; `K` = mean kept experts per layer out of `n_expert` |
| `pd-k<M>` | both | one table shared by prefill and decode (optional shorthand) |

Rules:

* `M` and `K` are invariants of the table itself (rounded to one decimal),
  independent of any evaluation dataset or I/O measurement protocol.
* Canonical component order is `d` -> `p` -> `pd`, and within a phase `k` ->
  `pool`. Write combined presets in this order.
* `off` must stand alone.
* A component gets a `-v<N>` suffix only when two different tables share the
  same phase/op/value pair, for example `p-pool176-v2`.
* Internal data provenance belongs in source comments, not in the preset ID.

Examples:

```text
off                          no pruning
d-k4                         decode top-k only, mean k=4 (current default)
p-k6                         prefill top-k only, mean k=6
p-pool192                    prefill expert pool keep 192/256
d-k4+p-k6                    decode top-k + prefill top-k
d-k4+p-pool192               decode top-k + prefill expert pool
d-k4+p-k6+p-pool192          all three axes enabled together
```

`p-pool` physically removes experts from the model weights, so it changes the
GGUF's expert count and resident model size; the other axes only change routing
tables at load time. The preset ID records the intended combination in both
cases.

## 3. Registry data format

The C++ types live in `src/les2/les2.h`:

```cpp
struct llama_les2_preset {
    const char * name;
    const char * description;

    const int16_t * decode_topk;   // [n_layer], null = model default
    uint32_t        decode_topk_len;
    const int16_t * prefill_topk;  // [n_layer], null = model default
    uint32_t        prefill_topk_len;

    uint32_t flags;                // STALE | FILTER | INTERLEAVE

    const uint16_t * stale_except;
    uint32_t         stale_except_len;

    const llama_les2_fold_range * fold_ranges; // inclusive [first, last]
    uint32_t                      fold_ranges_len;
};
```

A series file (for example `src/les2/minicpm-o.cpp`) declares:

```cpp
static const int16_t k_d_k4[40] = { ... };

static const llama_les2_preset k_presets[] = {
    { "d-k4", "decode top-k pruning (default)",
      k_d_k4, 40, nullptr, 0, LLAMA_LES2_FLAG_NONE,
      nullptr, 0, nullptr, 0 },
};

static const llama_les2_model k_models[] = {
    { "5.5", aliases, n_aliases, LLM_ARCH_QWEN35MOE,
      40, 2048, 256, 8, k_presets, n_presets, "d-k4" },
};

static const llama_les2_series k_series = {
    "minicpm-o", "MiniCPM-o", k_models, n_models,
};
```

Formatting rules:

* `decode_topk` / `prefill_topk` are indexed by layer `0 .. n_layer-1`;
  `0` means "use the model's `n_expert_used` for that layer".
* `stale_except` lists layer indices that keep true routing.
* `fold_ranges` uses inclusive `[first, last]` ranges, matching
  `LLAMA_LES2_FOLD=a-b`.
* A preset that sets no table and no flag is equivalent to `off`.

## 4. MiniCPM-o 5.5 presets

Currently two presets are registered:

| preset | description |
| --- | --- |
| `off` | no pruning (model default top-k) |
| `d-k4` | decode top-k pruning, mean k = 4.00 (default) |

Both presets are decode-only: prefill stays at the model default top-k and
LES 2.0 stale/filter/fold switches are off unless explicitly enabled in a later
profile.

## 5. Adding a preset or model

1. Add the model/preset data in the matching series source file under
   `src/les2/`.
2. Keep the table length equal to the model's `n_layer`.
3. Add the series provider declaration to `src/les2/les2-series.h` and the list in
   `src/les2/les2.cpp` for a new series.
4. Add the source file to the `llama` source list in `src/CMakeLists.txt`.
5. Select it with `--les2-profile <series>/<model>/<preset>` or make it the
   model's `default_preset`.
