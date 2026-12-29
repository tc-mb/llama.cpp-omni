#!/usr/bin/env python3
"""GGUF -> GGUF: rewrite a model's routed MoE experts into the LES layout.

为什么需要它
------------
LES 的专家流式读取要求「一个专家 = 一条 preadv」，也就是每个专家的
`gate|up|down` 三块必须字节连续。官方 gguf 是按 family 存的（`ffn_up_exps`
的第一个专家距离 `ffn_gate_exps` 有 n_expert 个专家那么远），直接读就是三次
分散读；让张量保持原样则等于对整个文件做 mmap。

本脚本做的是**重排**，不是重算：不解量化、不重新量化、不改任何数值。输出文件
的常驻张量与专家字节与输入逐字节相同，`verify` 校验这一点。

和 llama-quantize 的分工
-------------------------
量化（Q3_K / Q4_K / Q6_K 的混合精度）只能在 `llama-quantize` 里完成，因为那是
字节最终定型的阶段；`convert_hf_to_gguf.py` 的 `--outtype` 只支持 f32/f16/bf16/
q8_0/tq1_0/tq2_0，产不出量化档。

所以对**已经量化好**的 gguf（例如官方发布的 `mix_q3gud_im`），本脚本是把它转成
LES 布局的唯一手段 —— 重新跑一遍量化会改变字节，那不是重排。

不要使用 llama-quantize --les-experts
------------------------------------
`llama-quantize --les-experts` 能产出带 LES 元数据的文件，但产出的文件不可用：
模型能加载、slot 缓存正常命中，推理输出却是重复的填充字符（实测 `@@@…`）。
用同一源文件、同一量化档位、同样的 `--tensor-type` 参数，去掉 `--les-experts`
直接量化得到的普通 gguf 输出正确，说明量化本身没有问题，问题在 LES 写出路径。

此外该路径产出的元数据不完整：缺少 `les.moe.requires` 与 `les.moe.pipeline`，
`general.file_type` 也停留在源文件的值，不反映实际量化结果。

正确流程是先量化、再重排：

  llama-quantize --allow-requantize --leave-output-tensor \
      --tensor-type per_layer_token_embd=<type> \
      --tensor-type ffn_gate_exps=<type> \
      --tensor-type ffn_up_exps=<type> \
      --tensor-type ffn_down_exps=<type> \
      <src.gguf> <plain.gguf> <Q3_K|Q4_K|...>
  convert_les_gguf.py pack --model <plain.gguf> --out <les.gguf>
  convert_les_gguf.py verify --model <plain.gguf> --packed <les.gguf>

三个 expert family 的类型必须显式固定。Q3_K_M 这类混合档位会按张量重要度给出
不同结果：实测 ffn_down_exps 在 40 层里有 2 层落到 q5_K、38 层落到 q4_K。LES
的载体是「一层一个 I8 region、一个 family 一段固定步长」，同 family 跨层类型
不一致会让同一 family 分成多个组，破坏载体与 layout 的一一对应。固定为单一类型
后每层一致，`pack` 才能通过 `verify`。

用法
----
  convert_les_gguf.py pack   --model <in.gguf> --out <out.gguf>
  convert_les_gguf.py verify --model <in.gguf> --packed <out.gguf>
  convert_les_gguf.py probe  --packed <out.gguf>

峰值内存是一层专家（约 350 MB）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# tools/moe/convert_les_gguf.py -> parents[2] = 仓库根（再拼 gguf-py）。脚本挪位置要同步改深度。
LLAMA_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LLAMA_ROOT / "gguf-py"))

import numpy as np  # noqa: E402
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFReader, GGUFWriter  # noqa: E402

# 一个专家内的三段。合并形态（gate_up）单独算一族。
GATE_UP_FAMILY = "ffn_gate_up_exps"
SPLIT_FAMILIES = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
ALL_FAMILIES = SPLIT_FAMILIES + (GATE_UP_FAMILY,)

# 一个族在一个专家内的对齐。K 量化的 block 是 32 元素，字节数天然是 32 的倍数；
# 引擎侧的 slot 读取依赖这个前提。
TENSOR_ALIGN = 32
# 张量数据的对齐，写进 general.alignment。
#
# 必须让每个专家的读落在页边界上：一个专家的字节数（expert_stride）在常见量化下
# 是 4096 的倍数，只有区间起点也对齐到 4096，每次读才正好覆盖整数个页。按 GGUF
# 默认的 32 字节对齐，起点会落在任意页偏移，每个专家的读都要多触一页并在首尾各
# 做一段半页拷贝。
REGION_ALIGN = 4096

LAYOUT_KIND = "expert_major_packed"
LAYOUT_VERSION = 1
CARRIER_NAME = "blk.{layer}.moe_exps_packed.weight"

# 本工具产出的文件需要引擎实现的能力。
REQUIRES = ["moe.expert_major_packed_v1"]

# LCO 发布规范：只标"谁产出了这个文件"，不碰模型的 authorship 字段。
PIPELINE_LABEL = "LES1.0"

# 上游量化工具会把标定数据路径之类的调试信息写进 KV，推理时没有读者，且可能泄露内网结构。
SCRUB_PREFIXES = (
    "quantize.",  # quantize.imatrix.{dataset,file,chunks_count,entries_count}
)


class PackError(SystemExit):
    pass


# ---------------------------------------------------------------------------------------------
# 专家预测器
# ---------------------------------------------------------------------------------------------

def read_predictor(path: Path, arch: str, model: GGUFReader) -> list[tuple[str, np.ndarray, GGMLQuantizationType]]:
    """读预测器 gguf，返回要并进主文件的张量。

    只接受预测器自己的张量。`exp_probs_b_pred.bias` 与主模型的 `exp_probs_b.bias`
    逐位相同（训练就是把主模型的 bias 导出来的），所以不重复存：这里校验一致后丢弃，
    引擎侧直接用主模型的 bias。不一致就报错 —— 那说明多了一个真正的新量，需要另外处理。
    """
    pred = GGUFReader(path)
    tensors = {t.name: t for t in pred.tensors}

    arch_key = "general.architecture"
    pred_arch = str(pred.fields[arch_key].contents()) if arch_key in pred.fields else None
    # 预测器是单独导出的，arch 一般叫 "<model>_predictor" 之类。真正的校验是下面的
    # 张量形状对照主模型的 ffn_gate_inp，arch 只是个便宜的早期检查。
    if pred_arch != arch and not (pred_arch or "").endswith("_predictor"):
        raise PackError(f"predictor arch is {pred_arch!r}, model is {arch!r}")

    model_tensors = {t.name: t for t in model.tensors}
    out = []
    seen = set()
    for name, tensor in tensors.items():
        if not name.startswith("blk.") or "." not in name[len("blk."):]:
            raise PackError(f"unexpected predictor tensor: {name}")
        layer_text, _, rest = name[len("blk."):].partition(".")
        if not layer_text.isdigit():
            raise PackError(f"predictor tensor with a bad layer index: {name}")
        layer = int(layer_text)

        if rest == "exp_probs_b_pred.bias":
            # Bias 与主模型逐位相同，不重复存。
            model_name = f"blk.{layer}.exp_probs_b.bias"
            if model_name not in model_tensors:
                raise PackError(f"{name}: model has no {model_name} to compare against")
            if not np.array_equal(np.asarray(tensor.data), np.asarray(model_tensors[model_name].data)):
                raise PackError(f"{name}: differs from the model's {model_name}; "
                                "this predictor is not a plain refit of the model router")
            continue

        if rest not in ("ffn_gate_inp_pred.weight", "ffn_gate_inp_pred_prev.weight"):
            raise PackError(f"unexpected predictor tensor: {name}")
        if tensor.tensor_type != GGMLQuantizationType.F32:
            raise PackError(f"{name}: expected F32, got {tensor.tensor_type.name}")
        # 形状必须与主模型的 router 一致：一个预测该层 router 的线性层。
        router = f"blk.{layer}.ffn_gate_inp.weight"
        if router not in model_tensors:
            raise PackError(f"{name}: model has no {router} to check the shape against")
        if tuple(int(v) for v in tensor.shape) != tuple(int(v) for v in model_tensors[router].shape):
            raise PackError(f"{name}: shape {tuple(tensor.shape)} does not match {router} "
                            f"{tuple(model_tensors[router].shape)}")
        if name in seen:
            raise PackError(f"duplicate predictor tensor: {name}")
        seen.add(name)
        # 显式拷贝：reader 出作用域后 memmap 可能失效
        out.append((name, np.array(tensor.data), tensor.tensor_type))

    if not out:
        raise PackError(f"predictor {path} carries no tensors to pack")
    if not any(n.endswith("ffn_gate_inp_pred.weight") for n, _, _ in out):
        raise PackError(f"predictor {path} has only _prev weights")
    return out


# ---------------------------------------------------------------------------------------------
# 读源文件
# ---------------------------------------------------------------------------------------------

def family_of(tensor_name: str) -> tuple[int, str] | None:
    """`blk.7.ffn_up_exps.weight` -> (7, "ffn_up_exps")；不是路由专家则 None。"""
    if not tensor_name.startswith("blk.") or not tensor_name.endswith(".weight"):
        return None
    body = tensor_name[len("blk."):-len(".weight")]
    layer_text, _, family = body.partition(".")
    if family not in ALL_FAMILIES or not layer_text.isdigit():
        return None
    return int(layer_text), family


def scan(source: GGUFReader) -> tuple[dict[int, list], list, str, int, int]:
    """分出「常驻张量」和「每层的专家族」。"""
    arch_field = source.fields.get("general.architecture")
    if arch_field is None:
        raise PackError("source gguf has no general.architecture")
    arch = str(arch_field.contents())

    experts: dict[int, list] = {}
    resident = []
    for tensor in source.tensors:
        parsed = family_of(tensor.name)
        if parsed is None:
            resident.append(tensor)
            continue
        layer, family = parsed
        experts.setdefault(layer, []).append((family, tensor))

    if not experts:
        raise PackError(
            "source gguf has no routed expert tensors "
            f"({', '.join(ALL_FAMILIES)}) — nothing to repack")

    # 专家轴必须是最后一维，且每个专家的字节数能被整除 —— 这是「专家字节连续」的前提。
    n_expert = None
    for layer, families in experts.items():
        for family, tensor in families:
            shape = [int(v) for v in tensor.shape]
            if len(shape) < 3:
                raise PackError(f"'{tensor.name}' has shape {shape}, expected an expert axis")
            if n_expert is None:
                n_expert = shape[-1]
            elif shape[-1] != n_expert:
                raise PackError(
                    f"'{tensor.name}' has {shape[-1]} experts but an earlier tensor has {n_expert}")
            if tensor.n_bytes % n_expert:
                raise PackError(
                    f"'{tensor.name}' byte size {tensor.n_bytes} is not divisible by {n_expert}")

    for layer, families in experts.items():
        names = [f for f, _ in families]
        if GATE_UP_FAMILY in names and len(names) > 1:
            raise PackError(
                f"layer {layer} has {GATE_UP_FAMILY} alongside separate gate/up tensors")
        if GATE_UP_FAMILY not in names and not {"ffn_gate_exps", "ffn_up_exps"} <= set(names):
            raise PackError(
                f"layer {layer} has {sorted(names)}; expected {GATE_UP_FAMILY} or both gate and up")

    # 一个保守的几何校验：每层每个专家的三段字节数必须是 32 的倍数。
    for layer, families in experts.items():
        for family, tensor in families:
            per_expert = tensor.n_bytes // n_expert
            if per_expert % TENSOR_ALIGN:
                raise PackError(
                    f"'{tensor.name}': {per_expert} bytes per expert is not a multiple of {TENSOR_ALIGN}")

    used_field = source.fields.get(f"{arch}.expert_used_count")
    n_expert_used = int(used_field.contents()) if used_field is not None else 0

    return experts, resident, arch, int(n_expert), n_expert_used


def layer_layout(families: list) -> list[tuple[str, "object", int, int]]:
    """一层的族排序并给出每个族在专家内的偏移。

    顺序固定为 gate | up | down（合并形态只有 gate_up），这样同一个模型无论在
    源文件里张量怎么排，产出都一样。
    """
    order = {name: index for index, name in enumerate(ALL_FAMILIES)}
    families = sorted(families, key=lambda item: order[item[0]])

    offset = 0
    out = []
    for family, tensor in families:
        per_expert = tensor.n_bytes // int(tensor.shape[-1])
        if offset % TENSOR_ALIGN:
            raise PackError(f"'{tensor.name}': offset {offset} inside an expert is misaligned")
        out.append((family, tensor, offset, per_expert))
        offset += per_expert
    return out


def interleave(families: list[tuple[str, "object", int, int]], n_expert: int) -> np.ndarray:
    """把一层的族按 expert-major 交织成一个 [n_expert, stride] 的字节块。

    源张量的专家轴是 ne[-1]（最外层），所以一个专家的字节是连续的：
    `data[e*per_expert : (e+1)*per_expert]`。这里只做切片与拼接。
    """
    stride = sum(per_expert for _, _, _, per_expert in families)
    out = np.empty((n_expert, stride), dtype=np.uint8)
    for _, tensor, offset, per_expert in families:
        raw = np.ascontiguousarray(tensor.data).view(np.uint8).reshape(n_expert, per_expert)
        out[:, offset:offset + per_expert] = raw
    return out


# ---------------------------------------------------------------------------------------------
# pack
# ---------------------------------------------------------------------------------------------

def build_layout(experts: dict[int, list], n_expert: int, n_expert_used: int) -> dict:
    layers = []
    for layer in sorted(experts):
        families = layer_layout(experts[layer])
        stride = sum(per_expert for _, _, _, per_expert in families)
        widest = next((t for f, t, _, _ in families if f in ("ffn_gate_exps", GATE_UP_FAMILY)),
                      families[0][1])
        shape = [int(v) for v in widest.shape]
        layers.append({
            "layer": layer,
            "n_expert": n_expert,
            "n_expert_used": n_expert_used,
            "n_ff_exp": shape[1] if len(shape) > 1 else 0,
            "groups": [{
                "expert_begin": 0,
                "expert_count": n_expert,
                "expert_stride": stride,
                "tensor_name": CARRIER_NAME.format(layer=layer),
                "tensors": [{
                    "tensor_family": family,
                    "offset_in_expert": offset,
                    "bytes_per_expert": per_expert,
                    "type": tensor.tensor_type.name,
                    "ne": [int(v) for v in tensor.shape[:2]],
                } for family, tensor, offset, per_expert in families],
            }],
        })
    return {
        "layout": LAYOUT_KIND,
        "alignment": REGION_ALIGN,
        "defaults": {"n_expert_used": n_expert_used},
        "layers": layers,
    }


def check_layout(layout: dict, tensors: dict | None) -> None:
    """执行 docs/les/les-gguf-format.md 的不变量。

    `pack` 写盘前和 `probe` 读入后跑同一份校验 —— 只有一个规则表，才不会出现
    「工具产得出、引擎读不了」的缝隙。
    """
    if layout.get("layout") != LAYOUT_KIND:
        raise PackError(f"layout '{layout.get('layout')}' is not '{LAYOUT_KIND}'")
    layers = layout.get("layers")
    if not layers:
        raise PackError("layout declares no layers")

    carriers = set()
    for layer in layers:
        n_expert = int(layer["n_expert"])
        covered = 0
        for group in layer["groups"]:
            begin = int(group["expert_begin"])
            count = int(group["expert_count"])
            stride = int(group["expert_stride"])
            if begin != covered:
                raise PackError(
                    f"layer {layer['layer']}: group starts at expert {begin}, expected {covered}")
            if count <= 0 or begin + count > n_expert:
                raise PackError(
                    f"layer {layer['layer']}: group [{begin},+{count}) exceeds n_expert={n_expert}")
            if stride <= 0 or stride % TENSOR_ALIGN:
                raise PackError(
                    f"layer {layer['layer']}: expert_stride {stride} is invalid or not a multiple of {TENSOR_ALIGN}")

            names, total = set(), 0
            intervals: list[tuple[int, int]] = []
            for tensor in group["tensors"]:
                family = tensor["tensor_family"]
                if family in names:
                    raise PackError(f"layer {layer['layer']}: duplicate tensor '{family}'")
                names.add(family)
                offset = int(tensor["offset_in_expert"])
                per_expert = int(tensor["bytes_per_expert"])
                if offset < 0 or per_expert <= 0:
                    raise PackError(
                        f"layer {layer['layer']}: '{family}' has invalid offset/size ({offset}, {per_expert})")
                if offset % TENSOR_ALIGN or per_expert % TENSOR_ALIGN:
                    raise PackError(
                        f"layer {layer['layer']}: '{family}' is not {TENSOR_ALIGN}-byte aligned")
                if offset + per_expert > stride:
                    raise PackError(
                        f"layer {layer['layer']}: '{family}' runs past expert_stride "
                        f"({offset}+{per_expert} > {stride})")
                if "ne" in tensor:
                    ne = tensor["ne"]
                    if (not isinstance(ne, list)
                            or len(ne) != 2
                            or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in ne)):
                        raise PackError(
                            f"layer {layer['layer']}: '{family}' has invalid ne={ne!r}")
                    tname = str(tensor.get("type", "")).upper()
                    try:
                        qtype = GGMLQuantizationType[tname]
                    except KeyError as exc:
                        raise PackError(
                            f"layer {layer['layer']}: '{family}' has unknown type '{tensor.get('type')}'"
                        ) from exc
                    if qtype not in GGML_QUANT_SIZES:
                        raise PackError(
                            f"layer {layer['layer']}: '{family}' type '{tname}' has unknown quant size")
                    block_size, type_size = GGML_QUANT_SIZES[qtype]
                    if block_size <= 0 or type_size <= 0:
                        raise PackError(
                            f"layer {layer['layer']}: '{family}' type '{tname}' is deprecated or unsupported")

                    def _shape_matches(r0: int, r1: int) -> bool:
                        return r0 % block_size == 0 and (r0 // block_size) * type_size * r1 == per_expert

                    valid_direct = _shape_matches(ne[0], ne[1])
                    # Legacy convert_les_gguf.py emitted ffn_gate_exps [n_embd, n_ff] as "ne" for ffn_down_exps.
                    valid_legacy_transposed = (
                        not valid_direct and family == "ffn_down_exps" and _shape_matches(ne[1], ne[0])
                    )
                    if not valid_direct and not valid_legacy_transposed:
                        if ne[0] % block_size != 0:
                            raise PackError(
                                f"layer {layer['layer']}: '{family}' ne[0]={ne[0]} is not a multiple of "
                                f"block_size={block_size} for {tname}")
                        expected_bytes = (ne[0] // block_size) * type_size * ne[1]
                        raise PackError(
                            f"layer {layer['layer']}: '{family}' ne={ne} is {expected_bytes} bytes, "
                            f"expected bytes_per_expert={per_expert}")
                intervals.append((offset, per_expert))
                total += per_expert
            intervals.sort()
            cursor = 0
            for offset, per_expert in intervals:
                if offset != cursor:
                    raise PackError(
                        f"layer {layer['layer']}: tensor families overlap or leave a gap at offset {offset} "
                        f"(expected {cursor})")
                cursor += per_expert
            if cursor != stride or total != stride:
                raise PackError(
                    f"layer {layer['layer']}: tensors sum to {total} but expert_stride is {stride}")

            name = group["tensor_name"]
            if not name:
                raise PackError(f"layer {layer['layer']}: group has empty tensor_name")
            if name in carriers:
                raise PackError(f"layer {layer['layer']}: duplicate carrier tensor '{name}'")
            carriers.add(name)
            if tensors is not None:
                info = tensors.get(name)
                if info is None:
                    raise PackError(f"layout references tensor '{name}' but the file has none")
                if info.tensor_type != GGMLQuantizationType.I8:
                    raise PackError(f"'{name}' is {info.tensor_type.name}, expected I8")
                want = stride * count
                if info.n_bytes != want:
                    raise PackError(f"'{name}': {info.n_bytes} bytes, expected {want}")

            covered = begin + count
        if covered != n_expert:
            raise PackError(
                f"layer {layer['layer']}: groups cover {covered} of {n_expert} experts")

    if tensors is None:
        return

    # 常驻张量必须全部排在专家区之前：加载期的预读上界取第一个专家区的偏移。
    first_carrier = min(int(tensors[name].data_offset) for name in carriers)
    if first_carrier % REGION_ALIGN:
        raise PackError(
            f"expert region starts at {first_carrier}, not a multiple of {REGION_ALIGN}; "
            f"tensor data would be written with general.alignment={REGION_ALIGN}")
    for name, info in tensors.items():
        if name in carriers:
            continue
        end = int(info.data_offset) + info.n_bytes
        if end > first_carrier:
            raise PackError(
                f"resident tensor '{name}' ends at {end}, past the expert region at "
                f"{first_carrier}; resident tensors must come first")


def set_thinking(template: str, enable: bool) -> tuple[str, str]:
    """Bake the thinking mode of the assistant turn into the template.

    Returns (new_template, note). When the template has no recognisable generation
    prompt, it is returned unchanged and `note` says why.

    Why bake it rather than honour `enable_thinking`: `common_chat_templates` defaults
    that variable to **true**, so a template that merely checks it thinks by default —
    which is exactly the failure mode this model hits in llama.cpp. The generated file
    therefore always emits one fixed prefix, so what the model does cannot depend on a
    runtime default:

        enable=True   ->  <|im_start|>assistant\\n<think>\\n      (model thinks)
        enable=False  ->  <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n

    The upstream GGUF already ships the second form, but reaches it through a
    hand-edited line carrying a filler comment and exposes no way to reach the first.
    Declaring the choice at conversion time makes both explicit and reproducible.
    """
    marker = "{%- if add_generation_prompt %}"
    i = template.rfind(marker)
    if i < 0:
        return template, "no add_generation_prompt block found; template left as-is"

    tail = template[i:]
    j = tail.find("{%- endif %}")
    if j < 0:
        return template, "unterminated add_generation_prompt block; template left as-is"

    if enable:
        body = (
            "    {# LES: thinking enabled at conversion time. #}\n"
            "    {{- '<think>\\n' }}\n"
        )
    else:
        body = (
            "    {# LES: thinking disabled at conversion time; answer directly. #}\n"
            "    {{- '<think>\\n\\n</think>\\n\\n' }}\n"
        )

    new_block = (
        "{%- if add_generation_prompt %}\n"
        "    {{- '<|im_start|>assistant\\n' }}\n"
        + body +
        "{%- endif %}"
    )
    return template[:i] + new_block + tail[j + len("{%- endif %}"):], "rewritten"


def pack(args: argparse.Namespace) -> int:
    src = Path(args.model).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not src.exists():
        raise PackError(f"source gguf not found: {src}")
    if out.exists() and not args.force:
        raise PackError(f"output exists: {out} (pass --force to overwrite)")

    source = GGUFReader(src)
    experts, resident, arch, n_expert, n_expert_used = scan(source)
    layout = build_layout(experts, n_expert, n_expert_used)
    check_layout(layout, None)

    writer = GGUFWriter(out, arch, use_temp_file=True)
    # 所有张量按 REGION_ALIGN 对齐，专家区的起点才会是页对齐的（见 REGION_ALIGN 的说明）。
    writer.add_custom_alignment(REGION_ALIGN)

    # KV：原样搬运，但去掉三类：
    #   GGUF.*           - reader 暴露的伪字段，不是真 KV
    #   general.alignment- 由本工具重新声明
    #   les.moe.*        - 由本工具重新声明
    from gguf import GGUFValueType

    n_kv = 0
    scrubbed = []
    upstream_repo_url = None
    for name, field in source.fields.items():
        if name == "general.architecture" or name.startswith("GGUF."):
            continue
        if name == "general.alignment" or name.startswith("les.moe."):
            continue
        # 调试期留下的量化标定路径，整族剥掉
        if any(name.startswith(p) for p in SCRUB_PREFIXES):
            scrubbed.append(name)
            continue
        # 上游的 repo_url 指向"转换后的 GGUF 仓库"，先存下来，改写成 general.source.repo_url
        if name == "general.repo_url":
            upstream_repo_url = str(field.contents())
            continue
        vtype = field.types[0]
        subtype = field.types[-1] if vtype == GGUFValueType.ARRAY else None

        if name == "tokenizer.chat_template" and args.thinking != "keep":
            template, note = set_thinking(str(field.contents()), args.thinking == "on")
            if note != "rewritten":
                print(f"warning: chat template not rewritten ({note})")
            writer.add_key_value(name, template, vtype, sub_type=subtype)
            n_kv += 1
            continue

        writer.add_key_value(name, field.contents(), vtype, sub_type=subtype)
        n_kv += 1

    if scrubbed:
        print(f"scrubbed {len(scrubbed)} KV: {', '.join(scrubbed)}")

    # 上游转换者的出处保留在 source.repo_url，repo_url 让给 LCO 自己的仓库
    if upstream_repo_url is not None:
        writer.add_string("general.source.repo_url", upstream_repo_url)
        n_kv += 1
    if args.repo_url:
        writer.add_string("general.repo_url", args.repo_url)
        n_kv += 1
    if args.quantized_by:
        writer.add_string("general.quantized_by", args.quantized_by)
        n_kv += 1

    writer.add_uint32("les.moe.version", LAYOUT_VERSION)
    writer.add_array("les.moe.requires", REQUIRES)
    writer.add_string("les.moe.pipeline", PIPELINE_LABEL)
    writer.add_string("les.moe.layout", json.dumps(layout, separators=(",", ":")))

    # Optional per-layer decode-time top-k.
    if getattr(args, "expert_prun", None):
        values = [int(v) for v in str(args.expert_prun).replace(" ", "").split(",") if v != ""]
        if len(values) == 1:
            values = values * len(layout["layers"])
        if len(values) > len(layout["layers"]):
            raise PackError(f"--expert-prun has {len(values)} values, model has {len(layout['layers'])} layers")
        values += [0] * (len(layout["layers"]) - len(values))
        default_used = int(layout["defaults"]["n_expert_used"])
        for il, value in enumerate(values):
            if value < 0 or value > default_used:
                raise PackError(f"--expert-prun layer {il}: {value} outside [0, {default_used}]")
        writer.add_array(f"{arch}.moe_expert_prun", values)
        print(f"moe_expert_prun: {values[:6]}{' ...' if len(values) > 6 else ''} (n_expert_used={default_used})")

    # 常驻张量在前：加载期的预读上界 = 第一个专家区的偏移。
    for tensor in resident:
        writer.add_tensor(tensor.name, tensor.data, raw_shape=tensor.data.shape,
                          raw_dtype=tensor.tensor_type, tensor_endianess=source.endianess)

    # 预测器也属于常驻区：它只有 27 x 2 x n_embd x n_expert 个 f32，必须在专家区之前，
    # 否则会被当成专家区的一部分，靠按需换页读。
    n_pred = 0
    if args.predictor is not None:
        for name, data, dtype in read_predictor(Path(args.predictor).expanduser().resolve(), arch, source):
            writer.add_tensor(name, data, raw_shape=data.shape, raw_dtype=dtype,
                              tensor_endianess=source.endianess)
            n_pred += 1

    total_expert_bytes = 0
    for layer_entry in layout["layers"]:
        layer = layer_entry["layer"]
        group = layer_entry["groups"][0]
        block = interleave(layer_layout(experts[layer]), n_expert)
        total_expert_bytes += block.nbytes
        writer.add_tensor(group["tensor_name"], block.reshape(n_expert, 1, 1, group["expert_stride"]),
                          raw_shape=(n_expert, 1, 1, group["expert_stride"]),
                          raw_dtype=GGMLQuantizationType.I8)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"arch={arch}  resident_tensors={len(resident)}  predictor_tensors={n_pred}  layers={len(layout['layers'])}")
    print(f"expert_bytes={total_expert_bytes / 2**30:.2f} GiB  output={out} "
          f"({out.stat().st_size / 2**30:.2f} GiB)")
    return 0


def is_carrier(name: str) -> bool:
    if not name.startswith("blk.") or not name.endswith(".moe_exps_packed.weight"):
        return False
    return name[len("blk."):-len(".moe_exps_packed.weight")].isdigit()


def attach(args: argparse.Namespace) -> int:
    """把预测器张量并进一个已经打好的 LES gguf。

    重新量化/重打包专家要几十分钟且会改变量化误差；这里只是按字节搬运 —— 常驻张量
    原样复制，预测器插在常驻区和专家区之间，专家载体原样复制。布局 KV 不含绝对偏移，
    所以搬运后仍然有效。
    """
    src = Path(args.packed).expanduser().resolve()
    pred_path = Path(args.predictor).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not src.exists():
        raise PackError(f"packed gguf not found: {src}")
    if not pred_path.exists():
        raise PackError(f"predictor gguf not found: {pred_path}")
    if out.exists() and not args.force:
        raise PackError(f"output exists: {out} (pass --force to overwrite)")

    source = GGUFReader(src)
    if "les.moe.layout" not in source.fields:
        raise PackError(f"{src} is not an LES gguf (no les.moe.layout)")
    arch = str(source.fields["general.architecture"].contents())

    names = [t.name for t in source.tensors]
    already = [n for n in names if n.endswith("ffn_gate_inp_pred.weight")
               or n.endswith("ffn_gate_inp_pred_prev.weight")]
    if already:
        raise PackError(f"{src} already carries predictor tensors (e.g. {already[0]})")

    pred = read_predictor(pred_path, arch, source)

    writer = GGUFWriter(out, arch, use_temp_file=True)
    writer.add_custom_alignment(REGION_ALIGN)

    from gguf import GGUFValueType
    for name, field in source.fields.items():
        if name.startswith("GGUF."):
            continue
        # 构造器和 add_custom_alignment 已经写了这两个
        if name in ("general.architecture", "general.alignment"):
            continue
        vtype = field.types[0]
        subtype = field.types[-1] if vtype == GGUFValueType.ARRAY else None
        writer.add_key_value(name, field.contents(), vtype, sub_type=subtype)

    def put(tensor):
        writer.add_tensor(tensor.name, tensor.data, raw_shape=tensor.data.shape,
                          raw_dtype=tensor.tensor_type, tensor_endianess=source.endianess)

    # 预测器插在第一个载体之前，保住「第一个专家区的偏移 = 预读上界」这个前提。
    inserted = False
    for tensor in source.tensors:
        if not inserted and is_carrier(tensor.name):
            for name, data, dtype in pred:
                writer.add_tensor(name, data, raw_shape=data.shape, raw_dtype=dtype,
                                  tensor_endianess=source.endianess)
            inserted = True
        put(tensor)
    if not inserted:
        raise PackError(f"{src} has no packed expert carrier to insert before")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"attached {len(pred)} predictor tensors  output={out} "
          f"({out.stat().st_size / 2**30:.2f} GiB)")
    return 0


# ---------------------------------------------------------------------------------------------
# verify / probe
# ---------------------------------------------------------------------------------------------
def verify(args: argparse.Namespace) -> int:
    """逐字节比对：常驻张量对源文件，每个专家区对源文件的交织结果。"""
    src = Path(args.model).expanduser().resolve()
    packed_path = Path(args.packed).expanduser().resolve()

    source = GGUFReader(src)
    experts, resident, _, n_expert, n_expert_used = scan(source)

    packed = GGUFReader(packed_path)
    by_name = {t.name: t for t in packed.tensors}

    field = packed.fields.get("les.moe.layout")
    if field is None:
        print("packed file has no les.moe.layout")
        return 1
    layout = json.loads(str(field.contents()))
    try:
        check_layout(layout, by_name)
    except PackError as error:
        print(f"layout invalid: {error}")
        return 1

    bad = 0
    checked = 0

    for tensor in resident:
        other = by_name.get(tensor.name)
        if other is None:
            print(f"missing resident tensor: {tensor.name}")
            bad += 1
            continue
        if other.tensor_type != tensor.tensor_type or other.n_bytes != tensor.n_bytes:
            print(f"type/size differs: {tensor.name} {other.tensor_type.name}/{other.n_bytes} != "
                  f"{tensor.tensor_type.name}/{tensor.n_bytes}")
            bad += 1
            continue
        if not np.array_equal(np.asarray(tensor.data).view(np.uint8),
                              np.asarray(other.data).view(np.uint8)):
            print(f"bytes differ: {tensor.name}")
            bad += 1
            continue
        checked += 1

    for layer_entry in layout["layers"]:
        layer = layer_entry["layer"]
        group = layer_entry["groups"][0]
        want = interleave(layer_layout(experts[layer]), n_expert)
        info = by_name[group["tensor_name"]]
        have = np.asarray(info.data).view(np.uint8).reshape(want.shape)
        if not np.array_equal(want, have):
            row = int(np.argwhere((want != have).any(axis=1))[0][0])
            print(f"{group['tensor_name']}: differs from the source interleave "
                  f"(first differing expert: {row})")
            bad += 1
            continue
        checked += 1

    if bad:
        print(f"FAILED: {bad} mismatches ({checked} checked)")
        return 1
    print(f"OK: {checked} byte-identical ({len(resident)} resident tensors + "
          f"{len(layout['layers'])} expert regions)")
    return 0


def probe(args: argparse.Namespace) -> int:
    """只读 header：逐层预算 + 布局摘要。"""
    path = Path(args.packed).expanduser().resolve()
    reader = GGUFReader(path)

    field = reader.fields.get("les.moe.layout")
    if field is None:
        raise PackError(f"{path} declares no les.moe.layout")

    layout = json.loads(str(field.contents()))
    by_name = {t.name: t for t in reader.tensors}
    check_layout(layout, by_name)

    carrier_names = {g["tensor_name"] for x in layout["layers"] for g in x["groups"]}
    per_layer = [{
        "layer": x["layer"],
        "n_expert": x["n_expert"],
        "n_expert_used": x["n_expert_used"],
        "bytes_per_slot": sum(int(g["expert_stride"]) for g in x["groups"]),
    } for x in layout["layers"]]

    resident_bytes = min(int(by_name[name].data_offset) for name in carrier_names)

    out = {
        "path": str(path),
        "arch": str(reader.fields["general.architecture"].contents()),
        "layout_version": int(reader.fields["les.moe.version"].contents())
        if "les.moe.version" in reader.fields else None,
        "layout": layout.get("layout"),
        "n_layer": len(per_layer),
        "bytes_per_slot_total": sum(x["bytes_per_slot"] for x in per_layer),
        "resident_bytes": resident_bytes,
        "resident_page_aligned": resident_bytes % REGION_ALIGN == 0,
        "expert_bytes": sum(int(by_name[name].n_bytes) for name in carrier_names),
        "layers": per_layer,
    }
    print(json.dumps(out, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repack the routed MoE experts of a GGUF into the LES single-file layout")
    commands = parser.add_subparsers(dest="command", required=True)

    p_pack = commands.add_parser("pack", help="official gguf -> LES single-file gguf")
    p_pack.add_argument("--model", required=True, help="source gguf with inline experts")
    p_pack.add_argument("--out", required=True, help="output gguf")
    p_pack.add_argument("--force", action="store_true", help="overwrite the output")
    p_pack.add_argument(
        "--expert-prun", default=None,
        help="decode-time MoE top-k: one value broadcast to all layers, or a comma list per layer "
             "(LES 2.0 expert pruning; written as {arch}.moe_expert_prun)")
    p_pack.add_argument(
        "--predictor", default=None,
        help="trained expert predictor gguf to pack into the same file (stays resident)")
    p_pack.add_argument(
        "--thinking", choices=("off", "on", "keep"), default="off",
        help="bake the assistant turn's thinking mode into the chat template (default: off; "
             "llama.cpp defaults reasoning to on, which breaks this model). 'keep' copies the "
             "source template unchanged, for models that honour enable_thinking themselves")
    p_pack.add_argument(
        "--quantized-by", default=None,
        help="write general.quantized_by (LCO releases use 'LComni'); omit to keep the source unset")
    p_pack.add_argument(
        "--repo-url", default=None,
        help="write general.repo_url for the LCO repo; the source's own repo_url moves to "
             "general.source.repo_url")
    p_pack.set_defaults(func=pack)

    p_attach = commands.add_parser(
        "attach", help="merge a trained expert predictor into an existing LES gguf "
                       "(byte copy, no requantization)")
    p_attach.add_argument("--packed", required=True, help="LES gguf to attach to")
    p_attach.add_argument("--predictor", required=True, help="trained expert predictor gguf")
    p_attach.add_argument("--out", required=True, help="output gguf")
    p_attach.add_argument("--force", action="store_true", help="overwrite the output")
    p_attach.set_defaults(func=attach)

    p_verify = commands.add_parser("verify", help="byte-compare the repack against its source")
    p_verify.add_argument("--model", required=True)
    p_verify.add_argument("--packed", required=True)
    p_verify.set_defaults(func=verify)

    p_probe = commands.add_parser("probe", help="print the per-layer budget from the header")
    p_probe.add_argument("--packed", required=True)
    p_probe.set_defaults(func=probe)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
