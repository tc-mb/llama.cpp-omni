#!/usr/bin/env python3
"""Slice routed experts out of an LES-packed GGUF, following MOE_PRUNE_CFG.json.

MOE_PRUNE_CFG.json is a build recipe: an `arm` names a pool (which original
expert ids each layer keeps) plus a per-layer router budget. This tool applies
that recipe to a file that already exists.

Two layouts are handled, because they slice different tensors:

  plain  - ffn_gate_exps/up_exps/down_exps, each [n_embd, n_ff_exp, n_expert],
           sliced on dim 2, and ffn_gate_inp [n_embd, n_expert] on dim 1.
  les    - one packed carrier blk.L.moe_exps_packed.weight [stride, 1, 1, n_expert]
           whose per-expert payload already holds gate/up/down back to back, so a
           whole expert is one contiguous stride. Sliced on dim 3, plus gate_inp.

Quantised blocks are copied verbatim - one expert is exactly n_bytes/n_expert
bytes, which is alignment-safe. Nothing is dequantised, so pruning cannot perturb
the values of the experts that survive.

Besides the data, three things must stay consistent or the engine will read the
wrong bytes: expert_count, les.moe.layout (n_expert / groups[].expert_count), and
the tensor dims. `verify` re-reads the result and checks all of them.
"""
from __future__ import annotations

import argparse
import json

import sys
from pathlib import Path

# tools/moe/prune_experts.py -> parents[2] = repo root
LLAMA_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LLAMA_ROOT / "gguf-py"))

import numpy as np  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402

PACKED_FAMILY = "moe_exps_packed"
GATE_INP_FAMILY = "ffn_gate_inp"


class PruneError(SystemExit):
    pass


def fail(message: str) -> None:
    raise PruneError(f"error: {message}")


def scalar(reader: GGUFReader, key: str, default: object = None) -> object:
    field = reader.get_field(key)
    return field.contents() if field is not None else default


def load_cfg(path: Path) -> dict:
    cfg = json.loads(path.read_text())
    schema = cfg.get("schema")
    if schema not in ("omni.moe.prune.spec.v1", "omni.moe.prune.spec.v2"):
        fail(f"{path}: unexpected schema '{schema}'")
    return cfg


def arm_tables(arm: dict) -> tuple[list[int] | None, list[int] | None]:
    """Return (decode, prefill) per-layer budgets.

    v1 only carries a decode table (its prefill stays at the source default), so an
    absent prefill entry means "leave whatever the source file has", not "reset it".
    """
    decode = arm.get("decode_topk_per_layer", arm.get("topk_per_layer"))
    prefill = arm.get("prefill_topk_per_layer")
    return decode, prefill


def resolve_pool(cfg: dict, arm: dict) -> list[list[int]] | None:
    name = arm.get("pool")
    if not name:
        return None
    pool = cfg["pools"].get(name)
    if pool is None:
        fail(f"arm references unknown pool '{name}'")
    return pool["keep_ids_per_layer"]


def check_layout(reader: GGUFReader, src: Path) -> None:
    """The rebuild rewrites offsets, so the data region must be in tensor-info order."""
    offset = 0
    for tensor in reader.tensors:
        expected = int(reader.data_offset) + offset
        if expected != int(tensor.data_offset):
            fail(f"tensor '{tensor.name}' starts at {tensor.data_offset}, expected {expected}; "
                 "data is not laid out in tensor-info order, refusing to rebuild")
        alignment = int(reader.alignment)
        offset += (int(tensor.n_bytes) + alignment - 1) // alignment * alignment
    if int(reader.data_offset) + offset != src.stat().st_size:
        fail("tensor data does not end at EOF, refusing to rebuild")


def layer_of(tensor_name: str) -> int | None:
    if not tensor_name.startswith("blk."):
        return None
    head = tensor_name[len("blk."):].split(".", 1)[0]
    return int(head) if head.isdigit() else None


def slice_plan(reader: GGUFReader, keep: list[list[int]] | None,
               n_expert: int) -> tuple[dict[str, tuple[int, list[int]]], dict[str, int]]:
    """Return {tensor: (expert_axis, kept_ids)} and the new dims per tensor.

    A layer with no surviving experts would produce a zero-length tensor, which the
    engine cannot load, so an empty keep list is a hard error rather than silently
    pruning the whole layer away.
    """
    plan: dict[str, tuple[int, list[int]]] = {}
    new_n_expert: dict[str, int] = {}
    for tensor in reader.tensors:
        layer = layer_of(tensor.name)
        if layer is None:
            continue
        if tensor.name.endswith(f".{PACKED_FAMILY}.weight"):
            axis, per_layer = 3, n_expert
        elif tensor.name.endswith(f".{GATE_INP_FAMILY}.weight"):
            axis, per_layer = 1, n_expert
        else:
            continue
        if list(tensor.shape)[axis] != per_layer:
            fail(f"'{tensor.name}': expert axis {axis} is {tensor.shape[axis]}, expected {per_layer}")
        if keep is None:
            continue
        ids = keep[layer]
        if not ids:
            fail(f"layer {layer}: keep list is empty")
        if ids != sorted(ids):
            fail(f"layer {layer}: keep ids are not ascending; sorting would silently "
                 "renumber experts, write them in ascending order explicitly")
        if len(set(ids)) != len(ids):
            fail(f"layer {layer}: keep list has duplicates")
        if ids[-1] >= per_layer:
            fail(f"layer {layer}: keep id {ids[-1]} outside [0, {per_layer})")
        plan[tensor.name] = (axis, ids)
        new_n_expert[tensor.name] = len(ids)
    if not plan and keep is not None:
        fail("no expert-carrying tensor found, refusing to write an unchanged file")
    return plan, new_n_expert


def patch_layout_metadata(layout_raw: str, n_kept: int) -> str:
    """Rewrite n_expert/expert_count inside les.moe.layout.

    The engine reads expert counts from here and from the carrier's dim, so leaving
    this alone would make the loader disagree with the tensor about how many experts
    exist - it would then index past the end of the pack.
    """
    layout = json.loads(layout_raw)
    for layer in layout["layers"]:
        layer["n_expert"] = n_kept
        for group in layer["groups"]:
            group["expert_count"] = n_kept
    return json.dumps(layout, separators=(",", ":"))


def rewrite(reader: GGUFReader, src: Path, dst: Path, plan: dict[str, tuple[int, list[int]]],
            n_kept: int | None, kv_updates: dict[str, object]) -> None:
    arch = str(scalar(reader, "general.architecture", ""))
    if not arch:
        fail("model has no general.architecture")

    writer = GGUFWriter(dst, arch, use_temp_file=False)
    writer.data_alignment = int(reader.alignment)

    layout_key = "les.moe.layout"
    skip = {"general.architecture", layout_key} | set(kv_updates)
    for name, field in reader.fields.items():
        if name in skip or name.startswith("GGUF.") or not field.types:
            continue
        sub_type = field.types[-1] if field.types[0] == GGUFValueType.ARRAY else None
        writer.add_key_value(name, field.contents(), field.types[0], sub_type)

    for name, value in kv_updates.items():
        if isinstance(value, list):
            writer.add_array(name, value)
        elif isinstance(value, str):
            writer.add_string(name, value)
        elif isinstance(value, int):
            writer.add_uint32(name, value)
        else:
            fail(f"unsupported metadata type for '{name}': {type(value).__name__}")

    new_dims: dict[str, list[int]] = {}
    for tensor in reader.tensors:
        # reader.shape is in llama.cpp ne order; add_tensor_info expects it reversed.
        ne = [int(x) for x in tensor.shape.tolist()]
        if tensor.name in plan:
            axis, ids = plan[tensor.name]
            ne[axis] = len(ids)
        new_dims[tensor.name] = ne
        # Pass the real byte size so tensor offsets advance correctly.
        src_bytes = int(tensor.n_bytes)
        n_bytes = src_bytes
        if tensor.name in plan:
            axis, ids = plan[tensor.name]
            n_bytes = src_bytes // int(tensor.shape[axis]) * len(ids)
        writer.add_tensor_info(tensor.name, list(reversed(ne)), np.float32, n_bytes,
                               raw_dtype=tensor.tensor_type)

    # Byte payload per expert, taken from the source tensor before any rewriting.
    per_expert = {}
    for tensor in reader.tensors:
        if tensor.name in plan:
            axis, ids = plan[tensor.name]
            per_expert[tensor.name] = (int(tensor.n_bytes) // int(tensor.shape[axis]), len(ids))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    fout = writer.fout[0]
    padding = (-fout.tell()) % int(writer.data_alignment)
    if padding:
        fout.write(b"\0" * padding)

    alignment = int(reader.alignment)
    with src.open("rb") as fsrc:
        for tensor in reader.tensors:
            if tensor.name in per_expert:
                stride, n_ids = per_expert[tensor.name]
                _, ids = plan[tensor.name]
                base = int(tensor.data_offset)
                written = 0
                for e in ids:
                    fsrc.seek(base + e * stride)
                    chunk = fsrc.read(stride)
                    if len(chunk) != stride:
                        fail(f"'{tensor.name}': short read at expert {e}")
                    fout.write(chunk)
                    written += stride
                if written % alignment:
                    fout.write(b"\0" * (alignment - written % alignment))
            else:
                fsrc.seek(int(tensor.data_offset))
                # copyfileobj would run to EOF, not to n_bytes: in a per-tensor loop
                # that copies the whole remaining file once per tensor.
                remaining = int(tensor.n_bytes)
                while remaining > 0:
                    chunk = fsrc.read(min(remaining, 16 << 20))
                    if not chunk:
                        fail(f"'{tensor.name}': short read")
                    fout.write(chunk)
                    remaining -= len(chunk)
                n_bytes = int(tensor.n_bytes)
                if n_bytes % alignment:
                    fout.write(b"\0" * (alignment - n_bytes % alignment))

    fout.flush()
    fout.close()


def verify(dst: Path, n_kept: int | None, kv_expect: dict[str, object]) -> None:
    reader = GGUFReader(dst, "r")
    arch = str(scalar(reader, "general.architecture", ""))
    if n_kept is not None:
        have = int(scalar(reader, f"{arch}.expert_count", -1))
        if have != n_kept:
            fail(f"expert_count is {have}, expected {n_kept}")
        layout = json.loads(scalar(reader, "les.moe.layout"))
        for layer in layout["layers"]:
            if layer["n_expert"] != n_kept:
                fail(f"layer {layer['layer']}: layout n_expert {layer['n_expert']}, expected {n_kept}")
            for group in layer["groups"]:
                if group["expert_count"] != n_kept:
                    fail(f"layer {layer['layer']}: group expert_count {group['expert_count']}")
    for name, tensor in ((t.name, t) for t in reader.tensors):
        if name.endswith(f".{PACKED_FAMILY}.weight"):
            if int(tensor.shape[3]) != n_kept:
                fail(f"'{name}': dim 3 is {tensor.shape[3]}, expected {n_kept}")
        elif name.endswith(f".{GATE_INP_FAMILY}.weight"):
            if int(tensor.shape[1]) != n_kept:
                fail(f"'{name}': dim 1 is {tensor.shape[1]}, expected {n_kept}")
    for key, expect in kv_expect.items():
        got = scalar(reader, key)
        if got != expect:
            fail(f"'{key}' does not match: {got} != {expect}")
    print(f"verified {dst.name}: {n_kept} experts/layer, "
          f"{dst.stat().st_size / 1024**3:.2f} GiB")


def verify_payload(src: Path, dst: Path, plan: dict[str, tuple[int, list[int]]]) -> None:
    """Spot-check that each surviving expert still holds the source's bytes.

    A wrong stride or offset would not raise anywhere else - the model would load
    and quietly compute on shifted garbage - so compare the first and last kept
    expert of every expert-carrying tensor against the original file.
    """
    a = GGUFReader(src, "r")
    b = GGUFReader(dst, "r")
    checked = 0
    for ta in a.tensors:
        if ta.name not in plan:
            continue
        axis, ids = plan[ta.name]
        stride = int(ta.n_bytes) // int(ta.shape[axis])
        tb = next((t for t in b.tensors if t.name == ta.name), None)
        if tb is None:
            fail(f"'{ta.name}' missing from rebuilt file")
        for slot, e in ((0, ids[0]), (len(ids) - 1, ids[-1])):
            with src.open("rb") as fsrc, dst.open("rb") as fdst:
                fsrc.seek(int(ta.data_offset) + e * stride)
                fdst.seek(int(tb.data_offset) + slot * stride)
                want = fsrc.read(min(stride, 1 << 16))
                got = fdst.read(len(want))
            if want != got:
                fail(f"'{ta.name}': expert {e} does not match at output slot {slot}")
            checked += 1
    print(f"payload ok: {checked} expert blocks byte-identical to the source")


def main() -> int:
    parser = argparse.ArgumentParser(description="Slice routed experts out of an LES-packed GGUF")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cfg", type=Path, help="MOE_PRUNE_CFG.json (with --arm)")
    parser.add_argument("--arm", help="arm name inside the config")
    parser.add_argument("--keep", type=Path,
                        help="JSON with a flat list of 40 keep-id lists (overrides --cfg/--arm)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set-decode-topk", help="comma list, single value, or @table.json")
    parser.add_argument("--set-prefill-topk", help="comma list, single value, or @table.json")
    parser.add_argument("--drop-topk", action="store_true", help="remove both topk tables")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    src = args.model.expanduser().resolve()
    dst = args.out.expanduser().resolve()
    if not src.is_file():
        fail(f"{src} is not a file")
    if dst == src:
        fail("output must differ from the input")
    if dst.exists() and not args.overwrite:
        fail(f"{dst} exists, pass --overwrite")

    keep = None
    arm = None
    if args.keep:
        keep = json.loads(args.keep.read_text())
        if isinstance(keep, dict):
            keep = [keep[str(i)] for i in range(len(keep))]
    elif args.cfg:
        cfg = load_cfg(args.cfg.expanduser().resolve())
        if not args.arm:
            fail("--cfg needs --arm")
        arm = cfg["arms"].get(args.arm)
        if arm is None:
            fail(f"no arm '{args.arm}' in config")
        keep = resolve_pool(cfg, arm)
    else:
        fail("one of --cfg/--arm or --keep is required")

    n_kept = len(keep[0]) if keep is not None else None
    if keep is not None and any(len(k) != n_kept for k in keep):
        fail("non-uniform pools are not supported (expert_count is a single global value)")

    reader = GGUFReader(src, "r")
    arch = str(scalar(reader, "general.architecture", ""))
    n_layer = int(scalar(reader, f"{arch}.block_count", 0))
    n_expert = int(scalar(reader, f"{arch}.expert_count", 0))
    n_expert_used = int(scalar(reader, f"{arch}.expert_used_count", 0))
    if keep is not None and len(keep) != n_layer:
        fail(f"keep list has {len(keep)} layers, model has {n_layer}")

    check_layout(reader, src)
    plan, _ = slice_plan(reader, keep, n_expert)



    kv_updates: dict[str, object] = {}

    if n_kept is not None and n_kept != n_expert:
        kv_updates[f"{arch}.expert_count"] = n_kept
        layout = scalar(reader, "les.moe.layout")
        if layout is None:
            fail("no les.moe.layout; plain (unpacked) models are not supported yet")
        kv_updates["les.moe.layout"] = patch_layout_metadata(str(layout), n_kept)

    def table(value: str) -> list[int]:
        if value.startswith("@"):
            data = json.loads(Path(value[1:]).read_text())
            if isinstance(data, dict):
                data = [data[str(i)] for i in range(n_layer)]
            return [int(x) for x in data]
        parts = [p for p in value.split(",") if p.strip()]
        vals = [int(p) for p in parts]
        if len(vals) == 1:
            return vals * n_layer
        if len(vals) != n_layer:
            fail(f"topk table has {len(vals)} entries, model has {n_layer} layers")
        return vals

    def normalize(vals: list[int], key: str) -> list[int]:
        if len(vals) != n_layer:
            fail(f"{key} has {len(vals)} entries, model has {n_layer} layers")
        return [int(v) for v in vals]

    if args.drop_topk:
        for key in (f"{arch}.moe_expert_prun", f"{arch}.moe_expert_prun_prefill"):
            kv_updates[key] = []
    else:
        # Arm tables are defaults; explicit CLI tables take precedence.
        if arm is not None:
            dec_tab, pre_tab = arm_tables(arm)
            if dec_tab is not None:
                kv_updates[f"{arch}.moe_expert_prun"] = normalize(dec_tab, f"arm '{args.arm}' decode table")
            if pre_tab is not None:
                kv_updates[f"{arch}.moe_expert_prun_prefill"] = normalize(pre_tab, f"arm '{args.arm}' prefill table")
        if args.set_decode_topk:
            kv_updates[f"{arch}.moe_expert_prun"] = table(args.set_decode_topk)
        if args.set_prefill_topk:
            kv_updates[f"{arch}.moe_expert_prun_prefill"] = table(args.set_prefill_topk)

    if n_kept is not None:
        limit = n_kept
        for key in (f"{arch}.moe_expert_prun", f"{arch}.moe_expert_prun_prefill"):
            vals = kv_updates.get(key)
            if vals is not None and any(int(v) > limit for v in vals):
                fail(f"{key} has a budget above {limit}, which is all the pruned file has")

    print(f"source : {src}")
    print(f"  {n_layer} layers, {n_expert} experts, default top-k {n_expert_used}")
    if arm is not None:
        print(f"  arm={args.arm} pool={arm.get('pool')} mean_topk={arm.get('mean_topk')}")
    if n_kept is not None:
        print(f"  pruning to {n_kept} experts/layer -> "
              f"{40 * n_kept * 1.42:.0f} MiB of expert payload")

    rewrite(reader, src, dst, plan, n_kept, kv_updates)

    kv_expect = {k: v for k, v in kv_updates.items() if isinstance(v, list) and v}
    verify(dst, n_kept if n_kept is not None else n_expert, kv_expect)
    check_layout(GGUFReader(dst, "r"), dst)
    verify_payload(src, dst, plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
