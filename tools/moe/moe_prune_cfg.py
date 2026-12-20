#!/usr/bin/env python3
"""Emit MOE_PRUNE_CFG v2 from a v1 config plus a source model's own top-k tables.

Why v2 exists
-------------
v1 models a build where the router budget is a single per-layer array applied to
decode, and prefill is left at the default n_expert_used (8). That is wrong for
this deployment in two ways:

  * prefill is the bottleneck here, and it already runs a tuned per-layer table
    (mean 4.0, ranging 3..8). A rebuilt file that resets prefill to a flat 8 both
    loses that tuning and reads ~40% more experts per layer.
  * after pruning, the router picks from n_kept experts instead of 256, so the
    two phases no longer see the same candidate set. The budgets still have to be
    chosen per layer, but they are now chosen per (phase, pool) pair rather than
    per phase alone.

So v2 keeps both tables explicit and per layer:

  decode_topk_per_layer / prefill_topk_per_layer

v1's `topk_per_layer` is still accepted as an alias for the decode table, so old
configs keep working.

The tables are copied from the source model rather than invented here: they were
tuned against this model's routing statistics, and the experts that survive
pruning are the highest-mass ones (pools keep ids in ascending mass order), so a
table tuned on 256 experts remains the right starting point on 192. Re-tuning
those numbers is a quality experiment that has to be validated on decision
sequences, not on route coverage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LLAMA_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LLAMA_ROOT / "gguf-py"))

from gguf import GGUFReader  # noqa: E402

SCHEMA_OUT = "omni.moe.prune.spec.v2"

# Verified local arms. The dec/pre names reflect average decode/prefill top-k.
LOCAL_ARMS = {
    "p192_local": {"pool": "pool192", "note": "pool192 + source decode/prefill tables"},
    "p192_dec4": {"pool": "pool192", "decode": 4, "note": "pool192 + uniform decode 4 + source prefill table"},
    "p192_nodec": {"pool": "pool192", "decode": None, "note": "pool192 + no decode table + source prefill table"},
}


def scalar(reader: GGUFReader, key: str, default: object = None) -> object:
    field = reader.get_field(key)
    return field.contents() if field is not None else default


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate MOE_PRUNE_CFG v2")
    parser.add_argument("--cfg", required=True, type=Path, help="existing v1 config (pools come from here)")
    parser.add_argument("--model", required=True, type=Path, help="source GGUF; its tables become the reference")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    cfg = json.loads(args.cfg.expanduser().read_text())
    reader = GGUFReader(args.model.expanduser().resolve(), "r")
    arch = str(scalar(reader, "general.architecture", ""))
    n_layer = int(scalar(reader, f"{arch}.block_count", 0))
    n_expert = int(scalar(reader, f"{arch}.expert_count", 0))

    ref_decode = scalar(reader, f"{arch}.moe_expert_prun")
    ref_prefill = scalar(reader, f"{arch}.moe_expert_prun_prefill")
    if ref_decode is None or ref_prefill is None:
        raise SystemExit(f"error: {args.model} is missing a prun table, run set_topk.py first")
    ref_decode = [int(x) for x in ref_decode]
    ref_prefill = [int(x) for x in ref_prefill]
    if len(ref_decode) != n_layer or len(ref_prefill) != n_layer:
        raise SystemExit("error: source tables do not cover every layer")

    out = {
        "schema": SCHEMA_OUT,
        "what_this_is": [
            "A build recipe, not a runtime config. Read it, then rebuild a pruned GGUF.",
            "Each arm is fully described by (a) which original expert ids each layer keeps,",
            "(b) the router budget per layer for decode, and (c) the same for prefill.",
            "v2 splits (b) and (c) because prefill is a separate regime with its own table.",
            "Pruning renumbers experts: the survivors keep their relative order and collapse",
            "down, so no remapping table is needed, but every per-expert array must be sliced.",
        ],
        "base_model": dict(cfg["base_model"]),
        "reference_model_tables": {
            "note": "per-layer budgets from the source model; defaults for v2 arms",
            "decode_topk_per_layer": ref_decode,
            "prefill_topk_per_layer": ref_prefill,
            "decode_mean": round(sum(ref_decode) / len(ref_decode), 3),
            "prefill_mean": round(sum(ref_prefill) / len(ref_prefill), 3),
            "expert_count": n_expert,
            "layer_count": n_layer,
        },
        "how_to_rebuild": dict(cfg["how_to_rebuild"]),
        "pools": cfg["pools"],
        "arms": {},
    }

    rebuild = out["how_to_rebuild"]
    rebuild["step_3_topk"] = [
        "Write TWO per-layer int32 arrays, both consumed by llama-graph.cpp moe_n_expert_used():",
        f"  {arch}.moe_expert_prun          -> decode  (ubatch.n_tokens <= 1)",
        f"  {arch}.moe_expert_prun_prefill  -> prefill (larger ubatches)",
        "Both are needed. Writing only the decode table silently loses the prefill tuning",
        "and pushes prefill back to a flat default, which raises expert traffic a lot.",
        "Values must be <= expert_count of the pruned file, so a budget can never point",
        "at an expert that no longer exists.",
        "Runtime override for experiments (no rebuild needed):",
        "  LLAMA_MOE_DECODE_TOPK_LAYERS / LLAMA_MOE_PREFILL_TOPK_LAYERS=\"31:5,38:7\"",
        "  LLAMA_MOE_DECODE_TOPK_LAYERS accepts a full per-layer string too.",
    ]

    # Carry v1 arms over, filling in the prefill table from the source model.
    for name, arm in cfg["arms"].items():
        dec = arm.get("decode_topk_per_layer", arm.get("topk_per_layer"))
        out["arms"][name] = {
            "pool": arm.get("pool"),
            "decode_topk_per_layer": dec,
            "prefill_topk_per_layer": arm.get("prefill_topk_per_layer", ref_prefill),
            "note": "migrated from v1: prefill table filled in from the source model",
        }

    for name, spec in LOCAL_ARMS.items():
        dec = spec.get("decode", "ref")
        if dec == "ref" or dec is None and "decode" not in spec:
            dec_tab = ref_decode
        elif dec is None:
            dec_tab = None
        else:
            dec_tab = [int(dec)] * n_layer
        out["arms"][name] = {
            "pool": spec["pool"],
            "decode_topk_per_layer": dec_tab,
            "prefill_topk_per_layer": ref_prefill,
            "note": spec["note"],
        }

    # Validate each arm budget against the kept expert count.
    for name, arm in out["arms"].items():
        pool = arm["pool"]
        if not pool:
            continue
        n_kept = out["pools"][pool]["n_kept_per_layer"]
        for key in ("decode_topk_per_layer", "prefill_topk_per_layer"):
            tab = arm[key]
            if tab is None:
                continue
            if any(int(v) > n_kept for v in tab):
                raise SystemExit(f"error: arm '{name}' {key} exceeds {n_kept} kept experts")

    args.out.expanduser().write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}")
    print(f"  schema   {SCHEMA_OUT}")
    print(f"  pools    {', '.join(out['pools'])}")
    print(f"  arms     {len(out['arms'])}")
    print(f"  reference decode mean {out['reference_model_tables']['decode_mean']}, "
          f"prefill mean {out['reference_model_tables']['prefill_mean']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
