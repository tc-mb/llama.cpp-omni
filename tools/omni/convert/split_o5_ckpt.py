#!/usr/bin/env python3
"""Split a MiniCPM-o-5_5 merged checkpoint into the per-component files that
tools/omni/convert/*.py expect.

The delivered checkpoint is a single torch.save() blob (73 GB). This script
keeps only the tensors each converter needs and writes them as small
safetensors-free .pt dicts, so the downstream converters do not have to hold
the whole model in RAM.

Usage:
    python split_o5_ckpt.py --ckpt <merged.pt> --output-dir <dir>
"""

import argparse
import json
import shutil
from pathlib import Path

import torch


# Top-level prefixes in the merged checkpoint (`resampler` holds the final
# DownsampleMLP; `vit_merger` holds the window-attention merger).
COMPONENTS = {
    "llm":                 ("llm.",),
    "vpm":                 ("vpm.",),
    "vit_merger":          ("vit_merger.",),
    "resampler":           ("resampler.",),
    "apm":                 ("apm.", "audio_projection_layer."),
    "tts":                 ("tts.",),
}

RESAMPLER_MAP = {
    "resampler.mlp.0.mlp.0": "mm.up",
    "resampler.mlp.0.mlp.2": "mm.down",
    "resampler.mlp.0.pre_norm": "mm.input_norm",
}


def classify(name: str):
    for component, prefixes in COMPONENTS.items():
        for prefix in prefixes:
            if name.startswith(prefix):
                return component
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--hf-config-dir", type=Path,
                        help="Directory holding config.json / preprocessor_config.json for the model "
                             "(convert_vpm.py reads block_count and image params from them)")
    args = parser.parse_args()

    out = args.output_dir
    for name in ("llm", "vpm", "apm", "tts"):
        (out / name).mkdir(parents=True, exist_ok=True)

    print(f"loading {args.ckpt} (this streams the blob, expect it to take a while)")
    state = torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=True)
    print(f"loaded {len(state)} tensors")

    buckets = {name: {} for name in COMPONENTS}
    unknown = []
    for name, tensor in state.items():
        component = classify(name)
        if component is None:
            unknown.append(name)
            continue
        buckets[component][name] = tensor

    for component, tensors in buckets.items():
        print(f"  {component:12s} {len(tensors):5d} tensors")
    if unknown:
        print(f"  unmapped     {len(unknown):5d} tensors (first 5: {unknown[:5]})")

    dtype = getattr(torch, args.dtype)

    vpm = {name.replace("vpm.", "", 1): tensor.to(dtype) for name, tensor in buckets["vpm"].items()}
    torch.save(vpm, out / "vpm" / "minicpmv.clip")
    print(f"saved vpm/minicpmv.clip ({len(vpm)} tensors)")

    projector = {}
    for src, dst in RESAMPLER_MAP.items():
        for suffix in (".weight", ".bias"):
            key = src + suffix
            if key not in buckets["resampler"]:
                raise SystemExit(f"resampler is missing expected tensor: {key}")
            projector[key] = buckets["resampler"][key].to(dtype)
    torch.save(projector, out / "vpm" / "minicpmv.projector")
    print(f"saved vpm/minicpmv.projector ({len(projector)} tensors): {sorted(projector)}")

    merger = {name: tensor.to(dtype) for name, tensor in buckets["vit_merger"].items()}
    torch.save(merger, out / "vpm" / "minicpmv.vit_merger")
    print(f"saved vpm/minicpmv.vit_merger ({len(merger)} tensors)")

    apm = {name: tensor.to(dtype) for name, tensor in buckets["apm"].items()}
    torch.save(apm, out / "apm" / "minicpmo.whisper")
    print(f"saved apm/minicpmo.whisper ({len(apm)} tensors)")

    tts = {name.replace("tts.", "", 1): tensor.to(dtype) for name, tensor in buckets["tts"].items()}
    torch.save(tts, out / "tts" / "minicpmo.tts")
    print(f"saved tts/minicpmo.tts ({len(tts)} tensors)")

    if args.hf_config_dir:
        for name in ("config.json", "preprocessor_config.json"):
            src = args.hf_config_dir / name
            if src.is_file():
                shutil.copy2(src, out / "vpm" / name)
                print(f"copied {name} -> vpm/")
            else:
                print(f"warning: {src} not found")

    report = {        "source": str(args.ckpt),
        "dtype": args.dtype,
        "tensor_counts": {name: len(tensors) for name, tensors in buckets.items()},
        "unmapped": unknown[:50],
        "unmapped_total": len(unknown),
        "resampler_map": RESAMPLER_MAP,
    }
    (out / "split-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out / 'split-report.json'}")


if __name__ == "__main__":
    main()
