#!/usr/bin/env python3
"""Quantize the APM (whisper encoder) F16 matrix weights to reduce memory.

llama-quantize rejects the whisper architecture; this changes storage precision
of F16 matrix weights only and leaves F32 tensors untouched.

    ./tools/moe/quantize_apm.py --model <audio-F16.gguf> --out <audio-q8.gguf> --type Q8_0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gguf-py"))

from gguf import GGUFReader, GGUFWriter, GGUFValueType, quants  # noqa: E402

MIN_BYTES = 64 * 1024


def main() -> int:
    ap = argparse.ArgumentParser(description="Quantize an APM/whisper GGUF")
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--type", default="Q8_0", choices=["Q8_0", "Q5_K", "Q4_K"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = args.model.expanduser().resolve()
    dst = args.out.expanduser().resolve()
    if not src.is_file():
        raise SystemExit(f"missing {src}")

    reader = GGUFReader(src, "r")
    arch = str(reader.get_field("general.architecture").contents())
    qtype = getattr(quants.GGMLQuantizationType, args.type)
    block = quants.GGML_QUANT_SIZES[qtype][0]

    plan: dict[str, np.ndarray] = {}
    total_before = 0
    total_after = 0
    for t in reader.tensors:
        total_before += int(t.n_bytes)
        n_bytes = int(t.n_bytes)
        if t.tensor_type.name == "F16" and n_bytes >= MIN_BYTES:
            f32 = t.data.astype(np.float32)
            if f32.ndim >= 1 and f32.shape[-1] % block == 0:
                q = quants.quantize(f32, qtype)
                plan[t.name] = q
                total_after += int(q.nbytes)
                continue
        total_after += n_bytes

    print(f"source : {src}")
    print(f"  arch={arch} tensors={len(reader.tensors)}  {total_before/1024/1024:.1f} MiB")
    print(f"  quantize {len(plan)} tensors -> {args.type}")
    print(f"  estimated output: {total_after/1024/1024:.1f} MiB "
          f"({100.0*total_after/total_before:.0f}%)")
    if args.dry_run:
        return 0

    writer = GGUFWriter(dst, arch, use_temp_file=False)
    writer.data_alignment = int(reader.alignment)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or not field.types:
            continue
        sub_type = field.types[-1] if field.types[0] == GGUFValueType.ARRAY else None
        writer.add_key_value(name, field.contents(), field.types[0], sub_type)

    for t in reader.tensors:
        q = plan.get(t.name)
        if q is not None:
            writer.add_tensor_info(t.name, list(reversed(t.shape.tolist())),
                                   np.float32, int(q.nbytes), raw_dtype=qtype)
        else:
            writer.add_tensor_info(t.name, list(reversed(t.shape.tolist())),
                                   np.float32, int(t.n_bytes), raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    fout = writer.fout[0]
    padding = (-fout.tell()) % int(writer.data_alignment)
    if padding:
        fout.write(b"\0" * padding)

    align = int(writer.data_alignment)
    for t in reader.tensors:
        q = plan.get(t.name)
        payload = q.tobytes() if q is not None else t.data.tobytes()
        fout.write(payload)
        pad = (-len(payload)) % align
        if pad:
            fout.write(b"\0" * pad)

    fout.flush()
    fout.close()
    size = dst.stat().st_size
    print(f"  -> {dst}  {size/1024/1024:.1f} MiB ({100.0*size/total_before:.0f}% of source)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
