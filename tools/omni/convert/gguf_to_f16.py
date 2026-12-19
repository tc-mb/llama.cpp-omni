#!/usr/bin/env python3
"""Convert exported token2wav GGUF weights from F32 to F16.

Only 2D+ tensors above --min-elems are converted; biases, norms and cache
tensors stay F32.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "gguf-py"))
import gguf

CACHE_SUFFIXES = ("_cache",)

# causal_hift requires F32 weights in the vocoder loader.
DEFAULT_SKIP = ("causal_hift.gguf",)


def should_convert(t, include_cache, min_elems):
    if len(t.shape) < 2:
        return False
    if not include_cache and any(t.name.endswith(s) for s in CACHE_SUFFIXES):
        return False
    n = 1
    for d in t.shape:
        n *= int(d)
    if n < min_elems:
        return False
    return t.tensor_type == gguf.GGMLQuantizationType.F32


def convert_file(src, dst, include_cache, min_elems):
    reader = gguf.GGUFReader(str(src))
    writer = gguf.GGUFWriter(str(dst), reader.get_field("general.architecture").contents())

    total_before = total_after = 0
    for name, field in reader.fields.items():
        if name.startswith("GGUF."):
            continue
        try:
            writer.add_key_value(name, field.contents(), field.types[0] if field.types else None)
        except Exception:
            pass

    converted = []
    for t in reader.tensors:
        data = t.data
        total_before += data.nbytes
        if should_convert(t, include_cache, min_elems):
            # Keep the numpy layout of t.data (t.shape uses reversed ggml order).
            arr = np.ascontiguousarray(data.astype(np.float16))
            writer.add_tensor(t.name, arr)
            total_after += arr.nbytes
            converted.append(t.name)
        else:
            writer.add_tensor(t.name, np.ascontiguousarray(data))
            total_after += data.nbytes

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return total_before, total_after, len(converted)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="directory with exported token2wav GGUF files")
    ap.add_argument("out", type=Path, help="output directory")
    ap.add_argument("--include-cache", action="store_true",
                    help="also convert cache tensors (requires matching C++ changes)")
    ap.add_argument("--min-elems", type=int, default=4096,
                    help="keep tensors smaller than this in F32 (default: 4096)")
    ap.add_argument("--skip", nargs="*", default=list(DEFAULT_SKIP),
                    help=f"GGUF filenames to copy unchanged (default: {' '.join(DEFAULT_SKIP)})")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    grand_before = grand_after = 0
    for src in sorted(args.src.glob("*.gguf")):
        dst = args.out / src.name
        if src.name in args.skip:
            shutil.copy2(src, dst)
            size = src.stat().st_size
            grand_before += size
            grand_after += size
            print(f"{src.name:22s} {size/1048576:8.1f} MiB -> copied unchanged (F32)")
            continue
        b, a, n = convert_file(src, dst, args.include_cache, args.min_elems)
        grand_before += b
        grand_after += a
        print(f"{src.name:22s} {b/1048576:8.1f} MiB -> {a/1048576:8.1f} MiB ({n} tensors -> F16)")
    print(f"{'total':22s} {grand_before/1048576:8.1f} MiB -> {grand_after/1048576:8.1f} MiB "
          f"(-{(grand_before-grand_after)/1048576:.1f} MiB)")


if __name__ == "__main__":
    main()
