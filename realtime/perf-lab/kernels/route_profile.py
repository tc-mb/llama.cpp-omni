"""Estimate hot-set coverage from the original benchmark, without rerouting."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from gguf import GGUFReader


def read_batches(files):
    out = {1: [], 81: []}
    for file in files:
        with np.load(file, allow_pickle=False) as z:
            ids, batches, offset = z["expert"], z["batch"], z["offset"]
        if ids.shape != (len(batches), 40, 8) or ids.dtype != np.uint8:
            raise ValueError(f"Unexpected layout in {file}")
        for b, size in zip(*np.unique(batches, return_counts=True)):
            if size in out:
                subset = batches == b
                if not np.array_equal(offset[subset], np.arange(size)):
                    raise ValueError(f"Unexpected offsets in {file} batch {b}")
                out[size].append(ids[subset])
    return {size: np.stack(values) for size, values in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("routes", type=Path, help="original outputs/full/routes")
    parser.add_argument("--pruned", type=Path, default=Path(__file__).resolve().parents[2] / "pruned-lt05")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("route-summary.json"))
    args = parser.parse_args()
    meta = json.loads((args.pruned / "mapping.json").read_text(encoding="utf-8-sig"))
    keep = np.zeros((40, 256), dtype=bool)
    for layer, mapped in enumerate(meta["new_id_to_old_id"]):
        keep[layer, mapped] = True
    assert keep.sum() == meta["kept"]
    sizes = np.zeros(40, dtype=np.int64)
    roles = np.zeros(40, dtype=np.int64)
    reader = GGUFReader(args.pruned / meta["model"], mode="r")
    for t in reader.tensors:
        m = re.fullmatch(r"blk\.(\d+)\.ffn_(up|down|gate)_exps\.weight", t.name)
        if m:
            layer = int(m[1])
            width = int(t.shape[2])
            assert width == keep[layer].sum() and t.n_bytes % width == 0
            sizes[layer] += t.n_bytes // width
            roles[layer] += 1
    assert np.all(roles == 3)

    paths = [args.routes / f"F{i:03d}.npz" for i in range(128)]
    train, test = read_batches(paths[:100]), read_batches(paths[100:])
    result = {
        "source": "original unpruned F000-F127, original expert IDs, no replacement of removed experts",
        "rank": "F000-F099 separately by batch size and layer, only retained IDs can be cached",
        "measure": "F100-F127, including all old IDs in denominators, pruning used the whole suite",
        "cpu_layers": "0-14 inclusive at ngl=26",
        "batch_sizes": {},
    }
    layers = np.arange(40)
    for batch, a in train.items():
        b = test[batch]
        hist = np.stack([np.bincount(a[:, :, layer].ravel(), minlength=256) for layer in layers])
        hist[~keep] = -1
        order = np.argsort(-hist, axis=1, kind="stable")
        rank = np.argsort(order, axis=1)
        ranks = rank[layers[:, None], b]
        selected = keep[layers[:, None], b]
        row = {"rank_batches": len(a), "test_batches": len(b)}
        for name, end in [("cpu", 15), ("all", 40)]:
            stats = {
                "retained_slot_pct": round(100 * selected[:, :, :end].mean(), 3),
                "top_per_layer": {},
            }
            for n in (8, 16, 32, 64, 96):
                assert n <= keep.sum(axis=1).min()
                hits = ranks[:, :, :end] < n
                stats["top_per_layer"][n] = {
                    "MiB": round(float(n * sizes[:end].sum()) / 2**20, 2),
                    "slot_hit_pct": round(100 * hits.mean(), 3),
                    "all_8_hit_pct_per_token_layer": round(100 * hits.all(axis=-1).mean(), 3),
                    "all_slots_hit_pct_per_token": round(100 * hits.all(axis=(-1,-2)).mean(), 3),
                }
            if batch > 1:
                counts = np.stack([
                    np.bincount(ids[:, layer].ravel(), minlength=256)
                    for ids in b for layer in layers[:end]
                ]).reshape(len(b), end, 256)
                counts *= keep[None, :end, :]
                active = (counts > 0).sum(axis=-1)
                bytes_per_batch = (active * sizes[:end]).sum(axis=1)
                stats["retained_unique_per_layer_p10_p50_p90"] = np.percentile(active, [10, 50, 90]).tolist()
                stats["retained_unique_MiB_per_batch_p50"] = round(float(np.median(bytes_per_batch))/2**20, 2)
                stats["retained_tokens_per_active_expert_p50_p90_p99"] = np.percentile(
                    counts[counts > 0], [50, 90, 99]).tolist()
            row[name] = stats
        result["batch_sizes"][batch] = row
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
