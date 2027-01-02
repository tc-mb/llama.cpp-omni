#!/usr/bin/env python3
"""Replay historic full-model routing decisions on CPU. Never reroute, load tensor data or run inference."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
from gguf import GGUFReader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
import os
ROUTES = Path(os.environ.get("OMNI_CUA_FULL",str(Path.home()/"minicpm-cua/outputs/full")))/"routes" 
GGUF = ROOT / "MiniCPM-o-5_5-gguf" / "MiniCPM-o-5_5-Q4_K_M.gguf"
MIB = 1 << 20
LAYERS, WIDTH, TOP = 40, 256, 8
N = LAYERS * WIDTH
BUDGET = 6144 * MIB
CUT = 27
ALPHA = 0.5

def expert_size(file):
    # One addressable cache slot holds all three weight matrices, including scales.
    sizes = np.zeros(LAYERS, np.int64)
    seen = set()
    for t in GGUFReader(file, mode="r").tensors:
        m = re.fullmatch(r"blk\.(\d+)\.ffn_(up|down|gate)_exps\.weight", t.name)
        if m:
            assert int(t.shape[2]) == WIDTH and t.n_bytes % WIDTH == 0
            assert m.groups() not in seen
            seen.add(m.groups())
            sizes[int(m[1])] += t.n_bytes // WIDTH
    assert len(seen) == 3 * LAYERS and (sizes > 0).all()
    return np.repeat(sizes, WIDTH)

def load(directory, i):
    key = f"F{i:03}"
    events = [json.loads(line) for line in (directory / (key + ".jsonl")).read_text(encoding="utf-8").splitlines()]
    starts = [e["batch_observed"] for e in events if e["type"] == "response.unit.started"]
    meta = json.loads((directory / (key + ".json")).read_text(encoding="utf-8"))
    with np.load(directory / (key + ".npz"), allow_pickle=False) as z:
        b = z["batch"]
        idx = z["expert"]
        offset = z["offset"]
    assert idx.dtype == np.uint8 and idx.shape == (len(b), LAYERS, TOP)
    assert np.all(b[1:] >= b[:-1])
    keys, first, lengths = np.unique(b, return_index=True, return_counts=True)
    assert list(lengths) == meta["batch_sizes"]
    assert np.array_equal(offset, np.arange(len(b)) - np.repeat(first, lengths))
    start = int(np.searchsorted(b, starts[0]))
    assert start == 944
    multi = (lengths > 1) & (first >= start)
    batches = keys[multi].tolist()
    assert len(batches) == meta["unit_count"]
    # The last F007 send was recorded but no corresponding unit.started was logged.
    if i == 7:
        assert starts == batches[:-1] and batches[-1] == 1022
    else:
        assert starts == batches
    ids = idx.astype(np.int32) + (WIDTH * np.arange(LAYERS, dtype=np.int32))[:, None]
    edges = np.r_[first[multi], len(b)]
    for t, (a, end, pre) in enumerate(zip(edges, edges[1:], lengths[multi])):
        yield key, t, ids[a:end], int(pre)

def target(freq, size):
    # Stable density order. Fill slack if a smaller tensor still fits.
    order = np.argsort(-freq / size, kind="stable")
    end = np.searchsorted(np.cumsum(size[order]), BUDGET, side="right")
    mask = np.zeros(N, dtype=bool)
    mask[order[:end]] = True
    remaining = BUDGET - size[mask].sum()
    if remaining >= size.min():
        extra = order[end:][size[order[end:]] <= remaining]
        if extra.size:
            mask[extra[0]] = True
    assert BUDGET - size.min() < size[mask].sum() <= BUDGET
    return mask, order

def update(live, recent, size, limit):
    wanted, order = target(recent, size)
    if limit is None:
        return wanted
    # Highest-scoring missing members in. Lowest-scoring outsiders out.
    entering = order[wanted[order] & ~live[order]][:limit]
    leaving = order[~wanted[order] & live[order]][::-1]
    candidate = live.copy()
    candidate[entering] = True
    deficit = size[candidate].sum() - BUDGET
    if deficit > 0:
        evict = 1 + np.searchsorted(np.cumsum(size[leaving]), deficit)
        candidate[leaving[:evict]] = False
    assert (candidate & ~live).sum() <= limit and size[candidate].sum() <= BUDGET
    return candidate

def stage_stats(on_gpu, stage):
    # Prefill contains one multi-token batch. The tail is a series of batch size 1.
    gpu = int(on_gpu.sum())
    cpu_layers = (~on_gpu).any(axis=(0, 2)) if stage == "prefill" else (~on_gpu).any(axis=2)
    return dict(tokens=len(on_gpu), gpu_slots=gpu, cpu_slots=on_gpu.size-gpu,
                batches=cpu_layers.size // LAYERS, cpu_layers=int(cpu_layers.sum()))

def evaluate(frames, size, prior, initial, name, limit, reset):
    data = {"prefill":Counter(), "single":Counter()}
    live = initial.copy()
    recent = prior.copy()
    log = []
    for j, (case, index, ids, pre) in enumerate(frames):
        if j == 0 or (reset and index == 0):
            live = initial.copy()
            recent = prior.copy()
        served = live[ids]
        row = dict(mode="per_case" if reset else "persistent", policy=name, case=case, frame=index,
                   residents=int(live.sum()), used_MiB=size[live].sum()/MIB)
        for stage, result in [("prefill",served[:pre]),("single",served[pre:])]:
            counts = stage_stats(result, stage)
            data[stage].update(counts)
            row.update({stage+"_"+k: v for k,v in counts.items()})
        # First account the entire frame. Never use current routes to serve that frame.
        after = live
        if limit != 0 and j+1 < len(frames):
            if reset and frames[j+1][1] == 0:
                after = initial  # Record the restore bytes separately, no last-frame promotion.
            else:
                recent = (1-ALPHA)*recent + ALPHA*np.bincount(ids.ravel(), minlength=N)/len(ids)
                after = update(live, recent, size, limit)
        entering = after & ~live
        restore = reset and j+1 < len(frames) and frames[j+1][1] == 0
        row["entering"] = 0 if restore else int(entering.sum())
        row["upload_MiB"] = 0 if restore else size[entering].sum()/MIB
        row["restore_MiB"] = size[entering].sum()/MIB if restore else 0
        log.append(row)
        live = after
    summary = dict(mode=log[0]["mode"], policy=name, frames=len(frames),
                   mean_residents=float(np.mean([row["residents"] for row in log])),
                   mean_used_MiB=float(np.mean([row["used_MiB"] for row in log])))
    for stage, counts in data.items():
        summary[stage+"_tokens"] = counts["tokens"]
        summary[stage+"_batches"] = counts["batches"]
        for where in ("gpu","cpu"):
            summary[stage+"_"+where+"_pct"] = 100*counts[where+"_slots"]/(counts["tokens"]*LAYERS*TOP)
        summary[stage+"_cpu_layers_per_batch"] = counts["cpu_layers"]/counts["batches"]
    summary["all_gpu_pct"] = 100*sum(s["gpu_slots"] for s in data.values())/(sum(s["tokens"] for s in data.values())*LAYERS*TOP)
    summary["mean_entries"] = float(np.mean([row["entering"] for row in log]))
    summary["mean_upload_MiB"] = float(np.mean([row["upload_MiB"] for row in log]))
    summary["max_upload_MiB"] = float(np.max([row["upload_MiB"] for row in log]))
    summary["restore_MiB_per_frame"] = float(np.mean([row["restore_MiB"] for row in log]))
    return summary, log

def save(name, rows):
    with (HERE/name).open("w", encoding="utf-8", newline="") as out:
        writer=csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    args = argparse.ArgumentParser()
    args.add_argument("--routes", type=Path, default=ROUTES)
    args.add_argument("--gguf", type=Path, default=GGUF)
    opts=args.parse_args()
    size = expert_size(opts.gguf)
    fixed = np.arange(N) >= CUT*WIDTH
    assert size[fixed].sum() == BUDGET
    total = np.zeros(N, dtype=np.int64)
    tokens = nframes = 0
    for i in range(100):
        for _, _, ids, _ in load(opts.routes,i):
            total += np.bincount(ids.ravel(), minlength=N)
            tokens += len(ids)
            nframes += 1
    prior = total / tokens
    warm, _ = target(prior, size)
    test = [f for i in range(100,128) for f in load(opts.routes,i)]
    assert len(test) == 210 and tokens+sum(len(f[2]) for f in test)==115433
    print("train_frames", nframes, "train_tokens", tokens, "test_frames", len(test),
          "cost_MiB", np.unique(size)/MIB, "static_slots", warm.sum(),
          "initial_load_from_fixed_MiB", size[warm & ~fixed].sum()/MIB)
    summaries = []
    records = []
    for reset in (False,True):
        for policy,initial,limit in [("fixed",fixed,0),("static",warm,0),("ema8",warm,8),("ema16",warm,16),("ema_unlimited",warm,None)]:
            result, log = evaluate(test, size, prior, initial, policy, limit, reset)
            summaries.append(result)
            records.extend(log)
            print(*(round(v,4) if isinstance(v,float) else v for v in result.values()))
    save("summary.csv", summaries)
    save("frames.csv", records)
    save("prior.csv", [dict(layer=i//WIDTH, expert=i%WIDTH, bytes=int(size[i]),
                            hits=int(total[i]), tokens=tokens, in_static=int(warm[i])) for i in range(N)])
if __name__=="__main__":
    main()
