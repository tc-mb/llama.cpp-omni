"""Attribute Nsight Systems SQLite events to NVTX llama_decode ranges (offline).

Use --out DIR for calls.csv, groups.csv, kernels.csv, runtime.csv. Every time
column is milliseconds. Per-group sums are totals, per-call means and quantiles
are in distinct columns. GPU-active means a time union, not GPU utilization,
memory bandwidth, or inference throughput. Correlated work is counted even when
it runs after the host function returned. cpu_gpu_overlap_ms measures CPU
graph NVTX overlapping work launched by that call. cpu_any_gpu_overlap_ms also
includes outstanding work from other selected decode ranges (single-GPU trace).
until_gpu_end_ms ends at the later of host return and last correlated GPU event.
through_sync_ms instead ends at the next same-thread Synchronize API return,
only if it starts within 100 ms of host return and before the next decode. Kernel names provide
a heuristic classification. Quantization includes unassigned activation packing.
Times at CPU, API and GPU levels overlap and MUST NOT be added together.
"""
import argparse
import bisect
import csv
import math
import re
import sqlite3
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

NS = 1_000_000
KINDS = ("moe", "quant", "vocab", "gdn", "attention", "other")
COPY = {1: "h2d", 2: "d2h", 8: "d2d"}


def merged(intervals):
    result = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], b))
        else:
            result.append((a, b))
    return result


def elapsed(segments):
    return sum(b - a for a, b in segments)


def intersection(x, y):
    a = b = ns = 0
    while a < len(x) and b < len(y):
        ns += max(0, min(x[a][1], y[b][1]) - max(x[a][0], y[b][0]))
        if x[a][1] <= y[b][1]:
            a += 1
        else:
            b += 1
    return ns


def classify(name, gx):
    # Match local SM89 symbols, not generic model-layer attribution. 128 rows
    # is the v3/v4 sliced control head; 248168 rows is the full vocabulary.
    if name == "mul_mat_vec_q" and gx in (128, 248168):
        return "vocab", f"{name}.rows{gx}"
    if name == "compact":
        return "vocab", name
    if ("moe" in name.lower() or name.startswith(("cpm_top8", "minicpm_mmq",
            "minicpm_topk", "mm_ids", "k_argsort"))):
        return "moe", name
    if name.startswith(("gated_delta", "ssm_conv")):
        return "gdn", name
    if name.startswith(("flash_attn", "rope_", "soft_max")):
        return "attention", name
    if name.startswith(("mul_mat_q", "mul_mat_vec_q", "quantize_")):
        return "quant", name
    return "other", name


def read_db(db, anchors):
    tables = {t for t, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for key in ("NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_KERNEL"):
        if key not in tables:
            raise RuntimeError("Required table missing: " + key + ". Capture NVTX + CUDA with graph node tracing.")
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    indexes, starts = defaultdict(list), defaultdict(list)
    calls = []
    dropped = 0
    # Exclude prompt initialization even when it shares the LLM worker. In the
    # local server decode/embd/60 is the reference audio, not a video frame.
    for a, b, text, tid in db.execute(
            "SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE end>start AND text LIKE 'decode/%' ORDER BY start"):
        match = re.fullmatch(r"decode/(embd|tokens)/(\d+)", text)
        if not match:
            continue
        size = int(match[2])
        if tid not in indexes:
            ok = size in anchors if anchors else (16 <= size <= 128 and size != 60)
            if match[1] != "embd" or not ok:
                dropped += 1
                continue
        if indexes[tid] and a < calls[indexes[tid][-1]][1]:
            raise RuntimeError("Overlapping decode ranges on one thread")
        starts[tid].append(a)
        indexes[tid].append(len(calls))
        calls.append((a, b, text, tid))
    if not calls:
        raise RuntimeError("No multimodal decode range. Inspect the trace or specify --anchors 81,84,...")
    print(f"{len(calls)} decode calls on {len(indexes)} threads; excluded {dropped} before/outside anchors")
    for tid, ids in indexes.items():
        print(f"  globalTid={tid} from {calls[ids[0]][2]} n={len(ids)}")

    def preceding(tid, t):
        i = bisect.bisect_right(starts[tid], t) - 1
        return indexes[tid][i] if i >= 0 else None

    cpu = defaultdict(list)
    api_calls = defaultdict(Counter)
    api_times = defaultdict(Counter)
    counts = [Counter() for _ in calls]
    after = {}
    links = {}
    for tid in indexes:
        for a, b in db.execute(
                "SELECT start,end FROM NVTX_EVENTS WHERE globalTid=? AND text LIKE 'graph/CPU/%' AND end>start", (tid,)):
            idx = preceding(tid, a)
            if idx is not None and a < calls[idx][1]:
                cpu[idx].append((a, min(b, calls[idx][1])))
        for a, b, name_id, corr in db.execute(
                "SELECT start,end,nameId,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                "WHERE globalTid=? AND end>=start ORDER BY start", (tid,)):
            idx = preceding(tid, a)
            if idx is None:
                continue
            _, finish, tag, _ = calls[idx]
            name = names[name_id].split("_v")[0]
            sync = "Synchronize" in name
            if a >= finish:
                if sync and idx not in after and a-finish < 100*NS:
                    after[idx] = (a, b)
                continue
            # globalTid embeds the process in its upper bits, as globalPid
            # with the low 24 bits cleared in Nsight Systems CUDA tables.
            if corr is not None and corr > 0:
                key = (tid >> 24, corr)
                if key in links and links[key] != idx:
                    raise RuntimeError(f"Ambiguous correlation {key}")
                links[key] = idx
            api_calls[tag][name] += 1
            api_times[tag][name] += b - a
            counts[idx]["api_ms"] += b-a
            if sync:
                counts[idx]["api_sync_ms"] += b-a
                counts[idx]["api_sync_n"] += 1

    activity = defaultdict(list)
    kernels = defaultdict(Counter)
    kernel_ns = defaultdict(Counter)
    for kind, extra in (("KERNEL", "shortName,gridX"), ("MEMCPY", "bytes,copyKind"), ("MEMSET", "bytes,0")):
        table = "CUPTI_ACTIVITY_KIND_" + kind
        if table not in tables:
            continue
        sql = f"SELECT start,end,globalPid,correlationId,{extra} FROM {table} WHERE end>=start"
        for a, b, pid, corr, x, y in db.execute(sql):
            idx = links.get((pid >> 24, corr))
            if idx is None:
                continue
            tag, ct = calls[idx][2], counts[idx]
            activity[idx].append((a, b))
            if kind == "KERNEL":
                group, label = classify(names[x], y)
                kernels[tag][(group, label)] += 1
                kernel_ns[tag][(group, label)] += b - a
                ct[group+"_ms"] += b-a
                ct["kernel_ms"] += b-a
                ct["kernel_n"] += 1
            else:
                group = COPY.get(y, "other_copy") if kind == "MEMCPY" else "memset"
                ct[group+"_ms"] += b-a
                ct[group+"_bytes"] += x
                ct[group+"_n"] += 1

    if not any(kernels.values()):
        raise RuntimeError("No kernel linked. Verify API capture, process IDs and --cuda-graph-trace=node.")
    all_gpu = merged([period for batch in activity.values() for period in batch])
    all_gpu_starts = [x for x,_ in all_gpu]
    results = []
    for i, (a,b,tag,tid) in enumerate(calls):
        r = counts[i]
        gpu = merged(activity[i])
        host = merged(cpu[i])
        r["wall_ms"] = b-a
        r["cpu_graph_ms"] = elapsed(host)
        r["cpu_graph_n"] = len(cpu[i])
        lo = max(0, bisect.bisect_right(all_gpu_starts, a)-1)
        hi = bisect.bisect_left(all_gpu_starts, b)
        current_gpu = all_gpu[lo:hi]
        r["any_gpu_inside_ms"] = intersection(current_gpu, [(a,b)])
        r["cpu_any_gpu_overlap_ms"] = intersection(current_gpu, host)
        r["until_gpu_end_ms"] = max(b, gpu[-1][1] if gpu else b)-a
        r["gpu_active_ms"] = elapsed(gpu)
        r["gpu_inside_ms"] = intersection(gpu, [(a,b)])
        r["gpu_outside_ms"] = r["gpu_active_ms"] - r["gpu_inside_ms"]
        r["cpu_gpu_overlap_ms"] = intersection(gpu, host)
        r["cpu_only_ms"] = r["cpu_graph_ms"] - r["cpu_gpu_overlap_ms"]
        r["gpu_only_ms"] = r["gpu_inside_ms"] - r["cpu_gpu_overlap_ms"]
        r["neither_ms"] = b-a - r["cpu_only_ms"] - r["gpu_inside_ms"]
        r["post_sync_n"] = int(i in after)
        if i in after:
            p,q = after[i]
            r["post_sync_ms"] = q-p
            r["through_sync_ms"] = q-a
        assert r["neither_ms"] >= 0
        assert r["cpu_any_gpu_overlap_ms"] >= r["cpu_gpu_overlap_ms"]
        assert r["any_gpu_inside_ms"] >= r["gpu_inside_ms"]
        assert sum(r[g+"_ms"] for g in KINDS) == r["kernel_ms"]
        results.append(dict(idx=i, globalTid=tid, tag=tag, start_ns=a, end_ns=b,
                            **{k:v/NS if k.endswith("_ms") else v for k,v in r.items()}))
    return results, kernels, kernel_ns, api_calls, api_times

def summarize(rows, kernels, kernel_ns, api_calls, api_times):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["tag"]].append(row)
    groups, details, runtime = [], [], []
    for tag, bucket in buckets.items():
        n = len(bucket)
        g = dict(tag=tag, calls=n)
        for k in COLUMNS:
            valid = [r.get(k,0) for r in bucket
                     if k not in ("post_sync_ms","through_sync_ms") or r["post_sync_n"]]
            if not valid:
                continue
            g[k+"_total"] = sum(valid)
            g[k+"_mean"] = st.mean(valid)
            if k.endswith("_ms"):
                g[k+"_median"] = st.median(valid)
                g[k+"_p95"] = sorted(valid)[math.ceil(len(valid)*.95)-1]
        g["cpu_overlap_pct"] = 100*g["cpu_gpu_overlap_ms_total"]/max(1e-9,g["cpu_graph_ms_total"])
        g["cpu_any_overlap_pct"] = 100*g["cpu_any_gpu_overlap_ms_total"]/max(1e-9,g["cpu_graph_ms_total"])
        g["gpu_inside_pct"] = 100*g["gpu_inside_ms_total"]/g["wall_ms_total"]
        g["no_kernel_calls"] = sum(not r.get("kernel_n",0) for r in bucket)
        groups.append(g)
        print(f"{tag} n={n} (no linked kernels: {g['no_kernel_calls']}) mean ms " +
              " ".join(f"{key}={g[key+'_ms_mean']:.3f}" for key in
              ("wall","cpu_graph","gpu_active","gpu_inside","cpu_gpu_overlap","neither","api_sync","kernel")))
        print("  kernel sum by family, ms/call", " ".join(f"{k}={g[k+'_ms_mean']:.3f}" for k in KINDS))
        print("  copies", " ".join(f"{k}={g[k+'_bytes_mean']/2**20:.3f}MiB/{g[k+'_ms_mean']:.3f}ms" for k in COPY.values()))
        for (family, name), ns in kernel_ns[tag].most_common():
            count = kernels[tag][family, name]
            details.append(dict(tag=tag,family=family,kernel=name,launches=count,
                                launches_per_call=count/n,total_ms=ns/NS,ms_per_call=ns/n/NS,
                                us_per_launch=ns/count/1000,kernel_sum_pct=100*ns/max(1,sum(kernel_ns[tag].values()))))
        for name, ns in api_times[tag].most_common():
            count = api_calls[tag][name]
            runtime.append(dict(tag=tag,api=name,calls=count,calls_per_decode=count/n,total_ms=ns/NS,
                                ms_per_decode=ns/n/NS,us_per_api=ns/count/1000))
    return groups, details, runtime


COLUMNS = ["wall_ms","cpu_graph_ms","gpu_active_ms","gpu_inside_ms","cpu_gpu_overlap_ms",
           "cpu_only_ms","gpu_only_ms","neither_ms","gpu_outside_ms","kernel_ms","kernel_n",
           "any_gpu_inside_ms","cpu_any_gpu_overlap_ms","until_gpu_end_ms","cpu_graph_n","api_ms","api_sync_ms","api_sync_n","post_sync_n","post_sync_ms","through_sync_ms"]
COLUMNS += [k+"_ms" for k in KINDS]
COLUMNS += [k+"_"+s for k in (*COPY.values(),"memset","other_copy") for s in ("n","bytes","ms")]


def save(path, rows, columns=None):
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            out = {}
            for k in columns:
                v = row.get(k, 0 if k in COLUMNS and k not in ("post_sync_ms","through_sync_ms") else "")
                out[k] = round(v, 6) if isinstance(v, float) else v
            writer.writerow(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--out", type=Path, help="Output directory, default <sqlite-stem>-gpu")
    parser.add_argument("--anchors", help="Allowed first embedding sizes, e.g. 81,84,26. Default 16..128 except 60")
    args = parser.parse_args()
    anchors = set(map(int,args.anchors.split(","))) if args.anchors else None
    out = args.out or args.sqlite.with_name(args.sqlite.stem+"-gpu")
    with sqlite3.connect(args.sqlite.resolve().as_uri()+"?mode=ro",uri=True) as db:
        db.execute("PRAGMA query_only=ON")
        rows, *rest = read_db(db,anchors)
    groups, kernels, runtime = summarize(rows, *rest)
    out.mkdir(parents=True,exist_ok=True)
    save(out/"calls.csv", rows, ["idx","globalTid","tag","start_ns","end_ns",*COLUMNS])
    save(out/"groups.csv", groups)
    save(out/"kernels.csv", kernels)
    save(out/"runtime.csv", runtime)
    print("Output:",out)


if __name__ == "__main__":
    main()
