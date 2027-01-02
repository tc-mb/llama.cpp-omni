"""Read an Nsight SQLite report, partition wall time by annotated llama_decode calls.

GPU active_ms is a union of activity intervals within the call, not SM occupancy.
Runtime API sums and host NVTX ranges can overlap GPU work, never add these columns.
GPU bytes and category durations use API correlation IDs to include asynchronous
completions after the call. active_ms clips correlated activities to the call.
"""
import argparse
import bisect
import collections
import csv
import pathlib
import sqlite3
import statistics


def union(intervals):
    intervals = sorted(intervals)
    total, prev = 0, -10**20
    for start, end in intervals:
        total += max(0, end - max(start, prev))
        prev = max(prev, end)
    return total


def parse(db):
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    if "NVTX_EVENTS" not in tables:
        raise RuntimeError("No NVTX table, check injection")
    ranges = list(db.execute("SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL AND text IS NOT NULL ORDER BY start"))
    windows = [(s, e, n, t) for s, e, n, t in ranges if n.startswith("decode/") or n == "smoke"]
    if not windows:
        raise RuntimeError("No completed llama_decode calls. Check the capture window and LD_PRELOAD.")
    print(f"{len(windows)} windows, {len(ranges)} NVTX ranges")
    starts = [s for s, e, n, t in windows]
    details = [collections.defaultdict(list) for _ in windows]

    launches = {}

    def add(start, end, group, name, size=0, thread=None, corr=None):
        idx = launches.get(corr, bisect.bisect_right(starts, start)-1)
        if idx < 0:
            return
        _, finish, _, tid = windows[idx]
        if (start >= finish and corr not in launches) or (thread is not None and tid != thread):
            return
        details[idx][group].append((start, end, name, size))
        return idx

    for s, e, n, t in ranges:
        if n.startswith("graph/"):
            add(s, e, "cpu" if n.split("/")[1] == "CPU" else "enqueue", n, thread=t)
        elif n.startswith("sync/"):
            add(s, e, "sync", n, thread=t)
        elif n.startswith("upload/"):
            add(s, e, "upload", n, int(n.split("/")[-1]), thread=t)
    for kind, fields in {
        "RUNTIME": "nameId,globalTid", "KERNEL": "shortName", "GRAPH_TRACE": "graphId",
        "MEMSET": "bytes", "MEMCPY": "bytes,copyKind,srcKind",
    }.items():
        table = f"CUPTI_ACTIVITY_KIND_{kind}"
        if table not in tables:
            continue
        for s, e, corr, val, *rest in db.execute(f"SELECT start,end,correlationId,{fields} FROM {table}"):
            if kind == "RUNTIME":
                idx = add(s, e, "runtime", names[val].split("_v")[0], thread=rest[0])
                if idx is not None:
                    launches[corr] = idx
            elif kind == "MEMCPY":
                direction = {1: "h2d", 2: "d2h", 8: "d2d"}.get(rest[0], "copy")
                add(s, e, direction, {0: "pageable", 1: "pinned"}.get(rest[1], "other"), val, corr=corr)
            elif kind == "KERNEL":
                add(s, e, "kernel", names[val], corr=corr)
            elif kind == "GRAPH_TRACE":
                add(s, e, "graph", str(val), corr=corr)
            else:
                add(s, e, "memset", "memset", val, corr=corr)
    results = []
    top = collections.defaultdict(collections.Counter)
    for ix, ((s, e, label, tid), d) in enumerate(zip(windows, details)):
        r = dict(idx=ix, at_ms=s/1e6, label=label, wall_ms=(e-s)/1e6)
        activity = []
        for kind in ("cpu", "enqueue", "sync", "upload", "kernel", "graph", "h2d", "d2h", "d2d", "memset", "copy", "runtime"):
            ev = d[kind]
            intervals = [(a, b) for a, b, n, num in ev]
            r[f"{kind}_ms"] = union(intervals) / 1e6
            r[f"{kind}_n"] = len(ev)
            if kind in ("h2d", "d2h", "d2d", "upload"):
                r[f"{kind}_MiB"] = sum(num for a, b, n, num in ev) / 2**20
            if kind in ("kernel", "graph", "h2d", "d2h", "d2d", "copy", "memset"):
                activity.extend(intervals)
            if kind in ("runtime", "kernel"):
                for a, b, n, num in ev:
                    top[label, kind][n] += (b-a)/1e6
        r["active_ms"] = union((max(a,s), min(b,e)) for a,b in activity if a < e and b > s)/1e6
        r["device_ms"] = union(activity)/1e6
        r["pageable_MiB"] = sum(num for a, b, n, num in d["h2d"] if n == "pageable") / 2**20
        r["api_sync_ms"] = union((a, b) for a, b, n, _ in d["runtime"] if "Synchronize" in n)/1e6
        r["api_copy_ms"] = union((a, b) for a, b, n, _ in d["runtime"] if "Memcpy" in n)/1e6
        r["expert_MiB"] = sum(num for a, b, n, num in d["upload"] if "exps" in n)/2**20
        results.append(r)
    return results, top


def main():
    args = argparse.ArgumentParser()
    args.add_argument("trace", type=pathlib.Path)
    args.add_argument("--all", action="store_true")
    args.add_argument("--top", action="store_true")
    args = args.parse_args()
    with sqlite3.connect(args.trace.resolve().as_uri()+"?mode=ro", uri=True) as db:
        rows, top = parse(db)
    with args.trace.with_suffix(".csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["label"]].append(r)
    keys = "wall_ms cpu_ms enqueue_ms sync_ms upload_ms active_ms graph_ms kernel_ms h2d_ms h2d_MiB pageable_MiB expert_MiB api_sync_ms api_copy_ms".split()
    print("Medians per call (ms / MiB)")
    print(f"{'label':20} {'n':>4}", *(f"{k:>8}" for k in keys))
    for name, group in groups.items():
        print(f"{name:20} {len(group):4}", *(f"{statistics.median(r[k] for r in group):{max(8,len(k))}.2f}" for k in keys))
        if args.top:
            for kind in ("kernel", "runtime"):
                print(" ", kind, "mean sum per call (ms)", [(n, round(v/len(group), 3)) for n, v in top[name, kind].most_common(8)])
    if args.all:
        print("Per call")
        print("idx at_ms label", *keys)
        for r in rows:
            print(r["idx"], round(r["at_ms"], 2), r["label"], *(round(r[k], 3) for k in keys))


if __name__ == "__main__":
    main()
