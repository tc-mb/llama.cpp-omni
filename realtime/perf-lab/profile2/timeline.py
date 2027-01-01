"""Inspect Nsight Systems CUDA APIs and transfers for real Omni input threads.

Usage: python3 timeline.py ~/minicpm55/perf-nsys/optimized19.sqlite
Requires NVTX ranges from ../nsight/marks.cpp. Reads an exported trace only.
Do not add host and device timings. Each row is averaged per llama_decode().
"""
import bisect
import collections
import pathlib
import sqlite3
import statistics
import sys


def report(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    names = dict(db.execute("select id,value from StringIds"))
    q = "select start,end,text,globalTid from NVTX_EVENTS where end is not null order by start"
    nvtx = [r for r in db.execute(q) if r[2]]
    tids = {tid for s, e, name, tid in nvtx if name == 'decode/embd/81'}
    calls = [(s, e, name, tid) for s, e, name, tid in nvtx
             if tid in tids and name.startswith("decode/")]
    starts = [s for s, e, name, tid in calls]
    sections = [[] for _ in calls]
    metrics = [collections.Counter() for _ in calls]
    tail = [None] * len(calls)
    groups = collections.defaultdict(list)
    kernels = {}
    copies = {}
    for i, (s, e, name, tid) in enumerate(calls):
        groups[name].append(i)
        metrics[i]["host.wall_ms"] = (e-s)/1e6

    def find(s, tid):
        i = bisect.bisect_right(starts, s)-1
        if i < 0 or calls[i][3] != tid:
            return -1
        return i

    def add(d, key, ms):
        d[key + ".n"] += 1
        d[key + ".ms"] += ms

    for s, e, name, tid in nvtx:
        i = find(s, tid)
        if i < 0 or s >= calls[i][1]:
            continue
        if name.startswith("graph/"):
            sections[i].append((s, e, name))
            add(metrics[i], "host." + name, (e-s)/1e6)
    last = [max(s for s, _, name in sec if name.startswith("graph/CUDA")) for sec in sections]
    begin = [[s for s, e, name in sec] for sec in sections]
    apis = {}
    for s, e, name, tid, corr in db.execute(
            "select start,end,nameId,globalTid,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME order by start"):
        i = find(s, tid)
        if i < 0:
            continue
        op = names[name].split("_v")[0]
        if s >= calls[i][1]:
            if "Synchronize" in op and tail[i] is None and s-calls[i][1] < 100_000_000:
                tail[i] = ((s-calls[i][1])/1e6, (e-s)/1e6)
            continue
        j = bisect.bisect_right(begin[i], s)-1
        sec = sections[i][j] if j >= 0 and s < sections[i][j][1] else None
        label = "final" if sec and sec[0] == last[i] else "front" if sec else "outside"
        apis[corr] = i, label
        add(metrics[i], "api." + label + "." + op, (e-s)/1e6)
    for s, e, short, corr in db.execute(
            "select start,end,shortName,correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start"):
        if corr not in apis:
            continue
        i, label = apis[corr]
        op = names[short]
        add(metrics[i], "gpu." + label + "." + op, (e-s)/1e6)
        kernels.setdefault((i, label), []).append((s, e, op))
    for s, e, size, kind, src, dst, corr in db.execute(
            "select start,end,bytes,copyKind,srcKind,dstKind,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY"):
        if corr not in apis:
            continue
        i, label = apis[corr]
        direction = {1:"H2D",2:"D2H",8:"D2D"}.get(kind, str(kind))
        op = f"{direction}.{size}B.{src}-{dst}"
        add(metrics[i], "copy." + label + "." + op, (e-s)/1e6)
        copies.setdefault((i, label), []).append((s, e, op))
    for name, indices in groups.items():
        print(f"\n{name} n={len(indices)}. Medians in milliseconds:")
        for key, values in {
            "llama_decode": [metrics[i]["host.wall_ms"] for i in indices],
            "next same-thread sync delay": [tail[i][0] for i in indices if tail[i]],
            "next same-thread sync duration": [tail[i][1] for i in indices if tail[i]],
            "wall through next sync": [metrics[i]["host.wall_ms"]+sum(tail[i]) for i in indices if tail[i]],
            "distance to next call on thread": [(starts[i+1]-starts[i])/1e6 for i in indices
                if i+1 < len(starts) and calls[i+1][3] == calls[i][3]],
        }.items():
            if values:
                print(f"{key:34} {statistics.median(values):8.3f} n={len(values)}")
        total = sum((metrics[i] for i in indices), collections.Counter())
        print("Mean per call, correlated activity (do not add overlapping entries)")
        for key in sorted(k[:-2] for k in total if k.endswith(".n")):
            print(f"{key:66} {total[key+'.n']/len(indices):7.2f} {total[key+'.ms']/len(indices):8.3f} ms")
        for label in ["front", "final"]:
            history = [k[2] for k in kernels.get((indices[0],label), [])]
            print(f"{label} first 58 kernels", " ".join(history[:58]))
            print(f"{label} recurrent 3-grams", collections.Counter(zip(history,history[1:],history[2:])).most_common(5))
            series = [(s, e, tag) for (s, e, tag) in kernels.get((indices[0],label), [])]
            for s, e, tag in copies.get((indices[0], label), []):
                if tag.startswith("D2D"):
                    idx = bisect.bisect_left([k[0] for k in series], s)
                    print("D2D sample", tag, history[max(0,idx-3):idx], history[idx:idx+3])
                    break


if __name__ == "__main__":
    report(pathlib.Path(sys.argv[1]))
