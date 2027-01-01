"""Measure actual copy/synchronization APIs in one Nsight Systems capture.

Use CPU-thread call windows for attribution. CUDA API wait time may overlap
GPU compute and must not be added to graph timing or taken as recoverable.
"""
import argparse
import bisect
from collections import Counter, defaultdict
from pathlib import Path
import sqlite3
from statistics import median


parser = argparse.ArgumentParser()
parser.add_argument("capture", type=Path)
args = parser.parse_args()
db = sqlite3.connect(args.capture.resolve().as_uri() + "?mode=ro", uri=True)
windows = db.execute("""SELECT start,end,text,globalTid FROM NVTX_EVENTS
                        WHERE text IN ('decode/tokens/1','decode/tokens/3','decode/embd/81')
                        AND end IS NOT NULL ORDER BY start""").fetchall()
starts = [w[0] for w in windows]
calls = [Counter() for _ in windows]
sizes = defaultdict(Counter)
by_correlation = {}

for start, end, tid, corr, name in db.execute("""
        SELECT r.start,r.end,r.globalTid,r.correlationId,n.value
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds n ON n.id=r.nameId
        WHERE n.value LIKE '%Memcpy%' OR n.value LIKE '%Synchronize%'"""):
    idx = bisect.bisect_right(starts, start) - 1
    if idx < 0 or tid != windows[idx][3] or start >= windows[idx][1]:
        continue
    kind = "copy" if "Memcpy" in name else "sync"
    calls[idx][kind + "_count"] += 1
    calls[idx][kind + "_ms"] += (end - start)/1e6
    if kind == "copy":
        by_correlation[corr] = idx

for corr, direction, size in db.execute("""
        SELECT correlationId,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE copyKind IN (1,2)"""):
    idx = by_correlation.get(corr)
    if idx is None:
        continue
    kind = "h2d" if direction == 1 else "d2h"
    calls[idx][kind + "_MiB"] += size/2**20
    sizes[windows[idx][2], kind][size] += 1

for label in sorted(set(w[2] for w in windows)):
    stats = [c for c, w in zip(calls, windows) if w[2] == label]
    print(label, "n", len(stats), {k: round(median(c[k] for c in stats), 3)
                                   for k in sorted(set().union(*stats))})
    for direction in ("h2d", "d2h"):
        print(" ", direction, "bytes:copies/call",
              [(b, round(n / len(stats), 2)) for b, n in sizes[label, direction].most_common(6)])
