"""Offline only. Attribute cudaStreamSynchronize to v4 CPU/CUDA split gaps.

The sync API duration includes outstanding work on the GPU. Neither it nor the
whole gap is equivalent to removable overhead. Timing units are milliseconds.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
import sqlite3
from statistics import mean, median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, nargs="?",
                        default=Path.home() / "minicpm55/perf-nsys/duplexCurrent.sqlite")
    args = parser.parse_args()
    db = sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True)
    graphs = defaultdict(list)
    spans = defaultdict(list)
    synced = defaultdict(list)
    anchors = set()
    for tid, a, b, tag in db.execute(
            """SELECT globalTid,start,end,text FROM NVTX_EVENTS
               WHERE end>start AND (text LIKE 'decode/%' OR text LIKE 'graph/%') ORDER BY start"""):
        if tag == "decode/embd/81":
            anchors.add(tid)
        if tid not in anchors:
            continue
        if tag.startswith("graph/"):
            graphs[tid].append((a, b, tag))
        if tag in ("decode/tokens/1", "decode/embd/84", "decode/tokens/3"):
            spans[tag].append((tid, a, b))
    for tid, a, b in db.execute(
            """SELECT t.globalTid,t.start,t.end FROM CUPTI_ACTIVITY_KIND_RUNTIME t
               JOIN StringIds s ON t.nameId=s.id
               WHERE s.value LIKE 'cudaStreamSynchronize%' ORDER BY t.start"""):
        synced[tid].append((a, b))
    if not spans:
        raise ValueError("No matching calls after the decode/embd/81 anchor")
    db.close()

    def within(seq, a, b):
        return seq[bisect_left(seq, (a,)):bisect_left(seq, (b,))]

    print("tag,calls,location,sync_count_mean,sync_ms_mean,sync_ms_median,gap_ms_mean,gap_ms_median")
    for tag, samples in spans.items():
        data = defaultdict(list)
        for tid, a, b in samples:
            chain = within(graphs[tid], a, b)
            if len(chain) != 34 or any(not name.startswith("graph/" + ("CPU/" if i % 2 == 0 else "CUDA"))
                                       for i, (_, _, name) in enumerate(chain)):
                raise ValueError(f"Unexpected v4 split layout: {chain}")
            seen = 0
            per_call = defaultdict(lambda: [0, 0, 0])
            for i, ((_, lo, _), (hi, _, _)) in enumerate(zip(chain, chain[1:])):
                key = {0: "input", 6: "expert_2", 32: "expert_15"}.get(
                    i, "download" if i % 2 else "single_upload")
                api = within(synced[tid], lo, hi)
                count = len(api)
                seen += count
                duration = sum(y - x for x, y in api)
                keys = [key, "all"]
                if key in ("input", "expert_2", "expert_15"):
                    keys.append("multi_upload")
                if key == "input" and api:
                    # This fence may be waiting for GPU work submitted by a
                    # previous decode. Do not assume that time can be saved.
                    first = per_call["input_first_sync"]
                    first[:] = (1, (api[0][1] - api[0][0]) / 1e6, (api[0][1] - lo) / 1e6)
                for target in keys:
                    values = per_call[target]
                    values[0] += count
                    values[1] += duration / 1e6
                    values[2] += (hi - lo) / 1e6
            if seen != len(within(synced[tid], a, b)):
                raise ValueError("Found an additional in-call sync outside split gaps")
            for key, values in per_call.items():
                data[key].append(values)
        for key, rows in data.items():
            count, sync_ms, gap_ms = zip(*rows)
            print(f"{tag},{len(rows)},{key},{mean(count):.2f},{mean(sync_ms):.6f},"
                  f"{median(sync_ms):.6f},{mean(gap_ms):.6f},{median(gap_ms):.6f}")


if __name__ == "__main__":
    main()
