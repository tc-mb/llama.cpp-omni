"""Offline v4 estimate of independent shared-expert GPU work after CPU splits.

Match the local qwen35moe prefix by both launch position and operator sequence.
Report the first 15 shared-expert kernel durations and existing CUDA Graph launch
API times for comparison. The 16th split is excluded as it also runs the entire
GPU-only suffix and lacks graph replay in some paths. Not a speedup prediction.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
import sqlite3
from statistics import median, mean


def within(events, a, b):
    return events[bisect_left(events, (a,)):bisect_left(events, (b,))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, nargs="?",
                        default=Path.home() / "minicpm55/perf-nsys/duplexCurrent.sqlite")
    args = parser.parse_args()
    db = sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True)
    graphs, calls, launches = defaultdict(list), defaultdict(list), defaultdict(list)
    anchors = set()
    for tid, a, b, tag in db.execute(
            """SELECT globalTid,start,end,text FROM NVTX_EVENTS
               WHERE end>start AND (text LIKE 'decode/%' OR text LIKE 'graph/CUDA%') ORDER BY start"""):
        if tag == "decode/embd/81":
            anchors.add(tid)
        if tid in anchors:
            if tag.startswith("graph/"):
                graphs[tid].append((a, b))
            if tag in ("decode/tokens/1", "decode/embd/84", "decode/tokens/3"):
                calls[tag].append((tid, a, b))
    if not calls:
        raise ValueError("No decode calls found")
    for tid, a, b, corr in db.execute(
            """SELECT t.globalTid,t.start,t.end,t.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME t
               JOIN StringIds s ON t.nameId=s.id WHERE s.value LIKE 'cudaGraphLaunch%' ORDER BY t.start"""):
        if tid in anchors:
            launches[tid].append((a, b, corr))
    kernels = {corr: [] for events in launches.values() for a, b, corr in events}
    ids = dict(db.execute("SELECT id,value FROM StringIds"))
    for corr, name, duration in db.execute(
            """SELECT correlationId,shortName,end-start FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"""):
        if corr in kernels and len(kernels[corr]) < 18:
            kernels[corr].append((ids[name], duration))
    db.close()
    short = ["quantize_q8_1", "mul_mat_vec_q"]
    mmq = ["quantize_mmq_q8_1", "mul_mat_q", "mul_mat_q_stream_k_fixup"]
    gate = ["unary_op_kernel", "k_bin_bcast"]
    expected = {
        "decode/tokens/1": short * 2 + ["mul_mat_vec_f"] + gate,
        "decode/tokens/3": short * 2 + ["unary_gated_op_kernel"] + short + ["mul_mat_vec_f"] + gate,
        "decode/embd/84": mmq * 2 + ["unary_gated_op_kernel"] + mmq + ["kernel"] + gate,
    }
    print("tag,calls,matched_calls,shared_ms_mean,shared_ms_median,launch_ms_mean,launch_ms_median")
    for tag, samples in calls.items():
        rows = []
        for tid, a, b in samples:
            chain = within(graphs[tid], a, b)
            if len(chain) != 17:
                continue
            shared = launch = 0
            for x, y in chain[1:-1]:
                api = within(launches[tid], x, y)
                if len(api) != 1:
                    break
                start, end, corr = api[0]
                prefix = kernels[corr][:len(expected[tag])]
                if [name for name, _ in prefix] != expected[tag]:
                    break
                shared += sum(ns for _, ns in prefix)
                launch += end - start
            else:
                rows.append((shared / 1e6, launch / 1e6))
        if not rows:
            print(f"{tag},{len(samples)},0,,,,")
            continue
        shared, launch = zip(*rows)
        print(f"{tag},{len(samples)},{len(rows)},{mean(shared):.6f},{median(shared):.6f},"
              f"{mean(launch):.6f},{median(launch):.6f}")


if __name__ == "__main__":
    main()
