"""Summarize CPU decode ranges from repeated click-test sessions in one capture."""
import argparse
import collections
import csv
import itertools
import math
import pathlib
import sqlite3
import statistics


def stats(values):
    ordered = sorted(values)
    return (len(values), statistics.mean(values), statistics.median(values),
            ordered[math.ceil(len(values)*0.95)-1], sum(values))


def analyze(db, out):
    calls = list(db.execute("""SELECT start,text,globalTid FROM NVTX_EVENTS
                               WHERE text LIKE 'decode/%' ORDER BY start"""))
    # Each benchmark init begins with a single token immediately before its 76-token segment.
    initial = {s for (s, name, tid), (_, nxt, next_tid) in zip(calls, calls[1:])
               if name == "decode/tokens/1" and nxt == "decode/tokens/76" and tid == next_tid}
    data = db.execute("""SELECT start,end,text,globalTid FROM NVTX_EVENTS
                         WHERE text IS NOT NULL ORDER BY start""")
    session, is_input = 0, False
    current = {}
    sessions = collections.defaultdict(list)
    per_graph = collections.defaultdict(list)
    events = collections.defaultdict(collections.Counter)
    teams = collections.defaultdict(collections.Counter)
    workers = collections.Counter()
    for s, e, text, tid in data:
        if text.startswith("decode/"):
            if text == "decode/tokens/76":
                session += 1
                is_input = False
            elif text == "decode/embd/81":
                is_input = True
            if text == "decode/tokens/1" and s not in initial and is_input and e:
                record = {"wall": (e-s)/1e6, "cpu": 0, "n": 0}
                sessions[session].append(record)
                current[tid] = (e, session, record)
            continue
        if text.startswith("worker/"):
            workers[tuple(text.split("/")[2:4])] += 1
        if tid not in current or current[tid][0] <= s:
            continue
        _, i, rec = current[tid]
        if text.startswith("graph/CPU/") and e:
            key = text.split("/")[-1]
            d = (e-s)/1e6
            rec["cpu"] += d
            rec["n"] += 1
            per_graph[i, key].append(d)
        elif text.startswith("team/") and e:
            teams[i][text] += 1
            events[i]["team_ms"] += (e-s)/1e6
        elif text.startswith("op/") and e:
            events[i]["op."+text.split("/")[1]] += (e-s)/1e6
            events[i]["node."+text[3:]] += (e-s)/1e6
        elif text.startswith("use/"):
            for label, val in zip(("user_us", "sys_us", "minor", "major", "cs_vol", "cs_invol"), text.split("/")[1:]):
                events[i][label] += int(val)
    if not sessions:
        raise ValueError("No click-test decode/tokens/1 after decode/embd/81")
    print("CPU wall per input decode/1, excluding init. Milliseconds, p95 by nearest rank.")
    print("session group count mean p50 p95 sum")
    output_rows = []
    for i, records in sessions.items():
        groups = [("wall", [v["wall"] for v in records]), ("cpu", [v["cpu"] for v in records])]
        groups.extend((k, v) for (a,k),v in per_graph.items() if a == i)
        for k, values in groups:
            record = [i,k,*stats(values)]
            output_rows.append(record)
            print(*[round(v,3) if isinstance(v,float) else v for v in record])
        if events[i]:
            print("  teams (requested/actual/persistent)", dict(teams[i]))
            print("  usage per step", {k:round(v/len(records),3) for k,v in events[i].items() if "." not in k})
            for prefix in ("op.", "node."):
                print(" ", prefix, "ms/step", list(itertools.islice(((k[len(prefix):],round(v/len(records),3))
                    for k,v in events[i].most_common() if k.startswith(prefix)), 14)))
    print("Worker observations by team size and allowed CPUs", dict(workers))
    with out.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["session","group","n","mean_ms","median_ms","p95_ms","sum_ms"])
        writer.writerows(output_rows)
    if any(events.values()):
        with out.with_suffix(".ops.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["session","decode_steps","metric","mean_per_step"])
            for i, records in sessions.items():
                for k,v in sorted(events[i].items()):
                    writer.writerow([i,len(records), k, v/len(records)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=pathlib.Path)
    path = parser.parse_args().trace.resolve()
    with sqlite3.connect(path.as_uri()+"?mode=ro", uri=True) as db:
        analyze(db, path.with_suffix(".cpu.csv"))
