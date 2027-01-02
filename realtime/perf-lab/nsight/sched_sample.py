"""Bounded WSL-only CPU scheduling snapshots. No ptrace, signals or backend requests."""
import argparse
import csv
import os
from pathlib import Path
import time

arg = argparse.ArgumentParser()
arg.add_argument("pid", type=int)
arg.add_argument("--seconds", type=int, default=100)
config = arg.parse_args()
proc = Path("/proc") / str(config.pid)
assert (proc / "comm").read_text().strip() == "llama-omni-serv"
out = Path.home() / "minicpm55/perf-nsys" / f"sched{config.pid}.csv"
print(out, flush=True)
ticks = os.sysconf("SC_CLK_TCK")
end = time.monotonic() + min(300, config.seconds)
prev = {}
with out.open("x", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("time", "tid", "cpu", "allowed", "run_ms", "wait_ms", "schedules",
                     "minor", "major", "user_ms", "sys_ms"))
    while time.monotonic() < end and proc.exists():
        now = time.time()
        tasks = list((proc / "task").glob("[0-9]*"))
        for t in tasks:
            try:
                vals = (t / "stat").read_text().rsplit(")", 1)[1].split()
                delta = [int(v) for v in (t / "schedstat").read_text().split()]
                delta.extend(int(vals[i-3]) for i in [10,12,14,15])
                last = prev.get(t, delta)
                prev[t] = delta
                run, wait, count, minor, major, user, system = (a-b for a,b in zip(delta,last))
                if run > 50000 or wait > 50000 or user or system:
                    writer.writerow((round(now,5), t.name, vals[39-3],len(os.sched_getaffinity(int(t.name))),
                                     run/1e6, wait/1e6, count, minor, major,
                                     user*1000/ticks,system*1000/ticks))
            except (ProcessLookupError, FileNotFoundError):
                continue
        f.flush()
        time.sleep(.25)
