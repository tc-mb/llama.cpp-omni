"""Read-only WSL thread counters. Run with python3 proc.py PID > result.csv.

Each snapshot ends with tid=0, a sum retaining retired threads' last observed
counters. Use differences of those rows for process-wide intervals. As with
all /proc sampling, work after the last observation of an exited thread and
threads entirely between snapshots may be missed. Actual thread rows are
lifetime counters keyed by (tid, start_ticks). Ticks use SC_CLK_TCK.
"""
import argparse
import csv
import os
from pathlib import Path
import signal
import sys
import time


def read_stat(task):
    comm, tail = (task / "stat").read_text(errors="replace").rsplit(")", 1)
    fields = tail.split()  # Starts at field 3 (state).
    return (comm.split("(", 1)[1], int(fields[22-3]), int(fields[39-3]),
            int(fields[14-3]), int(fields[15-3]))


def read_thread(task):
    comm, start, cpu, user, system = read_stat(task)
    run, wait, schedules = map(int, (task / "schedstat").read_bytes().split())
    status = (task / "status").read_bytes()
    voluntary = int(status.split(b"\nvoluntary_ctxt_switches:", 1)[1].split()[0])
    involuntary = int(status.split(b"\nnonvoluntary_ctxt_switches:", 1)[1].split()[0])
    return (int(task.name), start), (run, wait, schedules, voluntary, involuntary,
                                      user, system), cpu, comm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("--seconds", type=float, help="Stop after N seconds, or on SIGTERM")
    args = parser.parse_args()
    process = Path("/proc") / str(args.pid)
    name, birth, *_ = read_stat(process)
    if name != "llama-omni-serv":
        parser.error(f"Unexpected process {name!r}")
    stop = False

    def finish(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, finish)
    signal.signal(signal.SIGTERM, finish)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("mono_s", "tid", "start_ticks", "nthreads", "run_ns", "wait_ns",
                     "schedules", "voluntary", "involuntary", "user_ticks", "sys_ticks",
                     "cpu", "comm"))
    total = [0] * 7
    previous = {}
    period = 0.150
    start = deadline = time.monotonic()
    while not stop:
        before = time.monotonic()
        if args.seconds is not None and before - start >= args.seconds:
            break
        try:
            if read_stat(process)[1] != birth:
                break
            tasks = list((process / "task").iterdir())
        except (FileNotFoundError, ProcessLookupError):
            break
        rows = []
        for task in tasks:
            try:
                key, counters, cpu, comm = read_thread(task)
            except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
                # A worker can terminate between stat, schedstat, and status.
                continue
            old = previous.get(key, (0,) * len(total))
            latest = tuple(max(a, b) for a, b in zip(old, counters))
            for i, v in enumerate(latest):
                total[i] += v - old[i]
            previous[key] = latest
            rows.append((key, latest, cpu, comm))
        if not rows:
            break
        stamp = f"{(before + time.monotonic()) / 2:.6f}"
        for (tid, epoch), counters, cpu, comm in rows:
            writer.writerow((stamp, tid, epoch, len(rows), *counters, cpu, comm))
        writer.writerow((stamp, 0, birth, len(rows), *total, -1, "TOTAL"))
        sys.stdout.flush()
        deadline += period
        now = time.monotonic()
        if deadline < now:
            deadline = now + period
        time.sleep(deadline - now)


if __name__ == "__main__":
    main()
