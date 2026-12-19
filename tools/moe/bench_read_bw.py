#!/usr/bin/env python3
"""Raw read bandwidth benchmark: sequential vs random reads across thread counts.

    ./tools/moe/bench_read_bw.py --file <model.gguf> [--mb 512]
"""

from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MiB = 1024 * 1024


def read_span(fd: int, offset: int, size: int, use_cache: bool) -> int:
    """Read size bytes at offset and return the bytes read."""
    if not use_cache:
        # Drop cached pages to approximate a cold read.
        try:
            os.posix_fadvise(fd, offset, size, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass
    total = 0
    while total < size:
        chunk = os.pread(fd, size - total, offset + total)
        if not chunk:
            break
        total += len(chunk)
    return total


def bench_sequential(path: Path, threads: int, budget_bytes: int, use_cache: bool) -> float:
    """Sequential read: each thread reads one contiguous span. Returns GB/s."""
    size = path.stat().st_size
    per_thread = max(4 * MiB, budget_bytes // threads)

    def worker(tid: int) -> int:
        fd = os.open(path, os.O_RDONLY)
        try:
            base = (size // threads) * tid
            done = 0
            while done < per_thread and base + done < size:
                n = min(4 * MiB, per_thread - done)
                done += read_span(fd, base + done, n, use_cache)
            return done
        finally:
            os.close(fd)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as ex:
        got = sum(ex.map(worker, range(threads)))
    dt = time.perf_counter() - t0
    return got / dt / 1e9 if dt > 0 else 0.0


def bench_random(path: Path, threads: int, budget_bytes: int, block: int, use_cache: bool) -> float:
    """Random reads of block bytes: simulates scattered expert reads. Returns GB/s."""
    size = path.stat().st_size
    n_blocks = max(1, budget_bytes // block)
    # Generate offsets up front so all threads share the same sequence set.
    offsets = [random.randrange(0, max(1, size - block)) for _ in range(n_blocks * threads)]
    per_thread = n_blocks

    def worker(tid: int) -> int:
        fd = os.open(path, os.O_RDONLY)
        try:
            done = 0
            for i in range(per_thread):
                off = offsets[tid * per_thread + i]
                off -= off % 4096  # page-align, matching LES reads
                done += read_span(fd, off, block, use_cache)
            return done
        finally:
            os.close(fd)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as ex:
        got = sum(ex.map(worker, range(threads)))
    dt = time.perf_counter() - t0
    return got / dt / 1e9 if dt > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="raw read bandwidth benchmark")
    ap.add_argument("--file", required=True, type=Path)
    ap.add_argument("--mb", type=int, default=512, help="total read budget in MiB")
    ap.add_argument("--block-kb", type=int, default=1008, help="random read block size in KiB (Q2_K expert = 1008)")
    ap.add_argument("--cache", action="store_true", help="allow the page cache (default bypasses it)")
    args = ap.parse_args()

    path = args.file.expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    budget = args.mb * MiB
    block = args.block_kb * 1024
    use_cache = args.cache

    print(f"file    : {path}")
    print(f"size    : {path.stat().st_size / 1e9:.1f} GB")
    print(f"budget  : {args.mb} MiB per configuration")
    print(f"mode    : {'page cache allowed' if use_cache else 'FADV_DONTNEED (cold-ish)'}")
    print()
    print(f"{'threads':>8} {'sequential':>12} {'random<=' + str(args.block_kb) + 'KiB':>16}")
    print("-" * 40)
    for threads in (1, 2, 4, 8, 16, 32):
        seq = bench_sequential(path, threads, budget, use_cache)
        rnd = bench_random(path, threads, budget, block, use_cache)
        print(f"{threads:>8} {seq:>10.2f}GB/s {rnd:>14.2f}GB/s")
        if threads >= 8 and seq > 0 and rnd / seq > 0.9:
            print("\nRandom reads approach the sequential peak; more threads will not help.")
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
