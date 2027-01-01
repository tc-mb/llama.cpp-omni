"""Offline look-ahead timing from the v4 runs. No model, service, or GPU access."""
import argparse
import csv
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[2]
TIME = re.compile(r"(\d\d):(\d\d):(\d\d)\.(\d\d\d) \[prof\] ")
PARTS = {
    "enc": re.compile(r"encoder index=(\d+) .*?wall=([\d.]+)ms"),
    "pp": re.compile(r"llm prefill \(fused\) .*?tokens=(\d+) ms=([\d.]+) .*?rest=([\d.]+)"),
    "ns": re.compile(r"llm decode \(fc non-spoken\) n_past=\d+->(\d+) tokens=\d+ ms=([\d.]+)"),
}


def stages(directory, name, prefix):
    # The encoder runs on a separate thread. Never assume adjacent lines
    # belong to the same unit. Validate each ordered stream independently.
    with (directory / (name + "_stages.csv")).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    events = defaultdict(list)
    day, last = 0, 0
    with (directory / (name + ".log")).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            match = TIME.search(line)
            if not match:
                continue
            h, m, s, ms = map(int, match.groups())
            now = ((h * 60 + m) * 60 + s) * 1000 + ms
            if now < last - 43200000:
                day += 86400000
            last = now
            for key, pat in PARTS.items():
                part = pat.match(line, match.end())
                if part:
                    events[key].append((day + now, *map(float, part.groups())))
                    break
    if any(len(events[k]) != len(rows) for k in PARTS):
        raise ValueError(f"{name}: stage count mismatch")
    result = []
    for i, r in enumerate(rows):
        frame = int(r["frame"])
        enc_end, enc_id, av = events["enc"][i]
        _, n, pp, rest = events["pp"][i]
        ns_end, kv, ns = events["ns"][i]
        if (frame + 2, *[float(r[k]) for k in ("av", "pre_n", "pre_ms", "kv", "ns_ms")]) != (
                enc_id, av, n, pp, kv, ns):
            raise ValueError(f"{name}: log/CSV mismatch at {i}")
        if not r["run"].startswith(prefix):
            continue
        lead = float(r["lead"])
        prev_ns_end = prev_ns_ms = None
        if frame:
            if rows[i-1]["run"] != r["run"] or int(rows[i-1]["frame"]) != frame-1:
                raise ValueError(f"{name}: missing predecessor at {i}")
            prev_ns_end, _, prev_ns_ms = events["ns"][i-1]
        # Log resolution is 1 ms. Encoder logging precedes queue publication.
        # Positive windows therefore bound *potential* overlap only.
        delta = prev_ns_end - enc_end if frame else None
        win = max(0, min(delta, lead)) if frame else 0
        result.append(dict(
            run=r["run"], frame=frame, pp_tokens=int(n), lead_ms=lead, av_ms=av,
            prev_ns_end_minus_enc_end_ms=delta, ready_ms=win,
            during_prev_ns_ms=min(win, prev_ns_ms) if frame else 0,
            prefill_ms=pp, rest_ms=rest, ideal_pp_ms=min(pp, win),
            ideal_rest_ms=min(rest, win),
            extra_ns_positions=int(r["ns_positions"]) - int(r["ns_steps"]),
        ))
    return result


def tails(directory, frames):
    """Measure the gap from the final known ID group to the next forward.

    This is a ceiling including scheduling overhead, not measured time saved.
    A budget stop has one extra position before the two mandatory close IDs.
    Exclude a tail when there is no already encoded successor to batch with.
    """
    groups = []
    with (directory / "cuda/calls.csv").open(encoding="utf-8-sig") as f:
        for c in csv.DictReader(f):
            if c["tag"].startswith("decode/embd/"):
                groups.append([])
            groups[-1].append(c)
    if [g[0]["tag"] for g in groups] != [f"decode/embd/{r['pp_tokens']}" for r in frames]:
        raise ValueError("Nsight embedding calls do not match stage CSV")
    for idx, r in enumerate(frames):
        r.update(tail3_to_pp_ms=None, tail4_to_pp_ms=None)
        if not r["ready_ms"] or frames[idx-1]["extra_ns_positions"] != 3:
            continue
        prev = groups[idx-1]
        if [c["tag"] for c in prev[-4:]] != ["decode/tokens/1"] * 4:
            continue
        pp_start = int(groups[idx][0]["start_ns"])
        for n in (3, 4):
            r[f"tail{n}_to_pp_ms"] = round((pp_start - int(prev[-n]["start_ns"])) / 1e6, 3)


def prefix_costs(path, directory, frames):
    # Follow CUDA API correlations on the identified LLM thread only, rather
    # than counting overlapping AV kernels or cutting off asynchronous launches.
    with (directory / "cuda/calls.csv").open(encoding="utf-8-sig") as f:
        calls = [c for c in csv.DictReader(f) if c["tag"].startswith("decode/embd/")]
    if [int(c["tag"].split("/")[-1]) for c in calls] != [r["pp_tokens"] for r in frames]:
        raise ValueError("Nsight embedding calls do not match stage CSV")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        by_tid = defaultdict(list)
        for i, c in enumerate(calls):
            by_tid[int(c["globalTid"])].append((int(c["start_ns"]), int(c["end_ns"]), i))
        ids = {}
        marks = ",".join("?" for _ in by_tid)
        sql = ("SELECT globalTid,start,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
               f"WHERE globalTid IN ({marks}) ORDER BY start")
        cursors = defaultdict(int)
        for tid, t, corr in db.execute(sql, tuple(by_tid)):
            spans = by_tid[tid]
            while cursors[tid] < len(spans) and t >= spans[cursors[tid]][1]:
                cursors[tid] += 1
            if cursors[tid] < len(spans):
                a, b, i = spans[cursors[tid]]
                if a <= t < b:
                    ids[tid >> 24, corr] = i
        names = dict(db.execute("SELECT id,value FROM StringIds"))
        elapsed = [0] * len(calls)
        counts = [0] * len(calls)
        for pid, corr, sym, duration in db.execute(
            "SELECT globalPid,correlationId,shortName,end-start FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
        ):
            idx = ids.get((pid >> 24, corr))
            if idx is None:
                continue
            counts[idx] += 1
            r = frames[idx]
            if "before_gdn_ms" in r:
                continue
            # These are envelopes, including some state-dependent kernels.
            # The early projections are a subset of the pre-GDN work.
            if names[sym].startswith("ssm_conv"):
                r.setdefault("before_conv_ms", round(elapsed[idx] / 1e6, 6))
            if names[sym].startswith("gated_delta_net"):
                r["before_gdn_ms"] = round(elapsed[idx] / 1e6, 6)
                r["ideal_prefix_ms"] = min(r["ready_ms"], r["before_gdn_ms"])
            elapsed[idx] += duration
        for i, c in enumerate(calls):
            if counts[i] != int(c["kernel_n"]) or not {"before_gdn_ms", "before_conv_ms"} <= frames[i].keys():
                raise ValueError(f"Kernel alignment failed at {i}: {counts[i]}/{c['kernel_n']}")
    finally:
        db.close()


def report(name, frames):
    eligible = [r for r in frames if r["ready_ms"] > 0]
    def total(key):
        return sum(r[key] for r in frames)
    print(f"{name:11s} frames={len(frames):2d} transitions={sum(bool(r['frame']) for r in frames):2d}"
          f" ready={len(eligible):2d} window_ms={total('ready_ms'):6.1f}"
          f" ideal_full_pp_ms={total('ideal_pp_ms'):6.1f} ideal_rest_ms={total('ideal_rest_ms'):.1f}")
    for r in eligible:
        print(f"  {r['run']}[{r['frame']}] lead={r['lead_ms']:.2f} av={r['av_ms']:.1f}"
              f" window={r['ready_ms']:.1f} ns_only={r['during_prev_ns_ms']:.1f}"
              f" pp={r['pp_tokens']}tok/{r['prefill_ms']:.1f}ms rest={r['rest_ms']:.1f}ms")
        if r.get("tail3_to_pp_ms") is not None:
            print(f"    previous budget tail to PP start: 3 ids={r['tail3_to_pp_ms']:.2f}ms"
                  f" 4 ids={r['tail4_to_pp_ms']:.2f}ms")
    if "before_gdn_ms" in frames[0]:
        for key in ("before_conv_ms", "before_gdn_ms"):
            values = [r[key] for r in frames]
            print(f"  {key} median={median(values):.4f} max={max(values):.4f}")
        print(f"  sum min(pre-GDN kernels, ready window)={total('ideal_prefix_ms'):.4f}ms")


def lead_only(root):
    print("JSON only: submission lead is not encoder readiness")
    for name, paths in [
        *[(s, sorted(root.glob(f"reaction/results/{s}[0-7].json"))) for s in ("card", "voice", "rule")],
        ("stream", [root / f"stream/results/{s}.json" for s in ("dailyLong", "dailySecond")]),
        ("duplex", [root / f"duplex/results/{s}.json" for s in ("v4_Long", "v4_Again")]),
    ]:
        leads = []
        for path in paths:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            seq = data["av_submit_lead_ms"]
            if len(seq) != len(data["kv"]) or not seq or seq[0]:
                raise ValueError(f"{path}: invalid AV timings")
            leads.extend(seq)
        positive = [lead for lead in leads if lead > 0]
        print(f"{name:11s} runs={len(paths)} frames={len(leads):3d} transitions={len(leads)-len(paths):3d}"
              f" submitted_early={len(positive):2d} lead_sum_ms={sum(positive):7.2f}"
              f" max_ms={max(positive, default=0):6.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--sqlite", type=Path, help="optional duplexCurrent.sqlite from the ns run")
    parser.add_argument("--csv", type=Path, help="optional per-frame output file")
    args = parser.parse_args()
    d = args.root / "live26/results"
    normal, ns = stages(d, "normal", "run_"), stages(d, "ns", "ns_")
    tails(d, ns)
    if args.sqlite:
        prefix_costs(args.sqlite, d, ns)
    print("Independent per-frame ceilings (ms, summed over the recorded timeline)."
          " No dependency, scheduling or contention cost deducted.")
    for name, frames in (("normal", normal), ("ns", ns)):
        report(name, frames)
        desk = [r for r in frames if r["run"].endswith("_desk")]
        report(name + "_desk", desk)
    lead_only(args.root)
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(ns[0]))
            out.writeheader()
            out.writerows(normal + ns)


if __name__ == "__main__":
    main()
