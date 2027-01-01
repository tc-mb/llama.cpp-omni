"""Verify full-duplex replay traces offline. No network or model required."""
import re
import statistics
import sys
from math import ceil
from pathlib import Path

from compare import compare, read, spoken, stats, tools

BASE = Path(__file__).resolve().parent / "results"
STREAM = BASE.parent.parent / "stream" / "results"


def trace(name):
    return read(BASE / (name + ".json"))


def show(name):
    a, b = trace("ref" + name.split("_", 1)[1]), trace(name)
    diff = compare(a, b)
    s = stats(b)
    print(name, "frames", s["frames"], "late", s["late"], "max", s["worst"],
          "done", s["done"], "changed", diff)
    assert not diff, (name, diff)
    if "proxy_matches" in b:
        assert b["actual_reward"] is None
        assert len(b["proxy_matches"]) == len(b["calls"]) and all(b["proxy_matches"])


def timing(label, runs):
    frames = [t for d in runs for t in d["commit_latency_ms"]]
    def events(tag):
        for d in runs:
            for name, i, ms in d["timing"]:
                if name == "response.tool_call." + tag:
                    yield d, i, ms
    med = statistics.median
    p95 = sorted(frames)[ceil(len(frames) * 0.95) - 1]
    print(label, len(frames), "median,p95,max,late", med(frames), p95, max(frames),
          sum(t > 1000 for t in frames), "tool begin/done,next",
          med(t for _, _, t in events("begin")),
          med(t for _, _, t in events("done")),
          med(d["commit_latency_ms"][i+1] for d, i, _ in events("done")))


def long_run():
    rows = [read(STREAM / (name + ".json")) for name in ("dailyLong", "dailySecond")]
    new = [trace(tag) for tag in ("v4_Long", "v4_Again")]
    for d in rows + new:
        cfg = d["config"]
        assert not cfg.get("native_schedule") and not cfg["budgets"] and cfg["no_reply"]
        assert {**cfg, "native_schedule": False} == {**rows[0]["config"], "native_schedule": False}
        for key in ("kv", "output", "order"):
            assert d[key] == rows[0][key], key
        assert tools(d) == [(i, {"name": "card_event", "arguments": {"action_id": "click_button"}})
                            for i in (4, 11, 18, 25)]
        assert d["kv"][-1] == 6459 and d["commits"] == 30
    timing("v3", rows)
    timing("v4", new)
    for tag, d in zip(("long", "again"), new):
        timing(tag, [d])


def reply():
    # Immediate ACKs can cross different frame boundaries on the two runs.
    a, b = read(STREAM / "dailyReply.json"), trace("v4_Reply")
    assert not b["config"]["no_reply"] and b["commits"] == 16
    assert tools(a) == tools(b) and spoken(a) == spoken(b)
    assert len(b["calls"]) == 2
    print("reply", {k: a[k] == b[k] for k in ("order", "kv", "output")})
    timing("reply v4", [b])


def faults():
    log = (BASE / "verify.log").read_text(encoding="utf-8")
    misses = re.findall(r"mismatch accepted=(\d+) total=(\d+)", log)
    assert len(misses) == 14
    assert all(int(n) == int(w)-1 for n, w in misses[:6])
    assert all(int(n) == 1 for n, w in misses[6:])
    for name in ("a_Desk", "late_Desk", "early_Desk", "end_Desk"):
        show(name)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O for verification")
    faults()
    for name in ("Short", "Plain", "GridText", "CountText", "DragText", "Grid", "Count"):
        show("v4_" + name)
    long_run()
    reply()
    print("OK")
