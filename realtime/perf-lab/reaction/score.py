"""Recompute trial scores offline. No GPU, live service or OS actions."""
from pathlib import Path
from statistics import median
import hashlib
import json
import sys

from run import W, H, HERE, LAB, design, make_policy, media
sys.path.insert(0, str(LAB / "duplex"))
from compare import read


def click(call, rect):
    a = call.get("arguments")
    if call.get("name") != "click" or not isinstance(a, dict):
        return False
    if not all(type(a.get(k)) is int and 0 <= a[k] <= 1000 for k in ("x", "y")):
        return False
    l, t, r, b = rect
    return l <= a["x"] * W / 1000 <= r and t <= a["y"] * H / 1000 <= b


def evaluate(data):
    c = data["config"]
    plan = design(c["trial"])
    assert plan == c["design"] and c["seconds"] == plan["seconds"]
    assert c["no_reply"] and c["expect_pipeline"] and c["run"]
    assert hashlib.sha256(json.dumps(make_policy(c["mode"]), sort_keys=True).encode()).hexdigest() == c["policy_hash"]
    sent = [i*1000+x for i, x in enumerate(data["send_late_ms"])]
    assert len(sent) == c["seconds"] and all(a < b for a,b in zip(sent, sent[1:]))
    k = plan["first_green"]
    switch = plan["simulated_switch_ms"]
    if k is not None:
        assert sent[k-1] < switch <= sent[k], "late producer invalidates the simulated sampling phase"
    begins = [e for e in data["output"] if e["type"] == "response.tool_call.begin"]
    times = [(i,t) for ev,i,t in data["timing"] if ev == "response.tool_call.begin"]
    assert len(times) == len(begins)
    starts = {}
    for e, (i, t) in zip(begins, times):
        assert e["unit_index"] == i
        starts[e["tool_call_id"]] = (i, sent[i]+t)
    assert len(starts) == len(begins) == len(data["calls"])
    early = [i for i,_ in starts.values() if k is None or i < k]
    post = []
    for call in data["calls"]:
        i, t = starts[call["id"]]
        assert i <= call["unit"] and t <= call["at_s"] * 1000 + 0.2
        if k is None or i < k:
            continue
        action = call["call"]
        target = (action == {"name": "card_event", "arguments": {"action_id": "press_button"}}
                  if c["mode"] == "card" else click(action, plan["rect"]))
        post.append(dict(target=target,
                         begin_ms=round(t-sent[k], 1),
                         done_ms=round(call["at_s"]*1000-sent[k], 1),
                         simulated_ms=round(call["at_s"]*1000-switch, 1)))
    ok = len(starts) == 1 and len(post) == 1 and post[0]["target"]
    return dict(mode=c["mode"], trial=c["trial"], green=k, early=early,
                green_frame_ms=data["commit_latency_ms"][k] if k is not None else None,
                sampling_ms=round(sent[k]-switch, 1) if k is not None else None,
                attempts=len(starts), post=post, success=ok if k is not None else not starts)


def summary(rows):
    go = [r for r in rows if r["green"] is not None]
    red = [r for r in rows if r["green"] is None]
    valid = [r["post"][0] for r in go if r["success"]]
    reacted = [r["post"][0] for r in go if r["post"]]
    def latency(values):
        return {field: round(median(v[field] for v in values), 1)
                for field in ("begin_ms", "done_ms", "simulated_ms")} if values else None
    return dict(positive=len(go), strict=len(valid), premature=sum(bool(r["early"]) for r in go),
                no_post=sum(not r["post"] for r in go),
                post_on_target=sum(any(t["target"] for t in r["post"]) for r in go),
                multiple=sum(r["attempts"]>1 for r in go), controls=len(red),
                false_alarms=sum(not r["success"] for r in red),
                valid_median=latency(valid), all_post_median=latency(reacted))


def main():
    if not __debug__:
        sys.exit("Run without -O to enable assertions")
    from argparse import ArgumentParser, Namespace
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check-media", action="store_true")
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--brief", action="store_true")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    options = parser.parse_args()
    by_mode = {}
    hashes = {}
    for path in sorted(options.results.glob("*.json")):
        data = read(path)
        c = data["config"]
        report = evaluate(data)
        if options.check_media:
            args = Namespace(**c)
            media(args)
            assert args.media_hash == c["media_hash"], path
        idx = c["trial"]
        assert hashes.setdefault(idx, c["media_hash"]) == c["media_hash"]
        group = by_mode.setdefault(c["mode"], {})
        assert idx not in group, "duplicate trial"
        group[idx] = report
        if not options.brief:
            print(path.stem, report)
    for name, rows in by_mode.items():
        if options.complete:
            assert set(rows) == set(range(8)), name
        print(name, json.dumps(summary(list(rows.values()))))
    assert by_mode
    if options.complete:
        assert set(by_mode) == {"voice", "rule", "card"}


if __name__ == "__main__":
    main()
