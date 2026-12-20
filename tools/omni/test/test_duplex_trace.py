"""Compare two OMNI_DUPLEX_TRACE_DIR captures while allowing independent workers to interleave."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def events_by_worker(directory):
    events = defaultdict(list)
    for line in (directory / "trace.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        kind = event["event"]
        events["llm" if kind in ("prefill", "decode") else kind].append(event)
    decoded = [e for e in events["llm"] if e["event"] == "decode"]
    spoken = [i for i, unit in enumerate(decoded) if not unit["is_listen"]]
    if not spoken or [e["unit"] for e in events["tts"]] != spoken:
        raise ValueError(f"Talker did not receive each voiced unit once and in order in {directory}")
    starts_turn = True
    for job in events["tts"]:
        unit = decoded[job["unit"]]
        if job["turn_start"] != starts_turn:
            raise ValueError(f"Talker started or continued the wrong turn at unit {job['unit']}")
        starts_turn = unit["end_of_turn"]
        # Each condition ends with audio BOS, preceded by text EOS at turn end.
        size = len(unit["tts_ids"]) + 1 + int(unit["end_of_turn"])
        if job["cond_len"] != size or job["end_of_turn"] != unit["end_of_turn"]:
            raise ValueError(f"Talker condition differs from decoded unit {job['unit']}")
    return events


def check_trace(reference, actual):
    expected = events_by_worker(reference)
    observed = events_by_worker(actual)
    if expected.keys() != observed.keys():
        raise ValueError("Duplex event types differ")
    for kind, events in expected.items():
        other = observed[kind]
        if len(other) != len(events):
            raise ValueError(f"{kind} event count differs: {len(events)} vs {len(other)}")
        for i, (before, after) in enumerate(zip(events, other)):
            if json.dumps(before, sort_keys=True) != json.dumps(after, sort_keys=True):
                raise ValueError(f"{kind} event {i} differs")

    tensors = {p.name for p in reference.glob("*.bin")}
    if not tensors or tensors != {p.name for p in actual.glob("*.bin")}:
        raise ValueError("Captured tensor names differ or the reference contains no tensors")
    for name in sorted(tensors):
        if (reference / name).read_bytes() != (actual / name).read_bytes():
            raise ValueError(f"Captured tensor differs: {name}")
    print(f"Matched {sum(map(len, expected.values()))} events and {len(tensors)} tensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("actual", type=Path)
    args = parser.parse_args()
    check_trace(args.reference, args.actual)
