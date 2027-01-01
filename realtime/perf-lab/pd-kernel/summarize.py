"""Validate and compare single-GPU expert MLP schedules. No GPU required."""
import csv
from pathlib import Path
import sys

def load(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 8:
        raise ValueError("Incomplete trial; expected 8 rows")
    for d in (1, 6):
        modes = {r["mode"]:r for r in rows if int(r["d_steps"]) == d}
        if set(modes) != {"p_then_d", "d_then_p", "overlap", "overlap_high_d"}:
            raise ValueError("Missing schedules")
        if any(int(r["verified_f32"]) != 2048*(81+d) or int(r["p_tokens"]) != 81 or
               int(r["p_nodes"]) <= 0 or int(r["d_nodes"]) <= 0 for r in modes.values()):
            raise ValueError("Output validation or graph capture incomplete")
        serial = min(float(modes[x]["total_us"]) for x in ("p_then_d","d_then_p"))
        print(f"\n81 P + {d} D | μs | 比值按两个串行顺序中总耗时更短的一组计算")
        print("模式                  P完成     D首步  首步P95   D完成    总耗时  总P95   吞吐比")
        for mode, row in modes.items():
            ns = [float(row[k]) for k in ("p_end_us", "d_first_us", "d_first_p95_us",
                                           "d_end_us", "total_us", "total_p95_us")]
            print(f"{mode:18s}", " ".join(f"{x:7.1f}" for x in ns), f"{serial/ns[4]:7.3f}")
    print("\n已逐位核对的 FP32 输出总数",sum(int(r["verified_f32"]) for r in rows))

if __name__ == "__main__":
    load(Path(sys.argv[1]))
