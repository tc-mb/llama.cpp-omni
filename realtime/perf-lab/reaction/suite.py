"""Re-run the 24 trials into a fresh local directory on Windows. No OS inputs."""
import argparse
from pathlib import Path
import subprocess
import sys

from run import HERE, design

# Same order as the archived runs. Trials 2 and 6 are red-only controls.
ORDER = ([("voice", i) for i in range(4)] + [("rule", i) for i in range(4)]
         + [(mode, i) for i in range(4, 8) for mode in ("voice", "rule")]
         + [("card", i) for i in range(8)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", type=Path, help="A new directory, must not exist")
    a = ap.parse_args()
    if not a.run:
        for mode, i in ORDER:
            print(mode, i, design(i))
        return
    if not a.out:
        ap.error("Specify a new directory for --out")
    a.out.mkdir(parents=True, exist_ok=False)
    python = [sys.executable, "-B"]
    for mode, i in ORDER:
        gpu = subprocess.check_output(["nvidia-smi", "-i", "0",
              "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
        free, load = map(int, gpu.split(","))
        if free <= 490 or load >= 60:
            sys.exit("Busy GPU. Stopped before " + mode + str(i))
        print(mode, i, flush=True)
        # run.py also checks for any live WebSocket or backend sessions.
        result = subprocess.check_output([*python, str(HERE / "run.py"), mode, str(i), "--run"])
        with (a.out / f"{mode}{i}.json").open("xb") as f:
            f.write(result)
    subprocess.run([*python, str(HERE / "score.py"), "--results", str(a.out),
                    "--complete", "--check-media"], check=True)


if __name__ == "__main__":
    main()
