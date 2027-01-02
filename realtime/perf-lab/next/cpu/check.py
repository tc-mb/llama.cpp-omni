"""Compile and run the CPU-only mock scheduler tests after build.py."""
import json
import argparse
import os
from pathlib import Path
import shlex
import subprocess

here = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
out = root / "perf-cpu5"
parser = argparse.ArgumentParser()
parser.add_argument("--empty-state", action="store_true")
args = parser.parse_args()
if args.empty_state:
    out /= "empty-state"
src = root / "partial/ggml/src/ggml-backend.cpp"
entry, = [e for e in json.loads((root / "build/compile_commands.json").read_text())
          if e["file"] == str(src)]
work = Path(entry["directory"])
cc = shlex.split(entry["command"])
old_obj = cc[cc.index("-o") + 1]
obj = out / "check.o"
cc[cc.index("-o") + 1] = str(obj)
cc[cc.index(entry["file"])] = str(here / "check.cpp")
cc.insert(1, "-I" + str(out))
cc += ["-UNDEBUG", "-O1"]
subprocess.run(cc, check=True, cwd=work)
link = shlex.split((work / "CMakeFiles/ggml-base.dir/link.txt").read_text())
link.remove("-shared")
link.remove("-Wl,-soname,libggml-base.so.0")
link += ["-Wl,--wrap=fopen"]
link[link.index(old_obj)] = str(obj)
binary = out / "check"
link[link.index("-o") + 1] = str(binary)
subprocess.run(link, check=True, cwd=work)
for mode in ["unset", "0", "1", "lab", "x"]:
    env = os.environ.copy()
    env.pop("GGML_MINICPM_GROUP_UPLOAD", None)
    if mode != "unset":
        env["GGML_MINICPM_GROUP_UPLOAD"] = mode
    subprocess.run([binary, mode], check=True, env=env)
