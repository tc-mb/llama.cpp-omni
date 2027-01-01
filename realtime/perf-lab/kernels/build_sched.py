#!/usr/bin/env python3
"""Build a private placement policy without replacing CPU or CUDA kernels."""
import json
import os
import shlex
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
build = root / "build"
src = root / "partial/ggml/src/ggml-backend.cpp"
out = root / "perf-kernels/sched"
out.mkdir(parents=True, exist_ok=True)
target = out / "libggml-base.so.0"
patched = out / src.name
obj = out / (src.name + ".o")
subprocess.run(["patch", "--batch", "--fuzz=0", "-o", patched, src,
                here / "host-moe.patch"], check=True, cwd=out)
entry, = [e for e in json.loads((build / "compile_commands.json").read_text()) if e["file"] == str(src)]
work = Path(entry["directory"])
cc = shlex.split(entry["command"])
cc[cc.index(entry["file"])] = str(patched)
old_obj = cc[cc.index("-o") + 1]
cc[cc.index("-o") + 1] = str(obj)
subprocess.run(cc, check=True, cwd=work)
link = shlex.split((work / "CMakeFiles/ggml-base.dir/link.txt").read_text())
if link.count(old_obj) != 1:
    raise SystemExit("Expected one original scheduler object")
link[link.index(old_obj)] = str(obj)
tmp = out / "libggml-base.so.0.new"
link[link.index("-o") + 1] = str(tmp)
subprocess.run(link, check=True, cwd=work)
os.replace(tmp, target)
print("Built", target)
