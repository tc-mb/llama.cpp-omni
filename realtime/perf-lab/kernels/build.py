#!/usr/bin/env python3
"""Build a private libggml-cuda against the existing WSL CMake build."""
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
build = root / "build"
src = root / "partial/ggml/src/ggml-cuda"
out = root / "perf-kernels"
out.mkdir(exist_ok=True)
target = out / "libggml-cuda.so.0"
patched = out / "mmq.cu"
obj = out / "mmq.cu.o"
shutil.copy2(here / "minicpm-mmq.cuh", out)
subprocess.run(["patch", "--batch", "--fuzz=0", "-o", patched, src / "mmq.cu",
                here / "mmq.patch"], check=True, cwd=out)

entry, = [e for e in json.loads((build / "compile_commands.json").read_text())
          if e["file"] == str(src / "mmq.cu")]
work = Path(entry["directory"])
cc = shlex.split(entry["command"])
if "compute_89" not in entry["command"] or "sm_89" not in entry["command"]:
    raise SystemExit("This overlay requires an existing SM89 build")
cc[cc.index(entry["file"])] = str(patched)
old_obj = cc[cc.index("-o") + 1]
cc[cc.index("-o") + 1] = str(obj)
cc.extend(["-I" + str(src)])
subprocess.run(cc, check=True, cwd=work)

cmake = work / "CMakeFiles/ggml-cuda.dir"
link = shlex.split((cmake / "link.txt").read_text())
objects = shlex.split((cmake / "objects1.rsp").read_text())
if objects.count(old_obj) != 1:
    raise SystemExit("Could not identify the original MMQ object")
objects[objects.index(old_obj)] = str(obj)
ix = link.index("@CMakeFiles/ggml-cuda.dir/objects1.rsp")
link[ix:ix+1] = objects
tmp = out / "libggml-cuda.so.0.new"
link[link.index("-o") + 1] = str(tmp)
subprocess.run(link, check=True, cwd=work)
os.replace(tmp, target)
print("Built", target)
subprocess.run(["g++", "-std=c++17", "-O3", "-I" + str(root / "partial/ggml/include"),
                here / "moe_check.cpp", "-L" + str(build / "bin"),
                "-lggml-cuda", "-lggml-base", "-o", out / "moe_check"], check=True)
