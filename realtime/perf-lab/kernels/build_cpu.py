#!/usr/bin/env python3
"""Build the optional CPU-only overlay and operator checker in WSL."""
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
build = root / "build"
src = root / "partial/ggml/src/ggml-cpu"
out = root / "perf-kernels/cpu"
out.mkdir(parents=True, exist_ok=True)
target = out / "libggml-cpu.so.0"
patched = out / "ggml-cpu.c"
obj = out / "ggml-cpu.c.o"
for feature in ("avx512_vnni", "avx512bw", "f16c"):
    if feature not in Path("/proc/cpuinfo").read_text():
        raise SystemExit("Missing CPU feature " + feature)
shutil.copy2(here / "minicpm-vnni.h", out)
subprocess.run(["patch", "--batch", "--fuzz=0", "-o", patched, src / "ggml-cpu.c",
                here / "vnni.patch"], check=True, cwd=out)
entry, = [e for e in json.loads((build / "compile_commands.json").read_text())
          if e["file"] == str(src / "ggml-cpu.c")]
work = Path(entry["directory"])
cc = shlex.split(entry["command"])
cc[cc.index(entry["file"])] = str(patched)
old_obj = cc[cc.index("-o") + 1]
cc[cc.index("-o") + 1] = str(obj)
subprocess.run(cc, check=True, cwd=work)
link = shlex.split((work / "CMakeFiles/ggml-cpu.dir/link.txt").read_text())
if link.count(old_obj) != 1:
    raise SystemExit("Expected one original CPU object")
link[link.index(old_obj)] = str(obj)
tmp = out / "libggml-cpu.so.0.new"
link[link.index("-o") + 1] = str(tmp)
subprocess.run(link, check=True, cwd=work)
os.replace(tmp, target)
print("Built", target)
subprocess.run(["g++", "-std=c++17", "-O3", "-DCPU_CHECK", "-I" + str(root / "partial/ggml/include"),
                here / "moe_check.cpp", "-L" + str(build / "bin"),
                "-lggml-cpu", "-lggml-base", "-o", out / "cpu_check"], check=True)
