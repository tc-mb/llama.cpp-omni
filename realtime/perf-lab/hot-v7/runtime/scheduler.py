#!/usr/bin/env python3
"""Build v7 mixed execution from the deployed fusion scheduler."""
import difflib
import json
import os
from pathlib import Path
import shlex
import subprocess

here = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
build = root / "build"
src = root / "partial/ggml/src/ggml-backend.cpp"
out = root / "perf-hot-v7"
out.mkdir(parents=True, exist_ok=True)
original = cpp = (root / "perf-glue/fusion" / src.name).read_text()


def replace(needle, value):
    global cpp
    if cpp.count(needle) != 1:
        raise RuntimeError(f"Unexpected fusion scheduler version near {needle}")
    cpp = cpp.replace(needle, value)


marker = "static enum ggml_status minicpm_compute(ggml_backend_t backend, ggml_backend_sched_split * split) {"
replace(marker,(here/"scheduler.inc").read_text()+"\n"+marker)
marker = "    if (!enabled || g.n_nodes != 20 || !minicpm_cpu(backend) || !minicpm_expert_split(split)) {"
replace(marker, """    if (enabled && minicpm_cpu(backend) && minicpm_expert_split(split) &&
            (g.n_nodes==4 || minicpm_can_fuse(g))) {
        enum ggml_status status=GGML_STATUS_FAILED;
        if (h6_try(backend,g,status))return status;
    }
"""+marker)
patched = out / src.name
patched.write_text(cpp)
(out / "scheduler.diff").write_text("".join(difflib.unified_diff(
    original.splitlines(True), cpp.splitlines(True), "a/" + src.name, "b/" + src.name)))
entry, = [e for e in json.loads((build / "compile_commands.json").read_text())
          if e["file"] == str(src)]
work = Path(entry["directory"])
cc = shlex.split(entry["command"])
cc[cc.index(entry["file"])] = str(patched)
cc.insert(1, "-I" + str(src.parent))
cc.insert(1, "-I" + str(here))
old_obj = cc[cc.index("-o") + 1]
obj = out / (src.name + ".o")
cc[cc.index("-o") + 1] = str(obj)
subprocess.run(cc, check=True, cwd=work)
link = shlex.split((work / "CMakeFiles/ggml-base.dir/link.txt").read_text())
if link.count(old_obj) != 1:
    raise RuntimeError("Expected exactly one scheduler object")
link[link.index(old_obj)] = str(obj)
target = out / "libggml-base.so.0"
tmp = out / (target.name + ".new")
link[link.index("-o") + 1] = str(tmp)
link.extend(['-L'+str(out),'-lhot_v6','-ldl','-Wl,-rpath,'+str(out)])
subprocess.run(link, check=True, cwd=work)
deps = subprocess.check_output(["ldd", "-r", str(tmp)], text=True, stderr=subprocess.STDOUT)
if "undefined symbol" in deps or "not found" in deps:
    raise RuntimeError(deps)
os.replace(tmp, target)
print("Built", target)
