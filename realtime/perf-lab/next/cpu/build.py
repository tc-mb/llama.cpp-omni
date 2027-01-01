#!/usr/bin/env python3
"""WSL rebuild of the v4 fusion scheduler + opt-in grouped H2D, off by default."""
import difflib
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

here = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
build = root / "build"
src = root / "partial/ggml/src/ggml-backend.cpp"
out = root / "perf-cpu5"
parser = argparse.ArgumentParser()
parser.add_argument("--empty-state", action="store_true",
                    help="build the separate variant accepting zero-length state views")
args = parser.parse_args()
if args.empty_state:
    out /= "empty-state"
out.mkdir(parents=True, exist_ok=True)
original = cpp = (root / "perf-glue/fusion" / src.name).read_text()


def replace(needle, value):
    global cpp
    if cpp.count(needle) != 1:
        raise RuntimeError(f"Unexpected v4 scheduler version near {needle}")
    cpp = cpp.replace(needle, value)


marker = "static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {"
extra = (here / "group-upload.inc").read_text()
if args.empty_state:
    extra = "#define MINICPM_GROUP_EMPTY_STATE 1\n" + extra
replace(marker, extra + "\n" + marker)
marker = "    minicpm_transfer_guard outstanding;"
replace(marker, marker + "\n    const bool group_upload = minicpm_group_enabled();")
marker = "        const bool handled = minicpm_transfer(sched, split_id, outstanding);"
replace(marker, marker[:-1] + " ||\n                (group_upload && minicpm_group_upload(sched, split_id, outstanding));")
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
subprocess.run(link, check=True, cwd=work)
deps = subprocess.check_output(["ldd", "-r", str(tmp)], text=True, stderr=subprocess.STDOUT)
if "undefined symbol" in deps or "not found" in deps:
    raise RuntimeError(deps)
os.replace(tmp, target)
print("Built", target)
