#!/usr/bin/env python3
"""Rebuild only the scheduler. Never edit the checkout or installed libraries."""
import difflib
import json
import os
from pathlib import Path
import shlex
import subprocess
import argparse

here = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
build = root / "build"
src = root / "partial/ggml/src/ggml-backend.cpp"
parser = argparse.ArgumentParser()
parser.add_argument("--fusion", action="store_true",
                    help="build the optional fused reduction variant in a separate subdirectory")
args = parser.parse_args()
out = root / "perf-glue"
if args.fusion:
    out /= "fusion"
out.mkdir(parents=True, exist_ok=True)
original = cpp = src.read_text()


def replace(needle, value):
    global cpp
    if cpp.count(needle) != 1:
        raise RuntimeError(f"Unexpected ggml-backend.cpp version near {needle}")
    cpp = cpp.replace(needle, value)


marker = "// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend"
extra = (here / "moe-transfer.inc").read_text()
if args.fusion:
    extra += (here / "moe-reduce.inc").read_text()
    marker_run = "enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);"
    replace(marker_run, "enum ggml_status ec = minicpm_compute(split_backend, split);")
replace(marker, extra + "\n" + marker)
marker = "    // pass 5: split graph, find tensors that need to be copied"
replace(marker, "    minicpm_place_reduce(sched, graph);\n\n" + marker)
marker = "    ggml_tensor * prev_ids_tensor = nullptr;"
replace(marker, marker + "\n    minicpm_transfer_guard outstanding;")
marker = """        // copy the input tensors to the split backend
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {"""
replace(marker, """        const bool handled = minicpm_transfer(sched, split_id, outstanding);
        // The original slow path must never see a pending CPU read.
        outstanding.wait_unless(handled);
        for (int input_id = 0; !handled && input_id < split->n_inputs; input_id++) {""")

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
os.replace(tmp, target)
print("Built", target)
