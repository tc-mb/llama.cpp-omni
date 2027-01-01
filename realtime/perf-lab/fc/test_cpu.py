#!/usr/bin/env python3
"""Host-only protocol and batch-plan regression checks, no CUDA link or weights."""
import os
from pathlib import Path
import subprocess

root = Path.home()/"minicpm55"
work = root/"perf-fc"
src = root/"partial/tools/omni"
cpp = (work / "omni.cpp").read_text()
snippets = [
    "fc_eval_with_boundary", "fc_feed_framework_token", "fc_open_non_spoken_slot",
    "fc_close_non_spoken_slot", "fc_close_unit", "duplex_take_spoken_slot_end",
    "duplex_close_spoken_slot",
]
with (work / "boundary.inc").open("w") as f:
    for key in snippets:
        proto = "static " + ("llama_token " if key == "duplex_take_spoken_slot_end" else "bool ") + key + "("
        assert cpp.count(proto) == 1
        start = cpp.index(proto)
        print(cpp[start:cpp.index("\n}",start)+2],file=f)
exe = work / "test-cpu"
subprocess.run(["c++","-std=c++17","-O1","-I",str(src),"-I",str(work),
                str(Path(__file__).with_name("test_cpu.cpp")),
                str(root/"build/tools/omni/libomni_fc_protocol.a"),"-o",str(exe)], check=True)
for switch in ("0","1"):
    subprocess.run([exe,switch],env={**os.environ,"OMNI_FC_BATCH_CLOSE":switch}, check=True)
