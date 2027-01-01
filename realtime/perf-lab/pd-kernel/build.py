#!/usr/bin/env python3
"""Build only the PD benchmark. Reuse the original ggml-cuda ABI flags."""
from pathlib import Path
import json, shlex, subprocess
src = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
build = root / "build"
out = root / "perf-pd-kernel"
out.mkdir(exist_ok=True)
target = root / "partial/ggml/src/ggml-cuda/ggml-cuda.cu"
entry, = [e for e in json.loads((build / "compile_commands.json").read_text()) if e["file"] == str(target)]
cc = shlex.split(entry["command"])
if "sm_89" not in entry["command"]:
    raise SystemExit("Expected SM89 compile settings")
cc[cc.index(entry["file"])] = str(src / "pd.cu")
cc[cc.index("-o")+1] = str(out / "pd.o")
cc.append("-I" + str(target.parent))
subprocess.run(cc, cwd=entry["directory"], check=True)
subprocess.run([cc[0], "--cudart=shared", str(out / "pd.o"), "-L"+str(build/"bin"), "-lggml-cuda", "-lggml-base",
                "-ldl", "-o", str(out/"pd")], check=True)
print("Built", out/"pd")
