"""Isolated SM89 microbenchmark comparing the exact baseline with private variants."""
from pathlib import Path
import json, shlex, subprocess, os
src = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
build = root / "build"
out = root / "perf-decode3"
out.mkdir(exist_ok=True)
target = root / "partial/ggml/src/ggml-cuda/ggml-cuda.cu"
base = (src.parent/"cutlass/cpm.cu").read_text().split("void cpm_mv_launch(")[0]
assert "void cpm_top8(" in base
(out/"base.cuh").write_text(base)
(out/"dots.cuh").write_text((root / "perf-cutlass/dots.cuh").read_text())
inc = Path(os.getenv("CUTLASS_INCLUDE",str(root/"perf-cutlass/cutlass/include")))
entry, = [e for e in json.loads((build / "compile_commands.json").read_text()) if e["file"] == str(target)]
cc = shlex.split(entry["command"])
if "sm_89" not in entry["command"]:
    raise SystemExit("Expected SM89 compile settings")
cc[cc.index(entry["file"])] = str(src / "decode.cu")
cc[cc.index("-o")+1] = str(out / "decode.o")
cc.extend(["-I"+str(target.parent),"-I"+str(out),"-isystem",str(inc)])
subprocess.run(cc, cwd=entry["directory"], check=True)
subprocess.run([cc[0],"--cudart=shared","-arch=sm_89",str(out/"decode.o"),"-L"+str(build/"bin"),
                "-lggml-base","-o",str(out/"decode")],check=True)
print("Built",out/"decode")
