"""Generate an isolated topk-moe.cu.o and test client; do not load the GPU."""
import json
import shlex
import shutil
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
folder = root / "partial/ggml/src/ggml-cuda"
orig = folder / "topk-moe.cu"
build = root / "build"
out = root / "perf-topk"
out.mkdir(exist_ok=True)
shutil.copy2(here / "pruned-topk.cuh", out)
source = orig.read_text()


def replace(old, new):
    global source
    if source.count(old) != 1:
        raise SystemExit(f"Unexpected source, expected once: {old}")
    source = source.replace(old, new)


replace('#include "topk-moe.cuh"', '#include "topk-moe.cuh"\n#include "pruned-topk.cuh"')
# The caller in ggml-cuda.cu passes (gating_op, logits, weights, ids).
# Upstream parameter labels for logits and weights are reversed.
replace("    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 576) {",
        """    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 576 &&
        !use_pruned_topk(gating_op, ids, weights, logits)) {""")
replace("    topk_moe_config config;", """    if (128 < n_experts && n_experts < 256) {
        GGML_ASSERT(args.softmax && !args.delayed_softmax && !args.sigmoid && !bias && n_expert_used == 8);
        const float hi = clamp ? ggml_get_op_params_f32(clamp, 1) : INFINITY;
        minicpm_topk8<<<n_rows, 256, 0, ctx.stream()>>>(
            logits_d, ids_d, weights_d, n_experts, with_norm, clamp_val, hi, scale_val);
        pruned_topk_enqueued.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    topk_moe_config config;""")
patched = out / orig.name
patched.write_text(source)
entry, = [e for e in json.loads((build / "compile_commands.json").read_text()) if e["file"] == str(orig)]
cc = shlex.split(entry["command"])
if "compute_89" not in entry["command"] or "sm_89" not in entry["command"]:
    raise SystemExit("Requires existing SM89 CMake build")
cc[cc.index(entry["file"])] = str(patched)
cc[cc.index("-o")+1] = str(out / "topk-moe.cu.o")
cc.append("-I" + str(folder))
subprocess.run(cc, check=True, cwd=entry["directory"])
print("Built", out / "topk-moe.cu.o", flush=True)
subprocess.run(["g++", "-std=c++17", "-O3", "-I" + str(root / "partial/ggml/include"),
                here / "topk_check.cpp", "-L" + str(build / "bin"),
                "-lggml-cuda", "-lggml-base", "-ldl", "-o", out / "topk_check"], check=True)
print("Built", out / "topk_check")
