#!/usr/bin/env python3
"""SM89 private overlay. No edits to the original CMake tree or installed libraries."""
import hashlib, json, os, shlex, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

here = Path(__file__).resolve().parent
root = Path.home() / "minicpm55"
out = root / "perf-cutlass"
out.mkdir(exist_ok=True)
build = root / "build"
src = root / "partial/ggml/src/ggml-cuda"
mmq = root / "perf-kernels/mmq.cu.o"
if not mmq.exists():
    raise SystemExit("Build ../kernels/build.py first (MMQ16)")
include = Path(os.getenv("CUTLASS_INCLUDE", str(out / "cutlass/include")))
if not (include / "cutlass/arch/mma_sm61.h").is_file():
    raise SystemExit("Set CUTLASS_INCLUDE to the NVIDIA CUTLASS v3.9.2 include directory")
entry, = [e for e in json.loads((build/"compile_commands.json").read_text())
          if e["file"] == str(src/"ggml-cuda.cu")]
work = Path(entry["directory"])
cmake = work/"CMakeFiles/ggml-cuda.dir"
cc = shlex.split(entry["command"])
if "sm_89" not in entry["command"]:
    raise SystemExit("Need SM89 target")
old_obj = cc[cc.index("-o")+1]
cc.extend(["-I"+str(src), "-I"+str(include), "-I"+str(here), "-I"+str(out)])
graph = Path(os.getenv("CPM_GRAPH_SRC", entry["file"])).read_text()
def inject(target, extra):
    global graph
    if graph.count(target) != 1:
        raise SystemExit("Unexpected source: "+target)
    graph = graph.replace(target, extra+target)

inject('static void ggml_cuda_mul_mat_id(', '#include "dispatch.cuh"\n')
inject("                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);",
       "                    if (cpm_mv(ctx, src0, src1, ids, dst, nullptr)) return;\n")
inject("            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {",
       """            if (ids && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                    cpm_mv(*cuda_ctx, src0, src1, ids, glu, gate->src[0])) {
                return 2;
            }
""")
inject("    //topk-moe\n", """    if (node->op == GGML_OP_MUL && cpm_sum(*cuda_ctx, cgraph, i)) return 15;
""")
# Preserve upstream block decompression. Use the CUTLASS S8xS8 SIMT operator
# for both integer dots and Q4_K's affine zero-point correction.
vec = (src/"vecdotq.cuh").read_text()
dots = []
for name in ["q4_K_q8_1_impl_vmmq", "q6_K_q8_1_impl_mmvq", "q4_K_q8_1", "q6_K_q8_1"]:
    start = vec.index("static __device__ __forceinline__ float vec_dot_"+name+"(")
    dots.append(vec[start:vec.index("\n}",start)+2])
dots = "\n".join(dots).replace("vec_dot_", "cpm_dot_").replace("ggml_cuda_dp4a(", "cpm_s8(")
if dots.count("cpm_s8(") != 5:
    raise SystemExit("Unexpected Q4/Q6 vecdot")
(out/"dots.cuh").write_text(dots+"\n")
def compile_cu(pair):
    filename, data = pair
    cu = out/filename
    obj = out/(filename+".o")
    cmd = cc.copy()
    cmd[cmd.index(entry["file"])] = str(cu)
    cmd[cmd.index("-o")+1] = str(obj)
    cu.write_text(data)
    sig = hashlib.sha256((data+dots+(here/"dispatch.cuh").read_text()+str(cmd)).encode()).hexdigest()
    stamp = obj.with_suffix(".sig")
    if obj.exists() and stamp.exists() and stamp.read_text() == sig and not os.getenv("CPM_FORCE_BUILD"):
        return obj
    print("Compiling", cu, flush=True)
    subprocess.run(cmd, cwd=work, check=True)
    stamp.write_text(sig)
    return obj

with ThreadPoolExecutor(2) as ex:
    gg, kernel = ex.map(compile_cu, [("ggml-cuda.cu", graph), ("cpm.cu", (here/"cpm.cu").read_text())])
objects = shlex.split((cmake/"objects1.rsp").read_text())
objects[objects.index(old_obj)] = str(gg)
objects[objects.index("CMakeFiles/ggml-cuda.dir/mmq.cu.o")] = str(mmq)
if os.getenv("CPM_TOPK") == "1":
    topk = root/"perf-topk/topk-moe.cu.o"
    if not topk.is_file():
        raise RuntimeError("Build ../topk first")
    objects[objects.index("CMakeFiles/ggml-cuda.dir/topk-moe.cu.o")] = str(topk)
objects.append(str(kernel))
link = shlex.split((cmake/"link.txt").read_text())
i = link.index("@CMakeFiles/ggml-cuda.dir/objects1.rsp")
link[i:i+1] = objects
tmp = out/"libggml-cuda.so.0.new"
link[link.index("-o")+1] = str(tmp)
subprocess.run(link, cwd=work, check=True)
os.replace(tmp, out/"libggml-cuda.so.0")
print("Built", out/"libggml-cuda.so.0")
if (here/"check.cpp").exists():
    subprocess.run(["g++", "-std=c++17", "-O3", "-I"+str(root/"partial/ggml/include"),
                    here/"check.cpp", "-L"+str(build/"bin"), "-lggml-cuda",
                    "-lggml-base", "-o", out/"check"], check=True)
