"""Private CUDA graph overlay. Reuse the SM89 MMQ16 object and stock CMake flags."""
import json
import os
from pathlib import Path
import shlex
import subprocess

root = Path.home() / "minicpm55"
build = root / "build"
src = root / "partial/ggml/src/ggml-cuda/ggml-cuda.cu"
out = root / "perf-graph"
out.mkdir(exist_ok=True)
code = src.read_text()
def patch(old, new):
    global code
    if code.count(old) != 1:
        raise RuntimeError("CUDA source differs at " + old[:80])
    code = code.replace(old, new)

# A graph may end after the five optional normalization nodes, including
# when a scheduler split ends at the router. Never look ahead past it.
patch("if (nodes[node_idx]->op == GGML_OP_RESHAPE) {\n        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE",
      "if (node_idx + 5 <= n_nodes && nodes[node_idx]->op == GGML_OP_RESHAPE) {\n        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE")
patch("if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1])",
      "if (node_idx < n_nodes && nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1])")
patch("static constexpr size_t  GGML_CUDA_GRAPH_MAX_VARIANTS = 8;", """
// O5 can have one GPU split per host expert block, for each batch shape.
// Keep the old bound unless explicitly opted in. Leave graph compatibility,
// uid, shape and tensor pointer checks intact.
static size_t ggml_cuda_graph_variant_limit() {
    static const size_t limit = []() -> size_t {
        const char * s = getenv("CPM_CUDA_GRAPHS");
        if (!s || !*s) return 8;
        char * end = nullptr;
        long v = strtol(s, &end, 10);
        return end && !*end && v >= 8 && v <= 128 ? (size_t)v : 8;
    }();
    return limit;
}
""")
patch("cuda_ctx->cuda_graphs.size() > GGML_CUDA_GRAPH_MAX_VARIANTS",
      "cuda_ctx->cuda_graphs.size() > ggml_cuda_graph_variant_limit()")
patch("    if (use_cuda_graph && cuda_graph_update_required) {\n        // Start CUDA graph capture", r"""
#ifdef USE_CUDA_GRAPH
    static const bool cpm_trace = getenv("CPM_GRAPH_TRACE") != nullptr;
    if (cpm_trace) {
        static thread_local unsigned calls = 0, captures = 0, replays = 0;
        ++calls;
        captures += use_cuda_graph && cuda_graph_update_required;
        replays += use_cuda_graph && !cuda_graph_update_required;
        if (calls % 100 == 0) {
            fprintf(stderr, "[CPM graph] size=%zu limit=%zu calls=%u capture=%u replay=%u\n",
                    cuda_ctx->cuda_graphs.size(), ggml_cuda_graph_variant_limit(), calls, captures, replays);
        }
    }
#endif
    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture""")
patched = out / src.name
patched.write_text(code)
entry, = [e for e in json.loads((build / "compile_commands.json").read_text())
          if e["file"] == str(src)]
work = Path(entry["directory"])
cc = shlex.split(entry["command"])
assert "sm_89" in entry["command"] and "GGML_CUDA_USE_GRAPHS" in entry["command"]
cc[cc.index(str(src))] = str(patched)
idx = cc.index("-o") + 1
old = cc[idx]
cc[idx] = str(out / "ggml-cuda.cu.o")
subprocess.run(cc + ["-I" + str(src.parent)], cwd=work, check=True)
cmake = work / "CMakeFiles/ggml-cuda.dir"
link = shlex.split((cmake / "link.txt").read_text())
objs = shlex.split((cmake / "objects1.rsp").read_text())
objs[objs.index(old)] = cc[idx]
mmq, = [o for o in objs if o.endswith("/mmq.cu.o")]
objs[objs.index(mmq)] = str(root / "perf-kernels/mmq.cu.o")
pos = link.index("@CMakeFiles/ggml-cuda.dir/objects1.rsp")
link[pos:pos+1] = objs
tmp = out / "libggml-cuda.so.0.new"
link[link.index("-o")+1] = str(tmp)
subprocess.run(link, cwd=work, check=True)
os.replace(tmp, out / "libggml-cuda.so.0")
print("Built", out)
