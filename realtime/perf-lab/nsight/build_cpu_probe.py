"""Build a diagnostic copy of only ggml-cpu.c against existing objects, in WSL."""
import json
from pathlib import Path
import shlex
import subprocess
import os

root = Path.home() / "minicpm55"
out = root / "perf-nsys"
out.mkdir(exist_ok=True)
build = root / "build"
src = root / "partial/ggml/src/ggml-cpu/ggml-cpu.c"
source = src.read_text()


def replace(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


replace("static thread_ret_t ggml_graph_compute_thread(void * data) {", """
#include <nvtx3/nvToolsExt.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
static thread_ret_t ggml_graph_compute_thread(void * data) {""")
replace("    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit", """
    // No new barriers or device synchronization. Report worker placement once per thread.
    static _Thread_local int prev_nth = 0;
    if (prev_nth != params.nth) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        int ok = sched_getaffinity(0, sizeof(mask), &mask);
        char msg[120];
        snprintf(msg, sizeof(msg), "worker/%d/%d/%d/%d", state->ith, params.nth,
                 ok == 0 ? CPU_COUNT(&mask) : -1, sched_getcpu());
        nvtxMarkA(msg);
        prev_nth = params.nth;
    }
    if (state->ith == 0) {
        char msg[96];
        snprintf(msg, sizeof(msg), "team/%d/%d/%d", cplan->n_threads, params.nth, cplan->threadpool != NULL);
        nvtxRangePushA(msg);
    }
    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit""")
replace("        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);", """
        if (state->ith == 0) {
            char msg[240];
            snprintf(msg, sizeof(msg), "op/%s/%s/%s", ggml_op_name(node->op), node->name,
                     node->src[0] ? node->src[0]->name : "");
            nvtxRangePushA(msg);
        }
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);""")
replace("""        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
    }""", """        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
        if (state->ith == 0) nvtxRangePop();
    }""")
replace("    ggml_barrier(state->threadpool);\n\n#ifdef GGML_USE_CPU_RISCV64_SPACEMIT", """
    ggml_barrier(state->threadpool);
    if (state->ith == 0) nvtxRangePop();

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT""")
replace("    bool disposable_threadpool = false;", """
    struct rusage before, after;
    getrusage(RUSAGE_SELF, &before);
    bool disposable_threadpool = false;""")
replace("    // don't leave affinity set on the main thread", """
    getrusage(RUSAGE_SELF, &after);
    char usage[160];
    snprintf(usage, sizeof(usage), "use/%ld/%ld/%ld/%ld/%ld/%ld",
             (after.ru_utime.tv_sec - before.ru_utime.tv_sec)*1000000 + after.ru_utime.tv_usec - before.ru_utime.tv_usec,
             (after.ru_stime.tv_sec - before.ru_stime.tv_sec)*1000000 + after.ru_stime.tv_usec - before.ru_stime.tv_usec,
             after.ru_minflt-before.ru_minflt, after.ru_majflt-before.ru_majflt,
             after.ru_nvcsw-before.ru_nvcsw, after.ru_nivcsw-before.ru_nivcsw);
    nvtxMarkA(usage);
    // don't leave affinity set on the main thread""")
copy = out / "ggml-cpu-probe.c"
copy.write_text(source)
obj = out / "ggml-cpu-probe.c.o"
entry, = [e for e in json.loads((build / "compile_commands.json").read_text()) if Path(e["file"]) == src]
compile_cmd = shlex.split(entry["command"])
compile_cmd[compile_cmd.index(str(src))] = str(copy)
compile_cmd[compile_cmd.index("-o") + 1] = str(obj)
compile_cmd += ["-I/usr/local/cuda-12.8/include"]
subprocess.run(compile_cmd, cwd=entry["directory"], check=True)
lib = out / f"cpu-probe-{os.getpid()}.so"
link = shlex.split((build / "ggml/src/CMakeFiles/ggml-cpu.dir/link.txt").read_text())
link[link.index("-o") + 1] = str(lib)
link[link.index("CMakeFiles/ggml-cpu.dir/ggml-cpu/ggml-cpu.c.o")] = str(obj)
subprocess.run(link + ["-ldl"], cwd=build / "ggml/src", check=True)
lib.replace(out / "cpu-probe.so")
