"""Build an optional ggml CPU backend from the local build without modifying it.

Give each CPU backend an owned pool when the caller hasn't supplied one.
Ggml already serializes the use of the backend's scratch space. The pool has
the same lifetime and concurrency model, even if the calling thread changes.
"""
from pathlib import Path
import json, shlex, shutil, subprocess, os

root = Path.home() / 'minicpm55'
src = root/'partial/ggml/src/ggml-cpu'
out = root/'perf-pool'
kernels = Path(__file__).resolve().parent/'kernels'
out.mkdir(exist_ok=True)
commands = json.loads((root/'build/compile_commands.json').read_text())
cpp = (src/'ggml-cpu.cpp').read_text()
def replace(old, new):
    global cpp
    if cpp.count(old) != 1:
        raise RuntimeError('Incompatible local version at '+old)
    cpp = cpp.replace(old, new)

replace('    ggml_threadpool_t   threadpool;', '''    ggml_threadpool_t   threadpool;
    ggml_threadpool_t   local_pool = nullptr;
    int                 local_capacity = 0;''')
replace('    delete cpu_ctx;', '''    if (cpu_ctx->local_pool) ggml_threadpool_free(cpu_ctx->local_pool);
    delete cpu_ctx;''')
replace('    return ggml_graph_compute(cgraph, &cplan);', '''
    // Use the native worker queue. OpenMP teams tied to HTTP worker threads
    // can otherwise outlive the prompt and accumulate across WS sessions.
    if (!cplan.threadpool && cplan.n_threads > 1) {
        if (cpu_ctx->local_capacity < cplan.n_threads) {
            auto cfg = ggml_threadpool_params_default(cplan.n_threads);
            // Only poll briefly between nearby CPU splits. Sleep during
            // GPU, network and microphone waits.
            cfg.poll = 1;
            auto next = ggml_threadpool_new(&cfg);
            if (!next) return GGML_STATUS_ALLOC_FAILED;
            if (cpu_ctx->local_pool) ggml_threadpool_free(cpu_ctx->local_pool);
            cpu_ctx->local_pool = next;
            cpu_ctx->local_capacity = cplan.n_threads;
        }
        cplan.threadpool = cpu_ctx->local_pool;
    }
    return ggml_graph_compute(cgraph, &cplan);''')
(out/'ggml-cpu.cpp').write_text(cpp)
shutil.copyfile(kernels/'minicpm-vnni.h',out/'minicpm-vnni.h')
subprocess.run(['patch','--batch','--fuzz=0','-o',out/'ggml-cpu.c',src/'ggml-cpu.c',
                kernels/'vnni.patch'],cwd=out,check=True)
work = root/'build/ggml/src'
link = shlex.split((work/'CMakeFiles/ggml-cpu.dir/link.txt').read_text())
for name in ('ggml-cpu.c','ggml-cpu.cpp'):
    entry, = (e for e in commands if e['file']==str(src/name))
    args = [f for f in shlex.split(entry['command']) if f not in ('-fopenmp','-DGGML_USE_OPENMP')]
    args[args.index(entry['file'])] = str(out/name)
    obj = args[args.index('-o')+1]
    link[link.index(obj)] = args[args.index('-o')+1] = str(out/(name+'.o'))
    subprocess.run(args,cwd=entry['directory'],check=True)
lib = out/'libggml-cpu.so.0'
tmp = lib.with_suffix('.tmp')
link[link.index('-o')+1] = str(tmp)
subprocess.run(link,cwd=work,check=True)
deps = subprocess.check_output(['ldd','-r',tmp],text=True)
if 'undefined symbol' in deps or 'not found' in deps:
    raise RuntimeError(deps)
os.replace(tmp,lib)
print(lib)
