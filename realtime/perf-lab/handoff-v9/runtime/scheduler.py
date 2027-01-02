"""Build a stand-alone v9 scheduler on the deployed v7 base."""
from pathlib import Path
import difflib,os,json,shlex,subprocess
here=Path(__file__).resolve().parent
root=Path.home()/'minicpm55'
build=root/'build'
src=root/'partial/ggml/src/ggml-backend.cpp'
out=root/'perf-handoff-v9'
out.mkdir(exist_ok=True)
v7=root/'perf-hot-v7'
original=cpp=(v7/src.name).read_text()
def replace(old,new):
    global cpp
    assert cpp.count(old)==1,old
    cpp=cpp.replace(old,new)
mark='static bool minicpm_transfer(ggml_backend_sched_t sched, int idx, minicpm_transfer_guard & guard)'
replace(mark,(here/'pull.inc').read_text()+'\n'+mark[:-1]+', int mode)')
replace('    guard.wait_unless(download && guard.pending == gpu);',r'''    guard.wait_unless(download && guard.pending == gpu);
    if (download && total==8256 && split->n_inputs==3) {
        if(h9_trace()) h9_dump(sched,idx,copies);
        if(mode&1) {
            bool success=h9_mapped(gpu,split,copies);
            if (h9_trace()) {
                static thread_local int calls=0, hits=0;
                hits+=success;
                if(++calls==29 || calls%580==0) fprintf(stderr,"[h9] mapped=%d/%d\n",hits,calls);
            }
            if(success) {
                guard.pending=nullptr;
                return true;
            }
        }
    }''')
replace('    minicpm_transfer_guard outstanding;', '''    minicpm_transfer_guard outstanding;
    const int mode=h9_mode();''')
replace('minicpm_transfer(sched, split_id, outstanding)','minicpm_transfer(sched, split_id, outstanding,mode)')
# optional overlap
mark='static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {'
replace(mark,(here/'prefix.inc').read_text()+'\n'+mark+'\n    int next_skip=0;')
replace('            enum ggml_status ec = minicpm_compute(split_backend, split);',r'''            const int skip=next_skip;
            next_skip=0;
            if((mode&2) && handled && minicpm_cpu(split_backend) && h9_shared(sched,split_id)) {
                auto next=split+1;
                auto prefix=ggml_graph_view(&next->graph,0,7);
                auto gpu=sched->backends[next->backend_id];
                auto status=ggml_backend_graph_compute_async(gpu,&prefix);
                if (status!=GGML_STATUS_SUCCESS) return status;
                next_skip=7;
                if(h9_trace()){
                    static thread_local int calls=0;
                    if(++calls==29 || calls%580==0) fprintf(stderr,"[h9] early=%d\n",calls);
                }
            }
            enum ggml_status ec;
            if(skip) {
                GGML_ASSERT(minicpm_cuda(split_backend));
                auto tail=ggml_graph_view(&split->graph,skip,split->graph.n_nodes);
                ec=ggml_backend_graph_compute_async(split_backend,&tail);
            } else {
                ec=minicpm_compute(split_backend, split);
            }''')

mark='static bool minicpm_transfer(ggml_backend_sched_t sched, int idx, minicpm_transfer_guard & guard, int mode)'
replace(mark,(here/'plan.inc').read_text()+'\n'+mark[:-1]+', h9_io *io=nullptr)')
mark='    guard.wait_unless(download && guard.pending == gpu);'
replace(mark, '    if(io) return io->prepare(split,copies,total,download);\n'+mark)
replace('    int next_skip=0;', '    int next_skip=0;\n    int planned=-1;')
replace('        const bool handled = minicpm_transfer(sched, split_id, outstanding,mode);',r'''        bool handled=false;
        if(split_id==planned) {
            GGML_ASSERT(outstanding.pending && minicpm_cpu(split_backend));
            // The graph ends with all three copies, waiting also protects
            // the upload borrowed from the previous CPU output.
            outstanding.wait_unless(false);
            planned=-1;
            handled=true;
        } else if ((mode&4) && !outstanding.pending && split_id>0 && split_id+1<sched->n_splits &&
            minicpm_cuda(split_backend) && minicpm_cpu(sched->backends[split[1].backend_id]) &&
            split->n_inputs==1 && split[1].n_inputs==3) {
            h9_io io;
            if(minicpm_transfer(sched,split_id,outstanding,mode,&io) &&
               minicpm_transfer(sched,split_id+1,outstanding,mode,&io) &&
               io.enqueue(split_backend,mode&1)) {
                planned=split_id+1;
                outstanding.pending=split_backend;
                handled=true;
                if(h9_trace()){
                    static thread_local int plans=0;
                    if(++plans==27 || plans%540==0) fprintf(stderr,"[h9] plans=%d direct=%d\n",plans,mode&1);
                }
            }
        }
        if(!handled) handled=minicpm_transfer(sched,split_id,outstanding,mode);''')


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
cc.insert(1, "-I" + str(here))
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
link.extend(["-L"+str(v7),"-lhot_v6","-ldl","-Wl,-rpath,"+str(v7),"-L"+str(out/"mapped"),"-lh9_mapped","-Wl,-rpath,"+str(out/"mapped")])
subprocess.run(link, check=True, cwd=work)
deps = subprocess.check_output(["ldd", "-r", str(tmp)], text=True, stderr=subprocess.STDOUT)
if "undefined symbol" in deps or "not found" in deps:
    raise RuntimeError(deps)
os.replace(tmp, target)
print("Built", target)
