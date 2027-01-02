"""Build the full-v5 AV boundary markers in a private libomni."""
from pathlib import Path
import os,subprocess,shlex
root=Path.home()/'minicpm55'
out=root/'perf-hot-v6'
s=(root/'perf-head5/omni.cpp').read_text()
def replace(key,val):
    global s
    if s.count(key)!=1: raise RuntimeError(key)
    s=s.replace(key,val)
replace('                const int trace_n_past0 = ctx_omni->n_past;', '                hot_v6_phase(1);\n                const int trace_n_past0 = ctx_omni->n_past;')
replace('            const double begin_decode = duplex_phase::now();','            hot_v6_phase(2);\n            const double begin_decode = duplex_phase::now();')
key="            decode_req->ok.store(ok && ctx_omni->llm_fail_reason.load() == nullptr &&\n                                 !ctx_omni->break_event.load() &&\n                                 !ctx_omni->session_stop_event.load());"
replace(key,key+"""
            if (!decode_req->ok.load()) hot_v6_phase(0);
            else if (decode_req->non_spoken || !ctx_omni->fc_mode) hot_v6_phase(3);""")
replace('    models->llm = std::shared_ptr<llama_model>(model, llama_free_model);',"""
    hot_v6_model(model,1);
    models->llm = std::shared_ptr<llama_model>(model, [](llama_model *m){
        hot_v6_model(m,0);
        llama_free_model(m);
    });""")
replace('    print_with_timestamp("Duplex: llm_thread stopped','    hot_v6_phase(0);\n    print_with_timestamp("Duplex: llm_thread stopped')
code='extern "C" void hot_v6_phase(int); extern "C" void hot_v6_model(void*,int);\n'+s
(out/'omni.cpp').write_text(code)
build=root/'build/tools/omni'
obj=build/'CMakeFiles/omni.dir'
flags={k:shlex.split(v) for line in (obj/"flags.make").read_text().splitlines() for k,sep,v in [line.partition(" = ")] if sep}
link=shlex.split((obj/'link.txt').read_text())
link[link.index('-o')+1]=str(out/'libomni.new.so')
link[link.index('CMakeFiles/omni.dir/omni.cpp.o')]=str(out/'omni.o')
subprocess.run([link[0],*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],*flags['CXX_FLAGS'],'-o',str(out/'omni.o'),'-c',str(out/'omni.cpp')],cwd=out,check=True)
link.extend(['-L'+str(out),'-lhot_v6','-Wl,-rpath,'+str(out)])
subprocess.run(link,cwd=build,check=True)
os.replace(out/'libomni.new.so',out/'libomni.so')
print('built',out)
