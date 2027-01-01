"""Build an isolated FC decoder from the exact deployed v6 hot-cache source."""
from pathlib import Path
import os,subprocess,shlex,difflib
root=Path.home()/'minicpm55'
out=root/'perf-decode-v8'
out.mkdir(exist_ok=True)
here=Path(__file__).resolve().parent
orig=s=(root/'perf-hot-v6/omni.cpp').read_text()
def replace(key,val):
    global s
    if s.count(key)!=1: raise RuntimeError(key)
    s=s.replace(key,val)
key='static llama_token duplex_sample_fc_o5(struct omni_context * ctx_omni, common_params * params,'
replace(key,(here.parent/'argmax/argmax.inc').read_text()+r'''
// Same value for a complete non-spoken slot. The trial reads only a local
// integer selector, not prompts or model responses. No file IO in live mode.
static thread_local int rt8_bits=0;
static int rt8_options(){
    const char* v=std::getenv("OMNI_RT8_FLAGS");
    int bits=v ? std::atoi(v):0;
    if(std::getenv("OMNI_RT8_TRIAL")){
        const char* path=std::getenv("OMNI_RT8_TEST_PATH");
        if(path && *path){
            std::ifstream f(path); int t;
            if(f>>t && t>=0 && t<=7)bits=t;
        }
    } else bits&=3;
    return bits;
}
'''+key)
key='    std::vector<float> lg(logits_in, logits_in + n_vocab);\n    const float NEG_INF = -std::numeric_limits<float>::infinity();'
a,b=s.split('static llama_token duplex_sample_fc_o5(struct omni_context * ctx_omni, common_params * params,')
assert b.count(key)==1
s=a+'static llama_token duplex_sample_fc_o5(struct omni_context * ctx_omni, common_params * params,'+b.replace(key,'''    if (row>=0 && (rt8_bits & 1) && ctx_omni->fc_constrained_decoding &&
        ctx_omni->fc_greedy && !std::getenv("OMNI_LOGIT_FINGERPRINT") && !duplex_trace_on(ctx_omni)) {
        const int best=rt8_argmax(ctx_omni,options,logits_in,n_vocab);
        if(best>=0){ ctx_omni->duplex_generated_tokens.push_back(best); return best; }
    }
'''+key)
key='    bool build(llama_token id,Sym symbol,int cap) {'
replace(key,(here/'proposals.inc').read_text()+'\n'+key)
key='        kind="syntax";\n        if (symbol!=Sym::Ordinary'
replace(key,'''        if ((rt8_bits&2) && rt8_xml(id,symbol,cap)) return true;
        if ((rt8_bits&4) && rt8_repeat(id,symbol,cap)) return true;
        ids.resize(1);kinds.resize(1);
'''+key)
key='    FcWireLookahead wire(ctx_omni, params);'
replace(key,'''    rt8_bits=rt8_options();
    if (FcWireLookahead::trace()) fprintf(stderr,"[rt8] bits=%d unit=%d\\n",rt8_bits,(int)ctx_omni->fc_unit_index);
'''+key)
(out/'omni.cpp').write_text(s)
(out/'omni.diff').write_text(''.join(difflib.unified_diff(orig.splitlines(True),s.splitlines(True))))
build=root/'build/tools/omni'
obj=build/'CMakeFiles/omni.dir'
flags={k:shlex.split(v) for line in (obj/"flags.make").read_text().splitlines() for k,sep,v in [line.partition(" = ")] if sep}
link=shlex.split((obj/'link.txt').read_text())
link[link.index('-o')+1]=str(out/'libomni.new.so')
link[link.index('CMakeFiles/omni.dir/omni.cpp.o')]=str(out/'omni.o')
subprocess.run([link[0],*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],*flags['CXX_FLAGS'],'-o',str(out/'omni.o'),'-c',str(out/'omni.cpp')],cwd=out,check=True)
v7=root/'perf-hot-v7'
link.extend(['-L'+str(v7),'-lhot_v6','-Wl,-rpath,'+str(v7)])
subprocess.run(link,cwd=build,check=True)
os.replace(out/'libomni.new.so',out/'libomni.so')
print('built',out)
