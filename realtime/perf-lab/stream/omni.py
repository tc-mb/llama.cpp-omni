"""Build the streaming FC overlay from the existing v2 runtime."""
from pathlib import Path
import os, shlex, subprocess, sys
root=Path.home()/'minicpm55'
out=root/'perf-stream'
out.mkdir(exist_ok=True)
code=(root/'perf-defer/omni.cpp').read_text()
def one(a,b):
    global code
    if code.count(a)!=1: raise RuntimeError(a)
    code=code.replace(a,b)
one('const omni::fc::StepOptions & options) {\n    const int n_vocab', 'const omni::fc::StepOptions & options, int row) {\n    const int n_vocab')
m=code.index('static llama_token duplex_sample_fc_o5(')
code=code[:m]+code[m:].replace('llama_get_logits_ith(ctx_omni->ctx_llama, -1)','llama_get_logits_ith(ctx_omni->ctx_llama, row)',1)
one('llama_token & id, const char * what) {','llama_token & id, const char * what, int row = -1) {')
one('duplex_sample_fc_o5(ctx_omni, params, options);','duplex_sample_fc_o5(ctx_omni, params, options, row);')
anchor='static bool duplex_decode_non_spoken_o5(omni_context * ctx_omni, common_params * params,\n                                        const std::string & debug_dir) {'
one(anchor,(Path(__file__).with_name('wire.inc')).read_text()+'\n'+anchor)
one('    const auto t_ns0 = std::chrono::high_resolution_clock::now();','    FcWireLookahead wire(ctx_omni, params);\n    const auto t_ns0 = std::chrono::high_resolution_clock::now();')
one('id, "ai_non_spoken_slot"))','id, "ai_non_spoken_slot", wire.row()))')
one('if (!fc_eval_with_boundary(ctx_omni, params, id, symbol, false, boundary_prefilled))','if (!wire.eval(id,symbol,(budget<0?4096:std::min(budget,4096))-used,boundary_prefilled))')
one('symbol == Sym::NoAction && fc_defer_no_action','(symbol == Sym::NoAction || (symbol == Sym::NonSpokenEos && c->fc_greedy && c->fc_constrained_decoding && !duplex_trace_on(c))) && fc_defer_no_action')

one("    id = duplex_sample_fc_o5(ctx_omni, params, options, row);",
    "    id = duplex_sample_fc_o5(ctx_omni, params, options, row);\n"
    "    if (id < 0 || !ctx_omni->fc_protocol_error.empty()) return false;")
one("// Use only after the model has sampled NoAction.",
    "// NoAction or non-spoken EOS after a constrained greedy decision.")
s='static bool fc_eval_with_boundary('
one(s,Path(__file__).with_name('guard.inc').read_text()+'\n'+s)
s='    const bool terminal = spoken ?'
one(s,'    FcDenseGuard dense_guard(c,p);\n'+s)
s='    int8_t outputs[] = {0, 0, 1};'
one(s,'    if(spoken)dense_guard.boundary(symbol,first,second);\n'+s)
s='    const bool slot = ctx_omni->duplex_slot_protocol;\n    bool build_ok = true;'
one(s,s+'\n    FcDenseGuard dense_prefill(ctx_omni,params,slot && ctx_omni->live_user_text.empty());')
s='    const float * logits_in = llama_get_logits_ith(ctx_omni->ctx_llama, row);'
i=code.index(s,code.index('static llama_token duplex_sample_fc_o5('))+len(s)
code=code[:i]+'''
    if (row==-1 && n_vocab==FcDenseGuard::N && ctx_omni->fc_constrained_decoding &&
            (ctx_omni->fc_greedy || params->sampling.temp<=0.f)) {
        int best=FcDenseGuard::take(ctx_omni,logits_in,options);
        if(best>=0){
            ctx_omni->duplex_generated_tokens.push_back(best);
            return best;
        }
        if(best==-2) {
            fc_set_protocol_error(ctx_omni,"dense4_fsm","unexpected ordinary token after a control-only forward",false);
            return LLAMA_TOKEN_NULL;
        }
    }
''' +code[i:]
(out/'omni.cpp').write_text(code)
build=root/'build/tools/omni'
obj=build/'CMakeFiles/omni.dir'
flags={k:shlex.split(v) for line in (obj/"flags.make").read_text().splitlines() for k,sep,v in [line.partition(" = ")] if sep}
link=shlex.split((obj/'link.txt').read_text())
link[link.index('-o')+1]=str(out/'libomni.new.so')
link[link.index('CMakeFiles/omni.dir/omni.cpp.o')]=str(out/'omni.o')
subprocess.run([link[0],*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],*flags['CXX_FLAGS'],'-o',str(out/'omni.o'),'-c',str(out/'omni.cpp')],cwd=out,check=True)
subprocess.run(link,cwd=build,check=True)
os.replace(out/'libomni.new.so',out/'libomni.so')
print('built',out)
