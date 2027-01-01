"""Isolated grammar-gated output projection overlay."""
from pathlib import Path
import sys, os, shlex, subprocess
root=Path.home()/'minicpm55'
out=root/'perf-head5'
out.mkdir(exist_ok=True)
base=root/'perf-duplex/omni.cpp'
code=base.read_text()
here=Path(__file__).resolve().parent
def one(a,b):
    global code
    if code.count(a)!=1: raise RuntimeError(a)
    code=code.replace(a,b)
trial=sys.argv[1:]==['--trial']
if sys.argv[1:] and not trial: raise ValueError("Use --trial or no args")
if trial:
    out=root/'perf-head5-test'
    out.mkdir(exist_ok=True)
    code='#define RT5_TRIAL\n'+code
    one("    FcWireLookahead wire(ctx_omni, params);",'''    rt5_bits=0;
    std::ifstream("/tmp/rt5live/policy")>>rt5_bits;
    FcWireLookahead wire(ctx_omni, params);''')
key='static bool fc_eval_with_boundary('
one(key,(here/'control.inc').read_text()+key)
one('                                  bool spoken, bool & prefilled) {','                                  bool spoken, bool & prefilled, bool last=false) {')
a='    FcDenseGuard dense_guard(c,p);'
one(a,a+'''
    if (!spoken && dense_guard.level==2 && next_head_enabled()) {
        if (last) {
            // A terminal goes to fixed delimiters. Otherwise the framework
            // will force budget closure. No further sample from this row.
            cpm_dense4_begin(c,2);
        } else if (symbol==Sym::ThinkEnd || symbol==Sym::ToolCallEnd) {
            auto next=*c->fc_fsm;
            if (next.advance(symbol,omni::fc::Actor::Model) &&
                !next.options().model_has(Sym::Ordinary)) cpm_dense4_begin(c,2);
        }
    }''')
a='    return fc_eval_token(ctx_omni, params, id);'
one(a,'''    using omni::fc::Sym;
    if ((symbol==Sym::NonSpokenBudgetReached || symbol==Sym::AiNonSpokenSlotEnd ||
         symbol==Sym::UnitEnd) && next_head_enabled() && ctx_omni->duplex_slot_protocol) {
        // The next call always consumes a framework token or a new unit.
        FcDenseGuard guard(ctx_omni,params,true);
        return fc_eval_token(ctx_omni,params,id);
    }
'''+a)
a='fc_eval_with_boundary(c,p,id,symbol,false,boundary)'
assert code.count(a)==2
code=code.replace(a,'fc_eval_with_boundary(c,p,id,symbol,false,boundary,available==1)')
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
