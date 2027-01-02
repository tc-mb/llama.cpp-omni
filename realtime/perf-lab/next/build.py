"""Isolated experimental overlay for the duplex pipeline."""
from pathlib import Path
import os, shlex, subprocess
root=Path.home()/'minicpm55'
out=root/'perf-next'
out.mkdir(exist_ok=True)
base=root/'perf-duplex/omni.cpp'
code=base.read_text()
here=Path(__file__).resolve().parent
def one(a,b):
    global code
    if code.count(a)!=1: raise RuntimeError(a)
    code=code.replace(a,b)
one("struct DuplexPrefillPacket {","""struct DuplexPrefillPacket {
    std::vector<float> ahead;""")
one("struct DuplexPipeline {","""struct DuplexPipeline {
    std::atomic<bool> early{false};""")
needle="static void duplex_encoder_thread_func(omni_context * ctx_omni, common_params * params) {"
one(needle,(here/'prepare.inc').read_text()+needle)
needle="        // ---- push to llm prefill_queue ----"
one(needle,"""        if (dup->early.load()) next_prepare(dup->emb_cache,*packet);
"""+needle)
needle="            const double begin_decode = duplex_phase::now();"
one(needle,needle+"""
            dup->early.store((rt5_policy().bits & 4)!=0);""")
needle='            duplex_phase::log("decode id='
one(needle,r'''            if(dup->early.exchange(false))
                fprintf(stderr,"[next] decode=%d ns=%d start=%.3f done=%.3f\n",int(decode_req->round_idx),
                        (int)decode_req->non_spoken,begin_decode,duplex_phase::now());
'''+needle)
needle="    if (has_vision) {\n        int n_chunks         = (int)packet->vision_embed.size();"
one(needle,'''    if(slot && !packet->ahead.empty()) {
        if(n_deferred==0) fused=std::move(packet->ahead);
        else fused.insert(fused.end(),packet->ahead.begin(),packet->ahead.end());
        fused_ntok=(int)(fused.size()/hidden_size);
    } else {
'''+needle)
needle='    if (fc_in != nullptr && build_ok && !fc_in->encoded.empty()) {'
one(needle,'    }\n'+needle)
needle="struct FcDenseGuard {"
one(needle,'''struct Rt5Config {int bits=0, minimum=2, width=6;};
static Rt5Config rt5_policy() {
    Rt5Config cfg;
    std::ifstream("/tmp/rt5live/policy")>>cfg.bits>>cfg.minimum>>cfg.width;
    return cfg;
}
'''+needle)
needle='    FcDenseGuard dense_guard(c,p);'
one(needle,needle+'''
    if (!spoken && dense_guard.level==2 && (symbol==Sym::ThinkEnd || symbol==Sym::ToolCallEnd) &&
        (rt5_policy().bits & 8)) {
        auto state=*c->fc_fsm;
        if (state.advance(symbol,omni::fc::Actor::Model) && !state.options().model_has(Sym::Ordinary))
            cpm_dense4_begin(c,2);
    }''')
needle="    bool build(llama_token id,Sym symbol,int cap) {"
one(needle,'''    Rt5Config cfg=rt5_policy();
    bool ready(){
        std::lock_guard<std::mutex> guard(c->duplex->llm_mtx);
        auto &q=c->duplex->prefill_queue;
        return !q.empty() && q.front() && !q.front()->failed;
    }
'''+(here/'tests.inc').read_text()+needle)
needle="        if (symbol!=Sym::Ordinary || c->fc_ns_block!=omni_context::FcBlock::ToolCall) return false;"
one(needle,'''        if (symbol==Sym::ThinkStart && (cfg.bits & 1) && c->fc_tool_schemas.empty())
            return repeat_blank(id,cap);
'''+needle)
needle='if (!fc_feed_framework_token(ctx_omni, params,\n                                         omni::fc::Sym::NonSpokenBudgetReached))'
assert code.count(needle)==2
code=code.replace(needle,'if (!wire.finish_budget(boundary_prefilled))')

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
