// Import upstream FC protocol tests and real vocabulary fixtures. Exercise the
// patched C++ boundary helpers against the real state machine and a fake KV.
#define main upstream_tests
#include "test/test_fc_protocol.cpp"
#undef main
#include <atomic>
#include <cstdlib>

using llama_token = int32_t;
constexpr int LLAMA_TOKEN_NULL = -1;
struct common_params { int n_ctx = 32768, n_batch = 1024, n_ubatch = 512; };
struct omni_context {
    TokenIdTable fc_token_ids = make_ids();
    FcFsm fsm;
    FcFsm *fc_fsm = &fsm;
    FsmTokenFeeder feeder{fc_token_ids, fsm};
    int special_token_ai_spoken_slot_end = token_id(fc_token_ids, Sym::AiSpokenSlotEnd);
    bool use_tts = false, fc_mode = true, fc_constrained_decoding = true;
    bool duplex_spoken_slot_open = true;
    std::atomic<bool> fc_non_spoken_slot_open{false};
    std::string fc_protocol_error;
    std::vector<int32_t> fc_history, kv;
    int n_past = 0, calls = 0;
};
#define LOG_ERR(...) std::fprintf(stderr, __VA_ARGS__)
static void fc_set_protocol_error(omni_context*,const char*,const std::string &e,bool){
    throw std::runtime_error(e);
}
static bool fc_sync_history(omni_context * c) {
    Violation v;
    require(c->n_past == int(c->fc_history.size()), "logical position");
    return c->feeder.sync(c->fc_history, v);
}
static bool eval_tokens(omni_context * c, common_params *, std::vector<int32_t> ids,
                        int, int *past, bool, int8_t *outputs) {
    require(*past == int(c->kv.size()), "wrong physical KV position");
    require(ids.size() == 1 || ids.size() == 3, "expected one token or three");
    for (size_t i=0; i<ids.size(); ++i) {
        require(outputs[i] == (i+1==ids.size()), "wrong requested logits");
        c->kv.push_back(ids[i]);
        ++*past;
    }
    ++c->calls;
    return true;
}
static bool eval_id(omni_context *c, common_params *p, int id, int *past) {
    int8_t output = 1;
    return eval_tokens(c,p,{id},1,past,false,&output);
}
static bool fc_eval_token(omni_context *c, common_params *p, int id) {
    if (!eval_id(c,p,id,&c->n_past)) return false;
    c->fc_history.push_back(id);
    return fc_sync_history(c);
}
static void o5_decode_failed(omni_context *) { throw std::runtime_error("decode failure"); }
#include "boundary.inc"
#include "no-tools.h"

int main(int argc, char **argv) {
    if (argc != 2 || upstream_tests(1,argv)) return 1;
    for (bool has_tools : {false,true}) {
        for (auto term : {Sym::NoAction, Sym::NonSpokenEos}) {
            StepOptions opts;
            opts.add_model(term);
            opts.add_model(Sym::ThinkStart);
            opts.add_model(Sym::ToolCallStart);
            fc_filter_unavailable_tools(opts,has_tools);
            require(opts.model_has(Sym::ToolCallStart)==has_tools,"tool availability");
            require(opts.model_has(term) && opts.model_has(Sym::ThinkStart),"other options");
        }
    }
    const bool on = std::strcmp(argv[1],"1")==0;
    for (int fallback=0; fallback<=5; ++fallback) {
        common_params p;
        omni_context c;
        if (fallback == 1) c.use_tts = true;
        if (fallback == 2) c.fc_constrained_decoding = false;
        if (fallback == 3) p.n_ubatch = 2;
        if (fallback == 4) p.n_batch = 2;
        if (fallback == 5) p.n_ctx = 512+5;
        const bool fused = on && !fallback;
        auto unit = [&] {
            c.duplex_spoken_slot_open = true;
            c.fc_history.insert(c.fc_history.end(), {248094,248159});
            c.kv = c.fc_history;
            c.n_past += 2;
            require(fc_sync_history(&c), "unit prefill");
        };
        auto segment = [&](Sym sym, bool spoken) {
            auto id = token_id(c.fc_token_ids,sym);
            bool packed = false;
            const int pos = c.n_past;
            require(fc_eval_with_boundary(&c,&p,id,sym,spoken,packed), "model step");
            require(packed == fused, "fallback");
            require(c.n_past == pos+1, "wrong generated token span");
            c.fc_history.push_back(id);
            if (spoken) {
                require(duplex_close_spoken_slot(&c,&p,packed), "end spoken");
                require(fc_open_non_spoken_slot(&c,&p,packed), "open non-spoken");
            } else {
                require(fc_close_non_spoken_slot(&c,&p,packed), "end non-spoken");
                require(fc_close_unit(&c,&p,packed), "end unit");
            }
            require(c.n_past == pos+3 && c.kv == c.fc_history, "KV or history differs");
        };
        unit();
        segment(Sym::Listen,true);
        segment(Sym::NoAction,false);
        require(c.calls==(fused?2:6), "listen forward call count");
        require(c.fsm.can_end_session(), "incomplete listen unit");
        unit();
        require(fc_eval_token(&c,&p,token_id(c.fc_token_ids,Sym::Speak)), "speak");
        require(fc_eval_token(&c,&p,123), "text");
        segment(Sym::SpokenSlotEos,true);
        require(fc_eval_token(&c,&p,token_id(c.fc_token_ids,Sym::ToolCallStart)), "tool start");
        require(fc_eval_token(&c,&p,456), "tool text");
        require(fc_eval_token(&c,&p,token_id(c.fc_token_ids,Sym::ToolCallEnd)), "tool end");
        segment(Sym::NonSpokenEos,false);
        require(c.fsm.snapshot().phase == Phase::BetweenUnits, "incomplete tool unit");
        require(c.calls==(fused?9:17), "forward call count including tool tokens");
    }
    std::printf("OMNI_FC_BATCH_CLOSE=%d: batch plan, FC history, positions and fallbacks passed\n",int(on));
}
