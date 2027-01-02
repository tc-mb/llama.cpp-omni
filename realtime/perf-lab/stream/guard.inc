// Private FC greedy path, enabled only when a matching CUDA overlay is loaded.
extern "C" void cpm_dense4_begin(const void *,int) __attribute__((weak));
extern "C" void cpm_dense4_end() __attribute__((weak));
extern "C" int cpm_dense4_take(const void *,const void *,int,const unsigned char *) __attribute__((weak));
struct FcDenseGuard {
    static constexpr int N=248168, tail=128, from=N-tail;
    omni_context *owner;
    int level=0;
    static int config() {
        static const int v=[](){
            const char *opt=getenv("OMNI_DENSE4");
            return !opt ? 0 : !strcmp(opt,"1") ? 1 : !strcmp(opt,"2") ? 2 : 0;
        }();
        return v;
    }
    explicit FcDenseGuard(omni_context *c,common_params *p,bool ctrl=false):owner(c){
        if (!cpm_dense4_begin || !cpm_dense4_end || !cpm_dense4_take || !c->fc_mode ||
                c->use_tts || !c->fc_constrained_decoding || !c->fc_fsm ||
                !(c->fc_greedy || p->sampling.temp<=0.f) || duplex_trace_on(c) ||
                getenv("OMNI_LOGIT_FINGERPRINT")) return;
        const int requested=config();
        if(!requested || llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(c->ctx_llama)))!=N)return;
        for (auto id:c->fc_token_ids) if(id<from || id>=N)return;
        for (auto id:c->fc_control_ids) if(id<from || id>=N)return;
        level=requested;
        cpm_dense4_begin(owner,ctrl ? level : 1);
    }
    ~FcDenseGuard(){ if(level)cpm_dense4_end(); }
    FcDenseGuard(const FcDenseGuard &)=delete;
    void boundary(omni::fc::Sym token,omni::fc::Sym a,omni::fc::Sym b) {
        if(level!=2)return;
        using namespace omni::fc;
        auto predicted=*owner->fc_fsm;
        if(predicted.advance(token,Actor::Model) && predicted.advance(a,Actor::Framework) &&
                predicted.advance(b,Actor::Framework) && !predicted.options().model_has(Sym::Ordinary)){
            cpm_dense4_begin(owner,2);
        }
    }
    static int take(omni_context *c,const float *lg,const omni::fc::StepOptions &options) {
        if(!cpm_dense4_take || !lg)return -1;
        const auto mask=omni::fc::mask_spec(c->fc_token_ids,options);
        unsigned char allowed[tail]={};
        if(mask.allow_ordinary) {
            memset(allowed,1,sizeof(allowed));
            for(int id:mask.banned_protocol_ids)if(id>=from&&id<N)allowed[id-from]=0;
            for(int id:c->fc_control_ids)if(id>=from&&id<N)allowed[id-from]=0;
        }
        for(int id:mask.allowed_ids)if(id>=from&&id<N)allowed[id-from]=1;
        return cpm_dense4_take(c,lg,mask.allow_ordinary,allowed);
    }
};
