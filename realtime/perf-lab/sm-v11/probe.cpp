// Reduced GPU-residency verification of the complete 40-layer model.
// A fixed sequence exercises real learned routing, 2 contexts separated by clear.
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "api.h"
#include <algorithm>
#include <stdexcept>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <vector>
#include <chrono>
static void check(bool ok, const char* msg){ if(!ok)throw std::runtime_error(msg); }
int main(int argc,char **argv)try{
    check(argc==3,"GGUF output");
    llama_backend_init();
    auto mp=llama_model_default_params();
    llama_model_tensor_buft_override cpu[]={
        {R"(\.ffn_(up|down|gate|gate_up)_(ch|)exps)",ggml_backend_cpu_buffer_type()},{nullptr,nullptr}};
    mp.tensor_buft_overrides=cpu;
    mp.n_gpu_layers=41;
    mp.use_mmap=true;
    auto *m=llama_model_load_from_file(argv[1],mp);
    check(m,"model");
    const int V=llama_vocab_n_tokens(llama_model_get_vocab(m));
    check(V==248168,"vocab");
    hot_v6_model(m,1);
    auto cp=llama_context_default_params();
    cp.n_ctx=512;cp.n_batch=128;cp.n_ubatch=128;cp.n_seq_max=1;
    cp.n_threads=10;cp.n_threads_batch=10;cp.op_offload=false;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *ctx=llama_init_from_model(m,cp);check(ctx,"context");
    auto *out=fopen(argv[2],"wb");check(out,"logits");
    int step=0;
    std::vector<llama_token> inputs(128);
    const int seqs=std::getenv("SM11_TIME")?8:2;
    for(int seq=0;seq<seqs;seq++){
        if(seq)llama_memory_clear(llama_get_memory(ctx),true);
        for(int frame=0;frame<2;frame++){
            hot_v6_phase(1);
            for(int i=0;i<=10;i++){
                const int n=(i?1:84);
                if(i==1)hot_v6_phase(2);
                for(int t=0;t<n;t++)inputs[t]=127+((step+1)*7351+t*503)%190000;
                auto batch=llama_batch_get_one(inputs.data(),n);
                using C=std::chrono::steady_clock;
                auto start=C::now();
                check(llama_decode(ctx,batch)==0,"decode");
                auto *v=llama_get_logits_ith(ctx,-1);check(v,"logits");
                auto ms=std::chrono::duration<double,std::milli>(C::now()-start).count();
                check(std::all_of(v,v+V,[](float x){return std::isfinite(x);}),"nonfinite");
                check(fwrite(v,4,V,out)==(size_t)V,"write");
                printf("%d,%d,%d,%d,%.3f,%ld\n",seq,frame,step++,n,ms,long(std::max_element(v,v+V)-v));
                fflush(stdout);
            }
            hot_v6_phase(3);
        }
    }
    check(!fclose(out),"close");
    llama_free(ctx);hot_v6_model(m,0);llama_model_free(m);llama_backend_free();
    return 0;
}catch(const std::exception &e){fprintf(stderr,"probe: %s\n",e.what());return 1;}
