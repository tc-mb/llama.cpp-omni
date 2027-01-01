// Warm both CUDA graphs and the CPU pool. Each group reuses a sequence of
// external tokens with a cleared state. Validate the whole last-position vector.
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "api.h"
#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <chrono>
static void check(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
int main(int argc,char **argv)try {
    check(argc==2,"GGUF");
    llama_backend_init();
    auto mp=llama_model_default_params();
    llama_model_tensor_buft_override cpu[]={
        {R"(^blk\.([0-9]|1[0-9]|2[0-8])\.ffn_(up|down|gate|gate_up)_(ch|)exps)",ggml_backend_cpu_buffer_type()},{nullptr,nullptr}};
    mp.tensor_buft_overrides=cpu;mp.n_gpu_layers=41;mp.use_mmap=true;
    auto m=llama_model_load_from_file(argv[1],mp);check(m,"model");
    const int V=llama_vocab_n_tokens(llama_model_get_vocab(m));
    check(V==248168,"vocab");
    hot_v6_model(m,1);
    auto cp=llama_context_default_params();
    cp.n_ctx=32768;cp.n_batch=1024;cp.n_ubatch=512;cp.n_seq_max=1;
    cp.n_threads=12;cp.n_threads_batch=12;cp.op_offload=false;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *ctx=llama_init_from_model(m,cp);check(ctx,"context");
    using C=std::chrono::steady_clock;
    constexpr int steps=11;
    std::vector<float> ref(V*steps);
    std::vector<llama_token> in(128);
    int order[][4]={{12,10,6,8},{10,8,12,6},{8,6,10,12},{6,12,8,10}};
    puts("group,slot,threads,pf_ms,control_ms,one_ms,total_ms");
    for(int g=0;g<=16;g++)for(int q=0;q<4;q++){
        if(g||q)llama_memory_clear(llama_get_memory(ctx),true);
        int nth=order[g%4][q];
        llama_set_n_threads(ctx,nth,nth);
        double data[steps]={},total=0;
        hot_v6_phase(1);
        for(int i=0;i<steps;i++){
            if(i==1)hot_v6_phase(2);
            int n=i==0?84:i==1?3:1;
            for(int j=0;j<n;j++)in[j]=320+((g+1)*11113+173*i+323*j)%190000;
            auto batch=llama_batch_get_one(in.data(),n);
            auto tic=C::now();
            check(llama_decode(ctx,batch)==0,"decode");
            auto *v=llama_get_logits_ith(ctx,-1);check(v,"logits");
            data[i]=std::chrono::duration<double,std::milli>(C::now()-tic).count();total+=data[i];
            check(std::all_of(v,v+V,[](float z){return std::isfinite(z);}),"nonfinite");
            if(!q)std::copy_n(v,V,ref.data()+V*i);
            else check(!memcmp(ref.data()+V*i,v,V*4),"thread-count parity");
        }
        hot_v6_phase(3);
        printf("%d,%d,%d,%.3f,%.3f,%.4f,%.3f\n",g,q,nth,data[0],data[1],(total-data[0]-data[1])/(steps-2),total);
        fflush(stdout);
    }
    llama_free(ctx);hot_v6_model(m,0);llama_model_free(m);llama_backend_free();
    return 0;
}catch(const std::exception &e){fprintf(stderr,"tune: %s\n",e.what());return 1;}
