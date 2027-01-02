#include "llama.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include <string>
#include <cstdlib>
int main(int argc, char **argv) {
    if(argc<2)return 1;
    ggml_backend_load_all();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=std::getenv("PRUNE_GPU")?std::atoi(std::getenv("PRUNE_GPU")):0;
    mp.use_mmap=true;mp.use_extra_bufts=true;
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model)return 2;
    auto cp=llama_context_default_params();
    cp.n_ctx=32768;cp.n_batch=512;cp.n_ubatch=512;
    cp.n_threads=cp.n_threads_batch=std::atoi(argv[2]);
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx)return 3;

    auto step=[&](int count) {
        std::vector<llama_token> tokens(count, 1234);
        for(int i=0;i<count;i++)tokens[i]=1000+i%500;
        auto begin=std::chrono::steady_clock::now();
        if(llama_decode(ctx,llama_batch_get_one(tokens.data(),count))) std::exit(3);
        llama_synchronize(ctx);
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    };
    double system=0;
    for(int i=0;i<10;i++)system+=step(512);
    system+=step(179);
    printf("system5299=%.2fms\n",system);
    fflush(stdout);
    step(84);
    for(int i=0;i<3;i++)step(1);
    for(int i=0;i<3;i++){
        double pp=step(84);
        double tg=0;
        for(int j=0;j<6;j++)tg+=step(1);
        printf("ngl=%d threads=%s pp84=%.1fms tg6=%.1fms tg=%.2ft/s total=%.1fms\n",mp.n_gpu_layers,argv[2],pp,tg,6000./tg,pp+tg);
        fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
}
