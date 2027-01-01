#include "llama.h"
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
    mp.use_extra_bufts=false;
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model)return 2;
    auto cp=llama_context_default_params();
    cp.n_ctx=1024;cp.n_batch=512;cp.n_ubatch=512;
    cp.n_threads=8;cp.n_threads_batch=8;
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx)return 3;
    auto vocab=llama_model_get_vocab(model);
    printf("layers=%d params=%llu\n",llama_model_n_layer(model),(unsigned long long)llama_model_n_params(model));
    std::vector<std::string> prompts={"What is the capital of France? Answer in one word.","请计算 17 + 25 的结果，只输出数字。","请用一句中文介绍太阳系中的地球。"};
    if(argc>2)prompts=std::vector<std::string>(argv+2,argv+argc);
    for(auto &q:prompts) {
        llama_memory_clear(llama_get_memory(ctx),true);
        auto smp=llama_sampler_init_greedy();
        std::string s="<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        std::vector<llama_token> buf(512);
        int n=llama_tokenize(vocab,s.data(),s.size(),buf.data(),buf.size(),true,true);
        if(n<=0)return 4;
        std::string out;
        int used=0;
        for(;used<48;used++) {
            auto batch=llama_batch_get_one(buf.data(),n);
            if(llama_decode(ctx,batch)!=0)return 5;
            llama_token tok=llama_sampler_sample(smp,ctx,-1);
            if(!std::isfinite(llama_get_logits_ith(ctx,-1)[tok]))return 6;
            if(llama_vocab_is_eog(vocab,tok))break;
            char str[2048];
            int nb=llama_token_to_piece(vocab,tok,str,sizeof(str),0,true);
            if(nb<0)return 7;
            out.append(str,nb);
            buf[0]=tok;
            n=1;
        }
        printf("Q: %s\nA: %s\nTokens=%d\n",q.c_str(),out.c_str(),used);
        fflush(stdout);
        llama_sampler_free(smp);
    }
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
