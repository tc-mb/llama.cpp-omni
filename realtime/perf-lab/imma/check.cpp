#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using Clock=std::chrono::steady_clock;
static void require(bool ok,const char* why) {if(!ok) throw std::runtime_error(why);}
static int (*reset_dp)(), (*reset_mma)();
static void test(ggml_backend_t dev,ggml_tensor *w,ggml_tensor *up,int n,int active,int reps) {
    // Twelve independent sets of expert IDs to avoid continually hitting the same L2 rows.
    const int sets=n<=8?12:3;
    ggml_context *ctx=ggml_init({2*1024*1024,nullptr,true});
    auto *x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,w->ne[0],up?1:8,n);
    auto *idx=ggml_new_tensor_3d(ctx,GGML_TYPE_I32,8,n,sets);
    auto *ids=ggml_view_2d(ctx,idx,8,n,idx->nb[1],0);
    auto *graph=ggml_new_graph_custom(ctx,64,false);
    auto *y=ggml_mul_mat_id(ctx,up?up:w,x,ids);
    if(up) {
        auto *gate=ggml_mul_mat_id(ctx,w,x,ids);
        y=ggml_swiglu_split(ctx,gate,y);
    }
    ggml_build_forward_expand(graph,y);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,dev);
    require(buf,"tensor allocation");
    std::mt19937 rng(109+n);
    std::normal_distribution<float> norm;
    std::vector<float> in(ggml_nelements(x));
    for(float &f:in) f=norm(rng);
    ggml_backend_tensor_set(x,in.data(),0,ggml_nbytes(x));
    std::vector<int> pool(w->ne[2]),route(sets*n*8);
    std::iota(pool.begin(),pool.end(),0);
    for(int s=0;s<sets;++s){
        std::shuffle(pool.begin(),pool.end(),rng);
        for(int t=0;t<n;++t){
            std::shuffle(pool.begin(),pool.begin()+active,rng);
            std::copy_n(pool.begin(),8,route.begin()+8*(t+s*n));
        }
    }
    ggml_backend_tensor_set(idx,route.data(),0,ggml_nbytes(idx));
    auto once=[&](int s){
        ids->data=(char*)idx->data+idx->nb[2]*s;
        require(ggml_backend_graph_compute_async(dev,graph)==GGML_STATUS_SUCCESS,"dispatch");
    };
    auto run=[&](int mode,bool validate){
        setenv("CPM_IMMA_TEST",mode?"1":"0",1);
        setenv("GGML_CUDA_MINICPM_MMQ",mode==1?"8":"16",1);
        reset_dp();reset_mma();
        auto a=Clock::now();
        for(int s=0;s<sets;++s) once(s);
        ggml_backend_synchronize(dev);
        double us=std::chrono::duration<double,std::micro>(Clock::now()-a).count()/sets;
        int dp=reset_dp(),mma=reset_mma();
        if(validate) {
            int expect_mma=(mode||n>8)?sets*(up?2:1):0;
            int expect_dp=expect_mma?0:(up?(n==1?8:1):(n==1?32:0));
            if(dp!=expect_dp || mma!=expect_mma){
                fprintf(stderr,"n=%d dp=%d/%d mma=%d/%d\n",n,dp,expect_dp,mma,expect_mma);
                throw std::runtime_error("missing dispatch");
            }
        }
        return us;
    };
    int modes=n<=8?3:2;
    std::vector<float> ref(ggml_nelements(y)),got(ref.size());
    std::array<double,3> maxabs{},rel{};
    std::array<size_t,3> diff{};
    std::vector<std::vector<double>> times(modes);
    for(int mode=0;mode<modes;++mode){
        run(mode,true);
        double norm2=0,err2=0;
        for(int s=0;s<sets;++s){
            setenv("CPM_IMMA_TEST","0",1);setenv("GGML_CUDA_MINICPM_MMQ","16",1);
            once(s); ggml_backend_synchronize(dev);
            ggml_backend_tensor_get(y,ref.data(),0,ggml_nbytes(y));
            setenv("CPM_IMMA_TEST",mode?"1":"0",1);
            setenv("GGML_CUDA_MINICPM_MMQ",mode==1?"8":"16",1);
            ggml_backend_tensor_memset(y,0xff,0,ggml_nbytes(y));
            once(s);ggml_backend_synchronize(dev);
            ggml_backend_tensor_get(y,got.data(),0,ggml_nbytes(y));
            for(size_t i=0;i<got.size();++i){
                double d=std::abs(double(got[i])-ref[i]);
                require(std::isfinite(d),"incomplete output");
                diff[mode]+=(d!=0);
                maxabs[mode]=std::max(maxabs[mode],d);
                err2+=d*d;norm2+=double(ref[i])*ref[i];
            }
        }
        rel[mode]=std::sqrt(err2/std::max(1e-20,norm2));
    }
    for(int r=0;r<reps+3;++r) for(int i=0;i<modes;++i){
        int mode=(r+i)%modes;
        auto us=run(mode,false);
        if(r>=3) times[mode].push_back(us);
    }
    for(int m=0;m<modes;++m) {
        std::sort(times[m].begin(),times[m].end());
        printf("%s,%s,%d,%d,%s,%zu,%zu,%.9g,%.9g,%.3f,%.3f\n",w->name,ggml_type_name(w->type),n,active,
          m==0?(n<=8?"v2":"v2_mma16"):(m==1?"mma8":"mma16"),ref.size()*sets,diff[m],maxabs[m],rel[m],
          times[m][reps/2],times[m][reps*9/10]);
        fflush(stdout);
    }
    ggml_backend_buffer_free(buf);ggml_free(ctx);
}

int main(int argc,char**argv) try {
    require(argc==2,"usage: test model.gguf");
    setenv("GGML_CUDA_DISABLE_GRAPHS","1",1);
    setenv("GGML_CUDA_MINICPM_CUTLASS","109",1);
    reset_dp=(int(*)())dlsym(RTLD_DEFAULT,"cpm_test_reset");
    reset_mma=(int(*)())dlsym(RTLD_DEFAULT,"cpm_mma_count");
    require(reset_dp&&reset_mma,"private benchmark overlay missing");
    ggml_context *meta=nullptr;
    auto *g=gguf_init_from_file(argv[1],{true,&meta});
    require(g&&meta,"GGUF");
    std::ifstream file(argv[1],std::ios::binary);
    auto dev=ggml_backend_cuda_init(0);
    require(dev,"CUDA");
    puts("tensor,type,tokens,expert_pool,mode,values,changed,max_abs,rel_l2,median_us,p90_us");
    for(auto name:{"blk.5.ffn_gate_exps.weight","blk.5.ffn_down_exps.weight","blk.0.ffn_down_exps.weight"}){
        auto *ctx=ggml_init({1024*1024,nullptr,true});
        auto *t=ggml_get_tensor(meta,name);
        require(t&&t->ne[2]>=128,"weights");
        auto *w=ggml_dup_tensor(ctx,t);
        ggml_set_name(w,name);
        auto *up=w->ne[0]==2048?ggml_dup_tensor(ctx,t):nullptr;
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,dev);
        require(buf,"GPU allocation");
        ggml_backend_buffer_set_usage(buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto read=[&](ggml_tensor *v,const char *key) {
            auto id=gguf_find_tensor(g,key);
            size_t bytes=ggml_nbytes(v);
            require(id>=0&&gguf_get_tensor_size(g,id)==bytes,"size");
            file.seekg(gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id));
            std::vector<char> tmp(bytes);
            file.read(tmp.data(),bytes);require(bool(file),"read");
            ggml_backend_tensor_set(v,tmp.data(),0,bytes);
        };
        read(w,name);
        if(up)read(up,"blk.5.ffn_up_exps.weight");
        for(int n:{1,3,8,81}) {
            test(dev,w,up,n,w->ne[2],21);
            if(n>=3) test(dev,w,up,n,8,21);
            if(n==81)test(dev,w,up,n,100,21);
        }
        ggml_backend_buffer_free(buf);ggml_free(ctx);
    }
    ggml_backend_free(dev);gguf_free(g);ggml_free(meta);
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());return 1;
}
