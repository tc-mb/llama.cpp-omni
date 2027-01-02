#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <stdexcept>
#include <vector>
static constexpr int modes=9;
static int (*toggle)(int);
static void check(bool ok,const char *why) {if(!ok) throw std::runtime_error(why);}
static double median(std::vector<double> v){
    std::sort(v.begin(),v.end());
    return (v[v.size()/2]+v[(v.size()-1)/2])*0.5;
}
static int test(ggml_backend_t dev,int t,int sq,int sv,bool timed){
    auto ctx=ggml_init({2*1024*1024,nullptr,true});
    auto graph=ggml_new_graph_custom(ctx,128,false);
    auto q0=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,sq,t);
    auto k0=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,sq,t);
    auto v0=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,sv,t);
    auto q=ggml_view_3d(ctx,q0,128,16,t,512,sq*4,0);
    auto k=ggml_view_3d(ctx,k0,128,16,t,512,sq*4,0);
    auto v=ggml_view_3d(ctx,v0,128,32,t,512,sv*4,(sv-4096)*4);
    auto g=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,1,32,t);
    auto b=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,1,32,t);
    auto s=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,524288,1,1);
    auto out=ggml_gated_delta_net(ctx,q,k,v,g,b,s);
    ggml_build_forward_expand(graph,out);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,dev);
    check(buf,"alloc");
    std::mt19937 rng(158850+t+sv+sq);
    for(auto *x:{q0,k0,v0,g,b,s}){
        std::uniform_real_distribution<float> dist(x==b?0.f:x==g?-0.15f:x==q0||x==k0?-0.153f:-1.f,
                                                   x==g?0.f:x==q0||x==k0?0.153f:1.f);
        std::vector<float> a(ggml_nelements(x));
        for(float &z:a)z=dist(rng);
        ggml_backend_tensor_set(x,a.data(),0,ggml_nbytes(x));
    }
    auto run=[&](int count){
        for(int j=0;j<count;j++)check(ggml_backend_graph_compute_async(dev,graph)==GGML_STATUS_SUCCESS,"graph");
        ggml_backend_synchronize(dev);
    };
    int n=ggml_nelements(out);
    std::vector<float> base(n),actual(n);
    int no[modes]={},ns[modes]={},errors=0;
    bool optimized=t>=8&&t<=512;
    for(int m=0;m<modes;m++){
        toggle(m);
        ggml_backend_tensor_memset(out,0xff,0,ggml_nbytes(out));
        run(4);
        int seen=toggle(0);
        if(seen!=(optimized?m:0)){
            fprintf(stderr,"dispatch T=%d m=%d actual=%d\n",t,m,seen);
            ++errors;
        }
        ggml_backend_tensor_get(out,actual.data(),0,ggml_nbytes(out));
        if(!m)base=actual;
        for(int j=0;j<n;j++){
            check(std::isfinite(actual[j]),"nonfinite output");
            if(memcmp(&base[j],&actual[j],4))++(j<t*4096?no[m]:ns[m]);
        }
        if(ns[m]||no[m])++errors;
    }
    std::vector<double> timings[modes];
    if(timed){
        using Clock=std::chrono::steady_clock;
        const int reps=8;
        for(int r=0;r<14;r++)for(int j=0;j<modes;j++){
            // Cyclic permutation, reverse every other round.
            int m=(r+((r&1)?modes-1-j:j))%modes;
            toggle(m);
            run(1);
            auto start=Clock::now();
            run(reps);
            double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/reps;
            if(r>=4)timings[m].push_back(us);
        }
    }
    for(int m=1;m<modes;m++){
        double u0=timed?median(timings[0]):0,u1=timed?median(timings[m]):0;
        printf("%d,%d,%d,%d,%d,%d,%d,%d,%.2f,%.2f,%.3f\n",t,sq,sv,m,t*4096,524288,no[m],ns[m],
               u0,u1,timed?u0/u1:0);
    }
    fflush(stdout);
    ggml_backend_buffer_free(buf);ggml_free(ctx);
    return errors;
}
int main() try {
    setenv("OMNI_GPU5","check",1);
    toggle=(int(*)(int))dlsym(RTLD_DEFAULT,"gpu5_check");
    check(toggle,"missing gpu5 overlay");
    auto dev=ggml_backend_cuda_init(0);
    check(dev,"cuda");
    puts("T,sq,sv,path,outputs,state,diff_output,diff_state,base_us,gpu5_us,speedup");
    int errors=0;
    for(int t:{1,7,8,31,81,84,100,128,512})
        errors+=test(dev,t,2048,8192,t==81||t==84||t==100);
    errors+=test(dev,81,8192,8192,true);
    errors+=test(dev,84,2048,4096,true);
    ggml_backend_free(dev);
    check(!errors,"validation failed");
    return 0;
} catch(const std::exception &e){fprintf(stderr,"%s\n",e.what());return 1;}
