// Single GPU, one state slot per layer. Compare graph replays at identical FP32 inputs.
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
#include <random>
#include <vector>

constexpr int D = 128, H = 32, L = 30, OUT = D*H, STATE = D*D*H;
using Tensor = ggml_tensor *;
using Vec = std::vector<float>;
static void check(bool ok, const char *what) {
    if (!ok) { std::fprintf(stderr,"FAIL %s\n",what); std::exit(2); }
}

struct Test {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    ggml_context *ctx = ggml_init({8u<<20, nullptr, true});
    ggml_cgraph *graph = ggml_new_graph_custom(ctx, 1024, false);
    ggml_cgraph *clear = ggml_new_graph_custom(ctx, 256, false);
    ggml_backend_buffer_t buf;
    Tensor state[L], result[L], args[5];
    explicit Test(bool direct) {
        check(backend && ctx,"backend/context");
        auto fp = [&](int n, int m) {return ggml_new_tensor_2d(ctx,GGML_TYPE_F32,n,m);};
        auto idx = ggml_new_tensor_1d(ctx,GGML_TYPE_I32,1);
        args[0]=fp(D,16); args[1]=fp(D,16); args[2]=fp(D,H);
        args[3]=fp(1,H); args[4]=fp(1,H);
        for(int l=0;l<L;l++){
            auto s=state[l]=fp(STATE,1);
            ggml_build_forward_expand(clear,ggml_scale_inplace(ctx,s,0.0f));
            auto rows=ggml_reshape_2d(ctx,s,STATE,1);
            auto main=direct ? rows : ggml_get_rows(ctx,rows,idx);
            auto pred=ggml_reshape_4d(ctx,main,D,D,H,1);
            auto data=ggml_reshape_3d(ctx,pred,STATE,1,1);
            auto z=result[l]=ggml_gated_delta_net(ctx,args[0],args[1],args[2],args[3],args[4],data);
            auto last=ggml_view_4d(ctx,z,D,D,H,1,4*D,4*D*D,4*STATE,4*OUT);
            auto dst=ggml_view_2d(ctx,s,STATE,1,4*STATE,0);
            ggml_build_forward_expand(graph,ggml_cpy(ctx,last,dst));
        }
        buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
        check(buf,"GPU allocation");
        int32_t zero=0;
        ggml_backend_tensor_set(idx,&zero,0,sizeof zero);
        std::printf("direct=%d nodes=%d MiB=%.2f\n",int(direct),ggml_graph_n_nodes(graph),
                    double(ggml_backend_buffer_get_size(buf))/1048576);
    }
    ~Test(){ggml_backend_buffer_free(buf);ggml_free(ctx);ggml_backend_free(backend);}
    void set_inputs(int token) {
        std::mt19937 rng(5000+token);
        for(int j=0;j<5;j++) {
            Vec x(ggml_nelements(args[j]));
            for(float &v:x){
                float u=std::uniform_real_distribution<float>(-1,1)(rng);
                v=j<2?u*0.1f:j==2?u:j==3?-0.12f+0.08f*u:0.48f+0.3f*u;
            }
            ggml_backend_tensor_set(args[j],x.data(),0,x.size()*4);
        }
    }
    void init_state() {
        std::mt19937 rng(13);
        Vec data(STATE);
        for(auto s:state) {
            for(float &v:data)v=std::uniform_real_distribution<float>(-0.1f,0.1f)(rng);
            ggml_backend_tensor_set(s,data.data(),0,4*STATE);
        }
    }
    void reset() {
        check(ggml_backend_graph_compute(backend,clear)==GGML_STATUS_SUCCESS,"reset");
        Vec x(STATE);
        for(auto s:state){
            ggml_backend_tensor_get(s,x.data(),0,4*STATE);
            check(std::all_of(x.begin(),x.end(),[](float v){return v==0;}),"nonzero after reset");
        }
    }
    double run(int n) {
        using clock=std::chrono::steady_clock;
        ggml_backend_synchronize(backend);
        auto start=clock::now();
        for(int i=0;i<n;i++)
            check(ggml_backend_graph_compute_async(backend,graph)==GGML_STATUS_SUCCESS,"graph compute");
        ggml_backend_synchronize(backend);
        return std::chrono::duration<double,std::micro>(clock::now()-start).count()/n;
    }
};
static void compare(const Test &a,const Test &b,int step){
    Vec x(STATE+OUT),y(STATE+OUT),w(STATE);
    for(int l=0;l<L;l++){
        ggml_backend_tensor_get(a.result[l],x.data(),0,4*x.size());
        ggml_backend_tensor_get(b.result[l],y.data(),0,4*y.size());
        if(std::memcmp(x.data(),y.data(),4*x.size())) {
            std::fprintf(stderr,"step %d layer %d\n",step,l);
            check(false,"GDN output or returned state mismatch");
        }
        check(std::all_of(x.begin(),x.end(),[](float v){return std::isfinite(v);}),"non-finite");
        check(std::any_of(x.begin(),x.begin()+OUT,[](float v){return v!=0;}),"zero output");
        for(auto s:{a.state[l],b.state[l]}){
            ggml_backend_tensor_get(s,w.data(),0,4*STATE);
            check(std::memcmp(x.data()+OUT,w.data(),4*STATE)==0,"copy-back mismatch");
        }
    }
}
static double median(std::vector<double> x){
    std::sort(x.begin(),x.end()); return (x[(x.size()-1)/2]+x[x.size()/2])/2;
}
int main(){
    Test a(false),b(true);
    a.init_state();b.init_state();
    constexpr int tokens=12;
    for(int t=0;t<tokens;t++){
        if(t==6){a.reset();b.reset();}
        a.set_inputs(t);b.set_inputs(t);
        a.run(1);b.run(1);compare(a,b,t);
    }
    std::printf("exact FP32 %d steps, reset at 6, %d output / %d state values per step\n",
                tokens,L*OUT,L*STATE);
    a.run(12);b.run(12);
    std::vector<double> original,view,diff;
    constexpr int repeats=32;
    for(int i=0;i<9;i++){
        double a1=a.run(repeats), b1=b.run(repeats), b2=b.run(repeats), a2=a.run(repeats);
        double x=(a1+a2)/2,y=(b1+b2)/2;
        original.push_back(x);view.push_back(y);diff.push_back(x-y);
        std::printf("ABBA %d gather_us=%.3f direct_us=%.3f diff_us=%.3f\n",i,x,y,x-y);
    }
    compare(a,b,tokens+12+repeats*18);
    std::printf("PASS median 30 layers gather_us=%.3f direct_us=%.3f paired_diff_us=%.3f\n",
                median(original),median(view),median(diff));
}
