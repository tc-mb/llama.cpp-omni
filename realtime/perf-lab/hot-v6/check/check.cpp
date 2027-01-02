// CPU GGML reference and optional direct validation of hot_v6_launch.
// The CPU-only build has no CUDA symbols or library dependencies.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "gguf.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef WITH_GPU
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#endif
using F=std::vector<float>;
using I=std::vector<int32_t>;
constexpr int K=8, W=2048, H=512, S=16;
constexpr std::array<int,S> ids={17,251,0,84,209,108,3,235,101,1,179,64,23,255,87,191};
using Clock=std::chrono::steady_clock;
static void require(bool ok, const char* reason){ if(!ok)throw std::runtime_error(reason); }
struct Weights {
    ggml_context *ctx;
    ggml_backend_buffer_t buf;
    ggml_tensor *g,*u,*d;
    int layer;
    bool q6;
    Weights(ggml_backend_t cpu,gguf_context* file,ggml_context* meta,std::ifstream &src,int l)
      :layer(l),q6(l==2) {
        ctx=ggml_init({1u<<20,nullptr,true});
        g=ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_K,W,H,S);
        u=ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_K,W,H,S);
        d=ggml_new_tensor_3d(ctx,q6?GGML_TYPE_Q6_K:GGML_TYPE_Q4_K,H,W,S);
        buf=ggml_backend_alloc_ctx_tensors(ctx,cpu);
        require(buf,"weights allocation");
        auto load=[&](ggml_tensor* t, const char* op) {
            std::string name="blk."+std::to_string(layer)+".ffn_"+op+"_exps.weight";
            auto *m=ggml_get_tensor(meta,name.c_str());
            auto id=gguf_find_tensor(file,name.c_str());
            require(id>=0 && m && m->type==t->type && m->ne[0]==t->ne[0] && m->ne[1]==t->ne[1] &&
                    m->ne[2]==256 && m->nb[2]==t->nb[2] && ggml_is_contiguous(t),"tensor layout");
            auto base=gguf_get_data_offset(file)+gguf_get_tensor_offset(file,id);
            ggml_set_name(t,name.c_str());
            for (int i=0;i<S;++i) {
                src.seekg(base+ids[i]*t->nb[2]);
                src.read(static_cast<char*>(t->data)+i*t->nb[2],t->nb[2]);
                require(src.good(),"read error");
            }
        };
        load(g,"gate"); load(u,"up"); load(d,"down");
    }
    ~Weights(){ggml_backend_buffer_free(buf);ggml_free(ctx);}
};
struct Batch {
    int n;
    F x,ref;
    I slots;
    double cpu_us=0;
    Batch(const Weights& w,ggml_backend_t cpu,int ntok):n(ntok),x(n*W),ref(n*K*W),slots(n*K) {
        std::mt19937 gen(1275+n+1000*w.layer);
        std::normal_distribution<float> normal(0.0f,1.0f);
        for(int i=0;i<n;++i) {
            int list[S];std::iota(list,list+S,0);std::shuffle(list,list+S,gen);
            std::copy_n(list,K,&slots[i*K]);
            for(int j=0;j<W;++j)x[i*W+j]=(i%23==7)?0.0f:normal(gen)*(0.25f+0.375f*((5*i+2)%6));
        }
        auto *ctx=ggml_init({1u<<20,nullptr,true});
        auto *a=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,W,1,n);
        auto *idx=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,K,n);
        auto *gate=ggml_mul_mat_id(ctx,w.g,a,idx);
        auto *up=ggml_mul_mat_id(ctx,w.u,a,idx);
        auto *act=ggml_swiglu_split(ctx,gate,up);
        auto *out=ggml_mul_mat_id(ctx,w.d,act,idx);
        auto *graph=ggml_new_graph_custom(ctx,32,false);
        ggml_build_forward_expand(graph,out);
        require(ggml_nelements(out)==(int)ref.size() && ggml_is_contiguous(out),"reference layout");
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,cpu);
        require(buf,"reference allocation");
        ggml_backend_tensor_set(a,x.data(),0,x.size()*sizeof(float));
        ggml_backend_tensor_set(idx,slots.data(),0,slots.size()*sizeof(int32_t));
        for(int r=0;r<2;++r) {
            ggml_backend_tensor_memset(out,0xff,0,ggml_nbytes(out));
            auto start=Clock::now();
            require(ggml_backend_graph_compute(cpu,graph)==GGML_STATUS_SUCCESS,"CPU reference");
            cpu_us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
            if(r==0)ggml_backend_tensor_get(out,ref.data(),0,ggml_nbytes(out));
            else require(memcmp(ref.data(),out->data,ggml_nbytes(out))==0,"CPU not reproducible");
        }
        double energy=0;
        for(size_t j=0;j<ref.size();++j){
            require(std::isfinite(ref[j]),"nonfinite CPU output");
            if(j/(K*W)%23==7) require(ref[j]==0.0f,"nonzero output on zero input");
            energy+=ref[j]*ref[j];
        }
        require(energy>0,"empty reference");
        ggml_backend_buffer_free(buf);ggml_free(ctx);
    }
    I select(int mode) const {
        I picks;
        for(int i=0;i<n*K;++i){
            if(mode==0 && i/K%4!=1 && (7*i+3*(i/K))%11<5) picks.push_back(i);
            if(mode==1) picks.push_back(i);
        }
        if(mode==2)picks.push_back((n-1-((n-1)%23==7))*K+3);
        std::mt19937 gen(354+n*3+mode);
        std::shuffle(picks.begin(),picks.end(),gen);
        return picks;
    }
};
#ifdef WITH_GPU
static void cu(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
struct Dev {
    void *p=nullptr;
    size_t bytes;
    explicit Dev(size_t n,const void* source=nullptr):bytes(n) {
        cu(cudaMalloc(&p,n)); if(source)cu(cudaMemcpy(p,source,n,cudaMemcpyHostToDevice));
    }
    explicit Dev(ggml_tensor* t):Dev(ggml_nbytes(t),t->data){}
    ~Dev(){cudaFree(p);}
};
using Launch=int(*)(void*,const void*,const void*,const void*,int,const float*,const int*,int,int,void*,float*);
struct DeviceTest {
    Launch launch;
    const Weights& w;
    Dev g,u,d,scratch;
    cudaStream_t s;
    cudaEvent_t start,stop;
    DeviceTest(Launch f,const Weights& weights):launch(f),w(weights),g(w.g),u(w.u),d(w.d),scratch(16u<<20) {
        cu(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
        cu(cudaEventCreate(&start));cu(cudaEventCreate(&stop));
    }
    ~DeviceTest(){cudaEventDestroy(start);cudaEventDestroy(stop);cudaStreamDestroy(s);}
    void test(const Batch &b,const I &picks,int mode,int reps) {
        int count=picks.size();
        require(count>0 && count<=b.n*K,"pair count");
        I pairs; F ref;
        for(int a:picks){
            pairs.push_back(a/K);pairs.push_back(b.slots[a]);
            ref.insert(ref.end(),b.ref.begin()+a*W,b.ref.begin()+(a+1)*W);
        }
        Dev x(b.x.size()*4,b.x.data()), pp(pairs.size()*4,pairs.data()), out(ref.size()*4);
        auto call=[&](){
            int rc=launch(s,g.p,u.p,d.p,w.q6,(float*)x.p,(int*)pp.p,count,b.n,scratch.p,(float*)out.p);
            if(rc)throw std::runtime_error("hot_v6_launch rc="+std::to_string(rc));
        };
        F got(ref.size()),repeat(ref.size());
        for(int t=0;t<2;t++){
            cu(cudaMemsetAsync(out.p,0xff,out.bytes,s));
            cu(cudaMemsetAsync(scratch.p,t?0:0xff,scratch.bytes,s));
            call();
            cu(cudaStreamSynchronize(s));
            cu(cudaMemcpy(t?repeat.data():got.data(),out.p,out.bytes,cudaMemcpyDeviceToHost));
        }
        require(!memcmp(got.data(),repeat.data(),out.bytes),"GPU changed across scratch fills");
        double ss=0,aa=0,yy=0,ay=0,max_abs=0,worst=0,mincos=1;
        long unequal=0;
        for(int i=0;i<count;++i){
            double a2=0,y2=0,d2=0,xy=0;
            for(int j=0;j<W;j++){
                double a=ref[i*W+j],y=got[i*W+j];
                require(std::isfinite(y),"nonfinite GPU output");
                double e=y-a;max_abs=std::max(max_abs,std::abs(e));unequal+=e!=0;
                d2+=e*e;a2+=a*a;y2+=y*y;xy+=a*y;
            }
            if(!a2)require(!y2,"nonzero GPU output on zero input");
            else {
                require(y2>0,"missing GPU output");
                mincos=std::min(mincos,xy/std::sqrt(a2*y2));
                worst=std::max(worst,std::sqrt(d2/a2));
            }
            ss+=d2;aa+=a2;yy+=y2;ay+=xy;
        }
        require(aa>0 && yy>0,"degenerate output");
        for(int i=0;i<3;++i)call();
        cu(cudaEventRecord(start,s));
        for(int i=0;i<reps;++i)call();
        cu(cudaEventRecord(stop,s));cu(cudaEventSynchronize(stop));
        float ms=0;cu(cudaEventElapsedTime(&ms,start,stop));
        printf("%d,Q%d_K,%d,%s,%d,%zu,%ld,%.9g,%.9g,%.9g,%.9g,%.9g,%.2f,%.2f\n",w.layer,
            w.q6?6:4,b.n,mode==0?"sparse":mode==1?"all8":"one",count,ref.size(),unequal,max_abs,
            std::sqrt(ss/aa),worst,ay/std::sqrt(aa*yy),mincos,b.cpu_us,1000.0*ms/reps);
        fflush(stdout);
        // Gross inconsistency guard only. Smaller drift is visible in all reported errors.
        require(mincos>=0.98 && worst<=0.15,"major numerical mismatch");
    }
};
#endif
int main(int argc,char** argv) try {
#ifdef WITH_GPU
    require(argc==4,"usage: check_gpu model.gguf libhot_v6.so repetitions");
    void *lib=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);
    if(!lib)throw std::runtime_error(dlerror());
    auto launch=reinterpret_cast<Launch>(dlsym(lib,"hot_v6_launch"));
    require(launch,"missing hot_v6_launch symbol");
    int reps=atoi(argv[3]);require(reps>0 && reps<=1000,"repetitions out of range");
    puts("layer,down,tokens,selection,pairs,values,unequal,max_abs,rel_l2,worst_row_rel_l2,cosine,min_row_cosine,cpu_all8_us,gpu_selected_us");
#else
    require(argc==2,"usage: check_cpu model.gguf");
    puts("layer,down,tokens,sparse_pairs,all_pairs,cpu_all8_us,finite,repeatable");
#endif
    setenv("GGML_CPU_MINICPM_VNNI","1",1);
    ggml_context *meta=nullptr;
    auto *file=gguf_init_from_file(argv[1],{true,&meta});
    require(file && meta,"model metadata");
    std::ifstream src(argv[1],std::ios::binary);
    auto cpu=ggml_backend_cpu_init();
    require(cpu,"CPU backend");ggml_backend_cpu_set_n_threads(cpu,10);
    for(int layer:{18,2}){
        Weights weights(cpu,file,meta,src,layer);
#ifdef WITH_GPU
        DeviceTest gpu(launch,weights);
#endif
        for(int nt:{1,3,84,100,128}){
            Batch b(weights,cpu,nt);
#ifdef WITH_GPU
            for(int mode:{2,0,1})gpu.test(b,b.select(mode),mode,reps);
#else
            printf("%d,Q%d_K,%d,%zu,%zu,%.2f,1,1\n",layer,weights.q6?6:4,nt,b.select(0).size(),b.select(1).size(),b.cpu_us);
#endif
        }
    }
    ggml_backend_free(cpu);gguf_free(file);ggml_free(meta);
    return 0;
} catch(const std::exception& e){fprintf(stderr,"check: %s\n",e.what());return 1;}
