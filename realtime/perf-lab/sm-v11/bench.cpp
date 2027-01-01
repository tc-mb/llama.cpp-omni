#include "weights.hpp"
#include <algorithm>
extern "C" int sm11_launch(void*,const void*,const void*,const void*,int,const float*,const int*,int,int,void*,float*,int,int);
struct Layout{ I order,tuples; int packed=0; };
static Layout layout(const Batch& b,const I& picks,bool group) {
    Layout l;
    if(!group)l.order=picks;
    else{
        int pending[S]; std::fill_n(pending,S,-1);
        l.order.reserve(picks.size());
        for(int a:picks){
            int &prev=pending[b.slots[a]];
            if(prev<0)prev=a;
            else { l.order.push_back(prev);l.order.push_back(a);prev=-1; }
        }
        l.packed=int(l.order.size()/2);
        for(int x:pending)if(x>=0)l.order.push_back(x);
    }
    l.tuples.reserve(2*l.order.size());
    for(int a:l.order){ l.tuples.push_back(a/K);l.tuples.push_back(b.slots[a]); }
    return l;
}
static void bench(Launch baseline,const Weights& wt,const Batch& b,int replica) {
    auto picks=b.select(0);
    std::sort(picks.begin(),picks.end());
    int n=picks.size();
    auto raw=layout(b,picks,false),pair=layout(b,picks,true);
    double reorder=0;
    for(int j=0;j<120;j++){
        auto t=Clock::now();
        auto test=layout(b,picks,true);
        reorder+=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
        require(test.order==pair.order,"reorder");
    }
    Dev g(wt.g),u(wt.u),d(wt.d),x(b.x.size()*4,b.x.data()),pp(n*8,raw.tuples.data()),qq(n*8,pair.tuples.data()),
        scratch(16<<20),out(n*W*4);
    cudaStream_t s;
    cudaEvent_t a,z;
    cu(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));cu(cudaEventCreate(&a));cu(cudaEventCreate(&z));
    constexpr int M=5;
    auto call=[&](int m){
        auto *p=(int*)(m?qq.p:pp.p);
        auto *in=(float*)x.p,*result=(float*)out.p;
        if(m<2)cu(cudaError_t(baseline(s,g.p,u.p,d.p,wt.q6,in,p,n,b.n,scratch.p,result)));
        else cu(cudaError_t(sm11_launch(s,g.p,u.p,d.p,wt.q6,in,p,n,b.n,scratch.p,result,pair.packed,m-1)));
    };
    std::vector<double> samples[M];
    F host(n*W);
    for(int m=0;m<M;++m){
        cu(cudaMemsetAsync(out.p,255,out.bytes,s));
        call(m);
        cu(cudaStreamSynchronize(s));
        cu(cudaMemcpy(host.data(),out.p,out.bytes,cudaMemcpyDeviceToHost));
        auto &order=m?pair.order:raw.order;
        for(int k=0;k<n;k++)require(!memcmp(&host[k*W],&b.ref[order[k]*W],W*4),"CPU parity");
    }
    int reps=b.n>32?3:b.n>8?6:16;
    std::mt19937 rng(623+replica*101+b.n+wt.layer);
    int modes[]={0,1,2,3,4};
    for(int round=-2;round<19;round++){
        std::shuffle(modes,modes+M,rng);
        for(int m:modes){
            cu(cudaEventRecord(a,s));
            for(int j=0;j<reps;j++)call(m);
            cu(cudaEventRecord(z,s));cu(cudaEventSynchronize(z));
            float ms=0;cu(cudaEventElapsedTime(&ms,a,z));
            if(round>=0)samples[m].push_back(1000.*ms/reps);
        }
    }
    for(int m=0;m<M;m++){
        auto &v=samples[m];std::sort(v.begin(),v.end());
        printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.3f,%.3f,%.4f\n",replica,wt.layer,wt.q6?6:4,b.n,n,pair.packed,m,n*W,0,reorder/120,
            v[9],v[18],samples[0][9]/v[9]);
    }
    fflush(stdout);cudaEventDestroy(a);cudaEventDestroy(z);cudaStreamDestroy(s);
}
int main(int argc,char**argv)try{
    require(argc==4,"weights lib replica");
    void *lib=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);
    if(!lib)throw std::runtime_error(dlerror());
    auto baseline=(Launch)dlsym(lib,"hot_v6_launch");require(baseline,"baseline");
    ggml_context *meta=nullptr;auto *f=gguf_init_from_file(argv[1],{true,&meta});require(f&&meta,"metadata");
    std::ifstream src(argv[1],std::ios::binary);
    auto cpu=ggml_backend_cpu_init();require(cpu,"cpu");ggml_backend_cpu_set_n_threads(cpu,10);
    puts("rep,layer,down,ntok,routes,pairs,mode,values,bit_errors,layout_us,median_us,max_us,speedup");
    for(int layer:{18,2}){
        Weights wt(cpu,f,meta,src,layer);
        for(int n:{3,8,17,81,84,100}){
            Batch b(wt,cpu,n);bench(baseline,wt,b,atoi(argv[3]));
        }
    }
    ggml_backend_free(cpu);gguf_free(f);ggml_free(meta);return 0;
}catch(const std::exception&e){fprintf(stderr,"bench: %s\n",e.what());return 1;}
