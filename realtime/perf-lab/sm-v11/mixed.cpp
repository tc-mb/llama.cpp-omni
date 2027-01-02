#include "mixed.hpp"
#include "api.h"
struct Lib {
    void *lib;
    decltype(&hot_v6_model) model;
    decltype(&hot_v6_phase) phase;
    decltype(&hot_v6_begin) begin;
    decltype(&hot_v6_finish) finish;
    decltype(&hot_v6_release) release;
    explicit Lib(const char *file){
        lib=dlopen(file,RTLD_NOW|RTLD_LOCAL);
        if(!lib)throw std::runtime_error(dlerror());
#define GET(f) f=(decltype(f))dlsym(lib,"hot_v6_" #f);require(f, #f)
        GET(model);GET(phase);GET(begin);GET(finish);GET(release);
#undef GET
    }
    ~Lib(){dlclose(lib);}
};
static void run(Lib *libs,const Weights &w,const Batch &b,int rep){
    // Padded host ids, unused padding explicitly invalid.
    I idx(12*b.n,777);
    int hot=0, odd=0,counts[32]={};
    for(int k=0;k<b.n*8;++k){
        int id=b.slots[k];
        idx[k/8*12+k%8]=id;
        if(id<32){++counts[id];++hot;}
    }
    for(int i:counts)odd+=i%2;
    const bool grouped=b.n>=32 && hot>=64 && 5*(hot-odd)>=4*hot;
    std::vector<double> times[2];
    H6Job job{};
    auto call=[&](int m,bool verify){
        auto &l=libs[m];
        auto start=Clock::now();
        int a=l.begin(w.layer,b.n,w.q6,w.g->data,w.u->data,w.d->data,b.x.data(),idx.data(),12*4,nullptr,&job);
        if(b.n==1){require(a==0,"H6_MIN");return;}
        require(a==hot && job.count==hot && !job.mode,"route count");
        l.finish();
        auto end=Clock::now();
        if(verify){
            const float *last=nullptr;
            bool changed=false;
            for(int k=0;k<b.n*8;k++){
                if(b.slots[k]>=32)require(job.cold[k]==b.slots[k]&&!job.rows[k],"cold routing");
                else{
                    require(job.rows[k]&&job.cold[k]==-1,"hot routing");
                    require(!memcmp(job.rows[k],b.ref.data()+k*W,W*sizeof(float)),"CPU parity");
                    if(last && job.rows[k]!=last+W)changed=true;
                    last=job.rows[k];
                }
            }
            require(changed==bool(m&&grouped),"dispatch or row mapping");
        }else times[m].push_back(std::chrono::duration<double,std::micro>(end-start).count());
        l.release();
    };
    for(int m:{0,1})call(m,true);
    if(b.n==1)return;
    std::mt19937 gen(rep*7381+b.n*377+w.layer);
    for(int i=-2;i<35;i++){
        int first=gen()%2;
        call(first,i<0);
        call(1-first,i<0);
    }
    for(int m:{0,1}){
        call(m,true);
        auto &v=times[m];
        std::sort(v.begin(),v.end());
        printf("%d,%d,%d,%d,%d,%d,%d,%d,0,%.3f,%.3f\n",rep,w.layer,w.q6?6:4,b.n,hot,int(grouped),m,hot*W,v[17],v[31]);
    }
    fflush(stdout);
}
int main(int argc,char **argv)try{
    require(argc==5,"GGUF baseline candidate replica");
    Lib libs[]={Lib(argv[2]),Lib(argv[3])};
    ggml_context *meta=nullptr;
    auto *f=gguf_init_from_file(argv[1],{true,&meta});
    require(f&&meta,"GGUF");
    std::ifstream src(argv[1],std::ios::binary);
    auto cpu=ggml_backend_cpu_init();
    require(cpu,"cpu");
    ggml_backend_cpu_set_n_threads(cpu,10);
    Weights a(cpu,f,meta,src,18), b(cpu,f,meta,src,2);
    for(auto &l:libs){l.model(f,1);l.phase(1);}
    puts("rep,layer,down,ntok,hot,reordered,mode,values,bit_errors,median_us,p90_us");
    for(auto *w:{&a,&b})
        for(int n:{1,3,8,17,32,81,84,100,128}){
            Batch batch(*w,cpu,n);
            run(libs,*w,batch,atoi(argv[4]));
        }
    for(auto &l:libs){l.phase(4);l.model(f,0);}
    ggml_backend_free(cpu);gguf_free(f);ggml_free(meta);
    return 0;
}catch(const std::exception &e){fprintf(stderr,"mixed: %s\n",e.what());return 1;}
