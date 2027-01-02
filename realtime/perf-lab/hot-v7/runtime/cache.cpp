// Single model, single duplex LLM worker per WSL process. The CPU model owns
// immutable weights. CUDA slots are discarded, never copied back into the model.
#include "api.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <numeric>
#include <mutex>
#include <atomic>
#include "layout.h"
namespace {
using Clock=std::chrono::steady_clock;
static double us(Clock::time_point a){return std::chrono::duration<double,std::micro>(Clock::now()-a).count();}
static int opt(const char *s,int def){return getenv(s)?atoi(getenv(s)):def;}
constexpr int Q4=576*1024,Q6=840*1024,MAX=128;
constexpr int PAIRS=MAX*8*2*sizeof(int),WTS=MAX*8*sizeof(float),PBUF=PAIRS+4*WTS;
constexpr int INPUT=MAX*2048*4;
constexpr int OUTPUT=MAX*8*2048*4;
#define TRY(call) do{cudaError_t rc_=(call);if(rc_!=cudaSuccess){fprintf(stderr,"[hot6] %s %s\n",#call,cudaGetErrorString(rc_));abort();}}while(0)
struct Layer {
    int cap=0, size=0;
    const char *src[3]={};
    char *dst[3]={};
    int slot[256], id[256];
    int hist[2][256]={}, tokens[2]={};
    double score[256]={};
    bool loaded=false;
    Layer(){std::fill_n(slot,256,-1);std::fill_n(id,256,-1);}
    int stride(int i) const {return i==2?size-2*Q4:Q4;}
};
struct Change {int l,from,to,s;double score;};
struct Stats {long long routes[2]={},hot[2]={},ops[2]={},issued[2]={},waits=0;
    long long d2h=0,raw=0,packed=0;
    double host=0,wait=0,work=0,reduction=0;
    float h2d=0,kernel=0,pack=0,ret=0;};
struct Engine {
    Layer table[27];
    cudaStream_t stream=nullptr,copy=nullptr;
    cudaEvent_t done=nullptr;
    char *arena=nullptr,*pack=nullptr,*hbuf=nullptr,*dbuf=nullptr;
    bool enabled=false,loaded=false;
    int phase=0,frame=0,swaps=0;
    const int limit=std::clamp(opt("H6_LIMIT",8),0,16);
    const int minimum=std::max(1,opt("H6_MIN",1));
    const int balanced=opt("H6_BALANCED",0),minroute=std::max(1,opt("H6_MIN_ROUTES",1));
    const int verbose=opt("H6_TRACE",1);
    const int mode=std::clamp(opt("H7_PACK",1),0,2), threshold=opt("H7_PACK_MIN",32);
    const bool sweep=opt("H7_SWEEP",0)!=0;
    const bool profile=opt("H7_PROFILE",0)!=0;
    cudaEvent_t ev[5]={};
    Clock::time_point launch,finished;
    bool measure=false;
    Stats stats;
    std::vector<Change> pending,proposals;
    std::atomic_flag occupied=ATOMIC_FLAG_INIT;
    size_t bytes=0;
    Engine(){
        const char *path=getenv("H6_PLAN");
        if(!path || !*path)return;
        FILE *f=fopen(path,"r");
        if(!f){fprintf(stderr,"[hot6] cannot open plan\n");return;}
        for(int l=0;l<27;++l){
            auto &a=table[l];
            for(int i=0;i<256;i++){
                int x,y,b,s,h;
                if(fscanf(f,"%d%d%d%d%d",&x,&y,&b,&s,&h)!=5 || x!=l || y!=i || h<0 ||
                   (b!=3*Q4&&b!=2*Q4+Q6) || (i&&b!=a.size) || s< -1||s>=256 ||(s>=0&&a.id[s]>=0))abort();
                a.size=b;a.score[i]=(double)h/89552.;
                if(s>=0){a.cap++;a.id[s]=i;a.slot[i]=s;}
            }
            for(int i=0;i<a.cap;i++)if(a.id[i]<0)abort();
            bytes+=(size_t)a.size*a.cap;
        }
        fclose(f);
        if(!bytes)return;
        enabled=true;
        pending.reserve(16);proposals.reserve(1024);
        fprintf(stderr,"[hot6] plan=%s MiB=%.3f limit=%d min=%d balance=%d\n",path,double(bytes)/(1<<20),limit,minimum,balanced);
    }
    void init(){
        size_t free=0,total=0;
        TRY(cudaMemGetInfo(&free,&total));
        if(free<bytes+(320ull<<20)){fprintf(stderr,"[hot6] insufficient space, leaving all CPU experts intact\n");enabled=false;return;}
        TRY(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        TRY(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));
        TRY(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
        if(profile)for(auto &x:ev)TRY(cudaEventCreate(&x));
        fprintf(stderr,"[hot7] mode=%d threshold=%d events=%d\n",mode,threshold,int(profile));
        TRY(cudaMalloc((void**)&arena,bytes));
        TRY(cudaMalloc((void**)&dbuf,PBUF+INPUT+OUTPUT+(16<<20)));
        TRY(cudaMallocHost((void**)&hbuf,PBUF+INPUT+OUTPUT));
        TRY(cudaMallocHost((void**)&pack,16*(Q4*2+Q6)));
        char *p=arena;
        for(auto &a:table)for(int i=0;i<3;i++){a.dst[i]=p;p+=a.cap*a.stride(i);}
        if(p!=arena+bytes)abort();
        loaded=true;
    }
    void stage(Layer &a,int id,int slot,int p){
        char *tmp=pack+p*(Q4*2+Q6);
        for(int i=0;i<3;i++){
            size_t len=a.stride(i);
            memcpy(tmp,a.src[i]+id*len,len);
            TRY(cudaMemcpyAsync(a.dst[i]+slot*len,tmp,len,cudaMemcpyHostToDevice,copy));
            tmp+=len;
        }
    }
    void seed(Layer &a,const void *g,const void *u,const void *d){
        if(!loaded)init();
        if(!enabled)return;
        // Initial load only, never reuse a staging chunk while DMA is in flight.
        if(!pending.empty()) sync();
        a.src[0]=(const char*)g;a.src[1]=(const char*)u;a.src[2]=(const char*)d;
        for(int j=0;j<a.cap;j++){
            stage(a,a.id[j],j,j%16);
            if(j%16==15||j+1==a.cap) TRY(cudaStreamSynchronize(copy));
        }
        a.loaded=true;
    }
    void publish(){
        for(auto &c:pending){
            auto &a=table[c.l];
            a.slot[c.to]=c.s;a.id[c.s]=c.to;
        }
        swaps+=int(pending.size());pending.clear();
    }
    void sync(){if(!pending.empty()){TRY(cudaEventSynchronize(done));publish();}}
    void poll(){
        if(pending.empty())return;
        cudaError_t r=cudaEventQuery(done);
        if(r==cudaSuccess)publish();
        else if(r!=cudaErrorNotReady) TRY(r);
    }
    void close(bool ok){
        double transfer=0;
        auto before=Clock::now();
        poll();
        proposals.clear();
        for(int l=0;l<27;l++){
            Layer &a=table[l];
            if(!a.cap||!a.loaded)continue;
            const int n=a.tokens[0]+a.tokens[1];
            if(ok&&n&&limit&&pending.empty()){
                int in[256],out[256],h=0,c=0;
                for(int i=0;i<256;i++){
                    double f=(a.hist[0][i]+a.hist[1][i])/double(n);
                    if(balanced&&a.tokens[0]&&a.tokens[1])f=.5*(a.hist[0][i]/double(a.tokens[0])+a.hist[1][i]/double(a.tokens[1]));
                    a.score[i]=.5*(a.score[i]+f);
                    if(a.slot[i]<0)in[h++]=i;else out[c++]=i;
                }
                int k=std::min({limit,h,c});
                std::partial_sort(in,in+k,in+h,[&](int i,int j){return a.score[i]>a.score[j];});
                std::partial_sort(out,out+k,out+c,[&](int i,int j){return a.score[i]<a.score[j];});
                for(int i=0;i<k;i++){
                    double gain=a.score[in[i]]-a.score[out[i]];
                    if(gain<=0)break;
                    proposals.push_back({l,out[i],in[i],a.slot[out[i]],gain/a.size});
                }
            }
            memset(a.hist,0,sizeof(a.hist));a.tokens[0]=a.tokens[1]=0;
        }
        std::sort(proposals.begin(),proposals.end(),[](const Change &a,const Change &b){return a.score>b.score;});
        for(const auto &c:proposals){
            if(int(pending.size())>=limit)break;
            auto &a=table[c.l];
            // The last compute stream D2H is already complete. Revoke the old
            // slot before reuse and publish the new one only after the event.
            a.slot[c.from]=-1;a.id[c.s]=-1;
            stage(a,c.to,c.s,int(pending.size()));
            transfer+=a.size;pending.push_back(c);
        }
        if(transfer>0)TRY(cudaEventRecord(done,copy));
        if(verbose)fprintf(stderr,"[hot6] frame=%d pf=%lld/%lld tail=%lld/%lld issued=%lld/%lld tailops=%lld/%lld host_us=%.1f wait_us=%.1f close_us=%.1f H2D=%.3f published=%d\n",
            frame,stats.hot[0],stats.routes[0],stats.hot[1],stats.routes[1],
            stats.issued[0],stats.ops[0],stats.issued[1],stats.ops[1],stats.host,stats.wait,us(before),transfer/1048576.,swaps);
        if(verbose)fprintf(stderr,"[hot7] frame=%d raw=%lld sent=%lld folded=%lld work_us=%.1f reduce_us=%.1f input_ms=%.3f kernel_ms=%.3f pack_ms=%.3f return_ms=%.3f\n",
            frame,stats.raw,stats.d2h,stats.packed,stats.work,stats.reduction,stats.h2d,stats.kernel,stats.pack,stats.ret);
        phase=0;
    }
};
// The private service owns one model and serializes LLM sessions.
// The shared model deleter runs after its final context has stopped.
Engine *active=nullptr;
void *owner=nullptr;
Engine& engine(){return *active;}
}
extern "C" void hot_v6_model(void *model,int acquire){
    if(acquire){
        if(active){fprintf(stderr,"[hot6] single model mode only\n");abort();}
        active=new Engine();owner=model;
    }else if(model==owner && active){
        auto &e=*active;
        if(e.occupied.test_and_set())abort();
        if(e.loaded){
            cudaStreamSynchronize(e.copy);cudaStreamSynchronize(e.stream);
            cudaFree(e.dbuf);cudaFree(e.arena);cudaFreeHost(e.pack);cudaFreeHost(e.hbuf);
            if(e.profile)for(auto x:e.ev)cudaEventDestroy(x);
            cudaEventDestroy(e.done);cudaStreamDestroy(e.stream);cudaStreamDestroy(e.copy);
        }
        delete active;active=nullptr;owner=nullptr;
    }
}
extern "C" void hot_v6_phase(int stage){
    if(!active)return;
    auto &e=engine();
    if(!e.enabled)return;
    if(e.occupied.test_and_set())abort();
    if(stage==1){
        if(e.phase)e.close(false);
        e.poll();e.phase=1;e.frame++;e.stats=Stats{};
    }else if(stage==2){if(e.phase)e.phase=2;}
    else if(e.phase)e.close(stage==3);
    e.occupied.clear();
}
extern "C" int hot_v6_begin(int l,int n,int q6,const void *gate,const void *up,const void *down,
 const float *x,const void *ids,size_t step,const float *weights,H6Job *job){
    if(!active)return 0;
    Engine &e=engine();
    if(!e.enabled||l<0||l>=27||n<1)return 0;
    if(e.occupied.test_and_set())return 0;
    auto skip=[&e](){e.occupied.clear();return 0;};
    auto &a=e.table[l];
    if(!a.cap){
        if(e.phase && n<=MAX){e.stats.routes[e.phase-1]+=8*n;e.stats.ops[e.phase-1]++;}
        return skip();
    }
    if(a.stride(2)!=(q6?Q6:Q4)){fprintf(stderr,"[hot6] quant layout mismatch at %d\n",l);abort();}
    if(!a.loaded)e.seed(a,gate,up,down);
    if(!e.enabled)return skip();
    if(a.src[0]!=gate||a.src[1]!=up||a.src[2]!=down){
        fprintf(stderr,"[hot6] model address changed, disabling offload\n");e.sync();e.enabled=false;return skip();
    }
    if(!e.phase||n>MAX)return skip();
    auto before=Clock::now();
    e.poll();
    int st=e.phase-1;
    int *pairs=(int*)e.hbuf;
    float *host_out=(float*)(e.hbuf+PBUF+INPUT);
    int hot=0;
    for(int t=0;t<n;t++){
        auto row=(const int32_t*)((const char*)ids+t*step);
        for(int r=0;r<8;r++){
            const int idx=row[r],k=t*8+r;
            if(unsigned(idx)>=256)abort();
            a.hist[st][idx]++;
            int slot=a.slot[idx];
            job->cold[k]=slot>=0?-1:idx;
            job->rows[k]=nullptr;
            if(slot>=0){
                pairs[hot*2]=t;pairs[hot*2+1]=slot;
                job->rows[k]=host_out+hot*2048;
                hot++;
            }
        }
    }
    a.tokens[st]+=n;e.stats.routes[st]+=n*8;e.stats.ops[st]++;
    if(n<e.minimum||hot<e.minroute)return skip();
    e.stats.hot[st]+=hot;e.stats.issued[st]++;
    job->count=hot;
    job->mode=0;
    int rows=hot;
    if(weights && e.mode && n>=e.threshold && (!e.sweep||e.frame%2==0)){
        rows=h7_layout(*job,host_out,(int*)(e.hbuf+PAIRS+WTS),n,e.mode);
        if(rows==hot)job->mode=0;
        if(job->mode)memcpy(e.hbuf+PAIRS,weights,8*n*sizeof(float));
    }
    e.stats.packed+=hot-rows;
    e.stats.raw+=hot*2048*4;
    e.stats.d2h+=rows*2048*4;
    int offset=job->mode?PBUF:PAIRS;
    const int length=n*2048*sizeof(float);
    memcpy(e.hbuf+offset,x,length);
    e.measure=e.profile&&e.phase==1;
    if(e.measure)TRY(cudaEventRecord(e.ev[0],e.stream));
    TRY(cudaMemcpyAsync(e.dbuf,e.hbuf,offset+length,cudaMemcpyHostToDevice,e.stream));
    if(e.measure)TRY(cudaEventRecord(e.ev[1],e.stream));
    auto *out=(float*)(e.dbuf+PBUF+INPUT);
    auto *scratch=e.dbuf+PBUF+INPUT+OUTPUT;
    int rc=hot_v6_launch(e.stream,a.dst[0],a.dst[1],a.dst[2],q6,(float*)(e.dbuf+offset),(int*)e.dbuf,hot,n,
        scratch,out);
    if(rc){fprintf(stderr,"[hot7] kernel error %d\n",rc);abort();}
    if(e.measure)TRY(cudaEventRecord(e.ev[2],e.stream));
    if(job->mode){
        // Expert compute and packing run in the same stream. Reuse the expired
        // 16 MiB intermediates for the at most 8 MiB of compacted rows.
        rc=hot_v7_pack(e.stream,out,(float*)(e.dbuf+PAIRS),(int*)(e.dbuf+PAIRS+WTS),rows,(float*)scratch);
        if(rc){fprintf(stderr,"[hot7] pack error %d\n",rc);abort();}
        out=(float*)scratch;
    }
    if(e.measure)TRY(cudaEventRecord(e.ev[3],e.stream));
    TRY(cudaMemcpyAsync(host_out,out,rows*2048*sizeof(float),cudaMemcpyDeviceToHost,e.stream));
    if(e.measure)TRY(cudaEventRecord(e.ev[4],e.stream));
    e.stats.host+=us(before);e.launch=Clock::now();return hot;
}
extern "C" void hot_v6_finish(){
    auto &e=engine();
    e.stats.work+=us(e.launch);
    auto start=Clock::now();
    TRY(cudaStreamSynchronize(e.stream));
    e.stats.wait+=us(start);
    if(e.measure){
        float *sum[4]={&e.stats.h2d,&e.stats.kernel,&e.stats.pack,&e.stats.ret};
        for(int i=0;i<4;i++){float ms;TRY(cudaEventElapsedTime(&ms,e.ev[i],e.ev[i+1]));*sum[i]+=ms;}
    }
    e.finished=Clock::now();
}
extern "C" void hot_v6_release(){auto &e=engine();e.stats.reduction+=us(e.finished);e.occupied.clear();}
