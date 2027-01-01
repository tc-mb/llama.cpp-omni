#include "base.cuh"
#include "gguf.h"
#include <cstdio>
#include <random>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <cmath>

namespace {
constexpr int EXPERTS=96, R=EXPERTS/8;
constexpr int BLOCKS=EXPERTS*(2048*512/256);
constexpr int BYTES=BLOCKS*sizeof(block_q4_K);

static void check(bool ok,const char *message) { if (!ok) throw std::runtime_error(message); }
static void gpu(cudaError_t rc,const char *message) {
    if (rc!=cudaSuccess) throw std::runtime_error(std::string(message)+": "+cudaGetErrorString(rc));
}
#define CU(f) gpu(f,#f)

struct Pair {
    int2 q[32];
    uint4 meta[2];
};
static_assert(sizeof(Pair)==sizeof(block_q4_K)*2);
static_assert(offsetof(block_q4_K,qs)==16);

// Each warp packs the exact pair consumed by a single cpm_top8 inner step.
__global__ void pack_weights(const block_q4_K *x,Pair *out) {
    const int pair=blockIdx.x*4+threadIdx.y, lane=threadIdx.x;
    const block_q4_K *b=x+2*pair+lane/16;
    const int *v=(const int *)b->qs+8*(lane%16/4)+lane%4;
    out[pair].q[lane]=make_int2(v[0],v[4]);
    if (lane<2) out[pair].meta[lane]=*reinterpret_cast<const uint4 *>(x+2*pair+lane);
}

__device__ __forceinline__ float packed_dot(const Pair &p,const block_q8_1 *x,int lane) {
    int2 val=p.q[lane];
    uint4 hdr=p.meta[lane/16];
    int v[2]={val.x,val.y};
    int j=(lane%16)/4;
    int shift=(j&1)*16;
    unsigned lo=hdr.y>>shift, mn=hdr.z>>shift, hi=hdr.w>>shift;
    uint16_t aux[2];
    aux[0]=j<2 ? (lo&0x3f3f) : ((hi&0x0f0f)|((lo&0xc0c0)>>2));
    aux[1]=j<2 ? (mn&0x3f3f) : (((hi>>4)&0x0f0f)|((mn&0xc0c0)>>2));
    int u[4]; float d[2];
#pragma unroll
    for (int i=0;i<2;++i) {
        auto &b=x[(lane/4)*2+i];
        d[i]=__low2float(b.ds);
        const int *q=(const int *)b.qs+lane%4;
        u[i*2]=q[0]; u[i*2+1]=q[4];
    }
    half2 dm;
    memcpy(&dm,&hdr.x,4);
    return cpm_dot_q4_K_q8_1_impl_vmmq(v,u,(const uint8_t *)aux,(const uint8_t *)aux+2,dm,d);
}

template<bool Down,int Warps,bool Packed>
__global__ void decode3(const void *w,const void *g,const block_q8_1 *x,const int *ids,float *out) {
    constexpr int N=Down?2048:512, P=Down?1:4;
    int lane=threadIdx.x, rank=blockIdx.y, row=blockIdx.x*Warps+threadIdx.y;
    int base=(ids[rank]*N+row)*P;
    if constexpr(Down) x+=rank*16;
    float y[P],a[P];
#pragma unroll
    for (int j=0;j<P;++j) {
        if constexpr(Packed) {
            y[j]=packed_dot(((const Pair *)w)[base+j],x+16*j,lane);
            if constexpr(!Down) a[j]=packed_dot(((const Pair *)g)[base+j],x+16*j,lane);
        } else {
            int idx=(base+j)*2+lane/16;
            auto *u=x+16*j+(lane/16)*8;
            y[j]=cpm_dot_q4_K_q8_1(w,u,idx,(lane%16)*2);
            if constexpr(!Down) a[j]=cpm_dot_q4_K_q8_1(g,u,idx,(lane%16)*2);
        }
    }
#pragma unroll
    for(int j=1;j<P;++j) {
        y[0]=__fadd_rn(y[0],y[j]);
        if constexpr(!Down) a[0]=__fadd_rn(a[0],a[j]);
    }
    float z=warp_reduce_sum<32>(y[0]);
    if constexpr(!Down) z*=ggml_cuda_op_silu_single(warp_reduce_sum<32>(a[0]));
    if (!lane) out[rank*N+row]=z;
}

struct Buffer {
    void *p=nullptr;
    explicit Buffer(size_t n) { CU(cudaMalloc(&p,n)); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer &)=delete;
};

struct Timer {
    cudaEvent_t start,stop;
    Timer() { CU(cudaEventCreate(&start)); CU(cudaEventCreate(&stop)); }
    ~Timer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
    template<class F> float measure(cudaStream_t s,F f) {
        CU(cudaEventRecord(start,s));
        f();
        CU(cudaEventRecord(stop,s));
        CU(cudaEventSynchronize(stop));
        float ms=0;
        CU(cudaEventElapsedTime(&ms,start,stop));
        return ms*1000;
    }
};

struct Weight {
    Buffer orig{BYTES}, packed{BYTES};
    Weight(const char *name,gguf_context *gg,ggml_context *meta,std::ifstream &file,cudaStream_t s) {
        auto *t=ggml_get_tensor(meta,name);
        check(t && t->type==GGML_TYPE_Q4_K && t->ne[2]>=EXPERTS &&
              t->ne[0]*t->ne[1]==2048*512 && t->nb[2]*EXPERTS==BYTES,"Q4_K weight layout");
        std::vector<char> h(BYTES);
        file.seekg(gguf_get_data_offset(gg)+gguf_get_tensor_offset(gg,gguf_find_tensor(gg,name)));
        file.read(h.data(),h.size());
        check(bool(file),"read selected GGUF weights");
        CU(cudaMemcpy(orig.p,h.data(),BYTES,cudaMemcpyHostToDevice));
        Timer timer;
        auto run=[&]() { pack_weights<<<BLOCKS/8,dim3(32,4),0,s>>>((const block_q4_K *)orig.p,(Pair *)packed.p); };
        float first=timer.measure(s,run);
        std::vector<float> tpack;
        for(int j=0;j<7;++j) tpack.push_back(timer.measure(s,run));
        std::sort(tpack.begin(),tpack.end());
        std::fprintf(stderr,"%s experts=%d bytes=%d pack_first_us=%.2f pack_median_us=%.2f\n",name,EXPERTS,BYTES,first,tpack[3]);
    }
};

struct Trial {
    const char *name;
    cudaGraphExec_t exec{};
    std::vector<float> times;
    explicit Trial(const char *n):name(n) {}
    ~Trial() { if (exec) cudaGraphExecDestroy(exec); }
    void launch(cudaStream_t s) { CU(cudaGraphLaunch(exec,s)); }
};

template<bool Down>
static void bench(cudaStream_t s,Weight &proj,Weight &gate,int reps) {
    constexpr int N=Down?2048:512, B=Down?128:64, COUNT=N*8*R;
    Buffer in(R*B*sizeof(block_q8_1)), ids(EXPERTS*sizeof(int)), out(COUNT*sizeof(float));
    std::vector<int> route(EXPERTS);
    std::iota(route.begin(),route.end(),0);
    std::mt19937 rng(5095);
    std::shuffle(route.begin(),route.end(),rng);
    std::vector<block_q8_1> q(R*B);
    for (auto &b:q) {
        int sum=0;
        for(int j=0;j<32;++j) { int v=(int)(rng()%255)-127; b.qs[j]=v; sum+=v; }
        float d=0.001f+(rng()%4096)*0.000004f;
        b.ds=__floats2half2_rn(d,d*sum);
    }
    CU(cudaMemcpy(in.p,q.data(),q.size()*sizeof(q[0]),cudaMemcpyHostToDevice));
    CU(cudaMemcpy(ids.p,route.data(),route.size()*sizeof(int),cudaMemcpyHostToDevice));
    Trial variants[]={Trial("cpm_top8"),Trial("orig_w2"),Trial("orig_w8"),Trial("packed_w2"),Trial("packed_w4"),Trial("packed_w8")};
    constexpr int num=sizeof(variants)/sizeof(variants[0]);
    std::vector<float> reference(COUNT), actual(COUNT);
    for(int v=0;v<num;++v) {
        CU(cudaStreamBeginCapture(s,cudaStreamCaptureModeRelaxed));
        for(int j=0;j<R;++j) {
            auto *x=(const block_q8_1 *)in.p+j*B;
            auto *idx=(const int *)ids.p+j*8;
            auto *y=(float *)out.p+j*8*N;
            const void *w=v<3?proj.orig.p:proj.packed.p;
            const void *g=Down?nullptr:(v<3?gate.orig.p:gate.packed.p);
#define VARIANT(W,P) decode3<Down,W,P><<<dim3(N/W,8),dim3(32,W),0,s>>>(w,g,x,idx,y)
            switch(v) {
                case 0: cpm_top8<true,Down,!Down,true><<<dim3(N/4,8),dim3(32,4),0,s>>>(w,g,x,idx,8,y);break;
                case 1: VARIANT(2,false);break;
                case 2: VARIANT(8,false);break;
                case 3: VARIANT(2,true);break;
                case 4: VARIANT(4,true);break;
                case 5: VARIANT(8,true);break;
            }
#undef VARIANT
        }
        cudaGraph_t graph;
        CU(cudaStreamEndCapture(s,&graph));
        CU(cudaGraphInstantiate(&variants[v].exec,graph,nullptr,nullptr,0));
        CU(cudaGraphDestroy(graph));
        CU(cudaMemsetAsync(out.p,0xff,COUNT*sizeof(float),s));
        variants[v].launch(s);
        CU(cudaStreamSynchronize(s));
        CU(cudaMemcpy(actual.data(),out.p,COUNT*sizeof(float),cudaMemcpyDeviceToHost));
        if (!v) reference=actual;
        for (int i=0;i<COUNT;++i) {
            if (!std::isfinite(actual[i]) || memcmp(&reference[i],&actual[i],4)) {
                std::fprintf(stderr,"variant %s mismatch at %d: %.9g vs %.9g\n",variants[v].name,i,reference[i],actual[i]);
                throw std::runtime_error("bitwise verification");
            }
        }
    }
    Timer timer;
    for(int pass=-6;pass<reps;++pass) for(int j=0;j<num;++j) {
        auto &v=variants[(j+pass+num)%num];
        float us=timer.measure(s,[&]{v.launch(s);})/R;
        if(pass>=0) v.times.push_back(us);
    }
    for(auto &v:variants) {
        std::sort(v.times.begin(),v.times.end());
        float t=v.times[reps/2];
        std::printf("%s,%s,%d,%d,%d,%d,0,%.3f,%.3f,%.4f\n",Down?"down":"swiglu",v.name,EXPERTS,R,reps,COUNT,
                    t,v.times[(95*reps+99)/100-1],variants[0].times[reps/2]/t);
    }
    std::fflush(stdout);
}
}

int main(int argc,char **argv) try {
    check(argc==2 || argc==3,"decode model.gguf [reps]");
    int reps=argc==3?std::stoi(argv[2]):41;
    check(reps>=7 && reps<=501,"reps range 7..501");
    CU(cudaSetDevice(0));
    cudaStream_t stream;
    CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    ggml_context *meta=nullptr;
    auto *gg=gguf_init_from_file(argv[1],{true,&meta});
    check(gg && meta,"GGUF metadata");
    std::ifstream file(argv[1],std::ios::binary);
    Weight up("blk.5.ffn_up_exps.weight",gg,meta,file,stream);
    Weight gate("blk.5.ffn_gate_exps.weight",gg,meta,file,stream);
    Weight down("blk.5.ffn_down_exps.weight",gg,meta,file,stream);
    gguf_free(gg); ggml_free(meta);
    std::puts("op,variant,experts,routes,reps,verified_f32,bit_differences,median_us,p95_us,speedup");
    bench<false>(stream,up,gate,reps);
    bench<true>(stream,down,gate,reps);
    CU(cudaStreamDestroy(stream));
    return 0;
} catch (std::exception const &e) {
    std::fprintf(stderr,"decode failed: %s\n",e.what());
    return 1;
}
