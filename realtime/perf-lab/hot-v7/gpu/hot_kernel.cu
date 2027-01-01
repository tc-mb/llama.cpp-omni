// SM89 grouped MiniCPM-o expert matvec. Inputs are private compact pairs
// (token, local weight slot). No routing decision is made on this stream.
// Numerics follow the local ggml CPU Q8_K reference, x86 AVX/VNNI
// accumulators, and ggml-cpu/vec.h AVX512 SiLU polynomial.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

namespace {
constexpr unsigned MASK=0xffffffffu;
using u32 = uint32_t;
struct alignas(16) Act {
    int q[64];       // 4 signed bytes in each word
    short sum[16];   // groups of 16
    float d;
};
struct alignas(16) Q4 {
    uint4 head;      // d, dmin, scales and minima
    u32 q[32];
};
struct Q6 {
    unsigned short lo[64];
    unsigned short hi[32];
    signed char scales[16];
    unsigned short d;
};
static_assert(sizeof(Q4)==144 && sizeof(Q6)==210);
constexpr int MAX_T=128, MAX_R=MAX_T*8;
struct Scratch {
    Act x[MAX_T*8], hidden[MAX_R*2];
    float h[MAX_R*512];
};
static_assert(sizeof(Scratch)<16*1024*1024);

__global__ void quant(const float *__restrict__ in, Act *__restrict__ out) {
    const int block=blockIdx.x*blockDim.y+threadIdx.y;
    const int l=threadIdx.x;
    // The caller launches one warp per 256-value quantization group.
    in += block*256;
    float x[8];
    unsigned peak=0;
    int pos=256;
#pragma unroll
    for(int j=0;j<8;++j){
        int i=(j>>2)*128+l*4+(j&3);
        x[j]=in[i];
        unsigned a=__float_as_uint(x[j])&0x7fffffffu;
        if(a>peak){peak=a;pos=i;}
    }
    unsigned best=__reduce_max_sync(MASK,peak);
    int first=__reduce_min_sync(MASK,best==peak?pos:256);
    float scale=best ? __fdiv_rn(-127.0f,in[first]) : 0.0f;
    if(l==0) out[block].d=best ? __fdiv_rn(1.0f,scale):0.0f;
#pragma unroll
    for(int p=0;p<2;++p){
        u32 q=0;
#pragma unroll
        for(int i=0;i<4;++i) {
            int qi=__float2int_rn(__fmul_rn(scale,x[p*4+i]));
            q|=(u32(min(127,qi))&255u)<<(i*8);
        }
        out[block].q[p*32+l]=int(q);
        int s=__dp4a(int(q),0x01010101,0);
        s+=__shfl_down_sync(MASK,s,2,4);
        s+=__shfl_down_sync(MASK,s,1,4);
        if(!(l&3)) out[block].sum[p*8+l/4]=short(s);
    }
}

__device__ __forceinline__ float reduce8(float x){
    x=__fadd_rn(x,__shfl_down_sync(MASK,x,4,8));
    x=__fadd_rn(x,__shfl_down_sync(MASK,x,2,8));
    return __fadd_rn(x,__shfl_down_sync(MASK,x,1,8));
}

__device__ __forceinline__ void dot4(const Q4 *__restrict__ b, const Act *__restrict__ a,
                                      int lane,float &acc,float &bias) {
    uint4 header=b->head;
    u32 scales[2]={header.y & 0x3f3f3f3fu, (header.w&0x0f0f0f0fu)|((header.y>>2)&0x30303030u)};
    int val=0;
#pragma unroll
    for(int i=0;i<4;++i){
        u32 q=b->q[i*8+lane];
        int lo=__dp4a(int(q&0x0f0f0f0fu),a->q[16*i+lane],0);
        int hi=__dp4a(int((q>>4)&0x0f0f0f0fu),a->q[16*i+8+lane],0);
        u32 sc=scales[i/2]>>((i&1)*16);
        val+=lo*int(sc&63)+hi*int((sc>>8)&63);
    }
    u32 m0=header.z&0x3f3f3f3fu;
    u32 m1=((header.w>>4)&0x0f0f0f0fu)|((header.z>>2)&0x30303030u);
    u32 mn=(lane&2?m1:m0)>>((lane&1)*16);
    int k=4*(lane&3);
    int offset=(a->sum[k]+a->sum[k+1])*int(mn&63)+(a->sum[k+2]+a->sum[k+3])*int((mn>>8)&63);
    float2 dd=__half22float2(__halves2half2(__ushort_as_half((unsigned short)header.x),
                                            __ushort_as_half((unsigned short)(header.x>>16))));
    acc=__fmaf_rn(__fmul_rn(a->d,dd.x),float(val),acc);
    bias=__fmaf_rn(__fmul_rn(a->d,-dd.y),float(offset),bias);
}

__device__ __forceinline__ float finish4(float x,float bias){
    bias=__fadd_rn(bias,__shfl_down_sync(MASK,bias,2,4));
    bias=__fadd_rn(bias,__shfl_down_sync(MASK,bias,1,4));
    return __fadd_rn(reduce8(x),bias);
}
__device__ __forceinline__ u32 read4(const unsigned short *p) {
    return u32(p[0])|(u32(p[1])<<16);
}
__device__ __forceinline__ void dot6(const Q6 *__restrict__ b, const Act *__restrict__ a, int lane,float &acc){
    int val=0;
#pragma unroll
    for(int chunk=0;chunk<2;++chunk){
        u32 hi=read4(b->hi+16*chunk+2*lane);
#pragma unroll
        for(int j=0;j<4;++j){
            u32 lo=read4(b->lo+32*chunk+16*(j&1)+2*lane);
            u32 u=((lo>>(j<2?0:4))&0x0f0f0f0fu)|(((hi>>(2*j))&0x03030303u)<<4);
            val+=__dp4a(int(u),a->q[chunk*32+j*8+lane],0)*b->scales[chunk*8+j*2+lane/4];
        }
    }
    int g=2*lane;
    val-=32*(int(a->sum[g])*b->scales[g]+int(a->sum[g+1])*b->scales[g+1]);
    acc=__fmaf_rn(__fmul_rn(a->d,__half2float(__ushort_as_half(b->d))),float(val),acc);
}

__device__ __forceinline__ float silu(float y) {
    float x=-y, r=0x1.8p23f;
    float n=__fsub_rn(__fmaf_rn(x,0x1.715476p+0f,r),r);
    float b=__fmaf_rn(-n,0x1.7f7d1cp-20f,__fmaf_rn(-n,0x1.62e4p-1f,x));
    float u=__fmul_rn(b,b);
    float p=__fmaf_rn(0x1.0e4020p-7f,b,0x1.573e2ep-5f);
    float q=__fmaf_rn(0x1.555e66p-3f,b,0x1.fffdb6p-2f);
    float j=__fmaf_rn(__fmaf_rn(p,u,q),u,__fmaf_rn(0x1.ffffecp-1f,b,1.0f));
    float ex=ldexpf(j,max(-200,min(200,__float2int_rn(n))));
    return __fdiv_rn(y,__fadd_rn(1.0f,ex));
}
__global__ void first_layer(const Q4 *__restrict__ gate,const Q4 *__restrict__ up,
        const Act *__restrict__ x,const int *__restrict__ pairs,float *__restrict__ output){
    int row=blockIdx.x*16+(threadIdx.x>>3), lane=threadIdx.x&7;
    int r=blockIdx.y,t=pairs[2*r],slot=pairs[2*r+1];
    int off=(slot*512+row)*8;
    float u=0,ub=0,g=0,gb=0;
#pragma unroll 2
    for(int i=0;i<8;++i){
        const Act *a=x+t*8+i;
        dot4(up+off+i,a,lane,u,ub);
        dot4(gate+off+i,a,lane,g,gb);
    }
    g=finish4(g,gb);
    u=finish4(u,ub);
    if(lane==0)output[r*512+row]=__fmul_rn(silu(g),u);
}
template<bool q6>
__global__ void final_layer(const void *__restrict__ down,const Act *__restrict__ hidden,
                            const int *__restrict__ pairs,float *__restrict__ out){
    int row=blockIdx.x*16+(threadIdx.x>>3),lane=threadIdx.x&7;
    int r=blockIdx.y,slot=pairs[2*r+1];
    int off=(slot*2048+row)*2;
    float s=0,bias=0;
#pragma unroll
    for(int j=0;j<2;++j){
        if constexpr(q6) dot6((const Q6 *)down+off+j,hidden+r*2+j,lane,s);
        else dot4((const Q4 *)down+off+j,hidden+r*2+j,lane,s,bias);
    }
    s=q6?reduce8(s):finish4(s,bias);
    if(lane==0)out[r*2048+row]=s;
}
} // namespace

extern "C" int hot_v6_launch(void *stream, const void *gate, const void *up,
    const void *down, int q6down, const float *input, const int *pairs,
    int count, int ntok, void *scratch, float *out){
    if(!count) return 0;
    if(ntok<1 || ntok>MAX_T || count<0 || count>ntok*8 || !gate || !up || !down ||
       !input || !pairs || !scratch || !out || (q6down!=0 && q6down!=1))
        return int(cudaErrorInvalidValue);
    auto s=(cudaStream_t)stream;
    auto a=(Scratch *)scratch;
    quant<<<ntok,dim3(32,8),0,s>>>(input,a->x);
    first_layer<<<dim3(32,count),128,0,s>>>((const Q4 *)gate,(const Q4 *)up,a->x,pairs,a->h);
    quant<<<count,dim3(32,2),0,s>>>(a->h,a->hidden);
    if(q6down) final_layer<true><<<dim3(128,count),128,0,s>>>(down,a->hidden,pairs,out);
    else final_layer<false><<<dim3(128,count),128,0,s>>>(down,a->hidden,pairs,out);
    return int(cudaGetLastError());
}

// v7: compact the result before the D2H transfer. Each output row consists
// either of one unmodified expert vector or of a left-fold over selected
// router ranks. Both paths own all rows independently; no shared reduction.
namespace {
__global__ void pack_hot(const float *__restrict__ experts,
                         const float *__restrict__ weights,
                         const int *__restrict__ meta,
                         float *__restrict__ packed) {
    constexpr int WIDTH=2048;
    const int dst=blockIdx.y;
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    const int begin=meta[3*dst];
    const unsigned mask=unsigned(meta[3*dst+2]) & 255u;
    const float *src=experts+begin*WIDTH+col;
    float *result=packed+dst*WIDTH+col;
    if(mask==0) {
        *result=*src;
        return;
    }
    const float *w=weights+8*meta[3*dst+1];
    // The first product initializes the accumulator. Even a leading +0
    // addition would change the sign of a -0.0f product in a length-1 prefix.
    const int first=__ffs(int(mask))-1;
    float sum=__fmul_rn(src[0],w[first]);
    // Lane-uniform mask. Row ordinal counts only selected ranks, including
    // when the caller has opted into grouping non-adjacent hot experts.
    int row=1;
#pragma unroll
    for(int rank=1;rank<8;++rank) {
        if(rank>first && (mask & (1u<<rank))) {
            const float product=__fmul_rn(src[row*WIDTH],w[rank]);
            sum=__fadd_rn(sum,product);
            ++row;
        }
    }
    *result=sum;
}
} // namespace

// meta[nout][3] = {first pair index, token, rank mask}.
// Valid token indices and pair ranges are checked by the host policy, which
// owns ntok/count. packed must not overlap the other three device buffers.
extern "C" int hot_v7_pack(void *stream,const float *out,const float *weights,
                          const int *meta,int nout,float *packed) {
    if(nout==0) return 0;
    if(nout<0 || nout>MAX_R || !out || !weights || !meta || !packed || packed==out)
        return int(cudaErrorInvalidValue);
    const int threads=nout<=8 ? 128 : 256;
    pack_hot<<<dim3(2048/threads,nout),threads,0,(cudaStream_t)stream>>>(out,weights,meta,packed);
    return int(cudaGetLastError());
}
