// MiniCPM-o 5.5 Q6_K head. Only a prefix known to contain ordinary
// tokens is reduced. All protocol candidates survive to the CPU FSM.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
namespace dense4 {
constexpr int NV = 248168;
constexpr int NC = 128;
constexpr int NP = NV-NC;
constexpr int NB = 128;
struct Best {unsigned key; int id;};
struct Pack {Best winner[NB]; float ctrl[NC];};
static_assert(sizeof(Pack)==1536);
__host__ __device__ static inline unsigned key_from_u(unsigned u, int idx) {
    // Handle signed zero, infinities, subnormals and NaN without FTZ.
    // max_element keeps NaN at index zero and ignores later NaNs.
    unsigned v=u&0x7fffffffU;
    if(v>0x7f800000u)return idx==0?0xffffffffu:0;
    if(!v)return 0x80000000u;
    return u&0x80000000u?~u:(u|0x80000000u);
}
__host__ __device__ static inline Best better(Best a, Best b) {
    return b.key>a.key || (b.key==a.key && b.id<a.id) ? b:a;
}
__device__ static inline Best merge_warp(Best a) {
#pragma unroll
    for(int d=16;d;d>>=1) {
        unsigned k=__shfl_down_sync(0xffffffffu,a.key,d);
        int id=__shfl_down_sync(0xffffffffu,a.id,d);
        a=better(a,{k,id});
    }
    return a;
}
static __global__ void compact(const float * __restrict__ in, Pack * __restrict__ out) {
    __shared__ Best best[8];
    int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<NC) out->ctrl[i]=in[NP+i];
    Best a={0,NV};
#pragma unroll
    for(int j=0;j<2;++j){
        int p=i+j*(NB*256);
        if(p<NP/4){
            uint4 z=reinterpret_cast<const uint4 *>(in)[p];
            int k=4*p;
            a=better(a,{key_from_u(z.x,k),k});
            a=better(a,{key_from_u(z.y,k+1),k+1});
            a=better(a,{key_from_u(z.z,k+2),k+2});
            a=better(a,{key_from_u(z.w,k+3),k+3});
        }
    }
    a=merge_warp(a);
    if(lane==0)best[warp]=a;
    __syncthreads();
    if(warp==0){
        a=lane<8?best[lane]:Best{0,NV};
        a=merge_warp(a);
        if(lane==0)out->winner[blockIdx.x]=a;
    }
}
static inline unsigned key(float f,int idx) {
    unsigned u; memcpy(&u,&f,4); return key_from_u(u,idx);
}
static inline int select(const Pack &p, bool ordinary, const unsigned char *allowed) {
    Best a={key(-INFINITY,0),0};
    if(ordinary) for(const auto &v:p.winner)a=better(a,v);
    for(int i=0;i<NC;++i) if(allowed[i])a=better(a,{key(p.ctrl[i],NP+i),NP+i});
    return a.id;
}
}
