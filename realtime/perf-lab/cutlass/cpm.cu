#include <cutlass/arch/mma.h>
#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

using S8 = cutlass::arch::Mma<cutlass::gemm::GemmShape<1,1,4>, 1,
    int8_t,cutlass::layout::RowMajor,int8_t,cutlass::layout::ColumnMajor,
    int,cutlass::layout::RowMajor,cutlass::arch::OpMultiplyAdd>;
__device__ __forceinline__ int cpm_s8(int x,int y,int acc) {
    alignas(4) cutlass::Array<int8_t,4> a,b;
    cutlass::Array<int,1> c,d;
    memcpy(&a,&x,4); memcpy(&b,&y,4); c[0] = acc;
    S8{}(d,a,b,c);
    return d[0];
}
#include "dots.cuh"

// One warp per row. Reproduce the four partial accumulators in the SM89
// single-token path without a CTA barrier. Multi-token math uses one partial.
template<bool q4, bool down, bool fused, bool single>
__global__ void cpm_top8(const void *weights,const void *gate,const block_q8_1 *input,
                         const int *ids,int stride,float *out) {
    constexpr int K = down ? 512 : 2048, N = down ? 2048 : 512;
    constexpr int cols = q4 ? 16 : 32;
    constexpr int step = 32/cols;
    constexpr int parts = single ? (down ? (q4 ? 1 : 2) : 4) : 1;
    int row = blockIdx.x*4+threadIdx.y, rank = blockIdx.y, t = blockIdx.z;
    int base = (ids[t*stride+rank]*N + row)*(K/256);
    auto *x = input + (down ? t*8+rank : t)*(K/32);
    int lane = threadIdx.x;
    int qs = (lane%cols)*(q4 ? 2 : 1);
    float up[parts] = {}, g[parts] = {};
#pragma unroll
    for (int j=0; j<K/256/step; ++j) {
        int k = j*step+lane/cols;
        const auto *u = x+k*8;
        constexpr auto dot = q4 ? cpm_dot_q4_K_q8_1 : cpm_dot_q6_K_q8_1;
        up[j%parts] += dot(weights,u,base+k,qs);
        if constexpr(fused) g[j%parts] += dot(gate,u,base+k,qs);
    }
#pragma unroll
    for (int j=1; j<parts; ++j) {
        up[0] = __fadd_rn(up[0], up[j]);
        if constexpr(fused) g[0] = __fadd_rn(g[0], g[j]);
    }
    float y = warp_reduce_sum<32>(up[0]);
    if constexpr(fused) y *= ggml_cuda_op_silu_single(warp_reduce_sum<32>(g[0]));
    if (lane == 0) out[(t*8+rank)*N+row] = y;
}
void cpm_mv_launch(ggml_backend_cuda_context &ctx,const ggml_tensor *w,const ggml_tensor *x,
                   const ggml_tensor *ids,ggml_tensor *y,const ggml_tensor *g) {
    int n = y->ne[2], m = x->ne[1], k = x->ne[0];
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<block_q8_1> in(ctx.pool(),m*n*k/32);
    quantize_row_q8_1_cuda((const float *)x->data,nullptr,in.get(),w->type,k,k,k*m,k*m*n,k,m,n,1,stream);
    dim3 grid(w->ne[1]/4,8,n), threads(32,4);
#define GO(Q,D,G,S) cpm_top8<Q,D,G,S><<<grid,threads,0,stream>>>(w->data,g?g->data:nullptr,in.get(), \
    (const int *)ids->data,ids->nb[1]/4,(float *)y->data)
#define TOKEN(Q,D,G) if(n == 1) {GO(Q,D,G,true);} else {GO(Q,D,G,false);}
#define SHAPE(Q) if(k == 512) {TOKEN(Q,true,false)} else if(g) {TOKEN(Q,false,true)} else {TOKEN(Q,false,false)}
    if (w->type == GGML_TYPE_Q4_K) { SHAPE(true) } else { SHAPE(false) }
    CUDA_CHECK(cudaGetLastError());
}
// Output may alias one complete row of x for n=1. Keep x and y unrestricted.
__global__ void cpm_weighted_sum(const float *x,const float *__restrict__ w,float *y) {
    int t=blockIdx.y, i=blockIdx.x*256+threadIdx.x;
    float r = __fmul_rn(x[t*8*2048+i],w[t*8]);
#pragma unroll
    for(int j=1;j<8;++j)
        r = __fadd_rn(r,__fmul_rn(x[(t*8+j)*2048+i],w[t*8+j]));
    y[t*2048+i] = r;
}
void cpm_sum_launch(cudaStream_t s,const float *x,const float *w,float *y,int n) {
    cpm_weighted_sum<<<dim3(8,n),256,0,s>>>(x,w,y);
    CUDA_CHECK(cudaGetLastError());
}

// The graph allocator may place y over expired router weights. For one token
// a single CTA can stage *all* weights before any store to y. No restrict on
// w or y. The dispatcher rejects overlap between x and y.
__global__ void cpm_weighted_sum_alias(const float *__restrict__ x,const float *w,float *y) {
    __shared__ float weights[8];
    const int lane=threadIdx.x;
    if (lane<8) weights[lane]=w[lane];
    __syncthreads();
    float sums[4];
#pragma unroll
    for (int j=0;j<4;++j)
        sums[j]=__fmul_rn(x[lane+512*j],weights[0]);
#pragma unroll
    for (int r=1;r<8;++r) {
#pragma unroll
        for (int j=0;j<4;++j)
            sums[j]=__fadd_rn(sums[j],__fmul_rn(x[r*2048+lane+512*j],weights[r]));
    }
#pragma unroll
    for (int j=0;j<4;++j) y[lane+512*j]=sums[j];
}
void cpm_sum_weight_alias_launch(cudaStream_t s,const float *x,const float *w,float *y) {
    cpm_weighted_sum_alias<<<1,512,0,s>>>(x,w,y);
    CUDA_CHECK(cudaGetLastError());
}
