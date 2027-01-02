// Keep v7's CPU-parity quantization, dot-product, nonlinear and reduction order.
// Two activations for the same expert use the same packed weights and scales.
// Inputs are reordered on the host and any odd rows form a final single tail.
#include "hot_kernel.cu"
namespace {
template<int N>
__global__ void first_group(const Q4 *__restrict__ gate,const Q4 *__restrict__ up,
        const Act *__restrict__ x,const int *__restrict__ pairs,float *__restrict__ output,int packed){
    const int row=blockIdx.x*16+(threadIdx.x>>3), lane=threadIdx.x&7;
    int r=blockIdx.y;
    bool full=r<packed;
    r=full?r*N:r+(N-1)*packed;
    int slot=pairs[2*r+1], off=(slot*512+row)*8;
    int base[N]; float u[N]={},ub[N]={},g[N]={},gb[N]={};
#pragma unroll
    for(int j=0;j<N;j++)base[j]=pairs[2*(r+(full?j:0))]*8;
#pragma unroll 1
    for(int i=0;i<8;++i){
#pragma unroll
        for(int j=0;j<N;++j){
            const Act *a=x+base[j]+i;
            dot4(up+off+i,a,lane,u[j],ub[j]);
            dot4(gate+off+i,a,lane,g[j],gb[j]);
        }
    }
#pragma unroll
    for(int j=0;j<N;j++){
        float gj=finish4(g[j],gb[j]);
        float uj=finish4(u[j],ub[j]);
        if(!lane && (full||!j))output[(r+j)*512+row]=__fmul_rn(silu(gj),uj);
    }
}
template<int N,bool q6>
__global__ void last_group(const void *__restrict__ down,const Act *__restrict__ hidden,
                            const int *__restrict__ pairs,float *__restrict__ out,int packed){
    const int row=blockIdx.x*16+(threadIdx.x>>3),lane=threadIdx.x&7;
    int r=blockIdx.y;
    bool full=r<packed;
    r=full?r*N:r+(N-1)*packed;
    int slot=pairs[2*r+1],off=(slot*2048+row)*2;
    float s[N]={},b[N]={};
#pragma unroll
    for(int i=0;i<2;i++){
#pragma unroll
        for(int j=0;j<N;j++){
            auto h=hidden+(r+(full?j:0))*2+i;
            if constexpr(q6) dot6((const Q6 *)down+off+i,h,lane,s[j]);
            else dot4((const Q4 *)down+off+i,h,lane,s[j],b[j]);
        }
    }
#pragma unroll
    for(int j=0;j<N;++j){
        float v=q6?reduce8(s[j]):finish4(s[j],b[j]);
        if(!lane && (full||!j))out[(r+j)*2048+row]=v;
    }
}
}
extern "C" int sm11_launch(void *stream,const void *gate,const void *up,const void *down,
    int q6down,const float *input,const int *pairs,int count,int ntok,void *scratch,float *out,
    int packed,int mode){
    if(mode==0 || !packed)return hot_v6_launch(stream,gate,up,down,q6down,input,pairs,count,ntok,scratch,out);
    if(count>8*ntok||ntok<=0||ntok>128||packed*2>count||packed<0||!scratch||!input||!gate||!up||!down||!pairs||!out)
        return int(cudaErrorInvalidValue);
    auto s=(cudaStream_t)stream;
    auto a=(Scratch *)scratch;
    quant<<<ntok,dim3(32,8),0,s>>>(input,a->x);
    if(mode&1) first_group<2><<<dim3(32,count-packed),128,0,s>>>((const Q4*)gate,(const Q4*)up,a->x,pairs,a->h,packed);
    else first_layer<<<dim3(32,count),128,0,s>>>((const Q4*)gate,(const Q4*)up,a->x,pairs,a->h);
    quant<<<count,dim3(32,2),0,s>>>(a->h,a->hidden);
    if(mode&2){
        if(q6down) last_group<2,true><<<dim3(128,count-packed),128,0,s>>>(down,a->hidden,pairs,out,packed);
        else last_group<2,false><<<dim3(128,count-packed),128,0,s>>>(down,a->hidden,pairs,out,packed);
    }else{
        if(q6down) final_layer<true><<<dim3(128,count),128,0,s>>>(down,a->hidden,pairs,out);
        else final_layer<false><<<dim3(128,count),128,0,s>>>(down,a->hidden,pairs,out);
    }
    return int(cudaGetLastError());
}
