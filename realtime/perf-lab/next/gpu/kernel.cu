#include "ggml-cuda/common.cuh"
namespace gpu5 {
// Each warp owns C independent columns of one transposed 128 x 128 state.
// Sharing q, k, beta and exp(g) across columns changes neither the per-column
// four-term dot nor the XOR reduction order. State stays FP32 in registers.
template<int C,int U>
__global__ void gdn(const float *__restrict__ q,const float *__restrict__ k,
                    const float *__restrict__ v,const float *__restrict__ g,
                    const float *__restrict__ beta,const float *__restrict__ state,
                    float *__restrict__ out,int T,int sq,int sv,float scale){
    int h=blockIdx.y, lane=threadIdx.x;
    int col=C*(blockIdx.x*4+threadIdx.y);
    int off=(h*128+col)*128+lane;
    q+=(h%16)*128+lane;
    k+=(h%16)*128+lane;
    v+=h*128+col;
    float *final_state=out+T*4096;
    out+=h*128+col;
    ggml_cuda_pdl_sync();
    float s[C][4];
#pragma unroll
    for(int c=0;c<C;++c){
#pragma unroll
        for(int j=0;j<4;++j)s[c][j]=state[off+c*128+j*32];
    }
#pragma unroll U
    for(int t=0;t<T;++t){
        float a[4],b[4],z[C];
#pragma unroll
        for(int j=0;j<4;++j){
            a[j]=k[t*sq+j*32];
            b[j]=q[t*sq+j*32];
        }
        if constexpr(C==2){
            float2 u=*(const float2*)(v+t*sv);
            z[0]=u.x; z[1]=u.y;
        } else {
#pragma unroll
            for(int c=0;c<C;c+=4){
                float4 u=*(const float4*)(v+t*sv+c);
                z[c]=u.x;z[c+1]=u.y;z[c+2]=u.z;z[c+3]=u.w;
            }
        }
        float decay=expf(g[t*32+h]),gain=beta[t*32+h];
        float y[C];
#pragma unroll
        for(int c=0;c<C;++c){
            float kv=0;
#pragma unroll
            for(int j=0;j<4;++j)kv+=s[c][j]*a[j];
            float delta=(z[c]-decay*warp_reduce_sum<32>(kv))*gain;
            float attn=0;
#pragma unroll
            for(int j=0;j<4;++j){
                s[c][j]=decay*s[c][j]+a[j]*delta;
                attn+=s[c][j]*b[j];
            }
            y[c]=warp_reduce_sum<32>(attn)*scale;
        }
        if(!lane){
            if constexpr(C==2)*(float2*)(out+t*4096)=make_float2(y[0],y[1]);
            else {
#pragma unroll
                for(int c=0;c<C;c+=4)*(float4*)(out+t*4096+c)=make_float4(y[c],y[c+1],y[c+2],y[c+3]);
            }
        }
    }
#pragma unroll
    for(int c=0;c<C;++c){
#pragma unroll
        for(int j=0;j<4;++j)final_state[off+c*128+j*32]=s[c][j];
    }
}
void launch(ggml_backend_cuda_context &ctx,ggml_tensor *out,int which){
#define X(i) ((const float *)out->src[i]->data)
#define RUN(C,U) gdn<C,U><<<dim3(128/(4*C),32),dim3(32,4),0,ctx.stream()>>>( \
        X(0),X(1),X(2),X(3),X(4),X(5),(float *)out->data, \
        out->src[2]->ne[2],out->src[0]->nb[2]/4,out->src[2]->nb[2]/4,1.0f/sqrtf(128.0f))
    switch(which){
    case 1:RUN(2,1);break;
    case 2:RUN(4,1);break;
    case 3:RUN(8,1);break;
    case 4:RUN(4,2);break;
    case 5:RUN(2,2);break;
    case 6:RUN(4,4);break;
    case 7:RUN(2,4);break;
    case 8:RUN(8,2);break;
    }
#undef RUN
#undef X
    CUDA_CHECK(cudaGetLastError());
}
}
