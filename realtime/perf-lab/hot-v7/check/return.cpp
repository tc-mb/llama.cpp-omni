#include <cuda_runtime_api.h>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#include "../runtime/api.h"
#include "../runtime/layout.h"
#define GPU(op) do{auto err=op;if(err){fprintf(stderr,"error=%d %s\n",int(err),#op);exit(2);}}while(0)
int main(){
    constexpr int W=2048;
    std::vector<float> input(1024*W),result(1024*W),w(1024),cold(1024*W);
    std::mt19937 gen(73);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    for(auto &x:input)x=dist(gen);
    for(auto &x:cold)x=dist(gen);
    for(auto &x:w)x=.15f*(dist(gen)+1);
    float *d_in,*d_w,*d_res;int *d_meta;
    GPU(cudaMalloc((void**)&d_in,input.size()*4));GPU(cudaMalloc((void**)&d_w,w.size()*4));
    GPU(cudaMalloc((void**)&d_res,result.size()*4));GPU(cudaMalloc((void**)&d_meta,1024*12));
    GPU(cudaMemcpy(d_in,input.data(),input.size()*4,cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(d_w,w.data(),w.size()*4,cudaMemcpyHostToDevice));
    puts("mode,masks,hot_rows,sent_rows,values,unequal,abs_max,relative_l2");
    for(int mode=1;mode<=2;mode++){
        double diff=0,ref=0;float peak=0;int total=0,neq=0,hot=0,sent=0;
        for(int base=0;base<256;base+=128){
            int meta[3072],src[1024];H6Job j{};
            for(int t=0;t<128;t++)for(int r=0;r<8;r++){
                int k=t*8+r;
                j.cold[k]=((t+base)>>r)&1?-1:r;
                src[k]=j.cold[k]<0?j.count++:-1;
            }
            int n=h7_layout(j,result.data(),meta,128,mode);
            hot+=j.count;sent+=n;
            GPU(cudaMemcpy(d_meta,meta,n*12,cudaMemcpyHostToDevice));
            GPU(hot_v7_pack(nullptr,d_in,d_w,d_meta,n,d_res));
            GPU(cudaMemcpy(result.data(),d_res,n*W*4,cudaMemcpyDeviceToHost));
            for(int t=0;t<128;t++)for(int i=0;i<W;i++){
                unsigned m=j.prefix[t];
                float orig=0,alt=m?j.sum[t][i]:0;
                for(int r=0;r<8;r++){
                    int k=t*8+r;
                    float x=(src[k]>=0?input[src[k]*W+i]:cold[k*W+i])*w[k];
                    orig=r?orig+x:x;
                    if(((m>>r)&1)==0){
                        float z=(j.rows[k]?j.rows[k][i]:cold[k*W+i])*w[k];
                        alt=(r||m)?alt+z:z;
                    }
                }
                if(!std::isfinite(alt))abort();
                total++;neq+=memcmp(&orig,&alt,4)!=0;
                double delta=orig-alt;diff+=delta*delta;ref+=double(orig)*orig;
                peak=std::max(peak,fabsf(orig-alt));
            }
        }
        printf("%d,256,%d,%d,%d,%d,%.9g,%.9g\n",mode,hot,sent,total,neq,peak,sqrt(diff/ref));
        if(mode==1&&neq)return 1;
    }
    GPU(cudaFree(d_in));GPU(cudaFree(d_w));GPU(cudaFree(d_meta));GPU(cudaFree(d_res));
}
