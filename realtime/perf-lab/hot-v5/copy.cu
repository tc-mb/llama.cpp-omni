// H2D microbenchmark only. Full expert = two Q4_K matrices and one Q4_K or Q6_K.
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
using clock_type=std::chrono::steady_clock;
#define CHECK(x) do { auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#x,cudaGetErrorString(e));exit(1);} }while(0)
int main(){
    constexpr size_t n4=576*1024, n6=840*1024;
    constexpr int slots=8,ring=16;
    constexpr size_t stride=(2*n4+n6)*slots;
    std::vector<unsigned char> host(stride*ring);
    for(size_t i=0;i<host.size();++i)host[i]=(unsigned char)((i^(i>>19))*31);
    unsigned char *pin,*dev;
    CHECK(cudaMallocHost(&pin,stride)); CHECK(cudaMalloc(&dev,stride));
    cudaStream_t pipe;
    CHECK(cudaStreamCreateWithFlags(&pipe,cudaStreamNonBlocking));
    printf("q6_of_8,source,MiB,wall_p50_ms,wall_p95_ms,max_ms\n");
    for(int n:{0,2,8}) {
        size_t bytes=slots*3*n4+n*(n6-n4);
        for(int mode:{0,1,2}){
            std::vector<double> v;
            memcpy(pin,host.data(),bytes);
            for(int j=0;j<115;++j){
                unsigned char *src=host.data()+(j%ring)*stride;
                auto t=clock_type::now();
                size_t off=0;
                for(int k=0;k<slots;k++)for(int g=0;g<3;g++){
                    size_t len=(k<n && g==2)?n6:n4;
                    if(mode==1)memcpy(pin+off,src+off,len);
                    CHECK(cudaMemcpyAsync(dev+off,(mode==2?src:pin)+off,len,cudaMemcpyHostToDevice,pipe));
                    off+=len;
                }
                CHECK(cudaStreamSynchronize(pipe));
                if(j>=15)v.push_back(std::chrono::duration<double,std::milli>(clock_type::now()-t).count());
                if(off!=bytes)return 2;
            }
            std::vector<unsigned char> back(bytes);
            CHECK(cudaMemcpy(back.data(),dev,bytes,cudaMemcpyDeviceToHost));
            if(memcmp(back.data(),host.data()+(mode==0?0:114%ring)*stride,bytes))return 3;
            std::sort(v.begin(),v.end());
            printf("%d,%s,%.4f,%.4f,%.4f,%.4f\n",n,mode==0?"pinned":mode==1?"stage_then_async":"pageable",bytes/1048576.,(v[49]+v[50])/2,v[94],v.back());
        }
    }
    CHECK(cudaStreamDestroy(pipe));CHECK(cudaFree(dev));CHECK(cudaFreeHost(pin));
}
