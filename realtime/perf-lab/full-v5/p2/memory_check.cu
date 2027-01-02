// Short correctness test. No changes to power, clocks or driver profiles.
// Fill 10 GiB with CUDA, copy each block back and verify all words on CPU.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
#define CUDA(f) do {auto rc=(f);if(rc!=cudaSuccess){fprintf(stderr,"%s: %s\n",#f,cudaGetErrorString(rc));return 2;}}while(0)
using u32=uint32_t;
constexpr size_t GiB=1ull<<30, part=GiB/8, words=part/4, count=80;
__host__ __device__ inline u32 pattern(u32 n,int pass){
    switch(pass){
        case 0: return 0u;
        case 1: return ~0u;
        case 2: return 0xaaaaaaaaU;
        case 3: return 0x55555555U;
        case 4: return n;
        case 5: return ~n;
        default: {
            u32 val=n*0x9e3779b9U + u32(pass/2)*0x1f123bb5U;
            val ^= val >> 15;
            val *= 0x85ebca6bU;
            return pass%2 ? ~val : val;
        }
    }
}
__global__ void fill_part(u32 *p,u32 base,int pass){
    u32 k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<words)p[k]=pattern(base+k,pass);
}
int main(){
    size_t freeb,total;
    CUDA(cudaMemGetInfo(&freeb,&total));
    printf("free before allocation: %zu MiB\n",freeb>>20);
    if(freeb<count*part+2*GiB){fprintf(stderr,"Insufficient headroom\n");return 3;}
    u32 *gpu[count],*host;
    CUDA(cudaMallocHost(&host,part));
    for(auto &g:gpu) {CUDA(cudaMalloc(&g,part));}
    auto start=std::chrono::steady_clock::now();
    for(int pass=0;pass<12;pass++){
        for(unsigned b=0;b<count;b++){
            fill_part<<<(words+255)/256,256>>>(gpu[b],u32(b*words),pass);
            CUDA(cudaGetLastError());
        }
        CUDA(cudaDeviceSynchronize());
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        uint64_t bad=0;
        for(unsigned i=0;i<count;i++){
            unsigned b=pass%2 ? (count-1-i) : i;
            CUDA(cudaMemcpy(host,gpu[b],part,cudaMemcpyDeviceToHost));
            u32 base=u32(b*words);
            #pragma omp parallel for simd reduction(+:bad) num_threads(6)
            for(int k=0;k<int(words);k++)bad+=(host[k]!=pattern(base+u32(k),pass));
            if(bad){fprintf(stderr,"pass=%d block=%u mismatched_words=%llu\n",pass,b,(unsigned long long)bad);return 1;}
        }
        printf("pass=%d verified_GiB=%d mismatched_words=0 cumulative_seconds=%.3f\n",
            pass,10*(pass+1),std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
        fflush(stdout);
    }
    for(auto g:gpu){CUDA(cudaFree(g));}
    CUDA(cudaFreeHost(host));
    return 0;
}
