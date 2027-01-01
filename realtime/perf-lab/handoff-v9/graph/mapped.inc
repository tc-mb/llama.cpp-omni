// Capture only kernels, including the transfers. All host pointers were
// allocated via cudaMallocHost and are addressable on the current device.
namespace h9_graph {
__global__ void upload(const uint4 *src,uint4 *dst){
    int i=blockIdx.x*128+threadIdx.x;
    dst[i]=src[i];
}
__global__ void download(const uint4 *src,const unsigned *ids,const unsigned *weights,
                         uint4 *dst,unsigned *cpu_ids,unsigned *cpu_weights) {
    int i=blockIdx.x*128+threadIdx.x;
    dst[i]=src[i];
    if(i<8) {
        cpu_ids[i]=ids[i];
        cpu_weights[i]=weights[i];
    }
}
static bool pinned_alias(void *&p) {
    if(!p) return true;
    void *device=nullptr;
    auto err=cudaHostGetDevicePointer(&device,p,0);
    if(err==cudaErrorInvalidValue || err==cudaErrorNotSupported) {
        cudaGetLastError();
        return false;
    }
    CUDA_CHECK(err);
    p=device;
    return device!=nullptr;
}
}
