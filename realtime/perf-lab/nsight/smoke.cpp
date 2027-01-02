// Small CUDA trace check, does not touch the model.
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <cstdio>
#include <unistd.h>

#define TRY(cmd) do { auto err = (cmd); if (err != cudaSuccess) { \
  std::fprintf(stderr, "%s failed: %s\n", #cmd, cudaGetErrorString(err)); return 1; } } while (0)

int main() {
    unsigned char *buf = nullptr;
    unsigned char host[8192] = {};
    TRY(cudaMalloc(&buf, sizeof(host)));
    for (int i = 0; i < 40; ++i) {
        nvtxRangePushA("smoke");
        TRY(cudaMemset(buf, 1, sizeof(host)));
        TRY(cudaMemcpy(host, buf, sizeof(host), cudaMemcpyDeviceToHost));
        TRY(cudaMemcpy(buf, host, sizeof(host), cudaMemcpyHostToDevice));
        TRY(cudaDeviceSynchronize());
        nvtxRangePop();
        usleep(50000);
    }
    TRY(cudaFree(buf));
}
