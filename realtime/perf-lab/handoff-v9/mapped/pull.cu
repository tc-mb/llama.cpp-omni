// One-token MiniCPM expert input handoff. The caller validates sizes, layouts
// and ownership. No pointer to model storage is retained across invocations.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr unsigned activation = 8192;
constexpr unsigned side = 32;
constexpr unsigned bytes = activation + 2 * side;
constexpr unsigned threads = 128;
constexpr unsigned blocks = activation / (threads * sizeof(uint4));
static_assert(blocks * threads * sizeof(uint4) == activation);

// Cacheable mapped host memory: the CPU reads all three slices immediately.
// Keep adjacent lanes writing adjacent words, including the two small tails.
__global__ void pack(const uint4 *a, const unsigned *b, const unsigned *c,
                     unsigned char *dst) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    reinterpret_cast<uint4 *>(dst)[i] = a[i];
    if (i < 16) {
        const unsigned value = i < 8 ? b[i] : c[i - 8];
        reinterpret_cast<unsigned *>(dst + activation)[i] = value;
    }
}

void check(CUresult rc, const char *where) {
    if (rc == CUDA_SUCCESS) return;
    const char *name = nullptr;
    if (cuGetErrorName(rc, &name) != CUDA_SUCCESS) name = "unknown error";
    std::fprintf(stderr, "[h9] %s: %s (%d)\n", where, name, int(rc));
    std::abort();
}

void check(cudaError_t rc, const char *where) {
    if (rc == cudaSuccess) return;
    std::fprintf(stderr, "[h9] %s: %s (%d)\n", where, cudaGetErrorString(rc), int(rc));
    std::abort();
}

// Each scheduler thread owns at most one buffer. Context identity includes
// the device and survives neither a CUDA device reset nor context recycling.
struct Scratch {
    CUcontext owner = nullptr;
    unsigned long long id = 0;
    unsigned char *host = nullptr;
    CUdeviceptr mapped = 0;

    void release() {
        if (!host) return;
        auto *ptr = host;
        host = nullptr;
        mapped = 0;
        unsigned long long live_id = 0;
        CUresult rc = cuCtxGetId(owner, &live_id);
        // A destroyed context has already released its allocations. Never
        // try to free an address now belonging to a replacement context.
        if (rc == CUDA_ERROR_DEINITIALIZED || rc == CUDA_ERROR_INVALID_CONTEXT ||
            rc == CUDA_ERROR_CONTEXT_IS_DESTROYED) return;
        check(rc, "check scratch owner");
        if (id != live_id) return;
        check(cuCtxPushCurrent(owner), "push scratch owner");
        check(cuMemFreeHost(ptr), "free scratch");
        CUcontext popped;
        check(cuCtxPopCurrent(&popped), "pop scratch owner");
    }

    ~Scratch() { release(); }

    bool prepare(CUcontext ctx, unsigned long long current_id) {
        if (ctx == owner && id == current_id) return mapped != 0;
        release();
        owner = ctx;
        id = current_id;
        CUdevice dev;
        int supported;
        check(cuCtxGetDevice(&dev), "get device");
        check(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
                                   dev), "check host mapping");
        if (!supported) return false;
        void *ptr = nullptr;
        CUresult rc = cuMemHostAlloc(&ptr, bytes, CU_MEMHOSTALLOC_DEVICEMAP);
        if (rc == CUDA_ERROR_OUT_OF_MEMORY || rc == CUDA_ERROR_NOT_SUPPORTED) return false;
        check(rc, "allocate scratch");
        host = static_cast<unsigned char *>(ptr);
        rc = cuMemHostGetDevicePointer(&mapped, host, 0);
        if (rc == CUDA_ERROR_NOT_SUPPORTED || rc == CUDA_ERROR_OUT_OF_MEMORY ||
            rc == CUDA_ERROR_INVALID_VALUE) {
            release();
            return false;
        }
        check(rc, "map scratch");
        return true;
    }
};
} // namespace

// a/b/c: contiguous 8192/32/32 bytes on the stream's current CUDA device.
// x/y/z: corresponding writable CPU ranges. The supplied stream must be the
// graph's compute stream. Return 0 ONLY before launch, 1 after host writeback.
extern "C" __attribute__((visibility("default")))
int h9_pull(void *stream, const void *a, const void *b, const void *c,
            void *x, void *y, void *z) {
    if (!stream || !a || !b || !c || !x || !y || !z ||
        (reinterpret_cast<std::uintptr_t>(a) & 15u) ||
        ((reinterpret_cast<std::uintptr_t>(b) | reinterpret_cast<std::uintptr_t>(c)) & 3u))
        return 0;
    auto s = static_cast<cudaStream_t>(stream);
    if (s == cudaStreamLegacy || s == cudaStreamPerThread) return 0;
    CUcontext ctx, stream_ctx;
    check(cuCtxGetCurrent(&ctx), "get current context");
    if (!ctx) return 0;
    check(cuStreamGetCtx(s, &stream_ctx), "get stream context");
    if (ctx != stream_ctx) return 0;
    CUstreamCaptureStatus capture;
    check(cuStreamIsCapturing(s, &capture), "check capture");
    if (capture != CU_STREAM_CAPTURE_STATUS_NONE) return 0;
    unsigned long long id;
    check(cuCtxGetId(ctx, &id), "get context id");
    static thread_local Scratch scratch;
    if (!scratch.prepare(ctx, id)) return 0;

    pack<<<blocks, threads, 0, s>>>(static_cast<const uint4 *>(a),
                                    static_cast<const unsigned *>(b),
                                    static_cast<const unsigned *>(c),
                                    reinterpret_cast<unsigned char *>(scratch.mapped));
    check(cudaGetLastError(), "launch pack");
    check(cudaStreamSynchronize(s), "complete pack");
    std::memcpy(x, scratch.host, activation);
    std::memcpy(y, scratch.host + activation, side);
    std::memcpy(z, scratch.host + activation + side, side);
    return 1;
}
