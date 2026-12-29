// OMNI EXTENSION: device preprocessing kernels for the MiniCPM VPM path.
// Kept in a dedicated translation unit; all kernels run on the backend stream.
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "common.cuh"

#include <cstdint>

static ggml_backend_cuda_context * vision_cuda_ctx(ggml_backend_t backend) {
    GGML_ASSERT(backend != nullptr);
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    return ctx;
}

void ggml_backend_cuda_vision_upload(ggml_backend_t backend, void * dst_dev, const void * src_host, size_t nbytes) {
    auto * ctx = vision_cuda_ctx(backend);
    cudaStream_t stream = ctx->stream();
    CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_host, nbytes, cudaMemcpyHostToDevice, stream));
}

void ggml_backend_cuda_vision_copy_device(ggml_backend_t backend, void * dst_dev, const void * src_dev, size_t nbytes) {
    auto * ctx = vision_cuda_ctx(backend);
    cudaStream_t stream = ctx->stream();
    CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_dev, nbytes, cudaMemcpyDeviceToDevice, stream));
}

void ggml_backend_cuda_vision_download(ggml_backend_t backend, void * dst_host, const void * src_dev, size_t nbytes) {
    auto * ctx = vision_cuda_ctx(backend);
    cudaStream_t stream = ctx->stream();
    CUDA_CHECK(cudaMemcpyAsync(dst_host, src_dev, nbytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

static __device__ __forceinline__ uint8_t vision_clip8(int32_t v) {
    constexpr int precision_bits = 22;
    if (v >= (1 << (precision_bits + 8))) {
        return 255;
    }
    if (v <= 0) {
        return 0;
    }
    return (uint8_t) (v >> precision_bits);
}

// Horizontal pass: HWC u8 src -> planar u8 [3][in_h][out_w].
static __global__ void vision_pil_resize_h_kernel(
        const uint8_t * __restrict__ src,
        uint8_t * __restrict__ dst,
        const int32_t * __restrict__ bounds,
        const int32_t * __restrict__ kk,
        int in_w, int in_h, int out_w, int ksize) {
    const int64_t total = (int64_t) 3 * out_w * in_h;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int x = (int) (idx % out_w);
    const int64_t t = idx / out_w;
    const int y = (int) (t % in_h);
    const int c = (int) (t / in_h);

    const int xmin = bounds[2 * x];
    const int xmax = bounds[2 * x + 1];
    const int32_t * k = kk + (int64_t) x * ksize;
    const uint8_t * row = src + ((int64_t) y * in_w) * 3 + c;
    int32_t ss = 1 << 21;
    for (int i = 0; i < xmax; i++) {
        ss += (int32_t) row[(int64_t) (xmin + i) * 3] * k[i];
    }
    dst[idx] = vision_clip8(ss);
}

// Vertical pass: planar u8 [3][in_h][out_w] -> planar u8 [3][out_h][out_w].
static __global__ void vision_pil_resize_v_kernel(
        const uint8_t * __restrict__ src,
        uint8_t * __restrict__ dst,
        const int32_t * __restrict__ bounds,
        const int32_t * __restrict__ kk,
        int in_h, int out_w, int out_h, int ksize) {
    const int64_t total = (int64_t) 3 * out_h * out_w;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int x = (int) (idx % out_w);
    const int64_t t = idx / out_w;
    const int y = (int) (t % out_h);
    const int c = (int) (t / out_h);

    const int ymin = bounds[2 * y];
    const int ymax = bounds[2 * y + 1];
    const int32_t * k = kk + (int64_t) y * ksize;
    const uint8_t * plane = src + (int64_t) c * in_h * out_w + x;
    int32_t ss = 1 << 21;
    for (int i = 0; i < ymax; i++) {
        ss += (int32_t) plane[(int64_t) (ymin + i) * out_w] * k[i];
    }
    dst[idx] = vision_clip8(ss);
}

void ggml_backend_cuda_vision_resize_pil(
        ggml_backend_t backend,
        const uint8_t * src_dev, int in_w, int in_h,
        uint8_t * tmp_dev, uint8_t * dst_dev, int out_w, int out_h,
        const int32_t * bounds_h_host, const int32_t * kk_h_host, int ksize_h,
        const int32_t * bounds_v_host, const int32_t * kk_v_host, int ksize_v,
        void * scratch_dev, size_t scratch_bytes) {
    auto * ctx = vision_cuda_ctx(backend);
    cudaStream_t stream = ctx->stream();

    auto align256 = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    const size_t bh_bytes = (size_t) 2 * out_w * sizeof(int32_t);
    const size_t kh_bytes = (size_t) out_w * ksize_h * sizeof(int32_t);
    const size_t bv_bytes = (size_t) 2 * out_h * sizeof(int32_t);
    const size_t kv_bytes = (size_t) out_h * ksize_v * sizeof(int32_t);
    const size_t off_bh = 0;
    const size_t off_kh = align256(off_bh + bh_bytes);
    const size_t off_bv = align256(off_kh + kh_bytes);
    const size_t off_kv = align256(off_bv + bv_bytes);
    const size_t need  = off_kv + kv_bytes;
    GGML_ASSERT(scratch_dev != nullptr && scratch_bytes >= need);

    char * scratch = (char *) scratch_dev;
    CUDA_CHECK(cudaMemcpyAsync(scratch + off_bh, bounds_h_host, bh_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(scratch + off_kh, kk_h_host, kh_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(scratch + off_bv, bounds_v_host, bv_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(scratch + off_kv, kk_v_host, kv_bytes, cudaMemcpyHostToDevice, stream));

    const int block = 256;
    const int64_t total_h = (int64_t) 3 * out_w * in_h;
    vision_pil_resize_h_kernel<<<(unsigned) ((total_h + block - 1) / block), block, 0, stream>>>(
        src_dev, tmp_dev,
        (const int32_t *) (scratch + off_bh), (const int32_t *) (scratch + off_kh),
        in_w, in_h, out_w, ksize_h);
    CUDA_CHECK(cudaGetLastError());

    const int64_t total_v = (int64_t) 3 * out_h * out_w;
    vision_pil_resize_v_kernel<<<(unsigned) ((total_v + block - 1) / block), block, 0, stream>>>(
        tmp_dev, dst_dev,
        (const int32_t *) (scratch + off_bv), (const int32_t *) (scratch + off_kv),
        in_h, out_w, out_h, ksize_v);
    CUDA_CHECK(cudaGetLastError());
}

// Crop + normalize (LUT) + patch pack into [C][14][total_tokens*14].
static __global__ void vision_pack_chunk_kernel(
        const uint8_t * __restrict__ img,
        int img_w, int img_h,
        int crop_x, int crop_y, int chunk_w, int chunk_h,
        const float * __restrict__ lut,
        float * __restrict__ packed,
        int total_tokens, int patch_offset, int patch_x) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) chunk_w * chunk_h;
    if (idx >= total) {
        return;
    }
    const int x = (int) (idx % chunk_w);
    const int y = (int) (idx / chunk_w);
    const int r = y / 14;
    const int wr = y % 14;

    // img is planar u8 [3][img_h][img_w]
    const int64_t src_off = (int64_t) (crop_y + y) * img_w + (crop_x + x);
    const int64_t plane = (int64_t) img_h * img_w;
    const uint8_t r8 = img[0 * plane + src_off];
    const uint8_t g8 = img[1 * plane + src_off];
    const uint8_t b8 = img[2 * plane + src_off];

    const int64_t W = (int64_t) total_tokens * 14;
    const int64_t dst_col = (int64_t) patch_offset * 14 + (int64_t) r * patch_x * 14 + x;
    const int64_t base = (int64_t) wr * W + dst_col;
    packed[0 * 14 * W + base] = lut[0 * 256 + r8];
    packed[1 * 14 * W + base] = lut[1 * 256 + g8];
    packed[2 * 14 * W + base] = lut[2 * 256 + b8];
    GGML_UNUSED(patch_x);
}

void ggml_backend_cuda_vision_pack_chunk(
        ggml_backend_t backend,
        const uint8_t * img_dev, int img_w, int img_h,
        int crop_x, int crop_y, int chunk_w, int chunk_h,
        const float * lut_dev,
        float * packed_dev,
        int total_tokens, int patch_offset, int patch_x, int patch_y) {
    auto * ctx = vision_cuda_ctx(backend);
    cudaStream_t stream = ctx->stream();
    GGML_UNUSED(patch_y);
    const int64_t total = (int64_t) chunk_w * chunk_h;
    const int block = 256;
    vision_pack_chunk_kernel<<<(unsigned) ((total + block - 1) / block), block, 0, stream>>>(
        img_dev, img_w, img_h, crop_x, crop_y, chunk_w, chunk_h,
        lut_dev, packed_dev, total_tokens, patch_offset, patch_x);
    CUDA_CHECK(cudaGetLastError());
}
