#include "conv-transpose-1d.cuh"

template <typename T>
static __device__ __forceinline__ float conv_transpose_1d_load_weight(const T * ptr, int idx);

template <>
__device__ __forceinline__ float conv_transpose_1d_load_weight<float>(const float * ptr, int idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float conv_transpose_1d_load_weight<half>(const half * ptr, int idx) {
    return __half2float(ptr[idx]);
}

template <typename T_w>
static  __global__ void conv_transpose_1d_kernel(
        const int s0, const int p0, const int d0, const int output_size,
        const int src0_ne0, const int src0_ne1, const int src0_ne2, const int src0_ne3,
        const int src1_ne0, const int src1_ne1, const int src1_ne2, const int src1_ne3,
        const int dst_ne0, const int dst_ne1, const int dst_ne2, const int dst_ne3,
        const T_w * src0, const float * src1,  float * dst) {
    int global_index = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_index >= output_size) {
        return;
    }

    int out_t = global_index % dst_ne0;
    int out_ch = (global_index / dst_ne0) % dst_ne1;
    int plane = global_index / (dst_ne0 * dst_ne1);

    float accumulator = 0;

    for (int c = 0; c < src0_ne2; c++) {
        int kernel_offset = src0_ne0 * (out_ch + src0_ne1 * c);
        int input_offset = src1_ne0 * (c + src1_ne1 * plane);

        for (int k = 0; k < src0_ne0; k++) {
            int input_numer = out_t + p0 - k*d0;
            if (input_numer < 0 || input_numer % s0 != 0) {
                continue;
            }

            int input_t = input_numer / s0;
            if (input_t >= src1_ne0) {
                continue;
            }

            accumulator += conv_transpose_1d_load_weight(src0, kernel_offset + k) * src1[input_offset + input_t];
        }
    }
    dst[global_index] = accumulator;
    GGML_UNUSED_VARS(src0_ne3, src1_ne2, src1_ne3, dst_ne2, dst_ne3);
}

// OMNI EXTENSION (O5 causal HiFT only, per backend opt-in via
// ggml_backend_cuda_set_conv_transpose_1d_ranged): same sums as
// conv_transpose_1d_kernel, but each output only visits the input positions that
// touch it (ceil(K/s0) of them) instead of testing all src1 positions. The terms
// are added in the same order (c outer, k ascending, i.e. i descending), so the
// result is bit-identical; the istft overlap-add (K=16, s0=4, ~4k frames) drops
// from ~1 ms to a few microseconds. p0 and d0 must be 0 and 1 (always true for
// the callers here).
template <typename T_w>
static __global__ void conv_transpose_1d_ranged_kernel(
        const int s0, const int output_size,
        const int src0_ne0, const int src0_ne1, const int src0_ne2,
        const int src1_ne0, const int src1_ne1,
        const int dst_ne0, const int dst_ne1,
        const T_w * src0, const float * src1, float * dst) {
    const int global_index = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_index >= output_size) {
        return;
    }
    const int out_t  = global_index % dst_ne0;
    const int out_ch = (global_index / dst_ne0) % dst_ne1;
    const int plane  = global_index / (dst_ne0 * dst_ne1);
    // inputs i with 0 <= out_t - i*s0 < src0_ne0
    const int i_begin = out_t >= src0_ne0 ? (out_t - src0_ne0) / s0 + 1 : 0;
    const int i_end   = min(out_t / s0 + 1, src1_ne0);
    float accumulator = 0;
    for (int c = 0; c < src0_ne2; c++) {
        const int kernel_offset = src0_ne0 * (out_ch + src0_ne1 * c);
        const int input_offset  = src1_ne0 * (c + src1_ne1 * plane);
        // i descending visits k = out_t - i*s0 ascending, the order of the stock kernel
        for (int i = i_end - 1; i >= i_begin; i--) {
            const int weight_idx = out_t - i * s0;
            accumulator += conv_transpose_1d_load_weight(src0, kernel_offset + weight_idx) * src1[input_offset + i];
        }
    }
    dst[global_index] = accumulator;
}

template <typename T_w>
static void conv_transpose_1d_cuda(
        const int s0, const int p0, const int d0, const int output_size,
        const int src0_ne0, const int src0_ne1, const int src0_ne2, const int src0_ne3,
        const int src1_ne0, const int src1_ne1, const int src1_ne2, const int src1_ne3,
        const int dst_ne0, const int dst_ne1, const int dst_ne2, const int dst_ne3,
        const T_w * src0, const float * src1, float * dst,
        bool ranged, cudaStream_t stream) {

    const int num_blocks = (output_size + CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE - 1) / CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE;
    if (ranged && p0 == 0 && d0 == 1) {
        conv_transpose_1d_ranged_kernel<T_w><<<num_blocks, CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE, 0, stream>>>(
            s0, output_size, src0_ne0, src0_ne1, src0_ne2, src1_ne0, src1_ne1,
            dst_ne0, dst_ne1, src0, src1, dst);
        return;
    }

    conv_transpose_1d_kernel<T_w><<<num_blocks, CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE, 0, stream>>>(
        s0, p0, d0, output_size,
        src0_ne0, src0_ne1, src0_ne2, src0_ne3,
        src1_ne0, src1_ne1, src1_ne2, src1_ne3,
        dst_ne0,  dst_ne1,  dst_ne2,  dst_ne3,
        src0, src1, dst);
}

void ggml_cuda_op_conv_transpose_1d(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const float * src1_d = (const float *)src1->data;

    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));

    const int32_t * opts = (const int32_t *)dst->op_params;

    const int s0 = opts[0];
    const int p0 = 0;//opts[3];
    const int d0 = 1;//opts[4];

    const int64_t output_size = ggml_nelements(dst);

    if (src0->type == GGML_TYPE_F16) {
        conv_transpose_1d_cuda<half>(s0, p0, d0, (int) output_size,
            src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
            src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
            dst->ne[0],  dst->ne[1],  dst->ne[2],  dst->ne[3],
            (const half *) src0->data, src1_d, dst_d, ctx.conv_transpose_1d_ranged, stream);
        return;
    }

    conv_transpose_1d_cuda<float>(s0, p0, d0, (int) output_size,
        src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
        src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
        dst->ne[0],  dst->ne[1],  dst->ne[2],  dst->ne[3],
        (const float *) src0->data, src1_d, dst_d, ctx.conv_transpose_1d_ranged, stream);
}
