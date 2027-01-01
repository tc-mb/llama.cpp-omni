#pragma once

#include "mmq.cuh"
#include <cstdio>
#include <cstring>
#include <cstdlib>

// SM89, top-8 MiniCPM-o prefill. The caller has already sorted expert IDs
// and quantized the corresponding rows, just as it does for stock MMQ.
// One CTA handles one expert, one output-row tile, and up to W routed tokens.
template<ggml_type type, int W>
static __global__ __launch_bounds__(256, 1) void minicpm_mmq(const mmq_args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    constexpr int Y = get_mmq_y_device();
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    static_assert(Y == 128 && W <= 32 && W % 8 == 0);
    const int * bounds = a.expert_bounds;
    const int lane = threadIdx.x;
    const int tile = blockIdx.y;
    const int n = a.nchannels_x;

    // P(e) = e + floor(bounds[e]/W). P(e+1) - P(e) covers
    // ceil(expert_count[e]/W) tiles with at most one empty tile.
    // Find the last P(e) <= tile via a two-level warp search. No host
    // rendezvous, prefix-scan launch or persistent workspace is needed.
    const int group = 8 * lane;
    const bool hit_group = group < n && group + bounds[group]/W <= tile;
    const int first = (__popc(__ballot_sync(0xffffffffu, hit_group)) - 1) * 8;
    const int item = first + lane;
    const bool hit = lane < 8 && item < n && item + bounds[item]/W <= tile;
    const int e = first + __popc(__ballot_sync(0xffffffffu, hit)) - 1;
    const int lo = bounds[e];
    const int begin = lo + (tile - e - lo/W) * W;
    const int count = bounds[e + 1] - begin;
    if (count <= 0) {
        return;
    }

    extern __shared__ int minicpm_shared[];
    if (threadIdx.y == 0 && lane < W && lane < count) {
        minicpm_shared[lane] = a.ids_dst[begin + lane];
    }
    __syncthreads();
    const int row = blockIdx.x * Y;
    const int x = e * a.stride_channel_x + row * a.stride_row_x;
    const int y = begin * (sizeof(block_q8_1_mmq) / sizeof(int));
    // Reuse GGML's exact Q4_K/Q6_K unpack, tensor core dot product and
    // masked scatter. No change to routing, quantization, or KV semantics.
    mul_mat_q_process_tile<type, W, false, false>(
        a.x, x, a.y + y, minicpm_shared, a.dst + row, nullptr,
        a.stride_row_x, a.ncols_y, a.nrows_dst, Y - 1, count - 1, 0, a.ncols_x / qk);
#else
    GGML_UNUSED(a);
#endif
}

template<ggml_type type, int W>
static bool minicpm_launch_mmq(const mmq_args & a, cudaStream_t stream, int cc) {
    constexpr int Y = 128;
    const size_t shared = mmq_get_nbytes_shared<type>(W, Y, cc, 32, 8);
    if (shared > 48 * 1024) {
        return false;
    }
    if (std::getenv("GGML_CUDA_MINICPM_LOG")) {
        static const bool logged = [] {
            std::fprintf(stderr, "minicpm_mmq type=%s W=%d\n", ggml_type_name(type), W);
            return true;
        }();
        (void) logged;
    }
    const dim3 blocks(a.nrows_x / Y, a.nchannels_x + a.ncols_dst / W);
    minicpm_mmq<type, W><<<blocks, dim3(32, 8), shared, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool minicpm_try_mmq(const mmq_args & a, cudaStream_t stream, int cc) {
    if (cc != 890 || ggml_cuda_highest_compiled_arch(cc) != 890 ||
        !a.ids_dst || !a.expert_bounds || a.nchannels_x < 128 || a.nchannels_x > 256 ||
        a.nchannels_x != a.nchannels_y || a.nsamples_x != 1 || a.nsamples_y != 1 ||
        a.ncols_max < 9 || a.ncols_max > 512 || a.ncols_dst != 8 * a.ncols_max ||
        a.ncols_y != a.ncols_dst || a.nrows_dst != a.nrows_x ||
        !((a.ncols_x == 2048 && a.nrows_x == 512) || (a.ncols_x == 512 && a.nrows_x == 2048)) ||
        (a.type_x != GGML_TYPE_Q4_K && a.type_x != GGML_TYPE_Q6_K)) {
        return false;
    }

    const char * mode = std::getenv("GGML_CUDA_MINICPM_MMQ");
    if (!mode) {
        return false;
    }
    const bool q4 = a.type_x == GGML_TYPE_Q4_K;
    if (std::strcmp(mode, "8") == 0) {
        return q4 ? minicpm_launch_mmq<GGML_TYPE_Q4_K, 8>(a, stream, cc)
                  : minicpm_launch_mmq<GGML_TYPE_Q6_K, 8>(a, stream, cc);
    }
    if (std::strcmp(mode, "16") == 0) {
        return q4 ? minicpm_launch_mmq<GGML_TYPE_Q4_K, 16>(a, stream, cc)
                  : minicpm_launch_mmq<GGML_TYPE_Q6_K, 16>(a, stream, cc);
    }
    if (std::strcmp(mode, "32") == 0) {
        return q4 ? minicpm_launch_mmq<GGML_TYPE_Q4_K, 32>(a, stream, cc)
                  : minicpm_launch_mmq<GGML_TYPE_Q6_K, 32>(a, stream, cc);
    }
    return false;
}
