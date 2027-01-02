// SM89 MiniCPM-o 5.5 pruned router. Included by a private copy of topk-moe.cu.
#include <atomic>
#include <cstdlib>

static std::atomic<unsigned long long> pruned_topk_enqueued{0};
extern "C" __attribute__((visibility("default"))) unsigned long long ggml_minicpm_topk_launch_count();
extern "C" unsigned long long ggml_minicpm_topk_launch_count() {
    return pruned_topk_enqueued.load(std::memory_order_relaxed);
}

static bool use_pruned_topk(const ggml_tensor * softmax, const ggml_tensor * ids,
                            const ggml_tensor * scores, const ggml_tensor * weights) {
    const char * enabled = std::getenv("GGML_CUDA_MINICPM_TOPK");
    if (!enabled || enabled[0] != '1' || enabled[1] != 0 ||
        softmax->op != GGML_OP_SOFT_MAX || scores != softmax->src[0] ||
        scores->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || !ids->src[0] || ids->src[0]->op != GGML_OP_ARGSORT ||
        ids->src[0]->op_params[0] != GGML_SORT_ORDER_DESC || ids->src[0]->src[0] != softmax) {
        return false;
    }
    const int64_t ne = scores->ne[0], nr = scores->ne[1];
    return 128 < ne && ne < 256 && 0 < nr && nr <= 512 && ggml_nrows(scores) == nr &&
           ids->ne[0] == 8 && ggml_nrows(ids) == nr && ids->nb[0] == sizeof(int32_t) &&
           ids->nb[1] == size_t(ne) * sizeof(int32_t) && weights->ne[0] == 1 &&
           weights->ne[1] == 8 && weights->ne[2] == nr && weights->ne[3] == 1;
}

// Match stock argsort.cu's descending bitonic network. Strict comparisons retain
// each pair on a tie. Choosing the lowest expert ID on ties would be different.
// Warp-local stages operate in registers; only cross-warp stages need barriers.
static __global__ __launch_bounds__(256) void minicpm_topk8(
        const float * logits, int32_t * ids, float * weights, int ne,
        bool norm, float lo, float hi, float scale) {
    const int t = threadIdx.x;
    const int row = blockIdx.x;
    __shared__ float sm_max[8], sm_sum[8];
    __shared__ float cross_v[256];
    __shared__ int cross_i[256];

    // Preserve softmax.cu's block size, FP32 evaluation order and row stride.
    float v = t < ne ? logits[row*ne + t] : -INFINITY;
    const float mx = block_reduce<block_reduce_method::MAX, 256>(v, sm_max);
    const float e = t < ne ? expf(v - mx) : 0.0f;
    const float sum = block_reduce<block_reduce_method::SUM, 256>(e, sm_sum);
    v = t < ne ? e * (1.0f / sum) : -INFINITY;
    int id = t;
#pragma unroll
    for (int k = 2; k <= 256; k *= 2) {
#pragma unroll
        for (int j = k / 2; j; j /= 2) {
            int other_id;
            float other_v;
            if (j >= 32) {
                cross_v[t] = v;
                cross_i[t] = id;
                __syncthreads();
                other_id = cross_i[t ^ j];
                other_v = cross_v[t ^ j];
                __syncthreads();
            } else {
                other_id = __shfl_xor_sync(0xffffffff, id, j);
                other_v = __shfl_xor_sync(0xffffffff, v, j);
            }
            const bool want_max = ((t & k) == 0) == ((t & j) == 0);
            // Use explicit validity to keep padding out even for NaN inputs.
            const bool swap = want_max ? (id >= ne || (other_id < ne && v < other_v))
                                       : (other_id >= ne || (id < ne && v > other_v));
            if (swap) {
                v = other_v;
                id = other_id;
            }
        }
    }
    if (t < 32) {
        const float mass = warp_reduce_sum(t < 8 ? v : 0.0f);
        if (t < 8) {
            ids[row*ne + t] = id;
            weights[row*8 + t] = (norm ? v / fminf(hi, fmaxf(lo, mass)) : v) * scale;
        }
    }
}
