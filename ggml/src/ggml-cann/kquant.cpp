#ifdef GGML_CANN_KQUANTS

#include "aclnn_ops.h"
#include "kquant-plan.h"

#include <aclnnop/aclnn_batch_matmul.h>
#include <aclnnop/aclnn_mm.h>

#include <algorithm>
#include <memory>

namespace {
using cann_kquant::tile;
constexpr int64_t max_elements = 64 * 1024 * 1024 / sizeof(float);

int plan_index(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q3_K: return 0;
        case GGML_TYPE_Q4_K: return 1;
        case GGML_TYPE_Q6_K: return 2;
        default:             return -1;
    }
}

void * device_plan(ggml_backend_cann_context & ctx, ggml_type type) {
    auto & cache = ctx.kquant_plans[plan_index(type)];
    if (!cache.cache) {
        auto table = std::make_unique<cann_kquant::plan>();
        cann_kquant::make_plan(*table, type);
        cache.size = sizeof(*table);
        ACL_CHECK(aclrtMalloc(&cache.cache, cache.size, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemcpy(cache.cache, cache.size, table.get(), cache.size, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    return cache.cache;
}

// All dimensions and strides here are in GGML order. The dequantized weight
// is [K,M] in memory and transposed only in the ACL tensor descriptor.
void multiply(ggml_backend_cann_context & ctx, void * weights, void * input, void * output,
              int64_t k, int64_t m, int64_t n, int64_t batches, size_t input_stride, size_t output_stride) {
    const int dims = batches == 1 ? 2 : 3;
    int64_t wn[] = {m, k, batches};
    int64_t xn[] = {k, n, batches};
    int64_t yn[] = {m, n, batches};
    size_t ws[] = {sizeof(float) * k, sizeof(float), sizeof(float) * k * m};
    size_t xs[] = {sizeof(float), input_stride, input_stride * n};
    size_t ys[] = {sizeof(float), output_stride, output_stride * n};
    auto w = ggml_cann_create_tensor(weights, ACL_FLOAT, sizeof(float), wn, ws, dims);
    auto x = ggml_cann_create_tensor(input,   ACL_FLOAT, sizeof(float), xn, xs, dims);
    auto y = ggml_cann_create_tensor(output,  ACL_FLOAT, sizeof(float), yn, ys, dims);
    if (batches == 1) {
        GGML_CANN_CALL_ACLNN_OP(ctx, Mm, x.get(), w.get(), y.get(), 0);
    } else {
        GGML_CANN_CALL_ACLNN_OP(ctx, BatchMatMul, x.get(), w.get(), y.get(), 0);
    }
}
} // namespace

bool ggml_cann_supports_kquant(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID && op->op != GGML_OP_GET_ROWS) {
        return false;
    }
    const auto * w = op->src[0];
    const auto * x = op->src[1];
    // A prefix microbatch can request zero output rows. CANN already skips
    // empty nodes; rejecting them would copy the entire output head to CPU.
    if (plan_index(w->type) < 0 || op->type != GGML_TYPE_F32 || ggml_is_empty(w) || !ggml_is_contiguous(op) ||
        w->nb[0] != ggml_type_size(w->type) || w->nb[1] != ggml_row_size(w->type, w->ne[0]) ||
        w->ne[3] != 1 || w->ne[0] > max_elements / 8) {
        return false;
    }
    const int64_t k = w->ne[0];
    if (op->op == GGML_OP_GET_ROWS) {
        return ggml_is_matrix(w) && k % tile == 0 && ggml_is_vector(x) && x->type == GGML_TYPE_I32 &&
               ggml_is_contiguous(x) && w->ne[1] <= INT32_MAX && ggml_nelements(op) <= UINT32_MAX;
    }
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || (k * w->ne[1]) % tile != 0) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        return ggml_is_matrix(w) && ggml_is_matrix(x);
    }
    const auto * ids = op->src[2];
    return w->ne[2] <= INT32_MAX && w->nb[2] >= w->nb[1] * w->ne[1] && k * w->ne[1] <= max_elements &&
           ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && ids->nb[1] % sizeof(int32_t) == 0 &&
           (x->ne[1] == 1 || x->ne[1] == ids->ne[0]);
}

void ggml_cann_compute_kquant(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    auto * w = dst->src[0];
    auto * x = dst->src[1];
    const int64_t k = w->ne[0];
    const int64_t m = w->ne[1];
    const uint32_t bytes = ggml_type_size(w->type);
    void * map = device_plan(ctx, w->type);
    if (dst->op == GGML_OP_GET_ROWS) {
        ggml_cann_unpack_k(ctx.stream(), map, w->data, x->data, dst->data, bytes, k / tile, x->ne[0], m, w->nb[1],
                           ctx.kquant_vector_cores);
        return;
    }
    if (dst->op == GGML_OP_MUL_MAT) {
        // Chunk the vocabulary projection without materializing the full F32 output head.
        const int64_t rows = std::min(m, max_elements / k / 8 * 8);
        ggml_cann_pool_alloc work(ctx.pool(), rows * k * sizeof(float));
        for (int64_t row = 0; row < m; row += rows) {
            const int64_t count = std::min(rows, m - row);
            auto * src = static_cast<uint8_t *>(w->data) + row * w->nb[1];
            auto * out = static_cast<float *>(dst->data) + row;
            ggml_cann_unpack_k(ctx.stream(), map, src, nullptr, work.get(), bytes, count * k / tile, 1, 0, 0,
                               ctx.kquant_vector_cores);
            multiply(ctx, work.get(), x->data, out, k, count, x->ne[1], 1, x->nb[1], dst->nb[1]);
        }
        return;
    }

    // Read routing IDs on the device. A row can be a narrow top-k view into
    // a full argsort. The family view's data already includes its LES offset.
    auto * ids = dst->src[2];
    const int64_t group = std::min(ids->ne[0], max_elements / (k * m));
    ggml_cann_pool_alloc work(ctx.pool(), group * k * m * sizeof(float));
    for (int64_t t = 0; t < ids->ne[1]; ++t) {
        for (int64_t start = 0; start < ids->ne[0]; start += group) {
            const int64_t count = std::min(group, ids->ne[0] - start);
            auto * indices = static_cast<uint8_t *>(ids->data) + t * ids->nb[1] + start * ids->nb[0];
            auto * in = static_cast<uint8_t *>(x->data) + t * x->nb[2];
            auto * out = static_cast<uint8_t *>(dst->data) + t * dst->nb[2] + start * dst->nb[1];
            ggml_cann_unpack_k(ctx.stream(), map, w->data, indices, work.get(), bytes, k * m / tile, count,
                               w->ne[2], w->nb[2], ctx.kquant_vector_cores);
            if (x->ne[1] == 1) {
                // Gate/up share the same activation across the selected experts.
                multiply(ctx, work.get(), in, out, k, count * m, 1, 1, x->nb[1], dst->nb[1] * count);
            } else {
                // Down uses the corresponding activation in each slot, not the expert ID.
                multiply(ctx, work.get(), in + start * x->nb[1], out, k, m, 1, count, x->nb[1], dst->nb[1]);
            }
        }
    }
}
#endif // GGML_CANN_KQUANTS
