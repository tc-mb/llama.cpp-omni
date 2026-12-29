#ifdef GGML_CANN_KQUANTS

#include "aclnn_ops.h"
#include "kquant-cache.h"
#include "kquant-plan.h"

#include <aclnnop/aclnn_batch_matmul.h>
#include <aclnnop/aclnn_copy.h>
#include <aclnnop/aclnn_mm.h>
#include <aclnnop/aclnn_reduce_sum.h>
#ifdef ASCEND_950PR
#    include <aclnnop/aclnn_index_select.h>
#endif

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
#ifdef ASCEND_950PR
    GGML_UNUSED(ctx);
    GGML_UNUSED(type);
    return nullptr;
#else
    auto & cache = ctx.kquant_plans[plan_index(type)];
    if (!cache.cache) {
        GGML_ASSERT(!ctx.capturing_graph);
        auto table = std::make_unique<cann_kquant::plan>();
        cann_kquant::make_plan(*table, type);
        cache.size = sizeof(*table);
        ACL_CHECK(aclrtMalloc(&cache.cache, cache.size, ACL_MEM_MALLOC_HUGE_FIRST));
        ACL_CHECK(aclrtMemcpy(cache.cache, cache.size, table.get(), cache.size, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    return cache.cache;
#endif
}

// All dimensions and strides here are in GGML order.
void multiply(ggml_backend_cann_context & ctx, void * weights, void * input, void * output,
              int64_t k, int64_t m, int64_t n, int64_t batches, size_t input_stride, size_t output_stride) {
#ifdef ASCEND_310P
    // Cube rejects KEEP_DTYPE for F32 on dav-2002. Broadcast the activation
    // across rows and reduce on the vector unit instead. Tile tokens as well
    // as rows to bound the product buffer independently of the prompt length.
    const size_t f = sizeof(float);
    const int64_t step = output_stride == f * m ? std::min(n, max_elements / (k * m * batches)) : 1;
    GGML_ASSERT(step > 0);
    ggml_cann_pool_alloc products(ctx.pool(), k * m * step * batches * f);
    // CANN 9.2.2 on 310P3 can write a partial final DMA block past the
    // result (e.g. K=4608, M=2656). Never reduce directly into a GGML
    // tensor: the next token or the next allocation can start there.
    ggml_cann_pool_alloc reduced(ctx.pool(), m * step * batches * f + 32);
    int64_t wn[] = {k, m, 1, batches};
    size_t ws[] = {f, f * k, f * k * m, f * k * m};
    auto w = ggml_cann_create_tensor(weights, ACL_FLOAT, f, wn, ws, 4);
    int64_t dim = 3;
    auto axis = ggml_cann_create_int_array(&dim, 1);
    for (int64_t t = 0; t < n; t += step) {
        const int64_t nt = std::min(step, n - t);
        int64_t xn[] = {k, 1, nt, batches};
        int64_t pn[] = {k, m, nt, batches};
        int64_t yn[] = {1, m, nt, batches};
        size_t xs[] = {f, f * k, input_stride, input_stride * n};
        size_t ps[] = {f, f * k, f * k * m, f * k * m * nt};
        size_t ys[] = {f, f, f * m, f * m * nt};
        auto x = ggml_cann_create_tensor(static_cast<uint8_t *>(input) + t * input_stride, ACL_FLOAT, f, xn, xs, 4);
        auto y = ggml_cann_create_tensor(reduced.get(), ACL_FLOAT, f, yn, ys, 4);
        auto p = ggml_cann_create_tensor(products.get(), ACL_FLOAT, f, pn, ps, 4);
        aclnn_mul(ctx, w.get(), x.get(), p.get());
        GGML_CANN_CALL_ACLNN_OP(ctx, ReduceSum, p.get(), axis.get(), true, ACL_FLOAT, y.get());
        // A token tile may cover only part of each independent batch.
        const int64_t copies = nt == n ? 1 : batches;
        const size_t bytes = m * nt * (batches / copies) * f;
        for (int64_t b = 0; b < copies; ++b) {
            auto * src = static_cast<uint8_t *>(reduced.get()) + b * bytes;
            auto * dst = static_cast<uint8_t *>(output) + (b * n + t) * output_stride;
            ACL_CHECK(aclrtMemcpyAsync(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx.stream()));
        }
    }
#else
    // The dequantized weight is transposed only in the ACL tensor descriptor.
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
#endif
}

#ifdef ASCEND_950PR
namespace few = cann_kquant::few_row;

// Both gathers run on the compute stream, outside the multiply loop. No
// unpacked weights need to survive either call, so IndexSelect can reuse work.
void select_rows(ggml_backend_cann_context & ctx, ggml_cann_pool_alloc & work, float * input, int32_t * indices,
                 float * output, int64_t width, int64_t rows, int64_t count) {
    int64_t in[]  = {width, rows};
    int64_t out[] = {width, count};
    size_t nb[]   = {sizeof(float), width * sizeof(float)};
    size_t ib[]   = {sizeof(int32_t)};
    auto src = ggml_cann_create_tensor(input, ACL_FLOAT, sizeof(float), in, nb, 2);
    auto ids = ggml_cann_create_tensor(indices, ACL_INT32, sizeof(int32_t), &count, ib, 1);
    auto dst = ggml_cann_create_tensor(output, ACL_FLOAT, sizeof(float), out, nb, 2);
    uint64_t size = 0;
    aclOpExecutor * executor = nullptr;
    ACL_CHECK(aclnnIndexSelectGetWorkspaceSize(src.get(), 0, ids.get(), dst.get(), &size, &executor));
    ggml_cann_pool_alloc extra(ctx.pool());
    void * scratch = size == 0 ? nullptr : (size <= work.actual_size ? work.get() : extra.alloc(size));
    ACL_CHECK(aclnnIndexSelect(scratch, size, executor, ctx.stream()));
}

bool try_gemv(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    auto * w = dst->src[0];
    auto * x = dst->src[1];
    const int64_t k = w->ne[0];
    const int64_t m = w->ne[1];
    if (k <= 0 || k > 8192 || k % 256 != 0 || m <= 0 ||
        uintptr_t(x->data) % 32 != 0 || uintptr_t(dst->data) % 32 != 0) {
        return false;
    }
    const uint32_t bytes = ggml_type_size(w->type);
    if (dst->op == GGML_OP_MUL_MAT) {
        if (x->ne[1] != 1) {
            return false;
        }
        ggml_cann_gemv_k(ctx.stream(), w->data, x->data, nullptr, dst->data, bytes,
                         uint32_t(k), uint32_t(m), 1, 1, 0, 0, ctx.kquant_cores);
        return true;
    }
    auto * ids = dst->src[2];
    if (ids->ne[1] != 1 || ids->ne[0] <= 0) {
        return false;
    }
    ggml_cann_gemv_k(ctx.stream(), w->data, x->data, ids->data, dst->data, bytes,
                     uint32_t(k), uint32_t(m), uint32_t(ids->ne[0]), uint32_t(x->ne[1]),
                     uint32_t(w->ne[2]), w->nb[2], ctx.kquant_cores);
    return true;
}

bool try_few_row(ggml_backend_cann_context & ctx, ggml_tensor * dst, void * map, ggml_cann_pool_alloc & work) {
    constexpr int64_t hidden = 2048, intermediate = 512;
    auto * w   = dst->src[0];
    auto * x   = dst->src[1];
    auto * ids = dst->src[2];
    const int64_t k = w->ne[0];
    const int64_t m = w->ne[1];
    const bool down = x->ne[1] == few::top_k;
    // BatchMatMul and the flattened Mm are not bitwise interchangeable for
    // arbitrary shapes (notably Top-6/7). Keep the token path for those.
    const bool single = ids->ne[1] == 1;
    if (ids->ne[0] != few::top_k || (!single && ids->ne[1] < 8) ||
        ids->ne[1] > few::max_tokens || w->ne[2] != few::experts ||
        !((k == hidden && m == intermediate && x->ne[1] == 1) || (k == intermediate && m == hidden && down)) ||
        (ids->nb[1] != few::top_k * sizeof(int32_t) && ids->nb[1] != few::experts * sizeof(int32_t)) ||
        uintptr_t(ids->data) % 32 != 0) {
        return false;
    }

    if (single) {
        ggml_cann_unpack_selected_k(ctx.stream(), map, w->data, ids->data, work.get(), ggml_type_size(w->type),
                                    k * m / tile, w->nb[2], ctx.kquant_cores);
        multiply(ctx, work.get(), x->data, dst->data, k, down ? m : few::top_k * m, 1, down ? few::top_k : 1,
                 k * sizeof(float), (down ? m : few::top_k * m) * sizeof(float));
        return true;
    }

    // Reserve only the worst-case live groups, rounded to a full batch.
    // Only the storage is reused: IDs at the same address may change on every call.
    constexpr size_t max_values = few::capacity(few::entries) * few::rows * (hidden + intermediate);
    constexpr size_t bytes = max_values * sizeof(float) + few::words * sizeof(int32_t);
    auto & scratch = ctx.kquant_few_row_scratch;
    if (!scratch.cache) {
        if (ctx.capturing_graph) {
            return false;
        }
        scratch.cache = cann_kquant::try_alloc_optional(bytes);
        if (!scratch.cache) {
            GGML_LOG_WARN("%s: insufficient scratch memory, disabling few-row K-quants for this context\n",
                          ctx.name.c_str());
            ctx.kquant_few_row = false;
            return false;
        }
        scratch.size = bytes;
        GGML_LOG_DEBUG("%s: allocated %zu bytes for few-row K-quant scratch\n", ctx.name.c_str(), bytes);
    }

    const int64_t entries = ids->ne[1] * few::top_k;
    const int64_t groups  = few::capacity(entries);
    const int64_t padded  = groups * few::rows;
    auto * expanded = static_cast<float *>(scratch.cache);
    auto * sorted   = expanded + padded * k;
    auto * routes   = reinterpret_cast<int32_t *>(expanded + max_values);
    ggml_cann_route_k(ctx.stream(), ids->data, routes, ids->ne[1], ids->nb[1], down);
    select_rows(ctx, work, static_cast<float *>(x->data), routes + few::gather, expanded,
                k, down ? entries : ids->ne[1], padded);

    // At least ceil(entries/rows) groups, including invalid IDs. The first
    // batch therefore overwrites every slot before any padded batch can read it.
    GGML_ASSERT(entries >= few::batch * few::rows);
    const size_t decoded = few::batch * k * m * sizeof(float);
    GGML_ASSERT(decoded <= work.actual_size);
    for (int64_t first = 0; first < groups; first += few::batch) {
        ggml_cann_unpack_grouped_k(ctx.stream(), map, w->data, routes, work.get(), ggml_type_size(w->type),
                                   k * m / tile, first, w->nb[2], ctx.kquant_cores);
        multiply(ctx, work.get(), expanded + first * few::rows * k, sorted + first * few::rows * m,
                 k, m, few::rows, few::batch, k * sizeof(float), m * sizeof(float));
    }
    select_rows(ctx, work, sorted, routes + few::restore, static_cast<float *>(dst->data), m, padded, entries);
    return true;
}
#endif
} // namespace

#ifdef ASCEND_310P
bool ggml_cann_supports_vector_mm(const ggml_tensor * dst) {
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ggml_is_empty(w) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_is_matrix(w)) {
        return (w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_BF16) && w->ne[0] <= max_elements;
    }
    // Decomposed Gated Delta Net uses independent matrices per head.
    return w->type == GGML_TYPE_F32 && w->ne[2] == x->ne[2] && w->ne[3] == x->ne[3] &&
           ggml_nelements(w) <= max_elements;
}

void ggml_cann_vector_mm(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    auto * w = dst->src[0];
    auto * x = dst->src[1];
    const int64_t k = w->ne[0];
    if (!ggml_is_matrix(w)) {
        multiply(ctx, w->data, x->data, dst->data, k, w->ne[1], x->ne[1], w->ne[2] * w->ne[3],
                 k * sizeof(float), w->ne[1] * sizeof(float));
        return;
    }
    const int64_t rows = std::min(w->ne[1], max_elements / k);
    ggml_cann_pool_alloc widened(ctx.pool());
    if (w->type == GGML_TYPE_BF16) {
        const size_t size = rows * k * sizeof(float);
        widened.alloc(size);
        ACL_CHECK(aclrtMemsetAsync(widened.get(), size, 0, size, ctx.stream()));
    }
    // Flatten contiguous batches. A singleton dimension may have an arbitrary nb[1].
    for (int64_t r = 0; r < w->ne[1]; r += rows) {
        const int64_t count = std::min(rows, w->ne[1] - r);
        void * weights = static_cast<uint8_t *>(w->data) + r * w->nb[1];
        if (w->type == GGML_TYPE_BF16) {
            // No native BF16 on 310P. Copy each raw word into the high half
            // of a zeroed float, retaining its exponent and significand.
            int64_t ne[] = {count * k};
            size_t src_nb[] = {sizeof(uint16_t)};
            size_t dst_nb[] = {sizeof(float)};
            auto src = ggml_cann_create_tensor(weights, ACL_INT16, sizeof(uint16_t), ne, src_nb, 1);
            auto dst_hi = ggml_cann_create_tensor(static_cast<uint16_t *>(widened.get()) + 1, ACL_INT16,
                                                   sizeof(uint16_t), ne, dst_nb, 1);
            GGML_CANN_CALL_ACLNN_OP(ctx, InplaceCopy, dst_hi.get(), src.get());
            weights = widened.get();
        }
        multiply(ctx, weights, x->data, static_cast<float *>(dst->data) + r, k, count, ggml_nrows(x), 1,
                 k * sizeof(float), w->ne[1] * sizeof(float));
    }
}
#endif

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
                           ctx.kquant_cores);
        return;
    }
    if (dst->op == GGML_OP_MUL_MAT) {
        auto * cache = cann_kquant::buffer_cache(w->buffer);
#ifdef ASCEND_950PR
        if (!cache && ctx.kquant_gemv && try_gemv(ctx, dst)) {
            return;
        }
#endif
        // Keep the same row chunks and multiplication order on fills, hits and misses.
        const int64_t rows = std::min(m, max_elements / k / 8 * 8);
        auto submit = [&](float * cached, bool unpack) {
            ggml_cann_pool_alloc work(ctx.pool());
            if (!cached) {
                work.alloc(rows * k * sizeof(float));
            }
            for (int64_t row = 0; row < m; row += rows) {
                const int64_t count = std::min(rows, m - row);
                void * decoded = cached ? cached + row * k : work.get();
                if (unpack) {
                    auto * src = static_cast<uint8_t *>(w->data) + row * w->nb[1];
                    ggml_cann_unpack_k(ctx.stream(), map, src, nullptr, decoded, bytes, count * k / tile, 1, 0, 0,
                                       ctx.kquant_cores);
                }
                auto * out = static_cast<float *>(dst->data) + row;
                multiply(ctx, decoded, x->data, out, k, count, x->ne[1], 1, k * sizeof(float), m * sizeof(float));
            }
        };
        if (!cache || !cache->use(ctx.device, ctx.stream(), w, submit, !ctx.capturing_graph)) {
            submit(nullptr, true);
        }
        return;
    }

#ifdef ASCEND_950PR
    if (ctx.kquant_gemv && try_gemv(ctx, dst)) {
        return;
    }
#endif

    // Read routing IDs on the device. A row can be a narrow top-k view into
    // a full argsort. The family view's data already includes its LES offset.
    auto * ids = dst->src[2];
    const int64_t group = std::min(ids->ne[0], max_elements / (k * m));
    ggml_cann_pool_alloc work(ctx.pool(), group * k * m * sizeof(float));
#ifdef ASCEND_950PR
    if (ctx.kquant_few_row && try_few_row(ctx, dst, map, work)) {
        return;
    }
#endif
    for (int64_t t = 0; t < ids->ne[1]; ++t) {
        for (int64_t start = 0; start < ids->ne[0]; start += group) {
            const int64_t count = std::min(group, ids->ne[0] - start);
            auto * indices = static_cast<uint8_t *>(ids->data) + t * ids->nb[1] + start * ids->nb[0];
            auto * in = static_cast<uint8_t *>(x->data) + t * x->nb[2];
            auto * out = static_cast<uint8_t *>(dst->data) + t * dst->nb[2] + start * dst->nb[1];
            ggml_cann_unpack_k(ctx.stream(), map, w->data, indices, work.get(), bytes, k * m / tile, count,
                               w->ne[2], w->nb[2], ctx.kquant_cores);
            if (x->ne[1] == 1) {
                // Gate/up share the same activation across the selected experts.
                multiply(ctx, work.get(), in, out, k, count * m, 1, 1, k * sizeof(float), count * m * sizeof(float));
            } else {
                // Down uses the corresponding activation in each slot, not the expert ID.
                multiply(ctx, work.get(), in + start * x->nb[1], out, k, m, 1, count, k * sizeof(float), m * sizeof(float));
            }
        }
    }
}
#endif // GGML_CANN_KQUANTS
