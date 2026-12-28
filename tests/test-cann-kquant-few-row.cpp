#include "ggml-backend-impl.h"
#include "ggml-cann/common.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// Compare against the original device primitives, not a CPU dot product with
// different activation quantization or accumulation order.
static ggml_backend_cann_context & context(ggml_backend_t backend) {
    return *static_cast<ggml_backend_cann_context *>(backend->context);
}

static void check(ggml_backend_t reference, ggml_backend_t candidate, ggml_type type, bool down,
                  int tokens, int slots, int stride, bool grouped) {
    GGML_ASSERT(!context(candidate).kquant_few_row_scratch.cache);
    const int k = down ? 512 : 2048;
    const int m = down ? 2048 : 512;
    ggml_context_ptr ctx(ggml_init({12 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}));
    // Nonzero view offset and a gap between matrices, as in an interleaved expert family.
    auto * storage = ggml_new_tensor_3d(ctx.get(), type, k, m + 8, 256);
    auto * w = ggml_view_3d(ctx.get(), storage, k, m, 256, storage->nb[1], storage->nb[2], 8 * storage->nb[1]);
    auto * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, down ? slots : 1, tokens);
    auto * table = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, stride, tokens);
    auto * ids = ggml_view_2d(ctx.get(), table, slots, tokens, table->nb[1], 0);
    auto * y = ggml_mul_mat_id(ctx.get(), w, x, ids);
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), reference));
    GGML_ASSERT(buffer && ggml_backend_supports_op(candidate, y));

    std::mt19937 rng(12077);
    auto sample = [&]() { return float(int(rng() % 65535) - 32767) * 0.0000137f; };
    std::vector<float> input(ggml_nelements(x));
    std::generate(input.begin(), input.end(), sample);
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    // Mix rows from a quantized bank to distinguish experts and output rows
    // without quantizing a full 256-expert layer on the CPU.
    const bool all_experts = grouped && tokens >= 32;
    std::vector<float> rows(k * 256);
    std::generate(rows.begin(), rows.end(), sample);
    std::vector<uint8_t> bank(256 * storage->nb[1]);
    GGML_ASSERT(ggml_quantize_chunk(type, rows.data(), bank.data(), 0, 256, k, nullptr) == bank.size());
    std::vector<uint8_t> packed(m * storage->nb[1]);
    for (int e = 0; e < 256; ++e) {
        if (!all_experts && e >= 16 && e != 255) {
            continue;
        }
        for (int j = 0; j < m; ++j) {
            std::memcpy(packed.data() + j * storage->nb[1], bank.data() + (rng() % 256) * storage->nb[1], storage->nb[1]);
        }
        const size_t offset = e * storage->nb[2] + w->view_offs;
        ggml_backend_tensor_set(storage, packed.data(), offset, packed.size());
    }

    std::vector<int32_t> routes(stride * tokens, 119);
    std::vector<float> expected(ggml_nelements(y)), actual(expected.size());
    // Same addresses, different routing. Exercise partial and entirely empty
    // batches, repeated IDs, per-slot Down inputs and the invalid ID bucket.
    for (int pass = 0; pass < 2; ++pass) {
        for (int t = 0; t < tokens; ++t) {
            for (int s = 0; s < slots; ++s) {
                int e = s == 0 ? 255 : (t * 3 + 5 * s) % 16;
                if (all_experts) {
                    e = std::min(255, t * slots + s);
                }
                routes[t * stride + s] = pass ? (s < 3 ? 255 : 0) : e;
            }
        }
        if (pass) {
            routes[0] = -1;
            routes[1] = 256;
        }
        ggml_backend_tensor_set(table, routes.data(), 0, ggml_nbytes(table));
        GGML_ASSERT(ggml_backend_graph_compute(reference, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, expected.data(), 0, ggml_nbytes(y));
        ggml_backend_tensor_memset(y, 0x4f, 0, ggml_nbytes(y)); // finite poison, including the invalid slots
        GGML_ASSERT(ggml_backend_graph_compute(candidate, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
        GGML_ASSERT(!context(reference).kquant_few_row_scratch.cache);
        GGML_ASSERT(bool(context(candidate).kquant_few_row_scratch.cache) == grouped);
        for (size_t i = 0; i < actual.size(); ++i) {
            if (pass && i < size_t(2 * m)) {
                GGML_ASSERT(std::isnan(expected[i]) && std::isnan(actual[i]));
            } else {
                GGML_ASSERT(std::isfinite(expected[i]) && !std::memcmp(&expected[i], &actual[i], sizeof(float)));
            }
        }
    }
}

int main() {
    if (!ggml_backend_reg_dev_count(ggml_backend_cann_reg())) {
        return 77;
    }
    GGML_ASSERT(unsetenv("GGML_CANN_KQUANT_FEW_ROW") == 0);
    ggml_backend_ptr ref(ggml_backend_cann_init(0));
    GGML_ASSERT(ref && !context(ref.get()).kquant_few_row);
    if (context(ref.get()).description != "Ascend950PR_9579") {
        return 77;
    }
    size_t free = 0, total = 0;
    ggml_backend_cann_get_device_memory(0, &free, &total);
    if (free < (size_t(3) << 30)) {
        return 77; // Leave room for test weights, scratch and the 2 GiB allocation margin.
    }
    GGML_ASSERT(setenv("GGML_CANN_KQUANT_FEW_ROW", "on", 1) == 0);
    ggml_backend_ptr a(ggml_backend_cann_init(0)), b(ggml_backend_cann_init(0));
    GGML_ASSERT(a && b && context(a.get()).kquant_few_row && context(b.get()).kquant_few_row);
    // Check exclusions before the first allocation, including the Top-6/7 precision counterexamples.
    check(ref.get(), a.get(), GGML_TYPE_Q4_K, false, 32, 6, 256, false);
    check(ref.get(), a.get(), GGML_TYPE_Q4_K, false, 32, 7, 256, false);
    check(ref.get(), a.get(), GGML_TYPE_Q4_K, false,  1, 8,   8, false);
    check(ref.get(), a.get(), GGML_TYPE_Q6_K, true,   1, 8, 256, false);
    check(ref.get(), a.get(), GGML_TYPE_Q4_K, false,  7, 8,   8, false);
    check(ref.get(), a.get(), GGML_TYPE_Q4_K, false, 129, 8,   8, false);
    check(ref.get(), a.get(), GGML_TYPE_Q4_K, false,  8, 8,  16, false);
    check(ref.get(), a.get(), GGML_TYPE_Q4_K, false, 32, 8, 256, true);
    check(ref.get(), b.get(), GGML_TYPE_Q6_K, true,  31, 8, 256, true);
    GGML_ASSERT(context(a.get()).kquant_few_row_scratch.cache != context(b.get()).kquant_few_row_scratch.cache);
    ggml_backend_ptr c(ggml_backend_cann_init(0));
    GGML_ASSERT(c);
    check(ref.get(), c.get(), GGML_TYPE_Q3_K, true,   8, 8,   8, true);
    // At 128 tokens the first 256 entries open distinct groups. Sending all
    // remaining entries to expert 255 attains the 352-group bound.
    for (int tokens : {33, 63, 64, 65, 127, 128}) {
        for (bool down : {false, true}) {
            ggml_backend_ptr extra(ggml_backend_cann_init(0));
            GGML_ASSERT(extra);
            check(ref.get(), extra.get(), down ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_K, down, tokens, 8,
                  tokens % 2 ? 8 : 256, true);
        }
    }
    return 0;
}
