#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// Compare against the original device primitives, not a CPU dot product with
// different activation quantization or accumulation order.
using few_row_state_fn = bool (*)(ggml_backend_t, bool *, void **);

static bool few_row_enabled(few_row_state_fn fn, ggml_backend_t backend) {
    bool enabled = false;
    GGML_ASSERT(fn(backend, &enabled, nullptr));
    return enabled;
}

static void * few_row_scratch(few_row_state_fn fn, ggml_backend_t backend) {
    void * scratch = nullptr;
    GGML_ASSERT(fn(backend, nullptr, &scratch));
    return scratch;
}

static void check(few_row_state_fn state_fn, ggml_backend_t reference, ggml_backend_t candidate,
                  ggml_type type, bool down, int tokens, int slots, int stride, bool grouped) {
    GGML_ASSERT(!few_row_scratch(state_fn, candidate));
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
    const bool all_257_at_bound = all_experts && tokens == 128 && slots == 8;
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
        } else if (all_257_at_bound) {
            // 255 distinct experts (0..254) + 768 entries for expert 255 (96 full groups)
            // + 1 invalid ID (bucket 256, 1 group) = 352 groups with all 257 buckets live.
            routes[(tokens - 1) * stride + (slots - 1)] = -1;
        }
        ggml_backend_tensor_set(table, routes.data(), 0, ggml_nbytes(table));
        GGML_ASSERT(ggml_backend_graph_compute(reference, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, expected.data(), 0, ggml_nbytes(y));
        ggml_backend_tensor_memset(y, 0x4f, 0, ggml_nbytes(y)); // finite poison, including the invalid slots
        GGML_ASSERT(ggml_backend_graph_compute(candidate, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
        GGML_ASSERT(!few_row_scratch(state_fn, reference));
        GGML_ASSERT(bool(few_row_scratch(state_fn, candidate)) == grouped);
        for (size_t i = 0; i < actual.size(); ++i) {
            const bool expect_nan =
                (pass && i < size_t(2 * m)) ||
                (!pass && all_257_at_bound && i >= size_t((tokens * slots - 1) * m));
            if (expect_nan) {
                GGML_ASSERT(std::isnan(expected[i]) && std::isnan(actual[i]));
            } else {
                GGML_ASSERT(std::isfinite(expected[i]) && !std::memcmp(&expected[i], &actual[i], sizeof(float)));
            }
        }
    }
}

static void check_gemv_dense(ggml_backend_t reference, ggml_backend_t candidate,
                             ggml_type type, int k, int m) {
    ggml_context_ptr ctx(ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true}));
    auto * w = ggml_new_tensor_2d(ctx.get(), type, k, m);
    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, k);
    auto * y = ggml_mul_mat(ctx.get(), w, x);
    auto * graph = ggml_new_graph_custom(ctx.get(), 8, false);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), reference));
    GGML_ASSERT(buffer && ggml_backend_supports_op(candidate, y));

    std::mt19937 rng(31337 + int(type) * 101 + k + m);
    auto sample = [&]() { return float(int(rng() % 65535) - 32767) * 0.0000137f; };
    std::vector<float> input(k);
    std::generate(input.begin(), input.end(), sample);
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));

    std::vector<float> weights_f32(size_t(k) * m);
    std::generate(weights_f32.begin(), weights_f32.end(), sample);
    std::vector<uint8_t> packed(ggml_nbytes(w));
    GGML_ASSERT(ggml_quantize_chunk(type, weights_f32.data(), packed.data(), 0, m, k, nullptr) == packed.size());
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());

    std::vector<float> expected(m), actual(m);
    GGML_ASSERT(ggml_backend_graph_compute(reference, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, expected.data(), 0, ggml_nbytes(y));
    ggml_backend_tensor_memset(y, 0x4f, 0, ggml_nbytes(y));
    GGML_ASSERT(ggml_backend_graph_compute(candidate, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));

    double sum_sq_err = 0.0, sum_sq_ref = 0.0, max_abs = 0.0;
    for (int i = 0; i < m; ++i) {
        GGML_ASSERT(std::isfinite(expected[i]) && std::isfinite(actual[i]));
        const double err = std::abs(double(actual[i]) - double(expected[i]));
        max_abs = std::max(max_abs, err);
        sum_sq_err += err * err;
        sum_sq_ref += double(expected[i]) * double(expected[i]);
    }
    const double nmse = sum_sq_err / (sum_sq_ref + 1e-30);
    GGML_ASSERT(nmse < 1e-10 && max_abs < 1e-4);
}

static void check_gemv_routed(ggml_backend_t reference, ggml_backend_t candidate,
                              ggml_type type, bool down, int slots, bool interleaved = false) {
    const int k = down ? 512 : 2048;
    const int m = down ? 2048 : 512;
    constexpr int experts = 16;
    ggml_context_ptr ctx(ggml_init({10 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}));
    // LES families start at a nonzero offset and share an expert stride.
    auto * storage = ggml_new_tensor_3d(ctx.get(), type, k, m + (interleaved ? 8 : 0), experts);
    auto * w = interleaved ? ggml_view_3d(ctx.get(), storage, k, m, experts, storage->nb[1], storage->nb[2],
                                          8 * storage->nb[1]) : storage;
    auto * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, down ? slots : 1, 1);
    auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, slots, 1);
    auto * y = ggml_mul_mat_id(ctx.get(), w, x, ids);
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), reference));
    GGML_ASSERT(buffer && ggml_backend_supports_op(candidate, y));

    std::mt19937 rng(42421 + int(type) * 53 + (down ? 7 : 0) + slots);
    auto sample = [&]() { return float(int(rng() % 65535) - 32767) * 0.0000137f; };
    std::vector<float> input(ggml_nelements(x));
    std::generate(input.begin(), input.end(), sample);
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));

    std::vector<float> bank_f32(size_t(k) * 32);
    std::generate(bank_f32.begin(), bank_f32.end(), sample);
    std::vector<uint8_t> bank(32 * w->nb[1]);
    GGML_ASSERT(ggml_quantize_chunk(type, bank_f32.data(), bank.data(), 0, 32, k, nullptr) == bank.size());
    std::vector<uint8_t> packed(size_t(m) * w->nb[1]);
    for (int e = 0; e < experts; ++e) {
        for (int r = 0; r < m; ++r) {
            std::memcpy(packed.data() + r * w->nb[1], bank.data() + (rng() % 32) * w->nb[1], w->nb[1]);
        }
        ggml_backend_tensor_set(storage, packed.data(), w->view_offs + e * w->nb[2], packed.size());
    }

    std::vector<float> expected(ggml_nelements(y)), actual(expected.size());
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<int32_t> routes(slots);
        for (int s = 0; s < slots; ++s) {
            routes[s] = (s * 5 + pass * 3) % experts;
        }
        if (pass == 1) {
            routes[0] = -1;
            if (slots > 1) {
                routes[slots - 1] = experts;
            }
        }
        ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
        GGML_ASSERT(ggml_backend_graph_compute(reference, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, expected.data(), 0, ggml_nbytes(y));
        ggml_backend_tensor_memset(y, 0x4f, 0, ggml_nbytes(y));
        GGML_ASSERT(ggml_backend_graph_compute(candidate, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));

        double sum_sq_err = 0.0, sum_sq_ref = 0.0, max_abs = 0.0;
        for (int s = 0; s < slots; ++s) {
            const bool expect_nan = routes[s] < 0 || routes[s] >= experts;
            for (int r = 0; r < m; ++r) {
                const size_t idx = size_t(s) * m + r;
                if (expect_nan) {
                    GGML_ASSERT(std::isnan(expected[idx]) && std::isnan(actual[idx]));
                } else {
                    GGML_ASSERT(std::isfinite(expected[idx]) && std::isfinite(actual[idx]));
                    const double err = std::abs(double(actual[idx]) - double(expected[idx]));
                    max_abs = std::max(max_abs, err);
                    sum_sq_err += err * err;
                    sum_sq_ref += double(expected[idx]) * double(expected[idx]);
                }
            }
        }
        if (sum_sq_ref > 0.0) {
            const double nmse = sum_sq_err / (sum_sq_ref + 1e-30);
            GGML_ASSERT(nmse < 1e-10 && max_abs < 1e-4);
        }
    }
}

int main() {
    // GEMV takes precedence over few-row for single-token decode. Keep both
    // backends on the original paths until the explicit GEMV comparisons.
    GGML_ASSERT(setenv("GGML_CANN_KQUANT_GEMV", "off", 1) == 0);
    GGML_ASSERT(setenv("GGML_CANN_KQUANT_CACHE_MIB", "0", 1) == 0);
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CANN");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        return 77;
    }
    auto * state_fn = reinterpret_cast<few_row_state_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cann_kquant_few_row_state"));
    if (!state_fn) {
        return 77;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    if (std::strcmp(ggml_backend_dev_description(dev), "Ascend950PR_9579") != 0) {
        return 77;
    }
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    if (free < (size_t(3) << 30)) {
        return 77; // Leave room for test weights, scratch and the 2 GiB allocation margin.
    }
    GGML_ASSERT(unsetenv("GGML_CANN_KQUANT_FEW_ROW") == 0);
    ggml_backend_ptr ref(ggml_backend_dev_init(dev, nullptr));
    GGML_ASSERT(ref && !few_row_enabled(state_fn, ref.get()));
    GGML_ASSERT(setenv("GGML_CANN_KQUANT_FEW_ROW", "on", 1) == 0);
    ggml_backend_ptr a(ggml_backend_dev_init(dev, nullptr)), b(ggml_backend_dev_init(dev, nullptr));
    GGML_ASSERT(a && b && few_row_enabled(state_fn, a.get()) && few_row_enabled(state_fn, b.get()));
    // Check exclusions before the first allocation, including the Top-6/7 precision counterexamples.
    check(state_fn, ref.get(), a.get(), GGML_TYPE_Q4_K, false, 32, 6, 256, false);
    check(state_fn, ref.get(), a.get(), GGML_TYPE_Q4_K, false, 32, 7, 256, false);
    check(state_fn, ref.get(), a.get(), GGML_TYPE_Q4_K, false,  1, 8,   8, false);
    check(state_fn, ref.get(), a.get(), GGML_TYPE_Q6_K, true,   1, 8, 256, false);
    check(state_fn, ref.get(), a.get(), GGML_TYPE_Q4_K, false,  7, 8,   8, false);
    check(state_fn, ref.get(), a.get(), GGML_TYPE_Q4_K, false, 129, 8,   8, false);
    check(state_fn, ref.get(), a.get(), GGML_TYPE_Q4_K, false,  8, 8,  16, false);
    check(state_fn, ref.get(), a.get(), GGML_TYPE_Q4_K, false, 32, 8, 256, true);
    check(state_fn, ref.get(), b.get(), GGML_TYPE_Q6_K, true,  31, 8, 256, true);
    GGML_ASSERT(few_row_scratch(state_fn, a.get()) != few_row_scratch(state_fn, b.get()));
    ggml_backend_ptr c(ggml_backend_dev_init(dev, nullptr));
    GGML_ASSERT(c);
    check(state_fn, ref.get(), c.get(), GGML_TYPE_Q3_K, true,   8, 8,   8, true);
    // At 128 tokens the first 255 entries open distinct groups; 768 entries for
    // expert 255 plus 1 invalid ID attain the 352-group bound across all 257 buckets.
    for (int tokens : {33, 63, 64, 65, 127, 128}) {
        for (bool down : {false, true}) {
            ggml_backend_ptr extra(ggml_backend_dev_init(dev, nullptr));
            GGML_ASSERT(extra);
            check(state_fn, ref.get(), extra.get(), down ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_K, down, tokens, 8,
                  tokens % 2 ? 8 : 256, true);
        }
    }

    // Verify 950PR fused K-quant GEMV against unpack + Mm/BatchMatMul across dense
    // projections (including K=512/2048/4096 and non-8-multiple M) and routed MUL_MAT_ID
    // with arbitrary top_k (1, 4, 7, 8) and invalid routing IDs.
    GGML_ASSERT(unsetenv("GGML_CANN_KQUANT_FEW_ROW") == 0);
    ggml_backend_ptr gemv_off(ggml_backend_dev_init(dev, nullptr));
    GGML_ASSERT(setenv("GGML_CANN_KQUANT_GEMV", "on", 1) == 0);
    ggml_backend_ptr gemv_on(ggml_backend_dev_init(dev, nullptr));
    GGML_ASSERT(gemv_off && gemv_on);
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K}) {
        check_gemv_dense(gemv_off.get(), gemv_on.get(), type, 512, 64);
        check_gemv_dense(gemv_off.get(), gemv_on.get(), type, 2048, 37);
        check_gemv_dense(gemv_off.get(), gemv_on.get(), type, 4096, 64);
    }
    for (int slots : {1, 4, 7, 8}) {
        check_gemv_routed(gemv_off.get(), gemv_on.get(), GGML_TYPE_Q4_K, false, slots);
        check_gemv_routed(gemv_off.get(), gemv_on.get(), GGML_TYPE_Q6_K, true, slots);
    }
    check_gemv_routed(gemv_off.get(), gemv_on.get(), GGML_TYPE_Q3_K, false, 4);
    check_gemv_routed(gemv_off.get(), gemv_on.get(), GGML_TYPE_Q3_K, true, 4);
    check_gemv_routed(gemv_off.get(), gemv_on.get(), GGML_TYPE_Q4_K, false, 8, true);
    check_gemv_routed(gemv_off.get(), gemv_on.get(), GGML_TYPE_Q6_K, true, 8, true);
    return 0;
}
