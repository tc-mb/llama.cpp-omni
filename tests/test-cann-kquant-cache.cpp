#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

// A single unpacked matrix exactly fills the test's 1 MiB device budget.
constexpr int k = 2048, m = 128;
constexpr size_t matrix_bytes = k * m * sizeof(float);

using kquant_cache_stats_fn = bool (*)(ggml_backend_buffer_t, size_t *, size_t *);

static bool query_cache_stats(kquant_cache_stats_fn fn, ggml_backend_buffer_t buf, size_t * bytes, size_t * hits) {
    return fn(buf, bytes, hits);
}

struct weights {
    ggml_context_ptr ctx{ggml_init({8 * ggml_tensor_overhead(), nullptr, true})};
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, k, m);
    ggml_tensor * aux = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
    ggml_backend_buffer_ptr buffer;
    kquant_cache_stats_fn stats_fn;

    weights(ggml_backend_t backend, kquant_cache_stats_fn fn)
            : buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend)), stats_fn(fn) {
        GGML_ASSERT(buffer);
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<float> values(k * m);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = float(i % 16);
        }
        std::vector<uint8_t> data(ggml_nbytes(w));
        GGML_ASSERT(ggml_quantize_chunk(w->type, values.data(), data.data(), 0, m, k, nullptr) == data.size());
        const size_t half = data.size() / 2;
        ggml_backend_tensor_set(w, data.data(), 0, half);
        ggml_backend_tensor_set(w, data.data() + half, half, half);
    }

    bool has_cache() const {
        return query_cache_stats(stats_fn, buffer.get(), nullptr, nullptr);
    }

    size_t cached_bytes() const {
        size_t bytes = 0;
        GGML_ASSERT(query_cache_stats(stats_fn, buffer.get(), &bytes, nullptr));
        return bytes;
    }

    size_t cache_hits() const {
        size_t hits = 0;
        GGML_ASSERT(query_cache_stats(stats_fn, buffer.get(), nullptr, &hits));
        return hits;
    }
};

struct product {
    ggml_context_ptr ctx{ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true})};
    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 8, false);
    ggml_backend_t backend;
    ggml_tensor * out;
    ggml_backend_buffer_ptr buffer;

    product(ggml_backend_t b, ggml_tensor * w) : backend(b) {
        ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, k);
        out = ggml_mul_mat(ctx.get(), w, x);
        GGML_ASSERT(ggml_backend_supports_op(b, out));
        ggml_build_forward_expand(graph, out);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), b));
        GGML_ASSERT(buffer);
        std::vector<float> ones(k, 1.0f);
        ggml_backend_tensor_set(x, ones.data(), 0, ggml_nbytes(x));
    }

    void submit() { GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS); }

    std::vector<float> read() {
        ggml_backend_synchronize(backend);
        std::vector<float> values(m);
        ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
        return values;
    }
};

static bool device_supports_q4k_mm(ggml_backend_dev_t dev) {
    ggml_context_ptr ctx(ggml_init({8 * ggml_tensor_overhead(), nullptr, true}));
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, k, m);
    ggml_tensor * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, k);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), w, x);
    return ggml_backend_dev_supports_op(dev, out);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    const bool enabled = std::strcmp(argv[1], "1") == 0;
    GGML_ASSERT(setenv("GGML_CANN_KQUANT_CACHE_MIB", argv[1], 1) == 0);
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CANN");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        return 77;
    }
    auto * stats_fn = reinterpret_cast<kquant_cache_stats_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cann_kquant_cache_stats"));
    if (!stats_fn) {
        return 77;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    if (!device_supports_q4k_mm(dev)) {
        return 77;
    }
    if (enabled) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        // try_alloc_optional enforces a 2 GiB free HBM margin; skip on busy devices.
        if (free < (size_t(2) << 30) + (size_t(64) << 20)) {
            return 77;
        }
    }
    ggml_backend_ptr a(ggml_backend_dev_init(dev, nullptr)), b(ggml_backend_dev_init(dev, nullptr));
    GGML_ASSERT(a && b);
    ggml_backend_buffer_ptr empty(ggml_backend_alloc_buffer(a.get(), 0));
    GGML_ASSERT(empty && !query_cache_stats(stats_fn, empty.get(), nullptr, nullptr));
    weights first(a.get(), stats_fn);
    product x(a.get(), first.w), y(b.get(), first.w);
    GGML_ASSERT(first.has_cache() == enabled);
    // Independent graph output buffers and streams; only the read-only weight is shared.
    std::thread s([&] { x.submit(); });
    std::thread t([&] { y.submit(); });
    s.join();
    t.join();
    const auto reference = x.read();
    GGML_ASSERT(std::isfinite(reference[0]) && reference[0] > 0 && reference == y.read());
    if (!enabled) {
        return 0;
    }
    GGML_ASSERT(first.cached_bytes() == matrix_bytes && first.cache_hits() == 1);
    {
        weights second(b.get(), stats_fn);
        product z(b.get(), second.w);
        z.submit();
        GGML_ASSERT(z.read() == reference && second.cached_bytes() == 0);
        // Invalidate while a cached read is outstanding, then change just one row.
        x.submit();
        ggml_backend_tensor_memset(first.w, 0, 0, first.w->nb[1]);
        GGML_ASSERT(x.read() == reference && first.cached_bytes() == 0);
        y.submit();
        auto changed = reference;
        changed[0] = 0;
        GGML_ASSERT(y.read() == changed && first.cached_bytes() == 0);
        z.submit();
        GGML_ASSERT(z.read() == reference && second.cached_bytes() == matrix_bytes);
    }
    // Destroying an active buffer must also return its reservation.
    weights fresh(a.get(), stats_fn);
    product z(a.get(), fresh.w);
    z.submit();
    GGML_ASSERT(z.read() == reference && fresh.cached_bytes() == matrix_bytes);
    ggml_set_name(first.w, "output.weight"); // K-quants retain their raw layout regardless of the name.
    ggml_backend_tensor_copy_async(a.get(), a.get(), first.w, fresh.w);
    z.submit();
    GGML_ASSERT(z.read()[0] == 0 && fresh.cached_bytes() == 0);

    // The storage, not the destination tensor's address, owns invalidation.
    auto check_write = [&](auto write) {
        weights target(a.get(), stats_fn);
        product result(a.get(), target.w);
        result.submit();
        GGML_ASSERT(result.read() == reference && target.cached_bytes() == matrix_bytes);
        write(target);
        result.submit();
        GGML_ASSERT(result.read()[0] == 0 && target.cached_bytes() == 0);
    };
    check_write([](weights & target) { ggml_backend_buffer_clear(target.buffer.get(), 0); });
    check_write([&](weights & target) { ggml_backend_tensor_copy(first.w, target.w); });
    check_write([](weights & target) {
        auto * row = ggml_view_1d(target.ctx.get(), target.w, k, 0);
        std::vector<uint8_t> zeros(ggml_nbytes(row));
        ggml_backend_tensor_set(row, zeros.data(), 0, zeros.size());
    });
    const size_t row_bytes = first.w->nb[1];
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    GGML_ASSERT(host_buft);
    ggml_backend_buffer_ptr pinned(ggml_backend_buft_alloc_buffer(host_buft, row_bytes));
    GGML_ASSERT(pinned);
    void * zeros = ggml_backend_buffer_get_base(pinned.get());
    std::memset(zeros, 0, row_bytes);
    check_write([&](weights & target) { ggml_backend_tensor_set_async(a.get(), target.w, zeros, 0, row_bytes); });

    // Graph stores through a view into the same allocation must also retire the buffer cache.
    {
        weights target(a.get(), stats_fn);
        product result(a.get(), target.w);
        result.submit();
        GGML_ASSERT(result.read() == reference && target.cached_bytes() == matrix_bytes);

        ggml_context_ptr gctx(ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true}));
        ggml_tensor * src = ggml_new_tensor_1d(gctx.get(), GGML_TYPE_F32, 8);
        ggml_tensor * dst_view = ggml_view_1d(gctx.get(), target.aux, 8, 0);
        ggml_tensor * cpy = ggml_cpy(gctx.get(), src, dst_view);
        GGML_ASSERT(ggml_backend_supports_op(a.get(), cpy));
        ggml_cgraph * g = ggml_new_graph_custom(gctx.get(), 8, false);
        ggml_build_forward_expand(g, cpy);
        ggml_backend_buffer_ptr gbuf(ggml_backend_alloc_ctx_tensors(gctx.get(), a.get()));
        GGML_ASSERT(gbuf);
        std::vector<float> zero_vals(8, 0.0f);
        ggml_backend_tensor_set(src, zero_vals.data(), 0, ggml_nbytes(src));
        GGML_ASSERT(ggml_backend_graph_compute(a.get(), g) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(target.cached_bytes() == 0);

        result.submit();
        GGML_ASSERT(result.read() == reference && target.cached_bytes() == 0);
    }
    return 0;
}
