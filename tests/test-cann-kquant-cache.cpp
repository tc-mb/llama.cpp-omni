#include "ggml-cann/kquant-cache.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

// A single unpacked matrix exactly fills the test's 1 MiB device budget.
constexpr int k = 2048, m = 128;
constexpr size_t matrix_bytes = k * m * sizeof(float);

struct weights {
    ggml_context_ptr ctx{ggml_init({4 * ggml_tensor_overhead(), nullptr, true})};
    ggml_tensor * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, k, m);
    ggml_backend_buffer_ptr buffer;
    cann_kquant::weight_cache * cache;

    explicit weights(ggml_backend_t backend) : buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend)),
            cache(cann_kquant::buffer_cache(buffer.get())) {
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

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    const bool enabled = std::strcmp(argv[1], "1") == 0;
    GGML_ASSERT(setenv("GGML_CANN_KQUANT_CACHE_MIB", argv[1], 1) == 0);
    if (ggml_backend_reg_dev_count(ggml_backend_cann_reg()) == 0) {
        return 77;
    }
    ggml_backend_ptr a(ggml_backend_cann_init(0)), b(ggml_backend_cann_init(0));
    GGML_ASSERT(a && b);
    ggml_backend_buffer_ptr empty(ggml_backend_alloc_buffer(a.get(), 0));
    GGML_ASSERT(empty && !cann_kquant::buffer_cache(empty.get()));
    weights first(a.get());
    product x(a.get(), first.w), y(b.get(), first.w);
    GGML_ASSERT(bool(first.cache) == enabled);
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
    GGML_ASSERT(first.cache->stats().bytes == matrix_bytes && first.cache->stats().hits == 1);
    {
        weights second(b.get());
        product z(b.get(), second.w);
        z.submit();
        GGML_ASSERT(z.read() == reference && second.cache->stats().bytes == 0);
        // Invalidate while a cached read is outstanding, then change just one row.
        x.submit();
        ggml_backend_tensor_memset(first.w, 0, 0, first.w->nb[1]);
        GGML_ASSERT(x.read() == reference && first.cache->stats().bytes == 0);
        y.submit();
        auto changed = reference;
        changed[0] = 0;
        GGML_ASSERT(y.read() == changed && first.cache->stats().bytes == 0);
        z.submit();
        GGML_ASSERT(z.read() == reference && second.cache->stats().bytes == matrix_bytes);
    }
    // Destroying an active buffer must also return its reservation.
    weights fresh(a.get());
    product z(a.get(), fresh.w);
    z.submit();
    GGML_ASSERT(z.read() == reference && fresh.cache->stats().bytes == matrix_bytes);
    ggml_set_name(first.w, "output.weight"); // K-quants retain their raw layout regardless of the name.
    ggml_backend_tensor_copy_async(a.get(), a.get(), first.w, fresh.w);
    z.submit();
    GGML_ASSERT(z.read()[0] == 0 && fresh.cache->stats().bytes == 0);

    // The storage, not the destination tensor's address, owns invalidation.
    auto check_write = [&](auto write) {
        weights target(a.get());
        product result(a.get(), target.w);
        result.submit();
        GGML_ASSERT(result.read() == reference && target.cache->stats().bytes == matrix_bytes);
        write(target);
        result.submit();
        GGML_ASSERT(result.read()[0] == 0 && target.cache->stats().bytes == 0);
    };
    check_write([](weights & target) { ggml_backend_buffer_clear(target.buffer.get(), 0); });
    check_write([&](weights & target) { ggml_backend_tensor_copy(first.w, target.w); });
    check_write([](weights & target) {
        auto * row = ggml_view_1d(target.ctx.get(), target.w, k, 0);
        std::vector<uint8_t> zeros(ggml_nbytes(row));
        ggml_backend_tensor_set(row, zeros.data(), 0, zeros.size());
    });
    const size_t row_bytes = first.w->nb[1];
    ggml_backend_buffer_ptr pinned(ggml_backend_buft_alloc_buffer(ggml_backend_cann_host_buffer_type(), row_bytes));
    GGML_ASSERT(pinned);
    void * zeros = ggml_backend_buffer_get_base(pinned.get());
    std::memset(zeros, 0, row_bytes);
    check_write([&](weights & target) { ggml_backend_tensor_set_async(a.get(), target.w, zeros, 0, row_bytes); });
    return 0;
}
