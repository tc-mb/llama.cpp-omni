#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef CPU_CHECK
#include "ggml-cpu.h"
#else
#include "ggml-cuda.h"
#endif
#include "gguf.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using Timer = std::chrono::steady_clock;
static constexpr int k = 8;

static void check(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}

static void run(ggml_backend_t dev, ggml_tensor * w, int tokens, bool hot, int reps) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    const int channels = w->ne[0] == 2048 ? 1 : k;
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], channels, tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, tokens);
    auto * out = ggml_mul_mat_id(ctx, w, x, ids);
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, out);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    check(buf, "allocating test tensors");

    std::mt19937 rng(9387 + tokens);
    std::normal_distribution<float> norm;
    std::vector<float> v(ggml_nelements(x));
    for (float & z : v) z = norm(rng);
    ggml_backend_tensor_set(x, v.data(), 0, ggml_nbytes(x));
    std::vector<int32_t> pool(w->ne[2]);
    std::iota(pool.begin(), pool.end(), 0);
    std::vector<int32_t> selected(tokens * k);
    for (int i = 0; i < tokens; ++i) {
        if (!hot || i == 0) std::shuffle(pool.begin(), pool.end(), rng);
        std::copy_n(pool.begin(), k, selected.begin() + i * k);
    }
    ggml_backend_tensor_set(ids, selected.data(), 0, ggml_nbytes(ids));
    std::vector<float> baseline(ggml_nelements(out)), actual(baseline.size());
#ifdef CPU_CHECK
    constexpr const char * key = "GGML_CPU_MINICPM_VNNI";
    constexpr int count = 2;
    const std::array<const char *, count> modes{"0", "1"};
#else
    constexpr const char * key = "GGML_CUDA_MINICPM_MMQ";
    constexpr int count = 4;
    const std::array<const char *, count> modes{"0", "8", "16", "32"};
#endif
    auto once = [&]() {
        check(ggml_backend_graph_compute_async(dev, graph) == GGML_STATUS_SUCCESS, "graph execution");
    };
    auto sync = [&]() { ggml_backend_synchronize(dev); };
    std::array<double, 4> max_abs{};
    std::array<int, 4> different{};
    std::array<std::vector<double>, 4> us;
    for (int m = 0; m < count; ++m) {
        setenv(key, modes[m], 1);
        ggml_backend_tensor_memset(out, 0xff, 0, ggml_nbytes(out)); // NaN catches incomplete writes
        once();
        sync();
        ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
        if (m == 0) baseline = actual;
        for (size_t i = 0; i < actual.size(); ++i) {
            check(std::isfinite(actual[i]), "NaN or infinity");
            const double d = std::abs(double(actual[i]) - baseline[i]);
            max_abs[m] = std::max(max_abs[m], d);
            different[m] += d != 0;
            check(d <= 1e-5 + 1e-5 * std::abs(baseline[i]), "numerical mismatch");
        }
    }
    // Rotate the order each round to avoid always timing stock first.
    for (int r = 0; r < reps; ++r) {
        for (int i = 0; i < count; ++i) {
            int m = (r + i) % count;
            setenv(key, modes[m], 1);
            auto start = Timer::now();
            for (int n = 0; n < 5; ++n) once();
            sync();
            us[m].push_back(std::chrono::duration<double, std::micro>(Timer::now() - start).count()/5);
        }
    }
    for (int m = 0; m < count; ++m) {
        std::sort(us[m].begin(), us[m].end());
        std::printf("%s,%s,%ld,%d,%s,%s,%zu,%d,%.9g,%.2f\n", w->name, ggml_type_name(w->type),
                    (long)w->ne[2], tokens, hot ? "same8" : "uniform8", modes[m],
                    actual.size(), different[m], max_abs[m], us[m][reps/2]);
    }
    std::fflush(stdout);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) try {
    check(argc == 3, "usage: moe_check model.gguf list|quick|full");
    const std::string mode = argv[2];
    check(mode == "list" || mode == "quick" || mode == "full", "unknown mode");
    ggml_context * meta = nullptr;
    auto * g = gguf_init_from_file(argv[1], {true, &meta});
    check(g && meta, "reading GGUF metadata");
    std::ifstream stream(argv[1], std::ios::binary);
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    setenv("GGML_CUDA_MINICPM_LOG", "1", 1);
    ggml_backend_t dev = nullptr;
    std::set<std::tuple<int64_t, int64_t, int>> seen;
    if (mode != "list") {
#ifdef CPU_CHECK
        dev = ggml_backend_cpu_init();
        check(dev, "creating CPU backend");
        ggml_backend_cpu_set_n_threads(dev, 10);
#else
        dev = ggml_backend_cuda_init(0);
        check(dev, "creating CUDA backend");
#endif
        std::puts("tensor,type,experts,tokens,routing,width,values,different,max_abs,median_us");
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const std::string name = gguf_get_tensor_name(g, i);
        if (name.find("_exps.weight") == std::string::npos) continue;
        auto * t = ggml_get_tensor(meta, name.c_str());
        if (!seen.emplace(t->ne[0], t->ne[1], t->type).second) continue;
        if (mode == "list") {
            std::printf("%s %s %ld x %ld x %ld\n", name.c_str(), ggml_type_name(t->type),
                       (long)t->ne[0], (long)t->ne[1], (long)t->ne[2]);
            continue;
        }
#ifdef CPU_CHECK
        if (t->type != GGML_TYPE_Q4_K) continue;
#endif
        auto * wc = ggml_init({1024 * 1024, nullptr, true});
        auto * w = ggml_dup_tensor(wc, t);
        ggml_set_name(w, t->name);
        auto wb = ggml_backend_alloc_ctx_tensors(wc, dev);
        check(wb, "allocating weight buffer");
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        {
            std::vector<char> bytes(ggml_nbytes(w));
            stream.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i));
            stream.read(bytes.data(), bytes.size());
            check(bool(stream), "reading selected tensor");
            ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
        }
        const std::vector<int> sizes = mode == "full" ?
            std::vector<int>{1, 8, 9, 17, 31, 32, 64, 84, 100, 127, 256, 512} :
            std::vector<int>{1, 9, 84};
        for (int n : sizes) {
            run(dev, w, n, false, n == 84 || mode == "full" ? 9 : 3);
            if (n == 84 || n == 512) run(dev, w, n, true, 3);
        }
        ggml_backend_buffer_free(wb);
        ggml_free(wc);
    }
    check(!seen.empty(), "no routed weights found");
    if (dev) ggml_backend_free(dev);
    gguf_free(g);
    ggml_free(meta);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "moe_check failed: %s\n", e.what());
    return 1;
}
