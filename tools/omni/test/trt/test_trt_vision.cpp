// Standalone TRT vision encoder benchmark.
// Build: cmake -DENABLE_TRT_VISION=ON ... && cmake --build . --target llama-omni-test-trt-vision
// Run:   OMNI_TRT_VISION_ENGINE=<plan> ./bin/llama-omni-test-trt-vision
//
// The engine is exported with a dynamic patch count, so this sweeps several
// patch counts inside the engine's optimization profile.

#include "trt/omni_trt.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main() {
    const char * engine_path = std::getenv("OMNI_TRT_VISION_ENGINE");
    if (!engine_path || !engine_path[0]) {
        std::fprintf(stderr, "Usage: OMNI_TRT_VISION_ENGINE=<plan> %s\n",
                     "llama-omni-test-trt-vision");
        return 1;
    }

    omni::vision::OmniTrt trt_vision;
    if (!trt_vision.init(engine_path)) {
        std::fprintf(stderr, "OmniTrt init failed\n");
        return 1;
    }

    const int patch  = trt_vision.patch_size();
    const int out_dim = trt_vision.out_dim();
    const int n_query = trt_vision.n_out_tokens();
    if (patch <= 0 || out_dim <= 0 || n_query <= 0) {
        std::fprintf(stderr, "engine reported invalid shapes\n");
        return 1;
    }

    std::vector<int> probes = {
        trt_vision.min_patches(),
        trt_vision.max_patches() / 2,
        trt_vision.max_patches(),
    };
    probes.erase(std::remove_if(probes.begin(), probes.end(),
                                [&](int n) { return n < trt_vision.min_patches() || n > trt_vision.max_patches(); }),
                 probes.end());
    std::sort(probes.begin(), probes.end());
    probes.erase(std::unique(probes.begin(), probes.end()), probes.end());

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    constexpr int kIters = 50;

    std::fprintf(stderr, "=== TRT Vision Encoder Benchmark ===\n");
    std::fprintf(stderr, "  Engine:      %s\n", engine_path);
    std::fprintf(stderr, "  Layout:      pixel [1, 3, %d, %d*n_pos]\n", patch, patch);
    std::fprintf(stderr, "  Output:      [1, %d, %d]\n", n_query, out_dim);
    std::fprintf(stderr, "  Patches:     [%d, %d]\n", trt_vision.min_patches(), trt_vision.max_patches());
    std::fprintf(stderr, "  Iterations:  %d\n\n", kIters);
    std::fprintf(stderr, "  %8s  %10s  %10s  %10s\n", "n_pos", "min(ms)", "avg(ms)", "max(ms)");

    for (int n_pos : probes) {
        std::vector<float>   pixel_values(static_cast<size_t>(3) * patch * patch * n_pos);
        std::vector<int32_t> position_ids(n_pos, 0);
        std::vector<float>   pos_embed(static_cast<size_t>(n_pos) * out_dim, 0.0f);
        std::vector<float>   features(static_cast<size_t>(n_query) * out_dim, 0.0f);
        for (auto & v : pixel_values) {
            v = dist(rng);
        }

        // warmup (also validates the shape is inside the profile)
        if (!trt_vision.run(n_pos, pixel_values.data(), position_ids.data(),
                            pos_embed.data(), features.data())) {
            std::fprintf(stderr, "  %8d  run failed\n", n_pos);
            continue;
        }

        double total_ms = 0.0;
        double min_ms   = 1e9;
        double max_ms   = 0.0;
        for (int i = 0; i < kIters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            if (!trt_vision.run(n_pos, pixel_values.data(), position_ids.data(),
                                pos_embed.data(), features.data())) {
                std::fprintf(stderr, "  %8d  run failed at iter %d\n", n_pos, i);
                break;
            }
            auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            total_ms += ms;
            min_ms = std::min(min_ms, ms);
            max_ms = std::max(max_ms, ms);
        }

        std::fprintf(stderr, "  %8d  %10.3f  %10.3f  %10.3f\n",
                     n_pos, min_ms, total_ms / kIters, max_ms);
    }

    return 0;
}
