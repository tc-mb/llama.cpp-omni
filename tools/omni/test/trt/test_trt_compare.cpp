// Compare GGUF and TRT vision encoder outputs on the same input.
// Build: ./build_trt.sh llama-omni-test-trt-compare
#include "vision.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static bool file_exists(const char * path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

// Time repeated full encodes (preprocess excluded). Returns "avg min max" in ms.
static std::string bench_encode(struct vision_ctx * ctx, vision_image_f32 * img, float * out) {
    const int warmup = 5;
    const int iters  = 30;
    std::vector<double> ms(iters);
    for (int i = 0; i < warmup + iters; i++) {
        const int64_t t0 = ggml_time_us();
        if (!vision_image_encode(ctx, 4, img, out)) {
            return "encode failed";
        }
        const double dt = (ggml_time_us() - t0) / 1000.0;
        if (i >= warmup) {
            ms[i - warmup] = dt;
        }
    }
    double sum = 0, mn = 1e9, mx = 0;
    for (double v : ms) { sum += v; mn = std::min(mn, v); mx = std::max(mx, v); }
    char buf[128];
    snprintf(buf, sizeof(buf), "encode avg %.2f ms (min %.2f, max %.2f, %d iters)", sum/iters, mn, mx, iters);
    return buf;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <vision.gguf> <vision.plan> <image.jpg>\n", argv[0]);
        return 1;
    }
    const char * gguf_path = argv[1];
    const char * plan_path = argv[2];
    const char * img_path  = argv[3];

    ggml_time_init();

    // Load image
    std::ifstream f(img_path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open: %s\n", img_path); return 1; }
    size_t sz = f.tellg(); f.seekg(0, std::ios::beg);
    std::vector<unsigned char> buf(sz); f.read((char*)buf.data(), sz);

    struct vision_image_u8 * img_u8 = vision_image_u8_init();
    vision_image_load_from_bytes(buf.data(), sz, img_u8);

    // --- 1. GGUF encode ---
    fprintf(stderr, "=== GGUF encode ===\n");
    {
        vision_context_params vp;
        vp.use_gpu = true; vp.verbosity = GGML_LOG_LEVEL_WARN; vp.coreml_model_path = nullptr;
        struct vision_ctx * ctx = vision_init(gguf_path, vp);
        if (!ctx) { fprintf(stderr, "vision_init GGUF failed\n"); return 1; }

        vision_image_f32_batch batch;
        vision_image_preprocess(ctx, img_u8, &batch);

        int n_tokens = vision_n_output_tokens(ctx);
        int n_embd = vision_n_mmproj_embd(ctx);
        int total = n_tokens * n_embd;
        std::vector<float> emb(total);
        // Use vision_image_encode so the TRT path is actually exercised in the
        // TRT case below (vision_image_batch_encode always runs the ggml graph).
        vision_image_encode(ctx, 4, batch.entries[0].get(), emb.data());

        double s = 0; for (float v : emb) s += v;
        double s2 = 0; for (float v : emb) s2 += (double)v * v;
        fprintf(stderr, "GGUF: %dx%d img -> %dx%d emb, mean=%.6f L2=%.3f\n",
                batch.entries[0]->nx, batch.entries[0]->ny, n_tokens, n_embd, s/total, std::sqrt(s2));
        fprintf(stderr, "GGUF: %s\n", bench_encode(ctx, batch.entries[0].get(), emb.data()).c_str());

        // Write to stdout
        fwrite(emb.data(), sizeof(float), total, stdout);
        vision_free(ctx);
    }

    // --- 2. TRT encode ---
    fprintf(stderr, "\n=== TRT encode ===\n");
    {
        vision_context_params vp;
        vp.use_gpu = true; vp.verbosity = GGML_LOG_LEVEL_WARN; vp.coreml_model_path = nullptr;
        struct vision_ctx * ctx = vision_init(gguf_path, vp);
        if (!ctx) { fprintf(stderr, "vision_init TRT failed\n"); return 1; }

        // Set TRT engine path (must be done before encode)
        vision_set_trt_vision_engine_path(ctx, plan_path);

        vision_image_f32_batch batch;
        vision_image_preprocess(ctx, img_u8, &batch);

        int n_tokens = vision_n_output_tokens(ctx);
        int n_embd = vision_n_mmproj_embd(ctx);
        int total = n_tokens * n_embd;
        std::vector<float> emb(total);
        if (!vision_image_encode(ctx, 4, batch.entries[0].get(), emb.data())) {
            fprintf(stderr, "TRT vision encode failed\n");
            return 1;
        }

        double s = 0; for (float v : emb) s += v;
        double s2 = 0; for (float v : emb) s2 += (double)v * v;
        fprintf(stderr, "TRT:  %dx%d img -> %dx%d emb, mean=%.6f L2=%.3f\n",
                batch.entries[0]->nx, batch.entries[0]->ny, n_tokens, n_embd, s/total, std::sqrt(s2));
        fprintf(stderr, "TRT:  %s\n", bench_encode(ctx, batch.entries[0].get(), emb.data()).c_str());

        // Write to stdout (appended after GGUF data)
        fwrite(emb.data(), sizeof(float), total, stdout);
        vision_free(ctx);
    }

    vision_image_u8_free(img_u8);
    return 0;
}
