// Compare the ggml vision tower with the CoreML/ANE encoder on the same image.
// Usage: llama-omni-test-vision-ab <mmproj.gguf> <encoder.mlmodelc> <image.jpg> [image2.jpg]

#include "vision.h"
#include "clip_coreml/clip_coreml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);

    if (argc < 4) {
        fprintf(stderr, "Usage: %s <mmproj.gguf> <encoder.mlmodelc> <image.jpg> [image2.jpg]\n", argv[0]);
        return 2;
    }
    const char * gguf    = argv[1];
    const char * encoder = argv[2];
    const char * image   = argv[3];
    const char * image2  = argc > 4 ? argv[4] : nullptr;

    const void * probe = clip_coreml_loadModel_units(encoder, 0);
    if (!probe) {
        fprintf(stderr, "cannot load encoder %s\n", encoder);
        return 1;
    }
    const int capacity = clip_coreml_patch_capacity(probe);
    const int tokens   = clip_coreml_output_tokens(probe);
    const int dim      = clip_coreml_embed_dim(probe);
    const int pos_dim  = clip_coreml_pos_dim(probe);
    int grid_w = 0, grid_h = 0;
    clip_coreml_grid(probe, &grid_w, &grid_h);
    clip_coreml_closeModel(probe);
    printf("encoder: %d patches -> %d tokens, %d dim, grid %dx%d, pos=%d\n",
           capacity, tokens, dim, grid_w, grid_h, pos_dim);

    std::ifstream f(image, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "cannot open %s\n", image); return 1; }
    const size_t sz = (size_t) f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<unsigned char> bytes(sz);
    f.read((char *) bytes.data(), (std::streamsize) sz);

    vision_context_params vp{};
    vp.use_gpu = true;
    vp.verbosity = GGML_LOG_LEVEL_WARN;
    vp.coreml_model_path = nullptr;
    vision_ctx * ctx_ggml = vision_init(gguf, vp);
    if (!ctx_ggml) {
        fprintf(stderr, "note: ggml vision init failed; running the encoder liveness check only\n");
    } else {
        vision_set_fixed_grid_2d(ctx_ggml, grid_w, grid_h);
    }

    vision_context_params vp_ane = vp;
    vp_ane.coreml_model_path = encoder;
    vision_ctx * ctx_ane = vision_init(gguf, vp_ane);
    if (!ctx_ane || !vision_coreml_active(ctx_ane)) {
        fprintf(stderr, "vision_init(coreml) failed or encoder not used\n");
        return 1;
    }

    auto run = [&](vision_ctx * c, const char * tag, std::vector<float> & out) -> bool {
        vision_image_u8 * img = vision_image_u8_init();
        if (!vision_image_load_from_bytes(bytes.data(), bytes.size(), img)) {
            fprintf(stderr, "%s: load image failed\n", tag);
            return false;
        }
        vision_image_f32_batch batch;
        if (!vision_image_preprocess(c, img, &batch) || batch.entries.empty()) {
            fprintf(stderr, "%s: preprocess failed\n", tag);
            return false;
        }
        auto * prep = batch.entries[0].get();
        const int embd = (int) vision_n_mmproj_embd(c);
        printf("%s: tile %dx%d (%d patches), embd=%d, n_output_tokens=%d, src=%dx%d\n",
               tag, prep->nx, prep->ny, (prep->nx / 14) * (prep->ny / 14), embd,
               (int) vision_n_output_tokens(c), prep->src_nx, prep->src_ny);
        {
            double s = 0, s2 = 0;
            for (float v : prep->buf) { s += v; s2 += (double) v * v; }
            printf("  input: n=%zu mean=%.6f rms=%.6f first=%.6f %.6f %.6f\n",
                   prep->buf.size(), s / (double) prep->buf.size(),
                   std::sqrt(s2 / (double) prep->buf.size()),
                   prep->buf[0], prep->buf[1], prep->buf[2]);
        }
        out.assign((size_t) tokens * (size_t) dim, 0.0f);
        const auto timeit = [&](int reps) {
            std::vector<double> ms;
            for (int i = 0; i < reps; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = vision_image_encode(c, 8, prep, out.data());
                ms.push_back(std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0).count());
                if (!ok) {
                    return std::make_pair(false, 0.0);
                }
            }
            std::sort(ms.begin(), ms.end());
            return std::make_pair(true, ms[ms.size() / 2]);
        };

        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = vision_image_encode(c, 8, prep, out.data());
        const double cold = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();
        if (!ok) {
            return false;
        }
        const auto warm = timeit(5);
        printf("  encode %s: cold %.2f ms, warm median %.2f ms\n", tag, cold, warm.second);
        return warm.first;
    };

    std::vector<float> a, b;
    if (ctx_ggml) {
        if (!run(ctx_ggml, "ggml", a)) { fprintf(stderr, "ggml encode failed\n"); return 1; }
    }
    if (!run(ctx_ane,  "ane ", b)) { fprintf(stderr, "ane encode failed\n");  return 1; }

    if (!ctx_ggml) {
        printf("single side: ane[0..2]=%.6f %.6f %.6f\n", b[0], b[1], b[2]);
        vision_free(ctx_ane);
        return 0;
    }
    const size_t n = std::min(a.size(), b.size());
    double dot = 0, na = 0, nb = 0, d2 = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * b[i];
        na  += (double) a[i] * a[i];
        nb  += (double) b[i] * b[i];
        d2  += (double) (a[i] - b[i]) * (a[i] - b[i]);
    }
    const double cos   = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    const double relL2 = std::sqrt(d2) / (std::sqrt(na) + 1e-12);
    printf("cos=%.6f  relative L2=%.4f  (%zu floats)\n", cos, relL2, n);
    for (int t = 0; t < 3 && (size_t) (t + 1) * 2048 <= n; ++t) {
        double s_a = 0, s_b = 0;
        for (int k = 0; k < 2048; ++k) {
            s_a += (double) a[t * 2048 + k] * a[t * 2048 + k];
            s_b += (double) b[t * 2048 + k] * b[t * 2048 + k];
        }
        printf("  tok%d |ggml|=%.3f |ane|=%.3f  ggml[0..2]=%.4f %.4f %.4f  ane[0..2]=%.4f %.4f %.4f\n",
               t, std::sqrt(s_a), std::sqrt(s_b),
               a[t * 2048], a[t * 2048 + 1], a[t * 2048 + 2],
               b[t * 2048], b[t * 2048 + 1], b[t * 2048 + 2]);
    }

    {
        std::vector<float> ac(n), bc(n);
        double mc = 0, md = 0;
        for (int t = 0; t < (int)(n / 2048); ++t) {
            double ma = 0, mb = 0;
            for (int k = 0; k < 2048; ++k) { ma += a[t*2048+k]; mb += b[t*2048+k]; }
            ma /= 2048; mb /= 2048;
            for (int k = 0; k < 2048; ++k) {
                ac[t*2048+k] = (float)(a[t*2048+k] - ma);
                bc[t*2048+k] = (float)(b[t*2048+k] - mb);
            }
        }
        double d = 0, la = 0, lb = 0;
        for (size_t i = 0; i < n; ++i) { d += (double)ac[i]*bc[i]; la += (double)ac[i]*ac[i]; lb += (double)bc[i]*bc[i]; }
        mc = d / (std::sqrt(la)*std::sqrt(lb) + 1e-12);
        double num = 0, den_a = 0, den_b = 0;
        for (int t = 0; t < (int)(n / 2048); ++t) {
            double na = 0, nb2 = 0;
            for (int k = 0; k < 2048; ++k) { na += (double)ac[t*2048+k]*ac[t*2048+k]; nb2 += (double)bc[t*2048+k]*bc[t*2048+k]; }
            const double sa = std::sqrt(na) + 1e-12, sb = std::sqrt(nb2) + 1e-12;
            for (int k = 0; k < 2048; ++k) {
                num += ((double)ac[t*2048+k]/sa) * ((double)bc[t*2048+k]/sb);
                den_a += 1; den_b += 1;
            }
        }
        printf("centered cos=%.6f   per-token-normalized dot/2048=%.6f\n", mc,
               num / (double)(n / 2048) / 2048.0);
        (void)md;
    }
    {
        const int ntok = (int) (n / 2048);
        int diag_hits = 0, perm_hits = 0;
        double best_off = 0.0;
        for (int i = 0; i < ntok; ++i) {
            double best = -1.0; int best_j = -1;
            for (int j = 0; j < ntok; ++j) {
                double d = 0, la = 0, lb = 0;
                for (int k = 0; k < 2048; ++k) {
                    const double x = a[j * 2048 + k], y = b[i * 2048 + k];
                    d += x * y; la += x * x; lb += y * y;
                }
                const double c = d / (std::sqrt(la) * std::sqrt(lb) + 1e-12);
                if (c > best) { best = c; best_j = j; }
            }
            if (best_j == i && best > 0.9) ++diag_hits;
            if (best_j != i && best > 0.9) { ++perm_hits; if (best > best_off) best_off = best; }
        }
        printf("token match: diagonal %d/%d, off-diagonal %d (best cos=%.4f)\n",
               diag_hits, ntok, perm_hits, best_off);
    }

    if (image2) {
        std::ifstream f2(image2, std::ios::binary | std::ios::ate);
        if (f2) {
            const size_t sz2 = (size_t) f2.tellg();
            f2.seekg(0, std::ios::beg);
            std::vector<unsigned char> bytes2(sz2);
            f2.read((char *) bytes2.data(), (std::streamsize) sz2);

            auto run2 = [&](vision_ctx * c, std::vector<float> & out) -> bool {
                vision_image_u8 * img = vision_image_u8_init();
                if (!vision_image_load_from_bytes(bytes2.data(), bytes2.size(), img)) return false;
                vision_image_f32_batch batch;
                if (!vision_image_preprocess(c, img, &batch) || batch.entries.empty()) return false;
                out.assign((size_t) tokens * (size_t) dim, 0.0f);
                return vision_image_encode(c, 8, batch.entries[0].get(), out.data());
            };
            auto cosine = [](const std::vector<float> & x, const std::vector<float> & y) {
                double d = 0, lx = 0, ly = 0;
                const size_t m = std::min(x.size(), y.size());
                for (size_t i = 0; i < m; ++i) { d += (double)x[i]*y[i]; lx += (double)x[i]*x[i]; ly += (double)y[i]*y[i]; }
                return d / (std::sqrt(lx)*std::sqrt(ly) + 1e-12);
            };
            std::vector<float> a2, b2;
            if (run2(ctx_ggml, a2) && run2(ctx_ane, b2)) {
                printf("adjacent frames: ggml=%.4f  ane=%.4f\n",
                       cosine(a, a2), cosine(b, b2));
            }
        }
    }

    vision_free(ctx_ggml);
    vision_free(ctx_ane);
    return 0;
}
