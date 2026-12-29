/**
 * VPM legacy serial vs packed 数值对照测试。
 *
 * 输入同一张图片：先用 vision_image_load_from_bytes（启用 libjpeg 时走 libjpeg）
 * 解码一次，再分别用同一个预处理后端（cpu / gpu）生成
 *   - legacy per-chunk f32 输入（vision_image_preprocess）
 *   - packed 输入（vision_image_packed_preprocess）
 * 先断言两条预处理产物的像素值逐元素一致（同一预处理），再分别执行
 * vision_image_encode（legacy serial）和 vision_packed_encode（packed），
 * 输出两者 embedding 的 MAE / max abs / RMSE / relative L2 / cosine。
 *
 * Usage:
 *   llama-omni-test-vpm <vision.gguf> <image> <max_slice_nums> [cpu|gpu]
 */

#include "vision.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

void vision_set_max_slice_nums(struct vision_ctx * ctx, int max_slice_nums);

namespace {

struct metrics {
    size_t elements = 0;
    double mae = 0.0;
    double max_abs = 0.0;
    double rmse = 0.0;
    double relative_l2 = 0.0;
    double cosine = 1.0;
};

static std::vector<char> read_file(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return {};
    }
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static bool unpack_packed(const vision_image_plan & plan, int ps, const std::vector<float> & packed,
                          std::vector<std::vector<float>> & per_chunk) {
    const size_t Wtot = (size_t) plan.total_tokens_in * ps;
    if (packed.size() != (size_t) 3 * ps * Wtot) {
        return false;
    }
    per_chunk.assign(plan.chunks.size(), {});
    for (size_t ci = 0; ci < plan.chunks.size(); ci++) {
        const auto & chunk = plan.chunks[ci];
        auto & buf = per_chunk[ci];
        buf.resize((size_t) chunk.nx * chunk.ny * 3);
        for (int y = 0; y < chunk.ny; y++) {
            const int r  = y / ps;
            const int ly = y % ps;
            for (int x = 0; x < chunk.nx; x++) {
                const int c  = x / ps;
                const int lx = x % ps;
                const size_t token_local = (size_t) r * chunk.patch_x + c;
                const size_t col = (size_t) (chunk.token_offset_in + token_local) * ps + lx;
                const size_t dst = ((size_t) y * chunk.nx + x) * 3;
                for (int ch = 0; ch < 3; ch++) {
                    buf[dst + ch] = packed[(size_t) ch * ps * Wtot + (size_t) ly * Wtot + col];
                }
            }
        }
    }
    return true;
}

static metrics compute_metrics(const std::vector<float> & ref, const std::vector<float> & got) {
    metrics m;
    const size_t n = std::min(ref.size(), got.size());
    m.elements = n;
    double sum_abs = 0.0;
    double sum_sq  = 0.0;
    double n_ref = 0.0;
    double n_got = 0.0;
    double dot   = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double a = ref[i];
        const double b = got[i];
        const double d = a - b;
        const double ad = std::fabs(d);
        if (ad > m.max_abs) m.max_abs = ad;
        sum_abs += ad;
        sum_sq  += d * d;
        n_ref   += a * a;
        n_got   += b * b;
        dot     += a * b;
    }
    if (n > 0) {
        m.mae  = sum_abs / (double) n;
        m.rmse = std::sqrt(sum_sq / (double) n);
    }
    m.relative_l2 = n_ref > 0.0 ? std::sqrt(sum_sq / n_ref) : 0.0;
    m.cosine = (n_ref > 0.0 && n_got > 0.0) ? dot / std::sqrt(n_ref * n_got) : 1.0;
    return m;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <vision.gguf> <image> <max_slice_nums> [cpu|gpu]\n", argv[0]);
        return 1;
    }
    const std::string weights_path = argv[1];
    const std::string image_path   = argv[2];
    const int max_slices           = std::atoi(argv[3]);
    const std::string pre_mode     = argc > 4 ? argv[4] : "cpu";
    if (pre_mode != "cpu" && pre_mode != "gpu") {
        std::fprintf(stderr, "invalid preprocess mode '%s' (expected cpu|gpu)\n", pre_mode.c_str());
        return 1;
    }

    const std::vector<char> img_bytes = read_file(image_path.c_str());
    if (img_bytes.empty()) {
        std::fprintf(stderr, "failed to read image: %s\n", image_path.c_str());
        return 1;
    }
    vision_image_u8 * image = vision_image_u8_init();
    if (!vision_image_load_from_bytes((const unsigned char *) img_bytes.data(), img_bytes.size(), image)) {
        std::fprintf(stderr, "failed to decode image: %s\n", image_path.c_str());
        vision_image_u8_free(image);
        return 1;
    }

    vision_context_params vparams{};
    vparams.use_gpu   = true;
    vparams.verbosity = GGML_LOG_LEVEL_WARN;
    vision_ctx * ctx = vision_init(weights_path.c_str(), vparams);
    if (!ctx) {
        std::fprintf(stderr, "vision_init failed\n");
        vision_image_u8_free(image);
        return 1;
    }
    vision_set_max_slice_nums(ctx, max_slices);

    vision_preprocess_options opts = vision_get_preprocess_options(ctx);
    opts.device = (pre_mode == "gpu");
    vision_set_preprocess_options(ctx, &opts);

    const int n_embd = vision_n_mmproj_embd(ctx);
    const int ps     = 14;
    const bool is_o5 = vision_is_minicpm_o_5(ctx);

    // 1) legacy per-chunk preprocessing
    vision_image_f32_batch pre;
    if (!vision_image_preprocess(ctx, image, &pre)) {
        std::fprintf(stderr, "vision_image_preprocess failed\n");
        vision_free(ctx);
        vision_image_u8_free(image);
        return 1;
    }

    // 2) packed preprocessing with the same backend
    vision_packed_input pin;
    if (!vision_image_packed_preprocess(ctx, image, &pin)) {
        std::fprintf(stderr, "vision_image_packed_preprocess failed\n");
        vision_free(ctx);
        vision_image_u8_free(image);
        return 1;
    }
    std::vector<float> packed_host;
    if (pin.device) {
        if (!vision_packed_pixels_to_host(ctx, &pin, packed_host)) {
            std::fprintf(stderr, "vision_packed_pixels_to_host failed\n");
            vision_free(ctx);
            vision_image_u8_free(image);
            return 1;
        }
    } else {
        packed_host = pin.pixels;
    }

    // 2a) verify both paths received identical preprocessed pixels
    std::vector<std::vector<float>> unpacked;
    if (!unpack_packed(pin.plan, ps, packed_host, unpacked)) {
        std::fprintf(stderr, "failed to unpack packed pixels\n");
        vision_free(ctx);
        vision_image_u8_free(image);
        return 1;
    }
    if (unpacked.size() != pre.entries.size()) {
        std::fprintf(stderr, "chunk count mismatch: legacy=%zu packed=%zu\n", pre.entries.size(), unpacked.size());
        vision_free(ctx);
        vision_image_u8_free(image);
        return 1;
    }
    size_t pix_n = 0, pix_ndiff = 0;
    double pix_max_diff = 0.0;
    for (size_t i = 0; i < unpacked.size(); i++) {
        if (pre.entries[i]->buf.size() != unpacked[i].size()) {
            std::fprintf(stderr, "chunk %zu pixel size mismatch: legacy=%zu packed=%zu\n",
                         i, pre.entries[i]->buf.size(), unpacked[i].size());
            vision_free(ctx);
            vision_image_u8_free(image);
            return 1;
        }
        for (size_t j = 0; j < unpacked[i].size(); j++) {
            const double d = std::fabs((double) pre.entries[i]->buf[j] - (double) unpacked[i][j]);
            if (d > pix_max_diff) pix_max_diff = d;
            if (pre.entries[i]->buf[j] != unpacked[i][j]) pix_ndiff++;
            pix_n++;
        }
    }

    // 3) legacy serial encode (one vision_image_encode per chunk)
    std::vector<std::vector<float>> serial_chunks(pre.entries.size());
    for (size_t i = 0; i < pre.entries.size(); i++) {
        const int tokens = vision_n_output_tokens_for_image(ctx, pre.entries[i].get());
        serial_chunks[i].resize((size_t) n_embd * tokens);
        if (!vision_image_encode(ctx, 4, pre.entries[i].get(), serial_chunks[i].data())) {
            std::fprintf(stderr, "legacy serial encode failed at chunk %zu\n", i);
            vision_free(ctx);
            vision_image_u8_free(image);
            return 1;
        }
    }

    // 4) packed encode
    const size_t total_out = (size_t) n_embd * pin.plan.total_tokens_out;
    std::vector<float> packed_flat(total_out);
    if (!vision_packed_encode(ctx, 4, &pin, packed_flat.data())) {
        std::fprintf(stderr, "packed encode failed\n");
        vision_free(ctx);
        vision_image_u8_free(image);
        return 1;
    }
    std::vector<std::vector<float>> packed_chunks(pin.plan.chunks.size());
    {
        size_t off = 0;
        for (size_t i = 0; i < pin.plan.chunks.size(); i++) {
            const size_t n = (size_t) n_embd * pin.plan.chunks[i].tokens_out;
            packed_chunks[i].assign(packed_flat.begin() + off, packed_flat.begin() + off + n);
            off += n;
        }
    }
    if (serial_chunks.size() != packed_chunks.size()) {
        std::fprintf(stderr, "output chunk count mismatch: serial=%zu packed=%zu\n",
                     serial_chunks.size(), packed_chunks.size());
        vision_free(ctx);
        vision_image_u8_free(image);
        return 1;
    }

    std::vector<float> serial_flat, packed_out_flat;
    for (size_t i = 0; i < serial_chunks.size(); i++) {
        if (serial_chunks[i].size() != packed_chunks[i].size()) {
            std::fprintf(stderr, "chunk %zu output size mismatch: serial=%zu packed=%zu\n",
                         i, serial_chunks[i].size(), packed_chunks[i].size());
            vision_free(ctx);
            vision_image_u8_free(image);
            return 1;
        }
        serial_flat.insert(serial_flat.end(), serial_chunks[i].begin(), serial_chunks[i].end());
        packed_out_flat.insert(packed_out_flat.end(), packed_chunks[i].begin(), packed_chunks[i].end());
    }

    const metrics all = compute_metrics(serial_flat, packed_out_flat);

    std::printf("[test-vpm] model=%s preprocess=%s packed_preprocess=%s chunks=%zu grid=%dx%d tokens_total=%d\n",
                is_o5 ? "o5" : "o45", pre_mode.c_str(), pin.device ? "device" : "cpu",
                serial_chunks.size(), pin.plan.grid_x, pin.plan.grid_y, pin.plan.total_tokens_out);
    std::printf("[test-vpm] preprocess_pixels elements=%zu max_abs=%.6e ndiff=%zu\n",
                pix_n, pix_max_diff, pix_ndiff);
    std::printf("[test-vpm] serial_vs_packed elements=%zu mae=%.6e max_abs=%.6e rmse=%.6e rel_l2=%.6e cosine=%.9f\n",
                all.elements, all.mae, all.max_abs, all.rmse, all.relative_l2, all.cosine);
    for (size_t i = 0; i < serial_chunks.size(); i++) {
        const metrics c = compute_metrics(serial_chunks[i], packed_chunks[i]);
        std::printf("[test-vpm] chunk %2zu tokens=%3d elements=%zu mae=%.6e max_abs=%.6e rel_l2=%.6e cosine=%.9f\n",
                    i, pin.plan.chunks[i].tokens_out, c.elements, c.mae, c.max_abs, c.relative_l2, c.cosine);
    }

    vision_free(ctx);
    vision_image_u8_free(image);
    return 0;
}
