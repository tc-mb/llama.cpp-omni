#pragma once

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>
#include <vector>
#include <memory>
#include <mutex>

struct vision_ctx;

struct vision_image_size {
    int width;
    int height;
};

// RGB uint8 image
struct vision_image_u8 {
    int nx;
    int ny;

    // Original size before any fixed-strip normalization.
    int src_nx = 0;
    int src_ny = 0;

    std::vector<uint8_t> buf;
};

// For images, buf.size() == nx*ny*3
//     Memory layout: RGBRGBRGB...
// For audio, only one channel is used, buf.size() == nx*ny
//     nx will be n_frames and ny will be n_mel
struct vision_image_f32 {
    int nx;
    int ny;

    // Original size before fixed-strip normalization.
    int src_nx = 0;
    int src_ny = 0;

    std::vector<float> buf;
};

// forward declarations for deleters
void vision_image_u8_free(struct vision_image_u8  * img);
void vision_image_f32_free(struct vision_image_f32 * img);

struct vision_image_u8_deleter {
    void operator()(vision_image_u8 * val) { vision_image_u8_free(val); }
};
typedef std::unique_ptr<vision_image_u8, vision_image_u8_deleter> vision_image_u8_ptr;
struct vision_image_u8_batch {
    std::vector<vision_image_u8_ptr> entries;
};

struct vision_image_f32_deleter {
    void operator()(vision_image_f32 * val) { vision_image_f32_free(val); }
};
typedef std::unique_ptr<vision_image_f32, vision_image_f32_deleter> vision_image_f32_ptr;
struct vision_image_f32_batch {
    std::vector<vision_image_f32_ptr> entries;

    // for llava-uhd style models, we need to know the grid size
    // note: entries.size() == grid_x * grid_y + 1 (one overview image)
    int grid_x = 0;
    int grid_y = 0;

    vision_image_f32_batch clone() const {
        vision_image_f32_batch new_batch{
            /* entries  */ {},
            /* grid_x   */ grid_x,
            /* grid_y   */ grid_y,
        };
        new_batch.entries.reserve(entries.size());
        for (const auto & entry : entries) {
            new_batch.entries.emplace_back(new vision_image_f32(*entry));
        }
        return new_batch;
    }
};

struct vision_context_params {
    bool use_gpu;
    enum ggml_log_level verbosity;
    const char * coreml_model_path; // path to CoreML model (.mlmodelc) for ANE acceleration
    // 0 = CPU+ANE, 1 = CPU+GPU, 2 = CoreML auto.
    int coreml_compute_units = 0;
};


//
// vision functions
//

// vision layers
struct vision_ctx * vision_init(const char * fname, struct vision_context_params ctx_params);
void vision_free(struct vision_ctx * ctx);

// Weights/execution split:
//   vision_weights_load       loads the weights (vision_model tensors, data
//                             ctx, weight buffer); call once per config
//   vision_init_from_weights  borrows the weight tensors and creates an
//                             execution ctx: own backend, sched, compute
//                             buffer and per-session slicing/batch config
//   vision_init               compatibility entry = load + from_weights
struct vision_weights;

struct vision_weights * vision_weights_load(const char * fname, struct vision_context_params ctx_params);
void vision_weights_free(struct vision_weights * w);
// own_weights=true: vision_free also releases w on success, and w is released
// here on failure. The shared path (own_weights=false) only borrows.
struct vision_ctx * vision_init_from_weights(struct vision_weights * w, struct vision_context_params ctx_params, bool own_weights = false);

// Projector output dim read from the weights without creating an execution
// ctx, for checking against the LLM input dim before session creation.
int vision_weights_n_mmproj_embd(const struct vision_weights * w);

// Preload the CoreML encoder before the LLM is loaded; vision_init takes ownership.
bool vision_coreml_preload(const char * modelc_path);
extern void * g_preloaded_encoder;

// True when the CoreML encoder replaces the ggml vision tower.
bool vision_coreml_active(const struct vision_ctx * ctx);

// Force preprocessing to a fixed patch grid (A/B tests).
void vision_set_fixed_grid(struct vision_ctx * ctx, int n);
void vision_set_fixed_grid_2d(struct vision_ctx * ctx, int gw, int gh);

// vision processor
void vision_image_u8_free(struct vision_image_u8  * img);
void vision_image_f32_free(struct vision_image_f32 * img);
struct vision_image_u8        * vision_image_u8_init (void);
struct vision_image_f32       * vision_image_f32_init(void);
struct vision_image_f32_batch * vision_image_f32_batch_init(void);

// decode an encoded image (PNG/JPEG/...) from memory into a vision_image_u8
bool vision_image_load_from_bytes(const unsigned char * bytes, size_t bytes_length, struct vision_image_u8 * img);

// vision query
int vision_n_output_tokens(const struct vision_ctx * ctx);

// Output token count for a specific image (grid-dependent for O5).
int vision_n_output_tokens_for_image(const struct vision_ctx * ctx, const struct vision_image_f32 * img);
// Per-ctx encode lock: one vision_ctx's backend and compute buffers cannot run
// concurrently; the O5 encode paths take this lock (background prefill and the
// caller may encode at the same time). o4.5 does not use it.
std::mutex & vision_encode_mutex(struct vision_ctx * ctx);
int vision_n_mmproj_embd(const struct vision_ctx * ctx);

// vision preprocess
bool vision_image_preprocess(struct vision_ctx * ctx, const struct vision_image_u8 * img, struct vision_image_f32_batch * res_imgs );

// vision forward
bool vision_image_encode      (struct vision_ctx * ctx, int n_threads, struct vision_image_f32 * img, float * vec);
bool vision_image_batch_encode(struct vision_ctx * ctx, int n_threads, const struct vision_image_f32_batch * imgs, float * vec);

// batch encode 开关：是否对多个尺寸相同的 slice 启用批量编码优化
// 默认关闭；只有大图/高清高刷等 slice 数较多的场景才建议开启
void vision_set_batch_encode(struct vision_ctx * ctx, bool enable);
bool vision_get_batch_encode(const struct vision_ctx * ctx);

// CoreML / ANE support
void vision_set_coreml_model_path(struct vision_ctx * ctx, const char * coreml_model_path);
bool vision_coreml_warmup(struct vision_ctx * ctx);
bool vision_image_batch_encode_coreml(struct vision_ctx * ctx, const struct vision_image_f32_batch * imgs, float * vec);

// TRT support
void vision_set_trt_vision_engine_path(struct vision_ctx * ctx, const char * engine_path);
bool vision_trt_warmup(struct vision_ctx * ctx);
bool vision_image_batch_encode_trt(struct vision_ctx * ctx, const struct vision_image_f32_batch * imgs, float * vec);
