#pragma once

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>
#include <vector>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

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


// ---- Packed VPM execution / device preprocessing (O5 + o4.5) ----

struct vision_preprocess_options {
    bool device = false;                 // true: GPU preprocessing (CUDA); false: CPU (applies to packed and legacy per-slice preprocessing)
};

// Per-chunk geometry/token counts of one frame (overview first, then slices).
struct vision_chunk_plan {
    int nx = 0, ny = 0;                  // preprocessed chunk pixel size
    int patch_x = 0, patch_y = 0;        // patch grid
    int tokens_in = 0;                   // patch_x * patch_y (ViT input tokens)
    int tokens_ds = 0;                   // O5: after layer-6 2x2 merger (0 for o4.5)
    int tokens_out = 0;                  // output tokens (o4.5: query num)
    int token_offset_in = 0;
    int token_offset_ds = 0;
    int token_offset_out = 0;
};

struct vision_image_plan {
    int image_w = 0, image_h = 0;
    int grid_x = 0, grid_y = 0;          // 0,0 when unsliced
    std::vector<vision_chunk_plan> chunks;
    int total_tokens_in = 0;
    int total_tokens_ds = 0;
    int total_tokens_out = 0;
};

// Result of image preprocessing in the packed VPM input layout.
// CPU mode: pixels holds packed F32 [C][14][total_tokens_in*14].
// Device mode: pixels is empty and device_pixels points to a CUDA buffer with
// the same layout (owned by the vision_ctx workspace; valid until the next
// preprocess call on that ctx).
struct vision_packed_input {
    vision_image_plan plan;
    bool device = false;
    std::vector<float> pixels;
    const float * device_pixels = nullptr;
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

// vision forward: legacy single-image GGML path, kept as serial reference
// (and CoreML/ANE dispatch when configured). Production uses vision_image_packed_encode.
bool vision_image_encode(struct vision_ctx * ctx, int n_threads, struct vision_image_f32 * img, float * vec);

// Packed VPM API (2D packed token dimension, chunk-isolated attention).
void vision_set_preprocess_options(struct vision_ctx * ctx, const struct vision_preprocess_options * opts);
struct vision_preprocess_options vision_get_preprocess_options(const struct vision_ctx * ctx);

// Geometry/token plan only (no pixels needed; usable before image load).
bool vision_image_make_plan(const struct vision_ctx * ctx, int width, int height, struct vision_image_plan * plan);
// Preprocess one decoded image into packed VPM input (CPU or device per options).
bool vision_image_packed_preprocess(struct vision_ctx * ctx, const struct vision_image_u8 * img, struct vision_packed_input * out);
// Run the packed VPM graph on a preprocessed input. out must have
// vision_n_mmproj_embd(ctx) * plan.total_tokens_out floats: layout [embd, total_tokens_out].
bool vision_packed_encode(struct vision_ctx * ctx, int n_threads, const struct vision_packed_input * in, float * out);
// Convenience: preprocess + packed encode, split output per chunk.
bool vision_image_packed_encode(struct vision_ctx * ctx, int n_threads, const struct vision_image_u8 * img,
                                std::vector<std::vector<float>> & chunks, struct vision_image_plan * plan_out = nullptr);
// Copy device-packed pixels (if device mode) or CPU packed pixels back to host.
bool vision_packed_pixels_to_host(struct vision_ctx * ctx, const struct vision_packed_input * in, std::vector<float> & out);
// Synchronize the vision backend stream (for timing device preprocessing).
void vision_sync(struct vision_ctx * ctx);

// CoreML / ANE support
void vision_set_coreml_model_path(struct vision_ctx * ctx, const char * coreml_model_path);
bool vision_coreml_warmup(struct vision_ctx * ctx);
bool vision_image_batch_encode_coreml(struct vision_ctx * ctx, const struct vision_image_f32_batch * imgs, float * vec);

// TRT support
void vision_set_trt_vision_engine_path(struct vision_ctx * ctx, const char * engine_path);
bool vision_trt_warmup(struct vision_ctx * ctx);
bool vision_image_batch_encode_trt(struct vision_ctx * ctx, const struct vision_image_f32_batch * imgs, float * vec);
