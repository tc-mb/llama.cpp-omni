//
// clip_coreml.h
//
// C bridge for a CoreML vision encoder running on the Apple Neural Engine.
//
// Modelled on clip_qnn.h: same three-call shape, same "return non-zero and the caller
// falls back to ggml" contract, so the encoder stays optional and never a hard
// dependency.
//

#pragma once

#include <stdint.h>

#if __cplusplus
extern "C" {
#endif

/// Which compute units the encoder may use.
///
/// The choice trades accuracy against contention, and on the Mac it is not close on
/// either axis. Measured on the exported V4.7 tower, against the same weights in fp32:
///
///   Neural Engine  ~105 ms   relative L2 error 3.7%   cos 0.99907
///   GPU    ~42 ms   relative L2 error 0.28%  cos 0.99999
///
/// The Neural Engine number is not a tuning problem: CoreML fuses a projection with the
/// activation that follows it into a single kernel whose epilogue accumulates in fp16,
/// and that is 26x less accurate than the same projection without an activation. It
/// does not change if the activation is rewritten, the projection is chunked or
/// expressed as a 1x1 convolution, or a barrier is placed between them.
///
/// What the Neural Engine buys is a free GPU. That matters when frames are encoded back to back
/// while the LLM is generating, and not at all for a single image before decoding.
///
/// Measured on an iPhone 18 Pro Max, full tower, 1024 patches, sustained:
///
///   Neural Engine       54 ms/frame, ~34 %/hr battery, idle 1.8
///   ggml graph on Metal 124 ms/frame, ~36 %/hr battery, idle 1.8
///
/// Power draw is close, but energy per image is not: it finishes in 43% of the
/// time at the same draw, so roughly 2.4x less energy per frame, and it does not take
/// the GPU away from the LLM.
///
/// KNOWN ISSUE with CLIP_COREML_UNITS_GPU: on a device it returns a SIGSEGV on the second
/// prediction. The first one succeeds (~237 ms, versus 134 ms for the ggml graph), so
/// the model and the shape are fine; the likely cause is the bridge's zero-copy
/// MLMultiArray, whose buffer a GPU-executed model does not read synchronously. Use
/// CLIP_COREML_UNITS_NE, or fix the bridge before relying on GPU. To price the GPU path
/// today, run the ggml graph instead: pass `-no-coreml` in the app.
typedef enum clip_coreml_units {
    CLIP_COREML_UNITS_NE = 0, // CPU + Neural Engine: least contention, least accurate
    CLIP_COREML_UNITS_GPU = 1, // CPU + GPU: most accurate
    CLIP_COREML_UNITS_ALL = 2, // let CoreML place each op (it picks the Neural Engine here)
} clip_coreml_units;

/// Loads a compiled CoreML model.
///
/// Accepts a `.mlmodelc` directory, or a `.mlpackage` which is compiled into the
/// caches directory on first use (compilation takes tens of seconds, so prefer
/// shipping the compiled form).
const void * clip_coreml_loadModel(const char * model_path);

/// Same, with an explicit choice of compute units.
const void * clip_coreml_loadModel_units(const char * model_path, int units);

void clip_coreml_closeModel(const void * model);

/// Encodes one preprocessed image.
///
/// `buf` is `nx * ny * 3` floats, interleaved RGB, already scaled to [-1, 1] — the
/// same contract as `clip_qnn_encode`, because the caller does not need to know which
/// accelerator is in use.
///
/// The grid is fixed at `patch_h * patch_w` patches. An image with fewer patches is
/// zero-padded at the end of the strip; a larger one is truncated. Returns 0 on
/// success.
/// Encodes one tile.
///
/// `pos` holds `clip_coreml_patch_capacity * clip_coreml_pos_dim` floats: the gathered
/// position rows for this tile, one per strip slot. Positions are
/// `bucket = floor(70 * i / side)` per axis, so they follow the patch grid the tile was cut
/// from rather than the fixed strip it was packed into.
///
/// They are computed on the host and passed in, rather than gathered inside the model. Both
/// give the same answer, but an `index_select` in the graph stops CoreML from scheduling the
/// model on the Neural Engine: measured on the full tower, 105 ms on the accelerator with
/// the rows supplied against 177 ms when the model gathered them — worse than the 122 ms the
/// same graph takes on the CPU alone. The upload costs nothing measurable.
int clip_coreml_encode(const void * model, const float * buf, int nx, int ny,
                       const float * pos, float * vec);

/// Number of patches the loaded model was exported for, and the token count it emits.
/// Lets the caller decide whether the image fits before paying for a padded run.
int clip_coreml_patch_capacity(const void * model);
int clip_coreml_output_tokens(const void * model);

/// Width of the embedding the model emits. Must match the projector's, or the caller's
/// output buffer is the wrong size.
int clip_coreml_embed_dim(const void * model);

/// Width of the position rows the model expects: the ViT width, which is not .
int clip_coreml_pos_dim(const void * model);

#if __cplusplus
}
#endif
