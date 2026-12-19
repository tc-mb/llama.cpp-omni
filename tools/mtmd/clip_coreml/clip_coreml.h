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
/// The three options, measured on an iPad Pro M4 with the 35B encoder (one tile, full
/// tower, sustained):
///
///   Neural Engine   105 ms   relative L2 3.7%    leaves the GPU free
///   GPU             159 ms   relative L2 0.28%   competes with the LLM for the GPU
///   ggml graph      213 ms   the reference
///
/// So the GPU option is not there to be faster than the accelerator — it is not — but to be
/// accurate, and it is still quicker than falling back to the ggml graph. Pick it when a
/// frame is encoded once and the extra accuracy matters more than leaving the GPU alone.
///
/// A mismatch here was previously reported as a crash on the second prediction. That turned
/// out to be two bugs elsewhere, both since fixed: the position input was being written at
/// the embedding width instead of the tower's width, and the tiling was changed before the
/// encoder had been accepted. Re-tested on iPad and Mac after the fixes, both complete five
/// rounds and answer correctly.
///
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
/// `pos` may be NULL when `clip_coreml_pos_dim()` is 0.
int clip_coreml_encode(const void * model, const float * buf, int nx, int ny,
                       const float * pos, float * vec);

/// Number of patches the loaded model was exported for, and the token count it emits.
/// Lets the caller decide whether the image fits before paying for a padded run.
int clip_coreml_patch_capacity(const void * model);
int clip_coreml_output_tokens(const void * model);

/// Patch grid (columns, rows) the encoder was exported for; 0 when unknown.
int clip_coreml_grid(const void * model, int * grid_w, int * grid_h);
int clip_coreml_read_grid(const char * path, int * grid_w, int * grid_h);

/// Read model shapes from metadata.json without loading the model.
int clip_coreml_read_shapes(const char * path, int * patch, int * patches,
                            int * tokens, int * embed, int * pos_dim);

/// Width of the embedding the model emits. Must match the projector's, or the caller's
/// output buffer is the wrong size.
int clip_coreml_embed_dim(const void * model);

/// Width of the position rows the model expects: the ViT width, which is not .
int clip_coreml_pos_dim(const void * model);

#if __cplusplus
}
#endif
