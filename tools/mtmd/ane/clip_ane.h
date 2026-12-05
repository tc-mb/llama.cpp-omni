//
// clip_ane.h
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

/// Loads a compiled CoreML model.
///
/// Accepts a `.mlmodelc` directory, or a `.mlpackage` which is compiled into the
/// caches directory on first use (compilation takes tens of seconds, so prefer
/// shipping the compiled form).
const void * clip_ane_loadModel(const char * model_path);

void clip_ane_closeModel(const void * model);

/// Encodes one preprocessed image.
///
/// `buf` is `nx * ny * 3` floats, interleaved RGB, already scaled to [-1, 1] — the
/// same contract as `clip_qnn_encode`, because the caller does not need to know which
/// accelerator is in use.
///
/// The grid is fixed at `patch_h * patch_w` patches. An image with fewer patches is
/// zero-padded at the end of the strip; a larger one is truncated. Returns 0 on
/// success.
int clip_ane_encode(const void * model, const float * buf, int nx, int ny, float * vec);

/// Number of patches the loaded model was exported for, and the token count it emits.
/// Lets the caller decide whether the image fits before paying for a padded run.
int clip_ane_patch_capacity(const void * model);
int clip_ane_output_tokens(const void * model);

#if __cplusplus
}
#endif
