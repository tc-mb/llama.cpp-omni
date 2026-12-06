# Making the CoreML vision encoder actually fire for V4.7

Status: **implemented** on `app/ios-npu` as the fixed-grid approach. Written 2026-12-06.

## The chosen approach: one fixed grid, letterbox every tile

A compiled model bakes one input shape, so the pipeline brings the tiles to *it* rather
than asking the model to accept whatever the preprocessor produced. Every emitted tile
is scaled to fit while keeping its aspect ratio, then padded with zeros to 448x448, which
is 32x32 = 1024 patches and 64 output tokens — the shape the exporter already bakes.

That covers the whole preprocessor's output with no second model and no shape
enumeration. Where the tile is not square the leftover margin is padding, so detail near
the shorter side is resampled away; this is the same trade the earlier LCO CoreML models
made, and it is why the behaviour is opt-in behind `fixed_slice_grid`.

Implementation:

- `clip_hparams::fixed_slice_grid` (`clip-model.h`), 0 = leave the grid to the model.
- Set from the encoder's own patch capacity when it loads (`clip.cpp`), so the two can
  never disagree: the grid is derived, not configured.
- Applied in `slice_image` (`mtmd-image.cpp`), the one place both the overview and every
  slice pass through.

Verified on the Mac by running the Catalyst app on an 853x640 image:

```
clip_init: CoreML vision encoder: 1024 patches -> 64 tokens
clip_init: tiles forced to 32x32 patches (448 px) for the encoder
vision encode  2 105.4 ms
```

No `using ggml` fallback line, which is the point: before this, every non-square image
logged a patch-count mismatch and ran on the ggml graph instead.

---

## Why the patch count had to change at all

It only fired on a picture whose tile was exactly 448x448. Every real photo fell back to
ggml.

`clip_image_batch_encode` refuses the accelerator unless the patch count matches the
exported grid exactly:

```c
if (patches == clip_coreml_patch_capacity(ctx->coreml_model) && model_tokens == expect_tokens)
```

The preprocessor does not produce that grid except for a square image: `get_best_resize`
sets the *long* side to 448 and derives the short one from the aspect ratio, then snaps to
a patch multiple. Replicating that arithmetic, for typical inputs:

| input | overview | patches | slice grid | slice size | slice patches |
|---|---|---|---|---|---|
| 448x448 | 448x448 | 1024 | 1x1 | — | — |
| 1024x768 | 518x392 | 1036 | 2x2 | 518x392 | 1036 |
| 1920x1080 | 602x336 | 1032 | 4x2 | 420x476 | 1020 |
| 3024x4032 | 392x518 | 1036 | 3x3 | 392x518 | 1036 |

Across a sweep of realistic resolutions there are **59 distinct grid shapes**, all within
1024 to 1054 patches — every one of them a miss of a few patches.

Two things are baked into the exported model and both are grid-dependent:

- the tensor shapes (sequence length),
- the position embedding. V4.7 does not interpolate: it gathers a 70x70 table with
  `bucket = floor(70 * i / grid)`, which depends on the grid. For a 32x32 grid the gather
  is the identity.

## Why shape enumeration alone could not do it

Enumerating the shapes in one package does work by itself: a test with three input shapes
produced **one** 19.8 MB weight blob rather than three, so the weights are shared and the
package does not grow.

But CoreML allows **at most one input with enumerated shapes**:

```
compiler error: A model supports up to one input feature with enumerated shapes,
but it configures these input features to use the enumerated shape flexibility: [pos, x]
```

Since the position embedding has to travel with the grid, enumerating the pixels and
passing positions as a second input is not possible. Letterboxing avoids the question
entirely: with one fixed grid the position embedding stays a constant again.

## Measurements

Mac (M-series, Catalyst), full tower, 1024 patches, 853x640 input:

| path | time |
|---|---|
| CoreML on the Neural Engine | 105 ms |
| ggml graph on the GPU | 54 ms |

The GPU wins on a Mac, as expected. The point of the encoder is the phone, where the
Neural Engine is comparatively much stronger and the GPU is wanted for the LLM: 54 ms
there against 124 ms for ggml, at about the same draw (see `README.md`).

## Left to do

- Re-measure on the phone with a real photo. The Mac numbers above only prove the
  encoder now fires; the device is where the speed and energy case was made.
- Decide whether the letterboxed margin is acceptable for OCR. A square canvas loses the
  tail of a wide photo, and the acceptance test is a benchmark, not a timing.
- `-vision-gpu` still crashes on device on the second prediction (zero-copy
  `MLMultiArray`), so it cannot yet be used for comparison.

