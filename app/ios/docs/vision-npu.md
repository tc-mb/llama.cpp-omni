# Making the CoreML vision encoder actually fire for V4.7

Status: **implemented** on `app/ios-npu` as the fixed-grid approach. Written 2026-12-06.

## The chosen approach: one fixed grid, crop and pad at native scale

A compiled model bakes one input shape, so the pipeline brings the tiles to *it* rather
than asking the model to accept whatever the preprocessor produced. Every emitted tile is
brought to 448x448 — 32x32 = 1024 patches, 64 output tokens, the shape the exporter bakes.

Overflow past 448 is **cropped**, the remainder is **padded with mid grey**, and nothing is
resampled. An earlier version of this resized the whole tile to fit (letterbox) instead;
that was wrong for two reasons:

- it shrank every pixel of the tile, keeping only 53-88% of the patch count, whereas
  cropping keeps 74-94% **at the resolution the picture was captured at**;
- it padded with black, which is -1.0 after the model's mean/std of 0.5, not the 0.0 that
  "pad with zero" means. Mid grey, 127, is 0.0 to within 0.004.

| tile | patches | letterbox kept | crop kept |
|---|---|---|---|
| 518x392 | 1036 | 74.1% | **86.5%** |
| 602x336 | 1032 | 52.7% | **74.4%** |
| 420x476 | 1020 | 87.8% | **94.1%** |
| 448x448 | 1024 | 100% | 100% |

The clipping is on the right and bottom edges, which is the same loss the earlier LCO
models took, and it is why the behaviour stays opt-in behind `fixed_slice_grid`.

Implementation:

- `clip_hparams::fixed_slice_grid` (`clip-model.h`), 0 = leave the grid to the model.
- Set from the encoder's own patch capacity when it loads (`clip.cpp`), so the two can
  never disagree: the grid is derived, not configured.
- Applied in `slice_image` (`mtmd-image.cpp`), the one place both the overview and every
  slice pass through.

Verified on the Mac by running the Catalyst app on 853x640 and 480x640 images:

```
clip_init: CoreML vision encoder: 1024 patches -> 64 tokens
clip_init: tiles forced to 32x32 patches (448 px) for the encoder
vision encode  2 105.2 ms
```

No `using ggml` fallback line, which is the point: before this, every non-square image
logged a patch-count mismatch and ran on the ggml graph instead.

---

## Why a fixed grid is needed at all, and why the tile cannot be left non-square

It only fired on a picture whose tile was exactly 448x448, so every real photo fell back
to the ggml graph.

The encoder bakes a **square** 32x32 grid, and that is not just a tensor shape: the
`vit_merger` does 2x2 window attention and then 2x2 pooling, and both are expressed as
reshapes of a square grid, with positions gathered from a 70x70 table as
`bucket = floor(70 * i / side)`. Feeding a real 37x28 tile through it is not a matter of
padding the strip: 1036 patches do not fit in 1024 slots, and truncating them leaves an
irregular region whose 2x2 windows straddle row boundaries — 37 is odd, so window two
would pair the last token of a row with the first of the next. Positions would be wrong
for the same reason.

That is why the tile is cropped to a square rather than the strip being truncated: the
model's geometry is square, so the input has to be too. Making the strip honest instead
would need the positions, the merger mask and the two pooling index sets as model inputs
— all possible (a runtime `index_select` does lower to CoreML, verified), but it costs
four extra inputs plus a gather per encode, and the pooling count stops being a constant
when the grid is odd. Not worth it while cropping keeps 74-94% of the content.

The grids the preprocessor produces, for reference (`get_best_resize` sets the *long*
side to 448 and derives the short one from the aspect ratio, then snaps to a patch
multiple):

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
passing positions as a second input is not possible. Cropping to one fixed grid avoids the
question entirely: with one square grid the position embedding stays a constant again.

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
- Decide whether the cropped tail is acceptable for OCR. A square canvas drops the right
  and bottom edges of a wide photo, and the acceptance test is a benchmark, not a timing.
- `-vision-gpu` still crashes on device on the second prediction (zero-copy
  `MLMultiArray`), so it cannot yet be used for comparison.

