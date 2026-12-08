# Making the CoreML vision encoder actually fire for V4.7

Status: **implemented** on `app/ios-npu` as the fixed-grid approach. Written 2026-12-06.

## The chosen approach: fixed strip, real geometry kept, positions supplied

The UHD tiling emits tiles of whatever aspect ratio the picture has — `504x392`, `392x560`,
`448x448` — and that is the point of the path: squashing them to a square would resample
away detail, and the position table is a property of the real grid anyway
(`bucket = floor(70 * i / side)` per axis). So the tile is **not** made square.

What is fixed is the strip: 1024 slots, which is what the compiled model bakes. Three things
follow:

| | |
|---|---|
| **the strip** | always `[1, 3, 14, 14*1024]`, real patches packed from the start |
| **cropping** | a tile with more than 32 patch columns or rows is cut to a 32x32 patch window, at native scale — no resampling. The tail past the window is what is lost, right and bottom, the same trade the earlier LCO models made |
| **padding** | a tile with fewer is filled with mid grey, 127, which is 0.0 in the model's `[-1, 1]` space (mean and std are 0.5). Black would be -1.0 and read as a real dark edge |
| **positions** | supplied per call, as int32 indices into the 70x70 table, computed from the grid the tile was cut from |

Because the strip is a 32x32 lattice and every tile the preprocessor produces is a multiple
of 4 patches per side (it aligns to `patch_size * n_merge` = 56 px), the 2x2 window
attention and both 2x2 pooling stages line up without any extra mask: cropping to whole
patch columns and rows is enough. Retained tokens are then the leading
`32/2 * min(rows,32)/2` of the output, in row-major order, which the caller takes by count.

Implementation:

- `clip_coreml_encode` takes `const float * pos`: the gathered rows, one per strip slot.
  They are gathered **on the host** and cached per grid, not inside the model.

  The in-model version works numerically but is not shippable. An `index_select` on an
  integer input does lower to CoreML, yet it stops the compiler from scheduling the model on
  the Neural Engine, and the full tower ends up slower there than on the CPU alone:

  | position delivery | CPU_ONLY | CPU_and_NE | |
  |---|---|---|---|
  | baked constant (one grid) | 121 ms | **105 ms** | accelerator used |
  | host gathers, passed in | 122 ms | **105 ms** | accelerator used |
  | `index_select` in the model | 122 ms | 177 ms | accelerator rejected |

  Uploading the rows costs nothing measurable (105.3 against 105.0), so the extra 2.4 MB per
  call is cheaper than the gather. The cache is bounded by **bytes rather than by count**
  (16 MB, about eight typical grids, since one is 1024 x 1152 floats = 4.7 MB): the budget is
  what actually matters and it scales with the model, and a miss costs one gather plus a
  memcpy per patch, far below an encode.
- `clip_image_u8`/`clip_image_f32` gained `src_nx`/`src_ny`, the size before cropping, so
  the positions follow the real grid rather than the cropped tensor.
- `clip_hparams::fixed_slice_grid` (`clip-model.h`), 0 = leave the grid to the model, set
  from the encoder's own patch capacity when it loads so the two cannot disagree.
- `slice_image` (`mtmd-image.cpp`) does the crop and pad.
- `clip.cpp` gathers the rows and also checks the encoder's **width** against the
  projector's: the 1B and 35B final mergers emit 1024 and 2048 respectively, and writing one
  into a buffer sized for the other would run past its end. That check was missing before.
- The bridge takes the position width from the model's own `pos` input rather than reusing
  the output width. They differ — positions are as wide as the ViT (1152), the output as wide
  as the LLM embedding (1024 or 2048) — and mixing them up made every encode fail and fall
  back to ggml, silently.

Verified:

- CoreML matches PyTorch for both a square grid and a 36x28 grid (relative L2 2.5-2.8%,
  which is the fp16 floor on the Neural Engine), and the two grids give *different* results —
  so the positions are really being used rather than silently ignored.
- Catalyst app on 853x640 and 480x640: no `using ggml` fallback, `embed=1024` matching the
  1B model, encode 159 ms on the Mac's Neural Engine.

The exporter now reads the tower straight out of an `mmproj` GGUF (`--mmproj`) instead of a
HuggingFace checkout: it is the same file the phone ships, so the encoder cannot be built
from weights the runtime would not use, and it removes a 1-2 GB download. Config values come
from the GGUF metadata rather than a config.json that could drift.

## Why the strip is fixed while the geometry is not

Before this, it only fired on a picture whose tile was exactly 448x448, so every real photo
fell back to the ggml graph.

The encoder bakes a 32x32 strip because a compiled model needs one input shape. That part
is not negotiable. What *is* negotiable is whether the tile has to match — it does not,
because the only geometry the model reads out of the strip is the position gather, and that
can be supplied.

The one structural requirement is that each axis keeps an even number of patches, since the
merger windows are 2x2 and the pooling after them is 2x2 again. The preprocessor already
guarantees more than that: it aligns tiles to `patch_size * n_merge` = 56 px = 4 patches, so
every tile is a multiple of 4 patches per side. Cropping to whole patch columns and rows
therefore keeps the windows and the pooling aligned, with no mask needed.

The alternative — passing the merger mask and both pooling index sets as well — would allow
odd grids, but it costs three more inputs and a 1024x1024 mask per call, and it buys nothing
once the axis alignment above holds.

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
| CoreML on the Neural Engine | 159 ms |
| ggml graph on the GPU | 54 ms |

The GPU wins on a Mac, as expected. The point of the encoder is the phone, where the
Neural Engine is comparatively much stronger and the GPU is wanted for the LLM: 54 ms
there against 124 ms for ggml, at about the same draw (see `README.md`).

The Mac figure went from 105 ms to 159 ms when the position gather moved into the model.
That is the price of admitting arbitrary grids, and it has to be re-measured on a phone
before drawing any conclusion from it: the Mac's Neural Engine is weak relative to its GPU,
and the gather is a memory-bound op that a phone's wider memory path may absorb better.

## Left to do

- Re-measure on the phone with a real photo. The Mac numbers above only prove the
  encoder now fires; the device is where the speed and energy case was made.
- Decide whether the cropped tail is acceptable for OCR. A square canvas drops the right
  and bottom edges of a wide photo, and the acceptance test is a benchmark, not a timing.
- `-vision-gpu` still crashes on device on the second prediction (zero-copy
  `MLMultiArray`), so it cannot yet be used for comparison.

