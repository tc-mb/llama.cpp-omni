# Making the CoreML vision encoder actually fire for V4.7

Status: analysis only, nothing implemented. Written 2026-12-06 on `app/ios-npu`.

## What works today

The bridge and the model work. On an iPhone 18 Pro Max the whole visual tower runs
through CoreML in **54 ms** against **124 ms** for the ggml graph on the GPU, at
roughly the same power draw, so about 2.4x less energy per image and the GPU stays free
for the LLM. That was measured with `-engine-selftest -vision-burn`.

## The problem

It only fires on a picture whose tile is exactly 448x448. Every real photo falls back to
ggml, so as things stand the accelerator does nothing for actual use.

`clip_image_batch_encode` refuses the accelerator unless the patch count matches the
exported grid exactly:

```c
if (patches == clip_coreml_patch_capacity(ctx->coreml_model) && model_tokens == expect_tokens)
```

The exporter bakes one grid, 32x32 = 1024 patches. The preprocessor does not produce
that grid except for a square image: `get_best_resize` sets the *long* side to 448 and
derives the short one from the aspect ratio, then snaps to a patch multiple. Replicating
that arithmetic gives, for typical inputs:

| input | overview | patches | slice grid | slice size | slice patches |
|---|---|---|---|---|---|
| 448x448 | 448x448 | 1024 | 1x1 | — | — |
| 1024x768 | 518x392 | 1036 | 2x2 | 518x392 | 1036 |
| 1920x1080 | 602x336 | 1032 | 4x2 | 420x476 | 1020 |
| 3024x4032 | 392x518 | 1036 | 3x3 | 392x518 | 1036 |

So a photo gets 5 to 10 encodes and every one of them misses by 4 to 12 patches. Across
a sweep of realistic resolutions and aspect ratios there are **59 distinct grid shapes**,
all within 1024 to 1054 patches.

Two things are baked into the exported model and both are grid-dependent:

- the tensor shapes (sequence length),
- the position embedding. V4.7 does not interpolate: it gathers a 70x70 table with
  `bucket = floor(70 * i / grid)`, which depends on the grid. For a 32x32 grid the gather
  is the identity, which is why the square case matched the ggml path exactly.

## Why the obvious fix does not work

Enumerating the shapes in one package is the natural idea, and it does work by itself:
a test with three input shapes produced **one** 19.8 MB weight blob rather than three,
so the weights are shared and the package does not grow.

But CoreML allows **at most one input with enumerated shapes**:

```
compiler error: A model supports up to one input feature with enumerated shapes,
but it configures these input features to use the enumerated shape flexibility: [pos, x]
```

Since the position embedding has to travel with the grid, enumerating the pixels and
passing positions as a second input is not possible. Making the position embedding a
constant again means it cannot vary per shape.

## Two designs that can work

### A. One model, fixed capacity, positions and mask as inputs

Fixed square capacity large enough for every produced grid (38x38 = 1444 patches covers
37x28 and 28x37 and 32x32). All inputs have fixed shapes:

| input | shape | role |
|---|---|---|
| `pixels` | `[1, 3, 14, 14*1444]` | the real patches, zero-padded to capacity |
| `pos` | `[1, 1444, 1152]` | gathered on the host with the same `floor(70i/grid)` rule |
| `mask` | `[1, 1, 1444, 1444]` | `-inf` for padded slots, so they cannot influence real ones |

The host drops the merged tokens that came from padding.

- The retained tokens are numerically identical to the ggml path, because the mask makes
  the padded slots contribute exactly zero to attention and the positions are the same
  gather the graph does. The only remaining difference is fp16.
- Cost: 1444/1024 of the work, so roughly 54 ms becomes 80 to 85 ms. Still well under
  the 124 ms ggml path, and still off the GPU.
- Risk: the mask is 4.2 MB of fp16 per encode, and a masked softmax over 1444 tokens is
  the same arithmetic as an unmasked one, but whether the ANE schedules it as well is a
  measurement, not an assumption.

### B. Letterbox every tile to 448x448 and keep today's model

Change the preprocessor so every tile is square: content fitted inside 448x448 and the
remainder filled with a constant. Then every tile is 32x32 and the existing single-shape
model works unchanged, at the full 54 ms.

- Cheap: no model change at all, only the preprocessing path.
- Costs accuracy: a 518x392 tile becomes 448x339 of content in a square canvas, so it is
  resampled smaller than the ggml path would, and its positions are the square identity
  rather than the grid's gather. For small text this is the wrong direction.

## Recommendation

A is the one that keeps the encoder numerically honest, which matters because the whole
point of a separate accelerator path is that a picture gives the same answer either way.
B is worth keeping in the back pocket as a fallback: if the masked softmax turns out to
schedule badly, letterboxing recovers most of the speed for a known quality cost.

Either way the `-vision-gpu` path needs the zero-copy `MLMultiArray` fixed first — it
currently crashes on the second prediction on a device, so it cannot be used to compare
against.

## Open questions to answer while implementing

- Does the ANE keep its 54 ms with a 1444x1444 attention mask? If the mask forces a CPU
  round trip, A loses most of its advantage.
- How many of the 59 grids can be folded into one capacity without wasting much? A
  38x28 and a 28x38 capacity pair (1064 each) would be cheaper than one 38x38, at the
  cost of picking the orientation on the host. That needs two models, which is only
  worth it if the mask turns out expensive.
- What is the actual quality delta of B on an OCR benchmark? That is the number that
  decides whether B is ever acceptable.
