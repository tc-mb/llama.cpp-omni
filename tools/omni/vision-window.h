#pragma once

#include "ggml.h"

namespace omni::vision_window {

inline int64_t mask_span(int64_t tokens, int64_t head_width, int64_t batches) {
    // Whole 32-element K tiles preserve the accumulation phase. At least two
    // tiles per block keep both products on the original matrix-matrix route.
    if (head_width >= 64 && batches == 1 && tokens % 32 == 0) {
        for (int64_t block = 64; block <= tokens/2; block += 32) {
            if (tokens % block == 0) { return block; }
        }
    }
    return tokens;
}

inline ggml_tensor * split_heads(ggml_context * ctx, ggml_tensor * heads, int64_t span) {
    if (heads->ne[2] == span) { return heads; }
    GGML_ASSERT(heads->ne[3] == 1 && heads->ne[2] % span == 0);
    return ggml_reshape_4d(ctx, heads, heads->ne[0], heads->ne[1], span, heads->ne[2]/span);
}
} // namespace omni::vision_window
