#pragma once

#include "ggml.h"
#include <algorithm>

namespace omni::vision_attention {

inline int64_t heads_per_group(int64_t tokens, int64_t heads) {
    // Small score matrices fit in cache. Bound graph growth to 16 groups for larger ones.
    constexpr int64_t dense_bytes = 32 << 20;
    constexpr int64_t group_bytes = 12 << 20;
    const int64_t row_bytes = tokens * sizeof(float);
    if (tokens <= dense_bytes / heads / row_bytes) { return heads; }
    const int64_t group = std::clamp<int64_t>(group_bytes / row_bytes / tokens, 1, 2);
    return std::max(group, (heads + 15)/16);
}

inline ggml_tensor * context(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                             ggml_tensor * mask, float scale) {
    auto * scores = ggml_mul_mat(ctx, k, q);
    auto * probs = ggml_soft_max_ext(ctx, scores, mask, scale, 0.0f);
    return ggml_mul_mat(ctx, v, probs);
}

inline ggml_tensor * grouped_context(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                     float scale, int64_t group) {
    const int64_t width = v->ne[1], heads = q->ne[2], tokens = q->ne[1];
    auto * output = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width*heads, tokens);
    for (int64_t head = 0; head < heads; head += group) {
        const int64_t count = std::min(group, heads - head);
        auto slice = [&](ggml_tensor * t) {
            return ggml_view_3d(ctx, t, t->ne[0], t->ne[1], count, t->nb[1], t->nb[2], head*t->nb[2]);
        };
        auto * block = context(ctx, slice(q), slice(k), slice(v), nullptr, scale);
        // [width, tokens, count] writes directly into the token-major projection input.
        const size_t head_stride = width*sizeof(float);
        output = ggml_set_inplace(ctx, output, block, output->nb[1], head_stride, output->nb[2], head*head_stride);
    }
    return output;
}

} // namespace omni::vision_attention
