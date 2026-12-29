#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>
#include "ggml.h"

#if defined(__APPLE__) && defined(__aarch64__) && defined(__clang__) && defined(__OPTIMIZE__) && !defined(__FAST_MATH__) && !defined(__OPTIMIZE_SIZE__)
#include <arm_neon.h>
#define OMNI_HEAD_NEON 1
#endif

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

template<typename Project>
static inline void tts_head_rows(int rows, Project project) {
#ifdef __APPLE__
    // Partition independent rows. Each logit retains the scalar accumulator order.
    constexpr int block_rows = 64;
    if (rows > block_rows) {
        auto block = [&](size_t i) {
            const int first = int(i * block_rows);
            project(first, first + std::min(block_rows, rows - first));
        };
        dispatch_apply_f(1 + (rows - 1) / block_rows, DISPATCH_APPLY_AUTO, &block, [](void * context, size_t i) {
            (*static_cast<decltype(block) *>(context))(i);
        });
        return;
    }
#endif
    project(0, rows);
}

static inline void tts_head_logits(const float * weights, const float * hidden, float * logits, int rows, int width) {
    auto accumulate = [&](const float * row, int start, int limit, float sum) {
        for (int k = start; k < limit; ++k) {
            sum += row[k] * hidden[k];
        }
        return sum;
    };
    auto project = [&](int first, int end) {
#if defined(__APPLE__) && defined(__aarch64__) && defined(__clang__) && !defined(__FAST_MATH__) && !defined(__OPTIMIZE_SIZE__)
        // Tile the O5 projection across rows. Keep a dot product within each
        // 16-column slice so the compiler retains the original reduction order.
        constexpr int lanes = 8;
        constexpr int columns = 16;
        if (width == 768) {
            for (; end - first >= lanes; first += lanes) {
                float sums[lanes] = {};
                for (int k = 0; k < width; k += columns) {
                    const int limit = std::min(k + columns, width);
                    for (int lane = 0; lane < lanes; ++lane) {
                        const float * row = weights + size_t(first + lane) * width;
                        sums[lane] = accumulate(row, k, limit, sums[lane]);
                    }
                }
                std::copy_n(sums, lanes, logits + first);
            }
        }
#endif
        for (int i = first; i < end; ++i) {
            const float * row = weights + size_t(i) * width;
            logits[i] = accumulate(row, 0, width, 0.0f);
        }
    };
    tts_head_rows(rows, project);
}

class tts_output_head {
public:
    void set_dense(std::vector<float> values) {
        packed_.clear();
        dense_ = std::move(values);
    }

    bool pack_f16(const ggml_fp16_t * weights, int rows, int width, bool hidden_major) {
#ifdef OMNI_HEAD_NEON
        if (width != 768 || rows < block || !matches_reference()) { return false; }
        pack_rows(weights, rows, width, hidden_major);
        return true;
#else
        (void) weights; (void) rows; (void) width; (void) hidden_major;
        return false;
#endif
    }

    void project(const float * hidden, float * logits, int rows, int width) const {
#ifdef OMNI_HEAD_NEON
        if (!packed_.empty()) {
            const int full = rows - rows % block;
            tts_head_rows(full, [&](int start, int end) {
                for (int r = start; r < end; r += block) {
                    float32x4_t acc[block/4] = {};
                    const auto * tile = packed_.data() + size_t(r)*width;
                    for (int k = 0; k < width; ++k) {
                        for (int v = 0; v < block/4; ++v) {
                            #pragma clang fp contract(off) reassociate(off)
                            const auto w = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tile+k*block+4*v)));
                            acc[v] += w * hidden[k];
                        }
                    }
                    for (int v = 0; v < block/4; ++v) { vst1q_f32(logits+r+4*v, acc[v]); }
                }
            });
            if (full < rows) { tts_head_logits(dense_.data(), hidden, logits+full, rows-full, width); }
            return;
        }
#endif
        tts_head_logits(dense_.data(), hidden, logits, rows, width);
    }
private:
#ifdef OMNI_HEAD_NEON
    void pack_rows(const ggml_fp16_t * weights, int rows, int width, bool hidden_major) {
        const int full = rows - rows % block;
        packed_.resize(size_t(full)*width);
        dense_.resize(size_t(rows-full)*width);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < width; ++k) {
                const auto value = weights[hidden_major ? size_t(k)*rows+r : size_t(r)*width+k];
                if (r < full) {
                    packed_[size_t(r/block)*block*width + k*block + r%block] = value;
                } else {
                    dense_[size_t(r-full)*width+k] = ggml_fp16_to_fp32(value);
                }
            }
        }
    }

    // Compilers can contract different products in the scalar and SIMD loops.
    // Cancellation isolates each column where fusion could change a result.
    static bool matches_reference() {
        static const bool matches = [] {
            constexpr int k = 768;
            std::vector<float> w(k*k), x(k, 0x1.000002p0f), reference(k), actual(k);
            for (int i = 1; i < k; ++i) {
                w[i*k+i-1] = -0x1.004p0f;
                w[i*k+i] = 0x1.004p0f;
            }
            std::vector<ggml_fp16_t> half(w.size());
            ggml_fp32_to_fp16_row(w.data(), half.data(), half.size());
            tts_output_head probe;
            probe.pack_rows(half.data(), k, k, false);
            tts_head_logits(w.data(), x.data(), reference.data(), k, k);
            probe.project(x.data(), actual.data(), k, k);
            return reference == actual;
        }();
        return matches;
    }
    static constexpr int block = 32;
#endif
    std::vector<ggml_fp16_t> packed_;
    std::vector<float> dense_;
};
