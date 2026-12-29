#pragma once

#include "kquant.h"
#include "ggml.h"

namespace cann_kquant {
// Mirror dequantize_row_q{3,4,6}_K in ggml-quants.c. Keep the GGUF bytes in
// HBM and move the irregular addressing out of the device's inner loop.
inline void make_plan(plan & p, ggml_type type) {
    const uint32_t bytes = ggml_type_size(type);
    for (uint32_t lane = 0; lane < tile; ++lane) {
        const int base = lane / 256 * bytes;
        const int i = lane % 256;
        // (byte & mask) * 2^shift, including subtraction of the sign bit.
        auto bits = [&](auto & f, uint32_t j, int offset, int mask, int shift, bool negative = false) {
            f.offsets[j] = 2 * (base + offset);
            f.masks[j]   = mask;
            f.factors[j] = ((15 + shift) << 10) | (negative ? 0x8000 : 0);
        };
        const uint32_t b = lane / block_floats;
        if (type == GGML_TYPE_Q4_K) {
            const int g = i / 32;
            const int shift = 4 * (g % 2);
            bits(p.q_low, lane, 16 + i / 64 * 32 + i % 32, 15 << shift, -shift);
            if (lane % block_floats != 0) {
                continue;
            }
            p.scale.d[b] = base;
            p.minimum.d[b] = base + 2;
            if (g < 4) {
                bits(p.scale.low,    b, 4 + g, 63, 0);
                bits(p.scale.high,   b, 0,      0, 0);
                bits(p.minimum.low,  b, 8 + g, 63, 0);
                bits(p.minimum.high, b, 0,      0, 0);
            } else {
                bits(p.scale.low,    b, 8 + g,  15,  0);
                bits(p.scale.high,   b, g,     192, -2);
                bits(p.minimum.low,  b, 8 + g, 240, -4);
                bits(p.minimum.high, b, 4 + g, 192, -2);
            }
        } else if (type == GGML_TYPE_Q6_K) {
            const int lo = 4 * ((i / 64) % 2);
            const int hi = 2 * ((i / 32) % 4);
            bits(p.q_low,  lane, i / 128 * 64 + i % 64, 15 << lo, -lo);
            bits(p.q_high, lane, 128 + i / 128 * 32 + i % 32, 3 << hi, 4 - hi);
            if (lane % block_floats != 0) {
                continue;
            }
            p.scale.d[b] = base + 208;
            bits(p.scale.low,  b, 192 + i / 16, 127, 0);
            bits(p.scale.high, b, 192 + i / 16, 128, 0, true);
        } else {
            GGML_ASSERT(type == GGML_TYPE_Q3_K);
            const int g = i / 16;
            const int lo = 4 * (g / 8);
            const int hi = 2 * (g / 4);
            const int shift = 2 * ((i / 32) % 4);
            bits(p.q_low,  lane, 32 + i / 128 * 32 + i % 32, 3 << shift, -shift);
            bits(p.q_high, lane, i % 32, 1 << (i / 32), 2 - i / 32);
            if (lane % block_floats != 0) {
                continue;
            }
            p.scale.d[b] = base + 108;
            bits(p.scale.low,  b, 96 + g % 8, 15 << lo, -lo);
            bits(p.scale.high, b, 104 + g % 4, 3 << hi, 4 - hi);
        }
    }
}
} // namespace cann_kquant
