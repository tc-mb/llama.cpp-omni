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
        auto bits = [&](int field, int offset, int mask, int shift, bool negative = false) {
            p.bits[field].offsets[lane] = 2 * (base + offset);
            p.bits[field].masks[lane]   = mask;
            p.bits[field].factors[lane] = ((15 + shift) << 10) | (negative ? 0x8000 : 0);
        };
        if (type == GGML_TYPE_Q4_K) {
            const int g = i / 32;
            const int shift = 4 * (g % 2);
            p.d[lane] = base;
            p.dmin[lane] = base + 2;
            bits(0, 16 + i / 64 * 32 + i % 32, 15 << shift, -shift);
            if (g < 4) {
                bits(1, 4 + g, 63, 0);
                bits(2, 0, 0, 0);
                bits(3, 8 + g, 63, 0);
                bits(4, 0, 0, 0);
            } else {
                bits(1, 8 + g, 15, 0);
                bits(2, g, 192, -2);
                bits(3, 8 + g, 240, -4);
                bits(4, 4 + g, 192, -2);
            }
        } else if (type == GGML_TYPE_Q6_K) {
            const int lo = 4 * ((i / 64) % 2);
            const int hi = 2 * ((i / 32) % 4);
            p.d[lane] = base + 208;
            bits(0, i / 128 * 64 + i % 64, 15 << lo, -lo);
            bits(1, 192 + i / 16, 127, 0);
            bits(2, 192 + i / 16, 128, 0, true);
            bits(3, 128 + i / 128 * 32 + i % 32, 3 << hi, 4 - hi);
        } else {
            GGML_ASSERT(type == GGML_TYPE_Q3_K);
            const int g = i / 16;
            const int lo = 4 * (g / 8);
            const int hi = 2 * (g / 4);
            const int shift = 2 * ((i / 32) % 4);
            p.d[lane] = base + 108;
            bits(0, 32 + i / 128 * 32 + i % 32, 3 << shift, -shift);
            bits(1, 96 + g % 8, 15 << lo, -lo);
            bits(2, 104 + g % 4, 3 << hi, 4 - hi);
            bits(3, i % 32, 1 << (i / 32), 2 - i / 32);
        }
    }
}
} // namespace cann_kquant
