#pragma once

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__F16C__)
#include <immintrin.h>

// AVX512-VNNI on Zen 5. Preserve ggml's eight FP32 accumulation lanes
// by combining the two 256-bit halves in integer space before conversion.
static inline __attribute__((always_inline)) void minicpm_q4k_dot(
        const block_q4_K * x, const block_q8_K * const y[2], float * const out[2],
        int row, int blocks, int columns) {
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    __m128 bias[2] = { _mm_setzero_ps(), _mm_setzero_ps() };
    const __m512i nibble = _mm512_set1_epi8(15);
    const __m512i groups = _mm512_set_epi64(
        0x0504050405040504LL, 0x0504050405040504LL, 0x0504050405040504LL, 0x0504050405040504LL,
        0x0100010001000100LL, 0x0100010001000100LL, 0x0100010001000100LL, 0x0100010001000100LL);
    for (int b = 0; b < blocks; ++b) {
        // GGUF stores two FP16 multipliers and 12 packed scale/min bytes.
        const __m128i header = _mm_loadu_si128((const __m128i *) &x[b]);
        const __m128 ds = _mm_cvtph_ps(_mm_cvtsi32_si128(_mm_cvtsi128_si32(header)));
        const float d = _mm_cvtss_f32(ds);
        const float neg_min = -_mm_cvtss_f32(_mm_movehdup_ps(ds));
        const __m128i packed = _mm_srli_si128(header, 4);
        const __m128i last = _mm_shuffle_epi32(header, 0xff);
        const __m128i tails = _mm_unpacklo_epi32(last, _mm_srli_epi32(last, 4));
        const __m128i lower = _mm_and_si128(packed, _mm_set1_epi8(63));
        const __m128i upper = _mm_or_si128(_mm_and_si128(tails, _mm_set1_epi8(15)),
            _mm_and_si128(_mm_srli_epi32(packed, 2), _mm_set1_epi8(48)));
        const __m128i fields = _mm_unpacklo_epi32(lower, upper);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_srli_si128(fields, 8));
        const __m512i scales = _mm512_broadcast_i32x4(_mm_cvtepu8_epi16(fields));
        __m512i sum[2] = { _mm512_setzero_si512(), _mm512_setzero_si512() };
        for (int group = 0; group < 2; ++group) {
            const __m512i q = _mm512_loadu_si512(x[b].qs + group * 64);
            const __m512i lo = _mm512_and_si512(q, nibble);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(q, 4), nibble);
            const __m512i sel = _mm512_add_epi8(groups, _mm512_set1_epi8(group * 8));
            const __m512i s0 = _mm512_shuffle_epi8(scales, sel);
            const __m512i s1 = _mm512_shuffle_epi8(scales, _mm512_add_epi8(sel, _mm512_set1_epi8(2)));
            for (int c = 0; c < columns; ++c) {
                const int8_t * v = y[c][b].qs + group * 128;
                const __m512i u = _mm512_loadu_si512(v);
                const __m512i w = _mm512_loadu_si512(v + 64);
                const __m512i even = _mm512_shuffle_i64x2(u, w, _MM_SHUFFLE(1,0,1,0));
                const __m512i odd  = _mm512_shuffle_i64x2(u, w, _MM_SHUFFLE(3,2,3,2));
                // Signed 16-bit intermediates fit: 2 * 15 * 128 < 32768.
                sum[c] = _mm512_dpwssd_epi32(sum[c], _mm512_maddubs_epi16(lo, even), s0);
                sum[c] = _mm512_dpwssd_epi32(sum[c], _mm512_maddubs_epi16(hi, odd), s1);
            }
        }
        for (int c = 0; c < columns; ++c) {
            const __m256i folded = _mm256_add_epi32(
                _mm512_castsi512_si256(sum[c]), _mm512_extracti64x4_epi64(sum[c], 1));
            const __m256i bs = _mm256_loadu_si256((const __m256i *) y[c][b].bsums);
            const __m128i sums = _mm_hadd_epi16(_mm256_castsi256_si128(bs), _mm256_extracti128_si256(bs, 1));
            const __m128 fmin = _mm_cvtepi32_ps(_mm_madd_epi16(mins, sums));
            bias[c] = _mm_fmadd_ps(_mm_set1_ps(y[c][b].d * neg_min), fmin, bias[c]);
            acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(y[c][b].d * d), _mm256_cvtepi32_ps(folded), acc[c]);
        }
    }
    for (int c = 0; c < columns; ++c) {
        __m128 sum = _mm_add_ps(_mm256_extractf128_ps(acc[c], 1), _mm256_castps256_ps128(acc[c]));
        sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
        sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
        __m128 m = _mm_add_ps(bias[c], _mm_movehl_ps(bias[c], bias[c]));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        out[c][row] = _mm_cvtss_f32(sum) + _mm_cvtss_f32(m);
    }
}

static inline void minicpm_q4k_chunk(
        struct ggml_tensor * dst, const struct ggml_tensor * ids, int64_t cur_a,
        int64_t start, int64_t end, int64_t first, int64_t last, const char * x,
        const struct mmid_row_mapping * matrix_rows, size_t row_size,
        const void * work, int channels, size_t stride, int blocks) {
    for (int64_t token = first; token < last; token += 2) {
        const int n = token + 1 < last ? 2 : 1;
        const block_q8_K * y[2] = {NULL, NULL};
        float * out[2] = {NULL, NULL};
        for (int c = 0; c < n; ++c) {
            struct mmid_row_mapping r = MMID_MATRIX_ROW(cur_a, token + c);
            y[c] = (const block_q8_K *) ((const char *) work + (r.i1 % channels + r.i2 * channels) * row_size);
            out[c] = (float *) ((char *) dst->data + r.i1 * dst->nb[1] + r.i2 * dst->nb[2]);
        }
        if (n == 2) {
            for (int i = start; i < end; ++i) {
                minicpm_q4k_dot((const block_q4_K *)(x + i * stride), y, out, i, blocks, 2);
            }
        } else {
            for (int i = start; i < end; ++i) {
                minicpm_q4k_dot((const block_q4_K *)(x + i * stride), y, out, i, blocks, 1);
            }
        }
    }
}
#endif
