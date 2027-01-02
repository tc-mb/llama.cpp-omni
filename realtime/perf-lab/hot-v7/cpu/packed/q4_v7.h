#pragma once
// Private packed Q8_K scratch. The GGUF weights and the quantizer are unchanged.
// Each 128-byte group is permuted once to match the low/high nibbles of Q4_K.
// bsums are paired once rather than at every output channel.
static inline void hot7_pack_q8(block_q8_K *row, int blocks) {
    for (int b=0; b<blocks; ++b) {
        for (int i=0; i<256; i+=128) {
            int8_t *v = row[b].qs + i;
            const __m512i u = _mm512_loadu_si512(v);
            const __m512i w = _mm512_loadu_si512(v + 64);
            _mm512_storeu_si512(v,      _mm512_shuffle_i64x2(u,w,_MM_SHUFFLE(1,0,1,0)));
            _mm512_storeu_si512(v + 64, _mm512_shuffle_i64x2(u,w,_MM_SHUFFLE(3,2,3,2)));
        }
        const __m256i bs = _mm256_loadu_si256((const __m256i *)row[b].bsums);
        const __m128i sums = _mm_hadd_epi16(_mm256_castsi256_si128(bs),_mm256_extracti128_si256(bs,1));
        _mm_storeu_si128((__m128i *)row[b].bsums,sums);
    }
}
