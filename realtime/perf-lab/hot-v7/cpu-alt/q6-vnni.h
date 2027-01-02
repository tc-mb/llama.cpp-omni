#pragma once
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__F16C__)
#include <immintrin.h>

// 512-wide Q6_K down x Q8_K. Keep ggml's 8 FMA lanes and per-lane
// bsums correction. Each column shares the same two decoded weight blocks.
static inline __attribute__((always_inline)) void hot7_q6dot(
        const block_q6_K *x, const block_q8_K *const y[2], float *const out[2],
        int row, int ncol) {
    __m256 acc[2]={_mm256_setzero_ps(),_mm256_setzero_ps()};
    const __m512i shiftlo=_mm512_mask_blend_epi32(0xff00,_mm512_set1_epi32(4),_mm512_set1_epi32(2));
    const __m512i shifthi=_mm512_maskz_set1_epi32(0xff00,2);
    const __m512i maskhi=_mm512_set1_epi8(48);
    const __m512i masklo=_mm512_set1_epi8(15);
    const __m512i gather=_mm512_set_epi64(
        0x0003000300030003LL,0x0003000300030003LL,0x0002000200020002LL,0x0002000200020002LL,
        0x0001000100010001LL,0x0001000100010001LL,0,0);
    for(int b=0;b<2;++b) {
        const float d=_cvtsh_ss(x[b].d);
        const __m256i scales=_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)x[b].scales));
        const __m512i scalevec=_mm512_castsi256_si512(scales);
        const __m512i h=_mm512_loadu_si512(x[b].qh);
        __m512i sum[2]={_mm512_setzero_si512(),_mm512_setzero_si512()};
        for(int j=0;j<2;++j){
            const __m512i high=j==0?_mm512_shuffle_i64x2(h,h,0x44):_mm512_shuffle_i64x2(h,h,0xee);
            const __m512i lo=_mm512_loadu_si512(x[b].ql+64*j);
            // Shift 32-bit lanes, then mask bits 4:5 in each byte. No adjacent byte is used.
            const __m512i q0=_mm512_or_si512(_mm512_and_si512(lo,masklo),
                         _mm512_and_si512(_mm512_sllv_epi32(high,shiftlo),maskhi));
            const __m512i q1=_mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(lo,4),masklo),
                         _mm512_and_si512(_mm512_srlv_epi32(high,shifthi),maskhi));
            const __m512i sc0=_mm512_permutexvar_epi16(_mm512_add_epi16(gather,_mm512_set1_epi16(8*j)),scalevec);
            const __m512i sc1=_mm512_permutexvar_epi16(_mm512_add_epi16(gather,_mm512_set1_epi16(8*j+4)),scalevec);
            for(int c=0;c<ncol;++c){
                const int8_t *v=y[c][b].qs+128*j;
                __m512i v0=_mm512_loadu_si512(v),v1=_mm512_loadu_si512(v+64);
                // 2*63*128 fits signed int16.
                sum[c]=_mm512_dpwssd_epi32(sum[c],_mm512_maddubs_epi16(q0,v0),sc0);
                sum[c]=_mm512_dpwssd_epi32(sum[c],_mm512_maddubs_epi16(q1,v1),sc1);
            }
        }
        for(int c=0;c<ncol;++c){
            const __m256i fold=_mm256_add_epi32(_mm512_castsi512_si256(sum[c]),_mm512_extracti64x4_epi64(sum[c],1));
            const __m256i sb=_mm256_loadu_si256((const __m256i *)y[c][b].bsums);
            const __m256i bias=_mm256_slli_epi32(_mm256_madd_epi16(sb,scales),5);
            acc[c]=_mm256_fmadd_ps(_mm256_set1_ps(d*y[c][b].d),_mm256_cvtepi32_ps(_mm256_sub_epi32(fold,bias)),acc[c]);
        }
    }
    for(int c=0;c<ncol;++c){
        __m128 v=_mm_add_ps(_mm256_extractf128_ps(acc[c],1),_mm256_castps256_ps128(acc[c]));
        v=_mm_add_ps(v,_mm_movehl_ps(v,v));
        v=_mm_add_ss(v,_mm_movehdup_ps(v));
        out[c][row]=_mm_cvtss_f32(v);
    }
}
#ifndef HOT7_DOT_ONLY
static inline void hot7_q6_chunk(
        struct ggml_tensor *dst,const struct ggml_tensor *ids,int64_t cur_a,
        int64_t start,int64_t end,int64_t first,int64_t last,const char *x,
        const struct mmid_row_mapping *matrix_rows,size_t row_size,
        const void *work,int channels,size_t stride,int blocks) {
    GGML_ASSERT(blocks==2);
    for(int64_t t=first;t<last;t+=2){
        const int nc=t+1<last?2:1;
        const block_q8_K *y[2]={NULL,NULL};
        float *out[2]={NULL,NULL};
        for(int c=0;c<nc;c++){
            struct mmid_row_mapping r=MMID_MATRIX_ROW(cur_a,t+c);
            y[c]=(const block_q8_K*)((const char*)work+(r.i1%channels+r.i2*channels)*row_size);
            out[c]=(float*)((char*)dst->data+r.i1*dst->nb[1]+r.i2*dst->nb[2]);
        }
        if(nc==2) {
            for(int i=start;i<end;++i)hot7_q6dot((const block_q6_K*)(x+i*stride),y,out,i,2);
        } else {
            for(int i=start;i<end;++i)hot7_q6dot((const block_q6_K*)(x+i*stride),y,out,i,1);
        }
    }
}
#endif
#endif
