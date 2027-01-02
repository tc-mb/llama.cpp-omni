// Private FC verification path. The caller has already obtained an uncompressed
// logits row and established constrained greedy sampling. Never mutates logits.
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#include <limits>
__attribute__((target("avx512f")))
static int rt8_prefix_argmax(const float *x, int count) {
    // std::max_element keeps element 0 if it is NaN. Later NaNs are ignored.
    if (x[0]!=x[0]) return 0;
    const __m512i lanes = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    __m512 high[4];
    __m512i pos[4];
    for (int j=0;j<4;++j) {
        high[j]=_mm512_set1_ps(x[0]);
        pos[j]=_mm512_setzero_si512();
    }
    int i=0;
    for (;i+64<=count;i+=64) {
#pragma GCC unroll 4
        for(int j=0;j<4;++j) {
            const int k=i+j*16;
            const __m512 v=_mm512_loadu_ps(x+k);
            const __mmask16 better=_mm512_cmp_ps_mask(v,high[j],_CMP_GT_OQ);
            high[j]=_mm512_mask_mov_ps(high[j],better,v);
            pos[j]=_mm512_mask_add_epi32(pos[j],better,lanes,_mm512_set1_epi32(k));
        }
    }
    alignas(64) float val[64];
    alignas(64) int idx[64];
    for(int j=0;j<4;++j) {
        _mm512_store_ps(val+16*j,high[j]);
        _mm512_store_si512(idx+16*j,pos[j]);
    }
    int winner=0;
    float best=x[0];
    for(int j=0;j<64;++j) {
        if(val[j]>best || (val[j]==best && idx[j]<winner)) {
            winner=idx[j]; best=val[j];
        }
    }
    for(;i<count;++i) if(x[i]>best) {winner=i;best=x[i];}
    return winner;
}
#endif

static int rt8_argmax(omni_context *c, const omni::fc::StepOptions &options,
                      const float *logits, int n_vocab) {
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__FAST_MATH__)
    constexpr int N=248168, T=128, F=N-T;
    if(!c || !logits || n_vocab!=N || !__builtin_cpu_supports("avx512f")) return -1;
    for(int id:c->fc_token_ids) if(id<F || id>=N) return -1;
    for(int id:c->fc_control_ids) if(id<F || id>=N) return -1;
    const auto mask=omni::fc::mask_spec(c->fc_token_ids,options);
    bool allowed[T]={};
    if(mask.allow_ordinary) {
        for(bool &b:allowed) b=true;
        for(int id:mask.banned_protocol_ids) allowed[id-F]=false;
        for(int id:c->fc_control_ids) allowed[id-F]=false;
    }
    for(int id:mask.allowed_ids) allowed[id-F]=true;
    // When all legal logits are -infinity, return the original first index.
    int winner=mask.allow_ordinary ? rt8_prefix_argmax(logits,F) : 0;
    float best=mask.allow_ordinary ? logits[winner] : -std::numeric_limits<float>::infinity();
    for(int i=0;i<T;++i) {
        if(allowed[i] && logits[F+i]>best) {winner=F+i; best=logits[F+i];}
    }
    return winner;
#else
    (void)c; (void)options; (void)logits; (void)n_vocab;
    return -1;
#endif
}
