#pragma once
#include <stdint.h>
#include <stddef.h>
extern "C" int hot_v6_launch(void *stream, const void *gate, const void *up, const void *down, int q6down,
 const float *input, const int *pairs, int count, int ntok, void *scratch, float *out);
extern "C" void hot_v6_phase(int stage);
struct H6Job {
    int32_t cold[128*8];
    const float * rows[128*8];
    int count,mode;
    uint8_t prefix[128];
    const float *sum[128];
};
extern "C" int hot_v6_begin(int l,int n,int q6,const void *gate,const void *up,const void *down,
 const float *x,const void *ids,size_t step,const float *weights,H6Job *job);
extern "C" void hot_v6_finish();
extern "C" void hot_v6_release();
extern "C" void hot_v6_model(void*,int);
extern "C" int hot_v7_pack(void *,const float *,const float *,const int *,int,float *);
