#pragma once
#include "api.h"
#include <algorithm>
extern "C" int sm11_launch(void *,const void *,const void *,const void *,int,const float *,const int *,int,int,void *,float *,int,int);
// group by the current GPU slot after the scheduler has published any swap.
// Pairs are contiguous and cold routes are never remapped. Only commit if the
// grouped launch will have enough two-row blocks to offset the single tail.
static int pair_routes(H6Job &job, int *pairs, int n, float *host_out) {
    if(job.mode || n<32 || n>128 || job.count<64 || job.count>8*n) return 0;
    int pending[256], order[1024], slot[1024], count=0, used=0;
    std::fill_n(pending,256,-1);
    for(int k=0;k<n*8;++k){
        if(!job.rows[k])continue;
        const int s=pairs[2*count+1];
        ++count;
        slot[k]=s;
        int &first=pending[s];
        if(first<0)first=k;
        else {order[used++]=first;order[used++]=k;first=-1;}
    }
    if(used*5<4*count) return 0;
    const int packed=used/2;
    for(int k:pending)if(k>=0)order[used++]=k;
    for(int j=0;j<used;++j){
        const int k=order[j];
        pairs[j*2]=k/8;
        pairs[j*2+1]=slot[k];
        job.rows[k]=host_out+j*2048;
    }
    return packed;
}
