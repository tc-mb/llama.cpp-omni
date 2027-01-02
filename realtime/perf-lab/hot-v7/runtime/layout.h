#pragma once
// Compact only a leading run of at least two hits in mode 1. This preserves
// the exact non-contracted left fold. Mode 2 is an order-changing experiment.
static int h7_layout(H6Job &job, float *host,int *meta,int n,int mode){
    job.mode=mode;
    int out=0,pos=0;
    for(int t=0;t<n;t++){
        unsigned mask=0;
        for(int r=0;r<8;r++) mask|=unsigned(job.cold[8*t+r]<0)<<r;
        const int first=__builtin_ctz(~mask);
        unsigned fold=(mode==1 ? (1u<<first)-1 : mask);
        if(__builtin_popcount(fold)<2)fold=0;
        job.prefix[t]=fold;
        if(fold){
            job.sum[t]=host+out*2048;
            meta[out*3]=pos;meta[out*3+1]=t;meta[out*3+2]=int(fold);
            ++out;
            pos+=__builtin_popcount(fold);
        }
        for(int r=0;r<8;r++){
            int k=t*8+r;
            job.rows[k]=nullptr;
            if(((mask & ~fold)>>r)&1u){
                job.rows[k]=host+out*2048;
                meta[out*3]=pos++;meta[out*3+1]=t;meta[out*3+2]=0;
                ++out;
            }
        }
    }
    if(pos!=job.count || out>pos)abort();
    return out;
}
