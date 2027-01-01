// Decode only. A collapsed top-8 axis replaces three per-expert group tables.
// Never assume gate/up order. The graph owns all outputs except our temporary
// values between gate and down, allocated in the existing private cplan.
extern void ggml_vec_swiglu_f32(const int n, float * y, const float * x, const float * g);
static bool cpu8_shape(const struct ggml_tensor *x,enum ggml_type t,int n,int m,int k) {
    return x && x->data && x->type==t && x->ne[0]==n && x->ne[1]==m && x->ne[2]==k &&
      x->ne[3]==1 && ggml_is_contiguous(x);
}
static inline void cpu8_quant(const float *in,block_q8_K *dst,int n,bool pack) {
    quantize_row_q8_K(in,dst,n);
    for(int i=0;i<n/256;i++) if(dst[i].d==0.0f)memset(dst[i].bsums,0,sizeof(dst[i].bsums));
    if(pack)hot7_pack_q8(dst,n/256);
}
static inline __attribute__((always_inline)) void cpu8_q4(const char *weight, const block_q8_K *act,
                                                          float *dst,int blocks,int n) {
    const block_q8_K *y[4]={act};
    float *out[4]={dst};
    const block_q4_K *ptr=(const block_q4_K *)weight;
    for(int i=0;i<n;i++) hot7_q4k_dot(ptr+i*blocks,y,out,i,blocks,1);
}
// Diagnostic counters, only enabled by the parity bench.
static atomic_int h9_hits[3];
__attribute__((visibility("default"))) int h9_rank_hits(int mode);
int h9_rank_hits(int mode) {
    return (unsigned)mode<3 ? atomic_load_explicit(&h9_hits[mode],memory_order_relaxed) : -1;
}
static inline bool h9_overlap(const struct ggml_tensor *a,const struct ggml_tensor *b) {
    const uintptr_t x=(uintptr_t)a->data,y=(uintptr_t)b->data;
    return x<=y ? y-x<ggml_nbytes(a) : x-y<ggml_nbytes(b);
}
static bool cpu8_experts(const struct ggml_cgraph *cg,const struct ggml_compute_params *p) {
    if((cg->n_nodes!=4 && cg->n_nodes!=5) || !cg->use_counts || !p->wdata ||
        p->wsize < 4096*sizeof(float)+16*sizeof(block_q8_K)) return false;
    const struct ggml_tensor *a=cg->nodes[0],*b=cg->nodes[1],*glu=cg->nodes[2],*down=cg->nodes[3];
    const struct ggml_tensor *ids=a->src[2],*input=a->src[1];
    if(!cpu8_shape(ids,GGML_TYPE_I32,8,1,1) || !cpu8_shape(input,GGML_TYPE_F32,2048,1,1) ||
       b->op!=GGML_OP_MUL_MAT_ID || b->src[1]!=input || b->src[2]!=ids ||
       glu->op!=GGML_OP_GLU || ggml_get_glu_op(glu)!=GGML_GLU_OP_SWIGLU ||
       !((glu->src[0]==a && glu->src[1]==b)||(glu->src[0]==b && glu->src[1]==a)) ||
       down->op!=GGML_OP_MUL_MAT_ID || down->src[1]!=glu || down->src[2]!=ids ||
       !cpu8_shape(down,GGML_TYPE_F32,2048,8,1) ||
       strcmp(ids->name,"v6_cold_ids")==0) return false;
    const char *mode=getenv("H8_CPU");
    if(!mode || *mode<'1'||*mode>'3'||mode[1]) return false;
    const int variant=mode[0]-'0';
    for(int j=0;j<3;j++)if(!ggml_node_has_n_uses(cg,j,1) ||
        !(cg->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !cpu8_shape(cg->nodes[j],GGML_TYPE_F32,512,8,1))return false;
    if(!(down->flags & GGML_TENSOR_FLAG_COMPUTE))return false;
    const struct ggml_tensor *g=glu->src[0]->src[0],*u=glu->src[1]->src[0],*d=down->src[0];
    if(!cpu8_shape(g,GGML_TYPE_Q4_K,2048,512,256) || !cpu8_shape(u,GGML_TYPE_Q4_K,2048,512,256) ||
       !(cpu8_shape(d,GGML_TYPE_Q4_K,512,2048,256)||cpu8_shape(d,GGML_TYPE_Q6_K,512,2048,256)))return false;
    const int th=p->ith,nth=p->nth;
    int32_t id[8];memcpy(id,ids->data,sizeof(id));
    for(int j=0;j<8;j++)if((unsigned)id[j]>=256)return false;
    if(!th && getenv("H8_COUNT")){
        static atomic_int calls=0;
        const int val=atomic_fetch_add_explicit(&calls,1,memory_order_relaxed);
        if(val<2 || (val+1)%1000==0)fprintf(stderr,"[cpu8] single=%d type=%d nth=%d mode=%d\n",val+1,d->type,nth,variant);
    }
    block_q8_K q[8];
    cpu8_quant((float*)input->data,q,2048,true);
    const char *h9=(variant==1 && nth==10)?getenv("H9_RANK"):NULL;
    if(variant==1 && nth==10 && p->threadpool->h9_select>=0)h9=p->threadpool->h9_select?"1":"0";
    if(h9 && h9[0]=='1' && !h9[1]) {
        // Never write shared intermediates or cplan scratch. Their backing
        // ranges can be reused by down, so keep every live value on stack.
        for(int j=0;j<3;++j)if(cg->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT)return false;
        if(h9_overlap(down,g)||h9_overlap(down,u)||h9_overlap(down,d))return false;
        // All workers have copied ids and quantized input at this point.
        // If the allocator recycled an input for down, finish reading it
        // on *every* thread before allowing even rank zero to store.
        const bool sync=h9_overlap(down,input)||h9_overlap(down,ids);
        if(!th && getenv("H9_VERIFY"))atomic_fetch_add_explicit(&h9_hits[1+sync],1,memory_order_relaxed);
        if(!th && getenv("H9_TRACE")){
            static _Thread_local int calls=0;
            if(++calls==29 || calls%580==0)fprintf(stderr,"[h9] rank=%d alias=%d\n",calls,(int)sync);
        }
        if(sync)ggml_barrier(p->threadpool);
        if(th>=8)return true; // Outer ggml loop still waits before reduce / graph completion.
        float gate[512],up[512],act_local[512];
        block_q8_K y_local[2];
        cpu8_q4((const char*)g->data+id[th]*g->nb[2],q,gate,8,512);
        cpu8_q4((const char*)u->data+id[th]*u->nb[2],q,up,8,512);
        ggml_vec_swiglu_f32(512,act_local,gate,up);
        cpu8_quant(act_local,y_local,512,d->type==GGML_TYPE_Q4_K);
        const char *wt=(const char*)d->data+id[th]*d->nb[2];
        float *out=(float*)down->data+2048*th;
        if(d->type==GGML_TYPE_Q4_K)cpu8_q4(wt,y_local,out,2,2048);
        else {
            const block_q8_K *in[2]={y_local};
            float *dst[2]={out};
            const block_q6_K *ptr=(const block_q6_K *)wt;
            for(int i=0;i<2048;i++)hot7_q6dot(ptr+2*i,in,dst,i,1);
        }
        return true;
    }
    // The first node owns current_chunk. ggml resets it on each kickoff for
    // both persistent and one-shot pools. The first barrier retires all gate
    // chunks, then rank 0 resets it before the existing quantization barrier.
    int chunk=h9 && (*h9=='2'||*h9=='3') && !h9[1]? (*h9=='2'?64:128):0;
    if(!th && getenv("H9_VERIFY"))atomic_fetch_add_explicit(
        &h9_hits[chunk?1+(h9_overlap(down,input)||h9_overlap(down,ids)):0],1,memory_order_relaxed);
    float *act=(float *)p->wdata;
    block_q8_K *y=(block_q8_K *)(act+4096);
    // Each lane owns complete vectors. Work is statically distributed over
    // 256 aligned groups, including partial end ranks at thread boundaries.
    float xg[512],xu[512];
    const int tile=chunk?chunk:variant==2?64:variant==3?32:0;
    const int begin=tile?th*tile:256*th/nth*16;
    const int limit=tile?4096:256*(th+1)/nth*16;
    for(int pos=begin;pos<limit;){
        int rank=pos/512, offset=pos%512;
        int size=tile?tile:MIN(limit-pos,512-offset);
        cpu8_q4((const char*)g->data+id[rank]*g->nb[2]+offset*g->nb[1],q,xg,8,size);
        cpu8_q4((const char*)u->data+id[rank]*u->nb[2]+offset*u->nb[1],q,xu,8,size);
        ggml_vec_swiglu_f32(size,act+pos,xg,xu);
        if(chunk)pos=(nth+atomic_fetch_add_explicit(&p->threadpool->current_chunk,1,memory_order_relaxed))*tile;
        else pos+=tile?nth*tile:size;
    }
    ggml_barrier(p->threadpool);
    if(chunk && !th)atomic_store_explicit(&p->threadpool->current_chunk,0,memory_order_relaxed);
    for(int r=th;r<8;r+=nth)cpu8_quant(act+512*r,y+2*r,512,d->type==GGML_TYPE_Q4_K);
    ggml_barrier(p->threadpool);
    const int dt=chunk?tile*2:tile;
    const int first=dt?th*dt:1024*th/nth*16;
    const int end=dt?16384:1024*(th+1)/nth*16;
    for(int pos=first;pos<end;){
        int rank=pos/2048,offset=pos%2048;
        const int size=dt?dt:MIN(end-pos,2048-offset);
        const char *wt=(const char*)d->data+id[rank]*d->nb[2]+offset*d->nb[1];
        float *out=(float*)down->data+pos;
        if(d->type==GGML_TYPE_Q4_K)cpu8_q4(wt,y+rank*2,out,2,size);
        else {
            const block_q8_K *in[2]={y+rank*2};
            float *dst[2]={out};
            const block_q6_K *ptr=(const block_q6_K *)wt;
            for(int i=0;i<size;i++)hot7_q6dot(ptr+2*i,in,dst,i,1);
        }
        if(chunk)pos=(nth+atomic_fetch_add_explicit(&p->threadpool->current_chunk,1,memory_order_relaxed))*dt;
        else pos+=dt?nth*dt:size;
    }
    return true;
}
