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
    float *act=(float *)p->wdata;
    block_q8_K *y=(block_q8_K *)(act+4096);
    // Each lane owns complete vectors. Work is statically distributed over
    // 256 aligned groups, including partial end ranks at thread boundaries.
    float xg[512],xu[512];
    const int tile=variant==2?64:variant==3?32:0;
    const int begin=tile?th*tile:256*th/nth*16;
    const int limit=tile?4096:256*(th+1)/nth*16;
    for(int pos=begin;pos<limit;){
        int rank=pos/512, offset=pos%512;
        int size=tile?tile:MIN(limit-pos,512-offset);
        cpu8_q4((const char*)g->data+id[rank]*g->nb[2]+offset*g->nb[1],q,xg,8,size);
        cpu8_q4((const char*)u->data+id[rank]*u->nb[2]+offset*u->nb[1],q,xu,8,size);
        ggml_vec_swiglu_f32(size,act+pos,xg,xu);
        pos+=tile?nth*tile:size;
    }
    ggml_barrier(p->threadpool);
    for(int r=th;r<8;r+=nth)cpu8_quant(act+512*r,y+2*r,512,d->type==GGML_TYPE_Q4_K);
    ggml_barrier(p->threadpool);
    const int first=tile?th*tile:1024*th/nth*16;
    const int end=tile?16384:1024*(th+1)/nth*16;
    for(int pos=first;pos<end;){
        int rank=pos/2048,offset=pos%2048;
        const int size=tile?tile:MIN(end-pos,2048-offset);
        const char *wt=(const char*)d->data+id[rank]*d->nb[2]+offset*d->nb[1];
        float *out=(float*)down->data+pos;
        if(d->type==GGML_TYPE_Q4_K)cpu8_q4(wt,y+rank*2,out,2,size);
        else {
            const block_q8_K *in[2]={y+rank*2};
            float *dst[2]={out};
            const block_q6_K *ptr=(const block_q6_K *)wt;
            for(int i=0;i<size;i++)hot7_q6dot(ptr+2*i,in,dst,i,1);
        }
        pos+=tile?nth*tile:size;
    }
    return true;
}
