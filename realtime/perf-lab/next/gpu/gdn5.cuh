#pragma once
namespace gdn5 {
void launch(ggml_backend_cuda_context &,ggml_tensor *);
static bool present(const ggml_tensor *a){
    return a && a->data && a->type==GGML_TYPE_F32 && (uintptr_t(a->data)&3u)==0 &&
           a->nb[0]==sizeof(float) && a->buffer && !ggml_backend_buft_is_cuda_split(a->buffer->buft);
}
// A read-only view may share storage with another input (e.g. sliced QKV).
// Reject even partial output overlap, conservatively including gaps in strided views.
static bool disjoint(const ggml_tensor *a,const ggml_tensor *b){
    const auto x=uintptr_t(a->data),y=uintptr_t(b->data);
    return x<=y ? (y-x)>=ggml_nbytes(a) : (x-y)>=ggml_nbytes(b);
}
static bool try_gdn(ggml_backend_cuda_context &ctx,ggml_tensor *out){
    // One immutable choice per process, including all later CUDA Graph replays.
    static const bool enabled=[]{
        const char *e=getenv("OMNI_GDN5");
        return e && !strcmp(e,"1");
    }();
    if(!enabled || ggml_cuda_info().devices[ctx.device].cc!=890 || !present(out) ||
       out->op!=GGML_OP_GATED_DELTA_NET || !ggml_is_contiguous(out))return false;
    for(int i=0;i<6;++i)if(!present(out->src[i]))return false;
    auto *q=out->src[0], *k=out->src[1], *v=out->src[2], *g=out->src[3], *b=out->src[4], *s=out->src[5];
    const auto t=v->ne[2];
    if(t<8 || t>512 || v->ne[0]!=128 || v->ne[1]!=32 || v->ne[3]!=1 ||
        q->ne[0]!=128 || q->ne[1]!=16 || q->ne[2]!=t || q->ne[3]!=1 ||
        !ggml_are_same_shape(q,k) || !ggml_are_same_stride(q,k) ||
        q->nb[1]!=512 || v->nb[1]!=512 || (q->nb[2]!=8192 && q->nb[2]!=32768) ||
        (v->nb[2]!=16384 && v->nb[2]!=32768) ||
        g->ne[0]!=1 || g->ne[1]!=32 || g->ne[2]!=t || g->ne[3]!=1 || !ggml_are_same_shape(g,b) ||
        g->nb[1]!=4 || g->nb[2]!=128 || b->nb[1]!=4 || b->nb[2]!=128 ||
        s->ne[0]!=128*128*32 || s->ne[1]!=1 || s->ne[2]!=1 || s->ne[3]!=1 ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(b) || !ggml_is_contiguous(s) ||
        out->ne[0]!=4096 || out->ne[1]!=t+128 || out->ne[2]!=1 || out->ne[3]!=1 ||
        out->nb[1]!=16384 || ((uintptr_t(v->data)|uintptr_t(out->data))&15u))return false;
    for(int i=0;i<6;++i)if(!disjoint(out,out->src[i]))return false;
    static const bool first=[](long n,size_t sq,size_t sv){
        fprintf(stderr,"[gdn5] SM89 FP32 prefill T=%ld sq=%zu sv=%zu\n",n,sq,sv);
        return true;
    }((long)t,q->nb[2]/4,v->nb[2]/4);
    (void)first;
    launch(ctx,out);
    return true;
}
}
