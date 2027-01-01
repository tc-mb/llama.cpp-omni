#pragma once
namespace gpu5 {
void launch(ggml_backend_cuda_context &,ggml_tensor *,int);
static thread_local int active=0,seen=0,testing=0;
static void begin(){
    static const char *mode=getenv("OMNI_GPU5");
    static const bool lab=mode && !strcmp(mode,"lab"),check=mode && !strcmp(mode,"check");
    static const int which=getenv("OMNI_GPU5_MASK") ? atoi(getenv("OMNI_GPU5_MASK")) : 2;
    static const int normal=mode ? atoi(mode) : 0;
    if(lab){
        FILE *f=fopen("/tmp/rt5live/gpu","r");
        active=f && fgetc(f)=='1' ? which : 0;
        if(f) fclose(f);
    } else active=check ? testing : normal;
    if(active<1 || active>8)active=0;
}
static const void *key_for(const void *key){
    return reinterpret_cast<const void *>(uintptr_t(key) ^ (uintptr_t(active)*uintptr_t(0x93c654ab159f8727ull)));
}
static bool try_gdn(ggml_backend_cuda_context &ctx,ggml_tensor *out){
    if(!active || ggml_cuda_info().devices[ctx.device].cc!=890)return false;
    auto *q=out->src[0], *k=out->src[1], *v=out->src[2], *g=out->src[3], *b=out->src[4], *s=out->src[5];
    const auto t=v->ne[2];
    if(t<8 || t>512 || v->ne[0]!=128 || v->ne[1]!=32 || v->ne[3]!=1 ||
        q->ne[0]!=128 || q->ne[1]!=16 || q->ne[2]!=t || q->ne[3]!=1 ||
        !ggml_are_same_shape(q,k) || !ggml_are_same_stride(q,k) ||
        !ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(v) ||
        q->nb[1]!=512 || v->nb[1]!=512 || (q->nb[2]!=8192 && q->nb[2]!=32768) ||
        (v->nb[2]!=16384 && v->nb[2]!=32768) ||
        g->ne[0]!=1 || g->ne[1]!=32 || g->ne[2]!=t || g->ne[3]!=1 || !ggml_are_same_shape(g,b) ||
        s->ne[0]!=128*128*32 || s->ne[1]!=1 || s->ne[2]!=1 || s->ne[3]!=1 ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(b) || !ggml_is_contiguous(s) ||
        !ggml_is_contiguous(out) || ggml_nelements(out)!=4096*(t+128) ||
        ((uintptr_t(v->data)|uintptr_t(out->data))&15u))return false;
    for(int i=0;i<6;++i)if(out->src[i]->type!=GGML_TYPE_F32)return false;
    static const bool trace=getenv("OMNI_GPU5_TRACE")!=nullptr;
    if(trace && !seen)fprintf(stderr,"[gpu5] gdn path=%d T=%ld sq=%zu sv=%zu\n",active,(long)t,q->nb[2]/4,v->nb[2]/4);
    seen=active;
    launch(ctx,out,active);
    return true;
}
}
extern "C" __attribute__((visibility("default"))) int gpu5_check(int v){
    int r=gpu5::seen;
    gpu5::seen=0;
    gpu5::testing=v;
    return r;
}
