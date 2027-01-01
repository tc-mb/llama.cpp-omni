#include "compact.cuh"
namespace dense4 {
struct State {
    const void *owner = nullptr;
    const void *ready_ptr = nullptr;
    int mode=0, ready_mode=0;
};
static thread_local State state;
static bool trace() {
    static const bool enabled = getenv("OMNI_DENSE4_TRACE") != nullptr;
    return enabled;
}
static bool head(const ggml_tensor *t){
    return t && t->type==GGML_TYPE_F32 && t->op==GGML_OP_MUL_MAT && t->ne[0]==NV &&
           t->ne[1]==1 && t->ne[2]==1 && t->ne[3]==1 && t->nb[0]==4 &&
           !strcmp(t->name,"result_output") && t->src[0] && t->src[0]->type==GGML_TYPE_Q6_K &&
           t->src[0]->ne[0]==2048 && t->src[0]->ne[1]==NV && ggml_is_contiguous(t->src[0]) &&
           t->src[0]->ne[2]==1 && t->src[0]->ne[3]==1 && !strcmp(t->src[0]->name,"output.weight");
}
static bool short_head(ggml_backend_cuda_context &ctx, const ggml_tensor *src0,
                       const ggml_tensor *src1, ggml_tensor *dst){
    if(state.mode!=2 || !head(dst) || (uintptr_t(dst->data)&15u))return false;
    ggml_tensor subw=*src0,suby=*dst;
    subw.ne[1]=NC;
    subw.data=(char *)src0->data+NP*src0->nb[1];
    subw.nb[2]=subw.nb[3]=NC*subw.nb[1];
    suby.ne[0]=NC;
    suby.data=(char *)dst->data+NP*4;
    suby.nb[1]=suby.nb[2]=suby.nb[3]=NC*4;
    ggml_cuda_mul_mat_vec_q(ctx,&subw,src1,nullptr,&suby,nullptr);
    return true;
}
static const void *key_for(const void *normal, const ggml_cgraph *g){
    if(state.mode==2) for(int j=g->n_nodes-1;j>=0;--j) if(head(g->nodes[j])) {
        // Distinguish full and sliced head even when GGML's graph UID is reused.
        return reinterpret_cast<const void *>(uintptr_t(normal)^uintptr_t(0x5de04eade11dec04ull));
    }
    return normal;
}
static bool download(ggml_backend_cuda_context &ctx, const ggml_tensor *t,
                     void *data, size_t offset, size_t size){
    if(t->ne[0]!=NV || strcmp(t->name,"result_output"))return false;
    state.ready_ptr=nullptr;
    state.ready_mode=0;
    if(!state.mode || offset || size!=NV*4 || !head(t) || (uintptr_t(t->data)&15u)) return false;
    if(state.mode==2) {
        CUDA_CHECK(cudaMemcpyAsync(data,(const float*)t->data+NP,NC*4,cudaMemcpyDeviceToHost,ctx.stream()));
    } else {
        ggml_cuda_pool_alloc<Pack> tmp(ctx.pool(),1);
        compact<<<NB,256,0,ctx.stream()>>>((const float*)t->data,tmp.get());
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(data,tmp.get(),sizeof(Pack),cudaMemcpyDeviceToHost,ctx.stream()));
    }
    state.ready_ptr=data;
    state.ready_mode=state.mode;
    if(trace()){
        static thread_local int n=0;
        if(n++<12)fprintf(stderr,"[dense4] mode=%d row=%p bytes=%zu\n",state.mode,data,state.mode==2 ? size_t(NC*4) : sizeof(Pack));
    }
    return true;
}
}
extern "C" void cpm_dense4_begin(const void *owner,int mode){
    dense4::state={owner,nullptr,mode,0};
}
extern "C" void cpm_dense4_end(){ dense4::state.mode=0; }
extern "C" int cpm_dense4_take(const void *owner,const void *p,int ordinary,const unsigned char *mask){
    using namespace dense4;
    const State s=state;
    state={};
    if(!s.ready_mode || s.owner!=owner || s.ready_ptr!=p || !p)return -1;
    if(s.ready_mode==2 && ordinary)return -2;
    Pack local;
    if(s.ready_mode==2)memcpy(local.ctrl,p,NC*4);
    else memcpy(&local,p,sizeof(Pack));
    return dense4::select(local,ordinary,mask);
}
