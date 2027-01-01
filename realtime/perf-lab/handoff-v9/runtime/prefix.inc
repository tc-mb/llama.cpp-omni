// A one-token shared FFN is independent of the routed output up to the
// first ADD. Exact topology, device and range checks before reordering.
static bool h9_shared(ggml_backend_sched_t sched, int idx) {
    if(idx<=0 || idx+1>=sched->n_splits) return false;
    auto s=sched->splits+idx;
    auto dst=s+1;
    if (s->graph.n_nodes!=20 || s->n_inputs!=3 || !minicpm_expert_split(s) ||
        s->graph.nodes[3]->ne[2]!=1 || dst->backend_id!=s[-1].backend_id ||
        dst->n_inputs!=1 || dst->inputs[0]!=s->graph.nodes[19] ||
        dst->graph.n_nodes<8 || ggml_nbytes(dst->inputs[0])!=8192) return false;
    auto gpu=sched->backends[dst->backend_id];
    if (!minicpm_cuda(gpu) || !gpu->iface.set_tensor_async) return false;
    auto copy=tensor_copy(dst->inputs[0],dst->backend_id,sched->cur_copy);
    const auto buf=ggml_backend_get_default_buffer_type(gpu);
    if (!copy || !copy->data || ggml_nbytes(copy)!=8192 ||
        !minicpm_buffer(copy) || minicpm_buffer(copy)->buft!=buf) return false;
    const uintptr_t dst_addr=(uintptr_t)copy->data;
    auto safe=[&](ggml_tensor *t) {
        if (!t || !t->data || !minicpm_buffer(t) || minicpm_buffer(t)->buft!=buf) return false;
        uintptr_t a=(uintptr_t)t->data;
        return a>=dst_addr+8192 || a+ggml_nbytes(t)<=dst_addr;
    };
    auto n=dst->graph.nodes;
    const ggml_op ops[]={GGML_OP_MUL_MAT,GGML_OP_MUL_MAT,GGML_OP_GLU,GGML_OP_MUL_MAT,
        GGML_OP_MUL_MAT,GGML_OP_UNARY,GGML_OP_MUL,GGML_OP_ADD};
    for(int i=0;i<8;++i) if(n[i]->op!=ops[i]) return false;
    if(n[7]->src[0]!=copy || n[7]->src[1]!=n[6] ||
       n[6]->src[0]!=n[3] || n[6]->src[1]!=n[5] || n[5]->src[0]!=n[4] ||
       n[3]->src[1]!=n[2] || n[2]->src[0]!=n[0] || n[2]->src[1]!=n[1] ||
       n[0]->src[1]!=n[1]->src[1] || n[4]->src[1]!=n[0]->src[1] ||
       !strstr(n[6]->name,"ffn_shexp_gated-")) return false;
    for(int i=0;i<7;++i) {
        if(!safe(n[i]))return false;
        for(auto t:n[i]->src) if(t && !safe(t))return false;
    }
    return true;
}
