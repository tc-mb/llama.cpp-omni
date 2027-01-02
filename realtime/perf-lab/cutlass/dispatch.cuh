#pragma once
// Only the selected SM89 top-8 shapes can enter this private backend.
void cpm_mv_launch(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *,
                   const ggml_tensor *, ggml_tensor *, const ggml_tensor *);
void cpm_sum_launch(cudaStream_t, const float *, const float *, float *, int);
void cpm_sum_weight_alias_launch(cudaStream_t, const float *, const float *, float *);
static thread_local int cpm_seen_bits;
extern "C" __attribute__((visibility("default"))) int cpm_test_reset() {
    int old = cpm_seen_bits;
    cpm_seen_bits = 0;
    return old;
}
static inline void cpm_seen(int bit, int n) {
    static const bool log = getenv("GGML_CUDA_MINICPM_CUTLASS_LOG") != nullptr;
    if (log && !(cpm_seen_bits & bit)) fprintf(stderr,"[cpm-cutlass] path=%d n=%d\n",bit,n);
    cpm_seen_bits |= bit;
}
static inline int cpm_flags() {
    auto read = []() { const char *v = getenv("GGML_CUDA_MINICPM_CUTLASS"); return v ? atoi(v) : 0; };
    static const bool bench = getenv("GGML_CUDA_MINICPM_BENCH") != nullptr;
    static const int flags = read();
    return bench ? read() : flags;
}
static inline bool cpm_mv(ggml_backend_cuda_context &ctx, const ggml_tensor *w, const ggml_tensor *x,
                          const ggml_tensor *ids, ggml_tensor *y, const ggml_tensor *g) {
    const int n = y->ne[2];
    const bool down = w->ne[0] == 512;
    // Bit 2 retains the full down path. Bit 32 opts in to single-token down only.
    const int bit = down ? (n == 1 && (cpm_flags() & 32) ? 32 : 2) : g ? (n == 1 ? 8 : 1) : 16;
    if (!(cpm_flags() & bit) || ggml_cuda_info().devices[ctx.device].cc != 890 ||
        (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K) ||
        !ids || n < 1 || n > 8 || w->ne[2] < 128 || w->ne[2] > 256 ||
        w->ne[0] != (down ? 512 : 2048) || w->ne[1] != (down ? 2048 : 512) ||
        x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        x->ne[0] != w->ne[0] || x->ne[1] != (down ? 8 : 1) || x->ne[2] != n ||
        y->ne[0] != w->ne[1] || y->ne[1] != 8 || w->ne[3] != 1 || x->ne[3] != 1 || y->ne[3] != 1 ||
        ids->ne[0] != 8 || ids->ne[1] != n || ids->nb[0] != 4 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y) ||
        ggml_backend_buft_is_cuda_split(w->buffer->buft) ||
        (g && (down || w->type != g->type || !ggml_are_same_shape(w,g) || !ggml_is_contiguous(g) ||
               ggml_backend_buft_is_cuda_split(g->buffer->buft)))) return false;
    cpm_mv_launch(ctx,w,x,ids,y,g);
    cpm_seen(bit,n);
    return true;
}
static bool cpm_sum(ggml_backend_cuda_context &ctx, ggml_cgraph *graph, int i) {
    auto **v = graph->nodes + i;
    auto *x = v[0]->src[0], *w = v[0]->src[1];
    if (x->ne[0] != 2048 || x->ne[1] != 8) return false;
    static const bool trace = [] {
        const char *env = getenv("GGML_CUDA_MINICPM_SUM_TRACE");
        return env && atoi(env) != 0;
    }();
    static thread_local int attempts = 0;
    auto reject = [&](const char *why, int pos=0) {
        if (trace && attempts<4) {
            ++attempts;
            auto *t = v[pos];
            fprintf(stderr,"[cpm-sum] reject=%s mask=%d n=%lld node=%s rel=%d op=%s "
                    "dims=%lldx%lldx%lld nb1=%zu uses=%d flags=%d\n",
                    why,cpm_flags(),(long long)x->ne[2],v[0]->name,pos,ggml_op_name(t->op),
                    (long long)t->ne[0],(long long)t->ne[1],(long long)t->ne[2],t->nb[1],
                    graph->use_counts ? ggml_node_get_use_count(graph,i+pos) : -1,(int)t->flags);
        }
        return false;
    };
    const int flags = cpm_flags();
    if (!(flags & (4|64))) return reject("disabled");
    if (i+16 > graph->n_nodes) return reject("short-graph");
    if (ggml_cuda_info().devices[ctx.device].cc != 890) return reject("arch");
    auto *y = v[15];
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32)
        return reject("type");
    if (x->ne[3]!=1 || x->ne[2]<1 || x->ne[2]>512) return reject("x-shape");
    if (w->ne[0]!=1 || w->ne[1]!=8 || w->ne[2]!=x->ne[2] || w->ne[3]!=1) return reject("w-shape");
    if (!ggml_is_contiguous(x)) return reject("x-stride");
    if (!ggml_is_contiguous(w)) return reject("w-stride");
    if (!ggml_is_contiguous(v[0])) return reject("mul-stride");
    if (!ggml_is_contiguous(y) || y->ne[0]!=2048 || y->ne[1]!=x->ne[2] || !ggml_is_matrix(y))
        return reject("y-layout",15);
    ggml_op ops[16] = {GGML_OP_MUL};
    for (int j=0; j<8; ++j) {
        auto *z = v[j+1];
        ops[1+j] = GGML_OP_VIEW;
        if (z->op != GGML_OP_VIEW || z->src[0] != v[0]) return reject("view-op",j+1);
        if ((char *)z->data != (char *)v[0]->data+j*8192) return reject("view-address",j+1);
        if (z->nb[0] != 4 || z->nb[1] != 8*8192 || !ggml_are_same_shape(z,y))
            return reject("view-layout",j+1);
        if (j) {
            auto *a = v[8+j];
            ops[8+j] = GGML_OP_ADD;
            if (a->op != GGML_OP_ADD || a->src[0] != v[j == 1 ? 1 : j+7] || a->src[1] != z)
                return reject("add-chain",8+j);
        }
    }
    int last = i+15;
    if (!graph->use_counts) return reject("missing-counts");
    if (!ggml_can_fuse_subgraph(graph,i,16,ops,&last,1)) {
        if (trace && attempts<4) for(int j=0; j<16; ++j) {
            if (!(v[j]->flags & GGML_TENSOR_FLAG_COMPUTE)) return reject("not-compute",j);
            if (j==15) break;
            if (v[j]->flags & GGML_TENSOR_FLAG_OUTPUT) return reject("output",j);
            if (ggml_node_get_use_count(graph,i+j)!=(j ? 1 : 8)) return reject("uses",j);
        }
        return reject("subgraph");
    }
    const uintptr_t py = (uintptr_t)y->data;
    auto overlaps = [&](const ggml_tensor *a) {
        const uintptr_t pa=(uintptr_t)a->data;
        return pa < py+ggml_nbytes(y) && py < pa+ggml_nbytes(a);
    };
    if (overlaps(w)) {
        if (!(flags & 64)) return reject("alias-w");
        if (x->ne[2]!=1) return reject("alias-w-batched");
        if (overlaps(x)) return reject("alias-w-and-x");
        cpm_sum_weight_alias_launch(ctx.stream(),(const float *)x->data,
                                    (const float *)w->data,(float *)y->data);
        cpm_seen(64,1);
        return true;
    }
    if (!(flags & 4)) return reject("ordinary-disabled");
    if (overlaps(x)) {
        // n=1 only. Each output thread i reads exactly x[0..7][i] and
        // writes one y[i]. A complete expert row can be overwritten in place.
        const uintptr_t px = (uintptr_t)x->data;
        if (x->ne[2]!=1) return reject("alias-x-batched");
        if (py<px || (py-px)%8192 || (py-px)/8192>=8) return reject("alias-x-offset");
    }
    cpm_sum_launch(ctx.stream(),(const float *)x->data,(const float *)w->data,(float *)y->data,x->ne[2]);
    cpm_seen(4,x->ne[2]);
    return true;
}
