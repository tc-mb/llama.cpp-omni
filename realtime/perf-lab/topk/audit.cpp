// Optional LD_PRELOAD diagnostic. Counts router candidates and actual dispatches.
// No tensor reads or device synchronization. Not intended for latency measurements.
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

struct Audit {
    int gpu_graphs = 0;
    int softmax = 0;
    int pattern = 0;
    int elidable = 0;
};

static thread_local Audit * current;

template <typename Fn>
static Fn resolve(const char * symbol) {
    auto * p = dlsym(RTLD_NEXT, symbol);
    if (!p) {
        std::fprintf(stderr, "[topk] missing symbol %s\n", symbol);
        std::abort();
    }
    return reinterpret_cast<Fn>(p);
}

static const ggml_op ops[] = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};

extern "C" ggml_status ggml_backend_graph_compute_async(ggml_backend_t b, ggml_cgraph * g) {
    static auto compute = resolve<decltype(&ggml_backend_graph_compute_async)>("ggml_backend_graph_compute_async");
    static auto backend_name = resolve<decltype(&ggml_backend_name)>("ggml_backend_name");
    static auto can_fuse = resolve<decltype(&ggml_can_fuse_subgraph_ext)>("ggml_can_fuse_subgraph_ext");
    if (current && !std::strncmp(backend_name(b), "CUDA", 4)) {
        ++current->gpu_graphs;
        for (int i = 0; i < g->n_nodes; ++i) {
            auto * n = g->nodes[i];
            if (n->op != GGML_OP_SOFT_MAX || n->ne[0] <= 128 || n->ne[0] >= 256) continue;
            ++current->softmax;
            int indices[10]{};
            int m = 0;
            while (m < 10 && i+m < g->n_nodes && g->nodes[i+m]->op == ops[m]) {
                indices[m] = i+m;
                ++m;
            }
            if (m < 10) continue;
            ++current->pattern;
            int outputs[] = {i+3, i+9};
            current->elidable += can_fuse(g, indices, 10, ops, outputs, 2);
        }
    }
    return compute(b,g);
}

extern "C" int32_t llama_decode(llama_context * ctx, llama_batch batch) {
    static auto decode = resolve<decltype(&llama_decode)>("llama_decode");
    using Counter = unsigned long long (*)();
    static auto count = resolve<Counter>("ggml_minicpm_topk_launch_count");
    Audit audit;
    Audit * previous = current;
    current = &audit;
    auto begin = count();
    int32_t rc = decode(ctx, batch);
    auto calls = count() - begin;
    current = previous;
    std::fprintf(stderr, "[topk] %s/%d status=%d gpu_graphs=%d softmax=%d pattern=%d elidable=%d dispatched=%llu\n",
                 batch.embd ? "embd" : "tokens", batch.n_tokens, rc, audit.gpu_graphs, audit.softmax,
                 audit.pattern, audit.elidable, calls);
    return rc;
}
