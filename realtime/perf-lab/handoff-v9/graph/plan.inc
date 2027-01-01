// The scheduler has verified the CUDA_Host and device buffers, their lifetime
// through stream completion, and the exact contiguous one-token shapes.
namespace h9_graph {
struct Plan {
    ggml_backend_t backend = nullptr;
    void *p[9] = {}; // upload, three downloads, kernel-mode tag
};
static thread_local Plan pending;

static Plan take(ggml_backend_t backend) {
    Plan plan = pending;
    pending = {};
    GGML_ASSERT(!plan.backend || plan.backend == backend);
    return plan;
}

#ifdef USE_CUDA_GRAPH
static const void *key(const void *base, const Plan &plan) {
    if (!plan.backend) return base;
    // Preserve the original structure / dense4 key, even on its uid fast path.
    // An exact address check in graph_update_required also guards collisions.
    uint64_t h = (uint64_t)(uintptr_t)base ^ 0xa3b195354a39b70dULL;
    for (void *ptr : plan.p) {
        h ^= (uint64_t)(uintptr_t)ptr;
        h *= 1099511628211ULL;
        h ^= h >> 32;
    }
    return (const void *)(uintptr_t)(h ? h : 1);
}
#endif
} // namespace h9_graph

// Arm exactly the next CUDA graph_compute on this thread. Copy the pointer
// values now: the scheduler's arrays need not outlive this call.
extern "C" __attribute__((visibility("default")))
int h9_plan(ggml_backend_t backend, void *h2d_src, void *h2d_dst,
            void **d2h_src, void **d2h_dst, int mapped) {
    GGML_ASSERT(!h9_graph::pending.backend);
    if (!backend || !ggml_backend_is_cuda(backend) || !d2h_src || !d2h_dst ||
        (h2d_src == nullptr) != (h2d_dst == nullptr)) return 0;
    h9_graph::Plan plan;
    plan.backend = backend;
    plan.p[0] = h2d_src;
    plan.p[1] = h2d_dst;
    for (int j = 0; j < 3; ++j) {
        if (!d2h_src[j] || !d2h_dst[j]) return 0;
        plan.p[2 + 2*j] = d2h_src[j];
        plan.p[3 + 2*j] = d2h_dst[j];
    }
    if(mapped){
        // Keep the checked aliases in the graph cache key. Re-run the
        // mapping check for every plan, including reused pointer values.
        for (int i : {0,3,5,7}) if (!h9_graph::pinned_alias(plan.p[i])) return 0;
        for(int i=0;i<8;++i) if((uintptr_t)plan.p[i] & (i<4?15:3)) return 0;
        plan.p[8]=plan.p[2];
    }
    h9_graph::pending = plan;
    return 1;
}
