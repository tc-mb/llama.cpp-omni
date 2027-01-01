// Diagnostic-only NVTX interposer. No changes to the model, graphs or synchronization.
#include "llama.h"
#include "ggml-backend.h"
#include <nvtx3/nvToolsExt.h>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

namespace {
template<typename T> T resolve(const char *name) {
    void *fn = dlsym(RTLD_NEXT, name);
    if (!fn) {
        std::fprintf(stderr, "marks: missing symbol %s\n", name);
        std::abort();
    }
    return reinterpret_cast<T>(fn);
}
struct Range {
    explicit Range(const char *name) { nvtxRangePushA(name); }
    ~Range() { nvtxRangePop(); }
};
const char *backend(ggml_backend_t b) {
    static auto name = resolve<decltype(&ggml_backend_name)>("ggml_backend_name");
    return name(b);
}
}

extern "C" int32_t llama_decode(struct llama_context *ctx, struct llama_batch batch) {
    static auto next = resolve<decltype(&llama_decode)>("llama_decode");
    char name[80];
    std::snprintf(name, sizeof(name), "decode/%s/%d", batch.embd ? "embd" : "tokens", batch.n_tokens);
    Range scope(name);
    return next(ctx, batch);
}

extern "C" void llama_synchronize(struct llama_context *ctx) {
    static auto next = resolve<decltype(&llama_synchronize)>("llama_synchronize");
    Range scope("llama_sync");
    next(ctx);
}

extern "C" enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t b, struct ggml_cgraph *g) {
    static auto next = resolve<decltype(&ggml_backend_graph_compute_async)>("ggml_backend_graph_compute_async");
    static auto count = resolve<decltype(&ggml_graph_n_nodes)>("ggml_graph_n_nodes");
    char name[120];
    std::snprintf(name, sizeof(name), "graph/%s/%d", backend(b), count(g));
    Range scope(name);
    return next(b, g);
}

extern "C" void ggml_backend_synchronize(ggml_backend_t b) {
    static auto next = resolve<decltype(&ggml_backend_synchronize)>("ggml_backend_synchronize");
    char name[80];
    std::snprintf(name, sizeof(name), "sync/%s", backend(b));
    Range scope(name);
    next(b);
}

extern "C" void ggml_backend_tensor_set_async(ggml_backend_t b, struct ggml_tensor *t, const void *data,
                                               size_t offset, size_t size) {
    static auto next = resolve<decltype(&ggml_backend_tensor_set_async)>("ggml_backend_tensor_set_async");
    char name[160];
    std::snprintf(name, sizeof(name), "upload/%s/%s/%zu", backend(b), t->name, size);
    Range scope(name);
    next(b, t, data, offset, size);
}
