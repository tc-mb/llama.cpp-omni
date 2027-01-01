// CPU-only correctness check. Deliberately link no CUDA backend.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#define MINICPM_KERNEL_ONLY
#include "moe-reduce.inc"

static int check(ggml_backend_t cpu, int tokens, int workers) {
    const size_t bytes = (size_t) 2048 * 8 * tokens * sizeof(float);
    ggml_context * ctx = ggml_init({ 5 * bytes + 2*1024*1024, nullptr, false });
    if (!ctx) return 1;
    ggml_tensor * down = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 8, tokens);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 8, tokens);
    ggml_tensor * fused = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, tokens);
    std::mt19937 rng(1024 + tokens);
    std::uniform_real_distribution<float> x(-4.0f, 4.0f), p(0.0f, 1.0f);
    for (int64_t k = 0; k < ggml_nelements(down); ++k) ((float *) down->data)[k] = x(rng);
    for (int64_t k = 0; k < ggml_nelements(w); ++k) ((float *) w->data)[k] = p(rng);
    ggml_tensor * weighted = ggml_mul(ctx, down, w);
    ggml_cgraph * g = ggml_new_graph_custom(ctx, 64, false);
    ggml_tensor * views[8];
    for (int i = 0; i < 8; ++i) {
        views[i] = ggml_view_2d(ctx, weighted, 2048, tokens, weighted->nb[2], i*weighted->nb[1]);
        ggml_build_forward_expand(g, views[i]);
    }
    ggml_tensor * sum = nullptr;
    for (int i = 0; i < 8; ++i) {
        sum = sum ? ggml_add(ctx, sum, views[i]) : views[i];
    }
    ggml_build_forward_expand(g, sum);
    if (g->n_nodes != 16) return 6;
    ggml_tensor * nodes[20] = {nullptr, nullptr, nullptr, down};
    std::copy(g->nodes, g->nodes + 16, nodes + 4);
    ggml_cgraph shape = *g;
    shape.nodes = nodes;
    shape.n_nodes = 20;
    if (!minicpm_can_fuse(shape)) return 7;
    void * saved = sum->data;
    sum->data = down->data;
    if (minicpm_can_fuse(shape)) return 8;
    sum->data = saved;
    sum->data = w->data;
    if (minicpm_can_fuse(shape)) return 9;
    sum->data = saved;
    auto slot = ggml_hash_find(&shape.visited_hash_set, views[2]);
    ++shape.use_counts[slot];
    if (minicpm_can_fuse(shape)) return 10;
    --shape.use_counts[slot];
    ggml_backend_cpu_set_n_threads(cpu, workers);
    if (ggml_backend_graph_compute(cpu, g) != GGML_STATUS_SUCCESS) return 2;
    fused->op = GGML_OP_MAP_CUSTOM2;
    fused->src[0] = down;
    fused->src[1] = w;
    const ggml_map_custom2_op_params params = { minicpm_reduce_kernel, GGML_N_TASKS_MAX, nullptr };
    ggml_set_op_params(fused, &params, sizeof(params));
    ggml_cgraph * fg = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(fg, fused);
    if (ggml_backend_graph_compute(cpu, fg) != GGML_STATUS_SUCCESS) return 3;
    const bool ok = !memcmp(fused->data, sum->data, ggml_nbytes(sum));
    printf("tokens=%d workers=%d fp32=%lld byte_identical=%d\n", tokens, workers,
            (long long) ggml_nelements(sum), (int) ok);
    ggml_free(ctx);
    return ok ? 0 : 4;
}

int main() {
    if (!__builtin_cpu_supports("avx512f")) return 5;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    for (int workers : { 1, 10 }) {
        for (int tokens : { 1, 3, 81, 512 }) {
            int status = check(cpu, tokens, workers);
            if (status) return status;
        }
    }
    ggml_backend_free(cpu);
    return 0;
}
