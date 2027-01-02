// Read eight contiguous expert rows. Match GGML's separate FP32 MUL and
// left-to-right ADD operations, avoiding contracted FMA and reassociation.
// Split the 2048 channels into cache-aligned tiles even for single-token
// decoding, so each existing GGML worker owns disjoint output cache lines.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
static void minicpm_reduce_kernel(ggml_tensor * dst, const ggml_tensor * down,
        const ggml_tensor * weights, int ith, int nth, void *) {
    constexpr int width = 2048;
    constexpr int tile = 64;
    constexpr int blocks = width / tile;
    const int64_t total = blocks * down->ne[2];
    const int64_t begin = total * ith / nth;
    const int64_t end = total * (ith + 1) / nth;
    for (int64_t block = begin; block < end; ++block) {
        const int64_t token = block / blocks;
        const int64_t off = block % blocks * tile;
        const float * expert = (const float *) down->data + token * width * 8 + off;
        const float * w = (const float *) weights->data + token * 8;
        float * out = (float *) dst->data + block * tile;
#if defined(_OPENMP)
#pragma omp simd
#endif
        for (int i = 0; i < tile; ++i) {
            float acc = expert[i] * w[0];
            acc += expert[i + width * 1] * w[1];
            acc += expert[i + width * 2] * w[2];
            acc += expert[i + width * 3] * w[3];
            acc += expert[i + width * 4] * w[4];
            acc += expert[i + width * 5] * w[5];
            acc += expert[i + width * 6] * w[6];
            acc += expert[i + width * 7] * w[7];
            out[i] = acc;
        }
    }
}

static bool minicpm_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t p = (uintptr_t) a->data;
    const uintptr_t q = (uintptr_t) b->data;
    return p >= q ? p - q >= ggml_nbytes(b) : q - p >= ggml_nbytes(a);
}

static bool minicpm_can_fuse(const ggml_cgraph & g) {
    ggml_tensor * down = g.nodes[3];
    ggml_tensor * mul  = g.nodes[4];
    ggml_tensor * w    = mul->src[1];
    ggml_tensor * out  = g.nodes[19];
    // The original graph allocator may reuse a dead input for out. Do not
    // shorten the graph if an overlapping write could race a worker's read.
    if (!w || mul->op != GGML_OP_MUL || mul->src[0] != down ||
            down->ne[0] != 2048 || down->ne[1] != 8 || down->ne[3] != 1 ||
            w->ne[0] != 1 || w->ne[1] != 8 || w->ne[2] != down->ne[2] || w->ne[3] != 1 ||
            out->ne[0] != 2048 || out->ne[1] != down->ne[2] || out->ne[2] != 1 || out->ne[3] != 1 ||
            down->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || !g.use_counts ||
            !ggml_are_same_layout(down, mul) || !ggml_is_contiguous(down) ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(out) ||
            !minicpm_disjoint(out, w) || !minicpm_disjoint(out, down)) {
        return false;
    }
    for (int i = 4; i <= 19; ++i) {
        ggml_tensor * t = g.nodes[i];
        if (t->type != GGML_TYPE_F32 || (i != 19 &&
                ((t->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                 ggml_node_get_use_count(&g, i) != (i == 4 ? 8 : 1)))) {
            return false;
        }
        if (i >= 5 && i <= 12 && (t->op != GGML_OP_VIEW || t->view_src != mul ||
                t->view_offs != (i-5)*mul->nb[1] || t->nb[1] != mul->nb[2])) {
            return false;
        }
        if (i >= 13 && (t->op != GGML_OP_ADD || t->src[0] != g.nodes[i == 13 ? 5 : i-1] ||
                t->src[1] != g.nodes[i-7])) {
            return false;
        }
    }
    return true;
}

#ifndef MINICPM_KERNEL_ONLY
// The CPU backend is synchronous and joins its workers before returning.
// Pass it a private graph view while preserving the allocator's original
// graph and all tensor addresses. No graph observer runs on this path.
static enum ggml_status minicpm_compute(ggml_backend_t backend, ggml_backend_sched_split * split) {
    static const bool enabled = minicpm_enabled("GGML_MINICPM_FUSE") &&
                                minicpm_enabled("GGML_MINICPM_REDUCE")
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
                                && __builtin_cpu_supports("avx512f")
#else
                                && false
#endif
                                ;
    ggml_cgraph & g = split->graph;
    if (!enabled || g.n_nodes != 20 || !minicpm_cpu(backend) || !minicpm_expert_split(split)) {
        return ggml_backend_graph_compute_async(backend, &g);
    }
    const bool fuse = minicpm_can_fuse(g);
    if (minicpm_trace()) {
        static thread_local int reports = 0;
        if (reports++ < 4) {
            fprintf(stderr, "[glue] weighted top8 tokens=%lld CPU fused=%d\n",
                    (long long) g.nodes[3]->ne[2], (int) fuse);
        }
    }
    if (!fuse) {
        return ggml_backend_graph_compute_async(backend, &g);
    }
    ggml_tensor reduced = *g.nodes[19];
    reduced.op = GGML_OP_MAP_CUSTOM2;
    reduced.src[0] = g.nodes[3];
    reduced.src[1] = g.nodes[4]->src[1];
    const ggml_map_custom2_op_params params = { minicpm_reduce_kernel, GGML_N_TASKS_MAX, nullptr };
    ggml_set_op_params(&reduced, &params, sizeof(params));
    ggml_tensor * nodes[] = { g.nodes[0], g.nodes[1], g.nodes[2], g.nodes[3], &reduced };
    ggml_cgraph local = g;
    local.nodes = nodes;
    local.n_nodes = 5;
    return ggml_backend_graph_compute_async(backend, &local);
}
#endif
