// MiniCPM-o pruned 2048 x 512, top-8. No CUDA headers or ABI changes.
static bool minicpm_enabled(const char * name) {
    const char * value = getenv(name);
    return value && strcmp(value, "1") == 0;
}

static bool minicpm_trace() {
    static const bool trace = minicpm_enabled("GGML_MINICPM_GLUE_TRACE");
    return trace;
}

static bool minicpm_cpu(ggml_backend_t backend) {
    return strcmp(ggml_backend_name(backend), "CPU") == 0;
}

static bool minicpm_cuda(ggml_backend_t backend) {
    return backend && strncmp(ggml_backend_name(backend), "CUDA", 4) == 0;
}

// Move the existing weighted top-8 reduction to the backend holding down.
// Validate all 16 nodes before changing any assignments. This runs before
// the allocator and split generation, including on the reserve graph.
static void minicpm_place_reduce(ggml_backend_sched_t sched, ggml_cgraph * graph) {
    static const bool enabled = minicpm_enabled("GGML_MINICPM_REDUCE");
    if (!enabled || sched->n_copies != 1) {
        return;
    }
    int matched = 0;
    for (int i = 1; i + 15 < graph->n_nodes; ++i) {
        ggml_tensor ** tail = graph->nodes + i;
        ggml_tensor * mul = tail[0];
        if (mul->op != GGML_OP_MUL || mul->src[0] != tail[-1] ||
                mul->type != GGML_TYPE_F32 || mul->ne[0] != 2048 ||
                mul->ne[1] != 8 || mul->ne[3] != 1) {
            continue;
        }
        ggml_tensor * down = mul->src[0];
        ggml_tensor * w = mul->src[1];
        int cpu = tensor_backend_id(down);
        int gpu = tensor_backend_id(mul);
        if (down->op != GGML_OP_MUL_MAT_ID || down->type != GGML_TYPE_F32 ||
                !ggml_are_same_layout(down, mul) || !ggml_is_contiguous(down) ||
                !w || w->type != GGML_TYPE_F32 || w->ne[0] != 1 || w->ne[1] != 8 ||
                w->ne[2] != mul->ne[2] || w->ne[3] != 1 ||
                cpu < 0 || gpu < 0 || !minicpm_cpu(sched->backends[cpu]) ||
                !minicpm_cuda(sched->backends[gpu]) || tensor_backend_id(w) != gpu) {
            continue;
        }
        bool valid = true;
        for (int j = 0; j < 16 && valid; ++j) {
            ggml_tensor * t = tail[j];
            valid = t->buffer == nullptr && !t->data && t->type == GGML_TYPE_F32 &&
                    tensor_backend_id(t) == gpu && !(t->flags & GGML_TENSOR_FLAG_INPUT);
            if (j >= 1 && j <= 8) {
                valid &= t->op == GGML_OP_VIEW && t->view_src == mul &&
                         t->view_offs == (j-1)*mul->nb[1];
            } else {
                valid &= ggml_backend_supports_op(sched->backends[cpu], t);
                if (j > 8) {
                    valid &= t->op == GGML_OP_ADD && t->src[1] == tail[j-7] &&
                             t->src[0] == tail[j == 9 ? 1 : j-1];
                }
            }
        }
        if (valid) {
            for (int j = 0; j < 16; ++j) {
                tensor_backend_id(tail[j]) = cpu;
            }
            ++matched;
            i += 15;
        }
    }
    static thread_local int reports = 0;
    if (minicpm_trace() && graph->n_nodes > 500 && reports++ < 6) {
        fprintf(stderr, "[glue] graph=%d CPU weighted reductions=%d\n", graph->n_nodes, matched);
    }
}

// CPU graph execution is synchronous. A single outstanding upload can
// borrow its result until the next download on the very same CUDA stream.
// Always drain on a fallback, error, backend change or graph exit.
struct minicpm_transfer_guard {
    ggml_backend_t pending = nullptr;

    void wait_unless(bool keep) {
        if (pending && !keep) {
            ggml_backend_synchronize(pending);
            pending = nullptr;
        }
    }
    ~minicpm_transfer_guard() { wait_unless(false); }
};

static bool minicpm_expert_split(const ggml_backend_sched_split * split) {
    const ggml_cgraph & g = split->graph;
    return (g.n_nodes == 4 || g.n_nodes == 20) &&
           g.nodes[0]->op == GGML_OP_MUL_MAT_ID &&
           g.nodes[1]->op == GGML_OP_MUL_MAT_ID &&
           g.nodes[3]->op == GGML_OP_MUL_MAT_ID &&
           g.nodes[3]->ne[0] == 2048 && g.nodes[3]->ne[1] == 8;
}

static ggml_backend_buffer_t minicpm_buffer(ggml_tensor * tensor) {
    return tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
}

static bool minicpm_transfer(ggml_backend_sched_t sched, int idx, minicpm_transfer_guard & guard) {
    static const bool enabled = minicpm_enabled("GGML_MINICPM_ASYNC");
    if (!enabled || idx == 0 || sched->n_copies != 1 || sched->callback_eval) {
        return false;
    }
    ggml_backend_sched_split * split = sched->splits + idx;
    int dst_id = split->backend_id;
    int src_id = split[-1].backend_id;
    ggml_backend_t dst = sched->backends[dst_id];
    ggml_backend_t src = sched->backends[src_id];
    if (sched->events[dst_id][0] || sched->events[src_id][0]) {
        return false;
    }
    const bool download = minicpm_cpu(dst) && minicpm_cuda(src) &&
            src->iface.get_tensor_async && minicpm_expert_split(split) &&
            (split->n_inputs == 2 || split->n_inputs == 3);
    const bool upload = minicpm_cpu(src) && minicpm_cuda(dst) &&
            dst->iface.set_tensor_async && minicpm_expert_split(&split[-1]) &&
            split->n_inputs == 1 && split->inputs[0] == split[-1].graph.nodes[split[-1].graph.n_nodes-1];
    if (!download && !upload) {
        return false;
    }
    ggml_backend_t gpu = download ? src : dst;
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(gpu);
    ggml_tensor * copies[3] = {};
    size_t total = 0;
    for (int j = 0; j < split->n_inputs; ++j) {
        ggml_tensor * t = split->inputs[j];
        ggml_tensor * c = tensor_copy(t, dst_id, sched->cur_copy);
        if (!c || !t->data || !c->data || (t->flags & GGML_TENSOR_FLAG_INPUT) ||
                tensor_backend_id(t) != src_id || !ggml_are_same_layout(t, c) ||
                (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32)) {
            return false;
        }
        ggml_backend_buffer_t host = minicpm_buffer(download ? c : t);
        ggml_backend_buffer_t device = minicpm_buffer(download ? t : c);
        if (!host || !device || !ggml_backend_buffer_is_host(host) ||
                device->buft != buft || host->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                device->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
        copies[j] = c;
        total += ggml_nbytes(t);
    }
    guard.wait_unless(download && guard.pending == gpu);
    if (download) {
        for (int j = 0; j < split->n_inputs; ++j) {
            ggml_tensor * t = split->inputs[j];
            ggml_backend_tensor_get_async(gpu, t, copies[j]->data, 0, ggml_nbytes(t));
        }
        ggml_backend_synchronize(gpu);
        guard.pending = nullptr;
    } else {
        ggml_backend_tensor_set_async(gpu, copies[0], split->inputs[0]->data, 0, total);
        guard.pending = gpu;
    }
    if (minicpm_trace() && idx <= 4) {
        static thread_local int reports = 0;
        if (reports++ < 12) {
            fprintf(stderr, "[glue] %s %d inputs, %zu bytes\n", download ? "D2H" : "H2D", split->n_inputs, total);
        }
    }
    return true;
}
