// Opt-in multi-input H2D path for the MiniCPM split graph. No file access
// in the release modes. The lab switch is sampled once per graph, never
// in the per-layer copy loop.
static bool minicpm_group_enabled() {
    static const int mode = []() {
        const char * value = getenv("GGML_MINICPM_GROUP_UPLOAD");
        if (value && !strcmp(value, "lab")) {
            return 2;
        }
        return value && !strcmp(value, "1") ? 1 : 0;
    }();
    if (mode != 2) {
        return mode == 1;
    }
    FILE * f = fopen("/tmp/rt5live/cpu", "rb");
    if (!f) {
        return false;
    }
    const int flag = fgetc(f);
    fclose(f);
    return flag == '1';
}

static bool minicpm_group_upload(ggml_backend_sched_t sched, int idx, const minicpm_transfer_guard & guard) {
    const ggml_backend_sched_split * split = sched->splits + idx;
    if (guard.pending || split->n_inputs < 2 || split->n_inputs > 12 ||
            sched->n_copies != 1 || sched->callback_eval || sched->n_splits < 30) {
        return false;
    }
    // Only enter the multi-input path immediately before or after a
    // recognised expert batch. This excludes the vision and audio encoders.
    if (!(idx > 0 && minicpm_expert_split(split - 1)) &&
            !(idx + 1 < sched->n_splits && minicpm_expert_split(split + 1))) {
        return false;
    }
    const int dst_id = split->backend_id;
    ggml_backend_t dst = sched->backends[dst_id];
    if (!minicpm_cuda(dst) || !dst->iface.set_tensor_async || !dst->iface.synchronize ||
            sched->events[dst_id][0]) {
        return false;
    }
    const int src_id = tensor_backend_id(split->inputs[0]);
    if (src_id < 0 || src_id >= sched->n_backends || sched->events[src_id][0]) {
        return false;
    }
    ggml_backend_t src = sched->backends[src_id];
    if (!minicpm_cpu(src) || src->iface.synchronize) {
        return false; // Only the synchronous CPU producer can safely omit its fence.
    }
    const ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(dst);
    ggml_tensor * copies[12];
    size_t total = 0;
    for (int j = 0; j < split->n_inputs; ++j) {
        ggml_tensor * t = split->inputs[j];
        ggml_tensor * c = tensor_copy(t, dst_id, sched->cur_copy);
#ifdef MINICPM_GROUP_EMPTY_STATE
        // Single-sequence recurrent models may request zero extra state rows.
        // The regular set_tensor() is a no-op for this empty I32 view. Never
        // enqueue a zero-size transfer using a possibly unallocated pointer.
        if (idx == 1 && c && t->type == GGML_TYPE_I32 && t->ne[0] == 0 &&
                t->view_src && t->view_src->type == GGML_TYPE_I32 &&
                (t->view_src->flags & GGML_TENSOR_FLAG_INPUT) &&
                tensor_backend_id(t) == src_id && ggml_are_same_layout(t, c) &&
                !ggml_nbytes(t) && !ggml_nbytes(c)) {
            copies[j] = nullptr;
            continue;
        }
#endif
        if (!c || !t->data || !c->data || tensor_backend_id(t) != src_id ||
                !ggml_are_same_layout(t, c) ||
                (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 &&
                 t->type != GGML_TYPE_I32 && t->type != GGML_TYPE_I64)) {
            return false;
        }
        ggml_backend_buffer_t host = minicpm_buffer(t);
        ggml_backend_buffer_t device = minicpm_buffer(c);
        if (!host || !device || !ggml_backend_buffer_is_host(host) || device->buft != buft ||
                host->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                device->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
        const size_t size = ggml_nbytes(t);
        if (!size || size > (16u << 20) - total) {
            return false;
        }
        total += size;
        copies[j] = c;
    }
    // Preflight every tensor before enqueueing. The same CUDA stream that
    // consumed the destination previously now overwrites it in order. Wait
    // once for all sources (including caller-owned INPUTs) before returning.
    for (int j = 0; j < split->n_inputs; ++j) {
#ifdef MINICPM_GROUP_EMPTY_STATE
        if (!copies[j]) {
            continue;
        }
#endif
        ggml_tensor * t = split->inputs[j];
        ggml_backend_tensor_set_async(dst, copies[j], t->data, 0, ggml_nbytes(t));
    }
    ggml_backend_synchronize(dst);
    static const bool trace = minicpm_enabled("GGML_MINICPM_GROUP_TRACE");
    if (trace) {
        static thread_local int reports = 0;
        if (reports++ < 24) {
            fprintf(stderr, "[group] H2D split=%d/%d inputs=%d bytes=%zu sync=1\n",
                    idx, sched->n_splits, split->n_inputs, total);
        }
    }
    return true;
}
