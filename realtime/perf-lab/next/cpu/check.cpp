// CPU-only scheduler test. Use the same compiled translation unit and GGML
// hash, layout, buffer and copy APIs as the server. Replace device callbacks.
#include "ggml-backend.cpp"

static int opened = 0;
static char lab_flag;
extern "C" FILE * __real_fopen(const char *, const char *);
extern "C" FILE * __wrap_fopen(const char *, const char *);
extern "C" FILE * __wrap_fopen(const char * path, const char * mode) {
    if (strcmp(path, "/tmp/rt5live/cpu")) {
        return __real_fopen(path, mode);
    }
    ++opened;
    return lab_flag ? fmemopen(&lab_flag, 1, "r") : nullptr;
}

struct pending_copy {
    void * dst;
    const void * src;
    size_t size;
};
static std::vector<pending_copy> queue;
static int fences = 0;
static int uploads = 0;

int main(int argc, char ** argv) {
    assert(argc == 2);
    const bool lab = !strcmp(argv[1], "lab");
    for (char flag : {'1', '0', 'x', '\0', '1'}) {
        lab_flag = flag;
        const int before = opened;
        const bool expected = lab ? flag == '1' : !strcmp(argv[1], "1");
        assert(minicpm_group_enabled() == expected);
        assert(opened - before == int(lab));
    }
    struct ggml_backend_buffer_type host_type = {}, device_type = {};
    struct ggml_backend_buffer host = {}, device = {}, weight = {};
    host_type.iface.is_host = [](ggml_backend_buffer_type_t) { return true; };
    host.buft = &host_type;
    weight = host;
    weight.usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    device.buft = &device_type;
    struct ggml_backend_device fake_device = {};
    fake_device.context = &device_type;
    fake_device.iface.get_buffer_type = [](ggml_backend_dev_t d) {
        return (ggml_backend_buffer_type_t) d->context;
    };
    struct ggml_backend cpu = {}, gpu = {};
    cpu.iface.get_name = [](ggml_backend_t) { return "CPU"; };
    gpu.iface.get_name = [](ggml_backend_t) { return "CUDA0"; };
    gpu.device = &fake_device;
    gpu.iface.set_tensor_async = [](ggml_backend_t, ggml_tensor * dst,
            const void * src, size_t offset, size_t size) {
        assert(!offset);
        ++uploads;
        queue.push_back({dst->data, src, size});
    };
    gpu.iface.synchronize = [](ggml_backend_t) {
        ++fences;
        for (auto & work : queue) {
            memcpy(work.dst, work.src, work.size);
        }
        queue.clear();
    };
    struct ggml_backend_sched store = {};
    ggml_backend_sched_t sched = &store;
    ggml_backend_sched_split splits[34] = {};
    sched->n_backends = 2;
    sched->backends[0] = &gpu;
    sched->backends[1] = &cpu;
    sched->n_copies = 1;
    sched->n_splits = 34;
    sched->splits = splits;
    sched->hash_set = ggml_hash_set_new(16);
    ggml_hash_set_reset(&sched->hash_set);
    std::vector<int> ids(sched->hash_set.size, -1);
    std::vector<ggml_tensor *> copies(sched->hash_set.size * 2, nullptr);
    sched->hv_tensor_backend_ids = ids.data();
    sched->hv_tensor_copies = copies.data();

    ggml_tensor expert = {};
    expert.op = GGML_OP_MUL_MAT_ID;
    expert.ne[0] = 2048;
    expert.ne[1] = 8;
    ggml_tensor * nodes[20] = {&expert, &expert, nullptr, &expert};
    auto & group = splits[1];
    group.backend_id = 0;
    splits[2].backend_id = 1;
    splits[2].graph.nodes = nodes;
    splits[2].graph.n_nodes = 20;
    ggml_tensor input[5] = {}, output[5] = {};
    uint32_t values[] = {11, 22, 33, 44, 55};
    uint32_t dest[5] = {};
    for (int i = 0; i < 5; ++i) {
        auto & t = input[i];
        t.flags = i ? GGML_TENSOR_FLAG_INPUT : 0;
        t.type = i ? GGML_TYPE_I32 : GGML_TYPE_F32;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            t.ne[d] = 1;
            t.nb[d] = sizeof(uint32_t);
        }
        t.data = values + i;
        t.buffer = &host;
        auto & c = output[i];
        c = t;
        c.data = dest + i;
        c.buffer = &device;
        group.inputs[i] = &t;
        tensor_backend_id(&t) = 1;
        tensor_copy(&t, 0, 0) = &c;
    }
    minicpm_transfer_guard guard;
    for (int n : {2, 3, 5}) {
        group.n_inputs = n;
        uploads = fences = 0;
        memset(dest, 0, sizeof(dest));
        assert(minicpm_group_upload(sched, 1, guard));
        assert(uploads == n && fences == 1 && queue.empty());
        for (int i = 0; i < 5; ++i) {
            assert(dest[i] == (i < n ? values[i] : 0u));
        }
    }
    uploads = fences = 0;
    auto reject = [&]() {
        assert(!minicpm_group_upload(sched, 1, guard));
        assert(uploads == 0 && fences == 0 && queue.empty());
    };
    input[4].buffer = &weight;
    reject();
    input[4].buffer = &host;
    output[4].nb[1] += 1;
    reject();
    output[4].nb[1] -= 1;
    tensor_backend_id(&input[4]) = 0;
    reject();
    tensor_backend_id(&input[4]) = 1;
    sched->n_copies = 2;
    reject();
    sched->n_copies = 1;
    guard.pending = &gpu;
    reject();
    guard.pending = nullptr;
    sched->callback_eval = [](ggml_tensor *, bool, void *) { return true; };
    reject();
    sched->callback_eval = nullptr;
#ifdef MINICPM_GROUP_EMPTY_STATE
    input[4].ne[0] = output[4].ne[0] = 0;
    reject(); // empty tensor without a matching input view
    input[4].view_src = &input[3];
    output[4].data = nullptr;
    assert(minicpm_group_upload(sched, 1, guard));
    assert(uploads == 4 && fences == 1 && queue.empty());
    uploads = fences = 0;
    printf("PASS zero-length state exemption and unrelated empty tensor fallback\n");
#endif
    splits[2].graph.n_nodes = 1;
    reject();
    ggml_hash_set_free(&sched->hash_set);
    printf("PASS mode=%s file_reads=%d groups=2,3,5 fallbacks=7\n", argv[1], opened);
}
