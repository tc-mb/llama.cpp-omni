#include "ggml-backend.h"

#include <cstring>

int main() {
    ggml_backend_load_all();
    auto * ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    GGML_ASSERT(ctx);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 32);
    auto expert_op = [&](ggml_type type, int k) {
        auto * w = ggml_new_tensor_3d(ctx, type, k, 64, 2);
        // Three equally sized families interleaved per expert, as in an LES carrier.
        w->nb[2] *= 3;
        w->nb[3] *= 3;
        return ggml_mul_mat_id(ctx, w, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, 32), ids);
    };
    auto * padded = expert_op(GGML_TYPE_Q4_K, 768);
    auto * aligned = expert_op(GGML_TYPE_Q4_K, 512);
    auto * no_dot = expert_op(GGML_TYPE_Q8_1, 512);
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            GGML_ASSERT(ggml_backend_dev_supports_op(dev, padded));
            GGML_ASSERT(!ggml_backend_dev_supports_op(dev, no_dot));
        } else if (std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0) {
            GGML_ASSERT(!ggml_backend_dev_supports_op(dev, padded));
            GGML_ASSERT(ggml_backend_dev_supports_op(dev, aligned));
        }
    }
    ggml_free(ctx);
}
