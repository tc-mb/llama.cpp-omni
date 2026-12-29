#include "../vision-window.h"
#include "../vision-attention.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
void fill_input(ggml_tensor * tensor, uint32_t & seed, bool special = false) {
    std::vector<float> values(ggml_nelements(tensor));
    for (size_t i = 0; i < values.size(); ++i) {
        seed = 1664525u*seed + 1013904223u;
        values[i] = float(int(seed >> 8) - (1 << 23))/float(1 << 21);
        if (special && i % 127 == 0) {
            constexpr uint32_t bits[] = {0, 0x80000000u, 1, 0x80000001u, 0x7f800000u, 0xffc12345u};
            std::memcpy(&values[i], &bits[(i/127) % 6], sizeof(float));
        }
    }
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

void compare_outputs(ggml_backend_t backend, ggml_cgraph * graph, ggml_tensor * ref, ggml_tensor * actual) {
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("Attention computation failed");
    }
    if (!ggml_are_same_shape(ref, actual)) { throw std::runtime_error("Attention shape mismatch"); }
    std::vector<uint32_t> a(ggml_nelements(ref)), b(a.size());
    ggml_backend_tensor_get(ref, a.data(), 0, ggml_nbytes(ref));
    ggml_backend_tensor_get(actual, b.data(), 0, ggml_nbytes(actual));
    if (a != b) { throw std::runtime_error("Attention partition changed an output word"); }
}

void check(ggml_backend_t backend, int tokens, int width, int heads) {
    const int span = omni::vision_window::mask_span(tokens, width, 1);
    ggml_context_ptr ctx(ggml_init({4 << 20, nullptr, true}));
    auto * graph = ggml_new_graph(ctx.get());
    auto input = [&] { return ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, heads, tokens); };
    auto * q = input(), * k = input(), * v = input();
    auto make_mask = [&](int n) { return ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n); };
    auto * dense = make_mask(tokens), * blocked = make_mask(span);
    auto attention = [&](ggml_tensor * mask) {
        auto group = [&](ggml_tensor * t) { return omni::vision_window::split_heads(ctx.get(), t, mask->ne[0]); };
        auto * qh = ggml_permute(ctx.get(), group(q), 0, 2, 1, 3);
        auto * kh = ggml_permute(ctx.get(), group(k), 0, 2, 1, 3);
        auto * vh = ggml_cont(ctx.get(), ggml_permute(ctx.get(), group(v), 1, 2, 0, 3));
        auto * scores = ggml_mul_mat(ctx.get(), kh, qh);
        auto * probs = ggml_soft_max_ext(ctx.get(), scores, mask, 1.f/std::sqrt(float(width)), 0);
        auto * context = ggml_permute(ctx.get(), ggml_mul_mat(ctx.get(), vh, probs), 0, 2, 1, 3);
        return ggml_cont_2d(ctx.get(), context, width*heads, tokens);
    };
    auto * ref = attention(dense), * actual = attention(blocked);
    ggml_set_output(ref); ggml_build_forward_expand(graph, ref);
    ggml_set_output(actual); ggml_build_forward_expand(graph, actual);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) { throw std::runtime_error("Could not allocate attention graph"); }
    uint32_t seed = 177;
    for (auto * t : {q, k, v}) { fill_input(t, seed); }
    for (auto * t : {dense, blocked}) {
        std::vector<float> x(ggml_nelements(t), std::numeric_limits<float>::lowest());
        for (int row = 0; row < t->ne[1]; ++row) {
            for (int col = 0; col < 4; ++col) { x[row*t->ne[0] + (row/4)*4 + col] = 0; }
        }
        ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t));
    }
    compare_outputs(backend, graph, ref, actual);
}
void check_head_groups(ggml_backend_t backend, int tokens, int width, int heads, int group, bool special_values) {
    ggml_context_ptr ctx(ggml_init({4 << 20, nullptr, true}));
    auto * graph = ggml_new_graph(ctx.get());
    auto input = [&] { return ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, heads, tokens); };
    auto * qi = input(), * ki = input(), * vi = input();
    auto * q = ggml_permute(ctx.get(), qi, 0, 2, 1, 3);
    auto * k = ggml_permute(ctx.get(), ki, 0, 2, 1, 3);
    auto * v = ggml_cont(ctx.get(), ggml_permute(ctx.get(), vi, 1, 2, 0, 3));
    const float scale = 1.f/std::sqrt(float(width));
    auto * scores = ggml_mul_mat(ctx.get(), k, q);
    auto * probs = ggml_soft_max_ext(ctx.get(), scores, nullptr, scale, 0.0f);
    auto * dense = ggml_permute(ctx.get(), ggml_mul_mat(ctx.get(), v, probs), 0, 2, 1, 3);
    auto * ref = ggml_cont_2d(ctx.get(), dense, width*heads, tokens);
    auto * actual = omni::vision_attention::grouped_context(ctx.get(), q, k, v, scale, group);
    ggml_set_output(ref);
    ggml_build_forward_expand(graph, ref);
    const int first = ggml_graph_n_nodes(graph);
    ggml_set_output(actual);
    ggml_build_forward_expand(graph, actual);
    int groups = 0;
    for (int i = first; i < ggml_graph_n_nodes(graph); ++i) {
        auto * op = ggml_graph_node(graph, i);
        if (op->op == GGML_OP_SOFT_MAX) {
            if (op->ne[0] != tokens || op->ne[1] != tokens || op->ne[2] > group) {
                throw std::runtime_error("Invalid attention score block");
            }
            ++groups;
        }
    }
    if (groups != (heads + group - 1)/group) { throw std::runtime_error("Missing attention head group"); }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) { throw std::runtime_error("Could not allocate grouped attention graph"); }
    uint32_t seed = 142;
    for (auto * t : {qi, ki, vi}) { fill_input(t, seed, special_values && t == vi); }
    compare_outputs(backend, graph, ref, actual);
}

}
int main(int argc, char ** argv) {
    if (omni::vision_window::mask_span(1056,72,1) != 96 ||
        omni::vision_window::mask_span(128,72,1) != 64 ||
        omni::vision_window::mask_span(144,72,1) != 144 ||
        omni::vision_window::mask_span(192,32,1) != 192 ||
        omni::vision_window::mask_span(192,72,2) != 192) {
        throw std::runtime_error("Unexpected merger block geometry");
    }
    ggml_backend_load_all();
    auto type = argc == 2 && std::strcmp(argv[1],"gpu")==0 ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU;
    auto backend = ggml_backend_init_by_type(type,nullptr);
    if (!backend) { return 2; }
    for (int tokens : {32, 96, 128, 144, 192, 288, 1056}) {
        for (int width : {32, 64, 72}) { check(backend,tokens,width,2); }
    }
    if (omni::vision_attention::heads_per_group(264, 16) != 16 ||
        omni::vision_attention::heads_per_group(1056, 16) != 2 ||
        omni::vision_attention::heads_per_group(1600, 16) != 1) {
        throw std::runtime_error("Unexpected attention group size");
    }
    for (int tokens : {64, 97, 264, 1056}) {
        for (bool special : {false, true}) { check_head_groups(backend, tokens, 72, 5, 2, special); }
    }
    check_head_groups(backend, 128, 64, 3, 1, true);
    ggml_backend_free(backend);
    std::puts("Dense, windowed and head-grouped vision attention matched");
}
