#include "causal-vocoder.h"
#include "token2wav-impl.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>

namespace omni {
namespace vocoder {
namespace {
using namespace hifigan2;

std::vector<float> mel_slice(const std::vector<float> & mel, int64_t start, int64_t end) {
    const int64_t frames = static_cast<int64_t>(mel.size()) / 80;
    std::vector<float> result(80 * (end - start));
    for (int c = 0; c < 80; ++c) {
        std::copy_n(mel.data() + c * frames + start, end - start, result.data() + c * (end - start));
    }
    return result;
}

ggml_tensor * time_view(ggml_context * ctx, ggml_tensor * x, int64_t start, int64_t frames) {
    return ggml_view_3d(ctx, x, frames, x->ne[1], x->ne[2], x->nb[1], x->nb[2], start * x->nb[0]);
}

ggml_tensor * time_suffix(ggml_context * ctx, ggml_tensor * x, int64_t start) {
    return start ? time_view(ctx, x, start, x->ne[0] - start) : x;
}

ggml_tensor * time_zeros(ggml_context * ctx, ggml_tensor * x, int64_t frames) {
    auto * one = ggml_cont(ctx, time_view(ctx, x, 0, 1));
    auto * zero = ggml_scale(ctx, one, 0.0f);
    auto * shape = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, x->ne[1], x->ne[2]);
    return ggml_repeat(ctx, zero, shape);
}

ggml_tensor * pad_time(ggml_context * ctx, ggml_tensor * x, int64_t left, int64_t right) {
    if (left > 0) {
        x = ggml_concat(ctx, time_zeros(ctx, x, left), x, 0);
    }
    if (right > 0) {
        x = ggml_concat(ctx, x, time_zeros(ctx, x, right), 0);
    }
    return ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
}

ggml_tensor * constant_like(ggml_context * ctx, ggml_tensor * x, float value) {
    const float step = value != 0.0f ? std::fabs(value) : 1.0f;
    auto * one = ggml_arange(ctx, value, value + step, step);
    return ggml_repeat(ctx, one, x);
}

ggml_tensor * scale_bias(ggml_context * ctx, ggml_tensor * x, float scale, float bias) {
    auto * y = ggml_scale(ctx, x, scale);
    if (bias == 0.0f) {
        return y;
    }
    return ggml_add(ctx, y, constant_like(ctx, x, bias));
}

ggml_tensor * upsample_time_nearest(ggml_context * ctx, ggml_tensor * x, int64_t rate) {
    const int64_t frames = x->ne[0];
    auto * single = ggml_reshape_4d(ctx, x, 1, frames, x->ne[1], x->ne[2]);
    auto * shape = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, rate, frames, x->ne[1], x->ne[2]);
    auto * repeated = ggml_repeat(ctx, single, shape);
    return ggml_reshape_3d(ctx, repeated, rate * frames, x->ne[1], x->ne[2]);
}

ggml_tensor * conv(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, int stride, int dilation,
                   int left, int right) {
    x = pad_time(ctx, x, left, right);
    ggml_tensor * columns = ggml_im2col(ctx, w, x, stride, 0, 0, 0, dilation, 0, false, GGML_TYPE_F32);
    columns = ggml_reshape_2d(ctx, columns, columns->ne[0], columns->ne[1]);
    ggml_tensor * weights = ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1], w->ne[2]);
    ggml_tensor * y = ggml_mul_mat(ctx, columns, weights);
    ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    y = ggml_reshape_3d(ctx, y, y->ne[0], w->ne[2], 1);
    return ggml_add(ctx, y, ggml_reshape_3d(ctx, b, 1, b->ne[0], 1));
}

} // namespace

// Read-only part of causal_hift.gguf: weight tensors (on the loading backend),
// STFT/ISTFT constants, harmonics and activation parameters. Loaded once and
// borrowed through shared_ptr by multiple CausalHiFTModel instances, each of
// which creates its own compute backend; backends on the same device can read
// these buffers directly.
struct CausalHiFTWeights {
    std::string path;
    ggml_backend_t backend = nullptr;
    hg2_gguf_model_loader weights;
    ggml_context * dsp_ctx = nullptr;
    ggml_backend_buffer_t dsp_buffer = nullptr;
    hg2_stft16_params dsp;
    ggml_tensor * harmonics = nullptr;
    float sine_amp = 0.1f;
    float noise_std = 0.003f;
    float voiced_threshold = 10.0f;
    float slope = 0.1f;
    float audio_limit = 0.99f;

    ~CausalHiFTWeights() {
        if (dsp_buffer) {
            ggml_backend_buffer_free(dsp_buffer);
        }
        if (dsp_ctx) {
            ggml_free(dsp_ctx);
        }
        weights.hg_gguf_model_loader_reset();
        if (backend) {
            ggml_backend_free(backend);
        }
    }
};

namespace {

// cpu, auto, gpu[:N] or a named backend; returns nullptr on failure.
ggml_backend_t causal_hift_init_backend(const std::string & device, int threads) {
    ggml_backend_t backend = omni_init_t2w_backend(device);
    if (backend && ggml_backend_is_cpu(backend)) {
        ggml_backend_cpu_set_n_threads(backend, std::max(1, threads));
    }
    return backend;
}

} // namespace

struct CausalHiFTModel::Impl {
    struct Graph {
        ggml_context * ctx = nullptr;
        ggml_gallocr_t alloc = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_tensor * mel = nullptr;
        ggml_tensor * source = nullptr;
        ggml_tensor * f0 = nullptr;
        ggml_tensor * noise = nullptr;
        ggml_tensor * phase = nullptr;
        ggml_tensor * pcm = nullptr;
        hg2_stft16_params dsp;
        ~Graph() {
            if (alloc) {
                ggml_gallocr_free(alloc);
            }
            if (ctx) {
                ggml_free(ctx);
            }
        }
    };
    // Shared read-only weights; this object only owns the compute backend and
    // graphs. The fields below are constants copied from w (DSP tensor pointers,
    // activation parameters) read directly when building graphs.
    std::shared_ptr<CausalHiFTWeights> w;
    ggml_backend_t backend = nullptr;
    hg2_stft16_params dsp;
    ggml_tensor * harmonics = nullptr;
    float sine_amp = 0.1f;
    float noise_std = 0.003f;
    float voiced_threshold = 10.0f;
    float slope = 0.1f;
    float audio_limit = 0.99f;
    bool graphs_enabled = true;
    std::unique_ptr<Graph> steady;

    ~Impl() {
        if (backend) {
            ggml_backend_synchronize(backend);
        }
        steady.reset();
        if (backend) {
            ggml_backend_free(backend);
        }
        w.reset();
    }
    ggml_tensor * tensor(const std::string & name, ggml_type type = GGML_TYPE_F32) {
        auto * value = w->weights.hg_gguf_model_loader_get_tensor(name);
        if (!value || value->type != type) {
            throw std::runtime_error("Missing or invalid causal HiFT tensor: " + name);
        }
        return value;
    }
    ggml_tensor * convolution(ggml_context * ctx, ggml_tensor * x, const std::string & prefix, int stride = 1,
                              int dilation = 1, int left = -1, int right = 0) {
        auto * w = tensor(prefix + ".weight");
        if (left < 0) {
            left = static_cast<int>((w->ne[0] - 1) * dilation);
        }
        return conv(ctx, x, w, tensor(prefix + ".bias"), stride, dilation, left, right);
    }
    static constexpr int residual_pairs = 3;
    static int residual_dilation(int i) { return 2 * i + 1; }

    struct ResidualHistory {
        std::array<int64_t, residual_pairs> first{}, second{};
        int64_t total = 0;
    };
    struct DecoderScale {
        int rate;
        int stride;
        ResidualHistory source{};
        std::array<ResidualHistory, 3> branches{};
        int64_t longest = 0;
        int64_t up_left = 0;
    };
    static constexpr size_t scale_count = 3;
    std::array<DecoderScale, scale_count> scales = {{{8, 15}, {5, 3}, {3, 1}}};
    int64_t post_history = 0;

    ResidualHistory residual_history(const std::string & prefix) {
        ResidualHistory result;
        for (int i = 0; i < residual_pairs; ++i) {
            const auto suffix = std::to_string(i) + ".weight";
            result.first[i] = (tensor(prefix + ".convs1." + suffix)->ne[0] - 1) * residual_dilation(i);
            result.second[i] = tensor(prefix + ".convs2." + suffix)->ne[0] - 1;
            result.total += result.first[i] + result.second[i];
        }
        return result;
    }
    void load_decoder_history() {
        constexpr int hop = hg2_stft16_params::HG2_HOP;
        post_history = (hg2_stft16_params::HG2_N_FFT + hop - 1) / hop + tensor("conv_post.weight")->ne[0] - 1;
        for (size_t i = 0; i < scales.size(); ++i) {
            auto & scale = scales[i];
            const auto stage = std::to_string(i);
            scale.source = residual_history("source_resblocks." + stage);
            // The last upsampler also inserts one left reflection.
            scale.up_left = tensor("ups." + stage + ".weight")->ne[0] - 1 + (i + 1 == scales.size());
            for (size_t j = 0; j < scale.branches.size(); ++j) {
                auto & branch = scale.branches[j];
                branch = residual_history("resblocks." + std::to_string(i * scale.branches.size() + j));
                scale.longest = std::max(scale.longest, branch.total);
            }
        }
    }
    ggml_tensor * residual(ggml_context * ctx, ggml_tensor * x, const std::string & prefix,
                           const ResidualHistory & history, int64_t skip) {
        std::array<int64_t, residual_pairs + 1> start{};
        std::array<int64_t, residual_pairs> middle{};
        // Both sides of each residual addition must begin at the requested output position.
        start.back() = skip;
        for (int i = residual_pairs - 1; i >= 0; --i) {
            middle[i] = std::max<int64_t>(0, start[i + 1] - history.second[i]);
            start[i] = std::max<int64_t>(0, middle[i] - history.first[i]);
        }
        x = time_suffix(ctx, x, start.front());
        for (int i = 0; i < residual_pairs; ++i) {
            auto suffix = std::to_string(i);
            auto * h = hg2_snake::hg_snake_build_graph(ctx, x, tensor(prefix + ".activations1." + suffix + ".alpha"));
            h = convolution(ctx, h, prefix + ".convs1." + suffix, 1, residual_dilation(i),
                            history.first[i] - (middle[i] - start[i]));
            h = hg2_snake::hg_snake_build_graph(ctx, h, tensor(prefix + ".activations2." + suffix + ".alpha"));
            h = convolution(ctx, h, prefix + ".convs2." + suffix, 1, 1, history.second[i] - (start[i + 1] - middle[i]));
            x = ggml_add(ctx, time_suffix(ctx, x, start[i + 1] - start[i]), h);
        }
        return x;
    }
    std::unique_ptr<Graph> make_graph() {
        auto result = std::make_unique<Graph>();
        ggml_init_params params{16 * 1024 * 1024, nullptr, true};
        result->ctx = ggml_init(params);
        if (!result->ctx) {
            return nullptr;
        }
        result->graph = ggml_new_graph_custom(result->ctx, 8192, false);
        return result;
    }
    // shared 非空时图放进调用方的 gallocr（Graph 不拥有它），否则图自带一个。
    bool allocate_graph(Graph & graph, ggml_gallocr_t shared = nullptr) {
        for (int i = 0; i < ggml_graph_n_nodes(graph.graph); ++i) {
            auto * node = ggml_graph_node(graph.graph, i);
            if (node->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_prec(node, GGML_PREC_F32);
            }
        }
        if (shared) {
            return ggml_gallocr_alloc_graph(shared, graph.graph);
        }
        graph.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        return graph.alloc && ggml_gallocr_alloc_graph(graph.alloc, graph.graph);
    }
    bool compute(Graph & graph, bool cacheable) {
        const bool disable_graph = !graphs_enabled || !cacheable;
        if (disable_graph) {
            omni_set_cuda_disable_graph(backend, true);
        }
        const ggml_status status = ggml_backend_graph_compute(backend, graph.graph);
        if (disable_graph) {
            omni_set_cuda_disable_graph(backend, false);
        }
        return status == GGML_STATUS_SUCCESS;
    }
    ggml_tensor * build_f0(ggml_context * ctx, ggml_tensor * mel, bool final, int64_t skip = 0) {
        auto * x = ggml_reshape_3d(ctx, ggml_cont(ctx, mel), mel->ne[0], 80, 1);
        constexpr int layers = 5;
        for (int layer = 0; layer < layers; ++layer) {
            const auto prefix = "f0_predictor.condnet." + std::to_string(layer * 2);
            auto * w = tensor(prefix + ".weight");
            const int64_t left = layer == 0 ? 0 : w->ne[0] - 1;
            // Later layers still need their receptive field before the first requested
            // pitch. All causal layers use the same validated three-tap kernel.
            const int64_t remaining_left = (layers - 1 - layer) * left;
            const int64_t discard = std::clamp<int64_t>(skip - remaining_left, 0, left);
            auto * padded = pad_time(ctx, x, left - discard, layer == 0 && final ? 3 : 0);
            auto * columns = ggml_im2col(ctx, w, padded, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
            const int64_t kernel = columns->ne[0], frames = columns->ne[1];
            auto * expanded = ggml_repeat_4d(ctx, columns, kernel, frames, 512, 1);
            auto * weight = ggml_reshape_4d(ctx, w, kernel, 1, 512, 1);
            x = ggml_reshape_3d(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, expanded, weight)), frames, 512, 1);
            x = ggml_add(ctx, x, ggml_reshape_3d(ctx, tensor(prefix + ".bias"), 1, 512, 1));
            x = ggml_elu(ctx, x);
        }
        auto * channels_time = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, x, x->ne[0], 512)));
        auto * weighted = ggml_mul(ctx, channels_time, tensor("f0_predictor.classifier.weight"));
        auto * f0 = ggml_sum_rows(ctx, weighted);
        f0 = ggml_add(ctx, f0, tensor("f0_predictor.classifier.bias"));
        return ggml_reshape_1d(ctx, ggml_abs(ctx, f0), x->ne[0]);
    }
    struct SourceOut {
        ggml_tensor * source;
        ggml_tensor * phase;
    };
    SourceOut build_source(ggml_context * ctx, ggml_tensor * f0, ggml_tensor * noise, ggml_tensor * phase) {
        const int64_t frames = f0->ne[0];
        auto * frequencies = ggml_mul(ctx, ggml_repeat_4d(ctx, f0, frames, 9, 1, 1), harmonics);
        auto * increments = ggml_scale(ctx, frequencies, 1.0f / 24000.0f);
        increments = ggml_sub(ctx, increments, ggml_floor(ctx, increments));
        auto * cycles = ggml_add(ctx, ggml_scale(ctx, ggml_cumsum(ctx, increments), 480.0f), phase);
        auto * fractions = ggml_sub(ctx, cycles, ggml_floor(ctx, cycles));
        auto * sine = ggml_sin(ctx, ggml_scale(ctx, fractions, 2.0f * static_cast<float>(M_PI)));
        sine = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_transpose(ctx, sine)), 9, 1, frames, 1);
        sine = ggml_reshape_2d(ctx, ggml_repeat_4d(ctx, sine, 9, 480, frames, 1), 9, frames * 480);
        auto * voiced = ggml_step(ctx, scale_bias(ctx, f0, 1.0f, -voiced_threshold));
        voiced = ggml_reshape_4d(ctx, voiced, 1, 1, frames, 1);
        voiced = ggml_reshape_2d(ctx, ggml_repeat_4d(ctx, voiced, 1, 480, frames, 1), 1, frames * 480);
        auto * amplitude = ggml_add(ctx, ggml_scale(ctx, voiced, noise_std),
                                    ggml_scale(ctx, scale_bias(ctx, voiced, -1.0f, 1.0f), sine_amp / 3.0f));
        auto * excitation =
            ggml_add(ctx, ggml_mul(ctx, ggml_scale(ctx, sine, sine_amp), voiced), ggml_mul(ctx, noise, amplitude));
        auto * weighted = ggml_mul(ctx, excitation, tensor("m_source.l_linear.weight"));
        auto * source = ggml_tanh(ctx, ggml_add(ctx, ggml_sum_rows(ctx, weighted), tensor("m_source.l_linear.bias")));
        auto * last_phase = ggml_view_2d(ctx, fractions, 1, 9, fractions->nb[1], (frames - 1) * sizeof(float));
        return {ggml_reshape_1d(ctx, source, frames * 480), last_phase};
    }
    ggml_tensor * build_decoder(Graph & graph, ggml_tensor * mel, ggml_tensor * source, bool final,
                                int64_t skip_samples = 0) {
        auto * ctx = graph.ctx;
        graph.dsp = dsp;
        ggml_tensor * real = nullptr;
        ggml_tensor * imag = nullptr;
        if (!hg2_stft16::hg_stft16_build_graph(ctx, graph.dsp, source, &real, &imag)) {
            return nullptr;
        }
        real = ggml_cont(ctx, ggml_permute(ctx, real, 1, 0, 2, 3));
        imag = ggml_cont(ctx, ggml_permute(ctx, imag, 1, 0, 2, 3));
        if (!final) {
            real = time_view(ctx, real, 0, real->ne[0] - 480);
            imag = time_view(ctx, imag, 0, imag->ne[0] - 480);
        }
        auto * spectrum = ggml_concat(ctx, real, imag, 1);
        struct Start {
            int64_t input = 0, source = 0, output = 0;
        };
        std::array<Start, scale_count> starts{};
        constexpr int hop = hg2_stft16_params::HG2_HOP;
        // Walk backward from the first requested sample. Positions at each scale
        // are in its own time units, before any prefix has been removed.
        int64_t needed = std::max<int64_t>(0, skip_samples / hop - post_history);
        for (int i = int(scales.size()) - 1; i >= 0; --i) {
            const auto & scale = scales[i];
            auto & start = starts[i];
            start.output = needed;
            start.input = std::max<int64_t>(0, needed - scale.longest);
            // The source downsampler pads its left input by stride - 1.
            start.source = std::max<int64_t>(0, start.input - scale.source.total - (scale.stride > 1));
            needed = std::max<int64_t>(0, start.input - scale.up_left) / scale.rate;
        }
        skip_samples -= starts.back().output * hop;
        auto * x = convolution(ctx, time_suffix(ctx, mel, needed), "conv_pre", 1, 1, 0, final ? 4 : 0);
        int64_t previous_start = needed;
        for (size_t i = 0; i < scales.size(); ++i) {
            const auto & scale = scales[i];
            const auto & start = starts[i];
            const auto stage = std::to_string(i);
            x = ggml_leaky_relu(ctx, x, slope, false);
            x = upsample_time_nearest(ctx, x, scale.rate);
            x = convolution(ctx, x, "ups." + stage);
            if (i + 1 == scales.size()) { x = ggml_pad_reflect_1d(ctx, x, 1, 0); }
            auto * source = convolution(ctx, time_suffix(ctx, spectrum, start.source * scale.stride),
                                        "source_downs." + stage, scale.stride, 1, scale.stride - 1);
            source = residual(ctx, source, "source_resblocks." + stage, scale.source, start.input - start.source);
            x = ggml_add(ctx, time_suffix(ctx, x, start.input - previous_start * scale.rate), source);
            ggml_tensor * sum = nullptr;
            for (size_t j = 0; j < scale.branches.size(); ++j) {
                const auto block = std::to_string(i * scale.branches.size() + j);
                auto * h = residual(ctx, x, "resblocks." + block, scale.branches[j], start.output - start.input);
                sum = sum ? ggml_add(ctx, sum, h) : h;
            }
            x = ggml_scale(ctx, sum, 1.0f / scale.branches.size());
            previous_start = start.output;
        }
        x = convolution(ctx, ggml_leaky_relu(ctx, x, 0.01f, false), "conv_post");
        auto * magnitude = ggml_view_3d(ctx, x, x->ne[0], 9, 1, x->nb[1], x->nb[2], 0);
        auto * angle = ggml_view_3d(ctx, x, x->ne[0], 9, 1, x->nb[1], x->nb[2], 9 * x->nb[1]);
        magnitude = ggml_clamp(ctx, ggml_exp(ctx, magnitude), 0.0f, 100.0f);
        angle = ggml_sin(ctx, angle);
        real = ggml_cont(ctx, ggml_permute(ctx, ggml_mul(ctx, magnitude, ggml_cos(ctx, angle)), 1, 0, 2, 3));
        imag = ggml_cont(ctx, ggml_permute(ctx, ggml_mul(ctx, magnitude, ggml_sin(ctx, angle)), 1, 0, 2, 3));
        ggml_tensor * pcm = nullptr;
        if (!hg2_istft16::hg_istft16_build_graph(ctx, graph.dsp, real, imag, &pcm)) {
            return nullptr;
        }
        if (!final) {
            pcm = ggml_cont(ctx, ggml_view_2d(ctx, pcm, pcm->ne[0] - 480, 1, pcm->nb[1], 0));
        }
        pcm = ggml_clamp(ctx, pcm, -audio_limit, audio_limit);
        if (skip_samples >= pcm->ne[0]) { return nullptr; }
        return skip_samples ? ggml_view_1d(ctx, pcm, pcm->ne[0] - skip_samples, skip_samples * sizeof(float)) : pcm;
    }
    bool supports_streaming() {
        auto dev = ggml_backend_get_device(backend);
        for (bool final : { false, true }) {
            auto graph = make_graph();
            if (!graph) return false;
            auto * mel = ggml_new_tensor_3d(graph->ctx, GGML_TYPE_F32, 4, 80, 1);
            ggml_build_forward_expand(graph->graph, build_f0(graph->ctx, mel, final));
            if (!omni_graph_device_supports_all_ops(dev, graph->graph, "CausalHiFT(f0)")) return false;
        }
        {
            auto graph = make_graph();
            if (!graph) return false;
            auto * ctx = graph->ctx;
            auto * f0    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
            auto * noise = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 9, 480);
            auto * phase = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 9);
            auto * dst   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 480);
            auto result = build_source(ctx, f0, noise, phase);
            ggml_build_forward_expand(graph->graph, ggml_cpy(ctx, result.source, dst));
            ggml_build_forward_expand(graph->graph, ggml_cpy(ctx, result.phase, phase));
            if (!omni_graph_device_supports_all_ops(dev, graph->graph, "CausalHiFT(source)")) return false;
        }
        for (bool final : { false, true }) {
            auto graph = decoder_graph(52, final);
            if (!graph || !omni_graph_device_supports_all_ops(dev, graph->graph, "CausalHiFT(decoder)")) return false;
        }
        return true;
    }
    std::unique_ptr<Graph> decoder_graph(int64_t frames, bool final) {
        auto result = make_graph();
        if (!result) {
            return nullptr;
        }
        result->mel = ggml_new_tensor_3d(result->ctx, GGML_TYPE_F32, frames, 80, 1);
        result->source = ggml_new_tensor_2d(result->ctx, GGML_TYPE_F32, frames * 480, 1);
        ggml_set_input(result->mel);
        ggml_set_input(result->source);
        result->pcm = build_decoder(*result, result->mel, result->source, final);
        if (!result->pcm) {
            return nullptr;
        }
        ggml_set_output(result->pcm);
        ggml_build_forward_expand(result->graph, result->pcm);
        return result;
    }
    std::unique_ptr<Graph> build(int64_t frames, bool final) {
        auto result = decoder_graph(frames, final);
        if (!result || !allocate_graph(*result)) {
            return nullptr;
        }
        return result;
    }
};

CausalHiFTModel::CausalHiFTModel() = default;
CausalHiFTModel::~CausalHiFTModel() = default;

// The istft overlap-add is a conv_transpose_1d whose stock CUDA kernel tests
// every input frame for every output sample (~1 ms per call, about a third of
// the vocoder's GPU time). The ranged kernel adds the same terms in the same
// order, so the PCM is bit-identical. Per backend, so only these (O5) vocoder
// backends use it; OMNI_O5_T2W_RANGED_CONV=0 keeps the stock kernel.
static void enable_ranged_conv_transpose(ggml_backend_t backend) {
    const char * env = std::getenv("OMNI_O5_T2W_RANGED_CONV");
    if (env != nullptr && std::atoi(env) == 0) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using setter_t = void (*)(ggml_backend_t, bool);
    auto setter = reg ? (setter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_conv_transpose_1d_ranged")
                      : nullptr;
    if (setter && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        setter(backend, true);
    }
}

std::shared_ptr<CausalHiFTWeights> causal_hift_weights_load(const std::string & path, const std::string & device,
                                                            int threads) {
    auto w = std::make_shared<CausalHiFTWeights>();
    w->path = path;
    w->backend = causal_hift_init_backend(device, threads);
    if (!w->backend || !omni_use_independent_metal_queue(w->backend) ||
        !w->weights.hg_gguf_model_loader_load_from_file(path, w->backend)) {
        return nullptr;
    }
    try {
        auto * metadata = w->weights.ctx_gguf;
        const std::pair<const char *, float *> activations[] = {{"nsf_alpha", &w->sine_amp},
                                                                {"nsf_sigma", &w->noise_std},
                                                                {"nsf_voiced_threshold", &w->voiced_threshold},
                                                                {"lrelu_slope", &w->slope},
                                                                {"audio_limit", &w->audio_limit}};
        for (auto entry : activations) {
            auto key = gguf_find_key(metadata, ("causal_hift." + std::string(entry.first)).c_str());
            if (key < 0 || gguf_get_kv_type(metadata, key) != GGUF_TYPE_FLOAT32) {
                throw std::runtime_error("Missing activation metadata");
            }
            *entry.second = gguf_get_val_f32(metadata, key);
        }
        auto tensor = [&](const std::string & name) {
            auto * value = w->weights.hg_gguf_model_loader_get_tensor(name);
            if (!value || value->type != GGML_TYPE_F32) {
                throw std::runtime_error("Missing or invalid causal HiFT tensor: " + name);
            }
            return value;
        };
        for (int i = 0; i < 5; ++i) {
            auto prefix = "f0_predictor.condnet." + std::to_string(i * 2);
            auto * wt = tensor(prefix + ".weight");
            auto * b = tensor(prefix + ".bias");
            if (wt->ne[0] != (i == 0 ? 4 : 3) || wt->ne[1] != (i == 0 ? 80 : 512) || wt->ne[2] != 512 ||
                ggml_nelements(b) != 512) {
                throw std::runtime_error("Invalid F0 dimensions");
            }
        }
        if (ggml_nelements(tensor("f0_predictor.classifier.weight")) != 512 ||
            ggml_nelements(tensor("f0_predictor.classifier.bias")) != 1) {
            throw std::runtime_error("Invalid F0 classifier");
        }
        if (ggml_nelements(tensor("m_source.l_linear.weight")) != 9 ||
            ggml_nelements(tensor("m_source.l_linear.bias")) != 1) {
            throw std::runtime_error("Invalid source linear");
        }
        // DSP constants live outside graph scratch memory and survive replay.
        w->dsp_ctx = ggml_init({64 * 1024, nullptr, true});
        if (!w->dsp_ctx || !w->dsp.hg_stft16_params_init(w->dsp_ctx)) {
            return nullptr;
        }
        w->harmonics = ggml_new_tensor_2d(w->dsp_ctx, GGML_TYPE_F32, 1, 9);
        w->dsp_buffer = ggml_backend_alloc_ctx_tensors(w->dsp_ctx, w->backend);
        if (!w->dsp_buffer) {
            return nullptr;
        }
        ggml_backend_buffer_set_usage(w->dsp_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        w->dsp.hg_stft16_params_upload_consts(w->backend);
        const float harmonics[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        ggml_backend_tensor_set(w->harmonics, harmonics, 0, sizeof(harmonics));
    } catch (const std::exception & error) {
        std::fprintf(stderr, "CausalHiFT: %s\n", error.what());
        return nullptr;
    }
    return w;
}

bool CausalHiFTModel::load(const std::string & path, const std::string & device, int threads) {
    impl_.reset();
    auto weights = causal_hift_weights_load(path, device, threads);
    return weights && init_from_weights(std::move(weights), device, threads);
}

bool CausalHiFTModel::init_from_weights(std::shared_ptr<CausalHiFTWeights> weights, const std::string & device,
                                        int threads) {
    impl_.reset();
    if (!weights) {
        return false;
    }
    auto model = std::make_unique<Impl>();
    model->w = std::move(weights);
    model->backend = causal_hift_init_backend(device, threads);
    if (!model->backend || !omni_use_independent_metal_queue(model->backend)) {
        return false;
    }
    enable_ranged_conv_transpose(model->backend);
    model->dsp = model->w->dsp;
    model->harmonics = model->w->harmonics;
    model->sine_amp = model->w->sine_amp;
    model->noise_std = model->w->noise_std;
    model->voiced_threshold = model->w->voiced_threshold;
    model->slope = model->w->slope;
    model->audio_limit = model->w->audio_limit;
    try {
        // Build once at load time so missing decoder tensors fail before streaming.
        model->load_decoder_history();
        // Invalid/missing device requests already failed above. If the chosen
        // accelerator is valid but lacks vocoder ops, fall back to CPU vocoder.
        if (!ggml_backend_is_cpu(model->backend) && !model->supports_streaming()) {
            const std::string weights_path = model->w->path;
            std::fprintf(stderr, "CausalHiFT: device %s lacks required vocoder ops; falling back to CPU vocoder\n",
                         ggml_backend_name(model->backend));
            model.reset();
            return load(weights_path, "cpu", threads);
        }
        if (!model->build(52, false)) {
            return false;
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "CausalHiFT: %s\n", error.what());
        return false;
    }
    impl_ = std::move(model);
    return true;
}

bool CausalHiFTModel::predict_f0(const std::vector<float> & mel, int64_t frames, bool final, std::vector<float> & out) {
    out.clear();
    if (!impl_ || frames < (final ? 1 : 4) || frames > 27 || mel.size() != static_cast<size_t>(frames * 80)) {
        return false;
    }
    auto graph = impl_->make_graph();
    if (!graph) {
        return false;
    }
    graph->mel = ggml_new_tensor_3d(graph->ctx, GGML_TYPE_F32, frames, 80, 1);
    ggml_set_input(graph->mel);
    graph->f0 = impl_->build_f0(graph->ctx, graph->mel, final);
    ggml_set_output(graph->f0);
    ggml_build_forward_expand(graph->graph, graph->f0);
    if (!impl_->allocate_graph(*graph)) {
        return false;
    }
    ggml_backend_tensor_set(graph->mel, mel.data(), 0, mel.size() * sizeof(float));
    if (!impl_->compute(*graph, false)) {
        return false;
    }
    out.resize(ggml_nelements(graph->f0));
    ggml_backend_tensor_get(graph->f0, out.data(), 0, out.size() * sizeof(float));
    return true;
}

bool CausalHiFTModel::excitation(const std::vector<float> & f0, const std::vector<float> & noise,
                                 std::array<double, 9> & phase, std::vector<float> & source) {
    if (!impl_ || f0.empty() || f0.size() > 16 || noise.size() != f0.size() * 480 * 9) {
        return false;
    }
    auto graph = impl_->make_graph();
    if (!graph) {
        return false;
    }
    graph->f0 = ggml_new_tensor_1d(graph->ctx, GGML_TYPE_F32, f0.size());
    graph->noise = ggml_new_tensor_2d(graph->ctx, GGML_TYPE_F32, 9, f0.size() * 480);
    graph->phase = ggml_new_tensor_2d(graph->ctx, GGML_TYPE_F32, 1, 9);
    ggml_set_input(graph->f0);
    ggml_set_input(graph->noise);
    ggml_set_input(graph->phase);
    auto result = impl_->build_source(graph->ctx, graph->f0, graph->noise, graph->phase);
    graph->source = result.source;
    auto * next_phase = ggml_cont(graph->ctx, result.phase);
    ggml_set_output(graph->source);
    ggml_set_output(next_phase);
    ggml_build_forward_expand(graph->graph, graph->source);
    ggml_build_forward_expand(graph->graph, next_phase);
    if (!impl_->allocate_graph(*graph)) {
        return false;
    }
    std::array<float, 9> values;
    std::copy(phase.begin(), phase.end(), values.begin());
    ggml_backend_tensor_set(graph->f0, f0.data(), 0, f0.size() * sizeof(float));
    ggml_backend_tensor_set(graph->noise, noise.data(), 0, noise.size() * sizeof(float));
    ggml_backend_tensor_set(graph->phase, values.data(), 0, sizeof(values));
    if (!impl_->compute(*graph, false)) {
        return false;
    }
    source.resize(f0.size() * 480);
    ggml_backend_tensor_get(graph->source, source.data(), 0, source.size() * sizeof(float));
    ggml_backend_tensor_get(next_phase, values.data(), 0, sizeof(values));
    std::copy(values.begin(), values.end(), phase.begin());
    return true;
}

void CausalHiFTModel::set_cuda_graphs(bool enabled) {
    if (impl_) {
        impl_->graphs_enabled = enabled;
    }
}

bool CausalHiFTModel::graph_stats(uint64_t & captures, uint64_t & replays) const {
    captures = replays = 0;
    if (!impl_) {
        return false;
    }
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(impl_->backend));
    using Reader = void (*)(ggml_backend_t, uint64_t *, uint64_t *);
    auto reader = reinterpret_cast<Reader>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_get_graph_stats"));
    if (!reader) {
        return false;
    }
    reader(impl_->backend, &captures, &replays);
    return true;
}

bool CausalHiFTModel::decode(const std::vector<float> & mel, const std::vector<float> & source, int64_t frames,
                             bool final, std::vector<float> & pcm) {
    pcm.clear();
    if (!impl_ || frames < (final ? 1 : 6) || frames > 52 || mel.size() != static_cast<size_t>(frames * 80) ||
        source.size() != static_cast<size_t>(frames * 480)) {
        return false;
    }
    std::unique_ptr<Impl::Graph> temporary;
    if (frames == 52 && !final && !impl_->steady) {
        impl_->steady = impl_->build(frames, final);
    }
    Impl::Graph * graph = impl_->steady.get();
    if (frames != 52 || final) {
        temporary = impl_->build(frames, final);
        graph = temporary.get();
    }
    if (!graph) {
        return false;
    }
    ggml_backend_tensor_set(graph->mel, mel.data(), 0, mel.size() * sizeof(float));
    ggml_backend_tensor_set(graph->source, source.data(), 0, source.size() * sizeof(float));
    if (!impl_->compute(*graph, temporary == nullptr)) {
        return false;
    }
    pcm.resize(ggml_nelements(graph->pcm));
    ggml_backend_tensor_get(graph->pcm, pcm.data(), 0, pcm.size() * sizeof(float));
    return true;
}

struct BoundedVocoderRunner::DeviceState {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * mel = nullptr;
    ggml_tensor * source = nullptr;
    ggml_tensor * phase = nullptr;
    int64_t mel_frames = 0;
    int64_t source_frames = 0;
    // steady 图和临时图共用的计算 buffer（只增不减），临时图不再每次分配、释放显存。
    // buffer 变大时 steady 图的地址失效，要重建。
    ggml_gallocr_t galloc = nullptr;
    std::unique_ptr<CausalHiFTModel::Impl::Graph> steady;

    explicit DeviceState(ggml_backend_t backend) {
        ctx = ggml_init({64 * 1024, nullptr, true});
        if (!ctx) {
            return;
        }
        mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 55, 80);
        source = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 52 * kHop);
        phase = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 9);
        for (auto * tensor : {mel, source, phase}) {
            ggml_set_input(tensor);
            ggml_set_output(tensor);
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    }
    ~DeviceState() {
        steady.reset();
        if (galloc) {
            ggml_gallocr_free(galloc);
        }
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }
    ggml_tensor * mel_view(ggml_context * graph_ctx, int64_t start, int64_t frames) const {
        return ggml_view_2d(graph_ctx, mel, frames, 80, mel->nb[1], start * sizeof(float));
    }
};

BoundedVocoderRunner::BoundedVocoderRunner(CausalHiFTModel & model) : model_(model) {
    if (model_.impl_) {
        device_ = std::make_unique<DeviceState>(model_.impl_->backend);
    }
    reset();
}
BoundedVocoderRunner::~BoundedVocoderRunner() = default;

void BoundedVocoderRunner::reset(uint32_t seed) {
    state_ = BoundedVocoderState{};
    state_.rng.seed(seed);
    if (device_ && device_->buffer) {
        ggml_backend_synchronize(model_.impl_->backend);
        ggml_backend_buffer_clear(device_->buffer, 0);
        device_->mel_frames = device_->source_frames = 0;
    }
}

const BoundedVocoderState & BoundedVocoderRunner::state() const {
    if (!device_ || !device_->buffer) {
        return state_;
    }
    std::vector<float> padded(80 * 55);
    ggml_backend_tensor_get(device_->mel, padded.data(), 0, padded.size() * sizeof(float));
    state_.mel.resize(80 * device_->mel_frames);
    if (device_->mel_frames) {
        for (int c = 0; c < 80; ++c) {
            std::copy_n(padded.data() + c * 55, device_->mel_frames, state_.mel.data() + c * device_->mel_frames);
        }
    }
    state_.source.resize(device_->source_frames * kHop);
    if (!state_.source.empty()) {
        ggml_backend_tensor_get(device_->source, state_.source.data(), 0, state_.source.size() * sizeof(float));
    }
    std::array<float, 9> phase;
    ggml_backend_tensor_get(device_->phase, phase.data(), 0, sizeof(phase));
    std::copy(phase.begin(), phase.end(), state_.phase.begin());
    return state_;
}

bool BoundedVocoderRunner::restore(const BoundedVocoderState & state) {
    const int64_t emitted = state.speech_offset / kHop;
    if (!device_ || !device_->buffer || state.precision_revision != 2 || state.mel.size() % 80 ||
        state.source.size() % kHop || state.mel.size() > 80 * 39 || state.source.size() > 36 * kHop ||
        state.mel_offset < 0 || state.source_offset < 0 || state.source_end < state.source_offset ||
        state.speech_offset < 0 || state.speech_offset % kHop ||
        state.source_end - state.source_offset != static_cast<int64_t>(state.source.size() / kHop) ||
        emitted > state.source_end || state.mel_offset > std::max<int64_t>(0, emitted - kDecoderHistory) ||
        state.source_offset > std::max<int64_t>(0, emitted - kDecoderHistory) ||
        state.source_end > state.mel_offset + static_cast<int64_t>(state.mel.size() / 80)) {
        return false;
    }
    std::array<float, 9> phase;
    for (size_t i = 0; i < phase.size(); ++i) {
        phase[i] = static_cast<float>(state.phase[i]);
        if (!std::isfinite(state.phase[i]) || phase[i] < 0 || phase[i] >= 1) {
            return false;
        }
    }
    std::vector<float> mel(80 * 55, 0.0f), source(52 * kHop, 0.0f);
    const int64_t mel_frames = state.mel.size() / 80;
    if (mel_frames) {
        for (int c = 0; c < 80; ++c) {
            std::copy_n(state.mel.data() + c * mel_frames, mel_frames, mel.data() + c * 55);
        }
    }
    std::copy(state.source.begin(), state.source.end(), source.begin());
    ggml_backend_tensor_set(device_->mel, mel.data(), 0, mel.size() * sizeof(float));
    ggml_backend_tensor_set(device_->source, source.data(), 0, source.size() * sizeof(float));
    ggml_backend_tensor_set(device_->phase, phase.data(), 0, sizeof(phase));
    device_->mel_frames = mel_frames;
    device_->source_frames = state.source.size() / kHop;
    state_ = state;
    return true;
}

bool BoundedVocoderRunner::process(const std::vector<float> & fresh, bool final, std::vector<float> & pcm) {
    if (!device_ || !device_->buffer || !model_.impl_) {
        return false;
    }
    auto & s = state_;
    auto & d = *device_;
    auto & model = *model_.impl_;
    const int64_t fresh_frames = fresh.size() / 80;
    const int64_t mel_frames = d.mel_frames + fresh_frames;
    const int64_t received = s.mel_offset + mel_frames;
    const int64_t source_end = std::max(s.source_end, std::max<int64_t>(0, received - (final ? 0 : kF0Right)));
    const int64_t source_new = source_end - s.source_end;
    const int64_t source_frames = d.source_frames + source_new;
    const int64_t emitted = s.speech_offset / kHop;
    const int64_t emit_end = std::max(emitted, std::max<int64_t>(0, source_end - (final ? 0 : kDecoderRight)));
    const int64_t output_samples = (emit_end - emitted) * kHop;
    const int64_t f0_start = std::max<int64_t>(0, s.source_end - kF0Left);
    const int64_t decoder_start = std::max<int64_t>(0, emitted - kDecoderHistory);
    const int64_t keep_mel = std::max<int64_t>(0, std::min(emit_end - kDecoderHistory, source_end - kF0Left));
    const int64_t keep_source = std::max<int64_t>(0, emit_end - kDecoderHistory);
    if (mel_frames > 55 || source_frames > 52 || received - keep_mel > 39 || source_end - keep_source > 36 ||
        (source_new > 0 && (received - f0_start > 27 || f0_start < s.mel_offset)) ||
        (output_samples > 0 && (decoder_start < s.mel_offset || decoder_start < s.source_offset))) {
        return false;
    }
    if (fresh_frames == 0 && source_new == 0 && output_samples == 0) {
        return true;
    }

    const bool steady = !final && fresh_frames == kBlockFrames && d.mel_frames == 39 && d.source_frames == 36 &&
                        received - fresh_frames - s.source_end == kF0Right && s.source_end - emitted == kDecoderRight &&
                        emitted - s.mel_offset == kDecoderHistory && emitted - s.source_offset == kDecoderHistory;
    std::unique_ptr<CausalHiFTModel::Impl::Graph> temporary;
    auto * graph = steady ? d.steady.get() : nullptr;
    if (!graph) {
        auto next = model.make_graph();
        if (!next) {
            return false;
        }
        auto * ctx = next->ctx;
        if (fresh_frames) {
            next->mel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fresh_frames, 80);
            ggml_set_input(next->mel);
            ggml_build_forward_expand(next->graph,
                                      ggml_cpy(ctx, next->mel, d.mel_view(ctx, d.mel_frames, fresh_frames)));
        }
        if (source_new) {
            next->noise = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 9, source_new * kHop);
            ggml_set_input(next->noise);
            const int64_t skip_f0 = s.source_end - f0_start;
            next->f0 = model.build_f0(ctx, d.mel_view(ctx, f0_start - s.mel_offset, received - f0_start), final, skip_f0);
            for (int64_t part = 0; part < source_new; part += kBlockFrames) {
                const int64_t count = std::min<int64_t>(kBlockFrames, source_new - part);
                auto * f0 = ggml_view_1d(ctx, next->f0, count, part * sizeof(float));
                auto * noise = ggml_view_2d(ctx, next->noise, 9, count * kHop, next->noise->nb[1],
                                            part * kHop * 9 * sizeof(float));
                auto result = model.build_source(ctx, f0, noise, d.phase);
                auto * destination =
                    ggml_view_1d(ctx, d.source, count * kHop, (d.source_frames + part) * kHop * sizeof(float));
                ggml_build_forward_expand(next->graph, ggml_cpy(ctx, result.source, destination));
                ggml_build_forward_expand(next->graph, ggml_cpy(ctx, result.phase, d.phase));
            }
        }
        if (output_samples) {
            const int64_t frames = source_end - decoder_start;
            auto * mel = ggml_reshape_3d(ctx, ggml_cont(ctx, d.mel_view(ctx, decoder_start - s.mel_offset, frames)),
                                         frames, 80, 1);
            auto * source = ggml_view_2d(ctx, d.source, frames * kHop, 1, d.source->nb[1],
                                         (decoder_start - s.source_offset) * kHop * sizeof(float));
            const int64_t skip = (emitted - decoder_start) * kHop;
            auto * speech = model.build_decoder(*next, mel, source, final, skip);
            if (!speech || ggml_nelements(speech) != output_samples) {
                return false;
            }
            next->pcm = ggml_cont(ctx, speech);
            ggml_set_output(next->pcm);
            ggml_build_forward_expand(next->graph, next->pcm);
        }
        if (keep_mel > s.mel_offset) {
            auto * tail = ggml_cont(ctx, d.mel_view(ctx, keep_mel - s.mel_offset, received - keep_mel));
            ggml_build_forward_expand(next->graph, ggml_cpy(ctx, tail, d.mel_view(ctx, 0, received - keep_mel)));
        }
        if (keep_source > s.source_offset) {
            const int64_t samples = (source_end - keep_source) * kHop;
            auto * tail = ggml_cont(
                ctx, ggml_view_1d(ctx, d.source, samples, (keep_source - s.source_offset) * kHop * sizeof(float)));
            auto * head = ggml_view_1d(ctx, d.source, samples, 0);
            ggml_build_forward_expand(next->graph, ggml_cpy(ctx, tail, head));
        }
        if (!d.galloc) {
            d.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend));
            if (!d.galloc) {
                return false;
            }
        }
        const size_t buffer_before = ggml_gallocr_get_buffer_size(d.galloc, 0);
        if (!model.allocate_graph(*next, d.galloc)) {
            d.steady.reset();
            return false;
        }
        const size_t buffer_after = ggml_gallocr_get_buffer_size(d.galloc, 0);
        if (buffer_after != buffer_before) {
            d.steady.reset();
            std::fprintf(stderr, "BoundedVocoderRunner: graph buffer grew %.2f -> %.2f MiB\n",
                         buffer_before / (1024.0 * 1024.0), buffer_after / (1024.0 * 1024.0));
        }
        if (steady) {
            d.steady = std::move(next);
            graph = d.steady.get();
        } else {
            temporary = std::move(next);
            graph = temporary.get();
        }
    }
    auto next_rng = s.rng;
    if (source_new) {
        std::vector<float> noise(source_new * kHop * 9);
        if (!reference_noise_.empty()) {
            const size_t offset = static_cast<size_t>(s.source_end) * kHop * 9;
            if (offset + noise.size() > reference_noise_.size()) {
                return false;
            }
            std::copy_n(reference_noise_.data() + offset, noise.size(), noise.data());
        } else {
            std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
            for (float & value : noise) {
                value = uniform(next_rng);
            }
        }
        ggml_backend_tensor_set(graph->noise, noise.data(), 0, noise.size() * sizeof(float));
    }
    if (fresh_frames) {
        ggml_backend_tensor_set(graph->mel, fresh.data(), 0, fresh.size() * sizeof(float));
    }
    if (!model.compute(*graph, steady)) {
        return false;
    }
    if (output_samples) {
        const size_t offset = pcm.size();
        pcm.resize(offset + output_samples);
        ggml_backend_tensor_get(graph->pcm, pcm.data() + offset, 0, output_samples * sizeof(float));
    }
    d.mel_frames = received - keep_mel;
    d.source_frames = source_end - keep_source;
    s.source_end = source_end;
    s.speech_offset = emit_end * kHop;
    s.mel_offset = keep_mel;
    s.source_offset = keep_source;
    s.rng = next_rng;
    return true;
}

bool BoundedVocoderRunner::stream(const std::vector<float> & fresh, bool final, std::vector<float> & pcm) {
    pcm.clear();
    if (fresh.size() % 80 || (state_.finalized && (!fresh.empty() || !final))) {
        return false;
    }
    if (!std::all_of(fresh.begin(), fresh.end(), [](float value) { return std::isfinite(value); })) {
        return false;
    }
    if (state_.finalized) {
        return true;
    }
    int64_t frames = fresh.size() / 80;
    for (int64_t pos = 0; pos < frames; pos += kBlockFrames) {
        auto part = mel_slice(fresh, pos, std::min<int64_t>(frames, pos + kBlockFrames));
        if (!process(part, false, pcm)) {
            return false;
        }
    }
    if (final) {
        if (!process({}, true, pcm)) {
            return false;
        }
        state_.finalized = true;
    }
    return true;
}

} // namespace vocoder
} // namespace omni
