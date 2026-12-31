

#include "token2wav-impl.h"
#include "../duplex-phase.h"
#include "token2wav-profile.h"

#include <atomic>
#include <cctype>
#include <charconv>
#include <filesystem>
#include <cstdio>
#include <string>
#include <cmath>
#include "ggml-backend.h"

// Function pointer types for CUDA backend extensions (queried via proc address)
// These types are not exposed by the public ggml API; declare them locally
typedef void (*ggml_backend_cuda_set_allow_batched_add_t)(ggml_backend_t backend, bool allow);
typedef void (*ggml_backend_cuda_set_disable_graph_t)(ggml_backend_t backend, bool disable);
#include "ggml.h"
#include "gguf.h"
#include <chrono>
#include <fstream>
#include <random>
#include <unordered_map>

#if defined(ENABLE_COREML) && defined(__APPLE__)
#include "coreml/coreml_t2w_dit.h"
#endif
#include <vector>
#include "ggml-cpu.h"
#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif
#include <cstring>
#include <memory>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include "ggml-alloc.h"
#include <algorithm>
#include <random>
#if defined(__APPLE__)
#include <mach/mach.h>
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif

static size_t o5_cache_tail_offset(const ggml_tensor * tensor, int64_t frames) {
    return size_t(tensor->ne[1] - frames) * tensor->nb[1];
}

static constexpr char flow_attention_output[] = ".attn.proj.weight";
static constexpr const char * flow_time_projection = "fm_dit_time_projection";

static std::vector<float> flow_cosine_timesteps(int n_timesteps) {
    constexpr float pi = 3.14159265358979323846f;
    const int steps = std::max(1, n_timesteps);
    std::vector<float> span(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        const float u = float(i) / float(steps);
        span[i] = 1.0f - std::cos(u * 0.5f * pi);
    }
    return span;
}

namespace omni {
namespace flow {
namespace {
bool t2m_load_prompt_cache_gguf(const std::string &                      gguf_path,
                                flowStreamCacheHost &                    cache_out,
                                std::vector<float> &                     spk_bc_out,
                                int64_t &                                B_out);
}  // namespace
}  // namespace flow
}  // namespace omni

namespace omni {
namespace flow {
namespace {
constexpr int64_t kO5ConformerHistoryFrames = 100;
constexpr int64_t kO5EstimatorHistoryFrames = 100;
constexpr int kO5FlowCacheRevision = 1;
constexpr int kO5PinnedPromptRevision = 2;

// Each attention plane is right-aligned, newest chunk first. The reference
// crop fixes the last 100 frames. Deployment fixes the entire prompt instead.
int64_t o5_estimator_suffix(int64_t prompt, bool preserve_prompt) {
    return preserve_prompt ? prompt : kO5EstimatorHistoryFrames;
}

// Source is [new, previous]. Skip the unchanged tail when writing in place.
// NOTE: `limit` assumes capacity == prompt + kO5EstimatorHistoryFrames == CoreML max_cache_len.
template<class Copy>
void o5_write_estimator_ranges(int64_t total, int64_t prompt, int64_t resident, bool preserve_prompt, Copy copy) {
    const int64_t limit = prompt + kO5EstimatorHistoryFrames;
    if (total <= limit) {
        if (total > resident) {
            copy(0, 0, total - resident);
        }
        return;
    }
    const int64_t suffix = o5_estimator_suffix(prompt, preserve_prompt);
    copy(0, 0, limit - suffix);
    // Unreachable with current geometry (T <= 56); kept for larger chunk / smaller history.
    if (suffix > resident) {
        copy(total - suffix, limit - suffix, suffix - resident);
    }
}
static_assert(kO5ConformerHistoryFrames > 0 && kO5ConformerHistoryFrames % 2 == 0,
              "Token-rate cache needs an even mel-frame limit");
static_assert(kO5EstimatorHistoryFrames > 0, "Estimator history must be positive");
}  // namespace
}  // namespace flow
}  // namespace omni

#ifndef ENABLE_STDERR_LOG
#define ENABLE_STDERR_LOG 0
#endif

static void omni_set_cuda_batched_add(ggml_backend_t backend, bool allow) {
    if (!backend) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev) {
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return;
    }
    auto setter = (ggml_backend_cuda_set_allow_batched_add_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_allow_batched_add");
    if (setter) {
        setter(backend, allow);
    }
}
static inline void omni_try_enable_cuda_batched_add(ggml_backend_t backend) {
    omni_set_cuda_batched_add(backend, /*allow=*/true);
}

bool omni_use_independent_metal_queue(ggml_backend_t backend) {
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    using SelectQueue = bool (*)(ggml_backend_t);
    auto select_queue = reinterpret_cast<SelectQueue>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_use_independent_queue"));
    return !select_queue || select_queue(backend);
}
void omni_set_cuda_disable_graph(ggml_backend_t backend, bool disable) {
    if (!backend) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev) {
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return;
    }
    auto setter = (ggml_backend_cuda_set_disable_graph_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_disable_graph");
    if (setter) {
        setter(backend, disable);
    }
}

bool omni_t2w_device_allows_cpu_fallback(const std::string & device) {
    return device == "gpu" || device == "gpu:0" || device == "auto";
}

int omni_t2w_device_index(const std::string & device) {
    const auto colon = device.find(':');
    if (colon == std::string::npos) {
        return 0;
    }
    const char * first = device.data() + colon + 1;
    const char * last = device.data() + device.size();
    int index = 0;
    const auto parsed = std::from_chars(first, last, index);
    if (parsed.ec != std::errc() || parsed.ptr != last || *first == '-') {
        std::fprintf(stderr, "Token2Wav: invalid device index '%s'\n", device.c_str());
        return -1;
    }
    return index;
}

ggml_backend_t omni_init_t2w_backend(const std::string & device, std::string * backend_name_out) {
    ggml_backend_load_all();
    ggml_backend_t backend = nullptr;
    if (device == "cpu") {
        backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    } else {
        std::string kind = device.substr(0, device.find(':'));
        for (char & c : kind) {
            c = (char) std::tolower((unsigned char) c);
        }
        const bool generic = kind == "gpu" || device == "auto";
        ggml_backend_reg_t reg = nullptr;
        if (kind == "rocm" || kind == "hip") {
            reg = ggml_backend_reg_by_name("ROCm");
        } else if (kind == "cuda") {
            reg = ggml_backend_reg_by_name("CUDA");
            if (!reg) reg = ggml_backend_reg_by_name("ROCm");
        } else if (kind == "metal") {
            reg = ggml_backend_reg_by_name("MTL");
            if (!reg) reg = ggml_backend_reg_by_name("Metal");
        }
        if (!generic && !reg) {
            std::fprintf(stderr, "Token2Wav: unavailable device '%s'\n", device.c_str());
            return nullptr;
        }
        const int index = omni_t2w_device_index(device);
        if (index < 0) return nullptr;

        int seen = 0;
        ggml_backend_dev_t selected = nullptr;
        for (auto type : { GGML_BACKEND_DEVICE_TYPE_GPU, GGML_BACKEND_DEVICE_TYPE_IGPU }) {
            for (size_t i = 0; !selected && i < ggml_backend_dev_count(); ++i) {
                auto dev = ggml_backend_dev_get(i);
                if (ggml_backend_dev_type(dev) != type || (reg && ggml_backend_dev_backend_reg(dev) != reg)) continue;
                if (seen++ == index) selected = dev;
            }
        }
        if (selected) {
            backend = ggml_backend_dev_init(selected, nullptr);
        } else if (!seen && omni_t2w_device_allows_cpu_fallback(device)) {
            backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        } else {
            std::fprintf(stderr, "Token2Wav: device '%s' not found (%d available)\n", device.c_str(), seen);
            return nullptr;
        }
    }

    if (backend) {
        if (backend_name_out) {
            *backend_name_out = ggml_backend_name(backend);
        }
        omni_try_enable_cuda_batched_add(backend);
    }
    return backend;
}

bool omni_graph_device_supports_all_ops(ggml_backend_dev_t dev,
                                        ggml_cgraph *      gf,
                                        const char *       label) {
    if (!dev || !gf) {
        return false;
    }
    const int n_nodes = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (!node) {
            continue;
        }
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (!ggml_backend_dev_supports_op(dev, node)) {
            std::fprintf(stderr, "%s: device %s does not support op %s (type=%s)\n",
                         label ? label : "vocoder",
                         ggml_backend_dev_name(dev),
                         ggml_op_name(node->op),
                         ggml_type_name(node->type));
            return false;
        }
    }
    return true;
}

#if ENABLE_STDERR_LOG
#ifndef LOG_ERROR
#define LOG_ERROR(...) std::fprintf(stderr, __VA_ARGS__)
#endif
#ifndef LOG_INFO
#define LOG_INFO(...) std::fprintf(stderr, __VA_ARGS__)
#endif
#else
#ifndef LOG_ERROR
#define LOG_ERROR(...) \
    do {               \
    } while (0)
#endif
#ifndef LOG_INFO
#define LOG_INFO(...) \
    do {              \
    } while (0)
#endif
#endif

namespace omni {
namespace flow {
namespace {
// 用于根据token ids生成嵌入特征(CTB)
ggml_tensor * flow_build_token_embedding_ctb(ggml_context * ctx,
                                        ggml_tensor *  token_embedding_weight,
                                        ggml_tensor *  token_ids_tb_i32,
                                        int32_t        input_size) {
    if (ctx == nullptr || token_embedding_weight == nullptr || token_ids_tb_i32 == nullptr) {
        return nullptr;
    }
    const int64_t T = token_ids_tb_i32->ne[0];
    const int64_t B = token_ids_tb_i32->ne[1];
    ggml_tensor * ids_1d = ggml_reshape_1d(ctx, token_ids_tb_i32, T * B);
    ggml_tensor * emb_2d = ggml_get_rows(ctx, token_embedding_weight, ids_1d);
    ggml_tensor * emb_3d = ggml_reshape_3d(ctx, emb_2d, input_size, T, B);
    return ggml_cont(ctx, emb_3d);
}
// 用于对spk向量做L2归一化(CB)
ggml_tensor * flow_build_l2_normalize_cb(ggml_context * ctx, ggml_tensor * x_cb, float eps, bool o5 = false) {
    if (ctx == nullptr || x_cb == nullptr) {
        return nullptr;
    }
    const int64_t C = x_cb->ne[0];
    const int64_t B = x_cb->ne[1];
    ggml_tensor * sq     = ggml_sqr(ctx, x_cb);
    ggml_tensor * sum_1b = ggml_sum_rows(ctx, sq);
    ggml_tensor * eps_1 = o5 ? ggml_arange(ctx, eps, eps * 2.0f, eps) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    if (!o5 && !ggml_get_no_alloc(ctx)) { *static_cast<float *>(eps_1->data) = eps; }
    ggml_tensor * eps_11   = ggml_reshape_2d(ctx, eps_1, 1, 1);
    ggml_tensor * eps_1b   = ggml_repeat(ctx, eps_11, sum_1b);
    ggml_tensor * denom_1b = ggml_sqrt(ctx, ggml_add(ctx, sum_1b, eps_1b));
    ggml_tensor * denom_cb = ggml_repeat(ctx, denom_1b, x_cb);
    ggml_tensor * y        = ggml_div(ctx, x_cb, denom_cb);
    return ggml_cont(ctx, y);
}
// 用于给CB矩阵加bias
ggml_tensor * flow_build_add_bias_2d(ggml_context * ctx, ggml_tensor * y_cb, ggml_tensor * bias_c) {
    if (ctx == nullptr || y_cb == nullptr) {
        return nullptr;
    }
    if (bias_c == nullptr) {
        return y_cb;
    }
    ggml_tensor * bias_2d  = ggml_reshape_2d(ctx, bias_c, bias_c->ne[0], 1);
    ggml_tensor * tmpl     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, y_cb->ne[0], y_cb->ne[1]);
    ggml_tensor * bias_rep = ggml_repeat(ctx, bias_2d, tmpl);
    return ggml_add(ctx, y_cb, bias_rep);
}
ggml_tensor * flow_build_linear_ctb(ggml_context * ctx, ggml_tensor * x_ctb, ggml_tensor * w_in_out, ggml_tensor * b_out) {
    // 用于线性投影(CTB)
    ggml_tensor * y = flow_matching::build_linear(ctx, x_ctb, w_in_out, b_out);
    return y ? ggml_cont(ctx, y) : nullptr;
}
ggml_tensor * flow_build_linear_cb(ggml_context * ctx, ggml_tensor * x_cb, ggml_tensor * w_in_out, ggml_tensor * b_out) {
    // 用于线性投影(CB)
    ggml_tensor * y = flow_matching::build_linear(ctx, x_cb, w_in_out, b_out);
    return y ? ggml_cont(ctx, y) : nullptr;
}
}  // namespace
flowCausalMaskedDiffWithXvec::flowCausalMaskedDiffWithXvec(
    int32_t                                                            input_size,
    int32_t                                                            output_size,
    int32_t                                                            spk_embed_dim,
    int32_t                                                            vocab_size,
    std::shared_ptr<upsample_encoder_v2::ueUpsampleConformerEncoderV2> encoder,
    std::shared_ptr<flow_matching::fmCausalConditionalCFM>             decoder) :
    input_size_(input_size),
    output_size_(output_size),
    spk_embed_dim_(spk_embed_dim),
    vocab_size_(vocab_size),
    encoder_(std::move(encoder)),
    decoder_(std::move(decoder)) {}
void flowCausalMaskedDiffWithXvec::set_parameters(ggml_tensor * token_embedding_weight,
                                                  ggml_tensor * spk_affine_weight,
                                                  ggml_tensor * spk_affine_bias,
                                                  ggml_tensor * encoder_proj_weight,
                                                  ggml_tensor * encoder_proj_bias) {
    token_embedding_weight_ = token_embedding_weight;
    spk_affine_weight_      = spk_affine_weight;
    spk_affine_bias_        = spk_affine_bias;
    encoder_proj_weight_    = encoder_proj_weight;
    encoder_proj_bias_      = encoder_proj_bias;
}
flowSetupCacheOut flowCausalMaskedDiffWithXvec::build_setup_cache_graph(
    ggml_context * ctx, ggml_tensor * token_ids_tb_i32, ggml_tensor * mel_ctb_f32, ggml_tensor * spk_cb_f32,
    int n_timesteps, float temperature, flow_matching::fmCFMCache * estimator_cache_out,
    ggml_cgraph * step_graph) const {
    flowSetupCacheOut out{};
    if (ctx == nullptr || token_ids_tb_i32 == nullptr || mel_ctb_f32 == nullptr || spk_cb_f32 == nullptr) {
        return out;
    }
    if (!encoder_ || !decoder_) {
        return out;
    }
    // setup_cache: 先跑encoder得到mu，再用decoder生成feat和缓存
    ggml_tensor * xs_ctb = flow_build_token_embedding_ctb(ctx, token_embedding_weight_, token_ids_tb_i32, input_size_);
    ggml_tensor * spk_norm_cb = flow_build_l2_normalize_cb(ctx, spk_cb_f32, 1e-12f, version_ == T2WVersion::O5);
    ggml_tensor * spk_proj_cb = flow_build_linear_cb(ctx, spk_norm_cb, spk_affine_weight_, spk_affine_bias_);
    auto enc_out = encoder_->forward_chunk(ctx, xs_ctb, false, nullptr, nullptr);
    ggml_tensor * mu_ctb = flow_build_linear_ctb(ctx, enc_out.ys_ctb, encoder_proj_weight_, encoder_proj_bias_);
    out.mu_ctb = mu_ctb;
    flow_matching::fmCFMCache   tmp_cache;
    flow_matching::fmCFMCache * cache_out_ptr = estimator_cache_out ? estimator_cache_out : &tmp_cache;
    if (cache_out_ptr && !step_graph) {
        cache_out_ptr->clear();
    }
    if (step_graph) {
        ggml_build_forward_expand(step_graph, mu_ctb);
        ggml_build_forward_expand(step_graph, enc_out.new_cnn_cache_ctb);
        ggml_build_forward_expand(step_graph, enc_out.new_att_cache);
    }
    ggml_tensor * feat_ctb = decoder_->build_forward_chunk_graph(ctx, mu_ctb, spk_proj_cb, mel_ctb_f32, n_timesteps,
                                                                 temperature, nullptr, cache_out_ptr, step_graph, mel_ctb_f32->ne[1]);
    out.feat_ctb = ggml_cont(ctx, feat_ctb);
    out.conformer_cnn_cache = enc_out.new_cnn_cache_ctb;
    out.conformer_att_cache = enc_out.new_att_cache;
    out.estimator_cache     = cache_out_ptr;
    return out;
}
flowEncoderOnlyOut flowCausalMaskedDiffWithXvec::build_inference_chunk_encoder_only_graph(
    ggml_context * ctx,
    ggml_tensor *  token_ids_tb_i32,
    ggml_tensor *  spk_cb_f32,
    bool           last_chunk,
    ggml_tensor *  conformer_cnn_cache_in,
    ggml_tensor *  conformer_att_cache_in) const {
    flowEncoderOnlyOut out{};
    if (ctx == nullptr || token_ids_tb_i32 == nullptr || spk_cb_f32 == nullptr) {
        return out;
    }
    if (!encoder_) {
        return out;
    }
    // ANE 路径：仅 encoder + projector + spk affine，跳过 decoder/CFG/ODE。
    // 与 build_inference_chunk_graph 前 4 步语义完全一致。
    ggml_tensor * xs_ctb       = flow_build_token_embedding_ctb(ctx, token_embedding_weight_, token_ids_tb_i32, input_size_);
    ggml_tensor * spk_norm_cb  = flow_build_l2_normalize_cb(ctx, spk_cb_f32, 1e-12f, version_ == T2WVersion::O5);
    ggml_tensor * spk_proj_cb  = flow_build_linear_cb(ctx, spk_norm_cb, spk_affine_weight_, spk_affine_bias_);
    auto enc_out               = encoder_->forward_chunk(ctx, xs_ctb, last_chunk, conformer_cnn_cache_in, conformer_att_cache_in);
    ggml_tensor * mu_ctb       = flow_build_linear_ctb(ctx, enc_out.ys_ctb, encoder_proj_weight_, encoder_proj_bias_);
    out.mu_ctb              = ggml_cont(ctx, mu_ctb);
    out.spk_proj_cb         = ggml_cont(ctx, spk_proj_cb);
    out.conformer_cnn_cache = enc_out.new_cnn_cache_ctb;
    out.conformer_att_cache = enc_out.new_att_cache;
    return out;
}
flowInferenceChunkOut flowCausalMaskedDiffWithXvec::build_inference_chunk_graph(
    ggml_context * ctx, ggml_tensor * token_ids_tb_i32, ggml_tensor * spk_cb_f32, bool last_chunk,
    ggml_tensor * conformer_cnn_cache_in, ggml_tensor * conformer_att_cache_in,
    const flow_matching::fmCFMCache * estimator_cache_in, int n_timesteps, float temperature,
    flow_matching::fmCFMCache * estimator_cache_out, ggml_cgraph * step_graph, int64_t prompt_frames) const {
    flowInferenceChunkOut out{};
    if (ctx == nullptr || token_ids_tb_i32 == nullptr || spk_cb_f32 == nullptr) {
        return out;
    }
    if (!encoder_ || !decoder_) {
        return out;
    }
    // inference_chunk: 复用conformer/CFM缓存进行流式推理
    ggml_tensor * xs_ctb = flow_build_token_embedding_ctb(ctx, token_embedding_weight_, token_ids_tb_i32, input_size_);
    ggml_tensor * spk_norm_cb = flow_build_l2_normalize_cb(ctx, spk_cb_f32, 1e-12f, version_ == T2WVersion::O5);
    ggml_tensor * spk_proj_cb = flow_build_linear_cb(ctx, spk_norm_cb, spk_affine_weight_, spk_affine_bias_);
    auto enc_out = encoder_->forward_chunk(ctx, xs_ctb, last_chunk, conformer_cnn_cache_in, conformer_att_cache_in);
    ggml_tensor * mu_ctb = flow_build_linear_ctb(ctx, enc_out.ys_ctb, encoder_proj_weight_, encoder_proj_bias_);
    ggml_tensor * cond_ctb = ggml_scale(ctx, mu_ctb, 0.0f);
    flow_matching::fmCFMCache   tmp_cache;
    flow_matching::fmCFMCache * cache_out_ptr = estimator_cache_out ? estimator_cache_out : &tmp_cache;
    if (cache_out_ptr && !step_graph) {
        cache_out_ptr->clear();
    }
    if (step_graph) {
        ggml_build_forward_expand(step_graph, mu_ctb);
        ggml_build_forward_expand(step_graph, enc_out.new_cnn_cache_ctb);
        ggml_build_forward_expand(step_graph, enc_out.new_att_cache);
    }
    ggml_tensor * feat_ctb =
        decoder_->build_forward_chunk_graph(ctx, mu_ctb, spk_proj_cb, cond_ctb, n_timesteps, temperature,
                                            estimator_cache_in, cache_out_ptr, step_graph, prompt_frames);
    out.feat_ctb = ggml_cont(ctx, feat_ctb);
    out.conformer_cnn_cache = enc_out.new_cnn_cache_ctb;
    out.conformer_att_cache = enc_out.new_att_cache;
    out.estimator_cache     = cache_out_ptr;
    return out;
}
}  // namespace flow
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
// 读取 attention 缓存的最大长度配置
int64_t fm_attn_cache_max_t_default() {
    const char * env = ::getenv("TOKEN2WAV_FM_MAX_T_CACHE");
    if (env && env[0] != '\0') {
        const long v = ::strtol(env, nullptr, 10);
        if (v > 0) {
            return (int64_t) v;
        }
    }
    return 600;
}
// 从时间维尾部截取一段 view
ggml_tensor * fm_attn_tail_view_time_dim(ggml_context * ctx, ggml_tensor * x_dhtb, int64_t t_keep) {
    if (!x_dhtb) {
        return nullptr;
    }
    const int64_t D = x_dhtb->ne[0];
    const int64_t H = x_dhtb->ne[1];
    const int64_t T = x_dhtb->ne[2];
    const int64_t B = x_dhtb->ne[3];
    if (t_keep <= 0 || t_keep >= T) {
        return x_dhtb;
    }
    const int64_t drop = T - t_keep;
    const size_t  off  = (size_t) drop * x_dhtb->nb[2];
    return ggml_view_4d(ctx, x_dhtb, D, H, t_keep, B, x_dhtb->nb[1], x_dhtb->nb[2], x_dhtb->nb[3], off);
}
// 把通道维 reshape 成 head 维度
ggml_tensor * fm_attn_reshape_heads_4d(ggml_context * ctx, ggml_tensor * x, int head_dim, int num_heads, int64_t T, int64_t B) {
    if (!x) {
        return nullptr;
    }
    return ggml_reshape_4d(ctx, x, head_dim, num_heads, T, B);
}
ggml_tensor * fm_attn_flatten_heads_qk(ggml_context * ctx,
                               ggml_tensor *  heads,
                               int            head_dim,
                               int64_t        T,
                               int64_t        B,
                               int            num_heads) {
    if (!heads) {
        return nullptr;
    }
    ggml_tensor * permuted   = ggml_permute(ctx, heads, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_is_contiguous(permuted) ? permuted : ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, head_dim, T, (int64_t) num_heads * B);
}
ggml_tensor * fm_attn_flatten_heads_v(ggml_context * ctx,
                              ggml_tensor *  heads,
                              int            head_dim,
                              int64_t        T,
                              int64_t        B,
                              int            num_heads) {
    if (!heads) {
        return nullptr;
    }
    // [D,H,T,B] -> [T,D,H,B] before merging heads and batches.
    ggml_tensor * permuted   = ggml_permute(ctx, heads, 1, 2, 0, 3);
    ggml_tensor * contiguous = ggml_is_contiguous(permuted) ? permuted : ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, T, head_dim, (int64_t) num_heads * B);
}
ggml_tensor * fm_attn_merge_heads_to_channels(ggml_context * ctx,
                                      ggml_tensor *  heads_flat,
                                      int            head_dim,
                                      int            num_heads,
                                      int64_t        T,
                                      int64_t        B) {
    if (!heads_flat) {
        return nullptr;
    }
    ggml_tensor * view4d     = ggml_reshape_4d(ctx, heads_flat, head_dim, T, num_heads, B);
    ggml_tensor * permuted   = ggml_permute(ctx, view4d, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, (int64_t) head_dim * num_heads, T, B);
}
ggml_tensor * fm_attn_apply_qk_norm(ggml_context * ctx,
                            ggml_tensor *  heads,
                            float          eps,
                            ggml_tensor *  weight,
                            ggml_tensor *  bias) {
    if (!heads) {
        return nullptr;
    }
    if (!weight || !bias) {
        return heads;
    }
    return build_layer_norm(ctx, heads, weight, bias, eps);
}
ggml_tensor * fm_attn_prepare_attn_mask(ggml_context * ctx,
                                ggml_tensor *  mask,
                                int64_t        T_k,
                                int64_t        T_q,
                                int64_t        B,
                                int            num_heads) {
    if (!mask) {
        return nullptr;
    }
    ggml_tensor * mask_4d = ggml_reshape_4d(ctx, mask, T_k, T_q, 1, B);
    ggml_tensor * tmpl_4d = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T_k, T_q, num_heads, B);
    ggml_tensor * mask_hb = ggml_repeat(ctx, mask_4d, tmpl_4d);
    ggml_tensor * mask_hb_cont = ggml_cont(ctx, mask_hb);
    ggml_tensor * mask_bh      = ggml_reshape_3d(ctx, mask_hb_cont, T_k, T_q, B * num_heads);
    return mask_bh;
}
// 从缓存里裁出最近的片段
ggml_tensor * fm_attn_slice_att_cache(ggml_context * ctx, ggml_tensor * cache, int head_dim, bool value_slice) {
    if (!cache) {
        return nullptr;
    }
    const int64_t t_cache   = cache->ne[1];
    const int64_t num_heads = cache->ne[2];
    const int64_t B         = cache->ne[3];
    const size_t offset = value_slice ? (size_t) head_dim * cache->nb[0] : 0;
    return ggml_view_4d(ctx, cache, head_dim, t_cache, num_heads, B, cache->nb[1], cache->nb[2], cache->nb[3], offset);
}
ggml_tensor * fm_attn_permute_cache_to_heads(ggml_context * ctx, ggml_tensor * cache_slice) {
    if (!cache_slice) {
        return nullptr;
    }
    return ggml_permute(ctx, cache_slice, 0, 2, 1, 3);
}
ggml_tensor * fm_attn_build_new_att_cache(ggml_context * ctx, ggml_tensor * k_heads, ggml_tensor * v_heads) {
    if (!k_heads || !v_heads) {
        return nullptr;
    }
    // 1.C: 旧实现对 k_perm / v_perm 各做一次 ggml_cont（纯拷贝），再 concat，
    //      最后还套一个 ggml_cont —— 对同一份 KV 字节拷贝 3 次。
    //      ggml_compute_forward_concat_f32 本身就用 nb[] 步幅读取 src，
    //      非连续输入没有问题；ggml_concat 产出的 dst 是新分配 tensor，天然连续。
    //      因此全部 3 次 cont 都是纯浪费，直接去掉。
    ggml_tensor * k_perm = ggml_permute(ctx, k_heads, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, v_heads, 0, 2, 1, 3);
    return ggml_concat(ctx, k_perm, v_perm, 0);
}
ggml_tensor * fm_attn_mul_mat_checked(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, const char * label) {
    const bool ok = (a && b) && (a->ne[0] == b->ne[0]) && (b->ne[2] % a->ne[2] == 0) && (b->ne[3] % a->ne[3] == 0);
    if (!ok) {
        LOG_ERROR(
                     "[fmAttention] mul_mat mismatch (%s): "
                     "a.ne=(%lld,%lld,%lld,%lld) b.ne=(%lld,%lld,%lld,%lld)\n",
                     label, (a ? a->ne[0] : -1LL), (a ? a->ne[1] : -1LL), (a ? a->ne[2] : -1LL), (a ? a->ne[3] : -1LL),
                     (b ? b->ne[0] : -1LL), (b ? b->ne[1] : -1LL), (b ? b->ne[2] : -1LL), (b ? b->ne[3] : -1LL));
    }
    return ggml_mul_mat(ctx, a, b);
}
inline float fm_attn_attn_scale(int head_dim) {
    return 1.0f / std::sqrt((float) head_dim);
}
}  // namespace
fmAttention::fmAttention(int   dim,
                         int   num_heads,
                         int   head_dim,
                         bool  qkv_bias,
                         bool  qk_norm,
                         float attn_drop,
                         float proj_drop,
                         float norm_eps) :
    dim_(dim),
    num_heads_(num_heads),
    head_dim_(head_dim),
    qkv_bias_(qkv_bias),
    qk_norm_(qk_norm),
    attn_drop_(attn_drop),
    proj_drop_(proj_drop),
    norm_eps_(norm_eps) {}
static ggml_tensor * build_linear(ggml_context * ctx, ggml_tensor * x, fmMatrixWeight matrix, ggml_tensor * bias) {
    if (matrix.weight == nullptr) {
        return x;
    }
    ggml_tensor * y = ggml_mul_mat(ctx, matrix.weight, x);
    if (matrix.tiles) {
        ggml_mul_mat_set_f16_tiles(y, matrix.tiles);
    }
    if (bias != nullptr) {
        y = ggml_add(ctx, y, bias);
    }
    return y;
}

void fmAttention::set_parameters(ggml_tensor * to_q_weight,
                                 ggml_tensor * to_q_bias,
                                 ggml_tensor * to_k_weight,
                                 ggml_tensor * to_k_bias,
                                 ggml_tensor * to_v_weight,
                                 ggml_tensor * to_v_bias,
                                 ggml_tensor * q_norm_weight,
                                 ggml_tensor * q_norm_bias,
                                 ggml_tensor * k_norm_weight,
                                 ggml_tensor * k_norm_bias,
                                 fmMatrixWeight proj_weight,
                                 ggml_tensor * proj_bias,
                                 fmMatrixWeight to_qkv_weight,
                                 ggml_tensor * to_qkv_bias) {
    to_q_weight_ = to_q_weight;
    to_q_bias_   = to_q_bias;
    to_k_weight_ = to_k_weight;
    to_k_bias_   = to_k_bias;
    to_v_weight_ = to_v_weight;
    to_v_bias_   = to_v_bias;
    q_norm_weight_ = q_norm_weight;
    q_norm_bias_   = q_norm_bias;
    k_norm_weight_ = k_norm_weight;
    k_norm_bias_   = k_norm_bias;
    proj_weight_ = proj_weight;
    proj_bias_   = proj_bias;
    to_qkv_weight_ = to_qkv_weight;
    to_qkv_bias_   = to_qkv_bias;
}
// 构建注意力计算图并维护缓存
ggml_tensor * fmAttention::build_forward_graph(ggml_context * ctx, ggml_tensor * x, ggml_tensor * attn_mask) const {
    if (!ctx || !x) {
        return nullptr;
    }
    const int64_t C = x->ne[0];
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    const int H = num_heads_;
    const int D = head_dim_;
    ggml_tensor * q_heads = nullptr;
    ggml_tensor * k_heads = nullptr;
    ggml_tensor * v_heads = nullptr;
    if (to_qkv_weight_.weight) {
        // Phase 2.3 fused QKV: one mul_mat + add replaces three linear projections.
        // qkv is contiguous, shape [3*C, T, B]; slice each Q/K/V into [head_dim,
        // num_heads, T, B] via ggml_view_4d, matching reshape_heads_4d's layout.
        ggml_tensor * qkv = build_linear(ctx, x, to_qkv_weight_, to_qkv_bias_);
        ggml_set_name(qkv, "fm_att_qkv_fused");
        const size_t es       = sizeof(float);
        const size_t nb1_head = (size_t) D * es;
        const size_t nb2_row  = qkv->nb[1];
        const size_t nb3_plane = qkv->nb[2];
        q_heads = ggml_view_4d(ctx, qkv, D, H, T, B, nb1_head, nb2_row, nb3_plane, 0 * (size_t) C * es);
        k_heads = ggml_view_4d(ctx, qkv, D, H, T, B, nb1_head, nb2_row, nb3_plane, 1 * (size_t) C * es);
        v_heads = ggml_view_4d(ctx, qkv, D, H, T, B, nb1_head, nb2_row, nb3_plane, 2 * (size_t) C * es);
        ggml_set_name(q_heads, "fm_att_q_heads_fused");
        ggml_set_name(k_heads, "fm_att_k_heads_fused");
        ggml_set_name(v_heads, "fm_att_v_heads_fused");
    } else {
        ggml_tensor * q = build_linear(ctx, x, to_q_weight_, to_q_bias_);
        ggml_tensor * k = build_linear(ctx, x, to_k_weight_, to_k_bias_);
        ggml_tensor * v = build_linear(ctx, x, to_v_weight_, to_v_bias_);
        q_heads = fm_attn_reshape_heads_4d(ctx, q, D, H, T, B);
        ggml_set_name(q_heads, "fm_att_q_heads");
        k_heads = fm_attn_reshape_heads_4d(ctx, k, D, H, T, B);
        ggml_set_name(k_heads, "fm_att_k_heads");
        v_heads = fm_attn_reshape_heads_4d(ctx, v, D, H, T, B);
    }
    if (qk_norm_) {
        q_heads = fm_attn_apply_qk_norm(ctx, q_heads, norm_eps_, q_norm_weight_, q_norm_bias_);
        k_heads = fm_attn_apply_qk_norm(ctx, k_heads, norm_eps_, k_norm_weight_, k_norm_bias_);
    }
    ggml_tensor * q_flat = fm_attn_flatten_heads_qk(ctx, q_heads, D, T, B, H);
    ggml_tensor * k_flat = fm_attn_flatten_heads_qk(ctx, k_heads, D, T, B, H);
    ggml_tensor * v_flat = fm_attn_flatten_heads_v(ctx, v_heads, D, T, B, H);
    ggml_tensor * mask_bh = fm_attn_prepare_attn_mask(ctx, attn_mask, T, T, B, H);
    ggml_tensor * scores = fm_attn_mul_mat_checked(ctx, k_flat, q_flat, "forward/kq");
    // ggml_soft_max_ext applies the 1/sqrt(D) scale in the same kernel; no separate
    // ggml_scale node/kernel is needed.
    ggml_tensor * probs = ggml_soft_max_ext(ctx, scores, mask_bh, fm_attn_attn_scale(D), 0.0f);
    ggml_tensor * context = fm_attn_mul_mat_checked(ctx, v_flat, probs, "forward/context");
    ggml_set_name(context, "fm_att_context");
    ggml_tensor * merged = fm_attn_merge_heads_to_channels(ctx, context, D, H, T, B);
    ggml_tensor * y      = build_linear(ctx, merged, proj_weight_, proj_bias_);
    return y;
}
ggml_tensor * fmAttention::build_forward_chunk_graph(ggml_context * ctx,
                                                     ggml_tensor *  x,
                                                     ggml_tensor *  att_cache,
                                                     ggml_tensor *  attn_mask,
                                                     ggml_tensor ** new_att_cache) const {
    if (!ctx || !x) {
        if (new_att_cache) {
            *new_att_cache = nullptr;
        }
        return nullptr;
    }
    const int64_t C  = x->ne[0];
    const int64_t dt = x->ne[1];
    const int64_t B  = x->ne[2];
    const int H = num_heads_;
    const int D = head_dim_;
    ggml_tensor * q_heads = nullptr;
    ggml_tensor * k_heads = nullptr;
    ggml_tensor * v_heads = nullptr;
    if (to_qkv_weight_.weight) {
        // Phase 2.3 fused QKV (chunk/streaming path); see build_forward_graph.
        ggml_tensor * qkv = build_linear(ctx, x, to_qkv_weight_, to_qkv_bias_);
        ggml_set_name(qkv, "fm_att_qkv_fused_chunk");
        const size_t es        = sizeof(float);
        const size_t nb1_head  = (size_t) D * es;
        const size_t nb2_row   = qkv->nb[1];
        const size_t nb3_plane = qkv->nb[2];
        q_heads = ggml_view_4d(ctx, qkv, D, H, dt, B, nb1_head, nb2_row, nb3_plane, 0 * (size_t) C * es);
        k_heads = ggml_view_4d(ctx, qkv, D, H, dt, B, nb1_head, nb2_row, nb3_plane, 1 * (size_t) C * es);
        v_heads = ggml_view_4d(ctx, qkv, D, H, dt, B, nb1_head, nb2_row, nb3_plane, 2 * (size_t) C * es);
        ggml_set_name(q_heads, "fm_att_q_heads_fused_chunk");
        ggml_set_name(k_heads, "fm_att_k_heads_fused_chunk");
        ggml_set_name(v_heads, "fm_att_v_heads_fused_chunk");
    } else {
        ggml_tensor * q = build_linear(ctx, x, to_q_weight_, to_q_bias_);
        ggml_tensor * k = build_linear(ctx, x, to_k_weight_, to_k_bias_);
        ggml_tensor * v = build_linear(ctx, x, to_v_weight_, to_v_bias_);
        q_heads = fm_attn_reshape_heads_4d(ctx, q, D, H, dt, B);
        k_heads = fm_attn_reshape_heads_4d(ctx, k, D, H, dt, B);
        v_heads = fm_attn_reshape_heads_4d(ctx, v, D, H, dt, B);
    }
    if (qk_norm_) {
        q_heads = fm_attn_apply_qk_norm(ctx, q_heads, norm_eps_, q_norm_weight_, q_norm_bias_);
        k_heads = fm_attn_apply_qk_norm(ctx, k_heads, norm_eps_, k_norm_weight_, k_norm_bias_);
    }
    int64_t       t_cache = 0;
    ggml_tensor * k_total = k_heads;
    ggml_tensor * v_total = v_heads;
    if (att_cache != nullptr) {
        t_cache = att_cache->ne[1];
        ggml_tensor * k_cache_slice = fm_attn_slice_att_cache(ctx, att_cache, D, false);
        ggml_tensor * v_cache_slice = fm_attn_slice_att_cache(ctx, att_cache, D, true);
        // Pack keys in the score matmul's [D,T,H,B] layout while retaining the logical head views.
        auto * new_keys = ggml_permute(ctx, k_heads, 0, 2, 1, 3);
        auto * keys = ggml_concat(ctx, new_keys, k_cache_slice, 1);
        k_total = fm_attn_permute_cache_to_heads(ctx, keys);
        v_total = ggml_concat(ctx, v_heads, fm_attn_permute_cache_to_heads(ctx, v_cache_slice), 2);
    }
    const int64_t T_total     = dt + t_cache;
    const int64_t max_t_cache = internal_cache_limit_ ? fm_attn_cache_max_t_default() : 0;
    if (max_t_cache > 0 && T_total > max_t_cache) {
        k_total = fm_attn_tail_view_time_dim(ctx, k_total, max_t_cache);
        v_total = fm_attn_tail_view_time_dim(ctx, v_total, max_t_cache);
    }
    ggml_tensor * q_flat = fm_attn_flatten_heads_qk(ctx, q_heads, D, dt, B, H);
    const int64_t T_eff  = k_total->ne[2];
    ggml_tensor * k_flat = fm_attn_flatten_heads_qk(ctx, k_total, D, T_eff, B, H);
    ggml_tensor * v_flat = fm_attn_flatten_heads_v(ctx, v_total, D, T_eff, B, H);
    ggml_tensor * mask_bh = nullptr;
    if (attn_mask != nullptr) {
        mask_bh = fm_attn_prepare_attn_mask(ctx, attn_mask, T_eff, dt, B, H);
    }
    ggml_tensor * scores = fm_attn_mul_mat_checked(ctx, k_flat, q_flat, "chunk/kq");
    ggml_tensor * probs = ggml_soft_max_ext(ctx, scores, mask_bh, fm_attn_attn_scale(D), 0.0f);
    ggml_tensor * context = fm_attn_mul_mat_checked(ctx, v_flat, probs, "chunk/context");
    ggml_tensor * merged = fm_attn_merge_heads_to_channels(ctx, context, D, H, dt, B);
    ggml_tensor * y      = build_linear(ctx, merged, proj_weight_, proj_bias_);
    if (new_att_cache) {
        // Growing O5 windows can prepend just the fresh projected heads. A
        // saturated window still uses the original layout for its overlapping crop.
        const auto * backing = att_cache ? att_cache->view_src : nullptr;
        const bool prepend = !internal_cache_limit_ && to_qkv_weight_.tiles && backing &&
                ggml_are_same_stride(att_cache, backing) && dt <= backing->ne[1] - t_cache &&
                att_cache->view_offs % backing->nb[2] == size_t(backing->ne[1] - t_cache)*backing->nb[1];
        auto * packed = fm_attn_build_new_att_cache(ctx, prepend ? k_heads : k_total, prepend ? v_heads : v_total);
        *new_att_cache = prepend ? ggml_concat(ctx, packed, att_cache, 1) : packed;
    }
    return y;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
ggml_tensor * fm_cfm_view_att_cache_packed(ggml_context * ctx,
                                    ggml_tensor *  att_cache_packed,
                                    int64_t        head_dim,
                                    int64_t        num_heads,
                                    int64_t        t_cache,
                                    int64_t        B,
                                    int            step,
                                    int            depth,
                                    int            block_idx) {
    if (att_cache_packed == nullptr) {
        return nullptr;
    }
    const int64_t D2 = 2 * head_dim;
    const int64_t slot        = static_cast<int64_t>(step) * depth + block_idx;
    const int64_t head_offset = slot * num_heads;
    const size_t offset_bytes = static_cast<size_t>(head_offset) * att_cache_packed->nb[2] +
                                o5_cache_tail_offset(att_cache_packed, t_cache);
    return ggml_view_4d(ctx, att_cache_packed, D2, t_cache, num_heads, B, att_cache_packed->nb[1],
                        att_cache_packed->nb[2], att_cache_packed->nb[3], offset_bytes);
}
ggml_tensor * fm_cfm_view_cnn_cache_packed(ggml_context * ctx,
                                    ggml_tensor *  cnn_cache_packed,
                                    int64_t        C_cache,
                                    int64_t        pad,
                                    int64_t        B,
                                    int            step,
                                    int            depth,
                                    int            block_idx) {
    if (cnn_cache_packed == nullptr) {
        return nullptr;
    }
    const int64_t slot = static_cast<int64_t>(step) * depth + block_idx;
    const size_t offset_bytes = static_cast<size_t>(slot) * cnn_cache_packed->nb[2];
    return ggml_view_3d(ctx, cnn_cache_packed, C_cache, pad, B, cnn_cache_packed->nb[1], cnn_cache_packed->nb[3],
                        offset_bytes);
}
ggml_tensor * fm_cfm_cnn_slot_to_4d(ggml_context * ctx,
                                           ggml_tensor *  cache3d,
                                           int64_t        C_cache,
                                           int64_t        pad,
                                           int64_t        B) {
    ggml_tensor * cont = ggml_cont(ctx, cache3d);
    return ggml_reshape_4d(ctx, cont, C_cache, pad, 1, B);
}

void o5_write_estimator_cache_layer(ggml_context * ctx, ggml_cgraph * graph, const fmCFMCache & destination,
                                    ggml_tensor * previous, ggml_tensor * att, ggml_tensor * cnn,
                                    int step, int depth, int layer, int64_t prompt_frames, bool preserve_prompt) {
    const int64_t history = flow::kO5EstimatorHistoryFrames;
    const int64_t retained = std::min(att->ne[1], prompt_frames + history);
    auto * dst_att = fm_cfm_view_att_cache_packed(ctx, destination.att_cache, att->ne[0] / 2, att->ne[2], retained,
                                                  att->ne[3], step, depth, layer);
    // In [new, previous] order the previous frames stay at the right edge of each plane.
    const bool shared_end = previous && previous->view_src && previous->view_src == dst_att->view_src &&
                            ggml_are_same_stride(previous, dst_att) && previous->ne[0] == dst_att->ne[0] &&
                            previous->ne[2] == dst_att->ne[2] && previous->ne[3] == dst_att->ne[3] &&
                            previous->view_offs + previous->ne[1] * previous->nb[1] ==
                            dst_att->view_offs + retained * dst_att->nb[1];
    const int64_t resident = shared_end ? previous->ne[1] : 0;
    GGML_ASSERT(att->op == GGML_OP_CONCAT);
    const bool prepend = att->op_params[0] == 1;
    GGML_ASSERT(!prepend || att->src[1] == previous);
    auto * packed = prepend ? att->src[0] : att;
    GGML_ASSERT(packed->op == GGML_OP_CONCAT && packed->op_params[0] == 0);
    auto copy_time = [&](int64_t source_start, int64_t destination_start, int64_t frames) {
        size_t offset = destination_start * dst_att->nb[1];
        if (prepend && (!shared_end || source_start + frames > packed->ne[1])) {
            // A different destination cannot rely on these history frames being resident.
            auto range = [&](ggml_tensor * tensor, int64_t start) {
                return ggml_view_4d(ctx, tensor, tensor->ne[0], frames, tensor->ne[2], tensor->ne[3],
                                    tensor->nb[1], tensor->nb[2], tensor->nb[3], start*tensor->nb[1]);
            };
            ggml_build_forward_expand(graph, ggml_cpy(ctx, range(att, source_start), range(dst_att, destination_start)));
            return;
        }
        for (auto * half : {packed->src[0], packed->src[1]}) {
            auto * source = ggml_view_4d(ctx, half, half->ne[0], frames, half->ne[2], half->ne[3],
                                         half->nb[1], half->nb[2], half->nb[3], source_start * half->nb[1]);
            auto * target = ggml_view_4d(ctx, dst_att, half->ne[0], frames, dst_att->ne[2], dst_att->ne[3],
                                         dst_att->nb[1], dst_att->nb[2], dst_att->nb[3], offset);
            ggml_build_forward_expand(graph, ggml_cpy(ctx, source, target));
            offset += half->ne[0] * dst_att->nb[0];
        }
    };
    flow::o5_write_estimator_ranges(att->ne[1], prompt_frames, resident, preserve_prompt, copy_time);
    auto * dst_cnn = fm_cfm_view_cnn_cache_packed(ctx, destination.cnn_cache, cnn->ne[0], cnn->ne[1], cnn->ne[2], step,
                                                  depth, layer);
    ggml_build_forward_expand(graph, ggml_cpy(ctx, cnn, dst_cnn));
}
} // namespace
fmCausalConditionalCFM::fmCausalConditionalCFM(std::shared_ptr<fmDiT> estimator, float inference_cfg_rate) :
    estimator_(std::move(estimator)),
    inference_cfg_rate_(inference_cfg_rate) {
    if (estimator_) {
        out_channels_ = estimator_->out_channels();
    }
}
int fmCausalConditionalCFM::out_channels() const {
    return out_channels_;
}

//
static void cfm_read_host(const ggml_tensor * t, std::vector<float> & out) {
    const int64_t n0 = t->ne[0], n1 = t->ne[1], n2 = t->ne[2], n3 = t->ne[3];
    out.resize((size_t) (n0 * n1 * n2 * n3));

    const ggml_tensor * base = t->view_src ? t->view_src : t;
    const size_t base_off = t->view_src ? t->view_offs : 0;
    const bool device = base->buffer && !ggml_backend_buffer_is_host(base->buffer);

    std::vector<uint8_t> host;
    const uint8_t * data = nullptr;
    if (device) {
        host.resize((size_t) ggml_nbytes(base));
        ggml_backend_tensor_get(base, host.data(), 0, host.size());
        data = host.data();
    } else {
        data = static_cast<const uint8_t *>(base->data);
    }
    if (!data) {
        return;
    }
    data += base_off;

    size_t k = 0;
    for (int64_t i3 = 0; i3 < n3; ++i3) {
        for (int64_t i2 = 0; i2 < n2; ++i2) {
            for (int64_t i1 = 0; i1 < n1; ++i1) {
                const uint8_t * row = data + (size_t) i3 * t->nb[3] + (size_t) i2 * t->nb[2] +
                                      (size_t) i1 * t->nb[1];
                for (int64_t i0 = 0; i0 < n0; ++i0) {
                    std::memcpy(&out[k++], row + (size_t) i0 * t->nb[0], sizeof(float));
                }
            }
        }
    }
}

static void dump_tensor(const std::string & path, const ggml_tensor * t) {
    if (!t) {
        return;
    }
    std::vector<float> v;
    cfm_read_host(t, v);
    if (FILE * f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(v.data(), sizeof(float), v.size(), f);
        std::fclose(f);
    }
}

#ifdef OMNI_HAVE_T2W_DIT_COREML

static void cfm_write_from_btc(ggml_tensor * dst, const float * btc, int64_t C, int64_t T, int64_t B) {
    float * d = static_cast<float *>(dst->data);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t c = 0; c < C; ++c) {
                d[(b * T + t) * C + c] = btc[(b * T + t) * C + c];
            }
        }
    }
}

bool fmCausalConditionalCFM::run_o5_chunk_coreml(const float * mu_bct,
                                                 int64_t       T,
                                                 const float * spk_b80,
                                                 int           n_timesteps,
                                                 float         temperature,
                                                 int64_t       valid_frames,
                                                 int64_t       prompt_frames,
                                                 ggml_tensor * att_packed,
                                                 ggml_tensor * cnn_packed,
                                                 const float * x_init_bct,
                                                 std::vector<float> & mel_bct_out, bool paired) const {
    (void) temperature;
    if (!dit_coreml_ || !att_packed || !cnn_packed || !mu_bct || !spk_b80 || !x_init_bct) {
        return false;
    }
    t2w_dit_dims_t d{};
    if (t2w_dit_get_dims(dit_coreml_, &d) != 0) {
        return false;
    }
    const int64_t C     = 80;
    const int64_t L     = d.depth;
    const int64_t H     = d.num_heads;
    const int64_t D2    = 2 * d.head_dim;
    const int64_t MC    = d.max_cache_len;
    const int64_t S     = d.chunk_size;
    const int64_t BT    = d.batch;
    const int     steps = n_timesteps;
    if (BT != 2 || d.mel_channels != C || L != estimator_->depth() || H != estimator_->num_heads() ||
        steps < 1 || steps > 16) {
        return false;
    }
    if (T < 2 || T > S) {
        return false;
    }
    if (att_packed->ne[0] != D2 || att_packed->ne[2] != H * L * steps || att_packed->ne[3] != BT) {
        return false;
    }
    if (cnn_packed->ne[0] != 1024 || cnn_packed->ne[1] != 2 || cnn_packed->ne[2] != L * steps ||
        cnn_packed->ne[3] != BT) {
        return false;
    }
    const int64_t capacity = att_packed->ne[1];
    const int64_t TC       = std::min(valid_frames, capacity);
    // Hard-coded: CoreML MC must equal prompt_frames + 100; mismatch fails, no ggml fallback.
    if (capacity > MC || prompt_frames <= 0 || capacity != prompt_frames + flow::kO5EstimatorHistoryFrames ||
        TC < prompt_frames || valid_frames > capacity || T > MC) {
        return false;
    }
    static const bool timing = [] {
        const char * e = std::getenv("OMNI_T2W_DIT_TIMING");
        return e && *e && *e != '0';
    }();
    const auto t_beg = std::chrono::steady_clock::now();

    const bool att_direct = att_packed->buffer && att_packed->data &&
                            ggml_backend_buffer_is_host_addressable(att_packed->buffer);
    const bool cnn_direct = cnn_packed->buffer && cnn_packed->data &&
                            ggml_backend_buffer_is_host_addressable(cnn_packed->buffer);
    std::vector<uint8_t> att_copy, cnn_copy;
    uint8_t * att_host = nullptr;
    uint8_t * cnn_host = nullptr;
    if (att_direct) {
        att_host = static_cast<uint8_t *>(att_packed->data);
    } else {
        att_copy.resize(ggml_nbytes(att_packed));
        ggml_backend_tensor_get(att_packed, att_copy.data(), 0, att_copy.size());
        att_host = att_copy.data();
    }
    if (cnn_direct) {
        cnn_host = static_cast<uint8_t *>(cnn_packed->data);
    } else {
        cnn_copy.resize(ggml_nbytes(cnn_packed));
        ggml_backend_tensor_get(cnn_packed, cnn_copy.data(), 0, cnn_copy.size());
        cnn_host = cnn_copy.data();
    }
    const size_t a_nb[4] = { att_packed->nb[0], att_packed->nb[1], att_packed->nb[2], att_packed->nb[3] };
    const size_t c_nb[4] = { cnn_packed->nb[0], cnn_packed->nb[1], cnn_packed->nb[2], cnn_packed->nb[3] };
    if (a_nb[0] != sizeof(float) || c_nb[0] != sizeof(float)) {
        return false;
    }
    const auto t_rd = std::chrono::steady_clock::now();

    const size_t n_xt = (size_t) BT * (size_t) S * (size_t) C;
    std::vector<float> x_btc(n_xt, 0.f), mu_btc(n_xt, 0.f), cond_btc(n_xt, 0.f);
    std::vector<float> spks_btc((size_t) BT * (size_t) C, 0.f), t_h((size_t) BT, 0.f);
    std::vector<float> x_bct((size_t) C * (size_t) T);
    std::memcpy(x_bct.data(), x_init_bct, x_bct.size() * sizeof(float));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < C; ++c) {
            mu_btc[(size_t) (0 * S + t) * C + c] = mu_bct[c * T + t];
        }
    }
    for (int64_t c = 0; c < C; ++c) {
        spks_btc[c] = spk_b80[c];
    }
    const int64_t K = S + MC;
    std::vector<float> mask((size_t) L * (size_t) BT * (size_t) S * (size_t) K, 0.f);
    for (int64_t l = 0; l < L; ++l) {
        for (int64_t b = 0; b < BT; ++b) {
            for (int64_t q = 0; q < S; ++q) {
                float * row = &mask[(size_t) (((l * BT) + b) * S + q) * K];
                for (int64_t k = T; k < S; ++k) {
                    row[k] = -1e4f;
                }
                for (int64_t k = S + TC; k < K; ++k) {
                    row[k] = -1e4f;
                }
            }
        }
    }
    std::vector<float> row_select((size_t) BT * (size_t) S * 2, 0.f);
    for (int64_t b = 0; b < BT; ++b) {
        row_select[(size_t) (b * S + (T - 2)) * 2 + 0] = 1.f;
        row_select[(size_t) (b * S + (T - 1)) * 2 + 1] = 1.f;
    }

    const char * compact_env = std::getenv("OMNI_DIT_PREFIX");
    const bool compact = compact_env && !std::strcmp(compact_env, "1");
    const int64_t out_rows = compact ? T : MC;
    if (paired && (H != 8 || !att_direct || !ggml_is_contiguous(att_packed))) return false;
    const bool direct_input = paired && TC == MC && preserve_o5_prompt_ && T <= flow::kO5EstimatorHistoryFrames;
    auto plane_offset = [&](int64_t slot, int64_t b, int64_t h) -> size_t {
        return paired ? ((slot * BT + b) * H + h) * a_nb[2] : (slot * H + h) * a_nb[2] + b * a_nb[3];
    };
    if (timing) fprintf(stderr, "[pipeline] paired=%d direct=%d tc=%lld t=%lld\n",
                        int(paired), int(direct_input), (long long)TC, (long long)T);
    if (compact && timing) fprintf(stderr, "[speech] dit rows=%lld/%lld\n", (long long) T, (long long) MC);
    const size_t att_layer_elems = (size_t) BT * (size_t) H * (size_t) MC * (size_t) D2;
    const size_t cnn_layer_elems = (size_t) BT * 1024 * 2;
    std::vector<std::vector<float>> att_in_v(L), cnn_in_v(L), att_out_v(L), cnn_out_v(L);
    std::vector<const float *> att_in_p(L), cnn_in_p(L);
    std::vector<float *> att_out_p(L), cnn_out_p(L);
    for (int64_t i = 0; i < L; ++i) {
        if (!direct_input) att_in_v[i].assign(att_layer_elems, 0.f);
        cnn_in_v[i].assign(cnn_layer_elems, 0.f);
        att_out_v[i].assign(BT * H * out_rows * D2, 0.f);
        cnn_out_v[i].assign(cnn_layer_elems, 0.f);
        att_in_p[i]  = att_in_v[i].data();
        cnn_in_p[i]  = cnn_in_v[i].data();
        att_out_p[i] = att_out_v[i].data();
        cnn_out_p[i] = cnn_out_v[i].data();
    }
    std::vector<float> feat(n_xt, 0.f);
    const auto t_span = flow_cosine_timesteps(n_timesteps);
    float t_scalar = t_span[0];
    float dt       = t_span.size() > 1 ? (t_span[1] - t_span[0]) : 1.0f;
    const float cfg = inference_cfg_rate_;
    double ms_predict = 0.0;

    for (int step_idx = 1; step_idx <= steps; ++step_idx) {
        const int step = step_idx - 1;
        std::fill(x_btc.begin(), x_btc.end(), 0.f);
        for (int64_t b = 0; b < BT; ++b) {
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t c = 0; c < C; ++c) {
                    x_btc[(size_t) (b * S + t) * C + c] = x_bct[c * T + t];
                }
            }
        }
        std::fill(t_h.begin(), t_h.end(), t_scalar);

        for (int64_t l = 0; l < L; ++l) {
            const int64_t slot = (int64_t) step * L + l;
            auto & ai = att_in_v[l];
            if (direct_input) {
                att_in_p[l] = reinterpret_cast<const float *>(att_host + plane_offset(slot, 0, 0));
            }
            for (int64_t b = 0; !direct_input && b < BT; ++b) {
                for (int64_t h = 0; h < H; ++h) {
                    const uint8_t * plane = att_host + (size_t) (capacity - TC) * a_nb[1] +
                                            plane_offset(slot, b, h);
                    float * dst = &ai[(size_t) (b * H + h) * (size_t) MC * (size_t) D2];
                    if (a_nb[1] == (size_t) D2 * sizeof(float)) {
                        std::memcpy(dst, plane, (size_t) TC * (size_t) D2 * sizeof(float));
                    } else {
                        for (int64_t tc = 0; tc < TC; ++tc) {
                            std::memcpy(dst + (size_t) tc * D2, plane + (size_t) tc * a_nb[1],
                                        (size_t) D2 * sizeof(float));
                        }
                    }
                }
            }
            auto & ci = cnn_in_v[l];
            for (int64_t b = 0; b < BT; ++b) {
                for (int64_t cch = 0; cch < 1024; ++cch) {
                    const uint8_t * row = cnn_host + (size_t) cch * c_nb[0] +
                                          (size_t) slot * c_nb[2] + (size_t) b * c_nb[3];
                    ci[(size_t) (b * 1024 + cch) * 2 + 0] =
                        *reinterpret_cast<const float *>(row + 0 * c_nb[1]);
                    ci[(size_t) (b * 1024 + cch) * 2 + 1] =
                        *reinterpret_cast<const float *>(row + 1 * c_nb[1]);
                }
            }
        }

        const auto tp0 = std::chrono::steady_clock::now();
        const int rc = t2w_dit_predict_layered(dit_coreml_, x_btc.data(), mu_btc.data(), t_h.data(),
                                               spks_btc.data(), cond_btc.data(), mask.data(), row_select.data(),
                                               att_in_p.data(), att_out_p.data(), cnn_in_p.data(),
                                               cnn_out_p.data(), feat.data(), (int32_t) L, compact ? (int32_t) T : 0);
        ms_predict += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        if (rc != 0) {
            static bool warned = false;
            if (!warned) {
                fprintf(stderr, "[t2w] O5 DiT CoreML forward failed rc=%d\n", rc);
                warned = true;
            }
            return false;
        }

        for (int64_t t = 0; t < T; ++t) {
            for (int64_t c = 0; c < C; ++c) {
                const float dm = feat[(size_t) (0 * S + t) * C + c];
                const float dc = feat[(size_t) (1 * S + t) * C + c];
                x_bct[c * T + t] += dt * ((1.0f + cfg) * dm - cfg * dc);
            }
        }

        // Assumes capacity == prompt_frames + 100; keep in sync with o5_write_estimator_ranges.
        const int64_t base_off = capacity - std::min(TC + T, capacity);
        for (int64_t l = 0; l < L; ++l) {
            const int64_t slot = (int64_t) step * L + l;
            for (int64_t b = 0; b < BT; ++b) {
                for (int64_t h = 0; h < H; ++h) {
                    const size_t plane_off = plane_offset(slot, b, h);
                    if (direct_input) {
                        // Prediction has finished. Shift the live history first to
                        // preserve overlapping rows, leaving the prompt untouched.
                        auto * dst = att_host + plane_off;
                        const auto * fresh = att_out_v[l].data() + (b * H + h) * out_rows * D2;
                        std::memmove(dst + T * a_nb[1], dst, (capacity - prompt_frames - T) * a_nb[1]);
                        std::memcpy(dst, fresh, T * a_nb[1]);
                        continue;
                    }
                    // The staged CoreML input still contains the old plane, so
                    // overlapping history can be copied without another scratch buffer.
                    const size_t offset = (size_t) (b * H + h) * MC * D2;
                    auto copy_time = [&](int64_t src, int64_t dst, int64_t count) {
                        for (int64_t i = 0; i < count; ++i) {
                            const int64_t t = src + i;
                            const float * row = t < T ? att_out_v[l].data() + ((b * H + h) * out_rows + t) * D2
                                                      : att_in_v[l].data() + offset + (t - T) * D2;
                            std::memcpy(att_host + plane_off + (base_off + dst + i) * a_nb[1], row,
                                        (size_t) D2 * sizeof(float));
                        }
                    };
                    flow::o5_write_estimator_ranges(TC + T, prompt_frames, TC, preserve_o5_prompt_, copy_time);
                }
            }
            for (int64_t b = 0; b < BT; ++b) {
                for (int64_t cch = 0; cch < 1024; ++cch) {
                    uint8_t * row = cnn_host + (size_t) cch * c_nb[0] +
                                    (size_t) slot * c_nb[2] + (size_t) b * c_nb[3];
                    *reinterpret_cast<float *>(row + 0 * c_nb[1]) =
                        cnn_out_v[l][(size_t) (b * 1024 + cch) * 2 + 0];
                    *reinterpret_cast<float *>(row + 1 * c_nb[1]) =
                        cnn_out_v[l][(size_t) (b * 1024 + cch) * 2 + 1];
                }
            }
        }

        t_scalar += dt;
        if (step_idx < steps) {
            const float t_target = t_span[(size_t) step_idx];
            dt = t_span[(size_t) step_idx + 1] - t_target;
        }
    }

    const auto t_wr0 = std::chrono::steady_clock::now();
    if (!att_direct) {
        ggml_backend_tensor_set(att_packed, att_host, 0, att_copy.size());
    }
    if (!cnn_direct) {
        ggml_backend_tensor_set(cnn_packed, cnn_host, 0, cnn_copy.size());
    }
    if (timing) {
        const auto t_end = std::chrono::steady_clock::now();
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        double fp = 0.0, avail = 0.0;
#if defined(__APPLE__) && TARGET_OS_IPHONE
        struct task_vm_info info;
        mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self_, TASK_VM_INFO, (task_info_t) &info, &cnt) == KERN_SUCCESS) {
            fp = (double) info.phys_footprint / 1048576.0;
        }
        avail = (double) os_proc_available_memory() / 1048576.0;
#endif
        duplex_phase::log("dit predict=%.2f work=%.2f", ms_predict, ms(t_beg, t_end));
        fprintf(stderr,
                "[t2w-dit-timing] T=%lld L=%d H=%d steps=%d TC=%lld cap=%lld | read=%.1fms predict=%.1fms "
                "write=%.1fms total=%.1fms fp=%.0fMiB avail=%.0fMiB\n",
                (long long) T, (int) L, (int) H, steps, (long long) TC, (long long) capacity,
                ms(t_beg, t_rd), ms_predict, ms(t_wr0, t_end), ms(t_beg, t_end), fp, avail);
        fflush(stderr);
    }
    mel_bct_out = std::move(x_bct);
    return true;
}

#else

bool fmCausalConditionalCFM::run_o5_chunk_coreml(const float * mu_bct,
                                                 int64_t       T,
                                                 const float * spk_b80,
                                                 int           n_timesteps,
                                                 float         temperature,
                                                 int64_t       valid_frames,
                                                 int64_t       prompt_frames,
                                                 ggml_tensor * att_packed,
                                                 ggml_tensor * cnn_packed,
                                                 const float * x_init_bct,
                                                 std::vector<float> & mel_bct_out, bool paired) const {
    (void) mu_bct;
    (void) T;
    (void) spk_b80;
    (void) n_timesteps;
    (void) temperature;
    (void) valid_frames;
    (void) prompt_frames;
    (void) att_packed;
    (void) cnn_packed;
    (void) x_init_bct;
    (void) mel_bct_out;
    (void) paired;
    return false;
}

#endif  // OMNI_HAVE_T2W_DIT_COREML

fmCausalConditionalCFM::~fmCausalConditionalCFM() {
#ifdef OMNI_HAVE_T2W_DIT_COREML
    if (dit_coreml_) {
        t2w_dit_free(dit_coreml_);
        dit_coreml_ = nullptr;
    }
#endif
}

bool fmCausalConditionalCFM::attach_dit_coreml(const char * modelc_path) {
#ifdef OMNI_HAVE_T2W_DIT_COREML
    if (!modelc_path || !*modelc_path) {
        return false;
    }
    if (dit_coreml_) {
        return true;   // already attached
    }
    dit_coreml_ = t2w_dit_load(modelc_path);
    if (!dit_coreml_) {
        fprintf(stderr, "[t2w] DiT CoreML load failed: %s (falling back to ggml)\n", modelc_path);
        return false;
    }
    t2w_dit_dims_t d{};
    if (t2w_dit_get_dims(dit_coreml_, &d) != 0) {
        t2w_dit_free(dit_coreml_);
        dit_coreml_ = nullptr;
        return false;
    }
    if (d.depth != estimator_->depth() || d.num_heads != estimator_->num_heads() ||
        d.head_dim != estimator_->head_dim() || d.mel_channels != 80) {
        fprintf(stderr, "[t2w] DiT CoreML geometry mismatch: model(depth=%d heads=%d D=%d mels=%d) "
                        "vs runtime(depth=%d heads=%d D=%d)\n",
                d.depth, d.num_heads, d.head_dim, d.mel_channels,
                estimator_->depth(), estimator_->num_heads(), estimator_->head_dim());
        t2w_dit_free(dit_coreml_);
        dit_coreml_ = nullptr;
        return false;
    }
    fprintf(stderr, "[t2w] DiT via CoreML/ANE: %s (depth=%d chunk=%d cache=%d)\n",
            modelc_path, d.depth, d.chunk_size, d.max_cache_len);
    return true;
#else
    (void) modelc_path;
    return false;
#endif
}

// 重置流式推理状态
void fmCausalConditionalCFM::reset_stream_state() const {
    chunk_call_id_ = 0;
}
// 生成噪声张量（使用真随机数）
ggml_tensor * fmCausalConditionalCFM::deterministic_noise(ggml_context * ctx,
                                                          int64_t        C,
                                                          int64_t        T,
                                                          int64_t        B,
                                                          float          temperature,
                                                          int64_t        offset_ct) const {
    if (ctx == nullptr || C <= 0 || T <= 0 || B <= 0) {
        return nullptr;
    }
    ggml_tensor * noise = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, T, B);
    if (!ggml_get_no_alloc(ctx)) {
        float *       data  = static_cast<float *>(noise->data);
        const int64_t total = C * T * B;
        // 🔧 使用真随机数替代周期性伪噪声，避免音频伪影
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (int64_t i = 0; i < total; ++i) {
            data[i] = temperature * dist(noise_gen_);
        }
    }
    return noise;
}
// 生成填充常数时间步的张量
ggml_tensor * fmCausalConditionalCFM::build_timestep_tensor(ggml_context * ctx, int64_t B_total, float t_value) {
    if (ctx == nullptr || B_total <= 0) {
        return nullptr;
    }
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, B_total);
    if (!ggml_get_no_alloc(ctx)) {
        float * data = static_cast<float *>(t->data);
        for (int64_t i = 0; i < B_total; ++i) {
            data[i] = t_value;
        }
    }
    return t;
}
// 构建 CFM 推理计算图
ggml_tensor * fmCausalConditionalCFM::build_forward_graph(ggml_context * ctx,
                                                          ggml_tensor *  mu,
                                                          ggml_tensor *  mask,
                                                          ggml_tensor *  spks,
                                                          ggml_tensor *  cond,
                                                          int            n_timesteps,
                                                          float          temperature) const {
    if (ctx == nullptr || estimator_ == nullptr || mu == nullptr) {
        return nullptr;
    }
    const int64_t C = mu->ne[0];
    const int64_t T = mu->ne[1];
    const int64_t B = mu->ne[2];
    ggml_tensor * x = deterministic_noise(ctx, C, T, B, temperature, 0);
    ggml_set_name(x, "fm_cfm_noise_forward");
    ggml_tensor * zeros_mu = ggml_scale(ctx, mu, 0.0f);
    ggml_tensor * mu_in    = ggml_concat(ctx, mu, zeros_mu, 2);
    ggml_set_name(mu_in, "fm_cfm_mu_in_forward");
    ggml_tensor * spks_in = nullptr;
    if (spks != nullptr) {
        const int n_dims = ggml_n_dims(spks);
        if (n_dims == 2) {
            const int64_t B_spk = spks->ne[1];
            ggml_tensor * zeros_spk = ggml_scale(ctx, spks, 0.0f);
            spks_in                 = ggml_concat(ctx, spks, zeros_spk, 1);
        } else if (n_dims == 3) {
            const int64_t one   = spks->ne[1];
            const int64_t B_spk = spks->ne[2];
            ggml_tensor * zeros_spk = ggml_scale(ctx, spks, 0.0f);
            spks_in                 = ggml_concat(ctx, spks, zeros_spk, 2);
        } else if (n_dims == 1) {
            ggml_tensor * zeros_spk = ggml_scale(ctx, spks, 0.0f);
            spks_in = ggml_concat(ctx, spks, zeros_spk, 1);
        }
    }
    ggml_tensor * cond_in = nullptr;
    if (cond != nullptr) {
        ggml_tensor * zeros_cond = ggml_scale(ctx, cond, 0.0f);
        cond_in                  = ggml_concat(ctx, cond, zeros_cond, 2);
        ggml_set_name(cond_in, "fm_cfm_cond_in_forward");
    }
    ggml_tensor * mask_in = nullptr;
    if (mask != nullptr) {
        mask_in = ggml_concat(ctx, mask, mask, 2);
    }
    const auto t_span = flow_cosine_timesteps(n_timesteps);
    const int steps = n_timesteps > 0 ? n_timesteps : 1;
    float t_scalar = t_span[0];
    float dt       = t_span.size() > 1 ? (t_span[1] - t_span[0]) : 1.0f;
    const int64_t B_total = 2 * B;
    for (int step_idx = 1; step_idx <= steps; ++step_idx) {
        ggml_tensor * x_in = ggml_concat(ctx, x, x, 2);
        ggml_tensor * t_in = build_timestep_tensor(ctx, B_total, t_scalar);
        {
            char name_buf[64];
            std::snprintf(name_buf, sizeof(name_buf), "fm_cfm_t_in_forward_step%d", step_idx - 1);
            ggml_set_name(t_in, name_buf);
        }
        ggml_tensor * dphi_all = estimator_->build_forward_graph(ctx, x_in, mask_in, mu_in, t_in, spks_in, cond_in);
        ggml_tensor * dphi_main = ggml_view_3d(ctx, dphi_all, C, T, B, dphi_all->nb[1], dphi_all->nb[2], 0);
        const size_t  offset_cfg = static_cast<size_t>(B) * dphi_all->nb[2];
        ggml_tensor * dphi_cfg   = ggml_view_3d(ctx, dphi_all, C, T, B, dphi_all->nb[1], dphi_all->nb[2], offset_cfg);
        const float   cfg       = inference_cfg_rate_;
        ggml_tensor * term_main = ggml_scale(ctx, dphi_main, 1.0f + cfg);
        ggml_tensor * term_cfg  = ggml_scale(ctx, dphi_cfg, cfg);
        ggml_tensor * dphi      = ggml_sub(ctx, term_main, term_cfg);
        ggml_tensor * dphi_scaled = ggml_scale(ctx, dphi, dt);
        x                         = ggml_add(ctx, x, dphi_scaled);
        t_scalar += dt;
        if (step_idx < steps) {
            const float t_target = t_span[static_cast<std::size_t>(step_idx)];
            dt                   = t_span[static_cast<std::size_t>(step_idx + 1)] - t_target;
        }
    }
    return x;
}
ggml_tensor * fmCausalConditionalCFM::build_forward_chunk_graph(ggml_context * ctx, ggml_tensor * mu,
                                                                ggml_tensor * spks, ggml_tensor * cond, int n_timesteps,
                                                                float temperature, const fmCFMCache * cache_in,
                                                                fmCFMCache * cache_out, ggml_cgraph * step_graph,
                                                                int64_t prompt_frames) const {
    if (ctx == nullptr || estimator_ == nullptr || mu == nullptr) {
        if (cache_out) {
            cache_out->clear();
        }
        return nullptr;
    }
    const int64_t C = mu->ne[0];
    const int64_t T = mu->ne[1];
    const int64_t B = mu->ne[2];
    const int depth = estimator_->depth();
    const int H     = estimator_->num_heads();
    const int D     = estimator_->head_dim();
    const int64_t B_total = 2 * B;
    fmCFMCache destination;
    if (step_graph) {
        if (!cache_out || !cache_out->cnn_cache || !cache_out->att_cache || prompt_frames <= 0) {
            return nullptr;
        }
        destination = *cache_out;
    }
    ggml_tensor * att_cache_packed = (cache_in != nullptr ? cache_in->att_cache : nullptr);
    ggml_tensor * cnn_cache_packed = (cache_in != nullptr ? cache_in->cnn_cache : nullptr);
    int64_t last_att_len = 0;
    if (att_cache_packed != nullptr) {
        last_att_len = att_cache_packed->ne[1];
    }
    const int64_t offset_ct = last_att_len * C * B;
    ggml_tensor * x = deterministic_noise(ctx, C, T, B, temperature, offset_ct);
    const int call_id = chunk_call_id_++;
    {
        char name_buf[64];
        std::snprintf(name_buf, sizeof(name_buf), "fm_cfm_noise_chunk%d", call_id);
        ggml_set_name(x, name_buf);
    }
    ggml_tensor * zeros_mu = ggml_scale(ctx, mu, 0.0f);
    ggml_tensor * mu_in    = ggml_concat(ctx, mu, zeros_mu, 2);
    if (cnn_cache_packed == nullptr && att_cache_packed == nullptr) {
        ggml_set_name(mu_in, "fm_cfm_mu_in_chunk0");
    }
    ggml_tensor * spks_in = nullptr;
    if (spks != nullptr) {
        const int n_dims = ggml_n_dims(spks);
        if (n_dims == 2) {
            const int64_t B_spk = spks->ne[1];
            ggml_tensor * zeros_spk = ggml_scale(ctx, spks, 0.0f);
            spks_in                 = ggml_concat(ctx, spks, zeros_spk, 1);
        } else if (n_dims == 3) {
            const int64_t one   = spks->ne[1];
            const int64_t B_spk = spks->ne[2];
            ggml_tensor * zeros_spk = ggml_scale(ctx, spks, 0.0f);
            spks_in                 = ggml_concat(ctx, spks, zeros_spk, 2);
        } else if (n_dims == 1) {
            ggml_tensor * zeros_spk = ggml_scale(ctx, spks, 0.0f);
            spks_in                 = ggml_concat(ctx, spks, zeros_spk, 1);
        }
    }
    ggml_tensor * cond_in = nullptr;
    if (cond != nullptr) {
        ggml_tensor * zeros_cond = ggml_scale(ctx, cond, 0.0f);
        cond_in                  = ggml_concat(ctx, cond, zeros_cond, 2);
    }
    const auto t_span = flow_cosine_timesteps(n_timesteps);
    const int steps = n_timesteps > 0 ? n_timesteps : 1;
    if (std::getenv("OMNI_T2W_CACHE_DEBUG") && cache_in != nullptr) {
        static bool once = false;
        if (!once) {
            once = true;
            auto shape = [](const ggml_tensor * t) {
                if (!t) return std::string("(null)");
                char buf[96];
                std::snprintf(buf, sizeof(buf), "[%lld,%lld,%lld,%lld]",
                              (long long) t->ne[0], (long long) t->ne[1],
                              (long long) t->ne[2], (long long) t->ne[3]);
                return std::string(buf);
            };
            fprintf(stderr, "[t2w-cache] att=%s cnn=%s steps=%d depth=%d H=%d D=%d B=%lld prompt=%lld T=%lld\n",
                    shape(att_cache_packed).c_str(), shape(cnn_cache_packed).c_str(),
                    steps, depth, H, D, (long long) B, (long long) prompt_frames, (long long) T);
            fflush(stderr);
        }
    }
    float t_scalar = t_span[0];
    float dt       = t_span.size() > 1 ? (t_span[1] - t_span[0]) : 1.0f;
    if (cache_out != nullptr) {
        cache_out->clear();
    }
    ggml_tensor * new_att_cache_packed = nullptr;
    ggml_tensor * new_cnn_cache_packed = nullptr;
    // Opt #1: 在 ODE N 步循环外预先构建 cond_cat = [mu_in ⊕ spks_in(广播) ⊕ cond_in]。
    // 5 步循环共享同一个 cond_cat 指针，ggml graph 只算 1 次，节省 (N-1)*2 个 concat 节点。
    // 严格等价于原 fmDiT::build_forward_chunk_graph 内部的 L1457-1464 concat 链。
    ggml_tensor * cond_cat = estimator_->build_cond_cat(ctx, mu_in, spks_in, cond_in, T, B_total);
    if (cond_cat == nullptr) {
        // 理论上只有 mu_in == nullptr 才会返回 nullptr，这里 mu 前面已 early-return 过了
        return nullptr;
    }
    ggml_set_name(cond_cat, "fm_cfm_cond_cat_shared");
    //      一次合并，避免原先每步都 concat(prev, step) 的 O(steps²) 拷贝。
    std::vector<ggml_tensor *> all_step_att_packs;
    std::vector<ggml_tensor *> all_step_cnn_packs;
    all_step_att_packs.reserve((std::size_t) steps);
    all_step_cnn_packs.reserve((std::size_t) steps);
    for (int step_idx = 1; step_idx <= steps; ++step_idx) {
        const int     step = step_idx - 1;
        ggml_tensor * x_in = ggml_concat(ctx, x, x, 2);
        ggml_tensor * t_in = build_timestep_tensor(ctx, B_total, t_scalar);
        {
            char name_buf[80];
            std::snprintf(name_buf, sizeof(name_buf), "fm_cfm_t_in_chunk%d_step%d", call_id, step);
            ggml_set_name(t_in, name_buf);
        }
        std::vector<ggml_tensor *> prev_cnn_cache;
        std::vector<ggml_tensor *> prev_att_cache;
        prev_cnn_cache.assign((std::size_t) depth, nullptr);
        prev_att_cache.assign((std::size_t) depth, nullptr);
        if (att_cache_packed != nullptr) {
            const int64_t t_cache = last_att_len;
            for (int bi = 0; bi < depth; ++bi) {
                prev_att_cache[(std::size_t) bi] =
                    fm_cfm_view_att_cache_packed(ctx, att_cache_packed, D, H, t_cache, B_total, step, depth, bi);
            }
        }
        if (cnn_cache_packed != nullptr) {
            const int64_t C_cache = cnn_cache_packed->ne[0];
            const int64_t pad     = cnn_cache_packed->ne[1];
            for (int bi = 0; bi < depth; ++bi) {
                prev_cnn_cache[(std::size_t) bi] =
                    fm_cfm_view_cnn_cache_packed(ctx, cnn_cache_packed, C_cache, pad, B_total, step, depth, bi);
            }
        }
        std::vector<ggml_tensor *> new_cnn_vec;
        std::vector<ggml_tensor *> new_att_vec;
        ggml_tensor * dphi_all = nullptr;
        if (!dphi_all) {
            dphi_all = estimator_->build_forward_chunk_graph_pre(
                ctx, x_in, cond_cat, t_in, prev_cnn_cache, prev_att_cache, new_cnn_vec, new_att_vec);
        }
        ggml_tensor * dphi_main = ggml_view_3d(ctx, dphi_all, C, T, B, dphi_all->nb[1], dphi_all->nb[2], 0);
        const size_t  offset_cfg = static_cast<size_t>(B) * dphi_all->nb[2];
        ggml_tensor * dphi_cfg   = ggml_view_3d(ctx, dphi_all, C, T, B, dphi_all->nb[1], dphi_all->nb[2], offset_cfg);
        const float   cfg       = inference_cfg_rate_;
        ggml_tensor * term_main = ggml_scale(ctx, dphi_main, 1.0f + cfg);
        ggml_tensor * term_cfg  = ggml_scale(ctx, dphi_cfg, cfg);
        ggml_tensor * dphi      = ggml_sub(ctx, term_main, term_cfg);
        ggml_tensor * dphi_scaled = ggml_scale(ctx, dphi, dt);
        x                         = ggml_add(ctx, x, dphi_scaled);
        if (step_graph) {
            ggml_build_forward_expand(step_graph, x);
            for (int layer = 0; layer < depth; ++layer) {
                o5_write_estimator_cache_layer(ctx, step_graph, destination, prev_att_cache[layer], new_att_vec[layer],
                                               new_cnn_vec[layer], step, depth, layer, prompt_frames, preserve_o5_prompt_);
            }
        } else if (cache_out != nullptr) {
            // 1.B: 在 ggml 中 concat 会新分配并 memcpy 两个 operand，
            //      之前的顺序累加 (ggml_concat(acc, x_i)) 是 O(N²) 字节拷贝。
            //      这里用 pairwise tree-concat 把总拷贝量降到 O(N log N)。
            //      同时彻底去掉 concat 之后多余的 ggml_cont（concat 已产出连续 tensor）。
            auto tree_concat = [&](std::vector<ggml_tensor *> parts, int dim) -> ggml_tensor * {
                while (parts.size() > 1) {
                    std::vector<ggml_tensor *> next;
                    next.reserve((parts.size() + 1) / 2);
                    for (std::size_t i = 0; i < parts.size(); i += 2) {
                        if (i + 1 < parts.size()) {
                            next.push_back(ggml_concat(ctx, parts[i], parts[i + 1], dim));
                        } else {
                            next.push_back(parts[i]);
                        }
                    }
                    parts.swap(next);
                }
                return parts.empty() ? nullptr : parts.front();
            };
            ggml_tensor * step_att_pack = tree_concat(new_att_vec, 2);
            all_step_att_packs.push_back(step_att_pack);
            const int64_t              C_cache = new_cnn_vec[0]->ne[0];
            const int64_t              pad     = new_cnn_vec[0]->ne[1];
            std::vector<ggml_tensor *> cnn_parts;
            cnn_parts.reserve(new_cnn_vec.size());
            for (auto * cc : new_cnn_vec) {
                cnn_parts.push_back(fm_cfm_cnn_slot_to_4d(ctx, cc, C_cache, pad, B_total));
            }
            ggml_tensor * step_cnn_pack = tree_concat(cnn_parts, 2);
            all_step_cnn_packs.push_back(step_cnn_pack);
        }
        t_scalar += dt;
        if (step_idx < steps) {
            const float t_target = t_span[static_cast<std::size_t>(step_idx)];
            dt                   = t_span[static_cast<std::size_t>(step_idx + 1)] - t_target;
        }
    }
    if (cache_out != nullptr) {
        // 1.B: 循环结束后一次性 tree-concat 所有 step 的 pack。
        auto tree_concat_outer = [&](std::vector<ggml_tensor *> parts, int dim) -> ggml_tensor * {
            while (parts.size() > 1) {
                std::vector<ggml_tensor *> next;
                next.reserve((parts.size() + 1) / 2);
                for (std::size_t i = 0; i < parts.size(); i += 2) {
                    if (i + 1 < parts.size()) {
                        next.push_back(ggml_concat(ctx, parts[i], parts[i + 1], dim));
                    } else {
                        next.push_back(parts[i]);
                    }
                }
                parts.swap(next);
            }
            return parts.empty() ? nullptr : parts.front();
        };
        new_att_cache_packed = step_graph ? destination.att_cache : tree_concat_outer(all_step_att_packs, 2);
        new_cnn_cache_packed = step_graph ? destination.cnn_cache : tree_concat_outer(all_step_cnn_packs, 2);
        cache_out->n_time    = steps;
        cache_out->depth     = depth;
        cache_out->num_heads = H;
        cache_out->head_dim = D;
        cache_out->cnn_cache = new_cnn_cache_packed;
        cache_out->att_cache = new_att_cache_packed;
    }
    return x;
}

fmCausalConv1d::fmCausalConv1d(int in_channels, int out_channels, int kernel_size) :
    in_channels_(in_channels),
    out_channels_(out_channels),
    kernel_size_(kernel_size) {}
// 绑定卷积层参数
void fmCausalConv1d::set_parameters(fmMatrixWeight weight, ggml_tensor * bias) {
    weight_ = weight.weight;
    tiles_  = weight.tiles;
    bias_   = bias;
}
// 构建整段卷积计算图
ggml_tensor * fmCausalConv1d::build_forward_graph(ggml_context * ctx, ggml_tensor * x) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    const int64_t T     = x->ne[1];
    const int64_t B     = x->ne[2];
    const int64_t K     = weight_->ne[0];
    const int64_t Cin_w = weight_->ne[1];
    const int64_t Cout  = weight_->ne[2];
    ggml_tensor * x_tcb = ggml_permute(ctx, x, 1, 0, 2, 3);
    x_tcb               = ggml_cont(ctx, x_tcb);
    const int     pad_left = static_cast<int>(K - 1);
    ggml_tensor * x_pad    = ggml_pad_ext(ctx, x_tcb, pad_left, 0, 0, 0, 0, 0, 0, 0);
    ggml_tensor * col = ggml_im2col(ctx, weight_, x_pad, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    ggml_tensor * col_2d = ggml_reshape_2d(ctx, col, K * Cin_w, T * B);
    ggml_tensor * w_2d = ggml_reshape_2d(ctx, weight_, K * Cin_w, Cout);
    ggml_tensor * mm = ggml_mul_mat(ctx, w_2d, col_2d);
    ggml_tensor * y = ggml_reshape_3d(ctx, mm, Cout, T, B);
    if (bias_ != nullptr) {
        ggml_tensor * bias_broadcast = ggml_reshape_3d(ctx, bias_, Cout, 1, 1);
        y                            = ggml_add(ctx, y, bias_broadcast);
    }
    return y;
}
// 构建分块卷积并更新缓存
ggml_tensor * fmCausalConv1d::build_forward_chunk_graph(ggml_context * ctx,
                                                        ggml_tensor *  x,
                                                        ggml_tensor *  cnn_cache,
                                                        ggml_tensor ** new_cache,
                                                        bool           o5_direct) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    const int64_t Cin   = x->ne[0];
    const int64_t dt    = x->ne[1];
    const int64_t B     = x->ne[2];
    const int64_t K     = weight_->ne[0];
    const int64_t Cin_w = weight_->ne[1];
    const int64_t Cout  = weight_->ne[2];
    const int64_t pad   = kernel_size_ - 1;
    ggml_tensor * cache_in = cnn_cache;
    if (cache_in == nullptr) {
        ggml_tensor * zero_x = ggml_scale(ctx, x, 0.0f);
        ggml_tensor * zero_x_pad = zero_x;
        if (dt < pad) {
            const int rp1 = (int) (pad - dt);
            zero_x_pad    = ggml_pad_ext(ctx, zero_x, 0, 0, 0, rp1, 0, 0, 0, 0);
        }
        cache_in = ggml_view_3d(ctx, zero_x_pad, Cin, pad, B, zero_x_pad->nb[1], zero_x_pad->nb[2], 0);
    }
    if (o5_direct && dt >= pad) {
        // [cache, x] time-major in one concat from the strided views; the new cache is
        // simply x's last pad frames (dt >= pad), left as a view for the caller to pack.
        ggml_tensor * x_cat_tcb =
            ggml_concat(ctx, ggml_permute(ctx, cache_in, 1, 0, 2, 3), ggml_permute(ctx, x, 1, 0, 2, 3), 0);
        ggml_tensor * col    = ggml_im2col(ctx, weight_, x_cat_tcb, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
        ggml_tensor * col_2d = ggml_reshape_2d(ctx, col, K * Cin_w, dt * B);
        ggml_tensor * w_2d   = ggml_reshape_2d(ctx, weight_, K * Cin_w, Cout);
        ggml_tensor * mm     = ggml_mul_mat(ctx, w_2d, col_2d);
        if (tiles_) {
            ggml_mul_mat_set_f16_tiles(mm, tiles_);
        }
        ggml_tensor * y = ggml_reshape_3d(ctx, mm, Cout, dt, B);
        if (bias_ != nullptr) {
            y = ggml_add(ctx, y, ggml_reshape_3d(ctx, bias_, Cout, 1, 1));
        }
        if (new_cache != nullptr) {
            *new_cache =
                ggml_view_3d(ctx, x, Cin, pad, B, x->nb[1], x->nb[2], x->nb[1] * static_cast<size_t>(dt - pad));
        }
        return y;
    }
    // Both convolution and cache writeback consume the same [channel,time,batch] sequence.
    auto * joined = ggml_concat(ctx, cache_in, x, 1);
    auto * x_cat_tcb = ggml_cont(ctx, ggml_permute(ctx, joined, 1, 0, 2, 3));
    ggml_tensor * col = ggml_im2col(ctx, weight_, x_cat_tcb, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    ggml_tensor * col_2d = ggml_reshape_2d(ctx, col, K * Cin_w, dt * B);
    ggml_tensor * w_2d = ggml_reshape_2d(ctx, weight_, K * Cin_w, Cout);
    ggml_tensor * mm = ggml_mul_mat(ctx, w_2d, col_2d);
    if (tiles_) {
        ggml_mul_mat_set_f16_tiles(mm, tiles_);
    }
    ggml_tensor * y = ggml_reshape_3d(ctx, mm, Cout, dt, B);
    if (bias_ != nullptr) {
        ggml_tensor * bias_broadcast = ggml_reshape_3d(ctx, bias_, Cout, 1, 1);
        y                            = ggml_add(ctx, y, bias_broadcast);
    }
    if (new_cache != nullptr) {
        *new_cache = ggml_view_3d(ctx, joined, Cin, pad, B, joined->nb[1], joined->nb[2], dt * joined->nb[1]);
    }
    return y;
}
fmCausalConvBlock::fmCausalConvBlock(int in_channels, int out_channels, int kernel_size) :
    in_channels_(in_channels),
    out_channels_(out_channels),
    kernel_size_(kernel_size),
    transpose_ctb_btc_(0, 2),
    transpose_btc_ctb_(0, 2) {}
fmCausalConvBlock::~fmCausalConvBlock() {
    delete conv1_;
    delete conv2_;
}
// 绑定卷积块参数
void fmCausalConvBlock::set_parameters(fmMatrixWeight conv1_weight,
                                       ggml_tensor * conv1_bias,
                                       fmMatrixWeight conv2_weight,
                                       ggml_tensor * conv2_bias,
                                       ggml_tensor * ln_weight,
                                       ggml_tensor * ln_bias) {
    if (conv1_ == nullptr) {
        conv1_ = new fmCausalConv1d(in_channels_, out_channels_, kernel_size_);
    }
    if (conv2_ == nullptr) {
        conv2_ = new fmCausalConv1d(out_channels_, out_channels_, kernel_size_);
    }
    conv1_->set_parameters(conv1_weight, conv1_bias);
    conv2_->set_parameters(conv2_weight, conv2_bias);
    ln_weight_ = ln_weight;
    ln_bias_   = ln_bias;
}
// 构建卷积块计算图
ggml_tensor * fmCausalConvBlock::build_forward_graph(ggml_context * ctx, ggml_tensor * x, ggml_tensor * mask) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    ggml_tensor * cur = x;
    auto apply_mask_with_transpose = [&](ggml_tensor * tensor) -> ggml_tensor * {
        ggml_tensor * tensor_btc = transpose_ctb_btc_.build_forward_graph(ctx, tensor);
        ggml_tensor * mask_btc   = transpose_ctb_btc_.build_forward_graph(ctx, mask);
        ggml_tensor * masked_btc = ggml_mul(ctx, tensor_btc, mask_btc);
        return transpose_btc_ctb_.build_forward_graph(ctx, masked_btc);
    };
    if (mask != nullptr) {
        cur = apply_mask_with_transpose(cur);
    }
    cur = conv1_->build_forward_graph(ctx, cur);
    constexpr float kLnEps = 1e-5f;
    cur                    = build_layer_norm(ctx, cur, ln_weight_, ln_bias_, kLnEps);
    cur                    = build_mish(ctx, cur);
    cur = conv2_->build_forward_graph(ctx, cur);
    if (mask != nullptr) {
        cur = apply_mask_with_transpose(cur);
    }
    return cur;
}
// 构建分块卷积块并更新缓存
ggml_tensor * fmCausalConvBlock::build_forward_chunk_graph(ggml_context * ctx,
                                                           ggml_tensor *  x,
                                                           ggml_tensor *  cnn_cache,
                                                           ggml_tensor ** new_cnn_cache) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    const int64_t Cin  = in_channels_;
    const int64_t Cout = out_channels_;
    const int64_t dt   = x->ne[1];
    const int64_t B    = x->ne[2];
    const int64_t pad  = kernel_size_ - 1;
    (void) dt;
    ggml_tensor * cache1 = nullptr;
    ggml_tensor * cache2 = nullptr;
    if (cnn_cache != nullptr) {
        const size_t nb0 = cnn_cache->nb[0];
        const size_t nb1 = cnn_cache->nb[1];
        const size_t nb2 = cnn_cache->nb[2];
        cache1 = ggml_view_3d(ctx, cnn_cache, Cin, pad, B, nb1, nb2, 0);
        const size_t offset2 = nb0 * static_cast<size_t>(Cin);
        cache2               = ggml_view_3d(ctx, cnn_cache, Cout, pad, B, nb1, nb2, offset2);
    } else {
        cache1 = nullptr;
        cache2 = nullptr;
    }
    ggml_tensor * new_cache1 = nullptr;
    ggml_tensor * cur        = conv1_->build_forward_chunk_graph(ctx, x, cache1, &new_cache1, o5_direct_);
    constexpr float kLnEps = 1e-5f;
    cur                    = build_layer_norm(ctx, cur, ln_weight_, ln_bias_, kLnEps);
    cur                    = build_mish(ctx, cur);
    ggml_tensor * new_cache2 = nullptr;
    cur                      = conv2_->build_forward_chunk_graph(ctx, cur, cache2, &new_cache2, o5_direct_);
    if (new_cnn_cache != nullptr) {
        ggml_tensor * merged_cache = ggml_concat(ctx, new_cache1, new_cache2, 0);
        *new_cnn_cache             = merged_cache;
    }
    return cur;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
static thread_local fmDebugContext g_fm_debug_ctx;
void fm_debug_set_context(int call_id, int step, int block) {
    g_fm_debug_ctx.call_id = call_id;
    g_fm_debug_ctx.step    = step;
    g_fm_debug_ctx.block   = block;
}
void fm_debug_clear_context() {
    g_fm_debug_ctx.call_id = -1;
    g_fm_debug_ctx.step    = -1;
    g_fm_debug_ctx.block   = -1;
}
fmDebugContext fm_debug_get_context() {
    return g_fm_debug_ctx;
}
// 构建线性层计算
ggml_tensor * build_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, ggml_tensor * bias) {
    return build_linear(ctx, x, {weight, nullptr}, bias);
}
// 构建 layer norm 计算
ggml_tensor * build_layer_norm(ggml_context * ctx,
                               ggml_tensor *  x,
                               ggml_tensor *  weight,
                               ggml_tensor *  bias,
                               float          eps) {
    if (x == nullptr) {
        return nullptr;
    }
    ggml_tensor * cur = ggml_norm(ctx, x, eps);
    if (weight != nullptr) {
        cur = ggml_mul(ctx, cur, weight);
    }
    if (bias != nullptr) {
        cur = ggml_add(ctx, cur, bias);
    }
    return cur;
}
ggml_tensor * build_mish(ggml_context * ctx, ggml_tensor * x) {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    // mish(x) = x * tanh(softplus(x)). Use the existing unary ops instead of
    // hand-building softplus from sub/exp/exp/add/log: 3 kernels instead of 7.
    ggml_tensor * softplus_x    = ggml_softplus(ctx, x);
    ggml_tensor * tanh_softplus = ggml_tanh(ctx, softplus_x);
    return ggml_mul(ctx, x, tanh_softplus);
}
ggml_tensor * build_modulate(ggml_context * ctx, ggml_tensor * x, ggml_tensor * shift, ggml_tensor * scale) {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    ggml_tensor * cur = x;
    if (scale != nullptr) {
        ggml_tensor * scaled = ggml_mul(ctx, x, scale);
        cur                  = ggml_add(ctx, cur, scaled);
    }
    if (shift != nullptr) {
        cur = ggml_add(ctx, cur, shift);
    }
    return cur;
}
ggml_tensor * build_silu(ggml_context * ctx, ggml_tensor * x) {
    if (x == nullptr) {
        return nullptr;
    }
    return ggml_silu(ctx, x);
}
ggml_tensor * build_gelu(ggml_context * ctx, ggml_tensor * x) {
    if (x == nullptr) {
        return nullptr;
    }
    return ggml_gelu(ctx, x);
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
// 把 spks 扩展到时间维
ggml_tensor * fm_dit_broadcast_spks_over_time(ggml_context * ctx, ggml_tensor * spks, int64_t T, int64_t B) {
    if (ctx == nullptr || spks == nullptr) {
        return nullptr;
    }
    const int     n_dims  = ggml_n_dims(spks);
    ggml_tensor * spks_3d = nullptr;
    if (n_dims == 2) {
        spks_3d = ggml_reshape_3d(ctx, spks, spks->ne[0], 1, spks->ne[1]);
    } else if (n_dims == 3) {
        if (spks->ne[1] == 1 || spks->ne[1] == T) {
            spks_3d = spks;
        } else {
        }
    } else {
    }
    if (spks_3d->ne[1] == T) {
        return spks_3d;
    }
    const int64_t C_spk = spks_3d->ne[0];
    ggml_tensor * tmpl  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C_spk, T, B);
    return ggml_repeat(ctx, spks_3d, tmpl);
}
}  // namespace
fmDiT::fmDiT(int   in_channels,
             int   out_channels,
             float mlp_ratio,
             int   depth,
             int   num_heads,
             int   head_dim,
             int   hidden_size) :
    in_channels_(in_channels),
    out_channels_(out_channels),
    mlp_ratio_(mlp_ratio),
    depth_(depth),
    num_heads_(num_heads),
    head_dim_(head_dim),
    hidden_size_(hidden_size) {
    t_embedder_ = new fmTimestepEmbedder(hidden_size_, 256);
    blocks_.reserve(static_cast<std::size_t>(depth_));
    for (int i = 0; i < depth_; ++i) {
        blocks_.push_back(new fmDiTBlock(hidden_size_, num_heads_, head_dim_, mlp_ratio_));
    }
    final_layer_ = new fmFinalLayer(hidden_size_, out_channels_);
}
fmDiT::~fmDiT() {
    delete t_embedder_;
    t_embedder_ = nullptr;
    for (fmDiTBlock * blk : blocks_) {
        delete blk;
    }
    blocks_.clear();
    delete final_layer_;
    final_layer_ = nullptr;
}
// 绑定 DiT 输入投影参数
void fmDiT::set_parameters(ggml_tensor * in_proj_weight, ggml_tensor * in_proj_bias) {
    in_proj_weight_ = in_proj_weight;
    in_proj_bias_   = in_proj_bias;
}
ggml_tensor * fmDiT::build_time_embedding(ggml_context * ctx, ggml_tensor * time) const {
    auto * embed = t_embedder_->build_forward_graph(ctx, time);
    return ggml_reshape_3d(ctx, embed, hidden_size_, 1, embed->ne[1]);
}

ggml_tensor * fmDiT::build_blocks_forward_graph(ggml_context * ctx,
                                                ggml_tensor *  x,
                                                ggml_tensor *  t_embed,
                                                ggml_tensor *  attn_mask) const {
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    (void) B;
    ggml_tensor * x_hidden = build_linear(ctx, x, in_proj_weight_, in_proj_bias_);
    ggml_set_name(x_hidden, "fm_dit_x_after_in_proj");
    for (fmDiTBlock * blk : blocks_) {
        x_hidden = blk->build_forward_graph(ctx, x_hidden, t_embed, attn_mask);
    }
    ggml_set_name(x_hidden, "fm_dit_x_after_blocks");
    ggml_tensor * y = final_layer_->build_forward_graph(ctx, x_hidden, t_embed);
    ggml_set_name(y, "fm_dit_y");
    return y;
}
// 构建 DiT 前向计算图
ggml_tensor * fmDiT::build_forward_graph(ggml_context * ctx,
                                         ggml_tensor *  x,
                                         ggml_tensor *  mask,
                                         ggml_tensor *  mu,
                                         ggml_tensor *  t,
                                         ggml_tensor *  spks,
                                         ggml_tensor *  cond) const {
    if (ctx == nullptr || x == nullptr || mu == nullptr || t == nullptr) {
        return nullptr;
    }
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    (void) B;
    ggml_tensor * t_embed_3d = build_time_embedding(ctx, t);
    ggml_set_name(t_embed_3d, "fm_dit_t_embed");
    ggml_tensor * x_cat = ggml_concat(ctx, x, mu, 0);
    ggml_set_name(x_cat, "fm_dit_x_cat");
    if (spks != nullptr) {
        ggml_tensor * spks_bt = fm_dit_broadcast_spks_over_time(ctx, spks, T, t_embed_3d->ne[2]);
        x_cat                 = ggml_concat(ctx, x_cat, spks_bt, 0);
    }
    if (cond != nullptr) {
        x_cat = ggml_concat(ctx, x_cat, cond, 0);
    }
    return build_blocks_forward_graph(ctx, x_cat, t_embed_3d, mask);
}
ggml_tensor * fmDiT::build_blocks_forward_chunk_graph(ggml_context *                     ctx,
                                                      ggml_tensor *                      x,
                                                      ggml_tensor *                      t_embed,
                                                      ggml_tensor *                      mask,
                                                      const std::vector<ggml_tensor *> & prev_cnn_cache,
                                                      const std::vector<ggml_tensor *> & prev_att_cache,
                                                      std::vector<ggml_tensor *> &       new_cnn_cache,
                                                      std::vector<ggml_tensor *> &       new_att_cache) const {
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    (void) B;
    new_cnn_cache.clear();
    new_att_cache.clear();
    new_cnn_cache.reserve(blocks_.size());
    new_att_cache.reserve(blocks_.size());
    ggml_tensor * x_hidden = build_linear(ctx, x, in_proj_weight_, in_proj_bias_);
    for (std::size_t i = 0; i < blocks_.size(); ++i) {
        fmDiTBlock *  blk      = blocks_[i];
        ggml_tensor * prev_cnn = nullptr;
        ggml_tensor * prev_att = nullptr;
        if (i < prev_cnn_cache.size()) {
            prev_cnn = prev_cnn_cache[i];
        }
        if (i < prev_att_cache.size()) {
            prev_att = prev_att_cache[i];
        }
        ggml_tensor * this_new_cnn = nullptr;
        ggml_tensor * this_new_att = nullptr;
        x_hidden = blk->build_forward_chunk_graph(ctx, x_hidden, t_embed, prev_cnn, prev_att, mask, &this_new_cnn,
                                                  &this_new_att);
        new_cnn_cache.push_back(this_new_cnn);
        new_att_cache.push_back(this_new_att);
    }
    ggml_tensor * y = final_layer_->build_forward_graph(ctx, x_hidden, t_embed);
    return y;
}
// 构建 DiT 分块前向并更新缓存
ggml_tensor * fmDiT::build_forward_chunk_graph(ggml_context *                     ctx,
                                               ggml_tensor *                      x,
                                               ggml_tensor *                      mu,
                                               ggml_tensor *                      t,
                                               ggml_tensor *                      spks,
                                               ggml_tensor *                      cond,
                                               const std::vector<ggml_tensor *> & prev_cnn_cache,
                                               const std::vector<ggml_tensor *> & prev_att_cache,
                                               std::vector<ggml_tensor *> &       new_cnn_cache,
                                               std::vector<ggml_tensor *> &       new_att_cache) const {
    if (ctx == nullptr || x == nullptr || mu == nullptr || t == nullptr) {
        new_cnn_cache.clear();
        new_att_cache.clear();
        return nullptr;
    }
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    (void) B;
    ggml_tensor * t_embed_3d = build_time_embedding(ctx, t);
    ggml_tensor * x_cat = ggml_concat(ctx, x, mu, 0);
    if (spks != nullptr) {
        ggml_tensor * spks_bt = fm_dit_broadcast_spks_over_time(ctx, spks, T, t_embed_3d->ne[2]);
        x_cat                 = ggml_concat(ctx, x_cat, spks_bt, 0);
    }
    if (cond != nullptr) {
        x_cat = ggml_concat(ctx, x_cat, cond, 0);
    }
    ggml_tensor * mask = nullptr;
    return build_blocks_forward_chunk_graph(ctx, x_cat, t_embed_3d, mask, prev_cnn_cache, prev_att_cache, new_cnn_cache,
                                            new_att_cache);
}
// Opt #1: 在 ODE N 步循环外预先构建 [mu ⊕ spks_bt ⊕ cond]。
// 等价于 build_forward_chunk_graph 内部 L1457-1464 的 concat 链，区别是：
// - 只依赖 caller 传入的 mu/spks/cond（ODE 外 tensor），不需要 x/t
// - 返回的 cond_cat 节点是"对 graph 的一个引用"；caller 可把它传给 5 次不同 step 的
//   build_forward_chunk_graph_pre，ggml 在 graph 执行时只对该节点计算一次
// concat 顺序严格保持原样：((mu, spks_bt), cond)；保证与原代码 bit-exact
ggml_tensor * fmDiT::build_cond_cat(ggml_context * ctx,
                                     ggml_tensor *  mu,
                                     ggml_tensor *  spks,
                                     ggml_tensor *  cond,
                                     int64_t        T,
                                     int64_t        B_total) const {
    if (ctx == nullptr || mu == nullptr) {
        return nullptr;
    }
    ggml_tensor * cat = mu;
    if (spks != nullptr) {
        ggml_tensor * spks_bt = fm_dit_broadcast_spks_over_time(ctx, spks, T, B_total);
        cat                   = ggml_concat(ctx, cat, spks_bt, 0);
    }
    if (cond != nullptr) {
        cat = ggml_concat(ctx, cat, cond, 0);
    }
    return cat;
}
// Opt #1: 使用预构建 cond_cat 的 chunk 前向。每步只做一次 concat(x, cond_cat, 0)。
// 等价于 build_forward_chunk_graph 在 caller 已显式算出 cond_cat = [mu ⊕ spks_bt ⊕ cond] 的场景。
ggml_tensor * fmDiT::build_forward_chunk_graph_pre(ggml_context *                     ctx,
                                                   ggml_tensor *                      x,
                                                   ggml_tensor *                      cond_cat,
                                                   ggml_tensor *                      t,
                                                   const std::vector<ggml_tensor *> & prev_cnn_cache,
                                                   const std::vector<ggml_tensor *> & prev_att_cache,
                                                   std::vector<ggml_tensor *> &       new_cnn_cache,
                                                   std::vector<ggml_tensor *> &       new_att_cache) const {
    if (ctx == nullptr || x == nullptr || cond_cat == nullptr || t == nullptr) {
        new_cnn_cache.clear();
        new_att_cache.clear();
        return nullptr;
    }
    ggml_tensor * t_embed_3d = build_time_embedding(ctx, t);
    ggml_tensor * x_cat      = ggml_concat(ctx, x, cond_cat, 0);
    ggml_tensor * mask       = nullptr;
    return build_blocks_forward_chunk_graph(ctx, x_cat, t_embed_3d, mask, prev_cnn_cache, prev_att_cache, new_cnn_cache,
                                            new_att_cache);
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
constexpr float kLnEps = 1e-6f;
// 从张量里取出一个标量 view
static ggml_tensor * fm_dit_blk_view_scalar_3d(ggml_context * ctx, ggml_tensor * t3d, int64_t i0, int64_t i1, int64_t i2) {
    if (ctx == nullptr || t3d == nullptr) {
        return nullptr;
    }
    const size_t offset = static_cast<size_t>(i0) * t3d->nb[0] + static_cast<size_t>(i1) * t3d->nb[1] +
                          static_cast<size_t>(i2) * t3d->nb[2];
    return ggml_view_1d(ctx, t3d, 1, offset);
}
// 把输入沿通道切成九段
void fm_dit_blk_split_into_9_chunks(ggml_context * ctx, ggml_tensor * input, int chunk_size, ggml_tensor ** out_chunks) {
    const int64_t ne1 = input->ne[1];
    const int64_t ne2 = input->ne[2];
    for (int i = 0; i < 9; ++i) {
        const size_t offset = static_cast<size_t>(i * chunk_size) * input->nb[0];
        out_chunks[i]       = ggml_view_3d(ctx, input, chunk_size, ne1, ne2, input->nb[1], input->nb[2], offset);
    }
}
}  // namespace
fmDiTBlock::fmDiTBlock(int hidden_size, int num_heads, int head_dim, float mlp_ratio) :
    hidden_size_(hidden_size),
    num_heads_(num_heads),
    head_dim_(head_dim),
    mlp_ratio_(mlp_ratio) {
    attn_ = new fmAttention(hidden_size, num_heads, head_dim, true, true, 0.0f, 0.0f, 1e-5f);
    conv_ = new fmCausalConvBlock(hidden_size, hidden_size, 3);
    int mlp_hidden = static_cast<int>(hidden_size * mlp_ratio);
    mlp_           = new fmMLP(hidden_size, mlp_hidden, hidden_size, "gelu", nullptr, true, 0.0f);
}
fmDiTBlock::~fmDiTBlock() {
    delete attn_;
    delete conv_;
    delete mlp_;
}
// 绑定 block 的归一化和调制参数
void fmDiTBlock::set_parameters(ggml_tensor * norm1_weight,
                                ggml_tensor * norm1_bias,
                                ggml_tensor * norm2_weight,
                                ggml_tensor * norm2_bias,
                                ggml_tensor * norm3_weight,
                                ggml_tensor * norm3_bias,
                                ggml_tensor * ada_weight,
                                ggml_tensor * ada_bias) {
    norm1_weight_ = norm1_weight;
    norm1_bias_   = norm1_bias;
    norm2_weight_ = norm2_weight;
    norm2_bias_   = norm2_bias;
    norm3_weight_ = norm3_weight;
    norm3_bias_   = norm3_bias;
    ada_weight_   = ada_weight;
    ada_bias_     = ada_bias;
}
void fmDiTBlock::set_attention_parameters(ggml_tensor * to_q_weight,
                                          ggml_tensor * to_q_bias,
                                          ggml_tensor * to_k_weight,
                                          ggml_tensor * to_k_bias,
                                          ggml_tensor * to_v_weight,
                                          ggml_tensor * to_v_bias,
                                          ggml_tensor * q_norm_weight,
                                          ggml_tensor * q_norm_bias,
                                          ggml_tensor * k_norm_weight,
                                          ggml_tensor * k_norm_bias,
                                          fmMatrixWeight proj_weight,
                                          ggml_tensor * proj_bias,
                                          fmMatrixWeight to_qkv_weight,
                                          ggml_tensor * to_qkv_bias) {
    if (attn_ != nullptr) {
        attn_->set_parameters(to_q_weight, to_q_bias, to_k_weight, to_k_bias, to_v_weight, to_v_bias, q_norm_weight,
                              q_norm_bias, k_norm_weight, k_norm_bias, proj_weight, proj_bias, to_qkv_weight,
                              to_qkv_bias);
    }
}
void fmDiTBlock::set_conv_parameters(fmMatrixWeight conv1_weight,
                                     ggml_tensor * conv1_bias,
                                     fmMatrixWeight conv2_weight,
                                     ggml_tensor * conv2_bias,
                                     ggml_tensor * ln_weight,
                                     ggml_tensor * ln_bias) {
    if (conv_ != nullptr) {
        conv_->set_parameters(conv1_weight, conv1_bias, conv2_weight, conv2_bias, ln_weight, ln_bias);
    }
}
void fmDiTBlock::set_mlp_parameters(fmMatrixWeight fc1_weight,
                                    ggml_tensor * fc1_bias,
                                    fmMatrixWeight fc2_weight,
                                    ggml_tensor * fc2_bias) {
    if (mlp_ != nullptr) {
        mlp_->set_parameters(fc1_weight, fc1_bias, fc2_weight, fc2_bias);
    }
}
void fmDiTBlock::set_o5_direct_conv(bool enabled) {
    if (conv_ != nullptr) {
        conv_->set_o5_direct(enabled);
    }
}
ggml_tensor * fmDiTBlock::build_modulation(ggml_context * ctx, ggml_tensor * activated, bool with_bias) const {
    if (!ada_weight_) { return activated; }
    auto * projection = ggml_mul_mat(ctx, ada_weight_, activated);
    ggml_set_name(projection, flow_time_projection);
    return with_bias && ada_bias_ ? ggml_add(ctx, projection, ada_bias_) : projection;
}

ggml_tensor * fmDiTBlock::build_forward_graph(ggml_context * ctx,
                                              ggml_tensor *  x,
                                              ggml_tensor *  c,
                                              ggml_tensor *  attn_mask) const {
    if (x == nullptr || c == nullptr) {
        return nullptr;
    }
    ggml_tensor * ada_out = build_modulation(ctx, build_silu(ctx, c));
    ggml_tensor * chunks[9];
    fm_dit_blk_split_into_9_chunks(ctx, ada_out, hidden_size_, chunks);
    ggml_tensor * shift_msa  = chunks[0];
    ggml_tensor * scale_msa  = chunks[1];
    ggml_tensor * gate_msa   = chunks[2];
    ggml_tensor * shift_mlp  = chunks[3];
    ggml_tensor * scale_mlp  = chunks[4];
    ggml_tensor * gate_mlp   = chunks[5];
    ggml_tensor * shift_conv = chunks[6];
    ggml_tensor * scale_conv = chunks[7];
    ggml_tensor * gate_conv  = chunks[8];
    ggml_tensor * x_norm1 = build_layer_norm(ctx, x, norm1_weight_, norm1_bias_, kLnEps);
    ggml_tensor * x_mod1  = build_modulate(ctx, x_norm1, shift_msa, scale_msa);
    ggml_tensor * x_attn  = attn_->build_forward_graph(ctx, x_mod1, attn_mask);
    ggml_tensor * x_attn_gated = ggml_mul(ctx, x_attn, gate_msa);
    x                          = ggml_add(ctx, x, x_attn_gated);
    ggml_tensor * x_norm3      = build_layer_norm(ctx, x, norm3_weight_, norm3_bias_, kLnEps);
    ggml_tensor * x_mod3       = build_modulate(ctx, x_norm3, shift_conv, scale_conv);
    ggml_tensor * x_conv       = conv_->build_forward_graph(ctx, x_mod3, nullptr);
    ggml_tensor * x_conv_gated = ggml_mul(ctx, x_conv, gate_conv);
    x                          = ggml_add(ctx, x, x_conv_gated);
    ggml_tensor * x_norm2     = build_layer_norm(ctx, x, norm2_weight_, norm2_bias_, kLnEps);
    ggml_tensor * x_mod2      = build_modulate(ctx, x_norm2, shift_mlp, scale_mlp);
    ggml_tensor * x_mlp       = mlp_->build_forward_graph(ctx, x_mod2);
    ggml_tensor * x_mlp_gated = ggml_mul(ctx, x_mlp, gate_mlp);
    x                         = ggml_add(ctx, x, x_mlp_gated);
    return x;
}
// 构建 DiT block 分块前向并更新缓存
ggml_tensor * fmDiTBlock::build_forward_chunk_graph(ggml_context * ctx,
                                                    ggml_tensor *  x,
                                                    ggml_tensor *  c,
                                                    ggml_tensor *  cnn_cache,
                                                    ggml_tensor *  att_cache,
                                                    ggml_tensor *  mask,
                                                    ggml_tensor ** new_cnn_cache,
                                                    ggml_tensor ** new_att_cache) const {
    if (x == nullptr || c == nullptr) {
        return nullptr;
    }
    ggml_tensor * ada_out = build_modulation(ctx, build_silu(ctx, c));
    ggml_tensor * chunks[9];
    fm_dit_blk_split_into_9_chunks(ctx, ada_out, hidden_size_, chunks);
    ggml_tensor * shift_msa  = chunks[0];
    ggml_tensor * scale_msa  = chunks[1];
    ggml_tensor * gate_msa   = chunks[2];
    ggml_tensor * shift_mlp  = chunks[3];
    ggml_tensor * scale_mlp  = chunks[4];
    ggml_tensor * gate_mlp   = chunks[5];
    ggml_tensor * shift_conv = chunks[6];
    ggml_tensor * scale_conv = chunks[7];
    ggml_tensor * gate_conv  = chunks[8];
    ggml_tensor * x_norm1 = build_layer_norm(ctx, x, norm1_weight_, norm1_bias_, kLnEps);
    ggml_tensor * x_mod1  = build_modulate(ctx, x_norm1, shift_msa, scale_msa);
    ggml_tensor * local_new_att_cache = nullptr;
    ggml_tensor * x_attn = attn_->build_forward_chunk_graph(ctx, x_mod1, att_cache, mask, &local_new_att_cache);
    ggml_tensor * x_attn_gated = ggml_mul(ctx, x_attn, gate_msa);
    x                          = ggml_add(ctx, x, x_attn_gated);
    ggml_tensor * x_norm3             = build_layer_norm(ctx, x, norm3_weight_, norm3_bias_, kLnEps);
    ggml_tensor * x_mod3              = build_modulate(ctx, x_norm3, shift_conv, scale_conv);
    ggml_tensor * local_new_cnn_cache = nullptr;
    ggml_tensor * x_conv              = conv_->build_forward_chunk_graph(ctx, x_mod3, cnn_cache, &local_new_cnn_cache);
    ggml_tensor * x_conv_gated        = ggml_mul(ctx, x_conv, gate_conv);
    x                                 = ggml_add(ctx, x, x_conv_gated);
    ggml_tensor * x_norm2     = build_layer_norm(ctx, x, norm2_weight_, norm2_bias_, kLnEps);
    ggml_tensor * x_mod2      = build_modulate(ctx, x_norm2, shift_mlp, scale_mlp);
    ggml_tensor * x_mlp       = mlp_->build_forward_graph(ctx, x_mod2);
    ggml_tensor * x_mlp_gated = ggml_mul(ctx, x_mlp, gate_mlp);
    x                         = ggml_add(ctx, x, x_mlp_gated);
    if (new_cnn_cache != nullptr) {
        *new_cnn_cache = local_new_cnn_cache;
    }
    if (new_att_cache != nullptr) {
        *new_att_cache = local_new_att_cache;
    }
    return x;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
// 初始化 final layer 的尺寸信息
fmFinalLayer::fmFinalLayer(int hidden_size, int out_channels) :
    hidden_size_(hidden_size),
    out_channels_(out_channels) {}
// 绑定 final layer 的参数
void fmFinalLayer::set_parameters(ggml_tensor * ada_weight,
                                  ggml_tensor * ada_bias,
                                  ggml_tensor * ln_weight,
                                  ggml_tensor * ln_bias,
                                  ggml_tensor * linear_weight,
                                  ggml_tensor * linear_bias) {
    ada_weight_    = ada_weight;
    ada_bias_      = ada_bias;
    ln_weight_     = ln_weight;
    ln_bias_       = ln_bias;
    linear_weight_ = linear_weight;
    linear_bias_   = linear_bias;
}
// 构建 final layer 的计算图
ggml_tensor * fmFinalLayer::build_forward_graph(ggml_context * ctx, ggml_tensor * x, ggml_tensor * c) const {
    const int64_t C = x->ne[0];
    const int64_t T = x->ne[1];
    const int64_t B = x->ne[2];
    (void) T;
    (void) B;
    ggml_tensor * c_silu = build_silu(ctx, c);
    ggml_tensor * ada_out = build_linear(ctx, c_silu, ada_weight_, ada_bias_);
    const int64_t half = C;
    const size_t  nb0  = ada_out->nb[0];
    const size_t  nb1  = ada_out->nb[1];
    const size_t  nb2  = ada_out->nb[2];
    ggml_tensor * shift = ggml_view_3d(ctx, ada_out, half, 1, B, nb1, nb2, 0);
    ggml_tensor * scale = ggml_view_3d(ctx, ada_out, half, 1, B, nb1, nb2, half * nb0);
    constexpr float kLnEps = 1e-6f;
    ggml_tensor *   x_norm = build_layer_norm(ctx, x, ln_weight_, ln_bias_, kLnEps);
    ggml_tensor * x_mod = build_modulate(ctx, x_norm, shift, scale);
    ggml_tensor * y = build_linear(ctx, x_mod, linear_weight_, linear_bias_);
    return y;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
static void free_gguf_context(gguf_context * ctx) {
    if (ctx) {
        gguf_free(ctx);
    }
}
bool fm_fused_qkv_enabled() {
    static const bool enabled = [] {
        const char * s = std::getenv("OMNI_T2W_FUSED_QKV");
        return (s == nullptr) || (s[0] != '0');
    }();
    return enabled;
}
static void free_ggml_context(ggml_context * ctx) {
    if (ctx) {
        ggml_free(ctx);
    }
}
static void free_backend_buffer(ggml_backend_buffer_t buf) {
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
}
}  // namespace
fmFlowMatchingModelLoaderGGUF::fmFlowMatchingModelLoaderGGUF() = default;
fmFlowMatchingModelLoaderGGUF::~fmFlowMatchingModelLoaderGGUF() {
    reset();
}
// 释放旧资源并重置状态
void fmFlowMatchingModelLoaderGGUF::reset() {
    tensors_.clear();
    matrix_tiles_.clear();
    fused_qkv_.clear();
    free_backend_buffer(buf_weights_);
    buf_weights_ = nullptr;
    free_ggml_context(ctx_data_);
    ctx_data_ = nullptr;
    free_ggml_context(ctx_meta_);
    ctx_meta_ = nullptr;
    free_gguf_context(ctx_gguf_);
    ctx_gguf_ = nullptr;
    backend_ = nullptr;
    path_.clear();
}
// 从 gguf 加载权重到后端
bool fmFlowMatchingModelLoaderGGUF::load_from_file(const std::string & gguf_path, ggml_backend_t backend) {
    reset();
    if (!backend) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: backend is null\n");
        return false;
    }
    backend_ = backend;
    path_    = gguf_path;
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;
    ctx_gguf_ = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf_) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: failed to open gguf: %s\n", gguf_path.c_str());
        return false;
    }
    ctx_meta_ = meta;
    if (!ctx_meta_) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: gguf meta ctx is null: %s\n", gguf_path.c_str());
        return false;
    }
    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf_);
    if (n_tensors <= 0) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: no tensors in gguf: %s\n", gguf_path.c_str());
        return false;
    }
    std::unordered_map<std::string, size_t> offsets;
    offsets.reserve(static_cast<size_t>(n_tensors));
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        const size_t off = gguf_get_data_offset(ctx_gguf_) + gguf_get_tensor_offset(ctx_gguf_, i);
        offsets.emplace(std::string(name), off);
    }
    auto * device = ggml_backend_get_device(backend);
    using NewTiles = ggml_tensor * (*)(ggml_backend_dev_t, ggml_context *, int64_t, int64_t);
    auto * reg = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    auto new_tiles = reg ? reinterpret_cast<NewTiles>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_new_matmul_tiles")) : nullptr;
    ggml_init_params data_params{};
    const bool fuse_qkv = fm_fused_qkv_enabled();
    const size_t owners = fuse_qkv ? size_t(n_tensors)/3 : 0; // two owners per six GGUF tensors
    data_params.mem_size = (size_t(n_tensors) * (new_tiles ? 2 : 1) + owners + 1) * ggml_tensor_overhead();
    data_params.mem_buffer = nullptr;
    data_params.no_alloc   = true;
    ctx_data_              = ggml_init(data_params);
    if (!ctx_data_) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: failed to init ctx_data\n");
        return false;
    }
    tensors_.reserve(static_cast<size_t>(n_tensors));
    if (fuse_qkv) { prepare_qkv_views(); }
    if (new_tiles) {
        for (auto & group : fused_qkv_) {
            auto * w = group.projection.weight;
            if (w->type != GGML_TYPE_F32) { continue; }
            group.projection.tiles = new_tiles(device, ctx_data_, w->ne[0], w->ne[1]);
            if (group.projection.tiles) { matrix_tiles_.emplace(w, group.projection.tiles); }
        }
    }
    std::vector<ggml_tensor *> to_load;
    to_load.reserve(static_cast<size_t>(n_tensors));
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta_, name);
        if (!meta_tensor) {
            LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: missing meta tensor: %s\n", name);
            return false;
        }
        auto * data_tensor = get_tensor(name);
        if (!data_tensor) {
            data_tensor = ggml_dup_tensor(ctx_data_, meta_tensor);
            tensors_.emplace(name, ggml_set_name(data_tensor, name));
        }
        to_load.push_back(data_tensor);
        const int dims = ggml_n_dims(data_tensor);
        if (new_tiles && !data_tensor->view_src && data_tensor->type == GGML_TYPE_F32 && (dims == 2 || dims == 3)) {
            const int64_t rows = data_tensor->ne[dims - 1];
            const int64_t k = ggml_nelements(data_tensor)/rows;
            // Other square matrices feed different operators, including the timestep embedder.
            if (k == rows) {
                const size_t len = std::strlen(name), suffix = sizeof(flow_attention_output) - 1;
                if (len < suffix || std::strcmp(name + len - suffix, flow_attention_output) != 0) { continue; }
            }
            auto * tiles = new_tiles(device, ctx_data_, k, rows);
            if (tiles) {
                matrix_tiles_.emplace(data_tensor, tiles);
            }
        }
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
    buf_weights_                    = ggml_backend_alloc_ctx_tensors_from_buft(ctx_data_, buft);
    if (!buf_weights_) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: backend weight alloc failed\n");
        return false;
    }
    ggml_backend_buffer_set_usage(buf_weights_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: failed to open file stream: %s\n", gguf_path.c_str());
        return false;
    }
    std::vector<uint8_t> staging;
    std::vector<ggml_fp16_t> packed;
    for (ggml_tensor * t : to_load) {
        if (!t || !t->name) {
            continue;
        }
        const auto it = offsets.find(std::string(t->name));
        if (it == offsets.end()) {
            LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: missing offset for tensor: %s\n", t->name);
            return false;
        }
        const size_t off = it->second;
        fin.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        if (!fin) {
            LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: seek failed for tensor: %s\n", t->name);
            return false;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (ggml_backend_buft_is_host(buft)) {
            fin.read(reinterpret_cast<char *>(t->data), static_cast<std::streamsize>(nbytes));
        } else {
            staging.resize(nbytes);
            fin.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(nbytes));
            ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
        }
        if (!fin) {
            LOG_ERROR( "fmFlowMatchingModelLoaderGGUF: read failed for tensor: %s\n", t->name);
            return false;
        }
        const auto it_tiles = matrix_tiles_.find(t->view_src ? t->view_src : t);
        if (it_tiles != matrix_tiles_.end()) {
            auto * tiles = it_tiles->second;
            const auto * src = (const float *) (ggml_backend_buft_is_host(buft) ? t->data : staging.data());
            const int64_t nk = tiles->ne[0], nr = tiles->ne[1], k = nk*tiles->ne[2];
            // A Q/K/V view occupies complete row blocks in the fused projection.
            const int64_t rows = ggml_nelements(t)/k;
            GGML_ASSERT(rows % nr == 0 && t->view_offs % (nr*k*sizeof(float)) == 0);
            packed.resize(ggml_nelements(t));
            auto * out = packed.data();
            for (int64_t row = 0; row < rows; row += nr) {
                for (int64_t col = 0; col < k; col += nk) {
                    for (int64_t r = row; r < row + nr; ++r) {
                        ggml_fp32_to_fp16_row(src + r*k + col, out, nk);
                        out += nk;
                    }
                }
            }
            ggml_backend_tensor_set(tiles, packed.data(), t->view_offs/sizeof(float)*sizeof(ggml_fp16_t),
                                    packed.size()*sizeof(ggml_fp16_t));
        }
    }
    return true;
}
void fmFlowMatchingModelLoaderGGUF::prepare_qkv_views() {
    for (size_t layer = 0; ; ++layer) {
        const auto prefix = "estimator.blocks." + std::to_string(layer) + ".attn.to_";
        ggml_tensor * weights[3];
        ggml_tensor * biases[3];
        int64_t dim = 0;
        for (int i = 0; i < 3; ++i) {
            const auto name = prefix + "qkv"[i];
            weights[i] = ggml_get_tensor(ctx_meta_, (name + ".weight").c_str());
            biases[i] = ggml_get_tensor(ctx_meta_, (name + ".bias").c_str());
            if (!weights[i] || !biases[i]) { return; }
            if (i == 0) { dim = weights[i]->ne[0]; }
            const bool w_type_ok = weights[i]->type == GGML_TYPE_F32 ||
                                   weights[i]->type == GGML_TYPE_F16;
            if (!w_type_ok || weights[i]->type != weights[0]->type || !ggml_is_matrix(weights[i]) ||
                weights[i]->ne[0] != dim || weights[i]->ne[1] != dim ||
                biases[i]->type != GGML_TYPE_F32 || !ggml_is_vector(biases[i]) || biases[i]->ne[0] != dim) {
                return;
            }
        }
        auto * w = ggml_new_tensor_2d(ctx_data_, weights[0]->type, dim, 3*dim);
        auto * b = ggml_new_tensor_1d(ctx_data_, GGML_TYPE_F32, 3*dim);
        ggml_format_name(w, "fm.fused_qkv.w.%zu", layer);
        ggml_format_name(b, "fm.fused_qkv.b.%zu", layer);
        fused_qkv_.push_back({{w, nullptr}, b});
        for (int i = 0; i < 3; ++i) {
            auto * w_slice = ggml_view_2d(ctx_data_, w, dim, dim, w->nb[1], i*ggml_nbytes(weights[i]));
            auto * b_slice = ggml_view_1d(ctx_data_, b, dim, i*ggml_nbytes(biases[i]));
            tensors_.emplace(weights[i]->name, ggml_set_name(w_slice, weights[i]->name));
            tensors_.emplace(biases[i]->name, ggml_set_name(b_slice, biases[i]->name));
        }
    }
}

const fmFlowMatchingModelLoaderGGUF::fmFusedQKV * fmFlowMatchingModelLoaderGGUF::fused_qkv(int depth, int dim) const {
    if (depth <= 0 || size_t(depth) > fused_qkv_.size()) { return nullptr; }
    for (int i = 0; i < depth; ++i) {
        if (fused_qkv_[i].projection.weight->ne[0] != dim) { return nullptr; }
    }
    return fused_qkv_.data();
}

fmMatrixWeight fmFlowMatchingModelLoaderGGUF::get_matrix_weight(const std::string & name) const {
    auto * weight = get_tensor(name);
    const auto tiles = matrix_tiles_.find(weight);
    return {weight, tiles == matrix_tiles_.end() ? nullptr : tiles->second};
}

// 按名称获取张量
ggml_tensor * fmFlowMatchingModelLoaderGGUF::get_tensor(const std::string & name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        return nullptr;
    }
    return it->second;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
// 生成基于长度的 pad mask
ggml_tensor * fmFlowMatchingMaskUtils::make_pad_mask(ggml_context *           ctx,
                                                     const std::vector<int> & lengths,
                                                     int                      max_len) {
    if (ctx == nullptr || lengths.empty()) {
        return nullptr;
    }
    const int batch_size       = static_cast<int>(lengths.size());
    int       inferred_max_len = 0;
    // 推断有效的 max len
    if (max_len > 0) {
        inferred_max_len = max_len;
    } else {
        for (int len : lengths) {
            if (len > inferred_max_len) {
                inferred_max_len = len;
            }
        }
    }
    if (inferred_max_len <= 0) {
        return nullptr;
    }
    ggml_tensor * lengths_vec = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, batch_size);
    ggml_set_name(lengths_vec, "pad_mask_lengths");
    ggml_tensor * range_vec = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, inferred_max_len);
    ggml_set_name(range_vec, "pad_mask_range");
    ggml_tensor * lengths_2d = ggml_reshape_2d(ctx, lengths_vec, 1, batch_size);
    ggml_tensor * range_2d   = ggml_reshape_2d(ctx, range_vec, inferred_max_len, 1);
    ggml_tensor * tmpl       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, inferred_max_len, batch_size);
    ggml_tensor * lengths_bt = ggml_repeat(ctx, lengths_2d, tmpl);
    ggml_tensor * range_bt   = ggml_repeat(ctx, range_2d, tmpl);
    ggml_tensor * diff   = ggml_sub(ctx, range_bt, lengths_bt);
    ggml_tensor * mask_f = ggml_step(ctx, diff);
    return mask_f;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
// 初始化 MLP 的尺寸参数
fmMLP::fmMLP(int          in_features,
             int          hidden_features,
             int          out_features,
             const char * act_layer,
             const char * norm_layer,
             bool         bias,
             float        drop) :
    in_features_(in_features),
    hidden_features_(hidden_features > 0 ? hidden_features : in_features),
    out_features_(out_features > 0 ? out_features : in_features),
    act_layer_(act_layer),
    norm_layer_(norm_layer),
    bias_(bias),
    drop_(drop) {}
// 绑定 MLP 的权重参数
void fmMLP::set_parameters(fmMatrixWeight fc1_weight,
                           ggml_tensor * fc1_bias,
                           fmMatrixWeight fc2_weight,
                           ggml_tensor * fc2_bias) {
    fc1_weight_ = fc1_weight;
    fc1_bias_   = fc1_bias;
    fc2_weight_ = fc2_weight;
    fc2_bias_   = fc2_bias;
}
// 构建 MLP 前向计算图
ggml_tensor * fmMLP::build_forward_graph(ggml_context * ctx, ggml_tensor * x) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    ggml_tensor * h = build_linear(ctx, x, fc1_weight_, fc1_bias_);
    h = ggml_gelu(ctx, h);
    ggml_tensor * out = build_linear(ctx, h, fc2_weight_, fc2_bias_);
    return out;
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
namespace {
// 判断 backend 是否为设备后端
bool fm_loader_backend_is_device(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    return !ggml_backend_buft_is_host(buft);
}
void backend_tensor_set(ggml_backend_t backend,
                                      ggml_tensor *  tensor,
                                      const void *   data,
                                      size_t         size_bytes) {
    if (!backend || !tensor || !data || size_bytes == 0) {
        return;
    }
    // Always use synchronous H2D copies: callers pass stack arrays, local vectors,
    // or reused staging buffers that do not outlive asynchronous DMA on backends such as CANN.
    ggml_backend_tensor_set(tensor, data, 0, size_bytes);
}
// 把 gguf 权重绑定到 DiT 模型
void fm_loader_bind_all_weights(fmFlowMatchingModelLoaderGGUF & loader, fmDiT & dit) {
    fmTimestepEmbedder * te = dit.timestep_embedder();
    te->set_parameters(
        loader.get_tensor("estimator.t_embedder.mlp.0.weight"), loader.get_tensor("estimator.t_embedder.mlp.0.bias"),
        loader.get_tensor("estimator.t_embedder.mlp.2.weight"), loader.get_tensor("estimator.t_embedder.mlp.2.bias"));
    dit.set_parameters(loader.get_tensor("estimator.in_proj.weight"), loader.get_tensor("estimator.in_proj.bias"));
    auto & blocks = dit.blocks();
    const int depth = (int) blocks.size();
    // Phase 2.3: optionally pre-build fused QKV weights once per loader.
    const auto * fused_qkv = loader.fused_qkv(depth, dit.hidden_size());
    for (int i = 0; i < depth; ++i) {
        fmDiTBlock * blk = blocks[(size_t) i];
        blk->set_parameters(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".adaLN_modulation.1.weight"),
                            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".adaLN_modulation.1.bias"));
        fmMatrixWeight qkv_w{};
        ggml_tensor * qkv_b = nullptr;
        if (fused_qkv) {
            qkv_w = fused_qkv[(size_t) i].projection;
            qkv_b = fused_qkv[(size_t) i].bias;
        }
        blk->set_attention_parameters(
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_q.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_q.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_k.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_k.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_v.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_v.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.q_norm.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.q_norm.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.k_norm.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.k_norm.bias"),
            loader.get_matrix_weight("estimator.blocks." + std::to_string(i) + flow_attention_output),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.proj.bias"), qkv_w, qkv_b);
        blk->set_conv_parameters(loader.get_matrix_weight("estimator.blocks." + std::to_string(i) + ".conv.block.1.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.1.bias"),
                                 loader.get_matrix_weight("estimator.blocks." + std::to_string(i) + ".conv.block.6.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.6.bias"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.3.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.3.bias"));
        blk->set_mlp_parameters(loader.get_matrix_weight("estimator.blocks." + std::to_string(i) + ".mlp.fc1.weight"),
                                loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc1.bias"),
                                loader.get_matrix_weight("estimator.blocks." + std::to_string(i) + ".mlp.fc2.weight"),
                                loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc2.bias"));
    }
    fmFinalLayer * fl = dit.final_layer();
    fl->set_parameters(loader.get_tensor("estimator.final_layer.adaLN_modulation.1.weight"),
                       loader.get_tensor("estimator.final_layer.adaLN_modulation.1.bias"), nullptr, nullptr,
                       loader.get_tensor("estimator.final_layer.linear.weight"),
                       loader.get_tensor("estimator.final_layer.linear.bias"));
}
}  // namespace
fmFlowMatchingGGUFModelLoader::fmFlowMatchingGGUFModelLoader() = default;
fmFlowMatchingGGUFModelLoader::~fmFlowMatchingGGUFModelLoader() {
    reset();
}
void fmFlowMatchingGGUFModelLoader::reset() {
    weights_.reset();
    estimator_.reset();
    cfm_.reset();
    if (galloc_) {
        ggml_gallocr_free(galloc_);
        galloc_ = nullptr;
    }
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
    backend_name_.clear();
    gguf_path_.clear();
    chunk_call_id_ = 0;
}
bool fmFlowMatchingGGUFModelLoader::init_backend(const std::string & device) {
    if (backend_) {
        return true;
    }
    backend_ = omni_init_t2w_backend(device, &backend_name_);
    std::fprintf(stderr, "fmFlowMatchingGGUFModelLoader: init_backend device=%s, backend=%s\n",
            device.c_str(), backend_ ? backend_name_.c_str() : "null");
    if (!backend_) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader: failed to init backend\n");
        return false;
    }
    return true;
}
void fmFlowMatchingGGUFModelLoader::set_num_threads(int n_threads) {
    num_threads_ = n_threads > 0 ? n_threads : 1;
}
void fmFlowMatchingGGUFModelLoader::reset_stream() {
    chunk_call_id_ = 0;
    if (cfm_) {
        cfm_->reset_stream_state();
    }
}
// 把权重张量绑定到模型结构
bool fmFlowMatchingGGUFModelLoader::bind_parameters() {
    if (!weights_ || !estimator_) {
        return false;
    }
    fm_loader_bind_all_weights(*weights_, *estimator_);
    return true;
}
// 从 gguf 加载并初始化模型
bool fmFlowMatchingGGUFModelLoader::load_from_gguf(const std::string & gguf_path, const std::string & device) {
    reset();
    gguf_path_ = gguf_path;
    if (!init_backend(device)) {
        return false;
    }
    weights_ = std::make_unique<fmFlowMatchingModelLoaderGGUF>();
    if (!weights_->load_from_file(gguf_path, backend_)) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader: gguf weight load failed: %s\n", gguf_path.c_str());
        reset();
        return false;
    }
    estimator_ =
        std::make_shared<fmDiT>(in_channels_, out_channels_, mlp_ratio_, depth_, num_heads_, head_dim_, hidden_size_);
    cfm_ = std::make_shared<fmCausalConditionalCFM>(estimator_, inference_cfg_rate_);
    if (!bind_parameters()) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader: parameter binding failed\n");
        reset();
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
    galloc_                         = ggml_gallocr_new(buft);
    if (!galloc_) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader: failed to create ggml_gallocr\n");
        reset();
        return false;
    }
    reset_stream();
    return true;
}
void fmFlowMatchingGGUFModelLoader::fill_noise_ctb(std::vector<float> & noise_ctb,
                                                   int64_t              C,
                                                   int64_t              T,
                                                   int64_t              B,
                                                   float                temperature,
                                                   int64_t              offset_ct) const {
    noise_ctb.resize((size_t) C * (size_t) T * (size_t) B);
    const int64_t total = C * T * B;
    // 🔧 使用真随机数替代周期性伪噪声，避免音频伪影
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int64_t i = 0; i < total; ++i) {
        noise_ctb[(size_t) i] = temperature * dist(noise_gen_);
    }
}
void fmFlowMatchingGGUFModelLoader::fill_timestep_1d(std::vector<float> & t_host, int64_t B_total, float t_value) {
    t_host.resize((size_t) B_total);
    for (int64_t i = 0; i < B_total; ++i) {
        t_host[(size_t) i] = t_value;
    }
}
void fmFlowMatchingGGUFModelLoader::bct_to_ctb(const float *        bct,
                                               int64_t              B,
                                               int64_t              C,
                                               int64_t              T,
                                               std::vector<float> & ctb_out) {
    ctb_out.resize((size_t) B * (size_t) C * (size_t) T);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t t = 0; t < T; ++t) {
                const size_t idx_bct = (size_t) b * (size_t) C * (size_t) T + (size_t) c * (size_t) T + (size_t) t;
                const size_t idx_ctb = (size_t) c + (size_t) C * ((size_t) t + (size_t) T * (size_t) b);
                ctb_out[idx_ctb]     = bct[idx_bct];
            }
        }
    }
}
void fmFlowMatchingGGUFModelLoader::bc_to_cb(const float * bc, int64_t B, int64_t C, std::vector<float> & cb_out) {
    cb_out.resize((size_t) B * (size_t) C);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            const size_t idx_bc = (size_t) b * (size_t) C + (size_t) c;
            const size_t idx_cb = (size_t) c + (size_t) C * (size_t) b;
            cb_out[idx_cb]      = bc[idx_bc];
        }
    }
}
void fmFlowMatchingGGUFModelLoader::ctb_to_bct(const std::vector<float> & ctb,
                                               int64_t                    C,
                                               int64_t                    T,
                                               int64_t                    B,
                                               std::vector<float> &       bct_out) {
    bct_out.resize((size_t) B * (size_t) C * (size_t) T);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t t = 0; t < T; ++t) {
                const size_t idx_ctb = (size_t) c + (size_t) C * ((size_t) t + (size_t) T * (size_t) b);
                const size_t idx_bct = (size_t) b * (size_t) C * (size_t) T + (size_t) c * (size_t) T + (size_t) t;
                bct_out[idx_bct]     = ctb[idx_ctb];
            }
        }
    }
}
bool fmFlowMatchingGGUFModelLoader::read_tensor_3d_ctb_f32(ggml_backend_t       backend,
                                                           ggml_tensor *        t,
                                                           std::vector<float> & out_ctb) {
    if (!backend || !t) {
        return false;
    }
    const int64_t ne0    = t->ne[0];
    const int64_t ne1    = t->ne[1];
    const int64_t ne2    = t->ne[2];
    const size_t  nb0    = t->nb[0];
    const size_t  nb1    = t->nb[1];
    const size_t  nb2    = t->nb[2];
    const size_t  nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    out_ctb.resize((size_t) ne0 * (size_t) ne1 * (size_t) ne2);
    for (int64_t b = 0; b < ne2; ++b) {
        for (int64_t tt = 0; tt < ne1; ++tt) {
            for (int64_t c = 0; c < ne0; ++c) {
                const size_t  off = (size_t) c * nb0 + (size_t) tt * nb1 + (size_t) b * nb2;
                const float * p   = reinterpret_cast<const float *>(raw.data() + off);
                out_ctb[(size_t) c + (size_t) ne0 * ((size_t) tt + (size_t) ne1 * (size_t) b)] = *p;
            }
        }
    }
    return true;
}
bool fmFlowMatchingGGUFModelLoader::read_tensor_4d_corder_f32(ggml_backend_t       backend,
                                                              ggml_tensor *        t4,
                                                              std::vector<float> & out_corder) {
    if (!backend || !t4) {
        return false;
    }
    const int64_t ne0    = t4->ne[0];
    const int64_t ne1    = t4->ne[1];
    const int64_t ne2    = t4->ne[2];
    const int64_t ne3    = t4->ne[3];
    const size_t  nb0    = t4->nb[0];
    const size_t  nb1    = t4->nb[1];
    const size_t  nb2    = t4->nb[2];
    const size_t  nb3    = t4->nb[3];
    const size_t  nbytes = ggml_nbytes(t4);
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t4, raw.data(), 0, nbytes);
    out_corder.resize((size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3);
    size_t idx = 0;
    for (int64_t i0 = 0; i0 < ne0; ++i0) {
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i3 = 0; i3 < ne3; ++i3) {
                    const size_t  off = (size_t) i0 * nb0 + (size_t) i1 * nb1 + (size_t) i2 * nb2 + (size_t) i3 * nb3;
                    const float * p   = reinterpret_cast<const float *>(raw.data() + off);
                    out_corder[idx++] = *p;
                }
            }
        }
    }
    return true;
}
bool fmFlowMatchingGGUFModelLoader::forward(const float *        mu_bct,
                                            const float *        spks_bc,
                                            const float *        cond_bct,
                                            int64_t              B,
                                            int64_t              C,
                                            int64_t              T,
                                            int                  n_timesteps,
                                            float                temperature,
                                            std::vector<float> & y_bct_out) const {
    if (!backend_ || !cfm_) {
        return false;
    }
    if (!mu_bct || B <= 0 || C <= 0 || T <= 0) {
        return false;
    }
    const int64_t C_out = out_channels_;
    if (C != C_out) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader.forward: expected C=%lld, got %lld\n", (long long) C_out,
                     (long long) C);
        return false;
    }
    ggml_init_params params{};
    params.mem_size       = 2048ull * 1024ull * 1024ull;
    params.mem_buffer     = nullptr;
    params.no_alloc       = true;
    ggml_context * ctx    = ggml_init(params);
    if (!ctx) {
        return false;
    }
    const bool use_device_reorder = fm_loader_backend_is_device(backend_);
    ggml_tensor * mu_upload_bct   = nullptr;
    ggml_tensor * cond_upload_bct = nullptr;
    ggml_tensor * mu_t            = nullptr;
    ggml_tensor * cond_t          = nullptr;
    mu_upload_bct = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, C, B);
    mu_t          = ggml_cont(ctx, ggml_permute(ctx, mu_upload_bct, 1, 0, 2, 3));
    if (cond_bct) {
        cond_upload_bct = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, C, B);
        cond_t          = ggml_cont(ctx, ggml_permute(ctx, cond_upload_bct, 1, 0, 2, 3));
    }
    ggml_tensor * spks_t = spks_bc ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, B) : nullptr;
    ggml_tensor * y = cfm_->build_forward_graph(ctx, mu_t, nullptr, spks_t, cond_t, n_timesteps, temperature);
    if (!y) {
        ggml_free(ctx);
        return false;
    }
    ggml_tensor * y_bct = ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE * 64, false);
    ggml_build_forward_expand(gf, y_bct);
    if (!galloc_) {
        ggml_free(ctx);
        return false;
    }
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        ggml_free(ctx);
        return false;
    }
    backend_tensor_set(backend_, mu_upload_bct, mu_bct,
                                     (size_t) B * (size_t) C * (size_t) T * sizeof(float));
    if (cond_upload_bct) {
        backend_tensor_set(backend_, cond_upload_bct, cond_bct,
                                         (size_t) B * (size_t) C * (size_t) T * sizeof(float));
    }
    if (spks_t) {
        backend_tensor_set(backend_, spks_t, spks_bc, (size_t) B * (size_t) C * sizeof(float));
    }
    {
        if (ggml_tensor * t_noise = ggml_get_tensor(ctx, "fm_cfm_noise_forward")) {
            std::vector<float> noise_ctb;
            fill_noise_ctb(noise_ctb, t_noise->ne[0], t_noise->ne[1], t_noise->ne[2], temperature, 0);
            backend_tensor_set(backend_, t_noise, noise_ctb.data(), noise_ctb.size() * sizeof(float));
        }
        const auto t_span = flow_cosine_timesteps(n_timesteps);
        const int64_t B_total = 2 * B;
        for (int step = 0; step < n_timesteps; ++step) {
            char name_buf[64];
            std::snprintf(name_buf, sizeof(name_buf), "fm_cfm_t_in_forward_step%d", step);
            if (ggml_tensor * tt = ggml_get_tensor(ctx, name_buf)) {
                std::vector<float> t_host;
                fill_timestep_1d(t_host, B_total, t_span[(size_t) step]);
                backend_tensor_set(backend_, tt, t_host.data(), t_host.size() * sizeof(float));
            }
        }
    }
    const ggml_status st      = ggml_backend_graph_compute(backend_, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }
    if (use_device_reorder) {
        ggml_backend_synchronize(backend_);
    }
    {
        const size_t nbytes = ggml_nbytes(y_bct);
        y_bct_out.resize(nbytes / sizeof(float));
        ggml_backend_tensor_get(y_bct, y_bct_out.data(), 0, nbytes);
    }
    ggml_free(ctx);
    return true;
}
bool fmFlowMatchingGGUFModelLoader::forward_chunk(const float *        mu_bct,
                                                  const float *        spks_bc,
                                                  const float *        cond_bct,
                                                  int64_t              B,
                                                  int64_t              C,
                                                  int64_t              T_chunk,
                                                  int                  n_timesteps,
                                                  float                temperature,
                                                  fmCFMCacheHost *     cache_in_out,
                                                  std::vector<float> & y_bct_out) {
    if (!backend_ || !cfm_) {
        return false;
    }
    if (!mu_bct || B <= 0 || C <= 0 || T_chunk <= 0) {
        return false;
    }
    const int64_t C_out = out_channels_;
    if (C != C_out) {
        LOG_ERROR( "fmFlowMatchingGGUFModelLoader.forward_chunk: expected C=%lld, got %lld\n",
                     (long long) C_out, (long long) C);
        return false;
    }
    const int call_id = chunk_call_id_;
    chunk_call_id_++;
    ggml_init_params params{};
    params.mem_size       = 2048ull * 1024ull * 1024ull;
    params.mem_buffer     = nullptr;
    params.no_alloc       = true;
    ggml_context * ctx    = ggml_init(params);
    if (!ctx) {
        return false;
    }
    const bool use_device_reorder = fm_loader_backend_is_device(backend_);
    ggml_tensor * mu_upload_bct   = nullptr;
    ggml_tensor * cond_upload_bct = nullptr;
    ggml_tensor * mu_t            = nullptr;
    ggml_tensor * cond_t          = nullptr;
    mu_upload_bct = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T_chunk, C, B);
    mu_t          = ggml_cont(ctx, ggml_permute(ctx, mu_upload_bct, 1, 0, 2, 3));
    if (cond_bct) {
        cond_upload_bct = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T_chunk, C, B);
        cond_t          = ggml_cont(ctx, ggml_permute(ctx, cond_upload_bct, 1, 0, 2, 3));
    }
    ggml_tensor * spks_t = spks_bc ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, B) : nullptr;
    fmCFMCache cache_in;
    cache_in.clear();
    ggml_tensor * cnn_in_t     = nullptr;
    ggml_tensor * att_in_t     = nullptr;
    ggml_tensor * cnn_upload_c = nullptr;
    ggml_tensor * att_upload_c = nullptr;
    int64_t    last_att_len = 0;
    if (cache_in_out && cache_in_out->has_cache()) {
        if (cache_in_out->n_time != n_timesteps) {
            LOG_ERROR( "forward_chunk: cache n_time mismatch (cache=%d, req=%d)\n", cache_in_out->n_time,
                         n_timesteps);
            ggml_free(ctx);
            return false;
        }
        cnn_upload_c       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cache_in_out->cnn_ne[3], cache_in_out->cnn_ne[2],
                                                cache_in_out->cnn_ne[1], cache_in_out->cnn_ne[0]);
        att_upload_c       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cache_in_out->att_ne[3], cache_in_out->att_ne[2],
                                                cache_in_out->att_ne[1], cache_in_out->att_ne[0]);
        cnn_in_t           = ggml_cont(ctx, ggml_permute(ctx, cnn_upload_c, 3, 2, 1, 0));
        att_in_t           = ggml_cont(ctx, ggml_permute(ctx, att_upload_c, 3, 2, 1, 0));
        cache_in.cnn_cache = cnn_in_t;
        cache_in.att_cache = att_in_t;
        cache_in.n_time    = cache_in_out->n_time;
        cache_in.depth     = cache_in_out->depth;
        cache_in.num_heads = cache_in_out->num_heads;
        cache_in.head_dim  = cache_in_out->head_dim;
        last_att_len       = cache_in_out->att_t_cache();
    }
    fmCFMCache cache_out;
    cache_out.clear();
    ggml_tensor * y = cfm_->build_forward_chunk_graph(ctx, mu_t, spks_t, cond_t, n_timesteps, temperature,
                                                      (cnn_in_t && att_in_t) ? &cache_in : nullptr, &cache_out);
    if (!y || !cache_out.cnn_cache || !cache_out.att_cache) {
        ggml_free(ctx);
        return false;
    }
    ggml_tensor * y_bct     = nullptr;
    ggml_tensor * cnn_out_c = nullptr;
    ggml_tensor * att_out_c = nullptr;
    y_bct     = ggml_cont(ctx, ggml_permute(ctx, y, 1, 0, 2, 3));
    cnn_out_c = ggml_cont(ctx, ggml_permute(ctx, cache_out.cnn_cache, 3, 2, 1, 0));
    att_out_c = ggml_cont(ctx, ggml_permute(ctx, cache_out.att_cache, 3, 2, 1, 0));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE * 128, false);
    ggml_build_forward_expand(gf, y_bct);
    ggml_build_forward_expand(gf, cnn_out_c);
    ggml_build_forward_expand(gf, att_out_c);
    if (!galloc_) {
        ggml_free(ctx);
        return false;
    }
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        ggml_free(ctx);
        return false;
    }
    backend_tensor_set(backend_, mu_upload_bct, mu_bct,
                                     (size_t) B * (size_t) C * (size_t) T_chunk * sizeof(float));
    if (cond_upload_bct) {
        backend_tensor_set(backend_, cond_upload_bct, cond_bct,
                                         (size_t) B * (size_t) C * (size_t) T_chunk * sizeof(float));
    }
    if (spks_t) {
        backend_tensor_set(backend_, spks_t, spks_bc, (size_t) B * (size_t) C * sizeof(float));
    }
    if (cnn_in_t && att_in_t && cache_in_out) {
        backend_tensor_set(backend_, cnn_upload_c, cache_in_out->cnn.data(),
                                         cache_in_out->cnn.size() * sizeof(float));
        backend_tensor_set(backend_, att_upload_c, cache_in_out->att.data(),
                                         cache_in_out->att.size() * sizeof(float));
    }
    {
        const int64_t offset_ct = last_att_len * C * B;
        char          noise_name[64];
        std::snprintf(noise_name, sizeof(noise_name), "fm_cfm_noise_chunk%d", call_id);
        if (ggml_tensor * t_noise = ggml_get_tensor(ctx, noise_name)) {
            std::vector<float> noise_ctb;
            fill_noise_ctb(noise_ctb, t_noise->ne[0], t_noise->ne[1], t_noise->ne[2], temperature, offset_ct);
            backend_tensor_set(backend_, t_noise, noise_ctb.data(), noise_ctb.size() * sizeof(float));
        }
        const auto t_span = flow_cosine_timesteps(n_timesteps);
        const int64_t B_total = 2 * B;
        for (int step = 0; step < n_timesteps; ++step) {
            char name_buf[80];
            std::snprintf(name_buf, sizeof(name_buf), "fm_cfm_t_in_chunk%d_step%d", call_id, step);
            if (ggml_tensor * tt = ggml_get_tensor(ctx, name_buf)) {
                std::vector<float> t_host;
                fill_timestep_1d(t_host, B_total, t_span[(size_t) step]);
                backend_tensor_set(backend_, tt, t_host.data(), t_host.size() * sizeof(float));
            }
        }
    }
    const ggml_status st      = ggml_backend_graph_compute(backend_, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }
    if (use_device_reorder) {
        ggml_backend_synchronize(backend_);
    }
    {
        const size_t nbytes = ggml_nbytes(y_bct);
        y_bct_out.resize(nbytes / sizeof(float));
        ggml_backend_tensor_get(y_bct, y_bct_out.data(), 0, nbytes);
    }
    if (cache_in_out) {
        cache_in_out->n_time    = n_timesteps;
        cache_in_out->depth     = depth_;
        cache_in_out->num_heads = num_heads_;
        cache_in_out->head_dim  = head_dim_;
        cache_in_out->cnn_ne = { cache_out.cnn_cache->ne[0], cache_out.cnn_cache->ne[1], cache_out.cnn_cache->ne[2],
                                 cache_out.cnn_cache->ne[3] };
        cache_in_out->att_ne = { cache_out.att_cache->ne[0], cache_out.att_cache->ne[1], cache_out.att_cache->ne[2],
                                 cache_out.att_cache->ne[3] };
        const size_t cnn_bytes     = ggml_nbytes(cnn_out_c);
        cache_in_out->cnn.resize(cnn_bytes / sizeof(float));
        ggml_backend_tensor_get(cnn_out_c, cache_in_out->cnn.data(), 0, cnn_bytes);
        const size_t att_bytes     = ggml_nbytes(att_out_c);
        cache_in_out->att.resize(att_bytes / sizeof(float));
        ggml_backend_tensor_get(att_out_c, cache_in_out->att.data(), 0, att_bytes);
    }
    ggml_free(ctx);
    return true;
}
}  // namespace flow_matching
}  // namespace omni
// 这一层主要做接口封装
// 保持实现细节集中在 common
namespace omni {
namespace flow_matching {
// 构建调制算子计算
ggml_tensor * fmModulateUtils::build_modulate(ggml_context * ctx,
                                              ggml_tensor *  x,
                                              ggml_tensor *  shift,
                                              ggml_tensor *  scale) {
    return build_modulate(ctx, x, shift, scale);
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace flow_matching {
// 初始化 timestep embedder 的尺寸参数
fmTimestepEmbedder::fmTimestepEmbedder(int hidden_size, int frequency_embedding_size) :
    hidden_size_(hidden_size),
    frequency_embedding_size_(frequency_embedding_size) {}
// 绑定 timestep embedder 的参数
void fmTimestepEmbedder::set_parameters(ggml_tensor * mlp1_weight,
                                        ggml_tensor * mlp1_bias,
                                        ggml_tensor * mlp2_weight,
                                        ggml_tensor * mlp2_bias) {
    mlp1_weight_ = mlp1_weight;
    mlp1_bias_   = mlp1_bias;
    mlp2_weight_ = mlp2_weight;
    mlp2_bias_   = mlp2_bias;
}
// 构建时间步嵌入计算图
ggml_tensor * fmTimestepEmbedder::build_forward_graph(ggml_context * ctx, ggml_tensor * t) const {
    if (ctx == nullptr || t == nullptr) {
        return nullptr;
    }
    const int     max_period = 10000;
    ggml_tensor * t_scaled   = ggml_scale(ctx, t, scale_);
    ggml_tensor * emb        = ggml_timestep_embedding(ctx, t_scaled, frequency_embedding_size_, max_period);
    ggml_tensor * h = build_linear(ctx, emb, mlp1_weight_, mlp1_bias_);
    h               = ggml_silu(ctx, h);
    ggml_tensor * out = build_linear(ctx, h, mlp2_weight_, mlp2_bias_);
    return out;
}
}  // namespace flow_matching
}  // namespace omni
// 这一层主要做接口封装
namespace omni {
namespace flow_matching {
// 初始化转置模块的维度参数
fmTransposeModule::fmTransposeModule(int dim0, int dim1) : dim0_(dim0), dim1_(dim1) {}
// 构建转置计算图
ggml_tensor * fmTransposeModule::build_forward_graph(ggml_context * ctx, ggml_tensor * x) const {
    if (ctx == nullptr || x == nullptr) {
        return nullptr;
    }
    if (dim0_ < 0 || dim0_ >= GGML_MAX_DIMS || dim1_ < 0 || dim1_ >= GGML_MAX_DIMS || dim0_ == dim1_) {
        return x;
    }
    int perm[GGML_MAX_DIMS] = { 0, 1, 2, 3 };
    std::swap(perm[dim0_], perm[dim1_]);
    return ggml_permute(ctx, x, perm[0], perm[1], perm[2], perm[3]);
}
}  // namespace flow_matching
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
ueBaseSubsampling::ueBaseSubsampling() {
    right_context    = 0;
    subsampling_rate = 1;
}
// 生成位置编码
ggml_tensor * ueBaseSubsampling::position_encoding(ggml_context * ctx, int32_t offset, int32_t size) const {
    if (!ctx || !pos_enc_) {
        return nullptr;
    }
    return pos_enc_->position_encoding(ctx, offset, size);
}
// 生成位置编码
ggml_tensor * ueBaseSubsampling::position_encoding(ggml_context * ctx, std::nullptr_t, int32_t size) const {
    return position_encoding(ctx, 0, size);
}
ggml_tensor * ueBaseSubsampling::position_encoding(ggml_context * ctx, ggml_tensor *, int32_t size) const {
    return position_encoding(ctx, 0, size);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
// 常用算子封装
namespace omni {
namespace upsample_encoder_v2 {
// 构建线性层计算
ggml_tensor * ue_build_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    if (!ctx || !x || !w) {
        return nullptr;
    }
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    if (b) {
        y = ggml_add(ctx, y, b);
    }
    return y;
}
// 构建 layer norm 计算
ggml_tensor * ue_build_layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    if (!ctx || !x) {
        return nullptr;
    }
    ggml_tensor * y = ggml_norm(ctx, x, eps);
    if (w) {
        y = ggml_mul(ctx, y, w);
    }
    if (b) {
        y = ggml_add(ctx, y, b);
    }
    return y;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
// conformer 编码层实现
namespace omni {
namespace upsample_encoder_v2 {
ueConformerEncoderLayer::ueConformerEncoderLayer(int32_t                                            size,
                                                 std::shared_ptr<ueRelPositionMultiHeadedAttention> self_attn,
                                                 std::shared_ptr<uePositionwiseFeedForward>         feed_forward,
                                                 float                                              dropout_rate,
                                                 bool                                               normalize_before) :
    size_(size),
    dropout_rate_(dropout_rate),
    normalize_before_(normalize_before),
    self_attn_(std::move(self_attn)),
    feed_forward_(std::move(feed_forward)) {}
// 绑定归一化参数
void ueConformerEncoderLayer::set_parameters(ggml_tensor * norm_ff_weight,
                                             ggml_tensor * norm_ff_bias,
                                             ggml_tensor * norm_mha_weight,
                                             ggml_tensor * norm_mha_bias) {
    norm_ff_weight_  = norm_ff_weight;
    norm_ff_bias_    = norm_ff_bias;
    norm_mha_weight_ = norm_mha_weight;
    norm_mha_bias_   = norm_mha_bias;
}
// 构建编码层前向计算图
ggml_tensor * ueConformerEncoderLayer::build_forward_graph(ggml_context * ctx,
                                                           ggml_tensor *  x_ctb,
                                                           ggml_tensor *  mask,
                                                           ggml_tensor *  pos_emb,
                                                           ggml_tensor *  mask_pad,
                                                           ggml_tensor *  att_cache,
                                                           ggml_tensor *  cnn_cache,
                                                           ggml_tensor ** new_att_cache_out,
                                                           ggml_tensor ** new_cnn_cache_out) const {
    (void) dropout_rate_;
    (void) mask_pad;
    (void) cnn_cache;
    if (new_att_cache_out) {
        *new_att_cache_out = nullptr;
    }
    if (new_cnn_cache_out) {
        *new_cnn_cache_out = nullptr;
    }
    if (!ctx || !x_ctb || !self_attn_ || !feed_forward_) {
        return nullptr;
    }
    ggml_tensor * x = x_ctb;
    ggml_tensor * x_mha_in = x;
    if (normalize_before_) {
        x_mha_in = ue_build_layer_norm(ctx, x, norm_mha_weight_, norm_mha_bias_, 1e-12f);
    }
    ggml_tensor * att_out_cache = nullptr;
    ggml_tensor * x_att =
        self_attn_->build_forward_graph(ctx, x_mha_in, x_mha_in, x_mha_in, mask, pos_emb, att_cache, &att_out_cache);
    if (x_att) {
        x = ggml_add(ctx, x, x_att);
    }
    if (!normalize_before_) {
        x = ue_build_layer_norm(ctx, x, norm_mha_weight_, norm_mha_bias_, 1e-12f);
    }
    ggml_tensor * x_ff_in = x;
    if (normalize_before_) {
        x_ff_in = ue_build_layer_norm(ctx, x, norm_ff_weight_, norm_ff_bias_, 1e-12f);
    }
    ggml_tensor * x_ff = feed_forward_->build_forward_graph(ctx, x_ff_in);
    if (x_ff) {
        x = ggml_add(ctx, x, x_ff);
    }
    if (!normalize_before_) {
        x = ue_build_layer_norm(ctx, x, norm_ff_weight_, norm_ff_bias_, 1e-12f);
    }
    if (new_att_cache_out) {
        *new_att_cache_out = att_out_cache;
    }
    if (new_cnn_cache_out) {
        *new_cnn_cache_out = ggml_new_tensor_3d(ctx, x_ctb->type, 0, 0, 0);
    }
    return x;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
ueEspnetRelPositionalEncoding::ueEspnetRelPositionalEncoding(int32_t d_model, float dropout_rate, int32_t max_len) :
    d_model_(d_model),
    dropout_rate_(dropout_rate),
    max_len_(max_len) {}
// 扩展位置编码缓存
void ueEspnetRelPositionalEncoding::extend_pe(ggml_tensor * x) {
    if (!x) {
        return;
    }
    extend_pe((int32_t) x->ne[1]);
}
void ueEspnetRelPositionalEncoding::extend_pe(int32_t size) {
    if (size <= 0) {
        return;
    }
    if (size > max_len_) {
        max_len_ = size;
    }
    if (d_model_ == 0) {
        return;
    }
    const int32_t cached = int32_t((pe_1td_.size() / d_model_ + 1) / 2);
    if (cached >= size) {
        return;
    }
    // Keep zero at the center. Grow geometrically up to the configured range
    // so repeated small extensions do not shift the entire table each time.
    const int32_t extent = std::max<int64_t>(size, std::min<int64_t>(2LL * cached, max_len_));
    const size_t old_count = pe_1td_.size();
    pe_1td_.resize(size_t(2LL * extent - 1) * d_model_);
    if (cached) {
        auto old_end = pe_1td_.begin() + old_count;
        std::move_backward(pe_1td_.begin(), old_end, old_end + size_t(extent - cached) * d_model_);
    }
    float * center = pe_1td_.data() + size_t(extent - 1) * d_model_;
    const float log_10000 = std::log(10000.0f);
    const int32_t half = (d_model_ + 1) / 2;
    std::vector<float> div_term(half);
    for (int32_t k = 0; k < half; ++k) {
        div_term[k] = std::exp(-(log_10000 / (float) d_model_) * (float) (2*k));
    }
    for (int32_t pos = cached; pos < extent; ++pos) {
        const size_t offset = size_t(pos) * d_model_;
        for (int32_t k = 0; k < half; ++k) {
            const float angle = (float) pos * div_term[k];
            const float sine = std::sin(angle);
            (center - offset)[2*k] = sine;
            if (pos) {
                (center + offset)[2*k] = -sine;
            }
            if (2*k + 1 < d_model_) {
                (center - offset)[2*k + 1] = (center + offset)[2*k + 1] = std::cos(angle);
            }
        }
    }
}
// 生成位置编码
ggml_tensor * ueEspnetRelPositionalEncoding::position_encoding(ggml_context * ctx, int32_t offset, int32_t size) const {
    (void) offset;
    return build_position_encoding_placeholder(ctx, size, "ue_pos_emb");
}
// 生成位置编码
ggml_tensor * ueEspnetRelPositionalEncoding::position_encoding(ggml_context * ctx, std::nullptr_t, int32_t size) const {
    return position_encoding(ctx, 0, size);
    // 生成位置编码
}
ggml_tensor * ueEspnetRelPositionalEncoding::position_encoding(ggml_context * ctx, ggml_tensor *, int32_t size) const {
    return position_encoding(ctx, 0, size);
}
// 生成位置编码数据
void ueEspnetRelPositionalEncoding::position_encoding_host(int32_t size, std::vector<float> & out_1td) const {
    if (size <= 0 || d_model_ == 0) {
        out_1td.clear();
        return;
    }
    const_cast<ueEspnetRelPositionalEncoding *>(this)->extend_pe(size);
    const size_t count = size_t(2LL * size - 1) * d_model_;
    auto first = pe_1td_.begin() + (pe_1td_.size() - count) / 2;
    out_1td.assign(first, first + count);
}
ggml_tensor * ueEspnetRelPositionalEncoding::build_position_encoding_placeholder(ggml_context * ctx,
                                                                                 int32_t        size,
                                                                                 const char *   name) const {
    if (!ctx || size <= 0) {
        return nullptr;
    }
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_model_, 2LL * size - 1, 1);
    if (name) {
        ggml_set_name(t, name);
    }
    ggml_set_input(t);
    return t;
}
ggml_tensor * ueEspnetRelPositionalEncoding::build_forward_graph(ggml_context * ctx,
                                                                 ggml_tensor *  x_ctb,
                                                                 int32_t        offset,
                                                                 ggml_tensor ** pos_emb_placeholder_out) const {
    (void) dropout_rate_;
    (void) offset;
    if (!ctx || !x_ctb) {
        if (pos_emb_placeholder_out) {
            *pos_emb_placeholder_out = nullptr;
        }
        return nullptr;
    }
    const int64_t T   = x_ctb->ne[1];
    ggml_tensor * pos = build_position_encoding_placeholder(ctx, (int32_t) T, "ue_pos_emb");
    if (pos_emb_placeholder_out) {
        *pos_emb_placeholder_out = pos;
    }
    const float   scale    = std::sqrt((float) d_model_);
    ggml_tensor * x_scaled = ggml_scale(ctx, x_ctb, scale);
    return x_scaled;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
// 生成 pad mask
// 生成 pad mask
ggml_tensor * ueMaskUtils::make_pad_mask(ggml_context * ctx, ggml_tensor * lengths_b, int64_t max_len) {
    const int64_t B = lengths_b->ne[0];
    ggml_tensor * seq_range_t = ggml_arange(ctx, 0.0f, (float) max_len, 1.0f);
    ggml_tensor * seq_range_tb = ggml_repeat_4d(ctx, seq_range_t, max_len, B, 1, 1);
    ggml_tensor * lengths_f32_b =
        (lengths_b->type == GGML_TYPE_F32) ? lengths_b : ggml_cast(ctx, lengths_b, GGML_TYPE_F32);
    ggml_tensor * lengths_1b = ggml_reshape_2d(ctx, lengths_f32_b, 1, B);
    ggml_tensor * lengths_tb = ggml_repeat_4d(ctx, lengths_1b, max_len, B, 1, 1);
    ggml_tensor * len_minus_i_tb = ggml_sub(ctx, lengths_tb, seq_range_tb);
    ggml_tensor * valid_f32_tb   = ggml_step(ctx, len_minus_i_tb);
    ggml_tensor * one_f32    = ggml_arange(ctx, 1.0f, 2.0f, 1.0f);
    // 🔧 用 ggml_add + ggml_repeat 替代 ggml_add1，支持 Metal 加速
    ggml_tensor * neg_valid  = ggml_neg(ctx, valid_f32_tb);
    ggml_tensor * one_rep    = ggml_repeat(ctx, one_f32, neg_valid);
    ggml_tensor * pad_f32_tb = ggml_add(ctx, neg_valid, one_rep);
    ggml_tensor * mask_i32_tb = ggml_cast(ctx, pad_f32_tb, GGML_TYPE_I32);
    return ggml_reshape_2d(ctx, mask_i32_tb, max_len, B);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
// 判断 backend 是否在设备侧
bool ue_loader_backend_is_device(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    return !ggml_backend_buft_is_host(buft);
}
void backend_tensor_set(ggml_backend_t backend,
                                      ggml_tensor *  tensor,
                                      const void *   data,
                                      size_t         size_bytes) {
    if (!backend || !tensor || !data || size_bytes == 0) {
        return;
    }
    ggml_backend_tensor_set(tensor, data, 0, size_bytes);
}
// 绑定 gguf 权重
void ue_loader_bind_all_weights(const ueUpsampleEncoderModelLoaderGGUF & loader, ueUpsampleConformerEncoderV2 & m) {
    {
        std::shared_ptr<ueLinearNoSubsampling> e = m.embed();
        e->set_parameters(loader.get_tensor("embed.out.0.weight"), loader.get_tensor("embed.out.0.bias"),
                          loader.get_tensor("embed.out.1.weight"), loader.get_tensor("embed.out.1.bias"));
    }
    {
        std::shared_ptr<uePreLookaheadLayer> pl = m.pre_lookahead_layer();
        pl->set_parameters(
            loader.get_tensor("pre_lookahead_layer.conv1.weight"), loader.get_tensor("pre_lookahead_layer.conv1.bias"),
            loader.get_tensor("pre_lookahead_layer.conv2.weight"), loader.get_tensor("pre_lookahead_layer.conv2.bias"));
    }
    {
        auto & layers = m.encoders();
        for (int32_t i = 0; i < (int32_t) layers.size(); ++i) {
            std::shared_ptr<ueConformerEncoderLayer> &         layer = layers[(size_t) i];
            std::shared_ptr<ueRelPositionMultiHeadedAttention> att   = layer->self_attn();
            std::shared_ptr<uePositionwiseFeedForward>         ffn   = layer->feed_forward();
            layer->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".norm_ff.weight"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_ff.bias"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_mha.weight"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_mha.bias"));
            att->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_q.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_q.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_k.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_k.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_v.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_v.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_out.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_out.bias"));
            att->set_relpos_parameters(
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_pos.weight"),
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.pos_bias_u"),
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.pos_bias_v"));
            ffn->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_1.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_1.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_2.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_2.bias"));
        }
    }
    {
        std::shared_ptr<ueUpsample1D> up = m.up_layer();
        up->set_parameters(loader.get_tensor("up_layer.conv.weight"), loader.get_tensor("up_layer.conv.bias"));
    }
    {
        std::shared_ptr<ueLinearNoSubsampling> ue = m.up_embed();
        ue->set_parameters(loader.get_tensor("up_embed.out.0.weight"), loader.get_tensor("up_embed.out.0.bias"),
                           loader.get_tensor("up_embed.out.1.weight"), loader.get_tensor("up_embed.out.1.bias"));
    }
    {
        auto & layers = m.up_encoders();
        for (int32_t i = 0; i < (int32_t) layers.size(); ++i) {
            std::shared_ptr<ueConformerEncoderLayer> &         layer = layers[(size_t) i];
            std::shared_ptr<ueRelPositionMultiHeadedAttention> att   = layer->self_attn();
            std::shared_ptr<uePositionwiseFeedForward>         ffn   = layer->feed_forward();
            layer->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_ff.weight"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_ff.bias"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_mha.weight"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_mha.bias"));
            att->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_q.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_q.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_k.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_k.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_v.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_v.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_out.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_out.bias"));
            att->set_relpos_parameters(
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_pos.weight"),
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.pos_bias_u"),
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.pos_bias_v"));
            ffn->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_1.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_1.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_2.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_2.bias"));
        }
    }
    m.set_after_norm_parameters(loader.get_tensor("after_norm.weight"), loader.get_tensor("after_norm.bias"));
}
}  // namespace
ueUpsampleEncoderGGUFModelRunner::ueUpsampleEncoderGGUFModelRunner() = default;
ueUpsampleEncoderGGUFModelRunner::~ueUpsampleEncoderGGUFModelRunner() {
    reset();
}
// 重置并释放旧资源
void ueUpsampleEncoderGGUFModelRunner::reset() {
    weights_.reset();
    model_.reset();
    if (galloc_) {
        ggml_gallocr_free(galloc_);
        galloc_ = nullptr;
    }
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
    backend_name_.clear();
    gguf_path_.clear();
    chunk_call_id_ = 0;
}
// 初始化后端
bool ueUpsampleEncoderGGUFModelRunner::init_backend(const std::string & device) {
    if (backend_) {
        return true;
    }
    backend_ = omni_init_t2w_backend(device, &backend_name_);
    std::fprintf(stderr, "ueUpsampleEncoderGGUFModelRunner: init_backend device=%s, backend=%s\n",
            device.c_str(), backend_ ? backend_name_.c_str() : "null");
    if (!backend_) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner: failed to init backend\n");
        return false;
    }
    return true;
}
// 绑定参数
void ueUpsampleEncoderGGUFModelRunner::set_num_threads(int n_threads) {
    num_threads_ = n_threads > 0 ? n_threads : 1;
}
// 重置流式状态
void ueUpsampleEncoderGGUFModelRunner::reset_stream() {
    chunk_call_id_ = 0;
}
// 绑定权重到模型结构
bool ueUpsampleEncoderGGUFModelRunner::bind_parameters() {
    if (!weights_ || !model_) {
        return false;
    }
    ue_loader_bind_all_weights(*weights_, *model_);
    return true;
}
// 从 gguf 加载权重
bool ueUpsampleEncoderGGUFModelRunner::load_from_gguf(const std::string & gguf_path, const std::string & device) {
    reset();
    gguf_path_ = gguf_path;
    if (!init_backend(device)) {
        return false;
    }
    weights_                        = std::make_unique<ueUpsampleEncoderModelLoaderGGUF>();
    if (!weights_->load_from_file(gguf_path, backend_)) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner: gguf weight load failed: %s\n", gguf_path.c_str());
        reset();
        return false;
    }
    int32_t pre_lookahead_len = 3;
    if (ggml_tensor * pl_w = weights_->get_tensor("pre_lookahead_layer.conv1.weight")) {
        const int64_t K = pl_w->ne[0];
        if (K >= 1) {
            pre_lookahead_len = (int32_t) (K - 1);
        }
    }
    pre_lookahead_len_ = pre_lookahead_len;
    output_size_ = 512;
    up_stride_   = 2;
    model_ = std::make_shared<ueUpsampleConformerEncoderV2>(512, 512, pre_lookahead_len, 6, 4, 2, 2.0f, 8, true, 2048,
                                                            0.0f, 0.0f, 0.0f, true);
    if (!bind_parameters()) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner: parameter binding failed\n");
        reset();
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
    galloc_                         = ggml_gallocr_new(buft);
    if (!galloc_) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner: failed to create ggml_gallocr\n");
        reset();
        return false;
    }
    reset_stream();
    return true;
}
bool ueUpsampleEncoderGGUFModelRunner::forward(const float *          xs_btc,
                                               const int32_t *        xs_lens_b,
                                               int64_t                B,
                                               int64_t                T,
                                               int64_t                C,
                                               std::vector<float> &   ys_btc_out,
                                               std::vector<uint8_t> * masks_out) const {
    ys_btc_out.clear();
    if (masks_out) {
        masks_out->clear();
    }
    if (!backend_ || !model_ || !galloc_) {
        return false;
    }
    if (!xs_btc || !xs_lens_b || B <= 0 || T <= 0 || C <= 0) {
        return false;
    }
    if (C != model_->output_size()) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner.forward: expected C=%d, got %lld\n",
                     model_->output_size(), (long long) C);
        return false;
    }
    ggml_init_params params{};
    params.mem_size    = 2048ull * 1024ull * 1024ull;
    params.mem_buffer  = nullptr;
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }
    ggml_tensor * xs_ctb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, T, B);
    ggml_tensor * lens_b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
    ueUpsampleConformerEncoderV2::ueForwardOut out = model_->forward(ctx, xs_ctb, lens_b);
    if (!out.ys_ctb) {
        ggml_free(ctx);
        return false;
    }
    ggml_tensor * mask_tb = nullptr;
    if (masks_out && out.masks) {
        mask_tb = ggml_cont(ctx, out.masks);
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE * 256, false);
    ggml_build_forward_expand(gf, out.ys_ctb);
    if (mask_tb) {
        ggml_build_forward_expand(gf, mask_tb);
    }
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        ggml_free(ctx);
        return false;
    }
    backend_tensor_set(backend_, xs_ctb, xs_btc, (size_t) B * (size_t) T * (size_t) C * sizeof(float));
    backend_tensor_set(backend_, lens_b, xs_lens_b, (size_t) B * sizeof(int32_t));
    {
        if (std::shared_ptr<ueLinearNoSubsampling> e = model_->embed()) {
            if (std::shared_ptr<ueEspnetRelPositionalEncoding> pe = e->pos_enc()) {
                if (ggml_tensor * pos0 = ggml_get_tensor(ctx, "ue_uce_pos0")) {
                    const int32_t      size0 = (int32_t) ((pos0->ne[1] + 1) / 2);
                    std::vector<float> host;
                    pe->position_encoding_host(size0, host);
                    backend_tensor_set(backend_, pos0, host.data(), host.size() * sizeof(float));
                }
            }
        }
        if (std::shared_ptr<ueLinearNoSubsampling> ue = model_->up_embed()) {
            if (std::shared_ptr<ueEspnetRelPositionalEncoding> pe = ue->pos_enc()) {
                if (ggml_tensor * pos1 = ggml_get_tensor(ctx, "ue_uce_pos1")) {
                    const int32_t      size1 = (int32_t) ((pos1->ne[1] + 1) / 2);
                    std::vector<float> host;
                    pe->position_encoding_host(size1, host);
                    backend_tensor_set(backend_, pos1, host.data(), host.size() * sizeof(float));
                }
            }
        }
    }
    const ggml_status st = ggml_backend_graph_compute(backend_, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }
    if (ue_loader_backend_is_device(backend_)) {
        ggml_backend_synchronize(backend_);
    }
    {
        const size_t nbytes = ggml_nbytes(out.ys_ctb);
        ys_btc_out.resize(nbytes / sizeof(float));
        ggml_backend_tensor_get(out.ys_ctb, ys_btc_out.data(), 0, nbytes);
    }
    if (mask_tb && masks_out) {
        const int64_t      Tb = mask_tb->ne[0];
        const int64_t      Bb = mask_tb->ne[1];
        std::vector<float> mhost((size_t) Tb * (size_t) Bb);
        ggml_backend_tensor_get(mask_tb, mhost.data(), 0, mhost.size() * sizeof(float));
        masks_out->resize((size_t) B * (size_t) Tb);
        for (int64_t b = 0; b < Bb; ++b) {
            for (int64_t t = 0; t < Tb; ++t) {
                const float v                                       = mhost[(size_t) t + (size_t) Tb * (size_t) b];
                (*masks_out)[(size_t) b * (size_t) Tb + (size_t) t] = (uint8_t) (v > 0.5f ? 1 : 0);
            }
        }
    }
    ggml_free(ctx);
    return true;
}
bool ueUpsampleEncoderGGUFModelRunner::forward_chunk(const float *        xs_btc,
                                                     int64_t              B,
                                                     int64_t              dt,
                                                     int64_t              C,
                                                     bool                 last_chunk,
                                                     ueEncoderCacheHost * cache_in_out,
                                                     std::vector<float> & ys_btc_out) {
    ys_btc_out.clear();
    if (!backend_ || !model_ || !galloc_) {
        return false;
    }
    if (!xs_btc || B <= 0 || dt <= 0 || C <= 0) {
        return false;
    }
    if (C != model_->output_size()) {
        LOG_ERROR( "ueUpsampleEncoderGGUFModelRunner.forward_chunk: expected C=%d, got %lld\n",
                     model_->output_size(), (long long) C);
        return false;
    }
    const int call_id = chunk_call_id_;
    chunk_call_id_++;
    (void) call_id;
    ggml_init_params params{};
    params.mem_size    = 2048ull * 1024ull * 1024ull;
    params.mem_buffer  = nullptr;
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }
    ggml_tensor * xs_ctb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, dt, B);
    ggml_tensor * cnn_upload_tcb = nullptr;
    ggml_tensor * cnn_ctb        = nullptr;
    ggml_tensor * att            = nullptr;
    if (cache_in_out && cache_in_out->has_cnn_cache()) {
        if (cache_in_out->cnn_B != B || cache_in_out->cnn_C != C) {
            LOG_ERROR( "forward_chunk: cnn_cache shape mismatch\n");
            ggml_free(ctx);
            return false;
        }
        cnn_upload_tcb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cache_in_out->cnn_T, C, B);
        cnn_ctb        = ggml_cont(ctx, ggml_permute(ctx, cnn_upload_tcb, 1, 0, 2, 3));
    }
    if (cache_in_out && cache_in_out->has_att_cache()) {
        if (cache_in_out->att_B != B) {
            LOG_ERROR( "forward_chunk: att_cache shape mismatch (B)\n");
            ggml_free(ctx);
            return false;
        }
        const int64_t BL = cache_in_out->att_B * cache_in_out->att_L;
        att = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, cache_in_out->att_E, cache_in_out->att_T, cache_in_out->att_H, BL);
    }
    ggml_tensor * new_cnn_ctb = nullptr;
    ggml_tensor * new_att     = nullptr;
    ggml_tensor * ys_ctb =
        model_->build_forward_chunk_graph(ctx, xs_ctb, last_chunk, cnn_ctb, att, &new_cnn_ctb, &new_att);
    if (!ys_ctb || !new_cnn_ctb || !new_att) {
        ggml_free(ctx);
        return false;
    }
    ggml_tensor * new_cnn_tcb = ggml_cont(ctx, ggml_permute(ctx, new_cnn_ctb, 1, 0, 2, 3));
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE * 256, false);
    ggml_build_forward_expand(gf, ys_ctb);
    ggml_build_forward_expand(gf, new_cnn_tcb);
    ggml_build_forward_expand(gf, new_att);
    if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
        ggml_free(ctx);
        return false;
    }
    backend_tensor_set(backend_, xs_ctb, xs_btc, (size_t) B * (size_t) dt * (size_t) C * sizeof(float));
    if (cnn_upload_tcb && cache_in_out) {
        backend_tensor_set(backend_, cnn_upload_tcb, cache_in_out->cnn_cache_bct.data(),
                                         cache_in_out->cnn_cache_bct.size() * sizeof(float));
    }
    if (att && cache_in_out) {
        backend_tensor_set(backend_, att, cache_in_out->att_cache_lbhte.data(),
                                         cache_in_out->att_cache_lbhte.size() * sizeof(float));
    }
    {
        std::shared_ptr<ueLinearNoSubsampling> e = model_->embed();
        if (e && e->pos_enc()) {
            std::shared_ptr<ueEspnetRelPositionalEncoding> pe = e->pos_enc();
            if (ggml_tensor * pos1 = ggml_get_tensor(ctx, "ue_uce_pos_stream1")) {
                const int32_t      size1 = (int32_t) ((pos1->ne[1] + 1) / 2);
                std::vector<float> host;
                pe->position_encoding_host(size1, host);
                backend_tensor_set(backend_, pos1, host.data(), host.size() * sizeof(float));
            }
            if (ggml_tensor * pos2 = ggml_get_tensor(ctx, "ue_uce_pos_stream2")) {
                const int32_t      size2 = (int32_t) ((pos2->ne[1] + 1) / 2);
                std::vector<float> host;
                pe->position_encoding_host(size2, host);
                backend_tensor_set(backend_, pos2, host.data(), host.size() * sizeof(float));
            }
        }
    }
    const ggml_status st = ggml_backend_graph_compute(backend_, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        return false;
    }
    if (ue_loader_backend_is_device(backend_)) {
        ggml_backend_synchronize(backend_);
    }
    {
        const size_t nbytes = ggml_nbytes(ys_ctb);
        ys_btc_out.resize(nbytes / sizeof(float));
        ggml_backend_tensor_get(ys_ctb, ys_btc_out.data(), 0, nbytes);
    }
    if (cache_in_out) {
        const size_t cnn_bytes = ggml_nbytes(new_cnn_tcb);
        cache_in_out->cnn_cache_bct.resize(cnn_bytes / sizeof(float));
        ggml_backend_tensor_get(new_cnn_tcb, cache_in_out->cnn_cache_bct.data(), 0, cnn_bytes);
        cache_in_out->cnn_B = B;
        cache_in_out->cnn_C = C;
        cache_in_out->cnn_T = new_cnn_tcb->ne[0];
        const size_t att_bytes = ggml_nbytes(new_att);
        cache_in_out->att_cache_lbhte.resize(att_bytes / sizeof(float));
        ggml_backend_tensor_get(new_att, cache_in_out->att_cache_lbhte.data(), 0, att_bytes);
        cache_in_out->att_E = new_att->ne[0];
        cache_in_out->att_T = new_att->ne[1];
        cache_in_out->att_H = new_att->ne[2];
        cache_in_out->att_B = B;
        cache_in_out->att_L = (new_att->ne[3] / B);
    }
    ggml_free(ctx);
    return true;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
ggml_tensor * ue_mha_reshape_heads_4d(ggml_context * ctx,
                               ggml_tensor *  x_ctb,
                               int            head_dim,
                               int            num_heads,
                               int64_t        T,
                               int64_t        B) {
    return ggml_reshape_4d(ctx, x_ctb, head_dim, num_heads, T, B);
}
ggml_tensor * ue_mha_flatten_heads_qk(ggml_context * ctx,
                               ggml_tensor *  heads_dhtb,
                               int            head_dim,
                               int64_t        T,
                               int64_t        B,
                               int            num_heads) {
    if (!heads_dhtb) {
        return nullptr;
    }
    ggml_tensor * permuted   = ggml_permute(ctx, heads_dhtb, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, head_dim, T, (int64_t) num_heads * B);
}
ggml_tensor * ue_mha_flatten_heads_v(ggml_context * ctx,
                              ggml_tensor *  heads_dhtb,
                              int            head_dim,
                              int64_t        T,
                              int64_t        B,
                              int            num_heads) {
    if (!heads_dhtb) {
        return nullptr;
    }
    ggml_tensor * flat_qk    = ue_mha_flatten_heads_qk(ctx, heads_dhtb, head_dim, T, B, num_heads);
    ggml_tensor * permuted   = ggml_permute(ctx, flat_qk, 1, 0, 2, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, T, head_dim, (int64_t) num_heads * B);
}
ggml_tensor * ue_mha_merge_heads_to_channels(ggml_context * ctx,
                                      ggml_tensor *  heads_flat_dtbH,
                                      int            head_dim,
                                      int            num_heads,
                                      int64_t        T,
                                      int64_t        B) {
    if (!heads_flat_dtbH) {
        return nullptr;
    }
    ggml_tensor * view4d     = ggml_reshape_4d(ctx, heads_flat_dtbH, head_dim, T, num_heads, B);
    ggml_tensor * permuted   = ggml_permute(ctx, view4d, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, (int64_t) head_dim * num_heads, T, B);
}
// 从张量中切片
ggml_tensor * ue_mha_slice_att_cache(ggml_context * ctx, ggml_tensor * cache, int head_dim, bool value_slice) {
    if (!cache) {
        return nullptr;
    }
    const int64_t t_cache   = cache->ne[1];
    const int64_t num_heads = cache->ne[2];
    const int64_t B         = cache->ne[3];
    const size_t offset = value_slice ? (size_t) head_dim * cache->nb[0] : 0;
    return ggml_view_4d(ctx, cache, head_dim, t_cache, num_heads, B, cache->nb[1], cache->nb[2], cache->nb[3], offset);
}
// 调整张量维度顺序
ggml_tensor * ue_mha_permute_cache_to_heads(ggml_context * ctx, ggml_tensor * cache_slice_dthb) {
    if (!cache_slice_dthb) {
        return nullptr;
    }
    return ggml_permute(ctx, cache_slice_dthb, 0, 2, 1, 3);
}
// 拼接 k v 缓存
ggml_tensor * ue_mha_build_new_att_cache(ggml_context * ctx, ggml_tensor * k_heads_dhtb, ggml_tensor * v_heads_dhtb) {
    if (!k_heads_dhtb || !v_heads_dhtb) {
        return nullptr;
    }
    // 1.C: 同 fm_attn_build_new_att_cache，去掉 3 次冗余 ggml_cont。
    ggml_tensor * k_perm = ggml_permute(ctx, k_heads_dhtb, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, v_heads_dhtb, 0, 2, 1, 3);
    return ggml_concat(ctx, k_perm, v_perm, 0);
}
//
ggml_tensor * ue_mha_mul_mat_checked(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, const char * label) {
    const bool ok = (a && b) && (a->ne[0] == b->ne[0]) && (b->ne[2] % a->ne[2] == 0) && (b->ne[3] % a->ne[3] == 0);
    if (!ok) {
        LOG_ERROR(
                     "[ueMultiHeadedAttention] mul_mat mismatch (%s): "
                     "a.ne=(%lld,%lld,%lld,%lld) b.ne=(%lld,%lld,%lld,%lld)\n",
                     label, (a ? a->ne[0] : -1LL), (a ? a->ne[1] : -1LL), (a ? a->ne[2] : -1LL), (a ? a->ne[3] : -1LL),
                     (b ? b->ne[0] : -1LL), (b ? b->ne[1] : -1LL), (b ? b->ne[2] : -1LL), (b ? b->ne[3] : -1LL));
    }
    return ggml_mul_mat(ctx, a, b);
}
ggml_tensor * ue_mha_prepare_valid_mask_bh(ggml_context * ctx,
                                    ggml_tensor *  mask_valid,
                                    int64_t        T_k,
                                    int64_t        T_q,
                                    int64_t        B,
                                    int            num_heads) {
    if (!mask_valid) {
        return nullptr;
    }
    if (mask_valid->ne[0] == 0 || mask_valid->ne[1] == 0 || mask_valid->ne[2] == 0) {
        return nullptr;
    }
    ggml_tensor * m_f32 = (mask_valid->type == GGML_TYPE_F32) ? mask_valid : ggml_cast(ctx, mask_valid, GGML_TYPE_F32);
    ggml_tensor * m_tqb = nullptr;
    const bool    is_2d = (m_f32->ne[2] == 1 && m_f32->ne[3] == 1);
    const bool    is_3d = (m_f32->ne[3] == 1 && m_f32->ne[2] == B);
    if (is_2d) {
        ggml_tensor * m2 = m_f32;
        if (m2->ne[0] != T_k) {
            m2 = ggml_view_2d(ctx, m2, T_k, B, m2->nb[1], 0);
        }
        ggml_tensor * m_t1b = ggml_reshape_3d(ctx, m2, T_k, 1, B);
        ggml_tensor * tmpl  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T_k, T_q, B);
        m_tqb               = ggml_repeat(ctx, m_t1b, tmpl);
    } else if (is_3d) {
        ggml_tensor * m3 = m_f32;
        if (m3->ne[0] != T_k) {
            m3 = ggml_view_3d(ctx, m3, T_k, m3->ne[1], B, m3->nb[1], m3->nb[2], 0);
        }
        if (m3->ne[1] == 1 && T_q > 1) {
            ggml_tensor * tmpl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T_k, T_q, B);
            m_tqb              = ggml_repeat(ctx, m3, tmpl);
        } else {
            m_tqb = m3;
        }
    } else {
    }
    ggml_tensor * m_4d      = ggml_reshape_4d(ctx, m_tqb, T_k, T_q, 1, B);
    ggml_tensor * tmpl_4d   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T_k, T_q, num_heads, B);
    ggml_tensor * m_hb      = ggml_repeat(ctx, m_4d, tmpl_4d);
    ggml_tensor * m_hb_cont = ggml_cont(ctx, m_hb);
    return ggml_reshape_3d(ctx, m_hb_cont, T_k, T_q, B * num_heads);
}
}  // namespace
ueMultiHeadedAttention::ueMultiHeadedAttention(int32_t n_head, int32_t n_feat, float dropout_rate, bool key_bias) :
    n_head_(n_head),
    n_feat_(n_feat),
    dropout_rate_(dropout_rate),
    key_bias_(key_bias) {
    d_k_ = (n_head_ > 0) ? (n_feat_ / n_head_) : 0;
}
void ueMultiHeadedAttention::set_parameters(ggml_tensor * linear_q_weight,
                                            ggml_tensor * linear_q_bias,
                                            ggml_tensor * linear_k_weight,
                                            ggml_tensor * linear_k_bias,
                                            ggml_tensor * linear_v_weight,
                                            ggml_tensor * linear_v_bias,
                                            ggml_tensor * linear_out_weight,
                                            ggml_tensor * linear_out_bias) {
    linear_q_weight_   = linear_q_weight;
    linear_q_bias_     = linear_q_bias;
    linear_k_weight_   = linear_k_weight;
    linear_k_bias_     = linear_k_bias;
    linear_v_weight_   = linear_v_weight;
    linear_v_bias_     = linear_v_bias;
    linear_out_weight_ = linear_out_weight;
    linear_out_bias_   = linear_out_bias;
}
void ueMultiHeadedAttention::build_forward_qkv(ggml_context * ctx,
                                               ggml_tensor *  query_ctb,
                                               ggml_tensor *  key_ctb,
                                               ggml_tensor *  value_ctb,
                                               ggml_tensor ** q_dhtb_out,
                                               ggml_tensor ** k_dhtb_out,
                                               ggml_tensor ** v_dhtb_out) const {
    if (q_dhtb_out) {
        *q_dhtb_out = nullptr;
    }
    if (k_dhtb_out) {
        *k_dhtb_out = nullptr;
    }
    if (v_dhtb_out) {
        *v_dhtb_out = nullptr;
    }
    if (!ctx || !query_ctb || !key_ctb || !value_ctb) {
        return;
    }
    const int64_t Bq = query_ctb->ne[2];
    const int64_t Tq = query_ctb->ne[1];
    const int64_t Cq = query_ctb->ne[0];
    const int64_t Bk = key_ctb->ne[2];
    const int64_t Tk = key_ctb->ne[1];
    const int64_t Ck = key_ctb->ne[0];
    const int64_t Bv = value_ctb->ne[2];
    const int64_t Tv = value_ctb->ne[1];
    const int64_t Cv = value_ctb->ne[0];
    ggml_tensor * q_ctb = ue_build_linear(ctx, query_ctb, linear_q_weight_, linear_q_bias_);
    ggml_tensor * k_ctb = ue_build_linear(ctx, key_ctb, linear_k_weight_, key_bias_ ? linear_k_bias_ : nullptr);
    ggml_tensor * v_ctb = ue_build_linear(ctx, value_ctb, linear_v_weight_, linear_v_bias_);
    ggml_tensor * q_dhtb = ue_mha_reshape_heads_4d(ctx, q_ctb, d_k_, n_head_, Tq, Bq);
    ggml_tensor * k_dhtb = ue_mha_reshape_heads_4d(ctx, k_ctb, d_k_, n_head_, Tk, Bq);
    ggml_tensor * v_dhtb = ue_mha_reshape_heads_4d(ctx, v_ctb, d_k_, n_head_, Tk, Bq);
    if (q_dhtb_out) {
        *q_dhtb_out = q_dhtb;
    }
    if (k_dhtb_out) {
        *k_dhtb_out = k_dhtb;
    }
    if (v_dhtb_out) {
        *v_dhtb_out = v_dhtb;
    }
}
// 构建注意力计算图
ggml_tensor * ueMultiHeadedAttention::build_forward_attention(ggml_context * ctx,
                                                              ggml_tensor *  value_dhtb,
                                                              ggml_tensor *  scores_ktqh_b,
                                                              ggml_tensor *  mask) const {
    if (!ctx || !value_dhtb || !scores_ktqh_b) {
        return nullptr;
    }
    const int64_t T_k = scores_ktqh_b->ne[0];
    const int64_t T_q = scores_ktqh_b->ne[1];
    const int64_t H   = scores_ktqh_b->ne[2];
    const int64_t B   = scores_ktqh_b->ne[3];
    ggml_tensor * scores_cont = ggml_cont(ctx, scores_ktqh_b);
    ggml_tensor * scores_bh   = ggml_reshape_3d(ctx, scores_cont, T_k, T_q, B * H);
    ggml_tensor * probs = nullptr;
    if (mask != nullptr) {
        ggml_tensor * valid_bh      = ue_mha_prepare_valid_mask_bh(ctx, mask, T_k, T_q, B, (int) H);
        ggml_tensor * one_f32       = ggml_arange(ctx, 1.0f, 2.0f, 1.0f);
        // 🔧 用 ggml_add + ggml_repeat 替代 ggml_add1，支持 Metal 加速
        ggml_tensor * neg_valid     = ggml_neg(ctx, valid_bh);
        ggml_tensor * one_rep       = ggml_repeat(ctx, one_f32, neg_valid);
        ggml_tensor * masked_bh     = ggml_add(ctx, neg_valid, one_rep);
        ggml_tensor * mask_add      = ggml_scale(ctx, masked_bh, -1e9f);
        ggml_tensor * scores_masked = ggml_add(ctx, scores_bh, mask_add);
        probs                       = ggml_soft_max(ctx, scores_masked);
        probs                       = ggml_mul(ctx, probs, valid_bh);
    } else {
        probs = ggml_soft_max(ctx, scores_bh);
    }
    (void) dropout_rate_;
    ggml_tensor * v_flat  = ue_mha_flatten_heads_v(ctx, value_dhtb, d_k_, T_k, B, n_head_);
    ggml_tensor * context = ue_mha_mul_mat_checked(ctx, v_flat, probs, "v@p");
    ggml_tensor * merged  = ue_mha_merge_heads_to_channels(ctx, context, d_k_, n_head_, T_q, B);
    return ue_build_linear(ctx, merged, linear_out_weight_, linear_out_bias_);
}
// 构建计算图
ggml_tensor * ueMultiHeadedAttention::build_forward_graph(ggml_context * ctx,
                                                          ggml_tensor *  query_ctb,
                                                          ggml_tensor *  key_ctb,
                                                          ggml_tensor *  value_ctb,
                                                          ggml_tensor *  mask,
                                                          ggml_tensor *  pos_emb,
                                                          ggml_tensor *  cache,
                                                          ggml_tensor ** new_cache_out) const {
    if (new_cache_out) {
        *new_cache_out = nullptr;
    }
    (void) pos_emb;
    if (!ctx || !query_ctb || !key_ctb || !value_ctb) {
        return nullptr;
    }
    const int64_t B  = query_ctb->ne[2];
    const int64_t Tq = query_ctb->ne[1];
    const int64_t C  = query_ctb->ne[0];
    ggml_tensor * q_heads = nullptr;
    ggml_tensor * k_heads = nullptr;
    ggml_tensor * v_heads = nullptr;
    build_forward_qkv(ctx, query_ctb, key_ctb, value_ctb, &q_heads, &k_heads, &v_heads);
    ggml_tensor * k_total = k_heads;
    ggml_tensor * v_total = v_heads;
    int64_t       t_cache = 0;
    if (cache != nullptr && cache->ne[0] > 0) {
        t_cache = cache->ne[1];
        ggml_tensor * k_cache_slice = ue_mha_slice_att_cache(ctx, cache, d_k_, false);
        ggml_tensor * v_cache_slice = ue_mha_slice_att_cache(ctx, cache, d_k_, true);
        ggml_tensor * k_cache_heads = ue_mha_permute_cache_to_heads(ctx, k_cache_slice);
        ggml_tensor * v_cache_heads = ue_mha_permute_cache_to_heads(ctx, v_cache_slice);
        k_total = ggml_concat(ctx, k_cache_heads, k_heads, 2);
        v_total = ggml_concat(ctx, v_cache_heads, v_heads, 2);
    }
    const int64_t T_k = k_total->ne[2];
    if (new_cache_out) {
        *new_cache_out = ue_mha_build_new_att_cache(ctx, k_total, v_total);
    }
    ggml_tensor * q_flat = ue_mha_flatten_heads_qk(ctx, q_heads, d_k_, Tq, B, n_head_);
    ggml_tensor * k_flat = ue_mha_flatten_heads_qk(ctx, k_total, d_k_, T_k, B, n_head_);
    ggml_tensor * scores_bh = ue_mha_mul_mat_checked(ctx, k_flat, q_flat, "k@q");
    scores_bh               = ggml_scale(ctx, scores_bh, 1.0f / std::sqrt((float) d_k_));
    ggml_tensor * scores_4d = ggml_reshape_4d(ctx, scores_bh, T_k, Tq, n_head_, B);
    ggml_tensor * mask_use = mask;
    if (mask_use && (mask_use->ne[0] == 0 || mask_use->ne[1] == 0 || mask_use->ne[2] == 0)) {
        mask_use = nullptr;
    }
    return build_forward_attention(ctx, v_total, scores_4d, mask_use);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
// 初始化位置感知前馈网络
uePositionwiseFeedForward::uePositionwiseFeedForward(int32_t      idim,
                                                     int32_t      hidden_units,
                                                     float        dropout_rate,
                                                     const char * activation) :
    idim_(idim),
    hidden_units_(hidden_units),
    dropout_rate_(dropout_rate),
    activation_(activation ? activation : "relu") {}
void uePositionwiseFeedForward::set_parameters(ggml_tensor * w1_weight,
                                               ggml_tensor * w1_bias,
                                               ggml_tensor * w2_weight,
                                               ggml_tensor * w2_bias) {
    w1_weight_ = w1_weight;
    w1_bias_   = w1_bias;
    w2_weight_ = w2_weight;
    w2_bias_   = w2_bias;
}
// 构建前向计算图
ggml_tensor * uePositionwiseFeedForward::build_forward_graph(ggml_context * ctx, ggml_tensor * xs_ctb) const {
    if (ctx == nullptr || xs_ctb == nullptr) {
        return nullptr;
    }
    const int64_t C = xs_ctb->ne[0];
    ggml_tensor * h = ue_build_linear(ctx, xs_ctb, w1_weight_, w1_bias_);
    if (activation_ != nullptr) {
        const std::string act(activation_);
        if (act == "identity" || act == "none") {
        } else if (act == "swish" || act == "silu" || act == "SiLU") {
            h = ggml_silu(ctx, h);
        } else if (act == "gelu" || act == "GELU") {
            h = ggml_gelu(ctx, h);
        } else {
            h = ggml_relu(ctx, h);
        }
    }
    (void) dropout_rate_;
    ggml_tensor * y = ue_build_linear(ctx, h, w2_weight_, w2_bias_);
    return y;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
// 构建 1D 卷积计算图
static ggml_tensor * ue_prelook_conv1d_im2col_f32_n1(ggml_context * ctx,
                                          ggml_tensor *  w_kic_oc,
                                          ggml_tensor *  x_tcb,
                                          int            stride,
                                          int            padding,
                                          int            dilation) {
    const int64_t K    = w_kic_oc->ne[0];
    const int64_t Cin  = w_kic_oc->ne[1];
    const int64_t Cout = w_kic_oc->ne[2];
    ggml_tensor * im2col = ggml_im2col(ctx, w_kic_oc, x_tcb, stride, 0, padding, 0, dilation, 0, false, GGML_TYPE_F32);
    ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]);
    ggml_tensor * w_2d = ggml_reshape_2d(ctx, w_kic_oc, K * Cin, Cout);
    ggml_tensor * mm = ggml_mul_mat(ctx, im2col_2d, w_2d);
    ggml_tensor * y_tcb = ggml_reshape_3d(ctx, mm, im2col->ne[1], Cout, im2col->ne[2]);
    return y_tcb;
}
static ggml_tensor * ue_prelook_build_pad_zeros_ctb(ggml_context * ctx, int64_t C, int64_t Tpad, int64_t B) {
    ggml_tensor * zero_scalar = ggml_arange(ctx, 0.0f, 1.0f, 1.0f);
    ggml_tensor * pad_4d      = ggml_repeat_4d(ctx, zero_scalar, C, Tpad, B, 1);
    ggml_tensor * pad_3d      = ggml_reshape_3d(ctx, pad_4d, C, Tpad, B);
    return ggml_cont(ctx, pad_3d);
}
static ggml_tensor * ue_prelook_build_conv1d_f32_ctb(ggml_context * ctx,
                                          ggml_tensor *  w_kic_oc,
                                          ggml_tensor *  b_oc,
                                          ggml_tensor *  x_ctb) {
    const int64_t Cin  = x_ctb->ne[0];
    const int64_t B    = x_ctb->ne[2];
    const int64_t K    = w_kic_oc->ne[0];
    const int64_t Cinw = w_kic_oc->ne[1];
    const int64_t Cout = w_kic_oc->ne[2];
    ggml_tensor * x_tcb = ggml_permute(ctx, x_ctb, 1, 0, 2, 3);
    x_tcb               = ggml_cont(ctx, x_tcb);
    ggml_tensor * y_tcb = nullptr;
    for (int64_t b_idx = 0; b_idx < B; ++b_idx) {
        const size_t  offset = x_tcb->nb[2] * static_cast<size_t>(b_idx);
        ggml_tensor * x_b = ggml_view_3d(ctx, x_tcb, x_tcb->ne[0], x_tcb->ne[1], 1, x_tcb->nb[1], x_tcb->nb[2], offset);
        ggml_tensor * y_b = ue_prelook_conv1d_im2col_f32_n1(ctx, w_kic_oc, x_b, 1, 0, 1);
        if (y_tcb == nullptr) {
            y_tcb = y_b;
        } else {
            y_tcb = ggml_concat(ctx, y_tcb, y_b, 2);
        }
    }
    ggml_tensor * y_ctb = ggml_permute(ctx, y_tcb, 1, 0, 2, 3);
    y_ctb               = ggml_cont(ctx, y_ctb);
    if (b_oc != nullptr) {
        ggml_tensor * b_bcast = ggml_reshape_3d(ctx, b_oc, Cout, 1, 1);
        y_ctb                 = ggml_add(ctx, y_ctb, b_bcast);
    }
    return y_ctb;
}
static ggml_tensor * ue_prelook_slice_time_ctb(ggml_context * ctx, ggml_tensor * x_ctb, int64_t t0, int64_t tlen) {
    const size_t  off = x_ctb->nb[1] * static_cast<size_t>(t0);
    ggml_tensor * v   = ggml_view_3d(ctx, x_ctb, x_ctb->ne[0], tlen, x_ctb->ne[2], x_ctb->nb[1], x_ctb->nb[2], off);
    return ggml_cont(ctx, v);
}
}  // namespace
// 初始化前向prelook
uePreLookaheadLayer::uePreLookaheadLayer(int32_t channels, int32_t pre_lookahead_len) :
    channels_(channels),
    pre_lookahead_len_(pre_lookahead_len) {}
void uePreLookaheadLayer::set_parameters(ggml_tensor * conv1_weight,
                                         ggml_tensor * conv1_bias,
                                         ggml_tensor * conv2_weight,
                                         ggml_tensor * conv2_bias) {
    conv1_weight_ = conv1_weight;
    conv1_bias_   = conv1_bias;
    conv2_weight_ = conv2_weight;
    conv2_bias_   = conv2_bias;
}
// 构建前向计算图
ggml_tensor * uePreLookaheadLayer::build_forward_graph(ggml_context * ctx, ggml_tensor * inputs_ctb) const {
    if (ctx == nullptr || inputs_ctb == nullptr) {
        return nullptr;
    }
    const int64_t C = inputs_ctb->ne[0];
    const int64_t T = inputs_ctb->ne[1];
    const int64_t B = inputs_ctb->ne[2];
    const int64_t K1 = conv1_weight_->ne[0];
    ggml_tensor * pad_r = ue_prelook_build_pad_zeros_ctb(ctx, C, pre_lookahead_len_, B);
    ggml_tensor * x_cat = ggml_concat(ctx, inputs_ctb, pad_r, 1);
    x_cat               = ggml_cont(ctx, x_cat);
    ggml_tensor * y1 = ue_prelook_build_conv1d_f32_ctb(ctx, conv1_weight_, conv1_bias_, x_cat);
    y1 = ggml_leaky_relu(ctx, y1, 0.01f, false);
    y1 = ggml_cont(ctx, y1);
    const int64_t K2 = conv2_weight_->ne[0];
    ggml_tensor * pad_l2 = ue_prelook_build_pad_zeros_ctb(ctx, C, 2, B);
    ggml_tensor * y1_cat = ggml_concat(ctx, pad_l2, y1, 1);
    y1_cat               = ggml_cont(ctx, y1_cat);
    ggml_tensor * y2 = ue_prelook_build_conv1d_f32_ctb(ctx, conv2_weight_, conv2_bias_, y1_cat);
    y2               = ggml_cont(ctx, y2);
    ggml_tensor * out = ggml_add(ctx, y2, inputs_ctb);
    return ggml_cont(ctx, out);
}
ggml_tensor * uePreLookaheadLayer::build_forward_chunk_graph(ggml_context * ctx,
                                                             ggml_tensor *  inputs_ctb,
                                                             ggml_tensor *  cache_ctb,
                                                             ggml_tensor ** new_cache_ctb_out) const {
    if (new_cache_ctb_out) {
        *new_cache_ctb_out = nullptr;
    }
    if (ctx == nullptr || inputs_ctb == nullptr) {
        return nullptr;
    }
    const int64_t C  = inputs_ctb->ne[0];
    const int64_t dt = inputs_ctb->ne[1];
    const int64_t B  = inputs_ctb->ne[2];
    const int64_t K1 = conv1_weight_->ne[0];
    ggml_tensor * y1 = ue_prelook_build_conv1d_f32_ctb(ctx, conv1_weight_, conv1_bias_, inputs_ctb);
    y1               = ggml_leaky_relu(ctx, y1, 0.01f, false);
    y1               = ggml_cont(ctx, y1);
    const int64_t t1 = y1->ne[1];
    const int64_t new_cache_frames = std::min<int64_t>(t1, cache_t());
    ggml_tensor * new_cache = ue_prelook_slice_time_ctb(ctx, y1, t1 - new_cache_frames, new_cache_frames);
    if (new_cache_ctb_out) {
        *new_cache_ctb_out = new_cache;
    }
    ggml_tensor * cache = cache_ctb;
    if (cache == nullptr) {
        cache = ue_prelook_build_pad_zeros_ctb(ctx, C, cache_t(), B);
    } else {
    }
    ggml_tensor * y1_cat = ggml_concat(ctx, cache, y1, 1);
    y1_cat               = ggml_cont(ctx, y1_cat);
    ggml_tensor * y2 = ue_prelook_build_conv1d_f32_ctb(ctx, conv2_weight_, conv2_bias_, y1_cat);
    y2               = ggml_cont(ctx, y2);
    ggml_tensor * in_trunc = ue_prelook_slice_time_ctb(ctx, inputs_ctb, 0, t1);
    ggml_tensor * out      = ggml_add(ctx, y2, in_trunc);
    return ggml_cont(ctx, out);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
ggml_tensor * ue_rel_mha_reshape_heads_4d(ggml_context * ctx,
                               ggml_tensor *  x_ctb,
                               int            head_dim,
                               int            num_heads,
                               int64_t        T,
                               int64_t        B) {
    return ggml_reshape_4d(ctx, x_ctb, head_dim, num_heads, T, B);
}
ggml_tensor * ue_rel_mha_flatten_heads_qk(ggml_context * ctx,
                               ggml_tensor *  heads_dhtb,
                               int            head_dim,
                               int64_t        T,
                               int64_t        B,
                               int            num_heads) {
    if (!heads_dhtb) {
        return nullptr;
    }
    ggml_tensor * permuted   = ggml_permute(ctx, heads_dhtb, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, head_dim, T, (int64_t) num_heads * B);
}
// 把通道维 reshape 成 head 维度
ggml_tensor * ue_rel_mha_flatten_heads_v(ggml_context * ctx,
                              ggml_tensor *  heads_dhtb,
                              int            head_dim,
                              int64_t        T,
                              int64_t        B,
                              int            num_heads) {
    if (!heads_dhtb) {
        return nullptr;
    }
    ggml_tensor * flat_qk    = ue_rel_mha_flatten_heads_qk(ctx, heads_dhtb, head_dim, T, B, num_heads);
    ggml_tensor * permuted   = ggml_permute(ctx, flat_qk, 1, 0, 2, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, T, head_dim, (int64_t) num_heads * B);
}
ggml_tensor * ue_rel_mha_merge_heads_to_channels(ggml_context * ctx,
                                      ggml_tensor *  heads_flat_dtbH,
                                      int            head_dim,
                                      int            num_heads,
                                      int64_t        T,
                                      int64_t        B) {
    if (!heads_flat_dtbH) {
        return nullptr;
    }
    ggml_tensor * view4d     = ggml_reshape_4d(ctx, heads_flat_dtbH, head_dim, T, num_heads, B);
    ggml_tensor * permuted   = ggml_permute(ctx, view4d, 0, 2, 1, 3);
    ggml_tensor * contiguous = ggml_cont(ctx, permuted);
    return ggml_reshape_3d(ctx, contiguous, (int64_t) head_dim * num_heads, T, B);
}
// 从张量中切片
ggml_tensor * ue_rel_mha_slice_att_cache(ggml_context * ctx, ggml_tensor * cache, int head_dim, bool value_slice) {
    if (!cache) {
        return nullptr;
    }
    const int64_t t_cache   = cache->ne[1];
    const int64_t num_heads = cache->ne[2];
    const int64_t B         = cache->ne[3];
    const size_t offset = value_slice ? (size_t) head_dim * cache->nb[0] : 0;
    return ggml_view_4d(ctx, cache, head_dim, t_cache, num_heads, B, cache->nb[1], cache->nb[2], cache->nb[3], offset);
}
// 调整张量维度顺序
ggml_tensor * ue_rel_mha_permute_cache_to_heads(ggml_context * ctx, ggml_tensor * cache_slice_dthb) {
    if (!cache_slice_dthb) {
        return nullptr;
    }
    return ggml_permute(ctx, cache_slice_dthb, 0, 2, 1, 3);
}
// 构建计算图
ggml_tensor * ue_rel_mha_build_new_att_cache(ggml_context * ctx, ggml_tensor * k_heads_dhtb, ggml_tensor * v_heads_dhtb) {
    if (!k_heads_dhtb || !v_heads_dhtb) {
        return nullptr;
    }
    // 1.C: 同 fm_attn_build_new_att_cache，去掉 3 次冗余 ggml_cont。
    ggml_tensor * k_perm = ggml_permute(ctx, k_heads_dhtb, 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, v_heads_dhtb, 0, 2, 1, 3);
    return ggml_concat(ctx, k_perm, v_perm, 0);
}
ggml_tensor * ue_rel_mha_mul_mat_checked(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, const char * label) {
    const bool ok = (a && b) && (a->ne[0] == b->ne[0]) && (b->ne[2] % a->ne[2] == 0) && (b->ne[3] % a->ne[3] == 0);
    if (!ok) {
        LOG_ERROR(
                     "[ueRelPositionMultiHeadedAttention] mul_mat mismatch (%s): "
                     "a.ne=(%lld,%lld,%lld,%lld) b.ne=(%lld,%lld,%lld,%lld)\n",
                     label, (a ? a->ne[0] : -1LL), (a ? a->ne[1] : -1LL), (a ? a->ne[2] : -1LL), (a ? a->ne[3] : -1LL),
                     (b ? b->ne[0] : -1LL), (b ? b->ne[1] : -1LL), (b ? b->ne[2] : -1LL), (b ? b->ne[3] : -1LL));
    }
    return ggml_mul_mat(ctx, a, b);
}
}  // namespace
ueRelPositionMultiHeadedAttention::ueRelPositionMultiHeadedAttention(int32_t n_head,
                                                                     int32_t n_feat,
                                                                     float   dropout_rate,
                                                                     bool    key_bias) :
    ueMultiHeadedAttention(n_head, n_feat, dropout_rate, key_bias) {}
void ueRelPositionMultiHeadedAttention::set_relpos_parameters(ggml_tensor * linear_pos_weight,
                                                              ggml_tensor * pos_bias_u,
                                                              ggml_tensor * pos_bias_v) {
    linear_pos_weight_ = linear_pos_weight;
    pos_bias_u_        = pos_bias_u;
    pos_bias_v_        = pos_bias_v;
}
// 构建计算图
ggml_tensor * ueRelPositionMultiHeadedAttention::build_rel_shift(ggml_context * ctx, ggml_tensor * x) const {
    if (!ctx || !x) {
        return nullptr;
    }
    const int64_t Tp = x->ne[0];
    const int64_t Tq = x->ne[1];
    const int64_t H  = x->ne[2];
    const int64_t B  = x->ne[3];
    ggml_tensor * zero_scalar = ggml_arange(ctx, 0.0f, 1.0f, 1.0f);
    ggml_tensor * zero_pad    = ggml_repeat_4d(ctx, zero_scalar, 1, Tq, H, B);
    ggml_tensor * x_padded = ggml_concat(ctx, zero_pad, x, 0);
    x_padded               = ggml_cont(ctx, x_padded);
    ggml_tensor * x_view = ggml_reshape_4d(ctx, x_padded, Tq, Tp + 1, H, B);
    ggml_tensor * x_sliced =
        ggml_view_4d(ctx, x_view, Tq, Tp, H, B, x_view->nb[1], x_view->nb[2], x_view->nb[3], x_view->nb[1]);
    ggml_tensor * x_sliced_cont = ggml_cont(ctx, x_sliced);
    ggml_tensor * x_view_as     = ggml_reshape_4d(ctx, x_sliced_cont, Tp, Tq, H, B);
    const int64_t Tp2 = Tp / 2 + 1;
    return ggml_view_4d(ctx, x_view_as, Tp2, Tq, H, B, x_view_as->nb[1], x_view_as->nb[2], x_view_as->nb[3], 0);
}
ggml_tensor * ueRelPositionMultiHeadedAttention::build_forward_graph(ggml_context * ctx,
                                                                     ggml_tensor *  query_ctb,
                                                                     ggml_tensor *  key_ctb,
                                                                     ggml_tensor *  value_ctb,
                                                                     ggml_tensor *  mask,
                                                                     ggml_tensor *  pos_emb,
                                                                     ggml_tensor *  cache,
                                                                     ggml_tensor ** new_cache_out) const {
    if (new_cache_out) {
        *new_cache_out = nullptr;
    }
    if (!ctx || !query_ctb || !key_ctb || !value_ctb || !pos_emb) {
        return nullptr;
    }
    const int64_t B  = query_ctb->ne[2];
    const int64_t Tq = query_ctb->ne[1];
    const int64_t C  = query_ctb->ne[0];
    ggml_tensor * q_heads = nullptr;
    ggml_tensor * k_heads = nullptr;
    ggml_tensor * v_heads = nullptr;
    build_forward_qkv(ctx, query_ctb, key_ctb, value_ctb, &q_heads, &k_heads, &v_heads);
    ggml_tensor * k_total = k_heads;
    ggml_tensor * v_total = v_heads;
    int64_t       t_cache = 0;
    if (cache != nullptr && cache->ne[0] > 0) {
        t_cache = cache->ne[1];
        ggml_tensor * k_cache_slice = ue_rel_mha_slice_att_cache(ctx, cache, d_k_, false);
        ggml_tensor * v_cache_slice = ue_rel_mha_slice_att_cache(ctx, cache, d_k_, true);
        ggml_tensor * k_cache_heads = ue_rel_mha_permute_cache_to_heads(ctx, k_cache_slice);
        ggml_tensor * v_cache_heads = ue_rel_mha_permute_cache_to_heads(ctx, v_cache_slice);
        k_total = ggml_concat(ctx, k_cache_heads, k_heads, 2);
        v_total = ggml_concat(ctx, v_cache_heads, v_heads, 2);
    }
    const int64_t Tk = k_total->ne[2];
    if (new_cache_out) {
        *new_cache_out = ue_rel_mha_build_new_att_cache(ctx, k_total, v_total);
    }
    const int64_t Bp = pos_emb->ne[2];
    ggml_tensor * pos_use = pos_emb;
    if (Bp == 1 && B > 1) {
        ggml_tensor * tmpl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, pos_emb->ne[1], B);
        pos_use            = ggml_repeat(ctx, pos_emb, tmpl);
    }
    ggml_tensor * p_ctb   = ue_build_linear(ctx, pos_use, linear_pos_weight_, nullptr);
    const int64_t Tp      = p_ctb->ne[1];
    ggml_tensor * p_heads = ue_rel_mha_reshape_heads_4d(ctx, p_ctb, d_k_, n_head_, Tp, B);
    ggml_tensor * u_4d  = ggml_reshape_4d(ctx, pos_bias_u_, d_k_, n_head_, 1, 1);
    ggml_tensor * v_4d  = ggml_reshape_4d(ctx, pos_bias_v_, d_k_, n_head_, 1, 1);
    ggml_tensor * u_rep = ggml_repeat_4d(ctx, u_4d, d_k_, n_head_, Tq, B);
    ggml_tensor * v_rep = ggml_repeat_4d(ctx, v_4d, d_k_, n_head_, Tq, B);
    ggml_tensor * q_u = ggml_add(ctx, q_heads, u_rep);
    ggml_tensor * q_v = ggml_add(ctx, q_heads, v_rep);
    ggml_tensor * q_u_flat  = ue_rel_mha_flatten_heads_qk(ctx, q_u, d_k_, Tq, B, n_head_);
    ggml_tensor * k_flat    = ue_rel_mha_flatten_heads_qk(ctx, k_total, d_k_, Tk, B, n_head_);
    ggml_tensor * matrix_ac = ue_rel_mha_mul_mat_checked(ctx, k_flat, q_u_flat, "relpos/ac");
    ggml_tensor * q_v_flat  = ue_rel_mha_flatten_heads_qk(ctx, q_v, d_k_, Tq, B, n_head_);
    ggml_tensor * p_flat    = ue_rel_mha_flatten_heads_qk(ctx, p_heads, d_k_, Tp, B, n_head_);
    ggml_tensor * matrix_bd = ue_rel_mha_mul_mat_checked(ctx, p_flat, q_v_flat, "relpos/bd");
    if (matrix_bd->ne[0] != matrix_ac->ne[0]) {
        ggml_tensor * bd_4d         = ggml_reshape_4d(ctx, matrix_bd, Tp, Tq, n_head_, B);
        ggml_tensor * bd_shift      = build_rel_shift(ctx, bd_4d);
        ggml_tensor * bd_shift_cont = ggml_cont(ctx, bd_shift);
        matrix_bd =
            ggml_reshape_3d(ctx, bd_shift_cont, bd_shift->ne[0], bd_shift->ne[1], bd_shift->ne[2] * bd_shift->ne[3]);
    }
    ggml_tensor * scores    = ggml_add(ctx, matrix_ac, matrix_bd);
    scores                  = ggml_scale(ctx, scores, 1.0f / std::sqrt((float) d_k_));
    ggml_tensor * scores_4d = ggml_reshape_4d(ctx, scores, Tk, Tq, n_head_, B);
    ggml_tensor * mask_use = mask;
    if (mask_use && (mask_use->ne[0] == 0 || mask_use->ne[1] == 0 || mask_use->ne[2] == 0)) {
        mask_use = nullptr;
    }
    return build_forward_attention(ctx, v_total, scores_4d, mask_use);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
// 线性无下采样输入层
namespace omni {
namespace upsample_encoder_v2 {
ueLinearNoSubsampling::ueLinearNoSubsampling(int32_t                                        idim,
                                             int32_t                                        odim,
                                             float                                          dropout_rate,
                                             std::shared_ptr<ueEspnetRelPositionalEncoding> pos_enc) :
    idim_(idim),
    odim_(odim),
    dropout_rate_(dropout_rate),
    pos_enc_(std::move(pos_enc)) {
    set_pos_enc(pos_enc_);
}
void ueLinearNoSubsampling::set_parameters(ggml_tensor * linear_weight,
                                           ggml_tensor * linear_bias,
                                           ggml_tensor * ln_weight,
                                           ggml_tensor * ln_bias) {
    linear_weight_ = linear_weight;
    linear_bias_   = linear_bias;
    ln_weight_     = ln_weight;
    ln_bias_       = ln_bias;
}
// 构建输入层前向计算图
ggml_tensor * ueLinearNoSubsampling::build_forward_graph(ggml_context * ctx,
                                                         ggml_tensor *  x_ctb,
                                                         ggml_tensor *  x_mask,
                                                         int32_t        offset,
                                                         ggml_tensor ** pos_emb_placeholder_out,
                                                         ggml_tensor ** out_mask_out) const {
    (void) dropout_rate_;
    if (!ctx || !x_ctb || !pos_enc_) {
        if (pos_emb_placeholder_out) {
            *pos_emb_placeholder_out = nullptr;
        }
        if (out_mask_out) {
            *out_mask_out = x_mask;
        }
        return nullptr;
    }
    ggml_tensor * y = ue_build_linear(ctx, x_ctb, linear_weight_, linear_bias_);
    y               = ue_build_layer_norm(ctx, y, ln_weight_, ln_bias_, 1e-5f);
    ggml_tensor * pos      = nullptr;
    ggml_tensor * y_scaled = pos_enc_->build_forward_graph(ctx, y, offset, &pos);
    if (pos_emb_placeholder_out) {
        *pos_emb_placeholder_out = pos;
    }
    if (out_mask_out) {
        *out_mask_out = x_mask;
    }
    return y_scaled;
}
// 构建输入层前向计算图
ggml_tensor * ueLinearNoSubsampling::build_forward_graph(ggml_context * ctx,
                                                         ggml_tensor *  x_ctb,
                                                         std::nullptr_t,
                                                         int32_t        offset,
                                                         ggml_tensor ** pos_emb_placeholder_out) const {
    ggml_tensor * out_mask = nullptr;
    return build_forward_graph(ctx, x_ctb, nullptr, offset, pos_emb_placeholder_out, &out_mask);
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
static ggml_tensor * ue_up1d_conv1d_im2col_f32_n1(ggml_context * ctx,
                                          ggml_tensor *  w_kic_oc,
                                          ggml_tensor *  x_tcb,
                                          int            stride,
                                          int            padding,
                                          int            dilation) {
    const int64_t K    = w_kic_oc->ne[0];
    const int64_t Cin  = w_kic_oc->ne[1];
    const int64_t Cout = w_kic_oc->ne[2];
    ggml_tensor * im2col = ggml_im2col(ctx, w_kic_oc, x_tcb, stride, 0, padding, 0, dilation, 0, false, GGML_TYPE_F32);
    ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]);
    ggml_tensor * w_2d = ggml_reshape_2d(ctx, w_kic_oc, K * Cin, Cout);
    ggml_tensor * mm = ggml_mul_mat(ctx, im2col_2d, w_2d);
    ggml_tensor * y_tcb = ggml_reshape_3d(ctx, mm, im2col->ne[1], Cout, im2col->ne[2]);
    return y_tcb;
}
// 构建计算图
static ggml_tensor * ue_up1d_repeat_upsample_ctb(ggml_context * ctx, ggml_tensor * x_ctb, int32_t up_factor) {
    const int64_t C = x_ctb->ne[0];
    const int64_t T = x_ctb->ne[1];
    const int64_t B = x_ctb->ne[2];
    ggml_tensor * x_4d = ggml_reshape_4d(ctx, x_ctb, C, 1, T, B);
    ggml_tensor * rep_4d = ggml_repeat_4d(ctx, x_4d, C, up_factor, T, B);
    ggml_tensor * y_ctb = ggml_reshape_3d(ctx, rep_4d, C, up_factor * T, B);
    return ggml_cont(ctx, y_ctb);
}
// 构建计算图
// 构建左侧补零
static ggml_tensor * ue_up1d_build_left_pad_zeros_ctb(ggml_context * ctx, int64_t C, int64_t Tpad, int64_t B) {
    ggml_tensor * zero_scalar = ggml_arange(ctx, 0.0f, 1.0f, 1.0f);
    ggml_tensor * pad_4d      = ggml_repeat_4d(ctx, zero_scalar, C, Tpad, B, 1);
    ggml_tensor * pad_3d      = ggml_reshape_3d(ctx, pad_4d, C, Tpad, B);
    return ggml_cont(ctx, pad_3d);
}
static ggml_tensor * ue_up1d_build_conv1d_f32_ctb(ggml_context * ctx,
                                          ggml_tensor *  w_kic_oc,
                                          ggml_tensor *  b_oc,
                                          ggml_tensor *  x_ctb) {
    const int64_t Cin  = x_ctb->ne[0];
    const int64_t B    = x_ctb->ne[2];
    const int64_t K    = w_kic_oc->ne[0];
    const int64_t Cinw = w_kic_oc->ne[1];
    const int64_t Cout = w_kic_oc->ne[2];
    ggml_tensor * x_tcb = ggml_permute(ctx, x_ctb, 1, 0, 2, 3);
    x_tcb               = ggml_cont(ctx, x_tcb);
    ggml_tensor * y_tcb = nullptr;
    for (int64_t b_idx = 0; b_idx < B; ++b_idx) {
        const size_t  offset = x_tcb->nb[2] * static_cast<size_t>(b_idx);
        ggml_tensor * x_b = ggml_view_3d(ctx, x_tcb, x_tcb->ne[0], x_tcb->ne[1], 1, x_tcb->nb[1], x_tcb->nb[2], offset);
        ggml_tensor * y_b = ue_up1d_conv1d_im2col_f32_n1(ctx, w_kic_oc, x_b, 1, 0, 1);
        if (y_tcb == nullptr) {
            y_tcb = y_b;
        } else {
            y_tcb = ggml_concat(ctx, y_tcb, y_b, 2);
        }
    }
    ggml_tensor * y_ctb = ggml_permute(ctx, y_tcb, 1, 0, 2, 3);
    y_ctb               = ggml_cont(ctx, y_ctb);
    if (b_oc != nullptr) {
        ggml_tensor * b_bcast = ggml_reshape_3d(ctx, b_oc, Cout, 1, 1);
        y_ctb                 = ggml_add(ctx, y_ctb, b_bcast);
    }
    return y_ctb;
}
}  // namespace
ueUpsample1D::ueUpsample1D(int32_t channels, int32_t out_channels, int32_t stride, float scale_factor) :
    channels_(channels),
    out_channels_(out_channels),
    stride_(stride),
    scale_factor_(scale_factor) {}
// 绑定参数
void ueUpsample1D::set_parameters(ggml_tensor * conv_weight, ggml_tensor * conv_bias) {
    conv_weight_ = conv_weight;
    conv_bias_   = conv_bias;
}
// 构建前向计算图
// 构建上采样前向计算图
ggml_tensor * ueUpsample1D::build_forward_graph(ggml_context * ctx, ggml_tensor * inputs_ctb) const {
    if (ctx == nullptr || inputs_ctb == nullptr) {
        return nullptr;
    }
    const int64_t C = inputs_ctb->ne[0];
    const int64_t B = inputs_ctb->ne[2];
    const int32_t up_factor = static_cast<int32_t>(std::llround(static_cast<double>(scale_factor_)));
    const int     pad_left = stride_ * 2;
    const int64_t K        = conv_weight_->ne[0];
    ggml_tensor * up_ctb  = ue_up1d_repeat_upsample_ctb(ctx, inputs_ctb, up_factor);
    ggml_tensor * pad_ctb = ue_up1d_build_left_pad_zeros_ctb(ctx, C, pad_left, B);
    ggml_tensor * x_cat   = ggml_concat(ctx, pad_ctb, up_ctb, 1);
    x_cat                 = ggml_cont(ctx, x_cat);
    return ue_up1d_build_conv1d_f32_ctb(ctx, conv_weight_, conv_bias_, x_cat);
}
ggml_tensor * ueUpsample1D::build_forward_chunk_graph(ggml_context * ctx,
                                                      ggml_tensor *  inputs_ctb,
                                                      ggml_tensor *  cache_ctb,
                                                      ggml_tensor ** new_cache_ctb_out) const {
    if (new_cache_ctb_out) {
        *new_cache_ctb_out = nullptr;
    }
    if (ctx == nullptr || inputs_ctb == nullptr) {
        return nullptr;
    }
    const int64_t C = inputs_ctb->ne[0];
    const int64_t B = inputs_ctb->ne[2];
    const int32_t up_factor = static_cast<int32_t>(std::llround(static_cast<double>(scale_factor_)));
    const int     cache_t = stride_ * 2;
    const int64_t K       = conv_weight_->ne[0];
    ggml_tensor * up_ctb = ue_up1d_repeat_upsample_ctb(ctx, inputs_ctb, up_factor);
    ggml_tensor * cache_use = cache_ctb;
    if (cache_use == nullptr) {
        cache_use = ue_up1d_build_left_pad_zeros_ctb(ctx, C, cache_t, B);
    } else {
    }
    ggml_tensor * x_cat = ggml_concat(ctx, cache_use, up_ctb, 1);
    x_cat               = ggml_cont(ctx, x_cat);
    if (new_cache_ctb_out) {
        const int64_t Tcat = x_cat->ne[1];
        const size_t  offset         = static_cast<size_t>(Tcat - cache_t) * x_cat->nb[1];
        ggml_tensor * new_cache_view = ggml_view_3d(ctx, x_cat, C, cache_t, B, x_cat->nb[1], x_cat->nb[2], offset);
        *new_cache_ctb_out           = ggml_cont(ctx, new_cache_view);
    }
    return ue_up1d_build_conv1d_f32_ctb(ctx, conv_weight_, conv_bias_, x_cat);
}
ueUpsample1D::ueForwardOut ueUpsample1D::forward(ggml_context * ctx,
                                                 ggml_tensor *  inputs_ctb,
                                                 ggml_tensor *  input_lengths_b) const {
    (void) input_lengths_b;
    ueForwardOut out;
    out.outputs_ctb   = build_forward_graph(ctx, inputs_ctb);
    out.out_lengths_b = nullptr;
    return out;
}
ueUpsample1D::ueForwardChunkOut ueUpsample1D::forward_chunk(ggml_context * ctx,
                                                            ggml_tensor *  inputs_ctb,
                                                            ggml_tensor *  input_lengths_b,
                                                            ggml_tensor *  cache_ctb) const {
    (void) input_lengths_b;
    ueForwardChunkOut out;
    out.outputs_ctb   = build_forward_chunk_graph(ctx, inputs_ctb, cache_ctb, &out.new_cache_ctb);
    out.out_lengths_b = nullptr;
    return out;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
// 构建计算图
ggml_tensor * ue_uce_make_valid_mask(ggml_context * ctx, ggml_tensor * lengths_b, int64_t T) {
    ggml_tensor * pad_i32_tb = ueMaskUtils::make_pad_mask(ctx, lengths_b, T);
    ggml_tensor * pad_f32_tb =
        (pad_i32_tb->type == GGML_TYPE_F32) ? pad_i32_tb : ggml_cast(ctx, pad_i32_tb, GGML_TYPE_F32);
    ggml_tensor * one_f32      = ggml_arange(ctx, 1.0f, 2.0f, 1.0f);
    // 🔧 用 ggml_add + ggml_repeat 替代 ggml_add1，支持 Metal 加速
    ggml_tensor * neg_pad      = ggml_neg(ctx, pad_f32_tb);
    ggml_tensor * one_rep      = ggml_repeat(ctx, one_f32, neg_pad);
    ggml_tensor * valid_f32_tb = ggml_add(ctx, neg_pad, one_rep);
    return ggml_cont(ctx, valid_f32_tb);
}
// 从张量中切片
ggml_tensor * ue_uce_slice_time_ctb(ggml_context * ctx, ggml_tensor * x_ctb, int64_t t0, int64_t tlen) {
    const size_t  off = x_ctb->nb[1] * static_cast<size_t>(t0);
    ggml_tensor * v   = ggml_view_3d(ctx, x_ctb, x_ctb->ne[0], tlen, x_ctb->ne[2], x_ctb->nb[1], x_ctb->nb[2], off);
    return ggml_cont(ctx, v);
}
// 构建计算图
ggml_tensor * ue_uce_build_right_pad_zeros_ctb(ggml_context * ctx, ggml_tensor * x_ctb, int64_t Tpad) {
    if (Tpad == 0) {
        return x_ctb;
    }
    const int64_t C           = x_ctb->ne[0];
    const int64_t B           = x_ctb->ne[2];
    ggml_tensor * zero_scalar = ggml_arange(ctx, 0.0f, 1.0f, 1.0f);
    ggml_tensor * pad_4d      = ggml_repeat_4d(ctx, zero_scalar, C, Tpad, B, 1);
    ggml_tensor * pad_ctb     = ggml_reshape_3d(ctx, pad_4d, C, Tpad, B);
    pad_ctb                   = ggml_cont(ctx, pad_ctb);
    ggml_tensor * out         = ggml_concat(ctx, x_ctb, pad_ctb, 1);
    return ggml_cont(ctx, out);
}
// 从张量中切片
ggml_tensor * ue_uce_slice_att_cache_layer(ggml_context * ctx, ggml_tensor * att_cache_packed, int64_t layer_idx, int64_t B) {
    const int64_t E   = att_cache_packed->ne[0];
    const int64_t T   = att_cache_packed->ne[1];
    const int64_t H   = att_cache_packed->ne[2];
    const size_t  off = att_cache_packed->nb[3] * static_cast<size_t>(layer_idx * B);
    return ggml_view_4d(ctx, att_cache_packed, E, T, H, B, att_cache_packed->nb[1], att_cache_packed->nb[2],
                        att_cache_packed->nb[3], off);
}
// 从张量中切片
ggml_tensor * ue_uce_slice_att_cache_prefix(ggml_context * ctx, ggml_tensor * cache_full_ethb, int64_t offset1) {
    if (offset1 == 0) {
        return nullptr;
    }
    return ggml_view_4d(ctx, cache_full_ethb, cache_full_ethb->ne[0], offset1, cache_full_ethb->ne[2],
                        cache_full_ethb->ne[3], cache_full_ethb->nb[1], cache_full_ethb->nb[2], cache_full_ethb->nb[3], 0);
}
}  // namespace
ueUpsampleConformerEncoderV2::ueUpsampleConformerEncoderV2(int32_t input_size,
                                                           int32_t output_size,
                                                           int32_t pre_lookahead_len,
                                                           int32_t num_blocks,
                                                           int32_t num_up_blocks,
                                                           int32_t up_stride,
                                                           float   up_scale_factor,
                                                           int32_t attention_heads,
                                                           bool    key_bias,
                                                           int32_t linear_units,
                                                           float   dropout_rate,
                                                           float   positional_dropout_rate,
                                                           float   attention_dropout_rate,
                                                           bool    normalize_before) :
    input_size_(input_size),
    output_size_(output_size),
    pre_lookahead_len_(pre_lookahead_len),
    num_blocks_(num_blocks),
    num_up_blocks_(num_up_blocks),
    up_stride_(up_stride),
    up_scale_factor_(up_scale_factor),
    attention_heads_(attention_heads),
    key_bias_(key_bias),
    linear_units_(linear_units),
    dropout_rate_(dropout_rate),
    positional_dropout_rate_(positional_dropout_rate),
    attention_dropout_rate_(attention_dropout_rate),
    normalize_before_(normalize_before) {
    auto pos_enc = std::make_shared<ueEspnetRelPositionalEncoding>(output_size_, positional_dropout_rate_, 5000);
    embed_       = std::make_shared<ueLinearNoSubsampling>(input_size_, output_size_, dropout_rate_, pos_enc);
    pre_lookahead_layer_ = std::make_shared<uePreLookaheadLayer>(output_size_, pre_lookahead_len_);
    encoders_.reserve((size_t) num_blocks_);
    for (int32_t i = 0; i < num_blocks_; ++i) {
        auto attn = std::make_shared<ueRelPositionMultiHeadedAttention>(attention_heads_, output_size_,
                                                                        attention_dropout_rate_, key_bias_);
        auto ffn = std::make_shared<uePositionwiseFeedForward>(output_size_, linear_units_, dropout_rate_, "swish");
        encoders_.push_back(
            std::make_shared<ueConformerEncoderLayer>(output_size_, attn, ffn, dropout_rate_, normalize_before_));
    }
    up_layer_ = std::make_shared<ueUpsample1D>(output_size_, output_size_, up_stride_, up_scale_factor_);
    auto up_pos_enc = std::make_shared<ueEspnetRelPositionalEncoding>(output_size_, positional_dropout_rate_, 5000);
    up_embed_       = std::make_shared<ueLinearNoSubsampling>(input_size_, output_size_, dropout_rate_, up_pos_enc);
    up_encoders_.reserve((size_t) num_up_blocks_);
    for (int32_t i = 0; i < num_up_blocks_; ++i) {
        auto attn = std::make_shared<ueRelPositionMultiHeadedAttention>(attention_heads_, output_size_,
                                                                        attention_dropout_rate_, key_bias_);
        auto ffn  = std::make_shared<uePositionwiseFeedForward>(output_size_, linear_units_, dropout_rate_, "swish");
        up_encoders_.push_back(
            std::make_shared<ueConformerEncoderLayer>(output_size_, attn, ffn, dropout_rate_, normalize_before_));
    }
}
// 绑定参数
void ueUpsampleConformerEncoderV2::set_after_norm_parameters(ggml_tensor * after_norm_weight,
                                                             ggml_tensor * after_norm_bias) {
    after_norm_weight_ = after_norm_weight;
    after_norm_bias_   = after_norm_bias;
}
ueUpsampleConformerEncoderV2::ueForwardOut
// 执行前向推理
ueUpsampleConformerEncoderV2::forward(ggml_context * ctx, ggml_tensor * xs_ctb, ggml_tensor * xs_lens_b) const {
    ueForwardOut out;
    if (!ctx || !xs_ctb || !xs_lens_b) {
        return out;
    }
    out.ys_ctb = build_forward_graph(ctx, xs_ctb, xs_lens_b, &out.masks);
    return out;
}
// 构建编码器前向计算图
ggml_tensor * ueUpsampleConformerEncoderV2::build_forward_graph(ggml_context * ctx,
                                                                ggml_tensor *  xs_ctb,
                                                                ggml_tensor *  masks,
                                                                ggml_tensor ** out_masks_out) const {
    if (out_masks_out) {
        *out_masks_out = nullptr;
    }
    if (!ctx || !xs_ctb || !embed_ || !pre_lookahead_layer_ || !up_layer_ || !up_embed_) {
        return nullptr;
    }
    const int64_t B  = xs_ctb->ne[2];
    const int64_t T0 = xs_ctb->ne[1];
    ggml_tensor * lengths_b = nullptr;
    ggml_tensor * mask0_in  = nullptr;
    if (masks != nullptr && masks->ne[0] == B && masks->ne[1] == 1 && masks->ne[2] == 1) {
        lengths_b = masks;
    } else {
        mask0_in = masks;
    }
    ggml_tensor * valid0_tb = nullptr;
    if (lengths_b != nullptr) {
        valid0_tb = ue_uce_make_valid_mask(ctx, lengths_b, T0);
        mask0_in  = valid0_tb;
    }
    ggml_tensor * pos_emb0 = nullptr;
    ggml_tensor * mask0    = nullptr;
    ggml_tensor * x        = embed_->build_forward_graph(ctx, xs_ctb, mask0_in, 0, &pos_emb0, &mask0);
    if (pos_emb0) {
        ggml_set_name(pos_emb0, "ue_uce_pos0");
    }
    x = ggml_cont(ctx, x);
    x = pre_lookahead_layer_->build_forward_graph(ctx, x);
    x = ggml_cont(ctx, x);
    for (int64_t li = 0; li < (int64_t) encoders_.size(); ++li) {
        const auto & layer = encoders_[(size_t) li];
        if (!layer) {
            continue;
        }
        x = layer->build_forward_graph(ctx, x, mask0, pos_emb0, nullptr, nullptr, nullptr, nullptr, nullptr);
        x = ggml_cont(ctx, x);
    }
    ggml_tensor * x_up = up_layer_->build_forward_graph(ctx, x);
    x_up               = ggml_cont(ctx, x_up);
    ggml_tensor * pos_emb1       = nullptr;
    ggml_tensor * mask1_valid_tb = nullptr;
    if (lengths_b != nullptr) {
        ggml_tensor * lengths_f32_b =
            (lengths_b->type == GGML_TYPE_F32) ? lengths_b : ggml_cast(ctx, lengths_b, GGML_TYPE_F32);
        ggml_tensor * lengths_up_f32_b = ggml_scale(ctx, lengths_f32_b, (float) up_stride_);
        mask1_valid_tb                 = ue_uce_make_valid_mask(ctx, lengths_up_f32_b, x_up->ne[1]);
    }
    ggml_tensor * tmp_mask_out = nullptr;
    ggml_tensor * x2           = up_embed_->build_forward_graph(ctx, x_up, mask1_valid_tb, 0, &pos_emb1, &tmp_mask_out);
    if (pos_emb1) {
        ggml_set_name(pos_emb1, "ue_uce_pos1");
    }
    x2 = ggml_cont(ctx, x2);
    for (int64_t li = 0; li < (int64_t) up_encoders_.size(); ++li) {
        const auto & layer = up_encoders_[(size_t) li];
        if (!layer) {
            continue;
        }
        x2 = layer->build_forward_graph(ctx, x2, tmp_mask_out, pos_emb1, nullptr, nullptr, nullptr, nullptr, nullptr);
        x2 = ggml_cont(ctx, x2);
    }
    if (normalize_before_) {
        x2 = ue_build_layer_norm(ctx, x2, after_norm_weight_, after_norm_bias_, 1e-5f);
        x2 = ggml_cont(ctx, x2);
    }
    if (out_masks_out) {
        *out_masks_out = tmp_mask_out;
    }
    return x2;
}
ggml_tensor * ueUpsampleConformerEncoderV2::build_forward_chunk_graph(ggml_context * ctx,
                                                                      ggml_tensor *  xs_ctb,
                                                                      bool           last_chunk,
                                                                      ggml_tensor *  cnn_cache_ctb,
                                                                      ggml_tensor *  att_cache,
                                                                      ggml_tensor ** new_cnn_cache_ctb_out,
                                                                      ggml_tensor ** new_att_cache_out) const {
    if (new_cnn_cache_ctb_out) {
        *new_cnn_cache_ctb_out = nullptr;
    }
    if (new_att_cache_out) {
        *new_att_cache_out = nullptr;
    }
    if (!ctx || !xs_ctb || !embed_ || !pre_lookahead_layer_ || !up_layer_ || !up_embed_) {
        return nullptr;
    }
    const int64_t B = xs_ctb->ne[2];
    ggml_tensor * cnn_cache1 = nullptr;
    ggml_tensor * cnn_cache2 = nullptr;
    if (cnn_cache_ctb != nullptr) {
        cnn_cache1 = ue_uce_slice_time_ctb(ctx, cnn_cache_ctb, 0, uePreLookaheadLayer::cache_t());
        cnn_cache2 = ue_uce_slice_time_ctb(ctx, cnn_cache_ctb, uePreLookaheadLayer::cache_t(), up_layer_->cache_t());
    }
    int64_t offset1 = 0;
    if (att_cache != nullptr) {
        offset1 = att_cache->ne[1] / 2;
    }
    ggml_tensor * tmp_pos = nullptr;
    ggml_tensor * x       = embed_->build_forward_graph(ctx, xs_ctb, nullptr, 0, &tmp_pos, nullptr);
    x                     = ggml_cont(ctx, x);
    if (last_chunk) {
        x = ue_uce_build_right_pad_zeros_ctb(ctx, x, pre_lookahead_len_);
    }
    ggml_tensor * new_cnn_cache1 = nullptr;
    x                            = pre_lookahead_layer_->build_forward_chunk_graph(ctx, x, cnn_cache1, &new_cnn_cache1);
    x                            = ggml_cont(ctx, x);
    const int64_t T1   = x->ne[1];
    ggml_tensor * pos1 = embed_->position_encoding(ctx, nullptr, (int32_t) (offset1 + T1));
    if (pos1) {
        ggml_set_name(pos1, "ue_uce_pos_stream1");
    }
    ggml_tensor * chunk_masks = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 0, 0, 0);
    ggml_tensor * packed_new_att_cache1 = nullptr;
    int64_t       Tk1                   = 0;
    for (int64_t li = 0; li < (int64_t) encoders_.size(); ++li) {
        const auto & layer = encoders_[(size_t) li];
        if (!layer) {
            continue;
        }
        ggml_tensor * cache_in = nullptr;
        if (att_cache != nullptr && offset1 > 0) {
            ggml_tensor * full = ue_uce_slice_att_cache_layer(ctx, att_cache, li, B);
            cache_in           = ue_uce_slice_att_cache_prefix(ctx, full, offset1);
        }
        ggml_tensor * new_cache     = nullptr;
        ggml_tensor * new_cnn_dummy = nullptr;
        x = layer->build_forward_graph(ctx, x, chunk_masks, pos1, nullptr, cache_in, nullptr, &new_cache,
                                       &new_cnn_dummy);
        x = ggml_cont(ctx, x);
        ggml_tensor * new_cache_rep = ggml_concat(ctx, new_cache, new_cache, 1);
        new_cache_rep               = ggml_cont(ctx, new_cache_rep);
        if (li == 0) {
            Tk1                   = new_cache->ne[1];
            packed_new_att_cache1 = new_cache_rep;
        } else {
            packed_new_att_cache1 = ggml_concat(ctx, packed_new_att_cache1, new_cache_rep, 3);
            packed_new_att_cache1 = ggml_cont(ctx, packed_new_att_cache1);
        }
    }
    ggml_tensor * new_cnn_cache2 = nullptr;
    ggml_tensor * x_up           = up_layer_->build_forward_chunk_graph(ctx, x, cnn_cache2, &new_cnn_cache2);
    x_up                         = ggml_cont(ctx, x_up);
    ggml_tensor * tmp_pos2 = nullptr;
    ggml_tensor * x2       = up_embed_->build_forward_graph(ctx, x_up, nullptr, 0, &tmp_pos2, nullptr);
    x2                     = ggml_cont(ctx, x2);
    const int64_t T2   = x2->ne[1];
    ggml_tensor * pos2 = embed_->position_encoding(ctx, nullptr, (int32_t) (offset1 * up_stride_ + T2));
    if (pos2) {
        ggml_set_name(pos2, "ue_uce_pos_stream2");
    }
    ggml_tensor * packed_new_att_cache2 = nullptr;
    int64_t       Tk2                   = 0;
    for (int64_t li = 0; li < (int64_t) up_encoders_.size(); ++li) {
        const auto & layer = up_encoders_[(size_t) li];
        if (!layer) {
            continue;
        }
        ggml_tensor * cache_in = nullptr;
        if (att_cache != nullptr && att_cache->ne[1] > 0) {
            const int64_t layer_idx = (int64_t) encoders_.size() + li;
            cache_in                = ue_uce_slice_att_cache_layer(ctx, att_cache, layer_idx, B);
        }
        ggml_tensor * new_cache     = nullptr;
        ggml_tensor * new_cnn_dummy = nullptr;
        x2 = layer->build_forward_graph(ctx, x2, chunk_masks, pos2, nullptr, cache_in, nullptr, &new_cache,
                                        &new_cnn_dummy);
        x2 = ggml_cont(ctx, x2);
        if (li == 0) {
            Tk2                   = new_cache->ne[1];
            packed_new_att_cache2 = new_cache;
        } else {
            packed_new_att_cache2 = ggml_concat(ctx, packed_new_att_cache2, new_cache, 3);
            packed_new_att_cache2 = ggml_cont(ctx, packed_new_att_cache2);
        }
    }
    if (normalize_before_) {
        x2 = ue_build_layer_norm(ctx, x2, after_norm_weight_, after_norm_bias_, 1e-5f);
        x2 = ggml_cont(ctx, x2);
    }
    ggml_tensor * new_att_packed = nullptr;
    if (packed_new_att_cache1 != nullptr && packed_new_att_cache2 != nullptr) {
        new_att_packed = ggml_concat(ctx, packed_new_att_cache1, packed_new_att_cache2, 3);
        new_att_packed = ggml_cont(ctx, new_att_packed);
    } else if (packed_new_att_cache1 != nullptr) {
        new_att_packed = packed_new_att_cache1;
    } else {
        new_att_packed = packed_new_att_cache2;
    }
    ggml_tensor * new_cnn_packed = ggml_concat(ctx, new_cnn_cache1, new_cnn_cache2, 1);
    new_cnn_packed               = ggml_cont(ctx, new_cnn_packed);
    if (new_att_cache_out) {
        *new_att_cache_out = new_att_packed;
    }
    if (new_cnn_cache_ctb_out) {
        *new_cnn_cache_ctb_out = new_cnn_packed;
    }
    return x2;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
namespace omni {
namespace upsample_encoder_v2 {
namespace {
// 释放 gguf 资源
void ue_loader_gguf_free_gguf_context(gguf_context * ctx) {
    if (ctx) {
        gguf_free(ctx);
    }
}
// 释放 ggml 上下文
void ue_loader_gguf_free_ggml_context(ggml_context * ctx) {
    if (ctx) {
        ggml_free(ctx);
    }
}
// 释放后端 buffer
void ue_loader_gguf_free_backend_buffer(ggml_backend_buffer_t buf) {
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
}
}  // namespace
ueUpsampleEncoderModelLoaderGGUF::ueUpsampleEncoderModelLoaderGGUF() = default;
ueUpsampleEncoderModelLoaderGGUF::~ueUpsampleEncoderModelLoaderGGUF() {
    reset();
}
// 重置并释放旧资源
void ueUpsampleEncoderModelLoaderGGUF::reset() {
    tensors_.clear();
    ue_loader_gguf_free_backend_buffer(buf_weights_);
    buf_weights_ = nullptr;
    ue_loader_gguf_free_ggml_context(ctx_data_);
    ctx_data_ = nullptr;
    ue_loader_gguf_free_ggml_context(ctx_meta_);
    ctx_meta_ = nullptr;
    ue_loader_gguf_free_gguf_context(ctx_gguf_);
    ctx_gguf_ = nullptr;
    backend_ = nullptr;
    path_.clear();
}
// 从 gguf 加载权重
bool ueUpsampleEncoderModelLoaderGGUF::load_from_file(const std::string & gguf_path, ggml_backend_t backend) {
    reset();
    if (!backend) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: backend is null\n");
        return false;
    }
    backend_ = backend;
    path_    = gguf_path;
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;
    ctx_gguf_     = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf_) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: failed to open gguf: %s\n", gguf_path.c_str());
        return false;
    }
    ctx_meta_ = meta;
    if (!ctx_meta_) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: gguf meta ctx is null: %s\n", gguf_path.c_str());
        return false;
    }
    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf_);
    if (n_tensors <= 0) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: no tensors in gguf: %s\n", gguf_path.c_str());
        return false;
    }
    std::unordered_map<std::string, size_t> offsets;
    offsets.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        const size_t off = gguf_get_data_offset(ctx_gguf_) + gguf_get_tensor_offset(ctx_gguf_, i);
        offsets.emplace(std::string(name), off);
    }
    ggml_init_params data_params{};
    data_params.mem_size   = (size_t) (n_tensors + 1) * ggml_tensor_overhead();
    data_params.mem_buffer = nullptr;
    data_params.no_alloc   = true;
    ctx_data_              = ggml_init(data_params);
    if (!ctx_data_) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: failed to init ctx_data\n");
        return false;
    }
    tensors_.reserve((size_t) n_tensors);
    std::vector<ggml_tensor *> to_load;
    to_load.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta_, name);
        if (!meta_tensor) {
            LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: missing meta tensor: %s\n", name);
            return false;
        }
        ggml_tensor * data_tensor = ggml_dup_tensor(ctx_data_, meta_tensor);
        ggml_set_name(data_tensor, name);
        tensors_.emplace(std::string(name), data_tensor);
        to_load.push_back(data_tensor);
    }
    ggml_backend_buffer_type_t buft     = ggml_backend_get_default_buffer_type(backend_);
    buf_weights_                        = ggml_backend_alloc_ctx_tensors_from_buft(ctx_data_, buft);
    if (!buf_weights_) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: backend weight alloc failed\n");
        return false;
    }
    ggml_backend_buffer_set_usage(buf_weights_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: failed to open file stream: %s\n", gguf_path.c_str());
        return false;
    }
    std::vector<uint8_t> staging;
    for (ggml_tensor * t : to_load) {
        if (!t || t->name[0] == '\0') {
            continue;
        }
        const auto it = offsets.find(std::string(t->name));
        if (it == offsets.end()) {
            LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: missing offset for tensor: %s\n", t->name);
            return false;
        }
        const size_t off = it->second;
        fin.seekg((std::streamoff) off, std::ios::beg);
        if (!fin) {
            LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: seek failed for tensor: %s\n", t->name);
            return false;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (ggml_backend_buft_is_host(buft)) {
            fin.read(reinterpret_cast<char *>(t->data), (std::streamsize) nbytes);
        } else {
            staging.resize(nbytes);
            fin.read(reinterpret_cast<char *>(staging.data()), (std::streamsize) nbytes);
            backend_tensor_set(backend_, t, staging.data(), nbytes);
        }
        if (!fin) {
            LOG_ERROR( "ueUpsampleEncoderModelLoaderGGUF: read failed for tensor: %s\n", t->name);
            return false;
        }
    }
    if (!ggml_backend_buft_is_host(buft)) {
        ggml_backend_synchronize(backend_);
    }
    return true;
}
// 按名称获取张量
ggml_tensor * ueUpsampleEncoderModelLoaderGGUF::get_tensor(const std::string & name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        return nullptr;
    }
    return it->second;
}
}  // namespace upsample_encoder_v2
}  // namespace omni
// 主要负责这一块的前向构图
// hifigan2 f0_predictor 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static ggml_tensor * hg_f0_predictor_conv1d_k3_p1_f32(ggml_context * ctx,
                                                       ggml_tensor *  x_tcb,
                                                       ggml_tensor *  w_kic_oc,
                                                       ggml_tensor *  b_oc) {
    if (!ctx || !x_tcb || !w_kic_oc || !b_oc) {
        return nullptr;
    }
    if (x_tcb->type != GGML_TYPE_F32 || w_kic_oc->type != GGML_TYPE_F32 || b_oc->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_f0_predictor_conv1d_k3_p1_f32: expected F32 tensors\n");
        return nullptr;
    }
    const int64_t T   = x_tcb->ne[0];
    const int64_t Cin = x_tcb->ne[1];
    const int64_t B   = x_tcb->ne[2];
    const int64_t K    = w_kic_oc->ne[0];
    const int64_t Cinw = w_kic_oc->ne[1];
    const int64_t Cout = w_kic_oc->ne[2];
    if (K != 3) {
        LOG_ERROR( "hg2_f0_predictor_conv1d_k3_p1_f32: expected K=3, got %lld\n", (long long) K);
        return nullptr;
    }
    if (Cinw != Cin) {
        LOG_ERROR( "hg2_f0_predictor_conv1d_k3_p1_f32: Cin mismatch, x Cin=%lld w Cin=%lld\n",
                     (long long) Cin, (long long) Cinw);
        return nullptr;
    }
    if (b_oc->ne[0] != Cout) {
        LOG_ERROR( "hg2_f0_predictor_conv1d_k3_p1_f32: bias shape mismatch, expected %lld got %lld\n",
                     (long long) Cout, (long long) b_oc->ne[0]);
        return nullptr;
    }
    ggml_tensor * im2col = ggml_im2col(ctx, w_kic_oc, x_tcb, 1, 0, 1, 0, 1, 0, false, GGML_TYPE_F32);
    ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]);
    im2col_2d               = ggml_cont(ctx, im2col_2d);
    ggml_tensor * w_2d = ggml_reshape_2d(ctx, w_kic_oc, K * Cin, Cout);
    w_2d               = ggml_cont(ctx, w_2d);
    ggml_tensor * mm = ggml_mul_mat(ctx, im2col_2d, w_2d);
    ggml_tensor * y_tcb = ggml_reshape_3d(ctx, mm, T, Cout, B);
    y_tcb               = ggml_cont(ctx, y_tcb);
    ggml_tensor * b_1c1  = ggml_reshape_3d(ctx, b_oc, 1, Cout, 1);
    b_1c1                = ggml_cont(ctx, b_1c1);
    ggml_tensor * b_tcb  = ggml_repeat(ctx, b_1c1, y_tcb);
    ggml_tensor * y_bias = ggml_add(ctx, y_tcb, b_tcb);
    return y_bias;
}
// 构建 f0 预测计算
ggml_tensor * hg2_f0_predictor::hg_f0_predictor_build_graph(ggml_context * ctx, ggml_tensor * x_c80_t_b) const {
    if (!ctx || !x_c80_t_b) {
        return nullptr;
    }
    if (!conv0_weight || !conv1_weight || !conv2_weight || !conv3_weight || !conv4_weight || !linear_weight ||
        !linear_bias) {
        LOG_ERROR( "hg2_f0_predictor_build_graph: missing weights\n");
        return nullptr;
    }
    if (x_c80_t_b->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_f0_predictor_build_graph: expected x F32\n");
        return nullptr;
    }
    const int64_t Cin = x_c80_t_b->ne[0];
    const int64_t T   = x_c80_t_b->ne[1];
    const int64_t B   = x_c80_t_b->ne[2];
    if (Cin != 80) {
        LOG_ERROR( "hg2_f0_predictor_build_graph: expected Cin=80, got %lld\n", (long long) Cin);
        return nullptr;
    }
    ggml_tensor * x_tcb = ggml_permute(ctx, x_c80_t_b, 1, 0, 2, 3);
    x_tcb               = ggml_cont(ctx, x_tcb);
    ggml_tensor * h = hg_f0_predictor_conv1d_k3_p1_f32(ctx, x_tcb, conv0_weight, conv0_bias);
    if (!h) {
        return nullptr;
    }
    h = ggml_elu(ctx, h);
    h = hg_f0_predictor_conv1d_k3_p1_f32(ctx, h, conv1_weight, conv1_bias);
    if (!h) {
        return nullptr;
    }
    h = ggml_elu(ctx, h);
    h = hg_f0_predictor_conv1d_k3_p1_f32(ctx, h, conv2_weight, conv2_bias);
    if (!h) {
        return nullptr;
    }
    h = ggml_elu(ctx, h);
    h = hg_f0_predictor_conv1d_k3_p1_f32(ctx, h, conv3_weight, conv3_bias);
    if (!h) {
        return nullptr;
    }
    h = ggml_elu(ctx, h);
    h = hg_f0_predictor_conv1d_k3_p1_f32(ctx, h, conv4_weight, conv4_bias);
    if (!h) {
        return nullptr;
    }
    h = ggml_elu(ctx, h);
    h = ggml_cont(ctx, h);
    ggml_tensor * h_ctb = ggml_permute(ctx, h, 1, 0, 2, 3);
    h_ctb               = ggml_cont(ctx, h_ctb);
    const int64_t C     = h_ctb->ne[0];
    ggml_tensor * h_2d  = ggml_reshape_2d(ctx, h_ctb, C, T * B);
    h_2d                = ggml_cont(ctx, h_2d);
    if (linear_weight->type != GGML_TYPE_F32 || linear_weight->ne[0] != C || linear_weight->ne[1] != 1) {
        LOG_ERROR( "hg2_f0_predictor_build_graph: linear_weight must be [C,1] (got [%lld,%lld])\n",
                     (long long) linear_weight->ne[0], (long long) linear_weight->ne[1]);
        return nullptr;
    }
    ggml_tensor * mm   = ggml_mul_mat(ctx, h_2d, linear_weight);
    ggml_tensor * y_tb = ggml_reshape_2d(ctx, mm, T, B);
    if (linear_bias->ne[0] != 1) {
        LOG_ERROR( "hg2_f0_predictor_build_graph: linear_bias must have 1 element\n");
        return nullptr;
    }
    ggml_tensor * bias_s = ggml_reshape_4d(ctx, linear_bias, 1, 1, 1, 1);
    // 🔧 用 ggml_add + ggml_repeat 替代 ggml_add1，支持 Metal 加速
    ggml_tensor * bias_rep = ggml_repeat(ctx, bias_s, y_tb);
    y_tb                 = ggml_add(ctx, y_tb, bias_rep);
    y_tb                 = ggml_abs(ctx, y_tb);
    y_tb                 = ggml_cont(ctx, y_tb);
    ggml_set_name(y_tb, "hg2.f0_predictor.f0_tb");
    return y_tb;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 hifigan2_model_loader_gguf 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static void hg_free_gguf_context(gguf_context * ctx) {
    if (ctx) {
        gguf_free(ctx);
    }
}
static void hg_free_ggml_context(ggml_context * ctx) {
    if (ctx) {
        ggml_free(ctx);
    }
}
static void hg_free_backend_buffer(ggml_backend_buffer_t buf) {
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
}
// 重置并释放旧资源
void hg2_gguf_model_loader::hg_gguf_model_loader_reset() {
    tensors.clear();
    hg_free_backend_buffer(buf_weights);
    buf_weights = nullptr;
    hg_free_ggml_context(ctx_data);
    ctx_data = nullptr;
    hg_free_ggml_context(ctx_meta);
    ctx_meta = nullptr;
    hg_free_gguf_context(ctx_gguf);
    ctx_gguf = nullptr;
    backend = nullptr;
    path.clear();
}
// 加载模型权重
bool hg2_gguf_model_loader::hg_gguf_model_loader_load_from_file(const std::string & gguf_path,
                                                                 ggml_backend_t      backend_in) {
    hg_gguf_model_loader_reset();
    if (!backend_in) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: backend is null\n");
        return false;
    }
    backend = backend_in;
    path    = gguf_path;
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;
    ctx_gguf = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: failed to open gguf: %s\n", gguf_path.c_str());
        return false;
    }
    ctx_meta = meta;
    if (!ctx_meta) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: gguf meta ctx is null\n");
        return false;
    }
    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf);
    if (n_tensors <= 0) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: no tensors in gguf: %s\n", gguf_path.c_str());
        return false;
    }
    std::unordered_map<std::string, size_t> offsets;
    offsets.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        if (!name) {
            continue;
        }
        const size_t off = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, i);
        offsets.emplace(std::string(name), off);
    }
    ggml_init_params data_params{};
    data_params.mem_size   = (size_t) (n_tensors + 1) * ggml_tensor_overhead();
    data_params.mem_buffer = nullptr;
    data_params.no_alloc   = true;
    ctx_data               = ggml_init(data_params);
    if (!ctx_data) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: failed to init ctx_data\n");
        return false;
    }
    std::vector<ggml_tensor *> to_load;
    tensors.reserve((size_t) n_tensors);
    to_load.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        if (!name) {
            continue;
        }
        ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta, name);
        if (!meta_tensor) {
            LOG_ERROR( "hg2_gguf_model_loader_load_from_file: missing meta tensor: %s\n", name);
            return false;
        }
        ggml_tensor * data_tensor = ggml_dup_tensor(ctx_data, meta_tensor);
        ggml_set_name(data_tensor, name);
        tensors.emplace(std::string(name), data_tensor);
        to_load.push_back(data_tensor);
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    buf_weights                     = ggml_backend_alloc_ctx_tensors_from_buft(ctx_data, buft);
    if (!buf_weights) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: backend weight alloc failed\n");
        return false;
    }
    ggml_backend_buffer_set_usage(buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        LOG_ERROR( "hg2_gguf_model_loader_load_from_file: failed to open file stream: %s\n",
                     gguf_path.c_str());
        return false;
    }
    std::vector<uint8_t> staging;
    for (ggml_tensor * t : to_load) {
        if (!t || !t->name) {
            continue;
        }
        const auto it = offsets.find(std::string(t->name));
        if (it == offsets.end()) {
            LOG_ERROR( "hg2_gguf_model_loader_load_from_file: missing offset for tensor: %s\n", t->name);
            return false;
        }
        const size_t off = it->second;
        fin.seekg((std::streamoff) off, std::ios::beg);
        if (!fin) {
            LOG_ERROR( "hg2_gguf_model_loader_load_from_file: seek failed for tensor: %s\n", t->name);
            return false;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (ggml_backend_buft_is_host(buft)) {
            fin.read(reinterpret_cast<char *>(t->data), (std::streamsize) nbytes);
        } else {
            staging.resize(nbytes);
            fin.read(reinterpret_cast<char *>(staging.data()), (std::streamsize) nbytes);
            ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
        }
        if (!fin) {
            LOG_ERROR( "hg2_gguf_model_loader_load_from_file: read failed for tensor: %s\n", t->name);
            return false;
        }
    }
    // 按名称获取张量
    return true;
}
ggml_tensor * hg2_gguf_model_loader::hg_gguf_model_loader_get_tensor(const std::string & name) const {
    const auto it = tensors.find(name);
    if (it == tensors.end()) {
        return nullptr;
    }
    return it->second;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 构建 hifigan 生成器计算
// 主要负责这一块的前向构图
// hifigan2 hift_generator 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static ggml_tensor * hg_hift_conv1d_f32(ggml_context * ctx,
                                        ggml_tensor *  x_tcb,
                                        ggml_tensor *  w_kic_oc,
                                        ggml_tensor *  b_oc,
                                        int            stride,
                                        int            padding,
                                        int            dilation) {
    if (!ctx || !x_tcb || !w_kic_oc || !b_oc) {
        return nullptr;
    }
    if (x_tcb->type != GGML_TYPE_F32 || w_kic_oc->type != GGML_TYPE_F32 || b_oc->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_hift_conv1d_f32: expected F32 tensors\n");
        return nullptr;
    }
    const int64_t T   = x_tcb->ne[0];
    const int64_t Cin = x_tcb->ne[1];
    const int64_t B   = x_tcb->ne[2];
    (void) T;
    const int64_t K    = w_kic_oc->ne[0];
    const int64_t Cinw = w_kic_oc->ne[1];
    const int64_t Cout = w_kic_oc->ne[2];
    if (Cinw != Cin) {
        LOG_ERROR( "hg2_hift_conv1d_f32: Cin mismatch, x Cin=%lld w Cin=%lld\n", (long long) Cin,
                     (long long) Cinw);
        return nullptr;
    }
    if (b_oc->ne[0] != Cout) {
        LOG_ERROR( "hg2_hift_conv1d_f32: bias mismatch, expected %lld got %lld\n", (long long) Cout,
                     (long long) b_oc->ne[0]);
        return nullptr;
    }
    ggml_tensor * im2col = ggml_im2col(ctx, w_kic_oc, x_tcb, stride, 0, padding, 0, dilation, 0, false, GGML_TYPE_F32);
    ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]);
    im2col_2d               = ggml_cont(ctx, im2col_2d);
    ggml_tensor * w_2d = ggml_reshape_2d(ctx, w_kic_oc, K * Cin, Cout);
    w_2d               = ggml_cont(ctx, w_2d);
    ggml_tensor * mm    = ggml_mul_mat(ctx, im2col_2d, w_2d);
    ggml_tensor * y_tcb = ggml_reshape_3d(ctx, mm, im2col->ne[1], Cout, B);
    y_tcb               = ggml_cont(ctx, y_tcb);
    ggml_tensor * b_1c1 = ggml_reshape_3d(ctx, b_oc, 1, Cout, 1);
    b_1c1               = ggml_cont(ctx, b_1c1);
    ggml_tensor * b_tcb = ggml_repeat(ctx, b_1c1, y_tcb);
    ggml_tensor * y     = ggml_add(ctx, y_tcb, b_tcb);
    return y;
}
static ggml_tensor * hg_hift_deconv1d_pad_f32_b1(ggml_context * ctx,
                                                            ggml_tensor *  x_tcb_b1,
                                                            ggml_tensor *  w_koc_ic_b1,
                                                            ggml_tensor *  b_oc,
                                                            int            stride,
                                                            int            padding) {
    if (!ctx || !x_tcb_b1 || !w_koc_ic_b1 || !b_oc) {
        return nullptr;
    }
    if (x_tcb_b1->type != GGML_TYPE_F32 || w_koc_ic_b1->type != GGML_TYPE_F32 || b_oc->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_hift_deconv1d_pad_f32_b1: expected F32 tensors\n");
        return nullptr;
    }
    if (x_tcb_b1->ne[2] != 1) {
        LOG_ERROR( "hg2_hift_deconv1d_pad_f32_b1: only B==1 supported\n");
        return nullptr;
    }
    const int64_t Tin  = x_tcb_b1->ne[0];
    const int64_t Cin  = x_tcb_b1->ne[1];
    const int64_t Cout = w_koc_ic_b1->ne[1];
    const int64_t Cinw = w_koc_ic_b1->ne[2];
    if (Cinw != Cin) {
        LOG_ERROR( "hg2_hift_deconv1d_pad_f32_b1: Cin mismatch\n");
        return nullptr;
    }
    if (b_oc->ne[0] != Cout) {
        LOG_ERROR( "hg2_hift_deconv1d_pad_f32_b1: bias mismatch\n");
        return nullptr;
    }
    ggml_tensor * x_mat = ggml_reshape_2d(ctx, x_tcb_b1, Tin, Cin);
    x_mat               = ggml_cont(ctx, x_mat);
    ggml_tensor * y_full = ggml_conv_transpose_1d(ctx, w_koc_ic_b1, x_mat, stride, 0, 1);
    y_full               = ggml_cont(ctx, y_full);
    const int64_t L_full = y_full->ne[0];
    const int64_t L_out  = L_full - 2 * (int64_t) padding;
    if (L_out <= 0) {
        LOG_ERROR( "hg2_hift_deconv1d_pad_f32_b1: invalid output length\n");
        return nullptr;
    }
    ggml_tensor * y2d = ggml_reshape_2d(ctx, y_full, L_full, Cout);
    y2d               = ggml_cont(ctx, y2d);
    ggml_tensor * y_slice = ggml_view_2d(ctx, y2d, L_out, Cout, y2d->nb[1], (size_t) padding * y2d->nb[0]);
    y_slice               = ggml_cont(ctx, y_slice);
    ggml_tensor * b_1c   = ggml_reshape_2d(ctx, b_oc, 1, Cout);
    b_1c                 = ggml_cont(ctx, b_1c);
    ggml_tensor * b_tc   = ggml_repeat(ctx, b_1c, y_slice);
    ggml_tensor * y_bias = ggml_add(ctx, y_slice, b_tc);
    y_bias               = ggml_cont(ctx, y_bias);
    ggml_tensor * y_tcb = ggml_reshape_3d(ctx, y_bias, L_out, Cout, 1);
    y_tcb               = ggml_cont(ctx, y_tcb);
    return y_tcb;
}
static ggml_tensor * hg_hift_cache_overwrite_prefix(ggml_context * ctx,
                                                            ggml_tensor *  s_t1_b,
                                                            ggml_tensor *  cache_t1_b) {
    if (!ctx || !s_t1_b || !cache_t1_b) {
        return nullptr;
    }
    const int64_t Ts = s_t1_b->ne[0];
    const int64_t Tc = cache_t1_b->ne[0];
    if (cache_t1_b->ne[1] != 1 || s_t1_b->ne[1] != 1 || cache_t1_b->ne[2] != s_t1_b->ne[2]) {
        LOG_ERROR( "hg2_hift_cache_overwrite_prefix: shape mismatch\n");
        return nullptr;
    }
    if (Tc == 0) {
        return s_t1_b;
    }
    if (Tc > Ts) {
        LOG_ERROR( "hg2_hift_cache_overwrite_prefix: Tc > Ts\n");
        return nullptr;
    }
    ggml_tensor * tail =
        ggml_view_3d(ctx, s_t1_b, Ts - Tc, 1, s_t1_b->ne[2], s_t1_b->nb[1], s_t1_b->nb[2], (size_t) Tc * s_t1_b->nb[0]);
    tail              = ggml_cont(ctx, tail);
    ggml_tensor * out = ggml_concat(ctx, cache_t1_b, tail, 0);
    out               = ggml_cont(ctx, out);
    return out;
}
bool hg2_hift_generator::build_graph_forward(ggml_context * ctx,
                                            ggml_tensor *  speech_feat_c80_t_b,
                                            ggml_tensor *  cache_source_t1_b,
                                            ggml_tensor ** out_wave_t_b,
                                            ggml_tensor ** out_source_t1_b) {
    if (!ctx || !speech_feat_c80_t_b || !cache_source_t1_b || !out_wave_t_b || !out_source_t1_b) {
        return false;
    }
    if (speech_feat_c80_t_b->type != GGML_TYPE_F32 || cache_source_t1_b->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_hift.build_graph_forward: expected F32 inputs\n");
        return false;
    }
    const int64_t B = speech_feat_c80_t_b->ne[2];
    if (B != 1) {
        LOG_ERROR( "hg2_hift.build_graph_forward: only B==1 supported for now\n");
        return false;
    }
    ggml_tensor * f0_tb = f0_pred.hg_f0_predictor_build_graph(ctx, speech_feat_c80_t_b);
    if (!f0_tb) {
        LOG_ERROR( "hg2_hift.build_graph_forward: f0_pred failed\n");
        return false;
    }
    f0_tb = ggml_cont(ctx, f0_tb);
    const int64_t Tm       = f0_tb->ne[0];
    const int64_t T_audio  = Tm * HG2_SAMPLES_PER_MEL;
    // NEAREST 上采样：每个 f0 值重复 HG2_SAMPLES_PER_MEL 次
    // f0_tb: [Tm, B] -> [Tm, 1, B] -> repeat ne[1] -> [Tm, scale, B]
    // -> permute(1,0,2,3) -> [scale, Tm, B] -> reshape -> [T_audio, 1, B]
    const int64_t scale = HG2_SAMPLES_PER_MEL;
    ggml_tensor * f0_t1b = ggml_reshape_3d(ctx, f0_tb, Tm, 1, B);
    f0_t1b = ggml_cont(ctx, f0_t1b);
    ggml_tensor * f0_tmpl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Tm, scale, B);
    ggml_tensor * f0_rep  = ggml_repeat(ctx, f0_t1b, f0_tmpl);
    f0_rep = ggml_cont(ctx, f0_rep);
    ggml_tensor * f0_perm = ggml_permute(ctx, f0_rep, 1, 0, 2, 3);
    f0_perm = ggml_cont(ctx, f0_perm);
    ggml_tensor * f0_t1_b = ggml_reshape_3d(ctx, f0_perm, T_audio, 1, B);
    f0_t1_b = ggml_cont(ctx, f0_t1_b);
    ggml_tensor * s_t1_b     = nullptr;
    ggml_tensor * noise_t1_b = nullptr;
    ggml_tensor * uv_t1_b    = nullptr;
    if (!source_nsf.hg_source_nsf2_build_graph(ctx, f0_t1_b, &s_t1_b, &noise_t1_b, &uv_t1_b)) {
        LOG_ERROR( "hg2_hift.build_graph_forward: source_nsf failed\n");
        return false;
    }
    (void) noise_t1_b;
    (void) uv_t1_b;
    s_t1_b = ggml_cont(ctx, s_t1_b);
    ggml_tensor * s_over = hg_hift_cache_overwrite_prefix(ctx, s_t1_b, cache_source_t1_b);
    if (!s_over) {
        LOG_ERROR( "hg2_hift.build_graph_forward: cache overwrite failed\n");
        return false;
    }
    s_over = ggml_cont(ctx, s_over);
    ggml_tensor * wave_t_b = nullptr;
    if (!build_graph_decode(ctx, speech_feat_c80_t_b, s_over, &wave_t_b)) {
        LOG_ERROR( "hg2_hift.build_graph_forward: decode failed\n");
        return false;
    }
    *out_wave_t_b    = wave_t_b;
    *out_source_t1_b = s_over;
    return true;
}
bool hg2_hift_generator::build_graph_decode(ggml_context * ctx,
                                            ggml_tensor *  speech_feat_c80_t_b,
                                            ggml_tensor *  source_t1_b,
                                            ggml_tensor ** out_wave_t_b) {
    if (!ctx || !speech_feat_c80_t_b || !source_t1_b || !out_wave_t_b) {
        return false;
    }
    if (speech_feat_c80_t_b->type != GGML_TYPE_F32 || source_t1_b->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_hift.build_graph_decode: expected F32 inputs\n");
        return false;
    }
    const int64_t B = speech_feat_c80_t_b->ne[2];
    if (B != 1 || source_t1_b->ne[2] != 1) {
        LOG_ERROR( "hg2_hift.build_graph_decode: only B==1 supported for now\n");
        return false;
    }
    if (!dsp.window || !dsp.dft_cos_t || !dsp.window_sq || !dsp.istft_ola_kernel) {
        LOG_ERROR( "hg2_hift.build_graph_decode: dsp params not initialized\n");
        return false;
    }
    if (!conv_pre_weight || !conv_pre_bias || !conv_post_weight || !conv_post_bias || !up0_weight || !up0_bias ||
        !up1_weight || !up1_bias || !up2_weight || !up2_bias || !source_down0_weight || !source_down0_bias ||
        !source_down1_weight || !source_down1_bias || !source_down2_weight || !source_down2_bias) {
        LOG_ERROR( "hg2_hift.build_graph_decode: missing weights\n");
        return false;
    }
    if (resblocks.size() != 9) {
        LOG_ERROR( "hg2_hift.build_graph_decode: expected 9 resblocks, got %zu\n",
                     resblocks.size());
        return false;
    }
    const int64_t Ts            = source_t1_b->ne[0];
    ggml_tensor * s_tb          = ggml_reshape_2d(ctx, source_t1_b, Ts, B);
    ggml_tensor * stft_real_ftb = nullptr;
    ggml_tensor * stft_imag_ftb = nullptr;
    if (!hg2_stft16::hg_stft16_build_graph(ctx, dsp, s_tb, &stft_real_ftb, &stft_imag_ftb)) {
        LOG_ERROR( "hg2_hift.build_graph_decode: stft failed\n");
        return false;
    }
    ggml_tensor * stft_real_tfb = ggml_permute(ctx, stft_real_ftb, 1, 0, 2, 3);
    ggml_tensor * stft_imag_tfb = ggml_permute(ctx, stft_imag_ftb, 1, 0, 2, 3);
    stft_real_tfb               = ggml_cont(ctx, stft_real_tfb);
    stft_imag_tfb               = ggml_cont(ctx, stft_imag_tfb);
    ggml_tensor * s_stft_tcb    = ggml_concat(ctx, stft_real_tfb, stft_imag_tfb, 1);
    s_stft_tcb                  = ggml_cont(ctx, s_stft_tcb);
    ggml_tensor * x_tcb = ggml_permute(ctx, speech_feat_c80_t_b, 1, 0, 2, 3);
    x_tcb               = ggml_cont(ctx, x_tcb);
    x_tcb               = hg_hift_conv1d_f32(ctx, x_tcb, conv_pre_weight, conv_pre_bias, 1, 3, 1);
    if (!x_tcb) {
        LOG_ERROR( "hg2_hift.build_graph_decode: conv_pre failed\n");
        return false;
    }
    x_tcb = ggml_cont(ctx, x_tcb);
    x_tcb = ggml_leaky_relu(ctx, x_tcb, lrelu_slope, false);
    x_tcb = ggml_cont(ctx, x_tcb);
    x_tcb = hg_hift_deconv1d_pad_f32_b1(ctx, x_tcb, up0_weight, up0_bias, 8, 4);
    if (!x_tcb) {
        return false;
    }
    x_tcb = ggml_cont(ctx, x_tcb);
    ggml_tensor * si0 =
        hg_hift_conv1d_f32(ctx, s_stft_tcb, source_down0_weight, source_down0_bias, 15, 7, 1);
    if (!si0) {
        return false;
    }
    si0 = ggml_cont(ctx, si0);
    si0 = source_rb0.hg_resblock_build_graph(ctx, si0);
    if (!si0) {
        return false;
    }
    si0   = ggml_cont(ctx, si0);
    x_tcb = ggml_add(ctx, x_tcb, si0);
    x_tcb = ggml_cont(ctx, x_tcb);
    ggml_tensor * xs0 = nullptr;
    for (int j = 0; j < 3; ++j) {
        ggml_tensor * y = resblocks[(size_t) (0 * 3 + j)].hg_resblock_build_graph(ctx, x_tcb);
        if (!y) {
            return false;
        }
        y   = ggml_cont(ctx, y);
        xs0 = (xs0 == nullptr) ? y : ggml_add(ctx, xs0, y);
        xs0 = ggml_cont(ctx, xs0);
    }
    x_tcb = ggml_scale(ctx, xs0, 1.0f / 3.0f);
    x_tcb = ggml_cont(ctx, x_tcb);
    x_tcb = ggml_leaky_relu(ctx, x_tcb, lrelu_slope, false);
    x_tcb = ggml_cont(ctx, x_tcb);
    x_tcb = hg_hift_deconv1d_pad_f32_b1(ctx, x_tcb, up1_weight, up1_bias, 5, 3);
    if (!x_tcb) {
        return false;
    }
    x_tcb = ggml_cont(ctx, x_tcb);
    ggml_tensor * si1 = hg_hift_conv1d_f32(ctx, s_stft_tcb, source_down1_weight, source_down1_bias, 3, 1, 1);
    if (!si1) {
        return false;
    }
    si1 = ggml_cont(ctx, si1);
    si1 = source_rb1.hg_resblock_build_graph(ctx, si1);
    if (!si1) {
        return false;
    }
    si1   = ggml_cont(ctx, si1);
    x_tcb = ggml_add(ctx, x_tcb, si1);
    x_tcb = ggml_cont(ctx, x_tcb);
    ggml_tensor * xs1 = nullptr;
    for (int j = 0; j < 3; ++j) {
        ggml_tensor * y = resblocks[(size_t) (1 * 3 + j)].hg_resblock_build_graph(ctx, x_tcb);
        if (!y) {
            return false;
        }
        y   = ggml_cont(ctx, y);
        xs1 = (xs1 == nullptr) ? y : ggml_add(ctx, xs1, y);
        xs1 = ggml_cont(ctx, xs1);
    }
    x_tcb = ggml_scale(ctx, xs1, 1.0f / 3.0f);
    x_tcb = ggml_cont(ctx, x_tcb);
    x_tcb = ggml_leaky_relu(ctx, x_tcb, lrelu_slope, false);
    x_tcb = ggml_cont(ctx, x_tcb);
    x_tcb = hg_hift_deconv1d_pad_f32_b1(ctx, x_tcb, up2_weight, up2_bias, 3, 2);
    if (!x_tcb) {
        return false;
    }
    x_tcb = ggml_cont(ctx, x_tcb);
    x_tcb = hg2_ops::hg_ops_reflect_pad_left_1(ctx, x_tcb);
    if (!x_tcb) {
        return false;
    }
    x_tcb = ggml_cont(ctx, x_tcb);
    ggml_tensor * si2 = hg_hift_conv1d_f32(ctx, s_stft_tcb, source_down2_weight, source_down2_bias, 1, 0, 1);
    if (!si2) {
        return false;
    }
    si2 = ggml_cont(ctx, si2);
    si2 = source_rb2.hg_resblock_build_graph(ctx, si2);
    if (!si2) {
        return false;
    }
    si2   = ggml_cont(ctx, si2);
    x_tcb = ggml_add(ctx, x_tcb, si2);
    x_tcb = ggml_cont(ctx, x_tcb);
    ggml_tensor * xs2 = nullptr;
    for (int j = 0; j < 3; ++j) {
        ggml_tensor * y = resblocks[(size_t) (2 * 3 + j)].hg_resblock_build_graph(ctx, x_tcb);
        if (!y) {
            return false;
        }
        y   = ggml_cont(ctx, y);
        xs2 = (xs2 == nullptr) ? y : ggml_add(ctx, xs2, y);
        xs2 = ggml_cont(ctx, xs2);
    }
    x_tcb = ggml_scale(ctx, xs2, 1.0f / 3.0f);
    x_tcb = ggml_cont(ctx, x_tcb);
    x_tcb                  = ggml_leaky_relu(ctx, x_tcb, 0.01f, false);
    x_tcb                  = ggml_cont(ctx, x_tcb);
    ggml_tensor * post_tcb = hg_hift_conv1d_f32(ctx, x_tcb, conv_post_weight, conv_post_bias, 1, 3, 1);
    if (!post_tcb) {
        return false;
    }
    post_tcb = ggml_cont(ctx, post_tcb);
    const int64_t TT    = post_tcb->ne[0];
    const int64_t Cpost = post_tcb->ne[1];
    if (Cpost != 18) {
        LOG_ERROR( "hg2_hift.build_graph_decode: conv_post expected 18 channels, got %lld\n",
                     (long long) Cpost);
        return false;
    }
    ggml_tensor * mag_tfb = ggml_view_3d(ctx, post_tcb, TT, HG2_F, B, post_tcb->nb[1], post_tcb->nb[2], 0);
    ggml_tensor * raw_phase_tfb =
        ggml_view_3d(ctx, post_tcb, TT, HG2_F, B, post_tcb->nb[1], post_tcb->nb[2], post_tcb->nb[1] * (size_t) HG2_F);
    mag_tfb       = ggml_cont(ctx, mag_tfb);
    raw_phase_tfb = ggml_cont(ctx, raw_phase_tfb);
    ggml_tensor * magnitude = ggml_exp(ctx, mag_tfb);
    magnitude               = ggml_clamp(ctx, magnitude, -1e30f, 1e2f);
    magnitude               = ggml_cont(ctx, magnitude);
    ggml_tensor * phase = ggml_sin(ctx, raw_phase_tfb);
    phase               = ggml_cont(ctx, phase);
    ggml_tensor * cos_p         = ggml_cos(ctx, phase);
    ggml_tensor * sin_p         = ggml_sin(ctx, phase);
    ggml_tensor * ifft_real_tfb = ggml_mul(ctx, magnitude, cos_p);
    ggml_tensor * ifft_imag_tfb = ggml_mul(ctx, magnitude, sin_p);
    ifft_real_tfb               = ggml_cont(ctx, ifft_real_tfb);
    ifft_imag_tfb               = ggml_cont(ctx, ifft_imag_tfb);
    ggml_tensor * real_ftb = ggml_permute(ctx, ifft_real_tfb, 1, 0, 2, 3);
    ggml_tensor * imag_ftb = ggml_permute(ctx, ifft_imag_tfb, 1, 0, 2, 3);
    real_ftb               = ggml_cont(ctx, real_ftb);
    imag_ftb               = ggml_cont(ctx, imag_ftb);
    ggml_tensor * wave_tb = nullptr;
    if (!hg2_istft16::hg_istft16_build_graph(ctx, dsp, real_ftb, imag_ftb, &wave_tb)) {
        LOG_ERROR( "hg2_hift.build_graph_decode: istft failed\n");
        return false;
    }
    wave_tb = ggml_cont(ctx, wave_tb);
    wave_tb = ggml_clamp(ctx, wave_tb, -audio_limit, audio_limit);
    wave_tb = ggml_cont(ctx, wave_tb);
    *out_wave_t_b = wave_tb;
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 构建 istft 计算
// hifigan2 istft16 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
// 检查 repeat 维度是否可广播
static ggml_tensor * hg_istft16_repeat_checked(ggml_context * ctx,
                                                ggml_tensor *  a,
                                                ggml_tensor *  like,
                                                const char *   what) {
    if (!ggml_can_repeat(a, like)) {
        LOG_ERROR(
            "hg2_istft16_repeat_checked(%s): cannot repeat a[%lld,%lld,%lld,%lld] to like[%lld,%lld,%lld,%lld]\n", what,
            (long long) a->ne[0], (long long) a->ne[1], (long long) a->ne[2], (long long) a->ne[3],
            (long long) like->ne[0], (long long) like->ne[1], (long long) like->ne[2], (long long) like->ne[3]);
        return nullptr;
    }
    return ggml_repeat(ctx, a, like);
}
// 构建 istft 计算
bool hg2_istft16::hg_istft16_build_graph(ggml_context *            ctx,
                                          const hg2_stft16_params & params,
                                          ggml_tensor *             real_ftb,
                                          ggml_tensor *             imag_ftb,
                                          ggml_tensor **            out_y_tb) {
    if (!ctx || !real_ftb || !imag_ftb || !out_y_tb) {
        return false;
    }
    if (real_ftb->type != GGML_TYPE_F32 || imag_ftb->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_istft16_build_graph: expected F32 inputs\n");
        return false;
    }
    if (!params.window || !params.window_sq || !params.dft_cos_t || !params.dft_sin_t || !params.nyq_sign) {
        LOG_ERROR( "hg2_istft16_build_graph: params not initialized\n");
        return false;
    }
    if (!params.istft_ola_kernel) {
        LOG_ERROR( "hg2_istft16_build_graph: missing istft_ola_kernel const\n");
        return false;
    }
    const int64_t F  = real_ftb->ne[0];
    const int64_t TT = real_ftb->ne[1];
    const int64_t B  = real_ftb->ne[2];
    if (imag_ftb->ne[0] != F || imag_ftb->ne[1] != TT || imag_ftb->ne[2] != B) {
        LOG_ERROR( "hg2_istft16_build_graph: real/imag shape mismatch\n");
        return false;
    }
    if (F != hg2_stft16_params::HG2_F) {
        LOG_ERROR( "hg2_istft16_build_graph: expected F=%d, got %lld\n", hg2_stft16_params::HG2_F,
                     (long long) F);
        return false;
    }
    if (B != 1) {
        LOG_ERROR( "hg2_istft16_build_graph: only B==1 is supported for now, got B=%lld\n", (long long) B);
        return false;
    }
    ggml_tensor * xr_ft = real_ftb;
    ggml_tensor * xi_ft = imag_ftb;
    // 转成 TF 布局，方便按频段切片
    ggml_tensor * xr_tf = ggml_transpose(ctx, xr_ft);
    ggml_tensor * xi_tf = ggml_transpose(ctx, xi_ft);
    xr_tf               = ggml_cont(ctx, xr_tf);
    xi_tf               = ggml_cont(ctx, xi_tf);
    // 拆出 DC、Nyquist 和中间频段
    ggml_tensor * x0_t1 = ggml_view_2d(ctx, xr_tf, TT, 1, xr_tf->nb[1], 0);
    ggml_tensor * xnyq_t1 =
        ggml_view_2d(ctx, xr_tf, TT, 1, xr_tf->nb[1], xr_tf->nb[1] * (size_t) (hg2_stft16_params::HG2_F - 1));
    ggml_tensor * xr_mid_t7 =
        ggml_view_2d(ctx, xr_tf, TT, hg2_stft16_params::HG2_F - 2, xr_tf->nb[1], xr_tf->nb[1] * (size_t) 1);
    ggml_tensor * xi_mid_t7 =
        ggml_view_2d(ctx, xi_tf, TT, hg2_stft16_params::HG2_F - 2, xi_tf->nb[1], xi_tf->nb[1] * (size_t) 1);
    xr_mid_t7 = ggml_cont(ctx, xr_mid_t7);
    xi_mid_t7 = ggml_cont(ctx, xi_mid_t7);
    // 取 DFT 表的中频部分
    ggml_tensor * cos_mid_n7 =
        ggml_view_2d(ctx, params.dft_cos_t, hg2_stft16_params::HG2_N_FFT, hg2_stft16_params::HG2_F - 2,
                     params.dft_cos_t->nb[1], params.dft_cos_t->nb[1] * (size_t) 1);
    ggml_tensor * sin_mid_n7 =
        ggml_view_2d(ctx, params.dft_sin_t, hg2_stft16_params::HG2_N_FFT, hg2_stft16_params::HG2_F - 2,
                     params.dft_sin_t->nb[1], params.dft_sin_t->nb[1] * (size_t) 1);
    ggml_tensor * cos_mid_7n = ggml_transpose(ctx, cos_mid_n7);
    ggml_tensor * sin_mid_7n = ggml_transpose(ctx, sin_mid_n7);
    cos_mid_7n               = ggml_cont(ctx, cos_mid_7n);
    sin_mid_7n               = ggml_cont(ctx, sin_mid_7n);
    ggml_tensor * xr_mid_7t = ggml_transpose(ctx, xr_mid_t7);
    ggml_tensor * xi_mid_7t = ggml_transpose(ctx, xi_mid_t7);
    xr_mid_7t               = ggml_cont(ctx, xr_mid_7t);
    xi_mid_7t               = ggml_cont(ctx, xi_mid_7t);
    // 中频按 cos/sin 重建到时域并求和
    ggml_tensor * mm_cos_Tn = ggml_mul_mat(ctx, xr_mid_7t, cos_mid_7n);
    ggml_tensor * mm_sin_Tn = ggml_mul_mat(ctx, xi_mid_7t, sin_mid_7n);
    ggml_tensor * sum_k_Tn  = ggml_sub(ctx, mm_cos_Tn, mm_sin_Tn);
    sum_k_Tn                = ggml_cont(ctx, sum_k_Tn);
    ggml_tensor * x0_Tn   = hg_istft16_repeat_checked(ctx, x0_t1, sum_k_Tn, "x0");
    ggml_tensor * xnyq_Tn = hg_istft16_repeat_checked(ctx, xnyq_t1, sum_k_Tn, "xnyq");
    if (!x0_Tn || !xnyq_Tn) {
        return false;
    }
    // 带符号翻转
    ggml_tensor * nyq_n1 = ggml_reshape_2d(ctx, params.nyq_sign, hg2_stft16_params::HG2_N_FFT, 1);
    ggml_tensor * nyq_1n = ggml_transpose(ctx, nyq_n1);
    nyq_1n               = ggml_cont(ctx, nyq_1n);
    ggml_tensor * nyq_Tn = hg_istft16_repeat_checked(ctx, nyq_1n, sum_k_Tn, "nyq_sign");
    if (!nyq_Tn) {
        return false;
    }
    ggml_tensor * win_n1 = ggml_reshape_2d(ctx, params.window, hg2_stft16_params::HG2_N_FFT, 1);
    ggml_tensor * win_1n = ggml_transpose(ctx, win_n1);
    win_1n               = ggml_cont(ctx, win_1n);
    ggml_tensor * win_Tn = hg_istft16_repeat_checked(ctx, win_1n, sum_k_Tn, "window");
    if (!win_Tn) {
        return false;
    }
    // 合成时域帧：DC + Nyq + 2 * 中频
    ggml_tensor * term_nyq = ggml_mul(ctx, xnyq_Tn, nyq_Tn);
    ggml_tensor * term_k   = ggml_scale(ctx, sum_k_Tn, 2.0f);
    ggml_tensor * time_Tn  = ggml_add(ctx, x0_Tn, term_nyq);
    time_Tn                = ggml_add(ctx, time_Tn, term_k);
    time_Tn                = ggml_scale(ctx, time_Tn, 1.0f / float(hg2_stft16_params::HG2_N_FFT));
    // 乘窗后做 overlap-add
    time_Tn = ggml_mul(ctx, time_Tn, win_Tn);
    time_Tn = ggml_cont(ctx, time_Tn);
    ggml_tensor * y_t1b1 =
        ggml_conv_transpose_1d(ctx, params.istft_ola_kernel, time_Tn, hg2_stft16_params::HG2_HOP, 0, 1);
    y_t1b1 = ggml_cont(ctx, y_t1b1);
    // 用窗平方的 overlap-add 做归一化
    ggml_tensor * wsq_n1   = ggml_reshape_2d(ctx, params.window_sq, hg2_stft16_params::HG2_N_FFT, 1);
    ggml_tensor * dummy_nT = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hg2_stft16_params::HG2_N_FFT, TT);
    ggml_tensor * wsq_nT   = hg_istft16_repeat_checked(ctx, wsq_n1, dummy_nT, "window_sq_repeat");
    if (!wsq_nT) {
        return false;
    }
    ggml_tensor * wsq_Tn = ggml_transpose(ctx, wsq_nT);
    wsq_Tn               = ggml_cont(ctx, wsq_Tn);
    ggml_tensor * wsum_t1b1 =
        ggml_conv_transpose_1d(ctx, params.istft_ola_kernel, wsq_Tn, hg2_stft16_params::HG2_HOP, 0, 1);
    wsum_t1b1 = ggml_cont(ctx, wsum_t1b1);
    ggml_tensor * wsum_clamped = ggml_clamp(ctx, wsum_t1b1, 1e-8f, 1e30f);
    ggml_tensor * y_norm       = ggml_div(ctx, y_t1b1, wsum_clamped);
    y_norm                     = ggml_cont(ctx, y_norm);
    // 去掉 stft pad 对应的首尾样本
    const int64_t out_len = y_norm->ne[0];
    const int64_t trim    = 2 * (int64_t) hg2_stft16_params::HG2_PAD;
    if (out_len <= trim) {
        LOG_ERROR( "hg2_istft16_build_graph: output too short to trim\n");
        return false;
    }
    const int64_t T_trim = out_len - trim;
    ggml_tensor * y_outlen_1 = ggml_reshape_2d(ctx, y_norm, out_len, 1);
    ggml_tensor * y_trim     = ggml_view_2d(ctx, y_outlen_1, T_trim, 1, y_outlen_1->nb[1],
                                            (size_t) hg2_stft16_params::HG2_PAD * y_outlen_1->nb[0]);
    y_trim                   = ggml_cont(ctx, y_trim);
    ggml_set_name(y_trim, "hg2.istft16.y_tb");
    *out_y_tb = y_trim;
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 model_loader 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static ggml_tensor * hg_model_req_tensor(const hg2_gguf_model_loader & loader, const std::string & name) {
    ggml_tensor * t = loader.hg_gguf_model_loader_get_tensor(name);
    if (!t) {
        LOG_ERROR( "hg2_model_bind_from_loader: missing tensor: %s\n", name.c_str());
    }
    return t;
}
static void hg_model_init_resblock_struct(hg2_resblock & rb,
                                           int64_t        channels,
                                           int32_t        kernel_size,
                                           const int32_t  dils_135[3]) {
    rb.convs1.resize(3);
    rb.convs2.resize(3);
    rb.activations1_alpha.resize(3);
    rb.activations2_alpha.resize(3);
    for (int i = 0; i < 3; ++i) {
        rb.convs1[(size_t) i].kernel_size   = kernel_size;
        rb.convs1[(size_t) i].dilation      = dils_135[i];
        rb.convs1[(size_t) i].padding       = hg2_ops::hg_ops_get_padding(kernel_size, dils_135[i]);
        rb.convs1[(size_t) i].weight_kic_oc = nullptr;
        rb.convs1[(size_t) i].bias_oc       = nullptr;
        rb.convs2[(size_t) i].kernel_size   = kernel_size;
        rb.convs2[(size_t) i].dilation      = 1;
        rb.convs2[(size_t) i].padding       = hg2_ops::hg_ops_get_padding(kernel_size, 1);
        rb.convs2[(size_t) i].weight_kic_oc = nullptr;
        rb.convs2[(size_t) i].bias_oc       = nullptr;
        rb.activations1_alpha[(size_t) i] = nullptr;
        rb.activations2_alpha[(size_t) i] = nullptr;
    }
    (void) channels;
}
// 绑定权重到模型结构
static bool hg_bind_resblock(hg2_resblock &                rb,
                                                const hg2_gguf_model_loader & loader,
                                                const std::string &           prefix) {
    for (int i = 0; i < 3; ++i) {
        rb.convs1[(size_t) i].weight_kic_oc =
            hg_model_req_tensor(loader, prefix + ".convs1." + std::to_string(i) + ".weight");
        rb.convs1[(size_t) i].bias_oc = hg_model_req_tensor(loader, prefix + ".convs1." + std::to_string(i) + ".bias");
        rb.convs2[(size_t) i].weight_kic_oc =
            hg_model_req_tensor(loader, prefix + ".convs2." + std::to_string(i) + ".weight");
        rb.convs2[(size_t) i].bias_oc = hg_model_req_tensor(loader, prefix + ".convs2." + std::to_string(i) + ".bias");
        rb.activations1_alpha[(size_t) i] =
            hg_model_req_tensor(loader, prefix + ".activations1." + std::to_string(i) + ".alpha");
        rb.activations2_alpha[(size_t) i] =
            hg_model_req_tensor(loader, prefix + ".activations2." + std::to_string(i) + ".alpha");
    }
    for (int i = 0; i < 3; ++i) {
        if (!rb.convs1[(size_t) i].weight_kic_oc || !rb.convs1[(size_t) i].bias_oc ||
            !rb.convs2[(size_t) i].weight_kic_oc || !rb.convs2[(size_t) i].bias_oc ||
            !rb.activations1_alpha[(size_t) i] || !rb.activations2_alpha[(size_t) i]) {
            return false;
        }
    }
    return true;
}
// 绑定权重到模型结构
bool hg2_model::hg_model_bind_from_loader(const hg2_gguf_model_loader & loader) {
    gen.f0_pred.conv0_weight  = hg_model_req_tensor(loader, "f0_predictor.condnet.0.weight");
    gen.f0_pred.conv0_bias    = hg_model_req_tensor(loader, "f0_predictor.condnet.0.bias");
    gen.f0_pred.conv1_weight  = hg_model_req_tensor(loader, "f0_predictor.condnet.2.weight");
    gen.f0_pred.conv1_bias    = hg_model_req_tensor(loader, "f0_predictor.condnet.2.bias");
    gen.f0_pred.conv2_weight  = hg_model_req_tensor(loader, "f0_predictor.condnet.4.weight");
    gen.f0_pred.conv2_bias    = hg_model_req_tensor(loader, "f0_predictor.condnet.4.bias");
    gen.f0_pred.conv3_weight  = hg_model_req_tensor(loader, "f0_predictor.condnet.6.weight");
    gen.f0_pred.conv3_bias    = hg_model_req_tensor(loader, "f0_predictor.condnet.6.bias");
    gen.f0_pred.conv4_weight  = hg_model_req_tensor(loader, "f0_predictor.condnet.8.weight");
    gen.f0_pred.conv4_bias    = hg_model_req_tensor(loader, "f0_predictor.condnet.8.bias");
    gen.f0_pred.linear_weight = hg_model_req_tensor(loader, "f0_predictor.classifier.weight");
    gen.f0_pred.linear_bias   = hg_model_req_tensor(loader, "f0_predictor.classifier.bias");
    gen.source_nsf.linear_weight = hg_model_req_tensor(loader, "m_source.l_linear.weight");
    gen.source_nsf.linear_bias   = hg_model_req_tensor(loader, "m_source.l_linear.bias");
    gen.conv_pre_weight  = hg_model_req_tensor(loader, "conv_pre.weight");
    gen.conv_pre_bias    = hg_model_req_tensor(loader, "conv_pre.bias");
    gen.conv_post_weight = hg_model_req_tensor(loader, "conv_post.weight");
    gen.conv_post_bias   = hg_model_req_tensor(loader, "conv_post.bias");
    gen.up0_weight = hg_model_req_tensor(loader, "ups.0.weight");
    gen.up0_bias   = hg_model_req_tensor(loader, "ups.0.bias");
    gen.up1_weight = hg_model_req_tensor(loader, "ups.1.weight");
    gen.up1_bias   = hg_model_req_tensor(loader, "ups.1.bias");
    gen.up2_weight = hg_model_req_tensor(loader, "ups.2.weight");
    gen.up2_bias   = hg_model_req_tensor(loader, "ups.2.bias");
    gen.source_down0_weight = hg_model_req_tensor(loader, "source_downs.0.weight");
    gen.source_down0_bias   = hg_model_req_tensor(loader, "source_downs.0.bias");
    gen.source_down1_weight = hg_model_req_tensor(loader, "source_downs.1.weight");
    gen.source_down1_bias   = hg_model_req_tensor(loader, "source_downs.1.bias");
    gen.source_down2_weight = hg_model_req_tensor(loader, "source_downs.2.weight");
    gen.source_down2_bias   = hg_model_req_tensor(loader, "source_downs.2.bias");
    const int32_t dils_135[3] = { 1, 3, 5 };
    hg_model_init_resblock_struct(gen.source_rb0, 256, 7, dils_135);
    hg_model_init_resblock_struct(gen.source_rb1, 128, 7, dils_135);
    hg_model_init_resblock_struct(gen.source_rb2, 64, 11, dils_135);
    if (!hg_bind_resblock(gen.source_rb0, loader, "source_resblocks.0") ||
        !hg_bind_resblock(gen.source_rb1, loader, "source_resblocks.1") ||
        !hg_bind_resblock(gen.source_rb2, loader, "source_resblocks.2")) {
        LOG_ERROR( "hg2_model_bind_from_loader: missing source_resblocks tensors\n");
        return false;
    }
    gen.resblocks.resize(9);
    const int32_t klist[3] = { 3, 7, 11 };
    for (int stage = 0; stage < 3; ++stage) {
        const int64_t ch = (stage == 0) ? 256 : (stage == 1) ? 128 : 64;
        (void) ch;
        for (int j = 0; j < 3; ++j) {
            const int idx = stage * 3 + j;
            hg_model_init_resblock_struct(gen.resblocks[(size_t) idx], ch, klist[j], dils_135);
            if (!hg_bind_resblock(gen.resblocks[(size_t) idx], loader,
                                                     "resblocks." + std::to_string(idx))) {
                LOG_ERROR( "hg2_model_bind_from_loader: missing resblocks tensors at %d\n", idx);
                return false;
            }
        }
    }
    if (!gen.f0_pred.conv0_weight || !gen.source_nsf.linear_weight || !gen.conv_pre_weight || !gen.up0_weight ||
        !gen.conv_post_weight) {
        LOG_ERROR( "hg2_model_bind_from_loader: missing required tensors\n");
        return false;
    }
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 ops 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
// 计算卷积 padding
int32_t hg2_ops::hg_ops_get_padding(int32_t kernel_size, int32_t dilation) {
    return int32_t((kernel_size * dilation - dilation) / 2);
}
void hg2_ops::
    // 构建反射 padding
    hg_ops_init_weights_for_debug() {}
ggml_tensor * hg2_ops::hg_ops_reflect_pad_left_1(ggml_context * ctx, ggml_tensor * x_tcb) {
    if (!ctx || !x_tcb) {
        return nullptr;
    }
    if (x_tcb->ne[0] < 2) {
        LOG_ERROR( "hg2_ops_reflect_pad_left_1: requires T>=2, got T=%lld\n", (long long) x_tcb->ne[0]);
        return nullptr;
    }
    return ggml_pad_reflect_1d(ctx, x_tcb, 1, 0);
}
int32_t hg2_ops::hg_ops_conv_transpose1d_out_len(int32_t in_len,
                                                  int32_t stride,
                                                  int32_t padding,
                                                  int32_t kernel_size,
                                                  int32_t dilation,
                                                  int32_t out_pad) {
    return (in_len - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + out_pad + 1;
}
ggml_tensor * hg2_ops::hg_ops_sample_phase_zeros(ggml_context * ctx,
                                                  int64_t        ne0,
                                                  int64_t        ne1,
                                                  int64_t        ne2,
                                                  int64_t        ne3) {
    if (!ctx) {
        return nullptr;
    }
    ggml_tensor * z = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
    ggml_set_name(z, "hg2.phase_zeros");
    if (z->data) {
        std::memset(z->data, 0, ggml_nbytes(z));
    }
    return z;
}
ggml_tensor * hg2_ops::hg_ops_sample_noise_zeros_like(ggml_context * ctx, ggml_tensor * ref) {
    if (!ctx || !ref) {
        return nullptr;
    }
    const int     nd = ggml_n_dims(ref);
    ggml_tensor * z  = ggml_new_tensor(ctx, GGML_TYPE_F32, nd, ref->ne);
    ggml_set_name(z, "hg2.noise_zeros_like");
    if (z->data) {
        std::memset(z->data, 0, ggml_nbytes(z));
    }
    return z;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 主要负责这一块的前向构图
// hifigan2 resblock 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static ggml_tensor * hg_resblock_conv1d_f32(ggml_context *                          ctx,
                                             ggml_tensor *                           x_tcb,
                                             const hg2_resblock::hg2_resblock_conv & c) {
    if (!ctx || !x_tcb || !c.weight_kic_oc || !c.bias_oc) {
        return nullptr;
    }
    if (x_tcb->type != GGML_TYPE_F32 || c.weight_kic_oc->type != GGML_TYPE_F32 || c.bias_oc->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_resblock_conv1d_f32: expected F32 tensors\n");
        return nullptr;
    }
    const int64_t T   = x_tcb->ne[0];
    const int64_t Cin = x_tcb->ne[1];
    const int64_t B   = x_tcb->ne[2];
    const int64_t K    = c.weight_kic_oc->ne[0];
    const int64_t Cinw = c.weight_kic_oc->ne[1];
    const int64_t Cout = c.weight_kic_oc->ne[2];
    if (Cinw != Cin) {
        LOG_ERROR( "hg2_resblock_conv1d_f32: Cin mismatch, x Cin=%lld w Cin=%lld\n", (long long) Cin,
                     (long long) Cinw);
        return nullptr;
    }
    if (c.bias_oc->ne[0] != Cout) {
        LOG_ERROR( "hg2_resblock_conv1d_f32: bias mismatch, expected %lld got %lld\n", (long long) Cout,
                     (long long) c.bias_oc->ne[0]);
        return nullptr;
    }
    if (c.kernel_size != (int32_t) K) {
        LOG_ERROR( "hg2_resblock_conv1d_f32: kernel_size mismatch, c.kernel_size=%d, w.K=%lld\n",
                     c.kernel_size, (long long) K);
        return nullptr;
    }
    ggml_tensor * im2col =
        ggml_im2col(ctx, c.weight_kic_oc, x_tcb, 1, 0, c.padding, 0, c.dilation, 0, false, GGML_TYPE_F32);
    ggml_tensor * im2col_2d = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]);
    im2col_2d               = ggml_cont(ctx, im2col_2d);
    ggml_tensor * w_2d = ggml_reshape_2d(ctx, c.weight_kic_oc, K * Cin, Cout);
    w_2d               = ggml_cont(ctx, w_2d);
    ggml_tensor * mm    = ggml_mul_mat(ctx, im2col_2d, w_2d);
    ggml_tensor * y_tcb = ggml_reshape_3d(ctx, mm, T, Cout, B);
    y_tcb               = ggml_cont(ctx, y_tcb);
    ggml_tensor * b_1c1 = ggml_reshape_3d(ctx, c.bias_oc, 1, Cout, 1);
    b_1c1               = ggml_cont(ctx, b_1c1);
    ggml_tensor * b_tcb = ggml_repeat(ctx, b_1c1, y_tcb);
    ggml_tensor * y     = ggml_add(ctx, y_tcb, b_tcb);
    return y;
}
// 构建残差块计算
ggml_tensor * hg2_resblock::hg_resblock_build_graph(ggml_context * ctx, ggml_tensor * x_tcb) const {
    if (!ctx || !x_tcb) {
        return nullptr;
    }
    if (x_tcb->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_resblock_build_graph: expected F32 input\n");
        return nullptr;
    }
    if (convs1.size() != convs2.size()) {
        LOG_ERROR( "hg2_resblock_build_graph: convs1/convs2 size mismatch\n");
        return nullptr;
    }
    if (activations1_alpha.size() != convs1.size() || activations2_alpha.size() != convs2.size()) {
        LOG_ERROR( "hg2_resblock_build_graph: activations alpha size mismatch\n");
        return nullptr;
    }
    ggml_tensor * x = x_tcb;
    for (size_t i = 0; i < convs1.size(); ++i) {
        ggml_tensor * a1 = activations1_alpha[i];
        ggml_tensor * a2 = activations2_alpha[i];
        if (!a1 || !a2) {
            LOG_ERROR( "hg2_resblock_build_graph: missing Snake alpha at idx=%zu\n", i);
            return nullptr;
        }
        ggml_tensor * xt = hg2_snake::hg_snake_build_graph(ctx, x, a1);
        if (!xt) {
            return nullptr;
        }
        xt = hg_resblock_conv1d_f32(ctx, xt, convs1[i]);
        if (!xt) {
            return nullptr;
        }
        xt = ggml_cont(ctx, xt);
        xt = hg2_snake::hg_snake_build_graph(ctx, xt, a2);
        if (!xt) {
            return nullptr;
        }
        xt = hg_resblock_conv1d_f32(ctx, xt, convs2[i]);
        if (!xt) {
            return nullptr;
        }
        xt = ggml_cont(ctx, xt);
        x = ggml_add(ctx, x, xt);
        x = ggml_cont(ctx, x);
    }
    ggml_set_name(x, "hg2.resblock.y_tcb");
    return x;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 sine_gen2 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
// 初始化正弦源参数
bool hg2_sine_gen2::hg_sine_gen2_init(ggml_context * ctx, int32_t harmonic_num_in) {
    if (!ctx) {
        return false;
    }
    harmonic_num = harmonic_num_in;
    dim          = harmonic_num + 1;
    harmonic_mul = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
    ggml_set_name(harmonic_mul, "hg2.const.harmonic_mul");
    host_harmonic_mul.resize((size_t) dim);
    for (int32_t i = 0; i < dim; ++i) {
        host_harmonic_mul[(size_t) i] = float(i + 1);
    }
    if (harmonic_mul->data) {
        std::memcpy(harmonic_mul->data, host_harmonic_mul.data(), host_harmonic_mul.size() * sizeof(float));
    }
    return true;
}
// 上传常量到后端
bool hg2_sine_gen2::hg_sine_gen2_upload_consts(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    if (!harmonic_mul || host_harmonic_mul.empty()) {
        return false;
    }
    ggml_backend_tensor_set(harmonic_mul, host_harmonic_mul.data(), 0, host_harmonic_mul.size() * sizeof(float));
    return true;
}
bool hg2_sine_gen2::hg_sine_gen2_build_graph(ggml_context * ctx,
                                              ggml_tensor *  f0_t1_b,
                                              ggml_tensor ** out_sine_tdb,
                                              ggml_tensor ** out_uv_t1_b,
                                              ggml_tensor ** out_noise_tdb) {
    if (!ctx || !f0_t1_b || !out_sine_tdb || !out_uv_t1_b || !out_noise_tdb) {
        return false;
    }
    if (flag_for_pulse) {
        LOG_ERROR( "hg2_sine_gen2_build_graph: flag_for_pulse=true is not supported\n");
        return false;
    }
    if (!harmonic_mul) {
        LOG_ERROR( "hg2_sine_gen2_build_graph: not initialized\n");
        return false;
    }
    if (f0_t1_b->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_sine_gen2_build_graph: expected f0 F32\n");
        return false;
    }
    const int64_t T = f0_t1_b->ne[0];
    const int64_t B = f0_t1_b->ne[2];
    if (f0_t1_b->ne[1] != 1) {
        LOG_ERROR( "hg2_sine_gen2_build_graph: expected f0 ne1==1\n");
        return false;
    }
    if ((T % HG2_UPSAMPLE_SCALE) != 0) {
        LOG_ERROR( "hg2_sine_gen2_build_graph: expected T divisible by %d, got T=%lld\n", HG2_UPSAMPLE_SCALE,
                     (long long) T);
        return false;
    }
    const int64_t Tm = T / HG2_UPSAMPLE_SCALE;
    ggml_tensor * f0_shift = ggml_scale_bias(ctx, f0_t1_b, 1.0f, -voiced_threshold);
    ggml_tensor * uv_t1_b  = ggml_step(ctx, f0_shift);
    uv_t1_b                = ggml_cont(ctx, uv_t1_b);
    ggml_tensor * dummy_tdb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T, dim, B);
    ggml_tensor * f0_tdb    = ggml_repeat(ctx, f0_t1_b, dummy_tdb);
    ggml_tensor * hm_1d1 = ggml_reshape_3d(ctx, harmonic_mul, 1, dim, 1);
    hm_1d1               = ggml_cont(ctx, hm_1d1);
    ggml_tensor * hm_tdb = ggml_repeat(ctx, hm_1d1, dummy_tdb);
    ggml_tensor * fn_tdb = ggml_mul(ctx, f0_tdb, hm_tdb);
    ggml_tensor * rad_tdb = ggml_scale(ctx, fn_tdb, 1.0f / float(HG2_SAMPLING_RATE));
    rad_tdb               = ggml_cont(ctx, rad_tdb);
    // 🔧 用 reshape + sum + scale 替代 ggml_interpolate 下采样，支持 Metal 加速
    // 下采样 [T, dim, B] -> [Tm, dim, B]，对每 scale 个值取平均
    const int64_t scale_ds = HG2_UPSAMPLE_SCALE;
    // reshape [T, dim, B] -> [scale, Tm, dim, B]
    ggml_tensor * rad_4d = ggml_reshape_4d(ctx, rad_tdb, scale_ds, Tm, dim, B);
    rad_4d = ggml_cont(ctx, rad_4d);
    // 在 dim=0 (scale 维度) 上求和，得到 [1, Tm, dim, B]
    ggml_tensor * rad_sum_4d = ggml_sum_rows(ctx, rad_4d);
    rad_sum_4d = ggml_cont(ctx, rad_sum_4d);
    // 除以 scale 得到平均值
    ggml_tensor * rad_dn_4d = ggml_scale(ctx, rad_sum_4d, 1.0f / float(scale_ds));
    rad_dn_4d = ggml_cont(ctx, rad_dn_4d);
    ggml_tensor * rad_dn_t1db = ggml_reshape_4d(ctx, rad_dn_4d, Tm, 1, dim, B);
    rad_dn_t1db               = ggml_cont(ctx, rad_dn_t1db);
    ggml_tensor * rad_dn_tdb = ggml_reshape_3d(ctx, rad_dn_t1db, Tm, dim, B);
    rad_dn_tdb               = ggml_cont(ctx, rad_dn_tdb);
    dbg_rad_dn_tdb           = rad_dn_tdb;
    ggml_tensor * running   = ggml_view_3d(ctx, rad_dn_tdb, 1, dim, B, rad_dn_tdb->nb[1], rad_dn_tdb->nb[2], 0);
    running                 = ggml_cont(ctx, running);
    ggml_tensor * phase_tdb = running;
    for (int64_t t = 1; t < Tm; ++t) {
        ggml_tensor * rt = ggml_view_3d(ctx, rad_dn_tdb, 1, dim, B, rad_dn_tdb->nb[1], rad_dn_tdb->nb[2],
                                        (size_t) t * rad_dn_tdb->nb[0]);
        rt               = ggml_cont(ctx, rt);
        running          = ggml_add(ctx, running, rt);
        running          = ggml_cont(ctx, running);
        phase_tdb        = ggml_concat(ctx, phase_tdb, running, 0);
        phase_tdb        = ggml_cont(ctx, phase_tdb);
    }
    phase_tdb = ggml_scale(ctx, phase_tdb, 2.0f * float(M_PI));
    phase_tdb = ggml_cont(ctx, phase_tdb);
    ggml_tensor * phase_t1db    = ggml_reshape_4d(ctx, phase_tdb, Tm, 1, dim, B);
    // 🔧 用线性插值替代 ggml_interpolate BILINEAR，支持 Metal 加速
    // 关键：相位需要平滑过渡，不能用 repeat（会产生电音）
    // 方法：对每个 frame 的相位差进行线性展开
    // phase[i] 到 phase[i+1] 之间的 scale 个点应该是线性递增的
    const int64_t scale_up = HG2_UPSAMPLE_SCALE;
    // 1. 计算相邻 frame 的相位差 delta_phase[i] = phase[i+1] - phase[i]
    //    对最后一个 frame，使用前一个差值
    ggml_tensor * phase_shift = ggml_view_4d(ctx, phase_t1db, Tm-1, 1, dim, B,
                                             phase_t1db->nb[0], phase_t1db->nb[1], phase_t1db->nb[2],
                                             phase_t1db->nb[0]);  // phase[1:Tm]
    phase_shift = ggml_cont(ctx, phase_shift);
    ggml_tensor * phase_base = ggml_view_4d(ctx, phase_t1db, Tm-1, 1, dim, B,
                                            phase_t1db->nb[0], phase_t1db->nb[1], phase_t1db->nb[2], 0);  // phase[0:Tm-1]
    phase_base = ggml_cont(ctx, phase_base);
    ggml_tensor * delta = ggml_sub(ctx, phase_shift, phase_base);  // [Tm-1, 1, dim, B]
    delta = ggml_cont(ctx, delta);
    // 获取最后一个差值并拼接，得到完整的 delta [Tm, 1, dim, B]
    ggml_tensor * last_delta = ggml_view_4d(ctx, delta, 1, 1, dim, B,
                                            delta->nb[0], delta->nb[1], delta->nb[2],
                                            (Tm-2) * delta->nb[0]);  // delta[-1]
    last_delta = ggml_cont(ctx, last_delta);
    ggml_tensor * delta_full = ggml_concat(ctx, delta, last_delta, 0);  // [Tm, 1, dim, B]
    delta_full = ggml_cont(ctx, delta_full);
    // 2. 创建 [0, 1, 2, ..., scale-1] / scale 的斜坡，用于线性插值
    ggml_tensor * ramp = ggml_arange(ctx, 0.0f, (float)scale_up, 1.0f);  // [scale]
    ramp = ggml_scale(ctx, ramp, 1.0f / (float)scale_up);  // [0, 1/scale, 2/scale, ...]
    ramp = ggml_cont(ctx, ramp);
    // 3. phase_up[t*scale + k] = phase[t] + delta[t] * (k / scale)
    //    repeat phase_t1db [Tm,1,dim,B] -> [Tm,scale,dim,B] (element repeat in ne[1])
    //    repeat delta_full [Tm,1,dim,B] -> [Tm,scale,dim,B]
    //    ramp [1,scale,1,1] -> [Tm,scale,dim,B]
    ggml_tensor * phase_tmpl = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Tm, scale_up, dim, B);
    ggml_tensor * phase_rep  = ggml_repeat(ctx, phase_t1db, phase_tmpl);
    phase_rep = ggml_cont(ctx, phase_rep);
    ggml_tensor * delta_rep = ggml_repeat(ctx, delta_full, phase_tmpl);
    delta_rep = ggml_cont(ctx, delta_rep);
    ggml_tensor * ramp_4d = ggml_reshape_4d(ctx, ramp, 1, scale_up, 1, 1);
    ramp_4d = ggml_cont(ctx, ramp_4d);
    ggml_tensor * ramp_rep = ggml_repeat(ctx, ramp_4d, phase_tmpl);
    ramp_rep = ggml_cont(ctx, ramp_rep);
    // 线性插值：phase_up = phase + delta * ramp  (all [Tm, scale, dim, B])
    ggml_tensor * interp_add = ggml_mul(ctx, delta_rep, ramp_rep);
    interp_add = ggml_cont(ctx, interp_add);
    ggml_tensor * phase_interp = ggml_add(ctx, phase_rep, interp_add);
    phase_interp = ggml_cont(ctx, phase_interp);
    // 4. permute(1,0,2,3) -> [scale,Tm,dim,B], then reshape -> [T,dim,B]
    ggml_tensor * phase_perm = ggml_permute(ctx, phase_interp, 1, 0, 2, 3);
    phase_perm = ggml_cont(ctx, phase_perm);
    // 5. 最后乘以 scale（因为原来 phase_scaled = phase * scale）
    ggml_tensor * phase_scaled_perm = ggml_scale(ctx, phase_perm, float(HG2_UPSAMPLE_SCALE));
    phase_scaled_perm = ggml_cont(ctx, phase_scaled_perm);
    ggml_tensor * phase_up_t1db = ggml_reshape_4d(ctx, phase_scaled_perm, T, 1, dim, B);
    phase_up_t1db               = ggml_cont(ctx, phase_up_t1db);
    ggml_tensor * phase_up_tdb  = ggml_reshape_3d(ctx, phase_up_t1db, T, dim, B);
    phase_up_tdb                = ggml_cont(ctx, phase_up_tdb);
    dbg_phase_up_tdb            = phase_up_tdb;
    ggml_tensor * sines_tdb = ggml_sin(ctx, phase_up_tdb);
    ggml_tensor * sine_tdb  = ggml_scale(ctx, sines_tdb, sine_amp);
    ggml_tensor * uv_1db     = ggml_reshape_3d(ctx, uv_t1_b, T, 1, B);
    uv_1db                   = ggml_cont(ctx, uv_1db);
    ggml_tensor * uv_tdb     = ggml_repeat(ctx, uv_1db, sine_tdb);
    ggml_tensor * sine_gated = ggml_mul(ctx, sine_tdb, uv_tdb);
    sine_gated               = ggml_cont(ctx, sine_gated);
    ggml_tensor * noise_tdb = ggml_scale(ctx, sine_gated, 0.0f);
    noise_tdb               = ggml_cont(ctx, noise_tdb);
    *out_sine_tdb  = sine_gated;
    *out_uv_t1_b   = uv_t1_b;
    *out_noise_tdb = noise_tdb;
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 主要负责这一块的前向构图
// hifigan2 snake 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
// 构建 snake 激活计算
ggml_tensor * hg2_snake::hg_snake_build_graph(ggml_context * ctx, ggml_tensor * x_tcb, ggml_tensor * alpha_c) {
    if (!ctx || !x_tcb || !alpha_c) {
        return nullptr;
    }
    if (x_tcb->type != GGML_TYPE_F32 || alpha_c->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_snake_build_graph: expected F32 tensors\n");
        return nullptr;
    }
    const int64_t C = x_tcb->ne[1];
    if (alpha_c->ne[0] != C) {
        LOG_ERROR( "hg2_snake_build_graph: alpha shape mismatch (expected C=%lld, got %lld)\n", (long long) C,
                     (long long) alpha_c->ne[0]);
        return nullptr;
    }
    ggml_tensor * alpha_1cb = ggml_reshape_3d(ctx, alpha_c, 1, C, 1);
    ggml_tensor * xa = ggml_mul(ctx, x_tcb, alpha_1cb);
    ggml_tensor * s = ggml_sin(ctx, xa);
    ggml_tensor * s2 = ggml_mul(ctx, s, s);
    ggml_tensor * denom = ggml_scale_bias(ctx, alpha_1cb, 1.0f, 1e-9f);
    ggml_tensor * term = ggml_div(ctx, s2, denom);
    ggml_tensor * y = ggml_add(ctx, x_tcb, term);
    ggml_set_name(y, "hg2.snake.y_tcb");
    return y;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 构建 NSF 源模块计算
// 主要负责这一块的前向构图
// hifigan2 source_module_nsf2 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
bool hg2_source_nsf2::hg_source_nsf2_build_graph(ggml_context * ctx,
                                                  ggml_tensor *  f0_t1_b,
                                                  ggml_tensor ** out_sine_merge_t1_b,
                                                  ggml_tensor ** out_noise_t1_b,
                                                  ggml_tensor ** out_uv_t1_b) {
    if (!ctx || !f0_t1_b || !out_sine_merge_t1_b || !out_noise_t1_b || !out_uv_t1_b) {
        return false;
    }
    if (!linear_weight || !linear_bias) {
        LOG_ERROR( "hg2_source_nsf2_build_graph: missing linear weights\n");
        return false;
    }
    ggml_tensor * sine_tdb  = nullptr;
    ggml_tensor * uv_t1_b   = nullptr;
    ggml_tensor * noise_tdb = nullptr;
    if (!sine_gen.hg_sine_gen2_build_graph(ctx, f0_t1_b, &sine_tdb, &uv_t1_b, &noise_tdb)) {
        LOG_ERROR( "hg2_source_nsf2_build_graph: sine_gen build_graph failed\n");
        return false;
    }
    sine_tdb = ggml_cont(ctx, sine_tdb);
    uv_t1_b  = ggml_cont(ctx, uv_t1_b);
    const int64_t T   = sine_tdb->ne[0];
    const int64_t dim = sine_tdb->ne[1];
    const int64_t B   = sine_tdb->ne[2];
    ggml_tensor * w = linear_weight;
    if (w->type != GGML_TYPE_F32 || linear_bias->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_source_nsf2_build_graph: expected F32 weights\n");
        return false;
    }
    if (!(w->ne[0] == dim && w->ne[1] == 1)) {
        LOG_ERROR( "hg2_source_nsf2_build_graph: linear_weight must be [dim,1]\n");
        return false;
    }
    if (linear_bias->ne[0] != 1) {
        LOG_ERROR( "hg2_source_nsf2_build_graph: linear_bias must have 1 element\n");
        return false;
    }
    ggml_tensor * sine_dtb = ggml_permute(ctx, sine_tdb, 1, 0, 2, 3);
    sine_dtb               = ggml_cont(ctx, sine_dtb);
    ggml_tensor * sine_2d  = ggml_reshape_2d(ctx, sine_dtb, dim, T * B);
    sine_2d                = ggml_cont(ctx, sine_2d);
    ggml_tensor * mm   = ggml_mul_mat(ctx, sine_2d, w);
    ggml_tensor * y_tb = ggml_reshape_2d(ctx, mm, T, B);
    ggml_tensor * b_s = ggml_reshape_4d(ctx, linear_bias, 1, 1, 1, 1);
    // 🔧 用 ggml_add + ggml_repeat 替代 ggml_add1，支持 Metal 加速
    ggml_tensor * b_rep = ggml_repeat(ctx, b_s, y_tb);
    y_tb              = ggml_add(ctx, y_tb, b_rep);
    y_tb              = ggml_tanh(ctx, y_tb);
    y_tb              = ggml_cont(ctx, y_tb);
    ggml_tensor * sine_merge_t1_b = ggml_reshape_3d(ctx, y_tb, T, 1, B);
    sine_merge_t1_b               = ggml_cont(ctx, sine_merge_t1_b);
    ggml_set_name(sine_merge_t1_b, "hg2.source_nsf2.sine_merge_t1_b");
    ggml_tensor * noise_t1_b = ggml_scale(ctx, uv_t1_b, 0.0f);
    noise_t1_b               = ggml_cont(ctx, noise_t1_b);
    ggml_set_name(noise_t1_b, "hg2.source_nsf2.noise_t1_b");
    *out_sine_merge_t1_b = sine_merge_t1_b;
    *out_noise_t1_b      = noise_t1_b;
    *out_uv_t1_b         = uv_t1_b;
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// 构建 stft 计算
// hifigan2 stft16 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
// 构建 stft 计算
bool hg2_stft16::hg_stft16_build_graph(ggml_context *            ctx,
                                        const hg2_stft16_params & params,
                                        ggml_tensor *             x_tb,
                                        ggml_tensor **            out_real_ftb,
                                        ggml_tensor **            out_imag_ftb) {
    if (!ctx || !x_tb || !out_real_ftb || !out_imag_ftb) {
        return false;
    }
    if (x_tb->type != GGML_TYPE_F32) {
        LOG_ERROR( "hg2_stft16_build_graph: expected F32 input\n");
        return false;
    }
    if (!params.window || !params.dft_cos_t || !params.dft_sin_t) {
        LOG_ERROR( "hg2_stft16_build_graph: params not initialized\n");
        return false;
    }
    const int64_t T = x_tb->ne[0];
    const int64_t B = x_tb->ne[1];
    (void) T;
    // 对输入做 reflect pad，方便按窗口取帧
    ggml_tensor * x_pad_tb = ggml_pad_reflect_1d(ctx, x_tb, hg2_stft16_params::HG2_PAD, hg2_stft16_params::HG2_PAD);
    x_pad_tb               = ggml_cont(ctx, x_pad_tb);
    ggml_tensor * x_pad_t1b = ggml_reshape_3d(ctx, x_pad_tb, x_pad_tb->ne[0], 1, B);
    x_pad_t1b               = ggml_cont(ctx, x_pad_t1b);
    ggml_tensor * dummy_kernel = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hg2_stft16_params::HG2_N_FFT, 1, 1);
    ggml_set_name(dummy_kernel, "hg2.stft16.dummy_kernel");
    // 按 hop 分帧，得到每帧长度为 N_FFT 的时间片
    ggml_tensor * im2col =
        ggml_im2col(ctx, dummy_kernel, x_pad_t1b, hg2_stft16_params::HG2_HOP, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    ggml_tensor * frames_ntb = ggml_reshape_3d(ctx, im2col, im2col->ne[0], im2col->ne[1], im2col->ne[2]);
    frames_ntb               = ggml_cont(ctx, frames_ntb);
    // 逐帧乘窗
    ggml_tensor * window_n11 = ggml_reshape_3d(ctx, params.window, hg2_stft16_params::HG2_N_FFT, 1, 1);
    ggml_tensor * window_ntb = ggml_repeat(ctx, window_n11, frames_ntb);
    ggml_tensor * frames_w   = ggml_mul(ctx, frames_ntb, window_ntb);
    frames_w                 = ggml_cont(ctx, frames_w);
    ggml_tensor * frames_2d =
        ggml_reshape_2d(ctx, frames_w, hg2_stft16_params::HG2_N_FFT, frames_w->ne[1] * frames_w->ne[2]);
    frames_2d = ggml_cont(ctx, frames_2d);
    // 用预计算的 DFT 矩阵做投影，得到实部和虚部
    ggml_tensor * mm_cos = ggml_mul_mat(ctx, frames_2d, params.dft_cos_t);
    ggml_tensor * mm_sin = ggml_mul_mat(ctx, frames_2d, params.dft_sin_t);
    const int64_t TT       = frames_w->ne[1];
    ggml_tensor * real_tfb = ggml_reshape_3d(ctx, mm_cos, TT, hg2_stft16_params::HG2_F, B);
    ggml_tensor * imag_tfb = ggml_reshape_3d(ctx, mm_sin, TT, hg2_stft16_params::HG2_F, B);
    imag_tfb               = ggml_neg(ctx, imag_tfb);
    // 输出布局转成 FTB
    ggml_tensor * real_ftb = ggml_permute(ctx, real_tfb, 1, 0, 2, 3);
    ggml_tensor * imag_ftb = ggml_permute(ctx, imag_tfb, 1, 0, 2, 3);
    real_ftb               = ggml_cont(ctx, real_ftb);
    imag_ftb               = ggml_cont(ctx, imag_ftb);
    ggml_set_name(real_ftb, "hg2.stft16.real_ftb");
    ggml_set_name(imag_ftb, "hg2.stft16.imag_ftb");
    *out_real_ftb = real_ftb;
    *out_imag_ftb = imag_ftb;
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 stft_istft_params 模块
namespace omni {
namespace vocoder {
namespace hifigan2 {
static void hg_stft16_fill_periodic_hann_f32(float * w, int32_t N) {
    for (int32_t n = 0; n < N; ++n) {
        w[n] = 0.5f - 0.5f * std::cos(2.0f * float(M_PI) * float(n) / float(N));
    }
}
// 初始化 stft 相关参数
bool hg2_stft16_params::hg_stft16_params_init(ggml_context * ctx) {
    return hg_stft16_params_build_consts(ctx);
}
// 构建 stft 或 istft 计算
bool hg2_stft16_params::hg_stft16_params_build_consts(ggml_context * ctx) {
    if (!ctx) {
        return false;
    }
    // 初始化 window、DFT 表、Nyquist 符号与 OLA kernel
    window    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HG2_N_FFT);
    window_sq = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HG2_N_FFT);
    nyq_sign  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HG2_N_FFT);
    ggml_set_name(window, "hg2.const.window");
    ggml_set_name(window_sq, "hg2.const.window_sq");
    ggml_set_name(nyq_sign, "hg2.const.nyq_sign");
    host_window.resize((size_t) HG2_N_FFT);
    host_window_sq.resize((size_t) HG2_N_FFT);
    host_nyq_sign.resize((size_t) HG2_N_FFT);
    // 周期 Hann 窗与窗平方
    hg_stft16_fill_periodic_hann_f32(host_window.data(), HG2_N_FFT);
    for (int32_t n = 0; n < HG2_N_FFT; ++n) {
        host_window_sq[(size_t) n] = host_window[(size_t) n] * host_window[(size_t) n];
        host_nyq_sign[(size_t) n]  = std::cos(float(M_PI) * float(n));
    }
    // DFT 的 cos/sin 查表，stft/istft 都复用
    dft_cos_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HG2_N_FFT, HG2_F);
    dft_sin_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HG2_N_FFT, HG2_F);
    ggml_set_name(dft_cos_t, "hg2.const.dft_cos_t");
    ggml_set_name(dft_sin_t, "hg2.const.dft_sin_t");
    host_dft_cos_t.resize((size_t) HG2_N_FFT * (size_t) HG2_F);
    host_dft_sin_t.resize((size_t) HG2_N_FFT * (size_t) HG2_F);
    for (int32_t n = 0; n < HG2_N_FFT; ++n) {
        for (int32_t k = 0; k < HG2_F; ++k) {
            const float ang = (2.0f * float(M_PI) / float(HG2_N_FFT)) * float(k) * float(n);
            host_dft_cos_t[(size_t) n + (size_t) HG2_N_FFT * (size_t) k] = std::cos(ang);
            host_dft_sin_t[(size_t) n + (size_t) HG2_N_FFT * (size_t) k] = std::sin(ang);
        }
    }
    // 用反卷积做 overlap-add，这里 kernel 是单位矩阵形式
    istft_ola_kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, HG2_N_FFT, 1, HG2_N_FFT, 1);
    ggml_set_name(istft_ola_kernel, "hg2.const.istft_ola_kernel");
    host_istft_ola_kernel.assign((size_t) HG2_N_FFT * (size_t) HG2_N_FFT, 0.0f);
    for (int32_t ic = 0; ic < HG2_N_FFT; ++ic) {
        for (int32_t k = 0; k < HG2_N_FFT; ++k) {
            const size_t idx           = (size_t) k + (size_t) HG2_N_FFT * (size_t) ic;
            host_istft_ola_kernel[idx] = (k == ic) ? 1.0f : 0.0f;
        }
    }
    // 把 host 常量写进 ggml tensor（CPU 模式）
    if (window->data) {
        std::memcpy(window->data, host_window.data(), host_window.size() * sizeof(float));
    }
    if (window_sq->data) {
        std::memcpy(window_sq->data, host_window_sq.data(), host_window_sq.size() * sizeof(float));
    }
    if (nyq_sign->data) {
        std::memcpy(nyq_sign->data, host_nyq_sign.data(), host_nyq_sign.size() * sizeof(float));
    }
    if (dft_cos_t->data) {
        std::memcpy(dft_cos_t->data, host_dft_cos_t.data(), host_dft_cos_t.size() * sizeof(float));
    }
    if (dft_sin_t->data) {
        std::memcpy(dft_sin_t->data, host_dft_sin_t.data(), host_dft_sin_t.size() * sizeof(float));
    }
    if (istft_ola_kernel->data) {
        std::memcpy(istft_ola_kernel->data, host_istft_ola_kernel.data(), host_istft_ola_kernel.size() * sizeof(float));
    }
    return true;
}
// 上传常量到后端
bool hg2_stft16_params::hg_stft16_params_upload_consts(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    if (!window || !window_sq || !dft_cos_t || !dft_sin_t || !nyq_sign || !istft_ola_kernel) {
        return false;
    }
    if (host_window.empty() || host_window_sq.empty() || host_dft_cos_t.empty() || host_dft_sin_t.empty() ||
        host_nyq_sign.empty() || host_istft_ola_kernel.empty()) {
        return false;
    }
    // 把常量拷到 backend（GPU/CPU）
    ggml_backend_tensor_set(window, host_window.data(), 0, host_window.size() * sizeof(float));
    ggml_backend_tensor_set(window_sq, host_window_sq.data(), 0, host_window_sq.size() * sizeof(float));
    ggml_backend_tensor_set(nyq_sign, host_nyq_sign.data(), 0, host_nyq_sign.size() * sizeof(float));
    ggml_backend_tensor_set(dft_cos_t, host_dft_cos_t.data(), 0, host_dft_cos_t.size() * sizeof(float));
    ggml_backend_tensor_set(dft_sin_t, host_dft_sin_t.data(), 0, host_dft_sin_t.size() * sizeof(float));
    ggml_backend_tensor_set(istft_ola_kernel, host_istft_ola_kernel.data(), 0,
                            host_istft_ola_kernel.size() * sizeof(float));
    return true;
}
}  // namespace hifigan2
}  // namespace vocoder
}  // namespace omni
// hifigan2 vocoder_hifigan2 模块
namespace omni {
namespace vocoder {
namespace {
// 判断 backend 是否在设备侧
inline bool hg_backend_is_device(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    return !ggml_backend_buft_is_host(buft);
}
inline void hg_backend_tensor_set(ggml_backend_t backend,
                                                     ggml_tensor *  tensor,
                                                     const void *   data,
                                                     size_t         nbytes) {
    if (!backend || !tensor || !data || nbytes == 0) {
        return;
    }
    ggml_backend_tensor_set(tensor, data, 0, nbytes);
}
// 读取张量到 host
bool hg_read_tensor_2d_tb_f32(ggml_backend_t backend, ggml_tensor * t, std::vector<float> & out_tb) {
    if (!backend || !t || t->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t T      = t->ne[0];
    const int64_t B      = t->ne[1];
    const size_t  nb0    = t->nb[0];
    const size_t  nb1    = t->nb[1];
    const size_t  nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    if (nbytes > 0) {
        ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    }
    out_tb.resize((size_t) T * (size_t) B);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t tt = 0; tt < T; ++tt) {
            const size_t  off                             = (size_t) tt * nb0 + (size_t) b * nb1;
            const float * p                               = reinterpret_cast<const float *>(raw.data() + off);
            out_tb[(size_t) tt + (size_t) T * (size_t) b] = *p;
        }
    }
    return true;
    // 读取张量到 host
}
bool hg_read_tensor_3d_tcb_f32(ggml_backend_t backend, ggml_tensor * t, std::vector<float> & out_tcb) {
    if (!backend || !t || t->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t T      = t->ne[0];
    const int64_t C      = t->ne[1];
    const int64_t B      = t->ne[2];
    const size_t  nb0    = t->nb[0];
    const size_t  nb1    = t->nb[1];
    const size_t  nb2    = t->nb[2];
    const size_t  nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    if (nbytes > 0) {
        ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    }
    out_tcb.resize((size_t) T * (size_t) C * (size_t) B);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t tt = 0; tt < T; ++tt) {
                const size_t  off = (size_t) tt * nb0 + (size_t) c * nb1 + (size_t) b * nb2;
                const float * p   = reinterpret_cast<const float *>(raw.data() + off);
                out_tcb[(size_t) tt + (size_t) T * ((size_t) c + (size_t) C * (size_t) b)] = *p;
            }
        }
    }
    // 做维度转换
    return true;
}
void hg_tb_to_bt(const std::vector<float> & tb, int64_t T, int64_t B, std::vector<float> & bt_out) {
    bt_out.resize((size_t) B * (size_t) T);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            bt_out[(size_t) b * (size_t) T + (size_t) t] = tb[(size_t) t + (size_t) T * (size_t) b];
            // 做维度转换
        }
    }
}
void hg_t1b_to_bt1(const std::vector<float> & t1b, int64_t T, int64_t B, std::vector<float> & bt1_out) {
    bt1_out.resize((size_t) B * (size_t) T);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            bt1_out[(size_t) b * (size_t) T + (size_t) t] = t1b[(size_t) t + (size_t) T * (size_t) b];
        }
    }
}
}  // namespace
bool voc_hg2_model::voc_hg2_model_init_from_gguf(const std::string & gguf_path_in,
                                                 const std::string & device,
                                                 int32_t             num_threads_in) {
    voc_hg2_model_free();
    gguf_path   = gguf_path_in;
    num_threads = num_threads_in > 0 ? num_threads_in : 1;
    backend = omni_init_t2w_backend(device);
    std::fprintf(stderr, "voc_hg2_model: init_backend device=%s, backend=%s\n",
            device.c_str(), backend ? ggml_backend_name(backend) : "null");
    if (!backend) {
        LOG_ERROR( "voc_hg2_model_init_from_gguf: failed to init backend\n");
        voc_hg2_model_free();
        return false;
    }

    if (!hg_backend_is_device(backend) && num_threads > 1) {
        ggml_backend_cpu_set_n_threads(backend, num_threads);
        std::fprintf(stderr, "voc_hg2_model: CPU backend using %d threads\n", num_threads);
    }

    auto loader = std::make_shared<hifigan2::hg2_gguf_model_loader>();
    if (!loader->hg_gguf_model_loader_load_from_file(gguf_path, backend)) {
        LOG_ERROR( "voc_hg2_model_init_from_gguf: failed to load gguf: %s\n", gguf_path.c_str());
        voc_hg2_model_free();
        return false;
    }

    hg2 = std::make_shared<hifigan2::hg2_model>();
    if (!hg2->hg_model_bind_from_loader(*loader)) {
        LOG_ERROR( "voc_hg2_model_init_from_gguf: failed to bind weights\n");
        voc_hg2_model_free();
        return false;
    }

    weights_owner = loader;

    // Preflight the full representative HiFiGAN2 forward graph against the selected
    // accelerator (direct graph_compute has no scheduler CPU fallback).
    if (device != "cpu" && hg_backend_is_device(backend)) {
        ggml_init_params probe_params{};
        probe_params.mem_size   = 64ull * 1024ull * 1024ull;
        probe_params.mem_buffer = nullptr;
        probe_params.no_alloc   = true;
        ggml_context * probe_ctx = ggml_init(probe_params);
        bool ops_ok = false;
        if (probe_ctx) {
            ggml_tensor * speech_upload = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_F32, 4, 80, 1);
            ggml_tensor * speech_feat   = ggml_cont(probe_ctx, ggml_permute(probe_ctx, speech_upload, 1, 0, 2, 3));
            // Use non-zero Tc (< Ts = 4 * 480) so hg_hift_cache_overwrite_prefix also preflights ggml_concat.
            ggml_tensor * cache_source  = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_F32, 480, 1, 1);
            ggml_tensor * wave_t_b      = nullptr;
            ggml_tensor * source_t1_b   = nullptr;
            ggml_cgraph * probe_gf      = ggml_new_graph_custom(probe_ctx, GGML_DEFAULT_GRAPH_SIZE * 64, false);
            voc_hg2_runner probe_runner;
            probe_runner.model = this;
            if (probe_runner.voc_hg2_runner_build_graph(
                    probe_ctx, probe_gf, speech_feat, cache_source, &wave_t_b, &source_t1_b)) {
                ops_ok = omni_graph_device_supports_all_ops(
                    ggml_backend_get_device(backend), probe_gf, "voc_hg2_model");
            }
            ggml_free(probe_ctx);
        }
        // Invalid/missing device requests already failed above. If the chosen
        // accelerator is valid but lacks vocoder ops, fall back to CPU vocoder.
        if (!ops_ok) {
            std::fprintf(stderr, "voc_hg2_model: device %s lacks required vocoder ops; falling back to CPU vocoder\n",
                         ggml_backend_name(backend));
            return voc_hg2_model_init_from_gguf(gguf_path_in, "cpu", num_threads_in);
        }
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    galloc                          = ggml_gallocr_new(buft);
    if (!galloc) {
        LOG_ERROR( "voc_hg2_model_init_from_gguf: failed to create gallocr\n");
        voc_hg2_model_free();
        return false;
    }

    // 释放模型资源
    return true;
}
bool voc_hg2_model::voc_hg2_model_init_from_weights(std::shared_ptr<hifigan2::hg2_gguf_model_loader> shared_weights,
                                                    const std::string &                              device,
                                                    int32_t                                          num_threads_in) {
    voc_hg2_model_free();
    if (!shared_weights) {
        return false;
    }
    num_threads = num_threads_in > 0 ? num_threads_in : 1;
    backend = omni_init_t2w_backend(device);
    if (!backend) {
        LOG_ERROR( "voc_hg2_model_init_from_weights: failed to init backend\n");
        return false;
    }
    if (!hg_backend_is_device(backend) && num_threads > 1) {
        ggml_backend_cpu_set_n_threads(backend, num_threads);
    }
    // hg2_model is per session (graph scratch constants live on it); the weight
    // tensors are borrowed from the shared loader, no second upload.
    hg2 = std::make_shared<hifigan2::hg2_model>();
    if (!hg2->hg_model_bind_from_loader(*shared_weights)) {
        LOG_ERROR( "voc_hg2_model_init_from_weights: failed to bind weights\n");
        voc_hg2_model_free();
        return false;
    }
    weights_owner = shared_weights;

    // Preflight the representative forward graph against the selected
    // accelerator (direct graph_compute has no scheduler CPU fallback).
    if (device != "cpu" && hg_backend_is_device(backend)) {
        ggml_init_params probe_params{};
        probe_params.mem_size   = 64ull * 1024ull * 1024ull;
        probe_params.mem_buffer = nullptr;
        probe_params.no_alloc   = true;
        ggml_context * probe_ctx = ggml_init(probe_params);
        bool ops_ok = false;
        if (probe_ctx) {
            ggml_tensor * speech_upload = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_F32, 4, 80, 1);
            ggml_tensor * speech_feat   = ggml_cont(probe_ctx, ggml_permute(probe_ctx, speech_upload, 1, 0, 2, 3));
            ggml_tensor * cache_source  = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_F32, 480, 1, 1);
            ggml_tensor * wave_t_b      = nullptr;
            ggml_tensor * source_t1_b   = nullptr;
            ggml_cgraph * probe_gf      = ggml_new_graph_custom(probe_ctx, GGML_DEFAULT_GRAPH_SIZE * 64, false);
            voc_hg2_runner probe_runner;
            probe_runner.model = this;
            if (probe_runner.voc_hg2_runner_build_graph(
                    probe_ctx, probe_gf, speech_feat, cache_source, &wave_t_b, &source_t1_b)) {
                ops_ok = omni_graph_device_supports_all_ops(
                    ggml_backend_get_device(backend), probe_gf, "voc_hg2_model");
            }
            ggml_free(probe_ctx);
        }
        if (!ops_ok) {
            std::fprintf(stderr, "voc_hg2_model_init_from_weights: device %s lacks required vocoder ops\n",
                         ggml_backend_name(backend));
            voc_hg2_model_free();
            return false;
        }
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    galloc                          = ggml_gallocr_new(buft);
    if (!galloc) {
        LOG_ERROR( "voc_hg2_model_init_from_weights: failed to create gallocr\n");
        voc_hg2_model_free();
        return false;
    }
    return true;
}
void voc_hg2_model::voc_hg2_model_free() {
    weights_owner.reset();
    hg2.reset();
    if (galloc) {
        ggml_gallocr_free(galloc);
        galloc = nullptr;
    }
    if (backend) {
        ggml_backend_free(backend);
        backend = nullptr;
    }
    gguf_path.clear();
    num_threads = 1;
}
bool voc_hg2_runner::voc_hg2_runner_build_graph(ggml_context * ctx,
                                                ggml_cgraph *  gf,
                                                ggml_tensor *  speech_feat_c80_t_b,
                                                ggml_tensor *  cache_source_t1_b,
                                                ggml_tensor ** out_wave_t_b,
                                                ggml_tensor ** out_source_t1_b) const {
    if (!model || !model->hg2 || !ctx || !gf || !speech_feat_c80_t_b || !cache_source_t1_b || !out_wave_t_b ||
        !out_source_t1_b) {
        return false;
    }
    model->hg2->gen.dsp.hg_stft16_params_init(ctx);
    model->hg2->gen.source_nsf.sine_gen.sine_amp         = 0.1f;
    model->hg2->gen.source_nsf.sine_gen.noise_std        = 0.003f;
    model->hg2->gen.source_nsf.sine_gen.voiced_threshold = 10.0f;
    model->hg2->gen.source_nsf.sine_gen.flag_for_pulse   = false;
    model->hg2->gen.source_nsf.sine_gen.hg_sine_gen2_init(ctx, 8);
    ggml_tensor * wave_t_b    = nullptr;
    ggml_tensor * source_t1_b = nullptr;
    if (!model->hg2->gen.build_graph_forward(ctx, speech_feat_c80_t_b, cache_source_t1_b, &wave_t_b, &source_t1_b)) {
        return false;
    }
    wave_t_b    = ggml_cont(ctx, wave_t_b);
    source_t1_b = ggml_cont(ctx, source_t1_b);
    ggml_build_forward_expand(gf, wave_t_b);
    ggml_build_forward_expand(gf, source_t1_b);
    *out_wave_t_b    = wave_t_b;
    *out_source_t1_b = source_t1_b;
    return true;
}
bool voc_hg2_runner::voc_hg2_runner_eval(const std::vector<float> & speech_feat_bct,
                                         int64_t                    T_mel,
                                         std::vector<float> &       out_wave_bt,
                                         int64_t &                  out_T_audio) const {
    std::vector<float> out_source_dummy;
    int64_t            out_T_source_dummy = 0;
    std::vector<float> empty_cache;
    return voc_hg2_runner_eval_stream(speech_feat_bct, T_mel, empty_cache, 0, out_wave_bt, out_T_audio,
                                      out_source_dummy, out_T_source_dummy);
}
bool voc_hg2_runner::voc_hg2_runner_eval_stream(const std::vector<float> & speech_feat_bct,
                                                int64_t                    T_mel,
                                                const std::vector<float> & cache_source_bt1,
                                                int64_t                    Tc,
                                                std::vector<float> &       out_wave_bt,
                                                int64_t &                  out_T_audio,
                                                std::vector<float> &       out_source_bt1,
                                                int64_t &                  out_T_source) const {
    if (!model || !model->hg2 || !model->backend || !model->galloc) {
        return false;
    }
    const int64_t B = 1;
    const int64_t C = 80;
    if (T_mel <= 0) {
        return false;
    }
    if (speech_feat_bct.size() != (size_t) (B * C * T_mel)) {
        LOG_ERROR( "voc_hg2_runner_eval_stream: invalid speech_feat_bct size\n");
        return false;
    }
    if (Tc < 0) {
        return false;
    }
    if (!(Tc == 0 && cache_source_bt1.empty()) && (int64_t) cache_source_bt1.size() != Tc * B) {
        LOG_ERROR( "voc_hg2_runner_eval_stream: invalid cache_source_bt1 size\n");
        return false;
    }
    ggml_init_params params{};
    params.mem_size    = 2048ull * 1024ull * 1024ull;
    params.mem_buffer  = nullptr;
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }
    ggml_tensor * speech_upload_tcb   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, T_mel, C, B);
    ggml_tensor * speech_feat_c80_t_b = ggml_cont(ctx, ggml_permute(ctx, speech_upload_tcb, 1, 0, 2, 3));
    ggml_tensor * cache_source_t1_b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Tc, 1, B);
    ggml_tensor * wave_t_b    = nullptr;
    ggml_tensor * source_t1_b = nullptr;
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE * 256, false);
    {
        omni::flow::profile::ScopeTimer _t("voc.build_alloc");
        if (!voc_hg2_runner_build_graph(ctx, gf, speech_feat_c80_t_b, cache_source_t1_b, &wave_t_b, &source_t1_b)) {
            ggml_free(ctx);
            return false;
        }
        if (!ggml_gallocr_alloc_graph(model->galloc, gf)) {
            LOG_ERROR( "voc_hg2_runner_eval_stream: ggml_gallocr_alloc_graph failed\n");
            ggml_free(ctx);
            return false;
        }
    }
    {
        omni::flow::profile::ScopeTimer _t("voc.upload");
        model->hg2->gen.dsp.hg_stft16_params_upload_consts(model->backend);
        model->hg2->gen.source_nsf.sine_gen.hg_sine_gen2_upload_consts(model->backend);
        hg_backend_tensor_set(model->backend, speech_upload_tcb, speech_feat_bct.data(),
                                                 speech_feat_bct.size() * sizeof(float));
        if (Tc > 0) {
            hg_backend_tensor_set(model->backend, cache_source_t1_b, cache_source_bt1.data(),
                                                     cache_source_bt1.size() * sizeof(float));
        }
    }
    if (omni::flow::profile::print_graph_enabled()) {
        static std::atomic<bool> printed{ false };
        bool                     expected = false;
        if (printed.compare_exchange_strong(expected, true)) {
            std::fprintf(stderr, "[profile] ===== vocoder (HiFiGAN2) graph =====\n");
            std::fprintf(stderr, "[profile] n_nodes=%d\n", ggml_graph_n_nodes(gf));
            ggml_graph_print(gf);
        }
    }
    {
        omni::flow::profile::ScopeTimer _t("voc.compute");
        const ggml_status st = ggml_backend_graph_compute(model->backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            LOG_ERROR( "voc_hg2_runner_eval_stream: ggml_backend_graph_compute failed\n");
            ggml_free(ctx);
            return false;
        }
    }
    omni::flow::profile::ScopeTimer _download_timer("voc.download");
    std::vector<float> wave_tb;
    if (!hg_read_tensor_2d_tb_f32(model->backend, wave_t_b, wave_tb)) {
        ggml_free(ctx);
        return false;
    }
    out_T_audio = wave_t_b->ne[0];
    hg_tb_to_bt(wave_tb, out_T_audio, B, out_wave_bt);
    std::vector<float> source_tcb;
    if (!hg_read_tensor_3d_tcb_f32(model->backend, source_t1_b, source_tcb)) {
        ggml_free(ctx);
        return false;
    }
    out_T_source = source_t1_b->ne[0];
    std::vector<float> source_t1b((size_t) out_T_source);
    for (int64_t t = 0; t < out_T_source; ++t) {
        source_t1b[(size_t) t] = source_tcb[(size_t) t];
    }
    hg_t1b_to_bt1(source_t1b, out_T_source, B, out_source_bt1);
    ggml_free(ctx);
    return true;
}
}  // namespace vocoder
}  // namespace omni




namespace omni {
namespace flow {
// 用于将GGUF张量绑定到运行时模块参数
bool bind_flow_extra_weights(const flowExtraModelLoaderGGUF & loader, flowCausalMaskedDiffWithXvec & flow) {
    ggml_tensor * emb_w = loader.get_tensor("input_embedding.weight");
    ggml_tensor * spk_w = loader.get_tensor("spk_embed_affine_layer.weight");
    ggml_tensor * spk_b = loader.get_tensor("spk_embed_affine_layer.bias");
    ggml_tensor * prj_w = loader.get_tensor("encoder_proj.weight");
    ggml_tensor * prj_b = loader.get_tensor("encoder_proj.bias");
    if (!emb_w || !spk_w || !spk_b || !prj_w || !prj_b) {
        LOG_ERROR( "bind_flow_extra_weights: missing required tensors\n");
        LOG_ERROR( "  input_embedding.weight=%p\n", (void *) emb_w);
        LOG_ERROR( "  spk_embed_affine_layer.weight=%p bias=%p\n", (void *) spk_w, (void *) spk_b);
        LOG_ERROR( "  encoder_proj.weight=%p bias=%p\n", (void *) prj_w, (void *) prj_b);
        return false;
    }
    flow.set_parameters(emb_w, spk_w, spk_b, prj_w, prj_b);
    return true;
}
// 用于绑定flow_matching(DiT/CFM)权重
bool bind_flow_matching_weights(flow_matching::fmFlowMatchingModelLoaderGGUF & loader,
                                flow_matching::fmDiT &                         dit) {
    flow_matching::fmTimestepEmbedder * te = dit.timestep_embedder();
    if (!te) {
        LOG_ERROR( "bind_flow_matching_weights: timestep_embedder is null\n");
        return false;
    }
    te->set_parameters(
        loader.get_tensor("estimator.t_embedder.mlp.0.weight"), loader.get_tensor("estimator.t_embedder.mlp.0.bias"),
        loader.get_tensor("estimator.t_embedder.mlp.2.weight"), loader.get_tensor("estimator.t_embedder.mlp.2.bias"));
    dit.set_parameters(loader.get_tensor("estimator.in_proj.weight"), loader.get_tensor("estimator.in_proj.bias"));
    auto & blocks = dit.blocks();
    const int depth = (int) blocks.size();
    const auto * fused_qkv = loader.fused_qkv(depth, dit.hidden_size());
    // 按block索引绑定每层注意力/卷积/MLP参数
    for (int i = 0; i < depth; ++i) {
        flow_matching::fmDiTBlock * blk = blocks[(size_t) i];
        if (!blk) {
            LOG_ERROR( "bind_flow_matching_weights: null block at %d\n", i);
            return false;
        }
        blk->set_parameters(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".adaLN_modulation.1.weight"),
                            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".adaLN_modulation.1.bias"));
        flow_matching::fmMatrixWeight qkv_w{};
        ggml_tensor * qkv_b = nullptr;
        if (fused_qkv) {
            qkv_w = fused_qkv[(size_t) i].projection;
            qkv_b = fused_qkv[(size_t) i].bias;
        }
        blk->set_attention_parameters(
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_q.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_q.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_k.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_k.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_v.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.to_v.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.q_norm.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.q_norm.bias"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.k_norm.weight"),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.k_norm.bias"),
            loader.get_matrix_weight("estimator.blocks." + std::to_string(i) + flow_attention_output),
            loader.get_tensor("estimator.blocks." + std::to_string(i) + ".attn.proj.bias"), qkv_w, qkv_b);
        blk->set_conv_parameters(loader.get_matrix_weight("estimator.blocks." + std::to_string(i) + ".conv.block.1.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.1.bias"),
                                 loader.get_matrix_weight("estimator.blocks." + std::to_string(i) + ".conv.block.6.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.6.bias"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.3.weight"),
                                 loader.get_tensor("estimator.blocks." + std::to_string(i) + ".conv.block.3.bias"));
        blk->set_mlp_parameters(loader.get_matrix_weight("estimator.blocks." + std::to_string(i) + ".mlp.fc1.weight"),
                                loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc1.bias"),
                                loader.get_matrix_weight("estimator.blocks." + std::to_string(i) + ".mlp.fc2.weight"),
                                loader.get_tensor("estimator.blocks." + std::to_string(i) + ".mlp.fc2.bias"));
    }
    flow_matching::fmFinalLayer * fl = dit.final_layer();
    if (!fl) {
        LOG_ERROR( "bind_flow_matching_weights: final_layer is null\n");
        return false;
    }
    fl->set_parameters(loader.get_tensor("estimator.final_layer.adaLN_modulation.1.weight"),
                       loader.get_tensor("estimator.final_layer.adaLN_modulation.1.bias"), nullptr, nullptr,
                       loader.get_tensor("estimator.final_layer.linear.weight"),
                       loader.get_tensor("estimator.final_layer.linear.bias"));
    return true;
}
// 用于绑定upsample_encoder_v2权重
bool bind_upsample_encoder_weights(const upsample_encoder_v2::ueUpsampleEncoderModelLoaderGGUF & loader,
                                   upsample_encoder_v2::ueUpsampleConformerEncoderV2 &           encoder) {
    using namespace upsample_encoder_v2;
    {
        std::shared_ptr<ueLinearNoSubsampling> e = encoder.embed();
        if (!e) {
            LOG_ERROR( "bind_upsample_encoder_weights: embed is null\n");
            return false;
        }
        e->set_parameters(loader.get_tensor("embed.out.0.weight"), loader.get_tensor("embed.out.0.bias"),
                          loader.get_tensor("embed.out.1.weight"), loader.get_tensor("embed.out.1.bias"));
    }
    {
        std::shared_ptr<uePreLookaheadLayer> pl = encoder.pre_lookahead_layer();
        if (!pl) {
            LOG_ERROR( "bind_upsample_encoder_weights: pre_lookahead_layer is null\n");
            return false;
        }
        pl->set_parameters(
            loader.get_tensor("pre_lookahead_layer.conv1.weight"), loader.get_tensor("pre_lookahead_layer.conv1.bias"),
            loader.get_tensor("pre_lookahead_layer.conv2.weight"), loader.get_tensor("pre_lookahead_layer.conv2.bias"));
    }
    {
        auto & layers = encoder.encoders();
        // encoder主干层参数绑定
        for (int32_t i = 0; i < (int32_t) layers.size(); ++i) {
            std::shared_ptr<ueConformerEncoderLayer> & layer = layers[(size_t) i];
            if (!layer) {
                LOG_ERROR( "bind_upsample_encoder_weights: null encoder layer %d\n", (int) i);
                return false;
            }
            std::shared_ptr<ueRelPositionMultiHeadedAttention> att = layer->self_attn();
            std::shared_ptr<uePositionwiseFeedForward>         ffn = layer->feed_forward();
            if (!att || !ffn) {
                LOG_ERROR( "bind_upsample_encoder_weights: null submodule in encoders.%d\n", (int) i);
                return false;
            }
            layer->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".norm_ff.weight"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_ff.bias"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_mha.weight"),
                                  loader.get_tensor("encoders." + std::to_string(i) + ".norm_mha.bias"));
            att->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_q.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_q.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_k.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_k.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_v.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_v.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_out.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_out.bias"));
            att->set_relpos_parameters(
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.linear_pos.weight"),
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.pos_bias_u"),
                loader.get_tensor("encoders." + std::to_string(i) + ".self_attn.pos_bias_v"));
            ffn->set_parameters(loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_1.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_1.bias"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_2.weight"),
                                loader.get_tensor("encoders." + std::to_string(i) + ".feed_forward.w_2.bias"));
        }
    }
    {
        std::shared_ptr<ueUpsample1D> up = encoder.up_layer();
        if (!up) {
            LOG_ERROR( "bind_upsample_encoder_weights: up_layer is null\n");
            return false;
        }
        up->set_parameters(loader.get_tensor("up_layer.conv.weight"), loader.get_tensor("up_layer.conv.bias"));
    }
    {
        std::shared_ptr<ueLinearNoSubsampling> ue = encoder.up_embed();
        if (!ue) {
            LOG_ERROR( "bind_upsample_encoder_weights: up_embed is null\n");
            return false;
        }
        ue->set_parameters(loader.get_tensor("up_embed.out.0.weight"), loader.get_tensor("up_embed.out.0.bias"),
                           loader.get_tensor("up_embed.out.1.weight"), loader.get_tensor("up_embed.out.1.bias"));
    }
    {
        auto & layers = encoder.up_encoders();
        // up_encoder层参数绑定
        for (int32_t i = 0; i < (int32_t) layers.size(); ++i) {
            std::shared_ptr<ueConformerEncoderLayer> & layer = layers[(size_t) i];
            if (!layer) {
                LOG_ERROR( "bind_upsample_encoder_weights: null up_encoder layer %d\n", (int) i);
                return false;
            }
            std::shared_ptr<ueRelPositionMultiHeadedAttention> att = layer->self_attn();
            std::shared_ptr<uePositionwiseFeedForward>         ffn = layer->feed_forward();
            if (!att || !ffn) {
                LOG_ERROR( "bind_upsample_encoder_weights: null submodule in up_encoders.%d\n", (int) i);
                return false;
            }
            layer->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_ff.weight"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_ff.bias"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_mha.weight"),
                                  loader.get_tensor("up_encoders." + std::to_string(i) + ".norm_mha.bias"));
            att->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_q.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_q.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_k.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_k.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_v.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_v.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_out.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_out.bias"));
            att->set_relpos_parameters(
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.linear_pos.weight"),
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.pos_bias_u"),
                loader.get_tensor("up_encoders." + std::to_string(i) + ".self_attn.pos_bias_v"));
            ffn->set_parameters(loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_1.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_1.bias"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_2.weight"),
                                loader.get_tensor("up_encoders." + std::to_string(i) + ".feed_forward.w_2.bias"));
        }
    }
    encoder.set_after_norm_parameters(loader.get_tensor("after_norm.weight"), loader.get_tensor("after_norm.bias"));
    return true;
}
}  // namespace flow
}  // namespace omni
namespace omni {
namespace flow {
namespace {
static void flow_extra_gguf_free_gguf_context(gguf_context * ctx) {
    if (ctx) {
        gguf_free(ctx);
    }
}
static void flow_extra_gguf_free_ggml_context(ggml_context * ctx) {
    if (ctx) {
        ggml_free(ctx);
    }
}
static void flow_extra_gguf_free_backend_buffer(ggml_backend_buffer_t buf) {
    if (buf) {
        ggml_backend_buffer_free(buf);
    }
}
}  // namespace
flowExtraModelLoaderGGUF::flowExtraModelLoaderGGUF() = default;
flowExtraModelLoaderGGUF::~flowExtraModelLoaderGGUF() {
    reset();
}
void flowExtraModelLoaderGGUF::reset() {
    tensors_.clear();
    flow_extra_gguf_free_backend_buffer(buf_weights_);
    buf_weights_ = nullptr;
    flow_extra_gguf_free_ggml_context(ctx_data_);
    ctx_data_ = nullptr;
    flow_extra_gguf_free_ggml_context(ctx_meta_);
    ctx_meta_ = nullptr;
    flow_extra_gguf_free_gguf_context(ctx_gguf_);
    ctx_gguf_ = nullptr;
    backend_ = nullptr;
    path_.clear();
}
bool flowExtraModelLoaderGGUF::load_from_file(const std::string & gguf_path, ggml_backend_t backend) {
    reset();
    if (!backend) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: backend is null\n");
        return false;
    }
    backend_ = backend;
    path_    = gguf_path;
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;
    ctx_gguf_ = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf_) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: failed to open gguf: %s\n", gguf_path.c_str());
        return false;
    }
    ctx_meta_ = meta;
    if (!ctx_meta_) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: gguf meta ctx is null: %s\n", gguf_path.c_str());
        return false;
    }
    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf_);
    if (n_tensors <= 0) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: no tensors in gguf: %s\n", gguf_path.c_str());
        return false;
    }
    std::unordered_map<std::string, size_t> offsets;
    offsets.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        const size_t off = gguf_get_data_offset(ctx_gguf_) + gguf_get_tensor_offset(ctx_gguf_, i);
        offsets.emplace(std::string(name), off);
    }
    ggml_init_params data_params{};
    data_params.mem_size   = (size_t) (n_tensors + 1) * ggml_tensor_overhead();
    data_params.mem_buffer = nullptr;
    data_params.no_alloc   = true;
    ctx_data_              = ggml_init(data_params);
    if (!ctx_data_) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: failed to init ctx_data\n");
        return false;
    }
    tensors_.reserve((size_t) n_tensors);
    std::vector<ggml_tensor *> to_load;
    to_load.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf_, i);
        if (!name) {
            continue;
        }
        ggml_tensor * meta_tensor = ggml_get_tensor(ctx_meta_, name);
        if (!meta_tensor) {
            LOG_ERROR( "flowExtraModelLoaderGGUF: missing meta tensor: %s\n", name);
            return false;
        }
        ggml_tensor * data_tensor = ggml_dup_tensor(ctx_data_, meta_tensor);
        ggml_set_name(data_tensor, name);
        tensors_.emplace(std::string(name), data_tensor);
        to_load.push_back(data_tensor);
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
    buf_weights_                    = ggml_backend_alloc_ctx_tensors_from_buft(ctx_data_, buft);
    if (!buf_weights_) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: backend weight alloc failed\n");
        return false;
    }
    ggml_backend_buffer_set_usage(buf_weights_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        LOG_ERROR( "flowExtraModelLoaderGGUF: failed to open file stream: %s\n", gguf_path.c_str());
        return false;
    }
    std::vector<uint8_t> staging;
    for (ggml_tensor * t : to_load) {
        if (!t || !t->name) {
            continue;
        }
        const auto it = offsets.find(std::string(t->name));
        if (it == offsets.end()) {
            LOG_ERROR( "flowExtraModelLoaderGGUF: missing offset for tensor: %s\n", t->name);
            return false;
        }
        const size_t off = it->second;
        fin.seekg((std::streamoff) off, std::ios::beg);
        if (!fin) {
            LOG_ERROR( "flowExtraModelLoaderGGUF: seek failed for tensor: %s\n", t->name);
            return false;
        }
        const size_t nbytes = ggml_nbytes(t);
        if (ggml_backend_buft_is_host(buft)) {
            fin.read(reinterpret_cast<char *>(t->data), (std::streamsize) nbytes);
        } else {
            staging.resize(nbytes);
            fin.read(reinterpret_cast<char *>(staging.data()), (std::streamsize) nbytes);
            ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
        }
        if (!fin) {
            LOG_ERROR( "flowExtraModelLoaderGGUF: read failed for tensor: %s\n", t->name);
            return false;
        }
    }
    return true;
}
ggml_tensor * flowExtraModelLoaderGGUF::get_tensor(const std::string & name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        return nullptr;
    }
    return it->second;
}
}  // namespace flow
}  // namespace omni
namespace omni {
namespace flow {
flowGGUFModelLoader::flowGGUFModelLoader() = default;
flowGGUFModelLoader::~flowGGUFModelLoader() {
    reset();
}
void flowGGUFModelLoader::reset() {
    encoder_weights_.reset();
    flow_matching_.reset();
    flow_extra_.reset();
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
    backend_name_.clear();
    path_.clear();
    buffer_bytes_ = 0;
    encoder_pre_lookahead_len_ = 3;
}
bool flowGGUFModelLoader::init_backend(const std::string & device) {
    if (backend_) {
        return true;
    }
    backend_ = omni_init_t2w_backend(device, &backend_name_);
    std::fprintf(stderr, "flowGGUFModelLoader: init_backend device=%s, backend=%s\n",
            device.c_str(), backend_ ? backend_name_.c_str() : "null");
    if (!backend_) {
        LOG_ERROR( "flowGGUFModelLoader: failed to init backend\n");
        return false;
    }
    return true;
}
bool flowGGUFModelLoader::make_session_models(
    std::shared_ptr<upsample_encoder_v2::ueUpsampleConformerEncoderV2> & encoder_out,
    std::shared_ptr<flow_matching::fmDiT> &                            estimator_out,
    std::shared_ptr<flow_matching::fmCausalConditionalCFM> &           decoder_out,
    std::shared_ptr<flowCausalMaskedDiffWithXvec> &                    flow_out) {
    if (!flow_extra_ || !flow_matching_ || !encoder_weights_) {
        return false;
    }
    auto encoder_model = std::make_shared<upsample_encoder_v2::ueUpsampleConformerEncoderV2>(
        512, 512, encoder_pre_lookahead_len_, 6, 4, 2, 2.0f, 8, true, 2048, 0.0f, 0.0f, 0.0f, true);
    auto estimator = std::make_shared<flow_matching::fmDiT>(320, 80, 4.0f, 16, 8, 64, 512);
    auto decoder   = std::make_shared<flow_matching::fmCausalConditionalCFM>(estimator, 0.7f);
    auto flow      = std::make_shared<flowCausalMaskedDiffWithXvec>(512, 80, 192, 6561, encoder_model, decoder);
    if (!bind_upsample_encoder_weights(*encoder_weights_, *encoder_model)) {
        LOG_ERROR( "flowGGUFModelLoader: bind_upsample_encoder_weights failed\n");
        return false;
    }
    if (!bind_flow_matching_weights(*flow_matching_, *estimator)) {
        LOG_ERROR( "flowGGUFModelLoader: bind_flow_matching_weights failed\n");
        return false;
    }
    if (!bind_flow_extra_weights(*flow_extra_, *flow)) {
        LOG_ERROR( "flowGGUFModelLoader: bind_flow_extra_weights failed\n");
        return false;
    }
    decoder->reset_stream_state();
    encoder_out = std::move(encoder_model);
    estimator_out = std::move(estimator);
    decoder_out   = std::move(decoder);
    flow_out      = std::move(flow);
    return true;
}
bool flowGGUFModelLoader::load_from_gguf(const std::string & encoder_gguf_path,
                                         const std::string & flow_matching_gguf_path,
                                         const std::string & flow_extra_gguf_path,
                                         const std::string & device) {
    reset();
    if (!init_backend(device)) {
        return false;
    }
    encoder_weights_ = std::make_unique<upsample_encoder_v2::ueUpsampleEncoderModelLoaderGGUF>();
    if (!encoder_weights_->load_from_file(encoder_gguf_path, backend_)) {
        LOG_ERROR( "flowGGUFModelLoader: failed to load encoder gguf: %s\n", encoder_gguf_path.c_str());
        reset();
        return false;
    }
    flow_matching_ = std::make_unique<flow_matching::fmFlowMatchingModelLoaderGGUF>();
    if (!flow_matching_->load_from_file(flow_matching_gguf_path, backend_)) {
        LOG_ERROR( "flowGGUFModelLoader: failed to load flow_matching gguf: %s\n",
                     flow_matching_gguf_path.c_str());
        reset();
        return false;
    }
    flow_extra_ = std::make_unique<flowExtraModelLoaderGGUF>();
    if (!flow_extra_->load_from_file(flow_extra_gguf_path, backend_)) {
        LOG_ERROR( "flowGGUFModelLoader: failed to load flow_extra gguf: %s\n", flow_extra_gguf_path.c_str());
        reset();
        return false;
    }
    encoder_pre_lookahead_len_ = 3;
    if (ggml_tensor * pl_w = encoder_weights_->get_tensor("pre_lookahead_layer.conv1.weight")) {
        const int64_t K = pl_w->ne[0];
        if (K >= 1) {
            encoder_pre_lookahead_len_ = (int32_t) (K - 1);
        }
    }
    path_ = flow_extra_gguf_path;
    // Fused QKV is prepared inside fmFlowMatchingModelLoaderGGUF::load_from_file;
    // every session binds the same tensors.
    buffer_bytes_ = 0;
    if (encoder_weights_->weights_buffer()) {
        buffer_bytes_ += ggml_backend_buffer_get_size(encoder_weights_->weights_buffer());
    }
    if (flow_matching_->weights_buffer()) {
        buffer_bytes_ += ggml_backend_buffer_get_size(flow_matching_->weights_buffer());
    }
    if (flow_extra_->weights_buffer()) {
        buffer_bytes_ += ggml_backend_buffer_get_size(flow_extra_->weights_buffer());
    }
    return true;
}
}  // namespace flow
}  // namespace omni


namespace omni {
namespace flow {
namespace {
// 用于统一后端张量写入策略(CPU/GPU)
// Attach the CoreML DiT to a session's decoder when configured by the env.
static void runner_attach_dit_coreml(flow_matching::fmCausalConditionalCFM & decoder) {
    if (const char * dit_mlmodelc = std::getenv("OMNI_T2W_DIT_COREML"); dit_mlmodelc && *dit_mlmodelc) {
        const char * enable = std::getenv("OMNI_T2W_DIT_ENABLE");
        if (enable && *enable && *enable != '0') {
            if (!decoder.attach_dit_coreml(dit_mlmodelc)) {
                LOG_ERROR("flowGGUFModelRunner: DiT CoreML attach failed, using ggml\n");
            }
        } else {
            fprintf(stderr, "[t2w] DiT CoreML configured but disabled (set OMNI_T2W_DIT_ENABLE=1)\n");
        }
    }
}
bool runner_backend_is_device(ggml_backend_t backend) {
    if (!backend) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    return !ggml_backend_buft_is_host(buft);
}
void backend_tensor_set(ggml_backend_t backend,
                                      ggml_tensor *  tensor,
                                      const void *   data,
                                      size_t         size_bytes) {
    if (!backend || !tensor || !data || size_bytes == 0) {
        return;
    }
    ggml_backend_tensor_set(tensor, data, 0, size_bytes);
}
bool runner_read_tensor_bytes(ggml_backend_t backend, ggml_tensor * t, std::vector<uint8_t> & out) {
    out.clear();
    if (!backend || !t) {
        return false;
    }
    const size_t n = ggml_nbytes(t);
    out.resize(n);
    ggml_backend_tensor_get(t, out.data(), 0, n);
    return true;
}
void runner_bc_to_cb(const float * bc, int64_t B, int64_t C, std::vector<float> & cb_out) {
    cb_out.resize((size_t) B * (size_t) C);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            cb_out[(size_t) c + (size_t) C * (size_t) b] = bc[(size_t) b * (size_t) C + (size_t) c];
        }
    }
}
void runner_bt_to_tb(const int32_t * bt, int64_t B, int64_t T, std::vector<int32_t> & tb_out) {
    tb_out.resize((size_t) B * (size_t) T);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            tb_out[(size_t) t + (size_t) T * (size_t) b] = bt[(size_t) b * (size_t) T + (size_t) t];
        }
    }
}
void runner_btc_to_ctb(const float * btc, int64_t B, int64_t T, int64_t C, std::vector<float> & ctb_out) {
    ctb_out.resize((size_t) B * (size_t) T * (size_t) C);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t c = 0; c < C; ++c) {
                const size_t idx_btc = (size_t) b * (size_t) T * (size_t) C + (size_t) t * (size_t) C + (size_t) c;
                const size_t idx_ctb = (size_t) c + (size_t) C * ((size_t) t + (size_t) T * (size_t) b);
                ctb_out[idx_ctb]     = btc[idx_btc];
            }
        }
    }
}
void runner_ctb_to_bct(const std::vector<float> & ctb, int64_t C, int64_t T, int64_t B, std::vector<float> & bct_out) {
    bct_out.resize((size_t) B * (size_t) C * (size_t) T);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t t = 0; t < T; ++t) {
                const size_t idx_ctb = (size_t) c + (size_t) C * ((size_t) t + (size_t) T * (size_t) b);
                const size_t idx_bct = (size_t) b * (size_t) C * (size_t) T + (size_t) c * (size_t) T + (size_t) t;
                bct_out[idx_bct]     = ctb[idx_ctb];
            }
        }
    }
}
void runner_fill_noise_ctb(std::mt19937 &       gen,
                    std::vector<float> & noise_ctb,
                    int64_t              C,
                    int64_t              T,
                    int64_t              B,
                    float                temperature,
                    int64_t              offset_ct) {
    noise_ctb.resize((size_t) C * (size_t) T * (size_t) B);
    const int64_t total = C * T * B;
    // 🔧 使用真随机数替代周期性伪噪声，避免音频伪影；gen 由调用方（会话）持有
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int64_t i = 0; i < total; ++i) {
        noise_ctb[(size_t) i] = temperature * dist(gen);
    }
}
void runner_fill_timestep_1d(std::vector<float> & t_host, int64_t B_total, float t_value) {
    t_host.resize((size_t) B_total);
    for (int64_t i = 0; i < B_total; ++i) {
        t_host[(size_t) i] = t_value;
    }
}
// 用于填充encoder流式位置编码
void runner_feed_enc_stream_pos(ggml_backend_t                                                             backend,
                                    ggml_context *                                                             ctx,
                                    const std::shared_ptr<upsample_encoder_v2::ueUpsampleConformerEncoderV2> & enc) {
    if (!backend || !ctx || !enc) {
        return;
    }
    std::shared_ptr<upsample_encoder_v2::ueLinearNoSubsampling> embed = enc->embed();
    if (!embed || !embed->pos_enc()) {
        return;
    }
    std::shared_ptr<upsample_encoder_v2::ueEspnetRelPositionalEncoding> pe = embed->pos_enc();
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        const char * name = t->name;
        if (!name) {
            continue;
        }
        if (std::strcmp(name, "ue_uce_pos_stream1") != 0 && std::strcmp(name, "ue_uce_pos_stream2") != 0) {
            continue;
        }
        const int32_t      size = (int32_t) ((t->ne[1] + 1) / 2);
        std::vector<float> host;
        pe->position_encoding_host(size, host);
        backend_tensor_set(backend, t, host.data(), host.size() * sizeof(float));
    }
}
// 用于填充CFM噪声与时间步输入
void runner_feed_cfm_noise_ts(ggml_backend_t backend,
                                  ggml_context * ctx,
                                  std::mt19937 & gen,
                                  int            call_id,
                                  int            n_timesteps,
                                  float          temperature,
                                  int64_t        last_att_len,
                                  int64_t        C,
                                  int64_t        T,
                                  int64_t        B) {
    if (!backend || !ctx) {
        return;
    }
    (void) T;
    const int64_t offset_ct = last_att_len * C * B;
    {
        char noise_name[64];
        std::snprintf(noise_name, sizeof(noise_name), "fm_cfm_noise_chunk%d", call_id);
        if (ggml_tensor * t_noise = ggml_get_tensor(ctx, noise_name)) {
            std::vector<float> noise_ctb;
            runner_fill_noise_ctb(gen, noise_ctb, t_noise->ne[0], t_noise->ne[1], t_noise->ne[2], temperature, offset_ct);
            backend_tensor_set(backend, t_noise, noise_ctb.data(), noise_ctb.size() * sizeof(float));
        }
    }
    {
        const auto t_span = flow_cosine_timesteps(n_timesteps);
        const int64_t B_total = 2 * B;
        for (int step = 0; step < n_timesteps; ++step) {
            char name_buf[80];
            std::snprintf(name_buf, sizeof(name_buf), "fm_cfm_t_in_chunk%d_step%d", call_id, step);
            if (ggml_tensor * tt = ggml_get_tensor(ctx, name_buf)) {
                std::vector<float> t_host;
                runner_fill_timestep_1d(t_host, B_total, t_span[(size_t) step]);
                backend_tensor_set(backend, tt, t_host.data(), t_host.size() * sizeof(float));
            }
        }
    }
}
int64_t runner_n_elements_approx(const ggml_tensor * t) {
    if (!t) {
        return 0;
    }
    const int nd = ggml_n_dims(t);
    int64_t   n  = t->ne[0];
    if (nd > 1) {
        n *= t->ne[1];
    }
    if (nd > 2) {
        n *= t->ne[2];
    }
    if (nd > 3) {
        n *= t->ne[3];
    }
    return n;
}
ggml_tensor * runner_slice_time_dim1_4d(ggml_context * ctx, ggml_tensor * x, int64_t t0, int64_t tlen) {
    const size_t  off = x->nb[1] * (size_t) t0;
    ggml_tensor * v   = ggml_view_4d(ctx, x, x->ne[0], tlen, x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], off);
    return ggml_cont(ctx, v);
}
}  // namespace
// 用于上下文/计算图与流式缓存张量
// 提前定义 streamSessionEncOnly，让 reset()/reset_stream() 能引用其 clear()。
// 实现细节（build graph / 字段语义）在 inference_chunk_encoder_only 处一并说明。
struct flowGGUFModelRunner::streamSessionEncOnly {
    ggml_context *  ctx     = nullptr;
    ggml_gallocr_t  galloc  = nullptr;
    int64_t         B               = 0;
    int64_t         T_chunk_token   = 0;
    ggml_tensor *   spk_cb              = nullptr;
    ggml_tensor *   chunk_token_ids_tb  = nullptr;
    ggml_tensor *   conf_cnn_cache      = nullptr;
    ggml_tensor *   conf_att_cache      = nullptr;
    ggml_tensor *   out_mu_ctb_nonlast  = nullptr;
    ggml_tensor *   out_mu_ctb_last     = nullptr;
    ggml_tensor *   out_spk_proj_cb     = nullptr;
    ggml_cgraph *   gf_nonlast = nullptr;
    ggml_cgraph *   gf_last    = nullptr;
    void clear() {
        if (galloc) { ggml_gallocr_free(galloc); galloc = nullptr; }
        if (ctx)    { ggml_free(ctx);    ctx    = nullptr; }
        *this = streamSessionEncOnly();
    }
};
struct flowGGUFModelRunner::streamSession {
    ggml_context *        ctx = nullptr;
    ggml_gallocr_t        galloc = nullptr;
    int64_t B              = 0;
    int64_t T_prompt_token = 0;
    int64_t T_prompt_mel   = 0;
    int64_t T_chunk_token  = 0;
    int   n_timesteps = 0;
    float temperature = 1.0f;
    ggml_tensor * prompt_token_ids_tb = nullptr;
    ggml_tensor * prompt_mel_ctb      = nullptr;
    ggml_tensor * spk_cb              = nullptr;
    ggml_tensor * chunk_token_ids_tb  = nullptr;
    ggml_tensor * conf_cnn_cache = nullptr;
    ggml_tensor * conf_att_cache = nullptr;
    ggml_tensor * est_cnn_cache  = nullptr;
    ggml_tensor * est_att_cache  = nullptr;
    ggml_tensor * out_feat_nonlast_ctb = nullptr;
    ggml_tensor * out_feat_last_ctb    = nullptr;
    ggml_cgraph * gf_setup   = nullptr;
    ggml_cgraph * gf_nonlast = nullptr;
    ggml_cgraph * gf_last    = nullptr;
    int call_id_setup   = -1;
    int call_id_nonlast = -1;
    int call_id_last    = -1;
    void clear() {
        if (galloc) {
            ggml_gallocr_free(galloc);
            galloc = nullptr;
        }
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        *this = streamSession();
    }
};
namespace {
ggml_tensor * o5_cache_view(ggml_context * ctx, ggml_tensor * tensor, int64_t frames, size_t offset = 0) {
    return ggml_view_4d(ctx, tensor, tensor->ne[0], frames, tensor->ne[2], tensor->ne[3], tensor->nb[1], tensor->nb[2],
                        tensor->nb[3], offset);
}

ggml_tensor * o5_trim_conformer_cache(ggml_context * ctx, ggml_tensor * att, int64_t prompt) {
    if (att->ne[1] <= prompt + kO5ConformerHistoryFrames) {
        return att;
    }
    const int64_t frames = att->ne[1];
    const int64_t token_layers = 6;
    auto * token =
        ggml_view_4d(ctx, att, att->ne[0], frames / 2, att->ne[2], token_layers, att->nb[1], att->nb[2], att->nb[3], 0);
    token = ggml_concat(ctx, runner_slice_time_dim1_4d(ctx, token, 0, prompt / 2),
                        runner_slice_time_dim1_4d(ctx, token, frames / 2 - kO5ConformerHistoryFrames / 2,
                                                  kO5ConformerHistoryFrames / 2),
                        1);
    token = ggml_concat(ctx, token, token, 1);
    auto * mel = ggml_view_4d(ctx, att, att->ne[0], frames, att->ne[2], 4, att->nb[1], att->nb[2], att->nb[3],
                              token_layers * att->nb[3]);
    mel = ggml_concat(
        ctx, runner_slice_time_dim1_4d(ctx, mel, 0, prompt),
        runner_slice_time_dim1_4d(ctx, mel, frames - kO5ConformerHistoryFrames, kO5ConformerHistoryFrames), 1);
    return ggml_concat(ctx, token, mel, 3);
}

// Snapshots use [batch, step*layer, head] planes. The optional CoreML
// layout stores [step*layer, batch, head] to wrap each layer without packing.
static int64_t o5_plane(int64_t i, int64_t planes_per_batch, bool paired) {
    if (!paired) return i;
    constexpr int heads = 8;
    const int64_t inner = i % planes_per_batch;
    return (inner / heads * 2 + i / planes_per_batch) * heads + inner % heads;
}

bool o5_copy_cache_to_device(ggml_tensor * dst, const std::vector<uint8_t> & bytes, int64_t frames,
                             size_t offset = 0, int64_t resident_frames = 0, bool paired = false) {
    if (frames <= 0 || frames > dst->ne[1]) {
        return false;
    }
    const size_t row = static_cast<size_t>(dst->ne[0] * frames) * sizeof(float);
    if (bytes.size() != row * dst->ne[2] * dst->ne[3]) {
        return false;
    }
    if (resident_frames == frames) { return true; }
    size_t resident = size_t(resident_frames) * dst->nb[1];
    const size_t pitch = dst->nb[2];

    auto pack = [&](uint8_t * plane, int64_t i) {
        uint8_t * out = plane + offset;
        std::memcpy(out, bytes.data() + i * row, row - resident);
        if (resident == 0) {
            std::memset(plane, 0, offset);
            std::memset(out + row, 0, pitch - offset - row);
        }
    };

    // Pack into the allocation itself on unified memory. Device-only buffers
    // still upload one plane at a time: the old implementation staged the whole
    // tensor on the host (est_att ≈ 1.1 GiB), which was the biggest transient
    // spike during init on a 16 GB machine.
    if (ggml_backend_buffer_is_host_addressable(dst->buffer)) {
        auto * target = static_cast<uint8_t *>(dst->data);
        for (int64_t i = 0; i < dst->ne[2] * dst->ne[3]; ++i) {
            pack(target + o5_plane(i, dst->ne[2], paired) * pitch, i);
        }
        return true;
    }
    std::vector<uint8_t> plane_buf(pitch);
    for (int64_t i = 0; i < dst->ne[2] * dst->ne[3]; ++i) {
        pack(plane_buf.data(), i);
        ggml_backend_tensor_set(dst, plane_buf.data(), o5_plane(i, dst->ne[2], paired) * pitch, pitch);
    }
    return true;
}

void o5_read_cache(ggml_tensor * src, int64_t frames, std::vector<uint8_t> & bytes, std::vector<int64_t> & ne,
                   size_t offset = 0, bool paired = false) {
    const size_t row = static_cast<size_t>(src->ne[0] * frames) * sizeof(float);
    std::vector<uint8_t> padded(ggml_nbytes(src));
    ggml_backend_tensor_get(src, padded.data(), 0, padded.size());
    bytes.resize(row * src->ne[2] * src->ne[3]);
    for (int64_t i = 0; i < src->ne[2] * src->ne[3]; ++i) {
        std::memcpy(bytes.data() + i * row, padded.data() + o5_plane(i, src->ne[2], paired) * src->nb[2] + offset, row);
    }
    ne = {src->ne[0], frames, src->ne[2], src->ne[3]};
}

std::string o5_time_input_name(int step) {
    return "fm_cfm_t_in_chunk0_step" + std::to_string(step);
}

bool o5_upload_timesteps(ggml_backend_t backend, const ggml_cgraph * graph, int steps) {
    const auto span = flow_cosine_timesteps(steps);
    for (int step = 0; step < steps; ++step) {
        auto name = o5_time_input_name(step);
        auto * time = ggml_graph_get_tensor(graph, name.c_str());
        if (!time) {
            return false;
        }
        const float values[] = {span[step], span[step]};
        backend_tensor_set(backend, time, values, sizeof(values));
    }
    return true;
}

void o5_prepare_graph(ggml_cgraph * graph, ggml_context * ctx) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_MUL_MAT) {
            ggml_mul_mat_set_prec(node, GGML_PREC_F32);
        }
    }
    for (auto * leaf = ggml_get_first_tensor(ctx); leaf; leaf = ggml_get_next_tensor(ctx, leaf)) {
        if (std::strncmp(leaf->name, "fm_cfm_noise", 12) == 0 || std::strncmp(leaf->name, "fm_cfm_t_in", 11) == 0) {
            ggml_set_input(leaf);
        }
    }
}

// fmCausalConv1d::o5_direct for the O5 estimator; OMNI_O5_T2W_DIRECT_CONV=0 keeps the old copies.
bool o5_direct_conv_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("OMNI_O5_T2W_DIRECT_CONV");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return enabled;
}
} // namespace

static bool o5_mem_trace() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_OMNI_MEM_TRACE");
        return e && *e && *e != '0';
    }();
    return on;
}

static constexpr size_t kO5GraphMaxNodes = 131072;

static size_t o5_graph_ctx_bytes() {
    return ggml_tensor_overhead() * 48000ull + ggml_graph_overhead_custom(kO5GraphMaxNodes, false) +
           4ull * 1024ull * 1024ull;
}

// O5 的一张 flow 图。计算 buffer 归会话（O5Session::galloc），alloc 只有一次性的 setup 图用。
struct O5FlowGraph {
    ggml_context * ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * tokens = nullptr;
    ggml_tensor * mel = nullptr;
    ggml_tensor * spk_proj = nullptr;   // encoder-only graph projection output
    int64_t next_conf = 0;
    int64_t next_est = 0;
    ~O5FlowGraph() {
        if (alloc) {
            ggml_gallocr_free(alloc);
        }
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

struct flowGGUFModelRunner::O5Session {
    using Graph = O5FlowGraph;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * conf_cnn = nullptr;
    ggml_tensor * conf_att = nullptr;
    ggml_tensor * est_cnn = nullptr;
    ggml_tensor * est_att = nullptr;
    bool paired = false; // CoreML only: adjacent batches per (step, layer).
    ggml_tensor * spk = nullptr;
    int64_t conf_frames = 0;
    int64_t est_frames = 0;
    int64_t resident_prompt_frames = 0;
    int64_t conf_cnn_frames = 6;
    bool finalized = false;
    int steps = 10;
    float temperature = 1.0f;
    O5FlowSnapshot base;
    // When set, base.cache only carries shapes; each turn starts by copying the
    // shared device caches (see O5SharedFlowBase).
    std::shared_ptr<O5SharedFlowBase> device_base;
    std::vector<float> noise_bct;
    int64_t noise_frames = 0;
    // 本会话所有 flow 图（steady 和临时图）共用的计算 buffer，建会话时按最大的图分配好
    // （o5_reserve_graphs），临时图不再每次 cudaMalloc/cudaFree。steady 图的张量地址在
    // buffer 不变时一直有效（每次计算前重灌全部输入）；万一 buffer 变大，steady 图重建。
    ggml_gallocr_t galloc = nullptr;
    std::unique_ptr<Graph> steady;
    std::unique_ptr<Graph> steady_enc;   // encoder-only graph when DiT runs on CoreML
    // 非 steady 的图按形状（token 数、是否尾块、两个缓存的有效长度）留最近用过的几张，
    // 每轮开头那两三个 28-token 窗口形状固定，下一轮直接复用，不再建图。它们和 steady 图
    // 在同一个 buffer 里（同一会话的图串行执行，每次计算前重灌全部输入），只多占图的元数据。
    struct TempKey {
        int64_t count, conf, est;
        bool final;
        bool operator==(const TempKey & o) const {
            return count == o.count && conf == o.conf && est == o.est && final == o.final;
        }
    };
    static constexpr size_t kTempGraphs = 6;
    std::vector<std::pair<TempKey, std::unique_ptr<Graph>>> temp_graphs;  // 最近用过的在末尾
    struct Projection {
        const ggml_tensor * weight;
        ggml_tensor * value;
    };
    std::vector<Projection> projections;

    // Keep the live graph topology: changing Metal command-buffer boundaries can
    // change norm fusion and its rounding even if every projection is identical.
    bool bind_projections(ggml_cgraph * graph) const {
        size_t index = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto * node = ggml_graph_node(graph, i);
            if (node->op != GGML_OP_MUL_MAT || std::strcmp(node->name, flow_time_projection) != 0) {
                continue;
            }
            if (index >= projections.size() || projections[index].weight != node->src[0]) { return false; }
            auto * value = projections[index++].value;
            if (node->type != value->type || !ggml_are_same_shape(node, value) ||
                ggml_backend_tensor_alloc(value->buffer, node, value->data) != GGML_STATUS_SUCCESS) {
                return false;
            }
            node->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
        }
        return index == projections.size();
    }

    bool allocate_and_prepare_conditions(ggml_backend_t backend, const flow_matching::fmDiT * estimator) {
        if (estimator == nullptr) {
            buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            return buffer != nullptr;
        }
        Graph graph;
        graph.ctx = ggml_init({o5_graph_ctx_bytes(), nullptr, true});
        if (!graph.ctx) { return false; }
        graph.graph = ggml_new_graph_custom(graph.ctx, kO5GraphMaxNodes, false);
        auto persist = [&](ggml_tensor * src) {
            auto * dst = ggml_dup_tensor(ctx, src);
            ggml_build_forward_expand(graph.graph, ggml_cpy(graph.ctx, src, dst));
            return dst;
        };
        for (int step = 0; step < steps; ++step) {
            auto * time = ggml_new_tensor_1d(graph.ctx, GGML_TYPE_F32, 2);
            ggml_set_name(time, o5_time_input_name(step).c_str());
            auto * embedding = estimator->build_time_embedding(graph.ctx, time);
            auto * activated = flow_matching::build_silu(graph.ctx, embedding);
            for (auto * block : estimator->blocks()) {
                auto * projection = block->build_modulation(graph.ctx, activated, false);
                projections.push_back({projection->src[0], persist(projection)});
            }
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) { return false; }
        if (o5_mem_trace()) {
            std::fprintf(stderr, "[t2w-mem]   conditions buffer=%.2f MiB (%zu projections)\n",
                         (double) ggml_backend_buffer_get_size(buffer) / 1048576.0, projections.size());
            std::fflush(stderr);
        }
        o5_prepare_graph(graph.graph, graph.ctx);
        graph.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        return graph.alloc && ggml_gallocr_alloc_graph(graph.alloc, graph.graph) &&
               o5_upload_timesteps(backend, graph.graph, steps) &&
               ggml_backend_graph_compute(backend, graph.graph) == GGML_STATUS_SUCCESS;
    }

    void init_noise(int64_t prompt_frames) {
        std::mt19937 rng{42};
        std::normal_distribution<float> distribution{0.0f, 1.0f};
        noise_frames = prompt_frames + kO5EstimatorHistoryFrames + 56;
        noise_bct.resize(80 * noise_frames);
        for (float & value : noise_bct) {
            value = distribution(rng);
        }
    }
    ~O5Session() {
        steady.reset();
        temp_graphs.clear();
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
};

bool flowGGUFModelRunner::set_version(T2WVersion version, bool preserve_o5_prompt) {
    if (version == T2WVersion::O5 && backend_ && !omni_use_independent_metal_queue(backend_)) {
        return false;
    }
    version_ = version;
    if (flow_) {
        flow_->set_version(version);
    }
    if (auto decoder = decoder_) {
        bool keep_prompt = version == T2WVersion::O5 && preserve_o5_prompt;
        // Temporary A/B switch: OMNI_T2W_PRESERVE_O5_PROMPT=0 restores the old crop.
        if (const char * e = std::getenv("OMNI_T2W_PRESERVE_O5_PROMPT"); e && std::strcmp(e, "0") == 0) {
            keep_prompt = false;
        }
        decoder->set_preserve_o5_prompt(keep_prompt);
    }
    if (auto estimator = estimator_) {
        for (auto * block : estimator->blocks()) {
            block->set_internal_cache_limit(version != T2WVersion::O5);
            block->set_o5_direct_conv(version == T2WVersion::O5 && o5_direct_conv_enabled());
        }
    }
    return true;
}

static double flow_footprint_mib() {
#if defined(__APPLE__)
    task_vm_info info;
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self_, TASK_VM_INFO, (task_info_t) &info, &cnt) == KERN_SUCCESS) {
        return (double) info.phys_footprint / 1048576.0;
    }
#endif
    return 0.0;
}

static void flow_mem_mark(const char * stage) {
    if (!o5_mem_trace()) {
        return;
    }
    std::fprintf(stderr, "[t2w-mem] %-34s footprint=%.0f MiB\n", stage, flow_footprint_mib());
    std::fflush(stderr);
}

bool flowGGUFModelRunner::o5_feed_inputs(ggml_context * ctx, int64_t frames) {
    auto * noise = ggml_get_tensor(ctx, "fm_cfm_noise_chunk0");
    if (!noise || noise->ne[0] != 80 || noise->ne[1] != frames || noise->ne[2] != 1) {
        return false;
    }
    std::vector<float> bct;
    if (!reference_noise_.empty()) {
        if (reference_noise_.size() != static_cast<size_t>(80 * frames)) {
            return false;
        }
        bct.swap(reference_noise_);
    } else {
        bct.resize(80 * frames);
        if (o5_->est_frames + frames > o5_->noise_frames) {
            return false;
        }
        for (int c = 0; c < 80; ++c) {
            for (int64_t t = 0; t < frames; ++t) {
                bct[c * frames + t] = o5_->temperature * o5_->noise_bct[c * o5_->noise_frames + o5_->est_frames + t];
            }
        }
    }
    std::vector<float> ctb(bct.size());
    for (int c = 0; c < 80; ++c) {
        for (int64_t t = 0; t < frames; ++t) {
            ctb[t * 80 + c] = bct[c * frames + t];
        }
    }
    backend_tensor_set(backend_, noise, ctb.data(), ctb.size() * sizeof(float));
    runner_feed_enc_stream_pos(backend_, ctx, encoder_model_);
    return true;
}

bool flowGGUFModelRunner::o5_setup_cache(const int32_t * tokens, int64_t count, const float * mel_btc, int64_t frames,
                                         const float * spk, int steps, float temperature, flowStreamCacheHost & out) {
    if (!tokens || !mel_btc || !spk || count <= 3 || frames != (count - 3) * 2 || steps < 1 || steps > 16) {
        return false;
    }
    prompt_cache_gguf_path_.clear();
    o5_ = std::make_unique<O5Session>();
    o5_->steps = steps;
    o5_->temperature = temperature;
    o5_->init_noise(frames);
    decoder_->reset_stream_state();
    O5Session::Graph graph;
    graph.ctx = ggml_init({256 * 1024 * 1024, nullptr, true});
    if (!graph.ctx) {
        return false;
    }
    auto * ctx = graph.ctx;
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, count, 1);
    auto * mel = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 80, frames, 1);
    auto * speaker = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 192, 1);
    ggml_set_input(ids);
    ggml_set_input(mel);
    ggml_set_input(speaker);
    graph.graph = ggml_new_graph_custom(ctx, 131072, false);
    flow_matching::fmCFMCache estimator;
    estimator.cnn_cache = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1024, 2, 16 * steps, 2);
    estimator.att_cache = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, frames, 8 * 16 * steps, 2);
    ggml_set_output(estimator.cnn_cache);
    ggml_set_output(estimator.att_cache);
    auto result =
        flow_->build_setup_cache_graph(ctx, ids, mel, speaker, steps, temperature, &estimator, graph.graph);
    if (!result.conformer_cnn_cache || !result.conformer_att_cache || !estimator.cnn_cache || !estimator.att_cache) {
        return false;
    }
    for (auto * tensor :
         {result.conformer_cnn_cache, result.conformer_att_cache, estimator.cnn_cache, estimator.att_cache}) {
        ggml_set_output(tensor);
        ggml_build_forward_expand(graph.graph, tensor);
    }
    o5_prepare_graph(graph.graph, ctx);
    graph.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    if (!ggml_gallocr_alloc_graph(graph.alloc, graph.graph)) {
        return false;
    }
    backend_tensor_set(backend_, ids, tokens, count * sizeof(int32_t));
    backend_tensor_set(backend_, mel, mel_btc, frames * 80 * sizeof(float));
    backend_tensor_set(backend_, speaker, spk, 192 * sizeof(float));
    if (!o5_upload_timesteps(backend_, graph.graph, steps) || !o5_feed_inputs(ctx, frames)) {
        return false;
    }
    omni_set_cuda_disable_graph(backend_, true);
    const ggml_status status = ggml_backend_graph_compute(backend_, graph.graph);
    omni_set_cuda_disable_graph(backend_, false);
    if (status != GGML_STATUS_SUCCESS) {
        return false;
    }
    o5_read_cache(result.conformer_cnn_cache, result.conformer_cnn_cache->ne[1], out.conformer_cnn_cache,
                  out.conformer_cnn_ne);
    out.conformer_cnn_ne.resize(3);
    o5_read_cache(result.conformer_att_cache, frames, out.conformer_att_cache, out.conformer_att_ne);
    o5_read_cache(estimator.cnn_cache, estimator.cnn_cache->ne[1], out.estimator_cnn_cache, out.estimator_cnn_ne);
    o5_read_cache(estimator.att_cache, frames, out.estimator_att_cache, out.estimator_att_ne);
    out.n_timesteps = steps;
    if (!o5_init_cache(out, spk, steps, temperature)) {
        return false;
    }
    return true;
}

bool flowGGUFModelRunner::o5_init_cache(const flowStreamCacheHost & cache, const float * spk, int steps,
                                        float temperature) {
    if (!spk || steps < 1 || steps > 16 || cache.n_timesteps != steps || cache.conformer_cnn_ne.size() != 3 ||
        cache.conformer_att_ne.size() != 4 || cache.estimator_cnn_ne.size() != 4 ||
        cache.estimator_att_ne.size() != 4) {
        return false;
    }
    int64_t frames = cache.conformer_att_ne[1];
    if (frames <= 0 || frames % 2 || cache.estimator_att_ne[1] != frames || cache.conformer_att_ne[3] != 10 ||
        cache.conformer_cnn_ne[2] != 1 || cache.estimator_att_ne[3] != 2) {
        return false;
    }
    if (cache.conformer_cnn_ne[0] != 512 || cache.conformer_cnn_ne[1] != 6 || cache.conformer_att_ne[0] != 128 ||
        cache.conformer_att_ne[2] != 8 || cache.estimator_cnn_ne[0] != 1024 || cache.estimator_cnn_ne[1] != 2 ||
        cache.estimator_cnn_ne[2] != 16 * steps || cache.estimator_cnn_ne[3] != 2 || cache.estimator_att_ne[0] != 128 ||
        cache.estimator_att_ne[2] != 8 * 16 * steps) {
        return false;
    }
    auto session = std::make_unique<O5Session>();
    session->ctx = ggml_init({1024 * 1024, nullptr, true});
    if (!session->ctx) {
        return false;
    }
    auto make = [&](const std::vector<int64_t> & shape, int64_t capacity) {
        return ggml_new_tensor_4d(session->ctx, GGML_TYPE_F32, shape[0], capacity, shape[2],
                                  shape.size() == 4 ? shape[3] : 1);
    };
    session->conf_cnn = make(cache.conformer_cnn_ne, cache.conformer_cnn_ne[1]);
    session->conf_att = make(cache.conformer_att_ne, frames + kO5ConformerHistoryFrames);
    session->est_cnn = make(cache.estimator_cnn_ne, cache.estimator_cnn_ne[1]);
    // Coupled to o5_write_estimator_ranges (prompt + 100) and CoreML max_cache_len (396).
    session->est_att = make(cache.estimator_att_ne, frames + kO5EstimatorHistoryFrames);
    session->spk = ggml_new_tensor_2d(session->ctx, GGML_TYPE_F32, 192, 1);
    session->steps = steps;
    flow_mem_mark("o5: tensors created");
    if (o5_mem_trace()) {
        std::fprintf(stderr,
                     "[t2w-mem]   conf_cnn=%.1f conf_att=%.1f est_cnn=%.1f est_att=%.1f MiB (sum %.1f)\n"
                     "[t2w-mem]   prompt_frames=%lld steps=%d est_att=[%lld,%lld,%lld,%lld]\n",
                     (double) ggml_nbytes(session->conf_cnn) / 1048576.0,
                     (double) ggml_nbytes(session->conf_att) / 1048576.0,
                     (double) ggml_nbytes(session->est_cnn) / 1048576.0,
                     (double) ggml_nbytes(session->est_att) / 1048576.0,
                     (double) (ggml_nbytes(session->conf_cnn) + ggml_nbytes(session->conf_att) +
                               ggml_nbytes(session->est_cnn) + ggml_nbytes(session->est_att)) / 1048576.0,
                     (long long) frames, steps, (long long) session->est_att->ne[0],
                     (long long) session->est_att->ne[1], (long long) session->est_att->ne[2],
                     (long long) session->est_att->ne[3]);
        std::fflush(stderr);
    }
    {
        const flow_matching::fmDiT * estimator =
            decoder_->dit_coreml_ready() ? nullptr : estimator_.get();
        if (!session->allocate_and_prepare_conditions(backend_, estimator)) {
            return false;
        }
        flow_mem_mark("o5: conditions prepared");
    }
    const char * paired = std::getenv("OMNI_DIT_PAIRED");
    session->paired = paired && !std::strcmp(paired, "1") && decoder_->dit_coreml_ready()
        && decoder_->preserve_o5_prompt() && cache.estimator_att_ne[3] == 2
        && ggml_is_contiguous(session->est_att)
        && ggml_backend_buffer_is_host_addressable(session->est_att->buffer);
    session->temperature = temperature;
    session->init_noise(frames);
    session->base.prompt_frames = frames;
    session->base.revision = decoder_->preserve_o5_prompt() ? kO5PinnedPromptRevision : kO5FlowCacheRevision;
    ggml_backend_tensor_set(session->spk, spk, 0, 192 * sizeof(float));
    if (backend_) {
        ggml_backend_synchronize(backend_);
    }
    flow_mem_mark("o5: spk uploaded");
    o5_ = std::move(session);
    if (o5_attach_shared_base(cache)) {
        // Turn starts come from the shared device copy; keep only shapes on the host side.
        auto & meta = o5_->base.cache;
        meta.n_timesteps = cache.n_timesteps;
        meta.conformer_cnn_ne = cache.conformer_cnn_ne;
        meta.conformer_att_ne = cache.conformer_att_ne;
        meta.estimator_cnn_ne = cache.estimator_cnn_ne;
        meta.estimator_att_ne = cache.estimator_att_ne;
        if (!o5_reserve_graphs()) {
            return false;
        }
        if (!o5_reset_from_device_base()) {
            return false;
        }
        flow_mem_mark("o5: initial caches copied from shared device base");
        return true;
    }
    o5_->base.cache = cache;
    flow_mem_mark("o5: base.cache copied");
    if (!o5_reserve_graphs()) {
        return false;
    }
    flow_mem_mark("o5: before first restore");
    if (!restore(o5_->base)) {
        return false;
    }
    flow_mem_mark("o5: after first restore");
    if (!prompt_cache_gguf_path_.empty()) {
        o5_->base.cache.release();
        flow_mem_mark("o5: base.cache released");
    }
    return true;
}

// Attach the shared device turn-start caches (see O5SharedFlowBase). Returns
// true only when this session starts from the same template, device and cache
// shapes as the shared copy; otherwise the caller keeps the host restore.
bool flowGGUFModelRunner::o5_attach_shared_base(const flowStreamCacheHost & cache) {
    auto shared = o5_shared_base_;
    if (!shared || !o5_ || !backend_ || shared->source != &cache) {
        return false;
    }
    ggml_tensor * live[4] = {o5_->conf_cnn, o5_->conf_att, o5_->est_cnn, o5_->est_att};
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
    std::lock_guard<std::mutex> lock(shared->mtx);
    if (!shared->buffer) {
        ggml_context * ctx = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
        if (!ctx) {
            return false;
        }
        ggml_tensor * tensors[4];
        for (int i = 0; i < 4; ++i) {
            tensors[i] = ggml_dup_tensor(ctx, live[i]);
        }
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buffer) {
            ggml_free(ctx);
            return false;
        }
        const std::vector<uint8_t> * bytes[4] = {&cache.conformer_cnn_cache, &cache.conformer_att_cache,
                                                 &cache.estimator_cnn_cache, &cache.estimator_att_cache};
        const int64_t frames[4] = {cache.conformer_cnn_ne[1], cache.conformer_att_ne[1], cache.estimator_cnn_ne[1],
                                   cache.estimator_att_ne[1]};
        const bool ok =
            o5_copy_cache_to_device(tensors[0], *bytes[0], frames[0]) &&
            o5_copy_cache_to_device(tensors[1], *bytes[1], frames[1]) &&
            o5_copy_cache_to_device(tensors[2], *bytes[2], frames[2]) &&
            o5_copy_cache_to_device(tensors[3], *bytes[3], frames[3],
                                    o5_cache_tail_offset(tensors[3], frames[3]), 0, o5_->paired);
        if (!ok) {
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            return false;
        }
        shared->buft = buft;
        shared->ctx = ctx;
        shared->buffer = buffer;
        for (int i = 0; i < 4; ++i) {
            shared->tensors[i] = tensors[i];
        }
        std::fprintf(stderr,
                     "flowGGUFModelRunner: O5 turn-start flow cache kept on %s (%.2f MiB, shared)\n",
                     ggml_backend_buft_name(buft), ggml_backend_buffer_get_size(buffer) / (1024.0 * 1024.0));
    }
    if (shared->buft != buft) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        if (!ggml_are_same_shape(shared->tensors[i], live[i]) || shared->tensors[i]->type != live[i]->type) {
            return false;
        }
    }
    o5_->device_base = std::move(shared);
    return true;
}

bool flowGGUFModelRunner::o5_reset_from_device_base() {
    if (!o5_ || !o5_->device_base) {
        return false;
    }
    ggml_tensor * live[4] = {o5_->conf_cnn, o5_->conf_att, o5_->est_cnn, o5_->est_att};
    if (backend_) {
        ggml_backend_synchronize(backend_);
    }
    for (int i = 0; i < 4; ++i) {
        ggml_backend_tensor_copy(o5_->device_base->tensors[i], live[i]);
    }
    const auto & c = o5_->base.cache;
    o5_->conf_frames = c.conformer_att_ne[1];
    o5_->est_frames = c.estimator_att_ne[1];
    o5_->conf_cnn_frames = c.conformer_cnn_ne[1];
    o5_->resident_prompt_frames = c.estimator_att_ne[1];
    o5_->finalized = o5_->base.finalized;
    return true;
}

bool flowGGUFModelRunner::snapshot(O5FlowSnapshot & out) const {
    if (version_ != T2WVersion::O5 || !o5_ || !o5_->ctx) {
        return false;
    }
    out = O5FlowSnapshot{};
    out.prompt_frames = o5_->base.prompt_frames;
    out.revision = o5_->base.revision;
    out.finalized = o5_->finalized;
    auto & cache = out.cache;
    cache.n_timesteps = o5_->steps;
    o5_read_cache(o5_->conf_cnn, o5_->conf_cnn_frames, cache.conformer_cnn_cache, cache.conformer_cnn_ne);
    cache.conformer_cnn_ne.resize(3);
    o5_read_cache(o5_->conf_att, o5_->conf_frames, cache.conformer_att_cache, cache.conformer_att_ne);
    o5_read_cache(o5_->est_cnn, o5_->est_cnn->ne[1], cache.estimator_cnn_cache, cache.estimator_cnn_ne);
    o5_read_cache(o5_->est_att, o5_->est_frames, cache.estimator_att_cache, cache.estimator_att_ne,
                  o5_cache_tail_offset(o5_->est_att, o5_->est_frames), o5_->paired);
    return true;
}

bool flowGGUFModelRunner::restore(const O5FlowSnapshot & state) {
    if (version_ != T2WVersion::O5 || !o5_ || state.revision != o5_->base.revision ||
        state.prompt_frames != o5_->base.prompt_frames) {
        return false;
    }
    flowStreamCacheHost reloaded;
    const flowStreamCacheHost * cache_ptr = &state.cache;
    if (state.cache.empty()) {
        if (&state != &o5_->base || prompt_cache_gguf_path_.empty()) {
            return false;
        }
        std::vector<float> spk_bc;
        int64_t            B = 0;
        const int64_t      t0 = ggml_time_us();
        if (!t2m_load_prompt_cache_gguf(prompt_cache_gguf_path_, reloaded, spk_bc, B) || B != 1) {
            LOG_ERROR("flowGGUFModelRunner.restore: failed to reload %s\n",
                      prompt_cache_gguf_path_.c_str());
            return false;
        }
        LOG_INFO("[t2w] reloaded prompt_cache in %.1f ms (%zu MiB)\n",
                 (ggml_time_us() - t0) / 1000.0, reloaded.estimator_att_cache.size() >> 20);
        reloaded.n_timesteps = o5_->steps;
        cache_ptr = &reloaded;
    }
    const auto & c = *cache_ptr;
    if (c.n_timesteps != o5_->steps) {
        return false;
    }
    auto valid = [](ggml_tensor * dst, const std::vector<int64_t> & ne, const std::vector<uint8_t> & bytes) {
        if (ne.size() < 3 || ne.size() > 4 || ne[0] != dst->ne[0] || ne[2] != dst->ne[2] ||
            (ne.size() == 4 ? ne[3] : 1) != dst->ne[3] || ne[1] <= 0 || ne[1] > dst->ne[1]) {
            return false;
        }
        return bytes.size() == static_cast<size_t>(ne[0] * ne[1] * dst->ne[2] * dst->ne[3]) * sizeof(float);
    };
    if (!valid(o5_->conf_cnn, c.conformer_cnn_ne, c.conformer_cnn_cache) ||
        !valid(o5_->conf_att, c.conformer_att_ne, c.conformer_att_cache) ||
        !valid(o5_->est_cnn, c.estimator_cnn_ne, c.estimator_cnn_cache) ||
        !valid(o5_->est_att, c.estimator_att_ne, c.estimator_att_cache)) {
        return false;
    }
    const bool base = &state == &o5_->base;
    const int64_t resident = base ? o5_->resident_prompt_frames : 0;
    // A foreign snapshot or a partial upload can replace the entire prompt.
    o5_->resident_prompt_frames = 0;
    if (!o5_copy_cache_to_device(o5_->conf_cnn, c.conformer_cnn_cache, c.conformer_cnn_ne[1]) ||
        !o5_copy_cache_to_device(o5_->conf_att, c.conformer_att_cache, c.conformer_att_ne[1]) ||
        !o5_copy_cache_to_device(o5_->est_cnn, c.estimator_cnn_cache, c.estimator_cnn_ne[1]) ||
        !o5_copy_cache_to_device(o5_->est_att, c.estimator_att_cache, c.estimator_att_ne[1],
                                 o5_cache_tail_offset(o5_->est_att, c.estimator_att_ne[1]), resident, o5_->paired)) {
        return false;
    }
    o5_->conf_frames = c.conformer_att_ne[1];
    o5_->est_frames = c.estimator_att_ne[1];
    o5_->resident_prompt_frames = base ? c.estimator_att_ne[1] : 0;
    o5_->conf_cnn_frames = c.conformer_cnn_ne[1];
    o5_->finalized = state.finalized;
    return true;
}

bool flowGGUFModelRunner::begin_turn() {
    if (!o5_) {
        return false;
    }
    return o5_->device_base ? o5_reset_from_device_base() : restore(o5_->base);
}

bool flowGGUFModelRunner::graph_stats(uint64_t & captures, uint64_t & replays) const {
    captures = replays = 0;
    if (!backend_) {
        return false;
    }
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_));
    using Reader = void (*)(ggml_backend_t, uint64_t *, uint64_t *);
    auto reader = reinterpret_cast<Reader>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_get_graph_stats"));
    if (!reader) {
        return false;
    }
    reader(backend_, &captures, &replays);
    return true;
}

// 建一张 flow 图（不分配）：本次 count 个 token，读写缓存的有效长度是 conf_frames / est_frames。
std::unique_ptr<O5FlowGraph> flowGGUFModelRunner::o5_build_graph(int64_t count, bool final, int64_t conf_frames,
                                                                 int64_t est_frames) {
    auto next = std::make_unique<O5FlowGraph>();
    next->ctx = ggml_init({o5_graph_ctx_bytes(), nullptr, true});
    if (!next->ctx) {
        return nullptr;
    }
    auto * ctx = next->ctx;
    next->tokens = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, count, 1);
    ggml_set_input(next->tokens);
    flow_matching::fmCFMCache input;
    input.cnn_cache = o5_->est_cnn;
    // Each estimator step consumes its own slots before the graph writes them back.
    input.att_cache = o5_cache_view(ctx, o5_->est_att, est_frames, o5_cache_tail_offset(o5_->est_att, est_frames));
    flow_matching::fmCFMCache output;
    output.cnn_cache = o5_->est_cnn;
    output.att_cache = o5_->est_att;
    next->graph = ggml_new_graph_custom(ctx, 131072, false);
    decoder_->reset_stream_state();
    auto result = flow_->build_inference_chunk_graph(
        ctx, next->tokens, o5_->spk, final, o5_->conf_cnn, o5_cache_view(ctx, o5_->conf_att, conf_frames), &input,
        o5_->steps, o5_->temperature, &output, next->graph, o5_->base.prompt_frames);
    if (!result.feat_ctb || !result.conformer_att_cache || !output.att_cache) {
        return nullptr;
    }
    auto * conformer = o5_trim_conformer_cache(ctx, result.conformer_att_cache, o5_->base.prompt_frames);
    next->next_conf = conformer->ne[1];
    next->next_est =
        std::min(est_frames + result.feat_ctb->ne[1], o5_->base.prompt_frames + kO5EstimatorHistoryFrames);
    next->mel = result.feat_ctb;
    ggml_set_output(next->mel);
    ggml_build_forward_expand(next->graph, next->mel);
    // Cache copies are graph nodes; only the valid prefix is read and written.
    for (auto * copy : {ggml_cpy(ctx, result.conformer_cnn_cache,
                                 o5_cache_view(ctx, o5_->conf_cnn, result.conformer_cnn_cache->ne[1])),
                        ggml_cpy(ctx, conformer, o5_cache_view(ctx, o5_->conf_att, next->next_conf))}) {
        ggml_build_forward_expand(next->graph, copy);
    }
    o5_prepare_graph(next->graph, ctx);
    if (!o5_->bind_projections(next->graph)) {
        return nullptr;
    }
    return next;
}

// 图放进会话共用的计算 buffer。buffer 只在放不下时重新分配，这时留下的图的地址失效，丢掉重建。
bool flowGGUFModelRunner::o5_alloc_graph(O5FlowGraph & graph) {
    if (!o5_->galloc) {
        o5_->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        if (!o5_->galloc) {
            return false;
        }
    }
    const size_t before = ggml_gallocr_get_buffer_size(o5_->galloc, 0);
    const bool ok = ggml_gallocr_alloc_graph(o5_->galloc, graph.graph);
    const size_t after = ggml_gallocr_get_buffer_size(o5_->galloc, 0);
    if (!ok || after != before) {
        // 留下的图都指向旧 buffer。
        o5_->steady.reset();
        o5_->temp_graphs.clear();
    }
    if (ok && after != before) {
        std::fprintf(stderr, "flowGGUFModelRunner: O5 flow graph buffer grew %.2f -> %.2f MiB\n",
                     before / (1024.0 * 1024.0), after / (1024.0 * 1024.0));
    }
    return ok;
}

// 会话建立时按最大的图（28 个 token、缓存满、尾块和非尾块）把计算 buffer 一次分配够，
// 之后的 steady 图和临时图都放得下，流式过程中不再分配显存。
bool flowGGUFModelRunner::o5_reserve_graphs() {
    if (decoder_->dit_coreml_ready()) {
        // CoreML DiT builds its own encoder-only graphs (steady_enc) with per-graph buffers.
        return true;
    }
    if (!o5_->galloc) {
        o5_->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        if (!o5_->galloc) {
            return false;
        }
    }
    for (bool final : {false, true}) {
        auto graph = o5_build_graph(28, final, o5_->conf_att->ne[1], o5_->est_att->ne[1]);
        if (!graph || !ggml_gallocr_reserve(o5_->galloc, graph->graph)) {
            return false;
        }
    }
    std::fprintf(stderr, "flowGGUFModelRunner: O5 flow graph buffer %.2f MiB (steady and temporary graphs)\n",
                 ggml_gallocr_get_buffer_size(o5_->galloc, 0) / (1024.0 * 1024.0));
    return true;
}

bool flowGGUFModelRunner::o5_inference(const int32_t * tokens, int64_t count, bool final, std::vector<float> & mel,
                                       flowStreamCacheHost & cache) {
    if (o5_ && count == 0 && final) {
        o5_->finalized = true;
        return true;
    }
    if (!o5_ || !tokens || count < (final ? 1 : 4) || count > 28 || o5_->finalized || o5_->conf_cnn_frames != 6) {
        if (o5_mem_trace()) {
            std::fprintf(stderr, "[o5] reject: count=%lld final=%d finalized=%d conf_cnn_frames=%lld\n",
                         (long long) count, (int) final, (int) (o5_ ? o5_->finalized : -1),
                         (long long) (o5_ ? o5_->conf_cnn_frames : -1));
            std::fflush(stderr);
        }
        return false;
    }
    // Both backends can write in place before reporting a failure. Only skip
    // reloading prompt frames that are guaranteed to survive the crop.
    auto before_estimator_write = [&](int64_t frames) {
        if (o5_->est_frames + frames > o5_->est_att->ne[1]) {
            const auto suffix = o5_estimator_suffix(o5_->base.prompt_frames, decoder_->preserve_o5_prompt());
            o5_->resident_prompt_frames = std::min(o5_->resident_prompt_frames, suffix);
        }
    };
    if (decoder_ && decoder_->dit_coreml_ready()) {
        std::unique_ptr<O5Session::Graph> temporary;
        const bool steady = !final && count == 28 && o5_->conf_frames == o5_->conf_att->ne[1] &&
                            o5_->est_frames == o5_->est_att->ne[1];
        O5Session::Graph * graph = o5_->steady_enc.get();
        if (!steady || !graph) {
            auto next = std::make_unique<O5Session::Graph>();
            next->ctx = ggml_init({o5_graph_ctx_bytes(), nullptr, true});
            if (!next->ctx) { return false; }
            auto * ctx = next->ctx;
            next->tokens = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, count, 1);
            ggml_set_input(next->tokens);
            auto eo = flow_->build_inference_chunk_encoder_only_graph(
                ctx, next->tokens, o5_->spk, final, o5_->conf_cnn,
                o5_cache_view(ctx, o5_->conf_att, o5_->conf_frames));
            if (!eo.mu_ctb || !eo.spk_proj_cb || !eo.conformer_cnn_cache || !eo.conformer_att_cache) {
                return false;
            }
            auto * conformer = o5_trim_conformer_cache(ctx, eo.conformer_att_cache, o5_->base.prompt_frames);
            next->next_conf  = conformer->ne[1];
            next->mel        = eo.mu_ctb;
            next->spk_proj   = eo.spk_proj_cb;
            ggml_set_output(next->mel);
            ggml_set_output(next->spk_proj);
            next->graph = ggml_new_graph_custom(ctx, 131072, false);
            ggml_build_forward_expand(next->graph, next->mel);
            ggml_build_forward_expand(next->graph, next->spk_proj);
            for (auto * copy : {ggml_cpy(ctx, eo.conformer_cnn_cache,
                                         o5_cache_view(ctx, o5_->conf_cnn, eo.conformer_cnn_cache->ne[1])),
                                ggml_cpy(ctx, conformer, o5_cache_view(ctx, o5_->conf_att, next->next_conf))}) {
                ggml_build_forward_expand(next->graph, copy);
            }
            o5_prepare_graph(next->graph, ctx);
            next->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
            if (!next->alloc || !ggml_gallocr_alloc_graph(next->alloc, next->graph)) { return false; }
            if (steady) {
                o5_->steady_enc = std::move(next);
                graph           = o5_->steady_enc.get();
            } else {
                temporary = std::move(next);
                graph     = temporary.get();
            }
        }
        backend_tensor_set(backend_, graph->tokens, tokens, count * sizeof(int32_t));
        runner_feed_enc_stream_pos(backend_, graph->ctx, encoder_model_);
        const bool disable_graph = !steady || !cuda_graphs_enabled_;
        if (disable_graph) { omni_set_cuda_disable_graph(backend_, true); }
        const ggml_status status = ggml_backend_graph_compute(backend_, graph->graph);
        if (disable_graph) { omni_set_cuda_disable_graph(backend_, false); }
        if (status != GGML_STATUS_SUCCESS) { return false; }
        if (runner_backend_is_device(backend_)) { ggml_backend_synchronize(backend_); }

        ggml_tensor * mu_t = graph->mel;
        const int64_t C = mu_t->ne[0], T = mu_t->ne[1], Bb = mu_t->ne[2];
        if (Bb != 1 || C != 80 || T < 2 || ggml_nelements(graph->spk_proj) != C) { return false; }
        std::vector<float> mu_ctb((size_t) C * (size_t) T);
        ggml_backend_tensor_get(mu_t, mu_ctb.data(), 0, mu_ctb.size() * sizeof(float));
        std::vector<float> mu_bct((size_t) C * (size_t) T);
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t t = 0; t < T; ++t) {
                mu_bct[c * T + t] = mu_ctb[c + C * t];
            }
        }
        std::vector<float> spk80((size_t) C);
        ggml_backend_tensor_get(graph->spk_proj, spk80.data(), 0, spk80.size() * sizeof(float));
        std::vector<float> x_init((size_t) C * (size_t) T);
        if (!reference_noise_.empty()) {
            if (reference_noise_.size() != x_init.size()) { return false; }
            x_init = reference_noise_;
        } else {
            if (o5_->est_frames + T > o5_->noise_frames) { return false; }
            for (int64_t c = 0; c < C; ++c) {
                for (int64_t t = 0; t < T; ++t) {
                    x_init[c * T + t] = o5_->temperature * o5_->noise_bct[c * o5_->noise_frames + o5_->est_frames + t];
                }
            }
        }
        std::vector<float> mel_out;
        before_estimator_write(T);
        if (!decoder_->run_o5_chunk_coreml(mu_bct.data(), T, spk80.data(), o5_->steps, o5_->temperature,
                                                    o5_->est_frames, o5_->base.prompt_frames, o5_->est_att,
                                                    o5_->est_cnn, x_init.data(), mel_out, o5_->paired)) {
            fprintf(stderr, "[o5] DiT CoreML chunk failed (T=%lld)\n", (long long) T);
            return false;
        }
        mel = std::move(mel_out);
        o5_->conf_frames = graph->next_conf;
        o5_->est_frames  = std::min<int64_t>(o5_->est_frames + T, o5_->base.prompt_frames + kO5EstimatorHistoryFrames);
        o5_->conf_cnn_frames = count == (final ? 1 : 4) ? 5 : 6;
        o5_->finalized = final;
        if (export_caches_to_host_) {
            O5FlowSnapshot snapshot;
            if (!this->snapshot(snapshot)) { return false; }
            cache = std::move(snapshot.cache);
        }
        return true;
    }
    const bool steady =
        !final && count == 28 && o5_->conf_frames == o5_->conf_att->ne[1] && o5_->est_frames == o5_->est_att->ne[1];
    O5Session::Graph * graph = nullptr;
    if (steady) {
        if (!o5_->steady) {
            auto next = o5_build_graph(count, final, o5_->conf_frames, o5_->est_frames);
            if (!next || !o5_alloc_graph(*next)) {
                return false;
            }
            o5_->steady = std::move(next);
        }
        graph = o5_->steady.get();
    } else {
        auto & cache_graphs = o5_->temp_graphs;
        const O5Session::TempKey key{count, o5_->conf_frames, o5_->est_frames, final};
        auto it = std::find_if(cache_graphs.begin(), cache_graphs.end(),
                               [&](const auto & e) { return e.first == key; });
        if (it != cache_graphs.end()) {
            std::rotate(it, it + 1, cache_graphs.end());
        } else {
            auto next = o5_build_graph(count, final, o5_->conf_frames, o5_->est_frames);
            if (!next || !o5_alloc_graph(*next)) {
                return false;
            }
            if (cache_graphs.size() >= O5Session::kTempGraphs) {
                cache_graphs.erase(cache_graphs.begin());
            }
            cache_graphs.emplace_back(key, std::move(next));
        }
        graph = cache_graphs.back().second.get();
    }
    if (o5_mem_trace()) {
        std::fprintf(stderr, "[t2w-mem] flow graph: galloc=%.1f MiB nodes=%d T=%lld steady=%d\n",
                     (double) ggml_gallocr_get_buffer_size(o5_->galloc, 0) / 1048576.0,
                     ggml_graph_n_nodes(graph->graph), (long long) graph->mel->ne[1], (int) steady);
        std::fflush(stderr);
    }
    backend_tensor_set(backend_, graph->tokens, tokens, count * sizeof(int32_t));
    if (!o5_upload_timesteps(backend_, graph->graph, o5_->steps) || !o5_feed_inputs(graph->ctx, graph->mel->ne[1])) {
        return false;
    }
    const bool disable_graph = !steady || !cuda_graphs_enabled_;
    if (disable_graph) {
        omni_set_cuda_disable_graph(backend_, true);
    }
    before_estimator_write(graph->mel->ne[1]);
    const ggml_status status = ggml_backend_graph_compute(backend_, graph->graph);
    if (disable_graph) {
        omni_set_cuda_disable_graph(backend_, false);
    }
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "[o5] compute failed status=%d steady=%d est=%lld\n", (int) status, (int) steady,
                     (long long) o5_->est_frames);
        std::fflush(stderr);
        return false;
    }
    if (const char * dd = std::getenv("OMNI_T2W_DUMP_DIR"); dd && *dd) {
        static std::atomic<int> seq{0};
        const int s = seq.fetch_add(1);
        const std::string dir = std::string(dd) + "/chunk" + std::to_string(s);
        { std::error_code ec; std::filesystem::create_directories(dir, ec); }
        FILE * mf = std::fopen((dir + "/nodes.txt").c_str(), "w");
        for (int i = 0; i < ggml_graph_n_nodes(graph->graph); ++i) {
            ggml_tensor * node = ggml_graph_node(graph->graph, i);
            const char * nm = ggml_get_name(node);
            if (!nm || std::strncmp(nm, "fm_", 3) != 0) {
                continue;
            }
            std::string safe(nm);
            for (char & ch : safe) {
                if (ch == '/' || ch == ' ') ch = '_';
            }
            std::vector<float> host;
            flow_matching::cfm_read_host(node, host);
            if (FILE * f = std::fopen((dir + "/" + safe + ".bin").c_str(), "wb")) {
                std::fwrite(host.data(), sizeof(float), host.size(), f);
                std::fclose(f);
            }
            if (mf) {
                std::fprintf(mf, "%s %lld %lld %lld %lld\n", safe.c_str(),
                             (long long) node->ne[0], (long long) node->ne[1],
                             (long long) node->ne[2], (long long) node->ne[3]);
            }
        }
        if (mf) {
            std::fclose(mf);
        }
        fprintf(stderr, "[t2w-dump] chunk%d nodes written\n", s);
        fflush(stderr);
    }
    std::vector<float> ctb(ggml_nelements(graph->mel));
    ggml_backend_tensor_get(graph->mel, ctb.data(), 0, ctb.size() * sizeof(float));
    runner_ctb_to_bct(ctb, 80, graph->mel->ne[1], 1, mel);
    o5_->conf_frames = graph->next_conf;
    o5_->est_frames = graph->next_est;
    o5_->conf_cnn_frames = count == (final ? 1 : 4) ? 5 : 6;
    o5_->finalized = final;
    if (export_caches_to_host_) {
        O5FlowSnapshot snapshot;
        if (!this->snapshot(snapshot)) {
            return false;
        }
        cache = std::move(snapshot.cache);
    }
    return true;
}

flowGGUFModelRunner::flowGGUFModelRunner() = default;
flowGGUFModelRunner::~flowGGUFModelRunner() {
    reset();
}
void flowGGUFModelRunner::reset() {
    if (backend_) { ggml_backend_synchronize(backend_); }
    prompt_cache_gguf_path_.clear();
    o5_.reset();
    if (sess_) {
        sess_->clear();
        sess_.reset();
    }
    if (sess_enc_only_) {
        sess_enc_only_->clear();
        sess_enc_only_.reset();
    }
    flow_.reset();
    decoder_.reset();
    estimator_.reset();
    encoder_model_.reset();
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
    backend_name_.clear();
    weights_.reset();
    owns_weights_ = false;
    num_threads_           = 1;
    export_caches_to_host_ = true;
}
// Create this runner's compute backend. It is separate from the weight
// backend: CUDA graph switches live on the backend instance, one per session,
// so a session's eager tail toggle does not affect other sessions.
bool flowGGUFModelRunner::init_exec(const std::string & device) {
    if (backend_) {
        return true;
    }
    backend_ = omni_init_t2w_backend(device, &backend_name_);
    if (backend_) {
        omni_try_enable_cuda_batched_add(backend_);
    }
    std::fprintf(stderr, "flowGGUFModelRunner: init_exec device=%s, backend=%s\n",
            device.c_str(), backend_ ? backend_name_.c_str() : "null");
    return backend_ != nullptr;
}
bool flowGGUFModelRunner::load_from_gguf(const std::string & encoder_gguf_path,
                                         const std::string & flow_matching_gguf_path,
                                         const std::string & flow_extra_gguf_path,
                                         const std::string & device) {
    reset();
    weights_ = std::make_shared<flowGGUFModelLoader>();
    if (!weights_->load_from_gguf(encoder_gguf_path, flow_matching_gguf_path, flow_extra_gguf_path, device)) {
        weights_.reset();
        return false;
    }
    owns_weights_ = true;
    if (!init_exec(device)) {
        reset();
        return false;
    }
    if (!weights_->make_session_models(encoder_model_, estimator_, decoder_, flow_)) {
        reset();
        return false;
    }
    runner_attach_dit_coreml(*decoder_);
    set_num_threads(num_threads_);
    reset_stream();
    return true;
}
bool flowGGUFModelRunner::init_from_weights(std::shared_ptr<flowGGUFModelLoader> weights, const std::string & device) {
    reset();
    if (!weights) {
        return false;
    }
    weights_ = std::move(weights);
    if (!init_exec(device)) {
        reset();
        return false;
    }
    if (!weights_->make_session_models(encoder_model_, estimator_, decoder_, flow_)) {
        reset();
        return false;
    }
    runner_attach_dit_coreml(*decoder_);
    owns_weights_ = false;
    set_num_threads(num_threads_);
    reset_stream();
    return true;
}
void flowGGUFModelRunner::set_num_threads(int n_threads) {
    num_threads_ = n_threads > 0 ? n_threads : 1;
    if (backend_ && !runner_backend_is_device(backend_)) {
        ggml_backend_cpu_set_n_threads(backend_, num_threads_);
    }
}
void flowGGUFModelRunner::reset_stream() {
    if (backend_) { ggml_backend_synchronize(backend_); }
    prompt_cache_gguf_path_.clear();
    o5_.reset();
    if (sess_) {
        sess_->clear();
        sess_.reset();
    }
    if (sess_enc_only_) {
        sess_enc_only_->clear();
        sess_enc_only_.reset();
    }
    if (decoder_) {
        decoder_->reset_stream_state();
    }
}
bool flowGGUFModelRunner::setup_cache(const int32_t *       token_bt,
                                      int64_t               B,
                                      int64_t               T_token,
                                      const float *         mel_btc,
                                      int64_t               T_mel,
                                      int64_t               C_mel,
                                      const float *         spk_bc,
                                      int64_t               C_spk,
                                      int                   n_timesteps,
                                      float                 temperature,
                                      flowStreamCacheHost & cache_out) {
    cache_out.clear();
    if (version_ == T2WVersion::O5) {
        if (B != 1 || C_mel != 80 || C_spk != 192) { return false; }
        return o5_setup_cache(token_bt, T_token, mel_btc, T_mel, spk_bc, n_timesteps, temperature, cache_out);
    }
    if (!token_bt || !mel_btc || !spk_bc || B <= 0 || T_token <= 0 || T_mel <= 0) {
        return false;
    }
    if (C_mel != 80) {
        LOG_ERROR( "flowGGUFModelRunner.setup_cache: expected C_mel=80, got %lld\n", (long long) C_mel);
        return false;
    }
    if (C_spk != 192) {
        LOG_ERROR( "flowGGUFModelRunner.setup_cache: expected C_spk=192, got %lld\n", (long long) C_spk);
        return false;
    }
    if (!backend_ || !flow_) {
        return false;
    }
    const int64_t T_chunk_token = 28;
    if (!sess_) {
        sess_ = std::make_unique<streamSession>();
    }
    const bool need_rebuild = sess_->ctx == nullptr || sess_->B != B || sess_->T_prompt_token != T_token ||
                              sess_->T_prompt_mel != T_mel || sess_->T_chunk_token != T_chunk_token ||
                              sess_->n_timesteps != n_timesteps;
    // 需要时重建图与持久化cache张量
    if (need_rebuild) {
        sess_->clear();
        sess_->B              = B;
        sess_->T_prompt_token = T_token;
        sess_->T_prompt_mel   = T_mel;
        sess_->T_chunk_token  = T_chunk_token;
        sess_->n_timesteps    = n_timesteps;
        sess_->temperature    = temperature;
        if (std::shared_ptr<flow_matching::fmCausalConditionalCFM> dec = decoder_) {
            dec->reset_stream_state();
        }
        ggml_init_params p{};
        p.mem_size   = 2048ull * 1024ull * 1024ull;
        p.mem_buffer = nullptr;
        p.no_alloc   = true;
        sess_->ctx   = ggml_init(p);
        if (!sess_->ctx) {
            sess_->clear();
            return false;
        }
        sess_->prompt_token_ids_tb = ggml_new_tensor_2d(sess_->ctx, GGML_TYPE_I32, T_token, B);
        ggml_set_input(sess_->prompt_token_ids_tb);
        sess_->prompt_mel_ctb = ggml_new_tensor_3d(sess_->ctx, GGML_TYPE_F32, C_mel, T_mel, B);
        ggml_set_input(sess_->prompt_mel_ctb);
        sess_->spk_cb = ggml_new_tensor_2d(sess_->ctx, GGML_TYPE_F32, C_spk, B);
        ggml_set_input(sess_->spk_cb);
        sess_->chunk_token_ids_tb = ggml_new_tensor_2d(sess_->ctx, GGML_TYPE_I32, T_chunk_token, B);
        ggml_set_input(sess_->chunk_token_ids_tb);
        flow_matching::fmCFMCache est_cache_setup_out;
        est_cache_setup_out.clear();
        auto out0 =
            flow_->build_setup_cache_graph(sess_->ctx, sess_->prompt_token_ids_tb, sess_->prompt_mel_ctb,
                                                     sess_->spk_cb, n_timesteps, temperature, &est_cache_setup_out);
        if (!out0.conformer_cnn_cache || !out0.conformer_att_cache || !est_cache_setup_out.cnn_cache ||
            !est_cache_setup_out.att_cache) {
            sess_->clear();
            return false;
        }
        sess_->call_id_setup = 0;
        sess_->conf_cnn_cache = ggml_dup_tensor(sess_->ctx, out0.conformer_cnn_cache);
        sess_->conf_att_cache = ggml_dup_tensor(sess_->ctx, out0.conformer_att_cache);
        sess_->est_cnn_cache  = ggml_dup_tensor(sess_->ctx, est_cache_setup_out.cnn_cache);
        sess_->est_att_cache  = ggml_dup_tensor(sess_->ctx, est_cache_setup_out.att_cache);
        if (!sess_->conf_cnn_cache || !sess_->conf_att_cache || !sess_->est_cnn_cache || !sess_->est_att_cache) {
            sess_->clear();
            return false;
        }
        // Persistent state: do not let the graph allocator overwrite these buffers.
        ggml_set_output(sess_->conf_cnn_cache);
        ggml_set_output(sess_->conf_att_cache);
        ggml_set_output(sess_->est_cnn_cache);
        ggml_set_output(sess_->est_att_cache);
        if (runner_n_elements_approx(out0.conformer_cnn_cache) != runner_n_elements_approx(sess_->conf_cnn_cache) ||
            runner_n_elements_approx(out0.conformer_att_cache) != runner_n_elements_approx(sess_->conf_att_cache) ||
            runner_n_elements_approx(est_cache_setup_out.cnn_cache) != runner_n_elements_approx(sess_->est_cnn_cache) ||
            runner_n_elements_approx(est_cache_setup_out.att_cache) != runner_n_elements_approx(sess_->est_att_cache)) {
            LOG_ERROR(
                "flowGGUFModelRunner.setup_cache: cache tensor shape mismatch when initializing persistent session\n");
            sess_->clear();
            return false;
        }
        ggml_tensor * cpy_conf_cnn = ggml_cpy(sess_->ctx, out0.conformer_cnn_cache, sess_->conf_cnn_cache);
        ggml_tensor * cpy_conf_att = ggml_cpy(sess_->ctx, out0.conformer_att_cache, sess_->conf_att_cache);
        ggml_tensor * cpy_est_cnn  = ggml_cpy(sess_->ctx, est_cache_setup_out.cnn_cache, sess_->est_cnn_cache);
        ggml_tensor * cpy_est_att  = ggml_cpy(sess_->ctx, est_cache_setup_out.att_cache, sess_->est_att_cache);
        sess_->gf_setup = ggml_new_graph_custom(sess_->ctx, GGML_DEFAULT_GRAPH_SIZE * 1024, false);
        ggml_build_forward_expand(sess_->gf_setup, cpy_conf_cnn);
        ggml_build_forward_expand(sess_->gf_setup, cpy_conf_att);
        ggml_build_forward_expand(sess_->gf_setup, cpy_est_cnn);
        ggml_build_forward_expand(sess_->gf_setup, cpy_est_att);
        flow_matching::fmCFMCache est_in;
        est_in.clear();
        est_in.cnn_cache = sess_->est_cnn_cache;
        est_in.att_cache = sess_->est_att_cache;
        flow_matching::fmCFMCache est_out_nonlast;
        est_out_nonlast.clear();
        auto out1 = flow_->build_inference_chunk_graph(sess_->ctx, sess_->chunk_token_ids_tb, sess_->spk_cb,
                                                                 false, sess_->conf_cnn_cache, sess_->conf_att_cache,
                                                                 &est_in, n_timesteps, temperature, &est_out_nonlast);
        if (!out1.feat_ctb || !out1.conformer_cnn_cache || !out1.conformer_att_cache || !est_out_nonlast.cnn_cache ||
            !est_out_nonlast.att_cache) {
            sess_->clear();
            return false;
        }
        sess_->out_feat_nonlast_ctb = out1.feat_ctb;
        sess_->call_id_nonlast      = 1;
        const int64_t L_conf_att = sess_->conf_att_cache->ne[1];
        const int64_t L_est_att  = sess_->est_att_cache->ne[1];
        const int64_t delta      = out1.feat_ctb->ne[1];
        ggml_tensor * out1_conf_att_trim = out1.conformer_att_cache;
        if (out1.conformer_att_cache->ne[1] > L_conf_att) {
            out1_conf_att_trim = runner_slice_time_dim1_4d(sess_->ctx, out1.conformer_att_cache, delta, L_conf_att);
        }
        ggml_tensor * out1_est_att_trim = est_out_nonlast.att_cache;
        if (est_out_nonlast.att_cache->ne[1] > L_est_att) {
            out1_est_att_trim = runner_slice_time_dim1_4d(sess_->ctx, est_out_nonlast.att_cache, delta, L_est_att);
        }
        ggml_tensor * cpy_conf_cnn_1 = ggml_cpy(sess_->ctx, out1.conformer_cnn_cache, sess_->conf_cnn_cache);
        ggml_tensor * cpy_conf_att_1 = ggml_cpy(sess_->ctx, out1_conf_att_trim, sess_->conf_att_cache);
        ggml_tensor * cpy_est_cnn_1  = ggml_cpy(sess_->ctx, est_out_nonlast.cnn_cache, sess_->est_cnn_cache);
        ggml_tensor * cpy_est_att_1  = ggml_cpy(sess_->ctx, out1_est_att_trim, sess_->est_att_cache);
        sess_->gf_nonlast = ggml_new_graph_custom(sess_->ctx, GGML_DEFAULT_GRAPH_SIZE * 1024, false);
        ggml_build_forward_expand(sess_->gf_nonlast, sess_->out_feat_nonlast_ctb);
        ggml_build_forward_expand(sess_->gf_nonlast, cpy_conf_cnn_1);
        ggml_build_forward_expand(sess_->gf_nonlast, cpy_conf_att_1);
        ggml_build_forward_expand(sess_->gf_nonlast, cpy_est_cnn_1);
        ggml_build_forward_expand(sess_->gf_nonlast, cpy_est_att_1);
        flow_matching::fmCFMCache est_out_last;
        est_out_last.clear();
        auto out2 = flow_->build_inference_chunk_graph(sess_->ctx, sess_->chunk_token_ids_tb, sess_->spk_cb,
                                                                 true, sess_->conf_cnn_cache, sess_->conf_att_cache,
                                                                 &est_in, n_timesteps, temperature, &est_out_last);
        if (!out2.feat_ctb || !out2.conformer_cnn_cache || !out2.conformer_att_cache || !est_out_last.cnn_cache ||
            !est_out_last.att_cache) {
            sess_->clear();
            return false;
        }
        sess_->out_feat_last_ctb = out2.feat_ctb;
        sess_->call_id_last      = 2;
        const int64_t delta2             = out2.feat_ctb->ne[1];
        ggml_tensor * out2_conf_att_trim = out2.conformer_att_cache;
        if (out2.conformer_att_cache->ne[1] > L_conf_att) {
            out2_conf_att_trim = runner_slice_time_dim1_4d(sess_->ctx, out2.conformer_att_cache, delta2, L_conf_att);
        }
        ggml_tensor * out2_est_att_trim = est_out_last.att_cache;
        if (est_out_last.att_cache->ne[1] > L_est_att) {
            out2_est_att_trim = runner_slice_time_dim1_4d(sess_->ctx, est_out_last.att_cache, delta2, L_est_att);
        }
        ggml_tensor * cpy_conf_cnn_2 = ggml_cpy(sess_->ctx, out2.conformer_cnn_cache, sess_->conf_cnn_cache);
        ggml_tensor * cpy_conf_att_2 = ggml_cpy(sess_->ctx, out2_conf_att_trim, sess_->conf_att_cache);
        ggml_tensor * cpy_est_cnn_2  = ggml_cpy(sess_->ctx, est_out_last.cnn_cache, sess_->est_cnn_cache);
        ggml_tensor * cpy_est_att_2  = ggml_cpy(sess_->ctx, out2_est_att_trim, sess_->est_att_cache);
        sess_->gf_last = ggml_new_graph_custom(sess_->ctx, GGML_DEFAULT_GRAPH_SIZE * 1024, false);
        ggml_build_forward_expand(sess_->gf_last, sess_->out_feat_last_ctb);
        ggml_build_forward_expand(sess_->gf_last, cpy_conf_cnn_2);
        ggml_build_forward_expand(sess_->gf_last, cpy_conf_att_2);
        ggml_build_forward_expand(sess_->gf_last, cpy_est_cnn_2);
        ggml_build_forward_expand(sess_->gf_last, cpy_est_att_2);

        
        ggml_cgraph * gf_alloc = ggml_new_graph_custom(sess_->ctx, GGML_DEFAULT_GRAPH_SIZE * 1024, false);
        ggml_build_forward_expand(gf_alloc, cpy_conf_cnn);
        ggml_build_forward_expand(gf_alloc, cpy_conf_att);
        ggml_build_forward_expand(gf_alloc, cpy_est_cnn);
        ggml_build_forward_expand(gf_alloc, cpy_est_att);
        ggml_build_forward_expand(gf_alloc, sess_->out_feat_nonlast_ctb);
        ggml_build_forward_expand(gf_alloc, cpy_conf_cnn_1);
        ggml_build_forward_expand(gf_alloc, cpy_conf_att_1);
        ggml_build_forward_expand(gf_alloc, cpy_est_cnn_1);
        ggml_build_forward_expand(gf_alloc, cpy_est_att_1);
        ggml_build_forward_expand(gf_alloc, sess_->out_feat_last_ctb);
        ggml_build_forward_expand(gf_alloc, cpy_conf_cnn_2);
        ggml_build_forward_expand(gf_alloc, cpy_conf_att_2);
        ggml_build_forward_expand(gf_alloc, cpy_est_cnn_2);
        ggml_build_forward_expand(gf_alloc, cpy_est_att_2);

        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
        sess_->galloc = ggml_gallocr_new(buft);
        if (!sess_->galloc) {
            sess_->clear();
            return false;
        }
        if (!ggml_gallocr_alloc_graph(sess_->galloc, gf_alloc)) {
            sess_->clear();
            return false;
        }
    }
    std::vector<int32_t> token_tb;
    runner_bt_to_tb(token_bt, B, T_token, token_tb);
    std::vector<float> spk_cb;
    runner_bc_to_cb(spk_bc, B, C_spk, spk_cb);
    std::vector<float> mel_ctb;
    runner_btc_to_ctb(mel_btc, B, T_mel, C_mel, mel_ctb);
    backend_tensor_set(backend_, sess_->prompt_token_ids_tb, token_tb.data(),
                                     token_tb.size() * sizeof(int32_t));
    backend_tensor_set(backend_, sess_->spk_cb, spk_cb.data(), spk_cb.size() * sizeof(float));
    backend_tensor_set(backend_, sess_->prompt_mel_ctb, mel_ctb.data(),
                                     mel_ctb.size() * sizeof(float));
    runner_feed_enc_stream_pos(backend_, sess_->ctx, encoder_model_);
    runner_feed_cfm_noise_ts(backend_, sess_->ctx, noise_gen_, sess_->call_id_setup, n_timesteps, temperature, 0,
                                 C_mel, T_mel, B);
    const ggml_status st = ggml_backend_graph_compute(backend_, sess_->gf_setup);
    if (st != GGML_STATUS_SUCCESS) {
        return false;
    }
    cache_out.n_timesteps = n_timesteps;
    if (export_caches_to_host_) {
        if (runner_backend_is_device(backend_)) {
            ggml_backend_synchronize(backend_);
        }
        cache_out.conformer_cnn_ne = { sess_->conf_cnn_cache->ne[0], sess_->conf_cnn_cache->ne[1],
                                       sess_->conf_cnn_cache->ne[2] };
        cache_out.conformer_att_ne = { sess_->conf_att_cache->ne[0], sess_->conf_att_cache->ne[1],
                                       sess_->conf_att_cache->ne[2], sess_->conf_att_cache->ne[3] };
        cache_out.estimator_cnn_ne = { sess_->est_cnn_cache->ne[0], sess_->est_cnn_cache->ne[1],
                                       sess_->est_cnn_cache->ne[2], sess_->est_cnn_cache->ne[3] };
        cache_out.estimator_att_ne = { sess_->est_att_cache->ne[0], sess_->est_att_cache->ne[1],
                                       sess_->est_att_cache->ne[2], sess_->est_att_cache->ne[3] };
        runner_read_tensor_bytes(backend_, sess_->conf_cnn_cache, cache_out.conformer_cnn_cache);
        runner_read_tensor_bytes(backend_, sess_->conf_att_cache, cache_out.conformer_att_cache);
        runner_read_tensor_bytes(backend_, sess_->est_cnn_cache, cache_out.estimator_cnn_cache);
        runner_read_tensor_bytes(backend_, sess_->est_att_cache, cache_out.estimator_att_cache);
    }
    return true;
}
bool flowGGUFModelRunner::inference_chunk(const int32_t *             token_bt,
                                          int64_t                     B,
                                          int64_t                     T_token,
                                          const float *               spk_bc,
                                          int64_t                     C_spk,
                                          bool                        last_chunk,
                                          const flowStreamCacheHost & cache_in,
                                          int                         n_timesteps,
                                          float                       temperature,
                                          std::vector<float> &        mel_bct_out,
                                          flowStreamCacheHost &       cache_out) {
    mel_bct_out.clear();
    cache_out.clear();
    if (version_ == T2WVersion::O5) {
        if (B != 1 || C_spk != 192 || !o5_ || o5_->steps != n_timesteps) { return false; }
        return o5_inference(token_bt, T_token, last_chunk, mel_bct_out, cache_out);
    }
    if (!token_bt || !spk_bc || B <= 0 || T_token <= 0) {
        return false;
    }
    if (C_spk != 192) {
        LOG_ERROR( "flowGGUFModelRunner.inference_chunk: expected C_spk=192, got %lld\n", (long long) C_spk);
        return false;
    }
    if (!backend_ || !flow_) {
        return false;
    }
    (void) cache_in;
    if (!sess_ || !sess_->ctx || !sess_->gf_nonlast || !sess_->gf_last) {
        LOG_ERROR(
                     "flowGGUFModelRunner.inference_chunk: stream session not initialized (call setup_cache first)\n");
        return false;
    }
    if (sess_->B != B) {
        LOG_ERROR( "flowGGUFModelRunner.inference_chunk: B mismatch (sess=%lld, got=%lld)\n",
                     (long long) sess_->B, (long long) B);
        return false;
    }
    if (sess_->T_chunk_token != T_token) {
        LOG_ERROR( "flowGGUFModelRunner.inference_chunk: expected T_token=%lld, got=%lld\n",
                     (long long) sess_->T_chunk_token, (long long) T_token);
        return false;
    }
    if (sess_->n_timesteps != n_timesteps) {
        LOG_ERROR( "flowGGUFModelRunner.inference_chunk: n_timesteps mismatch (sess=%d, got=%d)\n",
                     sess_->n_timesteps, n_timesteps);
        return false;
    }
    std::vector<int32_t> token_tb;
    runner_bt_to_tb(token_bt, B, T_token, token_tb);
    std::vector<float> spk_cb;
    runner_bc_to_cb(spk_bc, B, C_spk, spk_cb);
    {
        omni::flow::profile::ScopeTimer _t("t2m.upload");
        backend_tensor_set(backend_, sess_->chunk_token_ids_tb, token_tb.data(),
                                         token_tb.size() * sizeof(int32_t));
        backend_tensor_set(backend_, sess_->spk_cb, spk_cb.data(), spk_cb.size() * sizeof(float));
        runner_feed_enc_stream_pos(backend_, sess_->ctx, encoder_model_);
    }
    const int     call_id      = last_chunk ? sess_->call_id_last : sess_->call_id_nonlast;
    const int64_t last_att_len = sess_->est_att_cache ? sess_->est_att_cache->ne[1] : 0;
    ggml_tensor * feat         = last_chunk ? sess_->out_feat_last_ctb : sess_->out_feat_nonlast_ctb;
    const int64_t C            = feat->ne[0];
    const int64_t T            = feat->ne[1];
    {
        omni::flow::profile::ScopeTimer _t("t2m.feed_noise");
        runner_feed_cfm_noise_ts(backend_, sess_->ctx, noise_gen_, call_id, n_timesteps, temperature, last_att_len, C, T,
                                     B);
    }
    // 根据last_chunk选择图并执行推理
    ggml_cgraph *     gf = last_chunk ? sess_->gf_last : sess_->gf_nonlast;
    if (omni::flow::profile::print_graph_enabled()) {
        // 非 last 图和 last 图各打印一次（帮助 profile 阶段看清楚 encoder+flow 融合图的规模）
        static std::atomic<bool> printed_nonlast{ false };
        static std::atomic<bool> printed_last{ false };
        std::atomic<bool> &      flag     = last_chunk ? printed_last : printed_nonlast;
        bool                     expected = false;
        if (flag.compare_exchange_strong(expected, true)) {
            std::fprintf(stderr,
                         "[profile] ===== token2mel graph (%s) =====\n",
                         last_chunk ? "gf_last" : "gf_nonlast");
            std::fprintf(stderr, "[profile] n_nodes=%d n_timesteps=%d T_chunk_token=%lld B=%lld\n",
                         ggml_graph_n_nodes(gf), n_timesteps, (long long) sess_->T_chunk_token, (long long) B);
            ggml_graph_print(gf);
        }
    }
    {
        omni::flow::profile::ScopeTimer _t("t2m.compute");
        const bool disable_last_graph = last_chunk && [] {
            const char * e = std::getenv("OMNI_T2W_DISABLE_LAST_GRAPH");
            return !e || std::string(e) != "0"; // default on; "0" to opt out
        }();
        if (disable_last_graph) {
            omni_set_cuda_disable_graph(backend_, /*disable=*/true);
        }
        const ggml_status st = ggml_backend_graph_compute(backend_, gf);
        if (disable_last_graph) {
            omni_set_cuda_disable_graph(backend_, /*disable=*/false);
        }
        if (st != GGML_STATUS_SUCCESS) {
            return false;
        }
        if (runner_backend_is_device(backend_)) {
            ggml_backend_synchronize(backend_);
        }
    }
    {
        omni::flow::profile::ScopeTimer _t("t2m.download");
        const int64_t      Bb = feat->ne[2];
        std::vector<float> feat_ctb((size_t) C * (size_t) T * (size_t) Bb);
        ggml_backend_tensor_get(feat, feat_ctb.data(), 0, feat_ctb.size() * sizeof(float));
        runner_ctb_to_bct(feat_ctb, C, T, Bb, mel_bct_out);
    }
    cache_out.n_timesteps = n_timesteps;
    if (export_caches_to_host_) {
        cache_out.conformer_cnn_ne = { sess_->conf_cnn_cache->ne[0], sess_->conf_cnn_cache->ne[1],
                                       sess_->conf_cnn_cache->ne[2] };
        cache_out.conformer_att_ne = { sess_->conf_att_cache->ne[0], sess_->conf_att_cache->ne[1],
                                       sess_->conf_att_cache->ne[2], sess_->conf_att_cache->ne[3] };
        cache_out.estimator_cnn_ne = { sess_->est_cnn_cache->ne[0], sess_->est_cnn_cache->ne[1],
                                       sess_->est_cnn_cache->ne[2], sess_->est_cnn_cache->ne[3] };
        cache_out.estimator_att_ne = { sess_->est_att_cache->ne[0], sess_->est_att_cache->ne[1],
                                       sess_->est_att_cache->ne[2], sess_->est_att_cache->ne[3] };
        runner_read_tensor_bytes(backend_, sess_->conf_cnn_cache, cache_out.conformer_cnn_cache);
        runner_read_tensor_bytes(backend_, sess_->conf_att_cache, cache_out.conformer_att_cache);
        runner_read_tensor_bytes(backend_, sess_->est_cnn_cache, cache_out.estimator_cnn_cache);
        runner_read_tensor_bytes(backend_, sess_->est_att_cache, cache_out.estimator_att_cache);
    }
    return true;
}
// ============================================================================
// ANE 路径：encoder-only inference 子图 + cache fold 工具
// streamSessionEncOnly 已经提前定义在 streamSession 旁边，让 reset()/reset_stream()
// 能引用其 clear()。这里只放函数实现。
// ============================================================================
// 把 (C, B) row-major 转 (B, C) row-major
static void runner_cb_to_bc(const std::vector<float> & cb, int64_t C, int64_t B, std::vector<float> & bc_out) {
    bc_out.assign((size_t) C * (size_t) B, 0.0f);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            bc_out[(size_t) b * (size_t) C + (size_t) c] = cb[(size_t) c * (size_t) B + (size_t) b];
        }
    }
}
bool flowGGUFModelRunner::inference_chunk_encoder_only(const int32_t *             token_bt,
                                                       int64_t                     B,
                                                       int64_t                     T_token,
                                                       const float *               spk_bc,
                                                       int64_t                     C_spk,
                                                       bool                        last_chunk,
                                                       const flowStreamCacheHost & cache_in_conformer,
                                                       std::vector<float> &        mu_bct_out,
                                                       std::vector<float> &        spk_proj_b80_out,
                                                       flowStreamCacheHost &       cache_out_conformer) {
    mu_bct_out.clear();
    spk_proj_b80_out.clear();
    cache_out_conformer.clear();
    if (!token_bt || !spk_bc || B <= 0 || T_token <= 0) {
        return false;
    }
    if (C_spk != 192) {
        LOG_ERROR("inference_chunk_encoder_only: expected C_spk=192, got %lld\n", (long long) C_spk);
        return false;
    }
    if (!backend_ || !flow_) {
        return false;
    }
    if (cache_in_conformer.conformer_cnn_ne.size() != 3 || cache_in_conformer.conformer_att_ne.size() != 4) {
        LOG_ERROR("inference_chunk_encoder_only: bad cache_in conformer ne (need cnn=3D, att=4D)\n");
        return false;
    }
    const int64_t T_chunk_token = T_token;
    if (!sess_enc_only_) {
        sess_enc_only_ = std::make_unique<streamSessionEncOnly>();
    }
    auto & s = *sess_enc_only_;
    const bool need_rebuild = s.ctx == nullptr || s.B != B || s.T_chunk_token != T_chunk_token;
    if (need_rebuild) {
        s.clear();
        s.B             = B;
        s.T_chunk_token = T_chunk_token;
        ggml_init_params p{};
        p.mem_size   = 1024ull * 1024ull * 1024ull;
        p.mem_buffer = nullptr;
        p.no_alloc   = true;
        s.ctx        = ggml_init(p);
        if (!s.ctx) {
            s.clear();
            return false;
        }
        // 输入张量
        s.spk_cb = ggml_new_tensor_2d(s.ctx, GGML_TYPE_F32, C_spk, B);
        ggml_set_input(s.spk_cb);
        s.chunk_token_ids_tb = ggml_new_tensor_2d(s.ctx, GGML_TYPE_I32, T_chunk_token, B);
        ggml_set_input(s.chunk_token_ids_tb);
        // 持久 conformer cache（按 cache_in 的 ne）
        s.conf_cnn_cache = ggml_new_tensor_3d(s.ctx, GGML_TYPE_F32,
            cache_in_conformer.conformer_cnn_ne[0],
            cache_in_conformer.conformer_cnn_ne[1],
            cache_in_conformer.conformer_cnn_ne[2]);
        s.conf_att_cache = ggml_new_tensor_4d(s.ctx, GGML_TYPE_F32,
            cache_in_conformer.conformer_att_ne[0],
            cache_in_conformer.conformer_att_ne[1],
            cache_in_conformer.conformer_att_ne[2],
            cache_in_conformer.conformer_att_ne[3]);
        if (!s.conf_cnn_cache || !s.conf_att_cache) {
            s.clear();
            return false;
        }
        ggml_set_output(s.conf_cnn_cache);
        ggml_set_output(s.conf_att_cache);
        // build nonlast graph
        auto out_n = flow_->build_inference_chunk_encoder_only_graph(
            s.ctx, s.chunk_token_ids_tb, s.spk_cb, /*last_chunk=*/false,
            s.conf_cnn_cache, s.conf_att_cache);
        if (!out_n.mu_ctb || !out_n.spk_proj_cb) {
            s.clear();
            return false;
        }
        s.out_mu_ctb_nonlast = out_n.mu_ctb;
        s.out_spk_proj_cb    = out_n.spk_proj_cb;
        // build last graph
        auto out_l = flow_->build_inference_chunk_encoder_only_graph(
            s.ctx, s.chunk_token_ids_tb, s.spk_cb, /*last_chunk=*/true,
            s.conf_cnn_cache, s.conf_att_cache);
        if (!out_l.mu_ctb) {
            s.clear();
            return false;
        }
        s.out_mu_ctb_last = out_l.mu_ctb;
        // 把新 conformer cache 写回持久 cache（last 路径 att 长度可能 > 持久 ne[1]，trim 之）
        const int64_t L_conf_att = s.conf_att_cache->ne[1];
        ggml_tensor * out_n_att_trim = out_n.conformer_att_cache;
        if (out_n.conformer_att_cache->ne[1] > L_conf_att) {
            const int64_t delta = out_n.conformer_att_cache->ne[1] - L_conf_att;
            out_n_att_trim = runner_slice_time_dim1_4d(s.ctx, out_n.conformer_att_cache, delta, L_conf_att);
        }
        ggml_tensor * out_l_att_trim = out_l.conformer_att_cache;
        if (out_l.conformer_att_cache->ne[1] > L_conf_att) {
            const int64_t delta = out_l.conformer_att_cache->ne[1] - L_conf_att;
            out_l_att_trim = runner_slice_time_dim1_4d(s.ctx, out_l.conformer_att_cache, delta, L_conf_att);
        }
        ggml_tensor * cpy_cnn_n = ggml_cpy(s.ctx, out_n.conformer_cnn_cache, s.conf_cnn_cache);
        ggml_tensor * cpy_att_n = ggml_cpy(s.ctx, out_n_att_trim,            s.conf_att_cache);
        ggml_tensor * cpy_cnn_l = ggml_cpy(s.ctx, out_l.conformer_cnn_cache, s.conf_cnn_cache);
        ggml_tensor * cpy_att_l = ggml_cpy(s.ctx, out_l_att_trim,            s.conf_att_cache);
        // 两个独立 graph
        s.gf_nonlast = ggml_new_graph_custom(s.ctx, GGML_DEFAULT_GRAPH_SIZE * 256, false);
        ggml_build_forward_expand(s.gf_nonlast, s.out_mu_ctb_nonlast);
        ggml_build_forward_expand(s.gf_nonlast, s.out_spk_proj_cb);
        ggml_build_forward_expand(s.gf_nonlast, cpy_cnn_n);
        ggml_build_forward_expand(s.gf_nonlast, cpy_att_n);
        s.gf_last = ggml_new_graph_custom(s.ctx, GGML_DEFAULT_GRAPH_SIZE * 256, false);
        ggml_build_forward_expand(s.gf_last, s.out_mu_ctb_last);
        ggml_build_forward_expand(s.gf_last, s.out_spk_proj_cb);
        ggml_build_forward_expand(s.gf_last, cpy_cnn_l);
        ggml_build_forward_expand(s.gf_last, cpy_att_l);
        // 单图 alloc 让 galloc 算出最大内存预算
        ggml_cgraph * gf_alloc = ggml_new_graph_custom(s.ctx, GGML_DEFAULT_GRAPH_SIZE * 256, false);
        ggml_build_forward_expand(gf_alloc, s.out_mu_ctb_nonlast);
        ggml_build_forward_expand(gf_alloc, s.out_spk_proj_cb);
        ggml_build_forward_expand(gf_alloc, cpy_cnn_n);
        ggml_build_forward_expand(gf_alloc, cpy_att_n);
        ggml_build_forward_expand(gf_alloc, s.out_mu_ctb_last);
        ggml_build_forward_expand(gf_alloc, cpy_cnn_l);
        ggml_build_forward_expand(gf_alloc, cpy_att_l);
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
        s.galloc                        = ggml_gallocr_new(buft);
        if (!s.galloc) {
            s.clear();
            return false;
        }
        if (!ggml_gallocr_alloc_graph(s.galloc, gf_alloc)) {
            s.clear();
            return false;
        }
        // 把 cache_in 的 conformer cache 字节写入持久 tensor
        backend_tensor_set(backend_, s.conf_cnn_cache,
                           cache_in_conformer.conformer_cnn_cache.data(),
                           cache_in_conformer.conformer_cnn_cache.size());
        backend_tensor_set(backend_, s.conf_att_cache,
                           cache_in_conformer.conformer_att_cache.data(),
                           cache_in_conformer.conformer_att_cache.size());
    }
    // 上传输入
    std::vector<int32_t> token_tb;
    runner_bt_to_tb(token_bt, B, T_token, token_tb);
    std::vector<float> spk_cb_v;
    runner_bc_to_cb(spk_bc, B, C_spk, spk_cb_v);
    backend_tensor_set(backend_, s.chunk_token_ids_tb, token_tb.data(),
                       token_tb.size() * sizeof(int32_t));
    backend_tensor_set(backend_, s.spk_cb, spk_cb_v.data(), spk_cb_v.size() * sizeof(float));
    runner_feed_enc_stream_pos(backend_, s.ctx, encoder_model_);
    // 运行
    ggml_cgraph *        gf = last_chunk ? s.gf_last : s.gf_nonlast;
    const ggml_status    st = ggml_backend_graph_compute(backend_, gf);
    if (st != GGML_STATUS_SUCCESS) {
        return false;
    }
    if (runner_backend_is_device(backend_)) {
        ggml_backend_synchronize(backend_);
    }
    // 下载 mu (B, 80, T_mel)
    ggml_tensor * mu_t = last_chunk ? s.out_mu_ctb_last : s.out_mu_ctb_nonlast;
    {
        const int64_t      C   = mu_t->ne[0];
        const int64_t      T   = mu_t->ne[1];
        const int64_t      Bb  = mu_t->ne[2];
        std::vector<float> mu_ctb((size_t) C * (size_t) T * (size_t) Bb);
        ggml_backend_tensor_get(mu_t, mu_ctb.data(), 0, mu_ctb.size() * sizeof(float));
        runner_ctb_to_bct(mu_ctb, C, T, Bb, mu_bct_out);
    }
    // 下载 spk_proj (C=80, B) → (B, C=80)
    {
        const int64_t      C  = s.out_spk_proj_cb->ne[0];
        const int64_t      Bb = s.out_spk_proj_cb->ne[1];
        std::vector<float> cb_v((size_t) C * (size_t) Bb);
        ggml_backend_tensor_get(s.out_spk_proj_cb, cb_v.data(), 0, cb_v.size() * sizeof(float));
        runner_cb_to_bc(cb_v, C, Bb, spk_proj_b80_out);
    }
    // export 新 conformer cache
    if (export_caches_to_host_) {
        cache_out_conformer.conformer_cnn_ne = { s.conf_cnn_cache->ne[0], s.conf_cnn_cache->ne[1],
                                                 s.conf_cnn_cache->ne[2] };
        cache_out_conformer.conformer_att_ne = { s.conf_att_cache->ne[0], s.conf_att_cache->ne[1],
                                                 s.conf_att_cache->ne[2], s.conf_att_cache->ne[3] };
        runner_read_tensor_bytes(backend_, s.conf_cnn_cache, cache_out_conformer.conformer_cnn_cache);
        runner_read_tensor_bytes(backend_, s.conf_att_cache, cache_out_conformer.conformer_att_cache);
    }
    return true;
}
// 把 setup_cache 输出的 5D estimator cache (row-major bytes, 来自
// flowStreamCacheHost) fold 成 ANE 期望的 4D 格式（按 timestep 拆开）。
//
// 5D layout (row-major)：
//   cnn: estimator_cnn_ne = [t1, t2, t3, n_step, depth]  -- 实际 ne 是 ggml 反向
//        我们跟随 setup_cache 现有 ne 顺序（dim0=最快变维度，dim4=最慢）：
//          ne0=2, ne1=1024, ne2=B(=2), ne3=depth(=16), ne4=n_step
//   att: ne0=128, ne1=T_real, ne2=num_heads(=8), ne3=B(=2), ne4=depth(=16)
//        actually setup_cache 的 ne 顺序是 (head_dim*2, T, num_heads, B, depth, n_step)?
//        实际从 build_setup_cache_graph 推导：每层 cache 维度由 fmCFMCache::cnn_cache/att_cache 决定。
// 这里我们只做 byte-level 切片（按 n_step 切 n 段），剩余维序不变，让 ANE 端按 4D
// (depth*B, ...) 读取。
//
// 结论（与 omni.cpp 跑出来的实测一致）：
//   estimator_cnn_ne = {2, 1024, B=2*n_step}   ← n_step × depth × B 摊在一起，3D
//   estimator_att_ne = {128, T, num_heads, B=2*n_step}   ← n_step × depth × B 摊在 dim3
// 实际 ne 大小由 token2wav-impl 设置；我们按下面的 _bytes_per_step 切片即可。
bool flowGGUFModelRunner::fold_estimator_cache_5d_to_4d(
    const flowStreamCacheHost & host,
    int64_t                      depth,
    int64_t                      B_internal_2,
    std::vector<std::vector<float>> & cnn_per_step_4d,
    std::vector<std::vector<float>> & att_per_step_4d,
    int64_t &                          out_T_real_att) {
    cnn_per_step_4d.clear();
    att_per_step_4d.clear();
    out_T_real_att = 0;
    if (host.n_timesteps <= 0) {
        return false;
    }
    if (host.estimator_cnn_ne.size() != 4 || host.estimator_att_ne.size() != 4) {
        LOG_ERROR("fold_estimator_cache: expected 4D estimator ne, got cnn=%zu att=%zu\n",
                  host.estimator_cnn_ne.size(), host.estimator_att_ne.size());
        return false;
    }
    const int64_t n_step      = host.n_timesteps;
    const int64_t cnn_ne0     = host.estimator_cnn_ne[0]; // 2
    const int64_t cnn_ne1     = host.estimator_cnn_ne[1]; // 1024
    const int64_t cnn_ne2     = host.estimator_cnn_ne[2]; // B_internal=2
    const int64_t cnn_ne3     = host.estimator_cnn_ne[3]; // depth*n_step or n_step*depth
    const int64_t att_ne0     = host.estimator_att_ne[0]; // head_dim*2 = 128
    const int64_t att_ne1     = host.estimator_att_ne[1]; // T_real
    const int64_t att_ne2     = host.estimator_att_ne[2]; // num_heads = 8
    const int64_t att_ne3     = host.estimator_att_ne[3]; // B_internal*depth*n_step (or 类似)
    // 期望：ne3 = n_step * depth * B_internal_2
    const int64_t expect_ne3  = n_step * depth * B_internal_2;
    if (cnn_ne2 != B_internal_2 || cnn_ne3 != expect_ne3 || att_ne3 != expect_ne3) {
        LOG_ERROR("fold_estimator_cache: ne mismatch cnn={%lld,%lld,%lld,%lld} "
                  "att={%lld,%lld,%lld,%lld} depth=%lld B=%lld n_step=%lld expect_ne3=%lld\n",
                  (long long) cnn_ne0, (long long) cnn_ne1, (long long) cnn_ne2, (long long) cnn_ne3,
                  (long long) att_ne0, (long long) att_ne1, (long long) att_ne2, (long long) att_ne3,
                  (long long) depth, (long long) B_internal_2, (long long) n_step,
                  (long long) expect_ne3);
        return false;
    }
    out_T_real_att = att_ne1;
    // bytes-per-step
    const size_t cnn_per_step_elems = (size_t) cnn_ne0 * (size_t) cnn_ne1 * (size_t) cnn_ne2 * (size_t) (depth * B_internal_2);
    const size_t att_per_step_elems = (size_t) att_ne0 * (size_t) att_ne1 * (size_t) att_ne2 * (size_t) (depth * B_internal_2);
    const size_t cnn_total_bytes    = cnn_per_step_elems * (size_t) n_step * sizeof(float);
    const size_t att_total_bytes    = att_per_step_elems * (size_t) n_step * sizeof(float);
    if (host.estimator_cnn_cache.size() != cnn_total_bytes ||
        host.estimator_att_cache.size() != att_total_bytes) {
        LOG_ERROR("fold_estimator_cache: byte size mismatch cnn=%zu vs %zu, att=%zu vs %zu\n",
                  host.estimator_cnn_cache.size(), cnn_total_bytes,
                  host.estimator_att_cache.size(), att_total_bytes);
        return false;
    }
    // 切片：按 n_step 拆 host bytes 成 n_step 份。每份的 4D shape 是
    //   cnn: (depth*B_internal_2, 1024, 2)         — fold 后维度顺序为 (D*B, c1, c2)
    //   att: (depth*B_internal_2, num_heads, T, hd*2)
    // 注意原 5D bytes 在 dim3=depth*B 上是 contiguous 的（因为 ggml row-major），
    // 所以同一 step 的 cnn/att 在 host bytes 中是连续的一段。
    cnn_per_step_4d.resize(n_step);
    att_per_step_4d.resize(n_step);
    const float * cnn_src = reinterpret_cast<const float *>(host.estimator_cnn_cache.data());
    const float * att_src = reinterpret_cast<const float *>(host.estimator_att_cache.data());
    for (int64_t s = 0; s < n_step; ++s) {
        cnn_per_step_4d[s].assign(cnn_src + (size_t) s * cnn_per_step_elems,
                                  cnn_src + (size_t) (s + 1) * cnn_per_step_elems);
        att_per_step_4d[s].assign(att_src + (size_t) s * att_per_step_elems,
                                  att_src + (size_t) (s + 1) * att_per_step_elems);
    }
    return true;
}
bool flowGGUFModelRunner::init_from_host_caches(const flowStreamCacheHost & cache_host,
                                                const float *               spk_bc,
                                                int64_t                     B,
                                                const T2WConfig &           config) {
    const int n_timesteps = config.n_timesteps;
    const float temperature = config.temperature;
    if (!backend_ || !flow_) {
        return false;
    }
    if (!spk_bc || B <= 0) {
        return false;
    }
    if (cache_host.empty()) {
        LOG_ERROR( "flowGGUFModelRunner.init_from_host_caches: cache_host is empty\n");
        return false;
    }
    if (cache_host.n_timesteps != 0 && cache_host.n_timesteps != n_timesteps) {
        LOG_ERROR( "flowGGUFModelRunner.init_from_host_caches: n_timesteps mismatch (cache=%d, got=%d)\n",
                     cache_host.n_timesteps, n_timesteps);
        return false;
    }
    if (cache_host.conformer_cnn_ne.size() != 3 || cache_host.conformer_att_ne.size() != 4 ||
        cache_host.estimator_cnn_ne.size() != 4 || cache_host.estimator_att_ne.size() != 4) {
        LOG_ERROR( "flowGGUFModelRunner.init_from_host_caches: bad cache ne vectors\n");
        return false;
    }
    if ((int64_t) cache_host.estimator_cnn_ne[3] != (2 * B) || (int64_t) cache_host.estimator_att_ne[3] != (2 * B)) {
        LOG_ERROR(
                     "flowGGUFModelRunner.init_from_host_caches: estimator cache batch mismatch "
                     "(est_cnn_ne3=%lld est_att_ne3=%lld expected=%lld)\n",
                     (long long) cache_host.estimator_cnn_ne[3], (long long) cache_host.estimator_att_ne[3],
                     (long long) (2 * B));
        return false;
    }
    // Validate the packed estimator cache layout.
    const auto estimator = estimator_;
    const int64_t slots = estimator->depth() * n_timesteps;
    if (cache_host.estimator_cnn_ne[2] != slots ||
        cache_host.estimator_att_ne[2] != slots * estimator->num_heads()) {
        std::fprintf(stderr, "Token2Wav: incompatible prompt cache for %d DiT steps: "
                     "estimator cnn/att ne[2]=%lld/%lld, expected %lld/%lld\n",
                     n_timesteps, (long long) cache_host.estimator_cnn_ne[2],
                     (long long) cache_host.estimator_att_ne[2], (long long) slots,
                     (long long) (slots * estimator->num_heads()));
        return false;
    }
    if (config.version == T2WVersion::O5) {
        const bool ok = B == 1 && o5_init_cache(cache_host, spk_bc, n_timesteps, temperature);
        if (ok && decoder_->dit_coreml_ready() && owns_weights_) {
            // Only release when this runner loaded the weights itself; a shared
            // set is still used by other sessions.
            weights_->release_estimator_weights();
        }
        return ok;
    }
    const int64_t T_chunk_token = 28;
    if (!sess_) {
        sess_ = std::make_unique<streamSession>();
    }
    const bool need_rebuild = sess_->ctx == nullptr || sess_->B != B || sess_->T_chunk_token != T_chunk_token ||
                              sess_->n_timesteps != n_timesteps;
    if (need_rebuild) {
        sess_->clear();
        sess_->B              = B;
        sess_->T_prompt_token = 0;
        sess_->T_prompt_mel   = 0;
        sess_->T_chunk_token  = T_chunk_token;
        sess_->n_timesteps    = n_timesteps;
        sess_->temperature    = temperature;
        if (std::shared_ptr<flow_matching::fmCausalConditionalCFM> dec = decoder_) {
            dec->reset_stream_state();
        }
        ggml_init_params p{};
        p.mem_size   = 2048ull * 1024ull * 1024ull;
        p.mem_buffer = nullptr;
        p.no_alloc   = true;
        sess_->ctx   = ggml_init(p);
        if (!sess_->ctx) {
            sess_->clear();
            return false;
        }
        sess_->spk_cb = ggml_new_tensor_2d(sess_->ctx, GGML_TYPE_F32, 192, B);
        ggml_set_input(sess_->spk_cb);
        sess_->chunk_token_ids_tb = ggml_new_tensor_2d(sess_->ctx, GGML_TYPE_I32, T_chunk_token, B);
        ggml_set_input(sess_->chunk_token_ids_tb);
        sess_->conf_cnn_cache = ggml_new_tensor_3d(sess_->ctx, GGML_TYPE_F32, cache_host.conformer_cnn_ne[0],
                                                   cache_host.conformer_cnn_ne[1], cache_host.conformer_cnn_ne[2]);
        sess_->conf_att_cache = ggml_new_tensor_4d(sess_->ctx, GGML_TYPE_F32, cache_host.conformer_att_ne[0],
                                                   cache_host.conformer_att_ne[1], cache_host.conformer_att_ne[2],
                                                   cache_host.conformer_att_ne[3]);
        sess_->est_cnn_cache  = ggml_new_tensor_4d(sess_->ctx, GGML_TYPE_F32, cache_host.estimator_cnn_ne[0],
                                                   cache_host.estimator_cnn_ne[1], cache_host.estimator_cnn_ne[2],
                                                   cache_host.estimator_cnn_ne[3]);
        sess_->est_att_cache  = ggml_new_tensor_4d(sess_->ctx, GGML_TYPE_F32, cache_host.estimator_att_ne[0],
                                                   cache_host.estimator_att_ne[1], cache_host.estimator_att_ne[2],
                                                   cache_host.estimator_att_ne[3]);
        if (!sess_->conf_cnn_cache || !sess_->conf_att_cache || !sess_->est_cnn_cache || !sess_->est_att_cache) {
            sess_->clear();
            return false;
        }
        // Persistent state: do not let the graph allocator overwrite these buffers.
        ggml_set_output(sess_->conf_cnn_cache);
        ggml_set_output(sess_->conf_att_cache);
        ggml_set_output(sess_->est_cnn_cache);
        ggml_set_output(sess_->est_att_cache);
        flow_matching::fmCFMCache est_in;
        est_in.clear();
        est_in.cnn_cache = sess_->est_cnn_cache;
        est_in.att_cache = sess_->est_att_cache;
        flow_matching::fmCFMCache est_out_nonlast;
        est_out_nonlast.clear();
        auto out1 = flow_->build_inference_chunk_graph(sess_->ctx, sess_->chunk_token_ids_tb, sess_->spk_cb,
                                                                 false, sess_->conf_cnn_cache, sess_->conf_att_cache,
                                                                 &est_in, n_timesteps, temperature, &est_out_nonlast);
        if (!out1.feat_ctb || !out1.conformer_cnn_cache || !out1.conformer_att_cache || !est_out_nonlast.cnn_cache ||
            !est_out_nonlast.att_cache) {
            sess_->clear();
            return false;
        }
        sess_->out_feat_nonlast_ctb = out1.feat_ctb;
        sess_->call_id_nonlast      = 0;
        const int64_t L_conf_att = sess_->conf_att_cache->ne[1];
        const int64_t L_est_att  = sess_->est_att_cache->ne[1];
        const int64_t delta      = out1.feat_ctb->ne[1];
        ggml_tensor * out1_conf_att_trim = out1.conformer_att_cache;
        if (out1.conformer_att_cache->ne[1] > L_conf_att) {
            out1_conf_att_trim = runner_slice_time_dim1_4d(sess_->ctx, out1.conformer_att_cache, delta, L_conf_att);
        }
        ggml_tensor * out1_est_att_trim = est_out_nonlast.att_cache;
        if (est_out_nonlast.att_cache->ne[1] > L_est_att) {
            out1_est_att_trim = runner_slice_time_dim1_4d(sess_->ctx, est_out_nonlast.att_cache, delta, L_est_att);
        }
        ggml_tensor * cpy_conf_cnn_1 = ggml_cpy(sess_->ctx, out1.conformer_cnn_cache, sess_->conf_cnn_cache);
        ggml_tensor * cpy_conf_att_1 = ggml_cpy(sess_->ctx, out1_conf_att_trim, sess_->conf_att_cache);
        ggml_tensor * cpy_est_cnn_1  = ggml_cpy(sess_->ctx, est_out_nonlast.cnn_cache, sess_->est_cnn_cache);
        ggml_tensor * cpy_est_att_1  = ggml_cpy(sess_->ctx, out1_est_att_trim, sess_->est_att_cache);
        sess_->gf_nonlast = ggml_new_graph_custom(sess_->ctx, GGML_DEFAULT_GRAPH_SIZE * 1024, false);
        ggml_build_forward_expand(sess_->gf_nonlast, sess_->out_feat_nonlast_ctb);
        ggml_build_forward_expand(sess_->gf_nonlast, cpy_conf_cnn_1);
        ggml_build_forward_expand(sess_->gf_nonlast, cpy_conf_att_1);
        ggml_build_forward_expand(sess_->gf_nonlast, cpy_est_cnn_1);
        ggml_build_forward_expand(sess_->gf_nonlast, cpy_est_att_1);
        flow_matching::fmCFMCache est_out_last;
        est_out_last.clear();
        auto out2 = flow_->build_inference_chunk_graph(sess_->ctx, sess_->chunk_token_ids_tb, sess_->spk_cb,
                                                                 true, sess_->conf_cnn_cache, sess_->conf_att_cache,
                                                                 &est_in, n_timesteps, temperature, &est_out_last);
        if (!out2.feat_ctb || !out2.conformer_cnn_cache || !out2.conformer_att_cache || !est_out_last.cnn_cache ||
            !est_out_last.att_cache) {
            sess_->clear();
            return false;
        }
        sess_->out_feat_last_ctb = out2.feat_ctb;
        sess_->call_id_last      = 1;
        const int64_t delta2             = out2.feat_ctb->ne[1];
        ggml_tensor * out2_conf_att_trim = out2.conformer_att_cache;
        if (out2.conformer_att_cache->ne[1] > L_conf_att) {
            out2_conf_att_trim = runner_slice_time_dim1_4d(sess_->ctx, out2.conformer_att_cache, delta2, L_conf_att);
        }
        ggml_tensor * out2_est_att_trim = est_out_last.att_cache;
        if (est_out_last.att_cache->ne[1] > L_est_att) {
            out2_est_att_trim = runner_slice_time_dim1_4d(sess_->ctx, est_out_last.att_cache, delta2, L_est_att);
        }
        ggml_tensor * cpy_conf_cnn_2 = ggml_cpy(sess_->ctx, out2.conformer_cnn_cache, sess_->conf_cnn_cache);
        ggml_tensor * cpy_conf_att_2 = ggml_cpy(sess_->ctx, out2_conf_att_trim, sess_->conf_att_cache);
        ggml_tensor * cpy_est_cnn_2  = ggml_cpy(sess_->ctx, est_out_last.cnn_cache, sess_->est_cnn_cache);
        ggml_tensor * cpy_est_att_2  = ggml_cpy(sess_->ctx, out2_est_att_trim, sess_->est_att_cache);
        sess_->gf_last = ggml_new_graph_custom(sess_->ctx, GGML_DEFAULT_GRAPH_SIZE * 1024, false);
        ggml_build_forward_expand(sess_->gf_last, sess_->out_feat_last_ctb);
        ggml_build_forward_expand(sess_->gf_last, cpy_conf_cnn_2);
        ggml_build_forward_expand(sess_->gf_last, cpy_conf_att_2);
        ggml_build_forward_expand(sess_->gf_last, cpy_est_cnn_2);
        ggml_build_forward_expand(sess_->gf_last, cpy_est_att_2);

        ggml_cgraph * gf_alloc = ggml_new_graph_custom(sess_->ctx, GGML_DEFAULT_GRAPH_SIZE * 1024, false);
        ggml_build_forward_expand(gf_alloc, sess_->out_feat_nonlast_ctb);
        ggml_build_forward_expand(gf_alloc, cpy_conf_cnn_1);
        ggml_build_forward_expand(gf_alloc, cpy_conf_att_1);
        ggml_build_forward_expand(gf_alloc, cpy_est_cnn_1);
        ggml_build_forward_expand(gf_alloc, cpy_est_att_1);
        ggml_build_forward_expand(gf_alloc, sess_->out_feat_last_ctb);
        ggml_build_forward_expand(gf_alloc, cpy_conf_cnn_2);
        ggml_build_forward_expand(gf_alloc, cpy_conf_att_2);
        ggml_build_forward_expand(gf_alloc, cpy_est_cnn_2);
        ggml_build_forward_expand(gf_alloc, cpy_est_att_2);

        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
        sess_->galloc = ggml_gallocr_new(buft);
        if (!sess_->galloc) {
            sess_->clear();
            return false;
        }
        if (!ggml_gallocr_alloc_graph(sess_->galloc, gf_alloc)) {
            sess_->clear();
            return false;
        }
    }
    std::vector<float> spk_cb;
    runner_bc_to_cb(spk_bc, B, 192, spk_cb);
    backend_tensor_set(backend_, sess_->spk_cb, spk_cb.data(), spk_cb.size() * sizeof(float));
    backend_tensor_set(backend_, sess_->conf_cnn_cache, cache_host.conformer_cnn_cache.data(),
                                     cache_host.conformer_cnn_cache.size());
    backend_tensor_set(backend_, sess_->conf_att_cache, cache_host.conformer_att_cache.data(),
                                     cache_host.conformer_att_cache.size());
    backend_tensor_set(backend_, sess_->est_cnn_cache, cache_host.estimator_cnn_cache.data(),
                                     cache_host.estimator_cnn_cache.size());
    backend_tensor_set(backend_, sess_->est_att_cache, cache_host.estimator_att_cache.data(),
                                     cache_host.estimator_att_cache.size());
    if (runner_backend_is_device(backend_)) {
        ggml_backend_synchronize(backend_);
    }
    if (runner_backend_is_device(backend_)) {
        const int32_t        pad_token = 4218;
        std::vector<int32_t> token_tb((size_t) T_chunk_token * (size_t) B, pad_token);
        backend_tensor_set(backend_, sess_->chunk_token_ids_tb, token_tb.data(),
                                         token_tb.size() * sizeof(int32_t));
        runner_feed_enc_stream_pos(backend_, sess_->ctx, encoder_model_);
        {
            const int     call_id      = sess_->call_id_nonlast;
            const int64_t last_att_len = sess_->est_att_cache ? sess_->est_att_cache->ne[1] : 0;
            ggml_tensor * feat         = sess_->out_feat_nonlast_ctb;
            const int64_t C            = feat ? feat->ne[0] : 80;
            const int64_t T            = feat ? feat->ne[1] : 1;
            runner_feed_cfm_noise_ts(backend_, sess_->ctx, noise_gen_, call_id, n_timesteps, temperature, last_att_len,
                                         C, T, B);
        }
        (void) ggml_backend_graph_compute(backend_, sess_->gf_nonlast);
        ggml_backend_synchronize(backend_);
        backend_tensor_set(backend_, sess_->conf_cnn_cache,
                                         cache_host.conformer_cnn_cache.data(), cache_host.conformer_cnn_cache.size());
        backend_tensor_set(backend_, sess_->conf_att_cache,
                                         cache_host.conformer_att_cache.data(), cache_host.conformer_att_cache.size());
        backend_tensor_set(backend_, sess_->est_cnn_cache, cache_host.estimator_cnn_cache.data(),
                                         cache_host.estimator_cnn_cache.size());
        backend_tensor_set(backend_, sess_->est_att_cache, cache_host.estimator_att_cache.data(),
                                         cache_host.estimator_att_cache.size());
        ggml_backend_synchronize(backend_);
    }
    return true;
}

}  // namespace flow
}  // namespace omni

namespace omni {
namespace flow {

namespace {

bool t2m_read_bin(const std::string & path, std::vector<uint8_t> & out) {
    out.clear();
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return false;
    }
    ifs.seekg(0, std::ios::end);
    const std::streamoff n = ifs.tellg();
    if (n < 0) {
        return false;
    }
    out.resize((size_t) n);
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char *>(out.data()), n)) {
        return false;
    }
    return true;
}

bool t2m_read_gguf_tensor_bytes(const std::string &                             gguf_path,
                            const std::unordered_map<std::string, size_t> & offsets,
                            const std::string &                             name,
                            size_t                                          nbytes,
                            std::vector<uint8_t> &                          out) {
    out.clear();
    const auto it = offsets.find(name);
    if (it == offsets.end()) {
        return false;
    }
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        return false;
    }
    out.resize(nbytes);
    fin.seekg((std::streamoff) it->second, std::ios::beg);
    if (!fin.read(reinterpret_cast<char *>(out.data()), (std::streamsize) nbytes)) {
        out.clear();
        return false;
    }
    return true;
}

bool t2m_load_prompt_cache_gguf(const std::string &               gguf_path,
                            omni::flow::flowStreamCacheHost & cache_out,
                            std::vector<float> &              spk_bc_out,
                            int64_t &                         B_out) {
    // 用于从prompt_cache.gguf加载spk与流式缓存张量
    cache_out.clear();
    spk_bc_out.clear();
    B_out = 0;

    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;

    gguf_context * ctx_gguf = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf || !meta) {
        if (ctx_gguf) {
            gguf_free(ctx_gguf);
        }
        if (meta) {
            ggml_free(meta);
        }
        return false;
    }

    // 构建张量名到文件偏移的索引表
    const int64_t                           n_tensors = gguf_get_n_tensors(ctx_gguf);
    std::unordered_map<std::string, size_t> offsets;
    offsets.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        if (!name) {
            continue;
        }
        const size_t off = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, i);
        offsets.emplace(std::string(name), off);
    }

    auto load_tensor = [&](const char * name, std::vector<uint8_t> & bytes_out, std::vector<int64_t> & ne_out) -> bool {
        ggml_tensor * meta_t = ggml_get_tensor(meta, name);
        if (!meta_t) {
            return false;
        }
        const size_t nbytes = ggml_nbytes(meta_t);
        if (!t2m_read_gguf_tensor_bytes(gguf_path, offsets, std::string(name), nbytes, bytes_out)) {
            return false;
        }
        ne_out.clear();

        for (int i = 0; i < 4; ++i) {
            ne_out.push_back(meta_t->ne[i]);
        }
        return true;
    };

    {  // 加载spk向量(gguf内为CB布局)
        std::vector<uint8_t> spk_bytes;
        std::vector<int64_t> spk_ne;
        if (!load_tensor("prompt_cache.spk_cb", spk_bytes, spk_ne)) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        if (spk_ne.size() < 2 || spk_ne[0] != 192) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        const int64_t B = spk_ne[1];
        B_out           = B;
        spk_bc_out.resize((size_t) B * (size_t) 192);
        std::memcpy(spk_bc_out.data(), spk_bytes.data(), spk_bytes.size());
    }

    {  // 加载conformer/estimator缓存张量
        std::vector<uint8_t> bytes;
        std::vector<int64_t> ne;

        if (!load_tensor("prompt_cache.conformer_cnn_cache", cache_out.conformer_cnn_cache, ne)) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        cache_out.conformer_cnn_ne = { ne[0], ne[1], ne[2] };

        if (!load_tensor("prompt_cache.conformer_att_cache", cache_out.conformer_att_cache, ne)) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        cache_out.conformer_att_ne = { ne[0], ne[1], ne[2], ne[3] };

        if (!load_tensor("prompt_cache.estimator_cnn_cache", cache_out.estimator_cnn_cache, ne)) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        cache_out.estimator_cnn_ne = { ne[0], ne[1], ne[2], ne[3] };

        if (!load_tensor("prompt_cache.estimator_att_cache", cache_out.estimator_att_cache, ne)) {
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        cache_out.estimator_att_ne = { ne[0], ne[1], ne[2], ne[3] };
    }

    gguf_free(ctx_gguf);
    ggml_free(meta);
    return true;
}

}  // namespace

Token2Mel::~Token2Mel() {
#if defined(ENABLE_COREML) && defined(__APPLE__)
    if (ane_handle_) {
        t2w_dit_free((t2w_dit_handle_t) ane_handle_);
        ane_handle_ = nullptr;
    }
#endif
}

bool Token2Mel::load_model(const std::string & encoder_gguf,
                           const std::string & flow_matching_gguf,
                           const std::string & flow_extra_gguf,
                           const std::string & device,
                           int                 threads,
                           const std::string & coreml_model_path,
                           const T2WConfig & config) {
    // 用于加载三段GGUF并初始化runner(失败时回退到cpu)
    reset_stream();
    model_loaded_ = false;
    if ((config.version != T2WVersion::O45 && config.version != T2WVersion::O5) ||
        config.n_timesteps <= 0 || !std::isfinite(config.temperature) || config.temperature < 0.0f) {
        LOG_ERROR("Token2Mel.load_model: invalid T2W config\n");
        return false;
    }
    config_ = config;
    //
    if (config.version == T2WVersion::O5 && !coreml_model_path.empty()) {
        LOG_ERROR("O5 T2W: ANE path not implemented, falling back to GGUF DiT\n");
        return false;
    }
    runner_.set_num_threads(threads);
    if (!runner_.load_from_gguf(encoder_gguf, flow_matching_gguf, flow_extra_gguf, device)) {
        if (omni_t2w_device_allows_cpu_fallback(device)) {
            LOG_ERROR( "Token2Mel.load_model: load_from_gguf(%s) failed, fallback to cpu\n", device.c_str());
            if (!runner_.load_from_gguf(encoder_gguf, flow_matching_gguf, flow_extra_gguf, "cpu")) {
                LOG_ERROR( "Token2Mel.load_model: fallback cpu failed\n");
                model_loaded_ = false;
                return false;
            }
        } else {
            model_loaded_ = false;
            return false;
        }
    }

    if (!runner_.set_version(config.version, config.preserve_o5_prompt)) {
        LOG_ERROR("Token2Mel.load_model: could not configure the estimator command queue\n");
        return false;
    }
    runner_.set_num_threads(threads);
    runner_.set_export_caches_to_host(false);
    runner_.set_o5_shared_flow_base(nullptr);

    // CoreML 后端：加载 CoreML 模型
    backend_kind_       = Backend::GGUF;
    ane_handle_         = nullptr;
    coreml_model_path_.clear();
    if (!coreml_model_path.empty()) {
#if defined(ENABLE_COREML) && defined(__APPLE__)
        std::fprintf(stderr,
                     "[Token2Mel] CoreML backend requested, loading model: %s\n",
                     coreml_model_path.c_str());
        ane_handle_ = (void *) t2w_dit_load(coreml_model_path.c_str());
        if (!ane_handle_) {
            LOG_ERROR("Token2Mel.load_model: t2w_dit_load failed for %s; "
                      "falling back to GGUF DiT\n",
                      coreml_model_path.c_str());
        } else {
            coreml_model_path_ = coreml_model_path;
            backend_kind_       = Backend::ANE;
            std::fprintf(stderr, "[Token2Mel] CoreML backend ready (DiT on CoreML, encoder on %s)\n",
                         device.c_str());
            // 启用 cache 导出：encoder-only 路径需要 host conformer cache 流转
            runner_.set_export_caches_to_host(true);
            // 设置 export_caches_to_host=true 后，inference_chunk 会比平时多
            // download conformer + estimator cache，但 CoreML 模式下我们不会调
            // inference_chunk（只调 inference_chunk_encoder_only），所以只影响
            // setup_cache 阶段的一次性导出。
        }
#else
        LOG_ERROR("Token2Mel.load_model: CoreML model requested but ENABLE_COREML not set; "
                  "falling back to GGUF DiT\n");
#endif
    }

    model_loaded_   = true;
    stream_started_ = false;
    return true;
}

bool Token2Mel::init_from_weights(std::shared_ptr<t2w_weights> w,
                                  int                         threads,
                                  const std::string &         coreml_model_path,
                                  const T2WConfig &           config) {
    // Same steps as load_model(..., config) minus reading the weight files:
    // validate the config, create this session's execution objects, apply the
    // version to this session's model objects.
    reset_stream();
    model_loaded_ = false;
    if (!w || !w->flow) {
        LOG_ERROR( "Token2Mel.init_from_weights: shared weights not loaded\n");
        return false;
    }
    if ((config.version != T2WVersion::O45 && config.version != T2WVersion::O5) ||
        config.n_timesteps <= 0 || !std::isfinite(config.temperature) || config.temperature < 0.0f) {
        LOG_ERROR("Token2Mel.init_from_weights: invalid T2W config\n");
        return false;
    }
    config_ = config;
    if (config.version == T2WVersion::O5 && !coreml_model_path.empty()) {
        LOG_ERROR("O5 T2W: ANE path not implemented, falling back to GGUF DiT\n");
        return false;
    }
    runner_.set_num_threads(threads);
    if (!runner_.init_from_weights(w->flow, w->device_token2mel)) {
        LOG_ERROR( "Token2Mel.init_from_weights: runner init failed\n");
        model_loaded_ = false;
        return false;
    }
    if (!runner_.set_version(config.version, config.preserve_o5_prompt)) {
        LOG_ERROR("Token2Mel.init_from_weights: could not configure the estimator command queue\n");
        return false;
    }
    runner_.set_num_threads(threads);
    runner_.set_export_caches_to_host(false);
    runner_.set_o5_shared_flow_base(w->o5_flow_base);

    backend_kind_       = Backend::GGUF;
    ane_handle_         = nullptr;
    coreml_model_path_.clear();
    if (!coreml_model_path.empty()) {
#if defined(ENABLE_COREML) && defined(__APPLE__)
        std::fprintf(stderr,
                     "[Token2Mel] CoreML backend requested, loading model: %s\n",
                     coreml_model_path.c_str());
        ane_handle_ = (void *) t2w_dit_load(coreml_model_path.c_str());
        if (!ane_handle_) {
            LOG_ERROR("Token2Mel.init_from_weights: t2w_dit_load failed for %s; "
                      "falling back to GGUF DiT\n",
                      coreml_model_path.c_str());
        } else {
            coreml_model_path_ = coreml_model_path;
            backend_kind_       = Backend::ANE;
            runner_.set_export_caches_to_host(true);
        }
#else
        LOG_ERROR("Token2Mel.init_from_weights: CoreML model requested but ENABLE_COREML not set; "
                  "falling back to GGUF DiT\n");
#endif
    }

    model_loaded_   = true;
    stream_started_ = false;
    return true;
}

bool Token2Mel::load_prompt_bundle_dir(const std::string & dir, PromptBundle & out) {
    out   = PromptBundle();
    out.B = 1;

    std::vector<uint8_t> buf;

    if (!t2m_read_bin(dir + "/spk_f32.bin", buf) || buf.size() != (size_t) kSpkDim * sizeof(float)) {
        LOG_ERROR( "Token2Mel.load_prompt_bundle_dir: failed to read spk_f32.bin from %s\n", dir.c_str());
        return false;
    }
    out.spk_bc.resize((size_t) kSpkDim);
    std::memcpy(out.spk_bc.data(), buf.data(), buf.size());

    if (!t2m_read_bin(dir + "/prompt_tokens_i32.bin", buf) || buf.size() % sizeof(int32_t) != 0) {
        LOG_ERROR( "Token2Mel.load_prompt_bundle_dir: failed to read prompt_tokens_i32.bin from %s\n",
                     dir.c_str());
        return false;
    }
    out.prompt_tokens_bt.resize(buf.size() / sizeof(int32_t));
    std::memcpy(out.prompt_tokens_bt.data(), buf.data(), buf.size());
    out.T_prompt_token = (int64_t) out.prompt_tokens_bt.size();

    if (!t2m_read_bin(dir + "/prompt_mel_btc_f32.bin", buf) || buf.size() % sizeof(float) != 0) {
        LOG_ERROR( "Token2Mel.load_prompt_bundle_dir: failed to read prompt_mel_btc_f32.bin from %s\n",
                     dir.c_str());
        return false;
    }
    const size_t n_f32 = buf.size() / sizeof(float);
    if (n_f32 % (size_t) kMelChannels != 0) {
        LOG_ERROR( "Token2Mel.load_prompt_bundle_dir: prompt mel size not divisible by 80\n");
        return false;
    }
    out.prompt_mel_btc.resize(n_f32);
    std::memcpy(out.prompt_mel_btc.data(), buf.data(), buf.size());
    out.T_prompt_mel = (int64_t) (n_f32 / (size_t) kMelChannels);

    constexpr int32_t up_rate = 2;
    if (out.T_prompt_token <= kPreLookahead) {
        LOG_ERROR( "Token2Mel.load_prompt_bundle_dir: prompt token length too small\n");
        return false;
    }
    const int64_t expect_T_mel = (out.T_prompt_token - (int64_t) kPreLookahead) * (int64_t) up_rate;
    if (out.T_prompt_mel != expect_T_mel) {
        LOG_ERROR(
                     "Token2Mel.load_prompt_bundle_dir: prompt bundle shape mismatch: "
                     "T_token=%lld T_mel=%lld expect_T_mel=%lld\n",
                     (long long) out.T_prompt_token, (long long) out.T_prompt_mel, (long long) expect_T_mel);
        return false;
    }

    return true;
}

bool Token2Mel::start_stream_with_prompt(const PromptBundle & prompt) {
    reset_stream();

    // 用于执行setup_cache并开始流式推理
    if (!model_loaded_) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: model not loaded\n");
        return false;
    }
    if (prompt.B != 1) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: only B=1 is supported (got %lld)\n",
                     (long long) prompt.B);
        return false;
    }
    if ((int64_t) prompt.spk_bc.size() != (int64_t) kSpkDim) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: bad spk size\n");
        return false;
    }
    if (prompt.T_prompt_token <= 0 || (int64_t) prompt.prompt_tokens_bt.size() != prompt.T_prompt_token) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: bad prompt token size\n");
        return false;
    }
    if (prompt.T_prompt_mel <= 0 ||
        (int64_t) prompt.prompt_mel_btc.size() != prompt.T_prompt_mel * (int64_t) kMelChannels) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: bad prompt mel size\n");
        return false;
    }

    spk_bc_      = prompt.spk_bc;

    // 临时开启 cache 导出以获取 host 数据
    runner_.set_export_caches_to_host(true);
    flowStreamCacheHost cache0;
    if (!runner_.setup_cache(prompt.prompt_tokens_bt.data(), 1, prompt.T_prompt_token, prompt.prompt_mel_btc.data(),
                             prompt.T_prompt_mel, kMelChannels, spk_bc_.data(), kSpkDim, config_.n_timesteps, config_.temperature,
                             cache0)) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt: runner.setup_cache failed\n");
        runner_.set_export_caches_to_host(false);
        return false;
    }
    runner_.set_export_caches_to_host(false);

    cache_in_       = cache0;
    stream_started_ = true;

    // 自动导出 prompt_cache.gguf (如果 cache 有效且同目录没有新版 GGUF)
    // 这样下次启动可以直接用 init_from_host_caches 加载，省去 setup_cache 实时计算
    if (!cache0.empty()) {
        // 导出 prompt_cache.gguf 到指定目录
        // 设置环境变量 T2W_EXPORT_CACHE_DIR 触发导出
        const char * export_dir = ::getenv("T2W_EXPORT_CACHE_DIR");
        if (export_dir && export_dir[0] != '\0') {
            std::string out_path = std::string(export_dir) + "/prompt_cache.gguf";
            std::ifstream probe(out_path);
            if (!probe.good()) {
                // 写 GGUF
                gguf_context * guf = gguf_init_empty();
                if (guf) {
                    gguf_set_val_str(guf, "general.architecture", "t2w_prompt_cache");

                    // spk_cb: 直接用 BC layout (就是 spk_bc_ 的数据)
                    ggml_init_params p = { 256 * 1024, nullptr, true };
                    ggml_context * tmp = ggml_init(p);
                    if (tmp) {
                        ggml_tensor * spk = ggml_new_tensor_1d(tmp, GGML_TYPE_F32, kSpkDim);
                        ggml_set_name(spk, "prompt_cache.spk_cb");
                        spk->data = (void *) spk_bc_.data();
                        gguf_add_tensor(guf, spk);

                        auto add_cache = [&](const char * name, const std::vector<uint8_t> & bytes,
                                             const std::vector<int64_t> & ne) {
                            int ndims = (int) ne.size();
                            ggml_tensor * t = nullptr;
                            if (ndims == 3)
                                t = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
                            else if (ndims == 4)
                                t = ggml_new_tensor_4d(tmp, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
                            else
                                return;
                            ggml_set_name(t, name);
                            t->data = (void *) bytes.data();
                            gguf_add_tensor(guf, t);
                        };
                        add_cache("prompt_cache.conformer_cnn_cache", cache0.conformer_cnn_cache, cache0.conformer_cnn_ne);
                        add_cache("prompt_cache.conformer_att_cache", cache0.conformer_att_cache, cache0.conformer_att_ne);
                        add_cache("prompt_cache.estimator_cnn_cache", cache0.estimator_cnn_cache, cache0.estimator_cnn_ne);
                        add_cache("prompt_cache.estimator_att_cache", cache0.estimator_att_cache, cache0.estimator_att_ne);

                        if (gguf_write_to_file(guf, out_path.c_str(), false)) {
                            std::fprintf(stderr, "[Token2Mel] exported prompt_cache.gguf: %s\n", out_path.c_str());
                        }
                        ggml_free(tmp);
                    }
                    gguf_free(guf);
                }
            }
        }
    }

    return true;
}

bool Token2Mel::start_stream_with_prompt_cache_gguf(const std::string & prompt_cache_gguf_path) {
    // 用于从prompt_cache.gguf恢复缓存并初始化runner状态
    reset_stream();
    if (!model_loaded_) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt_cache_gguf: model not loaded\n");
        return false;
    }

    flowStreamCacheHost cache_host;
    std::vector<float>  spk_bc;
    int64_t             B         = 0;
    flow_mem_mark("before prompt_cache load");
    if (!t2m_load_prompt_cache_gguf(prompt_cache_gguf_path, cache_host, spk_bc, B)) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt_cache_gguf: failed to load cache gguf: %s\n",
                     prompt_cache_gguf_path.c_str());
        return false;
    }
    if (B != 1) {
        LOG_ERROR( "Token2Mel.start_stream_with_prompt_cache_gguf: only B=1 is supported (got %lld)\n",
                     (long long) B);
        return false;
    }

    cache_host.n_timesteps = config_.n_timesteps;
    spk_bc_      = spk_bc;

    if (backend_kind_ == Backend::ANE) {
        // ANE 路径：encoder-only graph 走 GGUF；DiT × n_timesteps 走 ANE。
        // 不调用 init_from_host_caches（那会建 GGUF inference graph 占内存却用不上），
        // 直接把 cache_host 的 conformer 部分塞给 cache_in_ 给后续 encoder-only 用。
        cache_in_.clear();
        cache_in_.conformer_cnn_cache = cache_host.conformer_cnn_cache;
        cache_in_.conformer_cnn_ne    = cache_host.conformer_cnn_ne;
        cache_in_.conformer_att_cache = cache_host.conformer_att_cache;
        cache_in_.conformer_att_ne    = cache_host.conformer_att_ne;
        cache_in_.n_timesteps         = config_.n_timesteps;
        if (!start_stream_ane_(cache_host)) {
            LOG_ERROR("Token2Mel.start_stream_with_prompt_cache_gguf: start_stream_ane_ failed\n");
            return false;
        }
        stream_started_ = true;
        return true;
    }

    runner_.set_prompt_cache_gguf_path(prompt_cache_gguf_path);
    if (!runner_.init_from_host_caches(cache_host, spk_bc.data(), B, config_)) {
        runner_.set_prompt_cache_gguf_path("");
        LOG_ERROR( "Token2Mel.start_stream_with_prompt_cache_gguf: runner.init_from_host_caches failed\n");
        return false;
    }
    cache_host.release();
    flow_mem_mark("after init_from_host_caches+release");

    cache_in_.clear();
    stream_started_ = true;
    return true;
}

bool Token2Mel::start_stream_with_host_cache(const flowStreamCacheHost & cache_host_in,
                                             const std::vector<float> & spk_bc) {
    // Start from an in-memory voice template: the template is read-only and the
    // mutable stream cache is copied into this session.
    reset_stream();
    if (!model_loaded_) {
        LOG_ERROR( "Token2Mel.start_stream_with_host_cache: model not loaded\n");
        return false;
    }
    if (cache_host_in.empty() || (int64_t) spk_bc.size() != (int64_t) kSpkDim) {
        LOG_ERROR( "Token2Mel.start_stream_with_host_cache: bad prompt template\n");
        return false;
    }

    // Keep the caller's template reference when the step count already matches:
    // the shared device turn-start cache is keyed on the template address, so a
    // local copy would defeat it.
    flowStreamCacheHost cache_host;
    const flowStreamCacheHost * cache_ptr = &cache_host_in;
    if (cache_host_in.n_timesteps != config_.n_timesteps) {
        cache_host = cache_host_in;
        cache_host.n_timesteps = config_.n_timesteps;
        cache_ptr = &cache_host;
    }
    spk_bc_ = spk_bc;

    if (backend_kind_ == Backend::ANE) {
        cache_in_.clear();
        cache_in_.conformer_cnn_cache = cache_ptr->conformer_cnn_cache;
        cache_in_.conformer_cnn_ne    = cache_ptr->conformer_cnn_ne;
        cache_in_.conformer_att_cache = cache_ptr->conformer_att_cache;
        cache_in_.conformer_att_ne    = cache_ptr->conformer_att_ne;
        cache_in_.n_timesteps         = config_.n_timesteps;
        if (!start_stream_ane_(*cache_ptr)) {
            LOG_ERROR("Token2Mel.start_stream_with_host_cache: start_stream_ane_ failed\n");
            return false;
        }
        stream_started_ = true;
        return true;
    }

    if (!runner_.init_from_host_caches(*cache_ptr, spk_bc.data(), 1, config_)) {
        LOG_ERROR( "Token2Mel.start_stream_with_host_cache: runner.init_from_host_caches failed\n");
        return false;
    }

    cache_in_.clear();
    stream_started_ = true;
    return true;
}

bool Token2Mel::ensure_ready_for_infer() const {
    // 用于检查模型与stream状态是否就绪
    if (!model_loaded_) {
        LOG_ERROR( "Token2Mel: model not loaded\n");
        return false;
    }
    if (!stream_started_) {
        LOG_ERROR( "Token2Mel: stream not started (call start_stream_with_prompt)\n");
        return false;
    }
    if ((int64_t) spk_bc_.size() != (int64_t) kSpkDim) {
        LOG_ERROR( "Token2Mel: missing speaker embedding\n");
        return false;
    }
    return true;
}

bool Token2Mel::infer_one_chunk(const std::vector<int32_t> & chunk_bt, bool last_chunk, std::vector<float> & mel_bct) {
    // 用于推理一个固定窗口(dt=28)并更新内部cache
    mel_bct.clear();
    if (!ensure_ready_for_infer()) {
        return false;
    }
    if (config_.version == T2WVersion::O45 && (int64_t) chunk_bt.size() != (int64_t) kDt) {
        LOG_ERROR( "Token2Mel.infer_one_chunk: expected dt=%d tokens, got %lld\n", (int) kDt,
                     (long long) chunk_bt.size());
        return false;
    }

    flowStreamCacheHost cache_out;
    if (!runner_.inference_chunk(chunk_bt.data(), 1, chunk_bt.size(), spk_bc_.data(), kSpkDim, last_chunk, cache_in_, config_.n_timesteps,
                                 config_.temperature, mel_bct, cache_out)) {
        LOG_ERROR( "Token2Mel.infer_one_chunk: runner.inference_chunk failed\n");
        return false;
    }

    cache_in_ = cache_out;
    return true;
}

// ===========================================================================
// CoreML 路径：encoder 走 GGUF Metal，DiT 走 CoreML
// ===========================================================================

bool Token2Mel::start_stream_ane_(const flowStreamCacheHost & host_cache) {
    // 复用 GGUF prompt setup_cache 输出的 5D estimator cache 做 voice cloning 起点。
    // GGUF 实测 ne layout（ggml ne 顺序：ne0=fastest, ne3=slowest）:
    //   cnn: (1024, 2,           depth*n_step=80, B=2)
    //        row-major mem: cnn5d[b][d*n_step+s][c2][c1]，元素总数=B*depth*n_step*2*1024
    //   att: (128, T_real=302,   num_heads*depth*n_step=640, B=2)
    //        row-major mem: att5d[b][h*depth*n_step+...][T][hd2]
    //
    // 实际 5D 内存语义（验证：B=2 在 ne3 最慢；depth*n_step 是把 (depth, n_step) 摊成 1D，
    // 顺序需要进一步细究——这里假定 ne2 内层是按 [d=0..D-1, s=0..n-1] 排，即慢轴 d 快轴 s）：
    //   cnn5d[b, d, s, c, t]  →  mem[((b*D + d)*n_step + s) * 2*1024 + c*2 + t]   注意 c 慢 t 快
    //                          但 ne0=1024=c, ne1=2=t，所以 c 是 ne1 慢，t 是 ne0 快，看代码:
    //   实际 ggml row-major: mem[ne3*ne2*ne1*ne0 idx] = idx0*1 + idx1*ne0 + idx2*ne0*ne1 + idx3*ne0*ne1*ne2
    //   所以 cnn 索引 (idx3=b, idx2=ds, idx1=t, idx0=c) → mem[b][ds][t][c]
    //
    // 目标 ANE 4D（每 timestep 一份）：
    //   cnn4d[d*B + b, c1+c2=1024, t=2]  row-major  → cnn[idxB*1024*2 + c*2 + t]
    //   att4d[d*B + b, num_heads=8, T_pad=600, hd2=128] row-major
    //        其中 prompt setup 输出 T_real=302，pad 到 max_cache_len=600（前 valid，后 0）
    if (!ane_handle_) {
        return false;
    }
    const size_t one_cnn_elems = (size_t) kAneDepth * kAneB * 1024 * 2;
    const size_t one_att_elems = (size_t) kAneDepth * kAneB * kAneNumHeads
                                  * kAneMaxCacheLen * (2 * kAneHeadDim);
    ane_cnn_caches_.assign((size_t) config_.n_timesteps, std::vector<float>(one_cnn_elems, 0.0f));
    ane_att_caches_.assign((size_t) config_.n_timesteps, std::vector<float>(one_att_elems, 0.0f));
    ane_valid_cache_len_ = 0;
    ane_spk_proj_b2_80_.clear();

    // 把 GGUF setup_cache 输出的 packed estimator cache fold 成 ANE 期望的
    // per-timestep 4D layout，让 ANE 起步就有 prompt 的 voice-cloning state。
    //
    // GGUF packed layout（依据 fm_cfm_view_*_packed 实现 + 实测 ne 反推）:
    //   slot = step * depth + block_idx        (n_step 在外慢，depth 在内快)
    //   cnn ne = (C=1024, pad=2,    total_slots=n_step*depth, B=2)
    //            row-major mem:   mem[b][slot][t][c]     ← c 最快
    //   att ne = (D2=128, T_real,   num_heads*total_slots, B=2)
    //            row-major mem:   mem[b][slot*nh+h][t][c] ← c 最快
    //
    // ANE per-step 期望（与 ane_export_dit.py + verify_dit_ane.py 一致）:
    //   cnn (depth*B=32, 1024, 2)         row-major mem[d*B+b][c][t] ← t 最快
    //   att (depth*B=32, 8, T_pad=600, 128) row-major mem[d*B+b][h][t][c] ← c 最快
    //
    // 重要：cnn 最后两维 (c,t) 在 GGUF 是 c 最快、ANE 是 t 最快 → 需要 transpose
    //       att 最后两维 (t,c) 两边都是 c 最快 → 直接 memcpy 一行 D2 即可
    if (host_cache.n_timesteps != config_.n_timesteps ||
        host_cache.estimator_cnn_ne.size() != 4 ||
        host_cache.estimator_att_ne.size() != 4) {
        std::fprintf(stderr, "[t2w-ane] cache fold skipped (n_step or ne mismatch); cold-start\n");
        return true;
    }

    const int64_t depth_i      = (int64_t) kAneDepth;
    const int64_t B_i          = (int64_t) kAneB;
    const int64_t H_i          = (int64_t) kAneNumHeads;
    const int64_t D2_i         = (int64_t) 2 * kAneHeadDim;
    const int64_t total_slots  = (int64_t) config_.n_timesteps * depth_i;

    // -- cnn validate --
    const int64_t cnn_C   = host_cache.estimator_cnn_ne[0];
    const int64_t cnn_pad = host_cache.estimator_cnn_ne[1];
    if (cnn_C != 1024 || cnn_pad != 2 ||
        host_cache.estimator_cnn_ne[2] != total_slots ||
        host_cache.estimator_cnn_ne[3] != B_i) {
        std::fprintf(stderr,
                     "[t2w-ane] cnn cache ne unexpected ([%lld,%lld,%lld,%lld]); cold-start\n",
                     (long long) host_cache.estimator_cnn_ne[0],
                     (long long) host_cache.estimator_cnn_ne[1],
                     (long long) host_cache.estimator_cnn_ne[2],
                     (long long) host_cache.estimator_cnn_ne[3]);
        return true;
    }
    const size_t cnn_bytes_expect =
        (size_t) cnn_C * cnn_pad * total_slots * B_i * sizeof(float);
    if (host_cache.estimator_cnn_cache.size() != cnn_bytes_expect) {
        std::fprintf(stderr,
                     "[t2w-ane] cnn cache size mismatch (got %zu expect %zu); cold-start\n",
                     host_cache.estimator_cnn_cache.size(), cnn_bytes_expect);
        return true;
    }

    // -- att validate --
    const int64_t att_D2 = host_cache.estimator_att_ne[0];
    const int64_t T_real = host_cache.estimator_att_ne[1];
    if (att_D2 != D2_i ||
        host_cache.estimator_att_ne[2] != H_i * total_slots ||
        host_cache.estimator_att_ne[3] != B_i) {
        std::fprintf(stderr,
                     "[t2w-ane] att cache ne unexpected ([%lld,%lld,%lld,%lld]); cold-start\n",
                     (long long) host_cache.estimator_att_ne[0],
                     (long long) host_cache.estimator_att_ne[1],
                     (long long) host_cache.estimator_att_ne[2],
                     (long long) host_cache.estimator_att_ne[3]);
        return true;
    }
    const size_t att_bytes_expect =
        (size_t) att_D2 * T_real * H_i * total_slots * B_i * sizeof(float);
    if (host_cache.estimator_att_cache.size() != att_bytes_expect) {
        std::fprintf(stderr,
                     "[t2w-ane] att cache size mismatch (got %zu expect %zu); cold-start\n",
                     host_cache.estimator_att_cache.size(), att_bytes_expect);
        return true;
    }

    const int64_t T_pad = (int64_t) kAneMaxCacheLen;
    const float * cnn_src = reinterpret_cast<const float *>(host_cache.estimator_cnn_cache.data());
    const float * att_src = reinterpret_cast<const float *>(host_cache.estimator_att_cache.data());

    // ---- CNN fold（含 (c,t) transpose）----
    // src per (b, slot): C * pad floats，contiguous，row-major mem[t][c] (c 最快)
    // dst per (s, d, b): C * pad floats，row-major mem[c][t] (t 最快)
    const size_t cnn_per_slot   = (size_t) cnn_C * (size_t) cnn_pad;       // C*T = 2048
    const size_t cnn_per_step_dB = (size_t) (depth_i * B_i) * cnn_per_slot;
    for (int s = 0; s < config_.n_timesteps; ++s) {
        for (int d = 0; d < kAneDepth; ++d) {
            for (int b = 0; b < kAneB; ++b) {
                const int64_t slot     = (int64_t) s * depth_i + d;
                // src 偏移：b*(C*pad*total_slots) + slot*(C*pad)
                const float * src      = cnn_src
                                       + (size_t) b * cnn_per_slot * (size_t) total_slots
                                       + (size_t) slot * cnn_per_slot;
                // dst 偏移：(d*B + b)*(C*pad)
                float * dst            = ane_cnn_caches_[(size_t) s].data()
                                       + (size_t) (d * kAneB + b) * cnn_per_slot;
                // 转置：src[t*C + c] → dst[c*T + t]
                for (int64_t c = 0; c < cnn_C; ++c) {
                    for (int64_t t = 0; t < cnn_pad; ++t) {
                        dst[c * cnn_pad + t] = src[t * cnn_C + c];
                    }
                }
            }
        }
    }

    // ---- ATT fold（不需要 transpose，按 head 拷贝一段 T_real*D2 bytes）----
    // src per (b, slot, h): T_real * D2 floats，contiguous, row-major mem[t][c]
    // dst per (s, d, b, h): T_pad * D2 floats，前 T_real*D2 是真值，后段 0
    const size_t att_per_slot_h    = (size_t) T_real * (size_t) D2_i;          // T_real * D2 = 38656
    const size_t att_per_slot      = (size_t) H_i * att_per_slot_h;            // H * T_real * D2
    const size_t att_per_b         = (size_t) total_slots * att_per_slot;      // total_slots * H * T_real * D2
    const size_t att_dst_per_h     = (size_t) T_pad * (size_t) D2_i;
    const size_t att_dst_per_dB    = (size_t) H_i * att_dst_per_h;
    for (int s = 0; s < config_.n_timesteps; ++s) {
        for (int d = 0; d < kAneDepth; ++d) {
            for (int b = 0; b < kAneB; ++b) {
                const int64_t slot   = (int64_t) s * depth_i + d;
                const float * src_b_slot = att_src + (size_t) b * att_per_b + (size_t) slot * att_per_slot;
                float * dst_dB           = ane_att_caches_[(size_t) s].data()
                                         + (size_t) (d * kAneB + b) * att_dst_per_dB;
                for (int h = 0; h < kAneNumHeads; ++h) {
                    const float * src_h = src_b_slot + (size_t) h * att_per_slot_h;
                    float *       dst_h = dst_dB + (size_t) h * att_dst_per_h;
                    std::memcpy(dst_h, src_h, att_per_slot_h * sizeof(float));
                    // 后 (T_pad - T_real) * D2 个 float 已经在 assign 时初始化成 0
                }
            }
        }
    }

    ane_valid_cache_len_ = (int) std::min<int64_t>(T_real, kAneMaxCacheLen);
    std::fprintf(stderr,
                 "[t2w-ane] folded prompt estimator cache: T_real=%lld T_pad=%lld valid=%d\n",
                 (long long) T_real, (long long) T_pad, ane_valid_cache_len_);
    return true;
}

bool Token2Mel::infer_one_chunk_ane_(const std::vector<int32_t> & chunk_bt, bool last_chunk,
                                     std::vector<float> & mel_bct) {
    mel_bct.clear();
#if !(defined(ENABLE_COREML) && defined(__APPLE__))
    (void) chunk_bt; (void) last_chunk;
    LOG_ERROR("Token2Mel.infer_one_chunk_ane_: built without ENABLE_COREML\n");
    return false;
#else
    if (!ensure_ready_for_infer() || !ane_handle_) {
        return false;
    }
    if ((int64_t) chunk_bt.size() != (int64_t) kDt) {
        LOG_ERROR("Token2Mel.infer_one_chunk_ane_: expected dt=%d tokens, got %lld\n",
                  (int) kDt, (long long) chunk_bt.size());
        return false;
    }

    // ---- Step 1: GGUF encoder-only -> mu (1, 80, 56), spk_proj (1, 80) ----
    // CoreML 模型的 chunk_size 写死 56 = kDt(28) * up_rate(2)。
    // GGUF encoder 默认 last_chunk=False 时只输出 kChunkMain*2=50 mel（剥掉 lookahead），
    // 形状跟 ANE 静态形状对不上。这里**对 encoder 永远走 last_chunk=true**，让它输出 56 mel
    // 喂给 ANE。**但 DiT 输出的 56 mel 中末尾 6 个对应 lookahead，跟下一个 chunk 开头 6 个
    // 重叠**——如果原样吐给 vocoder，**听起来就是"重音节/卡字"**（每帧多 0.12s 重复的音）。
    //
    // 处理方式（与 baseline GGUF inference_chunk 输出语义对齐）:
    //   非 stream-end 帧：取前 kChunkMain*2 = 50 mel
    //   真正 stream-end 帧：取全部 56 mel（最后一段含 lookahead 的 0.12s 也吐出来）
    std::vector<float>  mu_bct;
    std::vector<float>  spk_proj_b80;
    flowStreamCacheHost cache_out;
    {
        omni::flow::profile::ScopeTimer _t("t2m.ane.encoder");
        if (!runner_.inference_chunk_encoder_only(
                chunk_bt.data(), 1, kDt, spk_bc_.data(), kSpkDim,
                /*last_chunk=*/true, cache_in_, mu_bct, spk_proj_b80, cache_out)) {
            LOG_ERROR("Token2Mel.infer_one_chunk_ane_: encoder_only failed\n");
            return false;
        }
    }
    cache_in_ = cache_out;

    const size_t one_xmcf  = (size_t) kMelChannels * (size_t) kAneChunkSize;  // 80 * 56 = 4480
    const size_t batch_xmcf = (size_t) kAneB * one_xmcf;                       // 8960

    if (mu_bct.size() != one_xmcf) {
        LOG_ERROR("Token2Mel.infer_one_chunk_ane_: mu shape mismatch (got %zu expect %zu)\n",
                  mu_bct.size(), one_xmcf);
        return false;
    }
    if (spk_proj_b80.size() != (size_t) kMelChannels) {
        LOG_ERROR("Token2Mel.infer_one_chunk_ane_: spk_proj shape mismatch (got %zu expect %d)\n",
                  spk_proj_b80.size(), (int) kMelChannels);
        return false;
    }

    // ---- Step 2: 准备 batch=2 (CFG cond+uncond) 输入 ----
    // mu_b2: [mu; 0]   spks_b2: [spk_proj; 0]   cond_b2: 全 0 (与 inference_chunk 内 ggml_scale(mu,0) 一致)
    std::vector<float> mu_b2(batch_xmcf, 0.0f);
    std::memcpy(mu_b2.data(), mu_bct.data(), one_xmcf * sizeof(float));
    std::vector<float> spks_b2((size_t) kAneB * (size_t) kMelChannels, 0.0f);
    std::memcpy(spks_b2.data(), spk_proj_b80.data(), (size_t) kMelChannels * sizeof(float));
    const std::vector<float> cond_b2(batch_xmcf, 0.0f);

    // ---- Step 3: attn_mask (B=2, T=56, T+max_cache=656)  fp32 additive ----
    const int chunk_T = kAneChunkSize;
    const int total_K = kAneChunkSize + kAneMaxCacheLen;
    std::vector<float> mask_b2((size_t) kAneB * (size_t) chunk_T * (size_t) total_K, kAneAttnMaskBigNeg);
    const int valid = std::min(ane_valid_cache_len_, (int) kAneMaxCacheLen);
    for (int b = 0; b < kAneB; ++b) {
        for (int t = 0; t < chunk_T; ++t) {
            float * row = mask_b2.data() + ((size_t) b * (size_t) chunk_T + (size_t) t) * (size_t) total_K;
            for (int k = 0; k < chunk_T + valid; ++k) {
                row[k] = 0.0f;
            }
        }
    }

    // ---- Step 4: x_init = z (跨 chunk 顺序消费 noise) ----
    // 每个会话一个 generator（种子 42），所有 chunk 顺序消费。
    // **不要在每个 chunk 重置 seed**，否则每帧 x_init
    // 都是同一组随机数，TTS 输出会出现"重音节/卡字"（每帧像新句子起头）。
    std::vector<float> x_b1(one_xmcf);
    {
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (size_t i = 0; i < one_xmcf; ++i) {
            x_b1[i] = config_.temperature * dist(ane_noise_gen_);
        }
    }

    // ---- Step 5: cosine t_span ----
    std::vector<float> t_span((size_t) config_.n_timesteps + 1);
    for (int i = 0; i <= config_.n_timesteps; ++i) {
        const double u = (double) i / (double) config_.n_timesteps;
        t_span[(size_t) i] = (float) (1.0 - std::cos(u * 0.5 * M_PI));
    }

    // ---- Step 6: Euler ODE × n_timesteps，每步调一次 ANE ----
    std::vector<float> x_b2(batch_xmcf);
    std::vector<float> t_b2((size_t) kAneB);
    std::vector<float> feat_b2(batch_xmcf);
    const size_t cnn_elems = (size_t) kAneDepth * (size_t) kAneB * 1024ull * 2ull;
    const size_t att_elems = (size_t) kAneDepth * (size_t) kAneB * (size_t) kAneNumHeads
                            * (size_t) kAneMaxCacheLen * (2ull * (size_t) kAneHeadDim);
    std::vector<float> cnn_out(cnn_elems);
    std::vector<float> att_out(att_elems);

    float t_scalar = t_span[0];
    float dt       = t_span[1] - t_span[0];

    {
        omni::flow::profile::ScopeTimer _t("t2m.ane.dit");
        for (int step = 1; step <= config_.n_timesteps; ++step) {
            std::memcpy(x_b2.data(),             x_b1.data(), one_xmcf * sizeof(float));
            std::memcpy(x_b2.data() + one_xmcf,  x_b1.data(), one_xmcf * sizeof(float));
            t_b2[0] = t_scalar;
            t_b2[1] = t_scalar;

            int rc = t2w_dit_predict(
                (t2w_dit_handle_t) ane_handle_,
                x_b2.data(), mu_b2.data(), t_b2.data(), spks_b2.data(), cond_b2.data(),
                ane_cnn_caches_[(size_t) step - 1].data(),
                ane_att_caches_[(size_t) step - 1].data(),
                mask_b2.data(),
                feat_b2.data(), cnn_out.data(), att_out.data());
            if (rc != 0) {
                LOG_ERROR("Token2Mel.infer_one_chunk_ane_: t2w_dit_predict failed rc=%d at step=%d\n",
                          rc, step);
                return false;
            }

            // CFG + Euler step：dphi = (1+cfg)*cond - cfg*uncond； x = x + dt*dphi
            const float k1 = 1.0f + kAneCfgRate;
            const float k2 = kAneCfgRate;
            for (size_t i = 0; i < one_xmcf; ++i) {
                const float dphi = k1 * feat_b2[i] - k2 * feat_b2[one_xmcf + i];
                x_b1[i] = x_b1[i] + dt * dphi;
            }

            t_scalar += dt;
            if (step < config_.n_timesteps) {
                dt = t_span[(size_t) step + 1] - t_scalar;
            }

            std::swap(ane_cnn_caches_[(size_t) step - 1], cnn_out);
            std::swap(ane_att_caches_[(size_t) step - 1], att_out);
        }
    }

    // ---- Step 7: x_b1 (B=1, C=80, T=56) row-major mem[c][t] → mel_bct ----
    // 非 last_chunk：strip 末尾 kPreLookahead*2 = 6 mel frames（lookahead 区会跟下一个 chunk
    //                开头重复），只保留前 kChunkMain*2 = 50 frames，跟 baseline GGUF 输出语义一致。
    // last_chunk：保留全部 kAneChunkSize = 56 frames。
    constexpr int kMelMain      = kChunkMain * 2;        // 50
    constexpr int kMelLookahead = kPreLookahead * 2;     // 6
    static_assert(kMelMain + kMelLookahead == kAneChunkSize,
                  "ANE chunk size must equal main+lookahead mel frames");
    const int n_out_mel = last_chunk ? (int) kAneChunkSize : kMelMain;
    mel_bct.resize((size_t) kMelChannels * (size_t) n_out_mel);
    for (int c = 0; c < (int) kMelChannels; ++c) {
        std::memcpy(mel_bct.data() + (size_t) c * (size_t) n_out_mel,
                    x_b1.data()    + (size_t) c * (size_t) kAneChunkSize,
                    (size_t) n_out_mel * sizeof(float));
    }

    ane_valid_cache_len_ = std::min(ane_valid_cache_len_ + (int) kAneChunkSize, (int) kAneMaxCacheLen);
    return true;
#endif
}

void Token2Mel::append_bct_along_time(const std::vector<float> & src_bct,
                                      int64_t                    B,
                                      int64_t                    C,
                                      std::vector<float> &       dst_bct_inout) {
    if (B <= 0 || C <= 0) {
        return;
    }
    if (src_bct.empty()) {
        return;
    }

    const int64_t src_T = (int64_t) src_bct.size() / (B * C);
    if (src_T <= 0) {
        return;
    }

    const int64_t dst_T = dst_bct_inout.empty() ? 0 : (int64_t) dst_bct_inout.size() / (B * C);

    std::vector<float> next((size_t) (B * C * (dst_T + src_T)));

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t c = 0; c < C; ++c) {
            float * dst = next.data() + (size_t) b * (size_t) C * (size_t) (dst_T + src_T) +
                          (size_t) c * (size_t) (dst_T + src_T);
            if (!dst_bct_inout.empty()) {
                const float * src0 =
                    dst_bct_inout.data() + (size_t) b * (size_t) C * (size_t) dst_T + (size_t) c * (size_t) dst_T;
                std::memcpy(dst, src0, (size_t) dst_T * sizeof(float));
            }
            const float * src1 =
                src_bct.data() + (size_t) b * (size_t) C * (size_t) src_T + (size_t) c * (size_t) src_T;
            std::memcpy(dst + (size_t) dst_T, src1, (size_t) src_T * sizeof(float));
        }
    }

    dst_bct_inout.swap(next);
}

bool Token2Mel::push_tokens(const int32_t * tokens, int64_t n_tokens, bool is_final, std::vector<float> & mel_bct_out) {
    // 用于将tokens补齐并推理一次(必要时按n_tokens裁剪输出T)
    mel_bct_out.clear();
    if (!ensure_ready_for_infer()) {
        std::fprintf(stderr, "[t2m] push_tokens: not ready (n=%lld final=%d)\n", (long long) n_tokens, (int) is_final);
        return false;
    }

    if (n_tokens < 0 || n_tokens > kDt) {
        LOG_ERROR( "Token2Mel.push_tokens: expected 0 < n_tokens <= %d, got %lld\n", (int) kDt,
                     (long long) n_tokens);
        return false;
    }
    if (n_tokens == 0) {
        if (config_.version == T2WVersion::O45) { return true; }
        if (!is_final) { return false; }
        flowStreamCacheHost unused;
        return runner_.inference_chunk(nullptr, 1, 0, spk_bc_.data(), kSpkDim, true, cache_in_, config_.n_timesteps,
                                       config_.temperature, mel_bct_out, unused);
    }
    if (!tokens) { return false; }
    if (config_.version == T2WVersion::O5) {
        if (!is_final && n_tokens <= kPreLookahead) { return false; }
        for (int64_t i = 0; i < n_tokens; ++i) {
            if (tokens[i] < 0 || tokens[i] >= 6561) { return false; }
        }
        if (std::getenv("OMNI_T2W_ANE_PROBE") && ane_handle_) {
            static bool once = false;
            if (!once) {
                once = true;
                std::vector<float> mu_probe, spk_probe;
                flowStreamCacheHost cache_probe;
                const bool ok = runner_.inference_chunk_encoder_only(
                    tokens, 1, (int64_t) kDt, spk_bc_.data(), kSpkDim,
                    /*last_chunk=*/true, cache_in_, mu_probe, spk_probe, cache_probe);
                fprintf(stderr,
                        "[t2w-ane-probe] ok=%d mu=%zu (T=%zu) spk=%zu "
                        "in_att_ne=%zu in_cnn_ne=%zu out_att_ne=%zu out_cnn_ne=%zu\n",
                        (int) ok, mu_probe.size(), mu_probe.size() / (size_t) kMelChannels,
                        spk_probe.size(),
                        cache_in_.estimator_att_ne.size(), cache_in_.estimator_cnn_ne.size(),
                        cache_probe.estimator_att_ne.size(), cache_probe.estimator_cnn_ne.size());
                for (size_t i = 0; i < cache_in_.estimator_att_ne.size(); ++i) {
                    fprintf(stderr, "[t2w-ane-probe]   in_att_ne[%zu]=%lld\n", i,
                            (long long) cache_in_.estimator_att_ne[i]);
                }
                for (size_t i = 0; i < cache_probe.estimator_att_ne.size(); ++i) {
                    fprintf(stderr, "[t2w-ane-probe]   out_att_ne[%zu]=%lld\n", i,
                            (long long) cache_probe.estimator_att_ne[i]);
                }
                fflush(stderr);
            }
        }
        return infer_one_chunk(std::vector<int32_t>(tokens, tokens + n_tokens), is_final, mel_bct_out);
    }

    std::vector<int32_t> chunk_bt((size_t) kDt, kPadToken);
    if (tokens && n_tokens > 0) {
        std::memcpy(chunk_bt.data(), tokens, (size_t) n_tokens * sizeof(int32_t));
    }

    std::vector<float> mel_chunk_bct;
    const bool ok = (backend_kind_ == Backend::ANE)
                        ? infer_one_chunk_ane_(chunk_bt, is_final, mel_chunk_bct)
                        : infer_one_chunk(chunk_bt, is_final, mel_chunk_bct);
    if (!ok) {
        return false;
    }

    if (n_tokens > 0) {
        const int64_t B           = 1;
        const int64_t C           = kMelChannels;
        const int64_t T           = (int64_t) mel_chunk_bct.size() / (B * C);
        const int64_t max_valid_T = n_tokens * 2;
        const int64_t valid_T     = std::min<int64_t>(T, max_valid_T);
        if (valid_T < T && valid_T > 0) {
            std::vector<float> cropped((size_t) B * (size_t) C * (size_t) valid_T);
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t c = 0; c < C; ++c) {
                    const float * src =
                        mel_chunk_bct.data() + (size_t) b * (size_t) C * (size_t) T + (size_t) c * (size_t) T;
                    float * dst =
                        cropped.data() + (size_t) b * (size_t) C * (size_t) valid_T + (size_t) c * (size_t) valid_T;
                    std::memcpy(dst, src, (size_t) valid_T * sizeof(float));
                }
            }
            mel_chunk_bct.swap(cropped);
        }
    }

    append_bct_along_time(mel_chunk_bct, 1, kMelChannels, mel_bct_out);

    return true;
}

void Token2Mel::reset_stream() {
    runner_.reset_stream();
    stream_started_ = false;
    spk_bc_.clear();
    cache_in_.clear();
    // ANE 模式：重置 per-timestep cache（不释放 ane_handle_，可复用）
    ane_cnn_caches_.clear();
    ane_att_caches_.clear();
    ane_spk_proj_b2_80_.clear();
    ane_valid_cache_len_ = 0;
}

bool Token2MelSession::init_from_prompt_bundle(const std::string & encoder_gguf,
                                               const std::string & flow_matching_gguf,
                                               const std::string & flow_extra_gguf,
                                               const std::string & device,
                                               int                 threads,
                                               const std::string & prompt_bundle_dir,
                                               const T2WConfig & config) {
    // 初始化会话方式1：读取prompt_bundle并执行setup_cache，用于后续feed_*流式推理。
    reset();
    if (!t2m.load_model(encoder_gguf, flow_matching_gguf, flow_extra_gguf, device, threads, "", config)) {
        return false;
    }

    Token2Mel::PromptBundle pb;
    if (!Token2Mel::load_prompt_bundle_dir(prompt_bundle_dir, pb)) {
        return false;
    }

    if (!t2m.start_stream_with_prompt(pb)) {
        return false;
    }

    return true;
}

bool Token2MelSession::init_from_prompt_cache_gguf(const std::string & encoder_gguf,
                                                   const std::string & flow_matching_gguf,
                                                   const std::string & flow_extra_gguf,
                                                   const std::string & device,
                                                   int                 threads,
                                                   const std::string & prompt_cache_gguf_path,
                                                   const T2WConfig & config) {
    // 初始化会话方式2（从方式1或方式2选自其中一个即可，推荐方式2直接加载gguf）：从prompt_cache.gguf恢复缓存并开始流式推理，跳过prompt_bundle与setup_cache计算。
    reset();
    if (!t2m.load_model(encoder_gguf, flow_matching_gguf, flow_extra_gguf, device, threads, "", config)) {
        return false;
    }
    if (!t2m.start_stream_with_prompt_cache_gguf(prompt_cache_gguf_path)) {
        return false;
    }
    return true;
}

bool Token2MelSession::feed_tokens(const int32_t *      tokens,
                                   int64_t              n_tokens,
                                   bool                 is_final,
                                   std::vector<float> & mel_bct_out) {
    // 流式接口（如果难以确定输入）：追加tokens并按25外加prelook-token窗口推理，输出mel为BCT(f32)且累积多段。
    mel_bct_out.clear();
    if (tokens && n_tokens > 0) {
        pending_.insert(pending_.end(), tokens, tokens + n_tokens);
    }

    while ((int64_t) pending_.size() >= Token2Mel::kDt) {
        std::vector<int32_t> window(pending_.begin(), pending_.begin() + Token2Mel::kDt);
        std::vector<float>   mel_call;
        if (!t2m.push_tokens(window, false, mel_call)) {
            return false;
        }
        Token2Mel::append_bct_along_time(mel_call, 1, Token2Mel::kMelChannels, mel_bct_out);

        pending_.erase(pending_.begin(), pending_.begin() + Token2Mel::kChunkMain);
    }

    if (is_final) {
        if (!pending_.empty()) {
            std::vector<float> mel_call;
            if (!t2m.push_tokens(pending_.data(), (int64_t) pending_.size(), true, mel_call)) {
                return false;
            }
            Token2Mel::append_bct_along_time(mel_call, 1, Token2Mel::kMelChannels, mel_bct_out);
            pending_.clear();
        } else {
        }
    }

    return true;
}

bool Token2MelSession::feed_window(const int32_t *      tokens,
                                   int64_t              n_tokens,
                                   bool                 is_final,
                                   std::vector<float> & mel_bct_out) {
    // 窗口接口（预期是外部输入和内部消费逻辑一致，外面传几个，内部使用几个）：外部提供<=25 tokens + prelook，每次调用只推理一次并返回该次mel（已完成读入python前转置）(BCT,f32)
    mel_bct_out.clear();

    return t2m.push_tokens(tokens, n_tokens, is_final, mel_bct_out);
}

void Token2MelSession::reset() {
    pending_.clear();
    t2m.reset_stream();
}

namespace token2wav_utils {

void append_bt_along_time_b1(const std::vector<float> & src_bt, std::vector<float> & dst_bt_inout) {
    if (src_bt.empty()) {
        return;
    }
    const size_t dst_n = dst_bt_inout.size();
    dst_bt_inout.resize(dst_n + src_bt.size());
    std::memcpy(dst_bt_inout.data() + dst_n, src_bt.data(), src_bt.size() * sizeof(float));
}

void crop_bct_tail_b1(const std::vector<float> & in_bct,
                      int64_t                    C,
                      int64_t                    T,
                      int64_t                    keep_T,
                      std::vector<float> &       out_bct) {
    out_bct.clear();
    if (C <= 0 || T <= 0 || keep_T <= 0) {
        return;
    }
    keep_T = std::min<int64_t>(keep_T, T);
    if ((int64_t) in_bct.size() != C * T) {
        return;
    }
    out_bct.resize((size_t) C * (size_t) keep_T);
    for (int64_t c = 0; c < C; ++c) {
        const float * src = in_bct.data() + (size_t) c * (size_t) T + (size_t) (T - keep_T);
        float *       dst = out_bct.data() + (size_t) c * (size_t) keep_T;
        std::memcpy(dst, src, (size_t) keep_T * sizeof(float));
    }
}

void crop_t_tail_b1(const std::vector<float> & in_bt, int64_t keep_T, std::vector<float> & out_bt) {
    out_bt.clear();
    if (keep_T <= 0 || in_bt.empty()) {
        return;
    }
    const int64_t T = (int64_t) in_bt.size();
    keep_T          = std::min<int64_t>(keep_T, T);
    out_bt.resize((size_t) keep_T);
    const float * src = in_bt.data() + (size_t) (T - keep_T);
    std::memcpy(out_bt.data(), src, (size_t) keep_T * sizeof(float));
}

void ensure_hamming_window_2n(int64_t n, std::vector<float> & window_out) {
    // Hamming window for overlap-add crossfade.
    window_out.clear();
    if (n <= 0) {
        return;
    }
    const int64_t N     = 2 * n;
    const double  denom = (N > 1) ? (double) (N - 1) : 1.0;
    const double  pi    = std::acos(-1.0);

    window_out.resize((size_t) N);
    for (int64_t i = 0; i < N; ++i) {
        const double a         = 2.0 * pi * (double) i / denom;
        window_out[(size_t) i] = (float) (0.54 - 0.46 * std::cos(a));
    }
}

void fade_in_out_b1(std::vector<float> &       wave_inout,
                    const std::vector<float> & prev_tail,
                    const std::vector<float> & window_2n,
                    int64_t                    n) {
    if (n <= 0) {
        return;
    }
    if ((int64_t) prev_tail.size() < n || (int64_t) wave_inout.size() < n || (int64_t) window_2n.size() < 2 * n) {
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        wave_inout[(size_t) i] =
            wave_inout[(size_t) i] * window_2n[(size_t) i] + prev_tail[(size_t) i] * window_2n[(size_t) (i + n)];
    }
}

}  // namespace token2wav_utils

t2w_weights::~t2w_weights() {
    // voc loader does not own the backend: release the weight buffer (loader
    // destructor) before freeing the device it was allocated on. The flow side
    // backend belongs to flowGGUFModelLoader and is released in the same order.
    voc.reset();
    if (voc_backend) {
        ggml_backend_free(voc_backend);
        voc_backend = nullptr;
    }
}

namespace {
// Load the whole weight set on one device pair (single attempt, no device
// fallback). Each component's compute backend must be on the same device as its
// weight buffer, so flow and vocoder switch together. Returns nullptr on failure.
std::shared_ptr<t2w_weights> t2w_weights_load_on(const std::string & encoder_gguf,
                                                 const std::string & flow_matching_gguf,
                                                 const std::string & flow_extra_gguf,
                                                 const std::string & vocoder_gguf,
                                                 const std::string & dev_token2mel,
                                                 const std::string & dev_vocoder) {
    auto w = std::make_shared<t2w_weights>();
    w->version            = T2WVersion::O45;
    w->config             = T2WConfig::deployment_defaults(T2WVersion::O45);
    w->encoder_path       = encoder_gguf;
    w->flow_matching_path = flow_matching_gguf;
    w->flow_extra_path    = flow_extra_gguf;
    w->vocoder_path       = vocoder_gguf;
    w->device_token2mel   = dev_token2mel;
    w->device_vocoder     = dev_vocoder;

    // flow/encoder weights (fused QKV is prepared inside load_from_gguf).
    {
        auto flow = std::make_shared<flowGGUFModelLoader>();
        if (!flow->load_from_gguf(encoder_gguf, flow_matching_gguf, flow_extra_gguf, dev_token2mel)) {
            LOG_ERROR( "t2w_weights_load: failed to load flow/encoder weights\n");
            return nullptr;
        }
        w->flow_buffer_bytes = flow->buffer_bytes();
        w->flow              = std::move(flow);
        std::fprintf(stderr, "t2w_weights: flow/encoder weights loaded once (%.2f MiB) on %s\n",
                     w->flow_buffer_bytes / (1024.0 * 1024.0), dev_token2mel.c_str());
    }

    // vocoder weights.
    {
        ggml_backend_t vbackend = omni_init_t2w_backend(dev_vocoder);
        if (!vbackend) {
            LOG_ERROR( "t2w_weights_load: failed to init vocoder weight backend\n");
            return nullptr;
        }
        auto voc = std::make_shared<omni::vocoder::hifigan2::hg2_gguf_model_loader>();
        if (!voc->hg_gguf_model_loader_load_from_file(vocoder_gguf, vbackend)) {
            LOG_ERROR( "t2w_weights_load: failed to load vocoder gguf: %s\n", vocoder_gguf.c_str());
            ggml_backend_free(vbackend);
            return nullptr;
        }
        w->voc          = std::move(voc);
        w->voc_backend  = vbackend;
        w->voc_buffer_bytes = w->voc->buf_weights ? ggml_backend_buffer_get_size(w->voc->buf_weights) : 0;
        std::fprintf(stderr, "t2w_weights: vocoder weights loaded once (%.2f MiB) on %s\n",
                     w->voc_buffer_bytes / (1024.0 * 1024.0), dev_vocoder.c_str());
    }
    return w;
}
}  // namespace

std::shared_ptr<t2w_weights> t2w_weights_load(const std::string & encoder_gguf,
                                              const std::string & flow_matching_gguf,
                                              const std::string & flow_extra_gguf,
                                              const std::string & vocoder_gguf,
                                              const std::string & device_token2mel,
                                              const std::string & device_vocoder,
                                              const std::string & prompt_cache_gguf) {
    // Vocoder device policy when the caller leaves it empty: CUDA builds follow
    // the token2mel device; other builds use CPU (the vocoder is small ops and
    // Metal kernel dispatch costs more than the compute). OMNI_VOC_DEVICE wins.
    std::string voc_dev = device_vocoder;
    if (voc_dev.empty()) {
        if (const char * e = std::getenv("OMNI_VOC_DEVICE"); e && e[0] != '\0') {
            voc_dev = e;
        } else {
#ifdef GGML_USE_CUDA
            voc_dev = device_token2mel;
#else
            voc_dev = "cpu";
#endif
        }
    }

    // Device fallback is the T2W load policy: if the target device fails the
    // whole set is retried on CPU once.
    auto w = t2w_weights_load_on(encoder_gguf, flow_matching_gguf, flow_extra_gguf, vocoder_gguf,
                                 device_token2mel, voc_dev);
    if (w == nullptr && (device_token2mel != "cpu" || voc_dev != "cpu")) {
        std::fprintf(stderr,
                     "t2w_weights: warning: init on %s/%s failed, falling back to cpu for both components\n",
                     device_token2mel.c_str(), voc_dev.c_str());
        w = t2w_weights_load_on(encoder_gguf, flow_matching_gguf, flow_extra_gguf, vocoder_gguf, "cpu", "cpu");
    }
    if (w == nullptr) {
        std::fprintf(stderr, "t2w_weights: warning: weights unavailable, T2W disabled\n");
        return nullptr;
    }

    // Read-only prompt voice template: sessions copy it into their own stream
    // cache. Failure only warns; sessions can recompute it from the bundle.
    if (!prompt_cache_gguf.empty()) {
        int64_t B    = 0;
        std::vector<float> spk;
        if (t2m_load_prompt_cache_gguf(prompt_cache_gguf, w->prompt_cache, spk, B) && B == 1) {
            w->prompt_cache.n_timesteps = w->config.n_timesteps;
            w->prompt_spk_bc            = std::move(spk);
            w->has_prompt_cache         = true;
            w->prompt_n_timesteps       = w->config.n_timesteps;
            w->prompt_temperature       = w->config.temperature;
            std::fprintf(stderr, "t2w_weights: prompt voice template loaded from %s\n", prompt_cache_gguf.c_str());
        } else {
            std::fprintf(stderr, "t2w_weights: warning: no usable prompt template in %s\n", prompt_cache_gguf.c_str());
        }
    }
    return w;
}

std::shared_ptr<t2w_weights> t2w_weights_load_o5(const std::string & encoder_gguf,
                                                 const std::string & flow_matching_gguf,
                                                 const std::string & flow_extra_gguf,
                                                 const std::string & vocoder_gguf,
                                                 const std::string & device_token2mel,
                                                 const std::string & device_vocoder,
                                                 const std::string & prompt_cache_gguf,
                                                 const T2WConfig &   config) {
    if (config.version != T2WVersion::O5) {
        LOG_ERROR("t2w_weights_load_o5: config is not O5\n");
        return nullptr;
    }
    std::string voc_dev = device_vocoder;
    if (voc_dev.empty()) {
        if (const char * e = std::getenv("OMNI_VOC_DEVICE"); e && e[0] != '\0') {
            voc_dev = e;
        } else {
#ifdef GGML_USE_CUDA
            voc_dev = device_token2mel;
#else
            voc_dev = "cpu";
#endif
        }
    }

    constexpr int kThreads = 8;
    auto load_on = [&](const std::string & dev_t2m, const std::string & dev_voc) -> std::shared_ptr<t2w_weights> {
        auto w = std::make_shared<t2w_weights>();
        w->version            = T2WVersion::O5;
        w->config             = config;
        w->encoder_path       = encoder_gguf;
        w->flow_matching_path = flow_matching_gguf;
        w->flow_extra_path    = flow_extra_gguf;
        w->vocoder_path       = vocoder_gguf;
        w->device_token2mel   = dev_t2m;
        w->device_vocoder     = dev_voc;
        auto flow = std::make_shared<flowGGUFModelLoader>();
        if (!flow->load_from_gguf(encoder_gguf, flow_matching_gguf, flow_extra_gguf, dev_t2m)) {
            LOG_ERROR("t2w_weights_load_o5: failed to load flow/encoder weights\n");
            return nullptr;
        }
        w->flow_buffer_bytes = flow->buffer_bytes();
        w->flow              = std::move(flow);
        w->causal            = omni::vocoder::causal_hift_weights_load(vocoder_gguf, dev_voc, kThreads);
        if (!w->causal) {
            LOG_ERROR("t2w_weights_load_o5: failed to load causal HiFT weights: %s\n", vocoder_gguf.c_str());
            return nullptr;
        }
        std::fprintf(stderr, "t2w_weights: O5 flow/encoder weights loaded once (%.2f MiB) on %s, causal HiFT on %s\n",
                     w->flow_buffer_bytes / (1024.0 * 1024.0), dev_t2m.c_str(), dev_voc.c_str());
        return w;
    };

    auto w = load_on(device_token2mel, voc_dev);
    if (w == nullptr && (device_token2mel != "cpu" || voc_dev != "cpu")) {
        std::fprintf(stderr, "t2w_weights: warning: O5 init on %s/%s failed, falling back to cpu for both components\n",
                     device_token2mel.c_str(), voc_dev.c_str());
        w = load_on("cpu", "cpu");
    }
    if (w == nullptr) {
        std::fprintf(stderr, "t2w_weights: warning: O5 weights unavailable, T2W disabled\n");
        return nullptr;
    }

    // Voice template: O5 steps/temperature come from the config only (same as
    // the self-loading path), and the template n_timesteps follows it.
    int64_t B = 0;
    std::vector<float> spk;
    if (!prompt_cache_gguf.empty() &&
        t2m_load_prompt_cache_gguf(prompt_cache_gguf, w->prompt_cache, spk, B) && B == 1) {
        w->prompt_cache.n_timesteps = config.n_timesteps;
        w->prompt_spk_bc            = std::move(spk);
        w->has_prompt_cache         = true;
        w->prompt_n_timesteps       = config.n_timesteps;
        w->prompt_temperature       = config.temperature;
        w->o5_flow_base             = std::make_shared<O5SharedFlowBase>();
        w->o5_flow_base->source     = &w->prompt_cache;
        std::fprintf(stderr, "t2w_weights: O5 prompt voice template loaded from %s\n", prompt_cache_gguf.c_str());
    } else {
        std::fprintf(stderr, "t2w_weights: warning: no usable O5 prompt template in %s\n", prompt_cache_gguf.c_str());
    }
    return w;
}

bool Token2Wav::load_models(const std::string & encoder_gguf,
                            const std::string & flow_matching_gguf,
                            const std::string & flow_extra_gguf,
                            const std::string & vocoder_gguf,
                            const std::string & device_token2mel,
                            const std::string & device_vocoder,
                            const std::string & coreml_model_path,
                            const T2WConfig & config,
                            const std::string & trt_vocoder_engine) {
    reset_stream();
    models_loaded_ = false;
    causal_runner_.reset();

    // TRT vocoder is not wired on this branch.
    (void) trt_vocoder_engine;

    constexpr int kDefaultThreads = 8;
    if (!t2m_.load_model(encoder_gguf, flow_matching_gguf, flow_extra_gguf, device_token2mel, kDefaultThreads,
                         coreml_model_path, config)) {
        LOG_ERROR( "Token2Wav.load_models: Token2Mel.load_model failed\n");
        models_loaded_ = false;
        return false;
    }
    flow_mem_mark("after t2m load_model(encoder+fm)");
    if (config.version == T2WVersion::O5) {
        if (!causal_model_.load(vocoder_gguf, device_vocoder, kDefaultThreads)) { models_loaded_ = false; return false; }
        causal_runner_ = std::make_unique<omni::vocoder::BoundedVocoderRunner>(causal_model_);
        flow_mem_mark("after vocoder load");
    } else if (!voc_model_.voc_hg2_model_init_from_gguf(vocoder_gguf, device_vocoder, kDefaultThreads)) {
        LOG_ERROR( "Token2Wav.load_models: voc_hg2_model_init_from_gguf failed\n");
        models_loaded_ = false;
        return false;
    }

    voc_runner_.model = &voc_model_;
    models_loaded_    = true;
    return true;
}

bool Token2Wav::load_models_from_weights(std::shared_ptr<t2w_weights> w, const std::string & coreml_model_path) {
    reset_stream();
    models_loaded_ = false;
    causal_runner_.reset();
    if (!w) {
        LOG_ERROR( "Token2Wav.load_models_from_weights: shared weights not loaded\n");
        return false;
    }

    constexpr int kDefaultThreads = 8;
    if (!t2m_.init_from_weights(w, kDefaultThreads, coreml_model_path, w->config)) {
        LOG_ERROR( "Token2Wav.load_models_from_weights: Token2Mel.init_from_weights failed\n");
        models_loaded_ = false;
        return false;
    }
    if (w->version == T2WVersion::O5) {
        if (!w->causal) {
            LOG_ERROR("Token2Wav.load_models_from_weights: O5 causal HiFT weights missing\n");
            models_loaded_ = false;
            return false;
        }
        if (!causal_model_.init_from_weights(w->causal, w->device_vocoder, kDefaultThreads)) {
            LOG_ERROR("Token2Wav.load_models_from_weights: causal HiFT exec init failed\n");
            models_loaded_ = false;
            return false;
        }
        causal_runner_ = std::make_unique<omni::vocoder::BoundedVocoderRunner>(causal_model_);
    } else {
        if (!w->voc ||
            !voc_model_.voc_hg2_model_init_from_weights(w->voc, w->device_vocoder, kDefaultThreads)) {
            LOG_ERROR( "Token2Wav.load_models_from_weights: vocoder exec init failed\n");
            models_loaded_ = false;
            return false;
        }
    }

    voc_runner_.model = &voc_model_;
    models_loaded_    = true;
    return true;
}

bool Token2Wav::start_stream_with_prompt_cache_gguf(const std::string & prompt_cache_gguf_path) {
    first_chunk_ = true;
    reset_fc_turn_state_();
    if (causal_runner_) { causal_runner_->reset(); }
    voc_mel_cache_bct_.clear();
    voc_cache_source_bt1_.clear();
    voc_Tc_ = 0;
    voc_speech_cache_bt_.clear();
    token2wav_utils::ensure_hamming_window_2n((int64_t) kSourceCacheLen, voc_speech_window_);

    if (!models_loaded_) {
        LOG_ERROR( "Token2Wav.start_stream_with_prompt_cache_gguf: models not loaded\n");
        return false;
    }

    if (!t2m_.start_stream_with_prompt_cache_gguf(prompt_cache_gguf_path)) {
        LOG_ERROR(
            "Token2Wav.start_stream_with_prompt_cache_gguf: Token2Mel.start_stream_with_prompt_cache_gguf failed\n");
        return false;
    }
    return true;
}

bool Token2Wav::start_stream_with_prompt(const Token2Mel::PromptBundle & prompt) {
    first_chunk_ = true;
    reset_fc_turn_state_();
    if (causal_runner_) { causal_runner_->reset(); }
    voc_mel_cache_bct_.clear();
    voc_cache_source_bt1_.clear();
    voc_Tc_ = 0;
    voc_speech_cache_bt_.clear();
    token2wav_utils::ensure_hamming_window_2n((int64_t) kSourceCacheLen, voc_speech_window_);

    if (!models_loaded_) {
        LOG_ERROR( "Token2Wav.start_stream_with_prompt: models not loaded\n");
        return false;
    }

    if (!t2m_.start_stream_with_prompt(prompt)) {
        LOG_ERROR( "Token2Wav.start_stream_with_prompt: Token2Mel.start_stream_with_prompt failed\n");
        return false;
    }
    return true;
}

bool Token2Wav::start_stream_with_prompt_template(const flowStreamCacheHost & prompt_cache,
                                                  const std::vector<float> & spk_bc) {
    // Explicitly initialize all stream caches for a new session; do not rely on
    // leftover state after the previous turn's is_final.
    voc_mel_cache_bct_.clear();
    voc_cache_source_bt1_.clear();
    voc_Tc_ = 0;
    voc_speech_cache_bt_.clear();
    token2wav_utils::ensure_hamming_window_2n((int64_t) kSourceCacheLen, voc_speech_window_);
    first_chunk_ = true;
    reset_fc_turn_state_();
    if (causal_runner_) { causal_runner_->reset(); }

    if (!models_loaded_) {
        LOG_ERROR( "Token2Wav.start_stream_with_prompt_template: models not loaded\n");
        return false;
    }

    if (!t2m_.start_stream_with_host_cache(prompt_cache, spk_bc)) {
        LOG_ERROR( "Token2Wav.start_stream_with_prompt_template: Token2Mel.start_stream_with_host_cache failed\n");
        return false;
    }
    return true;
}

bool Token2Wav::push_tokens_window(const int32_t *      tokens,
                                   int64_t              n_tokens,
                                   bool                 is_final,
                                   std::vector<float> & wave_bt_out,
                                   int64_t &            out_T_audio) {
    wave_bt_out.clear();
    out_T_audio = 0;

    if (!models_loaded_) {
        LOG_ERROR( "Token2Wav.push_tokens_window: models not loaded\n");
        return false;
    }

    if (n_tokens < 0 || n_tokens > Token2Mel::kDt) {
        LOG_ERROR( "Token2Wav.push_tokens_window: expected 0 <= n_tokens <= %d, got %lld\n",
                     (int) Token2Mel::kDt, (long long) n_tokens);
        return false;
    }
    if (version() == T2WVersion::O5 && causal_runner_->finalized()) {
        return is_final && n_tokens == 0;
    }

    using clock = std::chrono::steady_clock;
    const auto    t_total0 = clock::now();
    const int64_t cid      = profile_call_id_++;
    const bool    is_first = (cid == 0);

    std::vector<float> mel_bct;
    duplex_phase::Slot phase(1);
    if (version() == T2WVersion::O5) phase.enter(1);
    const auto         t_t2m0 = clock::now();
    if (!t2m_.push_tokens(tokens, n_tokens, is_final, mel_bct)) {
        LOG_ERROR("Token2Wav.push_tokens_window: Token2Mel.push_tokens failed\n");
        return false;
    }
    const auto   t_t2m1  = clock::now();
    const double t2m_ms  = std::chrono::duration<double, std::milli>(t_t2m1 - t_t2m0).count();

    if (version() == T2WVersion::O5 && prefix_mel_floor_frames_ > 0 && !mel_bct.empty()) {
        const int64_t C = (int64_t) Token2Mel::kMelChannels;
        const int64_t T = (int64_t) mel_bct.size() / C;
        const int64_t frames = std::min<int64_t>(prefix_mel_floor_frames_, T);
        if (frames > 0) {
            for (int64_t c = 0; c < C; ++c) {
                float * row = mel_bct.data() + (size_t) c * (size_t) T;
                const float low = *std::min_element(row, row + T);
                std::fill(row, row + frames, low);
            }
            prefix_mel_floor_frames_ -= (int) frames;
        }
    }

    if (version() == T2WVersion::O5) {
        phase.enter(2);
        const auto voc_start = clock::now();
        if (!causal_runner_->stream(mel_bct, is_final, wave_bt_out)) {
            std::fprintf(stderr, "[voc] stream failed: mel=%zu final=%d\n", mel_bct.size(), (int) is_final);
            std::fflush(stderr);
            return false;
        }
        const auto voc_end = clock::now();
        phase.leave();
        duplex_phase::log("t2w start=%.3f mel=%.2f voc_start=%.3f voc=%.2f wait=%.2f timeout=%d final=%d n=%lld",
            std::chrono::duration<double, std::milli>(t_t2m0.time_since_epoch()).count(), t2m_ms,
            std::chrono::duration<double, std::milli>(voc_start.time_since_epoch()).count(),
            std::chrono::duration<double, std::milli>(voc_end-voc_start).count(), phase.wait, int(phase.timeout),
            int(is_final), (long long)n_tokens);
        if (fc_turn_armed_ && notch_half_ > 0 && !wave_bt_out.empty()) {
            const int64_t before = gate_pos_;
            const int64_t n      = (int64_t) wave_bt_out.size();
            if (before < notch_centre_ + notch_half_ && before + n > notch_centre_ - notch_half_) {
                const double centre = (double) notch_centre_;
                const double half   = (double) notch_half_;
                for (int64_t i = 0; i < n; ++i) {
                    const double pos  = (double) (before + i);
                    double       dist = std::fabs(pos - centre) / half;
                    dist              = dist < 1.0 ? dist : 1.0;
                    const double gain = 0.5 - 0.5 * std::cos(3.14159265358979323846 * dist);
                    wave_bt_out[(size_t) i] = (float) ((double) wave_bt_out[(size_t) i] * gain);
                }
            }
            gate_pos_ += n;
        } else if (fc_turn_armed_) {
            gate_pos_ += (int64_t) wave_bt_out.size();
        }
        if (first_chunk_ && !wave_bt_out.empty()) {
            first_chunk_ = false;
            if (!is_final) { wave_bt_out.insert(wave_bt_out.begin(), 3840, 0.0f); }
        }
        out_T_audio = wave_bt_out.size();
        profile::record_ms("token2mel", t2m_ms);
        profile::record_ms("vocoder", std::chrono::duration<double, std::milli>(voc_end - voc_start).count());
        profile::record_ms("total", std::chrono::duration<double, std::milli>(clock::now() - t_total0).count());
        profile::record_audio_samples(out_T_audio, kSampleRate);
        return true;
    }

    if (mel_bct.empty()) {
        const double total_ms = std::chrono::duration<double, std::milli>(clock::now() - t_total0).count();
        omni::flow::profile::record_ms("token2mel", t2m_ms, is_first);
        omni::flow::profile::record_ms("vocoder", 0.0, is_first);
        omni::flow::profile::record_ms("total", total_ms, is_first);
        if (omni::flow::profile::verbose()) {
            std::fprintf(stderr,
                         "[timing] call=%lld%s tokens=%lld final=%d token2mel=%.3fms vocoder=%.3fms total=%.3fms\n",
                         (long long) cid, is_first ? "(first)" : "", (long long) n_tokens, (int) is_final, t2m_ms,
                         0.0, total_ms);
        }
        return true;
    }
    if (mel_bct.size() % (size_t) Token2Mel::kMelChannels != 0) {
        LOG_ERROR( "Token2Wav.push_tokens_window: invalid mel size (not divisible by 80)\n");
        return false;
    }

    std::vector<float> mel_in_bct = voc_mel_cache_bct_;
    Token2Mel::append_bct_along_time(mel_bct, 1, Token2Mel::kMelChannels, mel_in_bct);

    const int64_t T_mel = (int64_t) mel_in_bct.size() / (int64_t) Token2Mel::kMelChannels;

    std::vector<float> out_source_bt1;
    int64_t            out_T_source = 0;
    const auto t_voc0 = clock::now();
    if (!voc_runner_.voc_hg2_runner_eval_stream(mel_in_bct, T_mel, voc_cache_source_bt1_, voc_Tc_, wave_bt_out,
                                                out_T_audio, out_source_bt1, out_T_source)) {
        LOG_ERROR( "Token2Wav.push_tokens_window: voc_hg2_runner_eval_stream failed\n");
        return false;
    }
    const auto t_voc1 = clock::now();

    if (!voc_speech_cache_bt_.empty()) {
        token2wav_utils::fade_in_out_b1(wave_bt_out, voc_speech_cache_bt_, voc_speech_window_, (int64_t) kSourceCacheLen);
    }

    {
        const int64_t      C       = Token2Mel::kMelChannels;
        const int64_t      T_total = (int64_t) mel_in_bct.size() / C;
        std::vector<float> next_mel_cache;
        token2wav_utils::crop_bct_tail_b1(mel_in_bct, C, T_total, (int64_t) kMelCacheLen, next_mel_cache);
        voc_mel_cache_bct_.swap(next_mel_cache);
    }

    {
        std::vector<float> next_source_cache;
        token2wav_utils::crop_t_tail_b1(out_source_bt1, (int64_t) kSourceCacheLen, next_source_cache);
        voc_cache_source_bt1_.swap(next_source_cache);
        voc_Tc_ = (int64_t) voc_cache_source_bt1_.size();
    }

    {
        std::vector<float> next_speech_cache;
        token2wav_utils::crop_t_tail_b1(wave_bt_out, (int64_t) kSourceCacheLen, next_speech_cache);
        voc_speech_cache_bt_.swap(next_speech_cache);
    }

    if (!is_final && (int64_t) wave_bt_out.size() > (int64_t) kSourceCacheLen) {
        wave_bt_out.resize(wave_bt_out.size() - (size_t) kSourceCacheLen);
        out_T_audio = (int64_t) wave_bt_out.size();
    }

    const double voc_ms   = std::chrono::duration<double, std::milli>(t_voc1 - t_voc0).count();
    const double total_ms = std::chrono::duration<double, std::milli>(clock::now() - t_total0).count();

    omni::flow::profile::record_ms("token2mel", t2m_ms, is_first);
    omni::flow::profile::record_ms("vocoder", voc_ms, is_first);
    omni::flow::profile::record_ms("total", total_ms, is_first);
    omni::flow::profile::record_audio_samples((int64_t) out_T_audio, (int32_t) Token2Wav::kSampleRate);

    if (omni::flow::profile::verbose()) {
        std::fprintf(
            stderr,
            "[timing] call=%lld%s tokens=%lld final=%d token2mel=%.3fms vocoder=%.3fms total=%.3fms audio=%lld\n",
            (long long) cid, is_first ? "(first)" : "", (long long) n_tokens, (int) is_final, t2m_ms, voc_ms, total_ms,
            (long long) out_T_audio);
    }

    return true;
}

void Token2Wav::reset_stream() {
    t2m_.reset_stream();
    voc_mel_cache_bct_.clear();
    voc_cache_source_bt1_.clear();
    voc_Tc_ = 0;
    voc_speech_cache_bt_.clear();
    voc_speech_window_.clear();
    if (causal_runner_) { causal_runner_->reset(); }
    first_chunk_ = true;
    reset_fc_turn_state_();
}

bool Token2Wav::begin_turn() {
    if (version() != T2WVersion::O5 || !causal_runner_ || !t2m_.begin_turn()) { return false; }
    causal_runner_->reset();
    first_chunk_ = true;
    reset_fc_turn_state_();
    return true;
}

void Token2Wav::configure_fc_turn_start(int prefix_tokens, int floor_frames, double notch_half_ms) {
    if (prefix_tokens <= 0) {
        fc_prefix_tokens_    = 0;
        fc_mel_floor_frames_ = 0;
        fc_notch_half_ms_    = 0.0;
        reset_fc_turn_state_();
        return;
    }
    fc_prefix_tokens_    = prefix_tokens;
    fc_mel_floor_frames_ = std::min(std::max(floor_frames, 0), 2 * prefix_tokens);
    const double prefix_ms = prefix_tokens * 40.0;
    if (notch_half_ms > prefix_ms) {
        LOG_ERROR("Token2Wav.configure_fc_turn_start: seam notch half width %.3f ms exceeds the %.0f ms silence "
                  "prefix, notch disabled\n", notch_half_ms, prefix_ms);
        fc_notch_half_ms_ = 0.0;
    } else {
        fc_notch_half_ms_ = notch_half_ms > 0.0 ? notch_half_ms : 0.0;
    }
}

void Token2Wav::arm_fc_turn_start() {
    fc_turn_armed_           = fc_prefix_tokens_ > 0;
    prefix_mel_floor_frames_ = fc_turn_armed_ ? fc_mel_floor_frames_ : 0;
    gate_pos_                = 0;
    notch_centre_ = fc_turn_armed_ ? (int64_t) 2 * fc_prefix_tokens_ * (int64_t) kSamplesPerMel : 0;
    notch_half_   = fc_turn_armed_ ? (int64_t) std::llround(fc_notch_half_ms_ * 24.0) : 0;
}

void Token2Wav::reset_fc_turn_state_() {
    fc_turn_armed_           = false;
    prefix_mel_floor_frames_ = 0;
    gate_pos_                = 0;
}

void Token2Wav::set_cuda_graphs(bool enabled) {
    t2m_.set_cuda_graphs(enabled);
    causal_model_.set_cuda_graphs(enabled);
}

void Token2Wav::set_reference_vocoder_noise(std::vector<float> noise) {
    if (causal_runner_) { causal_runner_->set_reference_noise(std::move(noise)); }
}

bool Token2Wav::snapshot(Snapshot & out) const {
    if (!causal_runner_ || !t2m_.snapshot(out.flow)) { return false; }
    out.vocoder = causal_runner_->state();
    out.first_chunk = first_chunk_;
    out.fc_turn_armed           = fc_turn_armed_;
    out.prefix_mel_floor_frames = prefix_mel_floor_frames_;
    out.gate_pos                = gate_pos_;
    out.notch_centre            = notch_centre_;
    out.notch_half              = notch_half_;
    return true;
}

bool Token2Wav::restore(const Snapshot & state) {
    if (!causal_runner_ || state.flow.finalized != state.vocoder.finalized) { return false; }
    auto previous = causal_runner_->state();
    if (!causal_runner_->restore(state.vocoder)) { return false; }
    if (!t2m_.restore(state.flow)) { causal_runner_->restore(previous); return false; }
    first_chunk_ = state.first_chunk;
    fc_turn_armed_           = state.fc_turn_armed;
    prefix_mel_floor_frames_ = state.prefix_mel_floor_frames;
    gate_pos_                = state.gate_pos;
    notch_centre_            = state.notch_centre;
    notch_half_              = state.notch_half;
    return true;
}

}  // namespace flow
}  // namespace omni
