#include "omni-impl.h"
#include "vision.h"
#include "vision-attention.h"
#include "vision-window.h"

// Preloaded CoreML encoder handle; defined here so both omni_init and vision_init see it.
void * g_preloaded_encoder = nullptr;

// vtrace writes to stderr and OMNI_TRACE_FILE when set.
#if defined(__GNUC__) || defined(__clang__)
#define OMNI_PRINTF_LIKE(fmt_idx, arg_idx) __attribute__((format(printf, fmt_idx, arg_idx)))
#else
#define OMNI_PRINTF_LIKE(fmt_idx, arg_idx)
#endif
static void vtrace(const char * fmt, ...) OMNI_PRINTF_LIKE(1, 2);

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#if defined(ENABLE_COREML)
#include "coreml/omni_coreml.h"
#if defined(ENABLE_COREML)
#include "clip_coreml/clip_coreml.h"
#include <chrono>
#endif
#endif

#if defined(ENABLE_TRT_VISION)
#include "trt/omni_trt.h"
#endif

#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <unordered_set>
#include <vector>
#include <sstream>
#include <cinttypes>
#include <limits>
#include <array>
#include <numeric>
#include <functional>


struct omni_logger_state vision_g_logger_state = {GGML_LOG_LEVEL_CONT, omni_log_callback_default, NULL};

enum ffn_op_type {
    FFN_GELU,
    FFN_GELU_ERF,
    FFN_SILU,
    FFN_GELU_QUICK,
};

enum norm_type {
    NORM_TYPE_NORMAL,
    NORM_TYPE_RMS,
};

//
// vision layers
//
struct vision_hparams {
    int32_t image_size;
    int32_t patch_size;
    int32_t n_embd;
    int32_t n_ff;
    int32_t projection_dim;
    int32_t n_head;
    int32_t n_layer;
    // idefics3
    int32_t preproc_image_size = 0;
    int32_t proj_scale_factor = 0;

    float image_mean[3];
    float image_std[3];

    // for models using dynamic image size, we need to have a smaller image size to warmup
    // otherwise, user will get OOM everytime they load the model
    int32_t warmup_image_size = 0;

    ffn_op_type ffn_op = FFN_GELU;

    float eps = 1e-6;
    float rope_theta = 0.0;

    std::vector<vision_image_size> image_res_candidates; // for llava-uhd style models
    int32_t image_crop_resolution;
    std::unordered_set<int32_t> vision_feature_layer;
    int32_t attn_window_size = 0;
    int32_t n_wa_pattern = 0;
    int32_t spatial_merge_size = 0;

    // legacy;
    int minicpmv_version = 0;
    int32_t minicpmv_query_num = 0;         // MiniCPM-V query number
    int minicpmv_max_slice_nums = 0;
    int32_t insert_layer_id = 0;            // MiniCPM-o-5_5 ViT merger insertion layer
};

struct vision_layer {
    // attention
    ggml_tensor * k_w = nullptr;
    ggml_tensor * k_b = nullptr;
    ggml_tensor * q_w = nullptr;
    ggml_tensor * q_b = nullptr;
    ggml_tensor * v_w = nullptr;
    ggml_tensor * v_b = nullptr;

    ggml_tensor * o_w = nullptr;
    ggml_tensor * o_b = nullptr;

    ggml_tensor * k_norm = nullptr;
    ggml_tensor * q_norm = nullptr;

    // layernorm 1
    ggml_tensor * ln_1_w = nullptr;
    ggml_tensor * ln_1_b = nullptr;

    ggml_tensor * ff_up_w = nullptr;
    ggml_tensor * ff_up_b = nullptr;
    ggml_tensor * ff_gate_w = nullptr;
    ggml_tensor * ff_gate_b = nullptr;
    ggml_tensor * ff_down_w = nullptr;
    ggml_tensor * ff_down_b = nullptr;

    // layernorm 2
    ggml_tensor * ln_2_w = nullptr;
    ggml_tensor * ln_2_b = nullptr;

    // layer scale (no bias)
    ggml_tensor * ls_1_w = nullptr;
    ggml_tensor * ls_2_w = nullptr;
};

struct vision_model {
    omni_model_type model_type = MiniCPM_o;
    vision_hparams hparams;

    // embeddings
    ggml_tensor * patch_embeddings = nullptr;
    ggml_tensor * patch_bias = nullptr;
    ggml_tensor * position_embeddings = nullptr;

    ggml_tensor * pre_ln_w = nullptr;
    ggml_tensor * pre_ln_b = nullptr;

    std::vector<vision_layer> layers;

    ggml_tensor * post_ln_w;
    ggml_tensor * post_ln_b;

    ggml_tensor * projection; // TODO: rename it to fc (fully connected layer)
    ggml_tensor * mm_fc_w;
    ggml_tensor * mm_fc_b;
    ggml_tensor * mm_ffn_up_w = nullptr;
    ggml_tensor * mm_ffn_up_b = nullptr;
    ggml_tensor * mm_ffn_down_w = nullptr;
    ggml_tensor * mm_ffn_down_b = nullptr;
    ggml_tensor * mm_input_norm_w = nullptr;
    ggml_tensor * mm_input_norm_b = nullptr;

    // MINICPMV projection
    ggml_tensor * mm_model_pos_embed_k = nullptr;
    ggml_tensor * mm_model_query = nullptr;
    ggml_tensor * mm_model_proj = nullptr;
    ggml_tensor * mm_model_kv_proj = nullptr;
    ggml_tensor * mm_model_attn_q_w = nullptr;
    ggml_tensor * mm_model_attn_q_b = nullptr;
    ggml_tensor * mm_model_attn_k_w = nullptr;
    ggml_tensor * mm_model_attn_k_b = nullptr;
    ggml_tensor * mm_model_attn_v_w = nullptr;
    ggml_tensor * mm_model_attn_v_b = nullptr;
    ggml_tensor * mm_model_attn_o_w = nullptr;
    ggml_tensor * mm_model_attn_o_b = nullptr;
    ggml_tensor * mm_model_ln_q_w = nullptr;
    ggml_tensor * mm_model_ln_q_b = nullptr;
    ggml_tensor * mm_model_ln_kv_w = nullptr;
    ggml_tensor * mm_model_ln_kv_b = nullptr;
    ggml_tensor * mm_model_ln_post_w = nullptr;
    ggml_tensor * mm_model_ln_post_b = nullptr;

    // MiniCPM-o-5_5 ViT merger (ported from the MiniCPM-V 4.6 vision tower)
    ggml_tensor * vit_merger_ln1_w     = nullptr;
    ggml_tensor * vit_merger_ln1_b     = nullptr;
    ggml_tensor * vit_merger_attn_q_w  = nullptr;
    ggml_tensor * vit_merger_attn_q_b  = nullptr;
    ggml_tensor * vit_merger_attn_k_w  = nullptr;
    ggml_tensor * vit_merger_attn_k_b  = nullptr;
    ggml_tensor * vit_merger_attn_v_w  = nullptr;
    ggml_tensor * vit_merger_attn_v_b  = nullptr;
    ggml_tensor * vit_merger_attn_o_w  = nullptr;
    ggml_tensor * vit_merger_attn_o_b  = nullptr;
    ggml_tensor * vit_merger_ds_ln_w   = nullptr;
    ggml_tensor * vit_merger_ds_ln_b   = nullptr;
    ggml_tensor * vit_merger_ds_up_w   = nullptr;
    ggml_tensor * vit_merger_ds_up_b   = nullptr;
    ggml_tensor * vit_merger_ds_down_w = nullptr;
    ggml_tensor * vit_merger_ds_down_b = nullptr;

};

// Owner of the read-only vision weights: the vision_model tensors, tensor
// metadata, data ctx and weight buffer are loaded once; execution contexts
// borrow these tensors. backend is the device the weight buffer is allocated on
// and lives as long as the weights. The CoreML path only keeps hparams and the
// host position table here.
struct vision_weights {
    vision_model model;

    gguf_context_ptr ctx_gguf;
    ggml_context_ptr ctx_data;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_buffer_ptr buf;

    size_t buffer_size = 0;  // weight buffer bytes, for the "loaded once" log

    // Host copy of the learned position table (CoreML path).
    std::vector<float> pos_table;   // [nps * nps * dim]
    int pos_table_nps = 0;          // bucket table side
    int pos_table_dim = 0;          // ViT width

    vision_weights(vision_context_params & ctx_params) {
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!backend_cpu) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        if (ctx_params.use_gpu) {
            auto backend_name = std::getenv("Omni_BACKEND_DEVICE");
            if (backend_name != nullptr) {
                backend = ggml_backend_init_by_name(backend_name, nullptr);
                if (!backend) {
                    LOG_WRN("%s: Warning: Failed to initialize \"%s\" backend, falling back to default GPU backend\n", __func__, backend_name);
                }
            }
            if (!backend) {
                backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
                backend = backend ? backend : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
            }
        }

        if (backend) {
            LOG_INF("%s: vision weights using %s backend\n", __func__, ggml_backend_name(backend));
        } else {
            backend = backend_cpu;
            LOG_INF("%s: vision weights using CPU backend\n", __func__);
        }
    }

    ~vision_weights() {
        ggml_backend_free(backend);
        if (backend != backend_cpu) {
            ggml_backend_free(backend_cpu);
        }
    }
};

// Execution ctx: borrows vision_weights tensors and creates its own backend,
// sched, compute buffer and per-session slicing/batch configuration.
struct vision_ctx {
    // Weight owner: the shared path keeps it external (owns_weights=false);
    // the vision_init entry creates and destroys its own (true).
    vision_weights * weights = nullptr;
    bool owns_weights = false;

    // Alias of weights->model so graph code keeps using ctx->model.
    vision_model & model;

    std::vector<uint8_t> buf_compute_meta;

    std::vector<ggml_backend_t> backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;

    int max_nodes = 8192;
    
    // 🔧 [高清模式] 运行时覆盖 max_slice_nums，-1 表示使用模型默认值
    int max_slice_nums_override = -1;

    // 🔧 [batch encode 开关] 是否对多个尺寸相同的 slice 启用批量编码优化。
    // 默认 false（关闭）—— 该优化只在大图/高清高刷等 slice 数较多时收益明显，
    // 并非通用场景，因此需要显式开启。
    bool batch_encode = false;

    // Serializes encodes on this vision_ctx (see vision_encode_mutex()).
    std::mutex encode_mtx;

    // CoreML / ANE model path
    std::string coreml_model_path;

    // CoreML encoder handle; when set the ggml tower weights and graph buffers are skipped.
    void * coreml_model = nullptr;

    // Fixed strip capacity in patches (not grid edge).
    int coreml_fixed_grid = 0;   // patch count

    // Encoder shapes read from metadata.json; model loads lazily on first encode.
    int coreml_capacity = 0;   // patches
    int coreml_tokens   = 0;
    int coreml_embed    = 0;
    int coreml_pos_dim  = 0;
    // 0 = CPU+ANE, 1 = CPU+GPU, 2 = CoreML auto.
    int coreml_units    = 0;
    // Exported patch grid (columns x rows); 0 means ggml path.
    int coreml_grid_w   = 0;
    int coreml_grid_h   = 0;
    bool coreml_deferred = false;

    // TensorRT engine path
    std::string trt_engine_path;

    ggml_backend_sched_ptr sched;

    // for debugging
    bool debug_graph = false;
    std::vector<ggml_tensor *> debug_print_tensors;

    vision_ctx(vision_context_params & ctx_params, vision_weights * w)
            : weights(w), model(w->model) {
        debug_graph = std::getenv("Omni_DEBUG_GRAPH") != nullptr;
        fprintf(stderr, "[trace] ctx: cpu backend init\n"); fflush(stderr);
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!backend_cpu) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        fprintf(stderr, "[trace] ctx: cpu backend ok\n"); fflush(stderr);
        if (ctx_params.use_gpu) {
            auto backend_name = std::getenv("Omni_BACKEND_DEVICE");
            if (backend_name != nullptr) {
                backend = ggml_backend_init_by_name(backend_name, nullptr);
                if (!backend) {
                    LOG_WRN("%s: Warning: Failed to initialize \"%s\" backend, falling back to default GPU backend\n", __func__, backend_name);
                }
            }
            if (!backend) {
                backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
                backend = backend ? backend : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
            }
        }

        if (backend) {
            LOG_INF("%s: vision using %s backend\n", __func__, ggml_backend_name(backend));
            backend_ptrs.push_back(backend);
            backend_buft.push_back(ggml_backend_get_default_buffer_type(backend));
        } else {
            backend = backend_cpu;
            fprintf(stderr, "[trace] ctx: using cpu backend\n"); fflush(stderr);
        }

        fprintf(stderr, "[trace] ctx: pushing backends\n"); fflush(stderr);
        backend_ptrs.push_back(backend_cpu);
        backend_buft.push_back(ggml_backend_get_default_buffer_type(backend_cpu));
        fprintf(stderr, "[trace] ctx: backends pushed\n"); fflush(stderr);

        // No graph scheduler is needed when the CoreML encoder handles the tower.
        if (!ctx_params.coreml_model_path || !ctx_params.coreml_model_path[0]) {
            sched.reset(
                ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), 8192, false, true)
            );
        }
        fprintf(stderr, "[trace] ctx: constructor done\n"); fflush(stderr);
    }

    ~vision_ctx() {
        ggml_backend_free(backend);
        if (backend != backend_cpu) {
            ggml_backend_free(backend_cpu);
        }
    }

    // this function is added so that we don't change too much of the existing code
    omni_model_type model_type() const {
        return model.model_type;
    }
};

static bool is_minicpm_o_5(const vision_model & model) {
    return model.model_type == MiniCPM_o_5;
}

struct vision_graph {
    vision_ctx * ctx;
    const vision_model & model;
    const vision_hparams & hparams;

    const vision_image_f32 & img; // reference image (all batched images must share dimensions)
    const int batch_size;

    const int patch_size;
    const int n_patches_x;
    const int n_patches_y;
    const int n_patches;
    const int n_embd;
    const int n_head;
    const int d_head;
    const int n_layer;
    const float eps;
    const float kq_scale;

    ggml_context_ptr ctx0_ptr;
    ggml_context * ctx0;
    ggml_cgraph * gf;

    vision_graph(vision_ctx * ctx, const vision_image_f32 & img, int batch_size = 1) :
            ctx(ctx),
            model(ctx->model),
            hparams(model.hparams),
            img(img),
            batch_size(batch_size),
            patch_size(hparams.patch_size),
            n_patches_x(img.nx / patch_size),
            n_patches_y(img.ny / patch_size),
            n_patches(n_patches_x * n_patches_y),
            n_embd(hparams.n_embd),
            n_head(hparams.n_head),
            d_head(n_embd / n_head),
            n_layer(hparams.n_layer),
            eps(hparams.eps),
            kq_scale(1.0f / sqrtf((float)d_head)) {
        struct ggml_init_params params = {
            /*.mem_size   =*/ ctx->buf_compute_meta.size(),
            /*.mem_buffer =*/ ctx->buf_compute_meta.data(),
            /*.no_alloc   =*/ true,
        };
        ctx0_ptr.reset(ggml_init(params));
        ctx0 = ctx0_ptr.get();
        gf = ggml_new_graph_custom(ctx0, ctx->max_nodes, false);
    }

    ggml_cgraph * build_minicpmv() {
        const int n_pos = n_patches;

        // position embeddings for the projector (not for ViT)
        // keep as [n_output_dim, n_pos, 1] even for batch>1, ggml_add broadcasts
        int n_output_dim = vision_n_mmproj_embd(ctx);
        ggml_tensor * pos_embed = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_output_dim, n_pos, 1);
        ggml_set_name(pos_embed, "pos_embed");
        ggml_set_input(pos_embed);

        // for selecting learned pos embd, used by ViT
        struct ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pos);
        ggml_set_name(positions, "positions");
        ggml_set_input(positions);

        ggml_tensor * learned_pos_embd = ggml_get_rows(ctx0, model.position_embeddings, positions);

        ggml_tensor * inp = build_inp();
        ggml_tensor * embeddings = build_vit(
                                inp, n_patches,
                                NORM_TYPE_NORMAL,
                                hparams.ffn_op,
                                learned_pos_embd,
                                nullptr);
        // embeddings shape: [n_embd, n_patches] (batch=1) or [n_embd, n_patches, batch_size] (batch>1)

        // resampler projector (it is just another transformer)

        ggml_tensor * q = model.mm_model_query;
        ggml_tensor * v = ggml_mul_mat(ctx0, model.mm_model_kv_proj, embeddings);

        // norm
        q = build_norm(q, model.mm_model_ln_q_w, model.mm_model_ln_q_b, NORM_TYPE_NORMAL, eps, -1);
        v = build_norm(v, model.mm_model_ln_kv_w, model.mm_model_ln_kv_b, NORM_TYPE_NORMAL, eps, -1);

        // k = v + pos_embed (pos_embed broadcasts over batch dim)
        ggml_tensor * k = ggml_add(ctx0, v, pos_embed);

        // attention
        {
            int n_embd = vision_n_mmproj_embd(ctx);
            const int d_head = 128;
            int n_head = n_embd/d_head;
            int num_query = ctx->model.hparams.minicpmv_query_num;
            ggml_tensor * Q = ggml_add(ctx0,
                ggml_mul_mat(ctx0, model.mm_model_attn_q_w, q),
                model.mm_model_attn_q_b);
            ggml_tensor * K = ggml_add(ctx0,
                ggml_mul_mat(ctx0, model.mm_model_attn_k_w, k),
                model.mm_model_attn_k_b);
            ggml_tensor * V = ggml_add(ctx0,
                ggml_mul_mat(ctx0, model.mm_model_attn_v_w, v),
                model.mm_model_attn_v_b);

            Q = ggml_reshape_3d(ctx0, Q, d_head, n_head, num_query);
            if (batch_size > 1) {
                K = ggml_reshape_4d(ctx0, K, d_head, n_head, n_pos, batch_size);
                V = ggml_reshape_4d(ctx0, V, d_head, n_head, n_pos, batch_size);
                // Q has no batch dim (shared query), expand via repeat for mul_mat broadcast compatibility
                ggml_tensor * Q_target = ggml_new_tensor_4d(ctx0, Q->type, d_head, n_head, num_query, batch_size);
                Q = ggml_repeat(ctx0, Q, Q_target);
            } else {
                K = ggml_reshape_3d(ctx0, K, d_head, n_head, n_pos);
                V = ggml_reshape_3d(ctx0, V, d_head, n_head, n_pos);
            }

            cb(Q, "resampler_Q", -1);
            cb(K, "resampler_K", -1);
            cb(V, "resampler_V", -1);

            const float resampler_kq_scale = 1.0f / sqrtf((float)d_head);  

            embeddings = build_attn(
                model.mm_model_attn_o_w,
                model.mm_model_attn_o_b,
                Q, K, V, nullptr, resampler_kq_scale, -1);
            cb(embeddings, "resampler_attn_out", -1);
        }
        // layernorm
        embeddings = build_norm(embeddings, model.mm_model_ln_post_w, model.mm_model_ln_post_b, NORM_TYPE_NORMAL, eps, -1);

        // projection
        embeddings = ggml_mul_mat(ctx0, model.mm_model_proj, embeddings);

        // build the graph
        ggml_build_forward_expand(gf, embeddings);

        return gf;
    }

    // ViT graph for MiniCPM-o-5_5: SigLIP-style ViT with an inserted window-attention
    // merger (2x2 spatial downsample) at hparams.insert_layer_id, followed by the
    // remaining ViT layers on the downsampled tokens and a final 2x2 downsample
    // merger that projects into the LLM embedding space.
    // Structure originally introduced in MiniCPM-V 4.6 (PROJECTOR_TYPE_MINICPMV4_6
    // in upstream llama.cpp / tools/mtmd); reused here for MiniCPM-o-5_5.
    ggml_cgraph * build_minicpm_o_5() {
        GGML_ASSERT(n_patches_x % 4 == 0 && n_patches_y % 4 == 0);
        const int insert_lid = hparams.insert_layer_id;
        GGML_ASSERT(insert_lid >= 0 && insert_lid < n_layer);
        const int n_pos      = n_patches;
        const int half_h     = n_patches_y / 2;
        const int half_w     = n_patches_x / 2;
        const int n_ds       = half_h * half_w;
        const int qh         = half_h / 2;
        const int qw         = half_w / 2;
        const int n_ds2      = qh * qw;

        auto add_i32_input = [&](const char * name, int n) {
            ggml_tensor * t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
            ggml_set_name(t, name);
            ggml_set_input(t);
            return t;
        };

        // position indices for ViT learned positional embeddings
        ggml_tensor * positions = add_i32_input("positions", n_pos);
        ggml_tensor * learned_pos_embd = ggml_get_rows(ctx0, model.position_embeddings, positions);

        // ViT merger window reorder indices + block-diagonal mask
        // (mask layout follows qwen2vl: -inf except for 4x4 blocks on the diagonal,
        // so each window-major group of 4 tokens only attends to itself)
        // TODO: when vision graph gains flash-attn support, cast mask to F16 here
        //       (see llama.cpp tools/mtmd/models/minicpmv.cpp::clip_graph_minicpmv4_6::build)
        ggml_tensor * vit_merger_window_idx     = add_i32_input("vit_merger_window_idx", n_pos);
        ggml_tensor * vit_merger_inv_window_idx = add_i32_input("vit_merger_inv_window_idx", n_pos);
        const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(ctx->backend));
        const int64_t mask_span = reg == ggml_backend_reg_by_name("MTL") ?
                omni::vision_window::mask_span(n_pos, d_head, batch_size) : n_pos;
        ggml_tensor * vit_merger_window_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, mask_span, mask_span);
        ggml_set_name(vit_merger_window_mask, "vit_merger_window_mask");
        ggml_set_input(vit_merger_window_mask);

        // ViT merger 2x2 downsample gather indices
        ggml_tensor * vit_merger_ds_idx_0 = add_i32_input("vit_merger_ds_idx_0", n_ds);
        ggml_tensor * vit_merger_ds_idx_1 = add_i32_input("vit_merger_ds_idx_1", n_ds);
        ggml_tensor * vit_merger_ds_idx_2 = add_i32_input("vit_merger_ds_idx_2", n_ds);
        ggml_tensor * vit_merger_ds_idx_3 = add_i32_input("vit_merger_ds_idx_3", n_ds);

        // final merger 2x2 downsample gather indices
        ggml_tensor * merger_ds_idx_0 = add_i32_input("merger_ds_idx_0", n_ds2);
        ggml_tensor * merger_ds_idx_1 = add_i32_input("merger_ds_idx_1", n_ds2);
        ggml_tensor * merger_ds_idx_2 = add_i32_input("merger_ds_idx_2", n_ds2);
        ggml_tensor * merger_ds_idx_3 = add_i32_input("merger_ds_idx_3", n_ds2);

        // patch embedding + positional embedding
        ggml_tensor * inp = build_inp();
        inp = ggml_add(ctx0, inp, learned_pos_embd);
        cb(inp, "pos_embed", -1);

        ggml_tensor * inpL = inp;
        if (model.pre_ln_w) {
            inpL = build_norm(inpL, model.pre_ln_w, model.pre_ln_b, NORM_TYPE_NORMAL, eps, -1);
            cb(inpL, "pre_ln", -1);
        }

        // ViT layers 0..insert_layer_id (inclusive)
        // Mirrors the separate-qkv path of build_vit() so the two manually
        // unrolled segments around the ViT merger read like build_vit() expansions.
        for (int il = 0; il <= insert_lid; il++) {
            auto & layer = model.layers[il];
            ggml_tensor * cur = inpL;

            cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, eps, il);
            cb(cur, "layer_inp_normed", il);

            {
                ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.q_w, cur);
                if (layer.q_b) {
                    Qcur = ggml_add(ctx0, Qcur, layer.q_b);
                }
                ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.k_w, cur);
                if (layer.k_b) {
                    Kcur = ggml_add(ctx0, Kcur, layer.k_b);
                }
                ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.v_w, cur);
                if (layer.v_b) {
                    Vcur = ggml_add(ctx0, Vcur, layer.v_b);
                }

                Qcur = ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
                Kcur = ggml_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);
                Vcur = ggml_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos);
                cb(Qcur, "Qcur", il);
                cb(Kcur, "Kcur", il);
                cb(Vcur, "Vcur", il);

                cur = build_attn(layer.o_w, layer.o_b, Qcur, Kcur, Vcur, nullptr, kq_scale, il);
                cb(cur, "attn_out", il);
            }

            if (layer.ls_1_w) {
                cur = ggml_mul(ctx0, cur, layer.ls_1_w);
                cb(cur, "attn_out_scaled", il);
            }
            cur = ggml_add(ctx0, cur, inpL);
            inpL = cur;
            cb(cur, "ffn_inp", il);

            cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, eps, il);
            cb(cur, "ffn_inp_normed", il);

            cur = build_ffn(cur, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b,
                            layer.ff_down_w, layer.ff_down_b, hparams.ffn_op, il);
            cb(cur, "ffn_out", il);

            if (layer.ls_2_w) {
                cur = ggml_mul(ctx0, cur, layer.ls_2_w);
                cb(cur, "ffn_out_scaled", il);
            }
            cur = ggml_add(ctx0, inpL, cur);
            cb(cur, "layer_out", il);

            inpL = cur;
        }

        // ViT merger: window self-attention
        // Tokens are reordered to window-major (4 tokens per window are contiguous),
        // and a block-diagonal mask restricts attention to within each window. This
        // mirrors the qwen2vl windowed-attention pattern so build_attn() can pick the
        // flash-attention path when available.
        {
            ggml_tensor * residual = inpL;
            ggml_tensor * cur = build_norm(inpL,
                model.vit_merger_ln1_w, model.vit_merger_ln1_b,
                NORM_TYPE_NORMAL, eps, -1);
            cb(cur, "vit_merger_attn_inp_normed", -1);

            cur = ggml_get_rows(ctx0, cur, vit_merger_window_idx);
            cb(cur, "vit_merger_window_reorder", -1);

            ggml_tensor * Qcur = ggml_mul_mat(ctx0, model.vit_merger_attn_q_w, cur);
            if (model.vit_merger_attn_q_b) {
                Qcur = ggml_add(ctx0, Qcur, model.vit_merger_attn_q_b);
            }
            ggml_tensor * Kcur = ggml_mul_mat(ctx0, model.vit_merger_attn_k_w, cur);
            if (model.vit_merger_attn_k_b) {
                Kcur = ggml_add(ctx0, Kcur, model.vit_merger_attn_k_b);
            }
            ggml_tensor * Vcur = ggml_mul_mat(ctx0, model.vit_merger_attn_v_w, cur);
            if (model.vit_merger_attn_v_b) {
                Vcur = ggml_add(ctx0, Vcur, model.vit_merger_attn_v_b);
            }

            Qcur = ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
            Kcur = ggml_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);
            Vcur = ggml_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos);
            cb(Qcur, "vit_merger_Qcur", -1);
            cb(Kcur, "vit_merger_Kcur", -1);
            cb(Vcur, "vit_merger_Vcur", -1);

            cur = build_attn(model.vit_merger_attn_o_w, model.vit_merger_attn_o_b,
                             Qcur, Kcur, Vcur, vit_merger_window_mask, kq_scale, -1);
            cb(cur, "vit_merger_attn_out", -1);

            cur = ggml_get_rows(ctx0, cur, vit_merger_inv_window_idx);
            inpL = ggml_add(ctx0, cur, residual);
            cb(inpL, "vit_merger_attn_residual", -1);
        }

        // ViT merger: 2x2 spatial downsample + MLP (4 tokens -> 1)
        {
            ggml_tensor * p0 = ggml_get_rows(ctx0, inpL, vit_merger_ds_idx_0);
            ggml_tensor * p1 = ggml_get_rows(ctx0, inpL, vit_merger_ds_idx_1);
            ggml_tensor * p2 = ggml_get_rows(ctx0, inpL, vit_merger_ds_idx_2);
            ggml_tensor * p3 = ggml_get_rows(ctx0, inpL, vit_merger_ds_idx_3);

            ggml_tensor * mean_res = ggml_add(ctx0, p0, p1);
            mean_res = ggml_add(ctx0, mean_res, p2);
            mean_res = ggml_add(ctx0, mean_res, p3);
            mean_res = ggml_scale(ctx0, mean_res, 0.25f);
            cb(mean_res, "vit_merger_ds_mean_res", -1);

            ggml_tensor * cat = ggml_concat(ctx0, p0, p1, 0);
            cat = ggml_concat(ctx0, cat, p2, 0);
            cat = ggml_concat(ctx0, cat, p3, 0);

            ggml_tensor * cur = build_norm(cat,
                model.vit_merger_ds_ln_w, model.vit_merger_ds_ln_b,
                NORM_TYPE_NORMAL, eps, -1);
            cb(cur, "vit_merger_ds_normed", -1);

            // MiniCPMV4_6ViTWindowAttentionMerger downsample MLP uses gelu_pytorch_tanh (FFN_GELU)
            cur = build_ffn(cur,
                model.vit_merger_ds_up_w,   model.vit_merger_ds_up_b,
                nullptr, nullptr,
                model.vit_merger_ds_down_w, model.vit_merger_ds_down_b,
                FFN_GELU, -1);
            cb(cur, "vit_merger_ds_mlp_out", -1);

            inpL = ggml_add(ctx0, cur, mean_res);
            cb(inpL, "vit_merger_ds_out", -1);
        }

        // ViT layers (insert_layer_id+1)..n_layer-1, operating on the downsampled tokens
        {
            const int64_t n_pos_ds = n_ds;
            for (int il = insert_lid + 1; il < n_layer; il++) {
                auto & layer = model.layers[il];
                ggml_tensor * cur = inpL;

                cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, NORM_TYPE_NORMAL, eps, il);
                cb(cur, "layer_inp_normed", il);

                {
                    ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.q_w, cur);
                    if (layer.q_b) {
                        Qcur = ggml_add(ctx0, Qcur, layer.q_b);
                    }
                    ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.k_w, cur);
                    if (layer.k_b) {
                        Kcur = ggml_add(ctx0, Kcur, layer.k_b);
                    }
                    ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.v_w, cur);
                    if (layer.v_b) {
                        Vcur = ggml_add(ctx0, Vcur, layer.v_b);
                    }

                    Qcur = ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos_ds);
                    Kcur = ggml_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos_ds);
                    Vcur = ggml_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos_ds);
                    cb(Qcur, "Qcur", il);
                    cb(Kcur, "Kcur", il);
                    cb(Vcur, "Vcur", il);

                    cur = build_attn(layer.o_w, layer.o_b, Qcur, Kcur, Vcur, nullptr, kq_scale, il);
                    cb(cur, "attn_out", il);
                }

                if (layer.ls_1_w) {
                    cur = ggml_mul(ctx0, cur, layer.ls_1_w);
                    cb(cur, "attn_out_scaled", il);
                }
                cur = ggml_add(ctx0, cur, inpL);
                inpL = cur;
                cb(cur, "ffn_inp", il);

                cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, NORM_TYPE_NORMAL, eps, il);
                cb(cur, "ffn_inp_normed", il);

                cur = build_ffn(cur, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b,
                                layer.ff_down_w, layer.ff_down_b, hparams.ffn_op, il);
                cb(cur, "ffn_out", il);

                if (layer.ls_2_w) {
                    cur = ggml_mul(ctx0, cur, layer.ls_2_w);
                    cb(cur, "ffn_out_scaled", il);
                }
                cur = ggml_add(ctx0, inpL, cur);
                cb(cur, "layer_out", il);

                inpL = cur;
            }
        }

        if (model.post_ln_w) {
            inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, NORM_TYPE_NORMAL, eps, -1);
            cb(inpL, "post_ln", -1);
        }

        // Final Merger (DownsampleMLP): another 2x2 spatial merge -> projector embedding
        {
            ggml_tensor * p0 = ggml_get_rows(ctx0, inpL, merger_ds_idx_0);
            ggml_tensor * p1 = ggml_get_rows(ctx0, inpL, merger_ds_idx_1);
            ggml_tensor * p2 = ggml_get_rows(ctx0, inpL, merger_ds_idx_2);
            ggml_tensor * p3 = ggml_get_rows(ctx0, inpL, merger_ds_idx_3);

            ggml_tensor * cat = ggml_concat(ctx0, p0, p1, 0);
            cat = ggml_concat(ctx0, cat, p2, 0);
            cat = ggml_concat(ctx0, cat, p3, 0);

            ggml_tensor * cur = build_norm(cat,
                model.mm_input_norm_w, model.mm_input_norm_b,
                NORM_TYPE_NORMAL, eps, -1);
            cb(cur, "merger_normed", -1);

            // MiniCPMV4_6DownsampleMLP uses nn.GELU() (erf-based, FFN_GELU_ERF)
            cur = build_ffn(cur,
                model.mm_ffn_up_w,   model.mm_ffn_up_b,
                nullptr, nullptr,
                model.mm_ffn_down_w, model.mm_ffn_down_b,
                FFN_GELU_ERF, -1);
            cb(cur, "merger_out", -1);

            inpL = cur;
        }

        ggml_build_forward_expand(gf, inpL);
        return gf;
    }

private:
    //
    // utility functions
    //

    void cb(ggml_tensor * cur0, const char * name, int il) const {
        if (ctx->debug_graph) {
            ggml_tensor * cur = ggml_cpy(ctx0, cur0, ggml_dup_tensor(ctx0, cur0));
            std::string cur_name = il >= 0 ? std::string(name) + "_" + std::to_string(il) : name;
            ggml_set_name(cur, cur_name.c_str());
            ggml_set_output(cur);
            ggml_build_forward_expand(gf, cur);
            ctx->debug_print_tensors.push_back(cur);
        }
    }

    // build vision transformer (ViT) cgraph
    // this function should cover most of the models
    // if your model has specific features, you should probably duplicate this function
    ggml_tensor * build_vit(
                ggml_tensor * inp,
                int64_t n_pos,
                norm_type norm_t,
                ffn_op_type ffn_t,
                ggml_tensor * learned_pos_embd,
                std::function<ggml_tensor *(ggml_tensor *, const vision_layer &)> add_pos
            ) {
        if (learned_pos_embd) {
            inp = ggml_add(ctx0, inp, learned_pos_embd);
            cb(inp, "pos_embed", -1);
        }

        ggml_tensor * inpL = inp;

        // pre-layernorm
        if (model.pre_ln_w) {
            inpL = build_norm(inpL, model.pre_ln_w, model.pre_ln_b, norm_t, eps, -1);
            cb(inpL, "pre_ln", -1);
        }

        // loop over layers
        for (int il = 0; il < n_layer; il++) {
            auto & layer = model.layers[il];
            ggml_tensor * cur = inpL; // inpL = residual, cur = hidden_states

            // layernorm1
            cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
            cb(cur, "layer_inp_normed", il);

            // self-attention
            {
                ggml_tensor * Qcur = ggml_mul_mat(ctx0, layer.q_w, cur);
                if (layer.q_b) {
                    Qcur = ggml_add(ctx0, Qcur, layer.q_b);
                }

                ggml_tensor * Kcur = ggml_mul_mat(ctx0, layer.k_w, cur);
                if (layer.k_b) {
                    Kcur = ggml_add(ctx0, Kcur, layer.k_b);
                }

                ggml_tensor * Vcur = ggml_mul_mat(ctx0, layer.v_w, cur);
                if (layer.v_b) {
                    Vcur = ggml_add(ctx0, Vcur, layer.v_b);
                }

                if (layer.q_norm) {
                    Qcur = build_norm(Qcur, layer.q_norm, NULL, norm_t, eps, il);
                    cb(Qcur, "Qcur_norm", il);
                }

                if (layer.k_norm) {
                    Kcur = build_norm(Kcur, layer.k_norm, NULL, norm_t, eps, il);
                    cb(Kcur, "Kcur_norm", il);
                }

                if (batch_size > 1) {
                    Qcur = ggml_reshape_4d(ctx0, Qcur, d_head, n_head, n_pos, batch_size);
                    Kcur = ggml_reshape_4d(ctx0, Kcur, d_head, n_head, n_pos, batch_size);
                    Vcur = ggml_reshape_4d(ctx0, Vcur, d_head, n_head, n_pos, batch_size);
                } else {
                    Qcur = ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
                    Kcur = ggml_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);
                    Vcur = ggml_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos);
                }

                cb(Qcur, "Qcur", il);
                cb(Kcur, "Kcur", il);
                cb(Vcur, "Vcur", il);

                if (add_pos) {
                    Qcur = add_pos(Qcur, layer);
                    Kcur = add_pos(Kcur, layer);
                    cb(Qcur, "Qcur_pos", il);
                    cb(Kcur, "Kcur_pos", il);
                }

                cur = build_attn(layer.o_w, layer.o_b,
                    Qcur, Kcur, Vcur, nullptr, kq_scale, il);
                cb(cur, "attn_out", il);
            }

            if (layer.ls_1_w) {
                cur = ggml_mul(ctx0, cur, layer.ls_1_w);
                cb(cur, "attn_out_scaled", il);
            }

            // re-add the layer input, e.g., residual
            cur = ggml_add(ctx0, cur, inpL);

            inpL = cur; // inpL = residual, cur = hidden_states

            cb(cur, "ffn_inp", il);

            // layernorm2
            cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, norm_t, eps, il);
            cb(cur, "ffn_inp_normed", il);

            // ffn
            cur = build_ffn(cur,
                layer.ff_up_w, layer.ff_up_b,
                layer.ff_gate_w, layer.ff_gate_b,
                layer.ff_down_w, layer.ff_down_b,
                ffn_t, il);

            cb(cur, "ffn_out", il);

            if (layer.ls_2_w) {
                cur = ggml_mul(ctx0, cur, layer.ls_2_w);
                cb(cur, "ffn_out_scaled", il);
            }

            // residual 2
            cur = ggml_add(ctx0, inpL, cur);
            cb(cur, "layer_out", il);

            inpL = cur;
        }

        // post-layernorm
        if (model.post_ln_w) {
            inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, norm_t, eps, -1);
        }
        return inpL;
    }

    // build the input after conv2d (inp_raw --> patches)
    // returns tensor with shape [n_embd, n_patches] (batch=1) or [n_embd, n_patches, batch_size] (batch>1)
    ggml_tensor * build_inp() {
        ggml_tensor * inp_raw = build_inp_raw();
        cb(inp_raw, "inp_raw_copy", -1);
        ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
        if (batch_size > 1) {
            inp = ggml_reshape_3d(ctx0, inp, n_patches, n_embd, batch_size);
        } else {
            inp = ggml_reshape_2d(ctx0, inp, n_patches, n_embd);
        }
        inp = ggml_cont(ctx0, ggml_transpose(ctx0, inp));
        if (model.patch_bias) {
            inp = ggml_add(ctx0, inp, model.patch_bias);
            cb(inp, "patch_bias", -1);
        }
        return inp;
    }

    ggml_tensor * build_inp_raw(int channels = 3) {
        ggml_tensor * inp_raw;
        if (batch_size > 1) {
            inp_raw = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, img.nx, img.ny, channels, batch_size);
        } else {
            inp_raw = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, img.nx, img.ny, channels);
        }
        ggml_set_name(inp_raw, "inp_raw");
        ggml_set_input(inp_raw);
        return inp_raw;
    }

    ggml_tensor * build_norm(
            ggml_tensor * cur,
            ggml_tensor * mw,
            ggml_tensor * mb,
            norm_type type,
            float norm_eps,
            int il) const {

        cur = type == NORM_TYPE_RMS
            ? ggml_rms_norm(ctx0, cur, norm_eps)
            : ggml_norm(ctx0, cur, norm_eps);

        if (mw || mb) {
            cb(cur, "norm", il);
        }

        if (mw) {
            cur = ggml_mul(ctx0, cur, mw);
            if (mb) {
                cb(cur, "norm_w", il);
            }
        }

        if (mb) {
            cur = ggml_add(ctx0, cur, mb);
        }

        return cur;
    }

    ggml_tensor * build_ffn(
            ggml_tensor * cur,
            ggml_tensor * up,
            ggml_tensor * up_b,
            ggml_tensor * gate,
            ggml_tensor * gate_b,
            ggml_tensor * down,
            ggml_tensor * down_b,
            ffn_op_type type_op,
            int il) const {

        ggml_tensor * tmp = up ? ggml_mul_mat(ctx0, up, cur) : cur;
        cb(tmp, "ffn_up", il);

        if (up_b) {
            tmp = ggml_add(ctx0, tmp, up_b);
            cb(tmp, "ffn_up_b", il);
        }

        if (gate) {
            cur = ggml_mul_mat(ctx0, gate, cur);
            cb(cur, "ffn_gate", il);

            if (gate_b) {
                cur = ggml_add(ctx0, cur, gate_b);
                cb(cur, "ffn_gate_b", il);
            }
        } else {
            cur = tmp;
        }

        // we only support parallel ffn for now
        switch (type_op) {
            case FFN_SILU:
                if (gate) {
                    cur = ggml_swiglu_split(ctx0, cur, tmp);
                    cb(cur, "ffn_swiglu", il);
                } else {
                    cur = ggml_silu(ctx0, cur);
                    cb(cur, "ffn_silu", il);
                } break;
            case FFN_GELU:
                if (gate) {
                    cur = ggml_geglu_split(ctx0, cur, tmp);
                    cb(cur, "ffn_geglu", il);
                } else {
                    cur = ggml_gelu(ctx0, cur);
                    cb(cur, "ffn_gelu", il);
                } break;
            case FFN_GELU_ERF:
                if (gate) {
                    cur = ggml_geglu_erf_split(ctx0, cur, tmp);
                    cb(cur, "ffn_geglu_erf", il);
                } else {
                    cur = ggml_gelu_erf(ctx0, cur);
                    cb(cur, "ffn_gelu_erf", il);
                } break;
            case FFN_GELU_QUICK:
                if (gate) {
                    cur = ggml_geglu_quick_split(ctx0, cur, tmp);
                    cb(cur, "ffn_geglu_quick", il);
                } else {
                    cur = ggml_gelu_quick(ctx0, cur);
                    cb(cur, "ffn_gelu_quick", il);
                } break;
        }

        if (down) {
            cur = ggml_mul_mat(ctx0, down, cur);
        }

        if (down_b) {
            cb(cur, "ffn_down", il);
        }

        if (down_b) {
            cur = ggml_add(ctx0, cur, down_b);
        }

        return cur;
    }

    ggml_tensor * build_attn(
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur,
            ggml_tensor * k_cur,
            ggml_tensor * v_cur,
            ggml_tensor * kq_mask,
            float kq_scale,
            int il) const {
        // these nodes are added to the graph together so that they are not reordered
        // by doing so, the number of splits in the graph is reduced
        ggml_build_forward_expand(gf, q_cur);
        ggml_build_forward_expand(gf, k_cur);
        ggml_build_forward_expand(gf, v_cur);

        const int64_t n_tokens = q_cur->ne[2];
        const int64_t n_batch = q_cur->ne[3];
        if (kq_mask && kq_mask->ne[0] < k_cur->ne[2]) {
            // The merger has already put each four-token window in contiguous order.
            // Batched blocks omit only interactions excluded by its diagonal mask.
            const int64_t span = kq_mask->ne[0];
            q_cur = omni::vision_window::split_heads(ctx0, q_cur, span);
            k_cur = omni::vision_window::split_heads(ctx0, k_cur, span);
            v_cur = omni::vision_window::split_heads(ctx0, v_cur, span);
        }

        ggml_tensor * q = ggml_permute(ctx0, q_cur, 0, 2, 1, 3);
        //cb(q, "q", il);

        ggml_tensor * k = ggml_permute(ctx0, k_cur, 0, 2, 1, 3);
        //cb(k, "k", il);

        ggml_tensor * v = ggml_permute(ctx0, v_cur, 1, 2, 0, 3);
        v = ggml_cont(ctx0, v);
        //cb(k, "v", il);

        ggml_tensor * cur;

        const int64_t n_head = q->ne[2];
        const bool groupable = is_minicpm_o_5(model) && !kq_mask && n_batch == 1 &&
                ggml_nbytes(q) <= INT32_MAX &&
                ggml_backend_dev_backend_reg(ggml_backend_get_device(ctx->backend)) == ggml_backend_reg_by_name("MTL");
        const int64_t group = groupable ? omni::vision_attention::heads_per_group(n_tokens, n_head) : n_head;
        if (group < n_head) {
            cur = omni::vision_attention::grouped_context(ctx0, q, k, v, kq_scale, group);
        } else {
            auto * kqv = omni::vision_attention::context(ctx0, q, k, v, kq_mask, kq_scale);
            cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
            if (n_batch > 1) {
                cur = ggml_cont(ctx0, cur);
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0]*n_head, n_tokens, n_batch);
            } else {
                cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*n_head, n_tokens);
            }
        }

        cb(cur, "kqv_out", il);

        if (wo) {
            cur = ggml_mul_mat(ctx0, wo, cur);
        }

        if (wo_b) {
            cur = ggml_add(ctx0, cur, wo_b);
        }

        return cur;
    }

};

static ggml_cgraph * vision_image_build_graph(vision_ctx * ctx, const vision_image_f32_batch & imgs) {
    const int n_batch = (int)imgs.entries.size();
    GGML_ASSERT(n_batch >= 1);
    vision_graph graph(ctx, *imgs.entries[0], n_batch);

    ggml_cgraph * res;

    switch (ctx->model_type()) {
        case MiniCPM_o:
            {
                res = graph.build_minicpmv();
            } break;
        case MiniCPM_o_5:
            {
                res = graph.build_minicpm_o_5();
            } break;
        default:
            {
                res = graph.build_minicpmv();
            } break;
    }
    return res;
}

struct vision_model_loader {
    ggml_context_ptr ctx_meta;
    gguf_context_ptr ctx_gguf;

    std::string fname;

    size_t model_size = 0; // in bytes

    bool has_vision = false;
    bool has_audio  = false;

    // Skip metadata printing and tensor listing in light mode.
    bool light_ = false;

    // Tensor prefixes covered by CoreML; keep position_embd for host lookups.
    std::string skip_prefix;
    std::vector<std::string> keep_despite_prefix = {"v.position_embd"};

    vision_model_loader(const char * fname, bool light = false) : fname(fname), light_(light) {
        struct ggml_context * meta = nullptr;

        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &meta,
        };

        ctx_gguf = gguf_context_ptr(gguf_init_from_file(fname, params));
        fprintf(stderr, "[trace] gguf opened: %p\n", (void*) ctx_gguf.get()); fflush(stderr);
        if (!ctx_gguf.get()) {
            throw std::runtime_error(string_format("%s: failed to load vision model from %s. Does this file exist?\n", __func__, fname));
        }

        ctx_meta.reset(meta);
        fprintf(stderr, "[trace] meta reset\n"); fflush(stderr);

        const int n_tensors = gguf_get_n_tensors(ctx_gguf.get());
        const int n_kv      = (int) gguf_get_n_kv(ctx_gguf.get());
        fprintf(stderr, "[trace] n_tensors=%d n_kv=%d\n", n_tensors, n_kv); fflush(stderr);

        // print gguf info
        //
        // Light mode skips the gguf metadata dump.
        if (!light_) {
            std::string name;
            get_string(KEY_NAME, name, false);
            std::string description;
            get_string(KEY_DESCRIPTION, description, false);
            LOG_INF("%s: model name:   %s\n",  __func__, name.c_str());
            LOG_INF("%s: description:  %s\n",  __func__, description.c_str());
            LOG_INF("%s: GGUF version: %d\n",  __func__, gguf_get_version(ctx_gguf.get()));
            LOG_INF("%s: alignment:    %zu\n", __func__, gguf_get_alignment(ctx_gguf.get()));
            LOG_INF("%s: n_tensors:    %d\n",  __func__, n_tensors);
            LOG_INF("%s: n_kv:         %d\n",  __func__, (int)gguf_get_n_kv(ctx_gguf.get()));
            LOG_INF("\n");
        }

        // tensors
        if (!light_) {
            for (int i = 0; i < n_tensors; ++i) {
                const char * name = gguf_get_tensor_name(ctx_gguf.get(), i);
                const size_t offset = gguf_get_tensor_offset(ctx_gguf.get(), i);
                enum ggml_type type = gguf_get_tensor_type(ctx_gguf.get(), i);
                ggml_tensor * cur = ggml_get_tensor(meta, name);
                if (!cur) {
                    fprintf(stderr, "[trace] tensor %d '%s' has no meta entry\n", i, name);
                    continue;
                }
                size_t tensor_size = ggml_nbytes(cur);
                model_size += tensor_size;
                LOG_DBG("%s: tensor[%d]: n_dims = %d, name = %s, tensor_size=%zu, offset=%zu, shape:[%" PRIu64 ", %" PRIu64 ", %" PRIu64 ", %" PRIu64 "], type = %s\n",
                    __func__, i, ggml_n_dims(cur), cur->name, tensor_size, offset, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3], ggml_type_name(type));
            }
        }
        fprintf(stderr, "[trace] loader ready (light=%d) model_size=%.1f MiB\n",
                (int) light_, model_size / 1048576.0); fflush(stderr);
    }

    void load_hparams(vision_model & model) {
        auto & hparams = model.hparams;
        std::string log_ffn_op; // for logging

        // model type
        vtrace("[trace] hparams: model type\n");
        std::string model_type;
        {
            vtrace("[t1] find model_type key\n");
            get_string(KEY_MODEL_TYPE, model_type, false);
            vtrace("[t2] model_type='%s'\n", model_type.c_str());
            model.model_type = MiniCPM_o;

            std::string proj_type;
            vtrace("[t3] find proj_type key\n");
            get_string(KEY_PROJ_TYPE, proj_type, false);
            vtrace("[t4] proj_type='%s'\n", proj_type.c_str());
            // MiniCPM-o-5_5 reuses the MiniCPM-V 4.6 vision tower.
            if (proj_type == "minicpmo5" || proj_type == "minicpm_o_5" || model_type == "MiniCPM-o-5" ||
                model_type == "MiniCPM-o-5_5" ||
                model_type == "minicpmo5" || proj_type == "minicpmv4_6" || model_type == "MiniCPM-V-4_6" ||
                model_type == "minicpmv4_6" || model_type == "MiniCPM-o-4_6") {
                model.model_type = MiniCPM_o_5;
            }
        }

        // other hparams
        {
            const char * prefix = "vision";
            vtrace("[h1] n_embd key='%s'\n", string_format(KEY_N_EMBD, prefix).c_str());
            get_u32(string_format(KEY_N_EMBD,         prefix), hparams.n_embd);
            vtrace("[h2] n_embd=%d\n", hparams.n_embd);
            get_u32(string_format(KEY_N_HEAD,         prefix), hparams.n_head);
            vtrace("[h3] n_head=%d\n", hparams.n_head);
            get_u32(string_format(KEY_N_FF,           prefix), hparams.n_ff);
            vtrace("[h4] n_ff=%d\n", hparams.n_ff);
            get_u32(string_format(KEY_N_BLOCK,        prefix), hparams.n_layer);
            vtrace("[h5] n_layer=%d\n", hparams.n_layer);
            get_u32(string_format(KEY_PROJ_DIM,       prefix), hparams.projection_dim);
            vtrace("[h6] proj_dim=%d\n", hparams.projection_dim);
            get_f32(string_format(KEY_LAYER_NORM_EPS, prefix), hparams.eps);
            vtrace("[h7] eps=%g\n", (double) hparams.eps);

            get_u32(KEY_IMAGE_SIZE, hparams.image_size);
            get_u32(KEY_PREPROC_IMAGE_SIZE, hparams.preproc_image_size, false);
            get_u32(KEY_PATCH_SIZE, hparams.patch_size);
            get_u32(KEY_IMAGE_CROP_RESOLUTION, hparams.image_crop_resolution, false);
            get_i32(KEY_MINICPMV_VERSION, hparams.minicpmv_version, false);
            get_u32(KEY_MINICPMV_QUERY_NUM, hparams.minicpmv_query_num, false);
            if (hparams.minicpmv_query_num == 0) {
                // Fallback to hardcoded values for legacy models
                if (hparams.minicpmv_version == 20) {
                    hparams.minicpmv_query_num = 96;
                } else if (hparams.minicpmv_version == 25) {
                    hparams.minicpmv_query_num = 64;
                } else if (hparams.minicpmv_version == 26) {
                    hparams.minicpmv_query_num = 64;
                } else if (hparams.minicpmv_version == 40) {
                    hparams.minicpmv_query_num = 64;
                } else if (hparams.minicpmv_version == 45) {
                    hparams.minicpmv_query_num = 64;
                } else if (hparams.minicpmv_version == 100045) {
                    hparams.minicpmv_query_num = 64;
                } else {
                    hparams.minicpmv_query_num = 64;
                }
            }
            
            vtrace("[h8] before pinpoints\n");
            // for pinpoints, we need to convert it into a list of resolution candidates
            {
                std::vector<int> pinpoints;
                get_arr_int(KEY_IMAGE_GRID_PINPOINTS, pinpoints, false);
                if (!pinpoints.empty()) {
                    for (size_t i = 0; i < pinpoints.size(); i += 2) {
                        hparams.image_res_candidates.push_back({
                            pinpoints[i],
                            pinpoints[i+1],
                        });
                    }
                }
            }

            // default warmup value
            hparams.warmup_image_size = hparams.image_size;

            {
                bool use_gelu = false;
                bool use_silu = false;
                get_bool(KEY_USE_GELU, use_gelu, false);
                get_bool(KEY_USE_SILU, use_silu, false);
                if (use_gelu && use_silu) {
                    throw std::runtime_error(string_format("%s: both use_gelu and use_silu are set to true\n", __func__));
                }
                if (use_gelu) {
                    hparams.ffn_op = FFN_GELU;
                    log_ffn_op = "gelu";
                } else if (use_silu) {
                    hparams.ffn_op = FFN_SILU;
                    log_ffn_op = "silu";
                } else {
                    hparams.ffn_op = FFN_GELU_QUICK;
                    log_ffn_op = "gelu_quick";
                }
            }
            
            int idx_mean = gguf_find_key(ctx_gguf.get(), KEY_IMAGE_MEAN);
            int idx_std  = gguf_find_key(ctx_gguf.get(), KEY_IMAGE_STD);
            vtrace("[h8b] idx_mean=%d idx_std=%d key_mean='%s'\n", idx_mean, idx_std, KEY_IMAGE_MEAN);
            // Fall back to MiniCPM mean/std defaults when the keys are absent.
            if (idx_mean < 0 || idx_std < 0) {
                LOG_WRN("%s: image mean/std missing; using 0.5\n", __func__);
                for (int i = 0; i < 3; ++i) {
                    hparams.image_mean[i] = 0.5f;
                    hparams.image_std[i]  = 0.5f;
                }
            } else {
                const float * mean_data = (const float *) gguf_get_arr_data(ctx_gguf.get(), idx_mean);
                const float * std_data  = (const float *) gguf_get_arr_data(ctx_gguf.get(), idx_std);
                for (int i = 0; i < 3; ++i) {
                    hparams.image_mean[i] = mean_data[i];
                    hparams.image_std[i]  = std_data[i];
                }
            }
            vtrace("[h8c] mean/std done\n");

            // Load the vision feature layer indices if they are explicitly provided;
            // if multiple vision feature layers are present, the values will be concatenated
            // to form the final visual features.
            // NOTE: gguf conversions should standardize the values of the vision feature layer to
            // be non-negative, since we use -1 to mark values as unset here.
            std::vector<int> vision_feature_layer;
            get_arr_int(KEY_FEATURE_LAYER, vision_feature_layer, false);
            // convert std::vector to std::unordered_set
            for (auto & layer : vision_feature_layer) {
                hparams.vision_feature_layer.insert(layer);
            }

            // model-specific params
            switch (model.model_type) {
                case MiniCPM_o:
                    {
                        if (hparams.minicpmv_version == 0) {
                            hparams.minicpmv_version = 25; // default to 20 if not set
                        }
                    } break;
                case MiniCPM_o_5:
                    {
                        hparams.minicpmv_version = 100046;
                        hparams.proj_scale_factor = 4;
                        hparams.minicpmv_max_slice_nums = 9;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.proj_scale_factor, false);

                        std::vector<int> wa_layer_indexes;
                        get_arr_int(KEY_WIN_ATTN_LAYER_INDEXES, wa_layer_indexes, false);
                        if (!wa_layer_indexes.empty()) {
                            hparams.insert_layer_id = wa_layer_indexes[0];
                        }
                    } break;
                default:
                    break;
            }

            // Skip hparams logging in light mode.
            if (!light_) {
                LOG_INF("%s: model_type:         %d\n", __func__, model.model_type);
                LOG_INF("%s: n_embd:             %d\n", __func__, hparams.n_embd);
                LOG_INF("%s: n_head:             %d\n", __func__, hparams.n_head);
                LOG_INF("%s: n_ff:               %d\n", __func__, hparams.n_ff);
                LOG_INF("%s: n_layer:            %d\n", __func__, hparams.n_layer);
                LOG_INF("%s: ffn_op:             %s\n", __func__, log_ffn_op.c_str());
                LOG_INF("%s: projection_dim:     %d\n", __func__, hparams.projection_dim);

                LOG_INF("\n--- vision hparams ---\n");
                LOG_INF("%s: image_size:         %d\n", __func__, hparams.image_size);
                LOG_INF("%s: patch_size:         %d\n", __func__, hparams.patch_size);
                LOG_INF("%s: minicpmv_version:   %d\n", __func__, hparams.minicpmv_version);
                LOG_INF("%s: proj_scale_factor:  %d\n", __func__, hparams.proj_scale_factor);
                LOG_INF("%s: n_wa_pattern:       %d\n", __func__, hparams.n_wa_pattern);
                LOG_INF("%s: insert_layer_id:     %d\n", __func__, hparams.insert_layer_id);
                LOG_INF("\n");
                LOG_INF("%s: model size:         %.2f MiB\n", __func__, model_size / 1024.0 / 1024.0);
                LOG_INF("%s: metadata size:      %.2f MiB\n", __func__, ggml_get_mem_size(ctx_meta.get()) / 1024.0 / 1024.0);
            }
            vtrace("[trace] hparams: done (light=%d n_embd=%d n_layer=%d)\n",
                   (int) light_, hparams.n_embd, hparams.n_layer);
        }
    }

    /// Load only the learned position table (used by the CoreML path).
    void load_position_table(vision_weights & w) {
        vtrace("[pt] start\n");
        const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf.get());
        int64_t idx = -1;
        for (int64_t i = 0; i < n_tensors; ++i) {
            if (std::strcmp(gguf_get_tensor_name(ctx_gguf.get(), i), "v.position_embd.weight") == 0) {
                idx = i;
                break;
            }
        }
        if (idx < 0) {
            throw std::runtime_error("vision: v.position_embd.weight not found");
        }

        const size_t file_off = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), idx);
        const enum ggml_type type = gguf_get_tensor_type(ctx_gguf.get(), idx);
        vtrace("[pt] tensor idx=%lld offset=%zu type=%s\n", (long long) idx, file_off, ggml_type_name(type));
        ggml_tensor * t = ggml_get_tensor(ctx_meta.get(), "v.position_embd.weight");
        if (!t) {
            throw std::runtime_error("vision: position table metadata missing");
        }
        const int64_t ne0 = t->ne[0];
        const int64_t ne1 = t->ne[1];
        // Detect nps*nps as the dimension whose square root is an integer.
        auto is_square = [](int64_t v) {
            const int64_t r = (int64_t) std::llround(std::sqrt((double) v));
            return r > 0 && r * r == v;
        };
        int64_t nps = 0, dim = 0;
        if (is_square(ne1) && !is_square(ne0)) { nps = (int64_t) std::llround(std::sqrt((double) ne1)); dim = ne0; }
        else if (is_square(ne0))               { nps = (int64_t) std::llround(std::sqrt((double) ne0)); dim = ne1; }
        else { throw std::runtime_error("vision: position table shape unusable"); }

        const size_t n_total = (size_t) dim * (size_t) nps * (size_t) nps;
        vtrace("[pt] shape: ne=(%lld,%lld) nps=%lld dim=%lld n_total=%zu (%.1f MiB)\n",
               (long long) ne0, (long long) ne1, (long long) nps, (long long) dim,
               n_total, n_total * 2.0 / 1048576.0);

        std::ifstream fin(fname, std::ios::binary);
        if (!fin) {
            throw std::runtime_error(string_format("vision: cannot open %s", fname.c_str()));
        }
        fin.seekg((std::streamoff) file_off, std::ios::beg);

        w.pos_table.assign(n_total, 0.0f);
        const size_t bytes = ggml_row_size(type, (int64_t) n_total);
        std::vector<uint8_t> raw(bytes);
        fin.read((char *) raw.data(), (std::streamsize) bytes);
        if ((size_t) fin.gcount() != bytes) {
            throw std::runtime_error("vision: short read on position table");
        }
        const auto * traits = ggml_get_type_traits(type);
        if (!traits || !traits->to_float) {
            throw std::runtime_error("vision: position table type has no to_float");
        }
        traits->to_float(raw.data(), w.pos_table.data(), (int64_t) n_total);

        w.pos_table_nps = (int) nps;
        w.pos_table_dim = (int) dim;
    }

    void load_tensors(vision_weights & w) {
        auto & model = w.model;
        auto & hparams = model.hparams;
        std::map<std::string, size_t> tensor_offset;
        std::vector<ggml_tensor *> tensors_to_load;
        const char * prefix = "v";

        // get offsets
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx_gguf.get()); ++i) {
            const char * name = gguf_get_tensor_name(ctx_gguf.get(), i);
            tensor_offset[name] = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), i);
        }

        // create data context
        struct ggml_init_params params = {
            /*.mem_size =*/ static_cast<size_t>(gguf_get_n_tensors(ctx_gguf.get()) + 1) * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc =*/ true,
        };
        w.ctx_data.reset(ggml_init(params));
        if (!w.ctx_data) {
            throw std::runtime_error(string_format("%s: failed to init ggml context\n", __func__));
        }

        // helper function
        auto get_tensor = [&](const std::string & name, bool required = true) {
            // Tower tensors are intentionally skipped when CoreML is active.
            if (!skip_prefix.empty() && name.rfind(skip_prefix, 0) == 0) {
                bool keep = false;
                for (const auto & k : keep_despite_prefix) {
                    if (name.rfind(k, 0) == 0) {
                        keep = true;
                        break;
                    }
                }
                if (!keep) {
                    return (ggml_tensor *) nullptr;
                }
            }
            ggml_tensor * cur = ggml_get_tensor(ctx_meta.get(), name.c_str());
            if (!cur && required) {
                throw std::runtime_error(string_format("%s: unable to find tensor %s\n", __func__, name.c_str()));
            }
            if (cur) {
                tensors_to_load.push_back(cur);
                // add tensors to context
                ggml_tensor * data_tensor = ggml_dup_tensor(w.ctx_data.get(), cur);
                ggml_set_name(data_tensor, cur->name);
                cur = data_tensor;
            }
            return cur;
        };

        model.pre_ln_w = get_tensor(string_format(TN_LN_PRE, prefix, "weight"), false);
        model.pre_ln_b = get_tensor(string_format(TN_LN_PRE, prefix, "bias"),   false);

        model.post_ln_w = get_tensor(string_format(TN_LN_POST, prefix, "weight"), false);
        model.post_ln_b = get_tensor(string_format(TN_LN_POST, prefix, "bias"),   false);

        model.patch_bias = get_tensor(TN_PATCH_BIAS, false);
        model.patch_embeddings = get_tensor(TN_PATCH_EMBD,   false);

        model.position_embeddings = get_tensor(string_format(TN_POS_EMBD, prefix), false);

        // layers
        model.layers.resize(hparams.n_layer);
        for (int il = 0; il < hparams.n_layer; ++il) {
            auto & layer = model.layers[il];
            layer.k_w    = get_tensor(string_format(TN_ATTN_K,      prefix, il, "weight"));
            layer.q_w    = get_tensor(string_format(TN_ATTN_Q,      prefix, il, "weight"));
            layer.v_w    = get_tensor(string_format(TN_ATTN_V,      prefix, il, "weight"));
            layer.o_w    = get_tensor(string_format(TN_ATTN_OUTPUT, prefix, il, "weight"));
            layer.k_norm = get_tensor(string_format(TN_ATTN_K_NORM, prefix, il, "weight"), false);
            layer.q_norm = get_tensor(string_format(TN_ATTN_Q_NORM, prefix, il, "weight"), false);
            layer.ln_1_w = get_tensor(string_format(TN_LN_1,        prefix, il, "weight"), false);
            layer.ln_2_w = get_tensor(string_format(TN_LN_2,        prefix, il, "weight"), false);
            layer.ls_1_w = get_tensor(string_format(TN_LS_1,        prefix, il, "weight"), false); // no bias
            layer.ls_2_w = get_tensor(string_format(TN_LS_2,        prefix, il, "weight"), false); // no bias

            layer.k_b    = get_tensor(string_format(TN_ATTN_K,      prefix, il, "bias"), false);
            layer.q_b    = get_tensor(string_format(TN_ATTN_Q,      prefix, il, "bias"), false);
            layer.v_b    = get_tensor(string_format(TN_ATTN_V,      prefix, il, "bias"), false);
            layer.o_b    = get_tensor(string_format(TN_ATTN_OUTPUT, prefix, il, "bias"), false);
            layer.ln_1_b = get_tensor(string_format(TN_LN_1,        prefix, il, "bias"), false);
            layer.ln_2_b = get_tensor(string_format(TN_LN_2,        prefix, il, "bias"), false);

            // ffn
            layer.ff_up_w   = get_tensor(string_format(TN_FFN_UP,   prefix, il, "weight"));
            layer.ff_up_b   = get_tensor(string_format(TN_FFN_UP,   prefix, il, "bias"),   false);
            layer.ff_gate_w = get_tensor(string_format(TN_FFN_GATE, prefix, il, "weight"), false);
            layer.ff_gate_b = get_tensor(string_format(TN_FFN_GATE, prefix, il, "bias"),   false);
            layer.ff_down_w = get_tensor(string_format(TN_FFN_DOWN, prefix, il, "weight"));
            layer.ff_down_b = get_tensor(string_format(TN_FFN_DOWN, prefix, il, "bias"),   false);

            // some models already exported with legacy (incorrect) naming which is quite messy, let's fix it here
            // note: Qwen model converted from the old surgery script has n_ff = 0, so we cannot use n_ff to check!
            bool is_ffn_swapped = (
                    // only old models need this fix
                    model.model_type == MiniCPM_o || model.model_type == MiniCPM_o_5
                ) && layer.ff_up_w && layer.ff_down_w && layer.ff_down_w->ne[0] == hparams.n_embd;
            if (is_ffn_swapped) {
                // swap up and down weights
                ggml_tensor * tmp = layer.ff_up_w;
                layer.ff_up_w = layer.ff_down_w;
                layer.ff_down_w = tmp;
                // swap up and down biases
                tmp = layer.ff_up_b;
                layer.ff_up_b = layer.ff_down_b;
                layer.ff_down_b = tmp;
                if (il == 0) {
                    LOG_WRN("%s: ffn up/down are swapped\n", __func__);
                }
            }
        }

        switch (model.model_type) {
            case MiniCPM_o:
                {
                    // model.mm_model_pos_embed = get_tensor(new_vision->ctx_data, TN_MINICPMV_POS_EMBD);
                    model.mm_model_pos_embed_k = get_tensor(TN_MINICPMV_POS_EMBD_K);
                    model.mm_model_query = get_tensor(TN_MINICPMV_QUERY);
                    model.mm_model_proj = get_tensor(TN_MINICPMV_PROJ);
                    model.mm_model_kv_proj = get_tensor(TN_MINICPMV_KV_PROJ);
                    model.mm_model_attn_q_w = get_tensor(string_format(TN_MINICPMV_ATTN, "q", "weight"));
                    model.mm_model_attn_k_w = get_tensor(string_format(TN_MINICPMV_ATTN, "k", "weight"));
                    model.mm_model_attn_v_w = get_tensor(string_format(TN_MINICPMV_ATTN, "v", "weight"));
                    model.mm_model_attn_q_b = get_tensor(string_format(TN_MINICPMV_ATTN, "q", "bias"));
                    model.mm_model_attn_k_b = get_tensor(string_format(TN_MINICPMV_ATTN, "k", "bias"));
                    model.mm_model_attn_v_b = get_tensor(string_format(TN_MINICPMV_ATTN, "v", "bias"));
                    model.mm_model_attn_o_w = get_tensor(string_format(TN_MINICPMV_ATTN, "out", "weight"));
                    model.mm_model_attn_o_b = get_tensor(string_format(TN_MINICPMV_ATTN, "out", "bias"));
                    model.mm_model_ln_q_w = get_tensor(string_format(TN_MINICPMV_LN, "q", "weight"));
                    model.mm_model_ln_q_b = get_tensor(string_format(TN_MINICPMV_LN, "q", "bias"));
                    model.mm_model_ln_kv_w = get_tensor(string_format(TN_MINICPMV_LN, "kv", "weight"));
                    model.mm_model_ln_kv_b = get_tensor(string_format(TN_MINICPMV_LN, "kv", "bias"));
                    model.mm_model_ln_post_w = get_tensor(string_format(TN_MINICPMV_LN, "post", "weight"));
                    model.mm_model_ln_post_b = get_tensor(string_format(TN_MINICPMV_LN, "post", "bias"));
                } break;
            case MiniCPM_o_5:
                {
                    model.vit_merger_ln1_w     = get_tensor(string_format(TN_VIT_MERGER_LN1, "weight"));
                    model.vit_merger_ln1_b     = get_tensor(string_format(TN_VIT_MERGER_LN1, "bias"));
                    model.vit_merger_attn_q_w  = get_tensor(string_format(TN_VIT_MERGER_ATTN_Q, "weight"));
                    model.vit_merger_attn_q_b  = get_tensor(string_format(TN_VIT_MERGER_ATTN_Q, "bias"), false);
                    model.vit_merger_attn_k_w  = get_tensor(string_format(TN_VIT_MERGER_ATTN_K, "weight"));
                    model.vit_merger_attn_k_b  = get_tensor(string_format(TN_VIT_MERGER_ATTN_K, "bias"), false);
                    model.vit_merger_attn_v_w  = get_tensor(string_format(TN_VIT_MERGER_ATTN_V, "weight"));
                    model.vit_merger_attn_v_b  = get_tensor(string_format(TN_VIT_MERGER_ATTN_V, "bias"), false);
                    model.vit_merger_attn_o_w  = get_tensor(string_format(TN_VIT_MERGER_ATTN_O, "weight"));
                    model.vit_merger_attn_o_b  = get_tensor(string_format(TN_VIT_MERGER_ATTN_O, "bias"), false);

                    model.vit_merger_ds_ln_w   = get_tensor(string_format(TN_VIT_MERGER_DS_LN, "weight"));
                    model.vit_merger_ds_ln_b   = get_tensor(string_format(TN_VIT_MERGER_DS_LN, "bias"));
                    model.vit_merger_ds_up_w   = get_tensor(string_format(TN_VIT_MERGER_DS_UP, "weight"));
                    model.vit_merger_ds_up_b   = get_tensor(string_format(TN_VIT_MERGER_DS_UP, "bias"), false);
                    model.vit_merger_ds_down_w = get_tensor(string_format(TN_VIT_MERGER_DS_DOWN, "weight"));
                    model.vit_merger_ds_down_b = get_tensor(string_format(TN_VIT_MERGER_DS_DOWN, "bias"), false);

                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM);
                    model.mm_input_norm_b = get_tensor(TN_MM_INP_NORM_B, false);
                    model.mm_ffn_up_w     = get_tensor(string_format(TN_MM_UP,   "weight"));
                    model.mm_ffn_up_b     = get_tensor(string_format(TN_MM_UP,   "bias"), false);
                    model.mm_ffn_down_w   = get_tensor(string_format(TN_MM_DOWN, "weight"));
                    model.mm_ffn_down_b   = get_tensor(string_format(TN_MM_DOWN, "bias"), false);
                } break;
            default:
                GGML_ASSERT(false && "unknown model type");
        }

        // load data
        {
            std::vector<uint8_t> read_buf;

            auto fin = std::ifstream(fname, std::ios::binary);
            if (!fin) {
                throw std::runtime_error(string_format("%s: failed to open %s\n", __func__, fname.c_str()));
            }

            // alloc memory and offload data
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(w.backend);
            w.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(w.ctx_data.get(), buft));
            ggml_backend_buffer_set_usage(w.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            w.buffer_size = ggml_backend_buffer_get_size(w.buf.get());
            for (auto & t : tensors_to_load) {
                ggml_tensor * cur = ggml_get_tensor(w.ctx_data.get(), t->name);
                const size_t offset = tensor_offset[t->name];
                fin.seekg(offset, std::ios::beg);
                if (!fin) {
                    throw std::runtime_error(string_format("%s: failed to seek for tensor %s\n", __func__, t->name));
                }
                size_t num_bytes = ggml_nbytes(cur);
                if (ggml_backend_buft_is_host(buft)) {
                    // for the CPU and Metal backend, we can read directly into the tensor
                    fin.read(reinterpret_cast<char *>(cur->data), num_bytes);
                } else {
                    // read into a temporary buffer first, then copy to device memory
                    read_buf.resize(num_bytes);
                    fin.read(reinterpret_cast<char *>(read_buf.data()), num_bytes);
                    ggml_backend_tensor_set(cur, read_buf.data(), 0, num_bytes);
                }
            }
            fin.close();

            LOG_DBG("%s: loaded %zu tensors from %s\n", __func__, tensors_to_load.size(), fname.c_str());
        }
    }

    void get_bool(const std::string & key, bool & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = gguf_get_val_bool(ctx_gguf.get(), i);
    }

    void get_i32(const std::string & key, int & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = gguf_get_val_i32(ctx_gguf.get(), i);
    }

    void get_u32(const std::string & key, int & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = gguf_get_val_u32(ctx_gguf.get(), i);
    }

    void get_f32(const std::string & key, float & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = gguf_get_val_f32(ctx_gguf.get(), i);
    }

    void get_string(const std::string & key, std::string & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        output = std::string(gguf_get_val_str(ctx_gguf.get(), i));
    }

    void get_arr_int(const std::string & key, std::vector<int> & output, bool required = true) {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) throw std::runtime_error("Key not found: " + key);
            return;
        }
        int n = gguf_get_arr_n(ctx_gguf.get(), i);
        output.resize(n);
        const int32_t * values = (const int32_t *)gguf_get_arr_data(ctx_gguf.get(), i);
        for (int i = 0; i < n; ++i) {
            output[i] = values[i];
        }
    }

    void set_llava_uhd_res_candidates(vision_model & model, const int max_patches_per_side) {
        auto & hparams = model.hparams;
        for (int x = 1; x <= max_patches_per_side; x++) {
            for (int y = 1; y <= max_patches_per_side; y++) {
                if (x == 1 && y == 1) {
                    continue; // skip the first point
                }
                hparams.image_res_candidates.push_back(vision_image_size{
                    x*hparams.image_size,
                    y*hparams.image_size,
                });
            }
        }
    }
};

// Build host-side position rows for each strip slot from the real patch grid.
static const float * coreml_position_rows(vision_ctx * ctx, int capacity, int grid_w, int grid_h) {
    constexpr size_t kBudgetBytes = 16u * 1024u * 1024u;
    static thread_local std::deque<std::pair<int, std::vector<float>>> cache;
    static thread_local size_t cache_bytes = 0;

    if (ctx->weights->pos_table_nps > 0 && !ctx->weights->pos_table.empty()) {
        // Position table already loaded by init.
        const int nps = ctx->weights->pos_table_nps;
        const int dim = ctx->weights->pos_table_dim;
        const auto & table = ctx->weights->pos_table;
        std::vector<float> rows((size_t) capacity * dim, 0.0f);

        // Strip order is row-major: slot idx is (y = idx / grid_w, x = idx % grid_w).
        for (int idx = 0; idx < capacity; ++idx) {
            const int y = idx / grid_w;
            const int x = idx % grid_w;
            if (x >= grid_w || y >= grid_h) {
                continue;   // slots outside the real grid stay zero
            }
            const int bh = (int) std::floor((double) nps * y / grid_h);
            const int bw = (int) std::floor((double) nps * x / grid_w);
            std::memcpy(&rows[(size_t) idx * dim],
                        &table[(size_t) (bh * nps + bw) * dim],
                        (size_t) dim * sizeof(float));
        }
        static thread_local std::deque<std::pair<int, std::vector<float>>> cache2;
        const int key = (grid_w << 8) | grid_h;
        for (const auto & e : cache2) {
            if (e.first == key) {
                return e.second.data();
            }
        }
        if (cache2.size() > 8) {
            cache2.pop_front();
        }
        cache2.emplace_back(key, std::move(rows));
        return cache2.back().second.data();
    }

    if (ctx->model.position_embeddings == nullptr || grid_w <= 0 || grid_h <= 0) {
        return nullptr;
    }
    const int key = (grid_w << 8) | grid_h;
    for (const auto & entry : cache) {
        if (entry.first == key) {
            return entry.second.data();
        }
    }

    // Detect nps*nps dimension order by checking which dimension is a perfect square.
    const int64_t ne0 = ctx->model.position_embeddings->ne[0];
    const int64_t ne1 = ctx->model.position_embeddings->ne[1];
    auto is_square = [](int64_t v) {
        const int64_t r = (int64_t) std::llround(std::sqrt((double) v));
        return r > 0 && r * r == v;
    };
    int64_t nps = 0;
    int dim = 0;
    if (is_square(ne1) && !is_square(ne0)) {
        nps = (int64_t) std::llround(std::sqrt((double) ne1));
        dim = (int) ne0;
    } else if (is_square(ne0)) {
        nps = (int64_t) std::llround(std::sqrt((double) ne0));
        dim = (int) ne1;
    } else {
        LOG_WRN("%s: position table shape %lld x %lld is not usable\n", __func__,
                (long long) ne0, (long long) ne1);
        return nullptr;
    }
    // the table lives in ggml; pull it once and index it on the host
    //
    // Convert by tensor type; F16 position tables must not be read as float32.
    const size_t n_table = (size_t) dim * nps * nps;
    std::vector<float> table(n_table, 0.0f);
    if (ctx->model.position_embeddings->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(ctx->model.position_embeddings, table.data(), 0,
                                ggml_nbytes(ctx->model.position_embeddings));
    } else if (ctx->model.position_embeddings->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> raw(n_table);
        ggml_backend_tensor_get(ctx->model.position_embeddings, raw.data(), 0,
                                ggml_nbytes(ctx->model.position_embeddings));
        ggml_fp16_to_fp32_row(raw.data(), table.data(), (int64_t) n_table);
    } else {
        LOG_WRN("%s: position table type %s is not supported\n", __func__,
                ggml_type_name(ctx->model.position_embeddings->type));
        return nullptr;
    }

    std::vector<float> rows((size_t) capacity * dim, 0.0f);
    // OMNI_VISION_POS_ZERO diagnostic switch.
    static const bool zero_pos = std::getenv("VISION_AB_ZERO_POS") != nullptr;
    // Row-major grid mapping as above.
    for (int idx = 0; idx < capacity && !zero_pos; ++idx) {
        const int y = idx / grid_w;
        const int x = idx % grid_w;
        if (x >= grid_w || y >= grid_h) {
            continue; // cropped away, never read
        }
        const int bh = (int) std::floor((double) nps * y / grid_h);
        const int bw = (int) std::floor((double) nps * x / grid_w);
        std::memcpy(&rows[(size_t) idx * dim],
                    &table[(size_t) (bh * nps + bw) * dim],
                    (size_t) dim * sizeof(float));
    }

    const size_t bytes = rows.size() * sizeof(float);
    if (zero_pos) {
        for (int s = 0; s < capacity; ++s) {
            std::memcpy(&rows[(size_t) s * dim], &table[0], (size_t) dim * sizeof(float));
        }
    }
    while (!cache.empty() && cache_bytes + bytes > kBudgetBytes) {        cache_bytes -= cache.front().second.size() * sizeof(float);
        cache.pop_front();
    }
    cache.emplace_back(key, std::move(rows));
    cache_bytes += bytes;
    return cache.back().second.data();
}

// Write trace lines to stderr and, if set, OMNI_TRACE_FILE.
static void vtrace(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fflush(stderr);
    const char * path = std::getenv("OMNI_TRACE_FILE");
    if (path && *path) {
        if (FILE * f = std::fopen(path, "a")) {
            va_start(ap, fmt);
            std::vfprintf(f, fmt, ap);
            va_end(ap);
            std::fflush(f);
            std::fclose(f);
        }
    }
}

// Map compute unit selection to clip_coreml_units.
static int resolve_coreml_units(int from_params) {
    int units = from_params;
    if (const char * e = std::getenv("OMNI_COREML_COMPUTE_UNITS")) {
        if      (!std::strcmp(e, "gpu")) units = 1;
        else if (!std::strcmp(e, "all")) units = 2;
        else if (!std::strcmp(e, "ane")) units = 0;
    }
    if (units < 0 || units > 2) {
        units = 0;
    }
    return units;
}

// Reserve the compute buffer for one execution ctx: run a sched reserve on the
// warmup graph and log the per-backend compute buffer sizes. Weight buffers are
// not allocated here.
static void vision_alloc_compute_meta(vision_ctx & ctx_vision) {
    const auto & hparams = ctx_vision.model.hparams;
    ctx_vision.buf_compute_meta.resize(ctx_vision.max_nodes * ggml_tensor_overhead() + ggml_graph_overhead());

    // create a fake batch
    vision_image_f32_batch batch;
    vision_image_f32_ptr img(vision_image_f32_init());
    img->nx = hparams.warmup_image_size;    
    img->ny = hparams.warmup_image_size;
    batch.entries.push_back(std::move(img));

    ggml_cgraph * gf = vision_image_build_graph(&ctx_vision, batch);
    ggml_backend_sched_reserve(ctx_vision.sched.get(), gf);

    for (size_t i = 0; i < ctx_vision.backend_ptrs.size(); ++i) {
        ggml_backend_t backend = ctx_vision.backend_ptrs[i];
        ggml_backend_buffer_type_t buft = ctx_vision.backend_buft[i];
        size_t size = ggml_backend_sched_get_buffer_size(ctx_vision.sched.get(), backend);
        if (size > 1) {
            LOG_INF("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    size / 1024.0 / 1024.0);
        }
    }
}


struct vision_ctx * vision_init(const char * fname, struct vision_context_params ctx_params) {
    vision_g_logger_state.verbosity_thold = ctx_params.verbosity;
#if defined(ENABLE_COREML)
    const bool want_coreml = ctx_params.coreml_model_path && ctx_params.coreml_model_path[0] != '\0';
#else
    const bool want_coreml = false;
#endif
    if (!want_coreml) {
        vision_weights * w = vision_weights_load(fname, ctx_params);
        if (w == nullptr) {
            return nullptr;
        }
        return vision_init_from_weights(w, ctx_params, true);
    }

    // CoreML encoder path: the encoder handles the tower, so the ggml weights
    // are only loaded if the encoder is unavailable. The CoreML encoder is a
    // process-wide singleton, so this path stays per-session.
    vision_ctx * ctx_vision = nullptr;
    vision_weights * w = nullptr;

    try {
        // Probe the encoder first; it decides whether a GPU backend is needed.
        void * coreml_encoder = nullptr;
        bool   coreml_planned = false;
        int    planned_capacity = 0, planned_tokens = 0, planned_embed = 0, planned_pos = 0;
#if defined(ENABLE_COREML)
        if (g_preloaded_encoder != nullptr) {
            coreml_encoder = g_preloaded_encoder;
            g_preloaded_encoder = nullptr;
            fprintf(stderr, "[vision] using preloaded encoder\n"); fflush(stderr);
            coreml_planned = true;
        } else {
            // Read shapes only; load the model lazily on first encode.
            const int rc = clip_coreml_read_shapes(ctx_params.coreml_model_path,
                                                   nullptr, &planned_capacity, &planned_tokens,
                                                   &planned_embed, &planned_pos);
            if (rc == 0) {
                coreml_planned = true;
                fprintf(stderr, "[vision] encoder planned from metadata: %d patches -> %d tokens\n",
                        planned_capacity, planned_tokens);
                fflush(stderr);
            } else {
                // Fall back to loading now if shapes are unavailable.
                coreml_encoder = const_cast<void *>(
                    clip_coreml_loadModel_units(ctx_params.coreml_model_path,
                                                resolve_coreml_units(ctx_params.coreml_compute_units)));
                coreml_planned = coreml_encoder != nullptr;
            }
        }
        fprintf(stderr, "[trace] encoder probed: %p planned=%d\n", coreml_encoder, (int) coreml_planned);
        fflush(stderr);
#endif

        vision_context_params effective = ctx_params;
        if (coreml_encoder) {
            effective.use_gpu = false; // no ggml graph when CoreML handles the tower
        }

        fprintf(stderr, "[trace] creating loader (no GPU backend when encoder)\n");
        fflush(stderr);
        // Light-mode loader when the encoder covers the tower.
        vision_model_loader loader(fname, /*light=*/coreml_encoder != nullptr);
        w = new vision_weights(effective);
        ctx_vision = new vision_ctx(effective, w);
        vtrace("[trace] ctx created\n");
        // Read hparams first: CoreML needs patch_size for the fixed grid.
        loader.load_hparams(w->model);
        vtrace("[trace] hparams loaded\n");

#if defined(ENABLE_COREML)
        if (coreml_planned) {
            // Shapes come from the loaded encoder or metadata.json.
            int capacity = 0, out_tokens = 0, embed_dim = 0, pos_dim = 0;
            int grid_w = 0, grid_h = 0;
            if (coreml_encoder) {
                ctx_vision->coreml_model = coreml_encoder;
                capacity   = clip_coreml_patch_capacity(coreml_encoder);
                out_tokens = clip_coreml_output_tokens(coreml_encoder);
                embed_dim  = clip_coreml_embed_dim(coreml_encoder);
                pos_dim    = clip_coreml_pos_dim(coreml_encoder);
                clip_coreml_grid(coreml_encoder, &grid_w, &grid_h);
            } else {
                capacity   = planned_capacity;
                out_tokens = planned_tokens;
                embed_dim  = planned_embed;
                pos_dim    = planned_pos;
                clip_coreml_read_grid(ctx_params.coreml_model_path, &grid_w, &grid_h);
                ctx_vision->coreml_deferred = true;
            }
            ctx_vision->coreml_capacity = capacity;
            ctx_vision->coreml_tokens   = out_tokens;
            ctx_vision->coreml_embed    = embed_dim;
            ctx_vision->coreml_pos_dim  = pos_dim;
            ctx_vision->coreml_units    = resolve_coreml_units(ctx_params.coreml_compute_units);
            ctx_vision->coreml_grid_w   = grid_w;
            ctx_vision->coreml_grid_h   = grid_h;
            // Encoder path logs via vtrace.
            vtrace("[vision] encoder %s: %d patches -> %d tokens, %d dim, units=%s\n",
                   coreml_encoder ? "loaded" : "planned", capacity, out_tokens, embed_dim,
                   ctx_vision->coreml_units == 1 ? "cpu+gpu"
                 : ctx_vision->coreml_units == 2 ? "auto(all)" : "cpu+ane");
            ctx_vision->coreml_model_path = ctx_params.coreml_model_path;
            // Strip capacity is the patch count; layout comes from the exported grid.
            if (capacity > 0) {
                ctx_vision->coreml_fixed_grid = capacity;
                if (grid_w > 0 && grid_h > 0) {
                    vtrace("[vision] encoder grid = %dx%d patches (%dx%d px), strip %d "
                           "(pos input: %s)\n",
                           grid_w, grid_h, grid_w * ctx_vision->model.hparams.patch_size,
                           grid_h * ctx_vision->model.hparams.patch_size, capacity,
                           pos_dim > 0 ? "host-gathered" : "baked in the weights");
                } else {
                    vtrace("[vision] encoder strip = %d patch slots, grid unknown "
                           "(no grid.txt); tiles will be letterboxed by area\n", capacity);
                }
            }
            loader.skip_prefix = "v.";

            // Load only hparams and the position table.
            loader.load_position_table(*w);
            vtrace("[vision] position table read on demand (%d x %d x %d)\n",
                    w->pos_table_nps, w->pos_table_nps, w->pos_table_dim);
        } else if (ctx_params.coreml_model_path && ctx_params.coreml_model_path[0] != '\0') {
            LOG_WRN("%s: could not load CoreML encoder at %s; using ggml\n",
                    __func__, ctx_params.coreml_model_path);
        }
#endif

        if (ctx_vision->coreml_model == nullptr) {
            loader.load_tensors(*w);
            // Compute buffer is only needed for the ggml graph.
            vision_alloc_compute_meta(*ctx_vision);
        }
    } catch (const std::exception & e) {
        // Log to stderr directly on the encoder path.
        vtrace("[vision] init failed: %s\n", e.what());
        if (ctx_vision) {
            delete ctx_vision;
        }
        if (w) {
            delete w;
        }
        return nullptr;
    }
    ctx_vision->owns_weights = true;
    return ctx_vision;
}

void vision_free(vision_ctx * ctx) {
    if (ctx == nullptr) {
        return;
    }
#if defined(ENABLE_COREML)
    if (ctx->coreml_model) {
        clip_coreml_closeModel(ctx->coreml_model);
        ctx->coreml_model = nullptr;
    }
#endif
    vision_weights * w = ctx->owns_weights ? ctx->weights : nullptr;
    delete ctx;
    vision_weights_free(w);
}

struct vision_weights * vision_weights_load(const char * fname, struct vision_context_params ctx_params) {
    vision_g_logger_state.verbosity_thold = ctx_params.verbosity;
    vision_weights * w = nullptr;

    try {
        vision_model_loader loader(fname);
        w = new vision_weights(ctx_params);
        loader.load_hparams(w->model);
        loader.load_tensors(*w);
        LOG_INF("%s: vision weights loaded once from %s (weight buffer %.2f MiB)\n", __func__, fname,
                w->buffer_size / 1024.0 / 1024.0);
    } catch (const std::exception & e) {
        LOG_ERR("%s: failed to load model '%s': %s\n", __func__, fname, e.what());
        if (w) {
            delete w;
        }
        return nullptr;
    }
    return w;
}

void vision_weights_free(struct vision_weights * w) {
    if (w == nullptr) {
        return;
    }
    delete w;
}

struct vision_ctx * vision_init_from_weights(struct vision_weights * w, struct vision_context_params ctx_params, bool own_weights) {
    if (w == nullptr) {
        LOG_ERR("%s: shared weights is null\n", __func__);
        return nullptr;
    }
    if (ctx_params.coreml_model_path && ctx_params.coreml_model_path[0] != '\0') {
        LOG_WRN("%s: CoreML encoder is not supported on shared weights; using the ggml path\n", __func__);
        ctx_params.coreml_model_path = nullptr;
    }
    vision_ctx * ctx_vision = nullptr;

    try {
        ctx_vision = new vision_ctx(ctx_params, w);
        vision_alloc_compute_meta(*ctx_vision);
    } catch (const std::exception & e) {
        LOG_ERR("%s: failed to create vision exec ctx from shared weights: %s\n", __func__, e.what());
        if (ctx_vision) {
            delete ctx_vision;
        }
        if (own_weights) {
            vision_weights_free(w);
        }
        return nullptr;
    }
    ctx_vision->owns_weights = own_weights;
    return ctx_vision;
}

// Preload the CoreML encoder before loading the LLM model.
bool vision_coreml_preload(const char * modelc_path) {
#if defined(ENABLE_COREML)
    if (!modelc_path || !*modelc_path) {
        return false;
    }
    if (g_preloaded_encoder != nullptr) {
        return true;
    }
    g_preloaded_encoder = const_cast<void *>(clip_coreml_loadModel_units(modelc_path, 0));
    fprintf(stderr, "[vision] preload encoder %s -> %p\n", modelc_path, g_preloaded_encoder);
    fflush(stderr);
    return g_preloaded_encoder != nullptr;
#else
    (void) modelc_path;
    return false;
#endif
}

bool vision_coreml_active(const struct vision_ctx * ctx) {
    return ctx != nullptr && (ctx->coreml_model != nullptr || ctx->coreml_deferred);
}

void vision_set_fixed_grid(struct vision_ctx * ctx, int n) {
    if (ctx != nullptr) {
        ctx->coreml_fixed_grid = n;
    }
}

void vision_set_fixed_grid_2d(struct vision_ctx * ctx, int gw, int gh) {
    if (ctx != nullptr) {
        ctx->coreml_fixed_grid = gw * gh;
        ctx->coreml_grid_w = gw;
        ctx->coreml_grid_h = gh;
    }
}


//
// vision processor
//
struct vision_image_u8 * vision_image_u8_init() {
    return new vision_image_u8();
}

struct vision_image_f32 * vision_image_f32_init() {
    return new vision_image_f32();
}

struct vision_image_f32_batch * vision_image_f32_batch_init() {
    return new vision_image_f32_batch();
}

void vision_image_u8_free(struct vision_image_u8  * img) { if (img) delete img; }
void vision_image_f32_free(struct vision_image_f32 * img) { if (img) delete img; }

static void normalize_image_u8_to_f32(const vision_image_u8 & src, vision_image_f32 & dst, const float mean[3], const float std[3]) {
    dst.nx = src.nx;
    dst.ny = src.ny;
    // Use the pre-crop grid for CoreML position rows.
    dst.src_nx = src.src_nx > 0 ? src.src_nx : src.nx;
    dst.src_ny = src.src_ny > 0 ? src.src_ny : src.ny;
    dst.buf.resize(src.buf.size());

    // TODO @ngxson : seems like this could be done more efficiently on cgraph
    for (size_t i = 0; i < src.buf.size(); ++i) {
        int c = i % 3; // rgb
        dst.buf[i] = (static_cast<float>(src.buf[i]) / 255.0f - mean[c]) / std[c];
    }
}

struct image_manipulation {
    // Bilinear resize function
    static void bilinear_resize(const vision_image_u8& src, vision_image_u8& dst, int target_width, int target_height) {
        dst.nx = target_width;
        dst.ny = target_height;
        dst.buf.resize(3 * target_width * target_height);

        float x_ratio = static_cast<float>(src.nx - 1) / target_width;
        float y_ratio = static_cast<float>(src.ny - 1) / target_height;

        for (int y = 0; y < target_height; y++) {
            for (int x = 0; x < target_width; x++) {
                float px = x_ratio * x;
                float py = y_ratio * y;
                int x_floor = static_cast<int>(px);
                int y_floor = static_cast<int>(py);
                float x_lerp = px - x_floor;
                float y_lerp = py - y_floor;

                for (int c = 0; c < 3; c++) {
                    float top = lerp(
                        static_cast<float>(src.buf[3 * (y_floor * src.nx + x_floor) + c]),
                        static_cast<float>(src.buf[3 * (y_floor * src.nx + (x_floor + 1)) + c]),
                        x_lerp
                    );
                    float bottom = lerp(
                        static_cast<float>(src.buf[3 * ((y_floor + 1) * src.nx + x_floor) + c]),
                        static_cast<float>(src.buf[3 * ((y_floor + 1) * src.nx + (x_floor + 1)) + c]),
                        x_lerp
                    );
                    dst.buf[3 * (y * target_width + x) + c] = static_cast<uint8_t>(lerp(top, bottom, y_lerp));
                }
            }
        }
    }

    // PIL-compatible (Pillow Image.resize BICUBIC, a=-0.5) antialiased resize: separable, the kernel support
    // widens when shrinking, coefficients are normalized and every pass is rounded back to 8 bit.
    static void pil_bicubic_resize(const vision_image_u8 & src, vision_image_u8 & dst, int target_width, int target_height) {
        auto cubic = [](double x) -> double {
            const double a = -0.5;
            x = std::fabs(x);
            if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
            return 0.0;
        };
        auto to_u8 = [](double v) -> uint8_t {
            return (uint8_t) std::min(std::max((int) std::floor(v + 0.5), 0), 255);
        };
        // one pass along an axis: in_n -> out_n samples, other = number of lines, stride_in/stride_line in bytes of a channel triple
        auto pass = [&](const std::vector<uint8_t> & in, std::vector<uint8_t> & out, int in_n, int out_n, int lines, bool horizontal, int in_w, int out_w) {
            const double scale   = (double) in_n / out_n;
            const double filterscale = std::max(scale, 1.0);
            const double support = 2.0 * filterscale;
            for (int o = 0; o < out_n; o++) {
                const double center = (o + 0.5) * scale;
                int xmin = (int) (center - support + 0.5);
                int xmax = (int) (center + support + 0.5);
                if (xmin < 0) xmin = 0;
                if (xmax > in_n) xmax = in_n;
                std::vector<double> w(xmax - xmin);
                double sum = 0.0;
                for (int x = 0; x < xmax - xmin; x++) {
                    w[x] = cubic((x + xmin - center + 0.5) / filterscale);
                    sum += w[x];
                }
                if (sum != 0.0) for (auto & v : w) v /= sum;
                for (int l = 0; l < lines; l++) {
                    for (int c = 0; c < 3; c++) {
                        double acc = 0.0;
                        for (int x = 0; x < xmax - xmin; x++) {
                            const int i = x + xmin;
                            const size_t idx = horizontal ? 3 * ((size_t) l * in_w + i) + c : 3 * ((size_t) i * in_w + l) + c;
                            acc += w[x] * in[idx];
                        }
                        const size_t oidx = horizontal ? 3 * ((size_t) l * out_w + o) + c : 3 * ((size_t) o * out_w + l) + c;
                        out[oidx] = to_u8(acc);
                    }
                }
            }
        };
        std::vector<uint8_t> in(src.buf.size());
        for (size_t i = 0; i < in.size(); i++) in[i] = (uint8_t) src.buf[i];
        std::vector<uint8_t> mid((size_t) 3 * target_width * src.ny);
        pass(in, mid, src.nx, target_width, src.ny, true, src.nx, target_width);
        std::vector<uint8_t> out((size_t) 3 * target_width * target_height);
        pass(mid, out, src.ny, target_height, target_width, false, target_width, target_width);
        dst.nx = target_width;
        dst.ny = target_height;
        dst.buf.resize(out.size());
        for (size_t i = 0; i < out.size(); i++) dst.buf[i] = out[i];
    }

    // Bicubic resize function
    // part of image will be cropped if the aspect ratio is different
    static bool bicubic_resize(const vision_image_u8 & img, vision_image_u8 & dst, int target_width, int target_height) {
        const int nx = img.nx;
        const int ny = img.ny;

        dst.nx = target_width;
        dst.ny = target_height;
        dst.buf.resize(3 * target_width * target_height);

        // Tap indices and fractional offsets depend only on the output axis
        // position, so they are precomputed once instead of being recomputed
        // for every pixel, channel and tap.
        struct AxisSample {
            int   indices[4];
            float fraction;
        };

        auto make_axis_sample = [](float coordinate, int limit) {
            AxisSample sample{};
            const int  base = static_cast<int>(coordinate);
            sample.indices[0] = clip(base - 1, 0, limit - 1);
            sample.indices[1] = clip(base,     0, limit - 1);
            sample.indices[2] = clip(base + 1, 0, limit - 1);
            sample.indices[3] = clip(base + 2, 0, limit - 1);
            sample.fraction = coordinate - base;
            return sample;
        };

        const float tx = static_cast<float>(nx) / static_cast<float>(target_width);
        const float ty = static_cast<float>(ny) / static_cast<float>(target_height);

        std::vector<AxisSample> x_samples(static_cast<size_t>(target_width));
        std::vector<AxisSample> y_samples(static_cast<size_t>(target_height));
        for (int j = 0; j < target_width; ++j) {
            x_samples[static_cast<size_t>(j)] = make_axis_sample(tx * j, nx);
        }
        for (int i = 0; i < target_height; ++i) {
            y_samples[static_cast<size_t>(i)] = make_axis_sample(ty * i, ny);
        }

        // Bicubic interpolation, adapted from ViT.cpp. Inspired by:
        //    -> https://github.com/yglukhov/bicubic-interpolation-image-processing/blob/master/libimage.c#L36
        //    -> https://en.wikipedia.org/wiki/Bicubic_interpolation
        //
        // The interpolation is separable: a horizontal pass is applied to the
        // four contributing rows, then a vertical pass combines those results.

        for (int i = 0; i < target_height; ++i) {
            const AxisSample & ys = y_samples[static_cast<size_t>(i)];
            for (int j = 0; j < target_width; ++j) {
                const AxisSample & xs = x_samples[static_cast<size_t>(j)];
                const size_t dst_base = (static_cast<size_t>(i) * target_width + j) * 3;
                for (int c = 0; c < 3; ++c) {
                    float row_values[4] = {};
                    for (int r = 0; r < 4; ++r) {
                        const size_t row_base = static_cast<size_t>(ys.indices[r]) * nx * 3;
                        const float  d0       = img.buf[row_base + static_cast<size_t>(xs.indices[0]) * 3 + c]
                                              - img.buf[row_base + static_cast<size_t>(xs.indices[1]) * 3 + c];
                        const float  d2       = img.buf[row_base + static_cast<size_t>(xs.indices[2]) * 3 + c]
                                              - img.buf[row_base + static_cast<size_t>(xs.indices[1]) * 3 + c];
                        const float  d3       = img.buf[row_base + static_cast<size_t>(xs.indices[3]) * 3 + c]
                                              - img.buf[row_base + static_cast<size_t>(xs.indices[1]) * 3 + c];
                        const float  a0       = img.buf[row_base + static_cast<size_t>(xs.indices[1]) * 3 + c];
                        const float  a1       = -1.0 / 3 * d0 + d2 - 1.0 / 6 * d3;
                        const float  a2       =  1.0 / 2 * d0 + 1.0 / 2 * d2;
                        const float  a3       = -1.0 / 6 * d0 - 1.0 / 2 * d2 + 1.0 / 6 * d3;
                        const float  dx       = xs.fraction;
                        row_values[r] = a0 + a1 * dx + a2 * dx * dx + a3 * dx * dx * dx;
                    }
                    const float d0    = row_values[0] - row_values[1];
                    const float d2    = row_values[2] - row_values[1];
                    const float d3    = row_values[3] - row_values[1];
                    const float a0    = row_values[1];
                    const float a1    = -1.0 / 3 * d0 + d2 - 1.0 / 6 * d3;
                    const float a2    =  1.0 / 2 * d0 + 1.0 / 2 * d2;
                    const float a3    = -1.0 / 6 * d0 - 1.0 / 2 * d2 + 1.0 / 6 * d3;
                    const float dy    = ys.fraction;
                    const float value = a0 + a1 * dy + a2 * dy * dy + a3 * dy * dy * dy;
                    dst.buf[dst_base + c] = static_cast<uint8_t>(std::min(std::max(std::round(value), 0.0f), 255.0f));
                }
            }
        }

        return true;
    }

    // llava-1.6 type of resize_and_pad
    // if the ratio is not 1:1, padding with pad_color will be applied
    // pad_color is single channel, default is 0 (black)
    static void resize_and_pad_image(const vision_image_u8 & image, vision_image_u8 & dst, const vision_image_size & target_resolution, std::array<uint8_t, 3> pad_color = {0, 0, 0}) {
        int target_width  = target_resolution.width;
        int target_height = target_resolution.height;

        float scale_w = static_cast<float>(target_width) / image.nx;
        float scale_h = static_cast<float>(target_height) / image.ny;

        int new_width, new_height;

        if (scale_w < scale_h) {
            new_width  = target_width;
            new_height = std::min(static_cast<int>(std::ceil(image.ny * scale_w)), target_height);
        } else {
            new_height = target_height;
            new_width  = std::min(static_cast<int>(std::ceil(image.nx * scale_h)), target_width);
        }

        vision_image_u8 resized_image;
        pil_bicubic_resize(image, resized_image, new_width, new_height);

        vision_image_u8 padded_image;
        padded_image.nx = target_width;
        padded_image.ny = target_height;
        padded_image.buf.resize(3 * target_width * target_height);

        // Fill the padded image with the fill color
        for (size_t i = 0; i < padded_image.buf.size(); i += 3) {
            padded_image.buf[i]     = pad_color[0];
            padded_image.buf[i + 1] = pad_color[1];
            padded_image.buf[i + 2] = pad_color[2];
        }

        // Calculate padding offsets
        int pad_x = (target_width  - new_width)  / 2;
        int pad_y = (target_height - new_height) / 2;

        // Copy the resized image into the center of the padded buffer
        for (int y = 0; y < new_height; ++y) {
            for (int x = 0; x < new_width; ++x) {
                for (int c = 0; c < 3; ++c) {
                    padded_image.buf[3 * ((y + pad_y) * target_width + (x + pad_x)) + c] = resized_image.buf[3 * (y * new_width + x) + c];
                }
            }
        }
        dst = std::move(padded_image);
    }

    static void crop_image(const vision_image_u8 & image, vision_image_u8 & dst, int x, int y, int w, int h) {
        dst.nx = w;
        dst.ny = h;
        dst.buf.resize(3 * w * h);

        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < w; ++j) {
                int src_idx = 3 * ((y + i)*image.nx + (x + j));
                int dst_idx = 3 * (i*w + j);
                dst.buf[dst_idx]     = image.buf[src_idx];
                dst.buf[dst_idx + 1] = image.buf[src_idx + 1];
                dst.buf[dst_idx + 2] = image.buf[src_idx + 2];
            }
        }
    }

    // calculate the size of the **resized** image, while preserving the aspect ratio
    // the calculated size will be aligned to the nearest multiple of align_size
    // if H or W size is larger than max_dimension, it will be resized to max_dimension
    static vision_image_size calc_size_preserved_ratio(const vision_image_size & inp_size, const int align_size, const int max_dimension) {
        if (inp_size.width <= 0 || inp_size.height <= 0 || align_size <= 0 || max_dimension <= 0) {
            return {0, 0};
        }

        float scale = std::min(1.0f, std::min(static_cast<float>(max_dimension) / inp_size.width,
                                              static_cast<float>(max_dimension) / inp_size.height));

        float target_width_f  = static_cast<float>(inp_size.width)  * scale;
        float target_height_f = static_cast<float>(inp_size.height) * scale;

        int aligned_width  = VISION_ALIGN((int)target_width_f,  align_size);
        int aligned_height = VISION_ALIGN((int)target_height_f, align_size);

        return {aligned_width, aligned_height};
    }

private:
    static inline int clip(int x, int lower, int upper) {
        return std::max(lower, std::min(x, upper));
    }

    // Linear interpolation between two points
    static inline float lerp(float s, float e, float t) {
        return s + (e - s) * t;
    }
};

struct llava_uhd {
    struct slice_coordinates {
        int x;
        int y;
        vision_image_size size;
    };

    struct slice_instructions {
        vision_image_size overview_size; // size of downscaled image
        vision_image_size refined_size;  // size of image right before slicing (must be multiple of slice size)
        vision_image_size grid_size;     // grid_size.width * grid_size.height = number of slices
        std::vector<slice_coordinates> slices;
        bool padding_refined = false;  // if true, refine image will be padded to the grid size (e.g. llava-1.6)
    };

    static slice_instructions get_slice_instructions(struct vision_ctx * ctx, const vision_image_size & original_size) {
        slice_instructions res;
        const int merge_factor    = is_minicpm_o_5(ctx->model) ? 4 : 1;
        const int patch_size      = ctx->model.hparams.patch_size * merge_factor;
        const int slice_size      = ctx->model.hparams.image_size;
        const int original_width  = original_size.width;
        const int original_height = original_size.height;

        const bool has_slices    = original_size.width > slice_size || original_size.height > slice_size;


        auto best_size    = get_best_resize(original_size, slice_size, patch_size, !has_slices);
        res.overview_size = best_size;

        {
            // 🔧 [高清模式] 优先使用运行时覆盖值，否则使用模型默认值
            const int max_slice_nums = (ctx->max_slice_nums_override >= 0) 
                                       ? ctx->max_slice_nums_override 
                                       : ctx->model.hparams.minicpmv_max_slice_nums;
            const float log_ratio = log((float)original_width / original_height);
            const float ratio = (float)original_width * original_height / (slice_size * slice_size);
            const int multiple = fmin(ceil(ratio), max_slice_nums);

            // 1-tile split is the same image as overview; only slice when we get >= 2 tiles
            if (!has_slices || max_slice_nums <= 1 || multiple <= 1) {
                // Un-sliced O5 frames follow the HF processor allow_upscale behavior.
                if (is_minicpm_o_5(ctx->model)) {
                    res.overview_size = get_best_resize(original_size, slice_size, patch_size, true);
                }
                res.refined_size = vision_image_size{0, 0};
                res.grid_size    = vision_image_size{0, 0};
                return res;
            }

            auto best_grid   = get_best_grid(max_slice_nums, multiple, log_ratio);
            if (best_grid.width * best_grid.height <= 1) {
                res.refined_size = vision_image_size{0, 0};
                res.grid_size    = vision_image_size{0, 0};
                return res;
            }
            auto refine_size = get_refine_size(original_size, best_grid, slice_size, patch_size, true);
            res.grid_size    = best_grid;
            res.refined_size = refine_size;

            LOG_DBG("%s: original size: %d x %d, overview size: %d x %d, refined size: %d x %d, grid size: %d x %d\n",
                    __func__, original_width, original_height,
                    res.overview_size.width, res.overview_size.height,
                    res.refined_size.width, res.refined_size.height,
                    res.grid_size.width, res.grid_size.height);

            int width  = refine_size.width;
            int height = refine_size.height;
            int grid_x = int(width  / best_grid.width);
            int grid_y = int(height / best_grid.height);
            for (int patches_y = 0,                    ic = 0;
                    patches_y < refine_size.height && ic < best_grid.height;
                    patches_y += grid_y,              ic += 1) {
                for (int patches_x = 0,                   jc = 0;
                        patches_x < refine_size.width && jc < best_grid.width;
                        patches_x += grid_x,             jc += 1) {
                    slice_coordinates slice;
                    slice.x = patches_x;
                    slice.y = patches_y;
                    slice.size.width  = grid_x;
                    slice.size.height = grid_y;
                    res.slices.push_back(slice);
                    LOG_DBG("%s: slice %d: x=%d, y=%d, size=%dx%d\n",
                            __func__, (int)res.slices.size() - 1,
                            slice.x, slice.y, slice.size.width, slice.size.height);
                }
            }
        }

        return res;
    }

    static std::vector<vision_image_u8_ptr> slice_image(const vision_image_u8 * img, const slice_instructions & inst,
                                                       int fixed_patch_capacity = 0, int patch_size = 14,
                                                       vision_image_size encoder_grid_px = {0, 0}) {
        std::vector<vision_image_u8_ptr> output;

        const int capacity = fixed_patch_capacity;   // patch count
        // CoreML input is a fixed-capacity flat strip; fit each tile proportionally and letterbox it into the exported grid.
        const bool to_grid = encoder_grid_px.width > 0 && encoder_grid_px.height > 0;
        auto normalize = [&](vision_image_u8_ptr & tile) {
            if (capacity <= 0) {
                return;
            }
            if (to_grid && (tile->nx != encoder_grid_px.width || tile->ny != encoder_grid_px.height)) {
                // Resize to the grid and pad with gray 127 (zero in normalized space).
                vision_image_u8 letterboxed;
                image_manipulation::resize_and_pad_image(*tile, letterboxed, encoder_grid_px,
                                                         std::array<uint8_t, 3>{127, 127, 127});
                vision_image_u8_ptr out(vision_image_u8_init());
                *out = std::move(letterboxed);
                // Position rows follow the resized grid.
                out->src_nx = out->nx;
                out->src_ny = out->ny;
                tile = std::move(out);
                return;
            }
            // Keep the pre-crop grid for position lookups; pack_strip only needs the patch count.
            if (tile->src_nx <= 0) {
                tile->src_nx = tile->nx;
            }
            if (tile->src_ny <= 0) {
                tile->src_ny = tile->ny;
            }
            const int gw = tile->nx / patch_size;
            const int gh = tile->ny / patch_size;
            if (gw * gh > capacity) {
                // pack_strip truncates beyond capacity.
                LOG_DBG("%s: tile %dx%d = %d patches exceeds strip %d; tail truncated\n", __func__,
                        tile->nx, tile->ny, gw * gh, capacity);
            }
        };

        // resize to overview size
        vision_image_u8_ptr resized_img(vision_image_u8_init());
        if (to_grid) {
            // Encoder path: letterbox the whole image into the grid.
            image_manipulation::resize_and_pad_image(*img, *resized_img, encoder_grid_px,
                                                     std::array<uint8_t, 3>{127, 127, 127});
        } else {
            image_manipulation::pil_bicubic_resize(*img, *resized_img, inst.overview_size.width, inst.overview_size.height);
        }
        normalize(resized_img);
        output.push_back(std::move(resized_img));
        if (inst.slices.empty()) {
            // no slices, just return the resized image
            return output;
        }

        // resize to refined size
        vision_image_u8_ptr refined_img(vision_image_u8_init());
        if (inst.padding_refined) {
            image_manipulation::resize_and_pad_image(*img, *refined_img, inst.refined_size);
        } else {
            image_manipulation::pil_bicubic_resize(*img, *refined_img, inst.refined_size.width, inst.refined_size.height);
        }

        // create slices
        for (const auto & slice : inst.slices) {
            int x = slice.x;
            int y = slice.y;
            int w = slice.size.width;
            int h = slice.size.height;

            vision_image_u8_ptr img_slice(vision_image_u8_init());
            image_manipulation::crop_image(*refined_img, *img_slice, x, y, w, h);
            normalize(img_slice);
            output.push_back(std::move(img_slice));
        }

        return output;
    }

private:
    static vision_image_size get_best_resize(const vision_image_size & original_size, int scale_resolution, int patch_size, bool allow_upscale = false) {
        int width  = original_size.width;
        int height = original_size.height;
        if ((width * height > scale_resolution * scale_resolution) || allow_upscale) {
            float r = static_cast<float>(width) / height;
            height  = static_cast<int>(scale_resolution / std::sqrt(r));
            width   = static_cast<int>(height * r);
        }
        vision_image_size res;
        res.width  = ensure_divide(width,  patch_size);
        res.height = ensure_divide(height, patch_size);
        return res;
    }

    static vision_image_size resize_maintain_aspect_ratio(const vision_image_size & orig, const vision_image_size & target_max) {
        float scale_width  = static_cast<float>(target_max.width)  / orig.width;
        float scale_height = static_cast<float>(target_max.height) / orig.height;
        float scale = std::min(scale_width, scale_height);
        return vision_image_size{
            static_cast<int>(orig.width  * scale),
            static_cast<int>(orig.height * scale),
        };
    }

    /**
     * Selects the best resolution from a list of possible resolutions based on the original size.
     *
     * For example, when given a list of resolutions:
     *  - 100x100
     *  - 200x100
     *  - 100x200
     *  - 200x200
     *
     * And an input image of size 111x200, then 100x200 is the best fit (least wasted resolution).
     *
     * @param original_size The original size of the image
     * @param possible_resolutions A list of possible resolutions
     * @return The best fit resolution
     */
    static vision_image_size select_best_resolution(const vision_image_size & original_size, const std::vector<vision_image_size> & possible_resolutions) {
        vision_image_size best_fit;
        int min_wasted_area = std::numeric_limits<int>::max();
        int max_effective_resolution = 0;

        for (const vision_image_size & candidate : possible_resolutions) {
            auto target_size = resize_maintain_aspect_ratio(original_size, candidate);
            int effective_resolution = std::min(
                target_size.width * target_size.height,
                original_size.width * original_size.height);
            int wasted_area = (candidate.width * candidate.height) - effective_resolution;

            if (effective_resolution > max_effective_resolution || (effective_resolution == max_effective_resolution && wasted_area < min_wasted_area)) {
                max_effective_resolution = effective_resolution;
                min_wasted_area = wasted_area;
                best_fit = candidate;
            }

            LOG_DBG("%s: candidate: %d x %d, target: %d x %d, wasted: %d, effective: %d\n", __func__, candidate.width, candidate.height, target_size.width, target_size.height, wasted_area, effective_resolution);
        }

        return best_fit;
    }

    static int ensure_divide(int length, int patch_size) {
        return std::max(static_cast<int>(std::round(static_cast<float>(length) / patch_size) * patch_size), patch_size);
    }

    static vision_image_size get_refine_size(const vision_image_size & original_size, const vision_image_size & grid, int scale_resolution, int patch_size, bool allow_upscale = false) {
        int width  = original_size.width;
        int height = original_size.height;
        int grid_x = grid.width;
        int grid_y = grid.height;

        int refine_width  = ensure_divide(width, grid_x);
        int refine_height = ensure_divide(height, grid_y);

        vision_image_size grid_size;
        grid_size.width  = refine_width  / grid_x;
        grid_size.height = refine_height / grid_y;

        auto best_grid_size  = get_best_resize(grid_size, scale_resolution, patch_size, allow_upscale);
        int best_grid_width  = best_grid_size.width;
        int best_grid_height = best_grid_size.height;

        vision_image_size refine_size;
        refine_size.width  = best_grid_width  * grid_x;
        refine_size.height = best_grid_height * grid_y;
        return refine_size;
    }

    static vision_image_size get_best_grid(const int max_slice_nums, const int multiple, const float log_ratio) {
        std::vector<int> candidate_split_grids_nums;
        for (int i : {multiple - 1, multiple, multiple + 1}) {
            if (i == 1 || i > max_slice_nums) {
                continue;
            }
            candidate_split_grids_nums.push_back(i);
        }

        std::vector<vision_image_size> candidate_grids;
        for (int split_grids_nums : candidate_split_grids_nums) {
            int m = 1;
            while (m <= split_grids_nums) {
                if (split_grids_nums % m == 0) {
                    candidate_grids.push_back(vision_image_size{m, split_grids_nums / m});
                }
                ++m;
            }
        }

        vision_image_size best_grid{1, 1};
        float min_error = std::numeric_limits<float>::infinity();
        for (const auto& grid : candidate_grids) {
            float error = std::abs(log_ratio - std::log(1.0 * grid.width / grid.height));
            if (error < min_error) {
                best_grid = grid;
                min_error = error;
            }
        }
        return best_grid;
    }
};

bool vision_image_preprocess(struct vision_ctx * ctx, const vision_image_u8 * img, struct vision_image_f32_batch * res_imgs) {
    vision_image_size original_size{img->nx, img->ny};
    auto & params = ctx->model.hparams;

    switch (ctx->model.model_type) {
        case MiniCPM_o:
        case MiniCPM_o_5: {
            // TODO(o5): preprocess should follow mtmd llava-uhd (bilinear, (src-1)/(dst-1))
            //           see llama.cpp tools/mtmd/mtmd.cpp::PROJECTOR_TYPE_MINICPMV4_6
            //           (PR currently shares MiniCPM-o's bicubic path for the o-5 vit)
            auto inst = llava_uhd::get_slice_instructions(ctx, original_size);

            // Normalize the tile proportionally into the fixed exported grid (gray 127 padding).
            if (ctx->coreml_grid_w > 0 && ctx->coreml_grid_h > 0) {
                const int psz = ctx->model.hparams.patch_size;
                inst.overview_size.width  = ctx->coreml_grid_w * psz;
                inst.overview_size.height = ctx->coreml_grid_h * psz;
                vtrace("[vision] overview letterboxed to %dx%d (encoder grid %dx%d)\n",
                       inst.overview_size.width, inst.overview_size.height,
                       ctx->coreml_grid_w, ctx->coreml_grid_h);
            }

            std::vector<vision_image_u8_ptr> imgs = llava_uhd::slice_image(
                img, inst, ctx->coreml_fixed_grid, ctx->model.hparams.patch_size,
                vision_image_size{ ctx->coreml_grid_w * ctx->model.hparams.patch_size,
                                   ctx->coreml_grid_h * ctx->model.hparams.patch_size });

            // Debug only: OMNI_VISION_OVERVIEW_RAW=<file> replaces the overview pixels with an
            // externally resized RGB24 image of exactly overview_size (used to separate the
            // resampling kernel from the rest of the vision path when aligning with Python).
            if (const char * raw = std::getenv("OMNI_VISION_OVERVIEW_RAW")) {
                std::ifstream f(raw, std::ios::binary);
                if (f && !imgs.empty() && imgs[0]) {
                    std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                    if (data.size() == imgs[0]->buf.size()) {
                        std::memcpy(imgs[0]->buf.data(), data.data(), data.size());
                        LOG_WRN("%s: overview replaced by %s\n", __func__, raw);
                    } else {
                        LOG_ERR("%s: %s has %zu bytes, expected %zu\n", __func__, raw, data.size(), imgs[0]->buf.size());
                    }
                }
            }

            for (size_t i = 0; i < imgs.size(); ++i) {
                // vision_image_save_to_bmp(*imgs[i], "slice_" + std::to_string(i) + ".bmp");
                vision_image_f32_ptr res(vision_image_f32_init());
                normalize_image_u8_to_f32(*imgs[i], *res, params.image_mean, params.image_std);
                res_imgs->entries.push_back(std::move(res));
            }

                res_imgs->grid_x = inst.grid_size.width;
            res_imgs->grid_y = inst.grid_size.height;
            return true;
        }
        default:
            GGML_ABORT("Unknown image preprocessing type");
    }
}

static std::vector<std::vector<std::vector<float>>> get_1d_sincos_pos_embed_from_grid_new(int embed_dim, const std::vector<std::vector<float>> & pos) {
    assert(embed_dim % 2 == 0);
    int H = pos.size();
    int W = pos[0].size();

    std::vector<float> omega(embed_dim / 2);
    for (int i = 0; i < embed_dim / 2; ++i) {
        omega[i] = 1.0 / pow(10000.0, static_cast<float>(i) / (embed_dim / 2));
    }

    std::vector<std::vector<std::vector<float>>> emb(H, std::vector<std::vector<float>>(W, std::vector<float>(embed_dim)));
    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            for (int d = 0; d < embed_dim / 2; ++d) {
                float out_value = pos[h][w] * omega[d];
                emb[h][w][d] = sin(out_value);
                emb[h][w][d + embed_dim / 2] = cos(out_value);
            }
        }
    }

    return emb;
}

static std::vector<std::vector<std::vector<float>>> get_2d_sincos_pos_embed_from_grid(int embed_dim, const std::vector<std::vector<std::vector<float>>> & grid) {
    assert(embed_dim % 2 == 0);
    std::vector<std::vector<std::vector<float>>> emb_h = get_1d_sincos_pos_embed_from_grid_new(embed_dim / 2, grid[0]); // (H, W, D/2)
    std::vector<std::vector<std::vector<float>>> emb_w = get_1d_sincos_pos_embed_from_grid_new(embed_dim / 2, grid[1]); // (H, W, D/2)

    int H = emb_h.size();
    int W = emb_h[0].size();
    std::vector<std::vector<std::vector<float>>> emb(H, std::vector<std::vector<float>>(W, std::vector<float>(embed_dim)));

    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            for (int d = 0; d < embed_dim / 2; ++d) {
                emb[h][w][d] = emb_h[h][w][d];
                emb[h][w][d + embed_dim / 2] = emb_w[h][w][d];
            }
        }
    }
    return emb;
}

static std::vector<std::vector<float>> get_2d_sincos_pos_embed(int embed_dim, const std::pair<int, int> image_size) {
    int grid_h_size = image_size.first;
    int grid_w_size = image_size.second;

    std::vector<float> grid_h(grid_h_size);
    std::vector<float> grid_w(grid_w_size);

    for (int i = 0; i < grid_h_size; ++i) {
        grid_h[i] = static_cast<float>(i);
    }
    for (int i = 0; i < grid_w_size; ++i) {
        grid_w[i] = static_cast<float>(i);
    }

    std::vector<std::vector<float>> grid(grid_h_size, std::vector<float>(grid_w_size));
    for (int h = 0; h < grid_h_size; ++h) {
        for (int w = 0; w < grid_w_size; ++w) {
            grid[h][w] = grid_w[w];
        }
    }
    std::vector<std::vector<std::vector<float>>> grid_2d = {grid, grid};
    for (int h = 0; h < grid_h_size; ++h) {
        for (int w = 0; w < grid_w_size; ++w) {
            grid_2d[0][h][w] = grid_h[h];
            grid_2d[1][h][w] = grid_w[w];
        }
    }

    std::vector<std::vector<std::vector<float>>> pos_embed_3d = get_2d_sincos_pos_embed_from_grid(embed_dim, grid_2d);

    int H = image_size.first;
    int W = image_size.second;
    std::vector<std::vector<float>> pos_embed_2d(H * W, std::vector<float>(embed_dim));
    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            pos_embed_2d[w * H + h] = pos_embed_3d[h][w];
        }
    }

    return pos_embed_2d;
}

// Per-(grid, embed_dim) tables shared by the ggml and TensorRT paths. Building them
// costs ~4M sin/cos pairs for a typical image (tens of ms), which dwarfs the encoder
// itself once TensorRT is in play, so memoize on the grid size.
struct vision_pos_tables {
    std::vector<int32_t> positions;   // [n_pos] bucketed ids into the learned ViT pos embd
    std::vector<float>   pos_embed;   // [n_pos * embed_dim] 2D sincos for the resampler
};

static std::mutex g_pos_tables_mutex;
static std::map<std::tuple<int, int, int, int, int>, std::shared_ptr<const vision_pos_tables>> g_pos_tables;
static std::deque<std::tuple<int, int, int, int, int>> g_pos_tables_order;
// Each entry is ~16 MB for a 1020-patch image, so keep only the few most recent grids.
static constexpr size_t g_pos_tables_max_entries = 8;

// embed_dim <= 0 skips the sincos table (projectors that do not use it).
//
// grid_w/grid_h are the pre-crop grid; pos_w/pos_h are the tensor patch grid (-1 = same).
static std::shared_ptr<const vision_pos_tables> vision_get_pos_tables(int pos_w, int pos_h, int embed_dim,
                                                                     int grid_w = -1, int grid_h = -1) {
    if (grid_w <= 0) grid_w = pos_w;
    if (grid_h <= 0) grid_h = pos_h;
    const auto key = std::make_tuple(pos_w, pos_h, embed_dim, grid_w, grid_h);

    std::lock_guard<std::mutex> lock(g_pos_tables_mutex);
    auto it = g_pos_tables.find(key);
    if (it != g_pos_tables.end()) {
        return it->second;
    }

    auto tables = std::make_shared<vision_pos_tables>();
    const int n_pos = pos_w * pos_h;

    tables->positions.resize(n_pos);
    // Match CoreML semantics: slots outside the real grid use position 0.
    std::vector<int> bucket_coords_h(pos_h);
    std::vector<int> bucket_coords_w(pos_w);
    for (int i = 0; i < pos_h; i++) {
        bucket_coords_h[i] = (int) std::floor(70.0 * i / grid_h);
    }
    for (int i = 0; i < pos_w; i++) {
        bucket_coords_w[i] = (int) std::floor(70.0 * i / grid_w);
    }
    for (int i = 0, id = 0; i < pos_h; i++) {
        for (int j = 0; j < pos_w; j++) {
            const bool outside = (j >= grid_w) || (i >= grid_h);
            tables->positions[id++] = outside ? 0
                : bucket_coords_h[i] * 70 + bucket_coords_w[j];
        }
    }
    // OMNI_VISION_POS_ZERO diagnostic switch.
    if (std::getenv("VISION_AB_ZERO_POS")) {
        std::fill(tables->positions.begin(), tables->positions.end(), 0);
    }

    if (embed_dim > 0) {
        auto pos_embed_t = get_2d_sincos_pos_embed(embed_dim, std::make_pair(pos_w, pos_h));
        tables->pos_embed.resize(static_cast<size_t>(n_pos) * embed_dim);
        for (int i = 0; i < n_pos; ++i) {
            std::copy(pos_embed_t[i].begin(), pos_embed_t[i].end(),
                      tables->pos_embed.begin() + static_cast<size_t>(i) * embed_dim);
        }
    }

    g_pos_tables.emplace(key, tables);
    g_pos_tables_order.push_back(key);
    while (g_pos_tables_order.size() > g_pos_tables_max_entries) {
        g_pos_tables.erase(g_pos_tables_order.front());
        g_pos_tables_order.pop_front();
    }
    return tables;
}


//
// vision query
//
std::mutex & vision_encode_mutex(struct vision_ctx * ctx) {
    return ctx->encode_mtx;
}

int vision_n_output_tokens_for_image(const struct vision_ctx * ctx, const vision_image_f32 * img) {
    const auto & params = ctx->model.hparams;
    int n_patches = 64;
    omni_model_type proj = ctx->model.model_type;

    switch (proj) {
        case MiniCPM_o:
            {
                // Use actual config value if available, otherwise fall back to hardcoded values
                if (params.minicpmv_query_num > 0) {
                    n_patches = params.minicpmv_query_num;
                } else {
                    // Fallback to hardcoded values for legacy models
                    if (params.minicpmv_version == 20) {
                        n_patches = 96;
                    } else if (params.minicpmv_version == 25) {
                        n_patches = 64;
                    } else if (params.minicpmv_version == 26) {
                        n_patches = 64;
                    } else if (params.minicpmv_version == 40) {
                        // MiniCPM-V 4.0
                        n_patches = 64;
                    } else if (params.minicpmv_version == 45) {
                        // MiniCPM-V 4.5
                        n_patches = 64;
                    } else if (params.minicpmv_version == 100045) {
                        // MiniCPM-o 4.5
                        n_patches = 64;
                    } else {
                        GGML_ABORT("Unknown minicpmv version");
                    }
                }
            } break;
        case MiniCPM_o_5:
            {
                // Token count follows the fixed encoder strip, independent of the tile grid.
                if (ctx->coreml_tokens > 0) {
                    return ctx->coreml_tokens;
                }
                // ViT merger 4x + final merger 4x = 16x total spatial downsample
                const int image_width  = img ? img->nx : params.image_size;
                const int image_height = img ? img->ny : params.image_size;
                n_patches = (image_width / params.patch_size) * (image_height / params.patch_size) / 16;
            } break;
        default:
            GGML_ABORT("unsupported model type");
    }

    return n_patches;
}

int vision_n_output_tokens(const struct vision_ctx * ctx) {
    return vision_n_output_tokens_for_image(ctx, nullptr);
}

// Projector output dim read from the model tensors (shared, no execution ctx).
static int vision_model_mmproj_embd(const vision_model & model) {
    switch (model.model_type) {
        case MiniCPM_o:
            return model.mm_model_proj ? model.mm_model_proj->ne[0]
                                       : model.hparams.projection_dim;
        case MiniCPM_o_5:
            if (model.mm_ffn_down_w) {
                return model.mm_ffn_down_w->ne[1];
            }
            return model.hparams.projection_dim;
        default:
            GGML_ABORT("Unknown model type");
    }
}

int vision_n_mmproj_embd(const struct vision_ctx * ctx) {
    switch (ctx->model.model_type) {
        case MiniCPM_o:
            return vision_model_mmproj_embd(ctx->model);
        case MiniCPM_o_5:
#if defined(ENABLE_COREML)
            if (ctx->coreml_model) {
                return clip_coreml_embed_dim(ctx->coreml_model);
            }
            if (ctx->coreml_deferred && ctx->coreml_embed > 0) {
                return ctx->coreml_embed;
            }
#endif
            return vision_model_mmproj_embd(ctx->model);
        default:
            GGML_ABORT("Unknown model type");
    }
}

int vision_weights_n_mmproj_embd(const struct vision_weights * w) {
    return w ? vision_model_mmproj_embd(w->model) : -1;
}


//
// vision forward
//
bool vision_image_batch_encode(vision_ctx * ctx, const int n_threads, const vision_image_f32_batch * imgs_c_ptr, float * vec) {
    const vision_image_f32_batch & imgs = *imgs_c_ptr;
    int batch_size = imgs.entries.size();

    if (batch_size < 1) {
        return false;
    }

    // verify all images in batch have the same dimensions
    if (batch_size > 1) {
        const int ref_nx = imgs.entries[0]->nx;
        const int ref_ny = imgs.entries[0]->ny;
        for (int b = 1; b < batch_size; b++) {
            if (imgs.entries[b]->nx != ref_nx || imgs.entries[b]->ny != ref_ny) {
                LOG_ERR("%s: batch image %d has size %dx%d, expected %dx%d\n",
                        __func__, b, imgs.entries[b]->nx, imgs.entries[b]->ny, ref_nx, ref_ny);
                return false;
            }
        }
        LOG_INF("%s: batched encoding %d images of size %dx%d\n", __func__, batch_size, ref_nx, ref_ny);
    }

    // build the inference graph
    ctx->debug_print_tensors.clear();
    ggml_backend_sched_reset(ctx->sched.get());
    ggml_cgraph * gf = vision_image_build_graph(ctx, imgs);
    if (!ggml_backend_sched_alloc_graph(ctx->sched.get(), gf)) {
        LOG_ERR("%s: failed to allocate vision graph\n", __func__);
        return false;
    }

    // set inputs
    const auto & model   = ctx->model;
    const auto & hparams = model.hparams;

    const int image_size_width  = imgs.entries[0]->nx;
    const int image_size_height = imgs.entries[0]->ny;

    const int patch_size    = hparams.patch_size;
    const int num_patches   = ((image_size_width / patch_size) * (image_size_height / patch_size));
    const int n_pos = num_patches;

    // Use the pre-crop grid for position lookup.
    const int src_w  = imgs.entries[0]->src_nx > 0 ? imgs.entries[0]->src_nx : image_size_width;
    const int src_h  = imgs.entries[0]->src_ny > 0 ? imgs.entries[0]->src_ny : image_size_height;
    const int grid_w = src_w / patch_size;
    const int grid_h = src_h / patch_size;
    const int pos_w = image_size_width  / patch_size;
    const int pos_h = image_size_height / patch_size;

    auto get_inp_tensor = [&gf](const char * name) {
        ggml_tensor * inp = ggml_graph_get_tensor(gf, name);
        if (inp == nullptr) {
            GGML_ABORT("Failed to get tensor %s", name);
        }
        if (!(inp->flags & GGML_TENSOR_FLAG_INPUT)) {
            GGML_ABORT("Tensor %s is not an input tensor", name);
        }
        return inp;
    };

    auto set_input_f32 = [&get_inp_tensor](const char * name, std::vector<float> & values) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
    };

    auto set_input_i32 = [&get_inp_tensor](const char * name, std::vector<int32_t> & values) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
    };

    auto set_input_raw = [&get_inp_tensor](const char * name, const void * data, ggml_type type, size_t nbytes) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == type);
        GGML_ASSERT(ggml_nbytes(cur) == nbytes);
        ggml_backend_tensor_set(cur, data, 0, nbytes);
    };

    // set input pixel values for all images in the batch
    {
        const int nx = imgs.entries[0]->nx;
        const int ny = imgs.entries[0]->ny;
        const int n = nx * ny;
        std::vector<float> inp_raw(3 * n * batch_size);

        for (int b = 0; b < batch_size; b++) {
            float * batch_entry = inp_raw.data() + b * (3 * n);
            for (int y = 0; y < ny; y++) {
                for (int x = 0; x < nx; x++) {
                    size_t base_src = 3 * (y * nx + x);
                    size_t base_dst =      y * nx + x;
                    batch_entry[          base_dst] = imgs.entries[b]->buf[base_src    ];
                    batch_entry[1 * n + base_dst]   = imgs.entries[b]->buf[base_src + 1];
                    batch_entry[2 * n + base_dst]   = imgs.entries[b]->buf[base_src + 2];
                }
            }
        }
        set_input_f32("inp_raw", inp_raw);
    } 

    // set input per projector
    switch (ctx->model.model_type) {
        case MiniCPM_o:
            {
                const int embed_dim = vision_n_mmproj_embd(ctx);
                // positions and the sincos pos_embed are fully determined by the patch
                // grid and the embedding width, so both are cached and shared with the
                // TRT path (see vision_get_pos_tables).
                auto tables = vision_get_pos_tables(pos_w, pos_h, embed_dim, grid_w, grid_h);
                set_input_raw("positions", tables->positions.data(), GGML_TYPE_I32,
                              tables->positions.size() * sizeof(int32_t));
                // pos_embed is [embed_dim, n_pos, 1] — same for all batch elements (broadcast)
                set_input_raw("pos_embed", tables->pos_embed.data(), GGML_TYPE_F32,
                              tables->pos_embed.size() * sizeof(float));
            } break;
        case MiniCPM_o_5:
            {
                auto tables = vision_get_pos_tables(pos_w, pos_h, 0, grid_w, grid_h);
                set_input_raw("positions", tables->positions.data(), GGML_TYPE_I32,
                              tables->positions.size() * sizeof(int32_t));

                const int half_h = pos_h / 2;
                const int half_w = pos_w / 2;

                std::vector<int32_t> window_idx(n_pos);
                std::vector<int32_t> inv_window_idx(n_pos);
                {
                    int k = 0;
                    for (int wi = 0; wi < half_h; wi++) {
                        for (int wj = 0; wj < half_w; wj++) {
                            window_idx[k++] = (2*wi    ) * pos_w + (2*wj    );
                            window_idx[k++] = (2*wi    ) * pos_w + (2*wj + 1);
                            window_idx[k++] = (2*wi + 1) * pos_w + (2*wj    );
                            window_idx[k++] = (2*wi + 1) * pos_w + (2*wj + 1);
                        }
                    }
                    for (int i = 0; i < n_pos; i++) {
                        inv_window_idx[window_idx[i]] = i;
                    }
                }
                set_input_i32("vit_merger_window_idx",     window_idx);
                set_input_i32("vit_merger_inv_window_idx", inv_window_idx);

                const int64_t span = get_inp_tensor("vit_merger_window_mask")->ne[0];
                std::vector<float> window_mask_data(span * span, std::numeric_limits<float>::lowest());
                for (int wi = 0; wi < span / 4; wi++) {
                    for (int i = 0; i < 4; i++) {
                        for (int j = 0; j < 4; j++) {
                            window_mask_data[(wi*4 + i) * span + (wi*4 + j)] = 0.0f;
                        }
                    }
                }
                set_input_f32("vit_merger_window_mask", window_mask_data);

                auto make_ds_idx = [](int off_r, int off_c, int ds_h, int ds_w, int stride_w) {
                    std::vector<int32_t> idx(ds_h * ds_w);
                    for (int i = 0; i < ds_h; i++) {
                        for (int j = 0; j < ds_w; j++) {
                            idx[i * ds_w + j] = (2*i + off_r) * stride_w + (2*j + off_c);
                        }
                    }
                    return idx;
                };

                auto vit_merger_ds_0 = make_ds_idx(0, 0, half_h, half_w, pos_w);
                auto vit_merger_ds_1 = make_ds_idx(0, 1, half_h, half_w, pos_w);
                auto vit_merger_ds_2 = make_ds_idx(1, 0, half_h, half_w, pos_w);
                auto vit_merger_ds_3 = make_ds_idx(1, 1, half_h, half_w, pos_w);
                set_input_i32("vit_merger_ds_idx_0", vit_merger_ds_0);
                set_input_i32("vit_merger_ds_idx_1", vit_merger_ds_1);
                set_input_i32("vit_merger_ds_idx_2", vit_merger_ds_2);
                set_input_i32("vit_merger_ds_idx_3", vit_merger_ds_3);

                const int qh = half_h / 2;
                const int qw = half_w / 2;
                auto merger_ds_0 = make_ds_idx(0, 0, qh, qw, half_w);
                auto merger_ds_1 = make_ds_idx(0, 1, qh, qw, half_w);
                auto merger_ds_2 = make_ds_idx(1, 0, qh, qw, half_w);
                auto merger_ds_3 = make_ds_idx(1, 1, qh, qw, half_w);
                set_input_i32("merger_ds_idx_0", merger_ds_0);
                set_input_i32("merger_ds_idx_1", merger_ds_1);
                set_input_i32("merger_ds_idx_2", merger_ds_2);
                set_input_i32("merger_ds_idx_3", merger_ds_3);
            } break;
        default:
            GGML_ABORT("Unknown projector type");
    }

    // ggml_backend_cpu_set_n_threads(ctx->backend_cpu, n_threads);
    ggml_backend_dev_t dev = ggml_backend_get_device(ctx->backend_cpu);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn) {
            ggml_backend_set_n_threads_fn(ctx->backend_cpu, n_threads);
        }
    }

    auto status = ggml_backend_sched_graph_compute(ctx->sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
        return false;
    }

    // print debug nodes
    if (ctx->debug_graph) {
        LOG_INF("\n\n---\n\n");
        LOG_INF("\n\nDebug graph:\n\n");
        const char * dump_dir = std::getenv("Omni_DEBUG_GRAPH_DIR");
        for (ggml_tensor * t : ctx->debug_print_tensors) {
            std::vector<uint8_t> data(ggml_nbytes(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
            if (dump_dir && t->type == GGML_TYPE_F32) {
                // <dir>/<name>.bin holds the raw f32 data, <name>.meta the ne[]/nb[] dims
                std::string base = std::string(dump_dir) + "/" + t->name;
                FILE * fp = std::fopen((base + ".bin").c_str(), "wb");
                if (fp) {
                    std::fwrite(data.data(), 1, data.size(), fp);
                    std::fclose(fp);
                }
                fp = std::fopen((base + ".meta").c_str(), "w");
                if (fp) {
                    std::fprintf(fp, "%" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 "\n",
                                 t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
                    std::fclose(fp);
                }
            }
        }
    }

    // the last node is the embedding tensor
    ggml_tensor * embeddings = ggml_graph_node(gf, -1);

    // sanity check: output shape should be [embd_dim, n_tokens, batch_size]
    const int n_tokens_out = embeddings->ne[1];
    const int expected_n_tokens_out = vision_n_output_tokens_for_image(ctx, imgs.entries[0].get());
    if (n_tokens_out != expected_n_tokens_out) {
        LOG_ERR("%s: expected output %d tokens, got %d\n", __func__, expected_n_tokens_out, n_tokens_out);
        GGML_ABORT("Invalid number of output tokens");
    }

    // copy the embeddings to the location passed by the user
    // for batch>1, output is contiguous: [embd * n_tokens * batch_size]
    ggml_backend_tensor_get(embeddings, vec, 0, ggml_nbytes(embeddings));

    return true;
}

bool vision_image_encode(struct vision_ctx * ctx, const int n_threads, vision_image_f32 * img, float * vec) {
    vision_image_f32_batch imgs;
    vision_image_f32_ptr img_copy(vision_image_f32_init());
    *img_copy = *img;
    imgs.entries.push_back(std::move(img_copy));

#if defined(ENABLE_COREML)
    if (!ctx->coreml_model_path.empty()) {
        LOG_INF("vision use CoreML (ANE)\n");
        return vision_image_batch_encode_coreml(ctx, &imgs, vec);
    }
#endif
#if defined(ENABLE_TRT_VISION)
    if (!ctx->trt_engine_path.empty()) {
        if (vision_image_batch_encode_trt(ctx, &imgs, vec)) {
            return true;
        }
        LOG_WRN("%s: TRT vision encode failed, falling back to ggml\n", __func__);
    }
#endif
    return vision_image_batch_encode(ctx, n_threads, &imgs, vec);
}

// 🔧 [高清模式] 设置 max_slice_nums 覆盖值
void vision_set_max_slice_nums(struct vision_ctx * ctx, int max_slice_nums) {
    if (ctx) {
        ctx->max_slice_nums_override = max_slice_nums;
        LOG_INF("%s: max_slice_nums_override set to %d\n", __func__, max_slice_nums);
    }
}

// 🔧 [batch encode 开关] 设置/读取多 slice 批量编码优化
void vision_set_batch_encode(struct vision_ctx * ctx, bool enable) {
    if (ctx) {
        ctx->batch_encode = enable;
        LOG_INF("%s: vision batch encode %s\n", __func__, enable ? "enabled" : "disabled");
    }
}

bool vision_get_batch_encode(const struct vision_ctx * ctx) {
    return ctx ? ctx->batch_encode : false;
}

//
// CoreML / ANE support
//
void vision_set_coreml_model_path(struct vision_ctx * ctx, const char * coreml_model_path) {
    if (ctx && coreml_model_path) {
        ctx->coreml_model_path = std::string(coreml_model_path);
        LOG_INF("%s: CoreML model path set to: %s\n", __func__, coreml_model_path);
    }
}

// forward declaration of the static coreml encode function (defined below)
#if defined(__APPLE__) && defined(ENABLE_COREML)
static bool vision_image_encode_coreml(float * pixel_values, int32_t * position_ids, float * pos_embed_2d, float * vec, const char * coreml_model_path);
#endif

bool vision_coreml_warmup(struct vision_ctx * ctx) {
#if defined(__APPLE__) && defined(ENABLE_COREML)
    if (!ctx || ctx->coreml_model_path.empty()) {
        return false;
    }

    LOG_INF("%s: warming up vision CoreML/ANE model...\n", __func__);
    const int64_t t_start_us = ggml_time_us();

    // ANE model fixed input shapes:
    //   pixel_values:  [1, 3, 14, 14336]
    //   position_ids:  [1, 1024]
    //   pos_embed_2d:  [1024, 1, embed_dim]
    //   output:        [1, n_query, embed_dim]
    const int embed_dim = vision_n_mmproj_embd(ctx);
    const int n_query   = vision_n_output_tokens(ctx);
    const int n_pixels  = 3 * 14 * 14336;
    const int n_pos     = 1024;

    std::vector<float>   dummy_pixels(n_pixels, 0.0f);
    std::vector<int32_t> dummy_pos_ids(n_pos, 0);
    std::vector<float>   dummy_pos_embed(n_pos * embed_dim, 0.0f);
    std::vector<float>   dummy_output(n_query * embed_dim, 0.0f);

    // run a full dummy inference to trigger ANE model loading & compilation
    bool ok = vision_image_encode_coreml(
        dummy_pixels.data(), dummy_pos_ids.data(), dummy_pos_embed.data(),
        dummy_output.data(), ctx->coreml_model_path.c_str()
    );

    const int64_t t_end_us = ggml_time_us();
    if (ok) {
        LOG_INF("%s: vision CoreML/ANE warmup done in %.2f ms\n", __func__, (t_end_us - t_start_us) / 1000.0);
    } else {
        LOG_WRN("%s: vision CoreML/ANE warmup failed\n", __func__);
    }
    return ok;
#else
    (void)ctx;
    return false;
#endif
}

#if defined(ENABLE_COREML)
static bool vision_image_encode_coreml(float * pixel_values, int32_t * position_ids, float * pos_embed_2d, float * vec, const char * coreml_model_path) {
    static int flag = 0;
    static const void* coremlEncoder = NULL;
    static std::string cached_model_path = "";

    // Check if we need to load a new model
    if (flag == 0 || (coreml_model_path && cached_model_path != coreml_model_path)) {
        if (coremlEncoder) {
            omni_coreml_closeModel(coremlEncoder);
        }
        coremlEncoder = omni_coreml_loadModel(coreml_model_path);
        if (!coremlEncoder) {
            printf("Failed to load CoreML model from: %s\n", coreml_model_path ? coreml_model_path : "null");
            return false;
        }
        cached_model_path = coreml_model_path ? coreml_model_path : "";
        flag = 1;
    }
    omni_coreml_predictWith(coremlEncoder, pixel_values, position_ids, pos_embed_2d, vec);
    return true;
}
#endif

bool vision_image_batch_encode_coreml(vision_ctx * ctx, const vision_image_f32_batch * imgs_c_ptr, float * vec) {
#if defined(ENABLE_COREML)
    const vision_image_f32_batch & imgs = *imgs_c_ptr;
    int batch_size = imgs.entries.size();

    if (batch_size != 1) {
        return false; // only support batch size of 1
    }

    // Load the CoreML encoder lazily on first encode.
    if (!ctx->coreml_model && !ctx->coreml_model_path.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        ctx->coreml_model = const_cast<void *>(
            clip_coreml_loadModel_units(ctx->coreml_model_path.c_str(), ctx->coreml_units));
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        if (!ctx->coreml_model) {
            LOG_ERR("%s: deferred encoder load failed after %.0f ms\n", __func__, ms);
            return false;
        }
        fprintf(stderr, "[vision] deferred encoder loaded in %.0f ms\n", ms);
        fflush(stderr);
    }
    if (ctx->coreml_model) {
        const auto & img = imgs.entries[0];
        const int capacity    = clip_coreml_patch_capacity(ctx->coreml_model);
        const int patch       = ctx->model.hparams.patch_size;
        const int embed_dim   = clip_coreml_embed_dim(ctx->coreml_model);
        const int proj_dim    = ctx->model.hparams.projection_dim > 0
            ? ctx->model.hparams.projection_dim
            : (int) vision_n_mmproj_embd(ctx);
        const int patches    = (img->nx / patch) * (img->ny / patch);
        const int out_tokens = clip_coreml_output_tokens(ctx->coreml_model);

        // Fixed-capacity strip accepts any patch grid that fits; only invalid dimensions fall back.
        if (patches > capacity) {
            LOG_DBG("%s: %d patches > strip %d, tail will be truncated\n",
                    __func__, patches, capacity);
        }
        if ((img->nx % patch) != 0 || (img->ny % patch) != 0 || embed_dim != proj_dim) {
            LOG_WRN("%s: encoder mismatch (image %dx%d not a multiple of patch %d, dim %d vs %d), falling back\n",
                    __func__, img->nx, img->ny, patch, embed_dim, proj_dim);
            return false;
        }

        // pos_dim is 0 when the export bakes its position rows.
        const float * pos = nullptr;
        if (ctx->coreml_pos_dim > 0) {
            // Position rows follow the tile grid.
            const int src_w = img->src_nx > 0 ? img->src_nx : img->nx;
            const int src_h = img->src_ny > 0 ? img->src_ny : img->ny;
            pos = coreml_position_rows(ctx, capacity, src_w / patch, src_h / patch);
            if (!pos) {
                return false;
            }
        }
        if (clip_coreml_encode(ctx->coreml_model, img->buf.data(), img->nx, img->ny, pos, vec) != 0) {
            LOG_WRN("%s: CoreML encode failed\n", __func__);
            return false;
        }
        (void) out_tokens;
        return true;
    }

    const auto & model   = ctx->model;
    const auto & hparams = model.hparams;

    const int image_size_width  = imgs.entries[0]->nx;
    const int image_size_height = imgs.entries[0]->ny;
    const int patch_size    = hparams.patch_size;
    const int pos_w = image_size_width  / patch_size;
    const int pos_h = image_size_height / patch_size;

    std::vector<float> inp_raw;
    std::vector<int32_t> positions;
    std::vector<float> pos_embed;

    // prepare inp_raw: rearrange image pixels into patch layout for ANE
    // ANE model expects [1, 3, 14, 14336] where patches are laid out horizontally
    {
        const int max_patches = 1024;
        const int nx = max_patches * patch_size;
        const int ny = patch_size;
        const int n = nx * ny;
        inp_raw.assign(3 * n, 0.0f);

        int patch_index = 0;
        for (int i = 0; i < image_size_height && patch_index < max_patches; i += patch_size) {
            for (int j = 0; j < image_size_width && patch_index < max_patches; j += patch_size) {
                for (int pi = 0; pi < patch_size; ++pi) {
                    for (int pj = 0; pj < patch_size; ++pj) {
                        int src_index = ((i + pi) * image_size_width + (j + pj)) * 3;
                        int dst_index = nx * pi + patch_index * patch_size + pj;
                        inp_raw[dst_index]         = imgs.entries[0]->buf[src_index];
                        inp_raw[n + dst_index]     = imgs.entries[0]->buf[src_index + 1];
                        inp_raw[2 * n + dst_index] = imgs.entries[0]->buf[src_index + 2];
                    }
                }
                patch_index++;
            }
        }
    }

    // prepare position_ids
    {
        positions.assign(std::max(pos_h * pos_w, 1024), 0);
        int bucket_coords_h[1024];
        int bucket_coords_w[1024];
        for (int i = 0; i < pos_h; i++){
            bucket_coords_h[i] = std::floor(70.0*i/pos_h);
        }
        for (int i = 0; i < pos_w; i++){
            bucket_coords_w[i] = std::floor(70.0*i/pos_w);
        }
        for (int i = 0, id = 0; i < pos_h; i++){
            for (int j = 0; j < pos_w; j++){
                positions[id++] = bucket_coords_h[i]*70 + bucket_coords_w[j];
            }
        }
    }

    // prepare pos_embed_2d
    {
        int embed_dim = vision_n_mmproj_embd(ctx);

        auto pos_embed_t = get_2d_sincos_pos_embed(embed_dim, std::make_pair(pos_w, pos_h));

        pos_embed.assign(embed_dim * std::max(pos_w * pos_h, 1024), 0.0f);
        for(int i = 0; i < pos_w * pos_h; ++i){
            for(int j = 0; j < embed_dim; ++j){
                pos_embed[i * embed_dim + j] = pos_embed_t[i][j];
            }
        }
    }

    return vision_image_encode_coreml(inp_raw.data(), positions.data(), pos_embed.data(), vec, ctx->coreml_model_path.c_str());
#else
    (void)ctx; (void)imgs_c_ptr; (void)vec;
    LOG_ERR("%s: CoreML support not compiled. Rebuild with -DENABLE_COREML=ON\n", __func__);
    return false;
#endif
}

//
// TRT support
//
void vision_set_trt_vision_engine_path(struct vision_ctx * ctx, const char * engine_path) {
    if (ctx && engine_path) {
        ctx->trt_engine_path = std::string(engine_path);
        LOG_INF("%s: TRT engine path set to: %s\n", __func__, engine_path);
    }
}

#if defined(ENABLE_TRT_VISION)

// Engines are process-wide: deserializing a .plan costs seconds and the same file
// is shared by every vision_ctx (including across server re-inits / new sessions).
//
// The engine owns CUDA objects, so it must be released *before* the CUDA runtime
// tears down the context at exit. cudart registers its own atexit handler on the
// first CUDA call (inside OmniTrt::init), so registering ours afterwards makes it
// run first and keeps static-destruction order from calling into a dead context.
static std::mutex g_trt_mtx;
static std::unique_ptr<omni::vision::OmniTrt> g_trt_encoder;
static std::string g_trt_path;

static void vision_trt_release_encoder() {
    std::lock_guard<std::mutex> lock(g_trt_mtx);
    g_trt_encoder.reset();
    g_trt_path.clear();
}

static omni::vision::OmniTrt * vision_trt_acquire_encoder(const char * engine_path) {
    static std::once_flag atexit_once;

    std::lock_guard<std::mutex> lock(g_trt_mtx);

    if (g_trt_encoder && g_trt_path == engine_path) {
        return g_trt_encoder.get();
    }

    g_trt_encoder.reset();
    g_trt_path.clear();

    auto candidate = std::make_unique<omni::vision::OmniTrt>();
    if (!candidate->init(engine_path)) {
        LOG_ERR("%s: TRT engine init failed: %s\n", __func__, engine_path);
        return nullptr;
    }
    g_trt_encoder = std::move(candidate);
    g_trt_path = engine_path;

    // Registered after CUDA init so it runs before cudart's own teardown.
    std::call_once(atexit_once, []() { std::atexit(vision_trt_release_encoder); });
    return g_trt_encoder.get();
}

#endif // ENABLE_TRT_VISION

bool vision_trt_warmup(struct vision_ctx * ctx) {
#if defined(ENABLE_TRT_VISION)
    if (!ctx || ctx->trt_engine_path.empty()) {
        return false;
    }

    const auto & hparams = ctx->model.hparams;
    const int patch     = hparams.patch_size;
    const int warm_img  = hparams.warmup_image_size > 0 ? hparams.warmup_image_size : hparams.image_size;
    const int pos_w     = patch > 0 ? warm_img / patch : 0;
    const int n_pos     = pos_w * pos_w;
    if (n_pos <= 0) {
        LOG_WRN("%s: invalid warmup image size %d\n", __func__, warm_img);
        return false;
    }

    LOG_INF("%s: warming up vision TRT engine with %d patches (%dx%d image)...\n",
            __func__, n_pos, warm_img, warm_img);
    const int64_t t_start_us = ggml_time_us();

    const int embed_dim = vision_n_mmproj_embd(ctx);
    const int n_query   = vision_n_output_tokens(ctx);

    std::vector<float>   dummy_pixels(static_cast<size_t>(3) * patch * patch * n_pos, 0.0f);
    std::vector<int32_t> dummy_pos_ids(n_pos, 0);
    std::vector<float>   dummy_pos_embed(static_cast<size_t>(n_pos) * embed_dim, 0.0f);
    std::vector<float>   dummy_output(static_cast<size_t>(n_query) * embed_dim, 0.0f);

    omni::vision::OmniTrt * encoder = vision_trt_acquire_encoder(ctx->trt_engine_path.c_str());
    if (!encoder) {
        return false;
    }
    if (encoder->patch_size() != patch ||
        encoder->out_dim()  != embed_dim ||
        encoder->n_out_tokens() != n_query) {
        LOG_ERR("%s: engine shapes (patch=%d, out=%dx%d) do not match model (patch=%d, out=%dx%d)\n",
                __func__, encoder->patch_size(), encoder->n_out_tokens(), encoder->out_dim(),
                patch, n_query, embed_dim);
        return false;
    }
    if (n_pos < encoder->min_patches() || n_pos > encoder->max_patches()) {
        LOG_WRN("%s: warmup size %d patches outside engine profile [%d, %d]\n",
                __func__, n_pos, encoder->min_patches(), encoder->max_patches());
        return false;
    }

    const bool ok = encoder->run(n_pos, dummy_pixels.data(), dummy_pos_ids.data(),
                                 dummy_pos_embed.data(), dummy_output.data());

    const int64_t t_end_us = ggml_time_us();
    if (ok) {
        LOG_INF("%s: vision TRT warmup done in %.2f ms\n", __func__, (t_end_us - t_start_us) / 1000.0);
    } else {
        LOG_WRN("%s: vision TRT warmup failed, falling back to ggml vision backend\n", __func__);
    }
    return ok;
#else
    (void)ctx;
    return false;
#endif
}

bool vision_image_batch_encode_trt(vision_ctx * ctx, const vision_image_f32_batch * imgs_c_ptr, float * vec) {
#if defined(ENABLE_TRT_VISION)
    if (!ctx || !imgs_c_ptr) {
        return false;
    }
    const vision_image_f32_batch & imgs = *imgs_c_ptr;
    if (imgs.entries.size() != 1) {
        // The exported engine has a batch dimension of 1. Multi-slice batching stays
        // on the ggml path; per-image TRT still applies when the caller loops.
        return false;
    }

    const auto & hparams = ctx->model.hparams;
    const int patch_size = hparams.patch_size;

    const vision_image_f32 * img = imgs.entries[0].get();
    const int width  = img->nx;
    const int height = img->ny;
    if (patch_size <= 0 || width % patch_size != 0 || height % patch_size != 0) {
        LOG_ERR("%s: image %dx%d is not a multiple of patch size %d\n",
                __func__, width, height, patch_size);
        return false;
    }

    const int pos_w = width  / patch_size;
    const int pos_h = height / patch_size;
    const int n_pos = pos_w * pos_h;

    omni::vision::OmniTrt * encoder = vision_trt_acquire_encoder(ctx->trt_engine_path.c_str());
    if (!encoder) {
        return false;
    }

    // Guard against GGUF/engine mismatches (wrong model or a stale .plan).
    const int embed_dim = vision_n_mmproj_embd(ctx);
    const int n_query   = vision_n_output_tokens(ctx);
    if (encoder->patch_size() != patch_size) {
        LOG_ERR("%s: engine patch size %d != model patch size %d\n",
                __func__, encoder->patch_size(), patch_size);
        return false;
    }
    if (encoder->out_dim() != embed_dim || encoder->n_out_tokens() != n_query) {
        LOG_ERR("%s: engine output %dx%d != model output %dx%d\n", __func__,
                encoder->n_out_tokens(), encoder->out_dim(), n_query, embed_dim);
        return false;
    }
    if (n_pos < encoder->min_patches() || n_pos > encoder->max_patches()) {
        LOG_WRN("%s: %d patches outside engine profile [%d, %d], falling back to ggml\n",
                __func__, n_pos, encoder->min_patches(), encoder->max_patches());
        return false;
    }

    // Pack every patch into a single horizontal strip: [3, patch, patch * n_pos].
    // A patch/patch conv with stride patch on this layout yields tokens in row-major
    // patch order, matching the ggml path.
    const int strip_w = n_pos * patch_size;
    const int strip_n = strip_w * patch_size;
    std::vector<float> inp_raw(static_cast<size_t>(3) * strip_n, 0.0f);

    const float * src = img->buf.data();
    int patch_index = 0;
    for (int i = 0; i < height; i += patch_size) {
        for (int j = 0; j < width; j += patch_size) {
            for (int pi = 0; pi < patch_size; ++pi) {
                for (int pj = 0; pj < patch_size; ++pj) {
                    const int src_index = ((i + pi) * width + (j + pj)) * 3;
                    const int dst_index = strip_w * pi + patch_index * patch_size + pj;
                    inp_raw[           dst_index] = src[src_index];
                    inp_raw[  strip_n + dst_index] = src[src_index + 1];
                    inp_raw[2 * strip_n + dst_index] = src[src_index + 2];
                }
            }
            ++patch_index;
        }
    }

    // Bucketized positions + 2D sincos pos-embedding, shared with the ggml path.
    auto tables = vision_get_pos_tables(pos_w, pos_h, embed_dim);

    return encoder->run(n_pos, inp_raw.data(), tables->positions.data(), tables->pos_embed.data(), vec);
#else
    (void)ctx; (void)imgs_c_ptr; (void)vec;
    LOG_ERR("%s: TRT support not compiled. Rebuild with -DENABLE_TRT_VISION=ON\n", __func__);
    return false;
#endif
}
