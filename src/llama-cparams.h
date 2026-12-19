#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    // qwen4exp: optional operator fusions, off unless a backend opts in
    bool fused_dsv4_hc_pre  = false;
    bool fused_dsv4_hc_post = false;
    bool fused_top_k_mask    = false;
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    // 0 = use hparams.n_expert_used. Runtime top-k for MoE (prefill vs decode).
    int32_t  n_expert_used = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool external_output_head;
    bool embeddings_pre_norm;        // also extract the hidden state before the final output norm
    bool embeddings_pre_norm_masked;
    // qwen4exp: MTP hidden-state extraction variants, off unless the caller asks
    bool embeddings_nextn        = false;
    bool embeddings_nextn_masked = false; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    // qwen4exp: replay the recurrent state on rollback; off in this tree
    bool rs_replay = false;
    bool flash_attn;
    bool auto_fa;
    bool fused_gdn_ar;       // use fused gated delta net (autoregressive)
    bool fused_gdn_ch;       // use fused gated delta net (chunked)
    bool auto_fgdn;
    bool no_perf;
    bool warmup;
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer

    enum llama_context_type ctx_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    // other context this context cooperates with (draft -> target model for the
    // speculator architectures that share the target's token embedding / lm head)
    llama_context * ctx_other;
};
