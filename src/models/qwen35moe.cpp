#include "models.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <queue>
#include "llama-memory-recurrent.h"
#include "llama-moe-experts.h"
#include "llama-moe-slot.h"

void llama_model_qwen35moe::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // NextN/MTP (Qwen3.5/3.6): extra decoder block appended beyond the main stack
    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers, false);
    GGML_ASSERT(hparams.nextn_predict_layers < hparams.n_layer && "nextn_predict_layers must be < n_layer");

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    {
        const uint32_t n_main = hparams.n_layer - hparams.nextn_predict_layers;
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer; ++i) {
            hparams.recurrent_layer_arr[i] = (i < n_main) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer - hparams.nextn_predict_layers) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_122B_A10B; break;
        case 60: type = LLM_TYPE_397B_A17B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35moe::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    // ── decode 窗口的物理布局：按 (family, 量化档位) 分组，每组一个 base ──────
    //
    // 为什么必须按档位分组：**每个张量的 slot 步长必须等于该层自己的
    // bytes_per_expert**。Q4_K_M 是混合量化 —— 实测 V47 的 down 有 20 层 Q6_K
    // (860160 B/专家)、20 层 Q4_K (589824 B/专家)。若把档位不同的层都 alias 到
    // 同一个 base，非组长的视图会按**自己的**步长寻址：层内读写自洽，但**跨层
    // 会互相覆盖** —— 那是静默错误（不报错、结果错）。
    //
    // 组内所有层同档位，于是可以安全共用一个 base：
    //   base: ne[2] = prefill 容量 + Σ(组内各层宽度)
    //     ├─ prefill view（组内共享）: offset 0,                    ne[2] = prefill 容量
    //     └─ decode view（每层一份） : offset prefill 容量 + Σ前几层, ne[2] = c_il + K
    //
    // prefill 段与各层 decode 窗口**物理分离**（这是「加载/空闲期预热」的前提）：
    // 若两者重叠，prefill 会直接覆盖预热读进去的专家，预热只能在 prefill 之后重做
    // ——那笔读就会串行阻塞首 token。分离后 prefill 只写 [0, prefill 容量)，
    // 各层 decode 窗口 [prefill 容量, …) 不受影响，预热可提前到 prefill 之前。
    //
    // 代价：每组多 `prefill 容量` 个槽位（本模型 256 槽 ≈ 330 MiB/组）。
    // 进图的每个张量 ne[2] 都很小（prefill 容量或 c_il+K），于是 Metal 的
    // mul_mat_id 上限（ne[2] <= 1024）不再把 c 卡在 1024/层数。
    const int64_t dec_c = moe_decode_window();
    // 每层解码视图 = 缓存区 c + 预读暂存区 K。分区见 llama-moe-slot.cpp 的
    // install_prefetch_into_window：预读只在暂存区分配，不会淘汰缓存区条目。
    //
    // **按层宽度**：各层的「容量→miss」曲线差别大（layer 0 要 c≈200 才饱和，多数层
    // c≈96 就饱和），均匀分配会让冷层浪费 slot。逐层宽度由 LLAMA_MOE_LAYER_WINDOWS
    // 指定，见 llama_model::moe_layer_windows()。
    const int64_t k_pf = moe_prefetch_slots();
    const std::vector<int32_t> layer_c = moe_layer_windows();   // 下标 = MoE 层序号
    const bool dec_enabled = dec_c > 0 && !layer_c.empty();
    // 某个 MoE 层序号对应的总宽度（c_il + K）
    auto width_of = [&](int moe_idx) -> int64_t {
        if (!dec_enabled || moe_idx < 0 || moe_idx >= (int) layer_c.size()) {
            return 0;
        }
        return (int64_t) layer_c[(size_t) moe_idx] + k_pf;
    };
    const int64_t prefill_cap = moe_slot_bank_size();

    // Split the prefill bank into rotating per-layer sub-segments so the
    // prefetch worker can read layer L+K while layer L computes.
    const int64_t pf_n_exp  = std::max<int64_t>(1, hparams.n_expert);
    const int64_t pf_layers = std::max<int64_t>(1, prefill_cap / pf_n_exp);
    const int64_t pf_width  = std::min<int64_t>(pf_n_exp, prefill_cap);

    const llm_tensor fam_ids[4] = {
        LLM_TENSOR_FFN_GATE_UP_EXPS, LLM_TENSOR_FFN_GATE_EXPS,
        LLM_TENSOR_FFN_UP_EXPS,      LLM_TENSOR_FFN_DOWN_EXPS,
    };
    // family -> (bytes_per_expert -> 层号升序)
    std::map<size_t, std::vector<int>> groups[4];
    for (int il = 0; il < (int) n_layer; ++il) {
        for (int fi = 0; fi < 4; ++fi) {
            const auto * e = moe_experts_entry(tn(fam_ids[fi], "weight", il).str().c_str());
            if (e) {
                groups[fi][e->bytes_per_expert].push_back(il);
            }
        }
    }
    // 组长（真正分配内存的那一层）-> 分配的 slot 数。非组长按 prefill 容量建，
    // 稍后统一改写成 base 上的 view。
    std::map<std::string, int64_t> group_slots;
    for (int fi = 0; fi < 4; ++fi) {
        for (const auto & kv : groups[fi]) {
            // 组内各层的宽度可能不同（按层分配），所以要**逐个累加**，不能用
            // n_members * 单层宽度。
            int64_t group_total = 0;
            for (int il : kv.second) {
                group_total += width_of(il);
            }
            group_slots[tn(fam_ids[fi], "weight", kv.second.front()).str()] =
                dec_enabled ? (prefill_cap + group_total) : prefill_cap;
        }
    }
    auto slots_for = [&](const LLM_TN_IMPL & name) -> int64_t {
        const auto it = group_slots.find(name.str());
        return it == group_slots.end() ? prefill_cap : it->second;
    };

    auto create_routed_tensor = [&](const LLM_TN_IMPL & tensor_name,
                                    const std::initializer_list<int64_t> & dims,
                                    int flags) {
        // Only the streaming slot bank needs writable storage. Otherwise map the
        // original tensor or the expert family's strided view of its LES carrier.
        if (!moe_slot_bank_enabled()) {
            if (const auto * packed = moe_packed_entry(tensor_name.str().c_str())) {
                return create_packed_expert_view(ml, tensor_name, dims, *packed);
            }
            return create_tensor(tensor_name, dims, flags);
        }

        // 专家张量的内容来自 experts（运行时 preadv 写入），跟模型文件无关：
        //  - 必须避开 mmap 的文件映射包装（否则启用 mmap 时落进只读映射，写不进去）
        //  - gguf 里也可能根本没有它（用 strip_experts.py 剥离过），此时按 manifest 合成
        //
        // 这里一律先按「非必需」创建，避免 create_tensor 在 gguf 缺项时直接抛；
        // 找不到来源时再按调用方传的 flags 决定是否报错。
        const bool required = !(flags & TENSOR_NOT_REQUIRED);
        ggml_tensor * tensor = create_tensor_own_alloc(
            ml, tensor_name, dims, flags | TENSOR_NOT_REQUIRED);

        const auto * entry = moe_experts_entry(tensor_name.str().c_str());

        if (!tensor && entry) {
            tensor = create_expert_tensor_from_manifest(ml, tensor_name, dims, entry->type);
        }
        if (!tensor) {
            if (required) {
                throw std::runtime_error(format(
                    "routed tensor '%s' is in neither the GGUF nor the MoE experts",
                    tensor_name.str().c_str()));
            }
            return tensor;
        }
        if (!entry) {
            throw std::runtime_error(format(
                "MoE experts is missing routed tensor '%s'",
                tensor_name.str().c_str()));
        }
        // 核对「dims x 类型」的字节数 == experts 记录的 每专家字节 x 专家数。
        // 模型的 expert_count 或量化档位与 experts 不一致时，这里立刻暴露，
        // 而不是等到运行时读到错位字节（那种错是静默的）。
        if (ggml_nbytes(tensor) != entry->bytes_per_expert * (size_t) n_expert) {
            throw std::runtime_error(format(
                "expert tensor '%s' byte size mismatch: tensor=%zu experts=%zu",
                tensor_name.str().c_str(), ggml_nbytes(tensor),
                entry->bytes_per_expert * (size_t) n_expert));
        }

        ml.virtualize_expert_tensor(
            tensor,
            n_expert,
            slots_for(tensor_name),
            entry->type,
            entry->bytes_per_expert);
        return tensor;
    };

    auto create_routed_gate_up = [&](llama_layer & layer, int il, int64_t n_ff_exp, int flags) {
        layer.ffn_gate_up_exps = create_routed_tensor(
            tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", il),
            { n_embd, n_ff_exp * 2, n_expert },
            TENSOR_NOT_REQUIRED | flags);
        if (!layer.ffn_gate_up_exps) {
            layer.ffn_gate_exps = create_routed_tensor(
                tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", il),
                { n_embd, n_ff_exp, n_expert },
                flags);
            layer.ffn_up_exps = create_routed_tensor(
                tn(LLM_TENSOR_FFN_UP_EXPS, "weight", il),
                { n_embd, n_ff_exp, n_expert },
                flags);
        }
    };

    const uint32_t n_main = n_layer - hparams.nextn_predict_layers;
    const bool mtp_only   = (hparams.nextn_predict_layers > 0) &&
                            (ml.get_weight("blk.0.attn_norm.weight") == nullptr);
    const int trunk_flags = mtp_only ? TENSOR_NOT_REQUIRED : 0;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp ? hparams.n_ff_exp : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recurrent(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", il), { n_embd, key_dim * 2 + value_dim }, TENSOR_NOT_REQUIRED);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", il), { n_embd, value_dim }, TENSOR_NOT_REQUIRED);
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta       = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_alpha      = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", il), { n_embd, n_v_heads }, flags);
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        // Routed experts
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_routed_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_routed_gate_up(layer, il, n_ff_exp, flags);

        // Shared experts
        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp ? hparams.n_ff_exp : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        // MTP block looks like a full-attention Qwen3.5 decoder block with MoE FFN.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, 0);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, 0);

        // Routed experts
        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, 0);
        layer.ffn_down_exps = create_routed_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, 0);
        create_routed_gate_up(layer, il, n_ff_exp, 0);

        // Shared experts
        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, 0);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, 0);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, 0);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, 0);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, 0);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              0);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              0);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < (int) n_main; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = (int) n_main; i < n_layer; ++i) {
        load_block_mtp(i);
    }

    // 每组一个物理 base，组内后层是它的 view（RAM = base，而不是每组一个 base × 组内层数）。
    //
    // 名字很关键：运行时 `bind()` 按张量名查 experts，所以 prefill 视图必须沿用
    // 原始 GGUF 名；decode 视图加 `.dec` 后缀，由 `moe_experts_entry()` 剥掉再查。
    if (moe_slot_bank_enabled()) {
        struct fam_t {
            ggml_tensor * llama_layer::* pf;
            ggml_tensor * llama_layer::* pf_dec;
        };
        const fam_t fams[4] = {
            { &llama_layer::ffn_gate_up_exps, &llama_layer::ffn_gate_up_exps_dec },
            { &llama_layer::ffn_gate_exps,    &llama_layer::ffn_gate_exps_dec    },
            { &llama_layer::ffn_up_exps,      &llama_layer::ffn_up_exps_dec      },
            { &llama_layer::ffn_down_exps,    &llama_layer::ffn_down_exps_dec    },
        };

        size_t resident = 0;
        int n_win = 0;
        int n_grp = 0;

        for (int fi = 0; fi < 4; ++fi) {
            for (const auto & kv : groups[fi]) {
                const std::vector<int> & members = kv.second;
                if (members.empty()) {
                    continue;
                }
                const int first = members.front();
                ggml_tensor * base = layers[first].*fams[fi].pf;
                if (!base) {
                    continue;
                }
                const auto * e = moe_experts_entry(ggml_get_name(base));
                if (!e || e->bytes_per_expert == 0) {
                    throw std::runtime_error(format(
                        "MoE base '%s' has no usable experts entry", ggml_get_name(base)));
                }
                if (e->bytes_per_expert != kv.first) {
                    throw std::runtime_error(format(
                        "MoE group for '%s' has inconsistent expert bytes", ggml_get_name(base)));
                }
                resident += ggml_nbytes(base);
                n_grp++;

                // 组内非组长的张量先转成 base 的 view —— 不这么做它们会真的分配内存，
                // RAM 会变成「每组 base + 组内层数 × prefill 容量」。
                for (size_t j = 1; j < members.size(); ++j) {
                    ggml_tensor * t = layers[members[j]].*fams[fi].pf;
                    if (t) {
                        ml.alias_expert_slot_tensor(t, base);
                    }
                }

                // Prefill view for each layer in the group (optional zero-copy
                // full-group view via OMNI_P_ZEROCOPY).
                static const bool zero_copy_prefill = [] {
                    const char * z = std::getenv("OMNI_P_ZEROCOPY");
                    return z && *z && *z != '0';
                }();
                int64_t group_total = 0;
                for (int il : members) {
                    group_total += width_of(il);
                }
                for (size_t j = 0; j < members.size(); ++j) {
                    auto & L = layers[members[j]];
                    const std::string orig = ggml_get_name(j == 0 ? base : L.*fams[fi].pf);
                    if (j == 0) {
                        ggml_set_name(base, (orig + ".base").c_str());
                    }
                    const bool zc_view = zero_copy_prefill && pf_layers == 1 && dec_enabled;
                    const int64_t seg = zc_view ? 0 : (int64_t) (j % (size_t) pf_layers) * pf_width;
                    const int64_t view_w = zc_view ? (prefill_cap + group_total) : pf_width;
                    L.*fams[fi].pf = ml.window_expert_slot_tensor(
                        orig.c_str(), base, seg, view_w, e->bytes_per_expert);
                    n_win++;
                    if (dec_enabled) {
                        const std::string n2 = format("%s.dec", ggml_get_name(L.*fams[fi].pf));
                        // 偏移 = prefill 段之后 + 组内**前面各层**宽度之和
                        // （各层宽度可能不同）。prefill 段固定占 [0, prefill_cap)，
                        // 与 decode 段物理隔离，见上面布局说明。
                        int64_t off = prefill_cap;
                        for (size_t k2 = 0; k2 < j; ++k2) {
                            off += width_of(members[k2]);
                        }
                        const int64_t wj = width_of(members[j]);
                        L.*fams[fi].pf_dec = ml.window_expert_slot_tensor(
                            n2.c_str(), base, off, wj, e->bytes_per_expert);
                    }
                }
            }
        }

        LLAMA_LOG_INFO(
            "%s: MoE bank %d groups (family x quant), %.2f MiB resident; %d prefill windows%s\n",
            __func__, n_grp, resident / 1024.0 / 1024.0, n_win,
            dec_enabled ? format(", %d decode windows (c=%d, 按层宽度 %s)",
                                 n_win, (int) dec_c,
                                 getenv("LLAMA_MOE_LAYER_WINDOWS") ? "on" : "off").c_str()
                        : " (no decode windows)");
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35moe::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

llama_model_qwen35moe::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    const int n_transformer_layers = n_layer - (int) hparams.nextn_predict_layers;

    // Lookahead depth for decode; non-zero enables per-layer routing prediction in prefill.
    const int prediction_gate = moe_slots ? moe_slots->routing_prediction_width(ubatch.n_tokens) : 0;

    // Match prefill prefetch width to the target layer's top-k table.
    static const bool align_prefetch_width = [] {
        const char * s = std::getenv("LLAMA_MOE_PREFETCH_WIDTH_ALIGN");
        return !(s && *s && *s == '0');
    }();

    const auto prefetch_width_for = [&](int target) -> int {
        if (prediction_gate <= 0) {
            return 0;
        }
        if (!align_prefetch_width) {
            return prediction_gate;
        }
        const int64_t k = moe_n_expert_used(target, n_expert_used);
        return (int) std::min<int64_t>(prediction_gate, std::max<int64_t>(k, 1));
    };

    // Log the per-layer prefetch width table once (indexed by target layer).
    if (prediction_gate > 0 && ubatch.n_tokens > 1 && !cparams.warmup) {
        static bool prefetch_width_logged = false;
        if (!prefetch_width_logged) {
            prefetch_width_logged = true;
            std::string table;
            double sum = 0.0;
            int n = 0;
            for (int j = 0; j < n_transformer_layers; ++j) {
                const int w = prefetch_width_for(j);
                sum += w;
                ++n;
                table += (j ? "," : "") + std::to_string(j) + ":" + std::to_string(w);
            }
            fprintf(stderr, "[les] prefill-prefetch-width: align=%d mean=%.2f [%s]\n",
                    (int) align_prefetch_width, n ? sum / n : 0.0, table.c_str());
        }
    }

    const bool decode_step = ubatch.n_tokens == 1;

    // ── LES 2.0 decode profile (hparams) + experiment env overrides ─────────
    // Profile defaults are resolved once at model load (src/les2/les2.h):
    //   LLAMA_LES2_STALE=1                    : layer l uses router logits predicted
    //                                           from layer l-1's MoE input (zero fallback)
    //   LLAMA_LES2_FILTER=1                   : compute the true router, then keep
    //                                           only T ∩ P ∩ R (floor 2) on the same
    //                                           layers stale routing would touch
    //   LLAMA_LES2_STALE_EXCEPT=39,2,1,10     : protected layers keep true routing
    //   LLAMA_LES2_FOLD=27-28,29-30,31-32,33-34: parallel residual layer groups
    // An env variable, when present, replaces that field from the profile.
    bool les2_stale = decode_step && hparams.les2_stale;
    bool les2_filter = decode_step && !cparams.warmup && hparams.les2_filter;
    if (const char * e = std::getenv("LLAMA_LES2_STALE"); e && e[0] != '\0') {
        les2_stale = decode_step && std::strcmp(e, "0") != 0;
    }
    if (const char * e = std::getenv("LLAMA_LES2_FILTER"); e && e[0] != '\0') {
        les2_filter = decode_step && !cparams.warmup && std::strcmp(e, "0") != 0;
    }
    std::vector<uint8_t> les2_stale_except(n_transformer_layers, 0);
    for (int il = 0; il < n_transformer_layers; ++il) {
        if (il < LLAMA_MAX_LAYERS && hparams.les2_stale_except[(size_t) il]) {
            les2_stale_except[(size_t) il] = 1;
        }
    }
    if (const char * e = std::getenv("LLAMA_LES2_STALE_EXCEPT"); e && e[0] != '\0') {
        std::fill(les2_stale_except.begin(), les2_stale_except.end(), (uint8_t) 0);
        const char * p = e;
        while (*p) {
            while (*p == ' ' || *p == ',' || *p == '+') ++p;
            if (!*p) break;
            char * end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (end == p) { ++p; continue; }
            if (v >= 0 && v < n_transformer_layers) les2_stale_except[(size_t) v] = 1;
            p = end;
        }
    }
    std::vector<uint8_t> les2_layer_resident(n_transformer_layers, 0);
    if (les2_stale || les2_filter) {
        const std::vector<int32_t> lw = model.moe_layer_windows();
        if ((int) lw.size() >= n_transformer_layers) {
            for (int il = 0; il < n_transformer_layers; ++il) {
                if (lw[(size_t) il] >= (int32_t) hparams.n_expert) {
                    les2_layer_resident[(size_t) il] = 1;
                }
            }
        }
    }
    auto les2_stale_layer = [&](int il) -> bool {
        return les2_stale && il > 0 &&
               !les2_stale_except[(size_t) il] &&
               !les2_layer_resident[(size_t) il];
    };
    auto les2_filter_layer = [&](int il) -> bool {
        return les2_filter && il > 0 &&
               !les2_stale_except[(size_t) il] &&
               !les2_layer_resident[(size_t) il];
    };

    std::vector<int> les2_fold_g(n_transformer_layers, 0);
    int les2_fold_pairs = 0;
    if (decode_step) {
        for (int il = 0; il < n_transformer_layers; ++il) {
            if (il < LLAMA_MAX_LAYERS) {
                les2_fold_g[(size_t) il] = hparams.les2_fold_g[(size_t) il];
            }
        }
        if (const char * e = std::getenv("LLAMA_LES2_FOLD"); e && e[0] != '\0') {
            std::fill(les2_fold_g.begin(), les2_fold_g.end(), 0);
            const char * p = e;
            while (*p) {
                while (*p == ' ' || *p == ',') ++p;
                if (!*p) break;
                char * end = nullptr;
                const long a = std::strtol(p, &end, 10);
                if (end == p) { ++p; continue; }
                p = end;
                long b = a;
                if (*p == '-') {
                    ++p;
                    b = std::strtol(p, &end, 10);
                    if (end != p) p = end;
                }
                if (a < 0 || b < a || b >= n_transformer_layers) {
                    LLAMA_LOG_WARN("%s: bad LLAMA_LES2_FOLD range %ld-%ld, ignored\n", __func__, a, b);
                    continue;
                }
                les2_fold_g[(size_t) a] = (int)(b - a + 1);
            }
        }
        for (int il = 0; il < n_transformer_layers; ++il) {
            if (les2_fold_g[(size_t) il] > 1) {
                les2_fold_pairs += les2_fold_g[(size_t) il] - 1;
            }
        }
    }

    bool les2_interleave = hparams.les2_interleave;
    if (const char * e = std::getenv("LLAMA_LES2_INTERLEAVE"); e && e[0] != '\0') {
        les2_interleave = std::strcmp(e, "0") != 0;
    }
    if (les2_stale || les2_filter || les2_fold_pairs > 0) {
        std::string stale_layers, filter_layers;
        size_t n_resident = 0, n_stale = 0, n_filter = 0;
        for (int il = 0; il < n_transformer_layers; ++il) {
            if (les2_layer_resident[(size_t) il]) n_resident++;
            if (les2_stale_layer(il)) {
                n_stale++;
                stale_layers += (stale_layers.empty() ? "" : ",") + std::to_string(il);
            }
            if (les2_filter_layer(il)) {
                n_filter++;
                filter_layers += (filter_layers.empty() ? "" : ",") + std::to_string(il);
            }
        }
        LLAMA_LOG_INFO("%s: LES2 decode overrides: stale=%d filter=%d protected=%zu resident=%zu stale_layers=%zu filter_layers=%zu fold_depth_delta=%d\n",
            __func__, (int) les2_stale, (int) les2_filter,
            (size_t) std::count(les2_stale_except.begin(), les2_stale_except.end(), (uint8_t) 1),
            n_resident, n_stale, n_filter, les2_fold_pairs);
        static bool layers_logged = false;
        if (!layers_logged) {
            layers_logged = true;
            fprintf(stderr, "[les] LES2 hybrid: resident(true router)=%zu stale_layers(%zu)=[%s] protected=%zu\n",
                    n_resident, n_stale, stale_layers.c_str(),
                    (size_t) std::count(les2_stale_except.begin(), les2_stale_except.end(), (uint8_t) 1));
            if (les2_filter) {
                fprintf(stderr, "[les] LES2 filter: layers(%zu)=[%s] prediction_gate=%d\n",
                        n_filter, filter_layers.c_str(), prediction_gate);
            }
        }
    }

    // Predictor logits for the current layer (produced at the previous layer from
    // its attn_post_norm; nullptr at layer 0).
    ggml_tensor * stale_pred = nullptr;

    auto build_one = [&](int il, ggml_tensor * lin, ggml_tensor * probs_in,
                         ggml_tensor ** next_pred_out) -> ggml_tensor * {
        res->t_layer_inp[il] = lin;

        ggml_tensor * inpSA = lin;

        ggml_tensor * c = build_norm(lin, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(c, "attn_norm", il);

        ggml_build_forward_expand(gf, c);

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recurrent(il)) {
            // Linear attention layer (gated delta net)
            c = build_layer_attn_linear(inp->get_recr(), c, il);
        } else {
            // Full attention layer
            c = build_layer_attn(inp->get_attn(), c, inp_pos, sections, il);
        }

        if (il == n_transformer_layers - 1 && inp_out_ids && cparams.embeddings_pre_norm_masked) {
            c     = ggml_get_rows(ctx0, c, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        c = ggml_add(ctx0, c, inpSA);
        cb(c, "attn_residual", il);

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = c;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(c, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        ggml_tensor * lookahead_next = nullptr;
        ggml_tensor * pred_logits = nullptr;
        const int prefetch_width = il + 1 < n_transformer_layers &&
                                   model.layers[il + 1].ffn_gate_inp != nullptr
                                 ? prefetch_width_for(il + 1) : 0;
        const bool need_lookahead = prefetch_width > 0;
        const bool need_pred = il + 1 < n_transformer_layers &&
            model.layers[il + 1].ffn_gate_inp != nullptr &&
            (need_lookahead || les2_stale_layer(il + 1));
        if (need_pred) {
            pred_logits = build_lora_mm(model.layers[il + 1].ffn_gate_inp, attn_post_norm);
            pred_logits = llm_apply_router_expert_mask(ctx0, pred_logits, il + 1, !decode_step);
            cb(pred_logits, "prefetch_router_logits", il);
            if (need_lookahead) {
                lookahead_next = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, pred_logits, prefetch_width));
                cb(lookahead_next, "prefetch_topk", il);
                ggml_build_forward_expand(gf, lookahead_next);
            }
        }
        if (moe_slots) {
            moe_slots->set_lookahead_pred(lookahead_next);
        }
        // MOE FFN layer
        c = build_layer_ffn(attn_post_norm, il, probs_in, les2_filter_layer(il));
        cb(c, "ffn_out", il);

        // Residual connection for FFN - add to the tensor from before post_attention_layernorm
        c = ggml_add(ctx0, c, ffn_residual);
        cb(c, "post_moe", il);

        c = build_cvec(c, il);
        cb(c, "l_out", il);

        if (next_pred_out) {
            *next_pred_out = pred_logits;
        }
        return c;
    };

    struct Les2FoldGroup {
        ggml_tensor * base;
        std::vector<ggml_tensor *> outs;
    };
    std::vector<Les2FoldGroup> les2_fold_groups;

    for (int il = 0; il < n_transformer_layers; ) {
        const int g = (decode_step && les2_fold_g[(size_t) il] > 0)
            ? std::min(les2_fold_g[(size_t) il], n_transformer_layers - il) : 1;
        if (g <= 1) {
            ggml_tensor * probs_in = (les2_stale_layer(il) && !les2_filter_layer(il) && stale_pred)
                ? stale_pred : nullptr;
            ggml_tensor * next_pred = nullptr;
            cur = build_one(il, inpL, probs_in, &next_pred);
            stale_pred = next_pred;
            inpL = cur;
            il += 1;
        } else {
            ggml_tensor * base = inpL;
            ggml_tensor * acc = nullptr;
            Les2FoldGroup grp;
            grp.base = base;
            for (int j = 0; j < g; ++j) {
                const int li = il + j;
                ggml_tensor * probs_in = (les2_stale_layer(li) && !les2_filter_layer(li) && stale_pred)
                    ? stale_pred : nullptr;
                ggml_tensor * next_pred = nullptr;
                ggml_tensor * out = build_one(li, base, probs_in, &next_pred);
                stale_pred = next_pred;
                grp.outs.push_back(out);
                acc = acc ? ggml_add(ctx0, acc, out) : out;
            }
            les2_fold_groups.push_back(std::move(grp));
            // delta merge: base + sum_j (out_j - base) = sum_j out_j - (g-1)*base
            ggml_tensor * sub = ggml_scale(ctx0, base, (float) (g - 1));
            inpL = ggml_sub(ctx0, acc, sub);
            cb(inpL, "fold_merge", il);
            il += g;
        }
    }
    cur = inpL;

    cb(cur, "h_pre_norm", -1);
    res->t_h_pre_norm = cur;

    if (!cparams.embeddings_pre_norm_masked && inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    // Final norm
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LM head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);

    //
    if (!les2_fold_groups.empty() && les2_interleave) {
        {
            const int n_nodes = ggml_graph_n_nodes(gf);
            ggml_tensor ** nodes = ggml_graph_nodes(gf);
            std::unordered_map<const ggml_tensor *, int> producer;
            producer.reserve((size_t) n_nodes * 2);
            for (int i = 0; i < n_nodes; ++i) {
                if (!producer.count(nodes[i])) producer[nodes[i]] = i;
            }
            std::unordered_map<const ggml_tensor *, int> last_seen;
            last_seen.reserve((size_t) n_nodes * 2);
            auto collect_anc = [&](ggml_tensor * root) {
                std::vector<uint8_t> seen((size_t) n_nodes, 0);
                std::vector<ggml_tensor *> stack;
                if (root) stack.push_back(root);
                while (!stack.empty()) {
                    ggml_tensor * t = stack.back();
                    stack.pop_back();
                    auto it = producer.find(t);
                    if (it == producer.end()) continue;
                    const int idx = it->second;
                    if (seen[(size_t) idx]) continue;
                    seen[(size_t) idx] = 1;
                    ggml_tensor * node = nodes[idx];
                    if (node->view_src) stack.push_back(node->view_src);
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (node->src[s]) stack.push_back(node->src[s]);
                    }
                }
                return seen;
            };
            int reordered_groups = 0;
            for (auto & grp : les2_fold_groups) {
                if (grp.outs.size() < 2) continue;
                const auto anc_base = collect_anc(grp.base);
                std::vector<std::vector<int>> branches;
                branches.reserve(grp.outs.size());
                std::vector<uint8_t> shared((size_t) n_nodes, 0);
                for (ggml_tensor * out : grp.outs) {
                    const auto anc = collect_anc(out);
                    std::vector<int> list;
                    for (int i = 0; i < n_nodes; ++i) {
                        if (anc[(size_t) i] && !anc_base[(size_t) i]) {
                            if (shared[(size_t) i]) { /* handled below */ }
                            list.push_back(i);
                        }
                    }
                    branches.push_back(std::move(list));
                }
                // union of all branch nodes; mark any node that shows up in more than one branch as shared
                std::vector<int> count((size_t) n_nodes, 0);
                for (auto & b : branches) for (int idx : b) count[(size_t) idx]++;
                std::vector<int> union_idx;
                for (int i = 0; i < n_nodes; ++i) {
                    if (count[(size_t) i] > 0 && count[(size_t) i] < (int) branches.size()) union_idx.push_back(i);
                }
                if (union_idx.empty()) continue;
                // remove shared nodes from branch lists (they keep their original slot)
                for (auto & b : branches) {
                    b.erase(std::remove_if(b.begin(), b.end(), [&](int idx) {
                        return count[(size_t) idx] != 1;
                    }), b.end());
                }
                // proportional merge preserving each branch's topo order
                std::vector<int> merged;
                merged.reserve(union_idx.size());
                std::vector<size_t> pos(branches.size(), 0);
                while (merged.size() < union_idx.size()) {
                    int best = -1;
                    double best_ratio = 1e9;
                    for (size_t bi = 0; bi < branches.size(); ++bi) {
                        if (pos[bi] >= branches[bi].size()) continue;
                        double ratio = branches[bi].size() ? (double) pos[bi] / (double) branches[bi].size() : 0.0;
                        if (ratio < best_ratio) { best_ratio = ratio; best = (int) bi; }
                    }
                    if (best < 0) break;
                    merged.push_back(branches[(size_t) best][pos[(size_t) best]++]);
                }
                if (merged.size() != union_idx.size()) continue;
                // Build desired slot assignment: interleaved branch nodes fill the slots the
                // union nodes originally occupied (1:1).  Only the relative order among union
                // nodes changes, so we can topologically sort just the union subset.
                const size_t nu = union_idx.size();
                std::vector<int> slot_of_node((size_t) n_nodes, -1); // node index -> compact union id
                for (size_t k = 0; k < nu; ++k) slot_of_node[(size_t) union_idx[k]] = (int) k;
                std::vector<int> prio((size_t) nu);
                for (int k = 0; k < (int) nu; ++k) prio[(size_t) k] = k;       // original slot order
                for (size_t k = 0; k < nu; ++k) {
                    const int uid = slot_of_node[(size_t) merged[k]];
                    prio[(size_t) uid] = (int) k;                              // desired slot position
                }
                std::vector<int> indeg((size_t) nu, 0);
                std::vector<std::vector<int>> out_edges((size_t) nu);
                for (size_t uid = 0; uid < nu; ++uid) {
                    const int i = union_idx[uid];
                    ggml_tensor * node = nodes[(size_t) i];
                    auto add_dep = [&](const ggml_tensor * dep) {
                        if (!dep || dep == node) return;
                        auto it = producer.find(dep);
                        if (it == producer.end()) return;
                        const int pu = slot_of_node[(size_t) it->second];
                        if (pu < 0 || pu == (int) uid) return;
                        out_edges[(size_t) pu].push_back((int) uid);
                        indeg[(size_t) uid]++;
                    };
                    add_dep(node->view_src);
                    for (int s = 0; s < GGML_MAX_SRC; ++s) add_dep(node->src[s]);
                }
                std::priority_queue<std::pair<int,int>, std::vector<std::pair<int,int>>, std::greater<std::pair<int,int>>> pq;
                for (size_t uid = 0; uid < nu; ++uid) {
                    if (indeg[uid] == 0) pq.push({prio[uid], (int) uid});
                }
                std::vector<int> order;
                order.reserve(nu);
                while (!pq.empty()) {
                    const auto [pr, uid] = pq.top(); pq.pop();
                    (void) pr;
                    order.push_back(uid);
                    for (int v : out_edges[(size_t) uid]) {
                        if (--indeg[(size_t) v] == 0) pq.push({prio[(size_t) v], v});
                    }
                }
                if (order.size() != nu) {
                    LLAMA_LOG_WARN("%s: LES2 interleave rejected (union cycle: %zu/%zu)\n", __func__, order.size(), nu);
                    continue;
                }
                std::vector<ggml_tensor *> new_at_slot(nu);
                for (size_t k = 0; k < nu; ++k) {
                    new_at_slot[k] = nodes[union_idx[(size_t) order[k]]];
                }
                // full validation: every dependency of a moved node must still precede it,
                // including non-union nodes that happen to sit inside the union slot range.
                std::vector<ggml_tensor *> cand(nodes, nodes + n_nodes);
                for (size_t k = 0; k < nu; ++k) cand[union_idx[k]] = new_at_slot[k];
                std::unordered_map<const ggml_tensor *, int> cand_pos;
                cand_pos.reserve((size_t) n_nodes * 2);
                for (int i = 0; i < n_nodes; ++i) if (!cand_pos.count(cand[i])) cand_pos[cand[i]] = i;
                bool bad = false;
                for (int i = 0; i < n_nodes && !bad; ++i) {
                    ggml_tensor * node = cand[i];
                    auto chk = [&](const ggml_tensor * dep) {
                        if (!dep || dep == node) return;
                        auto it = cand_pos.find(dep);
                        if (it != cand_pos.end() && it->second > i) bad = true;
                    };
                    chk(node->view_src);
                    for (int s = 0; s < GGML_MAX_SRC; ++s) chk(node->src[s]);
                }
                if (bad) continue;
                for (int i = 0; i < n_nodes; ++i) nodes[i] = cand[i];
                reordered_groups++;
            }
            if (reordered_groups > 0 || std::getenv("LLAMA_LES2_INTERLEAVE_DBG")) {
                LLAMA_LOG_WARN("%s: LES2 interleaved %d/%zu fold group(s) for Metal dispatch concurrency\n",
                               __func__, reordered_groups, les2_fold_groups.size());
            }
        }
    }
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35moe::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35moe::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);

    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // if head keys and value keys are different, repeat to force tensors into matching shapes
    // note: need explicit repeat only if we are not using the fused GDN.
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_tokens, n_seqs, n_heads * head_dim]
    ggml_tensor * final_output = ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    // Reshape back to original dimensions
    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llama_model_qwen35moe::graph::build_layer_ffn(ggml_tensor * cur, const int il, ggml_tensor * probs_in, bool filter_decode) {
    // Check if this is an MoE layer
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr);

    // LES 阶段选张量：decode 用每层独立的窗口张量（base 上的 view），
    // prefill 用共享窗口。两者 ne[2] 不同，所以必须由阶段决定，不能共用。
    const auto & L = model.layers[il];
    ggml_tensor * p_up   = moe_decode_phase && L.ffn_up_exps_dec      ? L.ffn_up_exps_dec      : L.ffn_up_exps;
    ggml_tensor * p_gate = moe_decode_phase && L.ffn_gate_exps_dec    ? L.ffn_gate_exps_dec    : L.ffn_gate_exps;
    ggml_tensor * p_down = moe_decode_phase && L.ffn_down_exps_dec    ? L.ffn_down_exps_dec    : L.ffn_down_exps;
    ggml_tensor * p_gu   = moe_decode_phase && L.ffn_gate_up_exps_dec ? L.ffn_gate_up_exps_dec : L.ffn_gate_up_exps;

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            p_up,
            p_gate,
            p_down,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            probs_in, p_gu,
            model.layers[il].ffn_up_exps_s,
            model.layers[il].ffn_gate_exps_s,
            model.layers[il].ffn_down_exps_s,
            filter_decode);
    cb(moe_out, "ffn_moe_out", il);

    // Add shared experts if present - following Qwen3Next reference implementation
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // Apply shared expert gating as in the reference implementation
        // The shared expert has its own gate that is sigmoided
        // Note: ffn_gate_inp_shexp is the shared expert gate (outputs 1 value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        // Apply sigmoid to the gate
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);


        // Apply the gate to the shared expert output
        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 MoE
llama_model_qwen35moe::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.nextn_predict_layers > 0 && "QWEN35MOE MTP requires nextn_predict_layers > 0");
    GGML_ASSERT(hparams.nextn_predict_layers == 1 && "QWEN35MOE MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const int il = (int) hparams.n_layer - (int) hparams.nextn_predict_layers;
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj    && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm      && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm      && "MTP block missing nextn.hnorm");
    GGML_ASSERT(layer.ffn_gate_inp     && "MTP block missing ffn_gate_inp");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
    ggml_set_input(inp->h);
    ggml_set_name(inp->h, "mtp_h_input");

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat, layer.nextn.eh_proj_s);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    ggml_tensor * Qcur_full = build_lora_mm(layer.wq, cur, layer.wq_s);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    ggml_tensor * Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    ggml_tensor * Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    // MoE FFN — routed experts plus gated shared expert (mirrors qwen35moe).
    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, layer.ffn_gate_up_exps,
            layer.ffn_up_exps_s,
            layer.ffn_gate_exps_s,
            layer.ffn_down_exps_s);
    cb(moe_out, "mtp_ffn_moe_out", il);

    if (layer.ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                layer.ffn_up_shexp,   nullptr, layer.ffn_up_shexp_s,
                layer.ffn_gate_shexp, nullptr, layer.ffn_gate_shexp_s,
                layer.ffn_down_shexp, nullptr, layer.ffn_down_shexp_s,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "mtp_ffn_shexp", il);

        ggml_tensor * shared_gate = build_lora_mm(layer.ffn_gate_inp_shexp, cur);
        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "mtp_shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "mtp_ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
    } else {
        cur = moe_out;
    }
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    // Pre-norm hidden state: used by the AR draft loop to seed the next MTP step.
    cb(cur, "h_pre_norm", -1);
    res->t_h_pre_norm = cur;

    cur   = ggml_get_rows(ctx0, cur, inp_out_ids);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35MOE MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;
    GGML_ASSERT(head_w && "QWEN35MOE MTP: missing LM head (nextn.shared_head_head or model.output)");
    cur = build_lora_mm(head_w, cur, head_s);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
