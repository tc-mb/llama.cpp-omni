#pragma once

#include "llama-arch.h"
#include "llama-hparams.h"

#include <cstdint>

//
// LES 2.0 configuration registry
//
// The registry has three levels:
//
//   series -> model -> preset
//
//   series : a model family, e.g. "minicpm-o"
//   model  : one concrete member with a structural fingerprint and name aliases,
//            e.g. "5.5"
//   preset : a named pruning configuration, e.g. "d-k4", or a combination such
//            as "d-k4+p-k6+p-pool192" (see docs/les/les2-config.md)
//
// Presets are compiled into the engine (no runtime config file is required).
// A model is only matched when both its aliases (general.name / general.basename)
// and its structural fingerprint (arch, layers, width, experts) agree, so a
// preset tuned for one model can never silently apply to another model with
// the same architecture.
//

enum llama_les2_flags : uint32_t {
    LLAMA_LES2_FLAG_NONE       = 0,
    LLAMA_LES2_FLAG_STALE      = 1u << 0, // stale router logits from the previous layer
    LLAMA_LES2_FLAG_FILTER     = 1u << 1, // intersect true top-k with lookahead prediction + resident set
    LLAMA_LES2_FLAG_INTERLEAVE = 1u << 2, // reorder folded layer groups for dispatch concurrency
};

// Inclusive layer range, matching LLAMA_LES2_FOLD=a-b.
struct llama_les2_fold_range {
    uint16_t first;
    uint16_t last;
};

struct llama_les2_preset {
    const char * name;
    const char * description;

    // Per-layer MoE top-k budgets. Null means "use the model default".
    // Lengths must match the model's n_layer (or 0 when null).
    const int16_t * decode_topk;
    uint32_t        decode_topk_len;
    const int16_t * prefill_topk;
    uint32_t        prefill_topk_len;

    uint32_t flags;

    // Layer indices that keep true routing / are excluded from stale routing.
    const uint16_t * stale_except;
    uint32_t         stale_except_len;

    // Adjacent layer groups evaluated in parallel (decode only).
    const llama_les2_fold_range * fold_ranges;
    uint32_t                      fold_ranges_len;
};

struct llama_les2_model {
    const char * id;

    // gguf general.name / general.basename aliases, compared after
    // lowercasing and dropping non-alphanumeric characters.
    const char * const * aliases;
    uint32_t             n_aliases;

    // Structural fingerprint. All non-zero fields must match.
    llm_arch arch;
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_expert;
    uint32_t n_expert_used;

    const llama_les2_preset * presets;
    uint32_t                  n_presets;
    const char *              default_preset;
};

struct llama_les2_series {
    const char * id;
    const char * display_name;

    const llama_les2_model * models;
    uint32_t                 n_models;
};

// Registry provider, one per series (src/les2/<series>.cpp).
const llama_les2_series * llama_les2_series_minicpm_o();

struct llama_les2_model_info {
    const char * name;                // gguf general.name
    const char * basename;            // gguf general.basename (optional)
    llm_arch     arch;
    uint32_t     n_layer;             // total layers, including non-run MTP blocks
    uint32_t     n_transformer_layers; // layers executed in the main pass
    uint32_t     n_embd;
    uint32_t     n_expert;
    uint32_t     n_expert_used;
};

// Resolve and install the effective LES 2.0 configuration into hparams.
//
// Precedence:
//   1. explicit_selector (--les2-profile / LLAMA_LES2_PROFILE)
//   2. gguf_profile (optional "les2.profile" GGUF metadata)
//   3. legacy GGUF tables ({arch}.moe_expert_prun / _prefill, already in hparams)
//   4. engine registry default for the matched series/model
//   5. off
//
// Selector grammar:
//   off | none
//   <preset>
//   <series>/<model>
//   <series>/<model>/<preset>
//
// Throws std::runtime_error for an invalid explicit selector. An invalid GGUF
// hint is reported as a warning and ignored.
//
// Returns true when a profile or the legacy GGUF table is active.
bool llama_les2_configure(
        const llama_les2_model_info & info,
        const char * explicit_selector,
        const char * gguf_profile,
        bool legacy_tables_present,
        llama_hparams & hparams);
