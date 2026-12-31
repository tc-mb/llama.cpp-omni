#include "les2/les2.h"
#include "les2/les2-series.h"

// LES 2.0 presets for the MiniCPM-o series.
//
// Preset names follow <phase>-<op><value> (see docs/les/les2-config.md).
// The default preset is decode-only: prefill stays at the model default top-k.
namespace {

// L0 -> L39.
static const int16_t k_d_k4[40] = {
    3, 4, 3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 4, 5, 3, 6, 5, 5, 4, 3,
    4, 4, 5, 4, 4, 3, 5, 4, 4, 4, 4, 4, 4, 4, 3, 3, 5, 4, 6, 4,
};

static const llama_les2_preset k_minicpm_o_5_5_presets[] = {
    {
        "off",
        "no decode pruning (model default top-k)",
        nullptr, 0, nullptr, 0, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
    {
        "d-k4",
        "decode top-k pruning (default)",
        k_d_k4, 40, nullptr, 0, LLAMA_LES2_FLAG_NONE,
        nullptr, 0, nullptr, 0,
    },
};

static const char * const k_minicpm_o_5_5_aliases[] = {
    "minicpm-o-5_5",
    "minicpm-o-5.5",
    "minicpm-o5.5",
    "minicpm-o5-release",
    "minicpm-o-5_5-release",
};

static const llama_les2_model k_minicpm_o_models[] = {
    {
        "5.5",
        k_minicpm_o_5_5_aliases,
        (uint32_t) (sizeof(k_minicpm_o_5_5_aliases) / sizeof(k_minicpm_o_5_5_aliases[0])),
        LLM_ARCH_QWEN35MOE,
        40,   // n_layer
        2048, // n_embd
        256,  // n_expert
        8,    // n_expert_used
        k_minicpm_o_5_5_presets,
        (uint32_t) (sizeof(k_minicpm_o_5_5_presets) / sizeof(k_minicpm_o_5_5_presets[0])),
        "d-k4",
    },
};

static const llama_les2_series k_minicpm_o_series = {
    "minicpm-o",
    "MiniCPM-o",
    k_minicpm_o_models,
    (uint32_t) (sizeof(k_minicpm_o_models) / sizeof(k_minicpm_o_models[0])),
};

} // namespace

const llama_les2_series * llama_les2_series_minicpm_o() {
    return &k_minicpm_o_series;
}
