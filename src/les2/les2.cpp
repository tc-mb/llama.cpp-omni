#include "les2/les2.h"
#include "les2/les2-series.h"

#include "llama-impl.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static std::string normalize_key(const char * s) {
    std::string out;
    if (s == nullptr) {
        return out;
    }
    for (const unsigned char c : std::string(s)) {
        if (std::isalnum(c)) {
            out.push_back((char) std::tolower(c));
        }
    }
    return out;
}

static std::string trim_lower(const std::string & s) {
    size_t begin = 0;
    size_t end   = s.size();
    while (begin < end && std::isspace((unsigned char) s[begin])) {
        ++begin;
    }
    while (end > begin && std::isspace((unsigned char) s[end - 1])) {
        --end;
    }
    std::string out = s.substr(begin, end - begin);
    for (char & c : out) {
        c = (char) std::tolower((unsigned char) c);
    }
    return out;
}

static const llama_les2_series * const * all_series(size_t & n) {
    static const llama_les2_series * const list[] = {
        llama_les2_series_minicpm_o(),
    };
    n = sizeof(list) / sizeof(list[0]);
    return list;
}

static bool fingerprint_matches(const llama_les2_model_info & info, const llama_les2_model & model) {
    if (model.arch != LLM_ARCH_UNKNOWN && model.arch != info.arch) {
        return false;
    }
    if (model.n_layer != 0 && model.n_layer != info.n_layer) {
        return false;
    }
    if (model.n_embd != 0 && model.n_embd != info.n_embd) {
        return false;
    }
    if (model.n_expert != 0 && model.n_expert != info.n_expert) {
        return false;
    }
    if (model.n_expert_used != 0 && model.n_expert_used != info.n_expert_used) {
        return false;
    }
    return true;
}

static bool alias_matches(const llama_les2_model_info & info, const llama_les2_model & model) {
    const std::string name     = normalize_key(info.name);
    const std::string basename = normalize_key(info.basename);
    for (uint32_t i = 0; i < model.n_aliases; ++i) {
        const std::string alias = normalize_key(model.aliases[i]);
        if (alias.empty()) {
            continue;
        }
        if (alias == name || (!basename.empty() && alias == basename)) {
            return true;
        }
    }
    return false;
}

struct model_ref {
    const llama_les2_series * series = nullptr;
    const llama_les2_model  * model  = nullptr;
};

// Match a loaded model against the registry by alias + structural fingerprint.
static model_ref detect_model(const llama_les2_model_info & info) {
    size_t n = 0;
    const auto * const * series_list = all_series(n);
    for (size_t si = 0; si < n; ++si) {
        const llama_les2_series * series = series_list[si];
        for (uint32_t mi = 0; mi < series->n_models; ++mi) {
            const llama_les2_model & model = series->models[mi];
            if (!fingerprint_matches(info, model) || !alias_matches(info, model)) {
                continue;
            }
            return { series, &model };
        }
    }
    return {};
}

static model_ref find_model_by_ids(
        const llama_les2_model_info & info,
        const std::string & series_id,
        const std::string & model_id,
        bool strict) {
    size_t n = 0;
    const auto * const * series_list = all_series(n);
    for (size_t si = 0; si < n; ++si) {
        const llama_les2_series * series = series_list[si];
        if (series_id != trim_lower(series->id)) {
            continue;
        }
        for (uint32_t mi = 0; mi < series->n_models; ++mi) {
            const llama_les2_model & model = series->models[mi];
            if (model_id != trim_lower(model.id)) {
                continue;
            }
            if (!fingerprint_matches(info, model)) {
                if (strict) {
                    throw std::runtime_error(format(
                        "les2: selector '%s/%s' matches the model id but not its fingerprint "
                        "(arch=%d layer=%u n_embd=%u n_expert=%u n_expert_used=%u)",
                        series_id.c_str(), model_id.c_str(), (int) info.arch,
                        info.n_layer, info.n_embd, info.n_expert, info.n_expert_used));
                }
                return {};
            }
            return { series, &model };
        }
    }
    if (strict) {
        throw std::runtime_error(format(
            "les2: unknown series/model '%s/%s' in selector",
            series_id.c_str(), model_id.c_str()));
    }
    return {};
}

static const llama_les2_preset * find_preset(
        const llama_les2_model & model,
        const std::string & name,
        bool strict) {
    for (uint32_t i = 0; i < model.n_presets; ++i) {
        if (name == trim_lower(model.presets[i].name)) {
            return &model.presets[i];
        }
    }
    if (strict) {
        std::string available;
        for (uint32_t i = 0; i < model.n_presets; ++i) {
            available += (i ? ", " : "") + std::string(model.presets[i].name);
        }
        throw std::runtime_error(format(
            "les2: unknown preset '%s' for %s/%s (available: %s)",
            name.c_str(), model.id, model.id, available.c_str()));
    }
    return nullptr;
}

struct selector_parsed {
    bool off = false;
    bool has_series_model = false;
    std::string series;
    std::string model;
    std::string preset;
};

static selector_parsed parse_selector(const char * selector) {
    selector_parsed out;
    const std::string s = trim_lower(selector ? selector : "");
    if (s.empty()) {
        return out;
    }
    if (s == "off" || s == "none" || s == "disabled") {
        out.off = true;
        return out;
    }

    std::vector<std::string> parts;
    size_t start = 0;
    while (true) {
        const size_t slash = s.find('/', start);
        const std::string part = trim_lower(s.substr(start, slash == std::string::npos ? std::string::npos : slash - start));
        if (part.empty()) {
            throw std::runtime_error(format("les2: empty component in selector '%s'", selector));
        }
        parts.push_back(part);
        if (slash == std::string::npos) {
            break;
        }
        start = slash + 1;
    }

    if (parts.size() == 1) {
        out.preset = parts[0];
    } else if (parts.size() == 2) {
        out.has_series_model = true;
        out.series = parts[0];
        out.model  = parts[1];
    } else if (parts.size() == 3) {
        out.has_series_model = true;
        out.series = parts[0];
        out.model  = parts[1];
        out.preset = parts[2];
    } else {
        throw std::runtime_error(format(
            "les2: selector '%s' has too many components (use series/model/preset)", selector));
    }
    return out;
}

static model_ref resolve_selector(
        const llama_les2_model_info & info,
        const char * selector,
        bool strict) {
    const selector_parsed parsed = parse_selector(selector);
    if (parsed.off) {
        return {};
    }

    model_ref ref;
    if (parsed.has_series_model) {
        ref = find_model_by_ids(info, parsed.series, parsed.model, strict);
    } else {
        ref = detect_model(info);
        if (ref.model == nullptr) {
            if (strict) {
                throw std::runtime_error(format(
                    "les2: loaded model '%s' is not in the registry; "
                    "use a full selector <series>/<model>/<preset>", info.name ? info.name : ""));
            }
            return {};
        }
    }
    if (ref.model == nullptr) {
        return {};
    }

    const std::string preset_name = parsed.preset.empty()
        ? trim_lower(ref.model->default_preset ? ref.model->default_preset : "")
        : parsed.preset;
    if (preset_name.empty()) {
        if (strict) {
            throw std::runtime_error(format("les2: %s/%s has no default preset", ref.series->id, ref.model->id));
        }
        return {};
    }
    if (find_preset(*ref.model, preset_name, strict) == nullptr) {
        return {};
    }
    return ref;
}

static const llama_les2_preset * resolved_preset(
        const llama_les2_model_info & info,
        const model_ref & ref,
        const char * selector,
        bool strict) {
    (void) info;
    const selector_parsed parsed = parse_selector(selector);
    const std::string preset_name = parsed.preset.empty()
        ? trim_lower(ref.model->default_preset ? ref.model->default_preset : "")
        : parsed.preset;
    return find_preset(*ref.model, preset_name, strict);
}

static void clear_les2_flags(llama_hparams & hparams) {
    std::fill(hparams.les2_stale_except.begin(), hparams.les2_stale_except.end(), 0);
    std::fill(hparams.les2_fold_g.begin(),       hparams.les2_fold_g.end(),       0);
    hparams.les2_stale      = false;
    hparams.les2_filter     = false;
    hparams.les2_interleave = false;
}

static void clear_les2_all(llama_hparams & hparams) {
    std::fill(hparams.moe_expert_prun.begin(),         hparams.moe_expert_prun.end(),         0);
    std::fill(hparams.moe_expert_prun_prefill.begin(), hparams.moe_expert_prun_prefill.end(), 0);
    clear_les2_flags(hparams);
}

static void copy_topk_table(
        const llama_les2_model_info & info,
        const int16_t * table,
        uint32_t table_len,
        const char * what,
        std::array<int32_t, LLAMA_MAX_LAYERS> & dst) {
    if (table == nullptr || table_len == 0) {
        return;
    }
    if (table_len != info.n_layer) {
        throw std::runtime_error(format(
            "les2: preset %s table has %u entries, model has %u layers",
            what, table_len, info.n_layer));
    }
    for (uint32_t il = 0; il < table_len; ++il) {
        const int32_t k = table[il];
        if (k < 0 || (info.n_expert_used > 0 && (uint32_t) k > info.n_expert_used)) {
            throw std::runtime_error(format(
                "les2: preset %s layer %u has top-k=%d, expected 0..%u",
                what, il, k, info.n_expert_used));
        }
        dst[il] = k;
    }
}

static void apply_preset(
        const llama_les2_model_info & info,
        const llama_les2_series & series,
        const llama_les2_model & model,
        const llama_les2_preset & preset,
        const char * source,
        llama_hparams & hparams) {
    clear_les2_all(hparams);

    copy_topk_table(info, preset.decode_topk,  preset.decode_topk_len,  "decode",  hparams.moe_expert_prun);
    copy_topk_table(info, preset.prefill_topk, preset.prefill_topk_len, "prefill", hparams.moe_expert_prun_prefill);

    hparams.les2_stale      = (preset.flags & LLAMA_LES2_FLAG_STALE)      != 0;
    hparams.les2_filter     = (preset.flags & LLAMA_LES2_FLAG_FILTER)     != 0;
    hparams.les2_interleave = (preset.flags & LLAMA_LES2_FLAG_INTERLEAVE) != 0;

    for (uint32_t i = 0; i < preset.stale_except_len; ++i) {
        const uint32_t il = preset.stale_except[i];
        if (il >= info.n_transformer_layers) {
            throw std::runtime_error(format(
                "les2: preset '%s' protects layer %u, model has %u transformer layers",
                preset.name, il, info.n_transformer_layers));
        }
        hparams.les2_stale_except[il] = 1;
    }

    uint32_t fold_depth_delta = 0;
    for (uint32_t i = 0; i < preset.fold_ranges_len; ++i) {
        const uint32_t first = preset.fold_ranges[i].first;
        const uint32_t last  = preset.fold_ranges[i].last;
        if (first > last || last >= info.n_transformer_layers) {
            throw std::runtime_error(format(
                "les2: preset '%s' has invalid fold range %u-%u (n_transformer_layers=%u)",
                preset.name, first, last, info.n_transformer_layers));
        }
        hparams.les2_fold_g[first] = (int16_t) (last - first + 1);
        fold_depth_delta += last - first;
    }

    double decode_mean = 0.0;
    uint32_t n_decode = 0;
    for (uint32_t il = 0; il < info.n_transformer_layers; ++il) {
        const int32_t k = hparams.moe_expert_prun[il];
        decode_mean += (k > 0 ? k : (int32_t) info.n_expert_used);
        ++n_decode;
    }
    if (n_decode > 0) {
        decode_mean /= (double) n_decode;
    }

    LLAMA_LOG_INFO(
        "les2: series=%s model=%s preset=%s source=%s decode_mean_k=%.2f decode_layers=%zu "
        "prefill_mode=%s stale=%d filter=%d interleave=%d stale_except=%u fold_groups=%u fold_depth_delta=%u\n",
        series.id, model.id, preset.name, source, decode_mean,
        (size_t) std::count_if(hparams.moe_expert_prun.begin(),
                               hparams.moe_expert_prun.begin() + std::min<uint32_t>(info.n_layer, LLAMA_MAX_LAYERS),
                               [](int32_t v) { return v > 0; }),
        preset.prefill_topk != nullptr ? "table" : "default",
        (int) hparams.les2_stale, (int) hparams.les2_filter, (int) hparams.les2_interleave,
        preset.stale_except_len, preset.fold_ranges_len, fold_depth_delta);
}

} // namespace

bool llama_les2_configure(
        const llama_les2_model_info & info,
        const char * explicit_selector,
        const char * gguf_profile,
        bool legacy_tables_present,
        llama_hparams & hparams) {
    const char * selector = nullptr;
    const char * source   = nullptr;
    bool strict           = false;

    if (explicit_selector != nullptr && explicit_selector[0] != '\0') {
        selector = explicit_selector;
        source   = "explicit";
        strict   = true;
    } else if (gguf_profile != nullptr && gguf_profile[0] != '\0') {
        selector = gguf_profile;
        source   = "gguf:les2.profile";
        strict   = false;
    }

    clear_les2_flags(hparams);

    if (selector != nullptr) {
        try {
            const selector_parsed parsed = parse_selector(selector);
            if (parsed.off) {
                clear_les2_all(hparams);
                LLAMA_LOG_INFO("%s: profile disabled (selector='%s', source=%s)\n",
                               __func__, selector, source);
                return false;
            }
            const model_ref ref = resolve_selector(info, selector, strict);
            if (ref.model != nullptr) {
                const llama_les2_preset * preset = resolved_preset(info, ref, selector, strict);
                if (preset != nullptr) {
                    apply_preset(info, *ref.series, *ref.model, *preset, source, hparams);
                    return true;
                }
            }
            if (strict) {
                // resolve_selector() throws for strict mode; this guards future changes.
                throw std::runtime_error(format("les2: selector '%s' did not resolve", selector));
            }
            LLAMA_LOG_WARN("%s: ignoring GGUF profile hint '%s' (no matching model/preset)\n",
                           __func__, selector);
        } catch (const std::exception & e) {
            if (strict) {
                throw;
            }
            LLAMA_LOG_WARN("%s: ignoring GGUF profile hint '%s': %s\n", __func__, selector, e.what());
        }
    }

    if (legacy_tables_present) {
        clear_les2_flags(hparams);
        LLAMA_LOG_INFO("%s: using legacy GGUF moe_expert_prun tables (source=gguf:tables)\n", __func__);
        return true;
    }

    const model_ref ref = detect_model(info);
    if (ref.model != nullptr) {
        const llama_les2_preset * preset = resolved_preset(
            info, ref, ref.model->default_preset, true);
        if (preset != nullptr) {
            apply_preset(info, *ref.series, *ref.model, *preset, "registry-default", hparams);
            return true;
        }
    }

    return false;
}
