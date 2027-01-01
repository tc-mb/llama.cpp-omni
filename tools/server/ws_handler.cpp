#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif
#if defined(__APPLE__) && defined(__MACH__)
#include <limits.h>
#include <mach-o/dyld.h>
#endif

#include <cpp-httplib/httplib.h>

#include "ws_handler.h"
#include "session.h"
#include "protocol.h"
#include "omni.h"
#include "common.h"
#include "sampling.h"
#include "llama.h"
#include "log.h"
#include "audition.h"
#include "vision.h"

namespace fs = std::filesystem;

// nlohmann::json::dump() throws on invalid UTF-8 by default. Events can carry
// model-generated text, so always serialize with replacement as a backstop.
static std::string json_dump_utf8(const json & value) {
    return value.dump(-1, ' ', /*ensure_ascii*/ false, json::error_handler_t::replace);
}

// tools/omni/assets/default_ref_audio/default_ref_audio.wav, generated at build
// time by scripts/xxd.cmake (default_ref_audio_wav[] / default_ref_audio_wav_len).
namespace {
#include "default_ref_audio.wav.hpp"
}

// Resolve the O5 default reference audio: env, cwd-relative path, paths
// relative to the executable, then the copy embedded at build time (written
// once to a temporary file) so a server started outside the repository still
// has one.
static std::string o5_default_ref_audio_path() {
    static const char * const kRel = "tools/omni/assets/default_ref_audio/default_ref_audio.wav";
    auto usable = [](const std::string & p) {
        return !p.empty() && fs::is_regular_file(p);
    };
    if (const char * env = std::getenv("OMNI_O5_DEFAULT_REF_AUDIO")) {
        if (usable(env)) {
            return env;
        }
    }
    if (usable(kRel)) {
        return kRel;
    }
    std::string exe_dir;
#if defined(_WIN32)
    {
        wchar_t buf[32768];
        const DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD) (sizeof(buf) / sizeof(buf[0])));
        if (n > 0 && n < (DWORD) (sizeof(buf) / sizeof(buf[0]))) {
            exe_dir = fs::path(buf).parent_path().string();
        }
    }
#elif defined(__APPLE__) && defined(__MACH__)
    {
        char buf[PATH_MAX];
        uint32_t size = sizeof(buf);
        if (_NSGetExecutablePath(buf, &size) == 0) {
            std::error_code ec;
            const fs::path p = fs::weakly_canonical(fs::path(buf), ec);
            exe_dir = (ec ? fs::path(buf) : p).parent_path().string();
        }
    }
#elif defined(__linux__)
    {
        char buf[FILENAME_MAX];
        const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (n > 0) {
            buf[n] = 0;
            exe_dir = fs::path(buf).parent_path().string();
        }
    }
#endif
    if (!exe_dir.empty()) {
        for (const std::string & cand : {
                 (fs::path(exe_dir) / "default_ref_audio.wav").string(),
                 (fs::path(exe_dir) / kRel).string(),
                 (fs::path(exe_dir) / ".." / ".." / kRel).string()}) {
            if (usable(cand)) {
                return cand;
            }
        }
    }
    static const std::string embedded = []() -> std::string {
        std::error_code ec;
        const fs::path tmp_dir = fs::temp_directory_path(ec);
        if (ec) {
            return "";
        }
#ifdef _WIN32
        const unsigned long pid = (unsigned long) _getpid();
#else
        const unsigned long pid = (unsigned long) getpid();
#endif
        static std::atomic<unsigned> seq{0};
        const fs::path out_path = tmp_dir /
            ("omni-o5-default-ref-audio-" + std::to_string(pid) + "-" +
             std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + ".wav");
        std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            return "";
        }
        out.write(reinterpret_cast<const char *>(default_ref_audio_wav),
                  (std::streamsize) default_ref_audio_wav_len);
        if (!out) {
            out.close();
            fs::remove(out_path, ec);
            return "";
        }
        out.close();
        return out_path.string();
    }();
    return embedded;
}

// O5 sessions ignore config.keep_output / save_dir unless the server is started
// with OMNI_O5_ALLOW_SAVE_DIR=1: a client could otherwise make the server copy
// the session directory to an arbitrary path. O4.5 keeps the old behaviour.
static bool o5_allow_session_save() {
    static const bool allowed = [] {
        const char * e = std::getenv("OMNI_O5_ALLOW_SAVE_DIR");
        return e != nullptr && e[0] == '1';
    }();
    return allowed;
}

static void remove_session_output_dir(const std::string & path) {
    if (path.empty()) {
        return;
    }
    std::error_code ec;
    fs::remove_all(path, ec);
    if (ec) {
        LOG_WRN("WS /backend: failed to remove session output directory %s: %s\n",
                path.c_str(), ec.message().c_str());
    }
}

// Copy the session directory tree to save_dir (timestamp suffix if it already
// exists). Returns false on failure so the caller can keep the temp directory.
static bool save_session_output(const std::string & src, const std::string & save_dir) {
    std::error_code ec;
    if (!fs::exists(src, ec)) {
        return true; // nothing produced
    }
    fs::path dst(save_dir);
    if (fs::exists(dst, ec)) {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        dst += "_" + std::to_string(ms);
    }
    fs::create_directories(dst.parent_path(), ec);
    if (ec) {
        LOG_ERR("WS /backend: failed to create save directory %s: %s\n",
                dst.parent_path().c_str(), ec.message().c_str());
        return false;
    }
    fs::copy(src, dst, fs::copy_options::recursive, ec);
    if (ec) {
        LOG_ERR("WS /backend: failed to save session output %s -> %s: %s\n",
                src.c_str(), dst.c_str(), ec.message().c_str());
        return false;
    }
    LOG_INF("WS /backend: session output saved to %s\n", dst.c_str());
    return true;
}

static double elapsed_ms(std::chrono::steady_clock::time_point start,
                         std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now()) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// Liveness heartbeat timestamp: same clock as elapsed_ms, stored as integer ns
// so it fits in an atomic.
static inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool utf8_cont(unsigned char c) {
    return (c & 0xC0) == 0x80;
}

// Stream-safe UTF-8: emit only complete code points, hold an incomplete trailing
// byte sequence in `pending` until the next fragment, and replace invalid bytes
// with U+FFFD. Prevents broken multi-byte chars when text is chunked over WS.
static std::string sanitize_utf8_stream(std::string & pending,
                                        const std::string & fragment,
                                        bool flush = false) {
    static const std::string replacement = "\xEF\xBF\xBD";
    std::string input = pending + fragment;
    pending.clear();

    std::string out;
    size_t i = 0;
    while (i < input.size()) {
        const unsigned char c = static_cast<unsigned char>(input[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            i++;
            continue;
        }

        int need = 0;
        if (c >= 0xC2 && c <= 0xDF) {
            need = 1;
        } else if (c >= 0xE0 && c <= 0xEF) {
            need = 2;
        } else if (c >= 0xF0 && c <= 0xF4) {
            need = 3;
        } else {
            out += replacement;
            i++;
            continue;
        }

        // Validate the bytes of the sequence that are already available so a
        // malformed prefix is replaced immediately instead of being kept in
        // pending (which would delay or drop the bytes after it on flush).
        bool ok = true;
        bool incomplete = false;
        for (int j = 1; j <= need; ++j) {
            if (i + (size_t) j >= input.size()) {
                incomplete = true;
                break;
            }
            const unsigned char b = static_cast<unsigned char>(input[i + j]);
            if (!utf8_cont(b)) {
                ok = false;
                break;
            }
            if (j == 1 && ((c == 0xE0 && b < 0xA0) || (c == 0xED && b >= 0xA0) ||
                           (c == 0xF0 && b < 0x90) || (c == 0xF4 && b >= 0x90))) {
                ok = false;
                break;
            }
        }

        if (!ok) {
            out += replacement;
            i++;
            continue;
        }

        if (incomplete) {
            pending = input.substr(i);
            break;
        }

        out.append(input, i, need + 1);
        i += need + 1;
    }

    if (flush && !pending.empty()) {
        out += replacement;
        pending.clear();
    }
    return out;
}

// Build the metrics object attached to downlink events from current runtime
// state (KV length, TTS token count, vision tokens) plus the timings passed in.
static ProtocolMetrics make_runtime_metrics(omni_context * octx,
                                            double prefill_ms = 0.0,
                                            double generate_ms = 0.0,
                                            double wall_clock_ms = 0.0,
                                            int n_tokens = 0,
                                            int vision_slices = 0) {
    ProtocolMetrics metrics;
    metrics.backend = "llama.cpp-omni";
    if (octx) {
        metrics.kv_cache_length = std::max(0, octx->n_past);
        metrics.n_tts_tokens = (int)octx->tts_all_generated_tokens.size();
        if (vision_slices > 0 && octx->ctx_vision) {
            metrics.vision_tokens = vision_slices * vision_n_output_tokens(octx->ctx_vision);
        }
        // HF only reports p_speak / ls_decision when computed (binary or ls_log_prob)
        const float p_speak = octx->ls_last_p_speak.load();
        if (p_speak >= 0.0f) {
            static const char * const kDecision[] = {
                nullptr, "forced_listen", "binary_locked_speak", "binary_speak", "binary_listen",
                "sampled_speak", "sampled_listen",
            };
            const int d = octx->ls_last_decision.load();
            metrics.p_speak = p_speak;
            if (d > 0 && d < 7 && kDecision[d]) {
                metrics.ls_decision = kDecision[d];
            }
        }
    }
    metrics.prefill_ms = prefill_ms;
    metrics.generate_ms = generate_ms;
    metrics.wall_clock_ms = wall_clock_ms;
    metrics.cost_llm_ms = generate_ms;
    metrics.n_tokens = n_tokens;
    metrics.vision_slices = vision_slices;
    return metrics;
}

// Per-frame timing trace, appended to <session_output>/metrics.csv so it is
// saved together with the session when keep_output=true:
//   frame,kind,prefill_ms,generate_ms,wall_ms,n_past,tts_tokens,queue_ms
static void append_frame_metrics(const std::string & path, int frame, const char * kind,
                                 const ProtocolMetrics & m, double queue_ms = 0.0) {
    std::error_code ec;
    const bool exists = fs::exists(path, ec);
    std::ofstream out(path, std::ios::app);
    if (!out.good()) {
        return;
    }
    if (!exists) {
        out << "frame,kind,prefill_ms,generate_ms,wall_ms,n_past,tts_tokens,queue_ms\n";
    }
    out << frame << ',' << kind << ',' << m.prefill_ms << ',' << m.generate_ms << ','
        << m.wall_clock_ms << ',' << m.kv_cache_length << ',' << m.n_tts_tokens << ','
        << queue_ms << '\n';
}

static std::string parent_dir(const std::string & path) {
    const size_t pos = path.find_last_of("/\\");
    return pos == std::string::npos ? "." : path.substr(0, pos);
}

// Derive vision/audio/TTS sub-model paths from the directory of the main -m
// model (same convention as omni-cli's resolve_model_paths): the llm is the
// only quantized file, the F16 sub-models live in fixed sub-dirs next to it,
// so the -m path is enough to locate them all. Only fills paths left unset.
static void ensure_omni_model_paths(common_params & params) {
    if (params.model.path.empty()) {
        return;
    }
    const std::string root = parent_dir(params.model.path);
    if (root.empty()) {
        return;
    }
    // canonical O45 names first (existing deployments), then any *.gguf in the
    // component dir so O5 / future model layouts resolve without code changes.
    if (params.vpm_model.empty()) {
        params.vpm_model = omni_resolve_model_file(root + "/vision", "MiniCPM-o-4_5-vision-F16.gguf", /*want_projector=*/false);
    }
    if (params.apm_model.empty()) {
        params.apm_model = omni_resolve_model_file(root + "/audio", "MiniCPM-o-4_5-audio-F16.gguf", /*want_projector=*/false);
    }
    if (params.tts_model.empty()) {
        params.tts_model = omni_resolve_model_file(root + "/tts", "MiniCPM-o-4_5-tts-F16.gguf", /*want_projector=*/false);
    }
    if (params.tts_bin_dir.empty()) {
        params.tts_bin_dir = root + "/tts";
    }
}

static void clear_text_stream_state(omni_context * octx) {
    std::lock_guard<std::mutex> lk(octx->text_mtx);
    octx->text_queue.clear();
    octx->text_done_flag = false;
    octx->text_streaming = false;
}

static void stop_reusable_octx_threads(omni_context * octx) {
    omni_prepare_for_reuse(octx);
}

// Wipe per-session state on a reused context: stop threads, reset counters/flags,
// clear LLM/TTS/whisper KV caches, so the next session starts clean on the same
// loaded model. Used by the shared-octx reuse path in create_session_octx.
static void reset_octx_for_session(omni_context * octx, const ParsedSessionInit & init,
                                   const std::string & output_dir) {
    stop_reusable_octx_threads(octx);

    const bool duplex_mode = (init.mode == "full_duplex");
    octx->async = true;
    octx->duplex_mode = duplex_mode;
    octx->base_output_dir = output_dir;

    // Per-session callbacks must not leak into the next session.
    octx->audio_output_cb = nullptr;
    octx->fc_event_cb = nullptr;
    if (octx->fc_mode) {
        omni_fc_reset_session(octx);
    }

    octx->break_event.store(false);
    octx->current_turn_ended = false;
    octx->llm_generation_done = false;
    octx->need_speek = false;
    octx->speek_done = true;

    octx->n_past = 0;
    octx->n_keep = 0;
    octx->system_prompt_initialized = false;
    octx->ref_audio_path.clear();
    octx->simplex_round_idx = 0;
    octx->wav_turn_base = 0;
    octx->round_start_positions.clear();
    octx->force_listen_used = 0;

    // Reset all sliding-window / kv_surgery / canvas bookkeeping: on a reused
    // octx these otherwise leak from the previous session. A video session's
    // kv_extra_cells left stale "live cells" mismatched for a following
    // audio-only session, so kv_surgery skipped every unit and the session died
    // with context_full after ~8 minutes.
    octx->sliding_window_config = SlidingWindowConfig{};
    octx->unit_history.clear();
    octx->next_unit_id = 0;
    octx->pending_unit_id = -1;
    octx->pending_unit_start_cache_len = 0;
    octx->pending_gen_end_cache_len = -1;
    octx->system_preserve_length = 0;
    octx->position_offset = 0;
    octx->kv_dropped_pos = 0;
    octx->kv_extra_cells.clear();
    octx->sliding_event_count = 0;
    octx->total_dropped_tokens = 0;
    octx->total_dropped_units = 0;
    octx->total_dropped_turns = 0;
    octx->total_unit_fallbacks = 0;
    octx->current_turn_id = 0;
    octx->ctx_prefix_len = 0;
    octx->ctx_suffix_tokens.clear();
    octx->ctx_previous_tokens.clear();
    octx->ctx_previous_text.clear();
    octx->ctx_has_previous = false;
    octx->ctx_previous_content_length = 0;
    octx->canvas_feeds.clear();
    octx->canvas_prefix_pos = -1;
    octx->canvas_stream_pos = 0;
    octx->canvas_track_enabled = false;
    octx->ended_with_listen.store(false);
    octx->slide_last_was_listen.store(true);
    octx->duplex_unit_gen_tokens.clear();
    octx->duplex_unit_gen_text.clear();
    // per-session O5 listen/speak decision policy resets to legacy defaults
    octx->ls_binary = false;
    octx->ls_fix = false;
    octx->ls_strict_unit = false;
    octx->ls_log_prob = false;
    octx->ls_speak_threshold = 0.5f;
    octx->ls_last_p_speak.store(-1.0f);
    octx->ls_last_decision.store(0);
    octx->strategy_hd = false;
    octx->strategy_hd_max_slice_nums = 4;
    {
        std::lock_guard<std::mutex> lk(octx->hd_mtx);
        octx->hd_frames_submitted = 0;
        octx->hd_units_decoded = 0;
        octx->hd_next_slices = 1;
    }
    octx->llm_fail_reason.store(nullptr);
    octx->audio_failed.store(false);

    // The o5_window state machine (units / previous text / layout) also leaks
    // across sessions on a reused octx: its previous-token bookkeeping made a
    // following session trigger sliding early and "remember" the prior
    // conversation. sliding_window_reset() clears it (plus the fields above,
    // re-cleared here for clarity).
    octx->o5_window_overrides = O5WindowOverrides{};
    sliding_window_reset(octx);

    octx->tts_all_generated_tokens.clear();
    octx->tts_token_buffer.clear();
    octx->tts_n_past_accumulated = 0;
    octx->tts_condition_saved = false;
    octx->tts_condition_embeddings.clear();
    octx->tts_condition_length = 0;
    octx->tts_condition_n_embd = 0;

    clear_text_stream_state(octx);

    if (octx->ctx_llama) {
        llama_memory_t mem = llama_get_memory(octx->ctx_llama);
        if (mem) {
            llama_memory_clear(mem, /*data=*/false);
        }
    }
    if (octx->ctx_tts_llama) {
        llama_memory_t mem = llama_get_memory(octx->ctx_tts_llama);
        if (mem) {
            llama_memory_clear(mem, /*data=*/false);
        }
    }
    if (octx->ctx_audio) {
        audition_whisper_clear_kv_cache(octx->ctx_audio);
    }
    if (octx->ctx_vision) {
        vision_set_max_slice_nums(octx->ctx_vision, -1);
    }

    if (duplex_mode && !init.system_prompt.empty()) {
        // Replace only the system text; keep the reference-audio slot and
        // <|audio_end|><|im_end|> suffix of the duplex system turn.
        octx->omni_voice_clone_prompt = "<|im_start|>system\n" + init.system_prompt + "\n<|audio_start|>";
    } else if (!init.system_prompt.empty()) {
        octx->omni_assistant_prompt = init.system_prompt;
    }
}

static bool ws_config_bool(const json & cfg, const char * key, bool def) {
    if (!cfg.is_object() || !cfg.contains(key)) {
        return def;
    }
    const json & v = cfg.at(key);
    if (v.is_boolean()) {
        return v.get<bool>();
    }
    if (v.is_number()) {
        return v.get<double>() != 0.0;
    }
    return def;
}

// O5 listen/speak decision policy (HF LSDecisionConfig semantics), read from
// session.init config. Without these keys every flag keeps its legacy value
// and the sampling path is unchanged.
static void apply_ls_decision_config(omni_context * octx, const json & cfg) {
    std::string mode = "legacy";
    if (cfg.is_object() && cfg.contains("ls_decision_mode") && cfg.at("ls_decision_mode").is_string()) {
        mode = cfg.at("ls_decision_mode").get<std::string>();
        if (mode != "legacy" && mode != "binary") {
            LOG_WRN("WS /backend: unknown ls_decision_mode=%s, using legacy\n", mode.c_str());
            mode = "legacy";
        }
    }
    octx->ls_binary = mode == "binary";
    octx->ls_fix    = octx->ls_binary;
    if (cfg.is_object() && cfg.contains("speak_threshold") && cfg.at("speak_threshold").is_number()) {
        float t = cfg.at("speak_threshold").get<float>();
        if (!(t > 0.0f && t < 1.0f)) {
            LOG_WRN("WS /backend: speak_threshold=%g out of (0, 1), clamping\n", t);
            t = std::min(std::max(t, 1e-6f), 1.0f - 1e-6f);
        }
        octx->ls_speak_threshold = t;
    }
    octx->ls_strict_unit = ws_config_bool(cfg, "ls_strict_unit", octx->ls_fix);
    octx->ls_log_prob    = ws_config_bool(cfg, "ls_log_prob", octx->ls_fix);
    LOG_INF("WS /backend: LS decision mode=%s fix=%d threshold=%.3f strict_unit=%d log_prob=%d\n",
            mode.c_str(), (int) octx->ls_fix, octx->ls_speak_threshold,
            (int) octx->ls_strict_unit, (int) octx->ls_log_prob);
}

// Session-level default slice count for O5 frames that carry none: config
// wins over the payload field, range 1..9 (-1 = unset).
static int session_max_slice_nums(const ParsedSessionInit & init) {
    int v = init.max_slice_nums;
    if (init.config.is_object() && init.config.contains("max_slice_nums") &&
        init.config.at("max_slice_nums").is_number_integer()) {
        v = init.config.at("max_slice_nums").get<int>();
    }
    if (v == -1) {
        return -1;
    }
    if (v < 1 || v > 9) {
        LOG_WRN("WS /backend: session max_slice_nums=%d out of [1, 9], ignored\n", v);
        return -1;
    }
    LOG_INF("WS /backend: session max_slice_nums=%d\n", v);
    return v;
}

// Sampling keys of session.init. They must be applied before the sampler is
// created (omni_init / common_sampler_init) so they actually take effect.
static void apply_sampling_config(common_params & params, const ParsedSessionInit & init) {
    if (!init.config.is_object()) {
        return;
    }
    const json & cfg = init.config;
    if (cfg.contains("temperature") && cfg.at("temperature").is_number()) {
        params.sampling.temp = cfg.at("temperature").get<float>();
    }
    if (cfg.contains("top_p") && cfg.at("top_p").is_number()) {
        params.sampling.top_p = cfg.at("top_p").get<float>();
    }
    if (cfg.contains("top_k") && cfg.at("top_k").is_number_integer()) {
        params.sampling.top_k = cfg.at("top_k").get<int>();
    }
    // text repetition penalty (HF DuplexConfig keys); 1.0 disables it
    if (cfg.contains("text_repetition_penalty") && cfg.at("text_repetition_penalty").is_number()) {
        params.sampling.penalty_repeat = cfg.at("text_repetition_penalty").get<float>();
    }
    if (cfg.contains("text_repetition_window_size") && cfg.at("text_repetition_window_size").is_number_integer()) {
        params.sampling.penalty_last_n = std::max(0, cfg.at("text_repetition_window_size").get<int>());
    }
    // Fixed seed makes sessions reproducible; unset keeps LLAMA_DEFAULT_SEED (random per session).
    if (cfg.contains("seed") && cfg.at("seed").is_number_integer()) {
        const int64_t seed = cfg.at("seed").get<int64_t>();
        if (seed >= 0 && seed <= 0xFFFFFFFFLL) {
            params.sampling.seed = static_cast<uint32_t>(seed);
        }
    }
}

// Rebuild the context's LLM sampler so the session's sampling parameters take
// effect (the sampler was created at omni_init / omni_init_from_models).
static void rebuild_session_sampler(omni_context * octx, common_params & params) {
    if (!octx || !octx->model) {
        return;
    }
    common_sampler * sampler = common_sampler_init(octx->model, params.sampling);
    if (sampler == nullptr) {
        return;
    }
    if (octx->ctx_sampler) {
        common_sampler_free(octx->ctx_sampler);
    }
    octx->ctx_sampler = sampler;
}

// Apply the optional opaque init.config (decoding knobs, §6) onto the context.
// Sampling keys are applied earlier by apply_sampling_config. Unknown/missing
// keys are left at model defaults.
static void apply_session_config(omni_context * octx, const ParsedSessionInit & init) {
    if (!init.config.is_object()) {
        return;
    }
    // local-deploy: wire the sliding-window config the playground already sends
    // (sliding_window_mode / basic_window_high_tokens / basic_window_low_tokens).
    // Without this the WS duplex path never enables the window and the KV grows
    // unbounded, making CPU prefill latency climb every unit.
    if (init.config.contains("sliding_window_mode") && init.config.at("sliding_window_mode").is_string()) {
        octx->sliding_window_config.mode = init.config.at("sliding_window_mode").get<std::string>();
    }
    if (octx->fc_mode) {
        if (octx->sliding_window_config.mode != "off" &&
            octx->sliding_window_config.mode != "kv_surgery") {
            LOG_WRN("WS /backend: FC session ignores sliding_window_mode=%s; forced off\n",
                    octx->sliding_window_config.mode.c_str());
            octx->sliding_window_config.mode = "off";
        } else if (octx->sliding_window_config.mode == "kv_surgery") {
            LOG_INF("WS /backend: FC session using sliding_window_mode=kv_surgery\n");
        }
    }
    if (init.config.contains("context_max_units") && init.config.at("context_max_units").is_number_integer()) {
        octx->sliding_window_config.context_max_units = init.config.at("context_max_units").get<int>();
    }
    if (init.config.contains("text_sink") && init.config.at("text_sink").is_number_integer()) {
        octx->sliding_window_config.text_sink = init.config.at("text_sink").get<int>();
    }
    if (init.config.contains("text_sliding_window") && init.config.at("text_sliding_window").is_number_integer()) {
        octx->sliding_window_config.text_sliding_window = init.config.at("text_sliding_window").get<int>();
    }
    if (init.config.contains("basic_window_high_tokens") && init.config.at("basic_window_high_tokens").is_number_integer()) {
        octx->sliding_window_config.high_water_tokens = init.config.at("basic_window_high_tokens").get<int>();
    }
    if (init.config.contains("basic_window_low_tokens") && init.config.at("basic_window_low_tokens").is_number_integer()) {
        octx->sliding_window_config.low_water_tokens = init.config.at("basic_window_low_tokens").get<int>();
    }
    // latency guard for this 32GB Mac: cap the effective watermarks (env-tunable)
    static const int sw_high_cap = getenv("OMNI_SW_HIGH") ? atoi(getenv("OMNI_SW_HIGH")) : 2500;
    if (octx->sliding_window_config.high_water_tokens > sw_high_cap) {
        LOG_WRN("WS /backend: [SW] local cap: high_water %d -> %d\n",
                octx->sliding_window_config.high_water_tokens, sw_high_cap);
        octx->sliding_window_config.high_water_tokens = sw_high_cap;
    }
    if (octx->sliding_window_config.low_water_tokens >= octx->sliding_window_config.high_water_tokens) {
        octx->sliding_window_config.low_water_tokens = octx->sliding_window_config.high_water_tokens - 500;
    }
    if (init.config.contains("length_penalty") && init.config.at("length_penalty").is_number()) {
        octx->length_penalty = init.config.at("length_penalty").get<float>();
    }
    if (init.config.contains("listen_prob_scale") && init.config.at("listen_prob_scale").is_number()) {
        octx->listen_prob_scale = init.config.at("listen_prob_scale").get<float>();
    }
    if (init.config.contains("force_listen_count") && init.config.at("force_listen_count").is_number_integer()) {
        octx->force_listen_count = init.config.at("force_listen_count").get<int>();
        octx->force_listen_used = 0;
    }
    if (init.config.contains("max_new_speak_tokens_per_chunk") && init.config.at("max_new_speak_tokens_per_chunk").is_number_integer()) {
        octx->max_new_speak_tokens_per_chunk = init.config.at("max_new_speak_tokens_per_chunk").get<int>();
    }
    if (init.config.contains("tts_temperature") && init.config.at("tts_temperature").is_number()) {
        octx->tts_temperature = init.config.at("tts_temperature").get<float>();
    }
    // LS decision policy and strategy_hd are duplex options ignored by FC sessions
    // (FC samples through its FSM and always feeds one unsliced frame per unit).
    if (!octx->fc_mode) {
        apply_ls_decision_config(octx, init.config);
        octx->strategy_hd = ws_config_bool(init.config, "strategy_hd", false);
        if (init.config.contains("strategy_hd_max_slice_nums") &&
            init.config.at("strategy_hd_max_slice_nums").is_number_integer()) {
            const int v = init.config.at("strategy_hd_max_slice_nums").get<int>();
            if (v >= 1 && v <= 9) {
                octx->strategy_hd_max_slice_nums = v;
            } else {
                LOG_WRN("WS /backend: strategy_hd_max_slice_nums=%d out of [1, 9], keeping %d\n",
                        v, octx->strategy_hd_max_slice_nums);
            }
        }
        if (octx->strategy_hd) {
            LOG_INF("WS /backend: strategy_hd on, %d slices after a speak unit\n",
                    octx->strategy_hd_max_slice_nums);
        }
    }
    // O5 duplex window keys (HF DuplexWindowConfig): read into the session's
    // O5WindowOverrides and merged over OMNI_O5_* defaults at first prefill.
    // FC sessions keep using the legacy kv_surgery config above.
    if (!octx->fc_mode && octx->version == omni::OmniVersion::O5 &&
        init.config.contains("sliding_window_mode")) {
        const json & cfg = init.config;
        if (!cfg.at("sliding_window_mode").is_string()) {
            LOG_WRN("WS /backend: sliding_window_mode must be a string; keeping defaults\n");
        } else {
            const std::string name = cfg.at("sliding_window_mode").get<std::string>();
            O5WindowConfig wc;
            if (!omni_o5_window_mode_parse(name, &wc.mode)) {
                LOG_WRN("WS /backend: unknown sliding_window_mode '%s', keeping the capacity window\n", name.c_str());
            } else {
                O5WindowOverrides ov;
                ov.any = true;
                ov.set_mode = true;
                ov.mode = wc.mode;
                auto set_optional = [&](const char * key, bool & flag, int & dst) {
                    if (cfg.contains(key) && cfg.at(key).is_number_integer()) {
                        flag = true;
                        dst = cfg.at(key).get<int>();
                    }
                };
                set_optional("basic_window_high_tokens", ov.set_basic_window_high_tokens, ov.basic_window_high_tokens);
                set_optional("basic_window_low_tokens", ov.set_basic_window_low_tokens, ov.basic_window_low_tokens);
                set_optional("context_max_units", ov.set_context_max_units, ov.context_max_units);
                set_optional("context_previous_max_tokens", ov.set_context_previous_max_tokens, ov.context_previous_max_tokens);
                set_optional("text_sink", ov.set_text_sink, ov.text_sink);
                set_optional("text_sliding_window", ov.set_text_sliding_window, ov.text_sliding_window);
                set_optional("kv_surgery_batch_units", ov.set_kv_surgery_batch_units, ov.kv_surgery_batch_units);
                if (wc.mode == O5WindowMode::KV_SURGERY) {
                    auto get_threshold = [&](const char * key, bool & flag, int & dst) {
                        if (!cfg.contains(key)) return;
                        const auto & value = cfg.at(key);
                        if (!value.is_number_integer() || value < 0 ||
                            value.get<json::number_unsigned_t>() > INT_MAX) {
                            LOG_WRN("WS /backend: config.%s must be an integer in [0, %d], using 0\n",
                                    key, INT_MAX);
                            return;
                        }
                        flag = true;
                        dst = value.get<int>();
                    };
                    get_threshold("context_max_tokens", ov.set_context_max_tokens, ov.context_max_tokens);
                    get_threshold("context_low_tokens", ov.set_context_low_tokens, ov.context_low_tokens);
                }
                octx->o5_window_overrides = ov;
                LOG_INF("WS /backend: O5 window mode=%s from session.init\n", name.c_str());
            }
        }
    }
}

// ============================================================================
// TempMediaFiles helpers
// ============================================================================

std::string TempMediaFiles::write_temp_file(const std::string & temp_dir, const std::string & prefix,
                                            const std::string & suffix, const void * data, size_t len) {
    fs::path dir(temp_dir);
    if (!fs::exists(dir)) {
        fs::create_directories(dir);
    }
    std::string path = (dir / (prefix + suffix)).string();
    std::ofstream out(path, std::ios::binary);
    if (!out) return "";
    out.write(static_cast<const char *>(data), len);
    out.close();
    if (!out) return "";
    return path;
}

std::string TempMediaFiles::write_audio_wav(const std::string & b64, const std::string & temp_dir, int counter) {
    // Decode base64 → float32 PCM samples
    auto pcm = b64_to_float32_pcm(b64);
    if (pcm.empty()) return "";

    // Backend protocol audio payloads are mono float32 PCM in this path.
    int n_samples = static_cast<int>(pcm.size());
    int sample_rate = 16000;
    int n_channels = 1;
    int bits_per_sample = 32;
    int byte_rate = sample_rate * n_channels * bits_per_sample / 8;
    int block_align = n_channels * bits_per_sample / 8;
    int data_size = n_samples * block_align;
    int file_size = 36 + data_size;

    // Build minimal WAV header + PCM data
    std::vector<char> wav(44 + data_size);
    auto wr = [&](int offset, const char * s, int n) { memcpy(&wav[offset], s, n); };
    auto wi = [&](int offset, int32_t val) { memcpy(&wav[offset], &val, 4); };
    auto ws = [&](int offset, int16_t val) { memcpy(&wav[offset], &val, 2); };

    wr(0,  "RIFF", 4); wi(4,  file_size);
    wr(8,  "WAVE", 4);
    wr(12, "fmt ", 4); wi(16, 16);            // subchunk size = 16 for PCM
    ws(20, 3);                                 // audio format = IEEE float
    ws(22, static_cast<int16_t>(n_channels));
    wi(24, sample_rate); wi(28, byte_rate);
    ws(32, static_cast<int16_t>(block_align));
    ws(34, static_cast<int16_t>(bits_per_sample));
    wr(36, "data", 4); wi(40, data_size);
    memcpy(&wav[44], pcm.data(), data_size);

    return write_temp_file(temp_dir, "audio_", "." + std::to_string(counter) + ".wav", wav.data(), wav.size());
}

std::string TempMediaFiles::write_image_jpeg(const std::string & b64, const std::string & temp_dir, int counter) {
    auto raw = b64_decode(b64);
    if (raw.empty()) return "";
    return write_temp_file(temp_dir, "image_", "." + std::to_string(counter) + ".jpg", raw.data(), raw.size());
}

void TempMediaFiles::cleanup() {
    if (!audio_path.empty()) { fs::remove(audio_path); audio_path.clear(); }
    if (!image_path.empty()) { fs::remove(image_path); image_path.clear(); }
}

static std::string shell_quote(const std::string & value) {
    std::string out = "'";
    for (char c : value) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out += c;
        }
    }
    out += "'";
    return out;
}

static bool file_nonempty(const std::string & path) {
    std::error_code ec;
    return fs::exists(path, ec) && fs::file_size(path, ec) > 0;
}

struct ExtractedVideoMedia {
    std::string video_path;
    std::string audio_path;
    std::vector<std::string> frame_paths;
};

// Decode a base64 MP4 (turn_based `video` content item) to a temp file and use
// ffmpeg to split it into a mono 16k PCM WAV + up to `stack_frames` JPEG frames.
static ExtractedVideoMedia extract_video_mp4_media(const std::string & video_b64,
                                                   const std::string & temp_dir,
                                                   int counter,
                                                   int stack_frames) {
    ExtractedVideoMedia out;
    auto raw = b64_decode(video_b64);
    if (raw.empty()) {
        return out;
    }

    const int n_frames = std::max(1, std::min(stack_frames, 8));
    fs::path dir = fs::path(temp_dir) / ("video_" + std::to_string(counter));
    fs::create_directories(dir);

    out.video_path = (dir / "input.mp4").string();
    {
        std::ofstream f(out.video_path, std::ios::binary);
        if (!f) {
            return out;
        }
        f.write(reinterpret_cast<const char *>(raw.data()), raw.size());
    }
    if (!file_nonempty(out.video_path)) {
        return out;
    }

    std::string audio_path = (dir / "audio.wav").string();
    std::string audio_cmd =
        "ffmpeg -y -hide_banner -loglevel error -i " + shell_quote(out.video_path) +
        " -vn -ac 1 -ar 16000 -c:a pcm_f32le " + shell_quote(audio_path);
    if (std::system(audio_cmd.c_str()) == 0 && file_nonempty(audio_path)) {
        out.audio_path = audio_path;
    }

    std::string frame_pattern = (dir / "frame_%03d.jpg").string();
    std::string frame_cmd =
        "ffmpeg -y -hide_banner -loglevel error -i " + shell_quote(out.video_path) +
        " -an -frames:v " + std::to_string(n_frames) +
        " -q:v 2 " + shell_quote(frame_pattern);
    if (std::system(frame_cmd.c_str()) == 0) {
        for (int i = 1; i <= n_frames; ++i) {
            char name[32];
            snprintf(name, sizeof(name), "frame_%03d.jpg", i);
            std::string frame_path = (dir / name).string();
            if (file_nonempty(frame_path)) {
                out.frame_paths.push_back(frame_path);
            }
        }
    }

    return out;
}

static std::string truncate_for_prompt(const std::string & text, size_t max_chars) {
    if (text.size() <= max_chars) {
        return text;
    }
    return text.substr(0, max_chars) + "...";
}

static std::string first_system_text(const std::vector<ParsedMessage> & messages) {
    std::string text;
    for (const auto & msg : messages) {
        if (msg.role != "system" || msg.text.empty()) {
            continue;
        }
        if (!text.empty()) {
            text += "\n";
        }
        text += msg.text;
    }
    return text;
}

// Build the ChatML body for a turn: single-turn → just the last user text;
// multi-turn → the last up-to-8 non-system messages with role tags preserved
// (matching the Python backend instead of flattening history into one prompt).
static std::string build_turn_based_chatml_body(const std::vector<ParsedMessage> & messages,
                                                const ParsedMessage * last_user_msg) {
    if (!last_user_msg) {
        return "";
    }
    const std::string last_text = last_user_msg->text;
    if (last_text.empty()) {
        return "";
    }

    int non_system_count = 0;
    for (const auto & msg : messages) {
        if (msg.role != "system" && !msg.text.empty()) {
            non_system_count++;
        }
    }
    if (non_system_count <= 1) {
        return last_text;
    }

    std::vector<const ParsedMessage *> tail;
    tail.reserve(8);
    for (auto it = messages.rbegin(); it != messages.rend() && (int)tail.size() < 8; ++it) {
        if (it->role == "system" || it->text.empty()) {
            continue;
        }
        tail.push_back(&(*it));
    }
    std::reverse(tail.begin(), tail.end());

    std::string prompt;
    bool first_content = true;
    for (const ParsedMessage * msg : tail) {
        const bool is_last = (msg == last_user_msg);
        const std::string text = truncate_for_prompt(msg->text, 1200);

        if (first_content) {
            // stream_prefill(index=0) leaves KV at "<|im_start|>user\n".
            if (msg->role != "user") {
                prompt += "<|im_end|>\n<|im_start|>" + msg->role + "\n";
            }
            first_content = false;
        } else {
            prompt += "<|im_start|>" + msg->role + "\n";
        }

        prompt += text;
        if (!is_last) {
            prompt += "<|im_end|>\n";
        }
    }
    return prompt;
}

// Pick the system/assistant prompt templates for a turn: TTS path uses the
// voice-clone (ref-audio) system prompt; text-only path uses a plain system
// message. Mirrors the Python backend's TTS vs no-TTS chat templates.
static void configure_turn_based_prompt(omni_context * octx,
                                        bool use_tts_template,
                                        const std::string & system_text) {
    if (!octx) {
        return;
    }

    if (use_tts_template) {
        octx->audio_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
        octx->audio_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。<|im_end|>\n<|im_start|>user\n";
        octx->omni_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
        octx->omni_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。<|im_end|>\n<|im_start|>user\n";
        return;
    }

    const std::string sys = system_text.empty()
        ? "你是一个有用的助手。请准确、清晰地回答用户问题。"
        : system_text;

    // Text-only turn-based chat follows the Python no-TTS path: a normal
    // system message followed by the first user turn. No voice-clone ref audio.
    octx->omni_voice_clone_prompt = "<|im_start|>system\n" + sys;
    octx->omni_assistant_prompt = "<|im_end|>\n<|im_start|>user\n";
    octx->audio_voice_clone_prompt = octx->omni_voice_clone_prompt;
    octx->audio_assistant_prompt = octx->omni_assistant_prompt;
}

// Defaults for O5 duplex sessions, aligned with the HF MiniCPMODuplex defaults.
// FC sessions take their own sampling path and skip this.
static void apply_o5_duplex_defaults(common_params & params, omni_context * octx,
                                     const ParsedSessionInit & init) {
    if (!octx || octx->version != omni::OmniVersion::O5 || octx->fc_mode) {
        return;
    }
    const common_params_sampling defaults;
    common_params_sampling & sp = params.sampling;
    if (sp.temp == defaults.temp)                     sp.temp = 0.7f;
    if (sp.top_k == defaults.top_k)                   sp.top_k = 100;
    if (sp.top_p == defaults.top_p)                   sp.top_p = 0.8f;
    if (sp.penalty_repeat == defaults.penalty_repeat) sp.penalty_repeat = 1.05f;
    if (sp.penalty_last_n == defaults.penalty_last_n) sp.penalty_last_n = 512;
    if (!octx->duplex_mode) {
        return;
    }
    octx->max_new_speak_tokens_per_chunk = 20;
    octx->force_listen_count = 0;
    octx->force_listen_used = 0;

    std::string sys_text = "Streaming Duplex Conversation! You are a helpful assistant.";
    if (init.has_system_prompt && !init.system_prompt.empty()) {
        sys_text = init.system_prompt;
    } else if (init.has_instructions && !init.instructions.empty()) {
        sys_text = init.instructions;
    }
    octx->omni_voice_clone_prompt = "<|im_start|>system\n" + sys_text + "\n<|audio_start|>";
}

// ============================================================================
// Session-level omni init helper
// ============================================================================

static omni_context * create_session_octx(common_params & params, const ParsedSessionInit & init,
                                          llama_model * model, llama_context * ctx,
                                          omni_context *& shared_octx,
                                          const std::string & output_dir) {
    int media_type = 2; // omni
    bool duplex_mode = (init.mode == "full_duplex");
    bool use_tts = init.use_tts;
    const bool fc_mode = init.fc_duplex;

    // Build params for omni_init
    auto & p = params;
    p.n_predict = 2048;
    ensure_omni_model_paths(p);
    if (fc_mode && init.config.is_object() && !init.config.contains("temperature")) {
        p.sampling.temp = 0.7f;
    }
    // Session sampling keys must be visible to common_sampler_init in omni_init.
    apply_sampling_config(p, init);

    // Reuse the server-owned context if it matches this session's mode (avoids
    // reloading the model); otherwise tear it down and build a fresh one.
    if (shared_octx && shared_octx->media_type == media_type
        && shared_octx->duplex_mode == duplex_mode && shared_octx->use_tts == use_tts
        && shared_octx->fc_mode == fc_mode) {
        reset_octx_for_session(shared_octx, init, output_dir);
        apply_o5_duplex_defaults(p, shared_octx, init);
        apply_session_config(shared_octx, init);
        rebuild_session_sampler(shared_octx, p);
        if (shared_octx->version == omni::OmniVersion::O5 && duplex_mode && init.ref_audio_b64.empty()) {
            shared_octx->ref_audio_path = o5_default_ref_audio_path();
        }
        LOG_INF("create_session_octx: reused shared octx, duplex=%d, fc=%d, output_dir=%s\n",
                duplex_mode, (int) fc_mode, output_dir.c_str());
        return shared_octx;
    }

    if (shared_octx) {
        omni_free(shared_octx);
        shared_octx = nullptr;
    }

    omni_context * octx = omni_init(&p, media_type, use_tts, p.tts_bin_dir, /*tts_gpu_layers*/99,
                                     /*token2wav_device*/"gpu:0", duplex_mode,
                                     model, ctx, output_dir,
                                     /*version_request*/ omni::OmniVersion::Auto,
                                     /*fc_mode*/ fc_mode);
    if (!octx) {
        LOG_ERR("create_session_octx: omni_init failed\n");
        return nullptr;
    }

    octx->async = true;
    octx->duplex_mode = duplex_mode;
    apply_o5_duplex_defaults(p, octx, init);
    apply_session_config(octx, init);
    rebuild_session_sampler(octx, p);
    if (octx->version == omni::OmniVersion::O5 && duplex_mode && init.ref_audio_b64.empty()) {
        octx->ref_audio_path = o5_default_ref_audio_path();
    }

    // Voice clone / system prompt
    if (duplex_mode && !init.system_prompt.empty()) {
        octx->omni_voice_clone_prompt = "<|im_start|>system\n" + init.system_prompt + "\n<|audio_start|>";
    } else if (!init.system_prompt.empty()) {
        octx->omni_assistant_prompt = init.system_prompt;
    }
    shared_octx = octx;

    LOG_INF("create_session_octx: session octx created, duplex=%d, fc=%d, output_dir=%s\n",
            duplex_mode, (int) fc_mode, output_dir.c_str());
    return octx;
}

// ============================================================================
// O5 FC helpers
// ============================================================================

// Outbound FC event queue. The FC event sink and the audio callback run on the
// LLM / T2W threads and only enqueue; a dedicated writer thread performs every
// send so a single WebSocket is never written from two threads.
struct FcOutboundQueue {
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<json> q;
    size_t bytes = 0;         // estimated bytes of queued events
    size_t max_bytes = 16 << 20;
    bool overflow = false;
    bool closed = false;

    explicit FcOutboundQueue(size_t max) : max_bytes(max) {}

    static size_t max_bytes_from_env() {
        size_t mb = 16;
        if (const char * env = std::getenv("OMNI_FC_SEND_QUEUE_MB")) {
            const long v = std::strtol(env, nullptr, 10);
            if (v > 0) {
                mb = (size_t) v;
            }
        }
        return mb << 20;
    }
};

static double fc_server_ts() {
    return std::chrono::duration<double>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

// Model threads (LLM protocol events, T2W audio) only enqueue. The queue is
// bounded by bytes: once it exceeds max_bytes the writer closes the session
// with send_queue_overflow. best_effort events (per-Unit metrics) are dropped
// once the queue is half full so they never crowd out audio and protocol events.
static void fc_enqueue(FcOutboundQueue & out, json ev, bool best_effort = false) {
    // enqueue_ts is when the event entered the queue; the writer adds send_ts
    // immediately before the actual WebSocket write. server_send_ts is kept for
    // compatibility and still means enqueue time.
    const double now = fc_server_ts();
    ev["enqueue_ts"] = now;
    ev["server_send_ts"] = now;
    const size_t ev_bytes = json_dump_utf8(ev).size();
    {
        std::lock_guard<std::mutex> lk(out.mtx);
        if (out.closed || out.overflow) {
            return;
        }
        if (best_effort && out.bytes + ev_bytes > out.max_bytes / 2) {
            return;
        }
        if (out.bytes + ev_bytes > out.max_bytes) {
            out.overflow = true;
        } else {
            out.q.push_back(std::move(ev));
            out.bytes += ev_bytes;
        }
    }
    out.cv.notify_all();
}

// Serializes every WebSocket write and close in one session. The terminal flag
// prevents queued audio/events from being written after session.closed.
// The socket pointer is detached when the handler returns so a cross-thread
// close (HTTP close, server shutdown) cannot touch a destroyed WebSocket.
struct WsSendState {
    httplib::ws::WebSocket * ws;
    std::mutex mtx;
    std::atomic<bool> terminated{false};
    std::string session_id; // set once allocated, guarded by mtx

    explicit WsSendState(httplib::ws::WebSocket & socket) : ws(&socket) {}

    void detach() {
        std::lock_guard<std::mutex> lk(mtx);
        ws = nullptr;
    }

    void set_session_id(const std::string & id) {
        std::lock_guard<std::mutex> lk(mtx);
        session_id = id;
    }

    bool send(const json & ev) {
        std::lock_guard<std::mutex> lk(mtx);
        if (terminated.load() || !ws || !ws->is_open()) {
            return false;
        }
        return ws->send(json_dump_utf8(ev));
    }

    void send_terminal(const json & ev) {
        std::lock_guard<std::mutex> lk(mtx);
        if (terminated.exchange(true)) {
            return;
        }
        if (ws && ws->is_open()) {
            ws->send(json_dump_utf8(ev));
        }
    }

    // true while the connection is still open and we have not sent session.closed:
    // a send failure with open() true means the write itself failed (peer not reading).
    bool is_open() {
        std::lock_guard<std::mutex> lk(mtx);
        return !terminated.load() && ws && ws->is_open();
    }

    void close(httplib::ws::CloseStatus status = httplib::ws::CloseStatus::Normal,
               const std::string & reason = "") {
        std::lock_guard<std::mutex> lk(mtx);
        if (ws) {
            ws->close(status, reason);
        }
    }

    // Emit session.closed (when a session exists and no terminal frame was sent
    // yet) and close the socket; used by shutdown and transport-close paths.
    void close_session(const std::string & reason, httplib::ws::CloseStatus status) {
        std::lock_guard<std::mutex> lk(mtx);
        if (!ws || !ws->is_open()) {
            return;
        }
        if (!terminated.exchange(true) && !session_id.empty()) {
            ws->send(json_dump_utf8(make_session_closed(session_id, reason)));
        }
        ws->close(status, reason);
    }
};

// Dedicated FC writer: continuously drains the queue so TTS/token2wav audio is
// sent as soon as it is produced instead of waiting for the next input frame.
// Holds shared_ptrs so declaration order of locals cannot dangle the queue.
//
// A client that stops reading is detected either by the queue overflowing or by
// a send failing while the connection is still open (socket write timeout); then
// on_stuck closes the session with send_queue_overflow.
struct FcOutboundWriter {
    std::shared_ptr<FcOutboundQueue> out;
    std::shared_ptr<WsSendState> sender;
    std::function<void()> on_stuck;
    std::atomic<bool> stopping{false};
    std::atomic<bool> running{true};
    std::thread thread;

    FcOutboundWriter(std::shared_ptr<FcOutboundQueue> queue, std::shared_ptr<WsSendState> send_state,
                     std::function<void()> stuck_cb = {})
        : out(std::move(queue)), sender(std::move(send_state)), on_stuck(std::move(stuck_cb)),
          thread([this] { run(); }) {}

    ~FcOutboundWriter() { stop(); }

    void stop() {
        stopping.store(true);
        {
            std::lock_guard<std::mutex> lk(out->mtx);
            out->closed = true;
        }
        running.store(false);
        out->cv.notify_all();
        if (thread.joinable()) {
            thread.join();
        }
    }

    void run() {
        bool stuck = false;
        while (running.load()) {
            std::deque<json> ready;
            bool overflow = false;
            {
                std::unique_lock<std::mutex> lk(out->mtx);
                out->cv.wait(lk, [&] {
                    return !out->q.empty() || !running.load() || out->closed || out->overflow;
                });
                if (!running.load() || out->closed) {
                    break;
                }
                if (out->overflow) {
                    overflow = true;
                } else {
                    ready.swap(out->q);
                    out->bytes = 0;
                }
            }
            if (overflow) {
                LOG_ERR("WS /backend: FC send queue over %zu bytes, closing session\n", out->max_bytes);
                stuck = true;
                break;
            }
            for (auto & ev : ready) {
                if (!running.load() || sender->terminated.load()) {
                    return;
                }
                ev["send_ts"] = fc_server_ts();
                if (!sender->send(ev)) {
                    // keep the session closing normally when the peer already went away
                    if (!stopping.load() && sender->is_open()) {
                        stuck = true;
                    }
                    break;
                }
            }
            if (stuck) {
                break;
            }
        }
        if (stuck && on_stuck) {
            on_stuck();
        }
    }
};

// Defer an FC Unit's metrics event until its T2W timing callback arrives so
// cost_tts_prep_ms / cost_tts_ms / cost_token2wav_ms can be filled in. Both
// the decode thread and the T2W thread write the same table; whichever arrives
// first stores its half, the second publishes the event.
struct FcMetricsState {
    explicit FcMetricsState(std::shared_ptr<FcOutboundQueue> out) : out(std::move(out)) {}
    std::shared_ptr<FcOutboundQueue> out;
    std::mutex mtx;
    struct Entry {
        bool scheduled = false;
        bool timing_ready = false;
        json event;
        double tts_prep_ms = -1.0;
        double tts_ms = -1.0;
        double token2wav_ms = -1.0;
    };
    std::map<int, Entry> units;

    void publish(int unit_index, json event) {
        std::vector<json> flush;
        json ready;
        {
            std::lock_guard<std::mutex> lk(mtx);
            Entry & e = units[unit_index];
            e.scheduled = true;
            e.event = std::move(event);
            if (e.timing_ready) {
                apply_timing(e);
                ready = std::move(e.event);
                units.erase(unit_index);
            }
            while (units.size() > 256) {
                auto it = units.begin();
                if (it->second.scheduled) {
                    flush.push_back(std::move(it->second.event));
                }
                units.erase(it);
            }
        }
        for (auto & ev : flush) {
            fc_enqueue(*out, std::move(ev), /*best_effort*/true);
        }
        if (!ready.is_null()) {
            fc_enqueue(*out, std::move(ready), /*best_effort*/true);
        }
    }

    void on_timing(int unit_index, double tts_prep_ms, double tts_ms, double token2wav_ms) {
        json ready;
        {
            std::lock_guard<std::mutex> lk(mtx);
            Entry & e = units[unit_index];
            e.timing_ready = true;
            e.tts_prep_ms = tts_prep_ms;
            e.tts_ms = tts_ms;
            e.token2wav_ms = token2wav_ms;
            if (e.scheduled) {
                apply_timing(e);
                ready = std::move(e.event);
                units.erase(unit_index);
            }
        }
        if (!ready.is_null()) {
            fc_enqueue(*out, std::move(ready), /*best_effort*/true);
        }
    }

    static void apply_timing(Entry & e) {
        if (e.tts_prep_ms >= 0.0) e.event["cost_tts_prep_ms"] = e.tts_prep_ms;
        if (e.tts_ms >= 0.0) e.event["cost_tts_ms"] = e.tts_ms;
        if (e.token2wav_ms >= 0.0) e.event["cost_token2wav_ms"] = e.token2wav_ms;
        json missing = json::array();
        for (const auto & item : e.event.items()) {
            if (item.key() != "missing" && item.value().is_null()) {
                missing.push_back(item.key());
            }
        }
        e.event["missing"] = std::move(missing);
    }
};

// session.init audio: {"source":"base64","format":"wav","data":"..."}.
// The bytes are a complete WAV container; write them verbatim and let the
// APM loader decode them.
static std::string fc_extract_wav_b64(const json & value) {
    if (value.is_object()) {
        for (const char * key : {"data", "base64", "audio_base64"}) {
            if (value.contains(key) && value.at(key).is_string()) {
                return value.at(key).get<std::string>();
            }
        }
    } else if (value.is_string()) {
        return value.get<std::string>();
    }
    return "";
}

static std::string fc_write_wav_file(const std::string & b64,
                                     const std::string & temp_dir, int counter) {
    if (b64.empty()) {
        return "";
    }
    const auto raw = b64_decode(b64);
    if (raw.empty()) {
        return "";
    }
    return TempMediaFiles::write_temp_file(
        temp_dir, "fc_system_audio_", "." + std::to_string(counter) + ".wav",
        raw.data(), raw.size());
}

static bool fc_build_system_segments(const ParsedSessionInit & init,
                                     const std::string & temp_dir, int & counter,
                                     std::vector<omni_context::FcSystemSegment> & out,
                                     std::string & error) {
    out.clear();
    error.clear();
    if (!init.system.is_object() || !init.system.contains("segments")) {
        return true;
    }
    const auto & segments = init.system.at("segments");
    if (!segments.is_array()) {
        error = "system.segments must be an array";
        return false;
    }
    for (const auto & segment : segments) {
        if (!segment.is_object() || !segment.contains("kind") ||
            !segment.at("kind").is_string()) {
            error = "system.segments[] must be objects with a string kind";
            return false;
        }
        const std::string kind = segment.at("kind").get<std::string>();
        omni_context::FcSystemSegment part;
        if (kind == "text") {
            part.audio = false;
            if (segment.contains("text") && segment.at("text").is_string()) {
                part.text = segment.at("text").get<std::string>();
            }
            out.push_back(std::move(part));
            continue;
        }
        if (kind == "audio") {
            part.audio = true;
            const std::string b64 = segment.contains("audio")
                ? fc_extract_wav_b64(segment.at("audio"))
                : "";
            part.audio_path = fc_write_wav_file(b64, temp_dir, counter++);
            if (part.audio_path.empty()) {
                error = "system audio segment: failed to decode the WAV payload";
                return false;
            }
            out.push_back(std::move(part));
            continue;
        }
        error = "unsupported system segment kind: " + kind;
        return false;
    }
    return true;
}

static std::string fc_tools_json(const ParsedSessionInit & init) {
    if (!init.system.is_object() || !init.system.contains("tools")) {
        return "";
    }
    const auto & tools = init.system.at("tools");
    if (!tools.is_array() || tools.empty()) {
        return "";
    }
    return json_dump_utf8(tools);
}

// One FC output event -> zero or more API events.
static void fc_translate_event(const std::string & session_id,
                               const omni::fc::FcOutputEvent & ev,
                               FcOutboundQueue & out) {
    (void) session_id;
    using Type = omni::fc::FcOutputEventType;

    switch (ev.type) {
        case Type::UnitStarted: {
            json tool_events = json::array();
            for (const auto & item : ev.tool_events) {
                json t;
                t["type"] = item.type;
                t["tool_call_id"] = item.tool_call_id;
                tool_events.push_back(std::move(t));
            }
            json standalone = json::array();
            for (const auto & id : ev.standalone_event_ids) {
                json s;
                if (!id.empty()) {
                    s["event_id"] = id;
                }
                standalone.push_back(std::move(s));
            }
            json j;
            j["type"] = "response.unit.started";
            j["input_id"] = ev.input_id;
            j["unit_index"] = ev.unit_index;
            j["tool_events"] = std::move(tool_events);
            j["standalone_events"] = std::move(standalone);
            fc_enqueue(out, std::move(j));
            return;
        }
        case Type::SpokenEnd: {
            if (!ev.full_text.empty() && ev.reason != "listen") {
                json step;
                step["kind"] = "text";
                step["text"] = ev.full_text;
                json j;
                j["type"] = "response.spoken.delta";
                j["unit_index"] = ev.unit_index;
                j["steps"] = json::array({std::move(step)});
                fc_enqueue(out, std::move(j));
            }
            json j;
            j["type"] = "response.spoken.end";
            j["unit_index"] = ev.unit_index;
            j["reason"] = ev.reason;
            if (ev.reason == "turn_eos") {
                j["full_text"] = ev.full_text;
            }
            fc_enqueue(out, std::move(j));
            return;
        }
        case Type::ThinkBegin: {
            json j;
            j["type"] = "response.think.begin";
            j["unit_index"] = ev.unit_index;
            fc_enqueue(out, std::move(j));
            return;
        }
        case Type::ThinkDelta: {
            json step;
            step["kind"] = "text";
            step["text"] = ev.text;
            json j;
            j["type"] = "response.think.delta";
            j["unit_index"] = ev.unit_index;
            j["steps"] = json::array({std::move(step)});
            fc_enqueue(out, std::move(j));
            return;
        }
        case Type::ThinkEnd: {
            json j;
            j["type"] = "response.think.end";
            j["unit_index"] = ev.unit_index;
            j["full_text"] = ev.full_text;
            fc_enqueue(out, std::move(j));
            return;
        }
        case Type::ToolCallBegin: {
            json j;
            j["type"] = "response.tool_call.begin";
            j["tool_call_id"] = ev.tool_call_id;
            j["unit_index"] = ev.unit_index;
            fc_enqueue(out, std::move(j));
            return;
        }
        case Type::ToolCallDelta: {
            json step;
            step["kind"] = "text";
            step["text"] = ev.text;
            json j;
            j["type"] = "response.tool_call.delta";
            j["tool_call_id"] = ev.tool_call_id;
            j["unit_index"] = ev.unit_index;
            j["steps"] = json::array({std::move(step)});
            fc_enqueue(out, std::move(j));
            return;
        }
        case Type::ToolCallDone: {
            json j;
            j["type"] = "response.tool_call.done";
            j["tool_call_id"] = ev.tool_call_id;
            j["unit_index"] = ev.unit_index;
            j["full_text"] = ev.text;
            if (!ev.error.empty()) {
                j["error"] = ev.error;
            } else {
                json call;
                call["name"] = ev.name;
                if (!ev.arguments_json.empty()) {
                    json args = json::parse(ev.arguments_json, nullptr, false);
                    call["arguments"] = args.is_discarded() ? json(ev.arguments_json) : args;
                } else {
                    call["arguments"] = json::object();
                }
                j["call"] = std::move(call);
            }
            fc_enqueue(out, std::move(j));
            return;
        }
        case Type::NonSpokenEnd: {
            json j;
            j["type"] = "response.non_spoken.end";
            j["unit_index"] = ev.unit_index;
            j["reason"] = ev.reason;
            fc_enqueue(out, std::move(j));
            return;
        }
        case Type::UnitCommitted: {
            json resume;
            resume["status"] = "unavailable";
            resume["reason"] = "unsupported";
            json j;
            j["type"] = "response.unit.committed";
            j["unit_index"] = ev.unit_index;
            j["resume"] = std::move(resume);
            fc_enqueue(out, std::move(j));
            return;
        }
        case Type::Warning: {
            json j;
            j["type"] = "response.warning";
            j["unit_index"] = ev.unit_index;
            if (!ev.name.empty()) {
                j["code"] = ev.name;
            }
            j["message"] = ev.text;
            fc_enqueue(out, std::move(j));
            return;
        }
    }
}

static json fc_make_audio_delta(int unit_index, const std::string & audio_b64, int sample_rate) {
    json j;
    j["type"] = "response.spoken.delta";
    j["unit_index"] = unit_index;
    j["audio"] = audio_b64;
    j["sample_rate"] = sample_rate;
    return j;
}

// FC upstream event names: tool results and standalone events are queued for
// the next Unit; both the direct top-level form and the worker-wrapped form
// dispatch through this predicate.
static bool fc_is_upstream_event(const std::string & type) {
    return type == "tool_result" || type == "tool_result.delta" ||
           type == "tool_result.done" || type == "standalone_event";
}

// worker.py / py_backend forwards FC upstream events as input.append with
// input.type = one of the names above. Rewrite that shape to the top-level
// form the dispatch expects. Only fc_duplex sessions may call this; the legacy
// O45 input.append path must stay untouched.
static void fc_normalize_upstream_message(json & msg, std::string & msg_type) {
    // Direct v5 clients may send top-level "input.tool_result.*" /
    // "input.standalone_event"; worker-wrapped input.append may carry the
    // same "input." prefix in input.type.
    constexpr const char * kInputPrefix = "input.";
    constexpr size_t kInputPrefixLen = 6;
    if (msg_type.rfind(kInputPrefix, 0) == 0 && msg_type != "input.append") {
        const std::string bare = msg_type.substr(kInputPrefixLen);
        if (fc_is_upstream_event(bare)) {
            msg_type = bare;
            msg["type"] = bare;
            if ((!msg.contains("payload") || !msg.at("payload").is_object()) &&
                msg.contains("input") && msg.at("input").is_object()) {
                msg["payload"] = msg.at("input");
            }
            return;
        }
    }
    if (msg_type != "input.append" || !msg.contains("input") ||
        !msg.at("input").is_object()) {
        return;
    }
    const json & in = msg.at("input");
    if (!in.contains("type") || !in.at("type").is_string()) {
        return;
    }
    std::string inner = in.at("type").get<std::string>();
    if (inner.rfind(kInputPrefix, 0) == 0) {
        const std::string bare = inner.substr(kInputPrefixLen);
        if (fc_is_upstream_event(bare)) {
            inner = bare;
        }
    }
    if (!fc_is_upstream_event(inner)) {
        return;
    }
    msg_type = inner;
    json normalized;
    normalized["type"] = inner;
    normalized["payload"] = in;
    msg = std::move(normalized);
}

// Connection registration scope guard: unregister and detach the socket
// whenever the handler returns, from any path.
struct WsConnectionGuard {
    SessionManager & mgr;
    std::shared_ptr<WsSendState> send_state;
    size_t id;

    ~WsConnectionGuard() {
        mgr.unregister_connection(id);
        send_state->detach();
    }
};

// ============================================================================
// Main WS handler
// ============================================================================

void handle_ws_backend(httplib::ws::WebSocket & ws,
                        SessionManager & session_mgr,
                        common_params & params_base,
                        llama_model * model,
                        llama_context * ctx,
                        omni_context *& shared_octx,
                        std::mutex & octx_mutex,
                        const std::string & temp_root) {
    const std::string temp_dir = temp_root.empty()
        ? (fs::temp_directory_path() / "omni_ws").string()
        : temp_root;
    fs::create_directories(temp_dir);
    int msg_counter = 0;
    int trace_seq = 0; // per-frame timing row number, starts at 1
    const auto t_conn_start = std::chrono::steady_clock::now();
    std::vector<std::string> retained_media_files;

    // All writes go through one serialized sender. The FC writer keeps a
    // shared_ptr to it so late audio can be sent without racing the handler.
    auto send_state = std::make_shared<WsSendState>(ws);
    std::shared_ptr<FcOutboundWriter> fc_writer;

    // Register as soon as the connection opens (no session yet) so shutdown can
    // wake a handler blocked waiting for session.init.
    WsConnectionGuard conn_guard{
        session_mgr, send_state,
        session_mgr.register_connection([send_state]() {
            send_state->close_session("server_shutdown", httplib::ws::CloseStatus::GoingAway);
        })
    };

    // Helper: send a JSON event over WS
    auto send_event = [&](const json & ev) -> bool {
        return send_state->send(ev);
    };

    // Only the handler releases the session slot, after its workers have stopped.
    bool activated = false;
    auto release_session = [&](const std::string & id) {
        if (!activated) {
            session_mgr.close(id);
            return;
        }
        std::lock_guard<std::mutex> lock(octx_mutex);
        OmniSession * session = session_mgr.get(id);
        if (session && session->octx) {
            omni_abort_audio(session->octx);
            {
                std::lock_guard<std::mutex> lk(session->octx->text_mtx);
                session->octx->text_queue.clear();
                session->octx->text_done_flag = true;
            }
            session->octx->text_cv.notify_all();
            omni_prepare_for_reuse(session->octx);
        }
        session_mgr.close(id);
    };

    // Helper: fail-fast — stop the writer, send session.closed, close WS
    auto fail_fast = [&](const std::string & session_id, const std::string & reason,
                         const json & diagnostic = json()) {
        if (fc_writer) {
            fc_writer->stop();
        }
        if (!session_id.empty()) {
            send_state->send_terminal(diagnostic.is_null()
                ? make_session_closed(session_id, reason)
                : make_session_closed_with_diagnostic(session_id, reason, diagnostic));
        }
        release_session(session_id);
        for (const auto & path : retained_media_files) {
            fs::remove(path);
        }
        retained_media_files.clear();
        send_state->close();
    };

    // ================================================================
    // Step 1: Read first message — must be session.init
    // ================================================================
    std::string raw_first;
    auto read_result = ws.read(raw_first);
    if (read_result != httplib::ws::ReadResult::Text) {
        LOG_WRN("WS /backend: failed to read init message\n");
        return; // no session yet, just return
    }

    json first_msg;
    try {
        first_msg = json::parse(raw_first);
    } catch (...) {
        LOG_ERR("WS /backend: invalid JSON in init message\n");
        send_state->send_terminal(make_session_closed("", "invalid_json", "invalid JSON in session.init"));
        ws.close();
        return;
    }

    auto parsed_init = parse_session_init(first_msg);
    if (!parsed_init.ok) {
        LOG_ERR("WS /backend: session.init parse failed: %s\n", parsed_init.error.c_str());
        send_state->send_terminal(make_session_closed("", "invalid_init", parsed_init.error));
        ws.close();
        return;
    }

    // ================================================================
    // Step 2: Allocate & activate session, create omni_context
    // ================================================================
    std::string session_id = session_mgr.allocate();
    if (session_id.empty()) {
        // Already an active session
        LOG_ERR("WS /backend: session.init rejected — active session exists\n");
        send_state->send_terminal(make_session_closed("", "session_limit_reached",
                                                      "server session limit reached"));
        ws.close();
        return;
    }

    // ---- O5 FC init validation: fail fast, never silently degrade. ----
    // protocol_version is not checked: this backend implements one protocol
    // surface only, so there is no other revision to handle or reject.
    if (parsed_init.fc_duplex) {
        if (parsed_init.mode != "full_duplex") {
            fail_fast(session_id, "fc_requires_full_duplex");
            return;
        }
        if (!parsed_init.input_mode.empty() &&
            parsed_init.input_mode != "audio" && parsed_init.input_mode != "omni") {
            fail_fast(session_id, "input_mode_error");
            return;
        }
        if (parsed_init.max_spoken_tokens <= 0) {
            fail_fast(session_id, "invalid_max_spoken_tokens");
            return;
        }
    }

    const int session_max_slice = session_max_slice_nums(parsed_init);
    send_state->set_session_id(session_id);
    // Shared handle for liveness heartbeats (callbacks may outlive the handler).
    std::shared_ptr<OmniSession> sess_state = session_mgr.get_shared(session_id);
    auto stamp_progress = [sess_state]() {
        if (sess_state) {
            sess_state->last_progress_ns.store(now_ns(), std::memory_order_relaxed);
        }
    };
    auto stamp_input = [sess_state]() {
        if (sess_state) {
            sess_state->last_input_ns.store(now_ns(), std::memory_order_relaxed);
        }
    };
    std::string session_output_dir = (fs::path(temp_dir) / session_id).string();
    const std::string metrics_csv = (fs::path(session_output_dir) / "metrics.csv").string();
    fs::create_directories(session_output_dir);

    omni_context * octx = nullptr;
    {
        std::lock_guard<std::mutex> lock(octx_mutex);
        octx = create_session_octx(params_base, parsed_init, model, ctx, shared_octx, session_output_dir);
    }
    if (!octx) {
        fail_fast(session_id, "omni_init_failed");
        return;
    }

    // config.keep_output=true: on close copy the session directory to
    // <save_root>/<session_id> (save_root defaults to ./save; config.save_dir
    // overrides it), then delete the temp directory only if the copy succeeded.
    std::string save_dir;
    const bool is_o5 = octx->version == omni::OmniVersion::O5;
    const bool save_allowed = !is_o5 || o5_allow_session_save();
    if (!save_allowed && parsed_init.config.is_object() &&
        (parsed_init.config.contains("keep_output") || parsed_init.config.contains("save_dir"))) {
        LOG_WRN("WS /backend: session %s: config.keep_output / config.save_dir ignored "
                "(disabled for O5; set OMNI_O5_ALLOW_SAVE_DIR=1 to enable)\n", session_id.c_str());
    }
    if (save_allowed && parsed_init.config.is_object() &&
        parsed_init.config.contains("keep_output") &&
        parsed_init.config.at("keep_output").is_boolean() &&
        parsed_init.config.at("keep_output").get<bool>()) {
        std::string save_root = "./save";
        if (parsed_init.config.contains("save_dir") && parsed_init.config.at("save_dir").is_string()) {
            std::string custom_root = parsed_init.config.at("save_dir").get<std::string>();
            if (!custom_root.empty()) {
                save_root = std::move(custom_root);
            }
        }
        save_dir = (fs::path(save_root) / session_id).string();
    }
    session_mgr.set_output_cleanup(session_id, [session_output_dir, save_dir]() {
        if (!save_dir.empty() && !save_session_output(session_output_dir, save_dir)) {
            return;
        }
        remove_session_output_dir(session_output_dir);
    });

    // Full-duplex requires index=0 prefill before the first frame. This
    // initializes the system prompt and starts the duplex encoder/LLM pipeline.
    double init_prefill_ms = 0.0;
    const auto t_voice_prefill = std::chrono::steady_clock::now();
    if (parsed_init.mode == "full_duplex" || !parsed_init.ref_audio_b64.empty()) {
        // FC system content (ordered text/audio segments + tools) must be in
        // place before the index=0 prefill; it is encoded there.
        if (parsed_init.fc_duplex) {
            std::vector<omni_context::FcSystemSegment> segments;
            std::string fc_error;
            int counter = msg_counter;
            if (!fc_build_system_segments(parsed_init, temp_dir, counter, segments, fc_error)) {
                LOG_ERR("WS /backend: FC system content invalid: %s\n", fc_error.c_str());
                fail_fast(session_id, "system_content_error");
                return;
            }
            msg_counter = counter;
            for (const auto & segment : segments) {
                if (segment.audio && !segment.audio_path.empty()) {
                    retained_media_files.push_back(segment.audio_path);
                }
            }
            if (!parsed_init.tts_prompt_audio_b64.empty()) {
                LOG_WRN("WS /backend: tts_prompt_audio is accepted but the native O5 "
                        "Token2Wav uses the deployment prompt cache; audio timbre follows "
                        "the server-side reference\n");
            }
            if (parsed_init.config.is_object() &&
                parsed_init.config.contains("tts_pad_protocol") &&
                parsed_init.config.at("tts_pad_protocol") == "legacy") {
                LOG_WRN("WS /backend: FC implements the revised tts_pad protocol "
                        "(<|speak|> <|tts_pad|> <|spoken_slot_eos|>); the legacy tts_pad "
                        "checkpoint protocol is not supported\n");
            }
            std::lock_guard<std::mutex> lock(octx_mutex);
            if (parsed_init.generate_audio && !octx->use_tts) {
                LOG_ERR("WS /backend: generate_audio=true but this session has no TTS model\n");
                fail_fast(session_id, "tts_unavailable");
                return;
            }
            octx->fc_budget.non_spoken_listening = parsed_init.non_spoken_budgets_listening.empty()
                ? std::vector<int>{omni::fc::FcBudgetSchedule::kDefaultListening}
                : parsed_init.non_spoken_budgets_listening;
            octx->fc_budget.non_spoken_speaking = parsed_init.non_spoken_budgets_speaking.empty()
                ? std::vector<int>{omni::fc::FcBudgetSchedule::kDefaultSpeaking}
                : parsed_init.non_spoken_budgets_speaking;
            if (!omni_fc_setup_session(octx, fc_tools_json(parsed_init), segments,
                                       parsed_init.generate_audio,
                                       parsed_init.fc_constrained,
                                       parsed_init.fc_greedy, fc_error)) {
                LOG_ERR("WS /backend: omni_fc_setup_session failed: %s\n", fc_error.c_str());
                fail_fast(session_id, "fc_session_setup_failed");
                return;
            }
            octx->max_new_speak_tokens_per_chunk = parsed_init.max_spoken_tokens;
            // The Python FC runtime has no force-listen window.
            octx->force_listen_count = 0;
            octx->force_listen_used = 0;
        }

        std::string voice_wav;
        if (!parsed_init.ref_audio_b64.empty()) {
            voice_wav = TempMediaFiles::write_audio_wav(parsed_init.ref_audio_b64, temp_dir, msg_counter++);
        }
        if (!parsed_init.ref_audio_b64.empty() && voice_wav.empty()) {
            fail_fast(session_id, "voice_audio_decode_failed");
            return;
        }
        std::lock_guard<std::mutex> lock(octx_mutex);
        if (!stream_prefill(octx, voice_wav, /*img*/"", /*index*/0)) {
            LOG_ERR("WS /backend: voice prefill failed\n");
            if (!voice_wav.empty()) fs::remove(voice_wav);
            omni_abort_audio(octx);
            omni_prepare_for_reuse(octx);
            fail_fast(session_id, "voice_prefill_failed");
            return;
        }
        if (!voice_wav.empty()) fs::remove(voice_wav);
        if (octx->llm_thread_info) {
            octx->llm_thread_info->start = std::chrono::steady_clock::now();
        }
    }
    init_prefill_ms = elapsed_ms(t_voice_prefill);

    // Activate session
    {
        std::lock_guard<std::mutex> lock(octx_mutex);
        if (!session_mgr.activate(session_id, octx, /*owns_octx*/false)) {
            LOG_ERR("WS /backend: session activate failed for %s\n", session_id.c_str());
            omni_abort_audio(octx);
            omni_prepare_for_reuse(octx);
            fail_fast(session_id, "activate_failed");
            return;
        }
        activated = true;
        session_mgr.set_close_callback(session_id, [send_state, session_id]() {
            // Preserve protocol ordering: emit session.closed before the
            // transport close wakes a blocked ws.read(). The terminal flag
            // prevents any queued FC audio from being written after it.
            send_state->send_terminal(make_session_closed(session_id, "client_closed"));
            send_state->close(httplib::ws::CloseStatus::Normal, "client_closed");
        });
    }

    // Send session.created
    {
        json created = make_session_created(session_id, parsed_init.mode,
                                            make_runtime_metrics(octx));
        if (parsed_init.fc_duplex) {
            // protocol_version and the model generation are separate axes; the
            // latter is resolved from the GGUF.
            // Mirror the Python backend's model.model_family so clients do not
            // have to infer O45/O5 from the protocol version.
            const char * model_family =
                octx->version == omni::OmniVersion::O5 ? "o5" :
                octx->version == omni::OmniVersion::O45 ? "o45" : "unknown";
            created["model_family"] = model_family;

            json cfg;
            cfg["model_family"] = model_family;
            cfg["input_mode"] = parsed_init.input_mode.empty() ? "audio" : parsed_init.input_mode;
            cfg["decoding_policy"] = parsed_init.fc_constrained
                ? "constrained_decoding" : "raise_protocol_error";
            cfg["decode_mode"] = parsed_init.fc_greedy ? "greedy" : "sampling";
            cfg["tts_pad_protocol"] = "revised";
            cfg["max_spoken_tokens"] = parsed_init.max_spoken_tokens;
            cfg["generate_audio"] = parsed_init.generate_audio;
            json policy;
            policy["unit_sec"] = 1.0;
            policy["non_spoken_budgets_while_listening"] = octx->fc_budget.non_spoken_listening;
            policy["non_spoken_budgets_while_speaking"] = octx->fc_budget.non_spoken_speaking;
            cfg["unit_policy"] = std::move(policy);
            created["session_config"] = std::move(cfg);
        }
        send_event(created);
    }
    append_frame_metrics(metrics_csv, 0, "init",
                         make_runtime_metrics(octx, init_prefill_ms, 0.0,
                                              elapsed_ms(t_conn_start)));

    LOG_INF("WS /backend: session %s activated, mode=%s, fc=%d\n",
            session_id.c_str(), parsed_init.mode.c_str(), (int) parsed_init.fc_duplex);

    // ================================================================
    // Setup audio output callback — sends audio_delta events via WS
    // ================================================================
    struct AudioCbState {
        std::string session_id;
        std::string response_id; // updated per-turn
        httplib::ws::WebSocket * ws = nullptr;
        std::shared_ptr<WsSendState> sender;
        omni_context * octx = nullptr;
        std::mutex mtx;
        std::chrono::steady_clock::time_point response_start = std::chrono::steady_clock::now();
        // Non-streaming turn-based + TTS: accumulate PCM here and emit it as
        // response.done.audio (full_audio_b64) instead of streaming deltas.
        bool accumulate = false;
        std::vector<float> accum;
        bool emitted_audio = false;
        // O5 duplex: tag audio deltas with the unit that produced them, mapped
        // back to that frame's input_id / response_id.
        bool echo_unit_ref = false;
        std::map<int, std::pair<std::string, std::string>> units;
    };
    auto audio_state = std::make_shared<AudioCbState>();
    audio_state->session_id = session_id;
    audio_state->ws = &ws;
    audio_state->sender = send_state;
    audio_state->octx = octx;
    audio_state->echo_unit_ref = octx->version == omni::OmniVersion::O5 &&
                                 parsed_init.mode == "full_duplex" && !parsed_init.fc_duplex;

    octx->audio_output_cb = [audio_state, sess_state](const float * samples, int n_samples, int /*sample_rate*/, bool /*is_final*/) {
        if (sess_state) {
            sess_state->last_progress_ns.store(now_ns(), std::memory_order_relaxed);
        }
        {
            // Non-streaming: buffer the PCM so it can be returned in
            // response.done.audio rather than emitted as audio deltas.
            std::lock_guard<std::mutex> lk(audio_state->mtx);
            if (audio_state->accumulate) {
                if (samples && n_samples > 0) {
                    audio_state->accum.insert(audio_state->accum.end(),
                                              samples, samples + n_samples);
                }
                return;
            }
        }
        if (audio_state->ws && audio_state->ws->is_open()) {
            std::string response_id;
            std::string input_id;
            int unit_index = -1;
            std::chrono::steady_clock::time_point response_start;
            {
                std::lock_guard<std::mutex> lk(audio_state->mtx);
                response_id = audio_state->response_id;
                response_start = audio_state->response_start;
                audio_state->emitted_audio = true;
                if (audio_state->echo_unit_ref) {
                    // The T2W thread stores the producing unit right before
                    // calling this callback (same thread, synchronous).
                    unit_index = audio_state->octx->audio_output_unit_index.load();
                    auto it = audio_state->units.find(unit_index);
                    if (it != audio_state->units.end()) {
                        input_id = it->second.first;
                        response_id = it->second.second;
                    }
                }
            }
            std::string b64 = float32_pcm_to_b64(samples, n_samples);
            ProtocolMetrics metrics = make_runtime_metrics(
                audio_state->octx, 0.0, 0.0, elapsed_ms(response_start));
            json ev = make_audio_delta(audio_state->session_id, response_id, b64, metrics);
            if (audio_state->echo_unit_ref) {
                add_unit_ref(ev, input_id, unit_index);
            }
            if (audio_state->sender) {
                audio_state->sender->send(ev);
            }
        }
    };

    // FC: all output (events + audio) goes through one queue drained by a
    // dedicated writer thread; the FC sink and T2W callback only enqueue.
    auto fc_out = std::make_shared<FcOutboundQueue>(FcOutboundQueue::max_bytes_from_env());
    std::shared_ptr<FcMetricsState> fc_metrics;
    if (parsed_init.fc_duplex) {
        // Liveness heartbeat: the model's own threads (LLM / T2W) emit through
        // the FC event sink; this is the only progress signal during a long Unit.
        octx->fc_event_cb = [fc_out, sess_state](const omni::fc::FcOutputEvent & ev) {
            if (sess_state) {
                sess_state->last_progress_ns.store(now_ns(), std::memory_order_relaxed);
            }
            fc_translate_event("", ev, *fc_out);
        };
        octx->audio_output_cb = [fc_out, octx, sess_state](const float * samples, int n_samples,
                                                           int sample_rate, bool /*is_final*/) {
            if (samples == nullptr || n_samples <= 0) {
                return;
            }
            if (sess_state) {
                sess_state->last_progress_ns.store(now_ns(), std::memory_order_relaxed);
            }
            const std::string b64 = float32_pcm_to_b64(samples, n_samples);
            fc_enqueue(*fc_out, fc_make_audio_delta(octx->audio_output_unit_index.load(),
                                                    b64, sample_rate));
        };
        if (parsed_init.use_tts && parsed_init.generate_audio && octx->token2wav_initialized) {
            fc_metrics = std::make_shared<FcMetricsState>(fc_out);
            octx->unit_timing_cb = [fc_metrics](int unit_index, double tts_prep_ms,
                                                double tts_ms, double token2wav_ms) {
                fc_metrics->on_timing(unit_index, tts_prep_ms, tts_ms, token2wav_ms);
            };
        }
        // Continuous writer: sends late T2W audio immediately instead of
        // waiting for the next input frame. on_stuck closes the session when the
        // client stops reading (queue overflow or send timeout).
        fc_writer = std::make_shared<FcOutboundWriter>(fc_out, send_state,
            [send_state, session_id]() {
                send_state->send_terminal(make_session_closed(session_id, "send_queue_overflow"));
                send_state->close(httplib::ws::CloseStatus::Normal, "send_queue_overflow");
            });
    }

    // ================================================================
    // Step 3: Read loop — process input.append messages
    // ================================================================
    std::string raw;
    std::string close_reason = "client_disconnected";
    int response_seq = 0;
    int duplex_unit_seq = 0; // committed duplex frames, i.e. the next frame's unit_index
    std::map<std::string, std::string> fc_tool_deltas;  // tool_call_id -> accumulated deltas

    while (true) {
        read_result = ws.read(raw);
        if (read_result != httplib::ws::ReadResult::Text) {
            break; // WS closed or error
        }

        json msg;
        try {
            msg = json::parse(raw);
        } catch (...) {
            fail_fast(session_id, "invalid_json");
            return;
        }

        // Validate message type
        std::string msg_type;
        if (msg.contains("type") && msg.at("type").is_string()) {
            msg_type = msg.at("type").get<std::string>();
        }

        if (msg_type == "session.close") {
            LOG_INF("WS /backend: session %s received session.close\n", session_id.c_str());
            close_reason = "client_closed";
            break;
        }

        // FC upstream events may arrive wrapped by worker.py; normalize them
        // before the generic dispatch. Non-FC sessions never enter this path.
        if (parsed_init.fc_duplex) {
            fc_normalize_upstream_message(msg, msg_type);
        }

        // FC upstream: tool results and standalone events enter the pending
        // input_event queue and are written in the next Unit's prefill.
        if (fc_is_upstream_event(msg_type)) {
            if (!parsed_init.fc_duplex) {
                fail_fast(session_id, "unexpected_message_type");
                return;
            }
            const json payload = (msg.contains("payload") && msg.at("payload").is_object())
                ? msg.at("payload") : msg;
            auto payload_str = [&payload](const char * key) -> std::string {
                if (!payload.contains(key)) {
                    return "";
                }
                const json & value = payload.at(key);
                if (value.is_string()) {
                    return value.get<std::string>();
                }
                if (value.is_null()) {
                    return "";
                }
                return json_dump_utf8(value);
            };

            const std::string call_id = payload_str("tool_call_id");
            std::string error;
            if (msg_type == "standalone_event") {
                omni_fc_queue_standalone_event(octx, payload_str("content"),
                                               payload_str("event_id"));
            } else if (msg_type == "tool_result") {
                if (!omni_fc_queue_tool_result(octx, call_id, payload_str("content"), error)) {
                    LOG_ERR("WS /backend: tool_result rejected: %s\n", error.c_str());
                    fail_fast(session_id, "tool_result_error");
                    return;
                }
            } else if (msg_type == "tool_result.delta") {
                if (call_id.empty() || !payload.contains("delta")) {
                    fail_fast(session_id, "tool_result_error");
                    return;
                }
                fc_tool_deltas[call_id] += payload_str("delta");
            } else {  // tool_result.done
                const auto it = fc_tool_deltas.find(call_id);
                if (it == fc_tool_deltas.end()) {
                    LOG_ERR("WS /backend: tool_result.done without delta for '%s'\n",
                            call_id.c_str());
                    fail_fast(session_id, "tool_result_error");
                    return;
                }
                const std::string content = it->second;
                fc_tool_deltas.erase(it);
                if (!omni_fc_queue_tool_result(octx, call_id, content, error)) {
                    LOG_ERR("WS /backend: tool_result rejected: %s\n", error.c_str());
                    fail_fast(session_id, "tool_result_error");
                    return;
                }
            }
            continue;
        }

        if (msg_type != "input.append") {
            // Unknown or invalid type after init → fail-fast
            LOG_ERR("WS /backend: unexpected message type '%s' from session %s\n",
                    msg_type.c_str(), session_id.c_str());
            fail_fast(session_id, "unexpected_message_type");
            return;
        }

        auto parsed_input = parse_input_append(msg);
        if (!parsed_input.ok) {
            fail_fast(session_id, "invalid_input");
            return;
        }

        const auto t_request_start = std::chrono::steady_clock::now();
        response_seq++;
        std::string response_id = session_id + "_resp_" + std::to_string(response_seq);
        {
            std::lock_guard<std::mutex> lk(audio_state->mtx);
            audio_state->response_id = response_id; // update for audio callback
            audio_state->response_start = t_request_start;
            audio_state->emitted_audio = false;
        }

        // ================================================================
        // O5 FC unit processing
        // ================================================================
        if (parsed_init.fc_duplex) {
            if (!parsed_input.messages.is_null()) {
                fail_fast(session_id, "mode_mismatch");
                return;
            }
            if (parsed_input.audio_b64.empty()) {
                fail_fast(session_id, "missing_audio");
                return;
            }
            const std::string input_mode = parsed_init.input_mode.empty()
                ? "audio" : parsed_init.input_mode;
            const size_t n_frames = parsed_input.video_frames_b64.size();
            if (input_mode == "audio" && n_frames != 0) {
                LOG_ERR("WS /backend: audio mode does not accept video frames (%zu)\n", n_frames);
                fail_fast(session_id, "input_mode_error");
                return;
            }
            if (input_mode == "omni" && n_frames != 1) {
                LOG_ERR("WS /backend: omni mode requires exactly 1 video frame, got %zu\n", n_frames);
                fail_fast(session_id, "input_mode_error");
                return;
            }

            stamp_input(); // frame queued: /live can tell idle from stalled
            const int input_index = ++msg_counter;
            std::string audio_path = TempMediaFiles::write_audio_wav(
                parsed_input.audio_b64, temp_dir, input_index);
            if (audio_path.empty()) {
                fail_fast(session_id, "audio_decode_failed");
                return;
            }
            std::string image_path;
            if (n_frames == 1) {
                image_path = TempMediaFiles::write_image_jpeg(
                    parsed_input.video_frames_b64[0], temp_dir, input_index);
                if (image_path.empty()) {
                    fs::remove(audio_path);
                    fail_fast(session_id, "video_decode_failed");
                    return;
                }
            }
            retained_media_files.push_back(audio_path);
            if (!image_path.empty()) {
                retained_media_files.push_back(image_path);
            }

            const std::string input_id = parsed_input.input_id.empty()
                ? ("unit_" + std::to_string(response_seq)) : parsed_input.input_id;

            omni_fc_set_input_id(octx, input_id);

            const auto t_prefill_start = std::chrono::steady_clock::now();
            const double queue_wait_ms = elapsed_ms(t_request_start, t_prefill_start);
            {
                std::lock_guard<std::mutex> lock(octx_mutex);
                int max_slice = parsed_input.max_slice_nums;
                if (max_slice < 1 && session_max_slice >= 1) {
                    max_slice = session_max_slice;
                }
                if (!stream_prefill(octx, audio_path, image_path, input_index, max_slice)) {
                    close_reason = "prefill_failed";
                    goto cleanup;
                }
            }
            const auto t_prefill_end = std::chrono::steady_clock::now();
            const double prefill_ms = elapsed_ms(t_prefill_start, t_prefill_end);
            stamp_progress(); // prefill finished
            const int fc_unit_index = octx->fc_unit_index;

            // The dedicated FC writer streams events while this handler waits for
            // both segments. Only a successful non-spoken decode commits the unit.
            const std::string debug_dir = session_output_dir;
            const auto t_generate_start = std::chrono::steady_clock::now();
            const bool unit_ok = stream_decode(octx, debug_dir, -1) &&
                                 omni_fc_protocol_error(octx).empty() &&
                                 stream_decode_non_spoken(octx, debug_dir, -1);
            stamp_progress(); // frame-level fallback heartbeat
            const double generate_ms = elapsed_ms(t_generate_start);
            if (!omni_fc_protocol_error(octx).empty()) {
                LOG_ERR("WS /backend: FC protocol error: %s\n",
                        omni_fc_protocol_error(octx).c_str());
                const std::string reason = omni_fc_protocol_error_is_model(octx)
                    ? "model_protocol_error" : "backend_error";
                json diagnostic;
                diagnostic["violation"] = omni_fc_protocol_error_code(octx).empty()
                    ? std::string("protocol_error") : omni_fc_protocol_error_code(octx);
                diagnostic["detail"] = omni_fc_protocol_error_detail(octx);
                json context;
                context["unit_index"] = omni_fc_protocol_error_unit(octx);
                context["state"] = omni_fc_protocol_error_state(octx);
                diagnostic["context"] = std::move(context);
                fail_fast(session_id, reason, diagnostic);
                return;
            }
            if (const char * llm_fail = omni_llm_fail_reason(octx)) {
                LOG_ERR("WS /backend: O5 LLM failed in session %s: %s\n",
                        session_id.c_str(), llm_fail);
                fail_fast(session_id, llm_fail);
                return;
            }
            if (octx->audio_failed.load()) {
                LOG_ERR("WS /backend: closing FC session %s: audio_generation_failed\n",
                        session_id.c_str());
                fail_fast(session_id, "audio_generation_failed");
                return;
            }
            if (!unit_ok) {
                fail_fast(session_id, "decode_failed");
                return;
            }
            {
                // Per-Unit metrics event on the FC realtime stream.
                const int steps = octx->fc_last_non_spoken_steps.load(std::memory_order_relaxed);
                json m;
                m["type"] = "response.unit.metrics";
                m["schema"] = "o5.unit.metrics.v1";
                m["trace_id"] = session_id;
                m["session_id"] = session_id;
                m["input_id"] = input_id;
                m["response_id"] = response_id;
                m["unit_index"] = fc_unit_index;
                m["status"] = "ok";
                m["wall_clock_ms"] = elapsed_ms(t_request_start);
                m["queue_wait_ms"] = queue_wait_ms;
                m["prefill_ms"] = nullptr;
                m["prefill_submit_ms"] = prefill_ms;
                m["generate_ms"] = generate_ms;
                m["kv_cache_length"] = octx->n_past;
                m["non_spoken_steps"] = steps >= 0 ? json(steps) : json();
                m["cost_llm_ms"] = nullptr;
                m["cost_tts_prep_ms"] = nullptr;
                m["cost_tts_ms"] = nullptr;
                m["cost_token2wav_ms"] = nullptr;
                m["n_tokens"] = nullptr;
                m["n_tts_tokens"] = (int) octx->tts_all_generated_tokens.size();
                int slices = 0;
                int effective = 0;
                {
                    std::lock_guard<std::mutex> lk(octx->frame_vision_mtx);
                    auto it = octx->frame_vision.find(input_index);
                    if (it != octx->frame_vision.end()) {
                        slices = it->second.first;
                        effective = it->second.second;
                    }
                }
                if (slices > 0) {
                    m["vision_slices"] = slices;
                    if (octx->ctx_vision) {
                        m["vision_tokens"] = slices * vision_n_output_tokens(octx->ctx_vision);
                    }
                    if (effective > 0) {
                        m["effective_max_slice_nums"] = effective;
                    }
                }
                json missing = json::array();
                for (const auto & item : m.items()) {
                    if (item.key() != "missing" && item.value().is_null()) {
                        missing.push_back(item.key());
                    }
                }
                m["missing"] = std::move(missing);
                {
                    ProtocolMetrics csv_m = make_runtime_metrics(
                        octx, prefill_ms, generate_ms, elapsed_ms(t_request_start), 0, slices);
                    csv_m.effective_max_slice_nums = effective;
                    append_frame_metrics(metrics_csv, ++trace_seq, "fc_unit", csv_m, queue_wait_ms);
                }
                if (fc_metrics) {
                    fc_metrics->publish(fc_unit_index, std::move(m));
                } else {
                    fc_enqueue(*fc_out, std::move(m), /*best_effort*/true);
                }
            }
            continue;
        }

        // Branch: full_duplex vs turn_based. The input shape MUST match the
        // session mode (schema §7.4 / network §7): turn_based MUST carry
        // `messages`, full_duplex MUST NOT. A mismatch is a fatal protocol
        // violation, not a recoverable branch.
        if (parsed_init.mode == "turn_based") {
            // ================================================================
            // Turn-based input processing
            // ================================================================
            if (parsed_input.messages.is_null()) {
                fail_fast(session_id, "mode_mismatch");
                return;
            }
            auto parsed_msgs = parse_messages_array(parsed_input.messages);
            if (parsed_msgs.empty()) {
                fail_fast(session_id, "empty_messages");
                return;
            }

            TempMediaFiles tmp_files;
            std::vector<std::string> extra_image_paths;
            std::vector<std::string> turn_temp_paths;
            int turn_vision_slices = 0;

            // Images: take all images from the last user message
            const ParsedMessage * last_user_msg = nullptr;
            for (auto it = parsed_msgs.rbegin(); it != parsed_msgs.rend(); ++it) {
                if (it->role == "user") {
                    last_user_msg = &(*it);
                    break;
                }
            }

            if (last_user_msg) {
                int input_index = ++msg_counter;
                for (const auto & img_b64 : last_user_msg->image_b64s) {
                    std::string ipath = TempMediaFiles::write_image_jpeg(img_b64, temp_dir, input_index);
                    if (!ipath.empty()) {
                        tmp_files.image_path = ipath; // last image wins
                    }
                }
                // Audio: use the first audio from the last user message
                if (!last_user_msg->audio_b64s.empty()) {
                    tmp_files.audio_path = TempMediaFiles::write_audio_wav(
                        last_user_msg->audio_b64s[0], temp_dir, input_index);
                }
                for (size_t i = 0; i < last_user_msg->video_b64s.size(); ++i) {
                    const int stack_frames = i < last_user_msg->video_stack_frames.size()
                                           ? last_user_msg->video_stack_frames[i]
                                           : 1;
                    ExtractedVideoMedia video = extract_video_mp4_media(
                        last_user_msg->video_b64s[i], temp_dir, ++msg_counter, stack_frames);
                    if (!video.video_path.empty()) {
                        turn_temp_paths.push_back(video.video_path);
                    }
                    if (!video.audio_path.empty() && tmp_files.audio_path.empty()) {
                        tmp_files.audio_path = video.audio_path;
                    } else if (!video.audio_path.empty()) {
                        turn_temp_paths.push_back(video.audio_path);
                    }
                    for (const auto & frame_path : video.frame_paths) {
                        if (tmp_files.image_path.empty()) {
                            tmp_files.image_path = frame_path;
                        } else {
                            extra_image_paths.push_back(frame_path);
                        }
                    }
                    if (video.frame_paths.empty()) {
                        tmp_files.cleanup();
                        for (const auto & path : turn_temp_paths) fs::remove(path);
                        fail_fast(session_id, "video_decode_failed");
                        return;
                    }
                }
            }

            // The page opens a fresh backend session for every turn. Match the
            // Python backend by preserving message roles in ChatML instead of
            // summarizing history into a single natural-language prompt.
            const std::string system_text = first_system_text(parsed_msgs);
            std::string prompt = build_turn_based_chatml_body(parsed_msgs, last_user_msg);

            turn_vision_slices = (tmp_files.image_path.empty() ? 0 : 1) + (int)extra_image_paths.size();
            double prefill_ms = 0.0;
            double generate_ms = 0.0;
            int n_past_before_decode = 0;

            // Prefill with text + audio + image/video frames
            {
                const auto t_prefill_start = std::chrono::steady_clock::now();
                std::lock_guard<std::mutex> lock(octx_mutex);
                if (octx->params) {
                    octx->params->n_predict = parsed_input.max_new_tokens;
                }
                octx->length_penalty = parsed_input.length_penalty;
                const bool prev_use_tts = octx->use_tts;
                octx->use_tts = parsed_input.use_tts_template;
                configure_turn_based_prompt(octx, parsed_input.use_tts_template, system_text);
                if (!octx->system_prompt_initialized) {
                    if (!stream_prefill(octx, /*aud*/"", /*img*/"", /*index*/0)) {
                        octx->use_tts = prev_use_tts;
                        tmp_files.cleanup();
                        for (const auto & path : extra_image_paths) fs::remove(path);
                        for (const auto & path : turn_temp_paths) fs::remove(path);
                        close_reason = "system_prefill_failed";
                        goto cleanup;
                    }
                }
                int input_index = msg_counter > 0 ? msg_counter : ++msg_counter;
                if (!stream_prefill(octx, tmp_files.audio_path, tmp_files.image_path,
                                    input_index, parsed_input.max_slice_nums, prompt)) {
                    octx->use_tts = prev_use_tts;
                    tmp_files.cleanup();
                    for (const auto & path : extra_image_paths) fs::remove(path);
                    for (const auto & path : turn_temp_paths) fs::remove(path);
                    close_reason = "prefill_failed";
                    goto cleanup;
                }
                for (const auto & image_path : extra_image_paths) {
                    if (!stream_prefill(octx, /*aud*/"", image_path,
                                        ++msg_counter, parsed_input.max_slice_nums, /*text*/"")) {
                        octx->use_tts = prev_use_tts;
                        tmp_files.cleanup();
                        for (const auto & path : extra_image_paths) fs::remove(path);
                        for (const auto & path : turn_temp_paths) fs::remove(path);
                        close_reason = "video_frame_prefill_failed";
                        goto cleanup;
                    }
                }
                octx->use_tts = prev_use_tts;
                n_past_before_decode = octx->n_past;
                prefill_ms = elapsed_ms(t_prefill_start);
            }

            if (!tmp_files.audio_path.empty()) retained_media_files.push_back(tmp_files.audio_path);
            if (!tmp_files.image_path.empty()) retained_media_files.push_back(tmp_files.image_path);
            for (const auto & path : extra_image_paths) retained_media_files.push_back(path);
            for (const auto & path : turn_temp_paths) retained_media_files.push_back(path);
            tmp_files.audio_path.clear();
            tmp_files.image_path.clear();

            // Decode
            bool streaming = parsed_input.streaming;
            std::string full_text;
            std::string utf8_pending;
            std::string full_audio_b64;

            {
                std::lock_guard<std::mutex> lk(octx->text_mtx);
                octx->text_queue.clear();
                octx->text_done_flag = false;
                octx->text_streaming = true;
            }

            const bool prev_use_tts = octx->use_tts;
            octx->use_tts = parsed_input.use_tts_template;

            // Non-streaming + TTS: collect PCM during decode/drain and return it
            // in response.done.audio. Streaming keeps emitting audio deltas.
            {
                std::lock_guard<std::mutex> lk(audio_state->mtx);
                audio_state->accumulate = !streaming;
                audio_state->accum.clear();
            }

            const auto t_generate_start = std::chrono::steady_clock::now();
            std::thread decode_thread([octx, debug_dir = session_output_dir]() {
                stream_decode(octx, debug_dir, -1);
            });

            while (true) {
                std::string frag;
                {
                    std::unique_lock<std::mutex> lk(octx->text_mtx);
                    octx->text_cv.wait_for(lk, std::chrono::milliseconds(200), [&]{
                        return !octx->text_queue.empty() || octx->text_done_flag;
                    });

                    if (!octx->text_queue.empty()) {
                        frag = std::move(octx->text_queue.front());
                        octx->text_queue.pop_front();
                    }

                    if (octx->text_done_flag && octx->text_queue.empty() && frag.empty()) {
                        break;
                    }
                }

                if (!frag.empty()) {
                    if (frag == "__IS_LISTEN__") {
                        // Express listen via the kind=listen delta channel
                        // (schema §5.1 / network §6.3) in both streaming and
                        // non-streaming (non-streaming deltas allowed per
                        // network §4.2). response.done.reason stays turn_end.
                        const ProtocolMetrics m = make_runtime_metrics(
                            octx, prefill_ms, elapsed_ms(t_generate_start),
                            elapsed_ms(t_request_start), 0, turn_vision_slices);
                        append_frame_metrics(metrics_csv, ++trace_seq, "listen", m);
                        send_event(make_listen_delta(session_id, response_id, m));
                        break;
                    } else if (frag == "__END_OF_TURN__") {
                        // handled by response.done
                    } else {
                        const std::string text = sanitize_utf8_stream(utf8_pending, frag);
                        full_text += text;
                        if (streaming && !text.empty()) {
                            send_event(make_text_delta(
                                session_id, response_id, text,
                                make_runtime_metrics(octx, prefill_ms,
                                                     elapsed_ms(t_generate_start),
                                                     elapsed_ms(t_request_start), 0,
                                                     turn_vision_slices)));
                        }
                    }
                }

                if (session_mgr.get(session_id) == nullptr) {
                    if (decode_thread.joinable()) decode_thread.join();
                    goto cleanup;
                }
            }

            if (decode_thread.joinable()) decode_thread.join();
            generate_ms = elapsed_ms(t_generate_start);
            {
                const std::string text = sanitize_utf8_stream(utf8_pending, "", true);
                full_text += text;
                if (streaming && !text.empty()) {
                    send_event(make_text_delta(
                        session_id, response_id, text,
                        make_runtime_metrics(octx, prefill_ms, generate_ms,
                                             elapsed_ms(t_request_start), 0,
                                             turn_vision_slices)));
                }
            }
            if (parsed_input.use_tts_template) {
                if (!omni_duplex_drain_tts_audio(octx, /*max_wait_ms*/120000, /*idle_ms*/3000)) {
                    LOG_WRN("WS /backend: timed out waiting for TTS audio drain for session %s\n",
                            session_id.c_str());
                }
            }
            octx->use_tts = prev_use_tts;

            // Non-streaming: hand the buffered PCM to response.done.audio and
            // stop accumulating so later turns / full-duplex stream normally.
            {
                std::lock_guard<std::mutex> lk(audio_state->mtx);
                if (audio_state->accumulate && !audio_state->accum.empty()) {
                    full_audio_b64 = float32_pcm_to_b64(
                        audio_state->accum.data(), audio_state->accum.size());
                }
                audio_state->accumulate = false;
                audio_state->accum.clear();
            }

            // Send response.done (streaming may have sent deltas already, but done is always sent)
            ProtocolMetrics done_metrics = make_runtime_metrics(
                octx, prefill_ms, generate_ms, elapsed_ms(t_request_start),
                std::max(0, octx->n_past - n_past_before_decode), turn_vision_slices);
            if (parsed_input.use_tts_template) {
                done_metrics.cost_tts_ms = std::max(
                    0.0, done_metrics.wall_clock_ms - prefill_ms - generate_ms);
            }
            append_frame_metrics(metrics_csv, ++trace_seq, "speak", done_metrics);
            // reason is a turn-completion reason (network §6.6); the listen
            // decision is conveyed via the kind=listen delta above, not here.
            send_event(make_response_done(session_id, response_id, full_text,
                                          full_audio_b64, "turn_end",
                                          done_metrics));

        } else {
            // ================================================================
            // Full-duplex input processing
            // ================================================================
            // full_duplex MUST NOT carry turn_based `messages` (schema §7.4).
            if (!parsed_input.messages.is_null()) {
                fail_fast(session_id, "mode_mismatch");
                return;
            }
            if (parsed_input.audio_b64.empty()) {
                fail_fast(session_id, "missing_audio");
                return;
            }

            stamp_input(); // frame queued: /live can tell idle from stalled
            TempMediaFiles tmp_files;
            int input_index = ++msg_counter;
            double prefill_ms = 0.0;
            int turn_vision_slices = parsed_input.video_frames_b64.empty() ? 0 : 1;
            const std::string frame_input_id = parsed_input.input_id;
            const int unit_index = duplex_unit_seq++;
            if (audio_state->echo_unit_ref) {
                std::lock_guard<std::mutex> lk(audio_state->mtx);
                // Audio lags the text and may be emitted by a later frame's
                // decode; keep the recent 64 frames.
                audio_state->units[unit_index] = {frame_input_id, response_id};
                while (!audio_state->units.empty() &&
                       audio_state->units.begin()->first < unit_index - 64) {
                    audio_state->units.erase(audio_state->units.begin());
                }
            }
            auto tag = [&](json ev) {
                if (audio_state->echo_unit_ref) {
                    add_unit_ref(ev, frame_input_id, unit_index);
                }
                return ev;
            };

            // Write audio to temp WAV
            if (!parsed_input.audio_b64.empty()) {
                tmp_files.audio_path = TempMediaFiles::write_audio_wav(
                    parsed_input.audio_b64, temp_dir, input_index);
            }

            // Write first video frame to temp image
            if (!parsed_input.video_frames_b64.empty()) {
                tmp_files.image_path = TempMediaFiles::write_image_jpeg(
                    parsed_input.video_frames_b64[0], temp_dir, input_index);
            }

            // Prefill
            {
                int max_slice = parsed_input.max_slice_nums;
                if (octx->version == omni::OmniVersion::O5 && max_slice < 1 && session_max_slice >= 1) {
                    max_slice = session_max_slice;
                }
                const auto t_prefill_start = std::chrono::steady_clock::now();
                std::lock_guard<std::mutex> lock(octx_mutex);
                if (!stream_prefill(octx, tmp_files.audio_path, tmp_files.image_path,
                                    input_index, max_slice)) {
                    tmp_files.cleanup();
                    close_reason = "prefill_failed";
                    goto cleanup;
                }
                prefill_ms = elapsed_ms(t_prefill_start);
            }
            stamp_progress(); // prefill finished

            if (!tmp_files.audio_path.empty()) retained_media_files.push_back(tmp_files.audio_path);
            if (!tmp_files.image_path.empty()) retained_media_files.push_back(tmp_files.image_path);
            tmp_files.audio_path.clear();
            tmp_files.image_path.clear();

            // force_listen: caller forces this frame to LISTEN. It still goes
            // through stream_decode: the duplex LLM thread pairs every prefill
            // with one decode, and the forced LISTEN is applied there after the
            // frame's prefill lands in the KV cache.
            if (parsed_input.force_listen) {
                octx->force_listen_next.store(true);
            }

            // Decode: start background thread, poll text_queue on this thread
            std::string debug_dir = session_output_dir;

            // Reset text streaming state
            {
                std::lock_guard<std::mutex> lk(octx->text_mtx);
                octx->text_queue.clear();
                octx->text_done_flag = false;
                octx->text_streaming = true;
            }

            const auto t_generate_start = std::chrono::steady_clock::now();
            bool decode_ok = false; // read only after join
            std::thread decode_thread([octx, debug_dir, &decode_ok]() {
                decode_ok = stream_decode(octx, debug_dir, -1);
                if (!decode_ok) {
                    // Cancellation can precede pickup by the LLM worker.
                    std::lock_guard<std::mutex> lock(octx->text_mtx);
                    octx->text_done_flag = true;
                    octx->text_streaming = false;
                    octx->text_cv.notify_all();
                }
            });

            // Collect full text for response.done
            std::string full_text;
            std::string utf8_pending;

            // Poll text_queue
            bool emitted_listen = false;
            while (true) {
                std::string frag;
                {
                    std::unique_lock<std::mutex> lk(octx->text_mtx);
                    octx->text_cv.wait_for(lk, std::chrono::milliseconds(200), [&]{
                        return !octx->text_queue.empty() || octx->text_done_flag;
                    });

                    if (!octx->text_queue.empty()) {
                        frag = std::move(octx->text_queue.front());
                        octx->text_queue.pop_front();
                    }

                    if (octx->text_done_flag && octx->text_queue.empty() && frag.empty()) {
                        break;
                    }
                }

                if (!frag.empty()) {
                    // A real output event (not a 200 ms timeout wait) is progress.
                    stamp_progress();
                    if (frag == "__IS_LISTEN__") {
                        // Model switched to listen
                        emitted_listen = true;
                        const ProtocolMetrics m = make_runtime_metrics(
                            octx, prefill_ms, elapsed_ms(t_generate_start),
                            elapsed_ms(t_request_start), 0, turn_vision_slices);
                        append_frame_metrics(metrics_csv, ++trace_seq,
                                             parsed_input.force_listen ? "listen_forced" : "listen", m);
                        send_event(tag(make_listen_delta(session_id, response_id, m)));
                        break; // Done for this input
                    } else if (frag == "__END_OF_TURN__") {
                        // Turn ended — will be handled by response.done
                    } else {
                        // Text delta
                        const std::string text = sanitize_utf8_stream(utf8_pending, frag);
                        full_text += text;
                        if (!text.empty()) {
                            send_event(tag(make_text_delta(
                                session_id, response_id, text,
                                make_runtime_metrics(octx, prefill_ms,
                                                     elapsed_ms(t_generate_start),
                                                     elapsed_ms(t_request_start), 0,
                                                     turn_vision_slices))));
                        }
                    }
                }

                // Check if session was closed externally
                if (session_mgr.get(session_id) == nullptr) {
                    // Session was closed externally (e.g. HTTP close endpoint)
                    // Join the decode thread and exit both loops
                    if (decode_thread.joinable()) {
                        decode_thread.join();
                    }
                    goto cleanup;
                }
            }

            if (decode_thread.joinable()) {
                decode_thread.join();
            }
            stamp_progress(); // frame-level fallback heartbeat
            // The unit never reached the KV (or a KV write failed): the KV is
            // untrusted, so close the session instead of emitting response.done.
            if (const char * reason = omni_llm_fail_reason(octx)) {
                LOG_ERR("WS /backend: duplex unit failed for session %s: %s\n",
                        session_id.c_str(), reason);
                fail_fast(session_id, reason);
                return;
            }
            if (!decode_ok) {
                fail_fast(session_id, "decode_failed");
                return;
            }
            double generate_ms = elapsed_ms(t_generate_start);
            {
                const std::string text = sanitize_utf8_stream(utf8_pending, "", true);
                if (!text.empty()) {
                    full_text += text;
                    send_event(tag(make_text_delta(
                        session_id, response_id, text,
                        make_runtime_metrics(octx, prefill_ms,
                                             elapsed_ms(t_generate_start),
                                             elapsed_ms(t_request_start), 0,
                                             turn_vision_slices))));
                }
            }
            if (!emitted_listen) {
                // Full-duplex speak responses (including closing end=1 units whose
                // text was only <|turn_eos|> before async Token2Wav emits PCM) need
                // an explicit completion boundary; pure listen already emitted above.
                const ProtocolMetrics m = make_runtime_metrics(
                    octx, prefill_ms, generate_ms, elapsed_ms(t_request_start), 0,
                    turn_vision_slices);
                append_frame_metrics(metrics_csv, ++trace_seq, "speak", m);
                send_event(tag(make_response_done(
                    session_id, response_id, full_text, /*audio_base64*/"",
                    "turn_end", m)));
            }
        }
    }

cleanup:

    // ================================================================
    // Step 4: WS disconnect — cleanup
    // ================================================================
    LOG_INF("WS /backend: session %s disconnected\n", session_id.c_str());

    // Stop the FC writer before the terminal frame; queued audio must not be
    // written after session.closed.
    if (fc_writer) {
        fc_writer->stop();
    }
    // Send session.closed (best-effort)
    send_state->send_terminal(make_session_closed(session_id, close_reason));
    release_session(session_id);

    for (const auto & path : retained_media_files) {
        fs::remove(path);
    }
    retained_media_files.clear();

    send_state->close();
}
