#include "token2wav.h"
#include "token2wav-profile.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace omni {
namespace flow {

bool Token2WavSession::init_from_prompt_cache_gguf(const std::string & encoder_gguf,
                                                   const std::string & flow_matching_gguf,
                                                   const std::string & flow_extra_gguf,
                                                   const std::string & prompt_cache_gguf_path,
                                                   const std::string & vocoder_gguf,
                                                   const std::string & device_token2mel,
                                                   const std::string & device_vocoder,
                                                   const T2WConfig & config,
                                                   const std::string & coreml_model_path,
                                                   const std::string & trt_vocoder_engine) {
    // 初始化方式第一种，仅需使用此方式即可，加载模型所有的gguf内容
    const auto t0 = std::chrono::steady_clock::now();
    reset();
    if (!t2w.load_models(encoder_gguf, flow_matching_gguf, flow_extra_gguf, vocoder_gguf, device_token2mel,
                         device_vocoder, coreml_model_path, config, trt_vocoder_engine)) {
        return false;
    }
    if (!t2w.start_stream_with_prompt_cache_gguf(prompt_cache_gguf_path)) {
        return false;
    }
    const auto   t1     = std::chrono::steady_clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    omni::flow::profile::record_init_ms(init_ms);
    if (omni::flow::profile::verbose()) {
        std::fprintf(stderr, "[timing] init_from_prompt_cache_gguf=%.3fms\n", init_ms);
    }

    return true;
}

bool Token2WavSession::init_from_prompt_bundle(const std::string & encoder_gguf,
                                               const std::string & flow_matching_gguf,
                                               const std::string & flow_extra_gguf,
                                               const std::string & prompt_bundle_dir,
                                               const std::string & vocoder_gguf,
                                               const std::string & device_token2mel,
                                               const std::string & device_vocoder,
                                               const T2WConfig & config,
                                               const std::string & coreml_model_path,
                                               const std::string & trt_vocoder_engine) {
    // 初始化方式第二种（如要更换示例音频使用此接口作为备用）
    reset();
    if (!t2w.load_models(encoder_gguf, flow_matching_gguf, flow_extra_gguf, vocoder_gguf, device_token2mel,
                         device_vocoder, coreml_model_path, config, trt_vocoder_engine)) {
        return false;
    }
    Token2Mel::PromptBundle pb;
    if (!Token2Mel::load_prompt_bundle_dir(prompt_bundle_dir, pb)) {
        return false;
    }
    if (!t2w.start_stream_with_prompt(pb)) {
        return false;
    }
    return true;
}

bool Token2WavSession::init_from_weights(std::shared_ptr<t2w_weights> w,
                                         const std::string &          prompt_bundle_dir,
                                         bool                         use_prompt_bundle,
                                         const std::string &          coreml_model_path) {
    // Build the session from a shared weight set: execution objects are created
    // per session and the weights are not read again.
    const auto t0 = std::chrono::steady_clock::now();
    reset();
    if (!w || w->version != T2WVersion::O45) {
        return false;
    }
    if (!t2w.load_models_from_weights(w, coreml_model_path)) {
        return false;
    }
    bool init_ok = false;
    if (w->has_prompt_cache) {
        init_ok = t2w.start_stream_with_prompt_template(w->prompt_cache, w->prompt_spk_bc);
        if (!init_ok) {
            std::fprintf(stderr, "Token2WavSession.init_from_weights: prompt template init failed\n");
        }
    }
    if (!init_ok && use_prompt_bundle) {
        Token2Mel::PromptBundle pb;
        if (Token2Mel::load_prompt_bundle_dir(prompt_bundle_dir, pb)) {
            init_ok = t2w.start_stream_with_prompt(pb);
        }
    }
    if (!init_ok) {
        return false;
    }
    const auto   t1      = std::chrono::steady_clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    omni::flow::profile::record_init_ms(init_ms);
    return true;
}

bool Token2WavSession::init_from_weights_o5(std::shared_ptr<t2w_weights> w) {
    // O5 counterpart: the shared set carries the causal HiFT weights and the
    // prompt template (steps/temperature taken from the config at load time).
    const auto t0 = std::chrono::steady_clock::now();
    reset();
    if (!w || w->version != T2WVersion::O5 || !w->has_prompt_cache) {
        return false;
    }
    if (!t2w.load_models_from_weights(w)) {
        return false;
    }
    if (!t2w.start_stream_with_prompt_template(w->prompt_cache, w->prompt_spk_bc)) {
        std::fprintf(stderr, "Token2WavSession.init_from_weights_o5: prompt template init failed\n");
        return false;
    }
    const auto   t1      = std::chrono::steady_clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    omni::flow::profile::record_init_ms(init_ms);
    return true;
}

bool Token2WavSession::feed_window(const int32_t *      tokens,
                                   int64_t              n_tokens,
                                   bool                 is_final,
                                   std::vector<float> & wave_bt_out) {
    // 推理送入token第一种（vector返回，持续写到vector中。调用方持有wave_bt_out，返回后数据还在）
    // 在外部做好25token+下一个chunk的3个token，送入28token
    wave_bt_out.clear();
    if (t2w.version() == T2WVersion::O5 && !pending_.empty()) { return false; }
    int64_t T_audio = 0;
    if (!t2w.push_tokens_window(tokens, n_tokens, is_final, wave_bt_out, T_audio)) {
        return false;
    }
    return true;
}

bool Token2WavSession::feed_window(const int32_t *              tokens,
                                   int64_t                      n_tokens,
                                   bool                         is_final,
                                   const audio_chunk_callback & on_audio_chunk) {
    // 推理送入token第一种（callback返回，等于调一下就推出来一个chunk，不会有队列存。先把结果写到成员中，再通过回调拿到wave_tmp_.data() ）
    // 在外部做好25token+下一个chunk的3个token，送入28token（example中使用此回调方式，适合边生成边推出）
    wave_tmp_.clear();
    if (t2w.version() == T2WVersion::O5 && !pending_.empty()) { return false; }
    int64_t T_audio = 0;
    if (!t2w.push_tokens_window(tokens, n_tokens, is_final, wave_tmp_, T_audio)) {
        return false;
    }
    if (on_audio_chunk && !wave_tmp_.empty()) {
        const auto t_cb0 = std::chrono::steady_clock::now();
        on_audio_chunk(wave_tmp_.data(), (int64_t) wave_tmp_.size());
        const auto   t_cb1 = std::chrono::steady_clock::now();
        const double cb_ms = std::chrono::duration<double, std::milli>(t_cb1 - t_cb0).count();
        omni::flow::profile::record_ms("callback", cb_ms);
        if (omni::flow::profile::verbose()) {
            std::fprintf(stderr, "[timing] callback=%.3fms samples=%lld\n",
                         cb_ms, (long long) wave_tmp_.size());
        }
    }
    return true;
}

bool Token2WavSession::feed_tokens(const int32_t *      tokens,
                                   int64_t              n_tokens,
                                   bool                 is_final,
                                   std::vector<float> & wave_bt_out) {
    if (t2w.version() == T2WVersion::O5) {
        if (n_tokens < 0 || (!tokens && n_tokens > 0)) { return false; }
        return feed_unit(n_tokens ? std::vector<int32_t>(tokens, tokens + n_tokens) : std::vector<int32_t>{},
                         false, is_final, wave_bt_out);
    }
    // 推理送入token第二种（vector返回）（不推荐使用）
    // 上层没切好没切好，此处内部自动累积25+3开始推理
    wave_bt_out.clear();
    if (tokens && n_tokens > 0) {
        pending_.insert(pending_.end(), tokens, tokens + n_tokens);
    }

    while ((int64_t) pending_.size() >= Token2Mel::kDt) {
        std::vector<int32_t> window(pending_.begin(), pending_.begin() + Token2Mel::kDt);
        std::vector<float>   wave_call;
        int64_t              T_audio = 0;
        if (!t2w.push_tokens_window(window.data(), (int64_t) window.size(), false, wave_call, T_audio)) {
            return false;
        }
        token2wav_utils::append_bt_along_time_b1(wave_call, wave_bt_out);
        pending_.erase(pending_.begin(), pending_.begin() + Token2Mel::kChunkMain);
    }

    if (is_final) {
        std::vector<float> wave_call;
        int64_t            T_audio   = 0;
        const int64_t      remaining = (int64_t) pending_.size();
        const int32_t *    tail      = remaining > 0 ? pending_.data() : nullptr;
        if (!t2w.push_tokens_window(tail, remaining, true, wave_call, T_audio)) {
            return false;
        }
        token2wav_utils::append_bt_along_time_b1(wave_call, wave_bt_out);
        pending_.clear();
    }

    return true;
}

bool Token2WavSession::feed_tokens(const int32_t *              tokens,
                                   int64_t                      n_tokens,
                                   bool                         is_final,
                                   const audio_chunk_callback & on_audio_chunk) {
    if (t2w.version() == T2WVersion::O5) {
        if (!feed_tokens(tokens, n_tokens, is_final, wave_tmp_)) { return false; }
        if (on_audio_chunk && !wave_tmp_.empty()) { on_audio_chunk(wave_tmp_.data(), wave_tmp_.size()); }
        return true;
    }
    // 推理送入token第二种（callback返回）（不推荐使用）
    // 上层没切好没切好，此处内部自动累积25+3开始推理
    if (tokens && n_tokens > 0) {
        pending_.insert(pending_.end(), tokens, tokens + n_tokens);
    }

    while ((int64_t) pending_.size() >= Token2Mel::kDt) {
        std::vector<int32_t> window(pending_.begin(), pending_.begin() + Token2Mel::kDt);
        int64_t              T_audio = 0;
        wave_tmp_.clear();
        if (!t2w.push_tokens_window(window.data(), (int64_t) window.size(), false, wave_tmp_, T_audio)) {
            return false;
        }
        if (on_audio_chunk && !wave_tmp_.empty()) {
            on_audio_chunk(wave_tmp_.data(), (int64_t) wave_tmp_.size());
        }
        pending_.erase(pending_.begin(), pending_.begin() + Token2Mel::kChunkMain);
    }

    if (is_final) {
        int64_t T_audio = 0;
        wave_tmp_.clear();
        const int64_t   remaining = (int64_t) pending_.size();
        const int32_t * tail      = remaining > 0 ? pending_.data() : nullptr;
        if (!t2w.push_tokens_window(tail, remaining, true, wave_tmp_, T_audio)) {
            return false;
        }
        if (on_audio_chunk && !wave_tmp_.empty()) {
            on_audio_chunk(wave_tmp_.data(), (int64_t) wave_tmp_.size());
        }
        pending_.clear();
    }

    return true;
}

void Token2WavSession::reset() {
    // 清空 pending，并重置内部流式状态
    pending_.clear();
    t2w.reset_stream();
}

bool Token2WavSession::begin_turn() {
    if (!t2w.begin_turn()) {
        return false;
    }
    pending_.clear();
    wave_tmp_.clear();
    return true;
}

namespace {
int fc_env_int(const char * name, int fallback) {
    const char * e = std::getenv(name);
    if (!e || !*e) { return fallback; }
    char * end = nullptr;
    const long v = std::strtol(e, &end, 10);
    return (end && *end == '\0') ? (int) v : fallback;
}
double fc_env_double(const char * name, double fallback) {
    const char * e = std::getenv(name);
    if (!e || !*e) { return fallback; }
    char * end = nullptr;
    const double v = std::strtod(e, &end);
    return (end && *end == '\0') ? v : fallback;
}
}  // namespace

void Token2WavSession::set_fc_turn_start(bool enabled, int prefix_tokens, int floor_frames, double notch_half_ms) {
    fc_turn_start_ = enabled;
    if (prefix_tokens < 0) { prefix_tokens = fc_env_int("OMNI_T2W_FC_PREFIX", 3); }
    if (floor_frames < 0) { floor_frames = fc_env_int("OMNI_T2W_FC_MEL_FLOOR_FRAMES", 2); }
    if (notch_half_ms < 0) { notch_half_ms = fc_env_double("OMNI_T2W_FC_SEAM_NOTCH_MS", 30.0); }
    if (enabled && prefix_tokens > 0) {
        fc_prefix_tokens_ = prefix_tokens;
        t2w.configure_fc_turn_start(prefix_tokens, floor_frames, notch_half_ms);
    } else {
        fc_prefix_tokens_ = 0;
        t2w.configure_fc_turn_start(0, 0, 0.0);
    }
}

bool Token2WavSession::feed_unit(const std::vector<int32_t> & tokens, bool force_flush, bool final,
                                 std::vector<float> & pcm) {
    pcm.clear();
    if (t2w.version() != T2WVersion::O5) {
        return false;
    }
    if (t2w.finalized() && (!tokens.empty() || !final)) {
        return false;
    }
    for (int32_t token : tokens) {
        if (token < 0 || token >= 6561) {
            return false;
        }
    }
    pending_.insert(pending_.end(), tokens.begin(), tokens.end());
    const bool fc_start = fc_turn_start_ && fc_prefix_tokens_ > 0 && force_flush;
    if (fc_start) {
        pending_.insert(pending_.begin(), (size_t) fc_prefix_tokens_, Token2Mel::kPadToken);
        t2w.arm_fc_turn_start();
    }
    const size_t minimum = (force_flush && !fc_start) ? 10 : (size_t) Token2Mel::kDt;
    while (pending_.size() >= minimum) {
        size_t count = std::min<size_t>(Token2Mel::kDt, pending_.size());
        std::vector<float> chunk;
        int64_t samples = 0;
        if (!t2w.push_tokens_window(pending_.data(), count, false, chunk, samples)) {
            return false;
        }
        pcm.insert(pcm.end(), chunk.begin(), chunk.end());
        pending_.erase(pending_.begin(), pending_.begin() + std::min<size_t>(25, count - 3));
    }
    if (final) {
        std::vector<float> chunk;
        int64_t samples = 0;
        if (!t2w.push_tokens_window(pending_.empty() ? nullptr : pending_.data(), pending_.size(), true, chunk,
                                    samples)) {
            return false;
        }
        pcm.insert(pcm.end(), chunk.begin(), chunk.end());
        pending_.clear();
    }
    return true;
}

bool Token2WavSession::snapshot(Snapshot & out) const {
    if (!t2w.snapshot(out.t2w)) {
        return false;
    }
    out.pending = pending_;
    return true;
}

bool Token2WavSession::restore(const Snapshot & state) {
    for (int32_t token : state.pending) {
        if (token < 0 || token >= 6561) {
            return false;
        }
    }
    if (state.t2w.vocoder.finalized && !state.pending.empty()) {
        return false;
    }
    if (state.pending.size() >= Token2Mel::kDt || !t2w.restore(state.t2w)) {
        return false;
    }
    pending_ = state.pending;
    wave_tmp_.clear();
    return true;
}

} // namespace flow
} // namespace omni
