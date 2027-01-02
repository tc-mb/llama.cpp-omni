// Omni streaming HTTP server — standalone omni API endpoints
// Based on the old server.cpp omni handlers, adapted for the new llama.cpp APIs

#include "omni.h"
#include "llama.h"
#include "common.h"
#include "log.h"
#include "arg.h"
#include "sampling.h"
#include "session.h"
#include "ws_handler.h"
#include "utf8_stream.h"

#include <mutex>
#include <memory>
#include <thread>
#include <queue>
#include <condition_variable>
#include <fstream>
#include <memory>
#include <string>
#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "httplib.h"
#include <nlohmann/json.hpp>

using json = nlohmann::json;

namespace {

volatile std::sig_atomic_t g_omni_shutdown_requested = 0;

void omni_signal_handler(int) {
    g_omni_shutdown_requested = 1;
}

// /tmp/omni_ws_<pid>
std::string make_temp_root() {
#ifdef _WIN32
    const auto id = static_cast<unsigned long long>(_getpid());
#else
    const auto id = static_cast<unsigned long long>(getpid());
#endif
    return (std::filesystem::temp_directory_path() /
            ("omni_ws_" + std::to_string(id))).string();
}

} // namespace

static json format_error_response(const std::string & message, const std::string & type = "invalid_request_error") {
    return json{{"error", {{"message", message}, {"type", type}}}};
}

template<typename T>
static T json_value(const json & body, const std::string & key, const T & default_value) {
    if (body.contains(key)) {
        try {
            return body.at(key).get<T>();
        } catch (...) {
            return default_value;
        }
    }
    return default_value;
}

static std::string json_dump_utf8(const json & value) {
    // Responses and SSE events can carry model-generated text; replace invalid
    // UTF-8 instead of letting nlohmann::json::dump() throw.
    return value.dump(-1, ' ', /*ensure_ascii*/ false, json::error_handler_t::replace);
}

static void res_ok(httplib::Response & res, const json & data) {
    res.set_content(json_dump_utf8(data), "application/json");
}

static void res_error(httplib::Response & res, const json & err) {
    res.status = json_value(err, "code", 500);
    res.set_content(json_dump_utf8(err), "application/json");
}

// This runs inside cpp-httplib's content provider, where an exception from
// dump() is not caught and terminates the process. Replace invalid UTF-8
// instead of throwing; callers pass complete code points (see utf8_stream.h).
static bool server_sent_event(httplib::DataSink & sink, const json & ev) {
    std::string str = "data: " + json_dump_utf8(ev) + "\n\n";
    return sink.write(str.data(), str.size());
}

static std::string parent_dir(const std::string & path) {
    const size_t pos = path.find_last_of("/\\");
    return pos == std::string::npos ? "." : path.substr(0, pos);
}

static bool ensure_omni_model_paths_from_llm(common_params & params) {
    if (params.model.path.empty()) {
        return false;
    }
    const std::string root = parent_dir(params.model.path);
    if (root.empty()) {
        return false;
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
    return true;
}

struct omni_server_state {
    explicit omni_server_state(std::string root) : temp_root(std::move(root)) {}

    omni_context * octx = nullptr;    // WS backend uses this as shared_octx
    std::mutex octx_mutex;            // protects omni_context lifecycle + prefill/decode entry
    SessionManager session_mgr;       // WS backend session management
    std::string temp_root;            // process-owned WS output root
};

int main(int argc, char ** argv) {
    common_params params;
    // Omni listens on all interfaces unless overridden by the environment or CLI.
    params.hostname = "0.0.0.0";

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    // omni HTTP server is single-session (1:1 duplex), so 1 sequence is enough.
    // common_params defaults n_parallel to -1 ("auto"); each example resolves it
    // itself (see tools/server/server.cpp). Without this, n_seq_max overflows
    // uint32 and trips LLAMA_MAX_SEQ(256) inside llama_context.
    if (params.n_parallel < 0) {
        params.n_parallel = 1;
    }

    // TLS support at build time does not require HTTPS at runtime.
    const bool use_tls = !params.ssl_file_cert.empty();
    if (use_tls != !params.ssl_file_key.empty()) {
        LOG_ERR("TLS requires both --ssl-cert-file and --ssl-key-file\n");
        return 1;
    }
    std::unique_ptr<httplib::Server> server;
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    if (use_tls) {
        server = std::make_unique<httplib::SSLServer>(params.ssl_file_cert.c_str(), params.ssl_file_key.c_str());
    } else {
        server = std::make_unique<httplib::Server>();
    }
#else
    if (use_tls) {
        LOG_ERR("TLS requested but this server was built without TLS support\n");
        return 1;
    }
    server = std::make_unique<httplib::Server>();
#endif
    if (!server->is_valid()) {
        LOG_ERR("Failed to initialize TLS: check --ssl-cert-file and --ssl-key-file\n");
        return 1;
    }
    auto & svr = *server;

    llama_backend_init();
    llama_numa_init(params.numa);

    LOG_INF("Omni HTTP server starting...\n");

    // auto-detect omni model paths
    if (!params.vpm_model.empty() || !params.apm_model.empty() || !params.tts_model.empty()) {
        LOG_INF("Using explicit omni model paths from args\n");
    }

    omni_server_state state(make_temp_root());
    {
        std::error_code temp_root_ec;
        std::filesystem::create_directories(state.temp_root, temp_root_ec);
        if (temp_root_ec) {
            LOG_ERR("failed to create WS temp root %s: %s\n",
                    state.temp_root.c_str(), temp_root_ec.message().c_str());
            return 1;
        }
    }

    std::signal(SIGINT, omni_signal_handler);
#ifdef SIGTERM
    std::signal(SIGTERM, omni_signal_handler);
#endif

    // GET /health
    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        json health = {{"status", "ok"}, {"engine", "comni"}};
        res.set_header("X-Engine", "comni");
        res_ok(res, health);
    });

    svr.Get("/v1/health", [&](const httplib::Request &, httplib::Response & res) {
        json health = {{"status", "ok"}, {"engine", "comni"}};
        res.set_header("X-Engine", "comni");
        res_ok(res, health);
    });

    // GET /live — liveness probe with a real criterion. /health always answers
    // 200 and only proves the process and httplib are alive; a hung inference
    // thread or a frame that never finishes still reads as healthy.
    //
    // A session is stalled when it is ACTIVE, has input queued after its last
    // output (last_input_ns > last_progress_ns), and has produced nothing for
    // OMNI_STALL_TIMEOUT_MS (default 30000; 0 disables the check). The time is
    // measured from last_progress_ns, never from last_input_ns: measuring from
    // input would keep resetting while frames arrive and none complete.
    //
    // This handler must not take exec_mtx or call into the model: a decode
    // thread holds exec_mtx for the session's lifetime, so touching it would
    // hang the probe exactly when inference hangs. Only atomics and a short
    // session-table snapshot are read.
    svr.Get("/live", [&](const httplib::Request &, httplib::Response & res) {
        static const int64_t stall_timeout_ms = [] {
            const char * env = std::getenv("OMNI_STALL_TIMEOUT_MS");
            if (env == nullptr || env[0] == '\0') {
                return (int64_t) 30000;
            }
            char * end = nullptr;
            const long long v = std::strtoll(env, &end, 10);
            if (*end != '\0' || v < 0 || v > 24LL * 3600 * 1000) {
                return (int64_t) 30000; // invalid -> default (cap 24 h avoids ns overflow)
            }
            return (int64_t) v;
        }();
        const int64_t threshold_ns = stall_timeout_ms * 1000000LL;

        const auto snapshot = state.session_mgr.liveness_snapshot();
        const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();

        int     active_sessions = 0;
        int     stalled         = 0;
        int64_t oldest_stall_ns = 0;
        for (const auto & s : snapshot) {
            if (s.state != SessionState::ACTIVE) {
                continue;
            }
            active_sessions++;
            if (stall_timeout_ms == 0) {
                continue;
            }
            const int64_t since_progress_ns = now - s.last_progress_ns;
            if (s.last_input_ns > s.last_progress_ns && since_progress_ns > threshold_ns) {
                stalled++;
                if (since_progress_ns > oldest_stall_ns) {
                    oldest_stall_ns = since_progress_ns;
                }
            }
        }

        res.set_header("X-Engine", "comni");
        res.set_header("Cache-Control", "no-store");

        json body = {
            {"status",   stalled > 0 ? "stalled" : "ok"},
            {"engine",   "comni"},
            {"sessions", active_sessions},
            {"stalled",  stalled},
        };
        if (stall_timeout_ms == 0) {
            body["stall_check"] = "off";
        }
        if (stalled > 0) {
            body["oldest_stall_ms"] = oldest_stall_ns / 1000000;
            // 503: temporarily unavailable (k8s liveness handling); res_ok only
            // writes the body, so set the status here.
            res.status = 503;
        }
        res_ok(res, body);
    });

    // POST /v1/stream/omni_init
    svr.Post("/v1/stream/omni_init", [&](const httplib::Request & req, httplib::Response & res) {
        json data = json::parse(req.body);

        if (!data.contains("msg_type") && !data.contains("media_type")) {
            res_error(res, format_error_response("\"msg_type\" or \"media_type\" must be provided"));
            return;
        }

        int media_type = data.value("msg_type", data.value("media_type", 2));
        bool use_tts   = data.value("use_tts", true);
        bool duplex_mode = data.value("duplex_mode", false);
        bool fc_mode   = data.value("fc_mode", false);
        bool fc_constrained = data.value("fc_constrained", true);
        bool fc_greedy = data.value("fc_greedy", true);
        int tts_gpu_layers = data.value("tts_gpu_layers", 100);
        std::string token2wav_device = data.value("token2wav_device", "gpu:0");
        std::string output_dir = data.value("output_dir", "./tools/omni/output");
        std::string voice_audio = data.value("voice_audio", "");

        // validate key files
        auto check_file = [&](const std::string & role, const std::string & path) -> bool {
            if (path.empty()) return true;
            std::ifstream f(path);
            if (!f.good()) {
                res_error(res, format_error_response(
                    "omni_init missing required model file (" + role + "): " + path));
                return false;
            }
            return true;
        };

        // Keep legacy HTTP aligned with /backend: the LLM path (-m) anchors the
        // fixed MiniCPM-o sub-model layout; request model_dir is ignored.
        if (!ensure_omni_model_paths_from_llm(params)) {
            res_error(res, format_error_response("LLM model path (-m) is required to derive omni model paths"));
            return;
        }

        // Vision encoder backend: "metal" (default) or "coreml" (ANE).
        {
            std::string vision_backend = data.value("vision_backend", std::string("metal"));
            if (vision_backend == "coreml") {
                std::string vpm_dir = params.vpm_model.substr(0, params.vpm_model.find_last_of('/'));
                std::string vision_coreml = data.value("vision_coreml_model_path",
                                                        vpm_dir + "/coreml_minicpmo45_vit_all_f16.mlmodelc");
                params.vision_coreml_model_path = vision_coreml;
            } else {
                params.vision_coreml_model_path = "";
            }
        }

        if (!check_file("LLM",    params.model.path) ||
            !check_file("vision", params.vpm_model)  ||
            !check_file("audio",  params.apm_model)  ||
            (use_tts && !check_file("tts", params.tts_model))) {
            return;
        }

        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (state.octx) {
                omni_free(state.octx);
                state.octx = nullptr;
            }
        }

        omni_context * octx = omni_init(&params, media_type, use_tts, params.tts_bin_dir, tts_gpu_layers,
                                         token2wav_device, duplex_mode,
                                         /*existing_model=*/nullptr, /*existing_ctx=*/nullptr, output_dir,
                                         /*version_request*/ omni::OmniVersion::Auto,
                                         /*fc_mode*/ fc_mode);
        if (!octx) {
            res_error(res, format_error_response("omni_init failed"));
            return;
        }

        if (fc_mode) {
            std::string fc_error;
            if (!omni_fc_setup_session(octx, /*tools_json*/ "", {},
                                       /*generate_audio*/ use_tts,
                                       fc_constrained, fc_greedy, fc_error)) {
                res_error(res, format_error_response("FC session setup failed: " + fc_error));
                omni_free(octx);
                return;
            }
        }

        // voice clone / assistant prompt
        if (data.contains("voice_clone_prompt")) octx->omni_voice_clone_prompt = data["voice_clone_prompt"];
        if (data.contains("assistant_prompt")) octx->omni_assistant_prompt = data["assistant_prompt"];

        // System-prompt prefill (index = 0): initializes the prompt and, in
        // duplex mode, starts the duplex encoder/LLM pipeline. Clients then
        // feed units with cnt starting at 1. Without it the legacy async path
        // queues prefills with no consumer and the second decode hangs.
        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (!stream_prefill(octx, voice_audio, /*img*/"", /*index*/0)) {
                omni_free(octx);
                res_error(res, format_error_response("stream_prefill(index=0) failed"));
                return;
            }
            if (octx->llm_thread_info) {
                octx->llm_thread_info->start = std::chrono::steady_clock::now();
            }
            state.octx = octx;
        }

        res_ok(res, {{"success", true}});
    });

    // POST /v1/stream/prefill
    svr.Post("/v1/stream/prefill", [&](const httplib::Request & req, httplib::Response & res) {
        json data = json::parse(req.body);

        if (!data.contains("audio_path_prefix") || !data.at("audio_path_prefix").is_string()) {
            res_error(res, format_error_response("\"audio_path_prefix\" must be provided as string"));
            return;
        }
        if (!data.contains("cnt") || !data.at("cnt").is_number_integer()) {
            res_error(res, format_error_response("\"cnt\" must be provided as integer"));
            return;
        }

        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (state.octx == nullptr) {
                res_error(res, format_error_response("omni context not initialized. call /v1/stream/omni_init first"));
                return;
            }
        }

        std::string audio_path = data.at("audio_path_prefix");
        std::string img_path   = data.value("img_path_prefix", "");
        std::string text       = data.value("text", "");
        int cnt                = data.at("cnt");
        int max_slice_nums     = data.value("max_slice_nums", -1);

        bool ok = false;
        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            ok = stream_prefill(state.octx, audio_path, img_path, cnt, max_slice_nums, text);
        }

        if (!ok) {
            res_error(res, format_error_response("stream_prefill failed"));
            return;
        }

        res_ok(res, {{"success", true}, {"audio_path_prefix", audio_path}, {"cnt", cnt}});
    });

    // POST /v1/stream/decode (SSE)
    svr.Post("/v1/stream/decode", [&](const httplib::Request & req, httplib::Response & res) {
        json data = json::parse(req.body);

        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (state.octx == nullptr) {
                res_error(res, format_error_response("omni context not initialized. call /v1/stream/omni_init first"));
                return;
            }
        }

        std::string debug_dir = data.value("debug_dir", "./");
        bool stream = data.value("stream", true);
        int round_idx = data.value("round_idx", -1);

        // length_penalty
        if (data.contains("length_penalty") && data.at("length_penalty").is_number()) {
            float lp = data.at("length_penalty").get<float>();
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (state.octx != nullptr) {
                state.octx->length_penalty = lp;
            }
        }

        if (!stream) {
            bool ok = false;
            {
                std::lock_guard<std::mutex> lock(state.octx_mutex);
                ok = stream_decode(state.octx, debug_dir, round_idx);
                if (ok && state.octx->fc_mode) {
                    ok = stream_decode_non_spoken(state.octx, debug_dir, round_idx);
                }
            }
            if (!ok) {
                res_error(res, format_error_response("stream_decode failed"));
                return;
            }
            res_ok(res, {{"success", true}});
            return;
        }

        // SSE streaming
        // Capture the request-local values by value: the content provider runs
        // after this handler returns, so [&] would leave debug_dir/round_idx
        // dangling. `state` lives in main() for the server lifetime.
        res.set_chunked_content_provider("text/event-stream",
            [&state, debug_dir, round_idx](size_t, httplib::DataSink & sink) -> bool {
                // reset state
                {
                    std::lock_guard<std::mutex> lock(state.octx->text_mtx);
                    state.octx->text_queue.clear();
                    state.octx->text_done_flag = false;
                    state.octx->text_streaming = true;
                }

                // start decode in background thread
                std::thread worker([&](std::string dd, int ri) {
                    std::lock_guard<std::mutex> lock(state.octx_mutex);
                    const bool ok = stream_decode(state.octx, dd, ri);
                    if (ok && state.octx->fc_mode) {
                        stream_decode_non_spoken(state.octx, dd, ri);
                    }
                }, debug_dir, round_idx);

                // a token piece can end mid-character: hold the tail until the
                // next piece completes it
                std::string utf8_pending;

                // poll text queue
                while (true) {
                    std::unique_lock<std::mutex> lk(state.octx->text_mtx);
                    state.octx->text_cv.wait_for(lk, std::chrono::milliseconds(200), [&]{
                        return !state.octx->text_queue.empty() || state.octx->text_done_flag;
                    });

                    while (!state.octx->text_queue.empty()) {
                        std::string frag = std::move(state.octx->text_queue.front());
                        state.octx->text_queue.pop_front();
                        lk.unlock();

                        json ev;
                        if (frag == "__IS_LISTEN__") {
                            ev = {{"content", ""}, {"stop", false}, {"is_listen", true}, {"end_of_turn", true}};
                        } else if (frag == "__END_OF_TURN__") {
                            ev = {{"content", ""}, {"stop", true}, {"is_listen", false}, {"end_of_turn", true}};
                        } else {
                            const std::string text = sanitize_utf8_stream(utf8_pending, frag);
                            if (text.empty()) {
                                lk.lock();
                                continue;
                            }
                            ev = {{"content", text}, {"stop", false}, {"is_listen", false}, {"end_of_turn", false}};
                        }

                        if (!server_sent_event(sink, ev)) {
                            if (worker.joinable()) worker.join();
                            return false;
                        }
                        lk.lock();
                    }

                    if (state.octx->text_done_flag) break;
                }

                if (worker.joinable()) worker.join();

                // flush an incomplete trailing byte sequence instead of dropping it
                if (!utf8_pending.empty()) {
                    const std::string tail = sanitize_utf8_stream(utf8_pending, "", /*flush*/ true);
                    if (!tail.empty()) {
                        json ev = {{"content", tail}, {"stop", false}, {"is_listen", false}, {"end_of_turn", false}};
                        server_sent_event(sink, ev);
                    }
                }

                // send done
                static const std::string ev_done = "data: [DONE]\n\n";
                sink.write(ev_done.data(), ev_done.size());
                sink.done();
                return true;
            });
    });

    // POST /v1/stream/break — cooperative interruption for the legacy HTTP
    // duplex clients (the O45 demo's worker calls this on stop/disconnect).
    svr.Post("/v1/stream/break", [&](const httplib::Request &, httplib::Response & res) {
        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (state.octx == nullptr) {
                res_error(res, format_error_response("omni context not initialized"));
                return;
            }
            omni_abort_audio(state.octx);
        }
        res_ok(res, {{"success", true}});
    });

    // POST /v1/stream/update_session_config
    svr.Post("/v1/stream/update_session_config", [&](const httplib::Request & req, httplib::Response & res) {
        json data = json::parse(req.body);
        int media_type = data.value("media_type", -1);

        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            if (state.octx == nullptr) {
                res_error(res, format_error_response("omni context not initialized"));
                return;
            }
            if (media_type > 0) {
                state.octx->media_type = media_type;
            }
            // sliding window settings (same fields as the WS session init)
            auto & sw = state.octx->sliding_window_config;
            if (data.contains("sliding_window_mode") && data.at("sliding_window_mode").is_string()) {
                sw.mode = data.at("sliding_window_mode").get<std::string>();
            }
            if (data.contains("sliding_window_high_water") && data.at("sliding_window_high_water").is_number_integer()) {
                sw.high_water_tokens = data.at("sliding_window_high_water").get<int>();
            }
            if (data.contains("sliding_window_low_water") && data.at("sliding_window_low_water").is_number_integer()) {
                sw.low_water_tokens = data.at("sliding_window_low_water").get<int>();
            }
            res_ok(res, {{"success", true},
                         {"sliding_window", {{"mode", sw.mode},
                                             {"high_water_tokens", sw.high_water_tokens},
                                             {"low_water_tokens", sw.low_water_tokens}}}});
            return;
        }

        res_ok(res, {{"success", true}});
    });

    //
    // Backend Protocol (WebSocket + HTTP unary)
    //
    svr.WebSocket("/backend", [&](const httplib::Request &, httplib::ws::WebSocket & ws) {
        handle_ws_backend(ws, state.session_mgr, params,
                          /*model*/nullptr, /*ctx*/nullptr,
                          state.octx, state.octx_mutex, state.temp_root);
    });

    svr.Post("/sessions/:session_id/close", [&](const httplib::Request & req, httplib::Response & res) {
        std::string session_id = req.path_params.at("session_id");
        LOG_INF("Close session requested: %s\n", session_id.c_str());

        // Ask the in-flight unit to stop, then wait for the WS handler thread
        // to finish its unit and run omni_prepare_for_reuse itself. Calling
        // omni_prepare_for_reuse here raced with the WS decode thread (it
        // destroys duplex / DuplexDecodeReq while the llm thread was still
        // decoding, causing use-after-free crashes on client close).
        {
            std::lock_guard<std::mutex> lock(state.octx_mutex);
            auto * closing = state.session_mgr.get(session_id);
            if (!closing || closing->state != SessionState::ACTIVE) {
                res_error(res, format_error_response("session not found", "not_found"));
                res.status = 404;
                return;
            }
            state.session_mgr.request_transport_close(session_id);
            if (closing->octx) {
                omni_abort_audio(closing->octx);
                {
                    std::lock_guard<std::mutex> lk(closing->octx->text_mtx);
                    closing->octx->text_queue.clear();
                    closing->octx->text_done_flag = true;
                }
                closing->octx->text_cv.notify_all();
            }
        }
        bool closed_by_handler = false;
        for (int i = 0; i < 2500; ++i) {  // up to 25s for the in-flight unit to unwind
            if (state.session_mgr.get(session_id) == nullptr) {
                closed_by_handler = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!closed_by_handler) {
            // Timeout does not transfer ownership of the in-flight context.
            LOG_WRN("Close session %s timed out waiting for WS handler\n", session_id.c_str());
            res_error(res, format_error_response("session is still closing", "timeout"));
            res.status = 503;
            return;
        }

        json resp;
        resp["ok"] = true;
        resp["session_id"] = session_id;
        resp["closed"] = true;
        res_ok(res, resp);
    });

    // start server
    std::atomic<bool> shutdown_watcher_done{false};
    std::thread shutdown_watcher([&]() {
        while (!shutdown_watcher_done.load()) {
            if (g_omni_shutdown_requested) {
                // Wake every WS handler first: stop() only closes the listen
                // socket, and listen() waits for handlers blocked in ws.read().
                state.session_mgr.request_shutdown();
                svr.stop();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    const bool listen_ok = svr.listen(params.hostname, params.port);
    if (!listen_ok && !g_omni_shutdown_requested) {
        LOG_ERR("Failed to listen on %s://%s:%d\n", use_tls ? "https" : "http", params.hostname.c_str(), params.port);
    }

    shutdown_watcher_done.store(true);
    if (shutdown_watcher.joinable()) {
        shutdown_watcher.join();
    }

    // cleanup
    state.session_mgr.shutdown();
    {
        std::lock_guard<std::mutex> lock(state.octx_mutex);
        if (state.octx) {
            omni_free(state.octx);
            state.octx = nullptr;
        }
    }
    {
        std::error_code temp_cleanup_ec;
        std::filesystem::remove_all(state.temp_root, temp_cleanup_ec);
        if (temp_cleanup_ec) {
            LOG_WRN("failed to remove WS temp root %s: %s\n",
                    state.temp_root.c_str(), temp_cleanup_ec.message().c_str());
        }
    }
    llama_backend_free();

    return (listen_ok || g_omni_shutdown_requested) ? 0 : 1;
}
