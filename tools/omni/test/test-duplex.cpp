/**
 * 双工 (Duplex) Omni 模式测试
 *
 * 这份测试脚本的职责仅有：
 *   1. 解析命令行 / 模型路径，调 omni_init
 *   2. 调用 omni_duplex_session_begin / push_frame / wait_next_frame / session_end
 *   3. 打印每帧结果与汇总统计
 *
 * 所有线程调度（VPM/APM 编码、LLM prefill/decode 流水线、TTS/T2W 落盘）
 * 都封装在 omni 内部。同一组 API 可被 server / cli 复用。
 */

#include "omni-impl.h"
#include "omni.h"

#include "arg.h"
#include "llama.h"
#include "ggml.h"

#include <chrono>
#include <condition_variable>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <mutex>

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
#include <signal.h>
#include <unistd.h>
#include <sys/stat.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#include <signal.h>
#endif

static volatile bool g_is_interrupted = false;
static bool g_pcm_push = false;

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__)) || defined(_WIN32)
static void sigint_handler(int signo) {
    if (signo == SIGINT) {
        if (g_is_interrupted) {
            _exit(1);
        }
        g_is_interrupted = true;
    }
}
#endif



struct TestModelPaths {
    std::string llm;
    std::string vision;
    std::string audio;
    std::string tts;
    std::string projector;
    std::string vision_coreml;
    std::string base_dir;
};

static std::string get_parent_dir(const std::string & path) {
    size_t last_slash = path.find_last_of("/\\");
    if (last_slash != std::string::npos) {
        return path.substr(0, last_slash);
    }
    return ".";
}

static bool file_exists(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (f) {
        fclose(f);
        return true;
    }
    return false;
}

static std::string pop_duplex_text(struct omni_context * ctx_omni) {
    std::string text;
    if (!ctx_omni) {
        return text;
    }
    std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
    while (!ctx_omni->text_queue.empty()) {
        std::string piece = ctx_omni->text_queue.front();
        ctx_omni->text_queue.pop_front();
        if (piece == "__IS_LISTEN__" || piece == "__END_OF_TURN__") {
            continue;
        }
        text += piece;
    }
    return text;
}

static bool duplex_turn_finished(const struct omni_context * ctx_omni) {
    return ctx_omni && (ctx_omni->ended_with_listen.load() || ctx_omni->current_turn_ended);
}

static int duplex_drain_llm_to_end_of_turn(struct omni_context * ctx_omni,
                                           const std::string & debug_dir,
                                           int max_decode_chunks,
                                           int & speak,
                                           int & listen,
                                           double & sum_decode_ms) {
    if (!ctx_omni || max_decode_chunks <= 0 || duplex_turn_finished(ctx_omni)) {
        return 0;
    }

    printf("\n=== Drain LLM to end-of-turn: max %d decode chunks ===\n", max_decode_chunks);

    int drained = 0;
    bool reached_end = false;
    for (int i = 0; i < max_decode_chunks && !g_is_interrupted; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        bool ok = stream_decode(ctx_omni, debug_dir, /*round_idx=*/-1);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::string text = pop_duplex_text(ctx_omni);
        bool is_listen = ctx_omni->ended_with_listen.load();
        bool is_turn_done = duplex_turn_finished(ctx_omni);

        if (!ok) {
            fprintf(stderr, "[错误] drain decode %d failed\n", i + 1);
            return -1;
        }

        drained++;
        sum_decode_ms += ms;
        if (is_listen) {
            listen++;
        } else {
            speak++;
        }

        printf("--- Drain %d/%d --- decode %.1fms | n_past %d | %s\n",
               i + 1, max_decode_chunks, ms, ctx_omni->n_past,
               is_listen ? "<|listen|>" :
                           ("<|speak|> \"" + (text.size() > 60 ? text.substr(0, 60) + "..." : text) + "\"").c_str());

        if (is_turn_done) {
            reached_end = true;
            break;
        }
    }

    if (!reached_end) {
        fprintf(stderr, "[错误] drain stopped before end-of-turn\n");
        return -1;
    }
    return drained;
}

static TestModelPaths resolve_model_paths(const std::string & llm_path) {
    TestModelPaths paths;
    paths.llm = llm_path;
    paths.base_dir = get_parent_dir(llm_path);
    paths.vision = paths.base_dir + "/vision/MiniCPM-o-4_5-vision-F16.gguf";
    paths.audio = paths.base_dir + "/audio/MiniCPM-o-4_5-audio-F16.gguf";
    paths.tts = paths.base_dir + "/tts/MiniCPM-o-4_5-tts-F16.gguf";
    paths.projector = paths.base_dir + "/tts/MiniCPM-o-4_5-projector-F16.gguf";
    paths.vision_coreml = paths.base_dir + "/vision/coreml_minicpmo45_vit_all_f16.mlmodelc";
    return paths;
}



static int g_slice_nums = -1;

static bool duplex_test_case(struct omni_context * ctx_omni,
                             const std::string & data_path_prefix,
                             int cnt,
                             int stream_interval_ms,
                             bool pcm_push = false) {
    printf("\n=== Duplex test: %d chunks, interval=%dms%s ===\n", cnt, stream_interval_ms,
           pcm_push ? ", PCM push" : "");


    std::vector<OmniDuplexFrame> frames(cnt);
    for (int il = 0; il < cnt; ++il) {
        char idx[16]; snprintf(idx, sizeof(idx), "%04d", il);
        frames[il].aud_fname = data_path_prefix + idx + ".wav";
        std::string img = data_path_prefix + idx + ".jpg";
        if (ctx_omni->media_type == 2 && file_exists(img)) frames[il].img_fname = img;
        frames[il].user_seq = il + 1;
        frames[il].max_slice_nums = g_slice_nums;
        if (!file_exists(frames[il].aud_fname)) {
            fprintf(stderr, "[错误] 音频不存在: %s\n", frames[il].aud_fname.c_str());
            return false;
        }
        if (pcm_push) {
            std::vector<float> pcm;
            if (!omni_decode_audio_file_to_pcm(frames[il].aud_fname.c_str(), pcm) || pcm.empty()) {
                fprintf(stderr, "PCM decode failed: %s\n", frames[il].aud_fname.c_str());
                return false;
            }
            frames[il].pcm = std::make_shared<std::vector<float>>(std::move(pcm));
            frames[il].aud_fname.clear();
        }
    }

    if (!omni_duplex_session_begin(ctx_omni, /*voice_audio=*/"", /*debug_dir=*/"./")) {
        fprintf(stderr, "[错误] omni_duplex_session_begin failed\n");
        return false;
    }

    auto total_t0 = std::chrono::high_resolution_clock::now();



    std::mutex stop_mtx;
    std::condition_variable stop_cv;
    bool stop_producer = false;
    auto signal_stop_producer = [&]() {
        {
            std::lock_guard<std::mutex> lk(stop_mtx);
            stop_producer = true;
        }
        stop_cv.notify_all();
    };

    std::thread producer([&]() {
        auto t_start = std::chrono::high_resolution_clock::now();
        for (int il = 0; il < cnt && !g_is_interrupted; ++il) {
            if (stream_interval_ms > 0) {
                const auto target = t_start + std::chrono::milliseconds((int64_t) il * stream_interval_ms);
                std::unique_lock<std::mutex> lk(stop_mtx);
                while (!stop_producer && !g_is_interrupted) {
                    const auto now = std::chrono::high_resolution_clock::now();
                    if (now >= target) {
                        break;
                    }
                    const auto next_wake = std::min(target, now + std::chrono::milliseconds(50));
                    stop_cv.wait_until(lk, next_wake, [&]() { return stop_producer; });
                }
                if (stop_producer || g_is_interrupted) {
                    break;
                }
            } else {
                std::lock_guard<std::mutex> lk(stop_mtx);
                if (stop_producer) {
                    break;
                }
            }
            if (omni_duplex_push_frame(ctx_omni, frames[il]) < 0) {
                fprintf(stderr, "[push] frame %d 提交失败\n", il + 1);
                break;
            }
        }
    });

    int speak = 0, listen = 0, completed = 0;
    double sum_decode = 0, sum_e2e = 0, sum_encode = 0, sum_prefill = 0;
    double speak_sum_decode = 0, speak_sum_e2e = 0, speak_sum_encode = 0, speak_sum_prefill = 0;

    for (int il = 0; il < cnt && !g_is_interrupted; ++il) {
        OmniDuplexFrameResult r;
        if (!omni_duplex_wait_next_frame(ctx_omni, &r, /*timeout_ms=*/30000) || !r.ok) {
            fprintf(stderr, "[错误] frame %d 处理失败/超时\n", il + 1);
            break;
        }
        if (r.user_seq != il + 1) {
            fprintf(stderr, "[错误] expected sequence %d, got %lld\n", il + 1, (long long) r.user_seq);
            break;
        }
        (r.is_speak ? speak : listen)++;
        sum_decode  += r.ms_decode;
        sum_e2e     += r.ms_total;
        sum_encode  += r.ms_encode;
        sum_prefill += r.ms_prefill;
        if (r.is_speak) {
            speak_sum_decode  += r.ms_decode;
            speak_sum_e2e     += r.ms_total;
            speak_sum_encode  += r.ms_encode;
            speak_sum_prefill += r.ms_prefill;
        }
        completed++;

        // Per-chunk timing breakdown
        printf("--- Chunk %lld/%d --- frame_id=%lld | n_past=%d | %s\n",
               (long long)r.user_seq, cnt, (long long)r.frame_id, r.n_past_after,
               r.is_speak ? ("<|speak|> \"" + (r.text.size() > 60 ? r.text.substr(0,60)+"..." : r.text) + "\"").c_str()
                          : "<|listen|>");
        printf("    [timing] encode=%.1fms | prefill=%.1fms | decode=%.1fms | e2e=%.1fms\n",
               r.ms_encode, r.ms_prefill, r.ms_decode, r.ms_total);
    }

    signal_stop_producer();
    if (completed != cnt || g_is_interrupted) {
        omni_duplex_session_stop(ctx_omni);
    }
    if (producer.joinable()) producer.join();

    if (completed != cnt || g_is_interrupted) {
        omni_duplex_session_end(ctx_omni);
        return false;
    }
    int drain_completed = duplex_drain_llm_to_end_of_turn(ctx_omni, "./", 8,
                                                          speak, listen, sum_decode);
    omni_duplex_session_end(ctx_omni);
    if (drain_completed < 0) return false;
    if (ctx_omni->version == omni::OmniVersion::O5) {
        GGML_ASSERT(llama_get_logits_ith(ctx_omni->ctx_llama, -1) != nullptr);
    }

    double total_s = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - total_t0).count();
    const int total_decode_chunks = completed + drain_completed;
    printf("\n=== Overall Summary: %d/%d input chunks + %d drain chunks, %.3fs ===\n",
           completed, cnt, drain_completed, total_s);
    printf("    All decode chunks (n=%d): avg decode %.1fms\n",
           total_decode_chunks,
           total_decode_chunks ? sum_decode / total_decode_chunks : 0);
    printf("    Input chunks (n=%d): avg encode %.1fms | prefill %.1fms | e2e %.1fms\n",
           completed,
           completed ? sum_encode  / completed : 0,
           completed ? sum_prefill / completed : 0,
           completed ? sum_e2e     / completed : 0);
    printf("    Speak chunks (n=%d): avg encode %.1fms | prefill %.1fms | decode %.1fms | e2e %.1fms\n",
           speak,
           speak ? speak_sum_encode  / speak : 0,
           speak ? speak_sum_prefill / speak : 0,
           speak ? speak_sum_decode  / speak : 0,
           speak ? speak_sum_e2e     / speak : 0);
    printf("    Listen chunks (n=%d)\n", listen);
    printf("    speak %d | listen %d\n", speak, listen);
    return true;
}



static void show_usage(const char * prog_name) {
    printf(
        "MiniCPM-o Duplex Mode Test\n\n"
        "Usage: %s -m <llm_model_path> [options]\n\n"
        "Required:\n"
        "  -m <path>           LLM 模型路径\n\n"
        "Options:\n"
        "  --vision <path>     覆盖 vision 模型路径\n"
        "  --audio <path>      覆盖 audio 模型路径\n"
        "  --tts <path>        覆盖 TTS 模型路径\n"
        "  --projector <path>  覆盖 projector 模型路径\n"
        "  --t2w-dir <path>    Token2Wav GGUF 和 prompt_cache.gguf 所在目录\n"
        "  --t2w-steps <5|10>  与 prompt cache 配套的推理步数\n"
        "  --ref-audio <path>  参考音频路径 (默认: tools/omni/assets/default_ref_audio/default_ref_audio.wav)\n"
        "  -c, --ctx-size <n>  上下文大小 (默认: 4096)\n"
        "  -ngl <n>            GPU 层数 (默认: 99)\n"
        "  --no-tts            禁用 TTS\n"
        "  --omni              启用 omni 模式 (audio+vision, media_type=2)\n"
        "  --vision-backend <m>  Vision compute backend: 'metal'(默认) 或 'coreml'(ANE)\n"
        "  --vision-coreml <p>   CoreML/ANE 模型路径 (.mlmodelc)；--vision-backend=coreml 时\n"
        "                        若未指定则默认 <llm 同级目录>/vision/coreml_minicpmo45_vit_all_f16.mlmodelc\n"
        "  --test <prefix> <n> 指定测试数据前缀和 chunk 数量\n"
        "  --temp/--top-k/--top-p/--repeat-penalty/--repeat-last-n  duplex text sampling (temp<=0: greedy)\n"
        "  --force-listen <n>      force <|listen|> for the first n units\n"
        "  --max-speak-tokens <n>  per-unit token budget (Python max_new_speak_tokens_per_chunk)\n"
        "  --window-mode <m>     unit sliding window: off / basic / context / kv_surgery\n"
        "  --ctx-units <n>       max units for context/kv_surgery (default 40; Python ref 24)\n"
        "  --ctx-prev <n>        max previous tokens in context mode (default 500)\n"
        "  --text-sink <n>       kv_surgery previous sink (default 512)\n"
        "  --text-window <n>     kv_surgery previous recent window (default 512)\n"
        "  --stream-interval <ms>  push frame 的最小间隔 (默认 0=背靠背压测；\n"
        "                          设为 1000 模拟真实 MiniCPM-o 流式输入)\n"
        "  -o <dir>            输出目录 (默认: ./tools/omni/output)\n"
        "  -h, --help          显示帮助\n\n"
        "Example:\n"
        "  %s -m ./models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf \\\n"
        "     --omni --test tools/omni/assets/test_case/omni_test_case/omni_test_case_ 9\n",
        prog_name, prog_name
    );
}

// ==================== Main ====================

int main(int argc, char ** argv) {
    ggml_time_init();

    std::string llm_path;
    std::string vision_path_override;
    std::string audio_path_override;
    std::string tts_path_override;
    std::string projector_path_override;
    std::string t2w_dir;
    int t2w_steps = 0;
    std::string ref_audio_path = "tools/omni/assets/default_ref_audio/default_ref_audio.wav";
    std::string output_dir = "./tools/omni/output";
    std::string vision_backend = "metal";  // 'metal' or 'coreml'
    std::string vision_coreml_model_path;
    int n_ctx = 4096;
    int n_gpu_layers = 99;
    int media_type = 1;     // 1=audio only, 2=omni (audio+vision)
    bool use_tts = true;
    bool run_test = false;
    int  stream_interval_ms = 0;
    // duplex text sampling, defaults of the Python reference session
    float temp = 0.7f, top_p = 0.8f, repeat_penalty = 1.05f;
    int   top_k = 20, repeat_last_n = 512;
    int   force_listen = -1, max_speak_tokens = -1;
    std::string window_mode = "off";  // unit sliding window: off / basic / context / kv_surgery
    int   window_high = -1, window_low = -1;
    int   ctx_units = -1, ctx_prev = -1;  // max units / max previous tokens
    int   text_sink = -1, text_window = -1;  // previous sink / recent window
    int   moe_slot_bank = 0;      // 0 = model default; >0 overrides common_params
    std::string test_prefix;
    int test_count = 0;
    std::string token2wav_device = "gpu";
    if (const char * v = std::getenv("OMNI_T2W_DEVICE")) {
        if (*v) token2wav_device = v;
    }

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            show_usage(argv[0]);
            return 0;
        }
        else if (arg == "-m" && i + 1 < argc) { llm_path = argv[++i]; }
        else if (arg == "--vision" && i + 1 < argc) { vision_path_override = argv[++i]; }
        else if (arg == "--audio" && i + 1 < argc) { audio_path_override = argv[++i]; }
        else if (arg == "--tts" && i + 1 < argc) { tts_path_override = argv[++i]; }
        else if (arg == "--projector" && i + 1 < argc) { projector_path_override = argv[++i]; }
        else if (arg == "--t2w-dir" && i + 1 < argc) { t2w_dir = argv[++i]; }
        else if (arg == "--t2w-steps" && i + 1 < argc) {
            const std::string steps = argv[++i];
            if (steps != "5" && steps != "10") {
                fprintf(stderr, "Error: --t2w-steps must be 5 or 10\n");
                return 1;
            }
            t2w_steps = std::atoi(steps.c_str());
        }
        else if (arg == "--ref-audio" && i + 1 < argc) { ref_audio_path = argv[++i]; }
        else if ((arg == "-c" || arg == "--ctx-size") && i + 1 < argc) { n_ctx = std::atoi(argv[++i]); }
        else if (arg == "-ngl" && i + 1 < argc) { n_gpu_layers = std::atoi(argv[++i]); }
        else if (arg == "--no-tts") { use_tts = false; }
        else if (arg == "--omni") { media_type = 2; }
        else if (arg == "--vision-backend" && i + 1 < argc) {
            vision_backend = argv[++i];
            if (vision_backend != "metal" && vision_backend != "coreml") {
                fprintf(stderr, "Error: --vision-backend must be 'metal' or 'coreml', got '%s'\n", vision_backend.c_str());
                return 1;
            }
        }
        else if (arg == "--vision-coreml" && i + 1 < argc) {
            vision_coreml_model_path = argv[++i];

            vision_backend = "coreml";
        }
        else if (arg == "-o" && i + 1 < argc) { output_dir = argv[++i]; }
        else if (arg == "--test" && i + 2 < argc) {
            run_test = true;
            test_prefix = argv[++i];
            test_count = std::atoi(argv[++i]);
        }
        else if (arg == "--stream-interval" && i + 1 < argc) {
            stream_interval_ms = std::atoi(argv[++i]);
        }
        else if (arg == "--temp" && i + 1 < argc) { temp = (float) std::atof(argv[++i]); }
        else if (arg == "--top-k" && i + 1 < argc) { top_k = std::atoi(argv[++i]); }
        else if (arg == "--top-p" && i + 1 < argc) { top_p = (float) std::atof(argv[++i]); }
        else if (arg == "--repeat-penalty" && i + 1 < argc) { repeat_penalty = (float) std::atof(argv[++i]); }
        else if (arg == "--repeat-last-n" && i + 1 < argc) { repeat_last_n = std::atoi(argv[++i]); }
        else if (arg == "--max-slice-nums" && i + 1 < argc) { g_slice_nums = std::atoi(argv[++i]); }
        else if (arg == "--force-listen" && i + 1 < argc) { force_listen = std::atoi(argv[++i]); }
        else if (arg == "--max-speak-tokens" && i + 1 < argc) { max_speak_tokens = std::atoi(argv[++i]); }
        else if (arg == "--window-mode" && i + 1 < argc) { window_mode = argv[++i]; }
        else if (arg == "--window-high" && i + 1 < argc) { window_high = std::atoi(argv[++i]); }
        else if (arg == "--window-low" && i + 1 < argc) { window_low = std::atoi(argv[++i]); }
        else if (arg == "--ctx-units" && i + 1 < argc) { ctx_units = std::atoi(argv[++i]); }
        else if (arg == "--ctx-prev" && i + 1 < argc) { ctx_prev = std::atoi(argv[++i]); }
        else if (arg == "--text-sink" && i + 1 < argc) { text_sink = std::atoi(argv[++i]); }
        else if (arg == "--text-window" && i + 1 < argc) { text_window = std::atoi(argv[++i]); }
        else if (arg == "--moe-slot-bank" && i + 1 < argc) { moe_slot_bank = std::atoi(argv[++i]); }
        else {
            fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            show_usage(argv[0]);
            return 1;
        }
    }

    if (run_test && test_count <= 0) {
        fprintf(stderr, "Error: --test requires a positive chunk count\n");
        return 1;
    }
    if (llm_path.empty()) {
        fprintf(stderr, "Error: -m <llm_model_path> is required\n\n");
        show_usage(argv[0]);
        return 1;
    }

#if defined(_WIN32)
    signal(SIGINT, sigint_handler);
#elif defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = sigint_handler;
    sigemptyset(&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
#endif


    TestModelPaths paths = resolve_model_paths(llm_path);
    if (!vision_path_override.empty()) paths.vision = vision_path_override;
    if (!audio_path_override.empty()) paths.audio = audio_path_override;
    if (!tts_path_override.empty()) paths.tts = tts_path_override;
    if (!projector_path_override.empty()) paths.projector = projector_path_override;

    if (!vision_coreml_model_path.empty()) paths.vision_coreml = vision_coreml_model_path;

    printf("=== Duplex Test ===\n");
    printf("  LLM:    %s\n", paths.llm.c_str());
    printf("  Vision: %s (backend=%s)\n", paths.vision.c_str(), vision_backend.c_str());
    printf("  Audio:  %s\n", paths.audio.c_str());
    printf("  TTS:    %s (use_tts=%d)\n", paths.tts.c_str(), use_tts ? 1 : 0);
    if (vision_backend == "coreml") {
        const bool ok = file_exists(paths.vision_coreml);
        printf("  CoreML: %s %s\n", paths.vision_coreml.c_str(), ok ? "[OK]" : "[NOT FOUND]");
    }

    if (!file_exists(paths.llm))   { fprintf(stderr, "Error: LLM not found\n");   return 1; }
    if (!file_exists(paths.audio)) { fprintf(stderr, "Error: Audio not found\n"); return 1; }
    if (media_type == 2 && !file_exists(paths.vision)) {
        fprintf(stderr, "Error: Vision model not found: %s\n", paths.vision.c_str());
        return 1;
    }
    if (use_tts && !file_exists(paths.tts)) {
        fprintf(stderr, "Error: TTS not found: %s (use --no-tts for text only)\n", paths.tts.c_str());
        return 1;
    }
    if (use_tts && !projector_path_override.empty() && !file_exists(paths.projector)) {
        fprintf(stderr, "Error: Projector not found: %s\n", paths.projector.c_str());
        return 1;
    }


    common_params params;
    params.model.path = paths.llm;
    params.vpm_model = paths.vision;
    params.apm_model = paths.audio;
    params.tts_model = paths.tts;
    params.projector_model = projector_path_override;
    params.n_ctx = n_ctx;
    params.n_gpu_layers = n_gpu_layers;
    if (moe_slot_bank > 0) {
        params.moe_slot_bank = moe_slot_bank;
    }
    if (vision_backend == "coreml") {
        params.vision_coreml_model_path = paths.vision_coreml;
    }
    // TRT vision: auto-derive engine path from vision GGUF
    if (params.vision_trt_engine_path.empty() && !params.vpm_model.empty()) {
        std::string trt_path = params.vpm_model;
        size_t pos = trt_path.rfind(".gguf");
        if (pos != std::string::npos) {
            trt_path.replace(pos, 5, ".plan");
        }
        std::ifstream ft(trt_path, std::ios::binary);
        if (ft.good()) {
            params.vision_trt_engine_path = trt_path;
        }
    }



    {
        const char * seed_env = std::getenv("OMNI_SAMPLER_SEED");
        uint32_t     seed     = seed_env ? (uint32_t) std::strtoul(seed_env, nullptr, 10) : 42u;
        params.sampling.seed  = seed;
        printf("  Sampler seed: %u (env OMNI_SAMPLER_SEED to override)\n", seed);
    }

    params.sampling.temp           = temp;
    params.sampling.top_k          = top_k;
    params.sampling.top_p          = top_p;
    params.sampling.penalty_repeat = repeat_penalty;
    params.sampling.penalty_last_n = repeat_last_n;
    if (window_mode == "context") {
        params.kv_unified = true;
        params.n_parallel = 2;  // -> llama cparams.n_seq_max
    }
    printf("  Sampling: temp=%.2f top_k=%d top_p=%.2f repeat_penalty=%.2f repeat_last_n=%d\n",
           temp, top_k, top_p, repeat_penalty, repeat_last_n);

    std::string tts_bin_dir = get_parent_dir(paths.tts);

    common_init();

    auto ctx_omni = omni_init(&params, media_type, use_tts, tts_bin_dir,
                              /*tts_gpu_layers=*/-1, /*token2wav_device=*/token2wav_device,
                              /*duplex_mode=*/true,
                              /*existing_model=*/nullptr, /*existing_ctx=*/nullptr,
                              /*base_output_dir=*/output_dir, omni::OmniVersion::Auto,
                              /*fc_mode=*/false, t2w_dir, t2w_steps);
    if (ctx_omni == nullptr) {
        fprintf(stderr, "Error: Failed to initialize omni context\n");
        return 1;
    }
    if (use_tts && !ctx_omni->token2wav_initialized && !ctx_omni->use_python_token2wav) {
        fprintf(stderr, "Error: TTS requested, but Token2Wav failed to initialize\n");
        omni_free(ctx_omni);
        return 1;
    }
    ctx_omni->async = true;
    ctx_omni->ref_audio_path = ref_audio_path;
    ctx_omni->sliding_window_config.mode = window_mode;
    if (window_high > 0) ctx_omni->sliding_window_config.high_water_tokens = window_high;
    if (window_low  > 0) ctx_omni->sliding_window_config.low_water_tokens  = window_low;
    if (ctx_units   > 0) ctx_omni->sliding_window_config.context_max_units = ctx_units;
    if (ctx_prev    > 0) ctx_omni->sliding_window_config.context_previous_max_tokens = ctx_prev;
    if (text_sink   >= 0) ctx_omni->sliding_window_config.text_sink = text_sink;
    if (text_window >= 0) ctx_omni->sliding_window_config.text_sliding_window = text_window;
    if (force_listen >= 0)     ctx_omni->force_listen_count = force_listen;
    if (max_speak_tokens >= 2) ctx_omni->max_new_speak_tokens_per_chunk = max_speak_tokens;

    const std::string default_prefix = "tools/omni/assets/test_case/audio_test_case/audio_test_case_";
    bool ok = duplex_test_case(ctx_omni, run_test ? test_prefix : default_prefix,
                               run_test ? test_count : 2, stream_interval_ms, g_pcm_push);


    if (ok && !omni_duplex_drain_tts_audio(ctx_omni)) {
        fprintf(stderr, "Error: timed out draining TTS audio\n");
        ok = false;
    }
    if (ok && use_tts && ctx_omni->audio_failed.load()) {
        fprintf(stderr, "Error: TTS/T2W audio pipeline failed\n");
        ok = false;
    }
    llama_perf_context_print(ctx_omni->ctx_llama);
    omni_free(ctx_omni);

    printf("\n=== Duplex test %s ===\n", ok ? "finished" : "failed");
    return ok ? 0 : 1;
}
