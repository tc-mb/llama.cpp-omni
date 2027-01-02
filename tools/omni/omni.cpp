#include "omni-impl.h"
#include "duplex-phase.h"
#include "vision.h"
#include "audition.h"
#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <mach/mach.h>
#include <os/proc.h>
#endif

#include "omni.h"
#include "tts-head.h"
#include "o5-sampling.h"
#include "token2wav/token2wav-impl.h"

#include "llama.h"
#include "src/llama-ext.h"
#include "common/common.h"
#include "common/sampling.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <optional>
#include <cctype>

// kv_surgery canvas realign reads the full-attention cache (collect_seq_thw /
// realign_seq_canvas_keys). The KV dump helper is not ported.
#include "src/llama-memory.h"
#include "src/llama-memory-hybrid.h"
#include "src/llama-memory-hybrid-iswa.h"
#include "src/llama-kv-cache.h"
#include "src/llama-kv-cache-iswa.h"

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#include <iostream>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>
#include <set>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <future>
#include <unordered_map>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <chrono>
#include <cmath>
#include <sstream>
#include <random>
#include <cstdarg>
#include <signal.h>

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
    #define NOMINMAX
    #endif
    #include <windows.h>
    #include <direct.h>
    #include <io.h>
    #include <process.h>
    #include <sys/stat.h>
    #include <sys/types.h>
    // Windows compatibility macros
    #define popen  _popen
    #define pclose _pclose
    #define unlink _unlink
    #define stat   _stat
    #define S_IFDIR _S_IFDIR
#else
    #include <sys/time.h>
    #include <sys/stat.h>
    #include <sys/types.h>
    #include <sys/wait.h>
    #include <unistd.h>
    #include <dirent.h>
    #include <fcntl.h>
#endif

// ============================================================
// Cross-platform helper: recursive directory creation
// Replaces "mkdir -p" shell command for Windows compatibility
// ============================================================
static bool cross_platform_mkdir_p(const std::string& path) {
    if (path.empty()) return false;
    
    std::string normalized = path;
#ifdef _WIN32
    for (char& c : normalized) {
        if (c == '/') c = '\\';
    }
    size_t pos = 0;
    if (normalized.size() >= 2 && normalized[1] == ':') {
        pos = 2;
        if (normalized.size() > 2 && normalized[2] == '\\') pos = 3;
    }
    while (pos < normalized.size() && normalized[pos] == '\\') pos++;
    
    while (pos < normalized.size()) {
        pos = normalized.find('\\', pos);
        if (pos == std::string::npos) pos = normalized.size();
        std::string sub = normalized.substr(0, pos);
        if (!sub.empty()) {
            struct _stat info;
            if (_stat(sub.c_str(), &info) != 0) {
                if (_mkdir(sub.c_str()) != 0 && errno != EEXIST) {
                    return false;
                }
            }
        }
        if (pos < normalized.size()) pos++;
    }
    return true;
#else
    for (char& c : normalized) {
        if (c == '\\') c = '/';
    }
    size_t pos = 0;
    if (!normalized.empty() && normalized[0] == '/') pos = 1;
    while (pos < normalized.size()) {
        pos = normalized.find('/', pos);
        if (pos == std::string::npos) pos = normalized.size();
        std::string sub = normalized.substr(0, pos);
        if (!sub.empty()) {
            struct stat info;
            if (::stat(sub.c_str(), &info) != 0) {
                if (mkdir(sub.c_str(), 0755) != 0 && errno != EEXIST) {
                    return false;
                }
            }
        }
        if (pos < normalized.size()) pos++;
    }
    return true;
#endif
}

static bool start_python_t2w_service(struct omni_context * ctx_omni);
static void stop_python_t2w_service(struct omni_context * ctx_omni);
static bool send_python_t2w_command(struct omni_context * ctx_omni, const std::string& cmd_json, std::string& response);
static bool init_python_t2w_model(struct omni_context * ctx_omni, const std::string& device);
static bool set_python_t2w_ref_audio(struct omni_context * ctx_omni, const std::string& ref_audio_path);
static bool process_python_t2w_tokens(struct omni_context * ctx_omni, const std::vector<int32_t>& tokens, bool last_chunk, const std::string& output_path, double& inference_time_ms, double& audio_duration);
static bool reset_python_t2w_cache(struct omni_context * ctx_omni);

static bool read_wav_pcm16_data(const std::string & wav_path, std::vector<int16_t> & pcm) {
    FILE * f = fopen(wav_path.c_str(), "rb");
    if (!f) {
        return false;
    }

    auto read_u32_le = [](FILE * fp, uint32_t & out) {
        unsigned char b[4];
        if (fread(b, 1, 4, fp) != 4) {
            return false;
        }
        out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) |
              ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
        return true;
    };

    char riff[4];
    char wave[4];
    uint32_t riff_size = 0;
    if (fread(riff, 1, 4, f) != 4 || !read_u32_le(f, riff_size) ||
        fread(wave, 1, 4, f) != 4 || memcmp(riff, "RIFF", 4) != 0 ||
        memcmp(wave, "WAVE", 4) != 0) {
        fclose(f);
        return false;
    }
    (void) riff_size;

    while (true) {
        char chunk_id[4];
        uint32_t chunk_size = 0;
        if (fread(chunk_id, 1, 4, f) != 4 || !read_u32_le(f, chunk_size)) {
            break;
        }
        if (memcmp(chunk_id, "data", 4) == 0) {
            const size_t n_samples = chunk_size / sizeof(int16_t);
            pcm.assign(n_samples, 0);
            size_t n_read = fread(pcm.data(), sizeof(int16_t), n_samples, f);
            pcm.resize(n_read);
            fclose(f);
            return !pcm.empty();
        }
        long skip = (long)chunk_size + (chunk_size & 1u);
        if (fseek(f, skip, SEEK_CUR) != 0) {
            break;
        }
    }

    fclose(f);
    return false;
}


//
// Forward declarations
//
void print_with_timestamp(const char* format, ...);

// 
// 
// 
// 
//
//   CHUNK_EOS_TOKEN_ID = 128261
//   CHUNK_TTS_EOS_TOKEN_ID = 128268
//   TURN_EOS_TOKEN_ID = 128260
//   LISTEN_TOKEN_ID = 128267
//   SPEAK_TOKEN_ID = 128266

enum class OmniTokenType {
    NORMAL,
    SPEAK,
    LISTEN,
    CHUNK_EOS,
    CHUNK_TTS_EOS,
    TURN_EOS,
    TTS_EOS,
    EOS
};

static OmniTokenType get_token_type(struct omni_context * ctx, llama_token token) {
    if (token == ctx->special_token_speak) {
        return OmniTokenType::SPEAK;
    } else if (token == ctx->special_token_listen) {
        return OmniTokenType::LISTEN;
    } else if (token == ctx->special_token_chunk_eos) {
        return OmniTokenType::CHUNK_EOS;
    } else if (token == ctx->special_token_chunk_tts_eos) {
        return OmniTokenType::CHUNK_TTS_EOS;
    } else if (token == ctx->special_token_turn_eos) {
        return OmniTokenType::TURN_EOS;
    } else if (token == ctx->special_token_tts_eos) {
        return OmniTokenType::TTS_EOS;
    } else if (token == ctx->special_token_eos) {
        return OmniTokenType::EOS;
    }
    return OmniTokenType::NORMAL;
}

static bool is_end_token(struct omni_context * ctx, llama_token token) {
    OmniTokenType type = get_token_type(ctx, token);
    
    if (ctx->duplex_mode) {
        return 
            type == OmniTokenType::LISTEN ||
            type == OmniTokenType::CHUNK_EOS ||
            type == OmniTokenType::CHUNK_TTS_EOS;
    } else {
        // Python (ChunkPrefillChunkGenerate): terminators=["<|tts_eos|>", "<|im_end|>", "</s>"]
        return type == OmniTokenType::TTS_EOS ||      // <|tts_eos|>
               type == OmniTokenType::EOS;
    }
}

static bool is_chunk_end_token(struct omni_context * ctx, llama_token token) {
    OmniTokenType type = get_token_type(ctx, token);
    return type == OmniTokenType::CHUNK_EOS || 
           type == OmniTokenType::CHUNK_TTS_EOS;
}

static const char * get_token_type_name(OmniTokenType type) {
    switch (type) {
        case OmniTokenType::NORMAL:        return "NORMAL";
        case OmniTokenType::SPEAK:         return "SPEAK";
        case OmniTokenType::LISTEN:        return "LISTEN";
        case OmniTokenType::CHUNK_EOS:     return "CHUNK_EOS";
        case OmniTokenType::CHUNK_TTS_EOS: return "CHUNK_TTS_EOS";
        case OmniTokenType::TURN_EOS:      return "TURN_EOS";
        case OmniTokenType::TTS_EOS:       return "TTS_EOS";
        case OmniTokenType::EOS:           return "EOS";
        default:                           return "UNKNOWN";
    }
}

//
// omni structure
//
struct unit_buffer {
    std::vector<float> buffer;
    std::string text;
    bool completed = false;
    int unit_n_past = 0;
    float duration;
};

struct omni_output {
    std::vector<unit_buffer *> output;
    int idx;
};

struct LLMOut {
    uint64_t audio_generation = 0;
    std::string text;
    int round_idx = -1;
    bool llm_finish = false;
    std::string debug_dir;
    std::vector<llama_token> token_ids;
    std::vector<float> hidden_states;
    int n_embd = 0;
    
    bool is_end_of_turn = false;
    // O5 duplex: the unit ended with <|listen|>.
    bool is_listen = false;
};

 struct TTSThreadInfo{
    // A reset can complete while an old unit is still sampling its next token.
    std::atomic<uint64_t> audio_generation{0};
    std::atomic<bool> processing{false};
    const int MAX_QUEUE_SIZE;
    std::queue<LLMOut*> queue;
    std::mutex mtx;
    std::condition_variable cv;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;
    int n_past = 0;

    TTSThreadInfo(int maxQueueSize) : MAX_QUEUE_SIZE(maxQueueSize) {}
};

// One consumer per stage. Claim work under the dequeue lock and keep it visible
// to drain until the last downstream enqueue or failure notification.
template<class Stage>
struct AudioWork {
    Stage & stage;
    explicit AudioWork(Stage & s) : stage(s) { stage.processing.store(true); }
    AudioWork(const AudioWork &) = delete;
    ~AudioWork() {
        {
            std::lock_guard<std::mutex> lock(stage.mtx);
            stage.processing.store(false);
        }
        stage.cv.notify_all();
    }
};

void omni_abort_audio(omni_context * ctx) {
    if (!ctx) { return; }
    if (ctx->tts_thread_info) { ++ctx->tts_thread_info->audio_generation; }
    ctx->break_event.store(true);
    if (ctx->t2w_thread_info) { ctx->t2w_thread_info->cv.notify_all(); }
    if (ctx->tts_thread_info) { ctx->tts_thread_info->cv.notify_all(); }
}

static void kv_cache_slide_window(struct omni_context* ctx_omni, common_params* params, int chunk_size);

//
// omni mtmd embed
//
// Embedding positions: one entry per RoPE section (section-major).
static std::vector<llama_pos> make_embd_positions(const llama_context * ctx, int n_eval, llama_pos start) {
    const uint32_t n_dims = llama_n_pos_per_embd(llama_get_model(ctx));
    std::vector<llama_pos> pos((size_t) n_eval * n_dims, 0);
    for (uint32_t d = 0; d < n_dims; d++) {
        for (int j = 0; j < n_eval; j++) {
            pos[(size_t) d * n_eval + j] = start + j;
        }
    }
    return pos;
}

bool omni_eval_embed(llama_context * ctx_llama, const struct omni_embed * omni_embed, int n_batch, int * n_past) {
    int n_embd  = llama_n_embd(llama_get_model(ctx_llama));

    for (int i = 0; i < omni_embed->n_pos; i += n_batch) {
        int n_eval = omni_embed->n_pos - i;
        if (n_eval > n_batch) {
            n_eval = n_batch;
        }
        llama_batch batch = {};
        batch.n_tokens = int32_t(n_eval);
        batch.embd     = (omni_embed->embed + i*n_embd);
        std::vector<llama_pos> pos_vec = make_embd_positions(ctx_llama, n_eval, *n_past);
        batch.pos = pos_vec.data();
        
        if (llama_decode(ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval\n", __func__);
            return false;
        }
        *n_past += n_eval;
    }
    return true;
}

// Per-thread prefill timing split into KV slide and decode.
struct omni_prefill_prof {
    double slide_ms  = 0.0;
    double decode_ms = 0.0;
    int    n_calls   = 0;
    // Actual tokens fed to the graph; differs from the n_past delta under M-RoPE.
    int    n_tokens  = 0;
};
static thread_local omni_prefill_prof g_prefill_prof;

static inline double omni_prof_now_ms() {
    using clk = std::chrono::high_resolution_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

bool prefill_with_emb(struct omni_context * ctx_omni, common_params * params, float* embed, int n_pos, int n_batch, int*n_past) {
    const double t_slide = omni_prof_now_ms();
    kv_cache_slide_window(ctx_omni, params, n_pos);
    g_prefill_prof.slide_ms += omni_prof_now_ms() - t_slide;
    
    int n_embd  = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
    for (int i = 0; i < n_pos; i += n_batch) {
        int n_eval = n_pos - i;
        if (n_eval > n_batch) {
            n_eval = n_batch;
        }
        llama_batch batch = {};
        batch.n_tokens = int32_t(n_eval);
        batch.embd     = (embed + i*n_embd);
        std::vector<llama_pos> pos_vec = make_embd_positions(ctx_omni->ctx_llama, n_eval, *n_past);
        batch.pos = pos_vec.data();

        const double t_dec = omni_prof_now_ms();
        if (llama_decode(ctx_omni->ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval\n", __func__);
            return false;
        }
        g_prefill_prof.decode_ms += omni_prof_now_ms() - t_dec;
        *n_past += n_eval;
        g_prefill_prof.n_calls++;
        g_prefill_prof.n_tokens += n_eval;
    }
    return true;
}

static bool prefill_with_emb_pos(struct omni_context * ctx_omni, common_params * params, float * embed, int n_pos,
                                 const std::vector<llama_pos> & pt, const std::vector<llama_pos> & py,
                                 const std::vector<llama_pos> & px, bool do_slide = true) {
    if (n_pos == 0) return true;
    if (do_slide) {
        const double t_slide = omni_prof_now_ms();
        kv_cache_slide_window(ctx_omni, params, n_pos);
        g_prefill_prof.slide_ms += omni_prof_now_ms() - t_slide;
    }
    const int n_embd  = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
    const int n_batch = params->n_batch;
    for (int i = 0; i < n_pos; i += n_batch) {
        const int n_eval = std::min(n_batch, n_pos - i);
        std::vector<llama_pos> pos((size_t) n_eval * 4, 0);
        for (int j = 0; j < n_eval; j++) {
            pos[j]              = pt[i + j];
            pos[n_eval + j]     = py[i + j];
            pos[2 * n_eval + j] = px[i + j];
        }
        llama_batch batch = {};
        batch.n_tokens = n_eval;
        batch.embd     = embed + (size_t) i * n_embd;
        batch.pos      = pos.data();
        const double t_dec = omni_prof_now_ms();
        if (llama_decode(ctx_omni->ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval\n", __func__);
            return false;
        }
        g_prefill_prof.decode_ms += omni_prof_now_ms() - t_dec;
        g_prefill_prof.n_calls++;
        g_prefill_prof.n_tokens += n_eval;
    }
    return true;
}

bool prefill_emb_with_hidden(struct omni_context * ctx_omni, common_params * params, float* embed, int n_pos, int n_batch, int* n_past, float *& hidden_states) {
    if (n_pos == 0) {
        hidden_states = nullptr;
        return true;
    }

    kv_cache_slide_window(ctx_omni, params, n_pos);

    int n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));

    hidden_states = (float *)malloc(n_pos * n_embd * sizeof(float));
    if (hidden_states == nullptr) {
        LOG_ERR("%s : failed to allocate memory for hidden_states\n", __func__);
        return false;
    }

    int tokens_processed = 0;

    for (int i = 0; i < n_pos; i += n_batch) {
        int n_eval = n_pos - i;
        if (n_eval > n_batch) {
            n_eval = n_batch;
        }

        llama_batch batch = {};
        batch.n_tokens = int32_t(n_eval);
        batch.embd     = (embed + i * n_embd);
        std::vector<llama_pos> pos_vec = make_embd_positions(ctx_omni->ctx_llama, n_eval, *n_past);
        batch.pos = pos_vec.data();

        llama_set_embeddings(ctx_omni->ctx_llama, true);

        if (llama_decode(ctx_omni->ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval\n", __func__);
            llama_set_embeddings(ctx_omni->ctx_llama, false);
            free(hidden_states);
            hidden_states = nullptr;
            return false;
        }

        float * emb = llama_get_embeddings(ctx_omni->ctx_llama);
        if (emb != nullptr) {
            memcpy(hidden_states + tokens_processed * n_embd, emb, n_eval * n_embd * sizeof(float));
        }

        llama_set_embeddings(ctx_omni->ctx_llama, false);

        *n_past += n_eval;
        tokens_processed += n_eval;
    }
    return true;
}

static bool load_file_to_bytes(const char* path, unsigned char** bytesOut, long *sizeOut) {
    auto file = fopen(path, "rb");
    if (file == NULL) {
        LOG_ERR("%s: can't read file %s\n", __func__, path);
        return false;
    }

    fseek(file, 0, SEEK_END);
    auto fileSize = ftell(file);
    fseek(file, 0, SEEK_SET);

    auto buffer = (unsigned char *)malloc(fileSize); // Allocate memory to hold the file data
    if (buffer == NULL) {
        LOG_ERR("%s: failed to alloc %ld bytes for file %s\n", __func__, fileSize, path);
        perror("Memory allocation error");
        fclose(file);
        return false;
    }
    errno = 0;
    size_t ret = fread(buffer, 1, fileSize, file); // Read the file into the buffer
    if (ferror(file)) {
        die_fmt("read error: %s", strerror(errno));
    }
    if (ret != (size_t) fileSize) {
        die("unexpectedly reached end of file");
    }
    fclose(file); // Close the file

    *bytesOut = buffer;
    *sizeOut = fileSize;
    return true;
}

void omni_embed_free(struct omni_embed * embed) {
    free(embed->embed);
    free(embed);
}

static std::pair<int, int> omni_llm_grid(int n_tokens, int grid_h, int grid_w) {
    if (n_tokens <= 0 || grid_h <= 0 || grid_w <= 0) return {0, 0};
    const long total = (long) grid_h * grid_w;
    if (total == n_tokens) return {grid_h, grid_w};
    if (total < n_tokens) return {0, 0};
    const int factor = (int) std::lround(std::sqrt((double) total / n_tokens));
    if (factor > 0 && grid_h % factor == 0 && grid_w % factor == 0) {
        const int h = grid_h / factor, w = grid_w / factor;
        if (h * w == n_tokens) return {h, w};
    }
    const double ratio = (double) grid_h / grid_w;
    const int w = std::max(1, (int) std::lround(std::sqrt(n_tokens / ratio)));
    const int hh = n_tokens / w;
    if (hh * w == n_tokens && hh > 0) return {hh, w};
    return {0, 0};
}

static bool encode_image_with_vision_chunks(vision_ctx * ctx_vision, int n_threads, const vision_image_u8 * img,
                                            std::vector<std::vector<float>> & vision_chunks,
                                            std::vector<std::pair<int, int>> * grids = nullptr) {
    const int64_t t_img_enc_start_us = ggml_time_us();
    vision_image_plan plan;
    if (!vision_image_packed_encode(ctx_vision, n_threads, img, vision_chunks, &plan)) {
        LOG_ERR("%s: unable to preprocess/encode image\n", __func__);
        vision_chunks.clear();
        return false;
    }
    const int n_total = (int) plan.chunks.size();
    if (grids) {
        grids->clear();
        for (const auto & c : plan.chunks) {
            grids->push_back(omni_llm_grid(c.tokens_out, c.ny, c.nx));
        }
        // trailing entry: slice layout (rows, cols) of the frame, (0, 0) when unsliced
        grids->push_back({plan.grid_y, plan.grid_x});
    }

    const int64_t t_img_enc_end_us = ggml_time_us();
    float t_img_enc_ms = (t_img_enc_end_us - t_img_enc_start_us) / 1000.0;
    LOG_INF("\n%s: packed image encoded in %8.2f ms by vision (%d chunks, %d total tokens, grid: %dx%d)\n",
            __func__, t_img_enc_ms, n_total, plan.total_tokens_out, plan.grid_x, plan.grid_y);
    return true;
}

void omni_bench_vision(struct vision_ctx * ctx_vision, int n_threads, const char * image_path) {
    unsigned char * image_bytes;
    long image_bytes_length;
    if (!load_file_to_bytes(image_path, &image_bytes, &image_bytes_length)) {
        LOG_ERR("bench: failed to load %s\n", image_path);
        return;
    }
    vision_image_u8 * img = vision_image_u8_init();
    if (!vision_image_load_from_bytes(image_bytes, image_bytes_length, img)) {
        vision_image_u8_free(img);
        free(image_bytes);
        LOG_ERR("bench: can't load image\n");
        return;
    }
    free(image_bytes);

    const int n_embd = vision_n_mmproj_embd(ctx_vision);
    const int bench_runs = 3;

    LOG_INF("\n================================================================\n");
    LOG_INF("  Vision Encoding Benchmark: Legacy Serial vs Packed\n");
    LOG_INF("================================================================\n");
    LOG_INF("Image: %s\n", image_path);
    LOG_INF("Bench runs per config: %d\n\n", bench_runs);

    struct bench_result {
        int max_slice_cfg;
        int actual_slices;
        int grid_x, grid_y;
        double serial_ms;
        double packed_ms;
        double speedup;
        double max_diff;
        double avg_diff;
    };
    std::vector<bench_result> results;

    const int slice_configs[] = {1, 2, 3, 4, 6, 8, 9, 12, 16, 20, 25, 30, 36};
    const int n_configs = sizeof(slice_configs) / sizeof(slice_configs[0]);

    // warmup both paths with 1 slice
    vision_set_max_slice_nums(ctx_vision, 1);
    {
        std::vector<std::vector<float>> tmp_chunks;
        vision_image_packed_encode(ctx_vision, n_threads, img, tmp_chunks);
        vision_image_f32_batch warm;
        if (vision_image_preprocess(ctx_vision, img, &warm) && !warm.entries.empty()) {
            const int warm_tokens = vision_n_output_tokens_for_image(ctx_vision, warm.entries[0].get());
            std::vector<float> tmp((size_t) n_embd * warm_tokens);
            vision_image_encode(ctx_vision, n_threads, warm.entries[0].get(), tmp.data());
        }
    }

    for (int ci = 0; ci < n_configs; ci++) {
        const int max_s = slice_configs[ci];
        vision_set_max_slice_nums(ctx_vision, max_s);

        // --- legacy serial path: CPU preprocess + per-chunk GGML encode ---
        vision_image_f32_batch img_res_v;
        const int64_t t_pre_us = ggml_time_us();
        if (!vision_image_preprocess(ctx_vision, img, &img_res_v)) {
            LOG_ERR("bench: preprocess failed for max_slice=%d\n", max_s);
            continue;
        }
        const double preprocess_ms = (ggml_time_us() - t_pre_us) / 1000.0;

        const int n_total = (int) img_res_v.entries.size();
        const int n_slices = n_total - 1;
        if (n_slices < 2) {
            LOG_INF("[max_slice=%2d] grid=%dx%d => %d slice(s), preprocess %.2f ms, skipping (need >=2)\n",
                    max_s, img_res_v.grid_x, img_res_v.grid_y, n_slices, preprocess_ms);
            continue;
        }

        LOG_INF("\n--- max_slice_nums=%2d => grid=%dx%d, %d slices ---\n",
                max_s, img_res_v.grid_x, img_res_v.grid_y, n_slices);

        std::vector<std::vector<float>> serial_out(n_total);
        for (int i = 0; i < n_total; i++) {
            const int tokens = vision_n_output_tokens_for_image(ctx_vision, img_res_v.entries[i].get());
            serial_out[i].resize((size_t) n_embd * tokens);
        }
        double serial_total = 0;
        for (int r = 0; r < bench_runs; r++) {
            const int64_t t0 = ggml_time_us();
            for (int i = 0; i < n_total; i++) {
                if (!vision_image_encode(ctx_vision, n_threads, img_res_v.entries[i].get(), serial_out[i].data())) {
                    LOG_ERR("  serial encode failed on chunk %d\n", i);
                    break;
                }
            }
            const double ms = (ggml_time_us() - t0) / 1000.0;
            serial_total += ms;
            LOG_INF("  serial  run %d: %8.2f ms\n", r, ms);
        }
        const double serial_encode_ms = serial_total / bench_runs;

        // --- packed path: preprocess + one packed forward ---
        std::vector<std::vector<float>> packed_chunks;
        vision_image_plan plan;
        double packed_total = 0;
        for (int r = 0; r < bench_runs; r++) {
            const int64_t t0 = ggml_time_us();
            if (!vision_image_packed_encode(ctx_vision, n_threads, img, packed_chunks, &plan)) {
                LOG_ERR("  packed encode failed\n");
                break;
            }
            const double ms = (ggml_time_us() - t0) / 1000.0;
            packed_total += ms;
            LOG_INF("  packed  run %d: %8.2f ms\n", r, ms);
        }
        const double packed_ms = packed_total / bench_runs;

        bench_result br;
        br.max_slice_cfg = max_s;
        br.actual_slices = n_slices;
        br.grid_x = img_res_v.grid_x;
        br.grid_y = img_res_v.grid_y;
        br.serial_ms = preprocess_ms + serial_encode_ms;
        br.packed_ms = packed_ms;
        br.speedup = packed_ms > 0 ? br.serial_ms / packed_ms : 0.0;

        // --- correctness: legacy serial vs packed, all chunks ---
        double max_d = 0, sum_d = 0;
        size_t n_vals = 0;
        if ((int) packed_chunks.size() != n_total) {
            LOG_WRN("  diff skipped: chunk count legacy=%d packed=%zu\n", n_total, packed_chunks.size());
        } else {
            for (int i = 0; i < n_total; i++) {
                const size_t sz = std::min(serial_out[i].size(), packed_chunks[i].size());
                if (serial_out[i].size() != packed_chunks[i].size()) {
                    LOG_WRN("  chunk %d size mismatch: legacy=%zu packed=%zu\n",
                            i, serial_out[i].size(), packed_chunks[i].size());
                }
                for (size_t j = 0; j < sz; j++) {
                    const double d = std::abs((double) serial_out[i][j] - (double) packed_chunks[i][j]);
                    if (d > max_d) max_d = d;
                    sum_d += d;
                }
                n_vals += sz;
            }
        }
        br.max_diff = max_d;
        br.avg_diff = n_vals ? sum_d / (double) n_vals : 0.0;

        LOG_INF("  => serial=%7.1f ms (pre %.2f + enc %.2f)  packed=%7.1f ms  speedup=%.2fx  max_diff=%.3e avg_diff=%.3e\n",
                br.serial_ms, preprocess_ms, serial_encode_ms, br.packed_ms, br.speedup,
                br.max_diff, br.avg_diff);
        results.push_back(br);
    }
    vision_image_u8_free(img);

    // === summary table ===
    LOG_INF("\n\n================================================================\n");
    LOG_INF("                      SUMMARY TABLE\n");
    LOG_INF("================================================================\n");
    LOG_INF("%-6s %-6s %-8s %-12s %-12s %-8s %-12s %-12s\n",
            "MaxS", "Grid", "Slices", "Serial(ms)", "Packed(ms)", "Speedup", "MaxDiff", "AvgDiff");
    LOG_INF("%-6s %-6s %-8s %-12s %-12s %-8s %-12s %-12s\n",
            "------", "------", "--------", "------------", "------------", "--------",
            "------------", "------------");
    for (auto & r : results) {
        char grid_str[16];
        snprintf(grid_str, sizeof(grid_str), "%dx%d", r.grid_x, r.grid_y);
        LOG_INF("%-6d %-6s %-8d %-12.1f %-12.1f %-8.2f %-12.3e %-12.3e\n",
                r.max_slice_cfg, grid_str, r.actual_slices,
                r.serial_ms, r.packed_ms, r.speedup, r.max_diff, r.avg_diff);
    }
    LOG_INF("================================================================\n\n");
}

static bool encode_image_with_vision(vision_ctx * ctx_vision, int n_threads, const vision_image_u8 * img, float * image_embd, int * n_img_pos) {
    std::vector<std::vector<float>> vision_chunks;
    if (!encode_image_with_vision_chunks(ctx_vision, n_threads, img, vision_chunks)) {
        return false;
    }
    
    int n_embd = vision_n_mmproj_embd(ctx_vision);
    int n_img_pos_out = 0;
    
    for (size_t i = 0; i < vision_chunks.size(); i++) {
        const int n_tokens = (int)vision_chunks[i].size() / n_embd;  // per-chunk (O5 grids vary)
        std::memcpy(image_embd + n_img_pos_out * n_embd, vision_chunks[i].data(), n_embd * n_tokens * sizeof(float));
        n_img_pos_out += n_tokens;
    }
    *n_img_pos = n_img_pos_out;
    LOG_INF("%s: image embedding created: %d tokens from %d chunks\n", __func__, *n_img_pos, (int)vision_chunks.size());
    
    return true;
}

static constexpr int     kMaxVisionImageDim = 16384;
static constexpr int64_t kMaxVisionPixels   = 64LL * 1024 * 1024;

static void build_vision_image_from_data(const stbi_uc * data, int nx, int ny, vision_image_u8 * img) {
    img->nx = nx;
    img->ny = ny;
    img->buf.resize((size_t) 3 * (size_t) nx * (size_t) ny);
    std::memcpy(img->buf.data(), data, img->buf.size());
}

bool vision_image_load_from_bytes(const unsigned char * bytes, size_t bytes_length, struct vision_image_u8 * img) {
    if (!bytes || bytes_length == 0 || bytes_length > (size_t) std::numeric_limits<int>::max() || !img) {
        LOG_ERR("%s: invalid image buffer\n", __func__);
        return false;
    }
    int nx = 0, ny = 0, nc = 0;
    if (!stbi_info_from_memory(bytes, (int) bytes_length, &nx, &ny, &nc)) {
        LOG_ERR("%s: failed to parse image header\n", __func__);
        return false;
    }
    if (nx <= 0 || ny <= 0 || nx > kMaxVisionImageDim || ny > kMaxVisionImageDim ||
        (int64_t) nx * (int64_t) ny > kMaxVisionPixels) {
        LOG_ERR("%s: image dimensions out of bounds (%dx%d)\n", __func__, nx, ny);
        return false;
    }
    auto * data = stbi_load_from_memory(bytes, (int) bytes_length, &nx, &ny, &nc, 3);
    if (!data) {
        LOG_ERR("%s: failed to decode image bytes\n", __func__);
        return false;
    }
    if (nx <= 0 || ny <= 0 || nx > kMaxVisionImageDim || ny > kMaxVisionImageDim ||
        (int64_t) nx * (int64_t) ny > kMaxVisionPixels) {
        stbi_image_free(data);
        LOG_ERR("%s: decoded image dimensions out of bounds (%dx%d)\n", __func__, nx, ny);
        return false;
    }
    build_vision_image_from_data(data, nx, ny, img);
    stbi_image_free(data);
    return true;
}

// Serialize vision encodes per vision_ctx: a single ctx is not thread-safe, but
// different sessions' contexts do not wait for each other.
struct omni_embed * omni_image_embed_make_with_bytes(struct vision_ctx * ctx_vision, int n_threads, const unsigned char * image_bytes, int image_bytes_length) {
    std::lock_guard<std::mutex> vision_lock(vision_encode_mutex(ctx_vision));
    vision_image_u8 * img = vision_image_u8_init();
    if (!vision_image_load_from_bytes(image_bytes, image_bytes_length, img)) {
        vision_image_u8_free(img);
        LOG_ERR("%s: can't load image from bytes, is it a valid image?", __func__);
        return NULL;
    }
    std::vector<std::vector<float>> vision_chunks;
    if (!encode_image_with_vision_chunks(ctx_vision, n_threads, img, vision_chunks)) {
        vision_image_u8_free(img);
        LOG_ERR("%s: cannot encode image, aborting\n", __func__);
        return NULL;
    }
    int n_embd = vision_n_mmproj_embd(ctx_vision);
    size_t total_floats = 0;
    for (auto & chunk : vision_chunks) {
        total_floats += chunk.size();
    }
    float * image_embed = (float *)malloc(total_floats * sizeof(float));
    if (!image_embed) {
        vision_image_u8_free(img);
        LOG_ERR("Unable to allocate memory for image embeddings\n");
        return NULL;
    }
    int n_img_pos = 0;
    for (auto & chunk : vision_chunks) {
        std::memcpy(image_embed + (size_t)n_img_pos * n_embd, chunk.data(), chunk.size() * sizeof(float));
        n_img_pos += (int)chunk.size() / n_embd;
    }

    vision_image_u8_free(img);
    auto result = (omni_embed*)malloc(sizeof(omni_embed));
    result->embed = image_embed;
    result->n_pos = n_img_pos;
    return result;
}

struct omni_embed * omni_image_embed_make_with_filename(struct vision_ctx * ctx_vision, int n_threads, std::string image_path) {
    unsigned char* image_bytes;
    long image_bytes_length;
    auto loaded = load_file_to_bytes(image_path.c_str(), &image_bytes, &image_bytes_length);
    if (!loaded) {
        LOG_ERR("%s: failed to load %s\n", __func__, image_path.c_str());
        return NULL;
    }
    LOG_INF("%s: omni_image_embed_make_with_filename: %s\n", __func__, image_path.c_str());
    omni_embed *embed = omni_image_embed_make_with_bytes(ctx_vision, n_threads, image_bytes, image_bytes_length);
    free(image_bytes);

    return embed;
}

static bool omni_image_embed_make_chunks_ex(struct vision_ctx * ctx_vision, int n_threads, std::string image_path,
                                            std::vector<std::vector<float>> & vision_chunks,
                                            std::vector<std::pair<int, int>> * grids,
                                            const std::vector<uint8_t> * bytes = nullptr,
                                            const vision_image_u8 * decoded_img = nullptr);

bool omni_image_embed_make_chunks_with_filename(struct vision_ctx * ctx_vision, int n_threads, std::string image_path,
                                                 std::vector<std::vector<float>> & vision_chunks) {
    return omni_image_embed_make_chunks_ex(ctx_vision, n_threads, image_path, vision_chunks, nullptr);
}

static bool omni_image_embed_make_chunks_ex(struct vision_ctx * ctx_vision, int n_threads, std::string image_path,
                                            std::vector<std::vector<float>> & vision_chunks,
                                            std::vector<std::pair<int, int>> * grids,
                                            const std::vector<uint8_t> * bytes,
                                            const vision_image_u8 * decoded_img) {
    std::lock_guard<std::mutex> vision_lock(vision_encode_mutex(ctx_vision));
    if (decoded_img) {
        bool success = encode_image_with_vision_chunks(ctx_vision, n_threads, decoded_img, vision_chunks, grids);
        if (success) {
            LOG_INF("%s: created %d vision chunks from pre-decoded image (%dx%d)\n",
                    __func__, (int)vision_chunks.size(), decoded_img->nx, decoded_img->ny);
        }
        return success;
    }
    unsigned char * image_bytes = nullptr;
    long image_bytes_length = 0;
    if (!bytes && !load_file_to_bytes(image_path.c_str(), &image_bytes, &image_bytes_length)) {
        LOG_ERR("%s: failed to load %s\n", __func__, image_path.c_str());
        return false;
    }
    
    vision_image_u8 * img = vision_image_u8_init();
    if (!vision_image_load_from_bytes(bytes ? bytes->data() : image_bytes,
                                      bytes ? bytes->size() : image_bytes_length, img)) {
        vision_image_u8_free(img);
        free(image_bytes);
        LOG_ERR("%s: can't load image from bytes, is it a valid image?", __func__);
        return false;
    }
    free(image_bytes);
    
    bool success = encode_image_with_vision_chunks(ctx_vision, n_threads, img, vision_chunks, grids);
    vision_image_u8_free(img);
    
    if (success) {
        LOG_INF("%s: created %d vision chunks from %s\n", __func__, (int)vision_chunks.size(), image_path.c_str());
    }
    return success;
}

bool audition_read_binary_file(const char * fname, std::vector<uint8_t> * buf_res) {
    FILE * f = fopen(fname, "rb");
    if (!f) {
        LOG_ERR("Unable to open file %s: %s\n", fname, strerror(errno));
        return false;
    }
    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    fseek(f, 0, SEEK_SET);
    buf_res->resize(file_size);

    size_t n_read = fread(buf_res->data(), 1, file_size, f);
    fclose(f);
    if (n_read != (size_t)file_size) {
        LOG_ERR("Failed to read entire file %s\n", fname);
        return false;
    }

    return true;
}

struct omni_embed * omni_audio_embed_make_with_bytes(audition_ctx * ctx_audio, int n_threads, audition_audio_u8 * audio) {
    audition_audio_f32 * res_auds = audition_audio_f32_init();
    // printf("omni_audio_embed_make_with_bytes 1 :\n");
    if (!audition_audio_preprocess(ctx_audio, audio, &res_auds)) {
        LOG_ERR("%s: failed to preprocess audio file\n", __func__);
        audition_audio_f32_free(res_auds);
        return NULL;
    }
    // printf("omni_audio_embed_make_with_bytes 2 :\n");
    int n_embd = audition_n_mmproj_embd(ctx_audio);
    // The encoder's position table covers 30 s (3000 mel frames); encode longer audio in 30 s windows.
    const int max_frames = 3000;
    std::vector<float> output_buffer;
    int n_tokens = 0;
    for (int start = 0; start < res_auds->nx; start += max_frames) {
        audition_audio_f32 win;
        win.nx = std::min(max_frames, res_auds->nx - start);
        win.ny = res_auds->ny;
        win.buf.resize((size_t) win.nx * win.ny);
        for (int m = 0; m < win.ny; ++m) {
            std::copy_n(res_auds->buf.begin() + (size_t) m * res_auds->nx + start, win.nx, win.buf.begin() + (size_t) m * win.nx);
        }
        const int win_tokens = audition_n_output_tokens(ctx_audio, &win);
        if (win_tokens <= 0) {
            continue;
        }
        output_buffer.resize((size_t) n_embd * (n_tokens + win_tokens));
        if (res_auds->nx > max_frames) {
            audition_whisper_clear_kv_cache(ctx_audio);
        }
        if (!audition_audio_encode(ctx_audio, n_threads, &win, output_buffer.data() + (size_t) n_embd * n_tokens)) {
            LOG_ERR("%s: cannot encode audio, aborting\n", __func__);
            audition_audio_f32_free(res_auds);
            return NULL;
        }
        n_tokens += win_tokens;
    }
    // printf("omni_audio_embed_make_with_bytes 4 :\n");
    auto result = (omni_embed*)malloc(sizeof(omni_embed));
    result->embed = (float *)malloc(output_buffer.size() * sizeof(float));
    if (!result->embed) {
        free(result);
        audition_audio_f32_free(res_auds);
        LOG_ERR("%s: failed to allocate memory for audio embeddings\n", __func__);
        return NULL;
    }
    std::memcpy(result->embed, output_buffer.data(), output_buffer.size() * sizeof(float));
    result->n_pos = n_tokens;
    
    audition_audio_f32_free(res_auds);
    // printf("===audio embed tokens: %d %d\n", result->n_pos, ret.buf.size() / ret.n_len);
    return result;
}

struct omni_embed * omni_audio_embed_make_with_filename(struct audition_ctx * ctx_audio, int n_threads, std::string audio_path) {
    audition_audio_u8 * audio = audition_audio_u8_init();
    // printf("omni_audio_embed_make_with_filename 1 :%s\n", audio_path.c_str());
    if (!audition_read_binary_file(audio_path.c_str(), &audio->buf)) {
        LOG_ERR("%s: failed to read audio file %s\n", __func__,  audio_path.c_str());
        return NULL;
    }
    // printf("omni_audio_embed_make_with_filename 2 :%s\n", audio_path.c_str());
    omni_embed *embed = omni_audio_embed_make_with_bytes(ctx_audio, n_threads, audio);
    if (embed == NULL) {
        LOG_ERR("%s: failed to preprocess audio file, %s\n", __func__, audio_path.c_str());
    }

    audition_audio_u8_free(audio);
    // printf("omni_audio_embed_make_with_filename 3 :%s\n", audio_path.c_str());
    return embed;
}

//
// omni llm eval
//
// Duplex trace: dump trace.jsonl and tensors when OMNI_DUPLEX_TRACE_DIR is set.
// The directory is read into omni_context at init and the lock lives on the
// context; several sessions tracing at once share one directory, so this is
// only meant for single-session alignment.
static bool duplex_trace_on(const omni_context * ctx_omni) { return !ctx_omni->duplex_trace_dir.empty(); }
static void duplex_trace_line(omni_context * ctx_omni, const std::string & json) {
    if (!duplex_trace_on(ctx_omni)) return;
    std::lock_guard<std::mutex> lk(ctx_omni->duplex_trace_mtx);
    FILE * f = fopen((ctx_omni->duplex_trace_dir + "/trace.jsonl").c_str(), "a");
    if (f) { fprintf(f, "%s\n", json.c_str()); fclose(f); }
}
static void duplex_trace_tensor(const omni_context * ctx_omni, const std::string & name, const float * data, size_t n) {
    if (!duplex_trace_on(ctx_omni) || data == nullptr || n == 0) return;
    FILE * f = fopen((ctx_omni->duplex_trace_dir + "/" + name).c_str(), "wb");
    if (f) { fwrite(data, sizeof(float), n, f); fclose(f); }
}
template <typename T>
static std::string duplex_trace_arr(const std::vector<T> & v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); i++) {
        char buf[48];
        snprintf(buf, sizeof(buf), std::is_floating_point<T>::value ? "%.5f" : "%d", v[i]);
        out += (i ? "," : "") + std::string(buf);
    }
    return out + "]";
}
static std::string duplex_trace_logits(struct omni_context * ctx_omni, int k = 8);

static void tts_state_clear(struct omni_context * ctx_omni) {
    if (ctx_omni->ctx_tts_llama == nullptr) {
        return;
    }
    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
    if (mem) {
        llama_memory_seq_rm(mem, 0, 0, -1);
    }
    ctx_omni->tts_n_past_accumulated = 0;
    ctx_omni->tts_all_generated_tokens.clear();
    ctx_omni->tts_condition_saved = false;
}
static void request_tts_state_clear(struct omni_context * ctx_omni) {
    if (ctx_omni->ctx_tts_llama == nullptr) {
        return;
    }
    if (ctx_omni->use_tts && ctx_omni->tts_thread_running.load()) {
        ctx_omni->tts_state_reset_request.store(true);
        if (ctx_omni->tts_thread_info) {
            ctx_omni->tts_thread_info->cv.notify_all();
        }
    } else {
        tts_state_clear(ctx_omni);
    }
}
static int omni_kv_gap(const struct omni_context * ctx_omni) {
    int extra = 0;
    for (const auto & e : ctx_omni->kv_extra_cells) extra += e.second;
    return ctx_omni->kv_dropped_pos - extra;
}

static int omni_kv_drop_range(struct omni_context * ctx_omni, int p0, int p1) {
    if (p1 <= p0) return 0;
    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
    if (!mem) return 0;
    if (!llama_memory_seq_rm(mem, 0, p0, p1)) {
        LOG_WRN("%s: llama_memory_seq_rm [%d, %d) failed\n", __func__, p0, p1);
        return 0;
    }
    const int n_discard = p1 - p0;
    // O5 keeps positions here even when a window mode made its KV shiftable
    // (llama_memory_set_mrope_shift): this runs right before a prefill whose
    // canvas positions are already computed.
    if (ctx_omni->version != omni::OmniVersion::O5 && llama_memory_can_shift(mem)) {
        llama_memory_seq_add(mem, 0, p1, ctx_omni->n_past, -n_discard);
        return n_discard;
    }
    ctx_omni->kv_dropped_pos += n_discard;
    auto & extra = ctx_omni->kv_extra_cells;
    extra.erase(std::remove_if(extra.begin(), extra.end(),
                               [&](const std::pair<int, int> & e) { return e.first >= p0 && e.first < p1; }),
                extra.end());
    return 0;
}

static bool omni_o5_kv_compact_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("OMNI_O5_KV_COMPACT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return enabled;
}
static void omni_kv_compact_o5(struct omni_context * ctx_omni) {
    if (!omni_o5_kv_compact_enabled()) return;
    llama_context * ctx = ctx_omni->ctx_llama;
    const auto t0 = std::chrono::steady_clock::now();
    const bool k_shifted = llama_memory_update(ctx);
    const size_t size = llama_state_seq_get_size(ctx, 0);
    if (size == 0) return;
    std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[size]);
    if (!buf) {
        LOG_WRN("%s: cannot allocate %zu bytes, KV left as is\n", __func__, size);
        return;
    }
    if (llama_state_seq_get_data(ctx, buf.get(), size, 0) != size) {
        LOG_WRN("%s: llama_state_seq_get_data failed, KV left as is\n", __func__);
        return;
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (llama_state_seq_set_data(ctx, buf.get(), size, 0) != size) {
        LOG_ERR("%s: llama_state_seq_set_data failed, LLM KV lost\n", __func__);
        return;
    }
    buf.reset();
    const auto t2 = std::chrono::steady_clock::now();
    using ms = std::chrono::duration<double, std::milli>;
    print_with_timestamp("slide compact: %.1f MB, get %.1f ms, set %.1f ms, cells=%d%s\n",
                         size / 1e6, ms(t1 - t0).count(), ms(t2 - t1).count(),
                         ctx_omni->n_past - omni_kv_gap(ctx_omni),
                         k_shifted ? " (pending K-shift applied first)" : "");
}
static const char * o5_window_mode_name(O5WindowMode m) {
    switch (m) {
        case O5WindowMode::CAPACITY:   return "capacity";
        case O5WindowMode::OFF:        return "off";
        case O5WindowMode::BASIC:      return "basic";
        case O5WindowMode::CONTEXT:    return "context";
        case O5WindowMode::KV_SURGERY: return "kv_surgery";
    }
    return "?";
}
static bool o5_window_is_unit_mode(O5WindowMode m) {
    return m == O5WindowMode::BASIC || m == O5WindowMode::KV_SURGERY || m == O5WindowMode::CONTEXT;
}
static bool o5_window_unit_mode(const omni_context * c) {
    return o5_window_is_unit_mode(c->o5_window.cfg.mode);
}
bool omni_o5_window_mode_parse(const std::string & name, O5WindowMode * mode) {
    if (name == "capacity" || name == "default")   { *mode = O5WindowMode::CAPACITY;   return true; }
    if (name == "off")                             { *mode = O5WindowMode::OFF;        return true; }
    if (name == "basic")                           { *mode = O5WindowMode::BASIC;      return true; }
    if (name == "kv_surgery")                      { *mode = O5WindowMode::KV_SURGERY; return true; }
    if (name == "context")                         { *mode = O5WindowMode::CONTEXT;    return true; }
    return false;
}
bool omni_o5_window_configure(struct omni_context * c, const O5WindowConfig & cfg) {
    if (!c || c->version != omni::OmniVersion::O5 || !c->ctx_llama) return false;
    O5WindowConfig use = cfg;
    // FC sessions only accept kv_surgery (basic/context FC semantics are unverified,
    // and "off" would drop the capacity fallback).
    if (c->fc_mode && use.mode != O5WindowMode::KV_SURGERY && use.mode != O5WindowMode::CAPACITY) {
        LOG_WRN("o5 window: FC sessions only support kv_surgery; mode %s -> capacity\n",
                o5_window_mode_name(use.mode));
        use.mode = O5WindowMode::CAPACITY;
    }
    if (o5_window_is_unit_mode(use.mode)) {
        llama_memory_t mem = llama_get_memory(c->ctx_llama);
        llama_memory_set_mrope_shift(mem, true);
        if (!c->duplex_mode || !llama_memory_can_shift(mem)) {
            llama_memory_set_mrope_shift(mem, false);
            LOG_WRN("o5 window: mode %s needs a duplex session with a shiftable KV; using capacity\n",
                    o5_window_mode_name(use.mode));
            use.mode = O5WindowMode::CAPACITY;
        }
    }
    char detail[224] = "";
    switch (use.mode) {
        case O5WindowMode::BASIC:
            snprintf(detail, sizeof(detail), " high=%d low=%d", use.basic_window_high_tokens, use.basic_window_low_tokens);
            break;
        case O5WindowMode::KV_SURGERY:
            if (use.context_max_tokens < 0) {
                LOG_WRN("o5 window: invalid context_max_tokens=%d, using unit thresholds\n", use.context_max_tokens);
                use.context_max_tokens = 0;
            }
            if (use.context_low_tokens < 0 ||
                (use.context_low_tokens > 0 && use.context_low_tokens >= use.context_max_tokens)) {
                LOG_WRN("o5 window: ignoring context_low_tokens=%d with context_max_tokens=%d\n",
                        use.context_low_tokens, use.context_max_tokens);
                use.context_low_tokens = 0;
            }
            if (use.context_max_tokens > 0) {
                if (use.context_low_tokens == 0) use.context_low_tokens = use.context_max_tokens;
                if (use.context_max_tokens >= c->n_ctx_llm - 2048) {
                    LOG_WRN("o5 window: context_max_tokens=%d leaves too little room in n_ctx=%d, capacity sliding "
                            "may run first. Reserve 2048 cells plus the largest unit\n",
                            use.context_max_tokens, c->n_ctx_llm);
                }
                snprintf(detail, sizeof(detail), " max_tokens=%d low_tokens=%d sink=%d window=%d (max_units and batch ignored)",
                         use.context_max_tokens, use.context_low_tokens, use.text_sink, use.text_sliding_window);
            } else {
                snprintf(detail, sizeof(detail), " max_units=%d sink=%d window=%d batch=%d", use.context_max_units,
                         use.text_sink, use.text_sliding_window, use.kv_surgery_batch_units);
            }
            break;
        case O5WindowMode::CONTEXT:
            snprintf(detail, sizeof(detail), " max_units=%d previous_max=%d", use.context_max_units,
                     use.context_previous_max_tokens);
            break;
        default:
            break;
    }
    c->o5_window.cfg = use;
    print_with_timestamp("[o5-window] mode=%s%s\n", o5_window_mode_name(use.mode), detail);
    return use.mode == cfg.mode;
}
static int o5_window_cells(const omni_context * c, int p0, int p1) {
    int n = p1 - p0;
    for (const auto & e : c->kv_extra_cells) {
        if (e.first >= p0 && e.first < p1) n += e.second;
    }
    return n;
}
static int o5_window_live_cells(const omni_context * c) {
    return c->n_past - omni_kv_gap(c);
}
int omni_live_kv_cells(const struct omni_context * ctx_omni) {
    return ctx_omni ? o5_window_live_cells(ctx_omni) : 0;
}
static void o5_window_note_gen(omni_context * c, llama_token id) {
    if (!o5_window_unit_mode(c)) return;
    auto & w = c->o5_window;
    if (w.gen_p0 < 0) w.gen_p0 = c->n_past - 1;
    w.gen_tokens.push_back(id);
    w.gen_p1 = c->n_past;
}
static void o5_window_reset_gen(omni_context * c) {
    if (!o5_window_unit_mode(c)) return;
    auto & w = c->o5_window;
    w.gen_p0 = -1;
    w.gen_p1 = -1;
    w.gen_tokens.clear();
}
static void o5_window_unit_end(omni_context * c) {
    if (!o5_window_unit_mode(c)) return;
    auto & w = c->o5_window;
    const int live_start = c->n_keep + c->kv_dropped_pos;
    const int p0 = std::max(w.next_p0 < 0 ? c->n_keep : w.next_p0, live_start);
    if (c->n_past > p0) {
        O5WindowUnit u;
        u.p0         = p0;
        u.p1         = c->n_past;
        u.cells      = o5_window_cells(c, p0, c->n_past);
        u.gen_p0     = w.gen_p0;
        u.gen_p1     = w.gen_p1;
        u.is_listen  = c->ended_with_listen.load();
        u.gen_tokens = std::move(w.gen_tokens);
        w.units.push_back(std::move(u));
    }
    w.next_p0 = c->n_past;
    w.gen_p0  = -1;
    w.gen_p1  = -1;
    w.gen_tokens.clear();
}
static void o5_window_on_capacity_drop(omni_context * c, int p0, int p1) {
    if (!o5_window_unit_mode(c)) return;
    auto & w = c->o5_window;
    std::vector<O5WindowUnit> kept;
    for (auto & u : w.units) {
        if (u.p1 <= p1) continue;
        if (u.p0 < p1) {
            u.p0 = p1;
            if (u.gen_p0 >= 0 && u.gen_p0 < p1) { u.gen_p0 = -1; u.gen_p1 = -1; u.gen_tokens.clear(); }
        }
        u.cells = o5_window_cells(c, u.p0, u.p1);
        kept.push_back(std::move(u));
    }
    print_with_timestamp("[o5-window] capacity drop [%d, %d): units %zu -> %zu\n", p0, p1, w.units.size(), kept.size());
    w.units = std::move(kept);
    if (w.next_p0 < p1) w.next_p0 = p1;
}
struct O5Piece { int p0, p1; };
static void o5_window_relayout(omni_context * c, int keep_end, const std::vector<O5Piece> & pieces,
                               int new_start, bool compact) {
    llama_memory_t mem = llama_get_memory(c->ctx_llama);
    const int n_past0 = c->n_past;
    std::vector<int> delta(pieces.size());
    int cur = new_start, kept_pos = 0;
    for (size_t i = 0; i < pieces.size(); i++) {
        delta[i] = cur - pieces[i].p0;
        cur += pieces[i].p1 - pieces[i].p0;
        kept_pos += pieces[i].p1 - pieces[i].p0;
    }
    const int n_past1 = cur;
    auto piece_of = [&](int p) -> int {
        for (size_t i = 0; i < pieces.size(); i++) {
            if (p >= pieces[i].p0 && p < pieces[i].p1) return (int) i;
        }
        return -1;
    };
    std::vector<O5Piece> sorted = pieces;
    std::sort(sorted.begin(), sorted.end(), [](const O5Piece & a, const O5Piece & b) { return a.p0 < b.p0; });
    int p = keep_end;
    auto rm = [&](int a, int b) {
        if (b <= a) return;
        if (!llama_memory_seq_rm(mem, 0, a, b)) {
            LOG_ERR("o5 window: llama_memory_seq_rm [%d, %d) failed\n", a, b);
        }
    };
    for (const auto & s : sorted) { rm(p, s.p0); p = std::max(p, s.p1); }
    rm(p, n_past0);
    std::vector<std::pair<int, int>> extra;
    for (const auto & e : c->kv_extra_cells) {
        if (e.first < keep_end || piece_of(e.first) >= 0) extra.push_back(e);
    }
    c->kv_extra_cells = extra;
    c->kv_dropped_pos = n_past0 - keep_end - kept_pos;
    if (compact) omni_kv_compact_o5(c);
    const int park = n_past0 + 1;
    int longest = -1;
    for (size_t i = 0; i < pieces.size(); i++) {
        if (delta[i] == 0) continue;
        if (longest < 0 || pieces[i].p1 - pieces[i].p0 > pieces[longest].p1 - pieces[longest].p0) longest = (int) i;
    }
    for (size_t i = 0; i < pieces.size(); i++) {
        if (delta[i] != 0 && (int) i != longest) llama_memory_seq_add(mem, 0, pieces[i].p0, pieces[i].p1, park);
    }
    if (longest >= 0) llama_memory_seq_add(mem, 0, pieces[longest].p0, pieces[longest].p1, delta[longest]);
    for (size_t i = 0; i < pieces.size(); i++) {
        if (delta[i] != 0 && (int) i != longest) {
            llama_memory_seq_add(mem, 0, pieces[i].p0 + park, pieces[i].p1 + park, delta[i] - park);
        }
    }
    for (auto & e : c->kv_extra_cells) {
        const int k = piece_of(e.first);
        if (k >= 0) e.first += delta[k];
    }
    std::vector<int> rounds;
    for (int b : c->round_start_positions) {
        const int k = piece_of(b - 1);
        if (k >= 0) rounds.push_back(b + delta[k]);
    }
    c->round_start_positions = rounds;
    auto & w = c->o5_window;
    std::vector<O5WindowUnit> units;
    for (auto & u : w.units) {
        const int k = piece_of(u.p0);
        if (k < 0 || u.p1 > pieces[k].p1) continue;
        u.p0 += delta[k];
        u.p1 += delta[k];
        if (u.gen_p0 >= 0) u.gen_p0 += delta[k];
        if (u.gen_p1 >= 0) u.gen_p1 += delta[k];
        units.push_back(std::move(u));
    }
    w.units = std::move(units);
    c->n_past = n_past1;
    c->kv_dropped_pos = 0;
    w.next_p0 = n_past1;
}
static std::string o5_window_tokens_text(omni_context * c, const std::vector<llama_token> & toks) {
    std::string s;
    for (llama_token t : toks) s += common_token_to_piece(c->ctx_llama, t, false);
    std::string out;
    for (char ch : s) out += ch == '\n' ? std::string("\\n") : std::string(1, ch);
    return out.size() > 240 ? "..." + out.substr(out.size() - 240) : out;
}
static std::vector<llama_token> o5_window_text_tokens(omni_context * c, const std::vector<llama_token> & toks) {
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(c->ctx_llama));
    std::vector<llama_token> out;
    for (llama_token t : toks) {
        if (llama_vocab_get_attr(vocab, t) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) continue;
        out.push_back(t);
    }
    return out;
}
static void o5_window_log_after(omni_context * c, const char * mode, int cells0, size_t units0, int n_past0,
                                int dropped, double ms) {
    auto & w = c->o5_window;
    llama_memory_t mem = llama_get_memory(c->ctx_llama);
    print_with_timestamp("[o5-window] %s DONE: cells %d -> %d, units %zu -> %zu (dropped %d), n_past %d -> %d, "
                         "n_keep=%d, first unit [%d, %d), pos_max=%d, %.1f ms, events=%d\n",
                         mode, cells0, o5_window_live_cells(c), units0, w.units.size(), dropped, n_past0, c->n_past,
                         c->n_keep, w.units.empty() ? -1 : w.units.front().p0, w.units.empty() ? -1 : w.units.front().p1,
                         (int) llama_memory_seq_pos_max(mem, 0), ms, w.events);
}
static void o5_window_basic(omni_context * c) {
    auto & w = c->o5_window;
    const int cells0 = o5_window_live_cells(c);
    if (cells0 <= w.cfg.basic_window_high_tokens) return;
    const auto t0 = std::chrono::steady_clock::now();
    size_t k = 0;
    int cells = cells0;
    while (cells > w.cfg.basic_window_low_tokens && k + 1 < w.units.size()) {
        cells -= w.units[k].cells;
        k++;
    }
    if (k == 0) {
        print_with_timestamp("[o5-window] basic: cells %d > high %d but no unit can be dropped (units=%zu)\n",
                             cells0, w.cfg.basic_window_high_tokens, w.units.size());
        return;
    }
    const size_t units0 = w.units.size();
    const int n_past0 = c->n_past;
    print_with_timestamp("[o5-window] basic TRIGGERED: cells %d > high %d, drop %zu units [%d, %d) -> cells %d (low %d), "
                         "remaining units start at %d -> %d\n",
                         cells0, w.cfg.basic_window_high_tokens, k, w.units.front().p0, w.units[k].p0, cells,
                         w.cfg.basic_window_low_tokens, w.units[k].p0, c->n_keep);
    w.units.erase(w.units.begin(), w.units.begin() + k);
    o5_window_relayout(c, c->n_keep, { { w.units.front().p0, c->n_past } }, c->n_keep, /*compact*/ true);
    w.events++;
    w.dropped_units += (int) k;
    o5_window_log_after(c, "basic", cells0, units0, n_past0, (int) k,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}
static bool o5_window_layout_ready(omni_context * c) {
    auto & w = c->o5_window;
    if (w.prefix_end < 0 || w.prefix_end > c->n_keep) {
        LOG_ERR("o5 window: %s needs the system prefix end (prefix_end=%d, n_keep=%d); no window applied\n",
                o5_window_mode_name(w.cfg.mode), w.prefix_end, c->n_keep);
        return false;
    }
    if (!w.has_previous && w.prev_len == 0) w.suffix_len = c->n_keep - w.prefix_end;
    return true;
}
static void o5_window_kv_surgery(omni_context * c) {
    auto & w = c->o5_window;
    const int max_units = std::max(0, w.cfg.context_max_units);
    const int batch     = std::max(1, w.cfg.kv_surgery_batch_units);
    const int max_tokens = w.cfg.context_max_tokens;
    const int low_tokens = w.cfg.context_low_tokens;
    const bool by_tokens = max_tokens > 0;
    if (!by_tokens && (int) w.units.size() < max_units + batch) return;
    if (!o5_window_layout_ready(c)) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int cells0 = o5_window_live_cells(c);
    if (by_tokens && cells0 <= max_tokens) return;
    // FC non-spoken streams may span units (budget reached -> continued next unit).
    // While a stream is open, defer sliding: relayout under it could cut the context
    // a tool call is still generating against. Capacity sliding remains the fallback.
    if (c->fc_mode && c->fc_ns_block != omni_context::FcBlock::None) {
        print_with_timestamp("[o5-window] FC stream open, defer sliding (cells=%d units=%zu max=%d batch=%d)\n",
                             cells0, w.units.size(), max_units, batch);
        return;
    }
    const size_t units0 = w.units.size();
    const int n_past0 = c->n_past;
    std::vector<O5Piece> prev;
    if (w.prev_len > 0) prev.push_back({ w.prefix_end, w.prefix_end + w.prev_len });
    const O5Piece suffix = { w.prefix_end + w.prev_len, w.prefix_end + w.prev_len + w.suffix_len };
    int dropped = 0, reused = 0, reused_tokens = 0;
    int cells = cells0;
    auto piece_cells = [&](const O5Piece & s) { return o5_window_cells(c, s.p0, s.p1); };
    auto prev_cells_of = [&](const std::vector<O5Piece> & p) {
        int total = 0;
        for (const auto & s : p) total += piece_cells(s);
        return total;
    };
    while (w.units.size() > 1 && (by_tokens ? cells > low_tokens : (int) w.units.size() > max_units)) {
        O5WindowUnit & u = w.units.front();
        cells -= u.cells;
        const int gen_len   = (int) u.gen_tokens.size();
        const int gen_start = u.gen_p0;
        if (gen_len > 0 && u.gen_p0 < 0) {
            LOG_ERR("o5 window: unit [%d, %d) has %d generated tokens but no marked generation start; "
                    "dropping it without reusing its KV\n", u.p0, u.p1, gen_len);
        } else if (gen_len > 0 && u.gen_p1 < 0) {
            LOG_ERR("o5 window: unit [%d, %d) has %d generated tokens but no marked generation end; "
                    "dropping it without reusing its KV\n", u.p0, u.p1, gen_len);
        }
        // FC listen units may also carry generated tool_call spans; rescue them too
        const bool resort = (!u.is_listen || c->fc_mode) && gen_len > 0 && u.gen_p0 >= 0 &&
                            u.gen_p1 >= 0 && u.p1 - u.gen_p1 > 0 && u.gen_p0 > u.p0 && u.gen_p1 > u.gen_p0;
        if (resort) {
            // The generated span is moved into `previous` and stays live in the KV,
            // so it must not count as freed cells.
            const O5Piece gen_piece = { gen_start, u.gen_p1 };
            cells += piece_cells(gen_piece);
            prev.push_back(gen_piece);
            const auto text = o5_window_text_tokens(c, u.gen_tokens);
            w.prev_tokens.insert(w.prev_tokens.end(), text.begin(), text.end());
            w.has_previous = true;
            reused++;
            reused_tokens += u.gen_p1 - u.gen_p0;
        }
        w.units.erase(w.units.begin());
        dropped++;
        const int sink = std::max(0, w.cfg.text_sink), window = std::max(0, w.cfg.text_sliding_window);
        int prv = 0;
        for (const auto & s : prev) prv += s.p1 - s.p0;
        if ((sink > 0 || window > 0) && prv > sink + window) {
            std::vector<O5Piece> cut;
            int seen = 0;
            for (const auto & s : prev) {
                const int len = s.p1 - s.p0, take = std::min(len, sink - seen);
                if (take > 0) cut.push_back({ s.p0, s.p0 + take });
                seen += len;
                if (seen >= sink) break;
            }
            std::vector<O5Piece> tail;
            int need = window;
            for (auto it = prev.rbegin(); it != prev.rend() && need > 0; ++it) {
                const int len = it->p1 - it->p0, take = std::min(len, need);
                tail.push_back({ it->p1 - take, it->p1 });
                need -= take;
            }
            cut.insert(cut.end(), tail.rbegin(), tail.rend());
            // Cells of the trimmed-away `previous` pieces are freed as well.
            cells -= prev_cells_of(prev) - prev_cells_of(cut);
            prev = cut;
            if ((int) w.prev_tokens.size() > sink + window) {
                std::vector<llama_token> t(w.prev_tokens.begin(), w.prev_tokens.begin() + sink);
                t.insert(t.end(), w.prev_tokens.end() - window, w.prev_tokens.end());
                w.prev_tokens = t;
            }
        }
    }
    if (dropped == 0) return;
    std::vector<O5Piece> pieces = prev;
    if (suffix.p1 > suffix.p0) pieces.push_back(suffix);
    pieces.push_back({ w.units.front().p0, c->n_past });
    int prev_len = 0;
    for (const auto & s : prev) prev_len += s.p1 - s.p0;
    if (by_tokens) {
        print_with_timestamp("[o5-window] kv_surgery TRIGGERED: cells %d > max_tokens %d (low %d), drop %d units "
                             "(%d generations / %d tokens into previous), previous %d -> %d positions in %zu pieces\n",
                             cells0, max_tokens, low_tokens, dropped, reused, reused_tokens, w.prev_len, prev_len,
                             prev.size());
    } else {
        print_with_timestamp("[o5-window] kv_surgery TRIGGERED: units %zu > max %d (batch %d), drop %d units "
                             "(%d generations / %d tokens into previous), previous %d -> %d positions in %zu pieces\n",
                             units0, max_units, batch, dropped, reused, reused_tokens, w.prev_len, prev_len,
                             prev.size());
    }
    o5_window_relayout(c, w.prefix_end, pieces, w.prefix_end, /*compact*/ false);
    w.prev_len = prev_len;
    c->n_keep  = w.prefix_end + w.prev_len + w.suffix_len;
    w.events++;
    w.dropped_units += dropped;
    o5_window_log_after(c, "kv_surgery", cells0, units0, n_past0, dropped,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    print_with_timestamp("[o5-window] kv_surgery previous [%d, %d) + suffix [%d, %d), text: %s\n", w.prefix_end,
                         w.prefix_end + w.prev_len, w.prefix_end + w.prev_len, c->n_keep,
                         o5_window_tokens_text(c, w.prev_tokens).c_str());
}
static void o5_window_context(omni_context * c) {
    auto & w = c->o5_window;
    const int max_units = std::max(0, w.cfg.context_max_units);
    if ((int) w.units.size() <= max_units) return;
    if (!o5_window_layout_ready(c)) return;
    const auto t0 = std::chrono::steady_clock::now();
    const int cells0 = o5_window_live_cells(c);
    const size_t units0 = w.units.size();
    const int n_past0 = c->n_past;
    const std::vector<llama_token> suffix = common_tokenize(c->ctx_llama, w.suffix_text, false, true);
    if ((int) suffix.size() != w.suffix_len) {
        LOG_ERR("o5 window: context suffix '%s' is %zu tokens, KV has %d; no window applied\n",
                w.suffix_text.c_str(), suffix.size(), w.suffix_len);
        return;
    }
    static const char * marker_text = "\n\nprevious: ";
    const std::vector<llama_token> marker = common_tokenize(c->ctx_llama, marker_text, false, true);
    int dropped = 0;
    while ((int) w.units.size() > max_units && w.units.size() > 1) {
        O5WindowUnit u = std::move(w.units.front());
        w.units.erase(w.units.begin());
        dropped++;
        const auto add = u.is_listen ? std::vector<llama_token>() : o5_window_text_tokens(c, u.gen_tokens);
        const int old_prev_len = w.prev_len;
        if (!add.empty()) {   // HF _update_previous
            if (!w.has_previous) { w.prev_tokens = marker; w.has_previous = true; }
            w.prev_tokens.insert(w.prev_tokens.end(), add.begin(), add.end());
            const int content = (int) w.prev_tokens.size() - (int) marker.size();
            if (content > w.cfg.context_previous_max_tokens) {
                w.prev_tokens.erase(w.prev_tokens.begin() + marker.size(),
                                    w.prev_tokens.begin() + marker.size() +
                                        (content - std::max(0, w.cfg.context_previous_max_tokens)));
            }
        }
        const int new_prev_len = w.has_previous ? (int) w.prev_tokens.size() : 0;
        const std::vector<O5Piece> rest = { { w.units.front().p0, c->n_past } };
        if (new_prev_len == 0 && old_prev_len == 0) {
            o5_window_relayout(c, c->n_keep, rest, c->n_keep, false);
            continue;
        }
        const int reforward_len = new_prev_len + w.suffix_len;
        o5_window_relayout(c, w.prefix_end, rest, w.prefix_end + reforward_len, false);
        std::vector<llama_token> toks = w.prev_tokens;
        toks.insert(toks.end(), suffix.begin(), suffix.end());
        const int n_batch = std::max(1, c->params->n_batch);
        for (int i = 0; i < (int) toks.size(); i += n_batch) {
            const int n = std::min(n_batch, (int) toks.size() - i);
            llama_batch batch = llama_batch_get_one(&toks[i], n);
            std::vector<llama_pos> pos(n);
            for (int j = 0; j < n; j++) pos[j] = w.prefix_end + i + j;
            batch.pos = pos.data();
            if (llama_decode(c->ctx_llama, batch)) {
                LOG_ERR("o5 window: context re-forward of previous + suffix failed\n");
                break;
            }
        }
        w.prev_len = new_prev_len;
        c->n_keep  = w.prefix_end + w.prev_len + w.suffix_len;
    }
    if (dropped == 0) return;
    w.events++;
    w.dropped_units += dropped;
    o5_window_log_after(c, "context", cells0, units0, n_past0, dropped,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    print_with_timestamp("[o5-window] context previous %d tokens (marker included) + suffix at [%d, %d): %s\n",
                         w.prev_len, w.prefix_end, c->n_keep, o5_window_tokens_text(c, w.prev_tokens).c_str());
}
static void o5_window_enforce(omni_context * c) {
    switch (c->o5_window.cfg.mode) {
        case O5WindowMode::BASIC:      o5_window_basic(c);      break;
        case O5WindowMode::KV_SURGERY: o5_window_kv_surgery(c); break;
        case O5WindowMode::CONTEXT:    o5_window_context(c);    break;
        default: break;
    }
}
static void kv_cache_slide_window_o5(struct omni_context* ctx_omni, int chunk_size) {
    const int n_ctx = ctx_omni->n_ctx_llm;
    const int n_fill     = ctx_omni->n_past - omni_kv_gap(ctx_omni);
    const int live_start = ctx_omni->n_keep + ctx_omni->kv_dropped_pos;

    if (ctx_omni->duplex_mode) {
        const int headroom = std::max(1024, std::min(2048, n_ctx / 4));
        const int duplex_trigger = std::max(ctx_omni->n_keep, n_ctx - headroom);

        if (n_fill + chunk_size < duplex_trigger) {
            return;
        }

        bool generating    = ctx_omni->text_streaming;
        bool tts_busy      = !ctx_omni->speek_done;
        bool mid_speak     = !ctx_omni->slide_last_was_listen.load();
        bool force_slide   = (n_fill + chunk_size >= n_ctx - 512);

        if (!force_slide && (generating || tts_busy || mid_speak)) {
            return;
        }
        if (!force_slide && ctx_omni->o5_window.cfg.mode == O5WindowMode::OFF) {
            return;
        }
        if (force_slide) {
            print_with_timestamp("⚠️ slide FORCE: fill=%d (n_past=%d) approaching n_ctx=%d\n",
                                 n_fill, ctx_omni->n_past, n_ctx);
        }

        int old_n_past = ctx_omni->n_past;
        const auto& rounds = ctx_omni->round_start_positions;
        const int total_rounds = (int)rounds.size();

        print_with_timestamp("⚠️ slide TRIGGERED: n_past=%d, fill=%d, chunk=%d, trigger=%d, n_ctx=%d, n_keep=%d, rounds=%d\n",
                             ctx_omni->n_past, n_fill, chunk_size, duplex_trigger, n_ctx,
                             ctx_omni->n_keep, total_rounds);

        const int target_keep_tokens = std::min(std::max(n_ctx / 4, 2048),
                                                duplex_trigger - std::max(512, n_ctx / 8));
        int keep_span = target_keep_tokens;
        const int live_span = ctx_omni->n_past - live_start;
        if (live_span > 0 && n_fill > live_span) {
            keep_span = (int) ((int64_t) target_keep_tokens * live_span / n_fill);
        }
        int keep_from;
        if (total_rounds < 2) {
            keep_from = ctx_omni->n_past - keep_span;
        } else {
            const int min_keep_from_pos = ctx_omni->n_past - keep_span;
            keep_from = rounds[total_rounds - 2];
            for (int i = 0; i <= total_rounds - 2; i++) {
                if (rounds[i] >= min_keep_from_pos) {
                    keep_from = rounds[i];
                    break;
                }
            }
        }
        keep_from = std::max(keep_from, live_start);
        const int n_discard = keep_from - live_start;
        if (n_discard <= 0) {
            print_with_timestamp("⚠️ slide skipped: nothing to discard (keep_from=%d, live_start=%d, rounds=%d)\n",
                                 keep_from, live_start, total_rounds);
            return;
        }
        const int shift = omni_kv_drop_range(ctx_omni, live_start, keep_from);
        ctx_omni->n_past -= shift;
        if (shift == 0) omni_kv_compact_o5(ctx_omni);
        o5_window_on_capacity_drop(ctx_omni, live_start, keep_from);
        std::vector<int> new_rounds;
        if (total_rounds >= 2) {
            for (int i = 0; i < total_rounds; i++) {
                if (rounds[i] > keep_from) {
                    new_rounds.push_back(rounds[i] - shift);
                }
            }
        }
        ctx_omni->round_start_positions = new_rounds;
        print_with_timestamp("⚠️ slide DONE: n_past %d→%d, freed %d cells (%s), fill=%d, boundaries_kept=%d\n",
                             old_n_past, ctx_omni->n_past, n_discard,
                             shift ? "positions shifted" : "positions kept",
                             ctx_omni->n_past - omni_kv_gap(ctx_omni), (int)new_rounds.size());
        return;
    }
    if (n_fill + chunk_size < n_ctx) {
        return;
    }
    print_with_timestamp("⚠️ KV cache slide triggered: n_past=%d, fill=%d, chunk_size=%d, n_ctx=%d, n_keep=%d, rounds=%zu\n",
                         ctx_omni->n_past, n_fill, chunk_size, n_ctx, ctx_omni->n_keep,
                         ctx_omni->round_start_positions.size());
    int n_discard = 0;
    int delete_end_pos = live_start;
    std::vector<int> kept_rounds = ctx_omni->round_start_positions;
    if (ctx_omni->max_preserved_context > 0 && ctx_omni->round_start_positions.size() >= 1) {
        const auto& rounds = ctx_omni->round_start_positions;
        int cumulative_length = 0;
        int keep_from_round = rounds.size();
        int total_rounds = rounds.size();
        for (int i = total_rounds - 1; i >= 0; --i) {
            int round_start = (i == 0) ? live_start : std::max(rounds[i - 1], live_start);
            int round_end = rounds[i];
            int round_length = round_end - round_start;
            if (cumulative_length + round_length > ctx_omni->max_preserved_context) {
                break;
            }
            cumulative_length += round_length;
            keep_from_round = i;
        }
        if (keep_from_round >= total_rounds) {
            keep_from_round = total_rounds - 1;
        }
        delete_end_pos = (keep_from_round == 0) ? live_start : std::max(rounds[keep_from_round - 1], live_start);
        if (delete_end_pos > live_start) {
            n_discard = delete_end_pos - live_start;
            kept_rounds.assign(rounds.begin() + keep_from_round, rounds.end());
        } else {
            n_discard = 0;
        }
    }
    if (n_discard == 0) {
        const int n_left = ctx_omni->n_past - live_start;
        n_discard = n_left / 2;
        delete_end_pos = live_start + n_discard;
        if (n_left <= 0 || n_discard <= 0) {
            return;
        }
        kept_rounds.clear();
        for (int pos : ctx_omni->round_start_positions) {
            if (pos > delete_end_pos) {
                kept_rounds.push_back(pos);
            }
        }
    }
    const int shift = omni_kv_drop_range(ctx_omni, live_start, delete_end_pos);
    if (shift == 0) omni_kv_compact_o5(ctx_omni);
    for (int & pos : kept_rounds) {
        pos -= shift;
    }
    ctx_omni->round_start_positions = kept_rounds;
    int old_n_past = ctx_omni->n_past;
    ctx_omni->n_past -= shift;
    print_with_timestamp("⚠️ KV cache slide done: n_past %d→%d, freed %d cells (%s), fill=%d\n",
                         old_n_past, ctx_omni->n_past, n_discard,
                         shift ? "positions shifted" : "positions kept",
                         ctx_omni->n_past - omni_kv_gap(ctx_omni));
}
static void kv_cache_slide_window(struct omni_context* ctx_omni, common_params* params, int chunk_size) {
    if (ctx_omni->fc_mode) {
        const int n_ctx = params->n_ctx;
        if (ctx_omni->n_past + chunk_size >= n_ctx - 512) {
            if (ctx_omni->fc_protocol_error.empty()) {
                ctx_omni->fc_protocol_error = "context_full";
                ctx_omni->fc_protocol_error_code = "context_full";
                ctx_omni->fc_protocol_error_detail =
                    "KV is full (n_past=" + std::to_string(ctx_omni->n_past) +
                    ", n_ctx=" + std::to_string(n_ctx) + ")";
                LOG_ERR("O5 FC: context full (n_past=%d, n_ctx=%d); closing the session\n",
                        ctx_omni->n_past, n_ctx);
            }
        }
        return;
    }
    if (ctx_omni->version == omni::OmniVersion::O5) {
        kv_cache_slide_window_o5(ctx_omni, chunk_size);
        return;
    }
    const int n_ctx = params->n_ctx;
    const int n_fill     = ctx_omni->n_past - omni_kv_gap(ctx_omni);
    const int live_start = ctx_omni->n_keep + ctx_omni->kv_dropped_pos;
    if (ctx_omni->duplex_mode) {
        const bool is_o5 = ctx_omni->version == omni::OmniVersion::O5;
        auto live_cells_from = [&](int pos) -> int {
            int cells = 0;
            if (ctx_omni->n_past > pos) cells += ctx_omni->n_past - pos;
            for (const auto & e : ctx_omni->kv_extra_cells) {
                if (e.first >= pos && e.first < ctx_omni->n_past) cells += e.second;
            }
            return cells;
        };
        const int duplex_trigger = std::max(ctx_omni->n_keep, is_o5 ? (n_ctx - 1024) : (n_ctx - 2048));
        if (n_fill + chunk_size < duplex_trigger) {
            return;
        }
        bool generating    = ctx_omni->text_streaming;
        bool tts_busy      = !ctx_omni->speek_done;
        bool mid_speak     = !ctx_omni->slide_last_was_listen.load();
        bool force_slide   = (n_fill + chunk_size >= n_ctx - 512);
        if (!(is_o5 && ctx_omni->duplex_mode) && !force_slide && (generating || tts_busy || mid_speak)) {
            return;
        }
        if (force_slide) {
            print_with_timestamp("⚠️ slide FORCE: fill=%d (n_past=%d) approaching n_ctx=%d\n",
                                 n_fill, ctx_omni->n_past, n_ctx);
        }
        int old_n_past = ctx_omni->n_past;
        const auto& rounds = ctx_omni->round_start_positions;
        const int total_rounds = (int)rounds.size();
        print_with_timestamp("⚠️ slide TRIGGERED: n_past=%d, fill=%d, chunk=%d, trigger=%d, n_ctx=%d, n_keep=%d, rounds=%d\n",
                             ctx_omni->n_past, n_fill, chunk_size, duplex_trigger, n_ctx,
                             ctx_omni->n_keep, total_rounds);
        const int target_keep_tokens = std::max(n_ctx / 4, is_o5 ? std::max(n_ctx / 2, 1024) : 2048);
        int keep_from = -1;
        if (is_o5) {
            auto pick_tail = [&]() {
                int lo = live_start, hi = ctx_omni->n_past;
                while (lo < hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if (live_cells_from(mid) <= target_keep_tokens) hi = mid;
                    else lo = mid + 1;
                }
                return lo;
            };
            const auto & units = ctx_omni->duplex_unit_positions;
            for (int i = 0; i < (int) units.size(); i++) {
                if (units[i] > live_start && live_cells_from(units[i]) <= target_keep_tokens) {
                    keep_from = units[i];
                    break;
                }
            }
            if (keep_from < 0 && total_rounds >= 2) {
                for (int i = 0; i <= total_rounds - 2; i++) {
                    if (live_cells_from(rounds[i]) <= target_keep_tokens) {
                        keep_from = rounds[i];
                        break;
                    }
                }
            }
            if (keep_from < 0) keep_from = pick_tail();
        } else if (total_rounds < 2) {
            keep_from = ctx_omni->n_past - target_keep_tokens;
        } else {
            const int min_keep_from_pos = ctx_omni->n_past - target_keep_tokens;
            keep_from = rounds[total_rounds - 2];
            for (int i = 0; i <= total_rounds - 2; i++) {
                if (rounds[i] >= min_keep_from_pos) {
                    keep_from = rounds[i];
                    break;
                }
            }
        }
        keep_from = std::max(keep_from, live_start);
        const int n_discard = keep_from - live_start;

        if (n_discard <= 0) {
            print_with_timestamp("⚠️ slide skipped: nothing to discard (keep_from=%d, live_start=%d, rounds=%d)\n",
                                 keep_from, live_start, total_rounds);
            return;
        }

        const int shift = omni_kv_drop_range(ctx_omni, live_start, keep_from);
        ctx_omni->n_past -= shift;

        std::vector<int> new_rounds;
        if (total_rounds >= 2) {
            for (int i = 0; i < total_rounds; i++) {
                if (rounds[i] > keep_from) {
                    new_rounds.push_back(rounds[i] - shift);
                }
            }
        }
        ctx_omni->round_start_positions = new_rounds;
        {
            std::vector<int> new_units;
            for (int p : ctx_omni->duplex_unit_positions) {
                if (p > keep_from) new_units.push_back(p - shift);
            }
            ctx_omni->duplex_unit_positions = std::move(new_units);
        }

        if (ctx_omni->ctx_tts_llama && !is_o5) {
            llama_memory_t tts_mem = llama_get_memory(ctx_omni->ctx_tts_llama);
            if (tts_mem) llama_memory_seq_rm(tts_mem, 0, 0, -1);
            ctx_omni->tts_n_past_accumulated = 0;
            ctx_omni->tts_all_generated_tokens.clear();
            ctx_omni->tts_condition_saved = false;
        }

        print_with_timestamp("⚠️ slide DONE: n_past %d→%d, freed %d cells (%s), fill=%d, boundaries_kept=%d%s\n",
                             old_n_past, ctx_omni->n_past, n_discard,
                             shift ? "positions shifted" : "positions kept",
                             ctx_omni->n_past - omni_kv_gap(ctx_omni), (int)new_rounds.size(),
                             is_o5 ? "" : ", TTS KV cleared");
        return;
    }

    if (n_fill + chunk_size < n_ctx) {
        return;
    }

    print_with_timestamp("⚠️ KV cache slide triggered: n_past=%d, fill=%d, chunk_size=%d, n_ctx=%d, n_keep=%d, rounds=%zu\n",
                         ctx_omni->n_past, n_fill, chunk_size, n_ctx, ctx_omni->n_keep,
                         ctx_omni->round_start_positions.size());

    int n_discard = 0;
    int delete_end_pos = live_start;
    std::vector<int> kept_rounds = ctx_omni->round_start_positions;

    if (ctx_omni->max_preserved_context > 0 && ctx_omni->round_start_positions.size() >= 1) {
        const auto& rounds = ctx_omni->round_start_positions;
        int cumulative_length = 0;
        int keep_from_round = rounds.size();
        int total_rounds = rounds.size();

        for (int i = total_rounds - 1; i >= 0; --i) {
            int round_start = (i == 0) ? live_start : std::max(rounds[i - 1], live_start);
            int round_end = rounds[i];
            int round_length = round_end - round_start;

            if (cumulative_length + round_length > ctx_omni->max_preserved_context) {
                break;
            }

            cumulative_length += round_length;
            keep_from_round = i;
        }

        if (keep_from_round >= total_rounds) {
            keep_from_round = total_rounds - 1;
        }

        delete_end_pos = (keep_from_round == 0) ? live_start : std::max(rounds[keep_from_round - 1], live_start);

        if (delete_end_pos > live_start) {
            n_discard = delete_end_pos - live_start;
            kept_rounds.assign(rounds.begin() + keep_from_round, rounds.end());
        } else {
            n_discard = 0;
        }
    }

    if (n_discard == 0) {
        const int n_left = ctx_omni->n_past - live_start;
        n_discard = n_left / 2;
        delete_end_pos = live_start + n_discard;

        if (n_left <= 0 || n_discard <= 0) {
            return;
        }

        kept_rounds.clear();
        for (int pos : ctx_omni->round_start_positions) {
            if (pos > delete_end_pos) {
                kept_rounds.push_back(pos);
            }
        }
    }

    const int shift = omni_kv_drop_range(ctx_omni, live_start, delete_end_pos);
    for (int & pos : kept_rounds) {
        pos -= shift;
    }
    ctx_omni->round_start_positions = kept_rounds;

    int old_n_past = ctx_omni->n_past;
    ctx_omni->n_past -= shift;
    print_with_timestamp("⚠️ KV cache slide done: n_past %d→%d, freed %d cells (%s), fill=%d\n",
                         old_n_past, ctx_omni->n_past, n_discard,
                         shift ? "positions shifted" : "positions kept",
                         ctx_omni->n_past - omni_kv_gap(ctx_omni));
}

static bool eval_tokens(struct omni_context* ctx_omni, common_params* params, std::vector<llama_token> tokens, int n_batch, int * n_past, bool get_emb = false, int8_t * outputs = nullptr) {
    int N = (int) tokens.size();
    kv_cache_slide_window(ctx_omni, params, N);

    for (int i = 0; i < N; i += n_batch) {
        int n_eval = (int) tokens.size() - i;
        if (n_eval > n_batch) {
            n_eval = n_batch;
        }
        if (n_eval == 0)
            break;
        if (get_emb) {
            llama_set_embeddings(ctx_omni->ctx_llama, true);
        }
        llama_batch batch = llama_batch_get_one(&tokens[i], n_eval);
        batch.logits = outputs ? outputs + i : nullptr;
        std::vector<llama_pos> pos_vec;
        if (batch.pos == nullptr) {
            pos_vec.resize(n_eval);
            batch.pos = pos_vec.data();
        }
        for (int j = 0; j < n_eval; j++) {
            batch.pos[j] = *n_past + j;
        }
        
        if (llama_decode(ctx_omni->ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval. token %d/%d (batch size %d, n_past %d)\n", __func__, i, N, n_batch, *n_past);
            return false;
        }
        if (get_emb) {
            llama_set_embeddings(ctx_omni->ctx_llama, false);
        }
        *n_past += n_eval;
    }
    return true;
}

static bool eval_tokens_with_hidden(struct omni_context* ctx_omni, common_params* params, std::vector<llama_token> tokens, int n_batch, int * n_past, float *& hidden_states) {
    int N = (int) tokens.size();
    if (N == 0) {
        hidden_states = nullptr;
        return true;
    }

    kv_cache_slide_window(ctx_omni, params, N);

    const int n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));

    hidden_states = (float *)malloc(N * n_embd * sizeof(float));
    if (hidden_states == nullptr) {
        LOG_ERR("%s : failed to allocate memory for hidden_states\n", __func__);
        return false;
    }

    int tokens_processed = 0;

    for (int i = 0; i < N; i += n_batch) {
        int n_eval = (int) tokens.size() - i;
        if (n_eval > n_batch) {
            n_eval = n_batch;
        }
        if (n_eval == 0)
            break;

        llama_set_embeddings(ctx_omni->ctx_llama, true);
        llama_batch batch = llama_batch_get_one(&tokens[i], n_eval);
        std::vector<llama_pos> pos_vec;
        if (batch.pos == nullptr) {
            pos_vec.resize(n_eval);
            batch.pos = pos_vec.data();
        }
        for (int j = 0; j < n_eval; j++) {
            batch.pos[j] = *n_past + j;
        }

        if (llama_decode(ctx_omni->ctx_llama, batch)) {
            LOG_ERR("%s : failed to eval. token %d/%d (batch size %d, n_past %d)\n", __func__, i, N, n_batch, *n_past);
            llama_set_embeddings(ctx_omni->ctx_llama, false);
            free(hidden_states);
            hidden_states = nullptr;
            return false;
        }

        float * emb = llama_get_embeddings(ctx_omni->ctx_llama);
        if (emb != nullptr) {
            memcpy(hidden_states + tokens_processed * n_embd, emb, n_eval * n_embd * sizeof(float));
        }

        llama_set_embeddings(ctx_omni->ctx_llama, false);

        *n_past += n_eval;
        tokens_processed += n_eval;
    }
    return true;
}

static bool eval_id(struct omni_context * ctx_omni, common_params * params, int id, int * n_past,
                    bool output = true) {
    int8_t want_output = output;
    return eval_tokens(ctx_omni, params, {id}, 1, n_past, false, &want_output);
}

static bool eval_id_with_hidden(struct omni_context * ctx_omni, common_params* params, int id, int * n_past, float *& hidden_states) {
    std::vector<llama_token> tokens;
    tokens.push_back(id);
    return eval_tokens_with_hidden(ctx_omni, params, tokens, 1, n_past, hidden_states);
}

static bool eval_string(struct omni_context * ctx_omni, common_params* params, const char* str, int n_batch, int * n_past, bool add_bos, bool get_emb = false) {
    std::string              str2     = str;
    std::vector<llama_token> embd_inp = common_tokenize(ctx_omni->ctx_llama, str2, add_bos, true);
    return eval_tokens(ctx_omni, params, embd_inp, n_batch, n_past, get_emb);
}

static bool eval_string_with_hidden(struct omni_context * ctx_omni, common_params* params, const char* str, int n_batch, int * n_past, bool add_bos, float *& hidden_states) {
    std::string              str2     = str;
    std::vector<llama_token> embd_inp = common_tokenize(ctx_omni->ctx_llama, str2, add_bos, true);
    return eval_tokens_with_hidden(ctx_omni, params, embd_inp, n_batch, n_past, hidden_states);
}

// ============================================================================
// O5 FC: inference-side session helpers.
//
// ============================================================================

static bool fc_tokenize_ordinary(omni_context * ctx_omni, const std::string & text,
                                 std::vector<int32_t> & out) {
    std::vector<llama_token> toks =
        common_tokenize(ctx_omni->ctx_llama, text, /*add_special*/ false, /*parse_special*/ false);
    out.assign(toks.begin(), toks.end());
    return true;
}

static bool fc_is_ordinary_token(const omni_context * ctx_omni, int32_t id) {
    if (id < 0) {
        return false;
    }
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama));
    return !llama_vocab_is_control(vocab, id);
}

static void fc_emit(omni_context * ctx_omni, omni::fc::FcOutputEvent ev) {
    if (!ctx_omni->fc_event_cb) {
        return;
    }
    if (ev.input_id.empty()) {
        ev.input_id = ctx_omni->fc_current_input_id;
    }
    ctx_omni->fc_event_cb(ev);
}

static void fc_emit_warning(omni_context * ctx_omni, const std::string & code,
                            const std::string & message) {
    omni::fc::FcOutputEvent ev;
    ev.type = omni::fc::FcOutputEventType::Warning;
    ev.unit_index = ctx_omni->fc_unit_index;
    ev.name = code;
    ev.text = message;
    fc_emit(ctx_omni, std::move(ev));
}

// O5: a decode-step KV write failed (sampled tokens, slot / Unit boundaries).
// n_past, KV and fc_history are out of sync afterwards; set llm_fail_reason
// ("context_full" if the KV is full even after the slide, else "decode_failed")
// so the server closes the session instead of decoding on garbage.
static void o5_decode_failed(omni_context * ctx_omni) {
    const int fill = ctx_omni->n_past - omni_kv_gap(ctx_omni);
    const char * reason = fill + 1 > ctx_omni->n_ctx_llm ? "context_full" : "decode_failed";
    const char * expected = nullptr;
    if (ctx_omni->llm_fail_reason.compare_exchange_strong(expected, reason)) {
        LOG_ERR("O5 decode: KV write failed (fill %d, n_ctx %d): %s\n",
                fill, ctx_omni->n_ctx_llm, reason);
    }
}

// Record the first protocol violation (model-side violation -> model_protocol_error,
// framework/constrained-decoding inconsistency -> backend_error).
static void fc_set_protocol_error(omni_context * ctx_omni,
                                  const std::string & code,
                                  const std::string & detail,
                                  bool model_side) {
    if (!ctx_omni->fc_protocol_error.empty()) {
        return;
    }
    ctx_omni->fc_protocol_error_code = code;
    ctx_omni->fc_protocol_error_detail = detail;
    ctx_omni->fc_protocol_error_unit = ctx_omni->fc_unit_index;
    ctx_omni->fc_protocol_error_state =
        ctx_omni->fc_fsm ? ctx_omni->fc_fsm->state_label() : std::string();
    ctx_omni->fc_protocol_error_is_model = model_side;
    ctx_omni->fc_protocol_error =
        code.empty() ? detail : (detail.empty() ? code : code + ": " + detail);
}

static bool fc_sync_history(omni_context * ctx_omni) {
    if (!ctx_omni->fc_feeder) {
        return false;
    }
    omni::fc::Violation violation;
    const bool ok = ctx_omni->fc_feeder->sync(ctx_omni->fc_history, violation);
    if (!ok) {
        std::string detail = violation.message;
        const std::string prefix = violation.code + ": ";
        if (detail.rfind(prefix, 0) == 0) {
            detail = detail.substr(prefix.size());
        }
        fc_set_protocol_error(ctx_omni, violation.code, detail,
                              /*model_side=*/!ctx_omni->fc_constrained_decoding);
        LOG_ERR("O5 FC protocol violation: %s\n", ctx_omni->fc_protocol_error.c_str());
        if (std::getenv("OMNI_FC_TRACE")) {
            const auto & hist = ctx_omni->fc_history;
            const size_t from = hist.size() > 40 ? hist.size() - 40 : 0;
            std::string tail;
            for (size_t i = from; i < hist.size(); i++) {
                tail += common_token_to_piece(ctx_omni->ctx_llama, hist[i], /*special*/ true)
                        + "(" + std::to_string(hist[i]) + ") ";
            }
            fprintf(stderr, "[fc-trace] history tail (from %zu/%zu): %s\n",
                    from, hist.size(), tail.c_str());
            fflush(stderr);
        }
        fc_emit_warning(ctx_omni, violation.code, violation.message);
        return false;
    }
    if (!violation.code.empty()) {
        // raise mode tolerated violation (e.g. listen_before_spoken_turn_eos): warn, keep session
        LOG_WRN("O5 FC protocol warning (tolerated): %s\n", violation.message.c_str());
        fc_emit_warning(ctx_omni, violation.code, violation.message);
    }
    return true;
}

static bool fc_eval_ids(omni_context * ctx_omni, common_params * params,
                        const std::vector<int32_t> & ids, bool sync = true) {
    if (ids.empty()) {
        return true;
    }
    std::vector<llama_token> toks(ids.begin(), ids.end());
    if (!eval_tokens(ctx_omni, params, toks, params->n_batch, &ctx_omni->n_past)) {
        LOG_ERR("O5 FC: eval_tokens failed for %zu tokens\n", ids.size());
        o5_decode_failed(ctx_omni);
        return false;
    }
    ctx_omni->fc_history.insert(ctx_omni->fc_history.end(), ids.begin(), ids.end());
    return sync ? fc_sync_history(ctx_omni) : true;
}

static bool fc_eval_token(omni_context * ctx_omni, common_params * params,
                          llama_token id, bool sync = true) {
    if (id < 0) {
        return false;
    }
    return fc_eval_ids(ctx_omni, params, {id}, sync);
}

static bool fc_feed_framework_token(omni_context * ctx_omni, common_params * params,
                                    omni::fc::Sym symbol) {
    const int32_t id = omni::fc::token_id(ctx_omni->fc_token_ids, symbol);
    if (id < 0) {
        fc_set_protocol_error(ctx_omni, "unresolved_protocol_token",
                              std::string("unresolved protocol token: ")
                                  + omni::fc::symbol_name(symbol),
                              /*model_side=*/false);
        LOG_ERR("O5 FC: %s\n", ctx_omni->fc_protocol_error.c_str());
        return false;
    }
    if (std::getenv("OMNI_FC_TRACE")) {
        fprintf(stderr, "[fc-trace] framework: %s (tok %d) state=%s\n",
                omni::fc::symbol_name(symbol), (int) id,
                ctx_omni->fc_fsm->state_label().c_str());
        fflush(stderr);
    }
    return fc_eval_token(ctx_omni, params, id);
}

static bool fc_eval_ordinary_text(omni_context * ctx_omni, common_params * params,
                                  const std::string & text) {
    std::vector<int32_t> ids;
    std::string error;
    const omni::fc::FcTokenizeFn tokenize = [ctx_omni](const std::string & piece,
                                                       std::vector<int32_t> & out) {
        return fc_tokenize_ordinary(ctx_omni, piece, out);
    };
    if (!omni::fc::fc_encode_ordinary_text(ctx_omni->fc_token_ids, tokenize, text,
                                           ids, error)) {
        LOG_ERR("O5 FC: failed to encode ordinary text: %s\n", error.c_str());
        return false;
    }
    return fc_eval_ids(ctx_omni, params, ids, /*sync*/ true);
}

static std::string fc_alloc_public_id(omni_context * ctx_omni) {
    std::lock_guard<std::mutex> lock(ctx_omni->fc_state_mtx);
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "tc_%06llu",
                  static_cast<unsigned long long>(++ctx_omni->fc_public_id_seq));
    return buffer;
}

struct FcUnitInput {
    std::vector<omni::fc::FcEvent> events;
    std::vector<omni::fc::FcProcessedToolEvent> processed;
    std::vector<std::string> standalone_ids;
    std::vector<int32_t> encoded;
    std::string error;
    bool prepared = false;
};

static FcUnitInput fc_prepare_unit_input(omni_context * ctx_omni) {
    FcUnitInput in;
    {
        std::lock_guard<std::mutex> lock(ctx_omni->fc_state_mtx);
        in.events = ctx_omni->fc_tool_calls->take_events_for_unit();
        for (const omni::fc::FcEvent & event : in.events) {
            if (event.type == omni::fc::FcEventType::StandaloneEvent) {
                in.standalone_ids.push_back(event.event_id);
                continue;
            }
            std::string public_id = event.call_id;
            const auto it = ctx_omni->fc_internal_to_public.find(event.call_id);
            if (it != ctx_omni->fc_internal_to_public.end()) {
                public_id = it->second;
            }
            in.processed.push_back({
                event.type == omni::fc::FcEventType::ToolStarted ? "tool_started" : "tool_result",
                public_id,
            });
        }
    }
    if (in.events.empty()) {
        return in;
    }
    const omni::fc::FcTokenizeFn tokenize = [ctx_omni](const std::string & piece,
                                                       std::vector<int32_t> & out) {
        return fc_tokenize_ordinary(ctx_omni, piece, out);
    };
    if (!omni::fc::fc_encode_input_events(ctx_omni->fc_token_ids, tokenize, in.events,
                                          in.encoded, in.error)) {
        LOG_ERR("O5 FC: failed to encode input_event_slot: %s\n", in.error.c_str());
        in.encoded.clear();
    }
    if (in.encoded.size() > 128) {
        print_with_timestamp("O5 FC: input_event tokens=%zu events=%zu\n",
                             in.encoded.size(), in.events.size());
    }
    return in;
}

static bool fc_record_unit_prefill(omni_context * ctx_omni, FcUnitInput & in) {
    if (!in.error.empty()) {
        fc_emit_warning(ctx_omni, "input_event_encoding_failed", in.error);
    }
    const int32_t unit_start = omni::fc::token_id(ctx_omni->fc_token_ids, omni::fc::Sym::UnitStart);
    const int32_t spoken_start = omni::fc::token_id(ctx_omni->fc_token_ids,
                                                    omni::fc::Sym::AiSpokenSlotStart);
    if (unit_start < 0 || spoken_start < 0) {
        fc_set_protocol_error(ctx_omni, "unresolved_protocol_token",
                              "unresolved <unit> / <ai_spoken_slot>",
                              /*model_side=*/false);
        return false;
    }
    ctx_omni->fc_history.push_back(unit_start);
    ctx_omni->fc_history.insert(ctx_omni->fc_history.end(), in.encoded.begin(), in.encoded.end());
    ctx_omni->fc_history.push_back(spoken_start);
    ctx_omni->fc_unit_speaking = false;
    ctx_omni->fc_unit_tool_events = std::move(in.processed);
    ctx_omni->fc_unit_standalone_event_ids = std::move(in.standalone_ids);

    omni::fc::FcOutputEvent ev;
    ev.type = omni::fc::FcOutputEventType::UnitStarted;
    ev.unit_index = ctx_omni->fc_unit_index;
    ev.input_id = ctx_omni->fc_current_input_id;
    ev.tool_events = ctx_omni->fc_unit_tool_events;
    ev.standalone_event_ids = ctx_omni->fc_unit_standalone_event_ids;
    fc_emit(ctx_omni, std::move(ev));
    return fc_sync_history(ctx_omni);
}

static bool fc_open_non_spoken_slot(omni_context * ctx_omni, common_params * params) {
    if (ctx_omni->fc_non_spoken_slot_open.load(std::memory_order_acquire)) {
        return true;
    }
    ctx_omni->fc_non_spoken_slot_open.store(true, std::memory_order_release);
    if (!fc_feed_framework_token(ctx_omni, params, omni::fc::Sym::AiNonSpokenSlotStart)) {
        ctx_omni->fc_non_spoken_slot_open.store(false, std::memory_order_release);
        return false;
    }
    return true;
}

static bool fc_close_non_spoken_slot(omni_context * ctx_omni, common_params * params) {
    if (!ctx_omni->fc_non_spoken_slot_open.load(std::memory_order_acquire)) {
        return true;
    }
    ctx_omni->fc_non_spoken_slot_open = false;
    return fc_feed_framework_token(ctx_omni, params, omni::fc::Sym::AiNonSpokenSlotEnd);
}

static bool fc_close_unit(omni_context * ctx_omni, common_params * params) {
    return fc_feed_framework_token(ctx_omni, params, omni::fc::Sym::UnitEnd);
}

static std::string fc_utf8_stream(std::string & pending, const std::string & fragment,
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
        // Validate the bytes of the sequence that are already available and
        // reject overlong encodings, UTF-16 surrogates and code points above
        // U+10FFFF, so everything this returns is valid for json::dump().
        // A malformed prefix is replaced immediately instead of being held in
        // pending (which would delay or drop the bytes after it on flush).
        bool ok = true;
        bool incomplete = false;
        for (int j = 1; j <= need; ++j) {
            if (i + (size_t) j >= input.size()) {
                incomplete = true;
                break;
            }
            const unsigned char b = static_cast<unsigned char>(input[i + j]);
            if ((b & 0xC0) != 0x80) {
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

static void fc_reset_session_state(omni_context * ctx_omni) {
    std::lock_guard<std::mutex> lock(ctx_omni->fc_state_mtx);
    ctx_omni->fc_history.clear();
    ctx_omni->fc_fsm = std::make_unique<omni::fc::FcFsm>();
    auto is_ordinary = [ctx_omni](int32_t id) { return fc_is_ordinary_token(ctx_omni, id); };
    ctx_omni->fc_feeder = std::make_unique<omni::fc::FsmTokenFeeder>(
        ctx_omni->fc_token_ids, *ctx_omni->fc_fsm, std::move(is_ordinary));
    ctx_omni->fc_fsm->set_tolerate_listen_during_open_turn(
        !ctx_omni->fc_constrained_decoding);
    ctx_omni->fc_tool_calls = std::make_unique<omni::fc::FcToolCallManager>();

    ctx_omni->fc_internal_to_public.clear();
    ctx_omni->fc_public_to_internal.clear();
    ctx_omni->fc_public_id_seq = 0;

    ctx_omni->fc_unit_index = -1;
    ctx_omni->fc_current_input_id.clear();
    ctx_omni->fc_unit_speaking = false;
    ctx_omni->fc_unit_tool_events.clear();
    ctx_omni->fc_unit_standalone_event_ids.clear();
    ctx_omni->fc_ns_block = omni_context::FcBlock::None;
    ctx_omni->fc_ns_think_text.clear();
    ctx_omni->fc_ns_tool_wire.clear();
    ctx_omni->fc_ns_tool_public_id.clear();
    ctx_omni->fc_ns_utf8_pending.clear();
    ctx_omni->fc_spoken_utf8_pending.clear();
    ctx_omni->fc_non_spoken_slot_open = false;
    ctx_omni->fc_protocol_error.clear();
    ctx_omni->fc_protocol_error_code.clear();
    ctx_omni->fc_protocol_error_detail.clear();
    ctx_omni->fc_protocol_error_state.clear();
    ctx_omni->fc_protocol_error_unit = -1;
    ctx_omni->fc_protocol_error_is_model = false;
    ctx_omni->fc_last_non_spoken_steps.store(-1, std::memory_order_relaxed);
}

void omni_fc_reset_session(struct omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->fc_mode) {
        return;
    }
    fc_reset_session_state(ctx_omni);
}

bool omni_fc_setup_session(struct omni_context * ctx_omni,
                           const std::string & tools_json,
                           const std::vector<omni_context::FcSystemSegment> & segments,
                           bool generate_audio,
                           bool constrained,
                           bool greedy,
                           std::string & error) {
    error.clear();
    if (!ctx_omni || !ctx_omni->fc_mode) {
        error = "FC mode is not enabled";
        return false;
    }

    omni::fc::FcToolSchemas schemas;
    if (!omni::fc::fc_parse_tool_schemas(tools_json, schemas, error)) {
        return false;
    }
    std::string block_error;
    std::string tools_block = omni::fc::fc_render_tool_system_block(tools_json, block_error);
    if (!block_error.empty()) {
        error = block_error;
        return false;
    }

    fc_reset_session_state(ctx_omni);
    ctx_omni->fc_system_segments = segments;
    ctx_omni->fc_system_tools_block = std::move(tools_block);
    ctx_omni->fc_tool_schemas = std::move(schemas);
    ctx_omni->fc_generate_audio = generate_audio;
    ctx_omni->fc_constrained_decoding = constrained;
    if (ctx_omni->fc_fsm) {
        ctx_omni->fc_fsm->set_tolerate_listen_during_open_turn(!constrained);
    }
    ctx_omni->fc_greedy = greedy;

    std::string budget_error;
    if (!ctx_omni->fc_budget.validate(budget_error)) {
        error = "invalid unit_policy: " + budget_error;
        return false;
    }
    print_with_timestamp(
        "O5 FC session: %zu system segments, %zu tools, budget listening=%d speaking=%d, "
        "constrained=%d greedy=%d\n",
        ctx_omni->fc_system_segments.size(), ctx_omni->fc_tool_schemas.size(),
        ctx_omni->fc_budget.budget_for(0, false), ctx_omni->fc_budget.budget_for(0, true),
        (int) constrained, (int) greedy);
    return true;
}

bool omni_fc_queue_tool_result(struct omni_context * ctx_omni,
                               const std::string & tool_call_id,
                               const std::string & content,
                               std::string & error) {
    error.clear();
    if (!ctx_omni || !ctx_omni->fc_mode) {
        error = "FC mode is not enabled";
        return false;
    }
    std::lock_guard<std::mutex> lock(ctx_omni->fc_state_mtx);
    if (!ctx_omni->fc_tool_calls) {
        error = "FC session is not initialized";
        return false;
    }
    const auto it = ctx_omni->fc_public_to_internal.find(tool_call_id);
    if (it == ctx_omni->fc_public_to_internal.end()) {
        error = "unknown tool_call_id: " + tool_call_id;
        return false;
    }
    return ctx_omni->fc_tool_calls->queue_tool_response(it->second, content, error);
}

void omni_fc_queue_standalone_event(struct omni_context * ctx_omni,
                                    const std::string & content,
                                    const std::string & event_id) {
    if (!ctx_omni || !ctx_omni->fc_mode) {
        return;
    }
    std::lock_guard<std::mutex> lock(ctx_omni->fc_state_mtx);
    if (ctx_omni->fc_tool_calls) {
        ctx_omni->fc_tool_calls->queue_standalone_event(content, event_id);
    }
}

void omni_fc_set_event_callback(struct omni_context * ctx_omni,
                                omni::fc::FcOutputEventCb cb) {
    if (ctx_omni) {
        ctx_omni->fc_event_cb = std::move(cb);
    }
}

void omni_set_unit_timing_callback(struct omni_context * ctx_omni, unit_timing_cb_t cb) {
    if (ctx_omni) {
        ctx_omni->unit_timing_cb = std::move(cb);
    }
}

void omni_fc_set_input_id(struct omni_context * ctx_omni, const std::string & input_id) {
    if (ctx_omni) {
        ctx_omni->fc_current_input_id = input_id;
    }
}

bool omni_fc_enabled(const struct omni_context * ctx_omni) {
    return ctx_omni != nullptr && ctx_omni->fc_mode;
}

const std::string & omni_fc_protocol_error(const struct omni_context * ctx_omni) {
    static const std::string empty;
    return ctx_omni ? ctx_omni->fc_protocol_error : empty;
}

const char * omni_llm_fail_reason(const struct omni_context * ctx_omni) {
    return ctx_omni ? ctx_omni->llm_fail_reason.load() : nullptr;
}

const std::string & omni_fc_protocol_error_code(const struct omni_context * ctx_omni) {
    static const std::string empty;
    return ctx_omni ? ctx_omni->fc_protocol_error_code : empty;
}

const std::string & omni_fc_protocol_error_detail(const struct omni_context * ctx_omni) {
    static const std::string empty;
    return ctx_omni ? ctx_omni->fc_protocol_error_detail : empty;
}

const std::string & omni_fc_protocol_error_state(const struct omni_context * ctx_omni) {
    static const std::string empty;
    return ctx_omni ? ctx_omni->fc_protocol_error_state : empty;
}

int omni_fc_protocol_error_unit(const struct omni_context * ctx_omni) {
    return ctx_omni ? ctx_omni->fc_protocol_error_unit : -1;
}

bool omni_fc_protocol_error_is_model(const struct omni_context * ctx_omni) {
    return ctx_omni && ctx_omni->fc_protocol_error_is_model;
}


// Return the newly sampled text piece by value; callers own it, no state shared
// across sessions.
static std::string sample(struct common_sampler * smpl, struct omni_context * ctx_omni, common_params* params, int * n_past) {
    const llama_token id = common_sampler_sample(smpl, ctx_omni->ctx_llama, -1);
    common_sampler_accept(smpl, id, true);
    std::string ret;
    if (llama_vocab_is_eog(llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama)), id)) {
        ret = "</s>";
    } else {
        ret = common_token_to_piece(ctx_omni->ctx_llama, id);
    }
    eval_id(ctx_omni, params, id, n_past);
    return ret;
}

static std::string sample_with_hidden(struct common_sampler * smpl, struct omni_context * ctx_omni, common_params* params, int * n_past, float *& hidden_states) {
    const llama_token id = common_sampler_sample(smpl, ctx_omni->ctx_llama, -1);
    common_sampler_accept(smpl, id, true);
    std::string ret;
    if (llama_vocab_is_eog(llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama)), id)) {
        ret = "</s>";
    } else {
        ret = common_token_to_piece(ctx_omni->ctx_llama, id);
    }
    eval_id_with_hidden(ctx_omni, params, id, n_past, hidden_states);
    return ret;
}

static std::string llama_loop(struct omni_context * ctx_omni, common_params *params, struct common_sampler * smpl, int &n_past) {
    std::string tmp = sample(smpl, ctx_omni, params, &n_past);
    return tmp;
}

static std::string sample_with_hidden_and_token(struct common_sampler * smpl, struct omni_context * ctx_omni, common_params* params, int * n_past, float *& hidden_states, llama_token & token_id) {
    float * logits = llama_get_logits_ith(ctx_omni->ctx_llama, -1);
    
    if (ctx_omni->duplex_mode) {
        if (logits != nullptr) {
            if (ctx_omni->special_token_listen >= 0) {
                // listen_prob_bias = log(listen_prob_scale) ≈ (listen_prob_scale - 1.0) for small values
                float listen_bias = (ctx_omni->listen_prob_scale - 1.0f) * 2.0f;
                logits[ctx_omni->special_token_listen] += listen_bias;
            }
            
            // Python: self.forbidden_token_ids = [self.tts_pad_id] + list(bad_token_ids)
            //         logits[:, self.forbidden_token_ids] = float("-inf")
            if (ctx_omni->special_token_tts_pad >= 0) {
                logits[ctx_omni->special_token_tts_pad] = -INFINITY;
            }

            // Slot boundaries are host-written and never sampled.
            if (ctx_omni->duplex_slot_protocol) {
                const llama_token slot_boundaries[] = {
                    ctx_omni->special_token_user_video_slot_start, ctx_omni->special_token_user_video_slot_end,
                    ctx_omni->special_token_user_audio_slot_start, ctx_omni->special_token_user_audio_slot_end,
                    ctx_omni->special_token_ai_spoken_slot_start,  ctx_omni->special_token_ai_spoken_slot_end,
                };
                for (llama_token t : slot_boundaries) {
                    if (t >= 0) logits[t] = -INFINITY;
                }
            }

            if (ctx_omni->length_penalty != 1.0f && ctx_omni->special_token_turn_eos >= 0) {
                float eos_logit = logits[ctx_omni->special_token_turn_eos];
                if (eos_logit > 0) {
                    logits[ctx_omni->special_token_turn_eos] = eos_logit / ctx_omni->length_penalty;
                } else {
                    logits[ctx_omni->special_token_turn_eos] = eos_logit * ctx_omni->length_penalty;
                }
            }
        }
    }
    
    if (!ctx_omni->duplex_mode && ctx_omni->length_penalty != 1.0f && ctx_omni->special_token_tts_eos >= 0) {
        if (logits != nullptr) {
            float eos_logit = logits[ctx_omni->special_token_tts_eos];
            if (eos_logit > 0) {
                logits[ctx_omni->special_token_tts_eos] = eos_logit / ctx_omni->length_penalty;
            } else {
                logits[ctx_omni->special_token_tts_eos] = eos_logit * ctx_omni->length_penalty;
            }
        }
    }
    
    const llama_token id = common_sampler_sample(smpl, ctx_omni->ctx_llama, -1);
    token_id = id;
    common_sampler_accept(smpl, id, true);
    std::string ret;
    if (llama_vocab_is_eog(llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama)), id)) {
        ret = "</s>";
    } else {
        ret = common_token_to_piece(ctx_omni->ctx_llama, id);
    }
    eval_id_with_hidden(ctx_omni, params, id, n_past, hidden_states);
    return ret;
}

static std::string duplex_trace_logits(struct omni_context * ctx_omni, int k) {
    const float * logits = llama_get_logits_ith(ctx_omni->ctx_llama, -1);
    if (!logits) return "\"top_ids\":[],\"top_logits\":[]";
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama)));
    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; i++) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    std::vector<int> ids(idx.begin(), idx.begin() + k);
    std::vector<float> vals;
    for (int id : ids) vals.push_back(logits[id]);
    auto at = [&](llama_token t) { return t >= 0 && t < n_vocab ? logits[t] : 0.0f; };
    char buf[256];
    snprintf(buf, sizeof(buf), ",\"listen_logit\":%.5f,\"speak_logit\":%.5f,\"chunk_eos_logit\":%.5f",
             at(ctx_omni->special_token_listen), at(ctx_omni->special_token_speak), at(ctx_omni->special_token_chunk_eos));
    return "\"top_ids\":" + duplex_trace_arr(ids) + ",\"top_logits\":" + duplex_trace_arr(vals) + buf;
}

static std::string llama_loop_with_hidden(struct omni_context * ctx_omni, common_params *params, struct common_sampler * smpl, int &n_past, float *& hidden_states) {
    llama_token dummy_token;
    std::string tmp = sample_with_hidden_and_token(smpl, ctx_omni, params, &n_past, hidden_states, dummy_token);
    return tmp;
}

static std::string llama_loop_with_hidden_and_token(struct omni_context * ctx_omni, common_params *params, struct common_sampler * smpl, int &n_past, float *& hidden_states, llama_token & token_id) {
    std::string tmp = sample_with_hidden_and_token(smpl, ctx_omni, params, &n_past, hidden_states, token_id);
    return tmp;
}

//
// TTS specific helper functions
//

// Helper function to get RNG from sampler chain for multinomial sampling
// Uses common_sampler_get_rng() from common/sampling.cpp
// This ensures audio_bos sampling uses the same RNG as non-audio_bos sampling
static std::mt19937* get_sampler_rng(struct common_sampler * smpl) {
    void* rng_ptr = common_sampler_get_rng(smpl);
    return static_cast<std::mt19937*>(rng_ptr);
}

// ==============================================================================
// forward(x): relu(linear1(x)) -> linear2
// ==============================================================================
bool projector_weights_load(projector_weights & w, const std::string & fname, bool use_cuda) {
    if (w.initialized) {
        return true;
    }
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params meta_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(fname.c_str(), meta_params);
    if (!ctx_gguf) {
        LOG_ERR("Projector: failed to open '%s'\n", fname.c_str());
        if (ctx_meta) {
            ggml_free(ctx_meta);
        }
        return false;
    }
    auto fail = [&]() {
        gguf_free(ctx_gguf);
        if (ctx_meta) {
            ggml_free(ctx_meta);
        }
        projector_weights_free(w);
        return false;
    };
    int64_t proj_in_dim = 0;
    int64_t proj_out_dim = 0;
    {
        struct ggml_tensor * l1 = ctx_meta ? ggml_get_tensor(ctx_meta, "linear1.weight") : nullptr;
        struct ggml_tensor * b1 = ctx_meta ? ggml_get_tensor(ctx_meta, "linear1.bias") : nullptr;
        struct ggml_tensor * l2 = ctx_meta ? ggml_get_tensor(ctx_meta, "linear2.weight") : nullptr;
        struct ggml_tensor * b2 = ctx_meta ? ggml_get_tensor(ctx_meta, "linear2.bias") : nullptr;
        if (!l1 || !b1 || !l2 || !b2) {
            LOG_ERR("Projector: '%s' is missing required linear1/linear2 weight or bias tensors\n", fname.c_str());
            return fail();
        }
        proj_out_dim = ggml_n_dims(b1) == 1 ? b1->ne[0] : 0;
        if (ggml_n_dims(l1) == 2 && l1->ne[1] == proj_out_dim) {
            proj_in_dim = l1->ne[0];
        }
        if (proj_in_dim <= 0 || proj_out_dim <= 0 ||
            ggml_n_dims(b2) != 1 || b2->ne[0] != proj_out_dim ||
            ggml_n_dims(l2) != 2 || l2->ne[0] != proj_out_dim || l2->ne[1] != proj_out_dim) {
            LOG_ERR("Projector: '%s' has invalid tensor dimensions (in_dim=%lld, out_dim=%lld)\n",
                    fname.c_str(), (long long) proj_in_dim, (long long) proj_out_dim);
            return fail();
        }
    }

#if defined(GGML_USE_CUDA) || defined(GGML_USE_VULKAN)
    if (use_cuda) {
        // Vulkan reports integrated GPUs as IGPU; discrete GPUs take priority.
        w.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, NULL);
        if (!w.backend) {
            w.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, NULL);
        }
        if (!w.backend) {
            w.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
        }
    } else {
        w.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    }
#else
    (void)use_cuda;
    w.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
#endif

    if (!w.backend) {
        LOG_ERR("Projector: failed to init backend\n");
        return fail();
    }
    // A few small matmuls: run them on the calling (TTS) thread. Building a fresh
    // spinning CPU thread pool per call cost tens of ms on the projectors.
    if (ggml_backend_is_cpu(w.backend)) {
        ggml_backend_cpu_set_n_threads(w.backend, 1);
    }

    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf);

    size_t ctx_size = ggml_tensor_overhead() * n_tensors;
    struct ggml_init_params ctx_params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    w.ctx_w = ggml_init(ctx_params);
    if (!w.ctx_w) {
        LOG_ERR("Projector: failed to init ggml context\n");
        return fail();
    }

    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        enum ggml_type type = gguf_get_tensor_type(ctx_gguf, i);
        struct ggml_tensor * tensor = nullptr;

        if (strcmp(name, "linear1.weight") == 0) {
            tensor = ggml_new_tensor_2d(w.ctx_w, type, proj_in_dim, proj_out_dim);
            w.layer.linear1_weight = tensor;
            w.hparams.in_dim = (int)proj_in_dim;
            w.hparams.out_dim = (int)proj_out_dim;
        } else if (strcmp(name, "linear1.bias") == 0) {
            tensor = ggml_new_tensor_1d(w.ctx_w, type, proj_out_dim);
            w.layer.linear1_bias = tensor;
        } else if (strcmp(name, "linear2.weight") == 0) {
            tensor = ggml_new_tensor_2d(w.ctx_w, type, proj_out_dim, proj_out_dim);
            w.layer.linear2_weight = tensor;
        } else if (strcmp(name, "linear2.bias") == 0) {
            tensor = ggml_new_tensor_1d(w.ctx_w, type, proj_out_dim);
            w.layer.linear2_bias = tensor;
        } else {
            continue;
        }

        if (tensor) {
            ggml_set_name(tensor, name);
        }
    }

    if (!w.layer.linear1_weight || !w.layer.linear1_bias ||
        !w.layer.linear2_weight || !w.layer.linear2_bias) {
        LOG_ERR("Projector: '%s' failed to bind required linear1/linear2 tensors\n", fname.c_str());
        return fail();
    }

    w.buf_w = ggml_backend_alloc_ctx_tensors(w.ctx_w, w.backend);
    if (!w.buf_w) {
        LOG_ERR("Projector: failed to allocate weight buffer\n");
        return fail();
    }

    FILE * f = fopen(fname.c_str(), "rb");
    if (!f) {
        LOG_ERR("Projector: failed to open file for reading\n");
        return fail();
    }

    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        struct ggml_tensor * tensor = ggml_get_tensor(w.ctx_w, name);
        if (!tensor) continue;

        size_t offset = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, i);
        fseek(f, offset, SEEK_SET);

        size_t tensor_size = ggml_nbytes(tensor);
        void * data = malloc(tensor_size);
        if (!data || fread(data, 1, tensor_size, f) != tensor_size) {
            LOG_ERR("Projector: failed to read tensor %s\n", name);
            free(data);
            fclose(f);
            return fail();
        }

        ggml_backend_tensor_set(tensor, data, 0, tensor_size);
        free(data);
    }

    fclose(f);
    gguf_free(ctx_gguf);
    if (ctx_meta) {
        ggml_free(ctx_meta);
    }

    w.initialized = true;
    return true;
}

void projector_weights_free(projector_weights & w) {
    if (w.ctx_w) ggml_free(w.ctx_w);
    if (w.buf_w) ggml_backend_buffer_free(w.buf_w);
    if (w.backend) ggml_backend_free(w.backend);
    w = projector_weights{};
}

bool projector_init(projector_model & model, const projector_weights * w, bool use_cuda) {
    if (model.initialized) {
        return true;
    }
    if (w == nullptr || !w->initialized) {
        return false;
    }

#if defined(GGML_USE_CUDA) || defined(GGML_USE_VULKAN)
    if (use_cuda) {
        // Vulkan reports integrated GPUs as IGPU; discrete GPUs take priority.
        model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, NULL);
        if (!model.backend) {
            model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, NULL);
        }
        if (!model.backend) {
            model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
        }
    } else {
        model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    }
#else
    (void)use_cuda;
    model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
#endif

    if (!model.backend) {
        LOG_ERR("Projector: failed to init exec backend\n");
        return false;
    }
    if (ggml_backend_is_cpu(model.backend)) {
        ggml_backend_cpu_set_n_threads(model.backend, 1);
    }

    model.buf_type = ggml_backend_get_default_buffer_type(model.backend);
    model.w = w;
    model.initialized = true;
    return true;
}

void projector_free(projector_model & model) {
    for (auto & it : model.graphs) {
        if (it.second.buf) ggml_backend_buffer_free(it.second.buf);
        if (it.second.ctx) ggml_free(it.second.ctx);
    }
    model.graphs.clear();
    if (model.backend) ggml_backend_free(model.backend);
    model.backend = nullptr;
    model.buf_type = nullptr;
    model.w = nullptr;
    model.initialized = false;
}

static struct ggml_cgraph * projector_build_graph(const projector_weights & w, struct ggml_context * ctx, struct ggml_tensor * input) {
    struct ggml_cgraph * gf = ggml_new_graph(ctx);

    // linear1 + relu
    struct ggml_tensor * hidden = ggml_mul_mat(ctx, w.layer.linear1_weight, input);
    hidden = ggml_add(ctx, hidden, w.layer.linear1_bias);
    hidden = ggml_relu(ctx, hidden);

    // linear2
    struct ggml_tensor * output = ggml_mul_mat(ctx, w.layer.linear2_weight, hidden);
    output = ggml_add(ctx, output, w.layer.linear2_bias);

    ggml_build_forward_expand(gf, output);
    return gf;
}

std::vector<float> projector_forward(projector_model & model, const float * input_data, int n_tokens) {
    if (!model.initialized || model.w == nullptr) {
        LOG_ERR("projector_forward: projector model is not initialized\n");
        return {};
    }
    const projector_weights & w = *model.w;
    const int in_dim = w.hparams.in_dim;
    const int out_dim = w.hparams.out_dim;

    if (n_tokens <= 0 || n_tokens > 10000) {
        LOG_ERR("projector_forward: invalid n_tokens=%d\n", n_tokens);
        return {};
    }
    if (in_dim <= 0 || in_dim > 10000 || out_dim <= 0 || out_dim > 10000) {
        LOG_ERR("projector_forward: invalid dimensions in_dim=%d, out_dim=%d\n", in_dim, out_dim);
        return {};
    }

    projector_model::graph & g = model.graphs[n_tokens];
    if (!g.gf) {
        size_t ctx_size = ggml_tensor_overhead() * 10 + ggml_graph_overhead();
        struct ggml_init_params params = {
            /*.mem_size   = */ ctx_size,
            /*.mem_buffer = */ nullptr,
            /*.no_alloc   = */ true,
        };
        g.ctx = ggml_init(params);

        g.input = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, in_dim, n_tokens);
        ggml_set_name(g.input, "input");
        ggml_set_input(g.input);

        g.gf     = projector_build_graph(w, g.ctx, g.input);
        g.output = ggml_graph_node(g.gf, ggml_graph_n_nodes(g.gf) - 1);

        g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, model.backend);
        if (!g.buf) {
            LOG_ERR("Projector: failed to allocate compute buffer\n");
            ggml_free(g.ctx);
            model.graphs.erase(n_tokens);
            return {};
        }
    }

    ggml_backend_tensor_set(g.input, input_data, 0, n_tokens * in_dim * sizeof(float));

    enum ggml_status status = ggml_backend_graph_compute(model.backend, g.gf);
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("Projector: graph compute failed with status %d\n", (int)status);
        return {};
    }

    std::vector<float> result(n_tokens * out_dim);
    ggml_backend_tensor_get(g.output, result.data(), 0, n_tokens * out_dim * sizeof(float));
    return result;
}
// ==============================================================================

// Load TTS weights from GGUF file
// Load TTS aux weights (emb_code, emb_text, projector_semantic, head_code) from
// the TTS GGUF into a shared tts_weights set.
bool load_tts_weights_from_gguf(struct tts_weights * w, const char * tts_model_path) {
    if (w == nullptr) {
        return false;
    }

    auto ggml_tensor_to_f32 = [](const ggml_tensor * t, float * dst, int64_t n) {
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(dst, t->data, size_t(n)*sizeof(float));
        } else {
            const auto * traits = ggml_get_type_traits(t->type);
            if (!traits || !traits->to_float) {
                LOG_ERR("TTS: no float converter for %s (%s)\n", t->name, ggml_type_name(t->type));
                return false;
            }
            traits->to_float(t->data, dst, n);
        }
        return true;
    };

    struct tensor_storage {
        std::shared_ptr<const uint8_t> mapping;
        ggml_context_ptr meta;
    };
    auto storage = std::make_shared<tensor_storage>();
    size_t length = 0;
    try {
        storage->mapping = llama_map_file_readonly(tts_model_path, length);
    } catch (const std::runtime_error & e) {
        LOG_DBG("TTS: using buffered GGUF reads for %s: %s\n", tts_model_path, e.what());
    }
    ggml_context * ctx_meta = nullptr;
    const gguf_init_params params{bool(storage->mapping), &ctx_meta};
    gguf_context_ptr parsed(storage->mapping ? gguf_init_from_buffer(storage->mapping.get(), length, params)
                                            : gguf_init_from_file(tts_model_path, params));
    storage->meta.reset(ctx_meta);
    auto * ctx_gguf = parsed.get();
    if (!ctx_gguf || !ctx_meta) {
        LOG_ERR("TTS: failed to load GGUF file: %s\n", tts_model_path);
        return false;
    }
    if (storage->mapping) {
        const size_t base = gguf_get_data_offset(ctx_gguf);
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx_gguf); ++i) {
            auto * tensor = ggml_get_tensor(ctx_meta, gguf_get_tensor_name(ctx_gguf, i));
            const size_t offset = gguf_get_tensor_offset(ctx_gguf, i);
            if (base > length || offset > length-base || ggml_nbytes(tensor) > length-base-offset) {
                LOG_ERR("TTS: tensor %s exceeds the file size\n", tensor->name);
                return false;
            }
            // The parser owns metadata. These bytes stay read-only and live with the mapping.
            tensor->data = const_cast<uint8_t *>(storage->mapping.get() + base + offset);
        }
    }
    struct release_floats {
        void operator()(float * p) const { std::free(p); }
    };
    using float_buffer = std::unique_ptr<float, release_floats>;
    const int hidden = w->model ? llama_n_embd(w->model.get()) : 768;
    constexpr int audio_vocab = 6562;
    constexpr int code_width = 768;
    float_buffer code;
    if (auto * tensor = ggml_get_tensor(ctx_meta, "emb_code.0.weight")) {
        if (!ggml_is_matrix(tensor) ||
            !((tensor->ne[0] == code_width && tensor->ne[1] == audio_vocab) ||
              (tensor->ne[0] == audio_vocab && tensor->ne[1] == code_width))) {
            LOG_ERR("TTS: unexpected emb_code.0.weight shape [%lld, %lld]\n",
                    (long long) tensor->ne[0], (long long) tensor->ne[1]);
            return false;
        }
        const size_t count = size_t(audio_vocab)*code_width;
        code.reset(static_cast<float *>(std::malloc(count*sizeof(float))));
        if (!code) {
            LOG_ERR("TTS: failed to allocate emb_code.0.weight\n");
            return false;
        }
        // Both accepted encodings store the code table in token-major order.
        if (!ggml_tensor_to_f32(tensor, code.get(), count)) { return false; }
    }

    auto * text = ggml_get_tensor(ctx_meta, "emb_text.weight");
    if (!text || !ggml_is_matrix(text) || text->ne[0] != hidden || text->ne[1] <= 0) {
        LOG_ERR("TTS: expected emb_text.weight with %d columns and at least one row\n", hidden);
        return false;
    }
    std::shared_ptr<const ggml_tensor> text_table;
    if (storage->mapping && (text->type == GGML_TYPE_F16 || text->type == GGML_TYPE_F32)) {
        text_table = {storage, text};
    } else {
        const ggml_type kept = text->type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        const size_t bytes = size_t(text->ne[1])*ggml_row_size(kept, hidden);
        std::shared_ptr<ggml_context> ctx(ggml_init({ggml_tensor_overhead()+bytes, nullptr, false}), ggml_free);
        if (!ctx) {
            LOG_ERR("TTS: failed to allocate text embedding storage\n");
            return false;
        }
        auto * table = ggml_new_tensor_2d(ctx.get(), kept, hidden, text->ne[1]);
        if (text->type == kept) {
            std::memcpy(table->data, text->data, bytes);
        } else if (!ggml_tensor_to_f32(text, static_cast<float *>(table->data), ggml_nelements(table))) {
            return false;
        }
        text_table = {ctx, table};
    }
    const char * names[] = {
        "projector_semantic.linear1.weight", "projector_semantic.linear1.bias",
        "projector_semantic.linear2.weight", "projector_semantic.linear2.bias"
    };
    float_buffer projection[4];
    int projector_in = 0, projector_out = 0;
    for (int i = 0; i < 4; ++i) {
        auto * tensor = ggml_get_tensor(ctx_meta, names[i]);
        if (!tensor || (i % 2 == 0 ? !ggml_is_matrix(tensor) : !ggml_is_vector(tensor))) {
            LOG_ERR("TTS: missing or invalid %s\n", names[i]);
            return false;
        }
        const int64_t count = ggml_nelements(tensor);
        projection[i].reset(static_cast<float *>(std::malloc(size_t(count)*sizeof(float))));
        if (!projection[i]) {
            LOG_ERR("TTS: failed to allocate %s\n", names[i]);
            return false;
        }
        const bool input_major = tensor->ne[0] == hidden && tensor->ne[1] != hidden;
        if (i % 2 == 0 && !input_major) {
            const int64_t in = tensor->ne[0], out = tensor->ne[1];
            std::vector<float> values(count);
            if (!ggml_tensor_to_f32(tensor, values.data(), count)) { return false; }
            for (int64_t j = 0; j < in; ++j) {
                for (int64_t k = 0; k < out; ++k) {
                    projection[i].get()[j*out+k] = values[k*in+j];
                }
            }
        } else if (!ggml_tensor_to_f32(tensor, projection[i].get(), count)) {
            return false;
        }
        if (i == 0) {
            projector_in  = int(tensor->ne[input_major ? 1 : 0]);
            projector_out = int(tensor->ne[input_major ? 0 : 1]);
        }
    }

    auto * tensor = ggml_get_tensor(ctx_meta, "head_code.0.weight");
    if (!tensor || !ggml_is_matrix(tensor) ||
        !((tensor->ne[0] == hidden && tensor->ne[1] == audio_vocab) ||
          (tensor->ne[0] == audio_vocab && tensor->ne[1] == hidden))) {
        LOG_ERR("TTS: expected head_code.0.weight for hidden size %d and audio vocabulary %d\n", hidden, audio_vocab);
        return false;
    }
    const bool hidden_major = tensor->ne[0] == audio_vocab;
    print_with_timestamp("TTS: head_code shape: dim0=%ld, dim1=%ld, layout=%s\n",
                         (long) tensor->ne[0], (long) tensor->ne[1], hidden_major ? "hidden_major" : "audio_major");
    auto head = std::make_unique<tts_output_head>();
    if (tensor->type != GGML_TYPE_F16 ||
        !head->pack_f16(static_cast<const ggml_fp16_t *>(tensor->data), audio_vocab, hidden, hidden_major)) {
        std::vector<float> values(size_t(audio_vocab)*hidden);
        if (!ggml_tensor_to_f32(tensor, values.data(), values.size())) { return false; }
        if (hidden_major) {
            std::vector<float> transposed(values.size());
            for (int i = 0; i < audio_vocab; ++i) {
                for (int j = 0; j < hidden; ++j) {
                    transposed[size_t(i)*hidden+j] = values[size_t(j)*audio_vocab+i];
                }
            }
            values.swap(transposed);
        }
        head->set_dense(std::move(values));
    }

    // Publish a complete set together. A failed reload leaves the active set intact.
    std::free(w->emb_code_weight);
    w->emb_code_weight = code.release();
    w->emb_code_vocab_size = w->emb_code_weight ? audio_vocab : 0;
    w->emb_code_hidden_size = w->emb_code_weight ? code_width : 0;
    w->emb_code_stored_as_transposed = false;
    w->emb_text_weight = std::move(text_table);
    float ** destinations[] = {&w->projector_semantic_linear1_weight, &w->projector_semantic_linear1_bias,
                               &w->projector_semantic_linear2_weight, &w->projector_semantic_linear2_bias};
    for (int i = 0; i < 4; ++i) {
        std::free(*destinations[i]);
        *destinations[i] = projection[i].release();
    }
    w->projector_semantic_input_dim = projector_in;
    w->projector_semantic_output_dim = projector_out;
    delete w->head_code_weight;
    w->head_code_weight = head.release();
    w->head_code_hidden_size = hidden;
    w->head_code_num_audio_tokens = audio_vocab;
    return true;
}

static bool tts_emb_text(struct omni_context * ctx_omni, llama_token token_id, float * embedding_out, int tts_n_embd) {
    // Check if weights are loaded
    if (!ctx_omni->tts_w || !ctx_omni->tts_w->emb_text_weight) {
        LOG_ERR("TTS: emb_text_weight not loaded\n");
        return false;
    }
    
    // Check token_id range
    if (token_id < 0 || token_id >= (int) ctx_omni->tts_w->emb_text_weight->ne[1]) {
        LOG_ERR("TTS: token_id %d out of range [0, %d)\n", token_id, (int) ctx_omni->tts_w->emb_text_weight->ne[1]);
        return false;
    }
    
    // Check embedding dimension
    if (tts_n_embd != (int) ctx_omni->tts_w->emb_text_weight->ne[0]) {
        LOG_ERR("TTS: tts_n_embd (%d) != emb_text_hidden_size (%d)\n", tts_n_embd, (int) ctx_omni->tts_w->emb_text_weight->ne[0]);
        return false;
    }
    
    const auto & table = *ctx_omni->tts_w->emb_text_weight;
    const auto * row = static_cast<const uint8_t *>(table.data) + size_t(token_id)*table.nb[1];
    if (table.type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(row), embedding_out, tts_n_embd);
    } else {
        std::memcpy(embedding_out, row, table.nb[1]);
    }
    return true;
}

// 
// 
//     hidden_proj = ReLU(linear1(hidden) + bias1)  // (1, 4096) @ (4096, 768) = (1, 768)
//     hidden_proj = linear2(hidden_proj) + bias2    // (1, 768) @ (768, 768) = (1, 768)
static bool tts_projector_semantic(struct omni_context * ctx_omni, 
                                    const float * llm_hidden_states, int n_tokens, int llm_n_embd,
                                    float * projected_hidden_states, int tts_n_embd) {
    if (ctx_omni->projector.initialized) {
        if (llm_n_embd != ctx_omni->projector.w->hparams.in_dim) {
            LOG_ERR("TTS: llm_n_embd (%d) != projector in_dim (%d)\n", 
                    llm_n_embd, ctx_omni->projector.w->hparams.in_dim);
            return false;
        }
        if (tts_n_embd != ctx_omni->projector.w->hparams.out_dim) {
            LOG_ERR("TTS: tts_n_embd (%d) != projector out_dim (%d)\n", 
                    tts_n_embd, ctx_omni->projector.w->hparams.out_dim);
            return false;
        }
        
        std::vector<float> result = projector_forward(ctx_omni->projector, llm_hidden_states, n_tokens);
        if (result.empty()) {
            LOG_ERR("TTS: projector_forward failed\n");
            return false;
        }
        
        memcpy(projected_hidden_states, result.data(), n_tokens * tts_n_embd * sizeof(float));
        return true;
    }
    
    // Check if weights are loaded
    if (!ctx_omni->tts_w ||
        !ctx_omni->tts_w->projector_semantic_linear1_weight || 
        !ctx_omni->tts_w->projector_semantic_linear1_bias ||
        !ctx_omni->tts_w->projector_semantic_linear2_weight ||
        !ctx_omni->tts_w->projector_semantic_linear2_bias) {
        LOG_ERR("TTS: projector_semantic weights not loaded (both ggml and legacy)\n");
        return false;
    }
    
    // Check dimensions
    if (llm_n_embd != ctx_omni->tts_w->projector_semantic_input_dim) {
        LOG_ERR("TTS: llm_n_embd (%d) != projector_semantic_input_dim (%d)\n", 
                llm_n_embd, ctx_omni->tts_w->projector_semantic_input_dim);
        return false;
    }
    
    if (tts_n_embd != ctx_omni->tts_w->projector_semantic_output_dim) {
        LOG_ERR("TTS: tts_n_embd (%d) != projector_semantic_output_dim (%d)\n", 
                tts_n_embd, ctx_omni->tts_w->projector_semantic_output_dim);
        return false;
    }
    
    const int input_dim = ctx_omni->tts_w->projector_semantic_input_dim;   // 4096
    const int output_dim = ctx_omni->tts_w->projector_semantic_output_dim; // 768
    
    // Process each token (legacy CPU implementation)
    for (int t = 0; t < n_tokens; t++) {
        const float * hidden = llm_hidden_states + t * input_dim;
        float * output = projected_hidden_states + t * output_dim;
        
        // Temporary buffer for intermediate results
        std::vector<float> temp(output_dim);
        
        // Step 1: linear1: temp = hidden @ linear1_weight + linear1_bias
        for (int j = 0; j < output_dim; j++) {
            float sum = ctx_omni->tts_w->projector_semantic_linear1_bias[j];
            for (int i = 0; i < input_dim; i++) {
                sum += hidden[i] * ctx_omni->tts_w->projector_semantic_linear1_weight[i * output_dim + j];
            }
            temp[j] = sum;
        }
        
        // Step 2: ReLU activation
        for (int j = 0; j < output_dim; j++) {
            temp[j] = (temp[j] > 0.0f) ? temp[j] : 0.0f;
        }
        
        // Step 3: linear2: output = temp @ linear2_weight + linear2_bias
        for (int j = 0; j < output_dim; j++) {
            float sum = ctx_omni->tts_w->projector_semantic_linear2_bias[j];
            for (int i = 0; i < output_dim; i++) {
                sum += temp[i] * ctx_omni->tts_w->projector_semantic_linear2_weight[i * output_dim + j];
            }
            output[j] = sum;
        }
    }
    
    return true;
}

static void normalize_l2_per_token(float * embeddings, int n_tokens, int n_embd, float eps = 1e-8f) {
    for (int t = 0; t < n_tokens; t++) {
        float * vec = embeddings + t * n_embd;
        
        // Calculate L2 norm (matching PyTorch: sqrt(sum(x^2) + eps))
        float norm_sq = 0.0f;
        for (int i = 0; i < n_embd; i++) {
            float val = vec[i];
            norm_sq += val * val;
        }
        // PyTorch F.normalize: norm = sqrt(sum(x^2) + eps), then x = x / norm
        float norm = std::sqrt(norm_sq + eps);
        
        // Normalize: divide by norm (matching PyTorch F.normalize with p=2, dim=-1)
        // CRITICAL: Always normalize, even if norm is very small (eps ensures norm > 0)
        if (norm > 0.0f) {
            float inv_norm = 1.0f / norm;
            for (int i = 0; i < n_embd; i++) {
                vec[i] *= inv_norm;
            }
        } else {
            // If norm is zero (shouldn't happen), set to unit vector
            LOG_WRN("TTS: WARNING - zero norm detected for token %d, setting to unit vector\n", t);
            float inv_sqrt_n = 1.0f / std::sqrt((float)n_embd);
            for (int i = 0; i < n_embd; i++) {
                vec[i] = inv_sqrt_n;
            }
        }
        
        // Verify normalization (always check to catch bugs)
        float verify_norm_sq = 0.0f;
        for (int i = 0; i < n_embd; i++) {
            float val = vec[i];
            verify_norm_sq += val * val;
        }
        float verify_norm = std::sqrt(verify_norm_sq);
        if (std::abs(verify_norm - 1.0f) > 0.01f) {
            LOG_ERR("TTS: ERROR - normalization verification failed for token %d: norm=%.6f (expected ~1.0), norm_sq=%.6f\n", 
                    t, verify_norm, verify_norm_sq);
        }
    }
}
static bool eval_tokens_tts(struct omni_context* ctx_omni, common_params* params, std::vector<llama_token> tokens, int n_batch, int * n_past_tts) {
    fflush(stdout);
    int N = (int) tokens.size();
    fflush(stdout);
    // Note: TTS model might need different KV cache management
    // For now, we'll use a simple approach similar to LLM
    fflush(stdout);
    fflush(stdout);
    for (int i = 0; i < N; i += n_batch) {
        fflush(stdout);
        int n_eval = (int) tokens.size() - i;
        fflush(stdout);
        if (n_eval > n_batch) {
            n_eval = n_batch;
            fflush(stdout);
        }
        if (n_eval == 0) {
            fflush(stdout);
            break;
        }
        fflush(stdout);
        
        // Use llama_batch_get_one and manually set pos
        // Note: llama_batch_get_one may return batch with nullptr pos, so we need to handle it
        llama_batch batch = llama_batch_get_one(&tokens[i], n_eval);
        fflush(stdout);
        
        // If batch.pos is nullptr, we need to allocate it
        std::vector<llama_pos> pos_vec;
        if (batch.pos == nullptr) {
            fflush(stdout);
            pos_vec.resize(n_eval);
            batch.pos = pos_vec.data();
        }
        
        // Set pos values to ensure correct KV cache position
        for (int j = 0; j < n_eval; j++) {
            batch.pos[j] = *n_past_tts + j;
        }
        fflush(stdout);
        
        // Enable embeddings output for TTS model (needed for head_code logits calculation)
        llama_set_embeddings(ctx_omni->ctx_tts_llama, true);
        fflush(stdout);
        int decode_ret = llama_decode(ctx_omni->ctx_tts_llama, batch);
        
        // Keep embeddings enabled for sample_tts_token to use
        
        if (decode_ret != 0) {
            LOG_ERR("%s : failed to eval TTS tokens. token %d/%d (batch size %d, n_past %d), decode_ret=%d\n", 
                    __func__, i, N, n_batch, *n_past_tts, decode_ret);
            return false;
        }
        *n_past_tts += n_eval;
    }
    return true;
}

static bool eval_string_tts(struct omni_context * ctx_omni, common_params* params, const char* str, int n_batch, int * n_past_tts, bool add_bos) {
    std::string              str2     = str;
    std::vector<llama_token> embd_inp = common_tokenize(ctx_omni->ctx_tts_llama, str2, add_bos, true);
    return eval_tokens_tts(ctx_omni, params, embd_inp, n_batch, n_past_tts);
}

bool prefill_with_emb_tts(struct omni_context* ctx_omni, common_params* params, float* embed, int n_pos, int n_batch, int* n_past_tts) {
    if (n_pos <= 0) {
        LOG_ERR("%s: invalid n_pos=%d, skipping\n", __func__, n_pos);
        return false;
    }
    if (n_pos > 10000) {
        LOG_ERR("%s: n_pos=%d seems too large, likely data corruption\n", __func__, n_pos);
        return false;
    }
    if (!ctx_omni->ctx_tts_llama || !ctx_omni->model_tts) {
        LOG_ERR("%s: TTS model not loaded\n", __func__);
        return false;
    }
    
    int n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
    
    if (n_embd <= 0 || n_embd > 10000) {
        LOG_ERR("%s: invalid n_embd=%d from TTS model, likely model corruption\n", __func__, n_embd);
        return false;
    }
    
    if (n_pos > (INT_MAX / n_embd)) {
        LOG_ERR("%s: n_pos=%d * n_embd=%d would overflow\n", __func__, n_pos, n_embd);
        return false;
    }
    
    // Save condition embeddings for first audio token re-forward (if not already saved)
    // This is needed to match Python's behavior: first audio token re-forwards the condition
    if (!ctx_omni->tts_condition_saved && n_pos > 0) {
        ctx_omni->tts_condition_embeddings.resize(n_pos * n_embd);
        std::memcpy(ctx_omni->tts_condition_embeddings.data(), embed, n_pos * n_embd * sizeof(float));
        ctx_omni->tts_condition_length = n_pos;
        ctx_omni->tts_condition_n_embd = n_embd;
        ctx_omni->tts_condition_saved = true;
    }
    
    // Save the starting position before the loop
    int text_start_pos = *n_past_tts;
    
    // Check if we need to save all hidden states (for alignment testing)
    const char* save_hidden_states_dir = getenv("TTS_SAVE_HIDDEN_STATES_DIR");
    bool save_all_hidden_states = (save_hidden_states_dir != nullptr);
    
    for (int i = 0; i < n_pos; i += n_batch) {
        int n_eval = n_pos - i;
        if (n_eval > n_batch) {
            n_eval = n_batch;
        }
        
        llama_batch batch = {};
        batch.n_tokens = int32_t(n_eval);
        batch.embd = (embed + i * n_embd);
        
        // Python: pos_ids = torch.arange(text_start_pos, text_start_pos + condition_length)
        // C++: batch.pos[j] = text_start_pos + i + j (where i is the offset within the current batch)
        std::vector<llama_pos> pos_vec = make_embd_positions(ctx_omni->ctx_tts_llama, n_eval, text_start_pos + i);
        batch.pos = pos_vec.data();
        
        // Enable embeddings output for TTS model (needed for head_code logits calculation)
        llama_set_embeddings(ctx_omni->ctx_tts_llama, true);
        
        if (llama_decode(ctx_omni->ctx_tts_llama, batch)) {
            LOG_ERR("%s : failed to eval TTS embeddings. pos %d/%d (batch size %d, n_past %d)\n", 
                    __func__, i, n_pos, n_batch, *n_past_tts);
            llama_set_embeddings(ctx_omni->ctx_tts_llama, false);
            return false;
        }
        
        // Save hidden states for each token in the batch (for alignment testing)
        // Note: llama_get_embeddings_ith uses negative indices relative to the end of the batch
        // For a batch of n_eval tokens: -1 is last, -2 is second-to-last, ..., -n_eval is first
        if (save_all_hidden_states) {
            for (int j = 0; j < n_eval; j++) {
                int token_idx = text_start_pos + i + j;
                // Get j-th token in current batch: j=0 -> -n_eval (first), j=n_eval-1 -> -1 (last)
                int llama_idx = j - n_eval;
                const float* hidden_state = llama_get_embeddings_ith(ctx_omni->ctx_tts_llama, llama_idx);
                if (hidden_state) {
                    char filepath[512];
                    snprintf(filepath, sizeof(filepath), "%s/hidden_states_%03d.bin", save_hidden_states_dir, token_idx);
                    FILE* f = fopen(filepath, "wb");
                    if (f) {
                        fwrite(&token_idx, sizeof(int32_t), 1, f);
                        fwrite(&n_embd, sizeof(int32_t), 1, f);
                        fwrite(hidden_state, sizeof(float), n_embd, f);
                        fclose(f);
                    }
                } else {
                    LOG_WRN("TTS: Failed to get hidden state for token %d (llama_idx=%d)\n", token_idx, llama_idx);
                }
            }
        }
        
        // Keep embeddings enabled for sample_tts_token to use
    }
    
    // Update n_past_tts after all tokens are processed
    *n_past_tts = text_start_pos + n_pos;
    
    return true;
}

// Save logits to file for Python comparison
static void save_logits_to_file(const char* filepath, const float* logits, int num_tokens, int token_index) {
    char full_path[512];
    snprintf(full_path, sizeof(full_path), "%s/logits_%03d.bin", filepath, token_index);
    
    FILE* f = fopen(full_path, "wb");
    if (!f) {
        LOG_ERR("Failed to open logits file for writing: %s\n", full_path);
        return;
    }
    
    // Write: token_index (int32), num_tokens (int32), logits (float32 array)
    fwrite(&token_index, sizeof(int32_t), 1, f);
    fwrite(&num_tokens, sizeof(int32_t), 1, f);
    fwrite(logits, sizeof(float), num_tokens, f);
    fclose(f);
}

// Save hidden states to file for Python comparison
static void save_hidden_states_to_file(const char* filepath, const float* hidden_states, int hidden_size, int token_index) {
    char full_path[512];
    snprintf(full_path, sizeof(full_path), "%s/hidden_states_%03d.bin", filepath, token_index);
    
    FILE* f = fopen(full_path, "wb");
    if (!f) {
        LOG_ERR("Failed to open hidden states file for writing: %s\n", full_path);
        return;
    }
    
    // Write: token_index (int32), hidden_size (int32), hidden_states (float32 array)
    fwrite(&token_index, sizeof(int32_t), 1, f);
    fwrite(&hidden_size, sizeof(int32_t), 1, f);
    fwrite(hidden_states, sizeof(float), hidden_size, f);
    fclose(f);
}

// ========== RAS (Repetition Aware Sampling) Implementation ==========
// Ported from Python: tts_streaming_generate.py
// Key idea: Use nucleus sampling (top_p + top_k), but if too many recent tokens repeat,
// fall back to random sampling to break the pattern.

// Nucleus sampling (top-p + top-k)
// Returns a sampled token index from the logits
static int nucleus_sampling_tts(const float* logits, int num_tokens, float top_p, int top_k, std::mt19937& rng) {
    // 1. Compute softmax probabilities
    float max_logit = logits[0];
    for (int i = 1; i < num_tokens; ++i) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    
    std::vector<float> probs(num_tokens);
    float sum = 0.0f;
    for (int i = 0; i < num_tokens; ++i) {
        probs[i] = expf(logits[i] - max_logit);
        sum += probs[i];
    }
    for (int i = 0; i < num_tokens; ++i) {
        probs[i] /= sum;
    }
    
    // 2. Sort by probability descending
    std::vector<std::pair<float, int>> sorted_probs;
    sorted_probs.reserve(num_tokens);
    for (int i = 0; i < num_tokens; ++i) {
        sorted_probs.push_back({probs[i], i});
    }
    std::sort(sorted_probs.begin(), sorted_probs.end(), 
              [](const auto& a, const auto& b) { return a.first > b.first; });
    
    // 3. Collect tokens within top_p and top_k
    std::vector<float> filtered_probs;
    std::vector<int> filtered_indices;
    float cum_prob = 0.0f;
    
    for (const auto& p : sorted_probs) {
        if (cum_prob < top_p && (int)filtered_probs.size() < top_k) {
            cum_prob += p.first;
            filtered_probs.push_back(p.first);
            filtered_indices.push_back(p.second);
        } else {
            break;
        }
    }
    
    // 4. Renormalize filtered probs
    float filtered_sum = 0.0f;
    for (float p : filtered_probs) {
        filtered_sum += p;
    }
    for (float& p : filtered_probs) {
        p /= filtered_sum;
    }
    
    // 5. Multinomial sampling
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float cum = 0.0f;
    for (size_t i = 0; i < filtered_probs.size(); ++i) {
        cum += filtered_probs[i];
        if (r <= cum) {
            return filtered_indices[i];
        }
    }
    return filtered_indices.back();  // Fallback
}

// Random sampling (uniform multinomial from all tokens)
static int random_sampling_tts(const float* logits, int num_tokens, std::mt19937& rng) {
    // 1. Compute softmax probabilities
    float max_logit = logits[0];
    for (int i = 1; i < num_tokens; ++i) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    
    std::vector<float> probs(num_tokens);
    float sum = 0.0f;
    for (int i = 0; i < num_tokens; ++i) {
        probs[i] = expf(logits[i] - max_logit);
        sum += probs[i];
    }
    for (int i = 0; i < num_tokens; ++i) {
        probs[i] /= sum;
    }
    
    // 2. Multinomial sampling
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float cum = 0.0f;
    for (int i = 0; i < num_tokens; ++i) {
        cum += probs[i];
        if (r <= cum) {
            return i;
        }
    }
    return num_tokens - 1;  // Fallback
}

// RAS: Repetition Aware Sampling
// If the sampled token repeats too often in recent history, use random sampling instead
static int ras_sampling_tts(
    const float* logits, 
    int num_tokens, 
    const std::vector<int>& decoded_tokens,  // Recent tokens (relative indices)
    std::mt19937& rng,
    float top_p = 0.85f,   // TTSSamplingParams.top_p = 0.85
    int top_k = 25,        // TTSSamplingParams.top_k = 25
    int win_size = 16,     // TTSSamplingParams.win_size = 16
    float tau_r = 0.1f     // TTSSamplingParams.tau_r = 0.1
) {
    // 1. First, do nucleus sampling to get a candidate
    int top_id = nucleus_sampling_tts(logits, num_tokens, top_p, top_k, rng);
    
    // 2. Count how many times this token appears in the recent window
    int start_idx = std::max(0, (int)decoded_tokens.size() - win_size);
    int rep_num = 0;
    for (int i = start_idx; i < (int)decoded_tokens.size(); ++i) {
        if (decoded_tokens[i] == top_id) {
            rep_num++;
        }
    }
    
    // 3. If repetition exceeds threshold, switch to random sampling
    // Python: if rep_num >= win_size * tau_r
    if (rep_num >= (int)(win_size * tau_r)) {
        return random_sampling_tts(logits, num_tokens, rng);
    }
    
    return top_id;
}

// Apply repetition penalty to logits - matching Python's CustomRepetitionPenaltyLogitsProcessorRepeat
// Python implementation:
//   freq = F.one_hot(input_ids, num_tokens).sum(1)  # count frequency
//   alpha = torch.pow(penalty, freq)
//   inp = scores.multiply(alpha)  # for negative scores
//   oth = scores.divide(alpha)    # for positive scores
//   out = torch.where(scores < 0, inp, oth)
static void apply_repetition_penalty_tts(
    float* logits, 
    int num_tokens,
    const std::vector<int>& decoded_tokens,  // Recent tokens (relative indices)
    float penalty,
    int past_window = 16
) {
    if (decoded_tokens.empty() || penalty == 1.0f) {
        return;
    }
    
    // Get the window of recent tokens
    int start_idx = std::max(0, (int)decoded_tokens.size() - past_window);
    
    // Count frequency of each token in the window
    std::vector<int> freq(num_tokens, 0);
    for (int i = start_idx; i < (int)decoded_tokens.size(); ++i) {
        int tok = decoded_tokens[i];
        if (tok >= 0 && tok < num_tokens) {
            freq[tok]++;
        }
    }
    
    // Apply penalty: alpha = penalty ^ freq
    // For positive logits: divide by alpha (makes them smaller, lower probability)
    // For negative logits: multiply by alpha (makes them more negative, lower probability)
    for (int i = 0; i < num_tokens; ++i) {
        if (freq[i] > 0) {
            float alpha = powf(penalty, (float)freq[i]);
            if (logits[i] < 0) {
                logits[i] *= alpha;  // More negative
            } else {
                logits[i] /= alpha;  // Smaller positive
            }
        }
    }
}

// Nucleus sampling with min_tokens_to_keep (matching Python's TopPLogitsWarper and TopKLogitsWarper)
static int nucleus_sampling_with_min_keep_tts(
    const float* logits, 
    int num_tokens, 
    float top_p, 
    int top_k, 
    int min_tokens_to_keep,  // Python default: 3
    std::mt19937& rng
) {
    // 1. Compute softmax probabilities
    float max_logit = logits[0];
    for (int i = 1; i < num_tokens; ++i) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    
    std::vector<float> probs(num_tokens);
    float sum = 0.0f;
    for (int i = 0; i < num_tokens; ++i) {
        probs[i] = expf(logits[i] - max_logit);
        sum += probs[i];
    }
    for (int i = 0; i < num_tokens; ++i) {
        probs[i] /= sum;
    }
    
    // 2. Sort by probability descending
    std::vector<std::pair<float, int>> sorted_probs;
    sorted_probs.reserve(num_tokens);
    for (int i = 0; i < num_tokens; ++i) {
        sorted_probs.push_back({probs[i], i});
    }
    std::sort(sorted_probs.begin(), sorted_probs.end(), 
              [](const auto& a, const auto& b) { return a.first > b.first; });
    
    // 3. Collect tokens within top_p and top_k, but keep at least min_tokens_to_keep
    std::vector<float> filtered_probs;
    std::vector<int> filtered_indices;
    float cum_prob = 0.0f;
    
    for (const auto& p : sorted_probs) {
        // Always keep min_tokens_to_keep tokens
        if ((int)filtered_probs.size() < min_tokens_to_keep) {
            cum_prob += p.first;
            filtered_probs.push_back(p.first);
            filtered_indices.push_back(p.second);
        }
        // After min_tokens_to_keep, apply top_p and top_k
        else if (cum_prob < top_p && (int)filtered_probs.size() < top_k) {
            cum_prob += p.first;
            filtered_probs.push_back(p.first);
            filtered_indices.push_back(p.second);
        } else {
            break;
        }
    }
    
    // 4. Renormalize filtered probs
    float filtered_sum = 0.0f;
    for (float p : filtered_probs) {
        filtered_sum += p;
    }
    for (float& p : filtered_probs) {
        p /= filtered_sum;
    }
    
    // 5. Multinomial sampling
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng);
    float cum = 0.0f;
    for (size_t i = 0; i < filtered_probs.size(); ++i) {
        cum += filtered_probs[i];
        if (r <= cum) {
            return filtered_indices[i];
        }
    }
    return filtered_indices.back();  // Fallback
}

static llama_token sample_tts_token_simplex(struct common_sampler * smpl, struct omni_context * ctx_omni, common_params* params, int * n_past_tts, const std::vector<llama_token> * all_generated_tokens, int token_index_in_chunk, bool force_no_eos = false, bool is_final_text_chunk = false) {
    const char* logits_debug_dir = getenv("TTS_LOGITS_DEBUG_DIR");
    
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    const int num_audio_tokens = (ctx_omni->tts_w && ctx_omni->tts_w->emb_code_vocab_size > 0 ? ctx_omni->tts_w->emb_code_vocab_size : 6562);
    const int eos_relative_idx = num_audio_tokens - 1;  // EOS token relative index: 6561
    
    bool is_audio_bos = (all_generated_tokens == nullptr || all_generated_tokens->empty()) && (token_index_in_chunk == 0);
    if (is_audio_bos) {
        print_with_timestamp("TTS simplex: is_audio_bos=true (first audio token)\n");
    }
    
    // Re-forward condition for first audio token
    if (is_audio_bos && ctx_omni->tts_condition_saved && ctx_omni->tts_condition_length > 0) {
        llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
        if (mem) {
            llama_memory_seq_rm(mem, 0, 0, -1);
        }
        int condition_n_past = 0;
        if (!prefill_with_emb_tts(ctx_omni, params, 
                                 ctx_omni->tts_condition_embeddings.data(), 
                                 ctx_omni->tts_condition_length, 
                                 params->n_batch, 
                                 &condition_n_past)) {
            LOG_ERR("TTS simplex: Failed to re-forward condition\n");
            return 0;
        }
        *n_past_tts = condition_n_past;
    }
    
    const float * hidden_state = llama_get_embeddings_ith(ctx_omni->ctx_tts_llama, -1);
    if (hidden_state == nullptr) {
        LOG_ERR("TTS simplex: failed to get hidden state\n");
        return 0;
    }
    
    if (!ctx_omni->tts_w || ctx_omni->tts_w->head_code_weight == nullptr) {
        LOG_ERR("TTS simplex: head_code weight not loaded\n");
        return 0;
    }
    
    if (ctx_omni->tts_w->head_code_hidden_size != 768 || ctx_omni->tts_w->head_code_num_audio_tokens != num_audio_tokens) {
        LOG_ERR("TTS simplex: head_code dimensions mismatch\n");
        return 0;
    }
    
    std::vector<float> audio_logits(num_audio_tokens, 0.0f);
    const int hidden_size = ctx_omni->tts_w->head_code_hidden_size;
    ctx_omni->tts_w->head_code_weight->project(hidden_state, audio_logits.data(), num_audio_tokens, hidden_size);

    // Optional one-shot dump of hidden states and logits for Python alignment.
    if (logits_debug_dir != nullptr) {
        if (!ctx_omni->tts_logits_dumped) {
            ctx_omni->tts_logits_dumped = true;
            save_hidden_states_to_file(logits_debug_dir, hidden_state, hidden_size, token_index_in_chunk);
            save_logits_to_file(logits_debug_dir, audio_logits.data(), num_audio_tokens, token_index_in_chunk);
        }
    }
    
    std::mt19937* rng = get_sampler_rng(smpl);
    std::mt19937 local_rng;
    if (rng == nullptr) {
        local_rng = std::mt19937(std::random_device{}());
        rng = &local_rng;
    }
    
    std::vector<int> decoded_tokens_relative;
    if (all_generated_tokens != nullptr) {
        for (llama_token tid : *all_generated_tokens) {
            int relative_idx = tid - audio_bos_token_id;
            if (relative_idx >= 0 && relative_idx < num_audio_tokens) {
                decoded_tokens_relative.push_back(relative_idx);
            }
        }
    }
    
    // - repetition_penalty = 1.05
    // - window = 8 (recent_ids = logits_token[:, -8:])
    float temperature = 0.8f;
    float repetition_penalty = 1.05f;
    int win_size = 8;
    
    bool use_argmax = (params->sampling.temp <= 0.0f);
    
    int selected_relative_idx;
    if (use_argmax) {
        float max_logit = audio_logits[0];
        selected_relative_idx = 0;
        for (int i = 1; i < num_audio_tokens; ++i) {
            if (audio_logits[i] > max_logit) {
                max_logit = audio_logits[i];
                selected_relative_idx = i;
            }
        }
    } else {
        // Python: logits /= self.temperature
        for (int i = 0; i < num_audio_tokens; ++i) {
            audio_logits[i] /= temperature;
        }
        
        if (!is_audio_bos && !decoded_tokens_relative.empty()) {
            apply_repetition_penalty_tts(audio_logits.data(), num_audio_tokens,
                                         decoded_tokens_relative, repetition_penalty, 16);
        }
        if (force_no_eos) {
            audio_logits[eos_relative_idx] = -std::numeric_limits<float>::infinity();
        }
        if (is_audio_bos) {
            selected_relative_idx = random_sampling_tts(audio_logits.data(), num_audio_tokens, *rng);
        } else {
            selected_relative_idx = nucleus_sampling_with_min_keep_tts(audio_logits.data(), num_audio_tokens,
                                                                       0.85f, 25, 3, *rng);
        }
    }
    
    if (selected_relative_idx < 0 || selected_relative_idx >= num_audio_tokens) {
        selected_relative_idx = 0;
    }
    
    const llama_token id = audio_bos_token_id + selected_relative_idx;
    int relative_idx = selected_relative_idx;
    
    common_sampler_accept(smpl, id, true);
    
    bool is_eos = (relative_idx == eos_relative_idx);
    
    if (is_eos && !is_final_text_chunk) {
        return id;
    }
    
    if (ctx_omni->tts_w && ctx_omni->tts_w->emb_code_weight != nullptr && relative_idx >= 0 && relative_idx < ctx_omni->tts_w->emb_code_vocab_size) {
        const float * emb_code_w = ctx_omni->tts_w->emb_code_weight;
        const int emb_code_hidden_size = ctx_omni->tts_w->emb_code_hidden_size;
        const int emb_code_vocab_size = ctx_omni->tts_w->emb_code_vocab_size;
        
        std::vector<float> audio_token_embedding(emb_code_hidden_size);
        
        if (ctx_omni->tts_w->emb_code_stored_as_transposed) {
            for (int j = 0; j < emb_code_hidden_size; ++j) {
                audio_token_embedding[j] = emb_code_w[j * emb_code_vocab_size + relative_idx];
            }
        } else {
            for (int j = 0; j < emb_code_hidden_size; ++j) {
                audio_token_embedding[j] = emb_code_w[relative_idx * emb_code_hidden_size + j];
            }
        }
        
        if (!prefill_with_emb_tts(ctx_omni, params, audio_token_embedding.data(), 1, 1, n_past_tts)) {
            LOG_ERR("TTS simplex: failed to decode audio token embedding\n");
            return 0;
        }
    } else {
        LOG_ERR("TTS simplex: emb_code not available\n");
        return 0;
    }
    
    return id;
}

llama_token sample_tts_token(struct common_sampler * smpl, struct omni_context * ctx_omni, common_params* params, int * n_past_tts, const std::vector<llama_token> * all_generated_tokens, const std::vector<llama_token> * chunk_generated_tokens, int token_index_in_chunk, bool force_no_eos, bool is_final_text_chunk = false) {
    // Debug: Save logits directory (set via environment variable)
    const char* logits_debug_dir = getenv("TTS_LOGITS_DEBUG_DIR");
    
    // TTS model constants
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    const int num_audio_tokens = (ctx_omni->tts_w && ctx_omni->tts_w->emb_code_vocab_size > 0 ? ctx_omni->tts_w->emb_code_vocab_size : 6562);  // head_code output size
    
    //    Python TTSStreamingGenerator: audio_bos = len(self.all_generated_tokens) == 0 and t == 0
    //    Python generate_chunk: if t == 0: audio_bos = True
    
    bool is_first_token_overall = (all_generated_tokens == nullptr || all_generated_tokens->empty()) && (token_index_in_chunk == 0);
    
    //   Python generate_chunk: if t == 0: audio_bos = True
    //   Python: audio_bos = len(self.all_generated_tokens) == 0 and t == 0
    bool skip_processors;
    if (ctx_omni->duplex_mode) {
        skip_processors = (token_index_in_chunk == 0);
    } else {
        skip_processors = is_first_token_overall;
    }
    
    if (is_first_token_overall) {
        print_with_timestamp("TTS sample: is_first_token_overall=true, duplex_mode=%d\n", ctx_omni->duplex_mode);
    }
    
    // CRITICAL FIX: For the first audio token of the ENTIRE generation, we need to re-forward the entire condition
    // This matches Python's behavior where past_key_values=None on the first forward
    // Python: outputs = self.tts.model(position_ids=pos_ids, past_key_values=None, inputs_embeds=inputs_embeds, use_cache=True)
    if (is_first_token_overall && ctx_omni->tts_condition_saved && ctx_omni->tts_condition_length > 0) {
        int cond_len = ctx_omni->tts_condition_length;
        int cond_n_embd = ctx_omni->tts_condition_n_embd;
        size_t cond_emb_size = ctx_omni->tts_condition_embeddings.size();
        size_t expected_size = (size_t)cond_len * cond_n_embd;
        
        if (cond_len <= 0 || cond_len > 10000) {
            LOG_ERR("TTS sample: invalid tts_condition_length=%d\n", cond_len);
            return 0;
        }
        if (cond_n_embd <= 0 || cond_n_embd > 10000) {
            LOG_ERR("TTS sample: invalid tts_condition_n_embd=%d\n", cond_n_embd);
            return 0;
        }
        if (cond_emb_size != expected_size) {
            LOG_ERR("TTS sample: tts_condition_embeddings size mismatch: %zu != %zu (len=%d * n_embd=%d)\n",
                    cond_emb_size, expected_size, cond_len, cond_n_embd);
            return 0;
        }
        // Clear KV cache to match Python's past_key_values=None behavior
        // Use llama_memory_seq_rm to remove all tokens from sequence 0
        // seq_id=0, p0=0 (from beginning), p1=-1 (to end) removes all tokens
        llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
        if (mem) {
            llama_memory_seq_rm(mem, 0, 0, -1);
        } else {
            LOG_ERR("TTS: Failed to get memory for KV cache clear\n");
        }
        
        // Reset n_past_tts to 0 (like Python's text_start_pos=0)
        int condition_n_past = 0;
        
        // Re-forward the entire condition
        if (!prefill_with_emb_tts(ctx_omni, params, 
                                 ctx_omni->tts_condition_embeddings.data(), 
                                 ctx_omni->tts_condition_length, 
                                 params->n_batch, 
                                 &condition_n_past)) {
            LOG_ERR("TTS: Failed to re-forward condition for first audio token\n");
            return 0;
        }
        
        // Update n_past_tts to match the condition length
        *n_past_tts = condition_n_past;
    }
    
    // hidden_state shape: (hidden_size=768,)
    const float * hidden_state = llama_get_embeddings_ith(ctx_omni->ctx_tts_llama, -1);
    if (hidden_state == nullptr) {
        LOG_ERR("TTS: failed to get hidden state from TTS model\n");
        return 0;
    }
    
    // Debug: Save hidden states to file for Python comparison
    if (logits_debug_dir != nullptr) {
        int hidden_size = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
        save_hidden_states_to_file(logits_debug_dir, hidden_state, hidden_size, token_index_in_chunk);
    }
    
    if (!ctx_omni->tts_w || ctx_omni->tts_w->head_code_weight == nullptr) {
        LOG_ERR("TTS: head_code weight not loaded\n");
        return 0;
    }
    
    if (ctx_omni->tts_w->head_code_hidden_size != 768 || ctx_omni->tts_w->head_code_num_audio_tokens != num_audio_tokens) {
        LOG_ERR("TTS: head_code dimensions mismatch: expected (768, 6562), got (%d, %d)\n",
                ctx_omni->tts_w->head_code_hidden_size, ctx_omni->tts_w->head_code_num_audio_tokens);
        return 0;
    }
    
    // logits = hidden_state @ head_code_weight
    std::vector<float> audio_logits(num_audio_tokens, 0.0f);
    const int hidden_size = ctx_omni->tts_w->head_code_hidden_size;
    ctx_omni->tts_w->head_code_weight->project(hidden_state, audio_logits.data(), num_audio_tokens, hidden_size);
    
    int eos_relative_idx = num_audio_tokens - 1;  // EOS token relative index: 6561
    
    // Debug: Save raw logits to file for Python comparison
    if (logits_debug_dir != nullptr) {
        save_logits_to_file(logits_debug_dir, audio_logits.data(), num_audio_tokens, token_index_in_chunk);
    }
    
    // Save hidden state and logits for comparison (before evaluation)
    const char* output_dir = getenv("TTS_OUTPUT_DIR");
    if (output_dir != nullptr) {
        // Save hidden state (for first token only)
        if (token_index_in_chunk == 0) {
            char hidden_state_path[512];
            snprintf(hidden_state_path, sizeof(hidden_state_path), "%s/cpp_first_hidden_state.bin", output_dir);
            FILE* f_hidden = fopen(hidden_state_path, "wb");
            if (f_hidden) {
                fwrite(hidden_state, sizeof(float), hidden_size, f_hidden);
                fclose(f_hidden);
            }
        }
        
        // Save logits for all tokens (for debugging)
        char logits_path[512];
        snprintf(logits_path, sizeof(logits_path), "%s/cpp_logits_token_%d.bin", output_dir, token_index_in_chunk);
        FILE* f_logits = fopen(logits_path, "wb");
        if (f_logits) {
            fwrite(audio_logits.data(), sizeof(float), num_audio_tokens, f_logits);
            fclose(f_logits);
        }
    }
    
    //   2. if not audio_bos: apply repetition_penalty (penalty=1.05, past_window=16)
    //   3. if not audio_bos: apply TopP (0.85) + TopK (25) warper (min_tokens_to_keep=3)
    //   4. softmax + multinomial
    
    // Get RNG from sampler
    std::mt19937* rng = get_sampler_rng(smpl);
    std::mt19937 local_rng;
    if (rng == nullptr) {
        // Fallback to local RNG
        LOG_WRN("TTS: sampler RNG not available, using local RNG\n");
        local_rng = std::mt19937(std::random_device{}());
        rng = &local_rng;
    }
    
    //   Python generate_chunk: input_ids_sliced = new_tokens[:, 0:t]
    //   Python TTSStreamingGenerator: self.all_generated_tokens
    std::vector<int> decoded_tokens_relative;
    const std::vector<llama_token> * tokens_for_penalty;
    if (ctx_omni->duplex_mode) {
        tokens_for_penalty = chunk_generated_tokens ? chunk_generated_tokens : all_generated_tokens;
    } else {
        tokens_for_penalty = all_generated_tokens;
    }
    if (tokens_for_penalty != nullptr) {
        for (llama_token tid : *tokens_for_penalty) {
            // Convert absolute token ID to relative index
            int relative_idx = tid - audio_bos_token_id;
            if (relative_idx >= 0 && relative_idx < num_audio_tokens) {
                decoded_tokens_relative.push_back(relative_idx);
            }
        }
    }
    
    float temperature = 0.8f;       // TTSSamplingParams.temperature = 0.8
    float top_p = 0.85f;            // TTSSamplingParams.top_p = 0.85
    int top_k = 25;                 // TTSSamplingParams.top_k = 25
    float repetition_penalty = 1.05f; // TTSSamplingParams.repetition_penalty = 1.05
    int win_size = 16;              // TTSSamplingParams.win_size = 16
    float tau_r = 0.1f;             // TTSSamplingParams.tau_r = 0.1
    int min_tokens_to_keep = 3;     // Python: TopPLogitsWarper/TopKLogitsWarper default
    
    // Get temperature from params if specified (for argmax mode)
    bool use_argmax = (params->sampling.temp <= 0.0f);
    
    int selected_relative_idx;
    if (use_argmax) {
        // Deterministic sampling: select argmax (highest logit)
        float max_logit = audio_logits[0];
        selected_relative_idx = 0;
        for (int i = 1; i < num_audio_tokens; ++i) {
            if (audio_logits[i] > max_logit) {
                max_logit = audio_logits[i];
                selected_relative_idx = i;
            }
        }
    } else {
        // Step 1: Apply temperature
        for (int i = 0; i < num_audio_tokens; ++i) {
            audio_logits[i] /= temperature;
        }
        
        if (!skip_processors && !decoded_tokens_relative.empty()) {
            // Apply repetition penalty (matching Python's CustomRepetitionPenaltyLogitsProcessorRepeat)
            apply_repetition_penalty_tts(audio_logits.data(), num_audio_tokens, 
                                        decoded_tokens_relative, repetition_penalty, win_size);
        }
        
        // Python generate_chunk: if force_no_stop or t < min_new_tokens: logits[:, eos_token] = -torch.inf
        if (ctx_omni->duplex_mode && force_no_eos) {
            int eos_relative_idx = num_audio_tokens - 1;  // EOS token relative index: 6561
            audio_logits[eos_relative_idx] = -std::numeric_limits<float>::infinity();
        }
        
        // Step 4: Nucleus sampling with min_tokens_to_keep (matching Python's warpers)
        selected_relative_idx = nucleus_sampling_with_min_keep_tts(
            audio_logits.data(), 
            num_audio_tokens, 
            top_p,
            top_k,
            min_tokens_to_keep,
            *rng
        );
    }
    
    if (selected_relative_idx < 0 || selected_relative_idx >= num_audio_tokens) {
        LOG_ERR("TTS: invalid selected index %d, should be in [0, %d)\n", 
                selected_relative_idx, num_audio_tokens);
        // Fallback: use first token
        selected_relative_idx = 0;
    }
    
    // Convert relative index to absolute token ID
    const llama_token id = audio_bos_token_id + selected_relative_idx;
    int relative_idx = selected_relative_idx;
    
    common_sampler_accept(smpl, id, true);
    
    int eos_relative_idx_check = num_audio_tokens - 1;  // EOS token relative index: 6561
    bool is_eos = (relative_idx == eos_relative_idx_check);
    
    if (ctx_omni->duplex_mode && is_eos && !is_final_text_chunk) {
        return id;
    }
    
    if (ctx_omni->tts_w && ctx_omni->tts_w->emb_code_weight != nullptr && relative_idx >= 0 && relative_idx < ctx_omni->tts_w->emb_code_vocab_size) {
        // Get embedding from emb_code
        const float * emb_code_w = ctx_omni->tts_w->emb_code_weight;
        const int emb_code_hidden_size = ctx_omni->tts_w->emb_code_hidden_size;
        const int emb_code_vocab_size = ctx_omni->tts_w->emb_code_vocab_size;
        
        // Allocate embedding buffer
        std::vector<float> audio_token_embedding(emb_code_hidden_size);
        
        if (ctx_omni->tts_w->emb_code_stored_as_transposed) {
            // Stored as (hidden_size, num_audio_tokens) = [768, 6562]
            // Access: embedding[j] = emb_code_weight[j * num_audio_tokens + relative_idx]
            for (int j = 0; j < emb_code_hidden_size; ++j) {
                audio_token_embedding[j] = emb_code_w[j * emb_code_vocab_size + relative_idx];
            }
        } else {
            // Stored as (num_audio_tokens, hidden_size) = [6562, 768]
            // Access: embedding[j] = emb_code_weight[relative_idx * hidden_size + j]
            for (int j = 0; j < emb_code_hidden_size; ++j) {
                audio_token_embedding[j] = emb_code_w[relative_idx * emb_code_hidden_size + j];
            }
        }
        
        // Use prefill_with_emb_tts to decode with embedding instead of token ID
        if (!prefill_with_emb_tts(ctx_omni, params, audio_token_embedding.data(), 1, 1, n_past_tts)) {
            LOG_ERR("TTS: failed to decode audio token embedding\n");
            return 0;
        }
    } else {
        // Fallback: use token IDs (may fail if token ID exceeds vocab size)
        LOG_ERR("TTS: emb_code not available, falling back to token IDs (may fail if token exceeds vocab)\n");
        std::vector<llama_token> tokens;
        tokens.push_back(id);
        if (!eval_tokens_tts(ctx_omni, params, tokens, 1, n_past_tts)) {
            LOG_ERR("TTS: failed to decode audio token ID (token may exceed vocab size)\n");
            return 0;
        }
    }
    
    return id;
}

// Check if a token is an audio token (based on config: num_audio_tokens = 6562)
// Audio tokens are typically in a specific range
static bool is_audio_token(llama_token token, int audio_bos_token_id, int num_audio_tokens) {
    // Audio tokens are typically in range [audio_bos_token_id, audio_bos_token_id + num_audio_tokens)
    // Check if token is in the audio token range
    return (token >= audio_bos_token_id && token < audio_bos_token_id + num_audio_tokens);
}

// Simple UTF-8 incomplete byte checker
// Returns the number of incomplete bytes at the end of the string
// Returns 0 if the string ends with a complete UTF-8 sequence
static size_t findIncompleteUtf8(const std::string& str) {
    if (str.empty()) return 0;
    
    size_t len = str.length();
    
    // Check from the end backwards to find incomplete UTF-8 sequences
    size_t pos = len;
    int expected_continuation_bytes = 0;
    
    while (pos > 0) {
        unsigned char c = (unsigned char)str[pos - 1];
        
        if ((c & 0x80) == 0) {
            // ASCII character (0xxxxxxx), complete sequence
            break;
        } else if ((c & 0xC0) == 0x80) {
            // Continuation byte (10xxxxxx), part of a multi-byte sequence
            expected_continuation_bytes++;
            pos--;
        } else if ((c & 0xE0) == 0xC0) {
            // 2-byte sequence start (110xxxxx)
            // Should have exactly 1 continuation byte after it
            if (expected_continuation_bytes == 1) {
                // Complete 2-byte sequence
                break;
            } else {
                // Incomplete: missing continuation byte(s)
                return len - pos + 1;  // Return incomplete bytes including the start byte
            }
        } else if ((c & 0xF0) == 0xE0) {
            // 3-byte sequence start (1110xxxx)
            // Should have exactly 2 continuation bytes after it
            if (expected_continuation_bytes == 2) {
                // Complete 3-byte sequence
                break;
            } else {
                // Incomplete: missing continuation byte(s)
                return len - pos + (3 - expected_continuation_bytes);
            }
        } else if ((c & 0xF8) == 0xF0) {
            // 4-byte sequence start (11110xxx)
            // Should have exactly 3 continuation bytes after it
            if (expected_continuation_bytes == 3) {
                // Complete 4-byte sequence
                break;
            } else {
                // Incomplete: missing continuation byte(s)
                return len - pos + (4 - expected_continuation_bytes);
            }
        } else {
            // Invalid UTF-8 byte pattern (should not happen in valid UTF-8)
            // Treat as complete to avoid breaking valid text
            break;
        }
    }
    
    // If we've checked all bytes and still have expected continuation bytes,
    // the sequence is incomplete
    if (pos == 0 && expected_continuation_bytes > 0) {
        return len;
    }
    
    return 0;  // String ends with complete UTF-8 sequence
}


/**
 */
void sliding_window_reset(struct omni_context * ctx_omni) {
    if (!ctx_omni) return;
    
    int old_unit_count = ctx_omni->unit_history.size();
    
    ctx_omni->unit_history.clear();
    ctx_omni->next_unit_id = 0;
    ctx_omni->pending_unit_id = -1;
    ctx_omni->pending_unit_start_cache_len = 0;
    ctx_omni->system_preserve_length = 0;
    ctx_omni->position_offset = 0;
    ctx_omni->current_turn_id = 0;
    ctx_omni->pending_gen_end_cache_len = -1;
    ctx_omni->ctx_previous_content_length = 0;
    ctx_omni->canvas_feeds.clear();
    ctx_omni->canvas_prefix_pos = -1;
    ctx_omni->canvas_stream_pos = 0;
    ctx_omni->canvas_track_enabled = false;
    ctx_omni->duplex_unit_positions.clear();
    ctx_omni->o5_window.units.clear();
    ctx_omni->o5_window.next_p0 = -1;
    ctx_omni->o5_window.gen_p0 = -1;
    ctx_omni->o5_window.gen_p1 = -1;
    ctx_omni->o5_window.gen_tokens.clear();
    ctx_omni->o5_window.prev_len = 0;
    ctx_omni->o5_window.prev_tokens.clear();
    ctx_omni->o5_window.has_previous = false;
    ctx_omni->o5_window.suffix_len = 0;
    ctx_omni->o5_window.prefix_end = -1;
    ctx_omni->o5_window.suffix_text.clear();
    ctx_omni->o5_window.events = 0;
    ctx_omni->o5_window.dropped_units = 0;

    ctx_omni->sliding_event_count = 0;
    ctx_omni->total_dropped_tokens = 0;
    ctx_omni->total_dropped_units = 0;
    ctx_omni->total_dropped_turns = 0;
    ctx_omni->total_unit_fallbacks = 0;
    
    if (old_unit_count > 0) {
        print_with_timestamp("[SW] reset: cleared %d units, all sliding window state reset\n", old_unit_count);
    }
}

/**
 */
static int get_cache_length(struct omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->ctx_llama) return 0;
    return ctx_omni->n_past;
}

/**
 */
int sliding_window_register_unit_start(struct omni_context * ctx_omni) {
    if (!ctx_omni) return -1;
    
    ctx_omni->pending_unit_id = ctx_omni->next_unit_id;
    ctx_omni->pending_unit_start_cache_len = get_cache_length(ctx_omni);
    
    print_with_timestamp("[SW] unit_start: pending_unit_id=%d, cache_len=%d, preserve=%d, units=%zu\n",
                        ctx_omni->pending_unit_id,
                        ctx_omni->pending_unit_start_cache_len,
                        ctx_omni->system_preserve_length,
                        ctx_omni->unit_history.size());
    
    return ctx_omni->pending_unit_id;
}

/**
 */
void sliding_window_register_unit_end(struct omni_context * ctx_omni, 
                                      const std::string & input_type,
                                      const std::vector<llama_token> & generated_tokens,
                                      bool is_listen) {
    if (!ctx_omni) return;
    
    if (ctx_omni->pending_unit_id < 0) {
        print_with_timestamp("[SW] WARNING: register_unit_end called without register_unit_start\n");
        return;
    }
    
    int current_cache_len = get_cache_length(ctx_omni);
    int unit_len = current_cache_len - ctx_omni->pending_unit_start_cache_len;
    
    if (unit_len > 0) {
        UnitEntry entry;
        entry.unit_id = ctx_omni->pending_unit_id;
        entry.length = unit_len;
        entry.type = input_type;
        entry.generated_tokens = generated_tokens;
        entry.is_listen = is_listen;
        entry.turn_id = ctx_omni->current_turn_id;
        // kv_surgery: gen_tail from mark_generation_end (Python register_unit_end)
        if (ctx_omni->pending_gen_end_cache_len >= 0) {
            entry.gen_tail_length = std::max(current_cache_len - ctx_omni->pending_gen_end_cache_len, 1);
        }

        ctx_omni->unit_history.push_back(entry);

        // Gap-fill text feeds when prefill did not already record this unit (audio /
        // non-canvas paths). Canvas fused prefill records image+text feeds itself.
        if (ctx_omni->canvas_track_enabled && unit_len > 0) {
            int tracked = 0;
            for (const auto & f : ctx_omni->canvas_feeds) tracked += f.length();
            const int gap = current_cache_len - tracked;
            if (gap > 0) {
                OmniCanvasFeed feed;
                feed.t.resize(gap);
                feed.h.resize(gap);
                feed.w.resize(gap);
                for (int i = 0; i < gap; i++) {
                    const llama_pos p = ctx_omni->canvas_stream_pos + i;
                    feed.t[i] = feed.h[i] = feed.w[i] = p;
                }
                ctx_omni->canvas_stream_pos += gap;
                ctx_omni->canvas_feeds.push_back(std::move(feed));
            }
        }

        print_with_timestamp("[SW] unit_end: unit_id=%d type=%s len=%d gen_tokens=%zu is_listen=%d turn_id=%d gen_tail=%d | cache=%d preserve=%d total_units=%zu\n",
                            entry.unit_id, entry.type.c_str(), entry.length,
                            entry.generated_tokens.size(), entry.is_listen, entry.turn_id,
                            entry.gen_tail_length,
                            current_cache_len, ctx_omni->system_preserve_length,
                            ctx_omni->unit_history.size());
    } else {
        print_with_timestamp("[SW] WARNING: unit_end: unit_id=%d has zero length (start=%d, current=%d), not recorded\n",
                            ctx_omni->pending_unit_id, ctx_omni->pending_unit_start_cache_len, current_cache_len);
    }
    
    ctx_omni->pending_unit_id = -1;
    ctx_omni->pending_unit_start_cache_len = 0;
    ctx_omni->pending_gen_end_cache_len = -1;
    ctx_omni->next_unit_id++;
}

/**
 */
void sliding_window_register_system_prompt(struct omni_context * ctx_omni) {
    if (!ctx_omni) return;
    
    ctx_omni->system_preserve_length = get_cache_length(ctx_omni);
    // kv_surgery / canvas: record prefix cursor after system prompt (Python register_system_prompt*)
    if (ctx_omni->sliding_window_config.mode == "kv_surgery" &&
        ctx_omni->version == omni::OmniVersion::O5 &&
        ctx_omni->ctx_llama &&
        llama_n_pos_per_embd(llama_get_model(ctx_omni->ctx_llama)) == 4) {
        ctx_omni->canvas_track_enabled = true;
        // siru patch #1: let seq_add() shift M-RoPE cells uniformly (kv_surgery needs it
        // for the layout rebuild; canvas_reemit_tail then corrects the 2-D coordinates).
        // This also relaxes the batch position assertion below stored cells.
        llama_memory_set_mrope_shift(llama_get_memory(ctx_omni->ctx_llama), true);
        ctx_omni->canvas_prefix_pos = ctx_omni->ctx_prefix_len > 0
            ? ctx_omni->ctx_prefix_len
            : ctx_omni->system_preserve_length;
        ctx_omni->canvas_feeds.clear();
        ctx_omni->canvas_stream_pos = 0;
        if (ctx_omni->system_preserve_length > 0) {
            const int n = ctx_omni->system_preserve_length;
            OmniCanvasFeed feed;
            feed.t.resize(n);
            feed.h.resize(n);
            feed.w.resize(n);
            for (int i = 0; i < n; i++) {
                feed.t[i] = feed.h[i] = feed.w[i] = i;
            }
            ctx_omni->canvas_feeds.push_back(std::move(feed));
            ctx_omni->canvas_stream_pos = n;
            // Prefer the recorded prefix cursor when context layout is active.
            if (ctx_omni->canvas_prefix_pos < 0) {
                ctx_omni->canvas_prefix_pos = n;
            }
        }
    }
    print_with_timestamp("[SW] system_prompt registered: preserve_length=%d canvas_track=%d prefix_pos=%d (will be protected from sliding)\n",
                        ctx_omni->system_preserve_length,
                        (int) ctx_omni->canvas_track_enabled,
                        ctx_omni->canvas_prefix_pos);
}

void sliding_window_mark_generation_end(struct omni_context * ctx_omni) {
    if (!ctx_omni) return;
    ctx_omni->pending_gen_end_cache_len = get_cache_length(ctx_omni);
}

/**
 *
 *      "inconsistent sequence positions: X = old_pmax, Y = n_past, requires Y = X + 1"
 */
bool sliding_window_drop_tokens_from_cache(struct omni_context * ctx_omni, int length) {
    if (!ctx_omni || !ctx_omni->ctx_llama || length <= 0) {
        print_with_timestamp("[SW] drop_tokens: invalid params (length=%d)\n", length);
        return false;
    }
    
    int cache_len_before = get_cache_length(ctx_omni);
    int preserve = ctx_omni->system_preserve_length;
    
    if (cache_len_before <= preserve) {
        print_with_timestamp("[SW] drop_tokens: cache_len=%d <= preserve=%d, nothing to drop\n",
                            cache_len_before, preserve);
        return false;
    }
    
    int available = cache_len_before - preserve;
    if (available < length) {
        print_with_timestamp("[SW] drop_tokens: cannot drop %d tokens, only %d available (cache=%d, preserve=%d)\n",
                            length, available, cache_len_before, preserve);
        return false;
    }
    
    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
    if (!mem) {
        print_with_timestamp("[SW] drop_tokens: failed to get llama memory\n");
        return false;
    }
    if (!llama_memory_can_shift(mem)) {
        if (!ctx_omni->sw_unit_window_warned) {
            ctx_omni->sw_unit_window_warned = true;
            LOG_WRN("[SW] unit sliding window (mode=%s) is not supported by this model's KV memory; "
                    "falling back to the round-based window\n", ctx_omni->sliding_window_config.mode.c_str());
        }
        return false;
    }
    
    bool success = llama_memory_seq_rm(mem, 0, preserve, preserve + length);
    
    if (success) {
        if (cache_len_before > preserve + length) {
            llama_memory_seq_add(mem, 0, preserve + length, cache_len_before, -length);
        }

        ctx_omni->n_past = cache_len_before - length;
        // keep the shared-position cell accounting in step with the dropped span
        {
            auto & extra = ctx_omni->kv_extra_cells;
            extra.erase(std::remove_if(extra.begin(), extra.end(),
                                       [&](const std::pair<int, int> & e) { return e.first >= preserve && e.first < preserve + length; }),
                        extra.end());
            for (auto & e : extra) {
                if (e.first >= preserve + length) e.first -= length;
            }
        }

        ctx_omni->position_offset += length;

        print_with_timestamp("[SW] drop_tokens: SUCCESS, dropped %d tokens from [%d, %d), shifted [%d, %d) by -%d, cache %d -> %d\n",
                            length, preserve, preserve + length,
                            preserve + length, cache_len_before, length,
                            cache_len_before, ctx_omni->n_past);
    } else {
        print_with_timestamp("[SW] drop_tokens: FAILED to drop %d tokens\n", length);
    }
    
    return success;
}

/**
 */
static bool sliding_window_drop_unit(struct omni_context * ctx_omni, int unit_id) {
    if (!ctx_omni) return false;
    
    auto it = std::find_if(ctx_omni->unit_history.begin(), ctx_omni->unit_history.end(),
                          [unit_id](const UnitEntry& e) { return e.unit_id == unit_id; });
    
    if (it == ctx_omni->unit_history.end()) {
        print_with_timestamp("[SW] drop_unit: unit_id=%d not found\n", unit_id);
        return false;
    }
    
    int total_len = it->length;
    if (total_len <= 0) {
        print_with_timestamp("[SW] drop_unit: unit_id=%d has zero length, removing from history\n", unit_id);
        ctx_omni->unit_history.erase(it);
        return false;
    }
    
    int cache_before = get_cache_length(ctx_omni);
    if (!sliding_window_drop_tokens_from_cache(ctx_omni, total_len)) {
        print_with_timestamp("[SW] drop_unit: failed to drop %d tokens for unit_id=%d\n", total_len, unit_id);
        return false;
    }
    
    int cache_after = get_cache_length(ctx_omni);
    print_with_timestamp("[SW] 🗑️ DROPPED unit_id=%d type=%s len=%d gen_tokens=%zu | cache %d -> %d, offset=%d\n",
                        it->unit_id, it->type.c_str(), it->length, it->generated_tokens.size(),
                        cache_before, cache_after, ctx_omni->position_offset);
    
    ctx_omni->unit_history.erase(it);
    return true;
}

/*
 *
 *
 *   [prefix P][previous][suffix S][unit_0][unit_1]...
 *
 */

static const llama_seq_id CTX_SCRATCH_SEQ = 1;

static bool ctx_rebuild_feed(struct omni_context * ctx_omni, llama_seq_id seq_id,
                             const std::vector<llama_token> & tokens, int pos0) {
    if (tokens.empty()) return true;

    const int n = (int)tokens.size();
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; i++) {
        batch.token[i]    = tokens[i];
        batch.pos[i]      = pos0 + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = seq_id;
        batch.logits[i]   = 0;
    }
    const int ret = llama_decode(ctx_omni->ctx_llama, batch);
    llama_batch_free(batch);
    if (ret != 0) {
        LOG_ERR("[SW] ctx rebuild: failed to eval %d tokens on scratch seq (pos0=%d)\n", n, pos0);
        return false;
    }
    return true;
}

static void ctx_extract_generated(struct omni_context * ctx_omni, const UnitEntry & entry,
                                  std::string & text, std::vector<llama_token> & tokens) {
    text.clear();
    tokens.clear();
    if (entry.is_listen) return;

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama));
    text = entry.generated_text;
    for (llama_token t : entry.generated_tokens) {
        if (llama_vocab_get_attr(vocab, t) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) continue;
        tokens.push_back(t);
    }
    bool has_visible = false;
    for (char ch : text) { if (!std::isspace((unsigned char)ch)) { has_visible = true; break; } }
    if (!has_visible) text.clear();
}

static std::vector<llama_token> ctx_update_previous(struct omni_context * ctx_omni,
                                                    const std::string & new_text,
                                                    const std::vector<llama_token> & new_tokens) {
    const auto & cfg = ctx_omni->sliding_window_config;
    if (new_tokens.empty() && new_text.empty()) {
        return ctx_omni->ctx_previous_tokens;
    }

    const std::vector<llama_token> marker = common_tokenize(
        ctx_omni->ctx_llama, cfg.context_previous_marker, false, true);

    if (!ctx_omni->ctx_has_previous) {
        ctx_omni->ctx_previous_text   = new_text;
        ctx_omni->ctx_previous_tokens = marker;
        ctx_omni->ctx_previous_tokens.insert(ctx_omni->ctx_previous_tokens.end(),
                                             new_tokens.begin(), new_tokens.end());
        ctx_omni->ctx_has_previous = true;
    } else {
        ctx_omni->ctx_previous_text += new_text;
        ctx_omni->ctx_previous_tokens.insert(ctx_omni->ctx_previous_tokens.end(),
                                             new_tokens.begin(), new_tokens.end());
    }

    const int marker_len = (int)marker.size();
    const int content    = (int)ctx_omni->ctx_previous_tokens.size() - marker_len;
    if (content > cfg.context_previous_max_tokens) {
        const int drop = content - cfg.context_previous_max_tokens;
        std::vector<llama_token> kept(ctx_omni->ctx_previous_tokens.begin() + marker_len + drop,
                                      ctx_omni->ctx_previous_tokens.end());
        ctx_omni->ctx_previous_tokens = marker;
        ctx_omni->ctx_previous_tokens.insert(ctx_omni->ctx_previous_tokens.end(), kept.begin(), kept.end());
        ctx_omni->ctx_previous_text.clear();
        for (llama_token t : kept) {
            ctx_omni->ctx_previous_text += common_token_to_piece(ctx_omni->ctx_llama, t, false);
        }
        print_with_timestamp("[SW] ctx previous truncated: dropped %d content tokens, now %zu (+%d marker)\n",
                             drop, kept.size(), marker_len);
    }
    return ctx_omni->ctx_previous_tokens;
}

static bool sliding_window_context_rebuild(struct omni_context * ctx_omni,
                                           int old_prev_len,
                                           const std::vector<llama_token> & new_previous,
                                           int dropped_len) {
    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
    if (!mem) return false;

    const int P = ctx_omni->ctx_prefix_len;
    const int S = (int)ctx_omni->ctx_suffix_tokens.size();
    const int N = ctx_omni->n_past;

    const int preserve_old    = P + old_prev_len + S;
    const int units_start_old = preserve_old + dropped_len;
    const int surviving       = N - units_start_old;
    const int new_prev_len    = (int)new_previous.size();
    const int L               = new_prev_len + S;
    const int shift           = (P + L) - units_start_old;

    if (surviving < 0) {
        print_with_timestamp("[SW] ctx rebuild: bad geometry (N=%d preserve_old=%d dropped=%d)\n",
                             N, preserve_old, dropped_len);
        return false;
    }

    if (new_prev_len == 0 && old_prev_len == 0) {
        if (!llama_memory_seq_rm(mem, 0, preserve_old, units_start_old)) {
            print_with_timestamp("[SW] ctx rebuild: seq_rm [%d,%d) failed\n", preserve_old, units_start_old);
            return false;
        }
        if (surviving > 0) {
            llama_memory_seq_add(mem, 0, units_start_old, N, -dropped_len);
        }
        ctx_omni->n_past = N - dropped_len;
        auto & extra = ctx_omni->kv_extra_cells;
        extra.erase(std::remove_if(extra.begin(), extra.end(),
                                   [&](const std::pair<int,int> & e){ return e.first >= preserve_old && e.first < units_start_old; }),
                    extra.end());
        for (auto & e : extra) { if (e.first >= units_start_old) e.first -= dropped_len; }
        ctx_omni->position_offset += dropped_len;
        print_with_timestamp("[SW] ctx rebuild (empty previous): cache %d -> %d, preserve=%d\n",
                             N, ctx_omni->n_past, ctx_omni->system_preserve_length);
        return true;
    }

    if (surviving == 0) {
        print_with_timestamp("[SW] ctx rebuild: refusing to rebuild with no surviving units\n");
        return false;
    }

    llama_memory_seq_cp(mem, 0, CTX_SCRATCH_SEQ, 0, P);

    std::vector<llama_token> prev_suffix = new_previous;
    prev_suffix.insert(prev_suffix.end(),
                       ctx_omni->ctx_suffix_tokens.begin(), ctx_omni->ctx_suffix_tokens.end());
    if (!ctx_rebuild_feed(ctx_omni, CTX_SCRATCH_SEQ, prev_suffix, P)) {
        llama_memory_seq_rm(mem, CTX_SCRATCH_SEQ, 0, -1);
        return false;
    }

    if (!llama_memory_seq_rm(mem, 0, P, units_start_old)) {
        print_with_timestamp("[SW] ctx rebuild: seq_rm [%d,%d) failed\n", P, units_start_old);
        llama_memory_seq_rm(mem, CTX_SCRATCH_SEQ, 0, -1);
        return false;
    }

    llama_memory_seq_cp(mem, CTX_SCRATCH_SEQ, 0, P, P + L);

    llama_memory_seq_add(mem, 0, units_start_old, N, shift);

    ctx_omni->n_past = N + shift;
    llama_memory_recr_tail_set_pos(mem, 0, ctx_omni->n_past - 1);

    llama_memory_seq_rm(mem, CTX_SCRATCH_SEQ, 0, -1);

    {
        auto & extra = ctx_omni->kv_extra_cells;
        extra.erase(std::remove_if(extra.begin(), extra.end(),
                                   [&](const std::pair<int,int> & e){ return e.first >= P && e.first < units_start_old; }),
                    extra.end());
        for (auto & e : extra) { if (e.first >= units_start_old) e.first += shift; }
    }
    ctx_omni->position_offset += -shift;
    ctx_omni->system_preserve_length = P + L;

    print_with_timestamp("[SW] ctx rebuild: cache %d -> %d, preserve=%d (prefix=%d prev=%d suffix=%d), shifted [%d,%d) by %d\n",
                         N, ctx_omni->n_past, ctx_omni->system_preserve_length, P, new_prev_len, S,
                         units_start_old, N, shift);
    return true;
}

// Python _drop_unit_with_context
static bool sliding_window_drop_unit_with_context(struct omni_context * ctx_omni, int unit_id) {
    auto it = std::find_if(ctx_omni->unit_history.begin(), ctx_omni->unit_history.end(),
                           [unit_id](const UnitEntry & e){ return e.unit_id == unit_id; });
    if (it == ctx_omni->unit_history.end()) {
        print_with_timestamp("[SW] ctx drop: unit_id=%d not found\n", unit_id);
        return false;
    }

    std::string ext_text;
    std::vector<llama_token> ext_tokens;
    ctx_extract_generated(ctx_omni, *it, ext_text, ext_tokens);

    const int total_len = it->length;
    if (total_len <= 0) {
        ctx_omni->unit_history.erase(it);
        return false;
    }

    const int old_prev_len = (int)ctx_omni->ctx_previous_tokens.size();
    const int cache_before = get_cache_length(ctx_omni);

    ctx_omni->unit_history.erase(it);
    const std::vector<llama_token> new_previous = ctx_update_previous(ctx_omni, ext_text, ext_tokens);

    if (!sliding_window_context_rebuild(ctx_omni, old_prev_len, new_previous, total_len)) {
        print_with_timestamp("[SW] ctx drop: rebuild failed for unit_id=%d\n", unit_id);
        return false;
    }

    print_with_timestamp("[SW] CTX drop unit_id=%d cache %d -> %d prev_tokens=%zu preserve=%d text=%s\n",
                         unit_id, cache_before, get_cache_length(ctx_omni),
                         ctx_omni->ctx_previous_tokens.size(), ctx_omni->system_preserve_length,
                         ctx_omni->ctx_previous_text.c_str());
    return true;
}

static bool sliding_window_drop_next_unit_with_context(struct omni_context * ctx_omni) {
    for (const auto & e : ctx_omni->unit_history) {
        if (e.type == "system") continue;
        return sliding_window_drop_unit_with_context(ctx_omni, e.unit_id);
    }
    return false;
}

static bool sliding_window_enforce_context(struct omni_context * ctx_omni) {
    const auto & cfg = ctx_omni->sliding_window_config;

    const int cache_len_before = get_cache_length(ctx_omni);
    const int units_before     = (int)ctx_omni->unit_history.size();

    if (units_before <= cfg.context_max_units) {
        return false;
    }

    print_with_timestamp("[SW] CTX SLIDING TRIGGERED: units=%d > max_units=%d, cache=%d\n",
                         units_before, cfg.context_max_units, cache_len_before);

    int dropped_count = 0;
    while ((int)ctx_omni->unit_history.size() > cfg.context_max_units) {
        if (!sliding_window_drop_next_unit_with_context(ctx_omni)) break;
        dropped_count++;
    }

    const int cache_len_after = get_cache_length(ctx_omni);
    if (dropped_count > 0) {
        ctx_omni->sliding_event_count++;
        ctx_omni->total_dropped_tokens += cache_len_before - cache_len_after;
        ctx_omni->total_dropped_units  += dropped_count;

        int expected = ctx_omni->system_preserve_length;
        for (const auto & u : ctx_omni->unit_history) expected += u.length;
        print_with_timestamp("[SW] CTX SLIDING DONE: cache %d -> %d, dropped %d units, remaining %zu units, prev_tokens=%zu | consistency: expected=%d actual=%d %s\n",
                             cache_len_before, cache_len_after, dropped_count,
                             ctx_omni->unit_history.size(), ctx_omni->ctx_previous_tokens.size(),
                             expected, cache_len_after, expected == cache_len_after ? "OK" : "MISMATCH!");
    }
    return dropped_count > 0;
}

/*
 *
 * Python: utils.py _resort_drop_unit_kv_surgery / _compress_previous_kv_surgery /
 * _splice_cache_segments / _canvas_reemit_tail. Cache layout (same as context):
 *
 *   [prefix P][previous][suffix S][unit_0][unit_1]...
 *
 * Drop earliest unit when units > context_max_units:
 *   - speak + marked gen + tail → splice [A=prefix+prev][B=gen][C=suffix][D=rest]
 *     (generation K/V moves into previous; no rebuild forward)
 *   - else plain drop of the whole unit
 * Then sink+window compress on the previous block.
 *
 * After each successful drop/compress: rebuild canvas_feeds from cut segments
 * (never flatten), then _canvas_reemit_tail realigns T/H/W + full-attn keys.
 * IMROPE seq_add still shifts cells uniformly during layout; reemit corrects
 * non-uniform canvas 2-D coordinates afterwards.
 */

static int canvas_track_total(const struct omni_context * ctx_omni) {
    int n = 0;
    for (const auto & f : ctx_omni->canvas_feeds) n += f.length();
    return n;
}

// Position-space width of one feed (n_past delta). Image groups compress to
// max(H,W)+1; text is 1:1 with token count.
static int canvas_feed_pos_width(const OmniCanvasFeed & f) {
    if (!f.is_image()) return f.length();
    const auto & s = f.spec;
    const bool sliced = s.num_slices() > 0;
    const int canvas_h = sliced ? s.rows * s.slice_h : std::max(s.thumb_h, 1);
    const int canvas_w = sliced ? s.cols * s.slice_w : std::max(s.thumb_w, 1);
    return std::max(canvas_h, canvas_w) + 1;
}

// Map a position-space boundary (n_past units) to a token index into canvas_feeds.
// Returns -1 if the bound falls inside an image group's position span.
static int canvas_pos_bound_to_token(const struct omni_context * ctx_omni, int pos_bound) {
    if (pos_bound <= 0) return 0;
    int tok = 0;
    int pos = 0;
    for (const auto & f : ctx_omni->canvas_feeds) {
        const int tw = f.length();
        const int pw = canvas_feed_pos_width(f);
        if (pos + pw <= pos_bound) {
            pos += pw;
            tok += tw;
            continue;
        }
        if (pos >= pos_bound) break;
        // bound falls inside this feed
        if (f.is_image()) return -1;
        tok += pos_bound - pos;
        pos = pos_bound;
        break;
    }
    return tok;
}

static std::optional<std::vector<int>> canvas_pos_bounds_to_token(
        const struct omni_context * ctx_omni, const std::vector<int> & pos_bounds) {
    std::vector<int> out;
    out.reserve(pos_bounds.size());
    for (int b : pos_bounds) {
        const int t = canvas_pos_bound_to_token(ctx_omni, b);
        if (t < 0) {
            print_with_timestamp("[SW] kv_surgery pos bound %d falls inside image group; skip\n", b);
            return std::nullopt;
        }
        out.push_back(t);
    }
    // Ensure last bound equals track total when the pos bound was n_past (may
    // under-count if trailing extras exist without matching pos width).
    if (!out.empty() && !pos_bounds.empty()) {
        const int track = canvas_track_total(ctx_omni);
        const int live_pos = ctx_omni->n_past;
        if (pos_bounds.back() == live_pos && out.back() != track) {
            out.back() = track;
        }
    }
    return out;
}

// Python CanvasStreamPositions.text — T=H=W=arange(pos, pos+n), pos += n.
static OmniCanvasFeed canvas_emit_text(int * stream_pos, int n) {
    OmniCanvasFeed feed;
    if (n <= 0) return feed;
    feed.t.resize(n);
    feed.h.resize(n);
    feed.w.resize(n);
    for (int i = 0; i < n; i++) {
        const llama_pos p = *stream_pos + i;
        feed.t[i] = feed.h[i] = feed.w[i] = p;
    }
    *stream_pos += n;
    return feed;
}

// Python CanvasStreamPositions.image — same layout as fused canvas prefill.
static OmniCanvasFeed canvas_emit_image(int * stream_pos, const OmniCanvasImageSpec & spec) {
    OmniCanvasFeed feed;
    feed.spec = spec;
    const int total = spec.num_tokens();
    feed.t.assign(total, 0);
    feed.h.assign(total, 0);
    feed.w.assign(total, 0);

    const llama_pos base = *stream_pos;
    const llama_pos halo = std::max<llama_pos>(base - 1, 0);
    const bool sliced = spec.num_slices() > 0;
    const int sh = spec.slice_h, sw = spec.slice_w;
    const int canvas_h = sliced ? spec.rows * sh : std::max(spec.thumb_h, 1);
    const int canvas_w = sliced ? spec.cols * sw : std::max(spec.thumb_w, 1);

    auto stretch = [&](int i, int n, int cv) -> int {
        if (!sliced) return i;
        if (n <= 1 || cv <= 1) return 0;
        return (int) std::nearbyint((double) i * (cv - 1) / (n - 1));
    };

    int cur = 0;
    feed.t[cur] = base; feed.h[cur] = halo; feed.w[cur] = halo; cur++;

    const int n_thumb = spec.thumb_tokens;
    if (spec.thumb_h > 0 && spec.thumb_w > 0 && spec.thumb_h * spec.thumb_w == n_thumb) {
        for (int k = 0; k < n_thumb; k++) {
            feed.t[cur + k] = base;
            feed.h[cur + k] = base + stretch(k / spec.thumb_w, spec.thumb_h, canvas_h);
            feed.w[cur + k] = base + stretch(k % spec.thumb_w, spec.thumb_w, canvas_w);
        }
    } else {
        for (int k = 0; k < n_thumb; k++) {
            const llama_pos p = base + k;
            feed.t[cur + k] = feed.h[cur + k] = feed.w[cur + k] = p;
        }
    }
    cur += n_thumb;

    feed.t[cur] = base; feed.h[cur] = base + canvas_h; feed.w[cur] = base + canvas_w; cur++;

    if (sliced) {
        const int n_s = spec.slice_tokens;
        for (int k = 0; k < spec.num_slices(); k++) {
            const int gr = k / spec.cols, gc = k % spec.cols;
            const int ho = gr * sh, wo = gc * sw;
            feed.t[cur] = base; feed.h[cur] = base + ho; feed.w[cur] = base + wo; cur++;
            if (sh > 0 && sw > 0 && sh * sw == n_s) {
                for (int j = 0; j < n_s; j++) {
                    feed.t[cur + j] = base;
                    feed.h[cur + j] = base + ho + j / sw;
                    feed.w[cur + j] = base + wo + j % sw;
                }
            } else {
                for (int j = 0; j < n_s; j++) {
                    const llama_pos p = base + j;
                    feed.t[cur + j] = feed.h[cur + j] = feed.w[cur + j] = p;
                }
            }
            cur += n_s;
            if (sh > 0 && sw > 0) {
                feed.t[cur] = base; feed.h[cur] = base + ho + sh - 1; feed.w[cur] = base + wo + sw - 1;
            } else {
                feed.t[cur] = base; feed.h[cur] = base + ho; feed.w[cur] = base + wo;
            }
            cur++;
            if (gc == spec.cols - 1 && gr < spec.rows - 1 && spec.row_sep_len > 0) {
                for (int r = 0; r < spec.row_sep_len; r++) {
                    feed.t[cur + r] = base;
                    feed.h[cur + r] = base + (gr + 1) * sh - 1;
                    feed.w[cur + r] = base + spec.cols * sw;
                }
                cur += spec.row_sep_len;
            }
        }
    }

    if (cur != total) {
        print_with_timestamp("[SW] canvas_emit_image wrote %d of %d tokens\n", cur, total);
    }
    *stream_pos = base + std::max(canvas_h, canvas_w) + 1;
    return feed;
}

static OmniCanvasFeed canvas_slice_text_feed(const OmniCanvasFeed & feed, int lo, int hi) {
    OmniCanvasFeed out;
    if (lo >= hi) return out;
    out.t.assign(feed.t.begin() + lo, feed.t.begin() + hi);
    out.h.assign(feed.h.begin() + lo, feed.h.begin() + hi);
    out.w.assign(feed.w.begin() + lo, feed.w.begin() + hi);
    return out;
}

// Python _canvas_cut_track. Returns nullopt when a cut lands mid-image or bounds mismatch.
static std::optional<std::vector<std::vector<OmniCanvasFeed>>>
canvas_cut_track(const struct omni_context * ctx_omni, const std::vector<int> & bounds) {
    if (!ctx_omni->canvas_track_enabled) {
        return std::vector<std::vector<OmniCanvasFeed>>(std::max(0, (int) bounds.size() - 1));
    }
    if (bounds.empty() || bounds.front() != 0) return std::nullopt;
    const int total = canvas_track_total(ctx_omni);
    if (bounds.back() != total) {
        print_with_timestamp("[SW] kv_surgery canvas track (%d) != cut bound %d; skip\n",
                             total, bounds.back());
        return std::nullopt;
    }
    for (size_t i = 1; i < bounds.size(); i++) {
        if (bounds[i] < bounds[i - 1]) return std::nullopt;
    }

    const std::set<int> cuts(bounds.begin(), bounds.end());
    int offset = 0;
    for (const auto & f : ctx_omni->canvas_feeds) {
        const int start = offset;
        const int end   = offset + f.length();
        offset = end;
        if (!f.is_image()) continue;
        for (int b : cuts) {
            if (start < b && b < end) {
                print_with_timestamp("[SW] kv_surgery cut %d falls inside image feed [%d,%d); skip\n",
                                     b, start, end);
                return std::nullopt;
            }
        }
    }

    std::vector<std::vector<OmniCanvasFeed>> segments;
    segments.reserve(bounds.size() - 1);
    for (size_t bi = 0; bi + 1 < bounds.size(); bi++) {
        const int start = bounds[bi];
        const int end   = bounds[bi + 1];
        std::vector<OmniCanvasFeed> segment;
        offset = 0;
        for (const auto & feed : ctx_omni->canvas_feeds) {
            const int feed_start = offset;
            const int feed_end   = offset + feed.length();
            offset = feed_end;
            const int lo = std::max(feed_start, start);
            const int hi = std::min(feed_end, end);
            if (lo >= hi) continue;
            if (lo == feed_start && hi == feed_end) {
                segment.push_back(feed);
            } else {
                segment.push_back(canvas_slice_text_feed(feed, lo - feed_start, hi - feed_start));
            }
        }
        segments.push_back(std::move(segment));
    }
    return segments;
}

static bool canvas_cut_ok(const struct omni_context * ctx_omni, const std::vector<int> & bounds) {
    return canvas_cut_track(ctx_omni, bounds).has_value();
}

static std::vector<OmniCanvasFeed> canvas_rebuilt_feeds(
        const std::vector<OmniCanvasFeed> & suffix,
        const std::vector<llama_pos> & new_t,
        const std::vector<llama_pos> & new_h,
        const std::vector<llama_pos> & new_w,
        bool keep_spec) {
    std::vector<OmniCanvasFeed> rebuilt;
    int offset = 0;
    for (const auto & feed : suffix) {
        const int width = feed.length();
        OmniCanvasFeed out;
        out.t.assign(new_t.begin() + offset, new_t.begin() + offset + width);
        out.h.assign(new_h.begin() + offset, new_h.begin() + offset + width);
        out.w.assign(new_w.begin() + offset, new_w.begin() + offset + width);
        if (keep_spec) out.spec = feed.spec;
        rebuilt.push_back(std::move(out));
        offset += width;
    }
    return rebuilt;
}

static llama_kv_cache * omni_get_full_attn_kv(struct omni_context * ctx_omni) {
    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
    if (!mem) return nullptr;
    if (auto * hyb = dynamic_cast<llama_memory_hybrid*>(mem)) {
        return hyb->get_mem_attn();
    }
    if (auto * hyb_iswa = dynamic_cast<llama_memory_hybrid_iswa*>(mem)) {
        if (auto * iswa = hyb_iswa->get_mem_attn()) return iswa->get_base();
    }
    if (auto * iswa = dynamic_cast<llama_kv_cache_iswa*>(mem)) {
        return iswa->get_base();
    }
    return dynamic_cast<llama_kv_cache*>(mem);
}

// Apply pending K-shift so cell pos/ext and keys agree before reemit reads them.
static void omni_apply_pending_kv_shift(struct omni_context * ctx_omni) {
    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
    if (!mem) return;
    auto mctx = mem->init_update(ctx_omni->ctx_llama, false);
    if (mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS) {
        mctx->apply();
    }
}

// Sync feed.thw from pos-ordered KV cells (post seq_add / K-shift).
static bool canvas_sync_feeds_from_cells(struct omni_context * ctx_omni) {
    if (!ctx_omni->canvas_track_enabled) return true;
    llama_kv_cache * kv = omni_get_full_attn_kv(ctx_omni);
    if (!kv) return false;

    std::vector<llama_pos> cell_t, cell_h, cell_w;
    if (!kv->collect_seq_thw(0, cell_t, cell_h, cell_w)) {
        print_with_timestamp("[SW] canvas sync: collect_seq_thw failed\n");
        return false;
    }
    const int n = (int) cell_t.size();
    const int track = canvas_track_total(ctx_omni);
    if (n != track) {
        print_with_timestamp("[SW] canvas sync: cells(%d) != track(%d)\n", n, track);
        return false;
    }

    // Replace feed T/H/W with the cells' post-surgery coordinates (matches keys).
    int off = 0;
    for (auto & f : ctx_omni->canvas_feeds) {
        const int w = f.length();
        std::copy(cell_t.begin() + off, cell_t.begin() + off + w, f.t.begin());
        std::copy(cell_h.begin() + off, cell_h.begin() + off + w, f.h.begin());
        std::copy(cell_w.begin() + off, cell_w.begin() + off + w, f.w.begin());
        off += w;
    }
    return true;
}

// Python _canvas_reemit_tail.
static bool canvas_reemit_tail(struct omni_context * ctx_omni) {
    if (!ctx_omni->canvas_track_enabled) return true;
    if (ctx_omni->canvas_prefix_pos < 0) {
        print_with_timestamp("[SW] canvas_reemit_tail: prefix cursor unset\n");
        return false;
    }

    omni_apply_pending_kv_shift(ctx_omni);
    if (!canvas_sync_feeds_from_cells(ctx_omni)) {
        print_with_timestamp("[SW] canvas_reemit_tail: failed to sync feeds from cells\n");
        return false;
    }

    // Python _preserve_prefix_length == ctx_prefix_len (system/context prefix only;
    // previous+suffix+units are the re-emitted tail anchored at canvas_prefix_pos).
    const int head_len = ctx_omni->ctx_prefix_len > 0
        ? ctx_omni->ctx_prefix_len
        : std::max(ctx_omni->canvas_prefix_pos, 0);

    const int total = canvas_track_total(ctx_omni);
    if (head_len > total) {
        print_with_timestamp("[SW] canvas_reemit_tail: head_len %d > track %d\n", head_len, total);
        return false;
    }
    auto split = canvas_cut_track(ctx_omni, {0, head_len, total});
    if (!split) return false;
    auto & head = (*split)[0];
    auto & tail = (*split)[1];

    if (tail.empty()) {
        ctx_omni->canvas_feeds = head;
        ctx_omni->canvas_stream_pos = ctx_omni->canvas_prefix_pos;
        return true;
    }

    std::vector<llama_pos> old_t, old_h, old_w;
    for (const auto & f : tail) {
        old_t.insert(old_t.end(), f.t.begin(), f.t.end());
        old_h.insert(old_h.end(), f.h.begin(), f.h.end());
        old_w.insert(old_w.end(), f.w.begin(), f.w.end());
    }

    int stream = ctx_omni->canvas_prefix_pos;
    std::vector<llama_pos> new_t, new_h, new_w;
    new_t.reserve(old_t.size());
    new_h.reserve(old_h.size());
    new_w.reserve(old_w.size());
    for (const auto & f : tail) {
        OmniCanvasFeed block = f.is_image()
            ? canvas_emit_image(&stream, f.spec)
            : canvas_emit_text(&stream, f.length());
        new_t.insert(new_t.end(), block.t.begin(), block.t.end());
        new_h.insert(new_h.end(), block.h.begin(), block.h.end());
        new_w.insert(new_w.end(), block.w.begin(), block.w.end());
    }

    if (new_t.size() != old_t.size()) {
        print_with_timestamp("[SW] canvas_reemit_tail: rebuilt len %zu != old %zu\n",
                             new_t.size(), old_t.size());
        return false;
    }

    int first = -1;
    for (size_t i = 0; i < old_t.size(); i++) {
        if (old_t[i] != new_t[i] || old_h[i] != new_h[i] || old_w[i] != new_w[i]) {
            first = (int) i;
            break;
        }
    }

    if (first >= 0) {
        llama_kv_cache * kv = omni_get_full_attn_kv(ctx_omni);
        if (!kv) {
            print_with_timestamp("[SW] canvas_reemit_tail: no full-attn KV cache\n");
            return false;
        }
        std::vector<llama_pos> ot(old_t.begin() + first, old_t.end());
        std::vector<llama_pos> oh(old_h.begin() + first, old_h.end());
        std::vector<llama_pos> ow(old_w.begin() + first, old_w.end());
        std::vector<llama_pos> nt(new_t.begin() + first, new_t.end());
        std::vector<llama_pos> nh(new_h.begin() + first, new_h.end());
        std::vector<llama_pos> nw(new_w.begin() + first, new_w.end());
        if (!kv->realign_seq_canvas_keys(0, head_len + first, ot, oh, ow, nt, nh, nw, nullptr)) {
            print_with_timestamp("[SW] canvas_reemit_tail: key realign failed\n");
            return false;
        }
    }

    auto rebuilt = canvas_rebuilt_feeds(tail, new_t, new_h, new_w, /*keep_spec=*/true);
    ctx_omni->canvas_feeds = head;
    ctx_omni->canvas_feeds.insert(ctx_omni->canvas_feeds.end(), rebuilt.begin(), rebuilt.end());
    ctx_omni->canvas_stream_pos = stream;
    return true;
}

// Specialized splice for the two kv_surgery shapes (plain drop / resort).
// Plain: keep [0, unit_start) + [unit_end, N)
// Resort: keep [0, prv_end) + [gen_start, gen_end) + [prv_end, unit_start) + [unit_end, N)
static bool kv_surgery_apply_layout(struct omni_context * ctx_omni,
                                    int prv_end, int unit_start, int gen_start, int gen_end,
                                    int unit_end, bool resort) {
    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
    if (!mem || !llama_memory_can_shift(mem)) {
        print_with_timestamp("[SW] kv_surgery: memory cannot shift; abort\n");
        return false;
    }

    int N = ctx_omni->n_past;
    if (unit_start < 0 || unit_end > N || unit_start >= unit_end) {
        print_with_timestamp("[SW] kv_surgery: bad unit range [%d,%d) N=%d\n", unit_start, unit_end, N);
        return false;
    }

    auto drop_range = [&](int p0, int p1) -> bool {
        if (p1 <= p0) return true;
        if (!llama_memory_seq_rm(mem, 0, p0, p1)) {
            print_with_timestamp("[SW] kv_surgery: seq_rm [%d,%d) failed\n", p0, p1);
            return false;
        }
        const int d = p1 - p0;
        if (p1 < N) {
            llama_memory_seq_add(mem, 0, p1, N, -d);
        }
        auto & extra = ctx_omni->kv_extra_cells;
        extra.erase(std::remove_if(extra.begin(), extra.end(),
                                   [&](const std::pair<int,int> & e){ return e.first >= p0 && e.first < p1; }),
                    extra.end());
        for (auto & e : extra) { if (e.first >= p1) e.first -= d; }
        N -= d;
        ctx_omni->position_offset += d;
        return true;
    };

    if (!resort) {
        // Plain drop [unit_start, unit_end)
        if (!drop_range(unit_start, unit_end)) return false;
        ctx_omni->n_past = N;
        return true;
    }

    // Resort path. See block-swap notes in the design comment above.
    const int S       = unit_start - prv_end;
    const int gen_len = gen_end - gen_start;
    const int drop_pre  = gen_start - unit_start;
    const int drop_tail = unit_end - gen_end;
    if (S < 0 || gen_len <= 0 || drop_pre < 0 || drop_tail < 0 || prv_end > unit_start) {
        print_with_timestamp("[SW] kv_surgery resort: bad geometry prv_end=%d unit=[%d,%d) gen=[%d,%d)\n",
                             prv_end, unit_start, unit_end, gen_start, gen_end);
        return false;
    }

    // 1) drop PRE [unit_start, gen_start)
    if (!drop_range(unit_start, gen_start)) return false;
    // after drop: B starts at unit_start, gen_end' = gen_end - drop_pre, unit_end' = unit_end - drop_pre
    int gen_end_p  = gen_end - drop_pre;
    int unit_end_p = unit_end - drop_pre;
    // 2) drop TAIL [gen_end', unit_end')
    if (!drop_range(gen_end_p, unit_end_p)) return false;
    // now: A | C | B | D   with B at [unit_start, unit_start+gen_len), C at [prv_end, unit_start)
    const int b0 = unit_start;
    const int b1 = unit_start + gen_len;
    // 3a) park B at [N, N+gen_len)
    if (gen_len > 0) {
        llama_memory_seq_add(mem, 0, b0, b1, N - b0);
    }
    const int b_park0 = N;
    const int b_park1 = N + gen_len;
    // 3b) shift C right by gen_len → [prv_end+gen_len, unit_start+gen_len)
    if (S > 0) {
        llama_memory_seq_add(mem, 0, prv_end, unit_start, gen_len);
    }
    // 3c) move B from park to [prv_end, prv_end+gen_len)
    if (gen_len > 0) {
        llama_memory_seq_add(mem, 0, b_park0, b_park1, prv_end - b_park0);
    }

    // D currently starts at unit_start+gen_len; after C/B swap that equals prv_end+gen_len+S. Contiguous.
    ctx_omni->n_past = N;
    return true;
}

static void kv_surgery_update_previous_tokens(struct omni_context * ctx_omni,
                                              const std::string & new_text,
                                              const std::vector<llama_token> & new_tokens) {
    const auto & cfg = ctx_omni->sliding_window_config;
    if (new_tokens.empty() && new_text.empty()) return;

    const std::vector<llama_token> marker = common_tokenize(
        ctx_omni->ctx_llama, cfg.context_previous_marker, false, true);

    if (!ctx_omni->ctx_has_previous) {
        ctx_omni->ctx_previous_text   = new_text;
        ctx_omni->ctx_previous_tokens = marker;
        ctx_omni->ctx_previous_tokens.insert(ctx_omni->ctx_previous_tokens.end(),
                                             new_tokens.begin(), new_tokens.end());
        ctx_omni->ctx_has_previous = true;
    } else {
        ctx_omni->ctx_previous_text += new_text;
        ctx_omni->ctx_previous_tokens.insert(ctx_omni->ctx_previous_tokens.end(),
                                             new_tokens.begin(), new_tokens.end());
    }
}

// Python _compress_previous_kv_surgery
static void kv_surgery_compress_previous(struct omni_context * ctx_omni) {
    const auto & cfg = ctx_omni->sliding_window_config;
    const int sink   = cfg.text_sink;
    const int window = cfg.text_sliding_window;
    if (sink <= 0 && window <= 0) return;

    const int prv_len = ctx_omni->ctx_previous_content_length;
    if (prv_len <= sink + window) return;

    const int prv_start    = ctx_omni->ctx_prefix_len;
    const int prv_end      = prv_start + prv_len;
    const int sink_end     = prv_start + sink;
    const int window_start = prv_end - window;
    if (window_start <= sink_end) return;

    const int N = ctx_omni->n_past;
    std::vector<int> pos_bounds = {0, sink_end, window_start, N};
    auto tok_bounds = canvas_pos_bounds_to_token(ctx_omni, pos_bounds);
    if (!tok_bounds) return;
    auto segments = canvas_cut_track(ctx_omni, *tok_bounds);
    if (!segments) return;

    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
    if (!mem || !llama_memory_can_shift(mem)) return;

    // drop middle of previous [sink_end, window_start)
    if (!llama_memory_seq_rm(mem, 0, sink_end, window_start)) {
        print_with_timestamp("[SW] kv_surgery compress: seq_rm [%d,%d) failed\n", sink_end, window_start);
        return;
    }
    const int d = window_start - sink_end;
    if (window_start < N) {
        llama_memory_seq_add(mem, 0, window_start, N, -d);
    }
    auto & extra = ctx_omni->kv_extra_cells;
    extra.erase(std::remove_if(extra.begin(), extra.end(),
                               [&](const std::pair<int,int> & e){ return e.first >= sink_end && e.first < window_start; }),
                extra.end());
    for (auto & e : extra) { if (e.first >= window_start) e.first -= d; }

    ctx_omni->n_past -= d;
    ctx_omni->position_offset += d;
    ctx_omni->ctx_previous_content_length = sink + window;
    ctx_omni->system_preserve_length =
        ctx_omni->ctx_prefix_len + ctx_omni->ctx_previous_content_length +
        (int) ctx_omni->ctx_suffix_tokens.size();

    // head + tail (drop middle segment); reemit runs at end of the drop that called us
    ctx_omni->canvas_feeds = (*segments)[0];
    ctx_omni->canvas_feeds.insert(ctx_omni->canvas_feeds.end(),
                                  (*segments)[2].begin(), (*segments)[2].end());

    // Trim previous_token_ids content the same way (marker kept)
    const std::vector<llama_token> marker = common_tokenize(
        ctx_omni->ctx_llama, cfg.context_previous_marker, false, true);
    const int marker_len = (int) marker.size();
    auto & prev = ctx_omni->ctx_previous_tokens;
    if ((int) prev.size() > marker_len + sink + window) {
        std::vector<llama_token> content(prev.begin() + marker_len, prev.end());
        std::vector<llama_token> kept;
        kept.insert(kept.end(), content.begin(), content.begin() + sink);
        kept.insert(kept.end(), content.end() - window, content.end());
        prev = marker;
        prev.insert(prev.end(), kept.begin(), kept.end());
        ctx_omni->ctx_previous_text.clear();
        for (llama_token t : kept) {
            ctx_omni->ctx_previous_text += common_token_to_piece(ctx_omni->ctx_llama, t, false);
        }
    }

    print_with_timestamp("[SW] kv_surgery compress previous: dropped %d tokens, prv_len %d -> %d, cache=%d\n",
                         d, prv_len, ctx_omni->ctx_previous_content_length, ctx_omni->n_past);
}

// Python _resort_drop_unit_kv_surgery
static bool sliding_window_drop_unit_kv_surgery(struct omni_context * ctx_omni, int unit_id) {
    auto it = std::find_if(ctx_omni->unit_history.begin(), ctx_omni->unit_history.end(),
                           [unit_id](const UnitEntry & e){ return e.unit_id == unit_id; });
    if (it == ctx_omni->unit_history.end()) {
        print_with_timestamp("[SW] kv_surgery drop: unit_id=%d not found\n", unit_id);
        return false;
    }

    UnitEntry entry = *it;  // copy before erase
    const int unit_len = entry.length;
    if (unit_len <= 0) {
        ctx_omni->unit_history.erase(it);
        return false;
    }

    int unit_start = ctx_omni->system_preserve_length;
    for (const auto & u : ctx_omni->unit_history) {
        if (u.unit_id < unit_id) unit_start += u.length;
    }
    const int unit_end = unit_start + unit_len;
    const int total    = get_cache_length(ctx_omni);
    const int prv_end  = ctx_omni->ctx_prefix_len + ctx_omni->ctx_previous_content_length;

    const int gen_len = (int) entry.generated_tokens.size();
    int tail_len = 0;
    if (entry.gen_tail_length < 0 && gen_len > 0) {
        print_with_timestamp("[SW] kv_surgery: unit %d has %d gen tokens but no marked gen end; plain drop\n",
                             unit_id, gen_len);
    }
    if (entry.gen_tail_length >= 0) tail_len = entry.gen_tail_length;

    const int gen_end   = unit_end - tail_len;
    const int gen_start = gen_end - gen_len;
    bool resort = !entry.is_listen && gen_len > 0 && tail_len > 0
                  && gen_start > unit_start && gen_end > gen_start
                  && prv_end <= unit_start && unit_end <= total;

    std::vector<int> pos_bounds;
    std::vector<int> bounds;  // token-space bounds for cut_track / span_feeds
    std::optional<std::vector<std::vector<OmniCanvasFeed>>> segments;
    if (resort) {
        pos_bounds = {0, prv_end, unit_start, gen_start, gen_end, unit_end, total};
        std::sort(pos_bounds.begin(), pos_bounds.end());
        pos_bounds.erase(std::unique(pos_bounds.begin(), pos_bounds.end()), pos_bounds.end());
        auto tok = canvas_pos_bounds_to_token(ctx_omni, pos_bounds);
        if (!tok) resort = false;
        else {
            bounds = *tok;
            segments = canvas_cut_track(ctx_omni, bounds);
            if (!segments) resort = false;
        }
    }
    if (!resort) {
        pos_bounds = {0, unit_start, unit_end, total};
        std::sort(pos_bounds.begin(), pos_bounds.end());
        pos_bounds.erase(std::unique(pos_bounds.begin(), pos_bounds.end()), pos_bounds.end());
        auto tok = canvas_pos_bounds_to_token(ctx_omni, pos_bounds);
        if (!tok) {
            print_with_timestamp("[SW] kv_surgery: canvas cut refused for plain drop of unit %d\n", unit_id);
            return false;
        }
        bounds = *tok;
        segments = canvas_cut_track(ctx_omni, bounds);
        if (!segments) {
            print_with_timestamp("[SW] kv_surgery: canvas cut refused for plain drop of unit %d\n", unit_id);
            return false;
        }
    }

    // Map original position endpoints -> token bounds for span_feeds.
    std::unordered_map<int, int> pos_to_tok;
    for (size_t i = 0; i < pos_bounds.size() && i < bounds.size(); i++) {
        pos_to_tok[pos_bounds[i]] = bounds[i];
    }
    std::unordered_map<int, int> index;
    for (int i = 0; i < (int) bounds.size(); i++) index[bounds[i]] = i;
    auto span_feeds = [&](int pos_start, int pos_end) {
        std::vector<OmniCanvasFeed> picked;
        const int t0 = pos_to_tok[pos_start];
        const int t1 = pos_to_tok[pos_end];
        const int i0 = index[t0];
        const int i1 = index[t1];
        for (int i = i0; i < i1; i++) {
            picked.insert(picked.end(), (*segments)[i].begin(), (*segments)[i].end());
        }
        return picked;
    };

    const int cache_before = total;
    if (!kv_surgery_apply_layout(ctx_omni, prv_end, unit_start, gen_start, gen_end, unit_end, resort)) {
        print_with_timestamp("[SW] kv_surgery: layout apply failed for unit %d\n", unit_id);
        return false;
    }

    // Rebuild feed track from cut segments in the new cache order (never flatten).
    if (ctx_omni->canvas_track_enabled) {
        if (!resort) {
            ctx_omni->canvas_feeds = span_feeds(0, unit_start);
            auto rest = span_feeds(unit_end, total);
            ctx_omni->canvas_feeds.insert(ctx_omni->canvas_feeds.end(), rest.begin(), rest.end());
        } else {
            ctx_omni->canvas_feeds = span_feeds(0, prv_end);
            auto b = span_feeds(gen_start, gen_end);
            auto c = span_feeds(prv_end, unit_start);
            auto d = span_feeds(unit_end, total);
            ctx_omni->canvas_feeds.insert(ctx_omni->canvas_feeds.end(), b.begin(), b.end());
            ctx_omni->canvas_feeds.insert(ctx_omni->canvas_feeds.end(), c.begin(), c.end());
            ctx_omni->canvas_feeds.insert(ctx_omni->canvas_feeds.end(), d.begin(), d.end());
        }
    }

    ctx_omni->unit_history.erase(
        std::find_if(ctx_omni->unit_history.begin(), ctx_omni->unit_history.end(),
                     [unit_id](const UnitEntry & e){ return e.unit_id == unit_id; }));

    if (!resort) {
        if (ctx_omni->canvas_track_enabled && !canvas_reemit_tail(ctx_omni)) {
            print_with_timestamp("[SW] kv_surgery: canvas_reemit_tail failed after plain drop\n");
        }
        print_with_timestamp("[SW] kv_surgery PLAIN drop unit_id=%d cache %d -> %d\n",
                             unit_id, cache_before, get_cache_length(ctx_omni));
        return true;
    }

    // Update previous bookkeeping (Python: += gen_len on KV side; filtered tokens on text side)
    ctx_omni->ctx_previous_content_length += gen_len;
    ctx_omni->system_preserve_length =
        ctx_omni->ctx_prefix_len + ctx_omni->ctx_previous_content_length +
        (int) ctx_omni->ctx_suffix_tokens.size();

    std::string ext_text;
    std::vector<llama_token> ext_tokens;
    ctx_extract_generated(ctx_omni, entry, ext_text, ext_tokens);
    kv_surgery_update_previous_tokens(ctx_omni, ext_text, ext_tokens);

    kv_surgery_compress_previous(ctx_omni);

    if (ctx_omni->canvas_track_enabled && !canvas_reemit_tail(ctx_omni)) {
        print_with_timestamp("[SW] kv_surgery: canvas_reemit_tail failed after resort drop\n");
    }

    print_with_timestamp("[SW] kv_surgery RESORT drop unit_id=%d cache %d -> %d prv_kv=%d preserve=%d gen_len=%d\n",
                         unit_id, cache_before, get_cache_length(ctx_omni),
                         ctx_omni->ctx_previous_content_length, ctx_omni->system_preserve_length, gen_len);
    return true;
}

static bool sliding_window_drop_next_unit_kv_surgery(struct omni_context * ctx_omni) {
    for (const auto & e : ctx_omni->unit_history) {
        if (e.type == "system") continue;
        return sliding_window_drop_unit_kv_surgery(ctx_omni, e.unit_id);
    }
    return false;
}

static bool sliding_window_enforce_kv_surgery(struct omni_context * ctx_omni) {
    const auto t_kv0 = std::chrono::high_resolution_clock::now();
    const auto & cfg = ctx_omni->sliding_window_config;
    const int cache_len_before = get_cache_length(ctx_omni);
    const int units_before     = (int) ctx_omni->unit_history.size();

    if (units_before <= cfg.context_max_units) return false;

    // Python _kv_surgery_ready
    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
    if (!mem || !llama_memory_can_shift(mem)) {
        print_with_timestamp("[SW] kv_surgery: KV memory cannot shift; no window applied\n");
        return false;
    }
    if (ctx_omni->ctx_prefix_len <= 0) {
        print_with_timestamp("[SW] kv_surgery: missing context prefix (register system prompt with context); skip\n");
        return false;
    }
    if (ctx_omni->canvas_track_enabled) {
        if (ctx_omni->canvas_prefix_pos < 0) {
            print_with_timestamp("[SW] kv_surgery: canvas prefix cursor unset; skip\n");
            return false;
        }
        const int track = canvas_track_total(ctx_omni);
        // Live KV cells (n_past is the next canvas position; extras cover shared-T image tokens).
        const int live = cache_len_before - omni_kv_gap(ctx_omni);
        if (track != live) {
            print_with_timestamp("[SW] kv_surgery: canvas track (%d) != live cells (%d, n_past=%d); skip\n",
                                 track, live, cache_len_before);
            return false;
        }
    }

    print_with_timestamp("[SW] KV_SURGERY TRIGGERED: units=%d > max_units=%d, cache=%d prv_kv=%d\n",
                         units_before, cfg.context_max_units, cache_len_before,
                         ctx_omni->ctx_previous_content_length);

    int dropped_count = 0;
    while ((int) ctx_omni->unit_history.size() > cfg.context_max_units) {
        if (!sliding_window_drop_next_unit_kv_surgery(ctx_omni)) break;
        dropped_count++;
    }

    const int cache_len_after = get_cache_length(ctx_omni);
    if (dropped_count > 0) {
        ctx_omni->sliding_event_count++;
        ctx_omni->total_dropped_tokens += cache_len_before - cache_len_after;
        ctx_omni->total_dropped_units  += dropped_count;

        int expected = ctx_omni->system_preserve_length;
        for (const auto & u : ctx_omni->unit_history) expected += u.length;
        const double kv_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_kv0).count();
        print_with_timestamp("[SW] KV_SURGERY DONE: cache %d -> %d, dropped %d units, remaining %zu, prv_kv=%d | consistency expected=%d actual=%d %s ms=%.1f\n",
                             cache_len_before, cache_len_after, dropped_count,
                             ctx_omni->unit_history.size(), ctx_omni->ctx_previous_content_length,
                             expected, cache_len_after, expected == cache_len_after ? "OK" : "MISMATCH!",
                             kv_ms);
    }
    return dropped_count > 0;
}

/**
 *
 *
 *
 */
static bool sliding_window_drop_next_turn(struct omni_context * ctx_omni) {
    if (!ctx_omni || ctx_omni->unit_history.empty()) {
        return false;
    }

    int earliest_turn = -1;
    for (const auto & e : ctx_omni->unit_history) {
        if (e.type == "system") continue;
        earliest_turn = e.turn_id;
        break;
    }
    if (earliest_turn < 0) {
        return false;
    }

    if (earliest_turn >= ctx_omni->current_turn_id) {
        print_with_timestamp("[SW] drop_next_turn: only current turn (turn_id=%d) left in history, "
                             "fall back to unit-level drop\n", earliest_turn);
        return false;
    }

    int total_len = 0;
    int n_units   = 0;
    for (const auto & e : ctx_omni->unit_history) {
        if (e.type == "system") continue;
        if (e.turn_id != earliest_turn) break;
        total_len += e.length;
        n_units++;
    }

    if (total_len <= 0 || n_units == 0) {
        print_with_timestamp("[SW] drop_next_turn: turn_id=%d has no droppable length (n_units=%d)\n",
                             earliest_turn, n_units);
        return false;
    }

    int cache_before = get_cache_length(ctx_omni);
    if (!sliding_window_drop_tokens_from_cache(ctx_omni, total_len)) {
        print_with_timestamp("[SW] drop_next_turn: drop_tokens_from_cache failed "
                             "(turn_id=%d, total_len=%d)\n", earliest_turn, total_len);
        return false;
    }

    int removed = 0;
    for (auto it = ctx_omni->unit_history.begin();
         it != ctx_omni->unit_history.end() && removed < n_units; ) {
        if (it->type == "system") { ++it; continue; }
        if (it->turn_id != earliest_turn) break;
        it = ctx_omni->unit_history.erase(it);
        removed++;
    }

    int cache_after = get_cache_length(ctx_omni);
    print_with_timestamp("[SW] 🗑️ DROPPED turn_id=%d: %d units, %d tokens | cache %d -> %d, "
                         "remaining_units=%zu, current_turn_id=%d\n",
                         earliest_turn, n_units, total_len,
                         cache_before, cache_after,
                         ctx_omni->unit_history.size(), ctx_omni->current_turn_id);
    return true;
}

/**
 */
static bool sliding_window_drop_next_unit(struct omni_context * ctx_omni) {
    if (!ctx_omni) return false;
    
    for (const auto& entry : ctx_omni->unit_history) {
        if (entry.type == "system") {
            print_with_timestamp("[SW] drop_next_unit: skipping system unit_id=%d\n", entry.unit_id);
            continue;
        }
        
        print_with_timestamp("[SW] drop_next_unit: attempting to drop unit_id=%d\n", entry.unit_id);
        if (sliding_window_drop_unit(ctx_omni, entry.unit_id)) {
            return true;
        }
    }
    
    print_with_timestamp("[SW] drop_next_unit: no droppable unit found in %zu units\n", ctx_omni->unit_history.size());
    return false;
}

/**
 * 
 */
bool sliding_window_enforce(struct omni_context * ctx_omni) {
    if (!ctx_omni) return false;
    if (ctx_omni->fc_mode && ctx_omni->sliding_window_config.mode != "kv_surgery") return false;
    
    const auto& cfg = ctx_omni->sliding_window_config;
    
    if (cfg.mode == "off") {
        return false;
    }
    if (cfg.mode == "context") {
        return sliding_window_enforce_context(ctx_omni);
    }
    if (cfg.mode == "kv_surgery") {
        return sliding_window_enforce_kv_surgery(ctx_omni);
    }

    int cache_len_before = get_cache_length(ctx_omni);
    
    if (cache_len_before <= cfg.high_water_tokens) {
        return false;
    }
    
    const bool turn_mode = (cfg.mode == "turn");

    if (turn_mode) {
        print_with_timestamp("[SW] ⚡ SLIDING TRIGGERED: mode=turn cache=%d > high_water=%d, target=low_water=%d, "
                            "current_turn_id=%d, units=%zu\n",
                            cache_len_before, cfg.high_water_tokens, cfg.low_water_tokens,
                            ctx_omni->current_turn_id, ctx_omni->unit_history.size());
    } else {
        print_with_timestamp("[SW] ⚡ SLIDING TRIGGERED: cache=%d > high_water=%d, target=low_water=%d\n",
                            cache_len_before, cfg.high_water_tokens, cfg.low_water_tokens);
    }

    int dropped_turns   = 0;
    int dropped_units   = 0;
    int unit_fallbacks  = 0;
    int cache_len = cache_len_before;

    while (cache_len > cfg.low_water_tokens) {
        bool dropped_one = false;

        if (turn_mode) {
            int units_before = (int)ctx_omni->unit_history.size();
            if (sliding_window_drop_next_turn(ctx_omni)) {
                dropped_turns++;
                dropped_units += units_before - (int)ctx_omni->unit_history.size();
                dropped_one = true;
            } else if (sliding_window_drop_next_unit(ctx_omni)) {
                unit_fallbacks++;
                dropped_units++;
                dropped_one = true;
            }
        } else {
            if (sliding_window_drop_next_unit(ctx_omni)) {
                dropped_units++;
                dropped_one = true;
            }
        }

        if (!dropped_one) {
            print_with_timestamp("[SW] enforce_window: no more %s to drop, stopping (cache=%d, units=%zu)\n",
                                turn_mode ? "turns/units" : "units",
                                cache_len, ctx_omni->unit_history.size());
            break;
        }
        cache_len = get_cache_length(ctx_omni);
    }

    int dropped_actions = dropped_turns + (turn_mode ? unit_fallbacks : dropped_units);
    if (dropped_units > 0 || dropped_turns > 0) {
        ctx_omni->sliding_event_count++;
        ctx_omni->total_dropped_tokens    += cache_len_before - cache_len;
        ctx_omni->total_dropped_units     += dropped_units;
        ctx_omni->total_dropped_turns     += dropped_turns;
        ctx_omni->total_unit_fallbacks    += unit_fallbacks;

        int expected = ctx_omni->system_preserve_length;
        for (const auto& u : ctx_omni->unit_history) {
            expected += u.length;
        }
        bool is_consistent = (expected == cache_len);

        if (turn_mode) {
            print_with_timestamp("[SW] ✅ SLIDING DONE: cache %d -> %d, "
                                "dropped %d turns + %d unit-fallbacks (total %d unit entries removed), "
                                "remaining %zu units | consistency: expected=%d actual=%d %s\n",
                                cache_len_before, cache_len,
                                dropped_turns, unit_fallbacks, dropped_units,
                                ctx_omni->unit_history.size(),
                                expected, cache_len, is_consistent ? "✓" : "✗ MISMATCH!");
        } else {
            print_with_timestamp("[SW] ✅ SLIDING DONE: cache %d -> %d, dropped %d units, remaining %zu units | "
                                "consistency: expected=%d actual=%d %s\n",
                                cache_len_before, cache_len, dropped_units,
                                ctx_omni->unit_history.size(),
                                expected, cache_len, is_consistent ? "✓" : "✗ MISMATCH!");
        }

        if (!is_consistent) {
            print_with_timestamp("[SW] ❌ CONSISTENCY ERROR! preserve=%d + sum(units)=%d != cache=%d, offset=%d\n",
                                ctx_omni->system_preserve_length,
                                expected - ctx_omni->system_preserve_length,
                                cache_len, ctx_omni->position_offset);
        }
    }

    return dropped_actions > 0;
}

//
// omni main
//

// ============================================================================
// ============================================================================

struct DuplexEncodeReq {
    std::string aud_fname;
    std::string img_fname;
    int         index;
    int         max_slice_nums;
    int         hd_seq = -1;  // O5 strategy_hd: position among the session's frames
    std::shared_ptr<std::vector<float>> pcm;
    std::shared_ptr<const std::vector<uint8_t>> image_bytes;
    std::shared_ptr<const vision_image_u8> decoded_image;
};

struct DuplexPrefillPacket {
    bool                            failed = false;
    std::vector<std::vector<float>> vision_embed;  // [0]=overview, [1..]=slices
    std::vector<std::pair<int, int>> vision_grid;  // token grid (rows, cols) per tile
    std::vector<float>              audio_embed;
    int                             index = 0;
};

struct DuplexDecodeReq {
    std::string        debug_dir;
    int                round_idx = -1;
    bool               non_spoken = false;  // FC: decode <ai_non_spoken_slot> only
    std::atomic<bool>  done{false};
    std::atomic<bool>  ok{false};
};

struct DuplexTokenEmbCache {
    bool initialized = false;
    int  hidden_size = 0;
    // text → embedding buffer（length = n_tokens * hidden_size）。
    std::unordered_map<std::string, std::vector<float>> text_emb;
    std::unordered_map<std::string, int>                text_ntok;

    // FC input_event tokens are arbitrary ordinary ids; remember the shared
    // model's token_embd weights and dequantize single rows on demand.
    std::unordered_map<int32_t, std::vector<float>> token_emb;

    const struct ggml_tensor * emb_tensor = nullptr;  // shared weights, read-only
    int64_t                    n_vocab = 0;

    bool read_row(int32_t id, std::vector<float> & out);
};

struct DuplexPipeline {
    // ---------- control ----------
    std::atomic<bool> running{false};

    // ---------- encoder ----------
    std::thread encoder_thread;
    std::queue<std::unique_ptr<DuplexEncodeReq>> encoder_queue;
    std::mutex  encoder_mtx;
    std::condition_variable encoder_cv;
    bool        encoder_busy = false;
    static constexpr size_t ENCODER_QUEUE_CAP = 16;

    // ---------- llm ----------
    std::thread llm_thread;
    std::queue<std::unique_ptr<DuplexPrefillPacket>> prefill_queue;
    std::mutex  llm_mtx;
    std::condition_variable llm_cv;
    bool        llm_busy = false;
    static constexpr size_t PREFILL_QUEUE_CAP = 32;

    std::shared_ptr<DuplexDecodeReq> pending_decode;
    std::condition_variable decode_done_cv;

    DuplexTokenEmbCache emb_cache;

    std::vector<llama_token> deferred_tokens;

    // One decision boundary only. Never record or replay microphone or camera data.
    struct ReplyStart {
        std::vector<uint8_t> recurrent;
        int position, dropped;
        size_t sampled, extra, units, rounds;
        std::mt19937 rng;
    };
    std::unique_ptr<ReplyStart> reply_start;

    std::atomic<int> in_flight_prefill{0};
};

// The producer owns the message until it can hand it to the TTS worker.
// A completed simplex turn discards late chunks without stopping text decode.
static bool enqueue_tts(omni_context * ctx, std::unique_ptr<LLMOut> out) {
    auto & tts = *ctx->tts_thread_info;
    const auto stopped = [&] {
        return !ctx->tts_thread_running || ctx->break_event.load() || ctx->session_stop_event.load() ||
               (ctx->duplex && !ctx->duplex->running.load());
    };
    std::unique_lock<std::mutex> lock(tts.mtx);
    tts.cv.wait(lock, [&] { return stopped() || tts.queue.size() < (size_t) tts.MAX_QUEUE_SIZE; });
    if (stopped()) return false;
    if (!ctx->duplex_mode && ctx->speek_done) return true;
    tts.queue.push(out.get());
    out.release();
    lock.unlock();
    tts.cv.notify_all();
    return true;
}

static void duplex_start_threads(omni_context * ctx_omni, common_params * params);
static void duplex_stop_threads(omni_context * ctx_omni);
static bool duplex_prefill(omni_context * ctx_omni,
                           const std::string & aud_fname,
                           const std::string & img_fname,
                           int index, int max_slice_nums,
                           const std::shared_ptr<std::vector<float>> & pcm = nullptr,
                           const std::shared_ptr<const std::vector<uint8_t>> & image_bytes = nullptr,
                           const std::shared_ptr<const vision_image_u8> & decoded_image = nullptr);
static bool duplex_decode(omni_context * ctx_omni,
                          const std::string & debug_dir,
                          int round_idx);


static bool omni_mem_trace_on() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_OMNI_MEM_TRACE");
        return e && *e && *e != '0';
    }();
    return on;
}

static double omni_footprint_mib() {
#if defined(__APPLE__)
    task_vm_info info;
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self_, TASK_VM_INFO, (task_info_t) &info, &cnt) == KERN_SUCCESS) {
        return (double) info.phys_footprint / 1048576.0;
    }
#endif
    return 0.0;
}

static void omni_mem_mark(const char * stage) {
    if (!omni_mem_trace_on()) {
        return;
    }
    print_with_timestamp("[mem] %-28s footprint=%.0f MiB\n", stage, omni_footprint_mib());
    std::fflush(stdout);
}

void print_with_timestamp(const char* format, ...)
{
    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;

    std::tm buf;
#ifdef _WIN32
    localtime_s(&buf, &in_time_t);
#else
    localtime_r(&in_time_t, &buf);
#endif
    char ts[32];
    const size_t ts_len = std::strftime(ts, sizeof(ts), "%H:%M:%S", &buf);
    char line[8192];
    int len = std::snprintf(line, sizeof(line), "%.*s.%03d ", (int) ts_len, ts, (int) ms.count());
    if (len < 0) return;

    va_list args;
    va_start(args, format);
    const int body = std::vsnprintf(line + len, sizeof(line) - (size_t) len, format, args);
    va_end(args);
    if (body > 0) len += body;
    if (len >= (int) sizeof(line)) len = (int) sizeof(line) - 1;
    static std::mutex print_mtx;
    std::lock_guard<std::mutex> lk(print_mtx);
    std::fwrite(line, 1, (size_t) len, stdout);
    std::fflush(stdout);
}

// Upper bound on duplex prefill tokens per one-second frame.
static constexpr int kDuplexPrefillUbatch = 128;

static struct llama_model * llama_init_tts(common_params * params, std::string model_path, int n_gpu_layers_override = -1) {
    llama_backend_init();
    llama_numa_init(params->numa);
    
    llama_model_params model_params = common_model_params_to_llama(*params);
    model_params.partial_load = true;  // TTS GGUF contains extra tensors (emb_code, head_code, projector_*) beyond standard llama
    model_params.moe_slot_bank = 0;

    if (n_gpu_layers_override >= 0) {
        model_params.n_gpu_layers = n_gpu_layers_override;
    }
    
    llama_model * model = llama_load_model_from_file(model_path.c_str(), model_params);
    if (model == NULL) {
        LOG_ERR("%s: unable to load TTS model\n" , __func__);
        return NULL;
    }
    return model;
}

tts_weights::~tts_weights() {
    // The condition-graph weight buffer lives on the projector weight backend.
    tts_condition_weights_free(cond);
    projector_weights_free(proj);
    std::free(emb_code_weight);
    std::free(projector_semantic_linear1_weight);
    std::free(projector_semantic_linear1_bias);
    std::free(projector_semantic_linear2_weight);
    std::free(projector_semantic_linear2_bias);
    delete head_code_weight;
}

// Load the shared TTS weight set once: TTS llama model, GGUF extra arrays,
// projector weights and the condition-graph emb_text device copy.
static std::shared_ptr<tts_weights> tts_weights_load(struct common_params * params,
                                                     int tts_gpu_layers,
                                                     const std::string & tts_bin_dir) {
    if (params == nullptr || params->tts_model.empty()) {
        LOG_ERR("%s: tts_model path is empty\n", __func__);
        return nullptr;
    }
    auto w = std::make_shared<tts_weights>();
    w->path = params->tts_model;
    w->gpu_layers = tts_gpu_layers;

    print_with_timestamp("TTS weights: loading model from %s (n_gpu_layers=%d)\n",
                         params->tts_model.c_str(), tts_gpu_layers);
    llama_model * tts_model = llama_init_tts(params, params->tts_model, tts_gpu_layers);
    if (tts_model == nullptr) {
        LOG_ERR("%s: error: failed to init TTS model from %s\n", __func__, params->tts_model.c_str());
        return nullptr;
    }
    w->model = std::shared_ptr<llama_model>(tts_model, llama_free_model);

    print_with_timestamp("TTS: loading weights from GGUF (emb_code, emb_text, projector_semantic, head_code)...\n");
    if (!load_tts_weights_from_gguf(w.get(), params->tts_model.c_str())) {
        LOG_ERR("%s: error: failed to load TTS weights from %s\n", __func__, params->tts_model.c_str());
        return nullptr;
    }
    print_with_timestamp("TTS: weights loaded successfully\n");

    // Projector weights (separate GGUF). A failed load is non-fatal: inference
    // falls back to the legacy projector_semantic path and the condition graph is disabled.
    const std::string projector_path = params->projector_model.empty()
        ? omni_resolve_model_file(tts_bin_dir, "MiniCPM-o-4_5-projector-F16.gguf", /*want_projector=*/true)
        : params->projector_model;
    print_with_timestamp("Projector: loading from %s\n", projector_path.c_str());
    if (projector_weights_load(w->proj, projector_path, true)) {
        print_with_timestamp("Projector: weights loaded (%.2f MiB buffer)\n",
                             w->proj.buf_w ? ggml_backend_buffer_get_size(w->proj.buf_w) / (1024.0 * 1024.0) : 0.0);
        if (w->emb_text_weight) {
            if (!tts_condition_weights_load(w->cond, w->emb_text_weight.get(), w->proj.backend)) {
                LOG_ERR("TTS weights: emb_text device upload failed, condition graph disabled\n");
            }
        }
    } else {
        print_with_timestamp("Projector: failed to load, will use fallback implementation\n");
    }
    return w;
}

static omni::OmniVersion omni_detect_version(const llama_model * model) {
    char arch[64] = {};
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0) {
        if (strncmp(arch, "qwen35", 6) == 0) {
            return omni::OmniVersion::O5;
        }
    }
    return omni::OmniVersion::O45;
}

static std::string token2wav_model_dir_from_tts_bin(const std::string & tts_bin_dir) {
    std::string root = tts_bin_dir;
    size_t last_slash = root.find_last_of("/\\");
    if (last_slash != std::string::npos) {
        root = root.substr(0, last_slash);
    }
    std::string dir = root + "/token2wav-gguf";
    std::ifstream probe(dir + "/encoder.gguf");
    if (!probe.good()) {
        dir = "tools/omni/token2wav-gguf";
    }
    return dir;
}

static bool token2wav_files_exist(const std::string & encoder_gguf,
                                  const std::string & flow_matching_gguf,
                                  const std::string & flow_extra_gguf,
                                  const std::string & vocoder_gguf) {
    for (const std::string * p : {&encoder_gguf, &flow_matching_gguf, &flow_extra_gguf, &vocoder_gguf}) {
        std::ifstream f(*p);
        if (!f.good()) {
            return false;
        }
    }
    return true;
}

// Load the LLM weights once and wrap them in a shared model collection.
// No deduplication: call once per configuration.
std::shared_ptr<omni_models> omni_models_load(struct common_params * params,
                                              bool load_tts,
                                              int tts_gpu_layers,
                                              const std::string & tts_bin_dir,
                                              const std::string & token2wav_device,
                                              omni::OmniVersion version_request) {
    if (params == nullptr || params->model.path.empty()) {
        LOG_ERR("%s: model path is empty\n", __func__);
        return nullptr;
    }

    // Process-wide init, same as the old in-init loading path (idempotent).
    llama_backend_init();
    llama_numa_init(params->numa);

    llama_model_params model_params = common_model_params_to_llama(*params);
    llama_model * model = llama_load_model_from_file(params->model.path.c_str(), model_params);
    if (model == nullptr) {
        LOG_ERR("%s: unable to load model from %s\n", __func__, params->model.path.c_str());
        return nullptr;
    }

    auto models = std::make_shared<omni_models>();
    models->llm = std::shared_ptr<llama_model>(model, llama_free_model);
    models->llm_path         = params->model.path;
    models->llm_n_gpu_layers = params->n_gpu_layers;
    models->llm_size_bytes   = llama_model_size(model);
    models->llm_n_params     = llama_model_n_params(model);
    models->version          = version_request != omni::OmniVersion::Auto ? version_request : omni_detect_version(model);
    print_with_timestamp("omni_models_load: model version %s (%s)\n", omni::omni_version_name(models->version),
                         version_request != omni::OmniVersion::Auto ? "forced" : "detected");
    print_with_timestamp("omni_models_load: LLM loaded from %s (%.2f GiB weights, %llu params)\n",
                         params->model.path.c_str(),
                         (double) models->llm_size_bytes / (1024.0 * 1024.0 * 1024.0),
                         (unsigned long long) models->llm_n_params);

    // APM weights: omni needs them; a missing or failed load fails the shared set
    // (same as the old omni_init failing when audition init failed).
    if (params->apm_model.empty()) {
        LOG_ERR("%s: apm_model path is empty\n", __func__);
        return nullptr;
    }
    {
        const bool apm_use_gpu = std::getenv("OMNI_APM_CPU") == nullptr;
        auto * apm_w = audition_weights_load(params->apm_model.c_str(),
                                             audition_context_params{apm_use_gpu, GGML_LOG_LEVEL_INFO});
        if (apm_w == nullptr) {
            LOG_ERR("%s: unable to load APM weights from %s\n", __func__, params->apm_model.c_str());
            return nullptr;
        }
        models->apm = std::shared_ptr<audition_weights>(apm_w, audition_weights_free);
        models->apm_path = params->apm_model;
    }

    // VPM weights: video only; a failed load does not block (video sessions run
    // with ctx_vision = null and warn, as before). The CoreML encoder path keeps
    // loading its own per-session vision state, so no shared VPM goes in here.
    if (!params->vpm_model.empty() && params->vision_coreml_model_path.empty()) {
        const bool vision_use_gpu = std::getenv("OMNI_VISION_CPU") == nullptr;
        auto * vpm_w = vision_weights_load(params->vpm_model.c_str(),
                                           vision_context_params{vision_use_gpu, GGML_LOG_LEVEL_INFO, nullptr, 0});
        if (vpm_w != nullptr) {
            models->vpm = std::shared_ptr<vision_weights>(vpm_w, vision_weights_free);
            models->vpm_path = params->vpm_model;
        } else {
            LOG_WRN("%s: failed to load VPM weights from %s; video sessions will run without vision\n",
                    __func__, params->vpm_model.c_str());
        }
    }

    // TTS weights: TTS llama model + GGUF arrays + projector weights + condition
    // graph emb_text, loaded once. Failure fails the shared set (same as the old
    // omni_init failing when TTS init failed).
    if (load_tts && !params->tts_model.empty()) {
        auto tw = tts_weights_load(params, tts_gpu_layers, tts_bin_dir);
        if (tw == nullptr) {
            LOG_ERR("%s: unable to load TTS weights from %s\n", __func__, params->tts_model.c_str());
            return nullptr;
        }
        models->tts = tw;
        models->tts_path = params->tts_model;
    }

    // T2W weights: flow/encoder, the vocoder (hifigan2 for o4.5, causal HiFT
    // for O5) and the voice template, loaded once. Missing files or a failed
    // load are not fatal: sessions fall back to loading their own copy.
    if (load_tts && !params->tts_model.empty()) {
        const std::string t2w_dir = token2wav_model_dir_from_tts_bin(tts_bin_dir);
        const std::string enc     = t2w_dir + "/encoder.gguf";
        const std::string fm      = t2w_dir + "/flow_matching.gguf";
        const std::string fe      = t2w_dir + "/flow_extra.gguf";
        const std::string tmpl    = t2w_dir + "/prompt_cache.gguf";
        const bool is_o5          = models->version == omni::OmniVersion::O5;
        const std::string voc     = t2w_dir + (is_o5 ? "/causal_hift.gguf" : "/hifigan2.gguf");
        if (token2wav_files_exist(enc, fm, fe, voc)) {
            std::shared_ptr<omni::flow::t2w_weights> t2w_w;
            if (is_o5) {
                t2w_w = omni::flow::t2w_weights_load_o5(
                    enc, fm, fe, voc, token2wav_device, /*device_vocoder=*/"", tmpl,
                    omni::flow::T2WConfig::deployment_defaults(omni::flow::T2WVersion::O5));
            } else {
                t2w_w = omni::flow::t2w_weights_load(enc, fm, fe, voc, token2wav_device,
                                                     /*device_vocoder=*/"", tmpl);
            }
            if (t2w_w != nullptr) {
                models->t2w                   = t2w_w;
                models->t2w_encoder_path      = enc;
                models->t2w_vocoder_path      = voc;
                models->t2w_device_token2mel  = token2wav_device;
                models->t2w_device_vocoder    = t2w_w->device_vocoder;
            } else {
                LOG_WRN("%s: T2W weights load failed; sessions will load their own\n", __func__);
            }
        } else {
            LOG_WRN("%s: T2W model files not found in %s; sessions will load their own\n",
                    __func__, t2w_dir.c_str());
        }
    }
    return models;
}

// O5 only: let ggml-cuda cache CUDA graphs per graph structure (decode with and
// without the embeddings output, TTS prefill and decode each keep their own
// graph instead of overwriting each other). Same kernels, fewer eager steps and
// re-captures. Process-wide switch; OMNI_O5_CUDA_GRAPH_VARIANTS=0 disables it.
static void omni_o5_enable_cuda_graph_variants() {
    if (const char * e = std::getenv("OMNI_O5_CUDA_GRAPH_VARIANTS"); e && std::atoi(e) == 0) {
        return;
    }
    using setter_t = void (*)(bool);
    for (const char * name : { "CUDA", "ROCm" }) {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name(name);
        if (reg == nullptr) {
            continue;
        }
        auto setter = (setter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_graph_variant_keys");
        if (setter != nullptr) {
            setter(true);
        }
    }
}

static struct omni_context * omni_init_impl(struct common_params * params, int media_type, bool use_tts, std::string tts_bin_dir,
                                            int tts_gpu_layers, const std::string & token2wav_device, bool duplex_mode,
                                            std::shared_ptr<omni_models> shared,
                                            llama_model * existing_model, llama_context * existing_ctx,
                                            const std::string & base_output_dir,
                                            omni::OmniVersion version_request,
                                            bool fc_mode,
                                            const std::string & token2wav_dir, int token2wav_steps);

struct omni_context * omni_init(struct common_params * params, int media_type, bool use_tts, std::string tts_bin_dir,
                                int tts_gpu_layers, const std::string & token2wav_device, bool duplex_mode,
                                llama_model * existing_model, llama_context * existing_ctx,
                                const std::string & base_output_dir,
                                omni::OmniVersion version_request,
                                bool fc_mode) {
    if (existing_model != nullptr && existing_ctx != nullptr) {
        // External borrow: model/context stay owned by the caller.
        return omni_init_impl(params, media_type, use_tts, std::move(tts_bin_dir), tts_gpu_layers, token2wav_device,
                              duplex_mode, nullptr, existing_model, existing_ctx, base_output_dir,
                              version_request, fc_mode, {}, 0);
    }
    // Shared load + single-user context: this context holds the only reference,
    // same lifetime as the old "load and own the model" path.
    auto models = omni_models_load(params, use_tts && !params->tts_model.empty(), tts_gpu_layers,
                                   tts_bin_dir, token2wav_device, version_request);
    if (models == nullptr) {
        return NULL;
    }
    return omni_init_impl(params, media_type, use_tts, std::move(tts_bin_dir), tts_gpu_layers, token2wav_device,
                          duplex_mode, models, nullptr, nullptr, base_output_dir,
                          version_request, fc_mode, {}, 0);
}

struct omni_context * omni_init_from_models(std::shared_ptr<omni_models> models,
                                            struct common_params * params, int media_type, bool use_tts,
                                            std::string tts_bin_dir,
                                            int tts_gpu_layers, const std::string & token2wav_device,
                                            bool duplex_mode, const std::string & base_output_dir, bool fc_mode) {
    if (models == nullptr || models->llm == nullptr) {
        LOG_ERR("%s: error: shared models not loaded\n", __func__);
        return NULL;
    }
    return omni_init_impl(params, media_type, use_tts, std::move(tts_bin_dir), tts_gpu_layers, token2wav_device,
                          duplex_mode, models, nullptr, nullptr, base_output_dir,
                          omni::OmniVersion::Auto, fc_mode, {}, 0);
}

struct omni_context * omni_init(struct common_params * params, int media_type, bool use_tts, std::string tts_bin_dir,
                                int tts_gpu_layers, const std::string & token2wav_device, bool duplex_mode,
                                llama_model * existing_model, llama_context * existing_ctx,
                                const std::string & base_output_dir,
                                omni::OmniVersion version_request,
                                bool fc_mode,
                                const std::string & token2wav_dir, int token2wav_steps) {
    if (existing_model != nullptr && existing_ctx != nullptr) {
        return omni_init_impl(params, media_type, use_tts, std::move(tts_bin_dir), tts_gpu_layers, token2wav_device,
                              duplex_mode, nullptr, existing_model, existing_ctx, base_output_dir,
                              version_request, fc_mode, token2wav_dir, token2wav_steps);
    }
    auto models = omni_models_load(params, use_tts && !params->tts_model.empty(), tts_gpu_layers,
                                   tts_bin_dir, token2wav_device, version_request);
    if (models == nullptr) {
        return NULL;
    }
    return omni_init_impl(params, media_type, use_tts, std::move(tts_bin_dir), tts_gpu_layers, token2wav_device,
                          duplex_mode, models, nullptr, nullptr, base_output_dir,
                          version_request, fc_mode, token2wav_dir, token2wav_steps);
}

// Common implementation of omni_init / omni_init_from_models.
//   shared != nullptr           — new llama_context from the shared weights;
//   existing_model/ctx != null  — borrow the caller's model and context;
//   neither                     — invalid, fail.
// Any failure rolls back through omni_free (resources are attached to
// ctx_omni as they are created; shared weights only drop a reference).
static struct omni_context * omni_init_impl(struct common_params * params, int media_type, bool use_tts, std::string tts_bin_dir,
                                            int tts_gpu_layers, const std::string & token2wav_device, bool duplex_mode,
                                            std::shared_ptr<omni_models> shared,
                                            llama_model * existing_model, llama_context * existing_ctx,
                                            const std::string & base_output_dir,
                                            omni::OmniVersion version_request,
                                            bool fc_mode,
                                            const std::string & token2wav_dir, int token2wav_steps) {
    // process the prompt
    print_with_timestamp("=== omni_init start\n");
    // if (params->prompt.empty() && params->interactive == false) {
    //     LOG_INF("prompt should be given or interactive mode should be on");
    //     return NULL;
    // }
    // auto ctx_omni = (struct omni_context *)malloc(sizeof(omni_context));
    auto ctx_omni = new omni_context();

    ctx_omni->params = params;
    ctx_omni->media_type = media_type;
    ctx_omni->use_tts = use_tts;
    ctx_omni->duplex_mode = duplex_mode;
    ctx_omni->base_output_dir = base_output_dir;
    print_with_timestamp("media_type = %d, duplex_mode = %d, base_output_dir = %s\n", media_type, duplex_mode, base_output_dir.c_str());
    // Python default_tts_chat_template:
    //   {% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}
    //   {% if add_generation_prompt %}{{ '<|im_start|>assistant\n' + think_str + '<|tts_bos|>' }}{% endif %}
    // 
    //   sys_msgs = {"role": "system", "content": [vc_prompt_prefix, ref_audio, vc_prompt_suffix]}
    // 
    //   <|im_start|>system
    //   <|im_end|>
    //   <|im_start|>user
    //   <|audio_start|>[user_audio_embed]<|audio_end|>
    //   <|im_end|>
    //   <|im_start|>assistant
    //   <think>
    //   
    //   </think>
    //   
    //   <|tts_bos|>
    // 
    if (duplex_mode) {
        ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>";
        ctx_omni->audio_assistant_prompt = "<|audio_end|><|im_end|>\n";
        
        ctx_omni->omni_voice_clone_prompt = "<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>";
        ctx_omni->omni_assistant_prompt = "<|audio_end|><|im_end|>\n";
    } else {
        ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
        ctx_omni->audio_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。<|im_end|>\n<|im_start|>user\n";
        
        ctx_omni->omni_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
        ctx_omni->omni_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。<|im_end|>\n<|im_start|>user\n";
    }

    llama_model * model = nullptr;
    llama_context * ctx_llama = nullptr;

    if (shared != nullptr) {
        // Shared weights: the collection owns the model; this context only
        // creates its own llama_context.
        print_with_timestamp("=== omni_init: creating llama_context from shared model %s\n", shared->llm_path.c_str());
        model = shared->llm.get();
        llama_context_params ctx_params = common_context_params_to_llama(*params);
        ctx_params.n_ctx                = params->n_ctx;
        // Duplex mode prefills one frame per call; cap n_ubatch at one frame.
        if (media_type == 2) {
            const uint32_t duplex_ubatch = fc_mode ? 2048u : (uint32_t) kDuplexPrefillUbatch;
            ctx_params.n_ubatch = std::min<uint32_t>(ctx_params.n_ubatch, duplex_ubatch);
        }
        ctx_llama = llama_new_context_with_model(model, ctx_params);
        if (ctx_llama == NULL) {
            LOG_ERR("%s: error: failed to create the llama_context\n" , __func__);
            omni_free(ctx_omni);
            return NULL;
        }
        ctx_omni->shared_models  = shared;
        ctx_omni->owns_model     = true;  // held through shared_models
        ctx_omni->owns_ctx_llama = true;
    } else if (existing_model != nullptr && existing_ctx != nullptr) {
        print_with_timestamp("=== omni_init: reusing existing LLM model and context\n");
        model = existing_model;
        ctx_llama = existing_ctx;
        ctx_omni->owns_model     = false;
        ctx_omni->owns_ctx_llama = false;

        //
        //   GGML_ASSERT(seq_id == -1 || (size_t) seq_id < seq_to_stream.size())
        llama_memory_t mem = llama_get_memory(ctx_llama);
        if (mem) {
            llama_memory_clear(mem, /*data=*/false);
            ctx_omni->kv_dropped_pos = 0; ctx_omni->kv_extra_cells.clear();
            print_with_timestamp("=== omni_init: cleared LLM KV cache for mode switch\n");
        }
    } else {
        LOG_ERR("%s: error: requires shared models or an existing model/context pair\n", __func__);
        delete ctx_omni;
        return NULL;
    }

    struct common_sampler * sampler = common_sampler_init(model, params->sampling);
    ctx_omni->ctx_llama = ctx_llama;
    ctx_omni->model = model;
    ctx_omni->ctx_sampler = sampler;
    ctx_omni->n_ctx_llm = (int) llama_n_ctx(ctx_llama);

    if (shared != nullptr) {
        ctx_omni->version = shared->version;
    } else {
        ctx_omni->version = version_request == omni::OmniVersion::Auto ? omni_detect_version(model) : version_request;
    }
    if (ctx_omni->version == omni::OmniVersion::O5) {
        omni_o5_enable_cuda_graph_variants();
        if (const char * trace_dir = std::getenv("OMNI_DUPLEX_TRACE_DIR")) {
            ctx_omni->duplex_trace_dir = trace_dir;
        }
    }
    if (use_tts && !params->tts_model.empty()) {
        // TTS weights: borrow the shared set when the path matches; otherwise
        // (external-borrow LLM path or a user params pointing at a different TTS)
        // load a private set for this session.
        std::shared_ptr<tts_weights> tw;
        if (shared != nullptr && shared->tts != nullptr && shared->tts_path == params->tts_model) {
            tw = shared->tts;
            print_with_timestamp("=== omni_init: TTS weights from shared set (loaded once)\n");
        } else {
            tw = tts_weights_load(params, tts_gpu_layers, tts_bin_dir);
            if (tw == nullptr) {
                LOG_ERR("%s: error: failed to load TTS weights from %s\n", __func__, params->tts_model.c_str());
                omni_free(ctx_omni);
                return NULL;
            }
            print_with_timestamp("=== omni_init: TTS weights loaded for this session\n");
        }
        ctx_omni->tts_w = tw;
        ctx_omni->model_tts = tw->model.get();
        llama_model * tts_model = tw->model.get();
        print_with_timestamp("=== omni_init: creating TTS llama_context\n");
        omni_mem_mark("before tts_init");

        llama_context_params tts_ctx_params = common_context_params_to_llama(*params);
        if (ctx_omni->version == omni::OmniVersion::O5) {
            tts_ctx_params.n_ctx = params->tts_n_ctx > 0
                ? (uint32_t) params->tts_n_ctx
                : (uint32_t) llama_model_n_ctx_train(tts_model);
        } else {
            tts_ctx_params.n_ctx = params->n_ctx;
        }

        llama_context * ctx_tts_llama = duplex_mode && ctx_omni->version == omni::OmniVersion::O5
                ? llama_init_for_external_head(tts_model, tts_ctx_params)
                : llama_init_from_model(tts_model, tts_ctx_params);
        ctx_omni->ctx_tts_llama = ctx_tts_llama;
        if (ctx_tts_llama == NULL) {
            LOG_ERR("%s: error: failed to create the TTS llama_context\n", __func__);
            omni_free(ctx_omni);
            return NULL;
        }

        common_params_sampling tts_sampling = params->sampling;
        tts_sampling.temp = ctx_omni->tts_temperature;
        tts_sampling.top_p = 0.85f;
        tts_sampling.top_k = 25;
        tts_sampling.penalty_repeat = 1.05f;   // repetition_penalty = 1.05
        tts_sampling.min_p = 0.01f;            // min_p = 0.01
        // Python: CustomRepetitionPenaltyLogitsProcessorRepeat(repetition_penalty, num_code, 16)
        tts_sampling.penalty_last_n = 16;
        struct common_sampler * tts_sampler = common_sampler_init(tts_model, tts_sampling);
        ctx_omni->ctx_tts_sampler = tts_sampler;
        print_with_timestamp("TTS sampler: temp=%.2f, top_p=%.2f, top_k=%d, rep_penalty=%.2f\n",
                            tts_sampling.temp, tts_sampling.top_p, tts_sampling.top_k, tts_sampling.penalty_repeat);

        ctx_omni->model_tts = tts_model;
        ctx_omni->ctx_tts_llama = ctx_tts_llama;
        ctx_omni->n_ctx_tts = (int) llama_n_ctx(ctx_tts_llama);
        if (ctx_omni->version == omni::OmniVersion::O5) {
            print_with_timestamp("=== omni_init: O5 context sizes: LLM n_ctx=%d, TTS n_ctx=%d\n",
                                 ctx_omni->n_ctx_llm, ctx_omni->n_ctx_tts);
        }

        ctx_omni->t2w_config = omni::flow::T2WConfig::deployment_defaults(
            ctx_omni->version == omni::OmniVersion::O5 ? omni::flow::T2WVersion::O5
                                                       : omni::flow::T2WVersion::O45);
        if (ctx_omni->version == omni::OmniVersion::O5) {
            ctx_omni->tts_audio_bos_token_id = 248100;
            ctx_omni->tts_text_eos_token_id  = 248101;
        }
        print_with_timestamp("omni version: %s (%s)\n", omni::omni_version_name(ctx_omni->version),
                            version_request != omni::OmniVersion::Auto ? "forced" : "detected");

        // Per-session projector exec backend; weight tensors are borrowed from
        // tw->proj and shared across sessions.
        bool projector_ok = false;
        if (tw->proj.initialized) {
            const int expected_in_dim  = llama_model_n_embd(model);
            const int expected_tts_dim = llama_model_n_embd(tts_model);
            const int expected_emb_dim = tw->emb_text_weight
                ? (int) tw->emb_text_weight->ne[0]
                : expected_tts_dim;
            if (tw->proj.hparams.in_dim != expected_in_dim ||
                tw->proj.hparams.out_dim != expected_tts_dim ||
                tw->proj.hparams.out_dim != expected_emb_dim) {
                LOG_ERR("Projector: dimension mismatch: got (%d -> %d), expected (%d -> %d, emb_text=%d)\n",
                        tw->proj.hparams.in_dim, tw->proj.hparams.out_dim,
                        expected_in_dim, expected_tts_dim, expected_emb_dim);
            } else if (projector_init(ctx_omni->projector, &tw->proj, /*use_cuda=*/true)) {
                projector_ok = true;
            } else {
                print_with_timestamp("Projector: exec backend failed, will use fallback implementation\n");
            }
        } else {
            print_with_timestamp("Projector: weights not loaded, will use fallback implementation\n");
        }
        if (projector_ok) {
            print_with_timestamp("Projector: exec ctx from shared weights\n");
            omni_mem_mark("after tts_init+projector");
        } else if (!params->projector_model.empty()) {
            LOG_ERR("Projector: failed to load requested model '%s'\n", params->projector_model.c_str());
            omni_free(ctx_omni);
            return nullptr;
        }
    }

    const int llm_hidden = llama_n_embd(model);
    if (ctx_omni->t2w_config.version != (ctx_omni->version == omni::OmniVersion::O5 ? omni::flow::T2WVersion::O5
                                                                                     : omni::flow::T2WVersion::O45)) {
        ctx_omni->t2w_config = omni::flow::T2WConfig::deployment_defaults(
            ctx_omni->version == omni::OmniVersion::O5 ? omni::flow::T2WVersion::O5
                                                       : omni::flow::T2WVersion::O45);
        print_with_timestamp("omni version: %s (detected)\n", omni::omni_version_name(ctx_omni->version));
    }

    // FC is an O5 duplex-only capability and must be requested at init time.
    if (fc_mode && (!duplex_mode || ctx_omni->version != omni::OmniVersion::O5)) {
        LOG_ERR("omni_init: fc_mode requires duplex_mode=true and MiniCPM-o-5_5 "
                "(version=%s, duplex=%d)\n",
                omni::omni_version_name(ctx_omni->version), (int) duplex_mode);
        omni_free(ctx_omni);
        return nullptr;
    }

    ctx_omni->omni_emb.resize((64 + 10 + 1) * llm_hidden);
    ctx_omni->audio_emb.resize((10 + 1) * llm_hidden);
    print_with_timestamp("=== omni_init: loading APM model\n");
    omni_mem_mark("before apm");
    if (params->apm_model.empty()) {
        LOG_ERR("%s: error: apm_model path is empty\n", __func__);
        omni_free(ctx_omni);
        return NULL;
    }
    {
        // APM weights: borrow the shared tensors when the path matches the
        // shared set; otherwise (borrowed LLM, or a different per-user path)
        // load a private copy for this user.
        const bool apm_use_gpu = std::getenv("OMNI_APM_CPU") == nullptr;
        const audition_context_params apm_params{apm_use_gpu, GGML_LOG_LEVEL_INFO};
        audition_weights * apm_w = nullptr;
        bool own_apm_w = false;
        if (shared != nullptr && shared->apm != nullptr && shared->apm_path == params->apm_model) {
            apm_w = shared->apm.get();
        } else {
            apm_w = audition_weights_load(params->apm_model.c_str(), apm_params);
            own_apm_w = true;
            if (apm_w == nullptr) {
                LOG_ERR("%s: error: failed to load APM weights from %s\n", __func__, params->apm_model.c_str());
                omni_free(ctx_omni);
                return NULL;
            }
        }
        // Check the dims before creating the exec ctx: a mismatched encoder
        // would otherwise be sliced/copied by hidden_size later on.
        const int n_embd_apm = audition_weights_n_mmproj_embd(apm_w);
        if (n_embd_apm != llm_hidden) {
            LOG_ERR("%s: error: APM mmproj embd (%d) != LLM n_embd (%d); apm_model '%s' does not match the LLM gguf\n",
                    __func__, n_embd_apm, llm_hidden, params->apm_model.c_str());
            if (own_apm_w) {
                audition_weights_free(apm_w);
            }
            omni_free(ctx_omni);
            return NULL;
        }
        ctx_omni->ctx_audio = audition_init_from_weights(apm_w, apm_params, own_apm_w);
        if (ctx_omni->ctx_audio == nullptr) {
            LOG_ERR("%s: error: failed to init audition model from %s\n", __func__, params->apm_model.c_str());
            omni_free(ctx_omni);
            return NULL;
        }
        if (own_apm_w) {
            print_with_timestamp("APM: init from %s\n", params->apm_model.c_str());
        } else {
            print_with_timestamp("APM: exec ctx from shared weights (loaded once)\n");
        }
    }

    ctx_omni->n_past = 0;
    omni_mem_mark("after apm");
    
    if (media_type == 2) {
        LOG_INF("init vision....");
        const char * vision_path = ctx_omni->params->vpm_model.c_str();
        print_with_timestamp("=== omni_init: loading VPM from %s (before: rss check)\n", vision_path);
        std::fflush(stdout);
        omni_mem_mark("before VPM");
        const std::string & coreml_path = ctx_omni->params->vision_coreml_model_path;
        {
#if defined(__APPLE__) && TARGET_OS_IPHONE
            struct task_vm_info info;
            mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
            double footprint = 0, avail = (double) os_proc_available_memory();
            if (task_info(mach_task_self_, TASK_VM_INFO, (task_info_t) &info, &cnt) == KERN_SUCCESS) {
                footprint = (double) info.phys_footprint;
            }
            print_with_timestamp("=== before VPM: footprint=%.0fMiB available=%.0fMiB\n",
                                 footprint / 1048576.0, avail / 1048576.0);
            std::fflush(stdout);
#endif
        }
        // OMNI_VISION_CPU=1 keeps the ViT off Metal.
        const bool vision_use_gpu = std::getenv("OMNI_VISION_CPU") == nullptr;
        const vision_context_params vision_params{
            vision_use_gpu, GGML_LOG_LEVEL_INFO,
            coreml_path.empty() ? nullptr : coreml_path.c_str(),
            0 };
        vision_ctx * ctx_vision = nullptr;
        if (coreml_path.empty()) {
            // Borrow the shared VPM weights when the path matches the shared set;
            // otherwise load a private copy. A missing VPM does not block: image
            // frames are skipped and a warning is logged.
            vision_weights * vpm_w = nullptr;
            bool own_vpm_w = false;
            if (shared != nullptr && shared->vpm != nullptr && shared->vpm_path == params->vpm_model) {
                vpm_w = shared->vpm.get();
            } else {
                vpm_w = vision_weights_load(vision_path, vision_params);
                own_vpm_w = true;
            }
            if (vpm_w == nullptr) {
                LOG_WRN("%s: VPM weights unavailable from %s; vision disabled for this session\n",
                        __func__, vision_path);
            } else {
                const int n_embd_vpm = vision_weights_n_mmproj_embd(vpm_w);
                if (n_embd_vpm != llm_hidden) {
                    LOG_ERR("%s: error: VPM mmproj embd (%d) != LLM n_embd (%d); vpm_model '%s' does not match the LLM gguf\n",
                            __func__, n_embd_vpm, llm_hidden, params->vpm_model.c_str());
                    if (own_vpm_w) {
                        vision_weights_free(vpm_w);
                    }
                    omni_free(ctx_omni);
                    return NULL;
                }
                ctx_vision = vision_init_from_weights(vpm_w, vision_params, own_vpm_w);
            }
        } else {
            // CoreML encoder path: the encoder is a process-wide singleton, so
            // these sessions keep creating their own vision state.
            ctx_vision = vision_init(vision_path, vision_params);
        }
        print_with_timestamp("=== omni_init: VPM loaded ctx=%p\n", (void *) ctx_vision);
        std::fflush(stdout);
        omni_mem_mark("after VPM");
        ctx_omni->ctx_vision = ctx_vision;

        if (ctx_vision) {
            vision_preprocess_options vopts = vision_get_preprocess_options(ctx_vision);
            if (!ctx_omni->params->vpm_preprocess.empty()) {
                vopts.device = (ctx_omni->params->vpm_preprocess != "cpu");
            }
            vision_set_preprocess_options(ctx_vision, &vopts);
        }

        if (ctx_vision && vision_coreml_active(ctx_vision)) {
            LOG_INF("Vision CoreML encoder in use: %s\n",
                    ctx_omni->params->vision_coreml_model_path.c_str());
        } else if (ctx_vision && !ctx_omni->params->vision_coreml_model_path.empty()) {
            LOG_WRN("Vision CoreML encoder not used (%s); vision runs on ggml\n",
                    ctx_omni->params->vision_coreml_model_path.c_str());
        }

        // Set TRT engine path if available (for vision TRT acceleration)
        if (ctx_vision && !ctx_omni->params->vision_trt_engine_path.empty()) {
            vision_set_trt_vision_engine_path(ctx_vision,
                ctx_omni->params->vision_trt_engine_path.c_str());
            LOG_INF("Vision TRT engine path set to: %s\n",
                    ctx_omni->params->vision_trt_engine_path.c_str());
        }
    }
    
    ctx_omni->llm_thread_info = new LLMThreadInfo(1000);
    omni_mem_mark("after LLMThreadInfo");
    if (ctx_omni->use_tts) {
        LOG_INF("init tts....");
        ctx_omni->tts_thread_info = new TTSThreadInfo(1);
        ctx_omni->omni_output = new omni_output();
        ctx_omni->tts_bin_dir = tts_bin_dir;
        
        // Initialize T2W thread info
        LOG_INF("init t2w....");
        ctx_omni->t2w_thread_info = new T2WThreadInfo(25);  // Queue size of 10 chunks
        omni_mem_mark("after T2WThreadInfo");
        
        // Initialize C++ Token2Wav session
        // The Mac FC release must not fall back to an unrelated local voice.
        const char * require_cache = std::getenv("OMNI_O5_REQUIRE_PROMPT_CACHE");
        const bool strict_cache = ctx_omni->version == omni::OmniVersion::O5 &&
                                  require_cache && std::string(require_cache) == "1";
        // Try to load token2wav GGUF models from {model_dir}/token2wav-gguf/
        // Fallback to tools/omni/token2wav-gguf if not found
        ctx_omni->token2wav_initialized = false;
        
        if (ctx_omni->version == omni::OmniVersion::O5) { ctx_omni->use_python_token2wav = false; }
        bool skip_cpp_token2wav = ctx_omni->use_python_token2wav;
        
        // Check if token2wav model files exist
        std::string gguf_root_dir = tts_bin_dir;
        size_t last_slash = gguf_root_dir.find_last_of("/\\");
        if (last_slash != std::string::npos) {
            gguf_root_dir = gguf_root_dir.substr(0, last_slash);
        }
        ctx_omni->token2wav_model_dir = token2wav_dir.empty() ? gguf_root_dir + "/token2wav-gguf" : token2wav_dir;
        if (token2wav_steps > 0) ctx_omni->t2w_config.n_timesteps = token2wav_steps;
        
        std::string encoder_test = ctx_omni->token2wav_model_dir + "/encoder.gguf";
        {
            std::ifstream f(encoder_test);
            if (!f.good() && !strict_cache && token2wav_dir.empty()) {
                ctx_omni->token2wav_model_dir = "tools/omni/token2wav-gguf";
                print_with_timestamp("Token2Wav: trying fallback path %s\n", ctx_omni->token2wav_model_dir.c_str());
            } else if (f.good()) {
                print_with_timestamp("Token2Wav: found models in %s\n", ctx_omni->token2wav_model_dir.c_str());
            }
        }
        std::string encoder_gguf = ctx_omni->token2wav_model_dir + "/encoder.gguf";
        std::string flow_matching_gguf = ctx_omni->token2wav_model_dir + "/flow_matching.gguf";
        std::string flow_extra_gguf = ctx_omni->token2wav_model_dir + "/flow_extra.gguf";
        std::string vocoder_gguf = ctx_omni->token2wav_model_dir +
            (ctx_omni->version == omni::OmniVersion::O5 ? "/causal_hift.gguf" : "/hifigan2.gguf");
        std::string prompt_cache_gguf = ctx_omni->token2wav_model_dir + "/prompt_cache.gguf";
        
        // Check if all files exist
        bool all_files_exist = true;
        std::vector<std::string> gguf_files = {encoder_gguf, flow_matching_gguf, flow_extra_gguf, vocoder_gguf};
        if (strict_cache) { gguf_files.push_back(prompt_cache_gguf); }
        for (const auto& file : gguf_files) {
            std::ifstream f(file);
            if (!f.good()) {
                LOG_ERR("Token2Wav: missing or unreadable file: %s\n", file.c_str());
                all_files_exist = false;
                break;
            } else {
            }
        }
        
        if (all_files_exist && !skip_cpp_token2wav) {
            print_with_timestamp("Token2Wav: all model files found, initializing session...\n");

            std::string device_token2mel = token2wav_device;
            const char * voc_dev_env = getenv("OMNI_VOC_DEVICE");
            std::string device_vocoder;
            if (voc_dev_env) {
                device_vocoder = voc_dev_env;
                print_with_timestamp("Token2Wav: vocoder device overridden by OMNI_VOC_DEVICE=%s\n", voc_dev_env);
            } else {
                device_vocoder = token2wav_device;
                print_with_timestamp("Token2Wav: vocoder using %s\n", device_vocoder.c_str());
            }

            // Only non-strict deployments may rebuild from a local prompt bundle.
            std::string prompt_bundle_dir = "tools/omni/assets/default_ref_audio";
            bool use_prompt_bundle = false;
            {
                std::ifstream f1(prompt_bundle_dir + "/spk_f32.bin"),
                              f2(prompt_bundle_dir + "/prompt_tokens_i32.bin"),
                              f3(prompt_bundle_dir + "/prompt_mel_btc_f32.bin");
                use_prompt_bundle = f1.good() && f2.good() && f3.good();
            }

            std::string coreml_model_path;
            if (!ctx_omni->params->token2wav_coreml_model_path.empty()) {
                if (ctx_omni->params->token2wav_coreml_model_path == "auto") {
                    std::string auto_pkg = ctx_omni->token2wav_model_dir + "/coreml_minicpmo45_t2w_dit.mlpackage";
                    std::ifstream probe(auto_pkg + "/Manifest.json");
                    if (probe.good()) {
                        coreml_model_path = auto_pkg;
                    } else {
                        auto_pkg = ctx_omni->token2wav_model_dir + "/coreml_minicpmo45_t2w_dit_f16_chunk56_cache600.mlpackage";
                        std::ifstream probe2(auto_pkg + "/Manifest.json");
                        if (probe2.good()) {
                            coreml_model_path = auto_pkg;
                        } else {
                            print_with_timestamp("Token2Wav: CoreML auto mode, but no CoreML model found in %s\n",
                                                 ctx_omni->token2wav_model_dir.c_str());
                        }
                    }
                } else {
                    coreml_model_path = ctx_omni->params->token2wav_coreml_model_path;
                }
            }
            if (!coreml_model_path.empty()) {
                print_with_timestamp("Token2Wav: CoreML model = %s\n", coreml_model_path.c_str());
            }

            std::string trt_vocoder_engine = ctx_omni->params->token2wav_trt_vocoder_engine;
            if (trt_vocoder_engine.empty()) {
                if (const char * env = std::getenv("OMNI_TRT_VOCODER_ENGINE"); env && env[0]) {
                    trt_vocoder_engine = env;
                }
            }
#ifndef ENABLE_TRT_VOCODER
            if (!trt_vocoder_engine.empty()) {
                print_with_timestamp(
                        "Token2Wav: WARNING: TRT vocoder engine requested (%s) but this build has "
                        "ENABLE_TRT_VOCODER=OFF; falling back to the ggml vocoder\n",
                        trt_vocoder_engine.c_str());
                trt_vocoder_engine.clear();
            }
#endif
            if (!trt_vocoder_engine.empty()) {
                print_with_timestamp("Token2Wav: TRT vocoder engine = %s\n", trt_vocoder_engine.c_str());
            }

            const bool is_o5_t2w = ctx_omni->version == omni::OmniVersion::O5;
            const auto flow_t2w_version = is_o5_t2w ? omni::flow::T2WVersion::O5 : omni::flow::T2WVersion::O45;
            const bool shared_match =
                shared != nullptr && shared->t2w != nullptr &&
                shared->t2w->version == flow_t2w_version &&
                shared->t2w_encoder_path == encoder_gguf &&
                shared->t2w_vocoder_path == vocoder_gguf &&
                shared->t2w_device_token2mel == token2wav_device &&
                (!is_o5_t2w || shared->t2w->config.n_timesteps == ctx_omni->t2w_config.n_timesteps);

            if (is_o5_t2w && shared_match) {
                // O5: borrow the shared flow/encoder + causal HiFT weights and the
                // prompt template; only this session's runner, backend and stream
                // caches are created.
                auto session = std::make_unique<omni::flow::Token2WavSession>();
                if (session->init_from_weights_o5(shared->t2w)) {
                    ctx_omni->t2w_w = shared->t2w;
                    ctx_omni->token2wav_session = std::move(session);
                    ctx_omni->token2wav_initialized = true;
                    ctx_omni->token2wav_buffer.clear();  // O5 has no 3 silence prefix tokens
                    ctx_omni->token2wav_wav_idx = 0;
                    print_with_timestamp("Token2Wav: initialized from shared O5 weights (loaded once)\n");
                } else {
                    // Weights match but this session's caches/compute failed (likely
                    // memory); loading another copy would only use more memory.
                    print_with_timestamp("Token2Wav: session init from shared O5 weights failed\n");
                }
            } else if (is_o5_t2w) {
                // O5 fallback when the shared set is unavailable or does not match.
                print_with_timestamp("Token2Wav: using prompt_cache from %s (steps=%d, strict=%d)\n",
                                     prompt_cache_gguf.c_str(), ctx_omni->t2w_config.n_timesteps, (int) strict_cache);
                ctx_omni->token2wav_session = std::make_unique<omni::flow::Token2WavSession>();
                bool init_ok = ctx_omni->token2wav_session->init_from_prompt_cache_gguf(
                        encoder_gguf, flow_matching_gguf, flow_extra_gguf, prompt_cache_gguf,
                        vocoder_gguf, device_token2mel, device_vocoder, ctx_omni->t2w_config, coreml_model_path,
                        trt_vocoder_engine);
                if (!init_ok && use_prompt_bundle && !strict_cache && token2wav_dir.empty()) {
                    print_with_timestamp("Token2Wav: prompt_cache failed, fallback to prompt_bundle from %s\n", prompt_bundle_dir.c_str());
                    init_ok = ctx_omni->token2wav_session->init_from_prompt_bundle(
                            encoder_gguf, flow_matching_gguf, flow_extra_gguf, prompt_bundle_dir,
                            vocoder_gguf, device_token2mel, device_vocoder, ctx_omni->t2w_config,
                            coreml_model_path, trt_vocoder_engine);
                }
                const bool allow_cpu_retry =
                    (device_token2mel == "cpu" || omni_t2w_device_allows_cpu_fallback(device_token2mel)) &&
                    (device_vocoder   == "cpu" || omni_t2w_device_allows_cpu_fallback(device_vocoder)) &&
                    (device_token2mel != "cpu" || device_vocoder != "cpu");
                if (!init_ok && allow_cpu_retry) {
                    LOG_WRN("Token2Wav: initialization failed; retrying on CPU with cache=%s, steps=%d\n",
                            prompt_cache_gguf.c_str(), ctx_omni->t2w_config.n_timesteps);
                    ctx_omni->token2wav_session.reset();
                    ctx_omni->token2wav_session = std::make_unique<omni::flow::Token2WavSession>();
                    init_ok = ctx_omni->token2wav_session->init_from_prompt_cache_gguf(
                            encoder_gguf, flow_matching_gguf, flow_extra_gguf, prompt_cache_gguf,
                            vocoder_gguf, "cpu", "cpu", ctx_omni->t2w_config);
                    if (!init_ok && use_prompt_bundle && !strict_cache && token2wav_dir.empty()) {
                        init_ok = ctx_omni->token2wav_session->init_from_prompt_bundle(
                                encoder_gguf, flow_matching_gguf, flow_extra_gguf, prompt_bundle_dir,
                                vocoder_gguf, "cpu", "cpu", ctx_omni->t2w_config);
                    }
                }
                if (init_ok) {
                    ctx_omni->token2wav_initialized = true;
                    ctx_omni->token2wav_buffer.clear();
                    ctx_omni->token2wav_wav_idx = 0;
                    print_with_timestamp("Token2Wav: initialized successfully\n");
                } else {
                    ctx_omni->token2wav_session.reset();
                    print_with_timestamp("Token2Wav: initialization failed\n");
                }
            } else {
                // o4.5: borrow the shared T2W weights when paths/device match;
                // otherwise load a private set. Device fallback is handled inside
                // t2w_weights_load; a failure degrades to no T2W for this session.
                std::shared_ptr<omni::flow::t2w_weights> tw;
                if (shared_match) {
                    tw = shared->t2w;
                    print_with_timestamp("Token2Wav: weights from shared set (loaded once)\n");
                } else {
                    tw = omni::flow::t2w_weights_load(encoder_gguf, flow_matching_gguf, flow_extra_gguf, vocoder_gguf,
                                                      token2wav_device, /*device_vocoder=*/"", prompt_cache_gguf);
                    if (tw != nullptr) {
                        print_with_timestamp("Token2Wav: weights loaded for this session\n");
                    }
                }
                if (tw != nullptr) {
                    ctx_omni->t2w_w = tw;
                    ctx_omni->token2wav_session = std::make_unique<omni::flow::Token2WavSession>();
                    const bool init_ok = ctx_omni->token2wav_session->init_from_weights(
                            tw, prompt_bundle_dir, use_prompt_bundle && !strict_cache, coreml_model_path);
                    if (init_ok) {
                        ctx_omni->token2wav_initialized = true;
                        // Python seeds the buffer with 3 silence tokens (4218).
                        ctx_omni->token2wav_buffer.clear();
                        ctx_omni->token2wav_buffer = {4218, 4218, 4218};
                        ctx_omni->token2wav_wav_idx = 0;
                        print_with_timestamp("Token2Wav: initialized successfully\n");
                    } else {
                        ctx_omni->token2wav_session.reset();
                        ctx_omni->t2w_w.reset();
                        print_with_timestamp("Token2Wav: warning: session init failed, T2W disabled for this session\n");
                    }
                } else {
                    print_with_timestamp("Token2Wav: warning: weights unavailable, T2W disabled for this session\n");
                }
            }
        } else {
            print_with_timestamp("Token2Wav: model files not found in %s\n", ctx_omni->token2wav_model_dir.c_str());
        }
        
        
        std::string t2w_script_dir = tts_bin_dir;  // /xxx/tools/omni/convert/gguf/token2wav-gguf
        size_t convert_pos = t2w_script_dir.find("/convert/gguf/tts");
        if (convert_pos != std::string::npos) {
            t2w_script_dir = t2w_script_dir.substr(0, convert_pos) + "/pyt2w";
        } else if ((convert_pos = t2w_script_dir.find("/convert/gguf")) != std::string::npos) {
            t2w_script_dir = t2w_script_dir.substr(0, convert_pos) + "/pyt2w";
        } else {
            t2w_script_dir = "./tools/omni/pyt2w";
        }
        ctx_omni->python_t2w_script_dir = t2w_script_dir;
        
        ctx_omni->python_t2w_model_dir = t2w_script_dir + "/token2wav";
        
        std::string ref_audio_path = "tools/omni/assets/default_ref_audio/default_ref_audio.wav";
        
        print_with_timestamp("Python T2W: script_dir=%s, model_dir=%s\n", 
                             ctx_omni->python_t2w_script_dir.c_str(),
                             ctx_omni->python_t2w_model_dir.c_str());
        
        if (ctx_omni->use_python_token2wav) {
            print_with_timestamp("Python T2W: Using Python Token2Wav\n");
            
            // 
            // 
            const char* env_python_t2w_gpu = getenv("PYTHON_T2W_GPU");
            if (env_python_t2w_gpu && strlen(env_python_t2w_gpu) > 0) {
                ctx_omni->python_t2w_dedicated_gpu = env_python_t2w_gpu;
            }
            
            ctx_omni->python_t2w_gpu_id = "";
            
            if (!ctx_omni->python_t2w_dedicated_gpu.empty()) {
                ctx_omni->python_t2w_gpu_id = ctx_omni->python_t2w_dedicated_gpu;
                print_with_timestamp("Python T2W: using dedicated GPU %s (C++ and Python separate)\n", ctx_omni->python_t2w_gpu_id.c_str());
            } else {
                const char* env_cuda_visible = getenv("CUDA_VISIBLE_DEVICES");
                if (env_cuda_visible && strlen(env_cuda_visible) > 0) {
                    print_with_timestamp("Python T2W: inheriting CUDA_VISIBLE_DEVICES=%s\n", env_cuda_visible);
                } else if (token2wav_device.find("gpu") != std::string::npos) {
                    size_t colon_pos = token2wav_device.find(':');
                    if (colon_pos != std::string::npos) {
                        ctx_omni->python_t2w_gpu_id = token2wav_device.substr(colon_pos + 1);
                    } else {
                        ctx_omni->python_t2w_gpu_id = "0";
                    }
                    print_with_timestamp("Python T2W: setting CUDA_VISIBLE_DEVICES=%s\n", ctx_omni->python_t2w_gpu_id.c_str());
                } else {
                    print_with_timestamp("Python T2W: CPU mode\n");
                }
            }
            
            if (start_python_t2w_service(ctx_omni)) {
                if (init_python_t2w_model(ctx_omni, token2wav_device)) {
                    if (set_python_t2w_ref_audio(ctx_omni, ref_audio_path)) {
                        print_with_timestamp("Python T2W: init ok\n");
                    } else {
                        print_with_timestamp("Python T2W: set_ref_audio failed\n");
                        ctx_omni->use_python_token2wav = false;
                    }
                } else {
                    print_with_timestamp("Python T2W: init model failed\n");
                    ctx_omni->use_python_token2wav = false;
                }
            } else {
                print_with_timestamp("Python T2W: service start failed\n");
                ctx_omni->use_python_token2wav = false;
            }
            
            if (!ctx_omni->use_python_token2wav) {
                print_with_timestamp("Python T2W: falling back to C++ implementation\n");
            }
        } else {
            print_with_timestamp("Token2Wav: using C++ implementation\n");
            omni_mem_mark("before token2wav");
        }
    }
    if (use_tts && ctx_omni->version == omni::OmniVersion::O5 &&
        !ctx_omni->token2wav_initialized) {
        LOG_ERR("O5 T2W requires compatible causal weights and prompt assets; initialization failed\n");
        omni_free(ctx_omni);
        return nullptr;
    }
    ctx_omni->async = true;
    
    
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    if (vocab) {
        auto find_token = [&](const char * token_str) -> llama_token {
            llama_token tokens[4];
            int n_tokens = llama_tokenize(vocab, token_str, strlen(token_str), tokens, 4, false, true);
            if (n_tokens == 1) {
                return tokens[0];
            }
            int n_vocab = llama_vocab_n_tokens(vocab);
            for (int i = 0; i < n_vocab; i++) {
                char buf[128];
                int len = llama_token_to_piece(vocab, i, buf, sizeof(buf), 0, true);  // special=true
                if (len > 0 && len < (int)sizeof(buf)) {
                    buf[len] = '\0';
                    if (strcmp(buf, token_str) == 0) {
                        return i;
                    }
                }
            }
            return -1;
        };
        
        ctx_omni->special_token_speak = find_token("<|speak|>");
        ctx_omni->special_token_listen = find_token("<|listen|>");
        ctx_omni->special_token_chunk_eos = find_token("<|chunk_eos|>");
        ctx_omni->special_token_chunk_tts_eos = find_token("<|chunk_tts_eos|>");
        ctx_omni->special_token_turn_eos = find_token("<|turn_eos|>");
        ctx_omni->special_token_tts_eos = find_token("<|tts_eos|>");
        ctx_omni->special_token_eos = llama_vocab_eos(vocab);
        
        llama_token tts_bos = find_token("<|tts_bos|>");
        if (tts_bos >= 0) {
            ctx_omni->tts_bos_token_id = tts_bos;
        }
        ctx_omni->special_token_unit_end = find_token("</unit>");
        
        // Python: self.forbidden_token_ids = [self.tts_pad_id] + list(bad_token_ids)
        ctx_omni->special_token_tts_pad = find_token("<|tts_pad|>");

        ctx_omni->special_token_user_video_slot_start = find_token("<user_video_slot>");
        ctx_omni->special_token_user_video_slot_end   = find_token("</user_video_slot>");
        ctx_omni->special_token_user_audio_slot_start = find_token("<user_audio_slot>");
        ctx_omni->special_token_user_audio_slot_end   = find_token("</user_audio_slot>");
        ctx_omni->special_token_ai_spoken_slot_start  = find_token("<ai_spoken_slot>");
        ctx_omni->special_token_ai_spoken_slot_end    = find_token("</ai_spoken_slot>");
        ctx_omni->input_event_start = find_token("<input_event_slot>");
        ctx_omni->input_event_end   = find_token("</input_event_slot>");
        ctx_omni->standalone_start  = find_token("<standalone_event>");
        ctx_omni->standalone_end    = find_token("</standalone_event>");
        const bool slot_tokens_present =
            ctx_omni->special_token_user_video_slot_start >= 0 && ctx_omni->special_token_user_video_slot_end >= 0 &&
            ctx_omni->special_token_user_audio_slot_start >= 0 && ctx_omni->special_token_user_audio_slot_end >= 0 &&
            ctx_omni->special_token_ai_spoken_slot_start >= 0 && ctx_omni->special_token_ai_spoken_slot_end >= 0;
        ctx_omni->duplex_slot_protocol = slot_tokens_present;
        if (const char * v = std::getenv("OMNI_DUPLEX_SLOT_PROTOCOL")) {
            if (*v == '0') {
                ctx_omni->duplex_slot_protocol = false;
            } else if (*v == '1' && !slot_tokens_present) {
                LOG_WRN("OMNI_DUPLEX_SLOT_PROTOCOL=1 ignored: the LLM vocabulary has no slot boundary tokens\n");
            }
        }
        // Python StreamDecoder.DUPLEX_CONTROL_TOKENS: kept out of the repetition
        // history under ls_fix. Tokens the vocabulary lacks drop out.
        ctx_omni->duplex_control_tokens.clear();
        for (const char * text : {"<|listen|>", "<|speak|>", "<|tts_bos|>", "<|tts_eos|>", "<|tts_pad|>",
                                  "<|chunk_eos|>", "<|chunk_tts_eos|>", "<|turn_eos|>", "<|interrupt|>",
                                  "<|draft|>", "<|spk_bos|>", "<unit>", "</unit>",
                                  "<user_video_slot>", "</user_video_slot>", "<user_audio_slot>",
                                  "</user_audio_slot>", "<ai_spoken_slot>", "</ai_spoken_slot>"}) {
            llama_token tok[4];
            if (llama_tokenize(vocab, text, strlen(text), tok, 4, false, true) == 1 &&
                (llama_vocab_get_attr(vocab, tok[0]) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED))) {
                ctx_omni->duplex_control_tokens.push_back(tok[0]);
            }
        }
        if (duplex_mode) {
            print_with_timestamp("duplex slot protocol: %s (audio_slot=%d/%d video_slot=%d/%d ai_spoken_slot=%d/%d)\n",
                                 ctx_omni->duplex_slot_protocol ? "on" : "off",
                                 ctx_omni->special_token_user_audio_slot_start, ctx_omni->special_token_user_audio_slot_end,
                                 ctx_omni->special_token_user_video_slot_start, ctx_omni->special_token_user_video_slot_end,
                                 ctx_omni->special_token_ai_spoken_slot_start, ctx_omni->special_token_ai_spoken_slot_end);
        }

        // O5 FC: resolve the complete protocol token table at init so the hot
        // path only compares cached ids (O5_support_design §3).
        if (fc_mode) {
            if (!ctx_omni->duplex_slot_protocol) {
                LOG_ERR("omni_init: fc_mode requires the O5 duplex slot protocol, but the "
                        "vocabulary is missing slot boundary tokens\n");
                omni_free(ctx_omni);
                return nullptr;
            }
            omni::fc::TokenIdTable ids = omni::fc::empty_token_ids();
            std::vector<omni::fc::Sym> missing;
            if (!omni::fc::resolve_token_ids(
                    [&](const char * text) { return find_token(text); }, ids, missing)) {
                std::string names;
                for (omni::fc::Sym sym : missing) {
                    if (!names.empty()) names += ", ";
                    names += omni::fc::symbol_name(sym);
                }
                LOG_ERR("omni_init: fc_mode requested, but the LLM vocabulary is missing "
                        "O5 FC protocol tokens: %s\n", names.c_str());
                omni_free(ctx_omni);
                return nullptr;
            }
            ctx_omni->fc_token_ids = ids;
            ctx_omni->fc_control_ids.clear();
            const int n_vocab = llama_vocab_n_tokens(vocab);
            for (int i = 0; i < n_vocab; i++) {
                const llama_token_attr attr = llama_vocab_get_attr(vocab, i);
                if ((attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN |
                             LLAMA_TOKEN_ATTR_UNUSED)) == 0) {
                    continue;
                }
                if (omni::fc::is_token(omni::fc::symbol_of(ids, i))) {
                    continue;  // protocol token: handled by mask_spec
                }
                ctx_omni->fc_control_ids.push_back(i);
            }
            ctx_omni->fc_mode = true;
            ctx_omni->sliding_window_config.mode = "off";
            fc_reset_session_state(ctx_omni);
            print_with_timestamp("O5 FC: protocol tokens resolved (%d tokens, %zu control ids)\n",
                                 omni::fc::kTokenCount, ctx_omni->fc_control_ids.size());
        }
    }
        
    omni_warmup_vision(ctx_omni);

    print_with_timestamp("=== omni_init success: ctx_llama = %p\n", (void*)ctx_omni->ctx_llama);
    return ctx_omni;
}

//
// Vision encoder warmup — pre-load models (CoreML/ANE, TRT) to avoid first-inference latency
//
void omni_warmup_vision(struct omni_context * ctx_omni) {
    if (!ctx_omni) return;

    LOG_INF("%s: starting vision encoder warmup...\n", __func__);

    // 1. CoreML / ANE warmup
#if defined(__APPLE__)
    if (ctx_omni->ctx_vision) {
        vision_coreml_warmup(ctx_omni->ctx_vision);
    }
#endif

    // 2. TRT warmup
#if defined(ENABLE_TRT_VISION)
    if (ctx_omni->ctx_vision) {
        vision_trt_warmup(ctx_omni->ctx_vision);
    }
#endif

    LOG_INF("%s: vision encoder warmup finished\n", __func__);
}

bool omni_tts_queues_empty(struct omni_context * ctx_omni) {
    bool tts_empty = true, t2w_empty = true;
    if (ctx_omni->tts_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
        tts_empty = ctx_omni->tts_thread_info->queue.empty() && !ctx_omni->tts_thread_info->processing.load();
    }
    if (ctx_omni->t2w_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
        t2w_empty = ctx_omni->t2w_thread_info->queue.empty() && !ctx_omni->t2w_thread_info->processing.load();
    }
    return tts_empty && t2w_empty;
}

void omni_stop_threads(struct omni_context * ctx_omni) {
    ctx_omni->llm_thread_running = false;
    ctx_omni->tts_thread_running = false;
    ctx_omni->t2w_thread_running = false;

    if (ctx_omni->llm_thread_info) {
        { std::lock_guard<std::mutex> lock(ctx_omni->llm_thread_info->mtx); }
        ctx_omni->llm_thread_info->cv.notify_all();
    }
    if (ctx_omni->tts_thread_info) {
        { std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx); }
        ctx_omni->tts_thread_info->cv.notify_all();
    }
    if (ctx_omni->t2w_thread_info) {
        { std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx); }
        ctx_omni->t2w_thread_info->cv.notify_all();
    }

    if (ctx_omni->duplex != nullptr) {
        ctx_omni->duplex->running.store(false);
        { std::lock_guard<std::mutex> lock(ctx_omni->duplex->encoder_mtx); }
        ctx_omni->duplex->encoder_cv.notify_all();
        { std::lock_guard<std::mutex> lock(ctx_omni->duplex->llm_mtx); }
        ctx_omni->duplex->llm_cv.notify_all();
        ctx_omni->duplex->decode_done_cv.notify_all();
    }

    print_with_timestamp("omni_stop_threads: stop signals sent\n");
}

// Reset a context between backend-protocol sessions: end any duplex session,
// stop+join the LLM/TTS/token2wav worker threads and drain their queues, while
// keeping the loaded model alive so the next session can reuse this context.
void omni_prepare_for_reuse(struct omni_context * ctx_omni) {
    if (ctx_omni == nullptr) {
        return;
    }

    if (ctx_omni->duplex_session) {
        omni_duplex_session_end(ctx_omni);
    }
    duplex_stop_threads(ctx_omni);

    ctx_omni->llm_thread_running = false;
    if (ctx_omni->llm_thread_info) {
        { std::lock_guard<std::mutex> lock(ctx_omni->llm_thread_info->mtx); }
        ctx_omni->llm_thread_info->cv.notify_all();
    }
    if (ctx_omni->llm_thread.joinable()) {
        ctx_omni->llm_thread.join();
    }

    ctx_omni->tts_thread_running = false;
    if (ctx_omni->tts_thread_info) {
        { std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx); }
        ctx_omni->tts_thread_info->cv.notify_all();
    }
    if (ctx_omni->tts_thread.joinable()) {
        ctx_omni->tts_thread.join();
    }

    ctx_omni->t2w_thread_running = false;
    if (ctx_omni->t2w_thread_info) {
        { std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx); }
        ctx_omni->t2w_thread_info->cv.notify_all();
    }
    if (ctx_omni->t2w_thread.joinable()) {
        ctx_omni->t2w_thread.join();
    }

    if (ctx_omni->llm_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->llm_thread_info->mtx);
        while (!ctx_omni->llm_thread_info->queue.empty()) {
            delete ctx_omni->llm_thread_info->queue.front();
            ctx_omni->llm_thread_info->queue.pop();
        }
    }
    if (ctx_omni->tts_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
        while (!ctx_omni->tts_thread_info->queue.empty()) {
            delete ctx_omni->tts_thread_info->queue.front();
            ctx_omni->tts_thread_info->queue.pop();
        }
    }
    if (ctx_omni->t2w_thread_info) {
        std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
        while (!ctx_omni->t2w_thread_info->queue.empty()) {
            delete ctx_omni->t2w_thread_info->queue.front();
            ctx_omni->t2w_thread_info->queue.pop();
        }
    }

    // Per-session callbacks capture the WS handler / transport state; they must
    // not survive into the next session on a reused context.
    ctx_omni->audio_output_cb = nullptr;
    ctx_omni->unit_timing_cb = nullptr;
    ctx_omni->fc_event_cb = nullptr;
    ctx_omni->llm_fail_reason.store(nullptr);
    ctx_omni->audio_failed.store(false);
    ctx_omni->session_stop_event.store(false);
    ctx_omni->force_listen_next.store(false);
    ctx_omni->o5_window_overrides = O5WindowOverrides{};
    ctx_omni->strategy_hd = false;
    ctx_omni->strategy_hd_max_slice_nums = 4;
    {
        std::lock_guard<std::mutex> lock(ctx_omni->hd_mtx);
        ctx_omni->hd_frames_submitted = 0;
        ctx_omni->hd_units_decoded = 0;
        ctx_omni->hd_next_slices = 1;
    }
    omni_fc_reset_session(ctx_omni);

    print_with_timestamp("omni_prepare_for_reuse: inference threads stopped and queues cleared\n");
}

void omni_free(struct omni_context * ctx_omni) {

    if (ctx_omni->duplex_session) {
        omni_duplex_session_end(ctx_omni);
    }

    duplex_stop_threads(ctx_omni);

    ctx_omni->llm_thread_running = false; // Signal the thread to stop
    if (ctx_omni->llm_thread_info) {
        { std::lock_guard<std::mutex> lock(ctx_omni->llm_thread_info->mtx); }
        ctx_omni->llm_thread_info->cv.notify_all(); // Wake up the thread if it's waiting
    }
    if (ctx_omni->llm_thread.joinable()) {
        ctx_omni->llm_thread.join(); // Wait for the thread to finish
    }
 
    if (ctx_omni->use_tts) {
        ctx_omni->tts_thread_running = false; // Signal the thread to stop
        if (ctx_omni->tts_thread_info) {
            { std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx); }
            ctx_omni->tts_thread_info->cv.notify_all(); // Wake up the thread if it's waiting
        }
        if (ctx_omni->tts_thread.joinable()) {
            ctx_omni->tts_thread.join(); // Wait for the thread to finish
        }
        
        // Stop T2W thread
        ctx_omni->t2w_thread_running = false; // Signal the thread to stop
        if (ctx_omni->t2w_thread_info) {
            { std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx); }
            ctx_omni->t2w_thread_info->cv.notify_all(); // Wake up the thread if it's waiting
        }
        if (ctx_omni->t2w_thread.joinable()) {
            ctx_omni->t2w_thread.join(); // Wait for the thread to finish
        }
    }
    
    vision_free(ctx_omni->ctx_vision);
    audition_free(ctx_omni->ctx_audio);
    
    if (ctx_omni->use_tts) {
        llama_free(ctx_omni->ctx_tts_llama);
        common_sampler_free(ctx_omni->ctx_tts_sampler);

        // Release in dependency order: condition graph (borrows projector exec
        // backend and shared emb_text) before the projector exec backend, then
        // drop the shared/private TTS weights reference.
        if (ctx_omni->tts_condition_graph.initialized) {
            tts_condition_graph_free(ctx_omni);
        }

        // Free C++ Token2Wav session, then drop the weights reference
        if (ctx_omni->token2wav_session) {
            ctx_omni->token2wav_session.reset();
            ctx_omni->token2wav_initialized = false;
            LOG_INF("Token2Wav (C++): session released\n");
        }
        ctx_omni->t2w_w.reset();

        if (ctx_omni->python_t2w_initialized) {
            stop_python_t2w_service(ctx_omni);
        }

        // Free per-session projector exec backend
        if (ctx_omni->projector.initialized) {
            projector_free(ctx_omni->projector);
        }
    }
    // TTS weights are ref-counted: the last reference releases them. model_tts
    // is a non-owning alias and must not be freed separately.
    ctx_omni->tts_w.reset();
    ctx_omni->model_tts = nullptr;
    
    // LLM context: released only when this context created it (internal load or
    // shared load); a borrowed context belongs to the caller.
    if (ctx_omni->owns_ctx_llama) {
        llama_free(ctx_omni->ctx_llama);
    }
    // LLM weights are held through shared_models: drop the reference here (the
    // last reference frees the weights). The borrowed path has none.
    ctx_omni->shared_models.reset();
    common_sampler_free(ctx_omni->ctx_sampler);
    // delete ctx_omni->ctx_tts;
    delete ctx_omni->llm_thread_info;
    delete ctx_omni->audio_input_manager;
    
    if (ctx_omni->use_tts) {
        delete ctx_omni->tts_thread_info;
        delete ctx_omni->t2w_thread_info;
        
        if (ctx_omni->omni_output) {
            for (auto &buffer : ctx_omni->omni_output->output) {
                delete buffer;
            }
            ctx_omni->omni_output->output.clear(); // Clear the vector
            delete ctx_omni->omni_output;
        }
    }

    // NOTE: do NOT call llama_backend_free() here — the backend/model is shared
    // and owned by the server; freeing it would break the still-running process.
    delete ctx_omni;
}

void omni_set_language(struct omni_context * ctx_omni, const std::string & lang) {
    if (ctx_omni == nullptr) {
        print_with_timestamp("omni_set_language: ctx_omni is null\n");
        return;
    }
    
    ctx_omni->language = lang;
    print_with_timestamp("omni_set_language: setting language to '%s'\n", lang.c_str());
    
    if (ctx_omni->duplex_mode) {
        ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>";
        ctx_omni->audio_assistant_prompt = "<|audio_end|><|im_end|>\n";
        ctx_omni->omni_voice_clone_prompt = "<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>";
        ctx_omni->omni_assistant_prompt = "<|audio_end|><|im_end|>\n";
    } else {
        if (lang == "en") {
            ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\nClone the voice in the provided audio prompt.\n<|audio_start|>";
            ctx_omni->audio_assistant_prompt = "<|audio_end|>Please assist users while maintaining this voice style. Please answer the user's questions seriously and in a high quality. Please chat with the user in a highly human-like and oral style. You are a helpful assistant developed by ModelBest: MiniCPM-Omni.<|im_end|>\n<|im_start|>user\n";
            
            ctx_omni->omni_voice_clone_prompt = "<|im_start|>system\nClone the voice in the provided audio prompt.\n<|audio_start|>";
            ctx_omni->omni_assistant_prompt = "<|audio_end|>Please assist users while maintaining this voice style. Please answer the user's questions seriously and in a high quality. Please chat with the user in a highly human-like and oral style.<|im_end|>\n<|im_start|>user\n";
        } else {
            ctx_omni->audio_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
            ctx_omni->audio_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。<|im_end|>\n<|im_start|>user\n";
            
            ctx_omni->omni_voice_clone_prompt = "<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>";
            ctx_omni->omni_assistant_prompt = "<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。<|im_end|>\n<|im_start|>user\n";
        }
    }
    
    ctx_omni->system_prompt_initialized = false;
    
    print_with_timestamp("omni_set_language: prompts updated for language '%s', system_prompt_initialized reset to false\n", lang.c_str());
}

static void process_audio(struct omni_context * ctx_omni, struct omni_embed * embeds, common_params * params, bool save_spk_emb=false) {
    LOG_INF("%s: audio token past: %d\n", __func__, ctx_omni->n_past);
    omni_eval_embed(ctx_omni->ctx_llama, embeds, params->n_batch, &ctx_omni->n_past);
    LOG_INF("%s: audio token past after eval: %d\n", __func__, ctx_omni->n_past);
}

void eval_prefix(struct omni_context* ctx_omni, common_params* params){
    std::string prefix = "<|im_start|>user\n";
    std::cout << "prefix : " << prefix << std::endl;
    eval_string(ctx_omni, params, prefix.c_str(), params->n_batch, &ctx_omni->n_past, false);
}

void eval_prefix_with_hidden(struct omni_context* ctx_omni, common_params* params, float *& hidden_states){
    std::string prefix = "<|im_start|>user\n";
    std::cout << "prefix : " << prefix << std::endl;
    eval_string_with_hidden(ctx_omni, params, prefix.c_str(), params->n_batch, &ctx_omni->n_past, false, hidden_states);
}

/**
 * 
 * 
 */
void llm_thread_func(omni_context* ctx_omni, common_params* params){
    print_with_timestamp("LLM thread started\n");
    const int hidden_size = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
    
    while(ctx_omni->llm_thread_running){
        std::unique_lock<std::mutex> lock(ctx_omni->llm_thread_info->mtx);
        auto& queue = ctx_omni->llm_thread_info->queue;

        
        ctx_omni->llm_thread_info->cv.wait(lock, [&] { 
            return !queue.empty() || ctx_omni->need_speek || !ctx_omni->llm_thread_running; 
        });
        
        if (!ctx_omni->llm_thread_running) {
            break;
        }

        if (!queue.empty()){
            print_with_timestamp("LLM thread: start prefill, n_past=%d, n_keep=%d, n_ctx=%d\n",
                                 ctx_omni->n_past, ctx_omni->n_keep, params->n_ctx);
            
            print_with_timestamp("LLM thread: prefill continuing, n_past=%d (no KV cache clear)\n", ctx_omni->n_past);

            std::vector<omni_embeds*> llm_embeds;
            llm_embeds.clear();
            while (!queue.empty()) {
                llm_embeds.push_back(queue.front());
                queue.pop();
            }
            
            lock.unlock();
            
            print_with_timestamp("Batch processing %zu llm prefill\n", llm_embeds.size());
            if (llm_embeds.size() > 1)
            
            ctx_omni->llm_thread_info->cv.notify_all();


            for (int il = 0; il < (int)llm_embeds.size(); ++il) {
                auto embeds = llm_embeds[il];
                
                if (ctx_omni->sliding_window_config.mode != "off") {
                    sliding_window_register_unit_start(ctx_omni);
                }
                
                if (embeds->vision_embed.size() > 0){
                    int n_chunks = (int)embeds->vision_embed.size();
                    int tokens_per_chunk = (int)embeds->vision_embed[0].size() / hidden_size;
                    int n_audio_tokens = embeds->audio_embed.size() / hidden_size;
                    bool has_audio = (n_audio_tokens > 0);
                    bool has_slices = (n_chunks > 1);
                    
                    if (ctx_omni->duplex_mode) {
                        eval_string(ctx_omni, params, "<unit><image>", params->n_batch, &ctx_omni->n_past, false);
                    } else {
                        eval_string(ctx_omni, params, "<image>", params->n_batch, &ctx_omni->n_past, false);
                    }
                    
                    prefill_with_emb(ctx_omni, params, embeds->vision_embed[0].data(), tokens_per_chunk, 
                                    params->n_batch, &ctx_omni->n_past);
                    eval_string(ctx_omni, params, "</image>", params->n_batch, &ctx_omni->n_past, false);
                    
                    if (has_slices) {
                        for (int i = 1; i < n_chunks; i++) {
                            // O5 grids can give slices a different token count than the overview
                            // (e.g. 960x540 -> 66,64,64). Derive the count from each chunk's own
                            // buffer; reusing chunk 0's count reads past smaller slice buffers.
                            const int slice_tokens = (int)embeds->vision_embed[i].size() / hidden_size;
                            eval_string(ctx_omni, params, "<slice>", params->n_batch, &ctx_omni->n_past, false);
                            prefill_with_emb(ctx_omni, params, embeds->vision_embed[i].data(), slice_tokens,
                                            params->n_batch, &ctx_omni->n_past);
                            eval_string(ctx_omni, params, "</slice>", params->n_batch, &ctx_omni->n_past, false);
                        }
                        eval_string(ctx_omni, params, "\n", params->n_batch, &ctx_omni->n_past, false);
                    }
                    
                    {
                        std::string chunk_toks;
                        for (int i = 0; i < n_chunks; i++) {
                            if (i > 0) chunk_toks += ",";
                            chunk_toks += std::to_string((int)embeds->vision_embed[i].size() / hidden_size);
                        }
                        print_with_timestamp("Omni mode: %d vision chunks (%s tokens), %d audio tokens, has_slices=%d\n",
                                            n_chunks, chunk_toks.c_str(), n_audio_tokens, has_slices);
                    }
                    
                    if (has_audio) {
                        if (!ctx_omni->duplex_mode) {
                            eval_string(ctx_omni, params, "<|audio_start|>", params->n_batch, &ctx_omni->n_past, false);
                        }
                        prefill_with_emb(ctx_omni, params, embeds->audio_embed.data(), n_audio_tokens,
                                        params->n_batch, &ctx_omni->n_past);
                        if (!ctx_omni->duplex_mode) {
                            eval_string(ctx_omni, params, "<|audio_end|>", params->n_batch, &ctx_omni->n_past, false);
                        }
                    }
                }
                else if (!embeds->audio_embed.empty()) {
                    int n_audio_tokens = embeds->audio_embed.size() / hidden_size;
                    print_with_timestamp("User audio: %d audio tokens\n", n_audio_tokens);
                    
                    if (ctx_omni->duplex_mode) {
                        eval_string(ctx_omni, params, "<unit>", params->n_batch, &ctx_omni->n_past, false);
                    } else {
                        eval_string(ctx_omni, params, "<|audio_start|>", params->n_batch, &ctx_omni->n_past, false);
                    }
                    
                    prefill_with_emb(ctx_omni, params, embeds->audio_embed.data(), n_audio_tokens,
                                    params->n_batch, &ctx_omni->n_past);
                    
                    if (!ctx_omni->duplex_mode) {
                        eval_string(ctx_omni, params, "<|audio_end|>", params->n_batch, &ctx_omni->n_past, false);
                    }
                }
                if (!embeds->user_text.empty()) {
                    if (ctx_omni->duplex_mode && embeds->audio_embed.empty() && embeds->vision_embed.empty()) {
                        // text-only unit: wrap in <unit> so the model sees a standalone turn
                        eval_string(ctx_omni, params, "<unit>", params->n_batch, &ctx_omni->n_past, false);
                    }
                    // Audio/vision (if any) were already prefilled above in this unit;
                    // append the text so it is no longer silently dropped.
                    eval_string(ctx_omni, params, embeds->user_text.c_str(), params->n_batch, &ctx_omni->n_past, false);
                }
                
                if (ctx_omni->sliding_window_config.mode != "off") {
                    std::string input_type = embeds->vision_embed.size() > 0 ? "omni"
                                           : !embeds->audio_embed.empty()    ? "audio"
                                           :                                   "text";
                    sliding_window_register_unit_end(ctx_omni, input_type, {}, false);
                }
                
                delete embeds;
            }
            
            print_with_timestamp("LLM thread: prefill done, n_past=%d, n_keep=%d, tokens used %d, duplex_mode=%d\n",
                                 ctx_omni->n_past, ctx_omni->n_keep, 
                                 ctx_omni->n_past - ctx_omni->n_keep,
                                 ctx_omni->duplex_mode);
            
            if (ctx_omni->sliding_window_config.mode != "off") {
                sliding_window_enforce(ctx_omni);
            }
        }
        

        // 分支1 在批量取完队列后释放了锁；这里的判断和状态更新必须在锁内，
        // 否则 queue.empty() 和 stream_decode 之间是裸竞态。
        if (!lock.owns_lock()) {
            lock.lock();
        }
        if (queue.empty() && ctx_omni->need_speek){
            // 标记前缀填充完成：把 done 推到当前请求号
            ctx_omni->prefill_epoch_done = ctx_omni->prefill_epoch_request;

            // 如果使用TTS，重置speek_done标志，允许TTS线程开始工作
            if (ctx_omni->use_tts && !ctx_omni->duplex_mode) {
                ctx_omni->speek_done = false;
            }

            ctx_omni->need_speek = false;

            ctx_omni->decode_cv.notify_all();
        }
    }
}

// Special token IDs to filter (from file_loader.py)
static const std::vector<llama_token> g_special_token_ids = {
    151667,  // <think>
    151668,  // </think>
    151704,
    151706,
    151705,
    151718,
    151721,
    151717,
    271,     // <reserved_182> (newline, appears near think tags)
};

// Known empty token IDs (from file_loader.py)
// WARNING: These tokens were incorrectly marked as "empty" but they actually decode to real text!
// DO NOT add tokens here without verifying they actually decode to empty string!
static const std::set<llama_token> g_known_empty_token_ids = {
    // Intentionally empty - no tokens confirmed to decode to truly empty strings
};

// Helper function to check if a token should be filtered out
// Returns true if the token is valid for TTS, false if it should be skipped
static bool is_valid_tts_token(const struct omni_context * ctx, llama_token tid) {
    if (ctx && ctx->version == omni::OmniVersion::O5) {
        if (ctx->duplex_mode && tid == ctx->special_token_turn_eos && tid >= 0) {
            return true;
        }
        const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx->ctx_llama));
        if (tid < 0 || tid >= llama_vocab_n_tokens(vocab)) {
            return false;
        }
        const llama_token_attr attr = llama_vocab_get_attr(vocab, tid);
        return (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED |
                        LLAMA_TOKEN_ATTR_UNKNOWN | LLAMA_TOKEN_ATTR_UNUSED)) == 0;
    }

    // Skip special tokens
    for (llama_token sid : g_special_token_ids) {
        if (tid == sid) {
            return false;
        }
    }

    // Skip tokens >= 150000 (usually special tokens like <|im_end|>, <|tts_bos|>, etc.)
    if (tid >= 150000) {
        return false;
    }

    // Skip known empty tokens
    if (g_known_empty_token_ids.find(tid) != g_known_empty_token_ids.end()) {
        return false;
    }

    return true;
}

// Helper function to filter special tokens (matching Python file_loader.py logic)
static void filter_special_tokens(
    const struct omni_context * ctx,
    std::vector<llama_token>& token_ids,
    std::vector<float>& hidden_states,
    int n_embd
) {
    // Validate input: hidden_states should have size = token_ids.size() * n_embd
    if (hidden_states.size() != token_ids.size() * n_embd) {
        LOG_ERR("filter_special_tokens: hidden_states size (%zu) != token_ids.size() * n_embd (%zu * %d)\n",
                hidden_states.size(), token_ids.size(), n_embd);
        return;  // Don't filter if sizes don't match
    }
    
    size_t original_size = token_ids.size();
    
    // Filter out special tokens and tokens >= 150000
    // IMPORTANT: Keep token_ids and hidden_states aligned by filtering them together
    std::vector<llama_token> filtered_token_ids;
    std::vector<float> filtered_hidden_states;
    
    for (size_t i = 0; i < token_ids.size(); ++i) {
        llama_token tid = token_ids[i];
        
        // Use the shared is_valid_tts_token function
        if (!is_valid_tts_token(ctx, tid)) continue;
        
        // Keep this token and its corresponding hidden state
        filtered_token_ids.push_back(tid);
        // Copy corresponding hidden state (n_embd floats per token)
        for (int j = 0; j < n_embd; ++j) {
            filtered_hidden_states.push_back(hidden_states[i * n_embd + j]);
        }
    }
    
    // Filter out leading empty tokens (already handled by is_valid_tts_token for known_empty_token_ids)
    size_t start_idx = 0;
    for (size_t i = 0; i < filtered_token_ids.size(); ++i) {
        if (g_known_empty_token_ids.find(filtered_token_ids[i]) == g_known_empty_token_ids.end()) {
            start_idx = i;
            break;
        }
    }
    
    // Apply start_idx filter to both token_ids and hidden_states
    if (start_idx > 0) {
        filtered_token_ids.erase(filtered_token_ids.begin(), filtered_token_ids.begin() + start_idx);
        filtered_hidden_states.erase(filtered_hidden_states.begin(), 
                                     filtered_hidden_states.begin() + start_idx * n_embd);
    }
    
    // Validate alignment after filtering
    if (filtered_hidden_states.size() != filtered_token_ids.size() * n_embd) {
        LOG_ERR("filter_special_tokens: alignment error after filtering! token_ids.size()=%zu, hidden_states.size()=%zu, n_embd=%d\n",
                filtered_token_ids.size(), filtered_hidden_states.size(), n_embd);
        return;  // Don't update if alignment is broken
    }
    
    // Update input vectors
    token_ids = filtered_token_ids;
    hidden_states = filtered_hidden_states;
    
    if (original_size != token_ids.size()) {
    }
}

// ==============================================================================
// ==============================================================================
static bool generate_audio_tokens_local_simplex(
    struct omni_context * ctx_omni,
    common_params * params,
    const std::vector<float>& merged_embeddings,
    int n_tokens,
    int tts_n_embd,
    int chunk_idx,
    std::vector<int32_t>& output_audio_tokens,
    const std::string& output_dir = "",
    bool is_final_text_chunk = false
) {
    print_with_timestamp("TTS Simplex: generating audio tokens for chunk %d (n_tokens=%d, tts_n_embd=%d)\n",
                        chunk_idx, n_tokens, tts_n_embd);
    
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    const int num_audio_tokens = (ctx_omni->tts_w && ctx_omni->tts_w->emb_code_vocab_size > 0 ? ctx_omni->tts_w->emb_code_vocab_size : 6562);
    const int max_audio_tokens = 500;
    
    if (!ctx_omni->ctx_tts_llama || !ctx_omni->model_tts) {
        LOG_ERR("TTS Simplex: TTS model not loaded\n");
        return false;
    }
    
    if (!ctx_omni->tts_w || !ctx_omni->tts_w->head_code_weight || !ctx_omni->tts_w->emb_code_weight) {
        LOG_ERR("TTS Simplex: TTS weights not loaded\n");
        return false;
    }
    
    if (merged_embeddings.size() != (size_t)(n_tokens * tts_n_embd)) {
        LOG_ERR("TTS Simplex: merged_embeddings size mismatch: %zu != %d * %d\n",
                merged_embeddings.size(), n_tokens, tts_n_embd);
        return false;
    }
    
    std::vector<float> condition_with_bos = merged_embeddings;
    int extra_tokens = 0;
    
    const int text_eos_token_id = ctx_omni->tts_text_eos_token_id;
    
    // Python: condition = torch.cat([condition, self.audio_bos_embeds], dim=1)
    std::vector<float> audio_bos_embed(tts_n_embd, 0.0f);
    if (tts_emb_text(ctx_omni, audio_bos_token_id, audio_bos_embed.data(), tts_n_embd)) {
        condition_with_bos.insert(condition_with_bos.end(), 
                                  audio_bos_embed.begin(), audio_bos_embed.end());
        extra_tokens++;
        print_with_timestamp("TTS Simplex: prepending audio_bos before prefill (chunk_idx=%d, new_size=%zu)\n", 
                            chunk_idx, condition_with_bos.size() / tts_n_embd);
    } else {
        LOG_ERR("TTS Simplex: failed to get audio_bos embedding\n");
    }
    int n_tokens_with_bos = n_tokens + extra_tokens;
    
    ctx_omni->tts_condition_embeddings = condition_with_bos;
    ctx_omni->tts_condition_length = n_tokens_with_bos;
    ctx_omni->tts_condition_n_embd = tts_n_embd;
    ctx_omni->tts_condition_saved = true;
    
    int n_past_tts = 0;
    if (chunk_idx == 0) {
        llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
        if (mem) {
            llama_memory_seq_rm(mem, 0, 0, -1);
            print_with_timestamp("TTS Simplex: first chunk - cleared KV cache\n");
        }
        ctx_omni->tts_n_past_accumulated = 0;
        ctx_omni->tts_all_generated_tokens.clear();
        ctx_omni->tts_token_buffer.clear();
        ctx_omni->t2w_simplex_first_push = true;
        print_with_timestamp("TTS Simplex: first chunk - cleared tts_all_generated_tokens and tts_token_buffer\n");
    } else {
        n_past_tts = ctx_omni->tts_n_past_accumulated;
        print_with_timestamp("TTS Simplex: chunk %d - keeping KV cache, n_past_tts=%d\n", chunk_idx, n_past_tts);
    }
    
    if (!prefill_with_emb_tts(ctx_omni, params, 
                              condition_with_bos.data(),
                              n_tokens_with_bos, params->n_batch, &n_past_tts)) {
        LOG_ERR("TTS Simplex: prefill_with_emb_tts failed\n");
        return false;
    }
    print_with_timestamp("TTS Simplex: prefill completed, n_past_tts=%d\n", n_past_tts);
    
    // Create sampler - matching Python TTSStreamingGenerator
    // Create sampler - matching Python TTSStreamingGenerator
    common_params_sampling tts_sampling = params->sampling;
    tts_sampling.temp = ctx_omni->tts_temperature;
    tts_sampling.top_k = 25;
    tts_sampling.penalty_repeat = 1.05f;
    tts_sampling.min_p = 0.01f;
    tts_sampling.penalty_last_n = 16;
    
    struct common_sampler * tts_sampler = common_sampler_init(ctx_omni->model_tts, tts_sampling);
    if (!tts_sampler) {
        LOG_ERR("TTS Simplex: failed to create sampler\n");
        return false;
    }
    print_with_timestamp("TTS Simplex: sampler created\n");
    
    output_audio_tokens.clear();
    
    int CHUNK_SIZE = ctx_omni->version == omni::OmniVersion::O5 && ctx_omni->t2w_simplex_first_push ? 28 : 25;
    
    const int min_new_tokens = 0;
    
    bool need_phase2 = false;
    
    for (int t = 0; t < max_audio_tokens; ++t) {
        if (ctx_omni->break_event.load()) {
            print_with_timestamp("TTS Simplex: break_event detected at step %d, stopping immediately\n", t);
            break;
        }
        
        bool force_no_eos = (t < min_new_tokens);
        
        llama_token sampled_token_abs = sample_tts_token_simplex(
            tts_sampler,
            ctx_omni,
            params,
            &n_past_tts,
            &ctx_omni->tts_all_generated_tokens,
            t,
            force_no_eos,
            false
        );
        
        if (sampled_token_abs == 0) {
            LOG_ERR("TTS Simplex: sample_tts_token failed at step %d\n", t);
            break;
        }
        
        int relative_idx = sampled_token_abs - audio_bos_token_id;
        if (relative_idx < 0 || relative_idx >= num_audio_tokens) {
            LOG_ERR("TTS Simplex: invalid token ID %d at step %d\n", sampled_token_abs, t);
            break;
        }
        
        output_audio_tokens.push_back(relative_idx);
        ctx_omni->tts_all_generated_tokens.push_back(sampled_token_abs);
        
        bool is_eos = (relative_idx == num_audio_tokens - 1);
        if (is_eos) {
            print_with_timestamp("TTS Simplex Phase1: EOS token at step %d\n", t + 1);
            output_audio_tokens.pop_back();
            ctx_omni->tts_all_generated_tokens.pop_back();
            if (is_final_text_chunk) {
                need_phase2 = true;
                print_with_timestamp("TTS Simplex: is_final_text_chunk=true, will enter Phase 2 for text_eos_embed\n");
            }
        } else {
            ctx_omni->tts_token_buffer.push_back(relative_idx);
        }
        
        while ((int)ctx_omni->tts_token_buffer.size() >= CHUNK_SIZE && ctx_omni->t2w_thread_info) {
            T2WOut *t2w_out = new T2WOut();
            t2w_out->audio_tokens.assign(ctx_omni->tts_token_buffer.begin(), 
                                         ctx_omni->tts_token_buffer.begin() + CHUNK_SIZE);
            t2w_out->is_final = false;
            t2w_out->round_idx = ctx_omni->simplex_round_idx;
            
            {
                std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                ctx_omni->t2w_thread_info->queue.push(t2w_out);
            }
            ctx_omni->t2w_thread_info->cv.notify_one();
            
            print_with_timestamp("TTS Simplex Phase1: yield %d tokens to T2W (step %d, buffer=%zu)\n", 
                                CHUNK_SIZE, t + 1, ctx_omni->tts_token_buffer.size());
            ctx_omni->tts_token_buffer.erase(ctx_omni->tts_token_buffer.begin(), 
                                              ctx_omni->tts_token_buffer.begin() + CHUNK_SIZE);
            ctx_omni->t2w_simplex_first_push = false;
            CHUNK_SIZE = 25;
        }
        
        if (t < 5 || (t + 1) % 25 == 0) {
            print_with_timestamp("TTS Simplex Phase1: token %d/%d: rel_id=%d\n", t + 1, max_audio_tokens, relative_idx);
        }
        
        if (is_eos) {
            break;
        }
    }
    
    if (need_phase2 && !ctx_omni->break_event.load()) {
        print_with_timestamp("TTS Simplex Phase2: injecting text_eos_embed + audio_bos at n_past=%d\n", n_past_tts);
        
        std::vector<float> text_eos_embed(tts_n_embd, 0.0f);
        bool inject_ok = false;
        if (tts_emb_text(ctx_omni, text_eos_token_id, text_eos_embed.data(), tts_n_embd)) {
            if (prefill_with_emb_tts(ctx_omni, params, text_eos_embed.data(), 1, 1, &n_past_tts)) {
                print_with_timestamp("TTS Simplex Phase2: text_eos_embed injected, n_past=%d\n", n_past_tts);
                
                std::vector<float> audio_bos_embed2(tts_n_embd, 0.0f);
                if (tts_emb_text(ctx_omni, audio_bos_token_id, audio_bos_embed2.data(), tts_n_embd)) {
                    if (prefill_with_emb_tts(ctx_omni, params, audio_bos_embed2.data(), 1, 1, &n_past_tts)) {
                        print_with_timestamp("TTS Simplex Phase2: audio_bos injected, n_past=%d, starting final generation\n", n_past_tts);
                        inject_ok = true;
                    }
                }
            }
        }
        
        if (inject_ok) {
            for (int t2 = 0; t2 < max_audio_tokens; ++t2) {
                if (ctx_omni->break_event.load()) {
                    print_with_timestamp("TTS Simplex Phase2: break_event at step %d\n", t2);
                    break;
                }
                
                llama_token sampled_token_abs = sample_tts_token_simplex(
                    tts_sampler,
                    ctx_omni,
                    params,
                    &n_past_tts,
                    &ctx_omni->tts_all_generated_tokens,
                    t2,
                    false,
                    true
                );
                
                if (sampled_token_abs == 0) {
                    LOG_ERR("TTS Simplex Phase2: sample failed at step %d\n", t2);
                    break;
                }
                
                int relative_idx = sampled_token_abs - audio_bos_token_id;
                if (relative_idx < 0 || relative_idx >= num_audio_tokens) {
                    LOG_ERR("TTS Simplex Phase2: invalid token %d at step %d\n", sampled_token_abs, t2);
                    break;
                }
                
                output_audio_tokens.push_back(relative_idx);
                ctx_omni->tts_all_generated_tokens.push_back(sampled_token_abs);
                
                bool is_eos = (relative_idx == num_audio_tokens - 1);
                if (is_eos) {
                    print_with_timestamp("TTS Simplex Phase2: EOS at step %d (final end)\n", t2 + 1);
                    output_audio_tokens.pop_back();
                    ctx_omni->tts_all_generated_tokens.pop_back();
                } else {
                    ctx_omni->tts_token_buffer.push_back(relative_idx);
                }
                
                // yield audio chunks
                while ((int)ctx_omni->tts_token_buffer.size() >= CHUNK_SIZE && ctx_omni->t2w_thread_info) {
                    T2WOut *t2w_out = new T2WOut();
                    t2w_out->audio_tokens.assign(ctx_omni->tts_token_buffer.begin(), 
                                                 ctx_omni->tts_token_buffer.begin() + CHUNK_SIZE);
                    t2w_out->is_final = false;
                    t2w_out->round_idx = ctx_omni->simplex_round_idx;
                    {
                        std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                        ctx_omni->t2w_thread_info->queue.push(t2w_out);
                    }
                    ctx_omni->t2w_thread_info->cv.notify_one();
                    print_with_timestamp("TTS Simplex Phase2: yield %d tokens to T2W\n", CHUNK_SIZE);
                    ctx_omni->tts_token_buffer.erase(ctx_omni->tts_token_buffer.begin(), 
                                                      ctx_omni->tts_token_buffer.begin() + CHUNK_SIZE);
                    ctx_omni->t2w_simplex_first_push = false;
                    CHUNK_SIZE = 25;
                }
                
                if (is_eos) {
                    break;
                }
            }
        } else {
            LOG_ERR("TTS Simplex Phase2: failed to inject text_eos_embed/audio_bos\n");
        }
    }
    
    print_with_timestamp("TTS Simplex: chunk done, %zu tokens left in tts_token_buffer\n", 
                        ctx_omni->tts_token_buffer.size());
    
    // Python: if finished.all() and text_finished: yield all remaining; buffer = []
    if (is_final_text_chunk && !ctx_omni->tts_token_buffer.empty() && ctx_omni->t2w_thread_info) {
        T2WOut *t2w_out = new T2WOut();
        t2w_out->audio_tokens.assign(ctx_omni->tts_token_buffer.begin(), 
                                     ctx_omni->tts_token_buffer.end());
        t2w_out->is_final = false;
        t2w_out->round_idx = ctx_omni->simplex_round_idx;
        
        {
            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
            ctx_omni->t2w_thread_info->queue.push(t2w_out);
        }
        ctx_omni->t2w_thread_info->cv.notify_one();
        
        print_with_timestamp("TTS Simplex: is_final_text_chunk=true, flush remaining %zu tokens from tts_token_buffer\n", 
                            ctx_omni->tts_token_buffer.size());
        ctx_omni->tts_token_buffer.clear();
    }
    
    if (ctx_omni->duplex_mode && ctx_omni->t2w_thread_info) {
        T2WOut *t2w_out = new T2WOut();
        t2w_out->audio_tokens.clear();
        t2w_out->is_final = false;  // Not final (turn not ended)
        t2w_out->is_chunk_end = true;
        t2w_out->round_idx = ctx_omni->simplex_round_idx;
        
        {
            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
            ctx_omni->t2w_thread_info->queue.push(t2w_out);
        }
        ctx_omni->t2w_thread_info->cv.notify_one();
        print_with_timestamp("TTS Simplex: send is_chunk_end=true\n");
    }
    
    common_sampler_free(tts_sampler);
    
    print_with_timestamp("TTS Simplex: generated %zu audio tokens for chunk %d\n",
                        output_audio_tokens.size(), chunk_idx);
    
    if (output_audio_tokens.size() > 0) {
        std::string first_tokens = "";
        std::string last_tokens = "";
        int show_count = std::min((int)output_audio_tokens.size(), 5);
        for (int i = 0; i < show_count; i++) {
            first_tokens += std::to_string(output_audio_tokens[i]) + " ";
        }
        for (int i = std::max(0, (int)output_audio_tokens.size() - 5); i < (int)output_audio_tokens.size(); i++) {
            last_tokens += std::to_string(output_audio_tokens[i]) + " ";
        }
        print_with_timestamp("TTS Simplex: chunk %d first tokens: [%s], last tokens: [%s]\n",
                            chunk_idx, first_tokens.c_str(), last_tokens.c_str());
    }
    
    ctx_omni->tts_n_past_accumulated = n_past_tts;
    print_with_timestamp("TTS Simplex: updated tts_n_past_accumulated=%d, total_generated_tokens=%zu\n", 
                        ctx_omni->tts_n_past_accumulated, ctx_omni->tts_all_generated_tokens.size());
    
    // Save tokens to file if output_dir is specified
    if (!output_dir.empty() && !output_audio_tokens.empty()) {
        std::string tokens_file = output_dir + "/audio_tokens_chunk_" + std::to_string(chunk_idx) + ".bin";
        FILE* f = fopen(tokens_file.c_str(), "wb");
        if (f) {
            fwrite(output_audio_tokens.data(), sizeof(int32_t), output_audio_tokens.size(), f);
            fclose(f);
        }
    }
    
    return !output_audio_tokens.empty();
}

// ==============================================================================
// Local TTS Audio Token Generation
// Uses the verified TTS model to generate audio tokens from merged_embeddings
// ==============================================================================
static bool generate_audio_tokens_local(
    struct omni_context * ctx_omni,
    common_params * params,
    const std::vector<float>& merged_embeddings,
    int n_tokens,
    int tts_n_embd,
    int chunk_idx,
    std::vector<int32_t>& output_audio_tokens,
    bool is_end_of_turn = false,
    const std::string& output_dir = ""
) {
    print_with_timestamp("TTS Local: generating audio tokens for chunk %d (n_tokens=%d, tts_n_embd=%d, emb_size=%zu)\n",
                         chunk_idx, n_tokens, tts_n_embd, merged_embeddings.size());
    if (n_tokens < 0) {
        LOG_ERR("TTS Local: invalid n_tokens=%d\n", n_tokens);
        return false;
    }
    if (n_tokens == 0 && !is_end_of_turn) {
        LOG_ERR("TTS Local: n_tokens=0 but is_end_of_turn=false, nothing to generate\n");
        return false;
    }
    if (n_tokens > 10000) {
        LOG_ERR("TTS Local: n_tokens=%d seems too large, likely data corruption\n", n_tokens);
        return false;
    }
    if (tts_n_embd <= 0 || tts_n_embd > 10000) {
        LOG_ERR("TTS Local: invalid tts_n_embd=%d\n", tts_n_embd);
        return false;
    }
    
    if (n_tokens == 0 && is_end_of_turn) {
        print_with_timestamp("TTS Local: n_tokens=0 but is_end_of_turn=true, will add text_eos_embed and generate final tokens\n");
    }
    
    // TTS model constants
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    const int num_audio_tokens = (ctx_omni->tts_w && ctx_omni->tts_w->emb_code_vocab_size > 0 ? ctx_omni->tts_w->emb_code_vocab_size : 6562);
    const int max_audio_tokens = ctx_omni->duplex_mode ? 26 : 500;
    print_with_timestamp("TTS Local: mode=%s, max_audio_tokens=%d\n", 
                         ctx_omni->duplex_mode ? "duplex" : "simplex", max_audio_tokens);
    
    // Verify TTS model is loaded
    if (!ctx_omni->ctx_tts_llama || !ctx_omni->model_tts) {
        LOG_ERR("TTS Local: TTS model not loaded\n");
        return false;
    }
    
    // Verify TTS weights are loaded
    if (!ctx_omni->tts_w || !ctx_omni->tts_w->head_code_weight || !ctx_omni->tts_w->emb_code_weight) {
        LOG_ERR("TTS Local: TTS weights not loaded (head_code or emb_code)\n");
        return false;
    }
    
    // Verify merged_embeddings size
    if (merged_embeddings.size() != (size_t)(n_tokens * tts_n_embd)) {
        LOG_ERR("TTS Local: merged_embeddings size mismatch: %zu != %d * %d\n",
                merged_embeddings.size(), n_tokens, tts_n_embd);
        return false;
    }
    
    //   if text_finished: condition = torch.cat([condition, self.text_eos_embed], dim=1)
    //   condition = torch.cat([condition, self.audio_bos_embeds], dim=1)
    std::vector<float> condition_with_bos = merged_embeddings;
    int extra_tokens = 0;
    
    // Python: if text_finished: condition = torch.cat([condition, self.text_eos_embed], dim=1)
    const int text_eos_token_id = ctx_omni->tts_text_eos_token_id;
    if (is_end_of_turn) {
        std::vector<float> text_eos_embed(tts_n_embd, 0.0f);
        if (tts_emb_text(ctx_omni, text_eos_token_id, text_eos_embed.data(), tts_n_embd)) {
            condition_with_bos.insert(condition_with_bos.end(), 
                                      text_eos_embed.begin(), text_eos_embed.end());
            extra_tokens++;
            print_with_timestamp("TTS Local: is_end_of_turn=true, append text_eos_embed (chunk_idx=%d, new_size=%zu)\n", 
                                chunk_idx, condition_with_bos.size() / tts_n_embd);
        } else {
            LOG_WRN("TTS Local: failed to get text_eos embedding\n");
        }
    }
    
    // Python: condition = torch.cat([condition, self.audio_bos_embeds], dim=1)
    std::vector<float> audio_bos_embed(tts_n_embd, 0.0f);
    if (tts_emb_text(ctx_omni, audio_bos_token_id, audio_bos_embed.data(), tts_n_embd)) {
        condition_with_bos.insert(condition_with_bos.end(), 
                                  audio_bos_embed.begin(), audio_bos_embed.end());
        extra_tokens++;
        print_with_timestamp("TTS Local: prepending audio_bos before prefill (chunk_idx=%d, new_size=%zu)\n", 
                            chunk_idx, condition_with_bos.size() / tts_n_embd);
    } else {
        LOG_ERR("TTS Local: failed to get audio_bos embedding\n");
    }
    int n_tokens_with_bos = n_tokens + extra_tokens;
    
    ctx_omni->tts_condition_embeddings = condition_with_bos;
    ctx_omni->tts_condition_length = n_tokens_with_bos;
    ctx_omni->tts_condition_n_embd = tts_n_embd;
    ctx_omni->tts_condition_saved = true;
    int n_past_tts = 0;
    if (chunk_idx == 0) {
        llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
        if (mem) {
            llama_memory_seq_rm(mem, 0, 0, -1);
            print_with_timestamp("TTS Local: first chunk - cleared KV cache\n");
        }
        ctx_omni->tts_n_past_accumulated = 0;
        ctx_omni->tts_all_generated_tokens.clear();
        if (!ctx_omni->duplex_mode) {
            ctx_omni->tts_token_buffer.clear();
        }
        print_with_timestamp("TTS Local: first chunk - cleared tts_all_generated_tokens and tts_token_buffer\n");
    } else {
        n_past_tts = ctx_omni->tts_n_past_accumulated;
        print_with_timestamp("TTS Local: chunk %d - keeping KV cache, n_past_tts=%d\n", chunk_idx, n_past_tts);
    }
    if (!prefill_with_emb_tts(ctx_omni, params, 
                              condition_with_bos.data(),
                              n_tokens_with_bos, params->n_batch, &n_past_tts)) {
        LOG_ERR("TTS Local: prefill_with_emb_tts failed\n");
        return false;
    }
    print_with_timestamp("TTS Local: prefill completed, n_past_tts=%d\n", n_past_tts);
    
    // 2. Create sampler for TTS with correct TTS sampling parameters
    common_params_sampling tts_sampling = params->sampling;
    tts_sampling.temp = ctx_omni->tts_temperature;
    tts_sampling.top_p = 0.85f;
    tts_sampling.top_k = 25;               // top_k = 25
    tts_sampling.penalty_repeat = 1.05f;   // repetition_penalty = 1.05
    tts_sampling.min_p = 0.01f;            // min_p = 0.01
    tts_sampling.penalty_last_n = 16;
    
    struct common_sampler * tts_sampler = common_sampler_init(ctx_omni->model_tts, tts_sampling);
    if (!tts_sampler) {
        LOG_ERR("TTS Local: failed to create sampler\n");
        return false;
    }
    
    // 3. Generate audio tokens with streaming to T2W queue
    output_audio_tokens.clear();
    
    std::vector<llama_token> chunk_generated_tokens;
    
    //   max_token_per_chunk = 25 + 1  # 26
    //   min_token_per_chunk = 25 + 1  # 26
    //   if end_of_turn: min_token_per_chunk = 0
    const bool is_turn_start = (n_past_tts == n_tokens_with_bos);
    const int min_new_tokens = ctx_omni->duplex_mode ? 
        ((is_end_of_turn || is_turn_start) ? 0 : 26) : 
        100;
    
    const int STREAM_CHUNK_SIZE = 25;
    const int FIRST_CHUNK_SIZE = 28;
    bool first_chunk_pushed = false;
    std::vector<int32_t> stream_buffer;
    
    for (int t = 0; t < max_audio_tokens; ++t) {
        // Python generate_chunk: if force_no_stop or t < min_new_tokens: logits[:, eos_token] = -torch.inf
        bool force_no_eos = (t < min_new_tokens);
        
        // Sample next token
        llama_token sampled_token_abs = sample_tts_token(
            tts_sampler,
            ctx_omni,
            params,
            &n_past_tts,
            &ctx_omni->tts_all_generated_tokens,
            &chunk_generated_tokens,
            t,                                     // token_index_in_chunk
            force_no_eos,
            is_end_of_turn
        );
        
        if (sampled_token_abs == 0) {
            LOG_ERR("TTS Local: sample_tts_token failed at step %d\n", t);
            break;
        }
        
        // Convert to relative index and check EOS
        int relative_idx = sampled_token_abs - audio_bos_token_id;
        if (relative_idx < 0 || relative_idx >= num_audio_tokens) {
            LOG_ERR("TTS Local: invalid token ID %d (relative_idx: %d) at step %d\n",
                    sampled_token_abs, relative_idx, t);
            break;
        }
        
        // Store token (as absolute ID for internal use, will convert to relative for output)
        output_audio_tokens.push_back(relative_idx);  // Store relative ID for token2wav
        stream_buffer.push_back(relative_idx);  // Also add to stream buffer
        ctx_omni->tts_all_generated_tokens.push_back(sampled_token_abs);
        chunk_generated_tokens.push_back(sampled_token_abs);
        
        bool is_eos = (relative_idx == num_audio_tokens - 1);
        if (is_eos) {
            output_audio_tokens.pop_back();
            stream_buffer.pop_back();
            chunk_generated_tokens.pop_back();
            ctx_omni->tts_all_generated_tokens.pop_back();
        }
        
        //   while len(buffer) >= CHUNK_SIZE + pre_lookahead:  # 28
        //       stream(buffer[:28])
        // 
        int push_threshold = first_chunk_pushed ? STREAM_CHUNK_SIZE : FIRST_CHUNK_SIZE;
        if ((int)stream_buffer.size() >= push_threshold && ctx_omni->t2w_thread_info && !is_end_of_turn) {
            first_chunk_pushed = true;
            T2WOut *t2w_out = new T2WOut();
            t2w_out->audio_tokens.assign(stream_buffer.begin(), stream_buffer.end());
            t2w_out->is_final = false;
            t2w_out->is_chunk_end = false;
            t2w_out->round_idx = ctx_omni->simplex_round_idx;
            
            {
                std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                ctx_omni->t2w_thread_info->queue.push(t2w_out);
            }
            ctx_omni->t2w_thread_info->cv.notify_one();
            stream_buffer.clear();
        }
        
        if (t < 5 || (t + 1) % 25 == 0) {
        }
        
        if (is_eos) {
            break;
        }
    }
    if (ctx_omni->t2w_thread_info) {
        T2WOut *t2w_out = new T2WOut();
        t2w_out->audio_tokens.assign(stream_buffer.begin(), stream_buffer.end());
        t2w_out->is_final = is_end_of_turn;
        t2w_out->is_chunk_end = !is_end_of_turn;
        t2w_out->round_idx = ctx_omni->simplex_round_idx;
        
        {
            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
            ctx_omni->t2w_thread_info->queue.push(t2w_out);
        }
        ctx_omni->t2w_thread_info->cv.notify_one();
    }
    
    // Cleanup sampler
    common_sampler_free(tts_sampler);
    
    // Python: self.text_start_pos += condition_length + len(chunk_generated_tokens)
    ctx_omni->tts_n_past_accumulated = n_past_tts;
    
    // Save tokens to file if output_dir is specified
    if (!output_dir.empty() && !output_audio_tokens.empty()) {
        std::string tokens_file = output_dir + "/audio_tokens_chunk_" + std::to_string(chunk_idx) + ".bin";
        FILE* f = fopen(tokens_file.c_str(), "wb");
        if (f) {
            fwrite(output_audio_tokens.data(), sizeof(int32_t), output_audio_tokens.size(), f);
            fclose(f);
        }
    }
    
    return !output_audio_tokens.empty();
}

// Helper function to play WAV file (not available on iOS)
#if !TARGET_OS_IPHONE
static void play_wav_file(const std::string& wav_file_path) {
#ifndef _WIN32
    // Play audio asynchronously using fork() to avoid blocking TTS thread
    pid_t pid = fork();
    if (pid == 0) {
        #ifdef __APPLE__
            execl("/usr/bin/afplay", "afplay", wav_file_path.c_str(), (char*)NULL);
        #else
            execl("/usr/bin/aplay", "aplay", wav_file_path.c_str(), (char*)NULL);
        #endif
        _exit(1);
    } else if (pid > 0) {
        // Parent process: continue without waiting
    } else {
        std::string play_cmd;
        #ifdef __APPLE__
            play_cmd = "afplay \"" + wav_file_path + "\" &";
        #else
            play_cmd = "aplay \"" + wav_file_path + "\" &";
        #endif
        LOG_WRN("TTS: fork() failed, using system() fallback for audio playback\n");
        system(play_cmd.c_str());
    }
#endif
    // Windows: no-op (audio playback handled by frontend)
}
#endif // !TARGET_OS_IPHONE


// Helper function to move old output directory to old_output/<id>/ (not available on iOS)
#if !TARGET_OS_IPHONE
static void move_old_output_to_archive() {
    const std::string base_output_dir = "./tools/omni/output";
    const std::string old_output_base_dir = "./old_output";
    
    // Helper function to check if directory exists and has content
    auto dir_has_content = [](const std::string& dir_path) -> bool {
        struct stat info;
        if (stat(dir_path.c_str(), &info) != 0) {
            return false;  // Directory doesn't exist
        }
        if (!(info.st_mode & S_IFDIR)) {
            return false;  // Not a directory
        }
        
        // Check if directory has any files/subdirectories
#ifdef _WIN32
        std::string cmd = "dir /b \"" + dir_path + "\" 2>NUL | findstr /r \".\" >NUL 2>&1";
#else
        std::string cmd = "test -n \"$(ls -A " + dir_path + " 2>/dev/null)\"";
#endif
        int ret = system(cmd.c_str());
        return (ret == 0);  // Returns 0 if directory has content
    };
    
    // Helper function to create directory
    auto create_dir = [](const std::string& dir_path) -> bool {
        struct stat info;
        if (stat(dir_path.c_str(), &info) != 0) {
            // Directory doesn't exist, try to create it
            if (!cross_platform_mkdir_p(dir_path)) {
                LOG_ERR("Failed to create output directory: %s\n", dir_path.c_str());
                return false;
            }
            return true;
        } else if (!(info.st_mode & S_IFDIR)) {
            LOG_ERR("Output path exists but is not a directory: %s\n", dir_path.c_str());
            return false;
        }
        return true;
    };
    
    // Helper function to find next available ID in old_output directory
    auto get_next_output_id = [](const std::string& old_output_base) -> int {
        // Ensure old_output base directory exists
        cross_platform_mkdir_p(old_output_base);
        
        // Find maximum ID in old_output directory
        int max_id = -1;
#ifdef _WIN32
        std::string find_cmd = "dir /b \"" + old_output_base + "\" 2>NUL";
#else
        std::string find_cmd = "ls -1 " + old_output_base + " 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1";
#endif
        FILE* pipe = popen(find_cmd.c_str(), "r");
        if (pipe) {
            char buffer[128];
#ifdef _WIN32
            // On Windows, read all entries and find the max numeric ID
            while (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
                std::string result(buffer);
                while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) {
                    result.pop_back();
                }
                if (!result.empty()) {
                    try {
                        int id = std::stoi(result);
                        if (id > max_id) max_id = id;
                    } catch (...) {}
                }
            }
#else
            if (fgets(buffer, sizeof(buffer), pipe) != nullptr) {
                std::string result(buffer);
                // Remove trailing newline
                while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) {
                    result.pop_back();
                }
                if (!result.empty()) {
                    try {
                        max_id = std::stoi(result);
                    } catch (...) {
                        max_id = -1;
                    }
                }
            }
#endif
            pclose(pipe);
        }
        
        return max_id + 1;  // Next ID is max_id + 1 (or 0 if no existing IDs)
    };
    
    // Check if output directory has content
    bool output_has_content = false;
    
    // Check if base output directory exists and has content
    if (dir_has_content(base_output_dir)) {
        output_has_content = true;
    } else {
        // Check subdirectories
        if (dir_has_content(base_output_dir + "/llm_debug") || 
            dir_has_content(base_output_dir + "/tts_txt") ||
            dir_has_content(base_output_dir + "/tts_wav")) {
            output_has_content = true;
        }
    }
    
    if (output_has_content) {
        int next_id = get_next_output_id(old_output_base_dir);
        std::string old_output_dir = old_output_base_dir + "/" + std::to_string(next_id);
        
        // Create old_output/<id> directory
        if (!create_dir(old_output_dir)) {
            LOG_ERR("Failed to create old_output directory: %s\n", old_output_dir.c_str());
        } else {
            // Move entire output directory contents to old_output/<id>/
            // Use find + xargs for more reliable moving
#ifdef _WIN32
            std::string move_cmd = "robocopy \"" + base_output_dir + "\" \"" + old_output_dir + "\" /E /MOVE >NUL 2>&1";
            system(move_cmd.c_str());
            // robocopy returns non-zero on success (exit codes < 8 are success)
            // Re-create the base output dir since robocopy /MOVE removes it
            cross_platform_mkdir_p(base_output_dir);
#else
            std::string move_cmd = "find " + base_output_dir + " -mindepth 1 -maxdepth 1 -exec mv {} " + old_output_dir + "/ \\; 2>/dev/null";
            int ret = system(move_cmd.c_str());
            if (ret == 0) {
            } else {
                // Fallback: try simple mv command
                std::string fallback_cmd = "sh -c 'cd " + base_output_dir + " && mv * " + old_output_dir + "/ 2>/dev/null || true'";
                ret = system(fallback_cmd.c_str());
                if (ret == 0) {
                } else {
                    LOG_WRN("Failed to move old output directory (may be empty or already moved)\n");
                }
            }
#endif
        }
    } else {
    }
}
#endif // !TARGET_OS_IPHONE

// Helper function to merge all WAV files into a single file (not available on iOS)
#if !TARGET_OS_IPHONE
static void merge_wav_files(const std::string& output_dir, int num_chunks) {
    if (num_chunks == 0) {
        LOG_WRN("TTS: no chunks to merge\n");
        return;
    }
    
    std::string merged_file = output_dir + "/tts_output_merged.wav";
    
    // Check all chunk files exist
    std::vector<std::string> chunk_files;
    for (int i = 0; i < num_chunks; ++i) {
        std::string chunk_file = output_dir + "/tts_output_chunk_" + std::to_string(i) + ".wav";
        struct stat st;
        if (stat(chunk_file.c_str(), &st) == 0 && st.st_size > 0) {
            chunk_files.push_back(chunk_file);
        } else {
            LOG_WRN("TTS: chunk file %s does not exist or is empty\n", chunk_file.c_str());
        }
    }
    
    if (chunk_files.empty()) {
        LOG_WRN("TTS: no valid WAV files to merge\n");
        return;
    }
    
    // Method 1: Use ffmpeg with concat demuxer (most reliable)
    std::string concat_list_file = output_dir + "/concat_list.txt";
    FILE* f_list = fopen(concat_list_file.c_str(), "w");
    if (f_list) {
        for (const auto& chunk_file : chunk_files) {
            fprintf(f_list, "file '%s'\n", chunk_file.c_str());
        }
        fclose(f_list);
        
        std::string ffmpeg_cmd = "ffmpeg -f concat -safe 0 -i \"" + concat_list_file + "\" -c copy \"" + merged_file + "\" -y -loglevel error 2>&1";
        int ret = system(ffmpeg_cmd.c_str());
        unlink(concat_list_file.c_str());  // Clean up temp file
        
        if (ret == 0) {
            struct stat st;
            if (stat(merged_file.c_str(), &st) == 0 && st.st_size > 0) {
                return;  // Success
            }
        }
    }
    
    // Method 2: Fallback to sox (if available)
    std::string sox_cmd = "sox";
    for (const auto& chunk_file : chunk_files) {
        sox_cmd += " \"" + chunk_file + "\"";
    }
    sox_cmd += " \"" + merged_file + "\"";
    int ret = system(sox_cmd.c_str());
    
    if (ret == 0) {
        struct stat st;
        if (stat(merged_file.c_str(), &st) == 0 && st.st_size > 0) {
        } else {
            LOG_WRN("TTS: merged file was not created or is empty (sox)\n");
        }
    } else {
        LOG_WRN("TTS: failed to merge WAV files (tried ffmpeg and sox). Please install ffmpeg or sox.\n");
    }
}
#endif // !TARGET_OS_IPHONE

// ==============================================================================
// TTS Thread Function - Duplex Mode
// ==============================================================================
void tts_thread_func_duplex_o5(struct omni_context * ctx_omni, common_params * params) {
    // Optional duplex measurements. Keep both speech models loaded in B and C.
    const char * bench = std::getenv("OMNI_SPEECH_BENCH");
    const bool resident_only = bench && !std::strcmp(bench, "B");
    const bool skip_wave = bench && (resident_only || !std::strcmp(bench, "C"));
    auto * talker = ctx_omni->ctx_tts_llama;
    ggml_threadpool_t pool = nullptr;
    if (const char * env = std::getenv("OMNI_TALKER_THREADS")) {
        const int n = std::atoi(env);
        if (n > 0 && n <= 16) {
            llama_set_n_threads(talker, n, n);
            if (const char * v = std::getenv("OMNI_TALKER_POOL"); v && std::atoi(v) == 1) {
                auto spec = ggml_threadpool_params_default(n);
                spec.poll = 0;
                pool = ggml_threadpool_new(&spec);
                if (pool) llama_attach_threadpool(talker, pool, pool);
            }
        }
    }
    if (bench) print_with_timestamp("[speech] mode=%s threads=%d batch=%d pool=%d default=%d\n",
        bench, llama_n_threads(talker), llama_n_threads_batch(talker), int(pool != nullptr), GGML_DEFAULT_N_THREADS);
    const int tts_n_embd       = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
    const int audio_bos        = ctx_omni->tts_audio_bos_token_id;
    const int text_eos         = ctx_omni->tts_text_eos_token_id;
    const int num_audio_tokens = (ctx_omni->tts_w && ctx_omni->tts_w->emb_code_vocab_size > 0 ? ctx_omni->tts_w->emb_code_vocab_size : 6562);
    const int eos_idx          = num_audio_tokens - 1;
    const int max_new          = 25 + 1;
    const float repetition_penalty = 1.05f;

    std::mt19937 rng(params->sampling.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : params->sampling.seed);
    const char * retry_env = std::getenv("OMNI_TTS_RETRY_FIRST");
    const bool retry_first = retry_env && !std::strcmp(retry_env, "1");
    int first_pending = -1;
    int n_past_tts = 0;   // Python tts_text_start_pos: 0 exactly at the start of a speaking turn
    int unit_idx   = 0;

    auto reset_talker = [&]() {
        llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
        if (mem) llama_memory_seq_rm(mem, 0, 0, -1);
        n_past_tts = 0;
    };
    uint64_t generation = ctx_omni->tts_thread_info->audio_generation.load();
    auto push_t2w = [&](std::vector<int32_t> && tokens, bool is_final, bool is_chunk_end, int flush_mode, int round_idx, bool retry_start = false, bool abort_turn = false) {
        if (skip_wave) return;
        if (!ctx_omni->t2w_thread_info) {
            if (std::getenv("OMNI_T2W_DEBUG")) {
                print_with_timestamp("[t2w drop] tokens=%d no t2w thread\n", (int) tokens.size());
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
            if (std::getenv("OMNI_T2W_DEBUG")) {
                print_with_timestamp("[t2w push] tokens=%d final=%d chunk_end=%d flush=%d qsize=%zu\n",
                                     (int) tokens.size(), (int) is_final, (int) is_chunk_end,
                                     flush_mode, ctx_omni->t2w_thread_info->queue.size());
            }
            if (ctx_omni->break_event.load() || generation != ctx_omni->tts_thread_info->audio_generation.load()) {
                if (std::getenv("OMNI_T2W_DEBUG")) {
                    print_with_timestamp("[t2w drop] tokens=%d break=%d gen=%llu/%llu\n",
                                         (int) tokens.size(), (int) ctx_omni->break_event.load(),
                                         (unsigned long long) generation,
                                         (unsigned long long) ctx_omni->tts_thread_info->audio_generation.load());
                }
                return;
            }
            auto * out = new T2WOut();
            out->audio_tokens = std::move(tokens);
            out->is_final     = is_final;
            out->is_chunk_end = is_chunk_end;
            out->flush_mode   = flush_mode;
            out->retry_start  = retry_start;
            out->abort_turn   = abort_turn;
            out->round_idx    = round_idx;
            out->unit_index   = unit_idx;
            ctx_omni->t2w_thread_info->queue.push(out);
        }
        // Video admission may also be waiting on this condition.
        ctx_omni->t2w_thread_info->cv.notify_all();
    };
    auto done = [&]() {
        ctx_omni->speek_done  = true;
        ctx_omni->warmup_done = true;
        ctx_omni->speek_cv.notify_all();
    };

    const std::string dbg_dir = std::string(ctx_omni->base_output_dir) + "/llm_debug";
    if (!ctx_omni->duplex_unit_cb) cross_platform_mkdir_p(dbg_dir);
    print_with_timestamp("TTS thread (O5 duplex) started\n");
    ctx_omni->tts_state_reset_request = false;
    reset_talker();

    while (ctx_omni->tts_thread_running) {
        LLMOut * item = nullptr;
        {
            std::unique_lock<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
            auto & queue = ctx_omni->tts_thread_info->queue;
            ctx_omni->tts_thread_info->cv.wait(lock, [&] {
                return !queue.empty() || !ctx_omni->tts_thread_running || ctx_omni->break_event.load()
                       || ctx_omni->tts_state_reset_request.load();
            });
            if (!ctx_omni->tts_thread_running) break;
            if (ctx_omni->break_event.load()) {
                while (!queue.empty()) { delete queue.front(); queue.pop(); }
                lock.unlock();
                reset_talker();
                done();
                ctx_omni->tts_thread_info->cv.notify_all();
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            if (ctx_omni->tts_state_reset_request.exchange(false)) {
                lock.unlock();
                print_with_timestamp("TTS thread (O5 duplex): applied LLM slide-window reset (n_past_tts=%d)\n", n_past_tts);
                tts_state_clear(ctx_omni);
                reset_talker();
                continue;
            }
            item = queue.front();
        }
        auto pop_item = [&]() {
            {
                std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
                auto & queue = ctx_omni->tts_thread_info->queue;
                if (!queue.empty() && queue.front() == item) queue.pop();
            }
            delete item;
            ctx_omni->tts_thread_info->cv.notify_all();
        };

        if (item->audio_generation != ctx_omni->tts_thread_info->audio_generation.load()) {
            pop_item();
            done();
            ++unit_idx;
            continue;
        }
        if (generation != item->audio_generation) {
            reset_talker();
            generation = item->audio_generation;
        }
        if (resident_only && !item->is_listen) {
            print_with_timestamp("[speech] resident unit=%d\n", unit_idx);
        }
        if (resident_only || item->is_listen) {
            const bool interrupted_turn = item->is_listen && (n_past_tts > 0 || first_pending >= 0);
            if (interrupted_turn) {
                print_with_timestamp("TTS thread (O5 duplex): mid-turn listen at unit=%d (n_past_tts=%d), resetting Talker & aborting T2W turn\n",
                                     unit_idx, n_past_tts);
                reset_talker();
                first_pending = -1;
            }
            push_t2w({}, false, true, 0, item->round_idx, false, interrupted_turn);
            pop_item();
            done();
            unit_idx++;
            continue;
        }

        const bool end_of_turn = item->is_end_of_turn;
        const int  n_text      = (int) item->token_ids.size();
        auto t_talker_begin = std::chrono::high_resolution_clock::now();

        std::vector<float> cond((size_t) n_text * tts_n_embd, 0.0f);
        bool ok = true;
        if (n_text > 0) {
            std::vector<float> projected((size_t) n_text * tts_n_embd, 0.0f);
            for (int i = 0; i < n_text && ok; i++) {
                ok = tts_emb_text(ctx_omni, item->token_ids[i], cond.data() + (size_t) i * tts_n_embd, tts_n_embd);
            }
            ok = ok && tts_projector_semantic(ctx_omni, item->hidden_states.data(), n_text, item->n_embd,
                                              projected.data(), tts_n_embd);
            if (ok) {
                normalize_l2_per_token(projected.data(), n_text, tts_n_embd);
                for (size_t i = 0; i < cond.size(); i++) cond[i] += projected[i];
            }
        }
        std::vector<float> special(tts_n_embd);
        if (ok && end_of_turn) {
            ok = tts_emb_text(ctx_omni, text_eos, special.data(), tts_n_embd);
            cond.insert(cond.end(), special.begin(), special.end());
        }
        if (ok) {
            ok = tts_emb_text(ctx_omni, audio_bos, special.data(), tts_n_embd);
            cond.insert(cond.end(), special.begin(), special.end());
        }
        const int n_cond = (int) (cond.size() / tts_n_embd);

        const bool turn_start = (n_past_tts == 0);
        int min_new = max_new;
        if (end_of_turn) min_new = 0;
        if (turn_start)  min_new = 0;
        if (turn_start)  reset_talker();

        const int tts_ctx_limit = ctx_omni->n_ctx_tts > 0 ? ctx_omni->n_ctx_tts
                                                          : (int) llama_n_ctx(ctx_omni->ctx_tts_llama);
        if (!turn_start && n_past_tts + n_cond + max_new > tts_ctx_limit) {
            print_with_timestamp("TTS thread (O5 duplex): Talker KV full (n_past_tts=%d + cond %d + %d > n_ctx_tts=%d), restarting it mid-turn\n",
                                 n_past_tts, n_cond, max_new, tts_ctx_limit);
            reset_talker();
        }

        std::vector<int> tokens;
        std::vector<int32_t> packet;
        if (ok && prefill_with_emb_tts(ctx_omni, params, cond.data(), n_cond, params->n_batch, &n_past_tts)) {
            std::vector<float> logits(num_audio_tokens);
            const float temperature = ctx_omni->tts_temperature > 0.0f ? ctx_omni->tts_temperature : 1.0f;
            for (int t = 0; t < max_new && !ctx_omni->break_event.load() &&
                            generation == ctx_omni->tts_thread_info->audio_generation.load(); t++) {
                const float * hidden = llama_get_embeddings_ith(ctx_omni->ctx_tts_llama, -1);
                if (!hidden) { ok = false; break; }
                ctx_omni->tts_w->head_code_weight->project(hidden, logits.data(), num_audio_tokens,
                                ctx_omni->tts_w->head_code_hidden_size);
                for (float & logit : logits) {
                    logit /= temperature;
                }
                if (t > 0) {
                    apply_repetition_penalty_tts(logits.data(), num_audio_tokens, tokens, repetition_penalty, 16);
                }
                if (t < min_new) logits[eos_idx] = -std::numeric_limits<float>::infinity();

                int idx;
                if (std::getenv("OMNI_TTS_GREEDY") != nullptr) {
                    idx = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
                } else {
                    idx = random_sampling_tts(logits.data(), num_audio_tokens, rng);
                }
                if (idx == eos_idx || t == max_new - 1) break;
                tokens.push_back(idx);
                packet.push_back(idx);
                const bool last_step = (t == max_new - 2);
                // Only the first unit may force a short window. Continuing units
                // can start a full window while the Talker samples the suffix.
                // Also flush the final token (25th) before Talker KV prefill so
                // turns with only kPreLookahead (3) pending tokens reach kDt (28)
                // immediately and still trigger early PCM in parallel with prefill.
                if (!turn_start && (packet.size() == omni::flow::Token2Mel::kPreLookahead || last_step)) {
                    // Keep final chunks and their tails in the same callback.
                    push_t2w(std::move(packet), false, false, end_of_turn ? 0 : 2, item->round_idx);
                    packet.clear();
                }
                if (last_step && end_of_turn) break;
                std::vector<float> emb(ctx_omni->tts_w->emb_code_weight + (size_t) idx * ctx_omni->tts_w->emb_code_hidden_size,
                                       ctx_omni->tts_w->emb_code_weight + (size_t) (idx + 1) * ctx_omni->tts_w->emb_code_hidden_size);
                if (!prefill_with_emb_tts(ctx_omni, params, emb.data(), 1, 1, &n_past_tts)) { ok = false; break; }
                // Avoid a wasted t == max_new - 1 projection/sampling iteration that always breaks.
                if (last_step) break;
            }
        } else {
            ok = false;
        }
        if (!ok) {
            LOG_ERR("TTS O5 duplex: failed to voice unit %d\n", unit_idx);
            ctx_omni->audio_failed.store(true);
            if (ctx_omni->duplex_unit_cb) {
                ctx_omni->duplex_unit_cb(-1, {}, false);
                pop_item();
                done();
                unit_idx++;
                continue;
            }
        }

        if (duplex_trace_on(ctx_omni)) {
            char name[64];
            snprintf(name, sizeof(name), "tts_cond_%04d.bin", unit_idx);
            duplex_trace_tensor(ctx_omni, name, cond.data(), cond.size());
            duplex_trace_line(ctx_omni, "{\"event\":\"tts\",\"unit\":" + std::to_string(unit_idx) +
                              ",\"cond_len\":" + std::to_string(n_cond) + ",\"min_new\":" + std::to_string(min_new) +
                              ",\"turn_start\":" + (turn_start ? "true" : "false") +
                              ",\"end_of_turn\":" + (end_of_turn ? "true" : "false") +
                              ",\"tokens\":" + duplex_trace_arr(tokens) + "}");
        }
        if (!ctx_omni->duplex_unit_cb && !item->text.empty()) {
            FILE * f = fopen((dbg_dir + "/llm_text.txt").c_str(), "a");
            if (f) { fprintf(f, "%s\n", item->text.c_str()); fclose(f); }
        }

        if (bench) {
            uint64_t h = 14695981039346656037ULL;
            for (int id : tokens) h = (h ^ uint64_t(id)) * 1099511628211ULL;
            print_with_timestamp("[speech] unit=%d count=%zu ids=%016llx\n", unit_idx, tokens.size(), (unsigned long long) h);
        }
        if (end_of_turn) reset_talker();
        // An initial unit under 10 tokens emitted no sound. Allow one short
        // window at the next unit boundary while keeping all token IDs intact.
        // Do not add playback delay when the second unit already fills a
        // regular window. A zero-token first unit still needs a retry.
        const int combined = first_pending + int(tokens.size());
        const bool retry = retry_first && first_pending >= 0 && !turn_start && !end_of_turn && ok &&
                           combined >= 10 && combined < omni::flow::Token2Mel::kDt;
        first_pending = turn_start && !end_of_turn && ok && tokens.size() < 10 ? int(tokens.size()) : -1;
        if (retry) print_with_timestamp("[speech] retry_first unit=%d\n", unit_idx);
        push_t2w(std::move(packet), end_of_turn, !end_of_turn, (turn_start || retry) ? 1 : 0, item->round_idx, retry);
        {
            auto t_now = std::chrono::high_resolution_clock::now();
            double talker_ms = std::chrono::duration<double, std::milli>(t_now - t_talker_begin).count();
            print_with_timestamp("[prof] tts unit=%d n_text=%d cond=%d n_audio=%d talker_ms=%.1f end=%d start=%d\n",
                                 unit_idx, n_text, n_cond, (int) tokens.size(), talker_ms,
                                 (int) end_of_turn, (int) turn_start);
            duplex_phase::log("talker unit=%d work=%.2f tokens=%d", unit_idx, talker_ms, int(tokens.size()));
        }

        pop_item();
        done();
        unit_idx++;
    }
    if (pool) {
        llama_detach_threadpool(talker);
        ggml_threadpool_free(pool);
    }
    print_with_timestamp("TTS thread (O5 duplex) stopped\n");
}

void tts_thread_func_duplex(struct omni_context * ctx_omni, common_params *params) {
    // TTS model state
    int tts_n_past = 0;
    std::vector<llama_token> audio_tokens;
    std::vector<llama_token> all_audio_tokens;
    std::string debug_dir = "";
    bool tts_finish = false;
    bool llm_finish = false;
    int chunk_idx = 0;
    std::string incomplete_bytes;
    
    const std::string& base_output_dir = ctx_omni->base_output_dir;
    const std::string tts_output_dir = base_output_dir + "/tts_txt";
    const std::string llm_debug_output_dir = base_output_dir + "/llm_debug";
    const std::string tts_wav_output_dir = base_output_dir + "/tts_wav";
    
    // Helper function to create directory
    auto create_dir = [](const std::string& dir_path) {
        if (!cross_platform_mkdir_p(dir_path)) {
            LOG_ERR("Failed to create output directory: %s\n", dir_path.c_str());
            return false;
        }
        return true;
    };
    
    create_dir(tts_output_dir);
    create_dir(llm_debug_output_dir);
    create_dir(tts_wav_output_dir);
    
    // TTS model constants
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    const int audio_eos_token_id = audio_bos_token_id + ((ctx_omni->tts_w && ctx_omni->tts_w->emb_code_vocab_size > 0 ? ctx_omni->tts_w->emb_code_vocab_size - 1 : 6561));
    const int text_eos_token_id = ctx_omni->tts_text_eos_token_id;
    const int num_audio_tokens = (ctx_omni->tts_w && ctx_omni->tts_w->emb_code_vocab_size > 0 ? ctx_omni->tts_w->emb_code_vocab_size : 6562);
    
    int decode_call_idx = 0;
    
    bool turn_eos_flushed = false;

    bool tts_turn_closed = true;

    print_with_timestamp("TTS thread (duplex mode) started\n");

    // Multi Round Persistent Loop
    while(ctx_omni->tts_thread_running) {
        if (!ctx_omni->tts_thread_running) {
            break;
        }
        
        if (ctx_omni->break_event.load()) {
            {
                std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
                auto& queue = ctx_omni->tts_thread_info->queue;
                while (!queue.empty()) {
                    LLMOut *llm_out = queue.front();
                    queue.pop();
                    delete llm_out;
                }
            }
            llm_finish = false;
            tts_finish = false;
            chunk_idx = 0;
            tts_n_past = 0;
            audio_tokens.clear();
            all_audio_tokens.clear();
            incomplete_bytes.clear();
            llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
            if (mem) {
                llama_memory_seq_rm(mem, 0, 0, -1);
                print_with_timestamp("TTS Duplex: break_event - cleared TTS KV cache\n");
                tts_turn_closed = true;
            }
            ctx_omni->tts_n_past_accumulated = 0;
            ctx_omni->tts_all_generated_tokens.clear();
            ctx_omni->tts_condition_saved = false;
            continue;
        }

        std::string llm_text = "";
        std::vector<llama_token> current_chunk_token_ids;
        std::vector<float> current_chunk_hidden_states;
        int current_chunk_n_embd = 0;
        
        bool accumulated_is_end_of_turn = false;
        std::optional<AudioWork<TTSThreadInfo>> work;
            
        // Wait for queue
        if (!llm_finish || (llm_finish && llm_text.empty())) {
            std::unique_lock<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
            auto& queue = ctx_omni->tts_thread_info->queue;
            ctx_omni->tts_thread_info->cv.wait(lock, [&] { 
                return !queue.empty() || !ctx_omni->tts_thread_running || ctx_omni->break_event.load(); 
            });
            
            if (ctx_omni->break_event.load()) {
                lock.unlock();
                continue;
            }
                
            if (!ctx_omni->tts_thread_running) {
                break;
            }
            
            current_chunk_token_ids.clear();
            current_chunk_hidden_states.clear();
            current_chunk_n_embd = 0;
            accumulated_is_end_of_turn = false;
            
            while (!queue.empty()) {
                LLMOut *llm_out = queue.front();
                llm_finish |= llm_out->llm_finish;
                bool item_is_eot = llm_out->is_end_of_turn;
                accumulated_is_end_of_turn |= item_is_eot;
                
                if (!ctx_omni->speek_done || ctx_omni->duplex_mode) {
                    llm_text += llm_out->text;
                    debug_dir = llm_out->debug_dir;
                }
                
                if (!llm_out->token_ids.empty() && !llm_out->hidden_states.empty()) {
                    current_chunk_token_ids.insert(current_chunk_token_ids.end(), 
                                                   llm_out->token_ids.begin(), 
                                                   llm_out->token_ids.end());
                    current_chunk_hidden_states.insert(current_chunk_hidden_states.end(), 
                                                       llm_out->hidden_states.begin(), 
                                                       llm_out->hidden_states.end());
                    current_chunk_n_embd = llm_out->n_embd;
                }
                delete llm_out;
                queue.pop();
                
                if (item_is_eot || (ctx_omni->version == omni::OmniVersion::O5 && llm_finish)) {
                    break;
                }
            }
            work.emplace(*ctx_omni->tts_thread_info);
            lock.unlock();
            ctx_omni->tts_thread_info->cv.notify_all();
            
            print_with_timestamp("TTS Duplex: after queue - speek_done=%d, llm_finish=%d, token_ids.size=%zu, is_end_of_turn=%d, llm_text.len=%zu\n",
                                ctx_omni->speek_done ? 1 : 0,
                                llm_finish ? 1 : 0,
                                current_chunk_token_ids.size(),
                                accumulated_is_end_of_turn ? 1 : 0,
                                llm_text.size());
            
            if (ctx_omni->speek_done && llm_finish) {
                if (ctx_omni->duplex_mode && !current_chunk_token_ids.empty()) {
                    if (chunk_idx > 0 && tts_turn_closed) {
                        chunk_idx = 0;
                        tts_n_past = 0;
                        audio_tokens.clear();
                        llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
                        if (mem) {
                            llama_memory_seq_rm(mem, 0, 0, -1);
                        }
                        ctx_omni->tts_n_past_accumulated = 0;
                        ctx_omni->tts_all_generated_tokens.clear();
                        ctx_omni->tts_condition_saved = false;
                    }
                    ctx_omni->speek_done = false;
                } else if (ctx_omni->duplex_mode && accumulated_is_end_of_turn) {
                    ctx_omni->speek_done = false;
                    print_with_timestamp("TTS Duplex: is_end_of_turn=true, will call TTS to flush buffer\n");
                } else {
                    decode_call_idx++;
                    llm_finish = false;
                    llm_text.clear();
                    
                    if (ctx_omni->t2w_thread_info) {
                        T2WOut *t2w_out = new T2WOut();
                        t2w_out->audio_tokens.clear();
                        t2w_out->is_final = false;
                        t2w_out->is_chunk_end = true;
                        t2w_out->round_idx = ctx_omni->simplex_round_idx;
                        {
                            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                            ctx_omni->t2w_thread_info->queue.push(t2w_out);
                        }
                        ctx_omni->t2w_thread_info->cv.notify_one();
                    }
                    continue;
                }
            }
        }
            
        std::string& response = llm_text;
        if (!incomplete_bytes.empty()) {
            response = incomplete_bytes + response;
            incomplete_bytes.clear();
        }
        size_t incomplete_len = findIncompleteUtf8(response);
        if (incomplete_len > 0) {
            incomplete_bytes = response.substr(response.size() - incomplete_len, incomplete_len);
            response = response.substr(0, response.size() - incomplete_len);
        }
        
        // Skip empty responses
        if (response.empty() && !llm_finish) {
            if (ctx_omni->speek_done) {
                llm_finish = false;
                if (ctx_omni->duplex_mode && !accumulated_is_end_of_turn) {
                } else {
                    chunk_idx = 0;
                    tts_n_past = 0;
                    audio_tokens.clear();
                    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
                    if (mem) {
                        llama_memory_seq_rm(mem, 0, 0, -1);
                    }
                    ctx_omni->tts_n_past_accumulated = 0;
                    ctx_omni->tts_all_generated_tokens.clear();
                    ctx_omni->tts_condition_saved = false;
                }
            }
            continue;
        }
            
        // Tokenize text input
        std::vector<llama_token> text_tokens = common_tokenize(ctx_omni->ctx_tts_llama, response, false, true);
        
        if (text_tokens.empty() && !llm_finish) {
            continue;
        }
        
        // Handle empty final chunk
        if (text_tokens.empty() && response.empty() && llm_finish) {
            ctx_omni->speek_done = true;
            ctx_omni->warmup_done = true;
            ctx_omni->speek_cv.notify_all();
            
            if (ctx_omni->duplex_mode && !accumulated_is_end_of_turn) {
                // LISTEN/CHUNK_EOS
                if (ctx_omni->t2w_thread_info) {
                    T2WOut *t2w_out = new T2WOut();
                    t2w_out->audio_tokens.clear();
                    t2w_out->is_final = false;
                    t2w_out->is_chunk_end = true;
                    t2w_out->round_idx = ctx_omni->simplex_round_idx;
                    {
                        std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                        ctx_omni->t2w_thread_info->queue.push(t2w_out);
                    }
                    ctx_omni->t2w_thread_info->cv.notify_one();
                }
                tts_finish = false;
                llm_finish = false;
                continue;
            } else if (ctx_omni->duplex_mode && accumulated_is_end_of_turn) {
                print_with_timestamp("TTS Duplex: empty final chunk but is_end_of_turn=true, will call TTS to flush buffer\n");
            } else {
                if (ctx_omni->t2w_thread_info) {
                    T2WOut *t2w_out = new T2WOut();
                    t2w_out->audio_tokens.clear();
                    t2w_out->is_final = true;
                    t2w_out->is_chunk_end = false;
                    t2w_out->round_idx = ctx_omni->simplex_round_idx;
                    {
                        std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                        ctx_omni->t2w_thread_info->queue.push(t2w_out);
                    }
                    ctx_omni->t2w_thread_info->cv.notify_one();
                }
                tts_finish = false;
                llm_finish = false;
                chunk_idx = 0;
                tts_n_past = 0;
                audio_tokens.clear();
                llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
                if (mem && !ctx_omni->duplex_mode) {
                    llama_memory_seq_rm(mem, 0, 0, -1);
                }
                ctx_omni->tts_n_past_accumulated = 0;
                ctx_omni->tts_all_generated_tokens.clear();
                ctx_omni->tts_condition_saved = false;
                continue;
            }
        }
        
        // Check for LLM data
        bool has_llm_data = (!current_chunk_token_ids.empty() && !current_chunk_hidden_states.empty() && current_chunk_n_embd > 0);
        
        if (has_llm_data) {
            int current_chunk_idx = chunk_idx;
            
            if (turn_eos_flushed) {
                turn_eos_flushed = false;
            }
            
            print_with_timestamp("TTS Duplex: processing chunk_idx=%d, n_tokens=%zu, is_end_of_turn=%d\n",
                                chunk_idx, current_chunk_token_ids.size(), accumulated_is_end_of_turn ? 1 : 0);
            tts_turn_closed = accumulated_is_end_of_turn;
            
            if (current_chunk_n_embd <= 0 || current_chunk_n_embd > 16384) {
                LOG_ERR("TTS Duplex: invalid current_chunk_n_embd=%d\n", current_chunk_n_embd);
                continue;
            }
            
            size_t expected_hidden_size = current_chunk_token_ids.size() * current_chunk_n_embd;
            if (current_chunk_hidden_states.size() != expected_hidden_size) {
                LOG_ERR("TTS Duplex: hidden_states size mismatch\n");
                continue;
            }
            
            // Filter special tokens
            int n_tokens_orig = (int)(current_chunk_hidden_states.size() / current_chunk_n_embd);
            std::vector<llama_token> filtered_token_ids = current_chunk_token_ids;
            std::vector<float> filtered_hidden_states = current_chunk_hidden_states;
            filter_special_tokens(ctx_omni, filtered_token_ids, filtered_hidden_states, current_chunk_n_embd);
            int n_tokens_filtered = (int)(filtered_hidden_states.size() / current_chunk_n_embd);
            
            if (n_tokens_filtered <= 0) {
                continue;
            }
            
            // Compute merged embeddings
            const int tts_n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
            std::vector<float> merged_embeddings;
            bool merged_success = false;
            
            if (ctx_omni->tts_w && ctx_omni->tts_w->emb_text_weight && ctx_omni->tts_w->projector_semantic_linear1_weight) {
                // Step 1: emb_text
                std::vector<float> llm_embeds(n_tokens_filtered * tts_n_embd, 0.0f);
                bool emb_text_success = true;
                for (int i = 0; i < n_tokens_filtered; i++) {
                    if (!tts_emb_text(ctx_omni, filtered_token_ids[i], llm_embeds.data() + i * tts_n_embd, tts_n_embd)) {
                        emb_text_success = false;
                        break;
                    }
                }
                
                if (emb_text_success) {
                    // Step 2: projector_semantic
                    std::vector<float> projected_hidden(n_tokens_filtered * tts_n_embd, 0.0f);
                    bool projector_success = tts_projector_semantic(ctx_omni, filtered_hidden_states.data(),
                                                                     n_tokens_filtered, current_chunk_n_embd,
                                                                     projected_hidden.data(), tts_n_embd);
                    
                    if (projector_success) {
                        // Step 3: Normalize
                        normalize_l2_per_token(projected_hidden.data(), n_tokens_filtered, tts_n_embd);
                        
                        // Step 4: Merge
                        size_t merge_size = (size_t)n_tokens_filtered * tts_n_embd;
                        merged_embeddings.resize(merge_size);
                        for (size_t i = 0; i < merge_size; i++) {
                            merged_embeddings[i] = llm_embeds[i] + projected_hidden[i];
                        }
                        
                        merged_success = true;
                    }
                }
            }
            
            // Save LLM debug data: text, token_ids, hidden_states, and merged embeddings
            {
                {
                    std::string clean_text = llm_text;
                    size_t pos = 0;
                    while ((pos = clean_text.find("[[")) != std::string::npos) {
                        size_t end_pos = clean_text.find("]]", pos);
                        if (end_pos != std::string::npos) {
                            clean_text.erase(pos, end_pos - pos + 2);
                        } else {
                            break;
                        }
                    }
                    while (clean_text.find("  ") != std::string::npos) {
                        size_t space_pos = clean_text.find("  ");
                        clean_text.erase(space_pos, 1);
                    }
                    while (!clean_text.empty() && clean_text[0] == ' ') clean_text.erase(0, 1);
                    while (!clean_text.empty() && clean_text.back() == ' ') clean_text.pop_back();
                    
                    if (!clean_text.empty()) {
                        std::string text_file = llm_debug_output_dir + "/llm_text.txt";
                        FILE *f_text = fopen(text_file.c_str(), "a");
                        if (f_text) {
                            fprintf(f_text, "%s\n", clean_text.c_str());
                            fclose(f_text);
                        }
                    }
                    decode_call_idx++;
                }
                
                std::string token_ids_file = llm_debug_output_dir + "/llm_token_ids.txt";
                FILE *f_tokens = fopen(token_ids_file.c_str(), "a");
                if (f_tokens) {
                    fprintf(f_tokens, "[chunk_%d] ", current_chunk_idx);
                    for (size_t i = 0; i < current_chunk_token_ids.size(); ++i) {
                        fprintf(f_tokens, "%d", current_chunk_token_ids[i]);
                        if (i < current_chunk_token_ids.size() - 1) fprintf(f_tokens, " ");
                    }
                    fprintf(f_tokens, "\n");
                    fclose(f_tokens);
                }
                
                int n_tokens_orig = (int)(current_chunk_hidden_states.size() / current_chunk_n_embd);
                std::string hidden_txt_file = llm_debug_output_dir + "/llm_hidden_states.txt";
                FILE *f_hidden_txt = fopen(hidden_txt_file.c_str(), "a");
                if (f_hidden_txt) {
                    fprintf(f_hidden_txt, "[chunk_%d] Hidden States (shape: [%d, %d]):\n", current_chunk_idx, n_tokens_orig, current_chunk_n_embd);
                    for (int i = 0; i < n_tokens_orig; ++i) {
                        fprintf(f_hidden_txt, "  Token %d: %.6f %.6f %.6f ... (first 3 values)\n", i,
                                current_chunk_hidden_states[i * current_chunk_n_embd + 0],
                                current_chunk_hidden_states[i * current_chunk_n_embd + 1],
                                current_chunk_hidden_states[i * current_chunk_n_embd + 2]);
                    }
                    fclose(f_hidden_txt);
                }
                
                if (merged_success && !merged_embeddings.empty()) {
                    std::string merged_txt_file = llm_debug_output_dir + "/merged_embeddings.txt";
                    FILE *f_merged_txt = fopen(merged_txt_file.c_str(), "a");
                    if (f_merged_txt) {
                        fprintf(f_merged_txt, "[chunk_%d] Merged Embeddings (shape: [%d, %d]):\n", current_chunk_idx, n_tokens_filtered, tts_n_embd);
                        for (int i = 0; i < n_tokens_filtered; ++i) {
                            fprintf(f_merged_txt, "  Token %d: %.6f %.6f %.6f ... (first 3 values)\n", i,
                                    merged_embeddings[i * tts_n_embd + 0],
                                    merged_embeddings[i * tts_n_embd + 1],
                                    merged_embeddings[i * tts_n_embd + 2]);
                        }
                        fclose(f_merged_txt);
                    }
                }
            }
            
            // Generate audio tokens using duplex version
            bool should_call_tts = (merged_success && !merged_embeddings.empty()) || 
                                   (accumulated_is_end_of_turn && ctx_omni->duplex_mode);
            
            if (should_call_tts) {
                std::vector<int32_t> audio_tokens_out;
                bool is_end_of_turn = accumulated_is_end_of_turn;
                
                if (merged_embeddings.empty() && is_end_of_turn) {
                    print_with_timestamp("TTS Duplex: is_end_of_turn=true with empty embeddings, calling TTS to flush\n");
                    n_tokens_filtered = 0;
                }
                
                bool tts_gen_success = generate_audio_tokens_local(ctx_omni, params, merged_embeddings,
                                                n_tokens_filtered, tts_n_embd, current_chunk_idx,
                                                audio_tokens_out, is_end_of_turn, tts_wav_output_dir);
                
                if (tts_gen_success) {
                    all_audio_tokens.insert(all_audio_tokens.end(), audio_tokens_out.begin(), audio_tokens_out.end());
                    
                    if (is_end_of_turn && ctx_omni->duplex_mode) {
                        turn_eos_flushed = true;
                    }
                }
            }
            
            ++chunk_idx;
            llm_text.clear();
            response.clear();
            
            // Handle final chunk
            if (llm_finish) {
                tts_finish = true;
                ctx_omni->speek_done = true;
                ctx_omni->warmup_done = true;
                ctx_omni->speek_cv.notify_all();
                
#if !TARGET_OS_IPHONE
    #if !TARGET_OS_IPHONE
            merge_wav_files(tts_wav_output_dir, chunk_idx + 1);
#endif
#endif
                
                if (ctx_omni->duplex_mode && !accumulated_is_end_of_turn) {
                    if (ctx_omni->t2w_thread_info &&
                        (ctx_omni->version == omni::OmniVersion::O45 || !should_call_tts)) {
                        T2WOut *t2w_out = new T2WOut();
                        t2w_out->audio_tokens.clear();
                        t2w_out->is_final = false;
                        t2w_out->is_chunk_end = true;
                        t2w_out->round_idx = ctx_omni->simplex_round_idx;
                        {
                            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                            ctx_omni->t2w_thread_info->queue.push(t2w_out);
                        }
                        ctx_omni->t2w_thread_info->cv.notify_one();
                    }
                    llm_finish = false;
                    tts_finish = false;
                } else {
                    tts_turn_closed = true;
                    if (ctx_omni->t2w_thread_info && !turn_eos_flushed) {
                        T2WOut *t2w_out = new T2WOut();
                        t2w_out->audio_tokens.clear();
                        t2w_out->is_final = true;
                        t2w_out->round_idx = ctx_omni->simplex_round_idx;
                        {
                            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                            ctx_omni->t2w_thread_info->queue.push(t2w_out);
                        }
                        ctx_omni->t2w_thread_info->cv.notify_one();
                    }
                    llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
                    if (mem) {
                        llama_memory_seq_rm(mem, 0, 0, -1);
                    }
                    ctx_omni->tts_n_past_accumulated = 0;
                    ctx_omni->tts_all_generated_tokens.clear();
                    ctx_omni->tts_condition_saved = false;
                    tts_n_past = 0;
                    audio_tokens.clear();
                    all_audio_tokens.clear();
                    llm_finish = false;
                    tts_finish = false;
                }
            }
            continue;
        } else if (ctx_omni->duplex_mode && accumulated_is_end_of_turn && llm_finish) {
            tts_turn_closed = true;
            if (turn_eos_flushed) {
                print_with_timestamp("TTS Duplex: turn_eos already flushed, skipping TTS generation\n");
            } else {
                print_with_timestamp("TTS Duplex: no LLM data but is_end_of_turn=true, calling TTS to flush buffer\n");
                
                const int tts_n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
                std::vector<float> empty_embeddings;
                std::vector<int32_t> audio_tokens_out;
                int n_tokens_for_tts = 0;
                int current_chunk_idx = chunk_idx;
                
                bool tts_gen_success = generate_audio_tokens_local(ctx_omni, params, empty_embeddings,
                                                n_tokens_for_tts, tts_n_embd, current_chunk_idx,
                                                    audio_tokens_out, true, tts_wav_output_dir);
                
                if (tts_gen_success) {
                    all_audio_tokens.insert(all_audio_tokens.end(), audio_tokens_out.begin(), audio_tokens_out.end());
                } else {
                    if (ctx_omni->t2w_thread_info) {
                        T2WOut *t2w_out = new T2WOut();
                        t2w_out->audio_tokens.clear();
                        t2w_out->is_final = true;
                        t2w_out->is_chunk_end = false;
                        t2w_out->round_idx = ctx_omni->simplex_round_idx;
                        {
                            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                            ctx_omni->t2w_thread_info->queue.push(t2w_out);
                        }
                        ctx_omni->t2w_thread_info->cv.notify_one();
                    }
                }
                
                turn_eos_flushed = true;
            }
            
#if !TARGET_OS_IPHONE
            merge_wav_files(tts_wav_output_dir, chunk_idx + 1);
#endif
            llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
            if (mem) {
                llama_memory_seq_rm(mem, 0, 0, -1);
            }
            ctx_omni->tts_n_past_accumulated = 0;
            ctx_omni->tts_all_generated_tokens.clear();
            ctx_omni->tts_condition_saved = false;
            tts_n_past = 0;
            audio_tokens.clear();
            all_audio_tokens.clear();
            llm_finish = false;
            tts_finish = false;
            ctx_omni->speek_done = true;
            ctx_omni->warmup_done = true;
            ctx_omni->speek_cv.notify_all();
            
            llm_text.clear();
            response.clear();
            continue;
        } else {
            llm_text.clear();
            response.clear();
            continue;
        }
    }
    
    print_with_timestamp("TTS thread (duplex mode) stopped\n");
}

void tts_thread_func(struct omni_context * ctx_omni, common_params *params) {
    // TTS model state
    int tts_n_past = 0;  // TTS model's n_past counter
    std::vector<llama_token> audio_tokens;  // Collected audio tokens
    std::vector<llama_token> all_audio_tokens;  // All audio tokens collected across all chunks
    std::string debug_dir = "";
    bool tts_finish = false;
    bool llm_finish = false;
    int chunk_idx = 0;
    std::string incomplete_bytes;
    
    const std::string& base_output_dir = ctx_omni->base_output_dir;
    
    // Helper function to create directory
    struct stat info;
    auto create_dir = [](const std::string& dir_path) {
        struct stat info;
        if (stat(dir_path.c_str(), &info) != 0) {
            // Directory doesn't exist, try to create it
            if (!cross_platform_mkdir_p(dir_path)) {
                LOG_ERR("Failed to create output directory: %s\n", dir_path.c_str());
                return false;
            }
            return true;
        } else if (!(info.st_mode & S_IFDIR)) {
            LOG_ERR("Output path exists but is not a directory: %s\n", dir_path.c_str());
            return false;
        }
        return true;
    };
    
    auto get_round_output_dir = [&]() -> std::string {
        if (!ctx_omni->duplex_mode) {
            char round_dir[512];
            snprintf(round_dir, sizeof(round_dir), "%s/round_%03d", base_output_dir.c_str(), ctx_omni->simplex_round_idx.load());
            return std::string(round_dir);
        } else {
            return base_output_dir;
        }
    };
    
    std::string current_round_dir = get_round_output_dir();
    std::string tts_output_dir = current_round_dir + "/tts_txt";
    std::string llm_debug_output_dir = current_round_dir + "/llm_debug";
    std::string tts_wav_output_dir = current_round_dir + "/tts_wav";
    
    int last_created_round_idx = -1;
    
    auto update_output_dirs = [&]() {
        current_round_dir = get_round_output_dir();
        tts_output_dir = current_round_dir + "/tts_txt";
        llm_debug_output_dir = current_round_dir + "/llm_debug";
        tts_wav_output_dir = current_round_dir + "/tts_wav";
        
        if (ctx_omni->simplex_round_idx != last_created_round_idx || ctx_omni->duplex_mode) {
            create_dir(tts_output_dir);
            create_dir(llm_debug_output_dir);
            create_dir(tts_wav_output_dir);
            last_created_round_idx = ctx_omni->simplex_round_idx;
            
            if (!ctx_omni->duplex_mode) {
                print_with_timestamp("TTS: create simplex output dir: %s\n", current_round_dir.c_str());
            }
        }
    };
    
    update_output_dirs();
    
    // TTS model constants from config.json
    const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
    // Audio EOS token: relative index 6561, absolute ID = 151687 + 6561 = 158248
    const int audio_eos_token_id = audio_bos_token_id + ((ctx_omni->tts_w && ctx_omni->tts_w->emb_code_vocab_size > 0 ? ctx_omni->tts_w->emb_code_vocab_size - 1 : 6561));  // 158248
    const int text_eos_token_id = ctx_omni->tts_text_eos_token_id;
    const int num_audio_tokens = (ctx_omni->tts_w && ctx_omni->tts_w->emb_code_vocab_size > 0 ? ctx_omni->tts_w->emb_code_vocab_size : 6562);
    const int max_audio_tokens = 1000;  // Maximum audio tokens to generate per text chunk
    
    // WAV timing log file (will be created in current round directory)
    auto create_wav_timing_file = [&]() {
        std::string wav_timing_file = tts_wav_output_dir + "/wav_timing.txt";
        FILE* f_timing = fopen(wav_timing_file.c_str(), "w");
        if (f_timing) {
            fprintf(f_timing, "# WAV file generation timing log\n");
            fprintf(f_timing, "# Format: chunk_index, elapsed_time_ms (since stream_decode start), file_size_bytes, request_duration_ms\n");
            fprintf(f_timing, "# Time 0 is when stream_decode() function starts\n");
            fclose(f_timing);
        }
    };
    create_wav_timing_file();

    print_with_timestamp("TTS thread started\n");

    bool break_round_incremented = false;

    // Multi Round Persistent Loop
    while(ctx_omni->tts_thread_running) {
        
        if (!ctx_omni->tts_thread_running) {
            break;
        }
        
        if (ctx_omni->break_event.load()) {
            {
                std::lock_guard<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
                auto& queue = ctx_omni->tts_thread_info->queue;
                while (!queue.empty()) {
                    LLMOut *llm_out = queue.front();
                    queue.pop();
                    delete llm_out;
                }
            }
            
            // Simplex mode: advance round_idx once on interruption.
            if (!ctx_omni->duplex_mode && !break_round_incremented) {
                ctx_omni->simplex_round_idx++;
                // wav_turn_base is advanced by the T2W thread on interruption.

                break_round_incremented = true;
                print_with_timestamp("TTS: interrupt, next round_idx=%d\n", ctx_omni->simplex_round_idx.load());
            }
            
            llm_finish = false;
            tts_finish = false;
            chunk_idx = 0;
            tts_n_past = 0;
            audio_tokens.clear();
            all_audio_tokens.clear();
            incomplete_bytes.clear();
            ctx_omni->tts_n_past_accumulated = 0;
            ctx_omni->tts_all_generated_tokens.clear();
            ctx_omni->tts_condition_saved = false;
            continue;
        }
        
        if (break_round_incremented && !ctx_omni->break_event.load()) {
            break_round_incremented = false;
        }

        std::string llm_text = "";
        std::vector<llama_token> current_chunk_token_ids;
        std::vector<float> current_chunk_hidden_states;
        int current_chunk_n_embd = 0;
            
        std::optional<AudioWork<TTSThreadInfo>> work;
        // Always wait for queue if not finished, or if finished but need to reset state
        if (!llm_finish || (llm_finish && llm_text.empty())) {
            std::unique_lock<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
                
            auto& queue = ctx_omni->tts_thread_info->queue;
            ctx_omni->tts_thread_info->cv.wait(lock, [&] { 
                return !queue.empty() || !ctx_omni->tts_thread_running || ctx_omni->break_event.load(); 
            });
            
            if (ctx_omni->break_event.load()) {
                lock.unlock();
                continue;
            }
                
            if (!ctx_omni->tts_thread_running) {
                break;
            }
            // 
            if (!queue.empty()) {
                LLMOut *llm_out = queue.front();
                llm_finish |= llm_out->llm_finish;
                if (!ctx_omni->speek_done || ctx_omni->duplex_mode) {
                    llm_text = llm_out->text;
                    debug_dir = llm_out->debug_dir;
                }
                if (!llm_out->token_ids.empty() && !llm_out->hidden_states.empty()) {
                    current_chunk_token_ids = llm_out->token_ids;
                    current_chunk_hidden_states = llm_out->hidden_states;
                    current_chunk_n_embd = llm_out->n_embd;
                    
                    std::string token_ids_str = "";
                    for (size_t i = 0; i < current_chunk_token_ids.size() && i < 20; i++) {
                        token_ids_str += std::to_string(current_chunk_token_ids[i]);
                        if (i < current_chunk_token_ids.size() - 1 && i < 19) token_ids_str += " ";
                    }
                    if (current_chunk_token_ids.size() > 20) token_ids_str += "...";
                    
                    print_with_timestamp("TTS<-LLM: chunk_idx=%d, text='%s', n_tokens=%zu, hidden_size=%zu, token_ids=[%s]\n",
                                        chunk_idx,
                                        llm_text.c_str(),
                                        current_chunk_token_ids.size(),
                                        current_chunk_hidden_states.size(),
                                        token_ids_str.c_str());
                }
                delete llm_out;
                queue.pop();
                work.emplace(*ctx_omni->tts_thread_info);
            }
            lock.unlock();
            ctx_omni->tts_thread_info->cv.notify_all();
            
            print_with_timestamp("TTS: after queue pop - speek_done=%d, llm_finish=%d, llm_text.empty=%d, token_ids.size=%zu\n",
                                ctx_omni->speek_done.load() ? 1 : 0, llm_finish, llm_text.empty(), current_chunk_token_ids.size());
            
            // If speek_done is true but we received llm_finish=true, handle state transition
            if (ctx_omni->speek_done && llm_finish) {
                print_with_timestamp("TTS: speek_done=true and llm_finish=true, resetting state for next round\n");
                if (ctx_omni->duplex_mode && !current_chunk_token_ids.empty()) {
                    ctx_omni->speek_done = false;
                } else {
                    llm_finish = false;
                    llm_text.clear();
                    chunk_idx = 0;
                    tts_n_past = 0;
                    audio_tokens.clear();
                    ctx_omni->tts_n_past_accumulated = 0;
                    ctx_omni->tts_all_generated_tokens.clear();
                    ctx_omni->tts_condition_saved = false;
                    continue;  // Skip processing and wait for next input
                }
            }
        }
            
        std::string& response = llm_text;
        if (!incomplete_bytes.empty()) {
            print_with_timestamp("TTS: prepending incomplete_bytes (len=%zu) to response (len=%zu)\n", 
                                incomplete_bytes.length(), response.length());
            response = incomplete_bytes + response;
            incomplete_bytes.clear();
        }
        size_t incomplete_len = findIncompleteUtf8(response);
        if (incomplete_len > 0) {
            print_with_timestamp("TTS: detected incomplete UTF-8 sequence at end: incomplete_len=%zu, response_len=%zu\n", 
                                incomplete_len, response.length());
            incomplete_bytes = response.substr(response.size() - incomplete_len, incomplete_len);
            response = response.substr(0, response.size() - incomplete_len);
            print_with_timestamp("TTS: after truncation: response_len=%zu, incomplete_bytes_len=%zu\n", 
                                response.length(), incomplete_bytes.length());
        } else {
            incomplete_bytes.clear();
        }
        
        print_with_timestamp("TTS: before empty check - response.empty=%d, response='%s', llm_finish=%d\n",
                            response.empty(), response.substr(0, 50).c_str(), llm_finish);
        
        // Skip empty responses (but allow processing if llm_finish is true to handle end of generation)
        if (response.empty() && !llm_finish) {
            // If speek_done is true but we're still getting empty responses, just continue waiting
            // Don't reset speek_done here - let stream_prefill reset it after it wakes up
            if (ctx_omni->speek_done) {
                print_with_timestamp("TTS: speek_done=true with empty response, keeping state (waiting for stream_prefill)\n");
                llm_finish = false;
                chunk_idx = 0;
                tts_n_past = 0;
                audio_tokens.clear();
                ctx_omni->tts_n_past_accumulated = 0;
                ctx_omni->tts_all_generated_tokens.clear();
                ctx_omni->tts_condition_saved = false;
            }
            continue;
        }
        fflush(stdout);
            
        if (response.empty() && llm_finish) {
            print_with_timestamp("TTS: received llm_finish=true with no data, finalizing (tts_token_buffer=%zu)\n",
                                ctx_omni->tts_token_buffer.size());
            
            if (ctx_omni->t2w_thread_info && !ctx_omni->tts_token_buffer.empty()) {
                T2WOut *t2w_out = new T2WOut();
                t2w_out->audio_tokens.assign(ctx_omni->tts_token_buffer.begin(), 
                                             ctx_omni->tts_token_buffer.end());
                t2w_out->is_final = false;
                t2w_out->round_idx = ctx_omni->simplex_round_idx;
                {
                    std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                    ctx_omni->t2w_thread_info->queue.push(t2w_out);
                }
                ctx_omni->t2w_thread_info->cv.notify_one();
                print_with_timestamp("TTS: flushed %zu remaining tokens from tts_token_buffer\n", 
                                    ctx_omni->tts_token_buffer.size());
                ctx_omni->tts_token_buffer.clear();
            }
            
            // Send is_final=true so T2W writes generation_done.flag.
            if (ctx_omni->t2w_thread_info) {
                int current_round_idx = ctx_omni->simplex_round_idx;
                
                // Simplex mode: advance round_idx.
                if (!ctx_omni->duplex_mode) {
                    ctx_omni->simplex_round_idx++;
                    print_with_timestamp("TTS: simplex round done, next round_idx=%d\n", ctx_omni->simplex_round_idx.load());
                }
                
                T2WOut *t2w_final = new T2WOut();
                t2w_final->audio_tokens.clear();
                t2w_final->is_final = true;
                t2w_final->round_idx = current_round_idx;
                {
                    std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                    ctx_omni->t2w_thread_info->queue.push(t2w_final);
                }
                ctx_omni->t2w_thread_info->cv.notify_one();
                print_with_timestamp("TTS: sent is_final=true to T2W (llm_finish with no data)\n");
            }
            
            ctx_omni->speek_done = true;
            ctx_omni->warmup_done = true;
            ctx_omni->speek_cv.notify_all();
            print_with_timestamp("TTS: finished processing all chunks (llm_finish with no data path)\n");
            tts_finish = false;
            llm_finish = false;
            chunk_idx = 0;
            tts_n_past = 0;
            audio_tokens.clear();
            ctx_omni->tts_n_past_accumulated = 0;
            ctx_omni->tts_all_generated_tokens.clear();
            ctx_omni->tts_condition_saved = false;
            continue;
        }
        
        //      hidden_embeds = self.tts.projector_semantic(output.last_hidden_states)
        fflush(stdout);
        
        print_with_timestamp("TTS: DEBUG before has_llm_data - token_ids.size=%zu, hidden_states.size=%zu, n_embd=%d\n",
                            current_chunk_token_ids.size(), current_chunk_hidden_states.size(), current_chunk_n_embd);
        
        bool has_llm_data = (!current_chunk_token_ids.empty() && !current_chunk_hidden_states.empty() && current_chunk_n_embd > 0);
        
        
        print_with_timestamp("TTS: has_llm_data=%d, token_ids=%zu, hidden_states=%zu, n_embd=%d, llm_finish=%d\n",
                             has_llm_data, current_chunk_token_ids.size(), 
                             current_chunk_hidden_states.size(), current_chunk_n_embd, llm_finish);
        
        // if (has_llm_data) {
        //     for (size_t i = 0; i < current_chunk_token_ids.size(); i++) {
        //     }
            
        //     for (size_t i = 0; i < current_chunk_token_ids.size(); i++) {
        //         size_t offset = i * current_chunk_n_embd;
        //     }
        // }
        
        if (has_llm_data) {
            if (chunk_idx == 0 && !ctx_omni->duplex_mode) {
                update_output_dirs();
                create_wav_timing_file();
            }
            
            // Save current chunk_idx to ensure consistent directory naming
            // This is important because chunk_idx will be incremented after processing
            int current_chunk_idx = chunk_idx;
            
            if (current_chunk_n_embd <= 0 || current_chunk_n_embd > 16384) {
                LOG_ERR("TTS: invalid current_chunk_n_embd=%d, skipping chunk %d\n", 
                        current_chunk_n_embd, current_chunk_idx);
                continue;
            }
            
            if (current_chunk_hidden_states.size() > 100000000) {
                LOG_ERR("TTS: hidden_states size too large (%zu), possible corruption, skipping chunk %d\n", 
                        current_chunk_hidden_states.size(), current_chunk_idx);
                continue;
            }
            
            size_t expected_hidden_size = current_chunk_token_ids.size() * current_chunk_n_embd;
            if (current_chunk_hidden_states.size() != expected_hidden_size) {
                LOG_ERR("TTS: hidden_states size mismatch: got %zu, expected %zu (tokens=%zu * n_embd=%d), skipping chunk %d\n",
                        current_chunk_hidden_states.size(), expected_hidden_size, 
                        current_chunk_token_ids.size(), current_chunk_n_embd, current_chunk_idx);
                continue;
            }
            
            // CRITICAL FIX: Filter special tokens before computing merged_embeddings
            // This ensures merged_embeddings match Python's computation (which filters tokens)
            // Note: We keep original data for saving debug files, but use filtered data for merged_embeddings
            int n_tokens_orig = (int)(current_chunk_hidden_states.size() / current_chunk_n_embd);
            
            std::vector<llama_token> filtered_token_ids = current_chunk_token_ids;
            std::vector<float> filtered_hidden_states = current_chunk_hidden_states;
            filter_special_tokens(ctx_omni, filtered_token_ids, filtered_hidden_states, current_chunk_n_embd);
            
            int n_tokens_filtered = (int)(filtered_hidden_states.size() / current_chunk_n_embd);
            
            print_with_timestamp("TTS: n_tokens_orig=%d, n_tokens_filtered=%d (filtered %d special tokens)\n",
                                 n_tokens_orig, n_tokens_filtered, n_tokens_orig - n_tokens_filtered);
            
            
            
            if (n_tokens_filtered <= 0) {
                LOG_WRN("TTS: all tokens filtered out, skipping chunk %d\n", current_chunk_idx);
                continue;
            }
            
            // Compute merged embeddings (llm_embeds + projected_hidden) for saving
            // This matches Python implementation: tts_embeds = llm_embeds + hidden_embeds
            // IMPORTANT: Use filtered data to match Python's behavior
            const int tts_n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
            std::vector<float> merged_embeddings;
            bool merged_success = false;
            
            bool is_final_text_chunk = llm_finish;
            
            if (ctx_omni->tts_w && ctx_omni->tts_w->emb_text_weight && ctx_omni->projector.initialized) {
                if (!ctx_omni->tts_condition_graph.initialized) {
                    tts_condition_graph_init(ctx_omni);
                }

                int graph_tts_n_embd = 0;
                if (ctx_omni->tts_condition_graph.initialized &&
                    tts_condition_graph_forward(ctx_omni,
                                                filtered_token_ids.data(),
                                                filtered_hidden_states.data(),
                                                n_tokens_filtered,
                                                current_chunk_n_embd,
                                                merged_embeddings,
                                                graph_tts_n_embd)) {
                    if (graph_tts_n_embd == tts_n_embd) {
                        merged_success = true;
                    } else {
                        LOG_ERR("TTS: condition graph tts_n_embd mismatch: got %d, expected %d\n",
                                graph_tts_n_embd, tts_n_embd);
                        merged_embeddings.clear();
                    }
                } else {
                    print_with_timestamp("TTS: WARNING - condition graph failed, skipping merged embedding computation\n");
                }
            } else {
                print_with_timestamp("TTS: WARNING - TTS condition graph weights not loaded, skipping merged embedding computation\n");
            }
            
            // Save LLM debug data: text, token_ids, hidden_states, and merged embeddings
            {
                // Create chunk-specific directory
                std::string chunk_dir = llm_debug_output_dir + "/chunk_" + std::to_string(current_chunk_idx);
                create_dir(chunk_dir);
                
                // 1. Save LLM text output
                std::string text_file = chunk_dir + "/llm_text.txt";
                FILE *f_text = fopen(text_file.c_str(), "w");
                if (f_text) {
                    fprintf(f_text, "%s", response.c_str());
                    fclose(f_text);
                }
                
                // 2. Save LLM token IDs (original, before filtering)
                std::string token_ids_file = chunk_dir + "/llm_token_ids.txt";
                FILE *f_tokens = fopen(token_ids_file.c_str(), "w");
                if (f_tokens) {
                    for (size_t i = 0; i < current_chunk_token_ids.size(); ++i) {
                        fprintf(f_tokens, "%d", current_chunk_token_ids[i]);
                        if (i < current_chunk_token_ids.size() - 1) fprintf(f_tokens, " ");
                    }
                    fprintf(f_tokens, "\n");
                    fclose(f_tokens);
                }
                
                // 3. Save LLM hidden states (binary format, original before filtering)
                std::string hidden_file = chunk_dir + "/llm_hidden_states.bin";
                FILE *f_hidden = fopen(hidden_file.c_str(), "wb");
                if (f_hidden) {
                    // Write header: n_tokens, n_embd
                    int32_t header[2] = {n_tokens_orig, current_chunk_n_embd};
                    fwrite(header, sizeof(int32_t), 2, f_hidden);
                    // Write hidden states data
                    fwrite(current_chunk_hidden_states.data(), sizeof(float), current_chunk_hidden_states.size(), f_hidden);
                    fclose(f_hidden);
                }
                
                // 4. Save LLM hidden states as text (for easy inspection)
                std::string hidden_txt_file = chunk_dir + "/llm_hidden_states.txt";
                FILE *f_hidden_txt = fopen(hidden_txt_file.c_str(), "w");
                if (f_hidden_txt) {
                    fprintf(f_hidden_txt, "Hidden States (shape: [%d, %d]):\n", n_tokens_orig, current_chunk_n_embd);
                    for (int i = 0; i < n_tokens_orig; ++i) {
                        fprintf(f_hidden_txt, "Token %d: ", i);
                        for (int j = 0; j < current_chunk_n_embd; ++j) {
                            fprintf(f_hidden_txt, "%.6f", current_chunk_hidden_states[i * current_chunk_n_embd + j]);
                            if (j < current_chunk_n_embd - 1) fprintf(f_hidden_txt, " ");
                        }
                        fprintf(f_hidden_txt, "\n");
                    }
                    fclose(f_hidden_txt);
                }
                
                // 5. Save merged embeddings (binary format) if successfully computed
                if (merged_success && !merged_embeddings.empty()) {
                    std::string merged_file = chunk_dir + "/merged_embeddings.bin";
                    FILE *f_merged = fopen(merged_file.c_str(), "wb");
                    if (f_merged) {
                        // Write header: n_tokens, tts_n_embd (using filtered token count)
                        int32_t header[2] = {n_tokens_filtered, tts_n_embd};
                        fwrite(header, sizeof(int32_t), 2, f_merged);
                        // Write merged embeddings data
                        fwrite(merged_embeddings.data(), sizeof(float), merged_embeddings.size(), f_merged);
                        fclose(f_merged);
                    }
                    
                    // 6. Save merged embeddings as text (for easy inspection)
                    std::string merged_txt_file = chunk_dir + "/merged_embeddings.txt";
                    FILE *f_merged_txt = fopen(merged_txt_file.c_str(), "w");
                    if (f_merged_txt) {
                        fprintf(f_merged_txt, "Merged Embeddings (shape: [%d, %d]):\n", n_tokens_filtered, tts_n_embd);
                        fprintf(f_merged_txt, "# Formula: merged_embeds = emb_text(filtered_token_ids) + normalize(projector_semantic(filtered_hidden_states))\n");
                        fprintf(f_merged_txt, "# Note: Special tokens have been filtered before computation (matching Python behavior)\n");
                        for (int i = 0; i < n_tokens_filtered; ++i) {
                            fprintf(f_merged_txt, "Token %d: ", i);
                            for (int j = 0; j < tts_n_embd; ++j) {
                                fprintf(f_merged_txt, "%.6f", merged_embeddings[i * tts_n_embd + j]);
                                if (j < tts_n_embd - 1) fprintf(f_merged_txt, " ");
                            }
                            fprintf(f_merged_txt, "\n");
                        }
                        fclose(f_merged_txt);
                        print_with_timestamp("TTS: saved merged embeddings (text) to %s\n", merged_txt_file.c_str());
                    }
                } else {
                    print_with_timestamp("TTS: skipped saving merged embeddings (computation failed or weights not available)\n");
                }
            }
            
            // Generate audio tokens using local TTS model (if merged_embeddings available)
            // or fall back to TTS server
            std::string wav_file_path;
            bool is_final_chunk = llm_finish;
            bool tts_success = false;
            
            // Use local TTS model if merged_embeddings were successfully computed
            if (merged_success && !merged_embeddings.empty()) {
                std::vector<int32_t> audio_tokens;
                
                bool tts_gen_success = false;
                tts_gen_success = generate_audio_tokens_local_simplex(ctx_omni, params, merged_embeddings,
                                                n_tokens_filtered, tts_n_embd, current_chunk_idx,
                                                audio_tokens, tts_wav_output_dir, is_final_text_chunk);
                if (tts_gen_success) {
                    tts_success = true;
                    
                    // Save audio tokens for external token2wav processing (backup)
                    // token2wav expects relative token IDs (0-6561)
                    std::string tokens_txt_file = tts_wav_output_dir + "/audio_tokens_chunk_" + 
                                                  std::to_string(current_chunk_idx) + ".txt";
                    FILE* f_tokens = fopen(tokens_txt_file.c_str(), "w");
                    if (f_tokens) {
                        for (size_t i = 0; i < audio_tokens.size(); ++i) {
                            fprintf(f_tokens, "%d", audio_tokens[i]);
                            if (i < audio_tokens.size() - 1) fprintf(f_tokens, ",");
                        }
                        fprintf(f_tokens, "\n");
                        fclose(f_tokens);
                    }
                    
                    // Accumulate all audio tokens for final WAV generation
                    all_audio_tokens.insert(all_audio_tokens.end(), 
                                           audio_tokens.begin(), audio_tokens.end());
                    
                    
                    // Also save audio tokens to file for the chunk (for debugging)
                    // This is separate from the token2wav sliding window
                } else {
                    LOG_ERR("TTS Local: failed for chunk %d\n", current_chunk_idx);
                }
            }
            
            // Always increment chunk_idx after processing
            // This ensures each chunk gets its own directory and data is not overwritten
            ++chunk_idx;
            
            // Clear processed text
            llm_text.clear();
            response.clear();
            
            // If this is the final chunk, mark as finished and merge all WAV files
            if (llm_finish) {
                if (!ctx_omni->tts_token_buffer.empty() && ctx_omni->t2w_thread_info) {
                    print_with_timestamp("TTS: llm_finish=true, flushing remaining %zu tokens from tts_token_buffer\n",
                                        ctx_omni->tts_token_buffer.size());
                    
                    T2WOut *t2w_out = new T2WOut();
                    if (t2w_out) {
                        t2w_out->audio_tokens.assign(
                            ctx_omni->tts_token_buffer.begin(),
                            ctx_omni->tts_token_buffer.end()
                        );
                        t2w_out->is_final = false;
                        t2w_out->round_idx = ctx_omni->simplex_round_idx;
                        
                        {
                            std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                            ctx_omni->t2w_thread_info->queue.push(t2w_out);
                        }
                        ctx_omni->t2w_thread_info->cv.notify_one();
                    }
                    ctx_omni->tts_token_buffer.clear();
                }
                
                tts_finish = true;
                ctx_omni->speek_done = true;
                ctx_omni->warmup_done = true;
                ctx_omni->speek_cv.notify_all();
                print_with_timestamp("TTS: finished processing all chunks\n");
                
                // Merge all WAV files into a single file
#if !TARGET_OS_IPHONE
    #if !TARGET_OS_IPHONE
            merge_wav_files(tts_wav_output_dir, chunk_idx + 1);
#endif
#endif
                // Python: end_of_turn = last_id in turn_terminator_token_ids
                
                int current_round_idx = ctx_omni->simplex_round_idx;
                
                // Simplex mode: advance round_idx before sending is_final.
                if (!ctx_omni->duplex_mode) {
                    ctx_omni->simplex_round_idx++;
                    print_with_timestamp("TTS: simplex round done, next round_idx=%d\n", ctx_omni->simplex_round_idx.load());
                }
                
                // Send is_final=true to T2W to reset its buffer.
                if (ctx_omni->t2w_thread_info) {
                    T2WOut *t2w_out = new T2WOut();
                    t2w_out->audio_tokens.clear();
                    t2w_out->is_final = true;
                    t2w_out->round_idx = current_round_idx;
                    {
                        std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                        ctx_omni->t2w_thread_info->queue.push(t2w_out);
                    }
                    ctx_omni->t2w_thread_info->cv.notify_one();
                    print_with_timestamp("TTS: sent is_final=true to T2W queue (turn end)\n");
                }
                ctx_omni->tts_n_past_accumulated = 0;
                ctx_omni->tts_all_generated_tokens.clear();
                if (ctx_omni->duplex_mode) {
                    ctx_omni->tts_condition_saved = false;
                }
                
                chunk_idx = 0;
                tts_n_past = 0;
                audio_tokens.clear();
                all_audio_tokens.clear();
                llm_finish = false;
                tts_finish = false;
            }
            
            continue;  // Skip the rest of the TTS processing
        } else {
            // Clear processed text and continue
            llm_text.clear();
            response.clear();
            continue;
        }
        
        // OLD TTS PROCESSING CODE BELOW (DISABLED)
        // All code below is disabled and replaced by TTS service calls above
        #if 0
        const int tts_n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_tts_llama));
        std::vector<float> tts_condition_embeddings;
        std::vector<llama_token> input_tokens;
        
        if (has_llm_data) {
            int n_tokens = (int)current_chunk_token_ids.size();
            std::vector<float> llm_embeds(n_tokens * tts_n_embd, 0.0f);
            bool emb_text_success = true;
            
            for (int i = 0; i < n_tokens; i++) {
                llama_token token_id = current_chunk_token_ids[i];
                float * emb = llm_embeds.data() + i * tts_n_embd;
                if (!tts_emb_text(ctx_omni, token_id, emb, tts_n_embd)) {
                    emb_text_success = false;
                    break;
                }
            }
            
            if (emb_text_success) {
                
                if (current_chunk_hidden_states.size() >= 5) {
                }
                
                std::vector<float> projected_hidden(n_tokens * tts_n_embd, 0.0f);
                bool projector_success = tts_projector_semantic(ctx_omni,
                                                                 current_chunk_hidden_states.data(),
                                                                 n_tokens,
                                                                 current_chunk_n_embd,
                                                                 projected_hidden.data(),
                                                                 tts_n_embd);
                
                if (projector_success) {
                    if (projected_hidden.size() >= 5) {
                    }
                    
                    normalize_l2_per_token(projected_hidden.data(), n_tokens, tts_n_embd);
                    
                    if (projected_hidden.size() >= 5) {
                    }
                    
                    size_t cond_size = (size_t)n_tokens * tts_n_embd;
                    if (n_tokens <= 0 || n_tokens > 10000 || 
                        tts_n_embd <= 0 || tts_n_embd > 10000 ||
                        cond_size > 100000000) {  // 100M elements max
                        LOG_ERR("TTS: invalid condition size: n_tokens=%d, tts_n_embd=%d, cond_size=%zu\n",
                                n_tokens, tts_n_embd, cond_size);
                        break;
                    }
                    tts_condition_embeddings.resize(cond_size);
                    for (size_t i = 0; i < cond_size; i++) {
                        tts_condition_embeddings[i] = llm_embeds[i] + projected_hidden[i];
                    }
                    
                    if (tts_condition_embeddings.size() >= 5) {
                    }
                    
                    // Save LLM debug data: text, hidden states, and merged embeddings
                    {
                        // Create chunk-specific directory
                        std::string chunk_dir = llm_debug_output_dir + "/chunk_" + std::to_string(chunk_idx);
                        create_dir(chunk_dir);
                        
                        // 1. Save LLM text output
                        std::string text_file = chunk_dir + "/llm_text.txt";
                        FILE *f_text = fopen(text_file.c_str(), "w");
                        if (f_text) {
                            fprintf(f_text, "%s", response.c_str());
                            fclose(f_text);
                        }
                        
                        // 2. Save LLM token IDs
                        std::string token_ids_file = chunk_dir + "/llm_token_ids.txt";
                        FILE *f_tokens = fopen(token_ids_file.c_str(), "w");
                        if (f_tokens) {
                            fprintf(f_tokens, "Token IDs (%zu):\n", current_chunk_token_ids.size());
                            for (size_t i = 0; i < current_chunk_token_ids.size(); ++i) {
                                fprintf(f_tokens, "%d", current_chunk_token_ids[i]);
                                if (i < current_chunk_token_ids.size() - 1) fprintf(f_tokens, " ");
                            }
                            fprintf(f_tokens, "\n");
                            fclose(f_tokens);
                        }
                        
                        // 3. Save LLM hidden states (binary format for precision)
                        std::string hidden_file = chunk_dir + "/llm_hidden_states.bin";
                        FILE *f_hidden = fopen(hidden_file.c_str(), "wb");
                        if (f_hidden) {
                            // Write header: n_tokens, n_embd
                            int32_t header[2] = {n_tokens, current_chunk_n_embd};
                            fwrite(header, sizeof(int32_t), 2, f_hidden);
                            // Write hidden states data
                            fwrite(current_chunk_hidden_states.data(), sizeof(float), current_chunk_hidden_states.size(), f_hidden);
                            fclose(f_hidden);
                        }
                        
                        // 4. Save LLM hidden states as text (for easy inspection)
                        std::string hidden_txt_file = chunk_dir + "/llm_hidden_states.txt";
                        FILE *f_hidden_txt = fopen(hidden_txt_file.c_str(), "w");
                        if (f_hidden_txt) {
                            fprintf(f_hidden_txt, "Hidden States (shape: [%d, %d]):\n", n_tokens, current_chunk_n_embd);
                            for (int i = 0; i < n_tokens; ++i) {
                                fprintf(f_hidden_txt, "Token %d: ", i);
                                for (int j = 0; j < current_chunk_n_embd; ++j) {
                                    fprintf(f_hidden_txt, "%.6f", current_chunk_hidden_states[i * current_chunk_n_embd + j]);
                                    if (j < current_chunk_n_embd - 1) fprintf(f_hidden_txt, " ");
                                }
                                fprintf(f_hidden_txt, "\n");
                            }
                            fclose(f_hidden_txt);
                        }
                        
                        // 5. Save merged embeddings (binary format)
                        std::string merged_file = chunk_dir + "/merged_embeddings.bin";
                        FILE *f_merged = fopen(merged_file.c_str(), "wb");
                        if (f_merged) {
                            // Write header: n_tokens, tts_n_embd
                            int32_t header[2] = {n_tokens, tts_n_embd};
                            fwrite(header, sizeof(int32_t), 2, f_merged);
                            // Write merged embeddings data
                            fwrite(tts_condition_embeddings.data(), sizeof(float), tts_condition_embeddings.size(), f_merged);
                            fclose(f_merged);
                        }
                        
                        // 6. Save merged embeddings as text (for easy inspection)
                        std::string merged_txt_file = chunk_dir + "/merged_embeddings.txt";
                        FILE *f_merged_txt = fopen(merged_txt_file.c_str(), "w");
                        if (f_merged_txt) {
                            fprintf(f_merged_txt, "Merged Embeddings (shape: [%d, %d]):\n", n_tokens, tts_n_embd);
                            for (int i = 0; i < n_tokens; ++i) {
                                fprintf(f_merged_txt, "Token %d: ", i);
                                for (int j = 0; j < tts_n_embd; ++j) {
                                    fprintf(f_merged_txt, "%.6f", tts_condition_embeddings[i * tts_n_embd + j]);
                                    if (j < tts_n_embd - 1) fprintf(f_merged_txt, " ");
                                }
                                fprintf(f_merged_txt, "\n");
                            }
                            fclose(f_merged_txt);
                        }
                        
                        // 7. Save intermediate results: llm_embeds and projected_hidden
                        std::string llm_embeds_file = chunk_dir + "/llm_embeds.txt";
                        FILE *f_llm_embeds = fopen(llm_embeds_file.c_str(), "w");
                        if (f_llm_embeds) {
                            fprintf(f_llm_embeds, "LLM Embeddings from emb_text (shape: [%d, %d]):\n", n_tokens, tts_n_embd);
                            for (int i = 0; i < n_tokens; ++i) {
                                fprintf(f_llm_embeds, "Token %d: ", i);
                                for (int j = 0; j < tts_n_embd; ++j) {
                                    fprintf(f_llm_embeds, "%.6f", llm_embeds[i * tts_n_embd + j]);
                                    if (j < tts_n_embd - 1) fprintf(f_llm_embeds, " ");
                                }
                                fprintf(f_llm_embeds, "\n");
                            }
                            fclose(f_llm_embeds);
                        }
                        
                        std::string projected_file = chunk_dir + "/projected_hidden.txt";
                        FILE *f_projected = fopen(projected_file.c_str(), "w");
                        if (f_projected) {
                            fprintf(f_projected, "Projected Hidden States (shape: [%d, %d], after normalization):\n", n_tokens, tts_n_embd);
                            for (int i = 0; i < n_tokens; ++i) {
                                fprintf(f_projected, "Token %d: ", i);
                                for (int j = 0; j < tts_n_embd; ++j) {
                                    fprintf(f_projected, "%.6f", projected_hidden[i * tts_n_embd + j]);
                                    if (j < tts_n_embd - 1) fprintf(f_projected, " ");
                                }
                                fprintf(f_projected, "\n");
                            }
                            fclose(f_projected);
                        }
                    }
                    
                } else {
                    emb_text_success = false;
                }
            }
            
            if (!emb_text_success) {
                input_tokens.insert(input_tokens.end(), current_chunk_token_ids.begin(), current_chunk_token_ids.end());
                input_tokens.push_back(audio_bos_token_id);
            }
        } else {
            input_tokens.insert(input_tokens.end(), text_tokens.begin(), text_tokens.end());
            input_tokens.push_back(audio_bos_token_id);
        }
        
        // 3. Reset TTS KV cache ONLY when starting a completely new round (speek_done was true and we're starting fresh)
        // IMPORTANT: Python's TTSStreamingGenerator maintains past_key_values across chunks:
        //   - First call: past_key_values = None (reset)
        //   - Subsequent chunks: past_key_values = self.past_key_values (continue)
        //   - Only reset on end_of_turn or new round
        // We should NOT clear KV cache for each new chunk from LLM if LLM is still generating
        // Only clear when speek_done was true (indicating a new round)
        fflush(stdout);
        
        // Only reset if we're starting a new round (speek_done was true, meaning previous round finished)
        // AND we have previous state (tts_n_past > 0)
        // This matches Python behavior: reset only on end_of_turn or new round
        static bool last_speek_done = false;
        bool should_reset = (last_speek_done && ctx_omni->speek_done == false && tts_n_past > 0);
        last_speek_done = ctx_omni->speek_done;
        
        if (should_reset) {
            fflush(stdout);
            // Clear KV cache to start fresh for new round
            llama_memory_t mem = llama_get_memory(ctx_omni->ctx_tts_llama);
            if (mem) {
                llama_memory_seq_rm(mem, 0, 0, -1);
            } else {
            }
            fflush(stdout);
            tts_n_past = 0;
        } else {
            fflush(stdout);
        }
        
        // Python: condition = torch.cat([condition, self.audio_bos_embeds], dim=1)
        // Python: condition_length = current_condition.shape[1]
        // Python: pos_ids = torch.arange(self.text_start_pos, self.text_start_pos + condition_length)
        // Python: self.text_start_pos += condition_length + len(chunk_generated_tokens)
        if (!tts_condition_embeddings.empty()) {
            std::vector<float> audio_bos_embed(tts_n_embd, 0.0f);
            if (tts_emb_text(ctx_omni, audio_bos_token_id, audio_bos_embed.data(), tts_n_embd)) {
                // Append audio_bos to tts_condition_embeddings
                tts_condition_embeddings.insert(tts_condition_embeddings.end(), 
                                                audio_bos_embed.begin(), audio_bos_embed.end());
                print_with_timestamp("TTS: prepending audio_bos before prefill (chunk_idx=%d, new_size=%zu)\n", 
                                    chunk_idx, tts_condition_embeddings.size() / tts_n_embd);
            } else {
                LOG_ERR("TTS: failed to get audio_bos embedding for prefill\n");
            }
            
            int condition_length = (int)(tts_condition_embeddings.size() / tts_n_embd);
            fflush(stdout);
            
            int n_pos = condition_length;
            int text_start_pos_before = tts_n_past;
            if (!prefill_with_emb_tts(ctx_omni, params, tts_condition_embeddings.data(), n_pos, params->n_batch, &tts_n_past)) {
                LOG_ERR("Failed to evaluate TTS input embeddings\n");
                // Clear the processed text to prevent infinite loop
                llm_text.clear();
                response.clear();
                chunk_idx = 0;
                tts_n_past = 0;
                audio_tokens.clear();
                ctx_omni->tts_n_past_accumulated = 0;
                ctx_omni->tts_all_generated_tokens.clear();
                ctx_omni->tts_condition_saved = false;
                fflush(stdout);
                continue;
            }
                int condition_length_processed = tts_n_past - text_start_pos_before;
        } else {
            fflush(stdout);
            fflush(stdout);
            if (!eval_tokens_tts(ctx_omni, params, input_tokens, params->n_batch, &tts_n_past)) {
                LOG_ERR("Failed to evaluate TTS input tokens\n");
                // Clear the processed text to prevent infinite loop
                llm_text.clear();
                response.clear();
                chunk_idx = 0;
                tts_n_past = 0;
                audio_tokens.clear();
                ctx_omni->tts_n_past_accumulated = 0;
                ctx_omni->tts_all_generated_tokens.clear();
                ctx_omni->tts_condition_saved = false;
                fflush(stdout);
                continue;
            }
        }
        
        // 4. Generate audio tokens using TTS model
        // Following Python flow: decode 1 token at a time, accumulate to buffer, yield when buffer reaches 25 tokens
        audio_tokens.clear();
        bool audio_gen_finish = false;
        int audio_token_count = 0;
        
        // Limit audio tokens per chunk: 25 tokens per chunk (each chunk corresponds to ~10 LLM tokens)
        int text_token_count = (int)text_tokens.size();
        // Fixed at 25 tokens per chunk (matching Python's audio_token_chunk_size=25)
        int max_audio_tokens_for_text = 25;
        
        // Buffer for accumulating audio tokens (yield when reaching 25 tokens, matching Python chunk_size=25)
        const int audio_token_chunk_size = 25;  // Yield size matching Python
        std::vector<llama_token> audio_token_buffer;
        
        std::vector<llama_token> chunk_generated_tokens_tts;
        
        // Generate audio tokens one by one (matching Python decode flow)
        while (audio_token_count < max_audio_tokens_for_text && !audio_gen_finish && !ctx_omni->speek_done) {
            fflush(stdout);
            
            // Decode 1 audio token at a time (matching Python: each decode generates 1 token)
            llama_token audio_token = sample_tts_token_simplex(ctx_omni->ctx_tts_sampler, ctx_omni, params, &tts_n_past, &all_audio_tokens, &chunk_generated_tokens_tts, audio_token_count, false);
            fflush(stdout);
            
            audio_token_buffer.push_back(audio_token);
            audio_tokens.push_back(audio_token);
            all_audio_tokens.push_back(audio_token);
            chunk_generated_tokens_tts.push_back(audio_token);
            audio_token_count++;
            
            // Check for end of audio generation
            bool is_audio = is_audio_token(audio_token, audio_bos_token_id, num_audio_tokens);
            int relative_idx = audio_token - audio_bos_token_id;
            fflush(stdout);
            
            // Check for audio EOS token (relative index 6561, absolute 158248)
            // Note: EOS token should only end audio generation for current chunk, not set speek_done
            // speek_done should only be set when llm_finish is true
            if (audio_token == audio_eos_token_id || relative_idx == 6561) {
                fflush(stdout);
                audio_gen_finish = true;
                // Only set tts_finish if LLM has also finished, otherwise continue to next chunk
                if (llm_finish) {
                    tts_finish = true;
                }
                break;
            }
            
            // Yield when buffer reaches chunk_size (25 tokens), matching Python yield logic
            if (audio_token_buffer.size() >= audio_token_chunk_size) {
                fflush(stdout);
                
                // Push audio tokens to T2W queue for token2wav processing
                if (ctx_omni->t2w_thread_info) {
                    T2WOut *t2w_out = new T2WOut();
                    t2w_out->audio_tokens = audio_token_buffer;  // Copy the 25 tokens
                    t2w_out->is_final = false;  // Not final, more chunks may come
                    t2w_out->round_idx = ctx_omni->simplex_round_idx;
                    
                    {
                        std::unique_lock<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                        // Check if queue has space
                        while (ctx_omni->t2w_thread_info->queue.size() >= ctx_omni->t2w_thread_info->MAX_QUEUE_SIZE) {
                            // Wait for space in queue (with timeout to avoid deadlock)
                            lock.unlock();
                            std::this_thread::sleep_for(std::chrono::milliseconds(10));
                            lock.lock();
                        }
                        ctx_omni->t2w_thread_info->queue.push(t2w_out);
                    }
                    ctx_omni->t2w_thread_info->cv.notify_one();
                }
                
                // Yield this chunk (create unit_buffer and save)
                // Note: In Python, each yield creates a chunk, but here we create one buffer per 25-token chunk
                struct unit_buffer *res = new unit_buffer();
                res->text = response;
                res->unit_n_past = ctx_omni->n_past;
                res->completed = false;  // Not completed yet, more tokens may come
                
                // TODO: Convert audio tokens to audio waveform
                // For now, create a placeholder buffer
                res->buffer.resize(audio_token_chunk_size * 100);  // Placeholder size
                
                if (!res->buffer.empty()) {
                    std::unique_lock<std::mutex> lock(ctx_omni->buffer_mutex);
                    ctx_omni->omni_output->output.push_back(res);
                    ctx_omni->omni_output->idx += 1;
                } else {
                    delete res;
                }
                
                // Clear buffer after yield, matching Python behavior
                audio_token_buffer.clear();
            }
        }
        
        // If we exited the loop because we reached max_audio_tokens_for_text (25 tokens per chunk),
        // mark audio_gen_finish as true to indicate this chunk is complete
        // This allows the next iteration to process the next chunk from LLM (if LLM is still generating)
        if (!audio_gen_finish && audio_token_count >= max_audio_tokens_for_text && !ctx_omni->speek_done) {
            fflush(stdout);
            audio_gen_finish = true;
        }
        fflush(stdout);
        
        // Save audio tokens to file for debugging/analysis
        // Note: Save relative indices (0-6561) for token2wav compatibility
        if (!audio_tokens.empty()) {
            // Always save to fixed output directory
            const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
            std::string token_file = tts_output_dir + "/tts_audio_tokens_chunk_" + std::to_string(chunk_idx) + ".txt";
            FILE *f = fopen(token_file.c_str(), "w");
            if (f) {
                fprintf(f, "Text: %s\n", response.c_str());
                fprintf(f, "Audio tokens (%zu) [relative_index]:\n", audio_tokens.size());
                for (size_t i = 0; i < audio_tokens.size(); ++i) {
                    int absolute_id = audio_tokens[i];
                    int relative_idx = absolute_id - audio_bos_token_id;
                    // Verify token is in valid range
                    if (absolute_id < audio_bos_token_id || relative_idx >= 6562) {
                        LOG_ERR("TTS: WARNING - token %d (relative_idx=%d) is outside valid range [%d, %d)\n", 
                                absolute_id, relative_idx, audio_bos_token_id, audio_bos_token_id + 6562);
                        // Still save relative index, but mark as invalid
                        relative_idx = -1;  // Mark as invalid
                    }
                    // Save relative index only (for token2wav compatibility)
                    fprintf(f, "%d", relative_idx);
                    if (i < audio_tokens.size() - 1) fprintf(f, ",");
                }
                fprintf(f, "\n");
                fclose(f);
            } else {
                LOG_ERR("Failed to open file for writing: %s\n", token_file.c_str());
            }
        }
        
        // Create final unit_buffer for remaining tokens in buffer (if any)
        if (!audio_token_buffer.empty()) {
            // Push remaining tokens to T2W queue (final chunk)
            if (ctx_omni->t2w_thread_info) {
                T2WOut *t2w_out = new T2WOut();
                t2w_out->audio_tokens = audio_token_buffer;  // Copy remaining tokens
                t2w_out->is_final = (audio_gen_finish || llm_finish);  // Mark as final if generation finished
                t2w_out->round_idx = ctx_omni->simplex_round_idx;
                
                {
                    std::unique_lock<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                    // Check if queue has space
                    while (ctx_omni->t2w_thread_info->queue.size() >= ctx_omni->t2w_thread_info->MAX_QUEUE_SIZE) {
                        lock.unlock();
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        lock.lock();
                    }
                    ctx_omni->t2w_thread_info->queue.push(t2w_out);
                }
                ctx_omni->t2w_thread_info->cv.notify_one();
            }
            
            struct unit_buffer *res = new unit_buffer();
            res->text = response;
            res->unit_n_past = ctx_omni->n_past;
            res->completed = (audio_gen_finish || llm_finish);
            
            // TODO: Convert audio tokens to audio waveform
            res->buffer.resize(audio_token_buffer.size() * 100);  // Placeholder size
            
            if (!res->buffer.empty()) {
                std::unique_lock<std::mutex> lock(ctx_omni->buffer_mutex);
                ctx_omni->omni_output->output.push_back(res);
                ctx_omni->omni_output->idx += 1;
            } else {
                delete res;
            }
        }
        
        // Clear processed text after generating audio tokens for this chunk
        // This ensures we wait for new text in the next iteration instead of reprocessing the same text
        // Python: self.text_start_pos += condition_length + len(chunk_generated_tokens)
        // C++: tts_n_past is already updated during prefill (condition_length) and decode (len(chunk_generated_tokens))
        // So tts_n_past already equals text_start_pos after this chunk
        int condition_length_final = (int)(tts_condition_embeddings.empty() ? input_tokens.size() : (tts_condition_embeddings.size() / tts_n_embd));
        int chunk_generated_tokens_count = (int)audio_tokens.size();
        fflush(stdout);
        
        llm_text.clear();
        response.clear();
        ++chunk_idx;
        
        if (ctx_omni->speek_done) {
            printf("speek done setted by outside, clear all internal states\n");
            tts_finish = true;
            // Reset TTS model state by clearing KV cache
            // Note: This might need llama_kv_cache_clear or similar function
            tts_n_past = 0;
        }
        
        // Only finish and set speek_done when BOTH LLM and TTS have finished
        // If only audio_gen_finish is true but llm_finish is false, continue to next chunk
        if (llm_finish && (tts_finish || audio_gen_finish)) {
            // Save all collected audio tokens to a summary file
            if (!all_audio_tokens.empty()) {
                // Always save to fixed output directory
                // Note: Save relative indices (0-6561) for token2wav compatibility
                const int audio_bos_token_id = ctx_omni->tts_audio_bos_token_id;
                std::string summary_file = tts_output_dir + "/tts_all_audio_tokens_summary.txt";
                FILE *f = fopen(summary_file.c_str(), "w");
                if (f) {
                    fprintf(f, "Total audio tokens: %zu\n", all_audio_tokens.size());
                    fprintf(f, "Audio token range: relative [0, %d) (absolute [%d, %d))\n", 
                            6562, audio_bos_token_id, audio_bos_token_id + 6562);
                    fprintf(f, "Audio tokens [relative_index]:\n");
                    int invalid_count = 0;
                    for (size_t i = 0; i < all_audio_tokens.size(); ++i) {
                        int absolute_id = all_audio_tokens[i];
                        int relative_idx = absolute_id - audio_bos_token_id;
                        // Verify token is in valid range
                        if (absolute_id < audio_bos_token_id || relative_idx >= 6562 || relative_idx < 0) {
                            LOG_ERR("TTS: WARNING - token %d (relative_idx=%d) is outside valid range [%d, %d)\n", 
                                    absolute_id, relative_idx, audio_bos_token_id, audio_bos_token_id + 6562);
                            relative_idx = -1;  // Mark as invalid
                            invalid_count++;
                        }
                        // Save relative index only (for token2wav compatibility)
                        fprintf(f, "%d", relative_idx);
                        if (i < all_audio_tokens.size() - 1) {
                            if ((i + 1) % 20 == 0) fprintf(f, "\n");
                            else fprintf(f, " ");
                        }
                    }
                    fprintf(f, "\n");
                    if (invalid_count > 0) {
                        fprintf(f, "WARNING: Found %d tokens outside valid range [%d, %d)\n", 
                                invalid_count, audio_bos_token_id, audio_bos_token_id + 6562);
                    }
                    fclose(f);
                    fflush(stdout);
                } else {
                    LOG_ERR("Failed to open summary file for writing: %s\n", summary_file.c_str());
                }
            }
            
            if (ctx_omni->t2w_thread_info && !all_audio_tokens.empty()) {
                T2WOut *t2w_out = new T2WOut();
                t2w_out->audio_tokens.clear();
                t2w_out->is_final = true;
                t2w_out->round_idx = ctx_omni->simplex_round_idx;
                
                {
                    std::lock_guard<std::mutex> lock(ctx_omni->t2w_thread_info->mtx);
                    ctx_omni->t2w_thread_info->queue.push(t2w_out);
                }
                ctx_omni->t2w_thread_info->cv.notify_one();
            }
            
            /*
            if (ctx_omni->token2wav_initialized && ctx_omni->token2wav_session && 
                !ctx_omni->token2wav_buffer.empty()) {
            }
            */
            
            bool _unused_final_wav_placeholder = false;
            if (_unused_final_wav_placeholder && ctx_omni->token2wav_initialized && ctx_omni->token2wav_session && 
                !ctx_omni->token2wav_buffer.empty()) {
                std::vector<float> final_wav;
                if (ctx_omni->token2wav_session->feed_window(ctx_omni->token2wav_buffer, true, final_wav)) {
                    if (!final_wav.empty()) {
                        const int sample_rate = omni::flow::Token2Wav::kSampleRate;
                        std::string wav_path = tts_wav_output_dir + "/wav_" + 
                                               std::to_string(ctx_omni->token2wav_wav_idx) + ".wav";
                        
                        // Convert float to int16 and write WAV
                        const int16_t num_channels = 1;
                        const int16_t bits_per_sample = 16;
                        const int16_t block_align = num_channels * (bits_per_sample / 8);
                        const int32_t byte_rate = sample_rate * block_align;
                        
                        std::vector<int16_t> pcm(final_wav.size());
                        for (size_t i = 0; i < final_wav.size(); ++i) {
                            float x = final_wav[i];
                            if (!std::isfinite(x)) x = 0.0f;
                            x = std::max(-1.0f, std::min(1.0f, x));
                            float y = x * 32767.0f;
                            if (y >= 32767.0f) pcm[i] = 32767;
                            else if (y <= -32768.0f) pcm[i] = -32768;
                            else pcm[i] = (int16_t)y;
                        }
                        
                        uint32_t data_bytes = (uint32_t)(pcm.size() * sizeof(int16_t));
                        uint32_t riff_size = 36u + data_bytes;
                        
                        FILE* f_wav = fopen(wav_path.c_str(), "wb");
                        if (f_wav) {
                            fwrite("RIFF", 1, 4, f_wav);
                            fwrite(&riff_size, 4, 1, f_wav);
                            fwrite("WAVE", 1, 4, f_wav);
                            fwrite("fmt ", 1, 4, f_wav);
                            uint32_t fmt_size = 16;
                            uint16_t audio_format = 1;
                            fwrite(&fmt_size, 4, 1, f_wav);
                            fwrite(&audio_format, 2, 1, f_wav);
                            fwrite(&num_channels, 2, 1, f_wav);
                            fwrite(&sample_rate, 4, 1, f_wav);
                            fwrite(&byte_rate, 4, 1, f_wav);
                            fwrite(&block_align, 2, 1, f_wav);
                            fwrite(&bits_per_sample, 2, 1, f_wav);
                            fwrite("data", 1, 4, f_wav);
                            fwrite(&data_bytes, 4, 1, f_wav);
                            fwrite(pcm.data(), 1, data_bytes, f_wav);
                            fclose(f_wav);
                        }
                        ctx_omni->token2wav_wav_idx++;
                    }
                }
                
                // Reset buffer for next round (re-initialize with 3 silence tokens)
                ctx_omni->token2wav_buffer.clear();
                ctx_omni->token2wav_buffer = {4218, 4218, 4218};
                ctx_omni->token2wav_wav_idx = 0;
            }
            
            tts_finish = false;
            chunk_idx = 0;
            llm_finish = false;
            tts_n_past = 0;  // Reset TTS model state
            audio_tokens.clear();
            all_audio_tokens.clear();  // Clear for next round
            printf("\ntts finished\n");

            ctx_omni->speek_done = true;
            ctx_omni->warmup_done = true;
            ctx_omni->speek_cv.notify_all();
        } else if (audio_gen_finish && !llm_finish) {
            // Current chunk finished (either reached 25 tokens or EOS token) but LLM is still generating
            // Reset audio_gen_finish to allow processing next chunk from LLM
            fflush(stdout);
            audio_gen_finish = false;  // Reset for next chunk
            // Note: llm_text and response are already cleared above, so we'll wait for next chunk in the next iteration
        }
        #endif  // End of disabled old TTS processing code
    }
}


static bool start_python_t2w_service(struct omni_context * ctx_omni) {
    if (ctx_omni->python_t2w_initialized) {
        return true;
    }
    
    std::string script_path = ctx_omni->python_t2w_script_dir + "/token2wav_service.py";
    
    FILE* check = fopen(script_path.c_str(), "r");
    if (!check) {
        LOG_ERR("Python T2W: 脚本不存在: %s\n", script_path.c_str());
        return false;
    }
    fclose(check);
    
    print_with_timestamp("Python T2W: 启动服务进程 %s\n", script_path.c_str());
    
#ifdef _WIN32
    // Windows: use CreateProcess with pipes for bidirectional communication
    SECURITY_ATTRIBUTES sa;
    sa.nLength = sizeof(SECURITY_ATTRIBUTES);
    sa.bInheritHandle = TRUE;
    sa.lpSecurityDescriptor = NULL;
    
    HANDLE hStdinRead, hStdinWrite, hStdoutRead, hStdoutWrite;
    
    if (!CreatePipe(&hStdinRead, &hStdinWrite, &sa, 0)) {
        LOG_ERR("Python T2W: CreatePipe (stdin) 失败\n");
        return false;
    }
    SetHandleInformation(hStdinWrite, HANDLE_FLAG_INHERIT, 0);
    
    if (!CreatePipe(&hStdoutRead, &hStdoutWrite, &sa, 0)) {
        LOG_ERR("Python T2W: CreatePipe (stdout) 失败\n");
        CloseHandle(hStdinRead);
        CloseHandle(hStdinWrite);
        return false;
    }
    SetHandleInformation(hStdoutRead, HANDLE_FLAG_INHERIT, 0);
    
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    si.hStdInput = hStdinRead;
    si.hStdOutput = hStdoutWrite;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    si.dwFlags |= STARTF_USESTDHANDLES;
    
    ZeroMemory(&pi, sizeof(pi));
    
    // Set environment if needed
    if (!ctx_omni->python_t2w_gpu_id.empty()) {
        _putenv_s("CUDA_VISIBLE_DEVICES", ctx_omni->python_t2w_gpu_id.c_str());
    }
    
    std::string win_cmd = "python \"" + script_path + "\"";
    char cmd_buf[2048];
    strncpy(cmd_buf, win_cmd.c_str(), sizeof(cmd_buf) - 1);
    cmd_buf[sizeof(cmd_buf) - 1] = '\0';
    
    if (!CreateProcessA(NULL, cmd_buf, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi)) {
        LOG_ERR("Python T2W: CreateProcess 失败, error=%lu\n", GetLastError());
        CloseHandle(hStdinRead);
        CloseHandle(hStdinWrite);
        CloseHandle(hStdoutRead);
        CloseHandle(hStdoutWrite);
        return false;
    }
    
    CloseHandle(hStdinRead);
    CloseHandle(hStdoutWrite);
    CloseHandle(pi.hThread);
    
    ctx_omni->python_t2w_pid = (int)(intptr_t)pi.hProcess;
    
    // Convert HANDLEs to FILE*
    int stdin_fd = _open_osfhandle((intptr_t)hStdinWrite, 0);
    int stdout_fd = _open_osfhandle((intptr_t)hStdoutRead, 0);
    
    if (stdin_fd < 0 || stdout_fd < 0) {
        LOG_ERR("Python T2W: _open_osfhandle 失败\n");
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hProcess);
        return false;
    }
    
    ctx_omni->python_t2w_stdin = _fdopen(stdin_fd, "w");
    ctx_omni->python_t2w_stdout = _fdopen(stdout_fd, "r");
    
#else
    // POSIX implementation using fork/pipe
    int stdin_pipe[2];
    int stdout_pipe[2];
    
    if (pipe(stdin_pipe) != 0 || pipe(stdout_pipe) != 0) {
        LOG_ERR("Python T2W: 创建管道失败\n");
        return false;
    }
    
    pid_t pid = fork();
    if (pid < 0) {
        LOG_ERR("Python T2W: fork 失败\n");
        return false;
    }
    
    if (pid == 0) {
        close(stdin_pipe[1]);
        close(stdout_pipe[0]);
        
        dup2(stdin_pipe[0], STDIN_FILENO);
        dup2(stdout_pipe[1], STDOUT_FILENO);
        
        close(stdin_pipe[0]);
        close(stdout_pipe[1]);
        
        if (!ctx_omni->python_t2w_gpu_id.empty()) {
            setenv("CUDA_VISIBLE_DEVICES", ctx_omni->python_t2w_gpu_id.c_str(), 1);
        }
        
        execlp("python3", "python3", script_path.c_str(), (char*)NULL);
        
        _exit(1);
    }
    
    close(stdin_pipe[0]);
    close(stdout_pipe[1]);
    
    ctx_omni->python_t2w_pid = pid;
    ctx_omni->python_t2w_stdin = fdopen(stdin_pipe[1], "w");
    ctx_omni->python_t2w_stdout = fdopen(stdout_pipe[0], "r");
#endif
    
    if (!ctx_omni->python_t2w_stdin || !ctx_omni->python_t2w_stdout) {
        LOG_ERR("Python T2W: fdopen 失败\n");
        stop_python_t2w_service(ctx_omni);
        return false;
    }
    
    setvbuf(ctx_omni->python_t2w_stdin, NULL, _IOLBF, 0);
    setvbuf(ctx_omni->python_t2w_stdout, NULL, _IOLBF, 0);
    
    char buffer[4096];
    if (fgets(buffer, sizeof(buffer), ctx_omni->python_t2w_stdout)) {
        print_with_timestamp("Python T2W: 服务响应: %s", buffer);
        if (strstr(buffer, "\"status\":\"ready\"") || strstr(buffer, "\"status\": \"ready\"")) {
            ctx_omni->python_t2w_initialized = true;
            print_with_timestamp("Python T2W: 服务就绪\n");
            return true;
        }
    }
    
    LOG_ERR("Python T2W: 服务未能正常启动\n");
    stop_python_t2w_service(ctx_omni);
    return false;
}

// Stop the Python Token2Wav service process.
static void stop_python_t2w_service(struct omni_context * ctx_omni) {
    if (ctx_omni->python_t2w_stdin) {
        fprintf(ctx_omni->python_t2w_stdin, "{\"cmd\":\"quit\"}\n");
        fflush(ctx_omni->python_t2w_stdin);
        fclose(ctx_omni->python_t2w_stdin);
        ctx_omni->python_t2w_stdin = nullptr;
    }
    
    if (ctx_omni->python_t2w_stdout) {
        fclose(ctx_omni->python_t2w_stdout);
        ctx_omni->python_t2w_stdout = nullptr;
    }
    
    if (ctx_omni->python_t2w_pid > 0) {
#ifdef _WIN32
        HANDLE hProcess = (HANDLE)(intptr_t)ctx_omni->python_t2w_pid;
        // Wait briefly for process to exit gracefully
        if (WaitForSingleObject(hProcess, 500) == WAIT_TIMEOUT) {
            // Force terminate if still running
            TerminateProcess(hProcess, 1);
            WaitForSingleObject(hProcess, 1000);
        }
        CloseHandle(hProcess);
#else
        int status;
        waitpid(ctx_omni->python_t2w_pid, &status, WNOHANG);
        
        if (kill(ctx_omni->python_t2w_pid, 0) == 0) {
            kill(ctx_omni->python_t2w_pid, SIGTERM);
            usleep(100000);
            
            if (kill(ctx_omni->python_t2w_pid, 0) == 0) {
                kill(ctx_omni->python_t2w_pid, SIGKILL);
            }
        }
        
        waitpid(ctx_omni->python_t2w_pid, &status, 0);
#endif
        ctx_omni->python_t2w_pid = -1;
    }
    
    ctx_omni->python_t2w_initialized = false;
    print_with_timestamp("Python T2W: 服务已停止\n");
}

static bool send_python_t2w_command(struct omni_context * ctx_omni, const std::string& cmd_json, std::string& response) {
    if (!ctx_omni->python_t2w_initialized || !ctx_omni->python_t2w_stdin || !ctx_omni->python_t2w_stdout) {
        return false;
    }
    
    fprintf(ctx_omni->python_t2w_stdin, "%s\n", cmd_json.c_str());
    fflush(ctx_omni->python_t2w_stdin);
    
    char buffer[8192];
    if (fgets(buffer, sizeof(buffer), ctx_omni->python_t2w_stdout)) {
        response = buffer;
        while (!response.empty() && (response.back() == '\n' || response.back() == '\r')) {
            response.pop_back();
        }
        return true;
    }
    
    return false;
}

static bool init_python_t2w_model(struct omni_context * ctx_omni, const std::string& device) {
    if (!ctx_omni->python_t2w_initialized) {
        if (!start_python_t2w_service(ctx_omni)) {
            return false;
        }
    }
    
    std::string python_device = "cuda:0";
    if (device.find("cpu") != std::string::npos) {
        python_device = "cpu";
    }
    
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), 
             "{\"cmd\":\"init\",\"model_dir\":\"%s\",\"device\":\"%s\",\"float16\":true,\"n_timesteps\":5}",
             ctx_omni->python_t2w_model_dir.c_str(), python_device.c_str());
    
    std::string response;
    if (!send_python_t2w_command(ctx_omni, cmd, response)) {
        LOG_ERR("Python T2W: init 命令发送失败\n");
        return false;
    }
    
    print_with_timestamp("Python T2W init 响应: %s\n", response.c_str());
    return response.find("\"status\":\"ok\"") != std::string::npos || 
           response.find("\"status\": \"ok\"") != std::string::npos;
}

static bool set_python_t2w_ref_audio(struct omni_context * ctx_omni, const std::string& ref_audio_path) {
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "{\"cmd\":\"set_ref_audio\",\"ref_audio_path\":\"%s\"}", ref_audio_path.c_str());
    
    std::string response;
    if (!send_python_t2w_command(ctx_omni, cmd, response)) {
        LOG_ERR("Python T2W: set_ref_audio 命令发送失败\n");
        return false;
    }
    
    print_with_timestamp("Python T2W set_ref_audio 响应: %s\n", response.c_str());
    return response.find("\"status\":\"ok\"") != std::string::npos ||
           response.find("\"status\": \"ok\"") != std::string::npos;
}

static bool process_python_t2w_tokens(struct omni_context * ctx_omni, 
                                const std::vector<int32_t>& tokens, 
                                bool last_chunk, 
                                const std::string& output_path,
                                double& inference_time_ms,
                                double& audio_duration) {
    std::string tokens_json = "[";
    for (size_t i = 0; i < tokens.size(); i++) {
        if (i > 0) tokens_json += ",";
        tokens_json += std::to_string(tokens[i]);
    }
    tokens_json += "]";
    
    char cmd[8192];
    snprintf(cmd, sizeof(cmd), 
             "{\"cmd\":\"process\",\"tokens\":%s,\"last_chunk\":%s,\"output_path\":\"%s\"}",
             tokens_json.c_str(), 
             last_chunk ? "true" : "false",
             output_path.c_str());
    
    std::string response;
    if (!send_python_t2w_command(ctx_omni, cmd, response)) {
        LOG_ERR("Python T2W: process 命令发送失败\n");
        return false;
    }
    
    size_t pos = response.find("\"inference_time_ms\":");
    if (pos != std::string::npos) {
        inference_time_ms = atof(response.c_str() + pos + 20);
    }
    pos = response.find("\"audio_duration\":");
    if (pos != std::string::npos) {
        audio_duration = atof(response.c_str() + pos + 17);
    }
    
    return response.find("\"status\":\"ok\"") != std::string::npos ||
           response.find("\"status\": \"ok\"") != std::string::npos;
}

static bool reset_python_t2w_cache(struct omni_context * ctx_omni) {
    std::string response;
    if (!send_python_t2w_command(ctx_omni, "{\"cmd\":\"reset\"}", response)) {
        LOG_ERR("Python T2W: reset 命令发送失败\n");
        return false;
    }
    return response.find("\"status\":\"ok\"") != std::string::npos ||
           response.find("\"status\": \"ok\"") != std::string::npos;
}


// Signals the end of a simplex turn's audio; omni-cli and the test drivers poll this file.
static void write_generation_done_flag(const std::string & tts_wav_dir, int last_wav_idx) {
    const std::string path = tts_wav_dir + "/generation_done.flag";
    FILE * f = fopen(path.c_str(), "w");
    if (!f) {
        LOG_ERR("failed to write %s\n", path.c_str());
        return;
    }
    fprintf(f, "%d\n", last_wav_idx);
    fclose(f);
    print_with_timestamp("T2W: wrote %s (last_wav=%d)\n", path.c_str(), last_wav_idx);
}

// Python Token2Wav thread function
void t2w_thread_func_python(struct omni_context * ctx_omni, common_params *params) {
    print_with_timestamp("T2W thread (Python) started\n");
    fflush(stdout);
    
    auto& queue = ctx_omni->t2w_thread_info->queue;
    auto& mtx = ctx_omni->t2w_thread_info->mtx;
    auto& cv = ctx_omni->t2w_thread_info->cv;
    
    // Token2Wav sliding window parameters
    constexpr int32_t CHUNK_SIZE = 25;      // Main chunk size (25 tokens = 1s audio)
    constexpr int32_t PRE_LOOKAHEAD = 3;    // Lookahead for overlap
    constexpr int32_t WINDOW_SIZE = CHUNK_SIZE + PRE_LOOKAHEAD;  // 28
    
    // Buffer to accumulate tokens (for sliding window)
    std::vector<int32_t> token_buffer = {4218, 4218, 4218};
    
    const std::string& base_output_dir = ctx_omni->base_output_dir;
    
    // Helper function to get round-specific output directory
    auto get_wav_output_dir = [&]() -> std::string {
        if (!ctx_omni->duplex_mode) {
            char round_dir[512];
            snprintf(round_dir, sizeof(round_dir), "%s/round_%03d/tts_wav", 
                     base_output_dir.c_str(), ctx_omni->simplex_round_idx.load());
            return std::string(round_dir);
        } else {
            return base_output_dir + "/tts_wav";
        }
    };
    
    int last_round_idx = ctx_omni->simplex_round_idx;
    std::string tts_wav_output_dir = get_wav_output_dir();
    int wav_idx = 0;
    const int sample_rate = 24000;
    
    {
        cross_platform_mkdir_p(tts_wav_output_dir);
    }
    
    while (ctx_omni->t2w_thread_running) {
        if (ctx_omni->break_event.load()) {
            std::lock_guard<std::mutex> lock(mtx);
            while (!queue.empty()) {
                T2WOut *t2w_out = queue.front();
                queue.pop();
                delete t2w_out;
            }
            ctx_omni->break_event = false;
            token_buffer = {4218, 4218, 4218};
            wav_idx = 0;
            
            if (!ctx_omni->duplex_mode) {
                ctx_omni->wav_turn_base += 1000;
            }
            
            if (!ctx_omni->duplex_mode && ctx_omni->simplex_round_idx != last_round_idx) {
                last_round_idx = ctx_omni->simplex_round_idx;
                tts_wav_output_dir = get_wav_output_dir();
                cross_platform_mkdir_p(tts_wav_output_dir);
            }
            
            reset_python_t2w_cache(ctx_omni);
            continue;
        }
        
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [&] { return !queue.empty() || !ctx_omni->t2w_thread_running; });
        
        if (!ctx_omni->t2w_thread_running && queue.empty()) {
            break;
        }
        
        if (ctx_omni->break_event.load()) {
            lock.unlock();
            continue;
        }
        
        // Get all available tokens from queue
        std::vector<llama_token> new_tokens;
        bool is_final = false;
        bool is_chunk_end = false;
        int received_round_idx = -1;
        
        while (!queue.empty()) {
            T2WOut *t2w_out = queue.front();
            queue.pop();
            new_tokens.insert(new_tokens.end(), t2w_out->audio_tokens.begin(), t2w_out->audio_tokens.end());
            is_final = is_final || t2w_out->is_final;
            is_chunk_end = is_chunk_end || t2w_out->is_chunk_end;
            if (t2w_out->round_idx >= 0) {
                received_round_idx = t2w_out->round_idx;
            }
            delete t2w_out;
        }
        
        AudioWork<T2WThreadInfo> work(*ctx_omni->t2w_thread_info);
        lock.unlock();
        
        if (new_tokens.empty() && !is_chunk_end && !is_final) {
            continue;
        }
        
        if (!ctx_omni->duplex_mode && received_round_idx >= 0 && received_round_idx != last_round_idx) {
            print_with_timestamp("T2W(Python): round_idx changed %d -> %d (from T2WOut), updating output dir\n",
                                last_round_idx, received_round_idx);
            last_round_idx = received_round_idx;
            tts_wav_output_dir = get_wav_output_dir();
            cross_platform_mkdir_p(tts_wav_output_dir);
            wav_idx = 0;
        }
        
        // Add new tokens to buffer
        token_buffer.insert(token_buffer.end(), new_tokens.begin(), new_tokens.end());
        
        if (!ctx_omni->python_t2w_initialized) {
            continue;
        }
        
        bool need_flush = false;
        size_t min_process_threshold = WINDOW_SIZE;
        
        if (!ctx_omni->duplex_mode) {
            need_flush = is_final || is_chunk_end;
        } else {
            need_flush = is_final;
        }

        if (is_final && token_buffer.empty()) {
            print_with_timestamp("T2W(Python): is_final=true but token_buffer empty, calling reset directly\n");
            reset_python_t2w_cache(ctx_omni);
            continue;
        }
        
        // Process windows using sliding window
        while (token_buffer.size() >= min_process_threshold || (need_flush && !token_buffer.empty())) {
            size_t process_size = std::min(token_buffer.size(), (size_t)WINDOW_SIZE);
            bool is_last_window = need_flush && (token_buffer.size() <= WINDOW_SIZE);
            
            std::vector<int32_t> window(token_buffer.begin(), token_buffer.begin() + process_size);
            
            std::string wav_path = tts_wav_output_dir + "/wav_" + std::to_string(ctx_omni->wav_turn_base + wav_idx) + ".wav";
            
            double inference_time_ms = 0;
            double audio_duration = 0;
            
            if (process_python_t2w_tokens(ctx_omni, window, is_last_window, wav_path, inference_time_ms, audio_duration)) {
                // Audio output callback (for WS protocol) — read the WAV and pass float32 samples
                if (ctx_omni->audio_output_cb && audio_duration > 0) {
                    std::vector<int16_t> pcm;
                    if (read_wav_pcm16_data(wav_path, pcm)) {
                        std::vector<float> float_samples(pcm.size());
                        for (size_t i = 0; i < pcm.size(); ++i) {
                            float_samples[i] = static_cast<float>(pcm[i]) / 32768.0f;
                        }
                        ctx_omni->audio_output_cb(float_samples.data(), static_cast<int>(float_samples.size()), 24000, is_last_window);
                    } else {
                        LOG_ERR("Python T2W: failed to read WAV data chunk from %s\n", wav_path.c_str());
                    }
                }

                if (audio_duration > 0) {
                    auto wav_complete_time = std::chrono::high_resolution_clock::now();
                    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        wav_complete_time - ctx_omni->stream_decode_start_time).count();
                    
                    if (wav_idx == 0) {
                        print_with_timestamp("🎉 First Audio Response: %lldms\n", (long long)elapsed_ms);
                    }
                    
                    float rtf = (float)(inference_time_ms / 1000.0) / audio_duration;
                    print_with_timestamp("T2W(Python): wav_%d.wav | %.2fs audio | %.1fms inference | RTF=%.2f | t=%lldms\n",
                                        ctx_omni->wav_turn_base + wav_idx, audio_duration, inference_time_ms, rtf, (long long)elapsed_ms);
                    wav_idx++;
                    
                }
            } else {
                LOG_ERR("T2W(Python): process 失败\n");
            }
            
            // Slide window
            if (!ctx_omni->duplex_mode) {
                if (token_buffer.size() > CHUNK_SIZE) {
                    token_buffer.erase(token_buffer.begin(), token_buffer.begin() + CHUNK_SIZE);
                } else {
                    token_buffer.clear();
                }
            } else {
                size_t slide_amount;
                if (is_last_window) {
                    slide_amount = token_buffer.size();
                } else if (token_buffer.size() > CHUNK_SIZE) {
                    slide_amount = CHUNK_SIZE;
                } else if (token_buffer.size() > PRE_LOOKAHEAD) {
                    slide_amount = token_buffer.size() - PRE_LOOKAHEAD;
                } else {
                    slide_amount = 0;
                }
                
                if (slide_amount > 0 && slide_amount <= token_buffer.size()) {
                    token_buffer.erase(token_buffer.begin(), token_buffer.begin() + slide_amount);
                } else if (slide_amount > token_buffer.size()) {
                    token_buffer.clear();
                }
            }
            
            if (is_last_window) {
                if (is_final) {
                    write_generation_done_flag(tts_wav_output_dir,
                                               wav_idx > 0 ? ctx_omni->wav_turn_base + wav_idx - 1 : 0);
                    
                    token_buffer = {4218, 4218, 4218};
                    
                    reset_python_t2w_cache(ctx_omni);
                    
                    if (!ctx_omni->duplex_mode) {
                        wav_idx = 0;
                        ctx_omni->wav_turn_base += 1000;
                    }
                    
                    if (!ctx_omni->duplex_mode && ctx_omni->simplex_round_idx != last_round_idx) {
                        last_round_idx = ctx_omni->simplex_round_idx;
                        tts_wav_output_dir = get_wav_output_dir();
                        cross_platform_mkdir_p(tts_wav_output_dir);
                    }
                }
                break;
            }
        }
    }
    
    print_with_timestamp("T2W(Python) 线程: 停止\n");
    fflush(stdout);
}

// ==============================================================================
// T2W Thread Function (C++ Token2Wav)
// ==============================================================================
// 
// 
// 
// 
// 
//                                              ↓
// ==============================================================================
static bool write_o5_t2w_wav(const std::string & path, const std::vector<float> & pcm) {
    std::ofstream file(path, std::ios::binary);
    if (!file || pcm.size() > (UINT32_MAX - 36) / 2) {
        return false;
    }
    auto u16 = [&](uint16_t value) {
        char bytes[] = {static_cast<char>(value), static_cast<char>(value >> 8)};
        file.write(bytes, 2);
    };
    auto u32 = [&](uint32_t value) {
        char bytes[] = {static_cast<char>(value), static_cast<char>(value >> 8), static_cast<char>(value >> 16),
                        static_cast<char>(value >> 24)};
        file.write(bytes, 4);
    };
    file.write("RIFF", 4);
    u32(36 + static_cast<uint32_t>(pcm.size() * 2));
    file.write("WAVEfmt ", 8);
    u32(16);
    u16(1);
    u16(1);
    u32(24000);
    u32(48000);
    u16(2);
    u16(16);
    file.write("data", 4);
    u32(static_cast<uint32_t>(pcm.size() * 2));
    for (float sample : pcm) {
        if (!std::isfinite(sample)) {
            return false;
        }
        u16(static_cast<uint16_t>(static_cast<int16_t>(std::clamp(sample, -1.0f, 1.0f) * 32767.0f)));
    }
    return file.good();
}

static void t2w_thread_func_o5(omni_context * ctx) {
    auto & info = *ctx->t2w_thread_info;
    auto & session = *ctx->token2wav_session;
    // FC turns use the turn-start silence prefix; regular duplex uses force flush.
    session.set_fc_turn_start(ctx->fc_mode);
    if (!session.begin_turn()) {
        LOG_ERR("O5 T2W initial turn reset failed\n");
        ctx->audio_failed.store(true);
        if (ctx->duplex_unit_cb) ctx->duplex_unit_cb(-1, {}, false);
        return;
    }
    int round = -1;
    bool new_turn = false;
    std::vector<float> unit_pcm;
    bool pcm_sent = false;
    int wav_index = 0;
    while (ctx->t2w_thread_running) {
        std::unique_ptr<T2WOut> event;
        std::optional<AudioWork<T2WThreadInfo>> work;
        {
            std::unique_lock<std::mutex> lock(info.mtx);
            info.cv.wait(lock, [&] {
                return !info.queue.empty() || !ctx->t2w_thread_running || ctx->break_event.load();
            });
            if (!ctx->t2w_thread_running) {
                break;
            }
            if (ctx->break_event.load()) {
                while (!info.queue.empty()) {
                    delete info.queue.front();
                    info.queue.pop();
                }
                lock.unlock();
                if (!session.abort_turn()) {
                    LOG_ERR("O5 T2W abort failed\n");
                    ctx->audio_failed.store(true);
                    break;
                }
                unit_pcm.clear();
                pcm_sent = false;
                new_turn = false;
                lock.lock();
                ctx->break_event.store(false);
                info.cv.notify_all();
                continue;
            }
            event.reset(info.queue.front());
            info.queue.pop();
            work.emplace(info);
        }
        info.cv.notify_all();
        if (event->abort_turn) {
            if (!session.abort_turn()) {
                LOG_ERR("O5 T2W abort failed on mid-turn listen\n");
                ctx->audio_failed.store(true);
                if (ctx->duplex_unit_cb) ctx->duplex_unit_cb(-1, {}, false);
                break;
            }
            if (ctx->duplex_unit_cb) {
                ctx->duplex_unit_cb(event->round_idx, {}, true);
            }
            unit_pcm.clear();
            pcm_sent = false;
            new_turn = false;
            continue;
        }
        if (new_turn || (!ctx->duplex_mode && round >= 0 && event->round_idx != round)) {
            if (!session.begin_turn()) {
                LOG_ERR("O5 T2W begin failed\n");
                ctx->audio_failed.store(true);
                if (ctx->duplex_unit_cb) ctx->duplex_unit_cb(-1, {}, false);
                break;
            }
            unit_pcm.clear();
            pcm_sent = false;
            new_turn = false;
        }
        if (!ctx->duplex_mode && event->round_idx != round) {
            wav_index = 0;
            round = event->round_idx;
        }
        std::vector<float> pcm;
        const auto t_feed0 = std::chrono::high_resolution_clock::now();
        bool success =
            session.feed_unit(event->audio_tokens,
                              event->flush_mode >= 0 ? event->flush_mode == 1 : (ctx->duplex_mode && event->is_chunk_end),
                              event->is_final, pcm);
        const double t2w_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_feed0).count();
        {
            const double audio_s = (double) pcm.size() / 24000.0;
            print_with_timestamp("[prof] t2w tok_in=%d audio=%.3fs t2w_ms=%.1f rtf=%.2f flush=%d final=%d\n",
                                 (int) event->audio_tokens.size(), audio_s, t2w_ms,
                                 audio_s > 0.0 ? (t2w_ms / 1000.0) / audio_s : 0.0,
                                 (int) event->is_chunk_end, (int) event->is_final);
        }
        if (!success) {
            LOG_ERR("O5 T2W inference failed\n");
            ctx->audio_failed.store(true);
            if (ctx->duplex_unit_cb) ctx->duplex_unit_cb(-1, {}, false);
            session.abort_turn();
            unit_pcm.clear();
            pcm_sent = false;
        } else if (!ctx->break_event.load()) {
            unit_pcm.insert(unit_pcm.end(), pcm.begin(), pcm.end());
            bool boundary = !ctx->duplex_mode || event->is_chunk_end || event->is_final;
            // A full second of PCM may be ready after just three lookahead
            // tokens. Send it now instead of blocking on the Talker's suffix.
            // Skip short chunks (left padding), FC and unit-based consumers.
            static const bool eager_pcm = [] {
                const char * s = std::getenv("OMNI_O5_EAGER_PCM");
                return s && std::strcmp(s, "1") == 0;
            }();
            if (!boundary && !pcm_sent && event->flush_mode == 2 && eager_pcm &&
                !ctx->fc_mode && !ctx->duplex_unit_cb &&
                ctx->audio_output_cb && unit_pcm.size() == 24000) {
                ctx->audio_output_unit_index.store(event->unit_index);
                ctx->audio_output_cb(unit_pcm.data(), unit_pcm.size(), 24000, false);
                pcm_sent = true; // retain PCM for the ordinary per-unit WAV
                print_with_timestamp("[speech] early PCM unit=%d\n", event->unit_index);
            }
            if (boundary) {
                if (ctx->duplex_mode && !ctx->fc_mode && !event->is_final && !unit_pcm.empty() && unit_pcm.size() < 24000) {
                    unit_pcm.insert(unit_pcm.begin(), 24000 - unit_pcm.size(), 0.0f);
                }
                if (ctx->duplex_unit_cb) {
                    ctx->duplex_unit_cb(event->round_idx, unit_pcm, event->is_final);
                } else if (!pcm_sent && ctx->audio_output_cb && (!unit_pcm.empty() || event->is_final) && !ctx->break_event.load()) {
                    if (std::getenv("OMNI_SPEECH_BENCH")) {
                        uint64_t h = 14695981039346656037ULL;
                        size_t first = 0;
                        while (first < unit_pcm.size() && std::abs(unit_pcm[first]) < 0.005f) ++first;
                        for (float sample : unit_pcm) {
                            uint32_t bits;
                            std::memcpy(&bits, &sample, sizeof(bits));
                            h = (h ^ bits) * 1099511628211ULL;
                        }
                        print_with_timestamp("[speech] pcm=%zu hash=%016llx final=%d first=%zu\n", unit_pcm.size(), (unsigned long long) h, int(event->is_final), first);
                    }
                    ctx->audio_retry_start = event->retry_start;
                    ctx->audio_output_unit_index.store(event->unit_index);
                    ctx->audio_output_cb(unit_pcm.empty() ? nullptr : unit_pcm.data(), unit_pcm.size(), 24000,
                                         event->is_final);
                    ctx->audio_retry_start = false;
                }
                std::string dir = ctx->base_output_dir;
                if (!ctx->duplex_mode) {
                    char suffix[32];
                    std::snprintf(suffix, sizeof(suffix), "/round_%03d", std::max(0, round));
                    dir += suffix;
                }
                dir += "/tts_wav";
                if (!ctx->duplex_unit_cb && !unit_pcm.empty() && cross_platform_mkdir_p(dir)) {
                    const int base = ctx->duplex_mode && event->round_idx < 0
                            ? ctx->wav_turn_base.load() : std::max(0, event->round_idx) * 1000;
                    auto path = dir + "/wav_" + std::to_string(base + wav_index++) + ".wav";
                    if (!write_o5_t2w_wav(path, unit_pcm)) {
                        LOG_ERR("O5 T2W WAV write failed: %s\n", path.c_str());
                    }
                }
                unit_pcm.clear();
                pcm_sent = false;
                if (!ctx->duplex_mode && event->is_final && cross_platform_mkdir_p(dir)) {
                    write_generation_done_flag(dir, wav_index > 0 ? std::max(0, round) * 1000 + wav_index - 1 : 0);
                }
            }
            new_turn = event->is_final;
        }
        if (ctx->unit_timing_cb) {
            const double t2w_unit_ms = (success && !event->audio_tokens.empty()) ? t2w_ms : -1.0;
            ctx->unit_timing_cb(event->unit_index, event->tts_prep_ms, event->tts_ms, t2w_unit_ms);
        }
    }
}

void t2w_thread_func_cpp(struct omni_context * ctx_omni, common_params * params) {
    if (ctx_omni->version == omni::OmniVersion::O5) {
        if (ctx_omni->token2wav_initialized && ctx_omni->token2wav_session) {
            t2w_thread_func_o5(ctx_omni);
        }
        return;
    }
    print_with_timestamp("T2W thread (C++) started\n");
    fflush(stdout);
    
    auto& queue = ctx_omni->t2w_thread_info->queue;
    auto& mtx = ctx_omni->t2w_thread_info->mtx;
    auto& cv = ctx_omni->t2w_thread_info->cv;
    
    // Token2Wav sliding window parameters
    constexpr int32_t CHUNK_SIZE = 25;      // Main chunk size (25 tokens = 1s audio)
    constexpr int32_t PRE_LOOKAHEAD = 3;    // Lookahead for overlap
    constexpr int32_t WINDOW_SIZE = CHUNK_SIZE + PRE_LOOKAHEAD;  // 28
    
    // Buffer to accumulate tokens (for sliding window)
    std::vector<int32_t> token_buffer = {4218, 4218, 4218};
    
    const std::string& base_output_dir = ctx_omni->base_output_dir;
    
    auto get_wav_output_dir = [&]() -> std::string {
        if (!ctx_omni->duplex_mode) {
            char round_dir[512];
            snprintf(round_dir, sizeof(round_dir), "%s/round_%03d/tts_wav", 
                     base_output_dir.c_str(), ctx_omni->simplex_round_idx.load());
            return std::string(round_dir);
        } else {
            return base_output_dir + "/tts_wav";
        }
    };
    
    int last_round_idx = -1;
    
    std::string tts_wav_output_dir = get_wav_output_dir();
    int wav_idx = 0;
    const int sample_rate = omni::flow::Token2Wav::kSampleRate;
    
    while (ctx_omni->t2w_thread_running) {
        if (ctx_omni->break_event.load()) {
            std::lock_guard<std::mutex> lock(mtx);
            while (!queue.empty()) {
                T2WOut *t2w_out = queue.front();
                queue.pop();
                delete t2w_out;
            }
            ctx_omni->break_event = false;
            token_buffer = {4218, 4218, 4218};
            wav_idx = 0;
            
            if (!ctx_omni->duplex_mode) {
                ctx_omni->wav_turn_base += 1000;
            }
            
            if (!ctx_omni->duplex_mode && ctx_omni->simplex_round_idx != last_round_idx) {
                last_round_idx = ctx_omni->simplex_round_idx;
                tts_wav_output_dir = get_wav_output_dir();
                print_with_timestamp("T2W thread: interrupt, output dir %s\n", tts_wav_output_dir.c_str());
            }
            continue;
        }
        
        std::unique_lock<std::mutex> lock(mtx);
        
        // Wait for queue to have data or thread to stop
        cv.wait(lock, [&] { return !queue.empty() || !ctx_omni->t2w_thread_running || ctx_omni->break_event.load(); });
        auto dequeue_time = std::chrono::steady_clock::now();
        
        if (!ctx_omni->t2w_thread_running && queue.empty()) {
            break;
        }
        
        if (ctx_omni->break_event.load()) {
            lock.unlock();
            continue;
        }
        
        // Get all available tokens from queue
        std::vector<llama_token> new_tokens;
        bool is_final = false;
        bool is_chunk_end = false;
        int received_round_idx = -1;
        
        std::chrono::steady_clock::time_point oldest_enqueue_time = dequeue_time;
        bool have_enqueue_time = false;
        while (!queue.empty()) {
            T2WOut *t2w_out = queue.front();
            queue.pop();
            if (!have_enqueue_time || t2w_out->enqueue_time < oldest_enqueue_time) {
                oldest_enqueue_time = t2w_out->enqueue_time;
                have_enqueue_time = true;
            }
            
            new_tokens.insert(new_tokens.end(), t2w_out->audio_tokens.begin(), t2w_out->audio_tokens.end());
            is_final = is_final || t2w_out->is_final;
            is_chunk_end = is_chunk_end || t2w_out->is_chunk_end;
            if (t2w_out->round_idx >= 0) {
                received_round_idx = t2w_out->round_idx;
            }
            delete t2w_out;
        }
        
        AudioWork<T2WThreadInfo> work(*ctx_omni->t2w_thread_info);
        lock.unlock();
        
        if (new_tokens.empty() && !is_chunk_end && !is_final) {
            continue;
        }
        
        int effective_round_idx = (received_round_idx >= 0) ? received_round_idx : ctx_omni->simplex_round_idx.load();
        
        if (!ctx_omni->duplex_mode && effective_round_idx != last_round_idx) {
            print_with_timestamp("T2W thread: round switch (%d -> %d)，updating output dir\n",
                                last_round_idx, effective_round_idx);
            
            last_round_idx = effective_round_idx;
            
            tts_wav_output_dir = base_output_dir + "/round_" + 
                                 (effective_round_idx < 100 ? (effective_round_idx < 10 ? "00" : "0") : "") + 
                                 std::to_string(effective_round_idx) + "/tts_wav";
            
            wav_idx = 0;
            ctx_omni->wav_turn_base = effective_round_idx * 1000;
            token_buffer = {4218, 4218, 4218};
            
            print_with_timestamp("T2W thread: new output dir %s\n", tts_wav_output_dir.c_str());
            
            cross_platform_mkdir_p(tts_wav_output_dir);
        }
        
        // Add new tokens to buffer
        size_t buffer_before = token_buffer.size();
        token_buffer.insert(token_buffer.end(), new_tokens.begin(), new_tokens.end());
        const double queue_wait_ms = have_enqueue_time
            ? std::chrono::duration<double, std::milli>(dequeue_time - oldest_enqueue_time).count()
            : 0.0;
        
        if (new_tokens.size() > 0) {
            std::string tokens_str = "[";
            for (size_t i = 0; i < std::min(new_tokens.size(), (size_t)10); i++) {
                tokens_str += std::to_string(new_tokens[i]);
                if (i < std::min(new_tokens.size(), (size_t)10) - 1) tokens_str += ",";
            }
            if (new_tokens.size() > 10) {
                tokens_str += "...";
                for (size_t i = new_tokens.size() - 3; i < new_tokens.size(); i++) {
                    tokens_str += "," + std::to_string(new_tokens[i]);
                }
            }
            tokens_str += "]";
        }
        
        // Check if token2wav is initialized
        if (!ctx_omni->token2wav_initialized || !ctx_omni->token2wav_session) {
            if (!new_tokens.empty()) {
                LOG_ERR("T2W thread: token2wav is not initialized, dropping %zu audio tokens\n", new_tokens.size());
                ctx_omni->audio_failed.store(true);
            }
            continue;
        }
        
        bool need_flush = false;
        size_t min_process_threshold = WINDOW_SIZE;
        
        if (!ctx_omni->duplex_mode) {
            need_flush = is_final || is_chunk_end;
        } else {
            need_flush = is_final;
        }
        
        // Process windows using sliding window
        int process_count = 0;
        while (token_buffer.size() >= min_process_threshold || (need_flush && !token_buffer.empty())) {
            // Determine how many tokens to process
            size_t process_size = std::min(token_buffer.size(), (size_t)WINDOW_SIZE);
            bool is_last_window = is_final && (token_buffer.size() <= WINDOW_SIZE);
            
            std::vector<int32_t> window(token_buffer.begin(), token_buffer.begin() + process_size);
            
            // Time the inference
            auto t2w_start = std::chrono::high_resolution_clock::now();
            
            std::vector<float> chunk_wav;
            if (ctx_omni->token2wav_session->feed_window(window, is_last_window, chunk_wav)) {
                auto t2w_end = std::chrono::high_resolution_clock::now();
                double t2w_ms = std::chrono::duration<double, std::milli>(t2w_end - t2w_start).count();
                
                if (!chunk_wav.empty()) {
                    // Audio output callback (for WS protocol)
                    if (ctx_omni->audio_output_cb) {
                        ctx_omni->audio_output_cb(chunk_wav.data(), static_cast<int>(chunk_wav.size()),
                                                  sample_rate, is_last_window);
                    }

                    // Write WAV file
                    std::string wav_path = tts_wav_output_dir + "/wav_" + std::to_string(ctx_omni->wav_turn_base + wav_idx) + ".wav";
                    
                    const int16_t num_channels = 1;
                    const int16_t bits_per_sample = 16;
                    const int16_t block_align = num_channels * (bits_per_sample / 8);
                    const int32_t byte_rate = sample_rate * block_align;
                    
                    std::vector<int16_t> pcm(chunk_wav.size());
                    for (size_t i = 0; i < chunk_wav.size(); ++i) {
                        float x = chunk_wav[i];
                        if (!std::isfinite(x)) x = 0.0f;
                        x = std::max(-1.0f, std::min(1.0f, x));
                        pcm[i] = (int16_t)(x * 32767.0f);
                    }
                    
                    uint32_t data_bytes = (uint32_t)(pcm.size() * sizeof(int16_t));
                    uint32_t riff_size = 36u + data_bytes;
                    
                    FILE* f_wav = fopen(wav_path.c_str(), "wb");
                    if (f_wav) {
                        fwrite("RIFF", 1, 4, f_wav);
                        fwrite(&riff_size, 4, 1, f_wav);
                        fwrite("WAVE", 1, 4, f_wav);
                        fwrite("fmt ", 1, 4, f_wav);
                        uint32_t fmt_size = 16;
                        uint16_t audio_format = 1;
                        fwrite(&fmt_size, 4, 1, f_wav);
                        fwrite(&audio_format, 2, 1, f_wav);
                        fwrite(&num_channels, 2, 1, f_wav);
                        fwrite(&sample_rate, 4, 1, f_wav);
                        fwrite(&byte_rate, 4, 1, f_wav);
                        fwrite(&block_align, 2, 1, f_wav);
                        fwrite(&bits_per_sample, 2, 1, f_wav);
                        fwrite("data", 1, 4, f_wav);
                        fwrite(&data_bytes, 4, 1, f_wav);
                        fwrite(pcm.data(), 1, data_bytes, f_wav);
                        fclose(f_wav);
                        
                        float audio_duration = chunk_wav.size() / (float)sample_rate;
                        float rtf = (float)(t2w_ms / 1000.0) / audio_duration;
                        
                        auto wav_complete_time = std::chrono::high_resolution_clock::now();
                        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            wav_complete_time - ctx_omni->stream_decode_start_time).count();
                        
                        if (wav_idx == 0) {
                            print_with_timestamp("🎉 First Audio Response: %lldms\n", (long long)elapsed_ms);
                        }
                        print_with_timestamp("T2W thread: wav_%d.wav | %.2fs audio | %.1fms inference | RTF=%.2f | t=%lldms | queue_wait=%.1fms\n",
                                            ctx_omni->wav_turn_base + wav_idx, audio_duration, t2w_ms, rtf, (long long)elapsed_ms, queue_wait_ms);
                        wav_idx++;
                    }
                }
            } else {
                LOG_ERR("T2W thread: feed_window failed\n");
                ctx_omni->audio_failed.store(true);
            }
            
            // Slide window by CHUNK_SIZE (25), keep last PRE_LOOKAHEAD (3) for overlap
            size_t buffer_before_slide = token_buffer.size();
            
            if (!ctx_omni->duplex_mode) {
                // Slide window by CHUNK_SIZE (25), keep last PRE_LOOKAHEAD (3) for overlap
                if (token_buffer.size() > CHUNK_SIZE) {
                    token_buffer.erase(token_buffer.begin(), token_buffer.begin() + CHUNK_SIZE);
                } else {
                    token_buffer.clear();
                }
            } else {
                // Python: self.token2wav_buffer = self.token2wav_buffer[min(CHUNK_SIZE, chunk_to_process - self.pre_lookahead):]
                size_t slide_amount;
                if (is_last_window) {
                    slide_amount = token_buffer.size();
                } else if (token_buffer.size() > CHUNK_SIZE) {
                    slide_amount = CHUNK_SIZE;
                } else if (token_buffer.size() > PRE_LOOKAHEAD) {
                    slide_amount = token_buffer.size() - PRE_LOOKAHEAD;
                } else {
                    slide_amount = 0;
                }
                
                if (slide_amount > 0 && slide_amount <= token_buffer.size()) {
                    token_buffer.erase(token_buffer.begin(), token_buffer.begin() + slide_amount);
                } else if (slide_amount > token_buffer.size()) {
                    token_buffer.clear();
                }
            }
            process_count++;
            
            if (is_last_window) {
                // Python: if is_last_chunk: stream(..., last_chunk=True); buffer = []
                if (is_final) {
                    write_generation_done_flag(tts_wav_output_dir,
                                               wav_idx > 0 ? ctx_omni->wav_turn_base + wav_idx - 1 : 0);
                    
                    token_buffer = {4218, 4218, 4218};
                    
                    if (!ctx_omni->duplex_mode) {
                        wav_idx = 0;
                        ctx_omni->wav_turn_base += 1000;
                    }
                    
                    if (!ctx_omni->duplex_mode && ctx_omni->simplex_round_idx != last_round_idx) {
                        last_round_idx = ctx_omni->simplex_round_idx;
                        tts_wav_output_dir = get_wav_output_dir();
                        print_with_timestamp("T2W thread: round done, output dir %s\n", tts_wav_output_dir.c_str());
                        cross_platform_mkdir_p(tts_wav_output_dir);
                    }
                }
                break;
            }
        }
        
    }
    
    print_with_timestamp("T2W(C++) thread stopped\n");
    fflush(stdout);
}

void t2w_thread_func(struct omni_context * ctx_omni, common_params *params) {
    if (ctx_omni->version == omni::OmniVersion::O5) { t2w_thread_func_o5(ctx_omni); return; }
    if (ctx_omni->use_python_token2wav) {
        t2w_thread_func_python(ctx_omni, params);
    } else {
        t2w_thread_func_cpp(ctx_omni, params);
    }
}

// ============================================================================
// ===== DUPLEX PIPELINE (Stage 1) =============================================
// ============================================================================
//
//
//
//   ┌──────────────┐   encoder_queue   ┌─────────────────────┐   prefill_queue
//   │ duplex_      │─────push─────────▶│ duplex_encoder_     │──push────────┐
//   │ prefill()    │                   │ thread_func         │              │
//   └──────────────┘                   │  · VPM encode       │              ▼
//                                      │  · APM encode       │   ┌────────────────────┐
//                                      │  · pack embeds      │   │ duplex_llm_thread_ │
//                                      └─────────────────────┘   │ func               │
//                                                                │  · drain prefill   │
//   ┌──────────────┐   pending_decode                            │  · decode chunk    │
//   │ duplex_      │──set────────────────────────────────────────▶│  · push → tts_q   │
//   │ decode()     │◀──decode_done_cv────────────────────────────│  · push → text_q   │
//   └──────────────┘                                             └──────────┬─────────┘
//                                                                           │
//                                 existing tts_thread_func_duplex <─────────┘
//
//
// ============================================================================
// NOTE: DuplexEncodeReq / DuplexPrefillPacket / DuplexDecodeReq / DuplexPipeline
// ============================================================================

static void duplex_encoder_thread_func(omni_context * ctx_omni, common_params * params);
static void duplex_llm_thread_func(omni_context * ctx_omni, common_params * params);
static bool duplex_init_emb_cache(omni_context * ctx_omni);

static void duplex_start_threads(omni_context * ctx_omni, common_params * params) {
    if (!ctx_omni || !ctx_omni->duplex_mode) return;

    if (ctx_omni->duplex == nullptr) {
        ctx_omni->duplex = new DuplexPipeline();
    }
    DuplexPipeline * dup = ctx_omni->duplex;

    if (dup->running.load()) return;

    dup->running.store(true);

    if (!dup->emb_cache.initialized) {
        duplex_init_emb_cache(ctx_omni);
    }

    if (!dup->encoder_thread.joinable()) {
        dup->encoder_thread = std::thread(duplex_encoder_thread_func, ctx_omni, params);
        print_with_timestamp("Duplex: encoder_thread created\n");
    }
    if (!dup->llm_thread.joinable()) {
        dup->llm_thread = std::thread(duplex_llm_thread_func, ctx_omni, params);
        print_with_timestamp("Duplex: llm_thread created\n");
    }
}

// Pair each wakeup with the mutex protecting its wait predicate.
static void duplex_wake_workers(omni_context * ctx) {
    if (auto * dup = ctx->duplex) {
        { std::lock_guard<std::mutex> lock(dup->encoder_mtx); }
        dup->encoder_cv.notify_all();
        { std::lock_guard<std::mutex> lock(dup->llm_mtx); }
        dup->llm_cv.notify_all();
        dup->decode_done_cv.notify_all();
    }
    { std::lock_guard<std::mutex> lock(ctx->hd_mtx); }
    ctx->hd_cv.notify_all();
    if (auto * tts = ctx->tts_thread_info) {
        { std::lock_guard<std::mutex> lock(tts->mtx); }
        tts->cv.notify_all();
    }
    if (auto * t2w = ctx->t2w_thread_info) {
        { std::lock_guard<std::mutex> lock(t2w->mtx); }
        t2w->cv.notify_all();
    }
}

static void duplex_stop_threads(omni_context * ctx_omni) {
    if (!ctx_omni || ctx_omni->duplex == nullptr) return;
    DuplexPipeline * dup = ctx_omni->duplex;

    dup->running.store(false);
    duplex_wake_workers(ctx_omni);

    if (dup->encoder_thread.joinable()) dup->encoder_thread.join();
    if (dup->llm_thread.joinable())     dup->llm_thread.join();

    if (dup->pending_decode) {
        dup->pending_decode->done.store(true);
        dup->pending_decode->ok.store(false);
        dup->decode_done_cv.notify_all();
        dup->pending_decode.reset();
    }

    delete dup;
    ctx_omni->duplex = nullptr;
    print_with_timestamp("Duplex: threads stopped & pipeline destroyed\n");
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
static void duplex_encoder_thread_func(omni_context * ctx_omni, common_params * params) {
    print_with_timestamp("Duplex: encoder_thread started (Stage 2: VPM || APM)\n");
    DuplexPipeline * dup = ctx_omni->duplex;
    const int hidden_size = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));

    while (dup->running.load()) {
        std::unique_ptr<DuplexEncodeReq> req;
        {
            std::unique_lock<std::mutex> lk(dup->encoder_mtx);
            dup->encoder_cv.wait(lk, [&]{
                return !dup->encoder_queue.empty() || !dup->running.load();
            });
            if (!dup->running.load()) break;
            if (ctx_omni->session_stop_event.load()) {
                dup->in_flight_prefill.fetch_sub((int) dup->encoder_queue.size());
                dup->encoder_queue = {};
                lk.unlock();
                dup->encoder_cv.notify_all();
                continue;
            }
            req = std::move(dup->encoder_queue.front());
            dup->encoder_queue.pop();
            dup->encoder_busy = true;
        }
        dup->encoder_cv.notify_all();
        struct EncoderBusyGuard {
            DuplexPipeline * dup;
            ~EncoderBusyGuard() {
                {
                    std::lock_guard<std::mutex> lk(dup->encoder_mtx);
                    dup->encoder_busy = false;
                }
                dup->encoder_cv.notify_all();
            }
        } encoder_busy_guard{dup};

        auto packet = std::make_unique<DuplexPrefillPacket>();
        packet->index = req->index;

        const bool has_img = req->decoded_image || req->image_bytes || !req->img_fname.empty();
        const bool has_aud = !req->aud_fname.empty() || (req->pcm && !req->pcm->empty());

        // Admit the next video unit after outstanding speech GPU work. Use one
        // shared deadline: a stalled voice queue must never block capture.
        static const int grace_ms = [] {
            const char * value = std::getenv("OMNI_O5_AUDIO_GRACE_MS");
            return value ? std::clamp(std::atoi(value), 0, 200) : 0;
        }();
        if (grace_ms && has_img && ctx_omni->version == omni::OmniVersion::O5 &&
            ctx_omni->use_tts && !ctx_omni->fc_mode && !ctx_omni->duplex_unit_cb &&
            ctx_omni->tts_thread_info && ctx_omni->t2w_thread_info) {
            using clock = std::chrono::steady_clock;
            const auto start = clock::now();
            const auto deadline = start + std::chrono::milliseconds(grace_ms);
            const auto aborted = [&] {
                return !dup->running.load() || ctx_omni->break_event.load() ||
                       ctx_omni->session_stop_event.load();
            };
            auto & talk = *ctx_omni->tts_thread_info;
            auto & wave = *ctx_omni->t2w_thread_info;
            {
                std::unique_lock<std::mutex> lock(talk.mtx);
                talk.cv.wait_until(lock, deadline, [&] { return (talk.queue.empty() && !talk.processing.load()) || aborted(); });
            }
            {
                std::unique_lock<std::mutex> lock(wave.mtx);
                wave.cv.wait_until(lock, deadline, [&] {
                    return (wave.queue.empty() && !wave.processing.load()) || aborted();
                });
            }
            const double waited = std::chrono::duration<double, std::milli>(clock::now()-start).count();
            if (waited > 1) print_with_timestamp("[speech] video index=%d grace_ms=%.1f\n", req->index, waited);
        }
        auto t_enc_begin = std::chrono::high_resolution_clock::now();

        static const int slice_cap = std::getenv("OMNI_SLICE_CAP") ? std::atoi(std::getenv("OMNI_SLICE_CAP")) : 1;
        int effective_slices = req->max_slice_nums;
        if (has_img && ctx_omni->version == omni::OmniVersion::O5 && req->hd_seq >= 0) {
            // strategy_hd: the slice count follows the previous unit's listen/speak result
            int slices = 1;
            {
                std::unique_lock<std::mutex> lk(ctx_omni->hd_mtx);
                while (ctx_omni->hd_units_decoded < req->hd_seq && dup->running.load() &&
                       !ctx_omni->session_stop_event.load()) {
                    ctx_omni->hd_cv.wait_for(lk, std::chrono::milliseconds(50));
                }
                slices = ctx_omni->hd_next_slices;
            }
            print_with_timestamp("Duplex encoder: strategy_hd frame %d -> max_slice_nums=%d\n",
                                 req->index, slices);
            vision_set_max_slice_nums(ctx_omni->ctx_vision, slices);
            effective_slices = slices;
        } else if (has_img && req->max_slice_nums >= 1) {
            effective_slices = std::min(req->max_slice_nums, slice_cap);
            vision_set_max_slice_nums(ctx_omni->ctx_vision, effective_slices);
        } else if (has_img && ctx_omni->version == omni::OmniVersion::O5) {
            effective_slices = 1;
            vision_set_max_slice_nums(ctx_omni->ctx_vision, 1);
        }

        if (!dup->running.load() || ctx_omni->session_stop_event.load()) {
            dup->in_flight_prefill.fetch_sub(1);
            continue;
        }

        bool vision_failed = false;
        bool audio_failed  = false;

        auto vpm_task = [&]() -> double {
            if (!has_img) return 0.0;
            auto t0 = std::chrono::high_resolution_clock::now();
            if (!omni_image_embed_make_chunks_ex(
                    ctx_omni->ctx_vision,
                    params->cpuparams.n_threads,
                    req->img_fname,
                    packet->vision_embed,
                    &packet->vision_grid, req->image_bytes.get(), req->decoded_image.get()) ||
                packet->vision_embed.empty()) {
                LOG_ERR("Duplex encoder: vision encode failed for %s\n",
                        req->img_fname.empty() ? "<in-memory>" : req->img_fname.c_str());
                packet->vision_embed.clear();
                vision_failed = true;
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        auto apm_task = [&]() -> double {
            if (!has_aud) return 0.0;
            auto t0 = std::chrono::high_resolution_clock::now();
            if (ctx_omni->version == omni::OmniVersion::O5) {
                std::vector<uint8_t> bytes;
                std::vector<float>   pcm;
                int n = -1;
                if (req->pcm && !req->pcm->empty()) {
                    n = audition_stream_encode(ctx_omni->ctx_audio, params->cpuparams.n_threads,
                                               req->pcm->data(), req->pcm->size(), packet->audio_embed);
                } else if (audition_read_binary_file(req->aud_fname.c_str(), &bytes) &&
                           audition_decode_audio(bytes.data(), bytes.size(), pcm)) {
                    n = audition_stream_encode(ctx_omni->ctx_audio, params->cpuparams.n_threads,
                                               pcm.data(), pcm.size(), packet->audio_embed);
                    if (std::getenv("OMNI_FC_TRACE")) {
                        fprintf(stderr, "[fc-trace] apm: %s pcm=%zu -> n=%d\n",
                                req->aud_fname.c_str(), pcm.size(), n);
                        fflush(stderr);
                    }
                } else if (std::getenv("OMNI_FC_TRACE")) {
                    fprintf(stderr, "[fc-trace] apm: %s DECODE FAILED (%zu bytes)\n",
                            req->aud_fname.c_str(), bytes.size());
                    fflush(stderr);
                }
                // audition_stream_encode returns 0 when more audio is needed and -1 on error (audition.h).
                if (n < 0) {
                    packet->audio_embed.clear();
                    audio_failed = true;
                    LOG_WRN("Duplex encoder: streaming audio encode failed for %s\n",
                            req->pcm ? "<pcm>" : req->aud_fname.c_str());
                } else if (n == 0) {
                    packet->audio_embed.clear();
                    LOG_WRN("Duplex encoder: streaming audio encode produced no tokens for %s\n",
                            req->pcm ? "<pcm>" : req->aud_fname.c_str());
                }
                auto t1 = std::chrono::high_resolution_clock::now();
                return std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            auto * audio_embeds = omni_audio_embed_make_with_filename(
                ctx_omni->ctx_audio, params->cpuparams.n_threads, req->aud_fname);
            if (audio_embeds != nullptr && audio_embeds->n_pos > 0) {
                packet->audio_embed.resize(audio_embeds->n_pos * hidden_size);
                std::memcpy(packet->audio_embed.data(), audio_embeds->embed,
                            packet->audio_embed.size() * sizeof(float));
                omni_embed_free(audio_embeds);
            } else {
                audio_failed = true;
                LOG_WRN("Duplex encoder: audio encode returned empty for %s\n",
                        req->aud_fname.c_str());
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        double vpm_ms = 0.0, apm_ms = 0.0;
        if (has_img && has_aud) {
            auto apm_future = std::async(std::launch::async, apm_task);
            vpm_ms = vpm_task();
            apm_ms = apm_future.get();
        } else if (has_img) {
            vpm_ms = vpm_task();
        } else if (has_aud) {
            apm_ms = apm_task();
        }

        // Streaming audio can legitimately return 0 tokens on short offline chunks
        // (e.g. test-duplex), while realtime duplex_unit_cb sessions require every
        // audio unit to produce embeddings.
        packet->failed = audio_failed || vision_failed ||
                         (ctx_omni->duplex_unit_cb && has_aud && packet->audio_embed.empty());
        if (ctx_omni->version == omni::OmniVersion::O5 && has_img) {
            std::lock_guard<std::mutex> lk(ctx_omni->frame_vision_mtx);
            ctx_omni->frame_vision[req->index] = {(int) packet->vision_embed.size(), effective_slices};
            while (ctx_omni->frame_vision.size() > 64) {
                ctx_omni->frame_vision.erase(ctx_omni->frame_vision.begin());
            }
        }
        auto t_enc_end = std::chrono::high_resolution_clock::now();
        double enc_wall_ms = std::chrono::duration<double, std::milli>(t_enc_end - t_enc_begin).count();
        duplex_phase::log("encoder id=%d vpm=%.2f apm=%.2f wall=%.2f", req->index, vpm_ms, apm_ms, enc_wall_ms);

        print_with_timestamp(
            "[prof] encoder index=%d VPM=%.1fms APM=%.1fms wall=%.1fms parallel_savings=%.1fms\n",
            req->index, vpm_ms, apm_ms, enc_wall_ms,
            (vpm_ms + apm_ms) - enc_wall_ms);

        req.reset();

        // ---- push to llm prefill_queue ----
        {
            std::unique_lock<std::mutex> lk(dup->llm_mtx);
            dup->llm_cv.wait(lk, [&]{
                return dup->prefill_queue.size() < DuplexPipeline::PREFILL_QUEUE_CAP
                    || !dup->running.load()
                    || ctx_omni->session_stop_event.load();
            });
            if (!dup->running.load() || ctx_omni->session_stop_event.load()) {
                dup->in_flight_prefill.fetch_sub(1);
                continue;
            }
            dup->prefill_queue.push(std::move(packet));
        }
        dup->llm_cv.notify_all();
    }
    print_with_timestamp("Duplex: encoder_thread stopped\n");
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
//
// ---------------------------------------------------------------------------
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);

static const ggml_tensor * duplex_find_model_tensor(const llama_model * model, const char * name) {
    for (const auto & it : llama_internal_get_tensor_map(model)) {
        if (it.first == name) {
            return it.second;
        }
    }
    return nullptr;
}

static bool duplex_dequantize_row(const struct ggml_tensor * t, int64_t row_idx,
                                  int64_t hidden_size, std::vector<float> & out) {
    const auto * traits = ggml_get_type_traits(t->type);
    if (!traits || !traits->to_float) {
        LOG_WRN("duplex_emb_cache: type %d has no to_float traits\n", (int)t->type);
        return false;
    }
    // ne[0]=hidden_size, ne[1]=vocab_size, memory layout row-major [vocab, hidden]
    if (traits->blck_size <= 0 || hidden_size % traits->blck_size != 0) {
        LOG_WRN("duplex_emb_cache: hidden %lld not divisible by blck_size %lld\n",
                (long long)hidden_size, (long long)traits->blck_size);
        return false;
    }
    std::vector<uint8_t> row_data(ggml_row_size(t->type, hidden_size));
    ggml_backend_tensor_get(t, row_data.data(), (size_t)row_idx * t->nb[1], row_data.size());
    out.resize(hidden_size);
    traits->to_float(row_data.data(), out.data(), hidden_size);
    return true;
}

bool DuplexTokenEmbCache::read_row(int32_t id, std::vector<float> & out) {
    const auto cached = token_emb.find(id);
    if (cached != token_emb.end()) {
        out = cached->second;
        return true;
    }
    if (emb_tensor == nullptr || id < 0 || (int64_t) id >= n_vocab) {
        return false;
    }
    if (!duplex_dequantize_row(emb_tensor, id, hidden_size, out)) {
        return false;
    }
    token_emb.emplace(id, out);
    return true;
}

static bool duplex_init_emb_cache(omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->duplex) return false;
    DuplexPipeline * dup = ctx_omni->duplex;
    DuplexTokenEmbCache & cache = dup->emb_cache;
    if (cache.initialized) return true;

    // Look up token_embd.weight in the loaded model (no GGUF file reopen per
    // session; the tensor is only read, so multiple sessions can share it).
    const llama_model * model = llama_get_model(ctx_omni->ctx_llama);
    const ggml_tensor * emb_t = duplex_find_model_tensor(model, "token_embd.weight");
    if (emb_t == nullptr) {
        LOG_WRN("duplex_emb_cache: token_embd.weight not found in loaded model\n");
        return false;
    }

    const int64_t hidden = emb_t->ne[0];
    const int64_t vocab  = emb_t->ne[1];
    const int llm_hidden = llama_n_embd(model);
    if ((int64_t)llm_hidden != hidden) {
        LOG_WRN("duplex_emb_cache: hidden mismatch (llm=%d, tensor=%lld)\n",
                llm_hidden, (long long)hidden);
        return false;
    }

    cache.hidden_size = (int) hidden;
    cache.n_vocab     = vocab;
    cache.emb_tensor  = emb_t;

    const std::vector<std::string> fixed_texts = {
        "<unit><image>", "</image>",
        "<slice>",       "</slice>",
        "\n",
        "<unit>",
        "<image>",       // slot protocol: <unit><user_video_slot><image>...
    };

    int total_rows_loaded = 0;
    for (const auto & text : fixed_texts) {
        std::vector<llama_token> toks =
            common_tokenize(ctx_omni->ctx_llama, text, false, true);
        if (toks.empty()) {
            LOG_WRN("duplex_emb_cache: tokenize '%s' got 0 tokens\n", text.c_str());
            continue;
        }
        std::vector<float> buf;
        buf.reserve(toks.size() * (size_t)hidden);
        bool ok = true;
        for (auto id : toks) {
            if (id < 0 || (int64_t)id >= vocab) {
                LOG_WRN("duplex_emb_cache: token id %d out of vocab %lld\n",
                        (int)id, (long long)vocab);
                ok = false; break;
            }
            std::vector<float> row;
            if (!cache.read_row(id, row)) { ok = false; break; }
            buf.insert(buf.end(), row.begin(), row.end());
            total_rows_loaded++;
        }
        if (!ok) continue;
        cache.text_ntok[text] = (int)toks.size();
        cache.text_emb[text]  = std::move(buf);
    }

    if (ctx_omni->duplex_slot_protocol) {
        const std::pair<const char *, llama_token> slot_tokens[] = {
            {"<user_video_slot>",  ctx_omni->special_token_user_video_slot_start},
            {"</user_video_slot>", ctx_omni->special_token_user_video_slot_end},
            {"<user_audio_slot>",  ctx_omni->special_token_user_audio_slot_start},
            {"</user_audio_slot>", ctx_omni->special_token_user_audio_slot_end},
            {"<ai_spoken_slot>",   ctx_omni->special_token_ai_spoken_slot_start},
        };
        for (const auto & st : slot_tokens) {
            std::vector<float> row;
            if (st.second < 0 || (int64_t)st.second >= vocab ||
                !cache.read_row(st.second, row)) {
                LOG_WRN("duplex_emb_cache: slot token %s (id=%d) not cached\n", st.first, (int)st.second);
                continue;
            }
            cache.text_ntok[st.first] = 1;
            cache.text_emb[st.first]  = std::move(row);
            total_rows_loaded++;
        }
    }

    // Closing/deferred tokens are fed by id in the next fused prefill; cache their rows now.
    {
        const llama_token closing_ids[] = {
            ctx_omni->special_token_listen,
            ctx_omni->special_token_chunk_eos,
            ctx_omni->special_token_chunk_tts_eos,
            ctx_omni->special_token_ai_spoken_slot_end,
            ctx_omni->special_token_unit_end,
        };
        for (llama_token id : closing_ids) {
            if (id < 0 || (int64_t)id >= vocab) continue;
            if (cache.token_emb.count(id)) continue;
            std::vector<float> row;
            if (cache.read_row(id, row)) {
                cache.token_emb[id] = std::move(row);
                total_rows_loaded++;
            }
        }
    }

    const char * type_name_cached = ggml_type_name(emb_t->type);
    std::string type_name_str(type_name_cached ? type_name_cached : "?");

    if (cache.text_emb.empty()) {
        LOG_WRN("duplex_emb_cache: no text embed cached, fused prefill disabled\n");
        cache.emb_tensor = nullptr;
        return false;
    }

    cache.initialized = true;
    print_with_timestamp(
        "[Duplex Stage 3] emb_cache initialized: %zu texts, %d rows, hidden=%d, src=%s\n",
        cache.text_emb.size(), total_rows_loaded, (int)hidden, type_name_str.c_str());
    return true;
}

static inline bool append_text_emb(DuplexPipeline * dup,
                                   const std::string & text,
                                   std::vector<float> & fused,
                                   int & fused_ntok) {
    auto it = dup->emb_cache.text_emb.find(text);
    if (it == dup->emb_cache.text_emb.end()) return false;
    fused.insert(fused.end(), it->second.begin(), it->second.end());
    fused_ntok += dup->emb_cache.text_ntok[text];
    return true;
}

static inline void append_raw_emb(std::vector<float> & fused,
                                  int & fused_ntok,
                                  const float * src, int n_tokens,
                                  int hidden_size) {
    fused.insert(fused.end(), src, src + (size_t)n_tokens * hidden_size);
    fused_ntok += n_tokens;
}

// A unit's prefill must leave at least this many KV cells free, the same
// margin at which kv_cache_slide_window_o5 forces a slide (n_ctx - 512).
static constexpr int O5_UNIT_DECODE_RESERVE = 512;

// O5: reserve the cells for a unit's prefill. Slide first if needed (the slide
// inside prefill_with_emb then finds nothing to do); if it still does not fit,
// write nothing and record llm_fail_reason = "context_full".
static bool o5_unit_reserve_cells(omni_context * ctx_omni, common_params * params, int n) {
    kv_cache_slide_window(ctx_omni, params, n);
    const int fill = ctx_omni->n_past - omni_kv_gap(ctx_omni);
    if (fill + n > ctx_omni->n_ctx_llm - O5_UNIT_DECODE_RESERVE) {
        LOG_ERR("O5 prefill: unit of %d tokens does not fit after slide (fill %d, n_ctx %d, reserve %d)\n",
                n, fill, ctx_omni->n_ctx_llm, O5_UNIT_DECODE_RESERVE);
        ctx_omni->llm_fail_reason.store("context_full");
        return false;
    }
    return true;
}

// A failed prefill may have written part of the KV already; the unit must not
// be rewritten through another path.
static void o5_prefill_failed(omni_context * ctx_omni) {
    const char * expected = nullptr;
    ctx_omni->llm_fail_reason.compare_exchange_strong(expected, "prefill_failed");
}

enum class O5FusedPrefill {
    DONE,     // written
    NOT_USED, // nothing written (e.g. cache miss); multi-step fallback may run
    FAILED,   // does not fit or the write failed; reason in llm_fail_reason
};

// ---------------------------------------------------------------------------
//
// ---------------------------------------------------------------------------
static O5FusedPrefill duplex_do_prefill_one_fused(omni_context * ctx_omni, common_params * params,
                                                  DuplexPrefillPacket * packet,
                                                  int hidden_size, FcUnitInput & fc_prepared) {
    DuplexPipeline * dup = ctx_omni->duplex;
    if (!dup->emb_cache.initialized) return O5FusedPrefill::NOT_USED;
    if (dup->emb_cache.hidden_size != hidden_size) return O5FusedPrefill::NOT_USED;

#if defined(__APPLE__) && defined(__arm64__) && TARGET_OS_IPHONE
    const bool profile_energy = std::getenv("OMNI_PF_METRICS") != nullptr;
    auto read_power = [](task_power_info_v2_data_t & info) {
        mach_msg_type_number_t n = TASK_POWER_INFO_V2_COUNT;
        return task_info(mach_task_self(), TASK_POWER_INFO_V2, (task_info_t) &info, &n) == KERN_SUCCESS
            && n >= TASK_POWER_INFO_V2_COUNT_OLD;
    };
    task_power_info_v2_data_t before{}, after{};
    const bool have_before = profile_energy && read_power(before);
#endif

    // FC input events are arbitrary ordinary token ids. Their rows come from
    // the same lazy GGUF reader as the fixed texts, so they can be fused too.
    // Consumed events are handed to the fallback through fc_prepared if any
    // later step gives up on the fused path.
    FcUnitInput * fc_in = nullptr;
    if (ctx_omni->fc_mode) {
        fc_prepared = fc_prepare_unit_input(ctx_omni);
        fc_prepared.prepared = true;
        fc_in = &fc_prepared;
        if (!fc_prepared.error.empty()) {
            LOG_ERR("O5 FC: input_event encoding failed: %s\n", fc_prepared.error.c_str());
        }
    }

    auto t_begin  = std::chrono::high_resolution_clock::now();
    g_prefill_prof = omni_prefill_prof{};
    int  n_past_0 = ctx_omni->n_past;

    int n_audio_tokens = (hidden_size > 0)
        ? (int)(packet->audio_embed.size() / hidden_size) : 0;
    bool has_audio  = (n_audio_tokens > 0);
    bool has_vision = !packet->vision_embed.empty();

    if (ctx_omni->sliding_window_config.mode != "off") {
        sliding_window_register_unit_start(ctx_omni);
    }

    std::vector<float> fused;
    fused.reserve(128 * (size_t)hidden_size);
    int fused_ntok = 0;

    const int n_deferred = (int)dup->deferred_tokens.size();
    for (llama_token id : dup->deferred_tokens) {
        auto it = dup->emb_cache.token_emb.find(id);
        if (it == dup->emb_cache.token_emb.end()) {
            dup->deferred_tokens.clear();
            return O5FusedPrefill::NOT_USED; // unexpected; fallback path evaluates them directly
        }
        append_raw_emb(fused, fused_ntok, it->second.data(), 1, hidden_size);
    }
    const bool slot = ctx_omni->duplex_slot_protocol;
    bool build_ok = true;
    if (has_vision) {
        int n_chunks         = (int)packet->vision_embed.size();
        bool has_slices      = (n_chunks > 1);

        if (slot) {
            build_ok &= append_text_emb(dup, "<unit>", fused, fused_ntok);
            build_ok &= append_text_emb(dup, "<user_video_slot>", fused, fused_ntok);
            build_ok &= append_text_emb(dup, "<image>", fused, fused_ntok);
        } else {
            build_ok &= append_text_emb(dup, "<unit><image>", fused, fused_ntok);
        }
        if (build_ok) {
            append_raw_emb(fused, fused_ntok, packet->vision_embed[0].data(),
                           (int)packet->vision_embed[0].size() / hidden_size, hidden_size);
        }
        build_ok &= append_text_emb(dup, "</image>", fused, fused_ntok);
        if (build_ok && has_slices) {
            const bool row_sep = slot && ctx_omni->version == omni::OmniVersion::O5 &&
                                 llama_n_pos_per_embd(llama_get_model(ctx_omni->ctx_llama)) == 4 &&
                                 !packet->vision_grid.empty() && packet->vision_grid.back().second > 0;
            const int vcols = row_sep ? packet->vision_grid.back().second : 0;
            for (int i = 1; i < n_chunks && build_ok; i++) {
                build_ok &= append_text_emb(dup, "<slice>", fused, fused_ntok);
                if (build_ok) {
                    append_raw_emb(fused, fused_ntok, packet->vision_embed[i].data(),
                                   (int)packet->vision_embed[i].size() / hidden_size, hidden_size);
                }
                build_ok &= append_text_emb(dup, "</slice>", fused, fused_ntok);
                if (row_sep && i % vcols == 0 && i < n_chunks - 1) {
                    build_ok &= append_text_emb(dup, "\n", fused, fused_ntok);
                }
            }
            if (!row_sep) {
                build_ok &= append_text_emb(dup, "\n", fused, fused_ntok);
            }
        }
        if (slot) {
            build_ok &= append_text_emb(dup, "</user_video_slot>", fused, fused_ntok);
        }
    } else {
        build_ok &= append_text_emb(dup, "<unit>", fused, fused_ntok);
    }
    if (has_audio && build_ok) {
        if (slot) build_ok &= append_text_emb(dup, "<user_audio_slot>", fused, fused_ntok);
        if (build_ok) {
            append_raw_emb(fused, fused_ntok,
                           packet->audio_embed.data(), n_audio_tokens, hidden_size);
        }
        if (slot) build_ok &= append_text_emb(dup, "</user_audio_slot>", fused, fused_ntok);
    }
    if (fc_in != nullptr && build_ok && !fc_in->encoded.empty()) {
        // <input_event_slot> ... </input_event_slot>, already encoded to ids by
        // fc_encode_input_events (grammar tokens + ordinary event text).
        for (int32_t id : fc_in->encoded) {
            std::vector<float> row;
            if (!dup->emb_cache.read_row(id, row)) {
                LOG_WRN("duplex_fused: failed to read embedding row for token id %d\n", (int) id);
                build_ok = false;
                break;
            }
            fused.insert(fused.end(), row.begin(), row.end());
            fused_ntok += 1;
        }
    }
    if (slot && ctx_omni->live_user_text.empty()) {
        build_ok &= append_text_emb(dup, "<ai_spoken_slot>", fused, fused_ntok);
    }

    if (!build_ok) {
        LOG_WRN("duplex_fused: cache miss, fallback to multi-step prefill\n");
        return O5FusedPrefill::NOT_USED;
    }

    if (n_deferred > 0) {
        ctx_omni->n_past -= n_deferred;
        dup->deferred_tokens.clear();
    }
    if (ctx_omni->version == omni::OmniVersion::O5 &&
        !o5_unit_reserve_cells(ctx_omni, params, fused_ntok)) {
        return O5FusedPrefill::FAILED;
    }
    const int nvg = (int) packet->vision_grid.size();
    const std::pair<int, int> cgrid = (has_vision && nvg > 0) ? packet->vision_grid[0] : std::pair<int, int>{0, 0};
    const int c_thumb  = has_vision ? (int) packet->vision_embed[0].size() / hidden_size : 0;
    const int c_chunks = has_vision ? (int) packet->vision_embed.size() : 0;
    const int c_rows = (c_chunks > 1 && nvg > c_chunks) ? packet->vision_grid.back().first : 0;
    const int c_cols = (c_chunks > 1 && nvg > c_chunks) ? packet->vision_grid.back().second : 0;
    const std::pair<int, int> sgrid = (c_chunks > 1 && nvg > 1) ? packet->vision_grid[1] : std::pair<int, int>{0, 0};
    const int c_stok = c_chunks > 1 ? (int) packet->vision_embed[1].size() / hidden_size : 0;
    const bool canvas = slot && ctx_omni->version == omni::OmniVersion::O5 && has_vision &&
                        llama_n_pos_per_embd(llama_get_model(ctx_omni->ctx_llama)) == 4 &&
                        cgrid.first > 0 && cgrid.first * cgrid.second == c_thumb &&
                        (c_chunks == 1 || (c_rows * c_cols == c_chunks - 1 && sgrid.first > 0 &&
                                           sgrid.first * sgrid.second == c_stok));
    if (canvas) {
        {
            const double t_slide = omni_prof_now_ms();
            kv_cache_slide_window(ctx_omni, params, fused_ntok);
            g_prefill_prof.slide_ms += omni_prof_now_ms() - t_slide;
        }
        std::vector<llama_pos> pt, py, px;
        llama_pos cursor = ctx_omni->n_past;
        auto put = [&](llama_pos t, llama_pos y, llama_pos x) { pt.push_back(t); py.push_back(y); px.push_back(x); };
        auto text = [&](int n) { for (int k = 0; k < n; k++, cursor++) put(cursor, cursor, cursor); };
        text(n_deferred);  // deferred closing tokens of the previous frame (linear text positions)
        const int pos_start = (int) cursor;
        text(2);  // <unit> <user_video_slot>
        const int img_begin = (int) pt.size();
        const llama_pos base = cursor;
        const llama_pos halo = std::max<llama_pos>(base - 1, 0);
        const bool sliced = c_chunks > 1;
        const int sh = sgrid.first, sw = sgrid.second;
        const int canvas_h = sliced ? c_rows * sh : std::max(cgrid.first, 1);
        const int canvas_w = sliced ? c_cols * sw : std::max(cgrid.second, 1);
        auto stretch = [&](int i, int n, int cv) -> int {
            if (!sliced) return i;
            if (n <= 1 || cv <= 1) return 0;
            return (int) std::nearbyint((double) i * (cv - 1) / (n - 1));
        };
        put(base, halo, halo);  // <image>
        for (int k = 0; k < c_thumb; k++) {
            put(base, base + stretch(k / cgrid.second, cgrid.first, canvas_h),
                      base + stretch(k % cgrid.second, cgrid.second, canvas_w));
        }
        put(base, base + canvas_h, base + canvas_w);  // </image>
        for (int k = 0; k < c_chunks - 1; k++) {
            const int gr = k / c_cols, gc = k % c_cols, ho = gr * sh, wo = gc * sw;
            put(base, base + ho, base + wo);  // <slice>
            for (int j = 0; j < c_stok; j++) put(base, base + ho + j / sw, base + wo + j % sw);
            put(base, base + ho + sh - 1, base + wo + sw - 1);  // </slice>
            if (gc == c_cols - 1 && gr < c_rows - 1) {
                put(base, base + (gr + 1) * sh - 1, base + c_cols * sw);  // row separator
            }
        }
        const int img_end = (int) pt.size();
        cursor = base + std::max(canvas_h, canvas_w) + 1;
        text(fused_ntok - (int) pt.size());
        const int n_pos_used = (int) (cursor - pos_start);
        if ((int) pt.size() != fused_ntok ||
            !prefill_with_emb_pos(ctx_omni, params, fused.data(), fused_ntok, pt, py, px, /*do_slide=*/false)) {
            LOG_ERR("duplex_fused: canvas prefill failed\n");
            o5_prefill_failed(ctx_omni);
            return O5FusedPrefill::FAILED;
        }
        ctx_omni->n_past = cursor;
        const int unit_ntok = fused_ntok - n_deferred;
        if (unit_ntok > n_pos_used) ctx_omni->kv_extra_cells.push_back({pos_start, unit_ntok - n_pos_used});
        // Record canvas feeds: leading text | image group | trailing text
        if (ctx_omni->canvas_track_enabled) {
            OmniCanvasImageSpec spec;
            spec.valid = true;
            spec.thumb_tokens = c_thumb;
            spec.thumb_h = cgrid.first;
            spec.thumb_w = cgrid.second;
            spec.rows = c_rows;
            spec.cols = c_cols;
            spec.slice_tokens = c_stok;
            spec.slice_h = sgrid.first;
            spec.slice_w = sgrid.second;
            spec.row_sep_len = 1;

            auto push_span = [&](int lo, int hi, bool image) {
                if (hi <= lo) return;
                OmniCanvasFeed feed;
                feed.t.assign(pt.begin() + lo, pt.begin() + hi);
                feed.h.assign(py.begin() + lo, py.begin() + hi);
                feed.w.assign(px.begin() + lo, px.begin() + hi);
                if (image) feed.spec = spec;
                ctx_omni->canvas_feeds.push_back(std::move(feed));
            };
            // deferred rows were already recorded in the previous decode's response fold
            push_span(n_deferred, img_begin, false);
            push_span(img_begin, img_end, true);
            push_span(img_end, fused_ntok, false);
            ctx_omni->canvas_stream_pos = cursor;
        }
        if (ctx_omni->version == omni::OmniVersion::O5) {
            ctx_omni->duplex_unit_positions.push_back(pos_start);
        }
        fprintf(stderr, "[prof2-canvas] fused_ntok=%d has_vision=%d thumb=%d audio=%d n_pos_used=%d cursor=%d deferred=%d\n",
                fused_ntok, (int) has_vision, c_thumb, n_audio_tokens, n_pos_used, (int) cursor, n_deferred);
        fflush(stderr);
    } else {
        fprintf(stderr, "[prof2] fused_ntok=%d has_vision=%d thumb=%d audio=%d n_batch=%d\n",
                fused_ntok, (int) has_vision, c_thumb, n_audio_tokens, (int) params->n_batch);
        fflush(stderr);
    }
    // Non-canvas path records the unit start before prefill.
    const int unit_start_pos = ctx_omni->n_past;
    // Canvas branch already prefilled all fused_ntok tokens with M-RoPE 2-D positions.
    if (!canvas) {
        if (!prefill_with_emb(ctx_omni, params, fused.data(),
                              fused_ntok, params->n_batch, &ctx_omni->n_past)) {
            LOG_ERR("duplex_fused: prefill_with_emb failed\n");
            if (ctx_omni->version == omni::OmniVersion::O5) {
                o5_prefill_failed(ctx_omni);
                return O5FusedPrefill::FAILED;
            }
            return O5FusedPrefill::NOT_USED;
        }
        if (ctx_omni->version == omni::OmniVersion::O5) {
            ctx_omni->duplex_unit_positions.push_back(unit_start_pos);
        }
    }
    ctx_omni->duplex_spoken_slot_open = slot && ctx_omni->live_user_text.empty();

    if (ctx_omni->fc_mode) {
        ctx_omni->fc_unit_index += 1;
        // A protocol violation here means the framework wrote a token the FSM
        // rejects; keep the KV as written and let the WS layer close the session.
        if (!fc_record_unit_prefill(ctx_omni, fc_prepared)) {
            LOG_ERR("O5 FC: unit prefill protocol sync failed: %s\n",
                    ctx_omni->fc_protocol_error.c_str());
        }
    }

    if (ctx_omni->sliding_window_config.mode != "off") {
        std::string input_type = has_vision ? "omni" : "audio";
        sliding_window_register_unit_end(ctx_omni, input_type, {}, false);
        // the window is enforced after decode (end of the unit), like Python streaming_generate
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - t_begin).count();
#if defined(__APPLE__) && defined(__arm64__) && TARGET_OS_IPHONE
    if (profile_energy) {
        const bool ok = have_before && read_power(after);
        fprintf(stderr, "[pfenergy] past=%d ok=%d energy=%llu gpu=%llu wakes=%llu\n",
            ctx_omni->n_past, int(ok), (unsigned long long) (after.task_energy - before.task_energy),
            (unsigned long long) (after.gpu_energy.task_gpu_utilisation - before.gpu_energy.task_gpu_utilisation),
            (unsigned long long) (after.cpu_energy.task_interrupt_wakeups - before.cpu_energy.task_interrupt_wakeups));
    }
#endif
    print_with_timestamp(
        "[prof] llm prefill (fused) n_past=%d->%d pos=+%d tokens=%d ms=%.1f (decode=%.1f slide=%.1f calls=%d rest=%.1f)\n",
        n_past_0, ctx_omni->n_past,
        ctx_omni->n_past - n_past_0, g_prefill_prof.n_tokens, ms,
        g_prefill_prof.decode_ms, g_prefill_prof.slide_ms, g_prefill_prof.n_calls,
        ms - g_prefill_prof.decode_ms - g_prefill_prof.slide_ms);
    // Optional logits fingerprint for bitwise A/B checks.
    if (const char * h = std::getenv("OMNI_LOGIT_FINGERPRINT"); h && *h && *h != '0') {
        const float * lg = llama_get_logits_ith(ctx_omni->ctx_llama, -1);
        if (lg) {
            const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(
                llama_get_model(ctx_omni->ctx_llama)));
            double sum = 0.0, wsum = 0.0;
            int amax = 0;
            float vmax = -INFINITY;
            for (int i = 0; i < n_vocab; ++i) {
                sum  += (double) lg[i];
                wsum += (double) lg[i] * (double) (i + 1);
                if (lg[i] > vmax) { vmax = lg[i]; amax = i; }
            }
            fprintf(stderr, "[logit-fp] n=%d argmax=%d max=%.6f sum=%.6f wsum=%.6f\n",
                    n_vocab, amax, (double) vmax, sum, wsum);
            fflush(stderr);
        }
    }
    return O5FusedPrefill::DONE;
}

// Multi-step fallback for when the fused path cannot be used. Returns false
// when the unit does not fit or any write fails; the O5 reason is in
// llm_fail_reason.
static bool duplex_do_prefill_one(omni_context * ctx_omni, common_params * params,
                                  DuplexPrefillPacket * packet,
                                  int hidden_size, FcUnitInput * fc_prepared) {
    auto t_begin   = std::chrono::high_resolution_clock::now();
    int  n_past_0  = ctx_omni->n_past;

    // Previous frame's deferred closing tokens: write them at their original positions.
    DuplexPipeline * dup = ctx_omni->duplex;
    const int n_deferred = dup ? (int) dup->deferred_tokens.size() : 0;
    if (n_deferred > 0) {
        ctx_omni->n_past -= n_deferred;
        for (llama_token id : dup->deferred_tokens) {
            if (!eval_id(ctx_omni, params, id, &ctx_omni->n_past, false)) {
                LOG_ERR("O5 prefill: deferred token write failed\n");
                if (ctx_omni->version == omni::OmniVersion::O5) o5_prefill_failed(ctx_omni);
                return false;
            }
        }
        dup->deferred_tokens.clear();
    }

    FcUnitInput fc_in;
    if (ctx_omni->fc_mode) {
        ctx_omni->fc_unit_index += 1;
        if (fc_prepared != nullptr && fc_prepared->prepared) {
            fc_in = std::move(*fc_prepared);
        } else {
            fc_in = fc_prepare_unit_input(ctx_omni);
            fc_in.prepared = true;
        }
        if (!fc_in.error.empty()) {
            LOG_ERR("O5 FC: input_event encoding failed: %s\n", fc_in.error.c_str());
        }
    }

    {
        if (ctx_omni->sliding_window_config.mode != "off") {
            sliding_window_register_unit_start(ctx_omni);
        }

        int n_audio_tokens = (hidden_size > 0)
            ? (int)(packet->audio_embed.size() / hidden_size) : 0;
        bool has_audio  = (n_audio_tokens > 0);
        bool has_vision = !packet->vision_embed.empty();

        const bool slot = ctx_omni->duplex_slot_protocol;
        // Reserve cells for the whole unit first (special tokens estimated at 64).
        if (ctx_omni->version == omni::OmniVersion::O5) {
            int n_unit = n_audio_tokens + 64 + (ctx_omni->fc_mode ? (int) fc_in.encoded.size() : 0);
            for (const auto & v : packet->vision_embed) {
                n_unit += (int) v.size() / hidden_size;
            }
            if (!o5_unit_reserve_cells(ctx_omni, params, n_unit)) {
                return false;
            }
        }
        bool ok = true;
        auto feed_token = [&](llama_token t) {
            if (ok && t >= 0) {
                std::vector<llama_token> v = {t};
                ok = eval_tokens(ctx_omni, params, v, params->n_batch, &ctx_omni->n_past);
            }
        };
        auto feed_text = [&](const char * text) {
            if (ok) {
                ok = eval_string(ctx_omni, params, text, params->n_batch, &ctx_omni->n_past, false);
            }
        };
        auto feed_emb = [&](std::vector<float> & emb, int n) {
            if (ok) {
                ok = prefill_with_emb(ctx_omni, params, emb.data(), n, params->n_batch, &ctx_omni->n_past);
            }
        };
        if (has_vision) {
            int n_chunks    = (int)packet->vision_embed.size();
            bool has_slices = (n_chunks > 1);

            if (slot) {
                feed_text("<unit>");
                feed_token(ctx_omni->special_token_user_video_slot_start);
                feed_text("<image>");
            } else {
                feed_text("<unit><image>");
            }
            feed_emb(packet->vision_embed[0], (int)packet->vision_embed[0].size() / hidden_size);
            feed_text("</image>");
            if (has_slices) {
                for (int i = 1; i < n_chunks; i++) {
                    feed_text("<slice>");
                    feed_emb(packet->vision_embed[i], (int)packet->vision_embed[i].size() / hidden_size);
                    feed_text("</slice>");
                }
                feed_text("\n");
            }
            if (slot) feed_token(ctx_omni->special_token_user_video_slot_end);
        } else {
            feed_text("<unit>");
        }
        if (has_audio) {
            if (slot) feed_token(ctx_omni->special_token_user_audio_slot_start);
            feed_emb(packet->audio_embed, n_audio_tokens);
            if (slot) feed_token(ctx_omni->special_token_user_audio_slot_end);
        }
        if (ok && ctx_omni->fc_mode && !fc_in.encoded.empty()) {
            std::vector<llama_token> event_tokens(fc_in.encoded.begin(), fc_in.encoded.end());
            ok = eval_tokens(ctx_omni, params, event_tokens, params->n_batch, &ctx_omni->n_past);
        }
        if (slot && ctx_omni->live_user_text.empty()) {
            feed_token(ctx_omni->special_token_ai_spoken_slot_start);
        }
        if (!ok) {
            LOG_ERR("O5 prefill: multi-step unit prefill failed (n_past %d->%d)\n",
                    n_past_0, ctx_omni->n_past);
            if (ctx_omni->version == omni::OmniVersion::O5) o5_prefill_failed(ctx_omni);
            return false;
        }
        ctx_omni->duplex_spoken_slot_open = slot && ctx_omni->live_user_text.empty();

        if (ctx_omni->fc_mode) {
            if (!fc_record_unit_prefill(ctx_omni, fc_in)) {
                LOG_ERR("O5 FC: unit prefill protocol sync failed: %s\n",
                        ctx_omni->fc_protocol_error.c_str());
            }
        }

        if (ctx_omni->sliding_window_config.mode != "off") {
            std::string input_type = has_vision ? "omni" : "audio";
            sliding_window_register_unit_end(ctx_omni, input_type, {}, false);
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - t_begin).count();
    print_with_timestamp(
        "[prof] llm prefill n_past=%d->%d tokens=%d ms=%.1f\n",
        n_past_0, ctx_omni->n_past,
        ctx_omni->n_past - n_past_0, ms);
    return true;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
static llama_token duplex_take_spoken_slot_end(omni_context * ctx_omni) {
    if (!ctx_omni->duplex_spoken_slot_open) return LLAMA_TOKEN_NULL;
    ctx_omni->duplex_spoken_slot_open = false;
    return ctx_omni->special_token_ai_spoken_slot_end;
}

// Returns false when the closing token could not be written (KV write failure:
// llm_fail_reason is set; FC protocol error: fc_protocol_error is set).
static bool duplex_close_spoken_slot(omni_context * ctx_omni, common_params * params) {
    const llama_token id = duplex_take_spoken_slot_end(ctx_omni);
    if (id >= 0) {
        if (ctx_omni->fc_mode) {
            // Feed through the FC path so the FSM sees the framework boundary.
            if (!fc_feed_framework_token(ctx_omni, params, omni::fc::Sym::AiSpokenSlotEnd)) {
                LOG_ERR("O5 FC: closing spoken slot failed: %s\n",
                        ctx_omni->fc_protocol_error.c_str());
                return false;
            }
            return true;
        }
        if (!eval_id(ctx_omni, params, id, &ctx_omni->n_past)) {
            o5_decode_failed(ctx_omni);
            return false;
        }
    }
    return true;
}


static llama_token duplex_sample_o5(struct omni_context * ctx_omni, common_params * params, bool decision) {
    const float * logits_in = llama_get_logits_ith(ctx_omni->ctx_llama, -1);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama)));
    std::vector<float> lg(logits_in, logits_in + n_vocab);
    const float NEG_INF = -std::numeric_limits<float>::infinity();
    auto mask = [&](llama_token t) { if (t >= 0 && t < n_vocab) lg[t] = NEG_INF; };
    auto argmax = [&](const std::vector<float> & x) {
        return (llama_token) (std::max_element(x.begin(), x.end()) - x.begin());
    };

    if (ctx_omni->duplex_slot_protocol) {
        mask(ctx_omni->special_token_user_video_slot_start); mask(ctx_omni->special_token_user_video_slot_end);
        mask(ctx_omni->special_token_user_audio_slot_start); mask(ctx_omni->special_token_user_audio_slot_end);
        mask(ctx_omni->special_token_ai_spoken_slot_start);  mask(ctx_omni->special_token_ai_spoken_slot_end);
        mask(ctx_omni->input_event_start); mask(ctx_omni->input_event_end);
        mask(ctx_omni->standalone_start); mask(ctx_omni->standalone_end);
    }

    const auto & sp     = params->sampling;
    const bool   greedy = sp.temp <= 0.0f;
    const llama_token listen = ctx_omni->special_token_listen;
    const llama_token speak = ctx_omni->special_token_speak;

    // <|listen|>/<|speak|> only ever follow the decision position in training
    if (ctx_omni->ls_strict_unit && !decision) {
        mask(listen);
        mask(speak);
    }
    const llama_token chunk_eos = ctx_omni->special_token_chunk_eos;
    if (!(ctx_omni->ls_strict_unit && decision) && chunk_eos >= 0 &&
        (greedy ? argmax(lg) == chunk_eos :
                  omni::o5_sampling::draw_selects(lg, chunk_eos, ctx_omni->duplex_rng))) {
        return chunk_eos;
    }

    mask(ctx_omni->special_token_tts_pad);
    mask(chunk_eos);

    if (sp.penalty_repeat != 1.0f && !ctx_omni->duplex_generated_tokens.empty()) {
        const auto & hist = ctx_omni->duplex_generated_tokens;
        const size_t win  = sp.penalty_last_n > 0 ? (size_t) sp.penalty_last_n : hist.size();
        std::set<llama_token> recent(hist.end() - std::min(win, hist.size()), hist.end());
        for (llama_token t : recent) {
            if (t >= 0 && t < n_vocab) {
                const float v = lg[t];
                lg[t] = v > 0.0f ? v / sp.penalty_repeat : v * sp.penalty_repeat;
            }
        }
    }
    if (ctx_omni->listen_prob_scale != 1.0f && ctx_omni->listen_prob_scale > 0.0f && ctx_omni->special_token_listen >= 0) {
        lg[ctx_omni->special_token_listen] += std::log(ctx_omni->listen_prob_scale);
    }

    llama_token id;
    if (greedy) {
        id = argmax(lg);
    } else {
        for (float & v : lg) v /= sp.temp;
        const auto cand = omni::o5_sampling::rank_candidates(lg, sp.top_k);
        std::vector<float> probs;
        probs.reserve(cand.size());
        for (int i : cand) { probs.push_back(lg[i]); }
        const float maximum = omni::o5_sampling::peak(probs);
        for (float & p : probs) { p = omni::o5_sampling::mass(p, maximum); }
        double total = 0.0;
        for (float pr : probs) total += pr;
        size_t keep = cand.size();
        if (sp.top_p > 0.0f) {
            double cum = 0.0;
            for (size_t i = 0; i < cand.size(); i++) {
                if (i > 0 && cum / total > sp.top_p) { keep = i; break; }
                cum += probs[i];
            }
        }
        probs.resize(keep);
        id = cand[omni::o5_sampling::multinomial(probs, ctx_omni->duplex_rng)];
    }
    const auto & ctl = ctx_omni->duplex_control_tokens;
    if (!ctx_omni->ls_fix || std::find(ctl.begin(), ctl.end(), id) == ctl.end()) {
        ctx_omni->duplex_generated_tokens.push_back(id);
    }
    return id;
}

// ---------------------------------------------------------------------------
// O5 FC constrained decoding.
//
// The FSM (omni_fc_protocol) owns the protocol; this only turns its per-step
// options into a token:
//   - constrained_decoding: a unique model option is used directly; otherwise
//     illegal protocol/control tokens are masked to -inf and the regular
//     sampling knobs (repetition penalty, top-k/top-p/temp) run on the rest.
//   - raise_protocol_error: no mask; the FSM is still synced and a violation
//     is recorded so the WS layer can close the session.
// ---------------------------------------------------------------------------
static llama_token duplex_sample_fc_o5(struct omni_context * ctx_omni, common_params * params,
                                       const omni::fc::StepOptions & options) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama)));
    const float * logits_in = llama_get_logits_ith(ctx_omni->ctx_llama, -1);
    std::vector<float> lg(logits_in, logits_in + n_vocab);
    const float NEG_INF = -std::numeric_limits<float>::infinity();
    auto softmax = [&](const std::vector<float> & x, std::vector<float> & out) {
        float mx = NEG_INF;
        for (float v : x) mx = std::max(mx, v);
        out.resize(x.size());
        for (size_t i = 0; i < x.size(); i++) out[i] = x[i] == NEG_INF ? 0.0f : std::exp(x[i] - mx);
    };
    auto argmax = [&](const std::vector<float> & x) {
        return (llama_token) (std::max_element(x.begin(), x.end()) - x.begin());
    };

    if (ctx_omni->fc_constrained_decoding) {
        const omni::fc::MaskSpec mask = omni::fc::mask_spec(ctx_omni->fc_token_ids, options);
        omni::fc::apply_logit_mask(lg.data(), n_vocab, mask, ctx_omni->fc_control_ids);
    }

    const auto & sp = params->sampling;
    const bool greedy = ctx_omni->fc_greedy || sp.temp <= 0.0f;
    llama_token id;
    if (greedy) {
        id = argmax(lg);
    } else {
        const float temp = std::max(sp.temp, 1e-5f);
        std::vector<int> cand;
        std::vector<float> cl;
        cand.reserve(n_vocab);
        cl.reserve(n_vocab);
        for (int i = 0; i < n_vocab; i++) {
            if (lg[i] != NEG_INF) {
                cand.push_back(i);
                cl.push_back(lg[i] / temp);
            }
        }
        std::vector<float> probs;
        softmax(cl, probs);
        id = cand[omni::o5_sampling::multinomial(probs, ctx_omni->duplex_rng)];
    }
    ctx_omni->duplex_generated_tokens.push_back(id);
    return id;
}

static bool fc_symbol_is_ordinary(const omni_context * ctx_omni, int32_t id) {
    return fc_is_ordinary_token(ctx_omni, id);
}

static bool fc_next_token(omni_context * ctx_omni, common_params * params,
                          llama_token & id, const char * what) {
    if (!fc_sync_history(ctx_omni)) {
        return false;
    }
    const omni::fc::StepOptions options = ctx_omni->fc_fsm->options();
    if (ctx_omni->fc_constrained_decoding) {
        if (const auto forced = omni::fc::forced_token_id(ctx_omni->fc_token_ids, options)) {
            id = *forced;
            ctx_omni->duplex_generated_tokens.push_back(id);
            return true;
        }
    }
    if (options.model_count == 0) {
        fc_set_protocol_error(ctx_omni, "no_model_token_allowed",
                              std::string("no model token allowed at ") + what
                                  + " (" + ctx_omni->fc_fsm->state_label() + ")",
                              /*model_side=*/false);
        LOG_ERR("O5 FC: %s\n", ctx_omni->fc_protocol_error.c_str());
        return false;
    }
    id = duplex_sample_fc_o5(ctx_omni, params, options);
    if (std::getenv("OMNI_FC_TRACE")) {
        fprintf(stderr, "[fc-trace] %s: tok %d '%s' state=%s\n", what, (int) id,
                common_token_to_piece(ctx_omni->ctx_llama, id, false).c_str(),
                ctx_omni->fc_fsm->state_label().c_str());
        fflush(stderr);
    }
    return true;
}

static bool fc_close_spoken_tail(omni_context * ctx_omni, common_params * params,
                                 bool turn_eos_sampled, bool & turn_eos_added) {
    turn_eos_added = false;
    if (!fc_sync_history(ctx_omni)) {
        return false;
    }
    auto feed_model = [&](omni::fc::Sym symbol) {
        const int32_t id = omni::fc::token_id(ctx_omni->fc_token_ids, symbol);
        if (id < 0) {
            fc_set_protocol_error(ctx_omni, "unresolved_protocol_token",
                                  std::string("unresolved protocol token: ")
                                      + omni::fc::symbol_name(symbol),
                                  /*model_side=*/false);
            return false;
        }
        if (!eval_tokens(ctx_omni, params, {id}, params->n_batch, &ctx_omni->n_past)) {
            o5_decode_failed(ctx_omni);
            return false;
        }
        ctx_omni->fc_history.push_back(id);
        ctx_omni->duplex_generated_tokens.push_back(id);
        return fc_sync_history(ctx_omni);
    };

    omni::fc::StepOptions options = ctx_omni->fc_fsm->options();
    if (options.model_has(omni::fc::Sym::SpokenSlotEos)) {
        return feed_model(omni::fc::Sym::SpokenSlotEos);
    }
    if (options.model_has(omni::fc::Sym::SpokenTurnEos)) {
        if (!feed_model(omni::fc::Sym::SpokenTurnEos)) {
            return false;
        }
        turn_eos_added = true;
        options = ctx_omni->fc_fsm->options();
        if (options.model_has(omni::fc::Sym::SpokenSlotEos)) {
            return feed_model(omni::fc::Sym::SpokenSlotEos);
        }
    }
    fc_set_protocol_error(ctx_omni, "spoken_slot_close_failed",
                          std::string("cannot close the spoken slot at ")
                              + ctx_omni->fc_fsm->state_label()
                              + (turn_eos_sampled ? " (after turn_eos)" : ""),
                          /*model_side=*/false);
    LOG_ERR("O5 FC: %s\n", ctx_omni->fc_protocol_error.c_str());
    return false;
}

// ---------------------------------------------------------------------------
// O5 FC spoken slot: a port of FcDuplexCapability.streaming_spoken_generate.
// Only ordinary text / <|tts_pad|> / <|spoken_turn_eos|> enter the TTS
// condition (training condition_special_ids); everything else is protocol.
// ---------------------------------------------------------------------------
static bool duplex_decode_spoken_fc_o5(omni_context * ctx_omni, common_params * params,
                                       const std::string & debug_dir, int round_idx) {
    const int n_embd  = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
    const uint64_t audio_generation =
        ctx_omni->tts_thread_info ? ctx_omni->tts_thread_info->audio_generation.load() : 0;
    const int max_new = std::max(2, ctx_omni->max_new_speak_tokens_per_chunk);
    const bool want_audio = ctx_omni->use_tts && ctx_omni->fc_generate_audio;

    std::vector<llama_token> tts_ids;
    std::vector<float>       tts_hidden;
    std::vector<llama_token> sampled;
    std::vector<int>         text_ids;
    std::string              step_trace;

    bool is_listen   = false;
    bool is_speaking = false;
    bool turn_eos    = false;
    bool pad         = false;
    bool terminated  = false;

    // Spoken text can end a unit in the middle of a multi-byte UTF-8 character.
    // Keep the pending bytes across units of the same turn; an early return
    // (abort / error) drops them so they cannot merge with the next turn's text.
    struct SpokenUtf8Guard {
        omni_context * ctx;
        bool keep = false;
        ~SpokenUtf8Guard() {
            if (!keep) {
                ctx->fc_spoken_utf8_pending.clear();
            }
        }
    } spoken_utf8{ctx_omni};

    // start this unit's generated span; clear half-done state from a failed prior unit
    o5_window_reset_gen(ctx_omni);

    for (int j = 0; j < max_new; j++) {
        if (ctx_omni->break_event.load() || ctx_omni->session_stop_event.load()) break;
        if (!ctx_omni->fc_protocol_error.empty()) return false;

        llama_token id = -1;
        if (!fc_next_token(ctx_omni, params, id, "ai_spoken_slot")) {
            return false;
        }
        sampled.push_back(id);

        const omni::fc::Sym symbol = omni::fc::symbol_of(
            ctx_omni->fc_token_ids, id,
            [ctx_omni](int32_t t) { return fc_symbol_is_ordinary(ctx_omni, t); });

        is_listen   |= symbol == omni::fc::Sym::Listen;
        is_speaking |= symbol == omni::fc::Sym::Speak;
        turn_eos    |= symbol == omni::fc::Sym::SpokenTurnEos;
        pad         |= symbol == omni::fc::Sym::TtsPad;

        // HF collects: (is_speaking and not is_special) or tts_pad or turn_eos.
        const bool collect =
            want_audio && ((is_speaking && symbol == omni::fc::Sym::Ordinary) ||
                           symbol == omni::fc::Sym::TtsPad ||
                           symbol == omni::fc::Sym::SpokenTurnEos);
        if (collect) {
            float * hidden = nullptr;
            if (!eval_id_with_hidden(ctx_omni, params, id, &ctx_omni->n_past, hidden)) {
                o5_decode_failed(ctx_omni);
                return false;
            }
            if (hidden != nullptr) {
                tts_ids.push_back(id);
                tts_hidden.insert(tts_hidden.end(), hidden, hidden + n_embd);
            }
            free(hidden);
        } else if (!eval_id(ctx_omni, params, id, &ctx_omni->n_past)) {
            o5_decode_failed(ctx_omni);
            return false;
        }
        ctx_omni->fc_history.push_back(id);
        // kv_surgery bookkeeping: j == 0 is the listen/speak decision token
        if (j > 0) {
            o5_window_note_gen(ctx_omni, id);
        }
        if (symbol == omni::fc::Sym::Ordinary) {
            text_ids.push_back(id);
        }

        if (symbol == omni::fc::Sym::Listen ||
            symbol == omni::fc::Sym::SpokenSlotEos ||
            symbol == omni::fc::Sym::SpokenTurnEos) {
            terminated = true;
            break;
        }
        if (!fc_sync_history(ctx_omni)) {
            return false;
        }
    }

    if (ctx_omni->break_event.load() || ctx_omni->session_stop_event.load()) {
        // Session abort: leave the slot as is; omni_prepare_for_reuse resets it.
        return false;
    }

    bool turn_eos_added = false;
    if (!terminated) {
        // Python: the model spoke too long; the runtime appends
        // <|spoken_slot_eos|> (or closes the turn first) before </ai_spoken_slot>.
        LOG_WRN("O5 FC: spoken slot hit max_spoken_tokens=%d, closing the slot\n", max_new);
        if (!fc_close_spoken_tail(ctx_omni, params, turn_eos, turn_eos_added)) {
            return false;
        }
    } else if (turn_eos) {
        // turn_eos terminates the slot, but the protocol still needs the
        // enclosing <|spoken_slot_eos|>.
        if (!fc_close_spoken_tail(ctx_omni, params, /*turn_eos_sampled*/ true, turn_eos_added)) {
            return false;
        }
    }
    turn_eos = turn_eos || turn_eos_added;

    if (turn_eos) {
        ctx_omni->current_turn_ended = true;
    } else if (is_speaking) {
        ctx_omni->current_turn_ended = false;
    }
    ctx_omni->fc_unit_speaking = is_speaking || pad;

    if (!duplex_close_spoken_slot(ctx_omni, params)) {
        return false;
    }
    if (!fc_open_non_spoken_slot(ctx_omni, params)) {
        return false;
    }

    std::string text;
    for (int32_t t : text_ids) {
        text += common_token_to_piece(ctx_omni->ctx_llama, t, false);
    }
    // Emit only complete code points (the server dumps events as JSON, which
    // rejects invalid UTF-8) and flush the pending bytes when the turn ends.
    text = fc_utf8_stream(ctx_omni->fc_spoken_utf8_pending, text);
    if (turn_eos || is_listen || !ctx_omni->fc_unit_speaking) {
        text += fc_utf8_stream(ctx_omni->fc_spoken_utf8_pending, "", /*flush*/ true);
    }
    spoken_utf8.keep = true;

    ctx_omni->ended_with_listen     = is_listen;
    ctx_omni->slide_last_was_listen = is_listen;
    {
        std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
        if (is_listen) {
            ctx_omni->text_queue.push_back("__IS_LISTEN__");
        } else if (!text.empty()) {
            ctx_omni->text_queue.push_back(text);
        }
        ctx_omni->text_cv.notify_all();
    }

    if (duplex_trace_on(ctx_omni)) {
        duplex_trace_line(ctx_omni, "{\"event\":\"fc_spoken\",\"ids\":" +
                          duplex_trace_arr(std::vector<int>(sampled.begin(), sampled.end())) +
                          ",\"tts_ids\":" + duplex_trace_arr(std::vector<int>(tts_ids.begin(), tts_ids.end())) +
                          ",\"is_listen\":" + (is_listen ? "true" : "false") +
                          ",\"is_speaking\":" + (is_speaking ? "true" : "false") +
                          ",\"turn_eos\":" + (turn_eos ? "true" : "false") +
                          ",\"pad\":" + (pad ? "true" : "false") +
                          ",\"n_past\":" + std::to_string(ctx_omni->n_past) +
                          ",\"steps\":[" + step_trace + "]}");
    }

    omni::fc::FcOutputEvent ev;
    ev.type = omni::fc::FcOutputEventType::SpokenEnd;
    ev.unit_index = ctx_omni->fc_unit_index;
    ev.reason = is_listen ? "listen" : (turn_eos ? "turn_eos" : (pad ? "tts_pad" : "slot_eos"));
    ev.full_text = text;
    fc_emit(ctx_omni, std::move(ev));

    if (want_audio && ctx_omni->tts_thread_info) {
        auto out = std::make_unique<LLMOut>();
        out->audio_generation = audio_generation;
        out->text           = text;
        out->round_idx      = round_idx;
        out->llm_finish     = true;
        out->debug_dir      = debug_dir;
        out->n_embd         = n_embd;
        out->is_listen      = is_listen;
        out->is_end_of_turn = !is_listen && turn_eos;
        if (!is_listen) {
            out->token_ids     = std::move(tts_ids);
            out->hidden_states = std::move(tts_hidden);
        }
        enqueue_tts(ctx_omni, std::move(out));
    }
    return true;
}

// think / tool_call block bookkeeping. Runs on the LLM thread only.
static void fc_handle_non_spoken_symbol(omni_context * ctx_omni, omni::fc::Sym symbol,
                                        llama_token id) {
    auto piece_of = [&](llama_token token) {
        return common_token_to_piece(ctx_omni->ctx_llama, token, false);
    };

    switch (symbol) {
        case omni::fc::Sym::ThinkStart: {
            ctx_omni->fc_ns_block = omni_context::FcBlock::Think;
            ctx_omni->fc_ns_think_text.clear();
            ctx_omni->fc_ns_utf8_pending.clear();
            omni::fc::FcOutputEvent ev;
            ev.type = omni::fc::FcOutputEventType::ThinkBegin;
            ev.unit_index = ctx_omni->fc_unit_index;
            fc_emit(ctx_omni, std::move(ev));
            break;
        }
        case omni::fc::Sym::ToolCallStart: {
            ctx_omni->fc_ns_block = omni_context::FcBlock::ToolCall;
            ctx_omni->fc_ns_tool_wire.clear();
            ctx_omni->fc_ns_utf8_pending.clear();
            ctx_omni->fc_ns_tool_public_id = fc_alloc_public_id(ctx_omni);
            omni::fc::FcOutputEvent ev;
            ev.type = omni::fc::FcOutputEventType::ToolCallBegin;
            ev.unit_index = ctx_omni->fc_unit_index;
            ev.tool_call_id = ctx_omni->fc_ns_tool_public_id;
            fc_emit(ctx_omni, std::move(ev));
            break;
        }
        case omni::fc::Sym::Ordinary: {
            if (ctx_omni->fc_ns_block == omni_context::FcBlock::None) {
                break;  // FSM forbids this; nothing to attach the text to
            }
            const std::string piece = piece_of(id);
            const std::string delta = fc_utf8_stream(ctx_omni->fc_ns_utf8_pending, piece);
            if (ctx_omni->fc_ns_block == omni_context::FcBlock::Think) {
                ctx_omni->fc_ns_think_text += delta;
                if (!delta.empty()) {
                    omni::fc::FcOutputEvent ev;
                    ev.type = omni::fc::FcOutputEventType::ThinkDelta;
                    ev.unit_index = ctx_omni->fc_unit_index;
                    ev.text = delta;
                    fc_emit(ctx_omni, std::move(ev));
                }
            } else {
                ctx_omni->fc_ns_tool_wire += delta;
                if (!delta.empty()) {
                    omni::fc::FcOutputEvent ev;
                    ev.type = omni::fc::FcOutputEventType::ToolCallDelta;
                    ev.unit_index = ctx_omni->fc_unit_index;
                    ev.tool_call_id = ctx_omni->fc_ns_tool_public_id;
                    ev.text = delta;
                    fc_emit(ctx_omni, std::move(ev));
                }
            }
            break;
        }
        case omni::fc::Sym::ThinkEnd: {
            const std::string tail = fc_utf8_stream(ctx_omni->fc_ns_utf8_pending, "", /*flush*/ true);
            ctx_omni->fc_ns_think_text += tail;
            omni::fc::FcOutputEvent ev;
            ev.type = omni::fc::FcOutputEventType::ThinkEnd;
            ev.unit_index = ctx_omni->fc_unit_index;
            ev.full_text = ctx_omni->fc_ns_think_text;
            fc_emit(ctx_omni, std::move(ev));
            ctx_omni->fc_ns_block = omni_context::FcBlock::None;
            ctx_omni->fc_ns_think_text.clear();
            ctx_omni->fc_ns_utf8_pending.clear();
            break;
        }
        case omni::fc::Sym::ToolCallEnd: {
            const std::string tail = fc_utf8_stream(ctx_omni->fc_ns_utf8_pending, "", /*flush*/ true);
            ctx_omni->fc_ns_tool_wire += tail;
            const std::string wire = ctx_omni->fc_ns_tool_wire;
            const std::string public_id = ctx_omni->fc_ns_tool_public_id;

            omni::fc::FcClosedToolCall closed;
            {
                std::lock_guard<std::mutex> lock(ctx_omni->fc_state_mtx);
                closed = ctx_omni->fc_tool_calls->register_tool_call(
                    wire, &ctx_omni->fc_tool_schemas);
                ctx_omni->fc_internal_to_public[closed.call_id] = public_id;
                ctx_omni->fc_public_to_internal[public_id] = closed.call_id;
            }

            omni::fc::FcOutputEvent ev;
            ev.type = omni::fc::FcOutputEventType::ToolCallDone;
            ev.unit_index = ctx_omni->fc_unit_index;
            ev.tool_call_id = public_id;
            ev.text = wire;
            ev.name = closed.call.name;
            ev.arguments_json = closed.call.arguments_json;
            ev.error = closed.call.error;
            fc_emit(ctx_omni, std::move(ev));

            ctx_omni->fc_ns_block = omni_context::FcBlock::None;
            ctx_omni->fc_ns_tool_wire.clear();
            ctx_omni->fc_ns_tool_public_id.clear();
            ctx_omni->fc_ns_utf8_pending.clear();
            break;
        }
        default:
            break;
    }
}

// ---------------------------------------------------------------------------
// O5 FC non-spoken slot: a port of FcDuplexCapability.streaming_non_spoken_generate
// driven by the FC budget schedule. Natural terminators are
// <|no_action|> / <|non_spoken_eos|>; at budget the framework writes
// <|non_spoken_budget_reached|> and the FSM carries an open stream across units.
// ---------------------------------------------------------------------------
// FC units span two decode calls (spoken + non-spoken). Once the non-spoken
// slot and </unit> are written, fold the unit's generated positions into the
// unit_history entry registered at prefill and run the sliding window (only
// kv_surgery is permitted for FC). Without this FC never enforces its window
// and O5 canvas extra cells fill the 16k KV cache after ~3 minutes.
static void fc_finish_unit_kv_window(omni_context * ctx_omni) {
    if (!ctx_omni || ctx_omni->sliding_window_config.mode == "off") {
        return;
    }
    const int decode_start = ctx_omni->fc_unit_decode_start_pos;
    const int response_len = ctx_omni->n_past - decode_start;
    auto extend_text_feed = [&](int n) {
        if (!ctx_omni->canvas_track_enabled || n <= 0) return;
        OmniCanvasFeed * text_feed = nullptr;
        if (!ctx_omni->canvas_feeds.empty() && !ctx_omni->canvas_feeds.back().is_image()) {
            text_feed = &ctx_omni->canvas_feeds.back();
        } else {
            ctx_omni->canvas_feeds.push_back({});
            text_feed = &ctx_omni->canvas_feeds.back();
        }
        const int old_n = text_feed->length();
        text_feed->t.resize(old_n + n);
        text_feed->h.resize(old_n + n);
        text_feed->w.resize(old_n + n);
        for (int i = 0; i < n; i++) {
            const llama_pos p = ctx_omni->canvas_stream_pos + i;
            text_feed->t[old_n + i] = text_feed->h[old_n + i] = text_feed->w[old_n + i] = p;
        }
        ctx_omni->canvas_stream_pos += n;
    };
    if (response_len > 0) {
        if (!ctx_omni->unit_history.empty() &&
            ctx_omni->unit_history.back().type != "system" &&
            ctx_omni->unit_history.back().type != "response") {
            auto & last = ctx_omni->unit_history.back();
            last.length += response_len;
            extend_text_feed(response_len);
            print_with_timestamp("[SW] FC fold response into unit_id=%d: +%d -> len=%d\n",
                                 last.unit_id, response_len, last.length);
        } else {
            UnitEntry entry;
            entry.unit_id   = ctx_omni->next_unit_id++;
            entry.length    = response_len;
            entry.type      = "response";
            entry.is_listen = false;
            entry.turn_id   = ctx_omni->current_turn_id;
            ctx_omni->unit_history.push_back(entry);
            extend_text_feed(response_len);
            print_with_timestamp("[SW] FC register response unit: unit_id=%d len=%d\n",
                                 entry.unit_id, entry.length);
        }
    }
    sliding_window_enforce(ctx_omni);
}

static bool duplex_decode_non_spoken_o5(omni_context * ctx_omni, common_params * params,
                                        const std::string & debug_dir) {
    (void) debug_dir;
    if (!ctx_omni->fc_mode) {
        return false;
    }
    if (!fc_sync_history(ctx_omni)) {
        return false;
    }
    if (!fc_open_non_spoken_slot(ctx_omni, params)) {
        return false;
    }
    const auto t_ns0 = std::chrono::high_resolution_clock::now();
    const int n_past_ns0 = ctx_omni->n_past;

    const int budget = ctx_omni->fc_budget.budget_for(ctx_omni->fc_unit_index,
                                                      ctx_omni->fc_unit_speaking);
    int used = 0;
    std::string close_reason;

    while (true) {
        if (ctx_omni->break_event.load() || ctx_omni->session_stop_event.load()) {
            return false;
        }
        if (!ctx_omni->fc_protocol_error.empty()) {
            return false;
        }
        // Infrastructure guard for budget=-1 (unlimited) sessions.
        if (used >= 4096) {
            LOG_WRN("O5 FC: non-spoken infrastructure limit (4096 steps) reached, closing the slot\n");
            if (!fc_feed_framework_token(ctx_omni, params,
                                         omni::fc::Sym::NonSpokenBudgetReached)) {
                return false;
            }
            close_reason = "budget_reached";
            break;
        }
        if (budget >= 0 && used >= budget) {
            if (!fc_feed_framework_token(ctx_omni, params,
                                         omni::fc::Sym::NonSpokenBudgetReached)) {
                return false;
            }
            close_reason = "budget_reached";
            break;
        }

        llama_token id = -1;
        if (!fc_next_token(ctx_omni, params, id, "ai_non_spoken_slot")) {
            return false;
        }
        const omni::fc::Sym symbol = omni::fc::symbol_of(
            ctx_omni->fc_token_ids, id,
            [ctx_omni](int32_t t) { return fc_symbol_is_ordinary(ctx_omni, t); });
        if (!eval_id(ctx_omni, params, id, &ctx_omni->n_past)) {
            LOG_ERR("O5 FC: eval failed for non-spoken token %d\n", (int) id);
            o5_decode_failed(ctx_omni);
            return false;
        }
        ctx_omni->fc_history.push_back(id);
        o5_window_note_gen(ctx_omni, id);   // every sampled non-spoken token counts as generated
        used += 1;
        if (std::getenv("OMNI_FC_TRACE")) {
            fprintf(stderr, "[fc-trace] non-spoken: tok %d -> sym %d (%s)\n", (int) id,
                    (int) symbol, omni::fc::symbol_name(symbol));
            fflush(stderr);
        }
        fc_handle_non_spoken_symbol(ctx_omni, symbol, id);

        if (symbol == omni::fc::Sym::NoAction) {
            close_reason = "no_action";
            break;
        }
        if (symbol == omni::fc::Sym::NonSpokenEos) {
            close_reason = "eos";
            break;
        }
        if (!fc_sync_history(ctx_omni)) {
            return false;
        }
    }

    // publish non-spoken step count for FC per-Unit metrics
    ctx_omni->fc_last_non_spoken_steps.store(used, std::memory_order_relaxed);

    {
        omni::fc::FcOutputEvent ev;
        ev.type = omni::fc::FcOutputEventType::NonSpokenEnd;
        ev.unit_index = ctx_omni->fc_unit_index;
        ev.reason = close_reason;
        fc_emit(ctx_omni, std::move(ev));
    }

    if (!fc_close_non_spoken_slot(ctx_omni, params)) {
        return false;
    }
    if (!fc_close_unit(ctx_omni, params)) {
        return false;
    }

    // an FC unit is complete once </unit> is written (spoken + non-spoken slots)
    o5_window_unit_end(ctx_omni);

    omni::fc::FcOutputEvent ev;
    ev.type = omni::fc::FcOutputEventType::UnitCommitted;
    ev.unit_index = ctx_omni->fc_unit_index;
    fc_emit(ctx_omni, std::move(ev));
    {
        const int n_past_after_decode = ctx_omni->n_past;
        const double ns_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_ns0).count();
        print_with_timestamp("[prof] llm decode (fc non-spoken) n_past=%d->%d tokens=%d ms=%.1f steps=%d\n",
                             n_past_ns0, n_past_after_decode, n_past_after_decode - n_past_ns0, ns_ms, used);
        fc_finish_unit_kv_window(ctx_omni);
    }
    return true;
}

// Keep the input prefill, but none of the unconfirmed reply. Attention is append-only
// between evictions; the O5 recurrent layers need a separate snapshot before SPEAK.
static void save_reply_start(omni_context * c, size_t sampled, const std::mt19937 & rng) {
    auto & saved = c->duplex->reply_start;
    saved.reset();
    if (c->live_previous_unplayed || o5_window_unit_mode(c) || c->canvas_track_enabled ||
        c->sliding_window_config.mode != "off") return;
    constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    const size_t size = llama_state_seq_get_size_ext(c->ctx_llama, 0, flags);
    if (!size || size > (512u << 20)) return;
    auto s = std::make_unique<DuplexPipeline::ReplyStart>();
    s->recurrent.resize(size);
    if (llama_state_seq_get_data_ext(c->ctx_llama, s->recurrent.data(), size, 0, flags) != size) return;
    s->position = c->n_past;
    s->dropped = c->kv_dropped_pos;
    s->sampled = sampled;
    s->extra = c->kv_extra_cells.size();
    s->units = c->duplex_unit_positions.size();
    s->rounds = c->round_start_positions.size();
    s->rng = rng;
    saved = std::move(s);
}

bool omni_duplex_cut_reply(omni_context * c) {
    if (!c || !c->duplex_unit_cb || !c->duplex || !c->t2w_thread_info) return false;
    auto s = std::move(c->duplex->reply_start);
    if (!s || s->dropped != c->kv_dropped_pos || s->extra > c->kv_extra_cells.size() ||
        s->sampled > c->duplex_generated_tokens.size() || s->units > c->duplex_unit_positions.size() ||
        s->rounds > c->round_start_positions.size()) return false;

    // Only called between synchronous units. The last callback precedes the vocoder's
    // idle signal. Wait for abort_turn to discard even tokens that emitted no PCM yet.
    auto & info = *c->t2w_thread_info;
    {
        std::unique_lock<std::mutex> lock(info.mtx);
        omni_abort_audio(c);
        if (!info.cv.wait_for(lock, std::chrono::seconds(2), [&] { return !c->break_event.load(); })) return false;
    }
    auto * llm = c->ctx_llama;
    llama_synchronize(llm);
    auto mem = llama_get_memory(llm);
    const auto & bytes = s->recurrent;
    if (llama_state_seq_set_data_ext(llm, bytes.data(), bytes.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != bytes.size() ||
        !llama_memory_seq_rm(mem, 0, s->position, -1) || llama_memory_seq_pos_max(mem, 0) != s->position - 1) return false;

    c->n_past = s->position;
    c->kv_extra_cells.resize(s->extra);
    c->duplex_unit_positions.resize(s->units);
    c->round_start_positions.resize(s->rounds);
    c->duplex_generated_tokens.resize(s->sampled);
    c->duplex_rng = s->rng;
    c->duplex->deferred_tokens.clear();
    c->duplex_unit_gen_text.clear();
    c->duplex_unit_gen_tokens.clear();
    c->duplex_spoken_slot_open = false;
    c->current_turn_ended = true;
    c->ended_with_listen = c->slide_last_was_listen = true;
    audition_stream_reset(c->ctx_audio);
    std::vector<llama_token> close = {c->special_token_listen};
    if (c->duplex_slot_protocol) close.push_back(c->special_token_ai_spoken_slot_end);
    close.push_back(c->special_token_unit_end);
    return eval_tokens(c, c->params, close, c->params->n_batch, &c->n_past);
}

// One standalone user message after this unit's media. The model's delimiters
// are host tokens; even literal tags in user text must stay ordinary text.
static bool duplex_prefill_user_text(omni_context * c, common_params * params) {
    auto body = common_tokenize(c->ctx_llama, c->live_user_text, false, false);
    if (body.empty()) return false;
    std::vector<llama_token> tail = {c->input_event_start, c->standalone_start};
    tail.insert(tail.end(), body.begin(), body.end());
    tail.insert(tail.end(), {c->standalone_end, c->input_event_end, c->special_token_ai_spoken_slot_start});
    if (!eval_tokens(c, params, std::move(tail), params->n_batch, &c->n_past)) return false;
    c->duplex_spoken_slot_open = true;
    return true;
}

static bool duplex_decode_unit_o5(omni_context * ctx_omni, common_params * params, const std::string & debug_dir, int round_idx) {
    if (ctx_omni->fc_mode) {
        ctx_omni->fc_unit_decode_start_pos = ctx_omni->n_past;
        return duplex_decode_spoken_fc_o5(ctx_omni, params, debug_dir, round_idx);
    }
    const bool text_only = ctx_omni->live_text_output;
    const bool has_talker = !text_only && ctx_omni->use_tts && ctx_omni->tts_thread_info;
    const uint64_t audio_generation = has_talker ? ctx_omni->tts_thread_info->audio_generation.load() : 0;
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx_omni->ctx_llama));
    const int n_embd  = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
    const int max_new = std::max(2, ctx_omni->max_new_speak_tokens_per_chunk);
    const llama_token listen = ctx_omni->special_token_listen;

    if (ctx_omni->n_past < 150 && std::getenv("OMNI_O5_BINARY_LS")) {
        fprintf(stderr, "[o5-ls] binary=%s speak=%d listen=%d\n", std::getenv("OMNI_O5_BINARY_LS"),
                ctx_omni->special_token_speak, listen);
    }
    const bool continuing_turn = !ctx_omni->current_turn_ended;
    const bool forced_by_caller = ctx_omni->force_listen_next.exchange(false);
    const bool startup = !ctx_omni->live_skip_startup && (!ctx_omni->duplex_unit_cb || !continuing_turn) &&
                         ctx_omni->force_listen_used < ctx_omni->force_listen_count;
    if (startup || (forced_by_caller && ctx_omni->force_listen_used < ctx_omni->force_listen_count)) {
        ctx_omni->force_listen_used++;
    }
    const bool force_listen = startup || forced_by_caller || ctx_omni->live_listen_only;
    const auto start_rng = ctx_omni->duplex_rng;
    const size_t start_sampled = ctx_omni->duplex_generated_tokens.size();

    llama_token stop = LLAMA_TOKEN_NULL;

    std::vector<llama_token> unit_ids;      // tokens that reach the Talker (Python total_ids_in_unit)
    std::vector<float>       unit_hidden;
    std::vector<llama_token> sampled;       // everything the decoder returned, for the trace
    std::string              step_trace;
    bool is_listen   = false;
    bool end_of_turn = false;

    // Python streaming_generate: binary needs both decision tokens in the vocabulary
    const llama_token speak = ctx_omni->special_token_speak;
    const bool ls_available = listen >= 0 && speak >= 0;
    static const bool env_binary = [] {
        const char * v = std::getenv("OMNI_O5_BINARY_LS");
        return v && std::strcmp(v, "1") == 0;
    }();
    const bool ls_binary = (ctx_omni->ls_binary || env_binary) && ls_available;
    float p_speak  = -1.0f;
    int   decision = 0;

    o5_window_reset_gen(ctx_omni);

    for (int j = 0; j < max_new; j++) {
        if (ctx_omni->break_event.load() || ctx_omni->session_stop_event.load()) break;
        if (j == max_new - 1) {
            stop = ctx_omni->special_token_chunk_eos;
            break;
        }
        const bool decision_step = (j == 0);
        if (decision_step && (ctx_omni->ls_log_prob || ls_binary) && ls_available) {
            // StreamDecoder.speak_probability: softmax over {<|listen|>, <|speak|>} of raw logits
            const float * lg = llama_get_logits_ith(ctx_omni->ctx_llama, -1);
            p_speak = 1.0f / (1.0f + std::exp(lg[listen] - lg[speak]));
        }
        llama_token id;
        if (force_listen) {
            id = listen;
            decision = 1;
        } else if (decision_step && ls_binary) {
            // binary decision head: no sampling, no RNG draw, nothing enters the
            // repetition history; an unfinished turn stays locked on speak
            bool speak_now;
            if (!ctx_omni->current_turn_ended) {
                speak_now = true;
                decision  = 2;
            } else {
                speak_now = p_speak > ctx_omni->ls_speak_threshold;
                decision  = speak_now ? 3 : 4;
            }
            id = speak_now ? speak : listen;
        } else {
            if (duplex_trace_on(ctx_omni)) {
                step_trace += std::string(step_trace.empty() ? "" : ",") + "{" + duplex_trace_logits(ctx_omni) + "}";
            }
            id = duplex_sample_o5(ctx_omni, params, j == 0);
            if (decision_step) decision = id == listen ? 6 : 5;
        }
        sampled.push_back(id);
        is_listen = (id == listen);
        if (j == 0 && !is_listen && !continuing_turn && ctx_omni->duplex_unit_cb) {
            save_reply_start(ctx_omni, start_sampled, start_rng);
        }

        if (id == listen || id == ctx_omni->special_token_chunk_eos || id == ctx_omni->special_token_chunk_tts_eos) {
            stop = id;
            break;
        }

        ctx_omni->current_turn_ended = false;
        float * hidden = nullptr;
        if (text_only) {
            if (!eval_id(ctx_omni, params, id, &ctx_omni->n_past)) {
                o5_decode_failed(ctx_omni);
                return false;
            }
        } else if (!eval_id_with_hidden(ctx_omni, params, id, &ctx_omni->n_past, hidden)) {
            o5_decode_failed(ctx_omni);
            return false;
        }
        end_of_turn = (id == ctx_omni->special_token_turn_eos);
        if (end_of_turn) ctx_omni->current_turn_ended = true;
        if (j != 0 && (text_only || hidden != nullptr)) {
            unit_ids.push_back(id);
            if (hidden) unit_hidden.insert(unit_hidden.end(), hidden, hidden + n_embd);
            o5_window_note_gen(ctx_omni, id);
            if (ctx_omni->sliding_window_config.mode == "kv_surgery") {
                sliding_window_mark_generation_end(ctx_omni);
            }
        }
        free(hidden);
    }

    if (is_listen) {
        if (continuing_turn) {
            print_with_timestamp("Duplex decode (O5): model emitted <|listen|> mid-turn (n_past=%d), ending current turn\n",
                                 ctx_omni->n_past);
        }
        ctx_omni->current_turn_ended = true;
    }

    std::string text;
    for (llama_token t : unit_ids) {
        if (llama_vocab_get_attr(vocab, t) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) continue;
        text += common_token_to_piece(ctx_omni->ctx_llama, t, false);
    }

    ctx_omni->ls_last_p_speak.store(p_speak);
    ctx_omni->ls_last_decision.store(decision);
    if (p_speak >= 0.0f) {
        print_with_timestamp("Duplex LS: p_speak=%.4f decision=%d threshold=%.3f\n", p_speak, decision,
                             ls_binary ? ctx_omni->ls_speak_threshold : -1.0f);
    }
    if (ctx_omni->strategy_hd) {
        // HF: next frame slices with strategy_hd_max_slice_nums after a speak unit, else 1
        {
            std::lock_guard<std::mutex> lk(ctx_omni->hd_mtx);
            ctx_omni->hd_next_slices = (!is_listen && !sampled.empty())
                ? ctx_omni->strategy_hd_max_slice_nums : 1;
            ctx_omni->hd_units_decoded++;
        }
        ctx_omni->hd_cv.notify_all();
    }

    // The TTS side reads these after the worker consumed the vectors below.
    ctx_omni->duplex_unit_gen_tokens = is_listen ? std::vector<llama_token>() : unit_ids;
    ctx_omni->duplex_unit_gen_text   = is_listen ? std::string() : text;
    // The worker takes ownership of the vectors, including when tracing is enabled.
    const std::string trace_tts_ids = duplex_trace_on(ctx_omni)
            ? duplex_trace_arr(std::vector<int>(unit_ids.begin(), unit_ids.end())) : std::string();
    auto enqueue_talker = [&] {
        auto out = std::make_unique<LLMOut>();
        out->audio_generation = audio_generation;
        out->text           = text;
        out->round_idx      = round_idx;
        out->llm_finish     = true;
        out->debug_dir      = debug_dir;
        out->n_embd         = n_embd;
        out->is_listen      = is_listen;
        out->is_end_of_turn = !is_listen && end_of_turn;
        if (!is_listen) {
            out->token_ids     = std::move(unit_ids);
            out->hidden_states = std::move(unit_hidden);
        }
        enqueue_tts(ctx_omni, std::move(out));
    };

    if (ctx_omni->session_stop_event.load()) {
        return false;
    }

    // Feed each closer at its original KV position. Only the last distribution is observable.
    llama_token closing[] = {stop, duplex_take_spoken_slot_end(ctx_omni), ctx_omni->special_token_unit_end};
    auto end = std::remove_if(std::begin(closing), std::end(closing), [](llama_token id) { return id < 0; });
    // An ongoing Talker consumes the sampled unit, independently of the KV
    // updates for its stop, slot end and unit end. Keep new turns serialized.
    const bool enqueued = has_talker && continuing_turn && !is_listen && stop >= 0 &&
                          !ctx_omni->break_event.load() && !ctx_omni->session_stop_event.load();
    if (enqueued) { enqueue_talker(); }
    // Defer closing tokens: nobody reads their logits, they only write KV. Keep their
    // positions in n_past and let the next fused prefill write them (see deferred_tokens).
    static const bool defer_close = [] {
        const char * e = std::getenv("OMNI_DEFER_CLOSE");
        return !(e && *e && *e == '0');
    }();
    DuplexPipeline * dup = ctx_omni->duplex;
    const bool can_defer = defer_close && dup && dup->emb_cache.initialized && !o5_window_unit_mode(ctx_omni);
    for (auto it = std::begin(closing); it != end; ++it) {
        const llama_token id = *it;
        if (can_defer && dup->emb_cache.token_emb.count(id)) {
            dup->deferred_tokens.push_back(id);
            ctx_omni->n_past++;
        } else {
            if (!eval_id(ctx_omni, params, id, &ctx_omni->n_past, it + 1 == end)) {
                o5_decode_failed(ctx_omni);
                return false;
            }
        }
    }

    ctx_omni->ended_with_listen     = is_listen;
    ctx_omni->slide_last_was_listen = is_listen;
    {
        std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
        if (is_listen) {
            ctx_omni->text_queue.push_back("__IS_LISTEN__");
        } else if (!text.empty()) {
            ctx_omni->text_queue.push_back(text);
        }
        ctx_omni->text_cv.notify_all();
    }

    if (duplex_trace_on(ctx_omni)) {
        duplex_trace_line(ctx_omni, "{\"event\":\"decode\",\"ids\":" + duplex_trace_arr(std::vector<int>(sampled.begin(), sampled.end())) +
                          ",\"tts_ids\":" + trace_tts_ids +
                          ",\"is_listen\":" + (is_listen ? "true" : "false") +
                          ",\"end_of_turn\":" + (end_of_turn ? "true" : "false") +
                          ",\"n_past\":" + std::to_string(ctx_omni->n_past) +
                          ",\"steps\":[" + step_trace + "]}");
    }
    if (has_talker && !enqueued) { enqueue_talker(); }
    return true;
}

static bool duplex_do_decode(omni_context * ctx_omni, common_params * params,
                             const std::string & debug_dir, int round_idx) {
    if (round_idx >= 0) {
        if (ctx_omni->simplex_round_idx != round_idx) {
            print_with_timestamp("Duplex decode: sync round_idx %d -> %d\n",
                                 ctx_omni->simplex_round_idx.load(), round_idx);
            ctx_omni->simplex_round_idx = round_idx;
            ctx_omni->wav_turn_base     = round_idx * 1000;
        }
    }

    ctx_omni->stream_decode_start_time = std::chrono::high_resolution_clock::now();
    auto t_dec_begin = ctx_omni->stream_decode_start_time;
    int  n_past_dec_0 = ctx_omni->n_past;

    print_with_timestamp("Duplex decode: start, n_past=%d, n_keep=%d, n_ctx=%d\n",
                         ctx_omni->n_past, ctx_omni->n_keep, params->n_ctx);

    ctx_omni->ended_with_listen = false;

    if (ctx_omni->break_event.load()) {
        ctx_omni->break_event.store(false);
        // A barge-in aborted the previous unit mid-stream; drop any partial
        // UTF-8 bytes it left so they cannot merge with the next turn's text.
        ctx_omni->fc_spoken_utf8_pending.clear();
        print_with_timestamp("Duplex decode: reset break_event at start\n");
    }

    {
        std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
        ctx_omni->text_queue.clear();
        ctx_omni->text_done_flag  = false;
        ctx_omni->text_streaming  = true;
    }

    if (ctx_omni->use_tts && !ctx_omni->live_text_output) {
        ctx_omni->speek_done = false;
    }

    int decode_start_cache_len = ctx_omni->n_past;

    const bool o5_unit = ctx_omni->version == omni::OmniVersion::O5;
    if (o5_unit) {
        auto fail_text_stream = [&]() {
            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
            ctx_omni->text_done_flag = true;
            ctx_omni->text_streaming = false;
            ctx_omni->text_cv.notify_all();
            return false;
        };

        const auto t_fc_dec0 = std::chrono::high_resolution_clock::now();
        if (!ctx_omni->live_user_text.empty() && !duplex_prefill_user_text(ctx_omni, params)) return fail_text_stream();
        if (!duplex_decode_unit_o5(ctx_omni, params, debug_dir, round_idx >= 0 ? round_idx : ctx_omni->simplex_round_idx.load())) return fail_text_stream();
        if (const char * reason = ctx_omni->llm_fail_reason.load()) {
            print_with_timestamp("Duplex decode: failed (%s), n_past=%d\n", reason, ctx_omni->n_past);
            return fail_text_stream();
        }
        if (ctx_omni->fc_mode) {
            const double fc_ms = std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() - t_fc_dec0).count();
            print_with_timestamp("[prof] llm decode (fc spoken) n_past=%d->%d tokens=%d ms=%.1f\n",
                                 n_past_dec_0, ctx_omni->n_past, ctx_omni->n_past - n_past_dec_0, fc_ms);
        }
    }

    if (ctx_omni->fc_mode) {
        // FC: the spoken segment opened <ai_non_spoken_slot>; the unit ends in
        // stream_decode_non_spoken() (which also emits UnitCommitted), so none
        // of the O45 tail bookkeeping (round boundary / response unit) applies.
        // Stream consumers still get the end-of-unit marker for the spoken text.
        {
            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
            ctx_omni->text_done_flag = true;
            ctx_omni->text_streaming = false;
            ctx_omni->text_cv.notify_all();
        }
        return true;
    }

    const bool forced_by_caller_legacy = ctx_omni->force_listen_next.exchange(false);
    if (!o5_unit && (forced_by_caller_legacy || ctx_omni->force_listen_used < ctx_omni->force_listen_count)) {
        if (ctx_omni->force_listen_used < ctx_omni->force_listen_count) {
            ctx_omni->force_listen_used++;
        }
        if (ctx_omni->special_token_listen >= 0) {
            common_sampler_accept(ctx_omni->ctx_sampler, ctx_omni->special_token_listen, true);
            std::vector<llama_token> tokens = {ctx_omni->special_token_listen};
            eval_tokens(ctx_omni, params, tokens, params->n_batch, &ctx_omni->n_past);
        }
        duplex_close_spoken_slot(ctx_omni, params);
        if (ctx_omni->special_token_unit_end >= 0) {
            std::vector<llama_token> tokens = {ctx_omni->special_token_unit_end};
            eval_tokens(ctx_omni, params, tokens, params->n_batch, &ctx_omni->n_past);
        }
        ctx_omni->slide_last_was_listen = true;
        ctx_omni->ended_with_listen     = true;
        ctx_omni->current_turn_ended    = false;
        if (ctx_omni->use_tts) {
            ctx_omni->speek_done = true;
        }
        // fold the tokens written by this forced listen into the unit entry, like the sampled path
        if (ctx_omni->sliding_window_config.mode != "off" && !ctx_omni->unit_history.empty() &&
            ctx_omni->unit_history.back().type != "system" && ctx_omni->unit_history.back().type != "response") {
            const int fl = ctx_omni->n_past - decode_start_cache_len;
            if (fl > 0) ctx_omni->unit_history.back().length += fl;
        }
        print_with_timestamp("Duplex decode: force_listen %d/%d, emit __IS_LISTEN__\n",
                             ctx_omni->force_listen_used, ctx_omni->force_listen_count);
        {
            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
            ctx_omni->text_queue.push_back("__IS_LISTEN__");
            ctx_omni->text_done_flag = true;
            ctx_omni->text_streaming = false;
            ctx_omni->text_cv.notify_all();
        }
        return true;
    }

    const int max_tgt_len = params->n_predict < 0 ? params->n_ctx : params->n_predict;
    const int step_size   = 10;
    bool llm_finish                  = false;
    bool local_is_end_of_turn        = false;
    int  current_chunk_tokens        = 0;
    const int max_chunk_tokens       = std::max(1, ctx_omni->max_new_speak_tokens_per_chunk - 1);
    bool chunk_limit_reached         = false;
    const int llm_n_embd             = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));

    std::string response;
    for (int il = 0; !o5_unit && il < max_tgt_len; ) {
        if (ctx_omni->break_event.load() || ctx_omni->session_stop_event.load()) {
            llm_finish = true;
            break;
        }

        response.clear();
        int jl = 0;
        int total_tokens_generated = 0;
        std::vector<llama_token> chunk_token_ids;
        std::vector<float>       chunk_hidden_states;
        local_is_end_of_turn     = false;

        while (jl < step_size && !llm_finish
               && !ctx_omni->break_event.load()
               && !ctx_omni->session_stop_event.load()
               && !chunk_limit_reached)
        {
            std::string tmp;
            float *      hidden_states = nullptr;
            llama_token  sampled_token = 0;

            tmp = llama_loop_with_hidden_and_token(
                ctx_omni, params, ctx_omni->ctx_sampler,
                ctx_omni->n_past, hidden_states, sampled_token);

            total_tokens_generated++;

            if (hidden_states != nullptr
                && is_valid_tts_token(ctx_omni, sampled_token)) {
                chunk_token_ids.push_back(sampled_token);
                chunk_hidden_states.insert(chunk_hidden_states.end(),
                                           hidden_states, hidden_states + llm_n_embd);
                jl++;
                current_chunk_tokens++;
                if (max_chunk_tokens > 0 && current_chunk_tokens >= max_chunk_tokens) {
                    chunk_limit_reached = true;
                }
            }
            // eval_tokens_with_hidden 每个 token 都 malloc 一份 n_embd 的 hidden state，
            // 拷进 chunk_hidden_states 之后要释放
            free(hidden_states);
            hidden_states = nullptr;

            OmniTokenType token_type = get_token_type(ctx_omni, sampled_token);

            if (token_type == OmniTokenType::TURN_EOS
                || token_type == OmniTokenType::TTS_EOS
                || token_type == OmniTokenType::EOS) {
                local_is_end_of_turn           = true;
                ctx_omni->current_turn_ended   = true;
                print_with_timestamp("Duplex decode: turn_eos (type=%d), wait for chunk_eos\n",
                                     (int)token_type);
            } else if (token_type == OmniTokenType::LISTEN) {
                if (!ctx_omni->slide_last_was_listen.load()) {
                    local_is_end_of_turn = true;
                    print_with_timestamp("Duplex decode: LISTEN after SPEAK, flush TTS\n");
                }
            }

            if (is_end_token(ctx_omni, sampled_token)) {
                llm_finish = true;

                if (token_type == OmniTokenType::TURN_EOS
                    || token_type == OmniTokenType::TTS_EOS
                    || token_type == OmniTokenType::EOS) {
                    ctx_omni->current_turn_ended = true;
                }

                if (token_type == OmniTokenType::LISTEN) {
                    ctx_omni->ended_with_listen     = true;
                    ctx_omni->slide_last_was_listen = true;
                    {
                        std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                        ctx_omni->text_queue.push_back("__IS_LISTEN__");
                        ctx_omni->text_cv.notify_all();
                    }
                } else {
                    ctx_omni->slide_last_was_listen = false;
                }
                break;
            }

            response += std::string(tmp);
        }

        if (chunk_limit_reached) {
            if (ctx_omni->special_token_chunk_eos >= 0) {
                std::vector<llama_token> t = {ctx_omni->special_token_chunk_eos};
                eval_tokens(ctx_omni, params, t, params->n_batch, &ctx_omni->n_past);
            }
            llm_finish            = true;
            current_chunk_tokens  = 0;
        }

        duplex_close_spoken_slot(ctx_omni, params);
        if (ctx_omni->special_token_unit_end >= 0) {
            std::vector<llama_token> t = {ctx_omni->special_token_unit_end};
            eval_tokens(ctx_omni, params, t, params->n_batch, &ctx_omni->n_past);
        }

        il += total_tokens_generated;

        {
            static const std::vector<std::string> end_tokens = {
                "<|tts_eos|>", "</s>", "<|listen|>", "<|turn_eos|>",
                "<|chunk_eos|>", "<|chunk_tts_eos|>"
            };
            for (const auto & t : end_tokens) {
                size_t p = response.find(t);
                if (p != std::string::npos) response = response.substr(0, p);
            }
            size_t speak_pos = response.find("<|speak|>");
            while (speak_pos != std::string::npos) {
                response.erase(speak_pos, std::string("<|speak|>").length());
                speak_pos = response.find("<|speak|>");
            }
        }

        if (!response.empty()) {
            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
            ctx_omni->text_queue.push_back(response);
            ctx_omni->text_cv.notify_all();
        }

        if (ctx_omni->use_tts && ctx_omni->tts_thread_info
            && (!response.empty() || llm_finish))
        {
            auto llm_out = std::make_unique<LLMOut>();
            llm_out->text            = response;

            llm_out->llm_finish      = llm_finish;
            llm_out->debug_dir       = debug_dir;
            llm_out->token_ids       = chunk_token_ids;
            llm_out->hidden_states   = chunk_hidden_states;
            llm_out->n_embd          = llm_n_embd;
            llm_out->is_end_of_turn  = local_is_end_of_turn;

            if (!enqueue_tts(ctx_omni, std::move(llm_out))) {
                break;
            }
        }

        if (llm_finish) break;
    }

    {
        std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
        if (!ctx_omni->ended_with_listen) {
            ctx_omni->text_queue.push_back("__END_OF_TURN__");
        }
        ctx_omni->text_done_flag = true;
        ctx_omni->text_cv.notify_all();
        ctx_omni->text_streaming = false;
    }

    if (ctx_omni->sliding_window_config.mode != "off") {
        int response_len = ctx_omni->n_past - decode_start_cache_len;
        // Python registers one entry per duplex unit (prefill + generation), so the window drops whole
        // units. Fold the generated tokens into the unit entry the prefill just registered.
        if (response_len > 0 && !ctx_omni->unit_history.empty() &&
            ctx_omni->unit_history.back().type != "system" &&
            ctx_omni->unit_history.back().type != "response") {
            auto & last = ctx_omni->unit_history.back();
            last.length += response_len;
            last.is_listen = ctx_omni->ended_with_listen.load();
            last.generated_tokens = std::move(ctx_omni->duplex_unit_gen_tokens);
            last.generated_text   = std::move(ctx_omni->duplex_unit_gen_text);
            // kv_surgery: gen_tail from mark (prefill registered the unit before decode)
            if (ctx_omni->pending_gen_end_cache_len >= 0) {
                last.gen_tail_length = std::max(ctx_omni->n_past - ctx_omni->pending_gen_end_cache_len, 1);
            }
            ctx_omni->pending_gen_end_cache_len = -1;
            ctx_omni->duplex_unit_gen_tokens.clear();
            ctx_omni->duplex_unit_gen_text.clear();
            if (ctx_omni->canvas_track_enabled && response_len > 0) {
                OmniCanvasFeed * text_feed = nullptr;
                if (!ctx_omni->canvas_feeds.empty() && !ctx_omni->canvas_feeds.back().is_image()) {
                    text_feed = &ctx_omni->canvas_feeds.back();
                } else {
                    ctx_omni->canvas_feeds.push_back({});
                    text_feed = &ctx_omni->canvas_feeds.back();
                }
                const int old_n = text_feed->length();
                text_feed->t.resize(old_n + response_len);
                text_feed->h.resize(old_n + response_len);
                text_feed->w.resize(old_n + response_len);
                for (int i = 0; i < response_len; i++) {
                    const llama_pos p = ctx_omni->canvas_stream_pos + i;
                    text_feed->t[old_n + i] = text_feed->h[old_n + i] = text_feed->w[old_n + i] = p;
                }
                ctx_omni->canvas_stream_pos += response_len;
            }
            print_with_timestamp("[SW] duplex fold response into unit_id=%d: +%d -> len=%d gen_tail=%d\n",
                                 last.unit_id, response_len, last.length, last.gen_tail_length);
            response_len = 0;
        }
        if (response_len > 0) {
            UnitEntry entry;
            entry.unit_id   = ctx_omni->next_unit_id++;
            entry.length    = response_len;
            entry.type      = "response";
            entry.is_listen = ctx_omni->ended_with_listen.load();
            entry.turn_id   = ctx_omni->current_turn_id;
            ctx_omni->unit_history.push_back(entry);
            print_with_timestamp(
                "[SW] duplex register response unit: unit_id=%d len=%d is_listen=%d turn_id=%d\n",
                entry.unit_id, entry.length, (int)entry.is_listen, entry.turn_id);
        }
    }

    if (ctx_omni->ended_with_listen) {
        ctx_omni->round_start_positions.push_back(ctx_omni->n_past);
        print_with_timestamp("Duplex decode: round boundary at n_past=%d, total=%zu\n",
                             ctx_omni->n_past, ctx_omni->round_start_positions.size());
        ctx_omni->current_turn_id++;
    }

    if (o5_unit) {
        o5_window_unit_end(ctx_omni);
        o5_window_enforce(ctx_omni);
    } else if (ctx_omni->sliding_window_config.mode != "off") {
        const int n_past_before_window = ctx_omni->n_past;
        sliding_window_enforce(ctx_omni);
        if (duplex_trace_on(ctx_omni) && ctx_omni->n_past != n_past_before_window) {
            duplex_trace_line(ctx_omni, "{\"event\":\"window\",\"n_past_before\":" + std::to_string(n_past_before_window) +
                              ",\"n_past\":" + std::to_string(ctx_omni->n_past) + "}");
        }
    }

    auto t_dec_end = std::chrono::high_resolution_clock::now();
    double dec_ms = std::chrono::duration<double, std::milli>(t_dec_end - t_dec_begin).count();
    print_with_timestamp(
        "[prof] llm decode n_past=%d->%d tokens=%d ms=%.1f listen=%d\n",
        n_past_dec_0, ctx_omni->n_past, ctx_omni->n_past - n_past_dec_0,
        dec_ms, (int)ctx_omni->ended_with_listen.load());
    return true;
}

// ---------------------------------------------------------------------------
//
//
//
// ---------------------------------------------------------------------------
static void duplex_llm_thread_func(omni_context * ctx_omni, common_params * params) {
    print_with_timestamp("Duplex: llm_thread started (strict 1:1 prefill/decode)\n");
    DuplexPipeline * dup = ctx_omni->duplex;
    const int hidden_size = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));

    while (dup->running.load()) {
        std::shared_ptr<DuplexDecodeReq> decode_req;

        {
            std::unique_lock<std::mutex> lk(dup->llm_mtx);
            dup->llm_cv.wait(lk, [&]{
                return dup->pending_decode != nullptr
                    || !dup->running.load()
                    || ctx_omni->break_event.load()
                    || (ctx_omni->session_stop_event.load() && !dup->prefill_queue.empty());
            });
            if (!dup->running.load()) break;

            if (ctx_omni->break_event.load() || ctx_omni->session_stop_event.load()) {
                dup->in_flight_prefill.fetch_sub((int) dup->prefill_queue.size());
                dup->prefill_queue = {};
                if (dup->pending_decode) {
                    dup->pending_decode->ok.store(false);
                    dup->pending_decode->done.store(true);
                    dup->pending_decode.reset();
                    dup->decode_done_cv.notify_all();
                }
                const bool is_break = ctx_omni->break_event.load();
                lk.unlock();
                dup->llm_cv.notify_all();
                if (is_break) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                continue;
            }

            decode_req = dup->pending_decode;
            dup->pending_decode.reset();
            dup->llm_busy = true;
        }
        dup->llm_cv.notify_all();
        struct LlmBusyGuard {
            DuplexPipeline * dup;
            std::shared_ptr<DuplexDecodeReq> & req;
            ~LlmBusyGuard() {
                {
                    std::lock_guard<std::mutex> lk(dup->llm_mtx);
                    if (req) {
                        req->done.store(true);
                    }
                    dup->llm_busy = false;
                }
                dup->decode_done_cv.notify_all();
                dup->llm_cv.notify_all();
            }
        } llm_busy_guard{dup, decode_req};
        if (!decode_req) continue;

        //
        // FC's second decode segment shares the unit's KV; it must never consume
        // a prefill packet (the spoken segment already consumed the 1:1 packet).
        if (!decode_req->non_spoken && dup->in_flight_prefill.load() > 0) {
            std::unique_ptr<DuplexPrefillPacket> packet;
            {
                std::unique_lock<std::mutex> lk(dup->llm_mtx);
                dup->llm_cv.wait(lk, [&]{
                    return !dup->prefill_queue.empty()
                        || !dup->running.load()
                        || ctx_omni->break_event.load()
                        || ctx_omni->session_stop_event.load();
                });
                if (!dup->running.load()) break;
                if (!ctx_omni->break_event.load() && !ctx_omni->session_stop_event.load() &&
                    !dup->prefill_queue.empty()) {
                    packet = std::move(dup->prefill_queue.front());
                    dup->prefill_queue.pop();
                    dup->in_flight_prefill.fetch_sub(1);
                }
            }
            dup->llm_cv.notify_all();

            if (packet && packet->failed) {
                ctx_omni->force_listen_next.store(false);
                if (ctx_omni->strategy_hd) {
                    {
                        std::lock_guard<std::mutex> lk(ctx_omni->hd_mtx);
                        ctx_omni->hd_next_slices = 1;
                        ctx_omni->hd_units_decoded++;
                    }
                    ctx_omni->hd_cv.notify_all();
                }
                // Unblock text-stream consumers (e.g. ws_handler) that wait for text_done_flag.
                {
                    std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                    ctx_omni->text_done_flag = true;
                    ctx_omni->text_streaming = false;
                }
                ctx_omni->text_cv.notify_all();
                decode_req->ok.store(false);
                continue;
            }
            // A previous unit could not be written into the KV (llm_fail_reason):
            // the KV is untrusted, so drop the rest of the packets without writing.
            if (packet && ctx_omni->llm_fail_reason.load() != nullptr) {
                packet = nullptr;
            }
            if (packet) {
                const int trace_n_past0 = ctx_omni->n_past;
                if (duplex_trace_on(ctx_omni)) {
                    char name[64];
                    snprintf(name, sizeof(name), "audio_embed_%04d.bin", packet->index - 1);
                    duplex_trace_tensor(ctx_omni, name, packet->audio_embed.data(), packet->audio_embed.size());
                    for (size_t vi = 0; vi < packet->vision_embed.size(); vi++) {
                        snprintf(name, sizeof(name), "vision_embed_%04d_%zu.bin", packet->index - 1, vi);
                        duplex_trace_tensor(ctx_omni, name, packet->vision_embed[vi].data(), packet->vision_embed[vi].size());
                    }
                }
                FcUnitInput fc_prepared;
                duplex_phase::Slot pf(0);
                pf.enter(0);
                const double start_pf = duplex_phase::now();
                // Only fall back when the fused path wrote nothing; a failed
                // fused write must not be repeated.
                if (duplex_do_prefill_one_fused(ctx_omni, params, packet.get(), hidden_size, fc_prepared)
                        == O5FusedPrefill::NOT_USED) {
                    duplex_do_prefill_one(ctx_omni, params, packet.get(), hidden_size,
                                          fc_prepared.prepared ? &fc_prepared : nullptr);
                }
                const double end_pf = duplex_phase::now();
                pf.leave();
                duplex_phase::log("pf id=%d start=%.3f work=%.2f wait=%.2f timeout=%d", packet->index,
                                  start_pf, end_pf-start_pf, pf.wait, int(pf.timeout));
                if (duplex_trace_on(ctx_omni)) {
                    duplex_trace_line(ctx_omni, "{\"event\":\"prefill\",\"unit\":" + std::to_string(packet->index - 1) +
                                      ",\"n_past0\":" + std::to_string(trace_n_past0) +
                                      ",\"n_past\":" + std::to_string(ctx_omni->n_past) +
                                      ",\"n_audio\":" + std::to_string(packet->audio_embed.size() / (size_t)hidden_size) +
                                      "," + duplex_trace_logits(ctx_omni) + "}");
                }
            }
        }

        // ---- Phase 2: decode ----
        if (const char * reason = ctx_omni->llm_fail_reason.load()) {
            // The unit never reached the KV: skip decoding, end the frame as
            // failed, and let callers waiting on the text queue receive done.
            print_with_timestamp("Duplex decode: skipped, session failed (%s)\n", reason);
            {
                std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                ctx_omni->text_done_flag = true;
                ctx_omni->text_streaming = false;
            }
            ctx_omni->text_cv.notify_all();
            decode_req->ok.store(false);
        } else if (!ctx_omni->break_event.load() && !ctx_omni->session_stop_event.load()) {
            const double begin_decode = duplex_phase::now();
            bool ok = decode_req->non_spoken
                ? duplex_decode_non_spoken_o5(ctx_omni, params, decode_req->debug_dir)
                : duplex_do_decode(ctx_omni, params, decode_req->debug_dir, decode_req->round_idx);
            duplex_phase::log("decode id=%d work=%.2f", int(decode_req->round_idx), duplex_phase::now()-begin_decode);
            decode_req->ok.store(ok && ctx_omni->llm_fail_reason.load() == nullptr &&
                                 !ctx_omni->break_event.load() &&
                                 !ctx_omni->session_stop_event.load());
        } else {
            decode_req->ok.store(false);
        }
    }
    print_with_timestamp("Duplex: llm_thread stopped\n");
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
static bool duplex_prefill(omni_context * ctx_omni,
                           const std::string & aud_fname,
                           const std::string & img_fname,
                           int index, int max_slice_nums,
                           const std::shared_ptr<std::vector<float>> & pcm,
                           const std::shared_ptr<const std::vector<uint8_t>> & image_bytes,
                           const std::shared_ptr<const vision_image_u8> & decoded_image) {
    if (!ctx_omni || !ctx_omni->duplex) {
        LOG_ERR("duplex_prefill: pipeline not initialized\n");
        return false;
    }
    if ((decoded_image || image_bytes || !img_fname.empty()) && !ctx_omni->ctx_vision) {
        LOG_ERR("duplex_prefill: image supplied without a vision encoder\n");
        return false;
    }
    DuplexPipeline * dup = ctx_omni->duplex;

    auto req = std::make_unique<DuplexEncodeReq>();
    req->aud_fname      = aud_fname;
    req->img_fname      = img_fname;
    req->index          = index;
    req->max_slice_nums = max_slice_nums;
    if (ctx_omni->version == omni::OmniVersion::O5 && ctx_omni->strategy_hd && !ctx_omni->fc_mode) {
        std::lock_guard<std::mutex> lk(ctx_omni->hd_mtx);
        req->hd_seq = ctx_omni->hd_frames_submitted++;
    }
    req->pcm            = pcm;
    req->image_bytes    = image_bytes;
    req->decoded_image  = decoded_image;

    {
        std::unique_lock<std::mutex> lk(dup->encoder_mtx);
        dup->encoder_cv.wait(lk, [&]{
            return dup->encoder_queue.size() < DuplexPipeline::ENCODER_QUEUE_CAP
                || !dup->running.load()
                || ctx_omni->session_stop_event.load();
        });
        if (!dup->running.load() || ctx_omni->session_stop_event.load()) {
            return false;
        }
        dup->encoder_queue.push(std::move(req));
        dup->in_flight_prefill.fetch_add(1);
    }
    dup->encoder_cv.notify_all();
    return true;
}

static bool duplex_decode_impl(omni_context * ctx_omni,
                               const std::string & debug_dir,
                               int round_idx,
                               bool non_spoken) {
    if (!ctx_omni || !ctx_omni->duplex) {
        LOG_ERR("duplex_decode: pipeline not initialized\n");
        return false;
    }
    DuplexPipeline * dup = ctx_omni->duplex;

    // Heap-allocate with shared ownership: if shutdown/close wakes this
    // waiter early, the llm thread may still be inside decode referencing
    // debug_dir; a stack DuplexDecodeReq would be freed underneath it.
    auto req = std::make_shared<DuplexDecodeReq>();
    req->debug_dir = debug_dir;
    req->round_idx = round_idx;
    req->non_spoken = non_spoken;

    {
        std::unique_lock<std::mutex> lk(dup->llm_mtx);
        dup->decode_done_cv.wait(lk, [&]{
            return dup->pending_decode == nullptr || !dup->running.load() ||
                   ctx_omni->session_stop_event.load();
        });
        if (!dup->running.load() || ctx_omni->session_stop_event.load()) return false;
        dup->pending_decode = req;
    }
    dup->llm_cv.notify_all();

    {
        std::unique_lock<std::mutex> lk(dup->llm_mtx);
        dup->decode_done_cv.wait(lk, [&]{
            return req->done.load()
                || !dup->running.load()
                || (ctx_omni->session_stop_event.load() && dup->pending_decode == req);
        });
        if (!req->done.load() && ctx_omni->session_stop_event.load() && dup->pending_decode == req) {
            dup->pending_decode.reset();
            req->ok.store(false);
            req->done.store(true);
            lk.unlock();
            dup->decode_done_cv.notify_all();
            return false;
        }
    }
    return req->ok.load();
}

static bool duplex_decode(omni_context * ctx_omni,
                          const std::string & debug_dir,
                          int round_idx) {
    return duplex_decode_impl(ctx_omni, debug_dir, round_idx, /*non_spoken*/ false);
}

static bool duplex_submit_non_spoken_decode(omni_context * ctx_omni,
                                            const std::string & debug_dir,
                                            int round_idx) {
    return duplex_decode_impl(ctx_omni, debug_dir, round_idx, /*non_spoken*/ true);
}

// ============================================================================
// ===== END DUPLEX PIPELINE ==================================================
// ============================================================================

bool stream_prefill(struct omni_context * ctx_omni, std::string aud_fname, std::string img_fname, int index, int max_slice_nums, std::string text) {

    if (ctx_omni->duplex_mode && ctx_omni->async && index > 0
        && ctx_omni->system_prompt_initialized && ctx_omni->duplex != nullptr) {
        return duplex_prefill(ctx_omni, aud_fname, img_fname, index, max_slice_nums);
    }
    if (ctx_omni->duplex_mode && ctx_omni->async && index > 0) {
        LOG_ERR("stream_prefill: duplex session not initialized (stream_prefill with index=0 must run first)\n");
        return false;
    }

    if (ctx_omni->use_tts && index == 0 && ctx_omni->warmup_done.load() && !ctx_omni->duplex_mode) {
        if (ctx_omni->break_event.load()) {
            print_with_timestamp("TTS: break_event active, skipping wait for previous round\n");
            ctx_omni->speek_done = true;
            ctx_omni->break_event.store(false);
            ctx_omni->speek_cv.notify_all();
        }
        print_with_timestamp("TTS: 等待上一轮语音生成完成\n");
        std::unique_lock<std::mutex> lock(ctx_omni->speek_mtx);
        auto wait_result = ctx_omni->speek_cv.wait_for(lock, std::chrono::seconds(5), [&]{return ctx_omni->speek_done || ctx_omni->break_event.load(); });
        if (!wait_result) {
            ctx_omni->speek_done = true;
        }
        ctx_omni->speek_done = false;
        
        if (ctx_omni->tts_thread_info && !ctx_omni->duplex_mode) {
            std::lock_guard<std::mutex> tts_lock(ctx_omni->tts_thread_info->mtx);
            auto& tts_queue = ctx_omni->tts_thread_info->queue;
            while (!tts_queue.empty()) {
                LLMOut* old_out = tts_queue.front();
                tts_queue.pop();
                delete old_out;
            }
            print_with_timestamp("stream_prefill: cleared TTS queue for new turn\n");
        }
    } else if (ctx_omni->use_tts && index == 0 && !ctx_omni->duplex_mode) {
        ctx_omni->speek_done = false;
        
        if (ctx_omni->tts_thread_info) {
            std::lock_guard<std::mutex> tts_lock(ctx_omni->tts_thread_info->mtx);
            auto& tts_queue = ctx_omni->tts_thread_info->queue;
            while (!tts_queue.empty()) {
                LLMOut* old_out = tts_queue.front();
                tts_queue.pop();
                delete old_out;
            }
        }
    } else if (ctx_omni->use_tts) {
    }
    
    // ctx_omni->need_speek = false;
    const int hidden_size = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
    
    std::string voice_clone_prompt = "";
    std::string assistant_prompt = "";
    
    if (ctx_omni->media_type == 1){ // audio
        if (ctx_omni->audio_voice_clone_prompt.substr(0, 2) == "<|") {
            voice_clone_prompt = ctx_omni->audio_voice_clone_prompt;
        } else {
            voice_clone_prompt = "<|im_start|>user\n" + ctx_omni->audio_voice_clone_prompt;
        }
        if (ctx_omni->audio_assistant_prompt.substr(0, 2) == "<|") {
            assistant_prompt = ctx_omni->audio_assistant_prompt;
        } else {
            assistant_prompt = "<|im_start|>user\n" + ctx_omni->audio_assistant_prompt;
        }
    }
    else if (ctx_omni->media_type == 2){ // omni
        if (ctx_omni->omni_voice_clone_prompt.substr(0, 2) == "<|") {
            voice_clone_prompt = ctx_omni->omni_voice_clone_prompt;
        } else {
            voice_clone_prompt = "<|im_start|>user\n" + ctx_omni->omni_voice_clone_prompt;
        }
        if (ctx_omni->omni_assistant_prompt.substr(0, 2) == "<|") {
            assistant_prompt = ctx_omni->omni_assistant_prompt;
        } else {
            assistant_prompt = "<|im_start|>user\n" + ctx_omni->omni_assistant_prompt;
        }
    }
    if (index == 0 && !ctx_omni->system_prompt_initialized) {
        print_with_timestamp("stream_prefill: n_past = %d\n voice_clone_prompt = %s\n assistant_prompt = %s\n", ctx_omni->n_past, voice_clone_prompt.c_str(), assistant_prompt.c_str());
        // tc-todo
        // llama_kv_cache_clear(ctx_omni->ctx_llama);
        
        // 
        //   <|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>
        //   [ref_audio APM embedding]
        //   <|audio_end|><|im_end|>
        
        if (ctx_omni->duplex_mode && ctx_omni->fc_mode) {
            bool ok = true;
            auto feed_sym = [&](omni::fc::Sym sym) {
                if (!ok) return;
                const int32_t id = omni::fc::token_id(ctx_omni->fc_token_ids, sym);
                if (id < 0) {
                    fc_set_protocol_error(ctx_omni, "unresolved_protocol_token",
                                          std::string("unresolved protocol token: ")
                                              + omni::fc::symbol_name(sym),
                                          /*model_side=*/false);
                    LOG_ERR("O5 FC: %s\n", ctx_omni->fc_protocol_error.c_str());
                    ok = false;
                    return;
                }
                if (!fc_eval_token(ctx_omni, ctx_omni->params, id)) {
                    ok = false;
                }
            };

            feed_sym(omni::fc::Sym::ImStart);
            std::vector<int32_t> text_run;
            auto flush_text_run = [&]() -> bool {
                if (text_run.empty()) {
                    return true;
                }
                if (std::getenv("OMNI_FC_TRACE")) {
                    fprintf(stderr, "[fc-sys] flush %zu tokens (n_batch=%d)\n",
                            text_run.size(), ctx_omni->params->n_batch);
                    fflush(stderr);
                }
                std::vector<llama_token> toks(text_run.begin(), text_run.end());
                if (!eval_tokens(ctx_omni, ctx_omni->params, toks, ctx_omni->params->n_batch,
                                 &ctx_omni->n_past)) {
                    LOG_ERR("O5 FC: eval_tokens failed for %zu text tokens\n", text_run.size());
                    return false;
                }
                ctx_omni->fc_history.insert(ctx_omni->fc_history.end(),
                                           text_run.begin(), text_run.end());
                text_run.clear();
                return true;
            };
            auto append_text = [&](const std::string & text) -> bool {
                std::vector<int32_t> ids;
                std::string error;
                const omni::fc::FcTokenizeFn tokenize = [ctx_omni](const std::string & piece,
                                                                   std::vector<int32_t> & out) {
                    return fc_tokenize_ordinary(ctx_omni, piece, out);
                };
                if (!omni::fc::fc_encode_ordinary_text(ctx_omni->fc_token_ids, tokenize, text,
                                                       ids, error)) {
                    LOG_ERR("O5 FC: failed to encode ordinary text: %s\n", error.c_str());
                    return false;
                }
                text_run.insert(text_run.end(), ids.begin(), ids.end());
                if (text_run.size() >= 1024) {
                    return flush_text_run();
                }
                return true;
            };
            if (ok) {
                ok = append_text("system\n");
            }
            for (const auto & segment : ctx_omni->fc_system_segments) {
                if (!ok) break;
                if (!segment.audio) {
                    ok = append_text(segment.text);
                    continue;
                }
                ok = ok && flush_text_run();
                feed_sym(omni::fc::Sym::AudioStart);
                std::vector<uint8_t> bytes;
                std::vector<float>   pcm, embed;
                int n_audio = -1;
                if (audition_read_binary_file(segment.audio_path.c_str(), &bytes) &&
                    audition_decode_audio(bytes.data(), bytes.size(), pcm)) {
                    n_audio = audition_offline_encode_chunked(
                        ctx_omni->ctx_audio, ctx_omni->params->cpuparams.n_threads,
                        pcm.data(), pcm.size(), embed);
                }
                if (n_audio > 0) {
                    prefill_with_emb(ctx_omni, ctx_omni->params, embed.data(), n_audio,
                                     ctx_omni->params->n_batch, &ctx_omni->n_past);
                } else {
                    LOG_ERR("O5 FC: failed to encode system audio segment %s\n",
                            segment.audio_path.c_str());
                    ok = false;
                }
                feed_sym(omni::fc::Sym::AudioEnd);
            }
            ok = ok && flush_text_run();
            if (ok && !ctx_omni->fc_system_tools_block.empty()) {
                ok = append_text(ctx_omni->fc_system_tools_block) && flush_text_run();
            }
            feed_sym(omni::fc::Sym::ImEnd);

            audition_stream_reset(ctx_omni->ctx_audio);
            ctx_omni->duplex_generated_tokens.clear();
            ctx_omni->duplex_rng.seed(ctx_omni->params->sampling.seed == LLAMA_DEFAULT_SEED
                                          ? std::random_device{}() : ctx_omni->params->sampling.seed);
            ctx_omni->current_turn_ended = true;
            if (!ok) {
                LOG_ERR("O5 FC: system prefill failed\n");
                return false;
            }
            ctx_omni->ctx_prefix_len = ctx_omni->n_past;
            ctx_omni->ctx_previous_tokens.clear();
            ctx_omni->ctx_previous_text.clear();
            ctx_omni->ctx_has_previous = false;
            ctx_omni->ctx_previous_content_length = 0;
            print_with_timestamp("O5 FC: system prefill done (%zu segments, tools=%zu)\n",
                                 ctx_omni->fc_system_segments.size(),
                                 ctx_omni->fc_system_tools_block.size());
        } else if (ctx_omni->duplex_mode && ctx_omni->version == omni::OmniVersion::O5) {
            std::string suffix = assistant_prompt;
            while (!suffix.empty() && suffix.back() == '\n') suffix.pop_back();
            const std::string ref_path = !aud_fname.empty()
                ? aud_fname
                : (!ctx_omni->ref_audio_path.empty()
                    ? ctx_omni->ref_audio_path
                    : "tools/omni/assets/default_ref_audio/default_ref_audio.wav");
            if (!ctx_omni->live_system_prompt.empty()) {
                auto tokens = common_tokenize(ctx_omni->ctx_llama, ctx_omni->live_system_prompt, false, false);
                if (tokens.size() > 2048 ||
                    !eval_string(ctx_omni, ctx_omni->params, "<|im_start|>system\nStreaming Duplex Conversation! ",
                                 ctx_omni->params->n_batch, &ctx_omni->n_past, false) ||
                    !eval_tokens(ctx_omni, ctx_omni->params, tokens, ctx_omni->params->n_batch, &ctx_omni->n_past) ||
                    !eval_string(ctx_omni, ctx_omni->params, "\n<|audio_start|>", ctx_omni->params->n_batch,
                                 &ctx_omni->n_past, false)) return false;
            } else {
                eval_string(ctx_omni, ctx_omni->params, voice_clone_prompt.c_str(), ctx_omni->params->n_batch, &ctx_omni->n_past, false);
            }
            std::vector<uint8_t> ref_bytes;
            std::vector<float>   ref_pcm, ref_embed;
            int n_ref = -1;
            if (audition_read_binary_file(ref_path.c_str(), &ref_bytes) &&
                audition_decode_audio(ref_bytes.data(), ref_bytes.size(), ref_pcm)) {
                n_ref = audition_offline_encode_chunked(ctx_omni->ctx_audio, ctx_omni->params->cpuparams.n_threads,
                                                        ref_pcm.data(), ref_pcm.size(), ref_embed);
            }
            if (n_ref > 0) {
                duplex_trace_tensor(ctx_omni, "ref_audio_embed.bin", ref_embed.data(), ref_embed.size());
                duplex_trace_line(ctx_omni, "{\"event\":\"ref_audio\",\"n_past0\":" + std::to_string(ctx_omni->n_past) +
                                  ",\"n_tokens\":" + std::to_string(n_ref) + "}");
                prefill_with_emb(ctx_omni, ctx_omni->params, ref_embed.data(), n_ref,
                                 ctx_omni->params->n_batch, &ctx_omni->n_past);
            } else {
                LOG_WRN("duplex: failed to encode reference audio %s\n", ref_path.c_str());
            }
            ctx_omni->ctx_prefix_len = ctx_omni->n_past;
            ctx_omni->ctx_suffix_tokens = common_tokenize(ctx_omni->ctx_llama, suffix, false, true);
            ctx_omni->ctx_previous_tokens.clear();
            ctx_omni->ctx_previous_text.clear();
            ctx_omni->ctx_has_previous = false;
            ctx_omni->ctx_previous_content_length = 0;
            ctx_omni->o5_window.prefix_end  = ctx_omni->n_past;
            ctx_omni->o5_window.suffix_text = suffix;
            eval_string(ctx_omni, ctx_omni->params, suffix.c_str(), ctx_omni->params->n_batch, &ctx_omni->n_past, false);
            audition_stream_reset(ctx_omni->ctx_audio);
            ctx_omni->duplex_generated_tokens.clear();
            ctx_omni->duplex_unit_positions.clear();
            ctx_omni->duplex_rng.seed(ctx_omni->params->sampling.seed == LLAMA_DEFAULT_SEED
                                          ? std::random_device{}() : ctx_omni->params->sampling.seed);
            ctx_omni->current_turn_ended = true;
        } else if (ctx_omni->duplex_mode && aud_fname.length() > 0) {
            
            eval_string(ctx_omni, ctx_omni->params, voice_clone_prompt.c_str(), ctx_omni->params->n_batch, &ctx_omni->n_past, false);
            
            auto * audio_embeds = omni_audio_embed_make_with_filename(ctx_omni->ctx_audio, ctx_omni->params->cpuparams.n_threads, aud_fname);
            if (audio_embeds != nullptr && audio_embeds->n_pos > 0) {
                if (duplex_trace_on(ctx_omni)) {
                    duplex_trace_tensor(ctx_omni, "ref_audio_embed.bin", audio_embeds->embed,
                                        (size_t)audio_embeds->n_pos * llama_n_embd(llama_get_model(ctx_omni->ctx_llama)));
                    duplex_trace_line(ctx_omni, "{\"event\":\"ref_audio\",\"n_past0\":" + std::to_string(ctx_omni->n_past) +
                                      ",\"n_tokens\":" + std::to_string(audio_embeds->n_pos) + "}");
                }
                prefill_with_emb(ctx_omni, ctx_omni->params, audio_embeds->embed, audio_embeds->n_pos, 
                                ctx_omni->params->n_batch, &ctx_omni->n_past);
                omni_embed_free(audio_embeds);
            } else {
            }
            
            eval_string(ctx_omni, ctx_omni->params, assistant_prompt.c_str(), ctx_omni->params->n_batch, &ctx_omni->n_past, false);
        } else {
            const bool has_ref_audio_slot =
                voice_clone_prompt.find("<|audio_start|>") != std::string::npos &&
                assistant_prompt.find("<|audio_end|>") != std::string::npos;

            if (!has_ref_audio_slot) {
                // Python no-TTS chat template has a plain system message, with
                // no ref-audio embedding in the prompt.
                eval_string(ctx_omni, ctx_omni->params, voice_clone_prompt.c_str(),
                            ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                eval_string(ctx_omni, ctx_omni->params, assistant_prompt.c_str(),
                            ctx_omni->params->n_batch, &ctx_omni->n_past, false);
            } else {
                // <|im_start|>system\nprefix\n<|audio_start|>[ref_audio]<|audio_end|>suffix<|im_end|>\n
                std::string system_ref_audio = !aud_fname.empty()
                    ? aud_fname
                    : (!ctx_omni->ref_audio_path.empty()
                        ? ctx_omni->ref_audio_path
                        : "tools/omni/assets/default_ref_audio/default_ref_audio.wav");
                print_with_timestamp("system prompt ref_audio: %s\n", system_ref_audio.c_str());

                eval_string(ctx_omni, ctx_omni->params, voice_clone_prompt.c_str(),
                            ctx_omni->params->n_batch, &ctx_omni->n_past, false);

                auto * ref_audio_embeds = omni_audio_embed_make_with_filename(
                    ctx_omni->ctx_audio, ctx_omni->params->cpuparams.n_threads, system_ref_audio);
                if (ref_audio_embeds != nullptr && ref_audio_embeds->n_pos > 0) {
                    print_with_timestamp("system prompt ref_audio embedding: n_pos=%d\n", ref_audio_embeds->n_pos);
                    prefill_with_emb(ctx_omni, ctx_omni->params, ref_audio_embeds->embed, ref_audio_embeds->n_pos,
                                    ctx_omni->params->n_batch, &ctx_omni->n_past);
                    omni_embed_free(ref_audio_embeds);
                } else {
                    print_with_timestamp("WARNING: failed to load system prompt ref_audio: %s\n", system_ref_audio.c_str());
                }

                eval_string(ctx_omni, ctx_omni->params, assistant_prompt.c_str(),
                            ctx_omni->params->n_batch, &ctx_omni->n_past, false);
            }
        }
        
        ctx_omni->system_prompt_initialized = true;

        ctx_omni->n_keep = ctx_omni->n_past;
        print_with_timestamp("🔒 n_keep 设置为 %d (system prompt tokens)，这部分永远不会被滑动窗口删除\n", ctx_omni->n_keep);
        if (ctx_omni->duplex_mode && ctx_omni->version != omni::OmniVersion::O5) {
            eval_prefix(ctx_omni, ctx_omni->params);
        }
        
        print_with_timestamp("stream_prefill(index=0): system prompt 初始化完成，ref_audio 已在其中 prefill\n");
        duplex_trace_line(ctx_omni, "{\"event\":\"prepare\",\"n_past\":" + std::to_string(ctx_omni->n_past) + "}");
        
        sliding_window_register_system_prompt(ctx_omni);

        if (ctx_omni->duplex_mode && ctx_omni->version == omni::OmniVersion::O5) {
            O5WindowConfig wc;
            const char * mode_env = std::getenv("OMNI_O5_WINDOW_MODE");
            if (mode_env && *mode_env) {
                O5WindowMode m;
                if (omni_o5_window_mode_parse(mode_env, &m)) {
                    wc.mode = m;
                } else {
                    LOG_WRN("omni: unknown OMNI_O5_WINDOW_MODE='%s', keeping capacity\n", mode_env);
                }
            }
            auto env_int = [](const char * key, int def) {
                const char * s = std::getenv(key);
                if (!s || !*s) return def;
                const int v = std::atoi(s);
                return v;
            };
            wc.basic_window_high_tokens    = env_int("OMNI_O5_BASIC_HIGH", wc.basic_window_high_tokens);
            wc.basic_window_low_tokens     = env_int("OMNI_O5_BASIC_LOW", wc.basic_window_low_tokens);
            wc.context_max_units           = env_int("OMNI_O5_CONTEXT_MAX_UNITS", wc.context_max_units);
            wc.context_previous_max_tokens = env_int("OMNI_O5_CONTEXT_PREV_MAX", wc.context_previous_max_tokens);
            wc.text_sink                   = env_int("OMNI_O5_TEXT_SINK", wc.text_sink);
            wc.text_sliding_window         = env_int("OMNI_O5_TEXT_WINDOW", wc.text_sliding_window);
            wc.kv_surgery_batch_units      = env_int("OMNI_O5_BATCH_UNITS", wc.kv_surgery_batch_units);
            wc.context_max_tokens          = env_int("OMNI_O5_CONTEXT_MAX_TOKENS", wc.context_max_tokens);
            wc.context_low_tokens          = env_int("OMNI_O5_CONTEXT_LOW_TOKENS", wc.context_low_tokens);
            // Session-init window keys win over the process defaults above.
            const O5WindowOverrides & ov = ctx_omni->o5_window_overrides;
            if (ov.any) {
                if (ov.set_mode)                            wc.mode = ov.mode;
                if (ov.set_basic_window_high_tokens)        wc.basic_window_high_tokens = ov.basic_window_high_tokens;
                if (ov.set_basic_window_low_tokens)         wc.basic_window_low_tokens = ov.basic_window_low_tokens;
                if (ov.set_context_max_units)               wc.context_max_units = ov.context_max_units;
                if (ov.set_context_previous_max_tokens)     wc.context_previous_max_tokens = ov.context_previous_max_tokens;
                if (ov.set_text_sink)                       wc.text_sink = ov.text_sink;
                if (ov.set_text_sliding_window)             wc.text_sliding_window = ov.text_sliding_window;
                if (ov.set_kv_surgery_batch_units)          wc.kv_surgery_batch_units = ov.kv_surgery_batch_units;
                if (ov.set_context_max_tokens)              wc.context_max_tokens = ov.context_max_tokens;
                if (ov.set_context_low_tokens)              wc.context_low_tokens = ov.context_low_tokens;
            }
            omni_o5_window_configure(ctx_omni, wc);
        }

        print_with_timestamp("n_past = %d\n", ctx_omni->n_past);
        
        if (ctx_omni->async){
            print_with_timestamp("create llm & tts thread (duplex=%d)\n", (int)ctx_omni->duplex_mode);

            if (ctx_omni->duplex_mode) {
                // 🔧 [Duplex Pipeline Stage 1]
                duplex_start_threads(ctx_omni, ctx_omni->params);
            } else {
                if (!ctx_omni->llm_thread.joinable()) {
                    ctx_omni->llm_thread_running = true;
                    ctx_omni->llm_thread = std::thread(llm_thread_func, ctx_omni, ctx_omni->params);
                    print_with_timestamp("create llm thread success\n");
                }
            }

            if (ctx_omni->use_tts && !ctx_omni->tts_thread.joinable()) {
                ctx_omni->tts_thread_running = true;
                if (ctx_omni->duplex_mode) {
                    ctx_omni->tts_thread = std::thread(ctx_omni->version == omni::OmniVersion::O5
                                                           ? tts_thread_func_duplex_o5 : tts_thread_func_duplex,
                                                       ctx_omni, ctx_omni->params);
                    print_with_timestamp("create tts thread (duplex mode) success\n");
                } else {
                    ctx_omni->tts_thread = std::thread(tts_thread_func, ctx_omni, ctx_omni->params);
                    print_with_timestamp("create tts thread (simplex mode) success\n");
                }
            }

            // Start T2W thread if TTS is enabled and thread is not already running
            if (ctx_omni->use_tts && ctx_omni->t2w_thread_info && !ctx_omni->t2w_thread.joinable()) {
                ctx_omni->t2w_thread_running = true;
                ctx_omni->t2w_thread = std::thread(t2w_thread_func, ctx_omni, ctx_omni->params);
                print_with_timestamp("create t2w thread success\n");
            }
        }

    }
    else {
        if (!ctx_omni->async) {
            if (img_fname.length() > 0 && ctx_omni->ctx_vision == nullptr) {
                LOG_WRN("%s: image provided but ctx_vision is NULL (media_type=%d), skipping: %s\n",
                        __func__, ctx_omni->media_type, img_fname.c_str());
            }
            if (img_fname.length() > 0 && ctx_omni->ctx_vision != nullptr) {
                if (max_slice_nums >= 1) {
                    vision_set_max_slice_nums(ctx_omni->ctx_vision, max_slice_nums);
                    LOG_INF("%s: [临时] max_slice_nums=%d for this prefill\n", __func__, max_slice_nums);
                }
                std::vector<std::vector<float>> vision_chunks;
                if (!omni_image_embed_make_chunks_with_filename(ctx_omni->ctx_vision, 
                        ctx_omni->params->cpuparams.n_threads, img_fname, vision_chunks)) {
                    LOG_ERR("%s: failed to create vision embeddings for %s\n", __func__, img_fname.c_str());
                    return false;
                }
                
                int n_chunks = (int)vision_chunks.size();
                int tokens_per_chunk = (int)vision_chunks[0].size() / hidden_size;
                bool has_slices = (n_chunks > 1);
                
                std::string prefix = "<unit>";
                eval_string(ctx_omni, ctx_omni->params, prefix.c_str(), ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                
                // Overview
                eval_string(ctx_omni, ctx_omni->params, "<image>", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                prefill_with_emb(ctx_omni, ctx_omni->params, vision_chunks[0].data(), tokens_per_chunk, ctx_omni->params->n_batch, &ctx_omni->n_past);
                eval_string(ctx_omni, ctx_omni->params, "</image>", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                
                // Slices (V2.6 schema)
                if (has_slices) {
                    for (int i = 1; i < n_chunks; i++) {
                        eval_string(ctx_omni, ctx_omni->params, "<slice>", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                        const int slice_tokens = (int)vision_chunks[i].size() / hidden_size;
                        prefill_with_emb(ctx_omni, ctx_omni->params, vision_chunks[i].data(), slice_tokens, ctx_omni->params->n_batch, &ctx_omni->n_past);
                        eval_string(ctx_omni, ctx_omni->params, "</slice>", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                    }
                    eval_string(ctx_omni, ctx_omni->params, "\n", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                }
                LOG_INF("%s: prefilled %d vision chunks (%d tokens each)\n", __func__, n_chunks, tokens_per_chunk);
            }
            if (aud_fname.length() > 0) {
                print_with_timestamp("stream_prefill(index=%d): processing user audio: %s\n", index, aud_fname.c_str());
                auto * embeds = omni_audio_embed_make_with_filename(ctx_omni->ctx_audio, ctx_omni->params->cpuparams.n_threads, aud_fname);
                if (embeds != nullptr && embeds->n_pos > 0) {
                    print_with_timestamp("stream_prefill(index=%d): user audio embedding: n_pos=%d\n", index, embeds->n_pos);
                    eval_string(ctx_omni, ctx_omni->params, "<|audio_start|>", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                    prefill_with_emb(ctx_omni, ctx_omni->params, embeds->embed, embeds->n_pos, ctx_omni->params->n_batch, &ctx_omni->n_past);
                    eval_string(ctx_omni, ctx_omni->params, "<|audio_end|>", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
                    omni_embed_free(embeds);
                } else {
                    LOG_WRN("%s: audio encoding failed, skipping audio for this frame\n", __func__);
                }
            }
        }
        else {
            
            const int hidden_size = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
            omni_embeds * omni_embeds = new struct omni_embeds();
            //video
            if (img_fname.length() > 0) {
                if (ctx_omni->ctx_vision == nullptr) {
                    LOG_WRN("%s: image provided but ctx_vision is NULL (media_type=%d), skipping: %s\n",
                            __func__, ctx_omni->media_type, img_fname.c_str());
                } else {
                    LOG_INF("%s: img_fname:%s\n", __func__, img_fname.c_str());
                    if (max_slice_nums >= 1) {
                        vision_set_max_slice_nums(ctx_omni->ctx_vision, max_slice_nums);
                        LOG_INF("%s: [临时] max_slice_nums=%d for this prefill\n", __func__, max_slice_nums);
                    }
                    if (!omni_image_embed_make_chunks_with_filename(ctx_omni->ctx_vision, 
                            ctx_omni->params->cpuparams.n_threads, img_fname, omni_embeds->vision_embed)) {
                        LOG_ERR("%s: failed to create vision embeddings for %s\n", __func__, img_fname.c_str());
                        delete omni_embeds;
                        return false;
                    }
                    LOG_INF("%s: vision_embed has %d chunks\n", __func__, (int)omni_embeds->vision_embed.size());
                }
            }
            //audio
            if (aud_fname.length() > 0) {
                LOG_INF("%s: aud_fname:%s\n", __func__, aud_fname.c_str());
                auto * audio_embeds = omni_audio_embed_make_with_filename(ctx_omni->ctx_audio, ctx_omni->params->cpuparams.n_threads, aud_fname);
                if (audio_embeds != nullptr && audio_embeds->n_pos > 0) {
                    //save to buffer
                    LOG_INF("%s: audio_embeds->n_pos: %d ,hidden_size: %d\n", __func__, audio_embeds->n_pos, hidden_size);
                    omni_embeds->audio_embed.resize(audio_embeds->n_pos * hidden_size);
                    std::memcpy(omni_embeds->audio_embed.data(), audio_embeds->embed, omni_embeds->audio_embed.size() * sizeof(float));
                    omni_embed_free(audio_embeds);
                } else {
                    LOG_WRN("%s: audio encoding failed, skipping audio for this frame: %s\n", __func__, aud_fname.c_str());
                }
            }
            omni_embeds->index = index;
            if (!text.empty()) {
                omni_embeds->user_text = text;
            }
            
            std::unique_lock<std::mutex> lock(ctx_omni->llm_thread_info->mtx);
            ctx_omni->llm_thread_info->cv.wait(lock, [&] { return ctx_omni->llm_thread_info->queue.size() < ctx_omni->llm_thread_info->MAX_QUEUE_SIZE; });
            ctx_omni->llm_thread_info->queue.push(omni_embeds);

            //notify the llm
            lock.unlock();
            ctx_omni->llm_thread_info->cv.notify_all();
        }
    }
    print_with_timestamp("\n\nc++ finish stream_prefill(index=%d). n_past=%d, n_keep=%d, n_ctx=%d\n\n",
                         index, ctx_omni->n_past, ctx_omni->n_keep, ctx_omni->params->n_ctx);
    return true;
}

bool stream_decode(struct omni_context * ctx_omni, std::string debug_dir, int round_idx) {
    if (ctx_omni->duplex_mode && ctx_omni->async
        && ctx_omni->system_prompt_initialized && ctx_omni->duplex != nullptr) {
        return duplex_decode(ctx_omni, debug_dir, round_idx);
    }
    if (ctx_omni->duplex_mode && ctx_omni->async) {
        // Not initialized (system_prompt_initialized == false or duplex == nullptr):
        // the prefill/decode handshake has no LLM thread behind it, so wait
        // forever. Fail fast and close the text stream instead of hanging.
        LOG_ERR("stream_decode: duplex session not initialized (stream_prefill with index=0 must run first)\n");
        {
            std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
            ctx_omni->text_done_flag = true;
            ctx_omni->text_streaming = false;
        }
        ctx_omni->text_cv.notify_all();
        return false;
    }

    // move_old_output_to_archive();
    
    // 
    if (round_idx >= 0 && !ctx_omni->duplex_mode) {
        if (ctx_omni->simplex_round_idx != round_idx) {
            print_with_timestamp("📍 [轮次同步] 调用方指定 round_idx=%d，当前 simplex_round_idx=%d，强制同步\n",
                                round_idx, ctx_omni->simplex_round_idx.load());
            ctx_omni->simplex_round_idx = round_idx;
            ctx_omni->wav_turn_base = round_idx * 1000;
        }
    }
    
    
    // Record start time (t=0) for WAV file naming
    ctx_omni->stream_decode_start_time = std::chrono::high_resolution_clock::now();
    
    print_with_timestamp("📍 stream_decode 开始: n_past=%d, n_keep=%d, n_ctx=%d, duplex_mode=%d\n",
                         ctx_omni->n_past, ctx_omni->n_keep, ctx_omni->params->n_ctx, ctx_omni->duplex_mode);

    int decode_start_cache_len = -1;

    
    if (!ctx_omni->duplex_mode) ctx_omni->llm_generation_done.store(false);
    ctx_omni->ended_with_listen = false;
    
    if (ctx_omni->duplex_mode && ctx_omni->break_event.load()) {
        ctx_omni->break_event.store(false);
        print_with_timestamp("📍 stream_decode: reset break_event from true to false\n");
    }
    
    {
        std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
        ctx_omni->text_queue.clear();
        ctx_omni->text_done_flag = false;
        ctx_omni->text_streaming = true;
    }
    
    if (ctx_omni->async){
        if (!ctx_omni->tts_thread.joinable() && ctx_omni->use_tts) {
            ctx_omni->tts_thread_running = true;
            if (ctx_omni->duplex_mode) {
                ctx_omni->tts_thread = std::thread(ctx_omni->version == omni::OmniVersion::O5
                                                       ? tts_thread_func_duplex_o5 : tts_thread_func_duplex,
                                                   ctx_omni, ctx_omni->params);
                print_with_timestamp("stream_decode: create tts thread (duplex mode)\n");
            } else {
                ctx_omni->tts_thread = std::thread(tts_thread_func, ctx_omni, ctx_omni->params);
                print_with_timestamp("stream_decode: create tts thread (simplex mode)\n");
            }
        }
        if (!ctx_omni->t2w_thread.joinable() && ctx_omni->use_tts && ctx_omni->t2w_thread_info) {
            ctx_omni->t2w_thread_running = true;
            ctx_omni->t2w_thread = std::thread(t2w_thread_func, ctx_omni, ctx_omni->params);
            print_with_timestamp("stream_decode: create t2w thread\n");
        }
        
        // 持锁登记请求号并置 need_speek，再等 llm 线程把 done 推到这个请求号，
        // 确保本轮排队的 prefill 全部排空后才在同一个 llama_context 上解码。
        // llm 线程只由 async prefill 启动；同步 prefill（llama-omni-cli 等先用
        // async=false 喂完输入再切回 async 调 decode）时没有线程，也没有排队的
        // prefill，不需要等。
        if (ctx_omni->llm_thread.joinable()) {
            uint64_t my_prefill_epoch;
            {
                std::unique_lock<std::mutex> lock(ctx_omni->llm_thread_info->mtx);
                my_prefill_epoch = ++ctx_omni->prefill_epoch_request;
                ctx_omni->need_speek = true;
            }
            ctx_omni->llm_thread_info->cv.notify_all();
            print_with_timestamp("wait prefill done\n");
            {
                std::unique_lock<std::mutex> lock(ctx_omni->llm_thread_info->mtx);
                ctx_omni->decode_cv.wait(lock, [&]{ return ctx_omni->prefill_epoch_done >= my_prefill_epoch; });
            }
        }
    }

    decode_start_cache_len = ctx_omni->n_past;

    if (ctx_omni->use_tts) {
        ctx_omni->speek_done = false;
    }
    
    // 
    // Python default_tts_chat_template:
    //   {% if add_generation_prompt %}{{ '<|im_start|>assistant\n' + think_str + '<|tts_bos|>' }}{% endif %}
    // 
    // 
    //
    
    if (ctx_omni->duplex_mode) {
        print_with_timestamp("stream_decode: 双工模式，跳过 assistant prompt\n");

        const bool forced_by_caller = ctx_omni->force_listen_next.exchange(false);
        if (forced_by_caller || ctx_omni->force_listen_used < ctx_omni->force_listen_count) {
            if (ctx_omni->force_listen_used < ctx_omni->force_listen_count) {
                ctx_omni->force_listen_used++;
            }
            {
                std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
                if (ctx_omni->special_token_listen >= 0) {
                    common_sampler_accept(ctx_omni->ctx_sampler, ctx_omni->special_token_listen, true);
                    std::vector<llama_token> tokens = {ctx_omni->special_token_listen};
                    eval_tokens(ctx_omni, ctx_omni->params, tokens,
                                ctx_omni->params->n_batch, &ctx_omni->n_past);
                }
                if (ctx_omni->special_token_unit_end >= 0) {
                    std::vector<llama_token> tokens = {ctx_omni->special_token_unit_end};
                    eval_tokens(ctx_omni, ctx_omni->params, tokens,
                                ctx_omni->params->n_batch, &ctx_omni->n_past);
                }
            }
            ctx_omni->slide_last_was_listen = true;
            ctx_omni->ended_with_listen = true;
            ctx_omni->current_turn_ended = false;
            if (ctx_omni->use_tts) {
                ctx_omni->speek_done = true;
            }
            print_with_timestamp("LLM Duplex: force_listen %d/%d, skip generation and emit __IS_LISTEN__\n",
                                 ctx_omni->force_listen_used, ctx_omni->force_listen_count);
            if (ctx_omni->async) {
                std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                ctx_omni->text_queue.push_back("__IS_LISTEN__");
                ctx_omni->text_done_flag = true;
                ctx_omni->text_streaming = false;
                ctx_omni->text_cv.notify_all();
            }
            return true;
        }
    } else if (ctx_omni->use_tts) {
        std::string prompt = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>";
        print_with_timestamp("📍 [单工TTS] 添加 assistant prompt: \"%s\", n_past=%d\n", 
                            prompt.c_str(), ctx_omni->n_past);
        {
            eval_string(ctx_omni, ctx_omni->params, prompt.c_str(), ctx_omni->params->n_batch, &ctx_omni->n_past, false);
        }
        print_with_timestamp("📍 [单工TTS] assistant prompt 完成, n_past=%d\n", ctx_omni->n_past);
    } else {
        std::string prompt = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        {
            eval_string(ctx_omni, ctx_omni->params, prompt.c_str(), ctx_omni->params->n_batch, &ctx_omni->n_past, false);
        }
    }
    LOG_INF("<user>%s\n", ctx_omni->params->prompt.c_str());
    LOG_INF("<assistant>");
    const int max_tgt_len = ctx_omni->params->n_predict < 0 ? ctx_omni->params->n_ctx : ctx_omni->params->n_predict;
    print_with_timestamp("LLM decode: max_tgt_len = %d, n_predict = %d, n_ctx = %d\n", 
                         max_tgt_len, ctx_omni->params->n_predict, ctx_omni->params->n_ctx);
    int step_size = 10;
    std::string response = "";
    
    // tts streaming memory
    std::string tts_txt = "";
    int chunk_idx = 0;
    std::vector<llama_token> audio_input_ids;
    // TODO write to specific buffers
    std::vector<float> tts_output;
    tts_output.resize(1/* batch_size */ * (ctx_omni->params->n_ctx /* seq_len */ * 2) * 256);
    bool llm_finish = false;
    bool llm_first_token_logged = false;
    
    bool local_is_end_of_turn = false;
    int current_chunk_tokens = 0;
    for (int il = 0; il < max_tgt_len; ) {
        if (ctx_omni->break_event.load() || ctx_omni->session_stop_event.load()) {
            llm_finish = true;
            break;
        }
        fflush(stdout);
        response = "";
        fflush(stdout);
        
        fflush(stdout);
        
        int jl = 0;
        int total_tokens_generated = 0;
        std::vector<llama_token> chunk_token_ids;
        std::vector<float> chunk_hidden_states;
        int llm_n_embd = llama_n_embd(llama_get_model(ctx_omni->ctx_llama));
        
        local_is_end_of_turn = false;
        
        int max_chunk_tokens = ctx_omni->duplex_mode
                ? std::max(1, ctx_omni->max_new_speak_tokens_per_chunk - 1) : 0;
        bool chunk_limit_reached = (max_chunk_tokens > 0 && current_chunk_tokens >= max_chunk_tokens);
        {
            fflush(stdout);
            while (jl < step_size && !llm_finish && !ctx_omni->break_event.load() &&
                   !ctx_omni->session_stop_event.load() && !chunk_limit_reached) {
                // streaming llm
                std::string tmp;
                float * hidden_states = nullptr;

                llama_token sampled_token = 0;
                {
                    std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
                    tmp = llama_loop_with_hidden_and_token(ctx_omni, ctx_omni->params, ctx_omni->ctx_sampler, ctx_omni->n_past, hidden_states, sampled_token);
                }
                
                total_tokens_generated++;
                
                if (hidden_states != nullptr) {
                    if (is_valid_tts_token(ctx_omni, sampled_token)) {
                        chunk_token_ids.push_back(sampled_token);
                        chunk_hidden_states.insert(chunk_hidden_states.end(), hidden_states, hidden_states + llm_n_embd);
                        jl++;
                        
                        
                        current_chunk_tokens++;
                        
                        if (max_chunk_tokens > 0 && current_chunk_tokens >= max_chunk_tokens) {
                            chunk_limit_reached = true;
                        }
                    } else {
                    }
                }

                // eval_tokens_with_hidden 每个 token 都 malloc 一份 n_embd 的 hidden state，
                // 拷进 chunk_hidden_states 之后要释放
                free(hidden_states);
                hidden_states = nullptr;
                if (!llm_first_token_logged) {
                    llm_first_token_logged = true;
                }
                
                OmniTokenType token_type = get_token_type(ctx_omni, sampled_token);
                if (token_type != OmniTokenType::NORMAL) {
                }

                if (ctx_omni->duplex_mode) {
                    if (token_type == OmniTokenType::TURN_EOS || 
                        token_type == OmniTokenType::TTS_EOS ||
                        token_type == OmniTokenType::EOS) {
                        local_is_end_of_turn = true;
                        ctx_omni->current_turn_ended = true;
                        print_with_timestamp("LLM Duplex: turn_eos detected (type=%d), "
                                            "set is_end_of_turn=true (not breaking, wait for chunk_eos)\n",
                                            (int)token_type);
                    } else if (token_type == OmniTokenType::LISTEN) {
                        if (!ctx_omni->slide_last_was_listen.load()) {
                            local_is_end_of_turn = true;
                            print_with_timestamp("LLM Duplex: LISTEN detected after SPEAK, set is_end_of_turn=true to flush TTS buffer\n");
                        } else {
                            print_with_timestamp("LLM Duplex: LISTEN during listen state, skip flush\n");
                        }
                    }
                }
                
                if (is_end_token(ctx_omni, sampled_token)){
                    llm_finish = true;
                    
                    if (!ctx_omni->duplex_mode) ctx_omni->llm_generation_done.store(true);
                    print_with_timestamp("LLM: detected end token, set llm_generation_done=true\n");
                    
                    if (token_type == OmniTokenType::TURN_EOS || 
                        token_type == OmniTokenType::TTS_EOS ||
                        token_type == OmniTokenType::EOS) {
                        ctx_omni->current_turn_ended = true;
                    } else if (token_type == OmniTokenType::LISTEN) {
                    }
                    
                    if (token_type == OmniTokenType::LISTEN && ctx_omni->duplex_mode) {
                        ctx_omni->ended_with_listen = true;
                        ctx_omni->slide_last_was_listen = true;
                        
                        if (ctx_omni->async) {
                            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
                            ctx_omni->text_queue.push_back("__IS_LISTEN__");
                            ctx_omni->text_cv.notify_all();
                        }
                    } else if (ctx_omni->duplex_mode) {
                        ctx_omni->slide_last_was_listen = false;
                    }
                    
                    // Don't add end tokens to response
                    break;
                }

                // Copy tmp to a local string immediately to avoid issues with static string
                std::string tmp_str(tmp);
                response += tmp_str;
                fflush(stdout);
            }
            fflush(stdout);
            fflush(stdout);
        }
        fflush(stdout);
        
        if (chunk_limit_reached) {
            
            // Python: self.decoder.feed(self.decoder.embed_token(self.chunk_eos_token_id))
            if (ctx_omni->special_token_chunk_eos >= 0) {
                std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
                // Feed chunk_eos token to model (update KV cache)
                std::vector<llama_token> chunk_eos_tokens = {ctx_omni->special_token_chunk_eos};
                eval_tokens(ctx_omni, ctx_omni->params, chunk_eos_tokens, 
                           ctx_omni->params->n_batch, &ctx_omni->n_past);
            }
            llm_finish = true;
            current_chunk_tokens = 0;
        }
        
        // add </unit> token after each chunk
        if (ctx_omni->duplex_mode && ctx_omni->special_token_unit_end >= 0) {
            std::lock_guard<std::mutex> llama_lock(ctx_omni->llama_mtx);
            // Feed </unit> token to model (update KV cache)
            std::vector<llama_token> unit_end_tokens = {ctx_omni->special_token_unit_end};
            eval_tokens(ctx_omni, ctx_omni->params, unit_end_tokens, 
                       ctx_omni->params->n_batch, &ctx_omni->n_past);
        }
        fflush(stdout);
        if (!response.empty()) {
            fflush(stdout);
        } else {
            fflush(stdout);
        }
        fflush(stdout);
        if (il == 0){
        }
        il += total_tokens_generated;
        
        {
            static const std::vector<std::string> end_token_strings = {
                "<|tts_eos|>",
                "</s>",
                "<|listen|>",
                "<|turn_eos|>",
                "<|chunk_eos|>",
                "<|chunk_tts_eos|>"
            };
            
            for (const auto& delimiter : end_token_strings) {
                size_t end = response.find(delimiter);
                if (end != std::string::npos) {
                    response = response.substr(0, end);
                }
            }
            
            static const std::vector<std::string> inline_token_strings = {
                "<|speak|>",
                "<think>",
                "</think>",
            };
            for (const auto & token : inline_token_strings) {
                size_t pos = response.find(token);
                while (pos != std::string::npos) {
                    response.erase(pos, token.length());
                    pos = response.find(token);
                }
            }
        }
        fflush(stdout);
        // push text fragment to text_queue (both sync and async modes)
        if (!response.empty()) {
            std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
            ctx_omni->text_queue.push_back(response);
            ctx_omni->text_cv.notify_all();
        }
        if (ctx_omni->async){
            fflush(stdout);
            
            if (ctx_omni->use_tts && ctx_omni->tts_thread_info && (!response.empty() || llm_finish)) {
                // LLM chunk timing
                auto llm_chunk_time = std::chrono::high_resolution_clock::now();
                auto llm_elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    llm_chunk_time - ctx_omni->stream_decode_start_time).count();
                fflush(stdout);
                auto llm_out = std::make_unique<LLMOut>();
                llm_out->text = response;

                llm_out->llm_finish = llm_finish;
                llm_out->debug_dir = debug_dir;
                llm_out->token_ids = chunk_token_ids;
                llm_out->hidden_states = chunk_hidden_states;
                llm_out->n_embd = llm_n_embd;
                llm_out->is_end_of_turn = local_is_end_of_turn;
                
                {
                    std::string token_ids_str = "";
                    for (size_t i = 0; i < chunk_token_ids.size() && i < 20; i++) {
                        token_ids_str += std::to_string(chunk_token_ids[i]);
                        if (i < chunk_token_ids.size() - 1 && i < 19) token_ids_str += " ";
                    }
                    if (chunk_token_ids.size() > 20) token_ids_str += "...";
                    
                    print_with_timestamp("LLM->TTS: text='%s', n_tokens=%zu, hidden_size=%zu, n_embd=%d, token_ids=[%s]\n",
                                        response.c_str(),
                                        chunk_token_ids.size(),
                                        chunk_hidden_states.size(),
                                        llm_n_embd,
                                        token_ids_str.c_str());
                }
                
                if (!enqueue_tts(ctx_omni, std::move(llm_out))) {
                    break;
                }
            }
            fflush(stdout);
        }else{
            fflush(stdout);
        }
        fflush(stdout);
        if (llm_finish) break;
    }
    fflush(stdout);
    // mark text done
    {
        std::lock_guard<std::mutex> tl(ctx_omni->text_mtx);
        if (!ctx_omni->duplex_mode || !ctx_omni->ended_with_listen) {
            ctx_omni->text_queue.push_back("__END_OF_TURN__");
        }

        ctx_omni->text_done_flag = true;
        ctx_omni->text_cv.notify_all();
        ctx_omni->text_streaming = false;
    }
    // Safety checks before cleanup
    if (ctx_omni == nullptr) {
        LOG_ERR("stream_decode: ctx_omni is nullptr in cleanup!");
        return false;
    }
    if (ctx_omni->ctx_llama == nullptr) {
        LOG_ERR("stream_decode: ctx_omni->ctx_llama is nullptr in cleanup!");
        return false;
    }
    if (ctx_omni->params == nullptr) {
        LOG_ERR("stream_decode: ctx_omni->params is nullptr in cleanup!");
        return false;
    }
    
    if (!ctx_omni->duplex_mode) {
        const int reserved_space = 1024;
        const int n_ctx = ctx_omni->params->n_ctx;
        
        if (ctx_omni->n_past - omni_kv_gap(ctx_omni) > n_ctx - reserved_space) {
            print_with_timestamp("⚠️ Decode 结束滑窗检查: fill=%d > n_ctx-reserved=%d，需要滑窗\n",
                                 ctx_omni->n_past - omni_kv_gap(ctx_omni), n_ctx - reserved_space);
            
            kv_cache_slide_window(ctx_omni, ctx_omni->params, reserved_space);
        } else {
            print_with_timestamp("📍 Decode 结束: n_past=%d, 剩余空间=%d, 无需滑窗\n",
                                 ctx_omni->n_past, n_ctx - ctx_omni->n_past);
        }
        
        ctx_omni->round_start_positions.push_back(ctx_omni->n_past);
        print_with_timestamp("📍 轮次 %zu 结束，记录边界于 n_past=%d\n",
                             ctx_omni->round_start_positions.size(), ctx_omni->n_past);
        ctx_omni->current_turn_id++;
        
        eval_string(ctx_omni, ctx_omni->params, "<|im_end|>\n<|im_start|>user\n", ctx_omni->params->n_batch, &ctx_omni->n_past, false);
        print_with_timestamp("📍 为下一轮准备: eval <|im_end|>\\n<|im_start|>user\\n, n_past=%d\n", ctx_omni->n_past);
    }
    
    //
    //      "❌ CONSISTENCY ERROR! preserve=X + sum(units)=Y != cache=Z"。
    //
    //       sliding_window_drop_next_unit
    //         -> sliding_window_drop_unit
    //         -> sliding_window_drop_tokens_from_cache
    if (ctx_omni->sliding_window_config.mode != "off") {
        int decode_end_cache_len = ctx_omni->n_past;

        if (decode_start_cache_len < 0) {
            print_with_timestamp(
                "[SW] register response unit: skipped, decode_start_cache_len 未初始化"
                " (可能 prefill 没正常完成)，跳过记账\n");
        } else {
            int response_len = decode_end_cache_len - decode_start_cache_len;
            if (response_len > 0) {
                UnitEntry entry;
                entry.unit_id = ctx_omni->next_unit_id++;
                entry.length  = response_len;
                entry.type    = "response";
                entry.is_listen = ctx_omni->ended_with_listen.load();
                entry.turn_id = ctx_omni->current_turn_id;
                ctx_omni->unit_history.push_back(entry);

                print_with_timestamp(
                    "[SW] register response unit: unit_id=%d type=response len=%d "
                    "is_listen=%d turn_id=%d | cache=%d preserve=%d total_units=%zu\n",
                    entry.unit_id, entry.length, (int)entry.is_listen, entry.turn_id,
                    decode_end_cache_len, ctx_omni->system_preserve_length,
                    ctx_omni->unit_history.size());
            } else {
                print_with_timestamp(
                    "[SW] register response unit: skipped, response_len=%d "
                    "(start=%d, end=%d) — decode 没有写入新 token，无需记账\n",
                    response_len, decode_start_cache_len, decode_end_cache_len);
            }
        }
    }

    if (ctx_omni->duplex_mode) {
        if (ctx_omni->ended_with_listen) {
            ctx_omni->round_start_positions.push_back(ctx_omni->n_past);
            print_with_timestamp("📍 round boundary at n_past=%d, total rounds=%zu\n",
                                 ctx_omni->n_past, ctx_omni->round_start_positions.size());
            ctx_omni->current_turn_id++;
        }
    } else {
        // clean_kvcache(ctx_omni);
        // eval_prefix(ctx_omni, ctx_omni->params);
    }

    return true;
}

// O5 FC: second decode segment of a Unit. The spoken segment (stream_decode)
// already consumed the unit's prefill packet and opened <ai_non_spoken_slot>;
// this decodes no_action / think / tool_call under the non-spoken budget and
// closes </ai_non_spoken_slot></unit>.
bool stream_decode_non_spoken(struct omni_context * ctx_omni, std::string debug_dir, int round_idx) {
    (void) round_idx;
    if (!ctx_omni || !ctx_omni->fc_mode) {
        LOG_ERR("stream_decode_non_spoken: FC mode is not enabled\n");
        return false;
    }
    if (ctx_omni->duplex_mode && ctx_omni->async
        && ctx_omni->system_prompt_initialized && ctx_omni->duplex != nullptr) {
        return duplex_submit_non_spoken_decode(ctx_omni, debug_dir, round_idx);
    }
    // Synchronous fallback (not used by the duplex server, kept for tests).
    std::lock_guard<std::mutex> lock(ctx_omni->llama_mtx);
    return duplex_decode_non_spoken_o5(ctx_omni, ctx_omni->params, debug_dir);
}

// ============================================================================
// ===== DUPLEX SESSION (high-level) ==========================================
// ----------------------------------------------------------------------------
//
// ============================================================================

struct OmniDuplexPendingFrame {
    OmniDuplexFrame frame;
    int64_t frame_id;
    std::chrono::high_resolution_clock::time_point t_push;
};

struct OmniDuplexInflightFrame {
    int64_t frame_id;
    int64_t user_seq;
    std::chrono::high_resolution_clock::time_point t_push;
    std::chrono::high_resolution_clock::time_point t_prefilled;
    bool prefill_failed;
};

struct DuplexSession {
    std::atomic<bool> running{false};
    std::string debug_dir;

    // pending: push_frame -> prefill_worker
    std::queue<OmniDuplexPendingFrame> pending_frames;
    std::mutex pending_mtx;
    std::condition_variable pending_cv;
    static constexpr size_t PENDING_MAX = 64;

    // decode_pending: prefill_worker -> decode_worker
    std::queue<OmniDuplexInflightFrame> decode_pending;
    std::mutex decode_mtx;
    std::condition_variable decode_cv;

    // done: decode_worker -> wait_next_frame
    std::queue<OmniDuplexFrameResult> done_results;
    std::mutex done_mtx;
    std::condition_variable done_cv;

    std::atomic<int64_t> frame_id_counter{0};

    std::thread prefill_worker;
    std::thread decode_worker;
};

static void duplex_session_prefill_worker_func(omni_context * ctx_omni) {
    DuplexSession * sess = ctx_omni->duplex_session;
    while (true) {
        OmniDuplexPendingFrame pf;
        {
            std::unique_lock<std::mutex> lk(sess->pending_mtx);
            sess->pending_cv.wait(lk, [&]{
                return !sess->pending_frames.empty() || !sess->running.load();
            });
            if (!sess->running.load()) break;
            pf = std::move(sess->pending_frames.front());
            sess->pending_frames.pop();
        }
        sess->pending_cv.notify_all();

        bool ok = duplex_prefill(ctx_omni, pf.frame.aud_fname, pf.frame.img_fname,
                                 (int)pf.frame_id, pf.frame.max_slice_nums, pf.frame.pcm,
                                 pf.frame.image_bytes, pf.frame.decoded_image);
        if (!sess->running.load()) {
            break;
        }

        OmniDuplexInflightFrame inf;
        inf.frame_id       = pf.frame_id;
        inf.user_seq       = pf.frame.user_seq;
        inf.t_push         = pf.t_push;
        inf.t_prefilled    = std::chrono::high_resolution_clock::now();
        inf.prefill_failed = !ok;
        {
            std::unique_lock<std::mutex> lk(sess->decode_mtx);
            sess->decode_pending.push(std::move(inf));
        }
        sess->decode_cv.notify_all();
    }
}

static void duplex_session_decode_worker_func(omni_context * ctx_omni) {
    DuplexSession * sess = ctx_omni->duplex_session;
    while (true) {
        OmniDuplexInflightFrame inf;
        {
            std::unique_lock<std::mutex> lk(sess->decode_mtx);
            sess->decode_cv.wait(lk, [&]{
                return !sess->decode_pending.empty() || !sess->running.load();
            });
            if (!sess->running.load()) break;
            inf = std::move(sess->decode_pending.front());
            sess->decode_pending.pop();
        }

        OmniDuplexFrameResult r;
        r.user_seq = inf.user_seq;
        r.frame_id = inf.frame_id;

        if (inf.prefill_failed) {
            r.ok = false;
        } else {
            auto t_dec_start = std::chrono::high_resolution_clock::now();
            bool ok = stream_decode(ctx_omni, sess->debug_dir, (int)inf.frame_id);
            auto t_dec_end   = std::chrono::high_resolution_clock::now();

            r.ok       = ok;
            r.is_speak = !ctx_omni->ended_with_listen.load();

            {
                std::lock_guard<std::mutex> lock(ctx_omni->text_mtx);
                while (!ctx_omni->text_queue.empty()) {
                    std::string piece = ctx_omni->text_queue.front();
                    ctx_omni->text_queue.pop_front();
                    if (piece == "__IS_LISTEN__" || piece == "__END_OF_TURN__") continue;
                    r.text += piece;
                }
            }

            r.n_past_after     = ctx_omni->n_past;
            r.ms_decode = std::chrono::duration<double, std::milli>(t_dec_end - t_dec_start).count();
            r.ms_total  = std::chrono::duration<double, std::milli>(t_dec_end - inf.t_push).count();
        }
        r.ms_prefill_submit = std::chrono::duration<double, std::milli>(inf.t_prefilled - inf.t_push).count();
        duplex_phase::log("result id=%lld seq=%lld total=%.2f submit=%.2f wait_llm=%.2f", (long long) inf.frame_id,
                          (long long) r.user_seq, r.ms_total, r.ms_prefill_submit, r.ms_decode);

        {
            std::unique_lock<std::mutex> lk(sess->done_mtx);
            sess->done_results.push(std::move(r));
        }
        sess->done_cv.notify_all();
    }
}

bool omni_duplex_session_begin(struct omni_context * ctx_omni,
                               const std::string & voice_audio,
                               const std::string & debug_dir) {
    if (!ctx_omni) {
        LOG_ERR("omni_duplex_session_begin: ctx_omni is null\n");
        return false;
    }
    if (ctx_omni->duplex_session != nullptr) {
        LOG_WRN("omni_duplex_session_begin: session already exists, refuse to begin twice\n");
        return false;
    }
    if (!ctx_omni->duplex_mode || !ctx_omni->async) {
        LOG_ERR("omni_duplex_session_begin: requires duplex_mode=true && async=true\n");
        return false;
    }

    ctx_omni->session_stop_event.store(false);
    if (!stream_prefill(ctx_omni, voice_audio, /*img*/"", /*index*/0)) {
        LOG_ERR("omni_duplex_session_begin: stream_prefill(voice_audio, idx=0) failed\n");
        return false;
    }

    // O5: warm up one decode forward (Metal kernel pipeline + LES decode window) after the
    // system prompt prefill and roll its KV entry back, so the first real unit is not cold.
    if (ctx_omni->version == omni::OmniVersion::O5 && ctx_omni->ctx_llama) {
        static const bool warmup_on = [] {
            const char * e = std::getenv("OMNI_LLM_WARMUP");
            return !(e && *e && *e == '0');
        }();
        if (warmup_on) {
            constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
            const size_t snap_size = llama_state_seq_get_size_ext(ctx_omni->ctx_llama, 0, flags);
            std::vector<uint8_t> snap;
            bool snap_ok = false;
            if (snap_size > 0 && snap_size <= (512u << 20)) {
                snap.resize(snap_size);
                snap_ok = llama_state_seq_get_data_ext(ctx_omni->ctx_llama, snap.data(), snap_size, 0, flags) == snap_size;
            }
            if (!snap_ok) {
                LOG_WRN("omni_duplex_session_begin: skipping O5 warmup because recurrent state snapshot failed (size=%zu)\n",
                        snap_size);
            } else {
                auto t0 = std::chrono::high_resolution_clock::now();
                llama_token tok = ctx_omni->special_token_listen >= 0 ? ctx_omni->special_token_listen : 0;
                int n_past_local = ctx_omni->n_past;
                const bool eval_ok = eval_id(ctx_omni, ctx_omni->params, tok, &n_past_local, true);
                llama_synchronize(ctx_omni->ctx_llama);
                llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
                const bool restored = llama_state_seq_set_data_ext(ctx_omni->ctx_llama, snap.data(), snap.size(), 0, flags) == snap.size();
                const bool rolled_back = mem && llama_memory_seq_rm(mem, 0, ctx_omni->n_past, -1) &&
                                         llama_memory_seq_pos_max(mem, 0) == ctx_omni->n_past - 1;
                if (!restored || !rolled_back) {
                    LOG_ERR("omni_duplex_session_begin: O5 warmup rollback failed (eval_ok=%d restored=%d rolled_back=%d n_past=%d)\n",
                            (int) eval_ok, (int) restored, (int) rolled_back, ctx_omni->n_past);
                    return false;
                }
                if (!eval_ok) {
                    LOG_WRN("omni_duplex_session_begin: O5 warmup eval_id failed; state rolled back\n");
                }
                double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::high_resolution_clock::now() - t0).count();
                print_with_timestamp("[prof] llm warmup ms=%.1f\n", ms);
            }
        }
    }

    if (!ctx_omni->duplex_unit_cb) {
        const std::string dbg_dir = ctx_omni->base_output_dir + "/llm_debug";
        cross_platform_mkdir_p(dbg_dir);
        if (FILE * f = fopen((dbg_dir + "/llm_text.txt").c_str(), "a")) {
            std::time_t t = std::time(nullptr);
            std::tm buf;
#ifdef _WIN32
            localtime_s(&buf, &t);
#else
            localtime_r(&t, &buf);
#endif
            fprintf(f, "===== session begin %04d-%02d-%02d %02d:%02d:%02d =====\n",
                    buf.tm_year + 1900, buf.tm_mon + 1, buf.tm_mday,
                    buf.tm_hour, buf.tm_min, buf.tm_sec);
            fclose(f);
        }
    }

    auto * sess = new DuplexSession();
    sess->running.store(true);
    sess->debug_dir = debug_dir.empty() ? std::string("./") : debug_dir;
    ctx_omni->duplex_session = sess;

    sess->prefill_worker = std::thread(duplex_session_prefill_worker_func, ctx_omni);
    sess->decode_worker  = std::thread(duplex_session_decode_worker_func,  ctx_omni);

    print_with_timestamp("omni_duplex_session_begin: session ready (workers started)\n");
    return true;
}

int64_t omni_duplex_push_frame(struct omni_context * ctx_omni,
                               const OmniDuplexFrame & frame) {
    if (!ctx_omni || !ctx_omni->duplex_session) return -1;
    DuplexSession * sess = ctx_omni->duplex_session;
    if (!sess->running.load()) return -1;

    OmniDuplexPendingFrame pf;
    pf.frame    = frame;
    pf.frame_id = sess->frame_id_counter.fetch_add(1) + 1;
    pf.t_push   = std::chrono::high_resolution_clock::now();

    {
        std::unique_lock<std::mutex> lk(sess->pending_mtx);
        sess->pending_cv.wait(lk, [&]{
            return sess->pending_frames.size() < DuplexSession::PENDING_MAX || !sess->running.load();
        });
        if (!sess->running.load()) return -1;
        sess->pending_frames.push(std::move(pf));
    }
    sess->pending_cv.notify_all();
    return pf.frame_id;
}

int64_t omni_duplex_push_pcm(struct omni_context * ctx_omni,
                             const float * samples,
                             int           n_samples,
                             int64_t       user_seq) {
    if (!samples || n_samples <= 0) return -1;
    OmniDuplexFrame frame;
    frame.user_seq = user_seq;
    frame.pcm = std::make_shared<std::vector<float>>(samples, samples + n_samples);
    return omni_duplex_push_frame(ctx_omni, frame);
}

bool omni_decode_audio_file_to_pcm(const char * path, std::vector<float> & pcm) {
    if (!path) return false;
    std::vector<uint8_t> bytes;
    if (!audition_read_binary_file(path, &bytes)) return false;
    return audition_decode_audio(bytes.data(), bytes.size(), pcm);
}

bool omni_duplex_wait_next_frame(struct omni_context * ctx_omni,
                                 OmniDuplexFrameResult * out,
                                 int timeout_ms) {
    if (!ctx_omni || !ctx_omni->duplex_session || !out) return false;
    DuplexSession * sess = ctx_omni->duplex_session;

    std::unique_lock<std::mutex> lk(sess->done_mtx);
    if (timeout_ms < 0) {
        sess->done_cv.wait(lk, [&]{
            return !sess->done_results.empty() || !sess->running.load();
        });
    } else if (timeout_ms == 0) {
        if (sess->done_results.empty()) return false;
    } else {
        bool got = sess->done_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]{
            return !sess->done_results.empty() || !sess->running.load();
        });
        if (!got) return false;
    }
    if (sess->done_results.empty()) return false;
    *out = std::move(sess->done_results.front());
    sess->done_results.pop();
    if (omni_mem_trace_on()) {
        static std::atomic<int> frame_no{0};
        const int f = frame_no.fetch_add(1, std::memory_order_relaxed);
        if (f < 40) {
            omni_mem_mark(f < 4 ? "frame(early)" : "frame(running)");
        }
    }
    return true;
}

bool omni_duplex_drain_tts_audio(struct omni_context * ctx_omni,
                                 int max_wait_ms,
                                 int idle_ms) {
    if (!ctx_omni) return false;
    if (!ctx_omni->async || !ctx_omni->use_tts) return true;

    const int tick_ms = 100;
    const int idle_ticks_required = std::max(1, idle_ms / tick_ms);
    const int max_ticks            = std::max(idle_ticks_required, max_wait_ms / tick_ms);

    int idle_ticks = 0;
    for (int i = 0; i < max_ticks; ++i) {
        if (omni_tts_queues_empty(ctx_omni)) {
            if (++idle_ticks >= idle_ticks_required) return true;
        } else {
            idle_ticks = 0;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(tick_ms));
    }
    return false;
}

static void duplex_quiesce_pipeline(omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->duplex) return;
    DuplexPipeline * dup = ctx_omni->duplex;

    // Each worker discards its own queue on stop. Wait upstream first: the
    // encoder must no longer be able to publish a packet when the LLM goes idle.
    {
        std::unique_lock<std::mutex> lock(dup->encoder_mtx);
        dup->encoder_cv.wait(lock, [&] {
            return !dup->running.load() || (!dup->encoder_busy && dup->encoder_queue.empty());
        });
    }
    {
        std::unique_lock<std::mutex> lock(dup->llm_mtx);
        dup->llm_cv.wait(lock, [&] {
            return !dup->running.load() || (!dup->llm_busy && dup->prefill_queue.empty() && !dup->pending_decode);
        });
    }
    GGML_ASSERT(!dup->running.load() || dup->in_flight_prefill.load() == 0);
    // Reset strategy_hd sequence counters so a reused context starting a new
    // session without omni_prepare_for_reuse() does not wait on dropped frames.
    {
        std::lock_guard<std::mutex> lk(ctx_omni->hd_mtx);
        ctx_omni->hd_frames_submitted = 0;
        ctx_omni->hd_units_decoded    = 0;
        ctx_omni->hd_next_slices      = 1;
    }
    ctx_omni->hd_cv.notify_all();
}

void omni_duplex_session_stop(struct omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->duplex_session) return;
    DuplexSession * sess = ctx_omni->duplex_session;

    ctx_omni->session_stop_event.store(true);
    sess->running.store(false);
    { std::lock_guard<std::mutex> lk(sess->pending_mtx); }
    sess->pending_cv.notify_all();
    { std::lock_guard<std::mutex> lk(sess->decode_mtx); }
    sess->decode_cv.notify_all();
    { std::lock_guard<std::mutex> lk(sess->done_mtx); }
    sess->done_cv.notify_all();
    duplex_wake_workers(ctx_omni);
}

void omni_duplex_session_end(struct omni_context * ctx_omni) {
    if (!ctx_omni || !ctx_omni->duplex_session) return;
    DuplexSession * sess = ctx_omni->duplex_session;

    omni_duplex_session_stop(ctx_omni);

    if (sess->prefill_worker.joinable()) sess->prefill_worker.join();
    if (sess->decode_worker.joinable())  sess->decode_worker.join();

    duplex_quiesce_pipeline(ctx_omni);

    delete sess;
    ctx_omni->duplex_session = nullptr;
    ctx_omni->session_stop_event.store(false);
    print_with_timestamp("omni_duplex_session_end: session destroyed\n");
}

bool stop_speek(struct omni_context * ctx_omni){
    ctx_omni->speek_done = true;
    if (ctx_omni->use_tts && ctx_omni->tts_thread_info) {
        std::unique_lock<std::mutex> lock(ctx_omni->tts_thread_info->mtx);
        while(!ctx_omni->tts_thread_info->queue.empty()){
            LLMOut *llm_out = ctx_omni->tts_thread_info->queue.front();
            if (llm_out) {
                delete llm_out;
                llm_out = nullptr;
            }
            ctx_omni->tts_thread_info->queue.pop();
        }
        ctx_omni->tts_thread_info->cv.notify_all();
    }
    return true;
}

bool clean_kvcache(struct omni_context * ctx_omni) {
    
    if (ctx_omni->clean_kvcache) {
        print_with_timestamp("🧹 clean_kvcache: 清理 KV cache, 删除范围=[%d, %d), n_keep=%d\n",
                             ctx_omni->n_keep, ctx_omni->n_past, ctx_omni->n_keep);
        
        llama_memory_t mem = llama_get_memory(ctx_omni->ctx_llama);
        if (mem) {
            bool rm_ok = llama_memory_seq_rm(mem, 0, ctx_omni->n_keep, ctx_omni->n_past);
            if (!rm_ok) {
                print_with_timestamp("🧹 clean_kvcache: llama_memory_seq_rm 失败\n");
            } else {
                print_with_timestamp("🧹 clean_kvcache: llama_memory_seq_rm 成功\n");
            }
        } else {
            print_with_timestamp("🧹 clean_kvcache: 无法获取 memory 对象\n");
        }
        
        int old_n_past = ctx_omni->n_past;
        ctx_omni->n_past = ctx_omni->n_keep;
        ctx_omni->kv_dropped_pos = 0; ctx_omni->kv_extra_cells.clear();  // everything after the prefix is gone, positions restart at n_keep
        print_with_timestamp("🧹 clean_kvcache: n_past 从 %d 重置到 %d\n", old_n_past, ctx_omni->n_past);
        
        sliding_window_reset(ctx_omni);
        ctx_omni->system_preserve_length = ctx_omni->n_keep;
        print_with_timestamp("🧹 clean_kvcache: 滑窗状态已重置, system_preserve_length=%d\n", ctx_omni->system_preserve_length);
    } else {
        print_with_timestamp("🧹 clean_kvcache: clean_kvcache=false, 跳过清理\n");
    }
    
    return true;
}
