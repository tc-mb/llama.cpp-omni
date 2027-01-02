#include <random>
#include "ggml.h"
#include "llama.h"
#include "tts-condition-graph.h"
#include "token2wav/t2w-config.h"
#include "omni-version.h"
#include "omni_fc.h"

#include <thread>
#include <memory>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdint>
#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
#include <dirent.h>
#else
#include <filesystem>
#endif
#include <queue>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <functional>
#include <atomic>
#include <map>

// Windows compatibility: pid_t is not defined on MSVC
#ifdef _WIN32
    typedef int pid_t;
#endif

struct vision_ctx;
struct vision_image_u8;
struct audition_ctx;
struct audition_audio_f32;
class tts_output_head;

// Forward declaration for C++ Token2Wav
namespace omni {
namespace flow {
class Token2WavSession;
struct t2w_weights;
}
}




struct DuplexPipeline;





struct DuplexSession;

// Per-frame pipeline timing breakdown (populated by encoder/llm threads, consumed by decode worker)
struct DuplexFrameTiming {
    double ms_encode_vpm = 0;   // VPM (vision) encoding time
    double ms_encode_apm = 0;   // APM (audio) encoding time
    double ms_encode_wall = 0;  // wall clock encoding time (max of VPM+APM in parallel)
    double ms_prefill_llm = 0;  // LLM prefill time (embedding injection into KV cache)
};

//
// omni ctx
//
struct omni_embed {
    float * embed;
    int n_pos;
};
struct omni_embeds{

    // vision_embed[0] = overview embed (64 tokens * hidden_size)

    std::vector<std::vector<float>> vision_embed;
    std::vector<float> audio_embed;



    std::string user_text;
    int index = 0;
    int end_flag = false;
};

struct LLMThreadInfo {
    int MAX_QUEUE_SIZE;
    std::queue<omni_embeds*> queue;
    std::mutex mtx;
    std::condition_variable cv;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;

    LLMThreadInfo(int maxQueueSize) : MAX_QUEUE_SIZE(maxQueueSize) {}
};

struct T2WOut {
    std::vector<llama_token> audio_tokens;  // Audio token IDs (25 tokens per chunk)
    bool is_final = false;  // Whether this is the final chunk (turn end)
    bool is_chunk_end = false;  // Whether this is the end of a TTS chunk (flush buffer, but not final)
    // -1 = auto; 0/1 = explicit flush; 2 = non-final streaming window, no flush.
    int flush_mode = -1;
    bool retry_start = false;
    bool abort_turn = false;  // Discard pending T2W state and reset turn (e.g. mid-turn <|listen|>)
    int round_idx = -1;  // round index from the TTS thread
    // FC: the duplex unit this audio belongs to (TTS worker's per-unit counter).
    int unit_index = -1;
    std::chrono::steady_clock::time_point enqueue_time = std::chrono::steady_clock::now();
    // FC unit TTS timings (ms), -1 = not measured (listen / non-FC)
    double tts_prep_ms = -1.0;
    double tts_ms = -1.0;
};

struct T2WThreadInfo {
    int MAX_QUEUE_SIZE;
    std::queue<T2WOut*> queue;
    std::mutex mtx;
    std::condition_variable cv;
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;
    std::atomic<bool> processing{false};

    T2WThreadInfo(int maxQueueSize) : MAX_QUEUE_SIZE(maxQueueSize) {}
};

// Projector Semantic: 2-layer MLP (LLM hidden states -> TTS embedding)
// forward(x): relu(linear1(x)) -> linear2


struct SlidingWindowConfig {


    std::string mode = "off";
    

    int high_water_tokens = 4000;
    int low_water_tokens = 3500;
    

    float rope_theta = 10000.0f;   // RoPE base frequency

    // context / kv_surgery mode (Python DuplexWindowConfig uses 24).
    // 36-frame duplex registers 36 units, so 40 keeps that run from dropping.
    int context_max_units = 40;
    int context_previous_max_tokens = 500;
    std::string context_previous_marker = "\n\nprevious: ";

    // kv_surgery previous-block sink + recent window (Python text_sink / text_sliding_window)
    int text_sink = 512;
    int text_sliding_window = 512;
};

enum class O5WindowMode { CAPACITY, OFF, BASIC, CONTEXT, KV_SURGERY };

struct O5WindowConfig {
    O5WindowMode mode = O5WindowMode::CAPACITY;
    int basic_window_high_tokens    = 8000;
    int basic_window_low_tokens     = 6000;
    int context_max_units           = 24;
    int context_previous_max_tokens = 500;
    int text_sink                   = 512;
    int text_sliding_window         = 512;
    int kv_surgery_batch_units      = 1;
    // Token-threshold trigger for kv_surgery:
    // slide when live KV cells exceed context_max_tokens, drop units down to
    // context_low_tokens. When context_max_tokens == 0 the unit-count trigger
    // (context_max_units + kv_surgery_batch_units) is used instead.
    int context_max_tokens          = 0;
    int context_low_tokens          = 0;
};

// Per-session O5 window keys passed via session.init, layered over the
// process defaults (OMNI_O5_* environment variables) when the window is
// configured for the session's first prefill.
struct O5WindowOverrides {
    bool any = false;
    bool set_mode = false;                 O5WindowMode mode = O5WindowMode::CAPACITY;
    bool set_basic_window_high_tokens = false;    int basic_window_high_tokens = 0;
    bool set_basic_window_low_tokens = false;     int basic_window_low_tokens = 0;
    bool set_context_max_units = false;           int context_max_units = 0;
    bool set_context_previous_max_tokens = false; int context_previous_max_tokens = 0;
    bool set_text_sink = false;                   int text_sink = 0;
    bool set_text_sliding_window = false;         int text_sliding_window = 0;
    bool set_kv_surgery_batch_units = false;      int kv_surgery_batch_units = 0;
    bool set_context_max_tokens = false;          int context_max_tokens = 0;
    bool set_context_low_tokens = false;          int context_low_tokens = 0;
};

struct O5WindowUnit {
    int p0 = 0, p1 = 0;
    int cells = 0;
    int gen_p0 = -1;
    int gen_p1 = -1;
    bool is_listen = false;
    std::vector<llama_token> gen_tokens;
};

struct O5WindowState {
    O5WindowConfig cfg;
    std::vector<O5WindowUnit> units;
    int next_p0 = -1;
    int gen_p0 = -1;
    int gen_p1 = -1;
    std::vector<llama_token> gen_tokens;
    int prefix_end = -1;
    std::string suffix_text;
    int suffix_len = 0;
    int prev_len = 0;
    std::vector<llama_token> prev_tokens;
    bool has_previous = false;
    int events = 0;
    int dropped_units = 0;
};

// One image group in the duplex canvas stream (Python CanvasImageSpec).
struct OmniCanvasImageSpec {
    int thumb_tokens = 0;
    int thumb_h      = 0;
    int thumb_w      = 0;
    int rows         = 0;
    int cols         = 0;
    int slice_tokens = 0;
    int slice_h      = 0;
    int slice_w      = 0;
    int row_sep_len  = 1;
    bool valid       = false;

    int num_slices() const { return rows * cols; }
    int num_tokens() const {
        int n = 1 + thumb_tokens + 1;
        if (num_slices() > 0) {
            n += num_slices() * (1 + slice_tokens + 1);
            n += (rows - 1) * row_sep_len;
        }
        return n;
    }
};

// Per-feed T/H/W track for kv_surgery (Python _CanvasFeed).
// length() is token count; image feeds must not be mid-cut.
struct OmniCanvasFeed {
    std::vector<llama_pos> t;
    std::vector<llama_pos> h;
    std::vector<llama_pos> w;
    OmniCanvasImageSpec    spec;

    int  length()   const { return (int) t.size(); }
    bool is_image() const { return spec.valid; }
};


struct UnitEntry {
    int unit_id = -1;              // Unit ID
    int length = 0;
    std::string type;
    std::vector<llama_token> generated_tokens;
    std::string generated_text;    // visible text of those tokens (previous block of the context window)
    bool is_listen = false;
    // kv_surgery: tokens after mark_generation_end (chunk terminator / </ai_spoken_slot> / </unit>).
    // -1 = unmarked → plain drop rather than guessing a tail width (Python gen_tail_length).
    int gen_tail_length = -1;





    int turn_id = 0;
};

struct projector_hparams {
    int32_t in_dim  = 4096;
    int32_t out_dim = 768;
};

struct projector_layer {
    struct ggml_tensor * linear1_weight = nullptr;  // [in_dim, out_dim]
    struct ggml_tensor * linear1_bias   = nullptr;  // [out_dim]
    struct ggml_tensor * linear2_weight = nullptr;  // [out_dim, out_dim]
    struct ggml_tensor * linear2_bias   = nullptr;  // [out_dim]
};

// Projector weight owner: tensors (in ctx_w), weight ctx/buffer and the backend
// the weight buffer lives on. Loaded and allocated once; execution models borrow
// these tensors.
struct projector_weights {
    projector_hparams hparams;
    projector_layer layer;

    struct ggml_context * ctx_w = nullptr;
    ggml_backend_buffer_t buf_w = nullptr;
    ggml_backend_t backend = nullptr;
    bool initialized = false;
};

// Per-session projector execution: own backend and cached forward graphs; the
// weight tensors are borrowed from projector_weights.
struct projector_model {
    const projector_weights * w = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_type_t buf_type = nullptr;
    bool initialized = false;

    // forward graph and its buffer for each input length, built on first use
    struct graph {
        struct ggml_context * ctx    = nullptr;
        struct ggml_cgraph *  gf     = nullptr;
        struct ggml_tensor *  input  = nullptr;
        struct ggml_tensor *  output = nullptr;
        ggml_backend_buffer_t buf    = nullptr;
    };
    std::map<int, graph> graphs;
};

// TTS weight owner: the TTS llama model, the arrays extracted from its GGUF
// (emb_code, emb_text, projector_semantic, head_code), the projector weights and
// the condition-graph emb_text device copy. Loaded once and borrowed per session.
struct tts_weights {
    std::shared_ptr<llama_model> model;
    std::string path;
    int gpu_layers = -1;

    // GGUF extra arrays (host float arrays), loaded by load_tts_weights_from_gguf.
    // emb_code: (num_audio_tokens=6562, hidden_size=768)
    float * emb_code_weight = nullptr;
    int emb_code_vocab_size = 0;
    int emb_code_hidden_size = 0;
    bool emb_code_stored_as_transposed = false;

    // Native text embedding rows; the shared owner keeps their storage alive.
    std::shared_ptr<const ggml_tensor> emb_text_weight;

    // projector_semantic: two-layer MLP (4096 -> 768 -> 768), legacy float fallback.
    float * projector_semantic_linear1_weight = nullptr;
    float * projector_semantic_linear1_bias = nullptr;
    float * projector_semantic_linear2_weight = nullptr;
    float * projector_semantic_linear2_bias = nullptr;
    int projector_semantic_input_dim = 0;
    int projector_semantic_output_dim = 0;

    // head_code: Linear layer (hidden_size=768 -> num_audio_tokens=6562)
    tts_output_head * head_code_weight = nullptr;
    int head_code_hidden_size = 0;
    int head_code_num_audio_tokens = 0;

    // Projector GGUF weights (optional; fallback is legacy projector_semantic).
    struct projector_weights proj;

    // Device copy of emb_text for the condition graph (shared across sessions).
    struct tts_condition_weights cond;

    ~tts_weights();
};

// ============================================================================
// Audio output callback type
// Called by T2W threads when a chunk of audio is generated.
// samples: float32 PCM, caller retains ownership (copy if you need to keep it)
// n_samples: number of float32 values
// sample_rate: sample rate of the audio (e.g. 24000 for Python T2W)
// is_final: true if this is the last chunk of the current generation
// ============================================================================
using audio_output_cb_t = std::function<void(const float * samples, int n_samples, int sample_rate, bool is_final)>;
// FC: called by the T2W thread after each unit (including listen units); -1 = not measured
using unit_timing_cb_t = std::function<void(int unit_index, double tts_prep_ms, double tts_ms, double token2wav_ms)>;

// Resolve a component GGUF inside `dir` (canonical name first, then any *.gguf).
inline std::string omni_resolve_model_file(const std::string & dir, const std::string & canonical_name, bool want_projector) {
    const std::string canonical = dir + "/" + canonical_name;
    if (FILE * f = fopen(canonical.c_str(), "rb")) {
        fclose(f);
        return canonical;
    }
#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
    std::string best;
    if (DIR * d = opendir(dir.c_str())) {
        while (struct dirent * ent = readdir(d)) {
            const std::string name = ent->d_name;
            if (name.size() < 5 || name.compare(name.size() - 5, 5, ".gguf") != 0) {
                continue;
            }
            const bool is_projector = name.find("projector") != std::string::npos;
            if (is_projector != want_projector) {
                continue;
            }
            if (best.empty() || name < best) {
                best = name;
            }
        }
        closedir(d);
    }
    return best.empty() ? canonical : dir + "/" + best;
#else
    std::string best;
    std::error_code ec;
    for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
        const std::string name = entry.path().filename().string();
        if (entry.path().extension() != ".gguf" || (name.find("projector") != std::string::npos) != want_projector) {
            continue;
        }
        if (best.empty() || name < best) {
            best = name;
        }
    }
    return best.empty() ? canonical : dir + "/" + best;
#endif
}

// Find the CoreML vision encoder shipped beside a model bundle, trying canonical
// O5/O4.5 names first and falling back to any *.mlmodelc in the directory.
inline std::string omni_resolve_vision_coreml(const std::string & dir) {
    for (const char * name : { "coreml_minicpmo5_vit_f16_44x24.mlmodelc",
                               "coreml_minicpmo5_vit_f16_28x36.mlmodelc",
                               "coreml_minicpmo5_vit_f16.mlmodelc",
                               "coreml_minicpmo45_vit_all_f16.mlmodelc" }) {
        const std::string path = dir + "/" + name;
        if (FILE * f = fopen(path.c_str(), "rb")) {
            fclose(f);
            return path;
        }
    }
#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
    std::string best;
    if (DIR * d = opendir(dir.c_str())) {
        while (struct dirent * ent = readdir(d)) {
            const std::string name = ent->d_name;
            if (name.size() < 10 || name.compare(name.size() - 10, 10, ".mlmodelc") != 0) {
                continue;
            }
            if (best.empty() || name < best) {
                best = name;
            }
        }
        closedir(d);
    }
    if (!best.empty()) {
        return dir + "/" + best;
    }
#endif
    return dir + "/coreml_minicpmo45_vit_all_f16.mlmodelc";
}

struct common_params;
struct vision_weights;
struct audition_weights;

// Model weights loaded once per process and referenced through shared_ptr by
// every omni_context that uses them: LLM, vision/audio encoders, TTS and
// Token2Wav weights. The last reference releases the weights.
struct omni_models {
    // LLM weights; the deleter calls llama_free_model.
    std::shared_ptr<llama_model> llm;

    // Model version resolved when the LLM was loaded (qwen35* = O5, else O45).
    omni::OmniVersion version = omni::OmniVersion::O45;

    std::string llm_path;
    int      llm_n_gpu_layers = -1;
    uint64_t llm_size_bytes  = 0;
    uint64_t llm_n_params    = 0;

    // Encoder weights: VPM/APM loaded once; user contexts borrow the tensors
    // via *_init_from_weights. A missing or failing APM makes omni_models_load
    // fail (omni needs APM); a VPM failure does not block (video sessions run
    // with ctx_vision = null and warn). If a user's params path differs from
    // the recorded one, that user loads its own copy of the weights.
    std::shared_ptr<vision_weights>   vpm;
    std::shared_ptr<audition_weights> apm;
    std::string vpm_path;
    std::string apm_path;

    // T2W weights: flow/encoder, the vocoder (hifigan2 for o4.5, causal HiFT
    // for O5) and the read-only prompt voice template. Loaded only when TTS is
    // requested. Sessions build their own runner, compute backends, graph
    // caches and stream caches and borrow the weight tensors here. A user
    // whose paths/device differ from the recorded ones loads its own set.
    std::shared_ptr<omni::flow::t2w_weights> t2w;
    std::string t2w_encoder_path;
    std::string t2w_vocoder_path;
    std::string t2w_device_token2mel;
    std::string t2w_device_vocoder;

    // TTS weights: TTS llama model, GGUF extra arrays, projector weights and
    // condition graph emb_text device copy. Loaded only when TTS is requested.
    std::shared_ptr<tts_weights> tts;
    std::string tts_path;
};

struct omni_context {
    omni::OmniVersion version = omni::OmniVersion::O45;

    omni::flow::T2WConfig t2w_config = omni::flow::T2WConfig::deployment_defaults();
    bool t2w_simplex_first_push = true;
    struct vision_ctx * ctx_vision = NULL;
    struct audition_ctx * ctx_audio = NULL;
    
    struct llama_context * ctx_llama = NULL;
    struct llama_model * model = NULL;
    struct common_sampler * ctx_sampler = NULL;
    



    // owns_model: weights are held through shared_models (true) or borrowed
    // from the caller (false). owns_ctx_llama: ctx_llama is created by this
    // context (true) or borrowed (false). Split so shared weights with a
    // per-context llama_context work.
    bool owns_model = true;
    bool owns_ctx_llama = true;

    // Shared model collection when owns_model is true; empty when borrowed.
    std::shared_ptr<omni_models> shared_models;




    float length_penalty = 1.0f;

    struct llama_context * ctx_tts_llama = NULL;
    // model_tts is a non-owning alias of tts_w->model; omni_free does not free it.
    struct llama_model * model_tts = NULL;
    struct common_sampler * ctx_tts_sampler = NULL;
    // TTS weights: borrowed from shared_models->tts, or a private load when the
    // shared set is absent / path differs.
    std::shared_ptr<tts_weights> tts_w;
    
    // struct TTSContext * ctx_tts = NULL;
    struct vocal_ctx * vocal = NULL;
    std::shared_ptr<std::vector<float>> spk_embeds;
    std::vector<float> audio_emb;
    std::vector<float> omni_emb;    
    int output_audio_round_per_text[5] = {16, 8, 4, 2, 2};
    int output_audio_chunk_size[5] = {5, 10, 20, 40, 40};
    
    struct omni_output *omni_output = NULL;
    int n_past = 0;
    int n_keep = 0;

    int n_ctx_llm = 0;
    int n_ctx_tts = 0;
    





    std::vector<int> round_start_positions;
    // O5 duplex: positions of each unit's start (the `<unit>` token). The sliding
    // window drops whole units from here so a cut never lands inside a canvas
    // image group / partial unit, which mangles the streaming context.
    std::vector<int> duplex_unit_positions;
    


    int max_preserved_context = 2048;
    

    SlidingWindowConfig sliding_window_config;
    

    std::vector<UnitEntry> unit_history;
    int next_unit_id = 0;
    int pending_unit_id = -1;
    int pending_unit_start_cache_len = 0;
    

    int system_preserve_length = 0;
    

    int position_offset = 0;

    // KV bookkeeping for multi-section RoPE: live cells = n_past - dropped + extra.
    int kv_dropped_pos = 0;
    std::vector<std::pair<int, int>> kv_extra_cells;

    O5WindowState o5_window;
    O5WindowOverrides o5_window_overrides;
    

    int sliding_event_count = 0;
    int total_dropped_tokens = 0;
    int total_dropped_units = 0;


    int total_dropped_turns = 0;
    int total_unit_fallbacks = 0;







    int current_turn_id = 0;
    
    bool async = false;
    std::thread llm_thread;
    std::thread tts_thread;
    std::thread t2w_thread;
    struct LLMThreadInfo *llm_thread_info = NULL;
    struct TTSThreadInfo *tts_thread_info = NULL;
    struct T2WThreadInfo *t2w_thread_info = NULL;

    // Thread start/stop and handoff state, per context: ending one context's
    // threads does not affect another. Set true at the thread launch points,
    // false in omni_stop_threads / omni_free / omni_prepare_for_reuse.
    std::atomic<bool> llm_thread_running{false};
    std::atomic<bool> tts_thread_running{false};
    std::atomic<bool> t2w_thread_running{false};
    // Handoff between stream_decode and the LLM prefill thread: the decoder
    // takes a request ticket, and the prefill thread advances done after it has
    // drained the queue and written the KV. Both counters are guarded by
    // llm_thread_info->mtx.
    std::condition_variable decode_cv;
    uint64_t prefill_epoch_request = 0;
    uint64_t prefill_epoch_done    = 0;
    // Waiters of a finished SPEAK turn (stream_prefill index=0); the TTS
    // thread wakes them when a round ends.
    std::mutex speek_mtx;
    std::condition_variable speek_cv;
    bool last_speek_done_flag = false;
    // omni_output buffer lock: written by the TTS thread, read externally.
    std::mutex buffer_mutex;

    // 🔧 [Duplex Pipeline - Stage 1]







    DuplexPipeline * duplex = NULL;




    DuplexSession * duplex_session = NULL;

    // Per-frame pipeline timing. Keyed by frame index (matches DuplexEncodeReq::index).
    // Encoder thread writes ms_encode_*; llm thread writes ms_prefill_llm.
    // Decode worker reads and populates OmniDuplexFrameResult.
    std::mutex frame_timing_mtx;
    std::map<int, DuplexFrameTiming> frame_timing;
    
    // Cross-thread flags: atomic rather than volatile. While the LLM thread is
    // running, need_speek is written under llm_thread_info->mtx together with
    // the prefill_epoch_* counters.
    std::atomic<bool> need_speek{false};
    // Shared across LLM, TTS and caller threads; must be atomic.
    std::atomic<bool> speek_done{true};
    

    std::atomic<bool> warmup_done{false};
    


    // Python: self.current_turn_ended
    bool current_turn_ended = true;
    



    std::atomic<bool> break_event{false};
    


    std::atomic<bool> session_stop_event{false};
    


    std::atomic<bool> ended_with_listen{false};
    



    std::atomic<bool> slide_last_was_listen{true};
    



    std::atomic<bool> llm_generation_done{false};
    



    int max_new_speak_tokens_per_chunk = 20;
    


    float listen_prob_scale = 1.0f;





    int force_listen_count = 3;
    int force_listen_used  = 0;
    // Caller forces LISTEN for a single frame (WS input.append.force_listen):
    // set before stream_decode. Duplex decode consumes the frame's prefill
    // first, then takes the same branch as the startup force_listen. Skipping
    // the decode would desync the 1:1 prefill/decode pairing of the LLM thread.
    std::atomic<bool> force_listen_next{false};



    float tts_temperature = 0.8f;




    bool duplex_mode = false;
    

    bool system_prompt_initialized = false;
    
    class AudioInputManager * audio_input_manager = NULL;
    
    // models path and other configs
    struct common_params * params = NULL;
    

    int media_type = 0;
    int use_tts = false;
    std::string tts_bin_dir = "";
    std::string ref_audio_path = "";
    




    bool high_image = false;
    bool high_refresh = false;
    

    std::string base_output_dir = "./tools/omni/output";
    

    bool clean_kvcache = true;
    
    std::string omni_voice_clone_prompt = "";
    std::string omni_assistant_prompt = "";
    std::string audio_voice_clone_prompt = "";
    std::string audio_assistant_prompt = "";
    

    std::string language = "zh";

    // text_mtx protects only the text streaming state consumed by HTTP/WS
    // readers; broader omni_context lifecycle/prefill changes use server octx_mutex.
    std::mutex text_mtx;
    std::condition_variable text_cv;
    std::deque<std::string> text_queue;
    bool text_streaming = false;
    bool text_done_flag = false;


    std::mutex llama_mtx;
    
    // TTS protocol token ids (LLM-vocabulary ids, resolved per version).
    int tts_audio_bos_token_id = 151687;
    int tts_text_eos_token_id   = 151692;

    // Per-session projector/condition-graph execution state; weights are
    // borrowed from tts_w->proj / tts_w->cond.
    struct projector_model projector;
    struct tts_condition_graph_model tts_condition_graph;
    
    // TTS condition embeddings (for first audio token re-forward)
    // Used to store the condition embeddings so we can re-forward them for the first audio token
    // This ensures KV cache state matches Python's behavior (past_key_values=None on first forward)
    std::vector<float> tts_condition_embeddings;  // Condition embeddings (n_tokens * n_embd)
    int tts_condition_length = 0;  // Number of tokens in condition
    int tts_condition_n_embd = 0;  // Embedding dimension (768)
    bool tts_condition_saved = false;  // Whether condition has been saved
    std::atomic<bool> tts_state_reset_request{false};
    


    int tts_n_past_accumulated = 0;
    



    std::vector<llama_token> tts_all_generated_tokens;
    



    std::vector<int32_t> tts_token_buffer;
    
    // Timestamp for stream_decode start (used for WAV file naming)
    std::chrono::high_resolution_clock::time_point stream_decode_start_time;
    
    // C++ Token2Wav session for audio synthesis
    std::unique_ptr<omni::flow::Token2WavSession> token2wav_session;
    // T2W weights this session borrows (shared set or a private load).
    std::shared_ptr<omni::flow::t2w_weights> t2w_w;
    bool token2wav_initialized = false;
    std::string token2wav_model_dir;  // Directory containing token2wav GGUF models

    bool use_python_token2wav = false;
    bool audio_retry_start = false; // Used synchronously on the T2W thread.
    audio_output_cb_t audio_output_cb = nullptr; // called by T2W threads when a chunk of audio is ready
    // O5 in-memory sessions: one completion per frame, including silent LISTEN units.
    // A negative frame id reports worker failure. No text/WAV debug files in this mode.
    std::function<void(int frame_id, const std::vector<float> & pcm, bool final)> duplex_unit_cb;
    // Live bridge only, written on the serial caller before submitting the next frame.
    std::string live_system_prompt;
    std::string live_user_text;
    bool live_text_output = false;
    llama_token input_event_start = -1, input_event_end = -1;
    llama_token standalone_start = -1, standalone_end = -1;
    bool live_listen_only = false;
    bool live_skip_startup = false;
    bool live_previous_unplayed = false;
    // FC: unit index of the audio currently handed to audio_output_cb (T2W thread
    // writes it immediately before the call; the callback runs synchronously).
    std::atomic<int> audio_output_unit_index{-1};
    // T2W thread calls this after each unit (FC metrics timing)
    unit_timing_cb_t unit_timing_cb;
    // O5: TTS/T2W inference failure; session audio is incomplete -> server closes session
    std::atomic<bool> audio_failed{false};
    // O5: set when the LLM thread could not write a unit/decode step into the KV
    // ("context_full" / "prefill_failed" / "decode_failed"). KV is untrustworthy
    // afterwards; the server closes the session with this reason.
    std::atomic<const char *> llm_fail_reason{nullptr};
    std::string python_t2w_script_dir;
    std::string python_t2w_model_dir;
    

    FILE* python_t2w_stdin = nullptr;
    FILE* python_t2w_stdout = nullptr;
    pid_t python_t2w_pid = -1;
    bool python_t2w_initialized = false;
    std::string python_t2w_gpu_id;
    




    std::string python_t2w_dedicated_gpu = "";
    



    std::vector<int32_t> token2wav_buffer;
    int token2wav_wav_idx = 0;
    std::atomic<int> wav_turn_base{0};  // +1000 per turn to separate WAV files
    

    std::atomic<int> simplex_round_idx{0};
    


    llama_token special_token_speak = -1;
    llama_token special_token_listen = -1;
    llama_token special_token_chunk_eos = -1;
    llama_token special_token_chunk_tts_eos = -1;
    llama_token special_token_turn_eos = -1;
    llama_token special_token_tts_eos = -1;
    llama_token special_token_eos = -1;
    llama_token tts_bos_token_id = -1;
    llama_token special_token_unit_end = -1;
    llama_token special_token_tts_pad = -1;

    // Duplex slot protocol state.
    bool duplex_slot_protocol = false;
    llama_token special_token_user_video_slot_start = -1;  // <user_video_slot>
    llama_token special_token_user_video_slot_end   = -1;  // </user_video_slot>
    llama_token special_token_user_audio_slot_start = -1;  // <user_audio_slot>
    llama_token special_token_user_audio_slot_end   = -1;  // </user_audio_slot>
    llama_token special_token_ai_spoken_slot_start  = -1;  // <ai_spoken_slot>
    llama_token special_token_ai_spoken_slot_end    = -1;  // </ai_spoken_slot>
    bool duplex_spoken_slot_open = false;

    // O5 listen/speak decision policy (per session, from session.init config;
    // defaults keep the legacy sampling path):
    //   ls_binary      : decide at j == 0 by P(speak | listen, speak) > ls_speak_threshold
    //   ls_fix         : control tokens stay out of the repetition history
    //   ls_strict_unit : no chunk_eos pre-sample at j == 0, listen/speak masked at j >= 1
    //   ls_log_prob    : compute p_speak at j == 0 and report it (never changes the decision)
    bool  ls_binary          = false;
    bool  ls_fix             = false;
    bool  ls_strict_unit     = false;
    bool  ls_log_prob        = false;
    float ls_speak_threshold = 0.5f;
    // Last unit's p_speak (< 0 when not computed) and decision kind
    // (0 none, 1 forced_listen, 2 binary_locked_speak, 3 binary_speak, 4 binary_listen,
    //  5 sampled_speak, 6 sampled_listen); written by the llm thread, read by the server.
    std::atomic<float> ls_last_p_speak{-1.0f};
    std::atomic<int>   ls_last_decision{0};
    // O5 duplex control tokens present in the vocabulary (resolved at init)
    std::vector<llama_token> duplex_control_tokens;

    // O5 strategy_hd (HF duplex_prefill / duplex_generate): the per-frame
    // max_slice_nums is ignored; a frame is sliced with strategy_hd_max_slice_nums
    // when the unit before it spoke, else 1. Frame k's vision encode waits until
    // unit k-1 is decoded. FC sessions ignore this option.
    bool strategy_hd                = false;
    int  strategy_hd_max_slice_nums = 4;
    std::mutex              hd_mtx;
    std::condition_variable hd_cv;
    int  hd_frames_submitted = 0;
    int  hd_units_decoded    = 0;
    int  hd_next_slices      = 1;

    // Duplex decoder state.
    std::vector<llama_token> duplex_generated_tokens;
    std::mt19937 duplex_rng{42};

    // Debug output kept per context (no process-wide statics):
    // OMNI_DUPLEX_TRACE_DIR value (read once at init, empty = off) and its file lock;
    // whether the one-shot simplex TTS logits dump (TTS_LOGITS_DEBUG_DIR) was written;
    // whether the "unit sliding window not supported" warning was printed.
    std::string duplex_trace_dir;
    std::mutex  duplex_trace_mtx;
    bool tts_logits_dumped = false;
    bool sw_unit_window_warned = false;
    // tokens/text generated by the last O5 duplex unit (empty for listen units); folded into its UnitEntry
    std::vector<llama_token> duplex_unit_gen_tokens;
    std::string duplex_unit_gen_text;

    // context / kv_surgery window layout: [prefix][previous][suffix][units...]
    int ctx_prefix_len = 0;
    std::vector<llama_token> ctx_suffix_tokens;
    std::vector<llama_token> ctx_previous_tokens;
    std::string ctx_previous_text;
    bool ctx_has_previous = false;
    // kv_surgery: KV length of the previous block (spliced gen tokens only; marker is
    // text-side bookkeeping). Python _previous_content_length.
    int ctx_previous_content_length = 0;
    // kv_surgery: cache length when mark_generation_end was last called (-1 = none).
    int pending_gen_end_cache_len = -1;
    // kv_surgery canvas feed track (Python _canvas_feeds / _canvas_prefix_pos).
    // Per-token T/H/W; after surgery _canvas_reemit_tail rebuilds the tail and
    // realigns full-attn keys (IMROPE section-wise) when coordinates move.
    std::vector<OmniCanvasFeed> canvas_feeds;
    int canvas_prefix_pos = -1;   // stream cursor after prefix; -1 = unset
    int canvas_stream_pos = 0;    // Python _canvas_positions.pos
    bool canvas_track_enabled = false;

    // ==================== O5 FC (function call) ====================
    bool fc_mode = false;
    bool fc_constrained_decoding = true;
    bool fc_greedy = true;
    bool fc_generate_audio = true;

    omni::fc::TokenIdTable fc_token_ids = omni::fc::empty_token_ids();
    std::vector<int32_t> fc_control_ids;

    struct FcSystemSegment {
        bool audio = false;
        std::string text;
        std::string audio_path;
    };
    std::vector<FcSystemSegment> fc_system_segments;
    std::string fc_system_tools_block;
    omni::fc::FcToolSchemas fc_tool_schemas;
    omni::fc::FcBudgetSchedule fc_budget;

    std::unique_ptr<omni::fc::FcFsm> fc_fsm;
    std::unique_ptr<omni::fc::FsmTokenFeeder> fc_feeder;
    std::unique_ptr<omni::fc::FcToolCallManager> fc_tool_calls;
    std::vector<int32_t> fc_history;

    std::mutex fc_state_mtx;
    std::map<std::string, std::string> fc_internal_to_public;  // fc_call_* -> tc_*
    std::map<std::string, std::string> fc_public_to_internal;
    uint64_t fc_public_id_seq = 0;

    int fc_unit_index = 0;
    // n_past at the end of this unit's prefill; used to fold the unit's decode
    // tokens into unit_history for kv_surgery bookkeeping.
    int fc_unit_decode_start_pos = 0;
    std::string fc_current_input_id;
    bool fc_unit_speaking = false;
    std::vector<omni::fc::FcProcessedToolEvent> fc_unit_tool_events;
    std::vector<std::string> fc_unit_standalone_event_ids;

    using FcBlock = omni::fc::NonSpokenStream;
    FcBlock fc_ns_block = FcBlock::None;
    std::string fc_ns_think_text;
    std::string fc_ns_tool_wire;
    std::string fc_ns_tool_public_id;
    std::string fc_ns_utf8_pending;
    std::string fc_spoken_utf8_pending;
    std::atomic<bool> fc_non_spoken_slot_open{false};
    std::string fc_protocol_error;
    // structured diagnostic (code/detail/state/unit/is_model) for session.closed
    std::string fc_protocol_error_code;
    std::string fc_protocol_error_detail;
    std::string fc_protocol_error_state;
    int         fc_protocol_error_unit = -1;
    bool        fc_protocol_error_is_model = false;
    // decode steps of the most recent non-spoken slot (< 0 = none yet)
    std::atomic<int> fc_last_non_spoken_steps{-1};

    // O5 duplex: what the encoder actually did with each frame's image, keyed by
    // prefill index: {encoded image chunks, max_slice_nums used}. Only recent frames kept.
    std::mutex                          frame_vision_mtx;
    std::map<int, std::pair<int, int>>  frame_vision;

    omni::fc::FcOutputEventCb fc_event_cb;
};

//
// omni embed
//
bool prefill_with_emb(struct omni_context * ctx_omni, struct common_params * params, float* embed, int n_pos, int n_batch, int* n_past);
bool prefill_emb_with_hidden(struct omni_context * ctx_omni, struct common_params * params, float* embed, int n_pos, int n_batch, int* n_past, float *& hidden_states);
bool omni_eval_embed(struct llama_context * ctx_llama, const struct omni_embed * embed, int n_batch, int * n_past);
void omni_embed_free(struct omni_embed * embed);
struct omni_embed * omni_image_embed_make_with_bytes(struct vision_ctx * ctx_vision, int n_threads, const unsigned char * image_bytes, int image_bytes_length);
struct omni_embed * omni_image_embed_make_with_filename(struct vision_ctx * ctx_vision, int n_threads, std::string image_path);
struct omni_embed * omni_audio_embed_make_with_bytes(struct audition_ctx * ctx_audition, int n_threads, audition_audio_f32 * audio);
struct omni_embed * omni_audio_embed_make_with_filename(struct audition_ctx * ctx_audition, int n_threads, std::string audio_path);

//
// omni main
//
struct omni_context * omni_init(struct common_params * params, int media_type, bool use_tts, std::string tts_bin_dir,
                                int tts_gpu_layers = -1, const std::string & token2wav_device = "gpu:0",
                                bool duplex_mode = false,
                                llama_model * existing_model = nullptr, llama_context * existing_ctx = nullptr,
                                const std::string & base_output_dir = "./tools/omni/output",
                                omni::OmniVersion version_request = omni::OmniVersion::Auto,
                                bool fc_mode = false);
struct omni_context * omni_init(struct common_params * params, int media_type, bool use_tts, std::string tts_bin_dir,
                                int tts_gpu_layers, const std::string & token2wav_device,
                                bool duplex_mode,
                                llama_model * existing_model, llama_context * existing_ctx,
                                const std::string & base_output_dir,
                                omni::OmniVersion version_request,
                                bool fc_mode,
                                const std::string & token2wav_dir, int token2wav_steps = 0);

// Load the LLM weights once and wrap them in a shared model collection. The
// returned models can back multiple contexts; each context creates its own
// llama_context. No deduplication: call once per configuration.
std::shared_ptr<omni_models> omni_models_load(struct common_params * params,
                                              bool load_tts = false,
                                              int tts_gpu_layers = -1,
                                              const std::string & tts_bin_dir = "",
                                              const std::string & token2wav_device = "gpu:0",
                                              omni::OmniVersion version_request = omni::OmniVersion::Auto);

// Create a context from shared models: new llama_context, sampler and the rest
// of the per-user state; the weights are not loaded again. Returns nullptr if
// models is empty or not loaded. A failure rolls back only this context.
struct omni_context * omni_init_from_models(std::shared_ptr<omni_models> models,
                                            struct common_params * params, int media_type, bool use_tts,
                                            std::string tts_bin_dir,
                                            int tts_gpu_layers = -1,
                                            const std::string & token2wav_device = "gpu:0",
                                            bool duplex_mode = false,
                                            const std::string & base_output_dir = "./tools/omni/output",
                                            bool fc_mode = false);

// Request the existing cooperative break and wake the TTS/T2W workers.
void omni_abort_audio(struct omni_context * ctx_omni);

void omni_free(struct omni_context * ctx_omni);
// Stop/join inference threads and clear queues so the same context can serve a
// new session, without tearing down the loaded model (unlike omni_free).
void omni_prepare_for_reuse(struct omni_context * ctx_omni);

// Vision encoder warmup — call once after omni_init to pre-load models (CoreML/ANE, TRT)
void omni_warmup_vision(struct omni_context * ctx_omni);


bool omni_tts_queues_empty(struct omni_context * ctx_omni);
bool omni_duplex_cut_reply(struct omni_context * ctx);
int  omni_live_kv_cells(const struct omni_context * ctx_omni);


void omni_stop_threads(struct omni_context * ctx_omni);

bool stream_prefill(struct omni_context * ctx_omni,
                            std::string aud_fname,
                            std::string img_fname = "",
                            int index = 0,
                            int max_slice_nums = -1,
                            std::string text = "");



bool stream_decode(struct omni_context * ctx_omni,
                        std::string debug_dir,
                        int round_idx = -1);

bool stream_decode_non_spoken(struct omni_context * ctx_omni,
                              std::string debug_dir = "",
                              int round_idx = -1);

// ============================================================================
// ============================================================================

//   constrained     : true = constrained_decoding，false = raise_protocol_error
bool omni_fc_setup_session(struct omni_context * ctx_omni,
                           const std::string & tools_json,
                           const std::vector<omni_context::FcSystemSegment> & segments,
                           bool generate_audio,
                           bool constrained,
                           bool greedy,
                           std::string & error);

bool omni_fc_queue_tool_result(struct omni_context * ctx_omni,
                               const std::string & tool_call_id,
                               const std::string & content,
                               std::string & error);
void omni_fc_queue_standalone_event(struct omni_context * ctx_omni,
                                    const std::string & content,
                                    const std::string & event_id = "");

void omni_fc_set_event_callback(struct omni_context * ctx_omni,
                                omni::fc::FcOutputEventCb cb);
void omni_set_unit_timing_callback(struct omni_context * ctx_omni, unit_timing_cb_t cb);
void omni_fc_set_input_id(struct omni_context * ctx_omni, const std::string & input_id);
bool omni_fc_enabled(const struct omni_context * ctx_omni);
const std::string & omni_fc_protocol_error(const struct omni_context * ctx_omni);
const char * omni_llm_fail_reason(const struct omni_context * ctx_omni);
const std::string & omni_fc_protocol_error_code(const struct omni_context * ctx_omni);
const std::string & omni_fc_protocol_error_detail(const struct omni_context * ctx_omni);
const std::string & omni_fc_protocol_error_state(const struct omni_context * ctx_omni);
int omni_fc_protocol_error_unit(const struct omni_context * ctx_omni);
bool omni_fc_protocol_error_is_model(const struct omni_context * ctx_omni);

void omni_fc_reset_session(struct omni_context * ctx_omni);

// ============================================================================

//




//







//

// ============================================================================

struct OmniDuplexFrame {
    std::string aud_fname;
    std::string img_fname;
    int max_slice_nums = -1;
    int64_t user_seq = 0;

    // Direct PCM input (mono float); overrides aud_fname.
    std::shared_ptr<std::vector<float>> pcm;
    std::shared_ptr<const std::vector<uint8_t>> image_bytes;
    std::shared_ptr<const vision_image_u8> decoded_image;
};

struct OmniDuplexFrameResult {
    int64_t  user_seq = 0;
    int64_t  frame_id = -1;
    bool     ok = false;
    bool     is_speak = false;      // false = LISTEN，true = SPEAK
    std::string text;
    int      n_past_after = 0;
    double   ms_prefill_submit = 0;
    double   ms_encode = 0;         // VPM+APM encoding wall time (encoder thread)
    double   ms_prefill = 0;        // LLM prefill time (llm thread, prefill → KV cache)
    double   ms_decode = 0;
    double   ms_total = 0;
};






bool omni_duplex_session_begin(struct omni_context * ctx_omni,
                               const std::string & voice_audio,
                               const std::string & debug_dir = "./");




int64_t omni_duplex_push_frame(struct omni_context * ctx_omni,
                               const OmniDuplexFrame & frame);

// Push one unit of PCM samples directly (mono float, omni_audio_sample_rate).
int64_t omni_duplex_push_pcm(struct omni_context * ctx_omni,
                             const float * samples,
                             int           n_samples,
                             int64_t       user_seq = 0);






bool omni_duplex_wait_next_frame(struct omni_context * ctx_omni,
                                 OmniDuplexFrameResult * out,
                                 int timeout_ms = -1);

void omni_duplex_session_stop(struct omni_context * ctx_omni);

void omni_duplex_session_end(struct omni_context * ctx_omni);






bool omni_duplex_drain_tts_audio(struct omni_context * ctx_omni,
                                 int max_wait_ms = 120000,
                                 int idle_ms = 3000);

// Decode an audio file into 16 kHz mono float PCM.
bool omni_decode_audio_file_to_pcm(const char * path, std::vector<float> & pcm);

bool stop_speek(struct omni_context * ctx_omni);

bool clean_kvcache(struct omni_context * ctx_omni);


bool load_tts_weights_from_gguf(struct tts_weights * w, const char * tts_model_path);
bool prefill_with_emb_tts(struct omni_context* ctx_omni, common_params* params, float* embed, int n_pos, int n_batch, int* n_past_tts);





llama_token sample_tts_token(struct common_sampler * smpl, struct omni_context * ctx_omni, common_params* params, int * n_past_tts, const std::vector<llama_token> * all_generated_tokens = nullptr, const std::vector<llama_token> * chunk_generated_tokens = nullptr, int token_index_in_chunk = 0, bool force_no_eos = false);


bool projector_weights_load(projector_weights & w, const std::string & fname, bool use_cuda);
void projector_weights_free(projector_weights & w);
bool projector_init(projector_model & model, const projector_weights * w, bool use_cuda);
void projector_free(projector_model & model);
std::vector<float> projector_forward(projector_model & model, const float * input_data, int n_tokens);



int sliding_window_register_unit_start(struct omni_context * ctx_omni);
void sliding_window_register_unit_end(struct omni_context * ctx_omni, const std::string & input_type, 
                                      const std::vector<llama_token> & generated_tokens = {}, bool is_listen = false);
void sliding_window_register_system_prompt(struct omni_context * ctx_omni);
// kv_surgery: call after the last generated token is fed, before unit trailing tokens.
void sliding_window_mark_generation_end(struct omni_context * ctx_omni);

bool omni_o5_window_mode_parse(const std::string & name, O5WindowMode * mode);
bool omni_o5_window_configure(struct omni_context * ctx_omni, const O5WindowConfig & cfg);


bool sliding_window_enforce(struct omni_context * ctx_omni);
bool sliding_window_drop_tokens_from_cache(struct omni_context * ctx_omni, int length);
void sliding_window_reset(struct omni_context * ctx_omni);



void vision_set_max_slice_nums(struct vision_ctx * ctx_vision, int max_slice_nums);

// benchmark: serial vs batched vision encoding
void omni_bench_vision(struct vision_ctx * ctx_vision, int n_threads, const char * image_path);
