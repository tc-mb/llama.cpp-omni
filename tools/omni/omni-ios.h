//
//
//
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct omni_ios_session omni_ios_session;

typedef struct {
    int64_t frame_id;
    int64_t user_seq;
    int32_t ok;
    int32_t is_speak;      ///< 0 = LISTEN，1 = SPEAK
    int32_t n_past;
    double  ms_prefill;
    double  ms_decode;
    double  ms_total;
    char    text[1024];
} omni_ios_result;

int32_t omni_ios_sample_rate(void);

///
int32_t omni_ios_probe_encoder(const char * modelc_path);

///
///
int32_t omni_ios_probe_dit(const char * modelc_path, int32_t iters);

///
///
///
int32_t omni_ios_probe_read_bw(const char * path, int32_t threads, int32_t budget_mb);

///
///
omni_ios_session * omni_ios_create(const char * llm_path,
                                   const char * mmproj_path,
                                   const char * audio_path,
                                   const char * tts_path,
                                   const char * t2w_dir,
                                   const char * out_dir,
                                   int32_t      n_ctx,
                                   int32_t      n_gpu_layers,
                                   int32_t      moe_slot_bank,
                                   char *       err,
                                   int32_t      err_len);

///
omni_ios_session * omni_ios_create_ex(const char * llm_path,
                                      const char * mmproj_path,
                                      const char * audio_path,
                                      const char * tts_path,
                                      const char * t2w_dir,
                                      const char * out_dir,
                                      const char * coreml_dir,
                                      int32_t      n_ctx,
                                      int32_t      n_gpu_layers,
                                      int32_t      moe_slot_bank,
                                      char *       err,
                                      int32_t      err_len);

int32_t omni_ios_begin(omni_ios_session * s, const char * ref_audio);

/// O5 live voice/text/vision session: explicit Token2Wav directory and cache steps, no disk dumps.
/// Lifecycle: create_live -> (begin_live -> process_unit* -> end)* -> destroy on one serial executor.
omni_ios_session * omni_ios_create_live(const char * llm, const char * vision, const char * audio,
                                        const char * tts, const char * t2w_dir, int32_t steps,
                                        int32_t n_ctx, int32_t slots, char * err, int32_t err_len);

/// Configure a new live session. prompt is tokenized as ordinary text (no special tokens).
/// Returns 0 on success, OMNI_LIVE_ERR_INVALID_INPUT (-2) if prompt exceeds 2048 tokens or fails tokenization, -1 otherwise.
int32_t omni_ios_begin_live(omni_ios_session * s, const char * ref_audio, const char * prompt);

/// Discard an entire undelivered reply and roll back to its pre-speech boundary. 0 means caller must end + begin_live.
int32_t omni_ios_cut_reply(omni_ios_session * s);

/// Query real live KV cell occupancy, protected n_keep prefix, and n_ctx capacity at unit boundaries.
int32_t omni_ios_kv_stats(omni_ios_session * s, int32_t * live_cells, int32_t * n_keep, int32_t * n_ctx);

enum {
    OMNI_LIVE_ERR_INVALID_INPUT = -2,
};

enum {
    OMNI_LIVE_LISTEN_ONLY = 1,
    OMNI_LIVE_SKIP_STARTUP = 2,
    OMNI_LIVE_PREVIOUS_UNPLAYED = 4,
    OMNI_LIVE_TEXT_OUTPUT = 8,
};

/// Process one 1-second duplex unit (16 kHz mono Int16 in, 24 kHz mono Int16 out).
/// Returns OMNI_LIVE_ERR_INVALID_INPUT (-2) on pre-enqueue rejection without mutating APM/KV state.
int32_t omni_ios_process_unit(omni_ios_session * s, int64_t seq, const int16_t * pcm, int32_t frames,
                              const uint8_t * jpeg, int32_t jpeg_size, const char * user_text,
                              float listen_prob_scale, int32_t flags,
                              omni_ios_result * result, int16_t * audio, int32_t capacity, int32_t * final);

///
///
int32_t omni_ios_take_pcm(omni_ios_session * s, float * out, int32_t cap, int32_t * rate);

int64_t omni_ios_pcm_stats(omni_ios_session * s, int64_t * queued, int64_t * dropped);

int64_t omni_ios_push_pcm(omni_ios_session * s,
                          const float *      samples,
                          int32_t            n_samples,
                          int64_t            user_seq);

int64_t omni_ios_push_frame(omni_ios_session * s,
                            const float *      samples,
                            int32_t            n_samples,
                            const char *       img_path,
                            int64_t            user_seq);

int32_t omni_ios_wait(omni_ios_session * s, omni_ios_result * out, int32_t timeout_ms);

void omni_ios_end(omni_ios_session * s);

int32_t omni_ios_decode_wav(const char * path, float * out, int32_t cap);

void omni_ios_destroy(omni_ios_session * s);

#ifdef __cplusplus
}
#endif
