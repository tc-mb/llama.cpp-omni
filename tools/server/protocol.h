#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>
#include <cstdint>

using json = nlohmann::ordered_json;

// ============================================================================
// Metrics (attached to downstream events)
// ============================================================================

struct ProtocolMetrics {
    std::string backend = "llama.cpp-omni";
    int kv_cache_length = 0;
    double prefill_ms = 0.0;
    double generate_ms = 0.0;
    double wall_clock_ms = 0.0;
    // Detailed stage timings + token/vision counts (schema §5.4). Only emitted
    // to JSON when > 0, so leaving any unset simply omits that field.
    double cost_llm_ms = 0.0;
    double cost_tts_prep_ms = 0.0;
    double cost_tts_ms = 0.0;
    double cost_token2wav_ms = 0.0;
    int n_tokens = 0;
    int n_tts_tokens = 0;
    // non-spoken slot decode steps of the current FC Unit (< 0 = not reported)
    int n_non_spoken_steps = -1;
    int vision_slices = 0;
    int vision_tokens = 0;
    // max_slice_nums the frame's image was actually encoded with (O5)
    int effective_max_slice_nums = 0;
    // O5 listen/speak decision of the current unit (only when reported)
    double p_speak = -1.0;
    std::string ls_decision;

    json to_json() const;
};

// ============================================================================
// Downstream event builders
// ============================================================================

// session.created — init success, session enters active
json make_session_created(const std::string & session_id,
                          const std::string & mode,
                          const ProtocolMetrics & metrics = {});

// response.output.delta kind=text
json make_text_delta(const std::string & session_id,
                     const std::string & response_id,
                     const std::string & text,
                     const ProtocolMetrics & metrics = {});

// response.output.delta kind=audio — audio is base64 float32 PCM
json make_audio_delta(const std::string & session_id,
                      const std::string & response_id,
                      const std::string & audio_base64,
                      const ProtocolMetrics & metrics = {});

// response.output.delta kind=listen — model switches to listen
json make_listen_delta(const std::string & session_id,
                       const std::string & response_id = "",
                       const ProtocolMetrics & metrics = {});

// response.done — semantic response complete
// full_text: complete generated text (accumulated from deltas)
// audio_base64: full audio if TTS enabled, empty/absent if not
json make_response_done(const std::string & session_id,
                        const std::string & response_id,
                        const std::string & full_text,
                        const std::string & audio_base64 = "",
                        const std::string & reason = "turn_end",
                        const ProtocolMetrics & metrics = {});

// Echo the input.append that produced an event: input_id (when present) and
// unit_index (0-based frame ordinal).
void add_unit_ref(json & ev, const std::string & input_id, int unit_index);

// session.closed — session ended
json make_session_closed(const std::string & session_id,
                         const std::string & reason = "client_closed",
                         const std::string & diagnostic_message = "");

// session.closed with a structured diagnostic object (model_protocol_error)
json make_session_closed_with_diagnostic(const std::string & session_id,
                                         const std::string & reason,
                                         const json & diagnostic);

// ============================================================================
// Upstream message parsers
// ============================================================================

struct ParsedSessionInit {
    bool ok = false;
    std::string error;

    std::string mode; // "full_duplex" or "turn_based"

    // TTS enabled flag — defaults to true for backward compatibility
    bool use_tts = true;

    // voice reference audio (base64 float32 PCM)
    std::string ref_audio_b64;
    std::string tts_ref_audio_b64;

    std::string system_prompt;
    bool has_system_prompt = false;
    std::string instructions;
    bool has_instructions = false;

    // opaque pass-through config (sampling params)
    json config;

    // payload.max_slice_nums: session default for frames that carry none
    int max_slice_nums = -1;

    // ---- O5 FC (Semantic Realtime API v5) ----
    // protocol_version is not parsed: this backend does not branch on the
    // API revision.
    bool fc_duplex = false;
    std::string input_mode;         // "audio" or "omni"
    json system;                    // {segments:[...], tools:[...]} (raw)
    std::string tts_prompt_audio_b64;  // WAV container bytes, base64
    bool generate_audio = true;
    int  max_spoken_tokens = 24;
    // decoding_policy: constrained_decoding by default — the DPO checkpoint emits
    // `</think` as its first non-spoken token under raise_protocol_error, which
    // closes every FC session; the constrained mask keeps the FSM consistent.
    bool fc_constrained = true;
    bool fc_greedy = true;          // decode_mode=greedy
    std::vector<int> non_spoken_budgets_listening;  // [45]
    std::vector<int> non_spoken_budgets_speaking;   // [25]
};

struct ParsedInput {
    bool ok = false;
    std::string error;

    // Full-duplex fields
    std::string audio_b64;                         // base64 float32 PCM
    std::vector<std::string> video_frames_b64;     // base64 JPEG frames
    int max_slice_nums = -1;
    bool force_listen = false;            // full_duplex: force this step to LISTEN
    std::string input_id;                 // opaque per-unit id, echoed in events
    int sample_rate = 16000;              // PCM sample rate hint

    // Turn-based fields
    bool streaming = true;
    int max_new_tokens = 512;
    float length_penalty = 1.1f;
    bool omni_mode = false;               // pass-through hints (§4.2)
    bool use_tts_template = false;        // emit speech for this turn (use_tts_template OR tts.enabled)
    bool enable_thinking = false;
    // messages[] — currently passed as raw json for backend to interpret
    json messages;
    std::string tts_ref_audio_b64;
    bool tts_enabled = false;
};

// ============================================================================
// Structured message parsing (turn_based mode)
// ============================================================================

struct ParsedContentPart {
    std::string type;       // "text", "image_url", "audio"
    std::string text;       // for type=text
    std::string b64;        // for type=image_url or audio (decoded bytes ready to use)
    std::string mime;       // "image/jpeg", "audio/wav", etc.
};

struct ParsedMessage {
    std::string role;                       // "user", "assistant", "system"
    std::string text;                       // concatenated text content (for easy prompt building)
    std::vector<std::string> image_b64s;    // all images in this message (already decoded)
    std::vector<std::string> audio_b64s;    // all audio in this message (base64 float32 PCM)
    std::vector<std::string> video_b64s;    // all video containers in this message (base64 MP4)
    std::vector<int> video_stack_frames;     // stack_frames for each video_b64s entry
};

// Parse a single message from json
ParsedMessage parse_one_message(const json & msg);

// Parse full messages array → vector of ParsedMessage
std::vector<ParsedMessage> parse_messages_array(const json & messages);

// Build conversation prompt from messages (omni-style: <user>...<AI>...<user>)
std::string build_prompt_from_messages(const std::vector<ParsedMessage> & msgs);

ParsedSessionInit parse_session_init(const json & msg);
ParsedInput parse_input_append(const json & msg);

// ============================================================================
// Helpers: base64 ↔ raw bytes
// ============================================================================

// Decode base64 string to raw bytes
std::vector<uint8_t> b64_decode(const std::string & b64);

// Decode base64 float32 PCM audio (16kHz mono) to float samples
std::vector<float> b64_to_float32_pcm(const std::string & b64);

// Encode float32 PCM samples to base64
std::string float32_pcm_to_b64(const float * samples, size_t n_samples);
