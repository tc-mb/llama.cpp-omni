#pragma once

// ============================================================================
//
//
//   <unit>
//     <user_video_slot>…</user_video_slot> <user_audio_slot>…</user_audio_slot>
//   </unit>
//
//
//
//   1. prefill：events = manager.take_events_for_unit()，
// ============================================================================

#include "omni_fc_protocol.h"

#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace omni {
namespace fc {

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

enum class FcEventType {
    ToolStarted,
    ToolResponse,
    StandaloneEvent,
};

struct FcEvent {
    FcEventType type = FcEventType::ToolResponse;
    std::string call_id;
    std::string content;
    std::string event_id;
};

using FcTokenizeFn = std::function<bool(const std::string & text, std::vector<int32_t> & out)>;

//
bool fc_encode_ordinary_text(const TokenIdTable & ids, const FcTokenizeFn & tokenize,
                             const std::string & text, std::vector<int32_t> & out,
                             std::string & error);

bool fc_encode_input_events(const TokenIdTable & ids, const FcTokenizeFn & tokenize,
                            const std::vector<FcEvent> & events,
                            std::vector<int32_t> & out);

bool fc_encode_input_events(const TokenIdTable & ids, const FcTokenizeFn & tokenize,
                            const std::vector<FcEvent> & events,
                            std::vector<int32_t> & out, std::string & error);

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

struct FcProcessedToolEvent {
    std::string type;           // "tool_started" / "tool_response"
    std::string tool_call_id;
};

enum class FcOutputEventType {
    UnitStarted,
    UnitCommitted,
    SpokenEnd,
    ThinkBegin,
    ThinkDelta,
    ThinkEnd,
    ToolCallBegin,
    ToolCallDelta,
    ToolCallDone,   // text = wire；name / arguments_json / error
    NonSpokenEnd,   // reason = eos / no_action / budget_reached
    Warning,        // text = message，name = code
};

struct FcOutputEvent {
    FcOutputEventType type = FcOutputEventType::Warning;
    int unit_index = -1;
    std::string input_id;
    std::string tool_call_id;
    std::string reason;
    std::string text;
    std::string full_text;
    std::string name;
    std::string arguments_json;
    std::string error;
    std::vector<FcProcessedToolEvent> tool_events;  // UnitStarted
    std::vector<std::string> standalone_event_ids;  // UnitStarted
};

using FcOutputEventCb = std::function<void(const FcOutputEvent &)>;

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

enum class FcParamType {
    String,
    Boolean,
    Integer,
    Number,
    Array,
    Object,
    Null,
    Any,
};

struct FcToolParam {
    std::string name;
    std::string text;
    FcParamType type = FcParamType::Any;
    bool is_empty_element = false;
};

struct FcToolCall {
    std::string wire;
    std::string name;             // <function name="...">
    std::vector<FcToolParam> params;
    std::string arguments_json;
    std::string error;

    bool ok() const { return error.empty(); }
};

struct FcToolSchema {
    std::string name;
    std::map<std::string, FcParamType> params;
    std::vector<std::string> required;
    std::string parameters_json;
};
using FcToolSchemas = std::vector<FcToolSchema>;

bool fc_parse_tool_schemas(const std::string & tools_json, FcToolSchemas & out,
                           std::string & error);

std::string fc_render_tool_system_block(const std::string & tools_json,
                                        std::string & error);

FcToolCall fc_parse_tool_call(const std::string & wire,
                              const FcToolSchemas * schemas = nullptr);

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

struct FcClosedToolCall {
    std::string call_id;
    FcToolCall call;
    bool parse_ok = false;
};

class FcToolCallManager {
public:
    FcClosedToolCall register_tool_call(const std::string & wire,
                                        const FcToolSchemas * schemas = nullptr);

    bool queue_tool_response(const std::string & call_id, const std::string & content);

    bool queue_tool_response(const std::string & call_id, const std::string & content,
                             std::string & error);

    void queue_standalone_event(const std::string & content,
                                const std::string & event_id = "");

    std::vector<FcEvent> take_events_for_unit();

    std::vector<FcEvent> take_events_for_unit(size_t max_client_events);

    bool has_pending_state() const;
    bool has_active_calls() const;

    size_t started_count() const { return pending_started_.size(); }
    size_t error_count() const { return pending_errors_.size(); }
    size_t client_event_count() const { return pending_client_.size(); }

private:
    struct State {
        bool parse_ok = false;
        bool started_sent = false;
        bool response_received = false;
    };

    std::string next_call_id();

    uint64_t next_id_ = 1;
    std::map<std::string, State> states_;
    std::deque<std::string> pending_started_;
    std::deque<FcEvent> pending_errors_;
    std::deque<FcEvent> pending_client_;
};

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

//
struct FcBudgetSchedule {
    static constexpr int kDefaultListening = 30;
    static constexpr int kDefaultSpeaking  = 15;

    std::vector<int> non_spoken_listening = {kDefaultListening};
    std::vector<int> non_spoken_speaking  = {kDefaultSpeaking};

    int budget_for(int unit_index, bool speaking) const;

    bool validate(std::string & error) const;
};

}  // namespace fc
}  // namespace omni
