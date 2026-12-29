#include "omni_fc_protocol.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <sstream>
#include <utility>

namespace omni {
namespace fc {
namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

struct TokenInfo {
    Sym          symbol;
    const char * name;
    const char * literal;
};

const TokenInfo kTokenInfo[kTokenCount] = {
    {Sym::UnitStart,              "UNIT_START",               "<unit>"},
    {Sym::UnitEnd,                "UNIT_END",                 "</unit>"},
    {Sym::UserVideoSlotStart,     "USER_VIDEO_SLOT_START",    "<user_video_slot>"},
    {Sym::UserVideoSlotEnd,       "USER_VIDEO_SLOT_END",      "</user_video_slot>"},
    {Sym::UserAudioSlotStart,     "USER_AUDIO_SLOT_START",    "<user_audio_slot>"},
    {Sym::UserAudioSlotEnd,       "USER_AUDIO_SLOT_END",      "</user_audio_slot>"},
    {Sym::InputEventSlotStart,    "INPUT_EVENT_SLOT_START",   "<input_event_slot>"},
    {Sym::InputEventSlotEnd,      "INPUT_EVENT_SLOT_END",     "</input_event_slot>"},
    {Sym::ToolResponseEventStart, "TOOL_RESPONSE_EVENT_START", "<tool_response_event>"},
    {Sym::ToolResponseEventEnd,   "TOOL_RESPONSE_EVENT_END",  "</tool_response_event>"},
    {Sym::StandaloneEventStart,   "STANDALONE_EVENT_START",   "<standalone_event>"},
    {Sym::StandaloneEventEnd,     "STANDALONE_EVENT_END",     "</standalone_event>"},
    {Sym::ToolCallIdStart,        "TOOL_CALL_ID_START",       "<tool_call_id>"},
    {Sym::ToolCallIdEnd,          "TOOL_CALL_ID_END",         "</tool_call_id>"},
    {Sym::ToolStarted,            "TOOL_STARTED",             "<|tool_started|>"},
    {Sym::EventBudgetReached,     "EVENT_BUDGET_REACHED",     "<|event_budget_reached|>"},
    {Sym::ToolResponseStreaming,  "TOOL_RESPONSE_STREAMING",  "<|tool_response_streaming|>"},
    {Sym::AiSpokenSlotStart,      "AI_SPOKEN_SLOT_START",     "<ai_spoken_slot>"},
    {Sym::AiSpokenSlotEnd,        "AI_SPOKEN_SLOT_END",       "</ai_spoken_slot>"},
    {Sym::Listen,                 "LISTEN",                   "<|listen|>"},
    {Sym::Speak,                  "SPEAK",                    "<|speak|>"},
    {Sym::SpokenSlotEos,          "SPOKEN_SLOT_EOS",          "<|chunk_eos|>"},
    {Sym::SpokenTurnEos,          "SPOKEN_TURN_EOS",          "<|turn_eos|>"},
    {Sym::TtsPad,                 "TTS_PAD",                  "<|tts_pad|>"},
    {Sym::AiNonSpokenSlotStart,   "AI_NON_SPOKEN_SLOT_START", "<ai_non_spoken_slot>"},
    {Sym::AiNonSpokenSlotEnd,     "AI_NON_SPOKEN_SLOT_END",   "</ai_non_spoken_slot>"},
    {Sym::NoAction,               "NO_ACTION",                "<|no_action|>"},
    {Sym::ThinkStart,             "THINK_START",              "<think>"},
    {Sym::ThinkEnd,               "THINK_END",                "</think>"},
    {Sym::ToolCallStart,          "TOOL_CALL_START",          "<tool_call>"},
    {Sym::ToolCallEnd,            "TOOL_CALL_END",            "</tool_call>"},
    {Sym::NonSpokenEos,           "NON_SPOKEN_EOS",           "<|non_spoken_eos|>"},
    {Sym::NonSpokenBudgetReached, "NON_SPOKEN_BUDGET_REACHED", "<|non_spoken_budget_reached|>"},
    {Sym::NonSpokenHold,          "NON_SPOKEN_HOLD",          "<|non_spoken_hold|>"},
    {Sym::NonSpokenAbort,         "NON_SPOKEN_ABORT",         "<|non_spoken_abort|>"},
    {Sym::ToolResponseStart,      "TOOL_RESPONSE_START",      "<tool_response>"},
    {Sym::ToolResponseEnd,        "TOOL_RESPONSE_END",        "</tool_response>"},
    {Sym::ImStart,                "IM_START",                 "<|im_start|>"},
    {Sym::ImEnd,                  "IM_END",                   "<|im_end|>"},
    {Sym::AudioStart,             "AUDIO_START",              "<|audio_start|>"},
    {Sym::AudioEnd,               "AUDIO_END",                "<|audio_end|>"},
};

bool is_opener(Sym symbol) {
    return symbol == Sym::ThinkStart || symbol == Sym::ToolCallStart;
}

bool is_closer(Sym symbol) {
    return symbol == Sym::ThinkEnd || symbol == Sym::ToolCallEnd;
}

bool is_closer_of(Sym symbol, NonSpokenStream stream) {
    return symbol == (stream == NonSpokenStream::Think ? Sym::ThinkEnd : Sym::ToolCallEnd);
}

NonSpokenStream stream_of_opener(Sym symbol) {
    return symbol == Sym::ThinkStart ? NonSpokenStream::Think : NonSpokenStream::ToolCall;
}

}  // namespace

// ---------------------------------------------------------------------------
// Sym / TokenIdTable
// ---------------------------------------------------------------------------

const char * symbol_name(Sym symbol) {
    if (symbol == Sym::UnknownControl) return "UNKNOWN_CONTROL";
    if (symbol == Sym::Ordinary)       return "ORDINARY";
    if (symbol == Sym::SystemPrefill)  return "SYSTEM_PREFILL";
    if (symbol == Sym::UnitPrefill)    return "UNIT_PREFILL";
    if (symbol == Sym::SessionEnd)     return "SESSION_END";
    if (!is_token(symbol))             return "UNKNOWN_CONTROL";
    const int index = static_cast<int>(symbol);
    return index < kTokenCount ? kTokenInfo[index].name : "UNKNOWN_KEY";
}

const char * token_literal(Sym symbol) {
    if (!is_token(symbol)) {
        return "";
    }
    const int index = static_cast<int>(symbol);
    return index < kTokenCount ? kTokenInfo[index].literal : "";
}

std::vector<Sym> missing_tokens(const TokenIdTable & ids) {
    std::vector<Sym> out;
    for (int i = 0; i < kTokenCount; ++i) {
        if (ids[i] < 0) {
            out.push_back(static_cast<Sym>(i));
        }
    }
    return out;
}

Sym symbol_of(const TokenIdTable & ids, int32_t raw_token_id,
              const std::function<bool(int32_t)> & is_ordinary) {
    for (int i = 0; i < kTokenCount; ++i) {
        if (ids[i] == raw_token_id) {
            return static_cast<Sym>(i);
        }
    }
    if (!is_ordinary || is_ordinary(raw_token_id)) {
        return Sym::Ordinary;
    }
    return Sym::UnknownControl;
}

bool resolve_token_ids(const TokenLookup & lookup, TokenIdTable & out) {
    std::vector<Sym> ignored;
    return resolve_token_ids(lookup, out, ignored);
}

bool resolve_token_ids(const TokenLookup & lookup, TokenIdTable & out,
                       std::vector<Sym> & missing) {
    missing.clear();
    bool ok = true;
    for (int i = 0; i < kTokenCount; ++i) {
        const Sym symbol = static_cast<Sym>(i);
        const int32_t value = lookup != nullptr ? lookup(token_literal(symbol)) : -1;
        out[i] = value;
        if (value < 0) {
            ok = false;
            missing.push_back(symbol);
        }
    }
    return ok;
}

// ---------------------------------------------------------------------------
// StepOptions
// ---------------------------------------------------------------------------

void StepOptions::add_model(Sym symbol) {
    if (model_has(symbol)) {
        return;
    }
    assert(model_count < kMaxModelOptions && "StepOptions model capacity exceeded");
    if (model_count < kMaxModelOptions) {
        model[model_count++] = symbol;
    }
}

void StepOptions::add_framework(Sym symbol) {
    if (framework_has(symbol)) {
        return;
    }
    assert(framework_count < kMaxFrameworkOptions && "StepOptions framework capacity exceeded");
    if (framework_count < kMaxFrameworkOptions) {
        framework[framework_count++] = symbol;
    }
}

bool StepOptions::model_has(Sym symbol) const {
    for (int i = 0; i < model_count; ++i) {
        if (model[i] == symbol) return true;
    }
    return false;
}

bool StepOptions::framework_has(Sym symbol) const {
    for (int i = 0; i < framework_count; ++i) {
        if (framework[i] == symbol) return true;
    }
    return false;
}

bool StepOptions::all_has(Sym symbol) const {
    return model_has(symbol) || framework_has(symbol);
}

std::optional<std::pair<Sym, Actor>> StepOptions::forced() const {
    if (size() != 1) {
        return std::nullopt;
    }
    if (model_count == 1) {
        if (model[0] == Sym::Ordinary) {
            return std::nullopt;
        }
        return std::make_pair(model[0], Actor::Model);
    }
    return std::make_pair(framework[0], Actor::Framework);
}

// ---------------------------------------------------------------------------
// FSM
// ---------------------------------------------------------------------------

const char * phase_name(Phase phase) {
    switch (phase) {
        case Phase::BeforeSystem:    return "before_system";
        case Phase::BetweenUnits:    return "between_units";
        case Phase::UnitOpen:        return "unit_open";
        case Phase::Prefilled:       return "prefilled";
        case Phase::Spoken:          return "spoken";
        case Phase::SpokenDone:      return "spoken_done";
        case Phase::SpokenClosed:    return "spoken_closed";
        case Phase::NonSpoken:       return "non_spoken";
        case Phase::NonSpokenDone:   return "non_spoken_done";
        case Phase::NonSpokenClosed: return "non_spoken_closed";
        case Phase::Ended:           return "ended";
    }
    return "unknown";
}

const char * track_name(Track track) {
    switch (track) {
        case Track::Frame:     return "frame";
        case Track::Spoken:    return "spoken";
        case Track::NonSpoken: return "non_spoken";
    }
    return "unknown";
}

FcFsm::FcFsm() = default;

StepOptions FcFsm::options() const {
    StepOptions opts;
    switch (state_.phase) {
        case Phase::BeforeSystem:
            opts.add_framework(Sym::SystemPrefill);
            return opts;
        case Phase::BetweenUnits:
            opts.add_framework(Sym::UnitStart);
            return opts;
        case Phase::UnitOpen:
            opts.add_framework(Sym::UnitPrefill);
            return opts;
        case Phase::Prefilled:
            opts.add_framework(Sym::AiSpokenSlotStart);
            return opts;
        case Phase::SpokenDone:
            opts.add_framework(Sym::AiSpokenSlotEnd);
            return opts;
        case Phase::SpokenClosed:
            opts.add_framework(Sym::AiNonSpokenSlotStart);
            return opts;
        case Phase::NonSpokenDone:
            opts.add_framework(Sym::AiNonSpokenSlotEnd);
            return opts;
        case Phase::NonSpokenClosed:
            opts.add_framework(Sym::UnitEnd);
            return opts;
        case Phase::Spoken:
            opts.track = Track::Spoken;
            build_spoken_options(opts);
            return opts;
        case Phase::NonSpoken:
            opts.track = Track::NonSpoken;
            build_non_spoken_options(opts);
            if (state_.ns.n_decode >= 1) {
                opts.add_framework(Sym::NonSpokenBudgetReached);
            }
            return opts;
        case Phase::Ended:
            return opts;
    }
    return opts;
}

bool FcFsm::can_end_session() const {
    return state_.phase == Phase::BetweenUnits
        && state_.stream == NonSpokenStream::None
        && state_.unit_index >= 0;
}

bool FcFsm::advance(Sym symbol, Actor actor) {
    return advance_impl(symbol, actor, nullptr);
}

bool FcFsm::advance(Sym symbol, Actor actor, Violation & violation) {
    return advance_impl(symbol, actor, &violation);
}

bool FcFsm::advance_impl(Sym symbol, Actor actor, Violation * violation) {
    const StepOptions opts = options();

    if (symbol == Sym::SessionEnd) {
        if (!can_end_session()) {
            if (violation != nullptr) {
                violation->code = "session_end_not_allowed";
                violation->message =
                    "cannot end session here (not between units, or an unclosed stream remains)";
            }
            return false;
        }
        state_.phase = Phase::Ended;
        return true;
    }

    const bool in_pool = actor == Actor::Any ? opts.all_has(symbol)
                       : actor == Actor::Model ? opts.model_has(symbol)
                                               : opts.framework_has(symbol);
    if (!in_pool) {
        if (tolerate_listen_during_open_turn_ &&
            actor != Actor::Framework &&
            symbol == Sym::Listen &&
            state_.phase == Phase::Spoken &&
            state_.turn_open) {
            if (violation != nullptr) {
                violation->code = "listen_before_spoken_turn_eos";
                violation->message =
                    "listen_before_spoken_turn_eos: " + state_label() +
                    " -- got LISTEN, turn treated as unfinished end";
            }
            state_.turn_open = false;
            state_.phase = Phase::SpokenDone;
            return true;
        }
        if (violation != nullptr) {
            violation->code = classify(symbol, opts, actor);
            std::ostringstream message;
            message << violation->code << ": " << state_label()
                    << " -- got " << symbol_name(symbol) << ", allowed [";
            bool first = true;
            auto append = [&](Sym item) {
                if (!first) message << ", ";
                message << symbol_name(item);
                first = false;
            };
            for (int i = 0; i < opts.model_count; ++i) append(opts.model[i]);
            for (int i = 0; i < opts.framework_count; ++i) append(opts.framework[i]);
            message << "]";
            violation->message = message.str();
        }
        return false;
    }

    switch (state_.phase) {
        case Phase::Spoken:
            advance_spoken(symbol);
            return true;
        case Phase::NonSpoken:
            advance_non_spoken(symbol);
            return true;
        default:
            advance_frame(symbol);
            return true;
    }
}

bool FcFsm::feed(const std::vector<Sym> & symbols, Actor actor) {
    for (Sym symbol : symbols) {
        if (!advance(symbol, actor)) {
            return false;
        }
    }
    return true;
}

bool FcFsm::feed(const std::vector<Sym> & symbols, Actor actor, Violation & violation) {
    for (Sym symbol : symbols) {
        if (!advance(symbol, actor, violation)) {
            return false;
        }
    }
    return true;
}

void FcFsm::build_spoken_options(StepOptions & opts) const {
    switch (state_.spoken) {
        case SpokenStep::First:
            if (state_.turn_open) {
                opts.add_model(Sym::Speak);
            } else {
                opts.add_model(Sym::Listen);
                opts.add_model(Sym::Speak);
            }
            return;

        case SpokenStep::SpeakNoText:
            opts.add_model(Sym::Ordinary);
            opts.add_model(Sym::SpokenTurnEos);
            if (state_.turn_open_at_slot_start) {
                opts.add_model(Sym::TtsPad);
            }
            return;

        case SpokenStep::SpeakText:
            opts.add_model(Sym::Ordinary);
            opts.add_model(Sym::SpokenTurnEos);
            opts.add_model(Sym::SpokenSlotEos);
            return;

        case SpokenStep::AfterTurnEos:
        case SpokenStep::AfterPad:
            opts.add_model(Sym::SpokenSlotEos);
            return;
    }
}

void FcFsm::build_non_spoken_options(StepOptions & opts) const {
    if (state_.ns.open_stream != NonSpokenStream::None) {
        if (state_.ns.open_stream == NonSpokenStream::ToolCall && state_.stream_payload == 0) {
            opts.add_model(Sym::Ordinary);
            return;
        }
        opts.add_model(Sym::Ordinary);
        opts.add_model(state_.ns.open_stream == NonSpokenStream::Think ? Sym::ThinkEnd : Sym::ToolCallEnd);
        return;
    }

    if (state_.ns.first) {
        if (state_.eos_owed) {
            opts.add_model(Sym::NonSpokenEos);
        } else {
            opts.add_model(Sym::NoAction);
        }
        opts.add_model(Sym::ThinkStart);
        opts.add_model(Sym::ToolCallStart);
        return;
    }

    opts.add_model(Sym::NonSpokenEos);
    opts.add_model(Sym::ThinkStart);
    opts.add_model(Sym::ToolCallStart);
}

void FcFsm::advance_frame(Sym symbol) {
    switch (state_.phase) {
        case Phase::BeforeSystem:
            state_.phase = Phase::BetweenUnits;
            return;
        case Phase::BetweenUnits:
            if (symbol == Sym::UnitStart) {
                state_.unit_index += 1;
                state_.phase = Phase::UnitOpen;
            }
            return;
        case Phase::UnitOpen:
            state_.phase = Phase::Prefilled;
            return;
        case Phase::Prefilled:
            if (symbol == Sym::AiSpokenSlotStart) {
                state_.spoken = SpokenStep::First;
                state_.turn_open_at_slot_start = state_.turn_open;
                state_.phase = Phase::Spoken;
            }
            return;
        case Phase::SpokenDone:
            if (symbol == Sym::AiSpokenSlotEnd) {
                state_.phase = Phase::SpokenClosed;
            }
            return;
        case Phase::SpokenClosed:
            if (symbol == Sym::AiNonSpokenSlotStart) {
                state_.ns = SlotLocal();
                state_.ns.open_stream = state_.stream;
                state_.phase = Phase::NonSpoken;
            }
            return;
        case Phase::NonSpokenDone:
            if (symbol == Sym::AiNonSpokenSlotEnd) {
                state_.phase = Phase::NonSpokenClosed;
            }
            return;
        case Phase::NonSpokenClosed:
            if (symbol == Sym::UnitEnd) {
                state_.phase = Phase::BetweenUnits;
            }
            return;
        default:
            return;
    }
}

void FcFsm::advance_spoken(Sym symbol) {
    if (symbol == Sym::Ordinary) {
        state_.spoken = SpokenStep::SpeakText;
        return;
    }
    if (symbol == Sym::TtsPad) {
        state_.spoken = SpokenStep::AfterPad;
        return;
    }
    if (symbol == Sym::Listen || symbol == Sym::SpokenSlotEos) {
        state_.phase = Phase::SpokenDone;
        return;
    }
    if (symbol == Sym::Speak) {
        state_.turn_open = true;
        state_.spoken = SpokenStep::SpeakNoText;
        return;
    }
    if (symbol == Sym::SpokenTurnEos) {
        state_.turn_open = false;
        state_.spoken = SpokenStep::AfterTurnEos;
    }
}

void FcFsm::advance_non_spoken(Sym symbol) {
    SlotLocal & ns = state_.ns;

    if (symbol == Sym::NonSpokenBudgetReached) {
        state_.stream = ns.open_stream;
        state_.eos_owed = (ns.open_stream == NonSpokenStream::None);
        if (ns.open_stream == NonSpokenStream::None) {
            state_.stream_payload = 0;
        }
        state_.phase = Phase::NonSpokenDone;
        return;
    }

    ns.first = false;
    ns.n_decode += 1;

    if (symbol == Sym::NoAction || symbol == Sym::NonSpokenEos) {
        state_.stream = NonSpokenStream::None;
        state_.stream_payload = 0;
        state_.eos_owed = false;
        state_.phase = Phase::NonSpokenDone;
        return;
    }
    if (is_opener(symbol)) {
        ns.open_stream = stream_of_opener(symbol);
        state_.stream_payload = 0;
        state_.eos_owed = false;
        return;
    }
    if (is_closer(symbol)) {
        ns.open_stream = NonSpokenStream::None;
        ns.closed += 1;
        state_.stream = NonSpokenStream::None;
        state_.stream_payload = 0;
        state_.eos_owed = false;
        return;
    }
    if (symbol == Sym::Ordinary) {
        state_.stream_payload += 1;
    }
}

std::string FcFsm::classify(Sym symbol, const StepOptions & opts, Actor actor) const {
    if (actor == Actor::Model && opts.framework_has(symbol)) {
        return "framework_token_by_model";
    }
    if (actor == Actor::Framework && opts.model_has(symbol)) {
        return "model_token_by_framework";
    }
    if (symbol == Sym::UnknownControl) {
        return "special_without_semantic_key";
    }
    if (state_.phase == Phase::Spoken) {
        if (symbol == Sym::Listen && state_.turn_open) {
            return "listen_during_open_turn";
        }
        if (symbol == Sym::TtsPad) {
            if (state_.spoken == SpokenStep::First) {
                return "tts_pad_without_speak";
            }
            if (!state_.turn_open_at_slot_start) {
                return "tts_pad_at_turn_start";
            }
        }
    }
    if (state_.phase == Phase::NonSpoken) {
        const SlotLocal & ns = state_.ns;
        if (symbol == Sym::Ordinary && ns.open_stream == NonSpokenStream::None) {
            return "ordinary_before_opener";
        }
        if (is_opener(symbol) && ns.open_stream != NonSpokenStream::None) {
            return "stream_opened_before_close";
        }
        if (is_closer(symbol) && (ns.open_stream == NonSpokenStream::None || !is_closer_of(symbol, ns.open_stream))) {
            return "end_without_stream";
        }
    }
    return "not_allowed";
}

FsmSnapshot FcFsm::snapshot() const {
    FsmSnapshot out;
    out.phase = state_.phase;
    out.unit_index = state_.unit_index;
    out.turn_open = state_.turn_open;
    out.stream = state_.stream;
    out.stream_payload = state_.stream_payload;
    out.eos_owed = state_.eos_owed;
    out.spoken = state_.spoken;
    return out;
}

std::string FcFsm::state_label() const {
    std::ostringstream out;
    out << phase_name(state_.phase);
    if (state_.phase == Phase::Spoken) {
        out << "/spoken=";
        switch (state_.spoken) {
            case SpokenStep::First:        out << "first"; break;
            case SpokenStep::SpeakNoText:  out << "speak_no_text"; break;
            case SpokenStep::SpeakText:    out << "speak_text"; break;
            case SpokenStep::AfterTurnEos: out << "after_turn_eos"; break;
            case SpokenStep::AfterPad:     out << "after_pad"; break;
        }
    }
    if (state_.phase == Phase::NonSpoken) {
        out << "/stream=";
        switch (state_.ns.open_stream) {
            case NonSpokenStream::None:     out << "none"; break;
            case NonSpokenStream::Think:    out << "think"; break;
            case NonSpokenStream::ToolCall: out << "tool_call"; break;
        }
        out << "/first=" << (state_.ns.first ? 1 : 0)
            << "/decode=" << state_.ns.n_decode
            << "/closed=" << state_.ns.closed;
    }
    if (state_.turn_open) out << "/turn_open";
    if (state_.stream != NonSpokenStream::None) out << "/carry_stream";
    if (state_.eos_owed) out << "/eos_owed";
    return out.str();
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

FsmTokenFeeder::FsmTokenFeeder(const TokenIdTable & ids, FcFsm & fsm,
                               std::function<bool(int32_t)> is_ordinary)
    : ids_(ids), fsm_(fsm), is_ordinary_(std::move(is_ordinary)) {}

void FsmTokenFeeder::reset() {
    pos_ = 0;
    system_done_ = false;
    in_unit_prefill_ = false;
}

bool FsmTokenFeeder::sync(const std::vector<int32_t> & output_ids) {
    return sync_impl(output_ids, nullptr);
}

bool FsmTokenFeeder::sync(const std::vector<int32_t> & output_ids, Violation & violation) {
    return sync_impl(output_ids, &violation);
}

bool FsmTokenFeeder::sync_impl(const std::vector<int32_t> & output_ids, Violation * violation) {
    const int32_t unit_start = token_id(ids_, Sym::UnitStart);
    const int32_t spoken_start = token_id(ids_, Sym::AiSpokenSlotStart);
    const size_t n = output_ids.size();

    while (pos_ < n) {
        const int32_t token = output_ids[pos_];

        if (!system_done_) {
            if (token != unit_start) {
                pos_ += 1;
                continue;
            }
            if (!fsm_.advance_impl(Sym::SystemPrefill, Actor::Any, violation)) {
                return false;
            }
            system_done_ = true;
        }

        if (in_unit_prefill_) {
            if (token != spoken_start) {
                pos_ += 1;
                continue;
            }
            if (!fsm_.advance_impl(Sym::UnitPrefill, Actor::Any, violation)) {
                return false;
            }
            in_unit_prefill_ = false;
        }

        const Sym symbol = symbol_of(ids_, token, is_ordinary_);
        if (symbol == Sym::UnknownControl) {
            if (violation != nullptr) {
                violation->code = "special_without_semantic_key";
                violation->message = "token is a non-protocol control token: " + std::to_string(token);
            }
            return false;
        }
        if (!fsm_.advance_impl(symbol, Actor::Any, violation)) {
            return false;
        }
        pos_ += 1;
        if (token == unit_start) {
            in_unit_prefill_ = true;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

MaskSpec mask_spec(const TokenIdTable & ids, const StepOptions & options) {
    MaskSpec out;
    for (int i = 0; i < options.model_count; ++i) {
        const Sym symbol = options.model[i];
        if (symbol == Sym::Ordinary) {
            out.allow_ordinary = true;
            continue;
        }
        const int32_t value = token_id(ids, symbol);
        if (value >= 0) {
            out.allowed_ids.push_back(value);
        }
    }
    std::sort(out.allowed_ids.begin(), out.allowed_ids.end());
    out.allowed_ids.erase(std::unique(out.allowed_ids.begin(), out.allowed_ids.end()),
                          out.allowed_ids.end());

    for (int i = 0; i < kTokenCount; ++i) {
        const int32_t value = ids[i];
        if (value >= 0 && !std::binary_search(out.allowed_ids.begin(), out.allowed_ids.end(), value)) {
            out.banned_protocol_ids.push_back(value);
        }
    }
    return out;
}

std::optional<int32_t> forced_token_id(const TokenIdTable & ids, const StepOptions & options) {
    const auto forced = options.forced();
    if (!forced || forced->second != Actor::Model) {
        return std::nullopt;
    }
    const int32_t value = token_id(ids, forced->first);
    if (value < 0) {
        return std::nullopt;
    }
    return value;
}

void apply_logit_mask(float * logits, int n_vocab, const MaskSpec & mask,
                      const std::vector<int32_t> & control_ids) {
    if (logits == nullptr || n_vocab <= 0) {
        return;
    }

    auto allowed = [&](int32_t id) {
        return std::find(mask.allowed_ids.begin(), mask.allowed_ids.end(), id)
            != mask.allowed_ids.end();
    };

    if (!mask.allow_ordinary) {
        for (int i = 0; i < n_vocab; ++i) {
            if (!allowed(i)) {
                logits[i] = kNegInf;
            }
        }
        return;
    }

    for (int32_t id : mask.banned_protocol_ids) {
        if (id >= 0 && id < n_vocab) {
            logits[id] = kNegInf;
        }
    }
    for (int32_t id : control_ids) {
        if (id >= 0 && id < n_vocab && !allowed(id)) {
            logits[id] = kNegInf;
        }
    }
}

std::optional<int32_t> prepare_logits(const TokenIdTable & ids, const StepOptions & options,
                                      const std::vector<int32_t> & control_ids,
                                      float * logits, int n_vocab) {
    if (auto forced = forced_token_id(ids, options)) {
        return forced;
    }
    apply_logit_mask(logits, n_vocab, mask_spec(ids, options), control_ids);
    return std::nullopt;
}

}  // namespace fc
}  // namespace omni
