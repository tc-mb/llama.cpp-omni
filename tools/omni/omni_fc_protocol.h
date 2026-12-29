#pragma once

// ============================================================================
//
//     <|non_spoken_budget_reached|>；
//
//
// ============================================================================

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace omni {
namespace fc {

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

enum class Sym : int {
    UnknownControl = -5,
    Ordinary       = -4,
    SystemPrefill  = -3,
    UnitPrefill    = -2,
    SessionEnd     = -1,

    UnitStart = 0,
    UnitEnd,
    UserVideoSlotStart,
    UserVideoSlotEnd,
    UserAudioSlotStart,
    UserAudioSlotEnd,
    InputEventSlotStart,
    InputEventSlotEnd,
    ToolResponseEventStart,
    ToolResponseEventEnd,
    StandaloneEventStart,
    StandaloneEventEnd,
    ToolCallIdStart,
    ToolCallIdEnd,
    ToolStarted,
    EventBudgetReached,
    ToolResponseStreaming,
    AiSpokenSlotStart,
    AiSpokenSlotEnd,
    Listen,
    Speak,
    SpokenSlotEos,
    SpokenTurnEos,
    TtsPad,
    AiNonSpokenSlotStart,
    AiNonSpokenSlotEnd,
    NoAction,
    ThinkStart,
    ThinkEnd,
    ToolCallStart,
    ToolCallEnd,
    NonSpokenEos,
    NonSpokenBudgetReached,
    NonSpokenHold,
    NonSpokenAbort,
    ToolResponseStart,
    ToolResponseEnd,
    ImStart,
    ImEnd,
    AudioStart,
    AudioEnd,

    TokenCount,
};

constexpr int kTokenCount = static_cast<int>(Sym::TokenCount);

inline bool is_token(Sym symbol) { return static_cast<int>(symbol) >= 0; }

const char * symbol_name(Sym symbol);

const char * token_literal(Sym symbol);

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

using TokenIdTable = std::array<int32_t, kTokenCount>;

inline int32_t token_id(const TokenIdTable & ids, Sym symbol) {
    return is_token(symbol) ? ids[static_cast<int>(symbol)] : -1;
}

inline TokenIdTable empty_token_ids() {
    TokenIdTable ids{};
    ids.fill(-1);
    return ids;
}

Sym symbol_of(const TokenIdTable & ids, int32_t token_id,
              const std::function<bool(int32_t)> & is_ordinary = {});

std::vector<Sym> missing_tokens(const TokenIdTable & ids);

using TokenLookup = std::function<int32_t(const char * text)>;

bool resolve_token_ids(const TokenLookup & lookup, TokenIdTable & out);

bool resolve_token_ids(const TokenLookup & lookup, TokenIdTable & out,
                       std::vector<Sym> & missing);

// ---------------------------------------------------------------------------
// FSM
// ---------------------------------------------------------------------------

enum class Actor { Model, Framework, Any };
enum class Track { Frame, Spoken, NonSpoken };

enum class Phase {
    BeforeSystem,
    BetweenUnits,
    UnitOpen,
    Prefilled,
    Spoken,
    SpokenDone,
    SpokenClosed,
    NonSpoken,
    NonSpokenDone,
    NonSpokenClosed,
    Ended,
};

enum class SpokenStep { First, SpeakNoText, SpeakText, AfterTurnEos, AfterPad };
enum class NonSpokenStream { None, Think, ToolCall };

const char * phase_name(Phase phase);
const char * track_name(Track track);

// Sym::SystemPrefill、Sym::UnitPrefill。
struct StepOptions {
    static constexpr int kMaxModelOptions = 3;
    static constexpr int kMaxFrameworkOptions = 1;

    Track track = Track::Frame;
    Sym model[kMaxModelOptions] = {Sym::Ordinary, Sym::Ordinary, Sym::Ordinary};
    int model_count = 0;
    Sym framework[kMaxFrameworkOptions] = {Sym::Ordinary};
    int framework_count = 0;

    void add_model(Sym symbol);
    void add_framework(Sym symbol);

    bool model_has(Sym symbol) const;
    bool framework_has(Sym symbol) const;
    bool all_has(Sym symbol) const;

    size_t size() const { return static_cast<size_t>(model_count + framework_count); }

    std::optional<std::pair<Sym, Actor>> forced() const;
};

struct Violation {
    std::string code;
    std::string message;
};

struct FsmSnapshot {
    Phase phase = Phase::BeforeSystem;
    int unit_index = -1;
    bool turn_open = false;
    NonSpokenStream stream = NonSpokenStream::None;
    int stream_payload = 0;
    bool eos_owed = false;
    SpokenStep spoken = SpokenStep::First;
};

class FcFsm {
public:
    FcFsm();

    StepOptions options() const;
    bool        can_end_session() const;

    void set_tolerate_listen_during_open_turn(bool enabled) {
        tolerate_listen_during_open_turn_ = enabled;
    }
    bool tolerate_listen_during_open_turn() const {
        return tolerate_listen_during_open_turn_;
    }

    bool advance(Sym symbol, Actor actor);
    bool advance(Sym symbol, Actor actor, Violation & violation);
    bool advance(Sym symbol) { return advance(symbol, Actor::Any); }
    bool advance(Sym symbol, Violation & violation) {
        return advance(symbol, Actor::Any, violation);
    }

    bool feed(const std::vector<Sym> & symbols, Actor actor);
    bool feed(const std::vector<Sym> & symbols, Actor actor, Violation & violation);

    FsmSnapshot snapshot() const;
    std::string state_label() const;

private:
    bool advance_impl(Sym symbol, Actor actor, Violation * violation);
    friend class FsmTokenFeeder;

    struct SlotLocal {
        bool first = true;
        NonSpokenStream open_stream = NonSpokenStream::None;
        int closed = 0;
        int n_decode = 0;
    };
    struct State {
        Phase phase = Phase::BeforeSystem;
        int unit_index = -1;
        bool turn_open = false;
        NonSpokenStream stream = NonSpokenStream::None;
        int stream_payload = 0;
        bool eos_owed = false;
        SpokenStep spoken = SpokenStep::First;
        bool turn_open_at_slot_start = false;
        SlotLocal ns;
    };

    void        build_spoken_options(StepOptions & opts) const;
    void        build_non_spoken_options(StepOptions & opts) const;
    void        advance_frame(Sym symbol);
    void        advance_spoken(Sym symbol);
    void        advance_non_spoken(Sym symbol);
    std::string classify(Sym symbol, const StepOptions & opts, Actor actor) const;

    State state_;
    bool  tolerate_listen_during_open_turn_ = false;
};

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

class FsmTokenFeeder {
public:
    FsmTokenFeeder(const TokenIdTable & ids, FcFsm & fsm,
                   std::function<bool(int32_t)> is_ordinary = {});

    bool sync(const std::vector<int32_t> & output_ids);
    bool sync(const std::vector<int32_t> & output_ids, Violation & violation);

    size_t pos() const { return pos_; }
    void   reset();

private:
    bool sync_impl(const std::vector<int32_t> & output_ids, Violation * violation);

    const TokenIdTable & ids_;
    FcFsm &              fsm_;
    std::function<bool(int32_t)> is_ordinary_;
    size_t               pos_ = 0;
    bool                 system_done_ = false;
    bool                 in_unit_prefill_ = false;
};

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

struct MaskSpec {
    bool                 allow_ordinary = false;
    std::vector<int32_t> allowed_ids;
    std::vector<int32_t> banned_protocol_ids;
};

MaskSpec mask_spec(const TokenIdTable & ids, const StepOptions & options);

std::optional<int32_t> forced_token_id(const TokenIdTable & ids, const StepOptions & options);

void apply_logit_mask(float * logits, int n_vocab, const MaskSpec & mask,
                      const std::vector<int32_t> & control_ids);

std::optional<int32_t> prepare_logits(const TokenIdTable & ids, const StepOptions & options,
                                      const std::vector<int32_t> & control_ids,
                                      float * logits, int n_vocab);

}  // namespace fc
}  // namespace omni
