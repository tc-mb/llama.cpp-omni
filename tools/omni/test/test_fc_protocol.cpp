//
//

#include "omni_fc.h"
#include "omni_fc_protocol.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omni::fc;

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<Sym> sorted(std::vector<Sym> symbols) {
    std::sort(symbols.begin(), symbols.end(),
              [](Sym a, Sym b) { return static_cast<int>(a) < static_cast<int>(b); });
    return symbols;
}

std::vector<Sym> model_symbols(const StepOptions & opts) {
    return std::vector<Sym>(opts.model, opts.model + opts.model_count);
}

std::vector<Sym> framework_symbols(const StepOptions & opts) {
    return std::vector<Sym>(opts.framework, opts.framework + opts.framework_count);
}

std::vector<std::string> sorted_names(const std::vector<Sym> & symbols) {
    std::vector<std::string> out;
    out.reserve(symbols.size());
    for (Sym symbol : symbols) out.emplace_back(symbol_name(symbol));
    std::sort(out.begin(), out.end());
    return out;
}

void check_options(const FcFsm & fsm, Track track,
                   const std::vector<Sym> & model,
                   const std::vector<Sym> & framework,
                   const std::string & label) {
    const StepOptions opts = fsm.options();
    require(opts.track == track,
            label + ": track mismatch: got " + track_name(opts.track)
                + ", want " + track_name(track));
    require(sorted_names(model_symbols(opts)) == sorted_names(sorted(model)),
            label + ": model options mismatch");
    require(sorted_names(framework_symbols(opts)) == sorted_names(sorted(framework)),
            label + ": framework options mismatch");
}

void check_forced(const FcFsm & fsm, Sym expected_symbol, Actor expected_actor,
                  const std::string & label) {
    const auto forced = fsm.options().forced();
    require(forced.has_value(), label + ": expected a forced option");
    require(forced->first == expected_symbol,
            label + ": forced symbol mismatch: got " + symbol_name(forced->first)
                + ", want " + symbol_name(expected_symbol));
    require(forced->second == expected_actor, label + ": forced actor mismatch");
}

void check_no_forced(const FcFsm & fsm, const std::string & label) {
    require(!fsm.options().forced().has_value(), label + ": unexpected forced option");
}

void check_violation(FcFsm & fsm, Sym symbol, Actor actor,
                     const std::string & expected_code, const std::string & label) {
    Violation violation;
    const bool ok = fsm.advance(symbol, actor, violation);
    require(!ok, label + ": expected violation `" + expected_code + "`, but advance succeeded");
    require(violation.code == expected_code,
            label + ": violation code mismatch: got `" + violation.code
                + "`, want `" + expected_code + "`");
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

const std::map<std::string, int32_t> & o5_literals() {
    static const std::map<std::string, int32_t> table = {
        {"<unit>", 248094},                       {"</unit>", 248095},
        {"<user_video_slot>", 248144},            {"</user_video_slot>", 248145},
        {"<user_audio_slot>", 248146},            {"</user_audio_slot>", 248147},
        {"<input_event_slot>", 248148},           {"</input_event_slot>", 248149},
        {"<tool_response_event>", 248150},        {"</tool_response_event>", 248151},
        {"<tool_call_id>", 248152},               {"</tool_call_id>", 248153},
        {"<|tool_started|>", 248154},             {"<|event_budget_reached|>", 248155},
        {"<|tool_response_streaming|>", 248156},  {"<standalone_event>", 248157},
        {"</standalone_event>", 248158},          {"<ai_spoken_slot>", 248159},
        {"</ai_spoken_slot>", 248160},            {"<|listen|>", 248102},
        {"<|speak|>", 248103},                    {"<|chunk_eos|>", 248114},
        {"<|turn_eos|>", 248143},                 {"<|tts_pad|>", 248117},
        {"<ai_non_spoken_slot>", 248161},         {"</ai_non_spoken_slot>", 248162},
        {"<|no_action|>", 248163},                {"<think>", 248068},
        {"</think>", 248069},                     {"<tool_call>", 248058},
        {"</tool_call>", 248059},                 {"<|non_spoken_eos|>", 248164},
        {"<|non_spoken_budget_reached|>", 248165}, {"<|non_spoken_hold|>", 248166},
        {"<|non_spoken_abort|>", 248167},         {"<tool_response>", 248066},
        {"</tool_response>", 248067},             {"<|im_start|>", 248045},
        {"<|im_end|>", 248046},                   {"<|audio_start|>", 248070},
        {"<|audio_end|>", 248071},
    };
    return table;
}

TokenIdTable make_ids() {
    TokenIdTable ids = empty_token_ids();
    const auto & table = o5_literals();
    std::vector<Sym> missing;
    require(resolve_token_ids(
                [&](const char * literal) {
                    const auto it = table.find(literal);
                    return it == table.end() ? int32_t(-1) : it->second;
                },
                ids, missing),
            "resolve_token_ids failed for " + std::to_string(missing.size()) + " literals");
    return ids;
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

void test_token_ids() {
    const TokenIdTable ids = make_ids();
    require(token_id(ids, Sym::UnitStart) == 248094, "unit start id");
    require(token_id(ids, Sym::AiSpokenSlotStart) == 248159, "ai spoken slot start id");
    require(token_id(ids, Sym::SpokenSlotEos) == 248114,
            "spoken_slot_eos must use <|chunk_eos|>");
    require(token_id(ids, Sym::SpokenTurnEos) == 248143,
            "spoken_turn_eos must use <|turn_eos|>");
    require(std::string(token_literal(Sym::SpokenSlotEos)) == "<|chunk_eos|>",
            "spoken_slot_eos literal");
    require(missing_tokens(ids).empty(), "no missing tokens");

    TokenIdTable broken = empty_token_ids();
    std::vector<Sym> missing;
    require(!resolve_token_ids([](const char *) { return int32_t(-1); }, broken, missing),
            "empty lookup must fail");
    require(missing.size() == static_cast<size_t>(kTokenCount), "all tokens missing");

    require(symbol_of(ids, 248094) == Sym::UnitStart, "symbol_of unit start");
    require(symbol_of(ids, 100) == Sym::Ordinary, "symbol_of ordinary");
    require(symbol_of(ids, 243000, [](int32_t id) { return id != 243000; })
                == Sym::UnknownControl,
            "non-protocol control must be UNKNOWN_CONTROL");
}

void feed_framework(FcFsm & fsm, Sym symbol, const std::string & label) {
    Violation violation;
    require(fsm.advance(symbol, Actor::Framework, violation),
            label + ": " + violation.code + " " + violation.message);
}

void feed_model(FcFsm & fsm, Sym symbol, const std::string & label) {
    Violation violation;
    require(fsm.advance(symbol, Actor::Model, violation),
            label + ": " + violation.code + " " + violation.message);
}

void open_unit(FcFsm & fsm, const std::string & label) {
    if (label == "first unit") {
        feed_framework(fsm, Sym::SystemPrefill, label);
    }
    feed_framework(fsm, Sym::UnitStart, label);
    feed_framework(fsm, Sym::UnitPrefill, label);
    feed_framework(fsm, Sym::AiSpokenSlotStart, label);
}

void close_unit_after_no_action(FcFsm & fsm, const std::string & label) {
    feed_framework(fsm, Sym::AiSpokenSlotEnd, label);
    feed_framework(fsm, Sym::AiNonSpokenSlotStart, label);
    feed_model(fsm, Sym::NoAction, label);
    feed_framework(fsm, Sym::AiNonSpokenSlotEnd, label);
    feed_framework(fsm, Sym::UnitEnd, label);
}

void test_listen_unit() {
    FcFsm fsm;
    check_options(fsm, Track::Frame, {}, {Sym::SystemPrefill}, "before system");
    check_forced(fsm, Sym::SystemPrefill, Actor::Framework, "before system forced");

    feed_framework(fsm, Sym::SystemPrefill, "system");
    check_options(fsm, Track::Frame, {}, {Sym::UnitStart}, "between units");
    check_forced(fsm, Sym::UnitStart, Actor::Framework, "between units forced");

    feed_framework(fsm, Sym::UnitStart, "unit start");
    check_options(fsm, Track::Frame, {}, {Sym::UnitPrefill}, "unit open");
    feed_framework(fsm, Sym::UnitPrefill, "unit prefill");
    check_options(fsm, Track::Frame, {}, {Sym::AiSpokenSlotStart}, "prefilled");
    feed_framework(fsm, Sym::AiSpokenSlotStart, "spoken start");

    check_options(fsm, Track::Spoken, {Sym::Listen, Sym::Speak}, {}, "spoken first");
    check_no_forced(fsm, "spoken first");

    feed_model(fsm, Sym::Listen, "listen");
    check_options(fsm, Track::Frame, {}, {Sym::AiSpokenSlotEnd}, "spoken done");
    feed_framework(fsm, Sym::AiSpokenSlotEnd, "spoken end");
    feed_framework(fsm, Sym::AiNonSpokenSlotStart, "non spoken start");
    check_options(fsm, Track::NonSpoken,
                  {Sym::NoAction, Sym::ThinkStart, Sym::ToolCallStart}, {}, "non spoken first");
    feed_model(fsm, Sym::NoAction, "no action");
    check_options(fsm, Track::Frame, {}, {Sym::AiNonSpokenSlotEnd}, "non spoken done");
    feed_framework(fsm, Sym::AiNonSpokenSlotEnd, "non spoken end");
    feed_framework(fsm, Sym::UnitEnd, "unit end");
    require(fsm.can_end_session(), "can end session between units");
    check_options(fsm, Track::Frame, {}, {Sym::UnitStart}, "back to between units");
}

void test_speak_turn() {
    FcFsm fsm;
    open_unit(fsm, "first unit");

    feed_model(fsm, Sym::Speak, "speak");
    check_options(fsm, Track::Spoken, {Sym::Ordinary, Sym::SpokenTurnEos}, {}, "speak no text");
    require(fsm.snapshot().turn_open, "turn must be open after speak");

    feed_model(fsm, Sym::Ordinary, "text");
    check_options(fsm, Track::Spoken,
                  {Sym::Ordinary, Sym::SpokenTurnEos, Sym::SpokenSlotEos}, {}, "speak text");

    feed_model(fsm, Sym::SpokenTurnEos, "turn eos");
    check_options(fsm, Track::Spoken, {Sym::SpokenSlotEos}, {}, "after turn eos");
    check_forced(fsm, Sym::SpokenSlotEos, Actor::Model, "after turn eos forced");

    feed_model(fsm, Sym::SpokenSlotEos, "slot eos");
    check_options(fsm, Track::Frame, {}, {Sym::AiSpokenSlotEnd}, "spoken done");
}

void test_tts_pad() {
    FcFsm fsm;
    open_unit(fsm, "first unit");
    feed_model(fsm, Sym::Speak, "speak");
    feed_model(fsm, Sym::Ordinary, "text");
    feed_model(fsm, Sym::SpokenSlotEos, "slot eos");
    close_unit_after_no_action(fsm, "unit 1");

    feed_framework(fsm, Sym::UnitStart, "unit 2");
    feed_framework(fsm, Sym::UnitPrefill, "unit 2");
    feed_framework(fsm, Sym::AiSpokenSlotStart, "unit 2");
    check_options(fsm, Track::Spoken, {Sym::Speak}, {}, "unit 2 first");
    feed_model(fsm, Sym::Speak, "speak");
    check_options(fsm, Track::Spoken,
                  {Sym::Ordinary, Sym::SpokenTurnEos, Sym::TtsPad}, {}, "after speak");
    feed_model(fsm, Sym::TtsPad, "pad");
    check_options(fsm, Track::Spoken, {Sym::SpokenSlotEos}, {}, "after pad");
    check_forced(fsm, Sym::SpokenSlotEos, Actor::Model, "pad forced slot eos");
}

void test_non_spoken_streams_and_budget() {
    FcFsm fsm;
    open_unit(fsm, "first unit");
    feed_model(fsm, Sym::Listen, "listen");
    feed_framework(fsm, Sym::AiSpokenSlotEnd, "spoken end");
    feed_framework(fsm, Sym::AiNonSpokenSlotStart, "non spoken start");
    feed_model(fsm, Sym::ToolCallStart, "tool call start");
    check_options(fsm, Track::NonSpoken, {Sym::Ordinary}, {Sym::NonSpokenBudgetReached},
                  "empty tool call");
    feed_model(fsm, Sym::Ordinary, "tool arg");
    check_options(fsm, Track::NonSpoken, {Sym::Ordinary, Sym::ToolCallEnd},
                  {Sym::NonSpokenBudgetReached}, "tool call body");

    feed_framework(fsm, Sym::NonSpokenBudgetReached, "budget mid stream");
    feed_framework(fsm, Sym::AiNonSpokenSlotEnd, "non spoken end");
    feed_framework(fsm, Sym::UnitEnd, "unit end");
    feed_framework(fsm, Sym::UnitStart, "next unit");
    feed_framework(fsm, Sym::UnitPrefill, "next unit");
    feed_framework(fsm, Sym::AiSpokenSlotStart, "next unit");
    feed_model(fsm, Sym::Listen, "next listen");
    feed_framework(fsm, Sym::AiSpokenSlotEnd, "next spoken end");
    feed_framework(fsm, Sym::AiNonSpokenSlotStart, "next non spoken start");
    check_options(fsm, Track::NonSpoken, {Sym::Ordinary, Sym::ToolCallEnd}, {},
                  "carried tool call");
    feed_model(fsm, Sym::ToolCallEnd, "close carried tool call");
    check_options(fsm, Track::NonSpoken,
                  {Sym::NonSpokenEos, Sym::ThinkStart, Sym::ToolCallStart},
                  {Sym::NonSpokenBudgetReached}, "after close");

    FcFsm owed;
    open_unit(owed, "first unit");
    feed_model(owed, Sym::Listen, "listen");
    feed_framework(owed, Sym::AiSpokenSlotEnd, "spoken end");
    feed_framework(owed, Sym::AiNonSpokenSlotStart, "non spoken start");
    feed_model(owed, Sym::ThinkStart, "think");
    feed_model(owed, Sym::ThinkEnd, "think end");
    feed_framework(owed, Sym::NonSpokenBudgetReached, "budget after close");
    feed_framework(owed, Sym::AiNonSpokenSlotEnd, "non spoken end");
    feed_framework(owed, Sym::UnitEnd, "unit end");
    feed_framework(owed, Sym::UnitStart, "next unit");
    feed_framework(owed, Sym::UnitPrefill, "next unit");
    feed_framework(owed, Sym::AiSpokenSlotStart, "next unit");
    feed_model(owed, Sym::Listen, "next listen");
    feed_framework(owed, Sym::AiSpokenSlotEnd, "next spoken end");
    feed_framework(owed, Sym::AiNonSpokenSlotStart, "next non spoken start");
    check_options(owed, Track::NonSpoken,
                  {Sym::NonSpokenEos, Sym::ThinkStart, Sym::ToolCallStart}, {}, "eos owed");
    require(owed.snapshot().eos_owed, "eos_owed must be set");
}

void test_violations() {
    FcFsm fsm;
    open_unit(fsm, "first unit");
    feed_model(fsm, Sym::Speak, "speak");
    feed_model(fsm, Sym::Ordinary, "text");
    check_violation(fsm, Sym::Listen, Actor::Model, "listen_during_open_turn", "listen in turn");

    FcFsm non_spoken;
    open_unit(non_spoken, "first unit");
    feed_model(non_spoken, Sym::Listen, "listen");
    feed_framework(non_spoken, Sym::AiSpokenSlotEnd, "spoken end");
    feed_framework(non_spoken, Sym::AiNonSpokenSlotStart, "non spoken start");
    check_violation(non_spoken, Sym::Ordinary, Actor::Model, "ordinary_before_opener",
                    "ordinary before opener");
    check_violation(non_spoken, Sym::ThinkEnd, Actor::Model, "end_without_stream",
                    "close without opener");

    FcFsm actor_mismatch;
    open_unit(actor_mismatch, "first unit");
    check_violation(actor_mismatch, Sym::Speak, Actor::Framework, "model_token_by_framework",
                    "speak by framework");
    check_violation(actor_mismatch, Sym::Listen, Actor::Framework, "model_token_by_framework",
                    "listen by framework");

    FcFsm pad_first;
    open_unit(pad_first, "first unit");
    check_violation(pad_first, Sym::TtsPad, Actor::Model, "tts_pad_without_speak",
                    "pad before speak");

    FcFsm pad_turn_start;
    open_unit(pad_turn_start, "first unit");
    feed_model(pad_turn_start, Sym::Speak, "speak");
    check_violation(pad_turn_start, Sym::TtsPad, Actor::Model, "tts_pad_at_turn_start",
                    "pad at turn first unit");
}

void test_constrained_decoding() {
    FcFsm fsm;
    open_unit(fsm, "first unit");
    StepOptions opts = fsm.options();
    MaskSpec mask = mask_spec(make_ids(), opts);
    require(!mask.allow_ordinary, "spoken first must not allow ordinary");
    require(mask.allowed_ids == std::vector<int32_t>({248102, 248103}),
            "spoken first allowed ids must be listen/speak");

    feed_model(fsm, Sym::Speak, "speak");
    feed_model(fsm, Sym::Ordinary, "text");
    opts = fsm.options();
    mask = mask_spec(make_ids(), opts);
    require(mask.allow_ordinary, "speak text must allow ordinary");
    require(mask.allowed_ids == std::vector<int32_t>({248114, 248143}),
            "speak text special ids must be slot_eos/turn_eos");

    feed_model(fsm, Sym::SpokenTurnEos, "turn eos");
    const auto forced = forced_token_id(make_ids(), fsm.options());
    require(forced.has_value(), "slot_eos must be forced");
    require(*forced == 248114, "forced slot_eos id");

    std::vector<float> logits = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    MaskSpec narrow;
    narrow.allowed_ids = {3, 7};
    apply_logit_mask(logits.data(), static_cast<int>(logits.size()), narrow, {3, 7, 9});
    require(logits[3] == 4.0f && logits[7] == 8.0f, "allowed logits must keep their values");
    require(std::isinf(logits[0]) && logits[0] < 0, "disallowed logits must be -inf");

    std::vector<float> wide(10, 1.0f);
    MaskSpec ordinary;
    ordinary.allow_ordinary = true;
    ordinary.allowed_ids = {7};
    apply_logit_mask(wide.data(), static_cast<int>(wide.size()), ordinary, {7, 9});
    require(wide[0] == 1.0f && wide[3] == 1.0f, "ordinary mask must keep ordinary tokens");
    require(std::isinf(wide[9]) && wide[9] < 0, "ordinary mask must ban other control tokens");
    require(wide[7] == 1.0f, "explicitly allowed control token must survive");

    FcFsm speaking;
    open_unit(speaking, "first unit");
    feed_model(speaking, Sym::Speak, "speak");
    feed_model(speaking, Sym::Ordinary, "text");
    const TokenIdTable ids = make_ids();
    const MaskSpec text_mask = mask_spec(ids, speaking.options());
    std::vector<float> full(248168, 1.0f);
    apply_logit_mask(full.data(), static_cast<int>(full.size()), text_mask, {});
    require(full[100] == 1.0f, "ordinary token kept");
    require(full[token_id(ids, Sym::SpokenSlotEos)] == 1.0f, "allowed slot_eos kept");
    require(full[token_id(ids, Sym::SpokenTurnEos)] == 1.0f, "allowed turn_eos kept");
    for (Sym banned : {Sym::ThinkStart, Sym::ToolCallStart, Sym::ToolResponseEnd, Sym::Listen, Sym::UnitEnd}) {
        const float value = full[token_id(ids, banned)];
        require(std::isinf(value) && value < 0,
                std::string("protocol token must be banned without control_ids: ") + symbol_name(banned));
    }
}

void test_token_feeder() {
    const TokenIdTable ids = make_ids();
    FcFsm fsm;
    FsmTokenFeeder feeder(ids, fsm);

    std::vector<int32_t> output = {
        248045, 248046,                                   // system prefill
        248094,                                           // <unit>
        248146, 555, 555, 555, 248147,                    // user audio slot
        248159,                                           // <ai_spoken_slot>
        248102,                                           // listen
        248160,                                           // </ai_spoken_slot>
        248161,                                           // <ai_non_spoken_slot>
        248163,                                           // <|no_action|>
        248162,                                           // </ai_non_spoken_slot>
        248095,                                           // </unit>
    };
    Violation violation;
    require(feeder.sync(output, violation),
            "feeder failed: " + violation.code + " " + violation.message);
    require(feeder.pos() == output.size(), "feeder must consume all tokens");
    require(fsm.snapshot().phase == Phase::BetweenUnits, "feeder final phase");
    require(fsm.snapshot().unit_index == 0, "feeder unit index");

    output.push_back(248103);  // <|speak|>
    require(!feeder.sync(output, violation), "feeder must reject <|speak|> between units");
    require(violation.code == "not_allowed",
            "unexpected violation code: " + violation.code);
}

std::vector<int32_t> fake_tokenize_chars(const std::string & text) {
    std::vector<int32_t> out;
    out.reserve(text.size());
    for (unsigned char ch : text) out.push_back(10000 + static_cast<int32_t>(ch));
    return out;
}

void test_input_events() {
    const TokenIdTable ids = make_ids();
    FcTokenizeFn tokenize = [](const std::string & text, std::vector<int32_t> & out) {
        out = fake_tokenize_chars(text);
        return true;
    };

    std::vector<int32_t> out;
    std::string error;
    require(fc_encode_input_events(ids, tokenize, {}, out, error), "empty events");
    require(out.empty(), "empty events must not write a slot");

    FcEvent started;
    started.type = FcEventType::ToolStarted;
    started.call_id = "t0";
    require(fc_encode_input_events(ids, tokenize, {started}, out, error), "tool started");
    std::vector<int32_t> expected = {
        248148,
        248150, 248152, 10000 + 't', 10000 + '0', 248153, 248154, 248151,
        248149,
    };
    require(out == expected, "tool_started encoding mismatch");

    FcEvent response;
    response.type = FcEventType::ToolResponse;
    response.call_id = "c1";
    response.content = "ok";
    FcEvent standalone;
    standalone.type = FcEventType::StandaloneEvent;
    standalone.content = "evt";
    require(fc_encode_input_events(ids, tokenize, {response, standalone}, out, error),
            "response + standalone");
    expected = {
        248148,
        248150, 248152, 10000 + 'c', 10000 + '1', 248153,
        248066, 10000 + 'o', 10000 + 'k', 248067, 248151,
        248157, 10000 + 'e', 10000 + 'v', 10000 + 't', 248158,
        248149,
    };
    require(out == expected, "response/standalone encoding mismatch");

    FcEvent bad;
    bad.type = FcEventType::ToolResponse;
    require(!fc_encode_input_events(ids, tokenize, {bad}, out, error), "missing call id");
    require(!error.empty(), "missing call id must report an error");
}

void test_ordinary_text_encoding() {
    const TokenIdTable ids = make_ids();

    std::vector<std::string> pieces;
    FcTokenizeFn recording = [&](const std::string & text, std::vector<int32_t> & out) {
        pieces.push_back(text);
        out = fake_tokenize_chars(text);
        return true;
    };
    std::vector<int32_t> out;
    std::string error;
    const std::string text = "a<think>b</tool_call><tool_response>";
    require(fc_encode_ordinary_text(ids, recording, text, out, error), "split encode: " + error);
    require(pieces == std::vector<std::string>({"a<think", ">b</tool_call", "><tool_response", ">"}),
            "split pieces");
    require(out == fake_tokenize_chars(text), "split result must equal per-char encoding of whole text");

    pieces.clear();
    require(fc_encode_ordinary_text(ids, recording, "plain <|im_end|> text", out, error), "no split");
    require(pieces.size() == 1, "text without USER_DEFINED literal is encoded in one call");

    require(fc_encode_ordinary_text(ids, recording, "", out, error) && out.empty(), "empty text");

    FcTokenizeFn llama_like = [&](const std::string & piece, std::vector<int32_t> & out_ids) {
        out_ids.clear();
        if (piece.find("<think>") != std::string::npos) out_ids.push_back(token_id(ids, Sym::ThinkStart));
        else out_ids = fake_tokenize_chars(piece);
        return true;
    };
    require(fc_encode_ordinary_text(ids, llama_like, "x<think>y", out, error),
            "split must keep the literal from matching: " + error);

    FcTokenizeFn wrong = [&](const std::string &, std::vector<int32_t> & out_ids) {
        out_ids = {token_id(ids, Sym::ImEnd)};
        return true;
    };
    require(!fc_encode_ordinary_text(ids, wrong, "<|im_end|>", out, error), "protocol id must be rejected");
    require(error.find("parse_special=false") != std::string::npos, "error mentions parse_special");

    FcEvent response;
    response.type = FcEventType::ToolResponse;
    response.call_id = "c1";
    response.content = "<|im_end|>";
    require(!fc_encode_input_events(ids, wrong, {response}, out, error),
            "input_event must reject protocol ids in content");
}

void test_tool_parse() {
    {
        const FcToolCall call =
            fc_parse_tool_call("<function name=\"lookup\"><param name=\"query\">cats</param></function>");
        require(call.ok(), "plain call parse: " + call.error);
        require(call.name == "lookup", "plain call name");
        require(call.params.size() == 1 && call.params[0].name == "query"
                    && call.params[0].text == "cats",
                "plain call params");
        require(call.arguments_json == "{\"query\":\"cats\"}", "plain call arguments json");
    }
    {
        const FcToolCall call = fc_parse_tool_call(
            "<function name='f'><param name='q'><![CDATA[a < b & c]]></param></function>");
        require(call.ok(), "cdata parse: " + call.error);
        require(call.params[0].text == "a < b & c", "cdata text");
        require(call.arguments_json == "{\"q\":\"a < b & c\"}", "cdata json");
    }
    {
        const FcToolCall call = fc_parse_tool_call(
            "<function name=\"f\"><param name=\"q\">&lt;x&gt; &amp; &#65;</param></function>");
        require(call.ok(), "entity parse: " + call.error);
        require(call.params[0].text == "<x> & A", "entity text");
    }
    {
        FcToolSchemas schemas = {
            {"f", {{"b", FcParamType::Boolean},
                   {"i", FcParamType::Integer},
                   {"n", FcParamType::Number},
                   {"a", FcParamType::Array},
                   {"o", FcParamType::Object},
                   {"z", FcParamType::Null}}},
        };
        const FcToolCall call = fc_parse_tool_call(
            "<function name=\"f\">"
            "<param name=\"b\">true</param>"
            "<param name=\"i\">42</param>"
            "<param name=\"n\">1.5</param>"
            "<param name=\"a\">[1,2]</param>"
            "<param name=\"o\">{\"k\":1}</param>"
            "<param name=\"z\">null</param>"
            "</function>",
            &schemas);
        require(call.ok(), "schema cast parse: " + call.error);
        require(call.arguments_json ==
                    "{\"b\":true,\"i\":42,\"n\":1.5,\"a\":[1,2],\"o\":{\"k\":1},\"z\":null}",
                "schema cast json: " + call.arguments_json);
    }
    {
        const FcToolCall call = fc_parse_tool_call("<function><param name=\"x\">1</param></function>");
        require(!call.ok(), "missing name must fail");
    }
    {
        const FcToolCall call = fc_parse_tool_call("<function name=\"f\"><param name=\"x\">1</function>");
        require(!call.ok(), "missing </param> must fail");
    }
    {
        FcToolSchemas schemas = {{"other", {}}};
        const FcToolCall call =
            fc_parse_tool_call("<function name=\"f\"><param name=\"x\">1</param></function>", &schemas);
        require(!call.ok(), "unknown function name must fail");
    }
    {
        const FcToolCall call = fc_parse_tool_call(
            "<function name=\"f\"><param name=\"x\"/></function>");
        require(call.ok(), "self-closing param parse: " + call.error);
        require(call.params[0].text.empty(), "self-closing param text");
    }

    FcToolSchemas schemas = {
        {"f",
         {{"i", FcParamType::Integer}, {"n", FcParamType::Number}, {"a", FcParamType::Array},
          {"o", FcParamType::Object}, {"q", FcParamType::String}},
         {"q"}},
    };
    auto parse = [&](const std::string & params) {
        return fc_parse_tool_call("<function name=\"f\">" + params + "</function>", &schemas);
    };
    const std::string q = "<param name=\"q\">x</param>";

    require(parse(q + "<param name=\"i\">+007</param>").arguments_json == "{\"q\":\"x\",\"i\":7}",
            "integer +007 -> 7");
    require(parse(q + "<param name=\"i\">-0</param>").arguments_json == "{\"q\":\"x\",\"i\":0}",
            "integer -0 -> 0");
    require(parse(q + "<param name=\"i\">-0012</param>").arguments_json == "{\"q\":\"x\",\"i\":-12}",
            "integer -0012 -> -12");
    require(!parse(q + "<param name=\"i\">1.0</param>").ok(), "integer 1.0 rejected");

    for (const char * bad : {".5", "1.", "0x10", "+1", "NaN", "true"}) {
        require(!parse(q + "<param name=\"n\">" + bad + "</param>").ok(),
                std::string("invalid number rejected: ") + bad);
    }
    require(parse(q + "<param name=\"n\">-1.5e3</param>").ok(), "valid number accepted");
    require(!parse(q + "<param name=\"a\">[1,2,]</param>").ok(), "array trailing comma rejected");
    require(!parse(q + "<param name=\"a\">['a']</param>").ok(), "array single quotes rejected");
    require(!parse(q + "<param name=\"a\">{\"k\":1}</param>").ok(), "object given for array rejected");
    require(!parse(q + "<param name=\"o\">{\"a\": True}</param>").ok(), "python literal rejected");
    require(parse(q + "<param name=\"o\"> {\"a\": [1, null]} </param>").ok(), "valid object accepted");

    require(!parse(q + "<param name=\"zzz\">1</param>").ok(), "unknown param rejected");
    require(!parse("<param name=\"i\">1</param>").ok(), "missing required rejected");
    const FcToolCall dup = parse("<param name=\"q\">a</param><param name=\"i\">1</param><param name=\"q\">b</param>");
    require(dup.ok() && dup.arguments_json == "{\"q\":\"b\",\"i\":1}",
            "duplicate param: last wins at first position: " + dup.arguments_json);

    FcToolSchemas other = {{"other", {}}};
    require(!fc_parse_tool_call("<function name=\"f\"></function>", &other).ok(),
            "unknown function without params rejected");
}

void test_tool_call_manager() {
    FcToolCallManager manager;

    const FcClosedToolCall closed = manager.register_tool_call(
        "<function name=\"lookup\"><param name=\"query\">cats</param></function>");
    require(closed.parse_ok, "manager valid call parse");
    require(closed.call_id == "fc_call_000001", "manager default id");
    require(manager.has_active_calls(), "manager active call");
    require(manager.started_count() == 1, "manager pending started");

    std::vector<FcEvent> events = manager.take_events_for_unit();
    require(events.size() == 1 && events[0].type == FcEventType::ToolStarted
                && events[0].call_id == closed.call_id,
            "manager started event");

    std::string error;
    require(manager.queue_tool_response(closed.call_id, "{\"result\":1}", error),
            "manager valid response: " + error);
    require(manager.client_event_count() == 1, "manager queued client event");
    require(!manager.queue_tool_response(closed.call_id, "again", error),
            "manager duplicate response must fail");
    require(error.find("duplicate") != std::string::npos, "manager duplicate error message");
    require(!manager.queue_tool_response("missing", "x", error),
            "manager unknown id must fail");
    require(!manager.has_active_calls(), "manager no active call after response");

    events = manager.take_events_for_unit();
    require(events.size() == 1 && events[0].type == FcEventType::ToolResponse
                && events[0].call_id == closed.call_id
                && events[0].content == "{\"result\":1}",
            "manager queued tool response");

    const FcClosedToolCall broken = manager.register_tool_call("<function name=\"f\"><bad/></function>");
    require(!broken.parse_ok, "manager parse error");
    require(manager.error_count() == 1, "manager pending error response");
    events = manager.take_events_for_unit();
    require(events.size() == 2, "manager started + error events");
    require(events[0].type == FcEventType::ToolStarted, "manager started first");
    require(events[1].type == FcEventType::ToolResponse
                && events[1].content.find("工具调用解析失败") == 0,
            "manager parse error response content");

    const FcClosedToolCall second = manager.register_tool_call(
        "<function name=\"lookup\"><param name=\"query\">dogs</param></function>");
    require(second.parse_ok, "manager second call parse");
    require(manager.queue_tool_response(second.call_id, "ok", error),
            "manager second response: " + error);
    manager.queue_standalone_event("tick");
    events = manager.take_events_for_unit();
    require(events.size() == 3, "manager next unit event count");
    require(events[0].type == FcEventType::ToolStarted
                && events[0].call_id == second.call_id, "manager started order");
    require(events[1].type == FcEventType::ToolResponse
                && events[1].call_id == second.call_id && events[1].content == "ok",
            "manager response order");
    require(events[2].type == FcEventType::StandaloneEvent
                && events[2].content == "tick", "manager standalone order");

    require(manager.queue_tool_response(broken.call_id, "client result", error),
            "manager parse-error call accepts client response: " + error);
    require(!manager.queue_tool_response(broken.call_id, "again", error),
            "manager parse-error call duplicate response must fail");
    events = manager.take_events_for_unit();
    require(events.size() == 1 && events[0].call_id == broken.call_id
                && events[0].content == "client result",
            "manager parse-error client response queued");
}

void test_tool_call_ids() {
    FcToolCallManager manager;
    const std::string valid = "<function name=\"f\"></function>";
    require(manager.register_tool_call(valid).call_id == "fc_call_000001", "id 1");
    require(manager.register_tool_call("not xml").call_id == "fc_call_000002",
            "parse error also consumes an id");
    require(manager.register_tool_call(valid).call_id == "fc_call_000003", "id 3");

    FcToolCallManager other;
    require(other.register_tool_call(valid).call_id == "fc_call_000001",
            "each manager (session) starts from 1");
}

void test_budget_schedule() {
    FcBudgetSchedule constant;
    constant.non_spoken_listening = {30};
    constant.non_spoken_speaking = {15};
    require(constant.budget_for(0, false) == 30, "constant listening");
    require(constant.budget_for(100, false) == 30, "constant listening clamps");
    require(constant.budget_for(7, true) == 15, "constant speaking");

    FcBudgetSchedule schedule;
    schedule.non_spoken_listening = {45, 30, 15};
    schedule.non_spoken_speaking = {25};
    require(schedule.budget_for(0, false) == 45, "schedule unit 0");
    require(schedule.budget_for(1, false) == 30, "schedule unit 1");
    require(schedule.budget_for(2, false) == 15, "schedule unit 2");
    require(schedule.budget_for(9, false) == 15, "schedule clamps to last");
    require(schedule.budget_for(-1, false) == 45, "schedule clamps negative");
    require(schedule.budget_for(0, true) == 25, "schedule speaking");

    FcBudgetSchedule unlimited;
    unlimited.non_spoken_listening = {5, -1};
    require(unlimited.budget_for(1, false) == -1, "schedule unlimited");

    FcBudgetSchedule defaults;
    require(defaults.budget_for(0, false) == FcBudgetSchedule::kDefaultListening, "default listening");
    require(defaults.budget_for(3, true) == FcBudgetSchedule::kDefaultSpeaking, "default speaking");
    FcBudgetSchedule cleared;
    cleared.non_spoken_listening.clear();
    cleared.non_spoken_speaking.clear();
    require(cleared.budget_for(0, false) == FcBudgetSchedule::kDefaultListening, "empty listening falls back");
    require(cleared.budget_for(0, true) == FcBudgetSchedule::kDefaultSpeaking, "empty speaking falls back");

    std::string error;
    require(defaults.validate(error), "defaults valid");
    require(unlimited.validate(error), "-1 valid");
    FcBudgetSchedule zero;
    zero.non_spoken_speaking = {15, 0};
    require(!zero.validate(error) && error.find("non_spoken_speaking[1]") != std::string::npos,
            "zero budget rejected");
    FcBudgetSchedule negative;
    negative.non_spoken_listening = {-2};
    require(!negative.validate(error), "budget < -1 rejected");
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

struct EmitStep {
    Sym symbol;
    Actor actor;
};

struct EmitCase {
    const char * name;
    std::vector<EmitStep> steps;
};

constexpr Actor M = Actor::Model;
constexpr Actor F = Actor::Framework;

std::vector<EmitCase> emit_cases() {
    const std::vector<EmitStep> base = {
        {Sym::SystemPrefill, F}, {Sym::UnitStart, F}, {Sym::UnitPrefill, F},
        {Sym::AiSpokenSlotStart, F},
    };
    auto with_base = [&](std::initializer_list<EmitStep> tail) {
        std::vector<EmitStep> out = base;
        out.insert(out.end(), tail.begin(), tail.end());
        return out;
    };
    auto close_listen_unit = [](std::vector<EmitStep> & steps) {
        steps.push_back({Sym::AiSpokenSlotEnd, F});
        steps.push_back({Sym::AiNonSpokenSlotStart, F});
        steps.push_back({Sym::NoAction, M});
        steps.push_back({Sym::AiNonSpokenSlotEnd, F});
        steps.push_back({Sym::UnitEnd, F});
    };
    auto open_listen_unit = [](std::vector<EmitStep> & steps) {
        steps.push_back({Sym::UnitStart, F});
        steps.push_back({Sym::UnitPrefill, F});
        steps.push_back({Sym::AiSpokenSlotStart, F});
        steps.push_back({Sym::Listen, M});
        steps.push_back({Sym::AiSpokenSlotEnd, F});
        steps.push_back({Sym::AiNonSpokenSlotStart, F});
    };

    std::vector<EmitCase> cases;

    {
        std::vector<EmitStep> steps = with_base({{Sym::Listen, M}});
        close_listen_unit(steps);
        steps.push_back({Sym::SessionEnd, F});
        cases.push_back({"listen_unit", steps});
    }
    {
        std::vector<EmitStep> steps = with_base({
            {Sym::Speak, M}, {Sym::Ordinary, M}, {Sym::Ordinary, M},
            {Sym::SpokenTurnEos, M}, {Sym::SpokenSlotEos, M},
        });
        close_listen_unit(steps);
        cases.push_back({"speak_turn", steps});
    }
    {
        std::vector<EmitStep> steps = with_base({
            {Sym::Speak, M}, {Sym::SpokenTurnEos, M}, {Sym::SpokenSlotEos, M},
        });
        close_listen_unit(steps);
        cases.push_back({"terminal_only", steps});
    }
    {
        std::vector<EmitStep> steps = with_base({
            {Sym::Speak, M}, {Sym::Ordinary, M}, {Sym::SpokenSlotEos, M},
        });
        close_listen_unit(steps);
        open_listen_unit(steps);
        steps.push_back({Sym::Listen, M});
        steps.push_back({Sym::AiSpokenSlotEnd, F});
        steps.push_back({Sym::AiNonSpokenSlotStart, F});
        cases.push_back({"second_unit_after_open_turn", steps});
    }
    {
        std::vector<EmitStep> steps = with_base({{Sym::Listen, M}});
        close_listen_unit(steps);
        open_listen_unit(steps);
        steps.push_back({Sym::ToolCallStart, M});
        steps.push_back({Sym::Ordinary, M});
        steps.push_back({Sym::Ordinary, M});
        steps.push_back({Sym::ToolCallEnd, M});
        steps.push_back({Sym::NonSpokenEos, M});
        steps.push_back({Sym::AiNonSpokenSlotEnd, F});
        steps.push_back({Sym::UnitEnd, F});
        cases.push_back({"tool_call", steps});
    }
    {
        std::vector<EmitStep> steps = with_base({{Sym::Listen, M}});
        close_listen_unit(steps);
        open_listen_unit(steps);
        steps.push_back({Sym::ToolCallStart, M});
        steps.push_back({Sym::Ordinary, M});
        steps.push_back({Sym::NonSpokenBudgetReached, F});
        steps.push_back({Sym::AiNonSpokenSlotEnd, F});
        steps.push_back({Sym::UnitEnd, F});
        steps.push_back({Sym::UnitStart, F});
        steps.push_back({Sym::UnitPrefill, F});
        steps.push_back({Sym::AiSpokenSlotStart, F});
        steps.push_back({Sym::Listen, M});
        steps.push_back({Sym::AiSpokenSlotEnd, F});
        steps.push_back({Sym::AiNonSpokenSlotStart, F});
        cases.push_back({"budget_mid_stream", steps});
    }
    {
        std::vector<EmitStep> steps = with_base({{Sym::Listen, M}});
        close_listen_unit(steps);
        open_listen_unit(steps);
        steps.push_back({Sym::ThinkStart, M});
        steps.push_back({Sym::ThinkEnd, M});
        steps.push_back({Sym::NonSpokenBudgetReached, F});
        steps.push_back({Sym::AiNonSpokenSlotEnd, F});
        steps.push_back({Sym::UnitEnd, F});
        steps.push_back({Sym::UnitStart, F});
        steps.push_back({Sym::UnitPrefill, F});
        steps.push_back({Sym::AiSpokenSlotStart, F});
        steps.push_back({Sym::Listen, M});
        steps.push_back({Sym::AiSpokenSlotEnd, F});
        steps.push_back({Sym::AiNonSpokenSlotStart, F});
        cases.push_back({"budget_after_close", steps});
    }
    {
        std::vector<EmitStep> steps = with_base({{Sym::Listen, M}});
        close_listen_unit(steps);
        open_listen_unit(steps);
        steps.push_back({Sym::ThinkStart, M});
        steps.push_back({Sym::Ordinary, M});
        steps.push_back({Sym::ThinkEnd, M});
        steps.push_back({Sym::ToolCallStart, M});
        steps.push_back({Sym::Ordinary, M});
        steps.push_back({Sym::ToolCallEnd, M});
        steps.push_back({Sym::NonSpokenEos, M});
        steps.push_back({Sym::AiNonSpokenSlotEnd, F});
        steps.push_back({Sym::UnitEnd, F});
        cases.push_back({"multi_stream", steps});
    }
    return cases;
}

std::string json_names(const std::vector<Sym> & symbols) {
    std::vector<std::string> values = sorted_names(symbols);
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out += ",";
        out += "\"" + values[i] + "\"";
    }
    out += "]";
    return out;
}

int emit_token_ids() {
    const TokenIdTable ids = make_ids();
    std::printf("{");
    for (int i = 0; i < kTokenCount; ++i) {
        const Sym symbol = static_cast<Sym>(i);
        if (i) std::printf(",");
        std::printf("\"%s\":{\"literal\":\"%s\",\"id\":%d}", symbol_name(symbol),
                    token_literal(symbol), static_cast<int>(token_id(ids, symbol)));
    }
    std::printf("}\n");
    return 0;
}

int emit() {
    std::printf("[");
    const std::vector<EmitCase> cases = emit_cases();
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const EmitCase & test = cases[ci];
        FcFsm fsm;
        std::printf("%s\n{\"name\":\"%s\",\"steps\":[", ci ? "," : "", test.name);
        for (size_t si = 0; si < test.steps.size(); ++si) {
            if (si) std::printf(",");
            const EmitStep & step = test.steps[si];
            Violation violation;
            const bool ok = fsm.advance(step.symbol, step.actor, violation);
            std::printf("{\"sym\":\"%s\",\"actor\":\"%s\",\"ok\":%s",
                        symbol_name(step.symbol),
                        step.actor == Actor::Model ? "model" : "framework",
                        ok ? "true" : "false");
            if (!ok) {
                std::printf(",\"violation\":\"%s\"}", violation.code.c_str());
                break;
            }
            const StepOptions opts = fsm.options();
            const auto forced = opts.forced();
            std::printf(",\"phase\":\"%s\",\"track\":\"%s\",\"model\":%s,\"framework\":%s,"
                        "\"forced\":",
                        phase_name(fsm.snapshot().phase), track_name(opts.track),
                        json_names(model_symbols(opts)).c_str(),
                        json_names(framework_symbols(opts)).c_str());
            if (forced) {
                std::printf("[\"%s\",\"%s\"]", symbol_name(forced->first),
                            forced->second == Actor::Model ? "model" : "framework");
            } else {
                std::printf("null");
            }
            std::printf("}");
        }
        std::printf("]}");
    }
    std::printf("]\n");
    return 0;
}

}  // namespace

void test_tool_schemas_and_system_block() {
    const std::string tools =
        "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"description\":\"查找\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"query\":{\"type\":\"string\"},"
        "\"limit\":{\"type\":\"integer\"},"
        "\"tags\":{\"type\":[\"array\",\"null\"]},"
        "\"verbose\":{\"type\":\"boolean\"}},"
        "\"required\":[\"query\"]}}}]";

    FcToolSchemas schemas;
    std::string error;
    require(fc_parse_tool_schemas(tools, schemas, error),
            "tool schemas: parse failed: " + error);
    require(schemas.size() == 1 && schemas[0].name == "lookup",
            "tool schemas: name mismatch");
    require(schemas[0].params.at("query") == FcParamType::String,
            "tool schemas: string type mismatch");
    require(schemas[0].params.at("limit") == FcParamType::Integer,
            "tool schemas: integer type mismatch");
    require(schemas[0].params.at("tags") == FcParamType::Array,
            "tool schemas: nullable array type mismatch");
    require(schemas[0].params.at("verbose") == FcParamType::Boolean,
            "tool schemas: boolean type mismatch");
    require(schemas[0].required == std::vector<std::string>{"query"},
            "tool schemas: required mismatch");

    const std::string block = fc_render_tool_system_block(tools, error);
    require(error.empty(), "tool block: unexpected error: " + error);
    require(block.find("You are provided with function signatures") != std::string::npos,
            "tool block: missing preamble");
    require(block.find("<tools>\n[") != std::string::npos &&
            block.find("\n</tools>\n") != std::string::npos,
            "tool block: missing definitions wrapper");
    require(block.find("\"lookup\"") != std::string::npos,
            "tool block: missing function definition");
    require(block.find("{\"type\": \"function\", \"function\": {") != std::string::npos,
            "tool block: json.dumps separators (\", \" / \": \") must be preserved");
    require(block.find("\xE6\x9F\xA5\xE6\x89\xBE") != std::string::npos,
            "tool block: UTF-8 must not be escaped");
    require(block.find("Tool usage guidelines") != std::string::npos,
            "tool block: missing guidelines");

    // Empty / null tools are valid and produce no system block.
    require(fc_parse_tool_schemas("", schemas, error) && schemas.empty(),
            "tool schemas: empty input must be accepted");
    require(fc_render_tool_system_block("", error).empty() && error.empty(),
            "tool block: empty input must produce no block");
    require(fc_parse_tool_schemas("null", schemas, error) && schemas.empty(),
            "tool schemas: null input must be accepted");

    // parameters must be an object schema; every property must declare a type.
    require(!fc_parse_tool_schemas(
                "[{\"type\":\"function\",\"function\":{\"name\":\"x\","
                "\"parameters\":{\"type\":\"array\"}}}]",
                schemas, error),
            "tool schemas: non-object parameters must be rejected");
    require(!fc_parse_tool_schemas(
                "[{\"type\":\"function\",\"function\":{\"name\":\"x\","
                "\"parameters\":{\"type\":\"object\",\"properties\":{\"a\":{}}}}}]",
                schemas, error),
            "tool schemas: property without type must be rejected");
    require(!fc_parse_tool_schemas(
                "[{\"type\":\"function\",\"function\":{\"name\":\"x\","
                "\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":\"a\"}}}]",
                schemas, error),
            "tool schemas: non-array required must be rejected");
}

void test_standalone_event_id() {
    FcToolCallManager manager;
    manager.queue_standalone_event("hello", "evt_0001");
    manager.queue_standalone_event("world", "");

    const std::vector<FcEvent> events = manager.take_events_for_unit();
    require(events.size() == 2, "standalone events: count mismatch");
    require(events[0].type == FcEventType::StandaloneEvent,
            "standalone events: type mismatch");
    require(events[0].event_id == "evt_0001",
            "standalone events: event_id mismatch");
    require(events[1].content == "world" && events[1].event_id.empty(),
            "standalone events: second event mismatch");
}

void test_take_events_limit() {
    FcToolCallManager manager;
    const FcClosedToolCall first = manager.register_tool_call(
        "<function name=\"lookup\"><param name=\"query\">cats</param></function>");
    const FcClosedToolCall broken = manager.register_tool_call("<function name=\"f\"><bad/></function>");
    std::string error;
    require(manager.queue_tool_response(first.call_id, "r1", error), "limit: response: " + error);
    manager.queue_standalone_event("e1", "evt_1");
    manager.queue_standalone_event("e2", "evt_2");

    std::vector<FcEvent> events = manager.take_events_for_unit(0);
    require(events.size() == 3, "limit 0: started x2 + error");
    require(events[0].type == FcEventType::ToolStarted && events[0].call_id == first.call_id,
            "limit 0: first started");
    require(events[1].type == FcEventType::ToolStarted && events[1].call_id == broken.call_id,
            "limit 0: second started");
    require(events[2].type == FcEventType::ToolResponse && events[2].call_id == broken.call_id
                && events[2].content.find("工具调用解析失败") == 0,
            "limit 0: error response");
    require(manager.client_event_count() == 3, "limit 0: client events kept");

    events = manager.take_events_for_unit(2);
    require(events.size() == 2, "limit 2: two client events");
    require(events[0].type == FcEventType::ToolResponse && events[0].content == "r1",
            "limit 2: response first");
    require(events[1].type == FcEventType::StandaloneEvent && events[1].event_id == "evt_1",
            "limit 2: first standalone");
    require(manager.client_event_count() == 1, "limit 2: one left");

    events = manager.take_events_for_unit(5);
    require(events.size() == 1 && events[0].event_id == "evt_2", "limit 5: last standalone");
    require(manager.take_events_for_unit(5).empty(), "limit 5: empty afterwards");
    require(manager.started_count() == 0 && manager.error_count() == 0
                && manager.client_event_count() == 0, "limit: nothing pending");
}

void test_tolerated_listen_during_open_turn() {
    FcFsm fsm;
    fsm.set_tolerate_listen_during_open_turn(true);
    open_unit(fsm, "first unit");
    feed_model(fsm, Sym::Speak, "speak");
    feed_model(fsm, Sym::Ordinary, "text");
    feed_model(fsm, Sym::SpokenSlotEos, "slot eos");
    close_unit_after_no_action(fsm, "first unit");
    feed_framework(fsm, Sym::UnitStart, "unit 2");
    feed_framework(fsm, Sym::UnitPrefill, "unit 2");
    feed_framework(fsm, Sym::AiSpokenSlotStart, "unit 2");
    check_options(fsm, Track::Spoken, {Sym::Speak}, {}, "unit 2 first");

    Violation violation;
    require(fsm.advance(Sym::Listen, Actor::Model, violation),
            "tolerated listen must advance");
    require(violation.code == "listen_before_spoken_turn_eos",
            "tolerated listen warning code");
    require(!fsm.snapshot().turn_open, "turn must be closed after tolerated listen");
    check_options(fsm, Track::Frame, {}, {Sym::AiSpokenSlotEnd},
                  "tolerated listen spoken done");

    FcFsm mid;
    mid.set_tolerate_listen_during_open_turn(true);
    open_unit(mid, "first unit");
    feed_model(mid, Sym::Speak, "speak");
    Violation mid_violation;
    require(mid.advance(Sym::Listen, Actor::Model, mid_violation),
            "tolerated mid-slot listen must advance");
    require(mid_violation.code == "listen_before_spoken_turn_eos",
            "tolerated mid-slot listen warning code");
    require(!mid.snapshot().turn_open,
            "turn must be closed after mid-slot listen");

    FcFsm strict;
    open_unit(strict, "first unit");
    feed_model(strict, Sym::Speak, "speak");
    feed_model(strict, Sym::Ordinary, "text");
    feed_model(strict, Sym::SpokenSlotEos, "slot eos");
    close_unit_after_no_action(strict, "first unit");
    feed_framework(strict, Sym::UnitStart, "unit 2");
    feed_framework(strict, Sym::UnitPrefill, "unit 2");
    feed_framework(strict, Sym::AiSpokenSlotStart, "unit 2");
    check_violation(strict, Sym::Listen, Actor::Model, "listen_during_open_turn",
                    "strict listen in turn");
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--emit") == 0) {
        return emit();
    }
    if (argc > 1 && std::strcmp(argv[1], "--token-ids") == 0) {
        return emit_token_ids();
    }
    try {
        test_token_ids();
        test_listen_unit();
        test_speak_turn();
        test_tts_pad();
        test_non_spoken_streams_and_budget();
        test_violations();
        test_tolerated_listen_during_open_turn();
        test_constrained_decoding();
        test_token_feeder();
        test_input_events();
        test_ordinary_text_encoding();
        test_tool_parse();
        test_tool_schemas_and_system_block();
        test_tool_call_manager();
        test_tool_call_ids();
        test_standalone_event_id();
        test_take_events_limit();
        test_budget_schedule();
        std::puts("all FC protocol tests passed");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FC protocol test failed: %s\n", error.what());
        return 1;
    }
}
