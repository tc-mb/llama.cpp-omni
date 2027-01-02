// Local to one non-spoken budget. The real FSM and sampler see each position.
// Every draft is checked with logits and the live protocol state machine.
struct FcWireLookahead {
    omni_context *c;
    common_params *p;
    int start = 0, consumed = 0;
    std::vector<llama_token> ids;
    std::vector<uint8_t> saved;
    using Sym = omni::fc::Sym;
    static constexpr int max_width = 12;
    std::vector<Sym> kinds;
    bool first = false;
    bool extended = false;
    const char *kind = "syntax";

    // Each protocol step is sampled by the existing FSM. Keep the ordinary
    // token path and the v3 delimiters available even when a draft is unsafe.
    bool propose(const std::string &s, int cap, bool closing=false, bool partial=false) {
        if (s.empty() || s.size()>128) return false;
        const auto tokens=common_tokenize(c->ctx_llama,s,false,false);
        if (!partial && 1+(int)tokens.size()+int(closing)>cap) return false;
        for (auto t:tokens) {
            if ((int)ids.size()>=cap) break;
            if (omni::fc::symbol_of(c->fc_token_ids,t,[&](int32_t x){
                    return fc_symbol_is_ordinary(c,x);})!=Sym::Ordinary) return false;
            ids.push_back(t);
            kinds.push_back(Sym::Ordinary);
        }
        if (closing) {
            const auto end=omni::fc::token_id(c->fc_token_ids,Sym::ToolCallEnd);
            if (end<0) return false;
            ids.push_back(end);
            kinds.push_back(Sym::ToolCallEnd);
        }
        return true;
    }

    // The first piece of the function name must come from the model.
    // Only propose completion for a unique prefix with one required field.
    // Neither argument values nor successive calls are drafted.
    bool schema(const std::string &piece,int cap) {
        if (!first || cap<max_width || piece.empty()) return false;
        const omni::fc::FcToolSchema *match=nullptr;
        for (const auto &fn:c->fc_tool_schemas) {
            if (fn.name.compare(0,piece.size(),piece)!=0) continue;
            if (match) return false;
            match=&fn;
        }
        if (!match || match->required.size()!=1) return false;
        const auto &key=match->required.front();
        if (!match->params.count(key) || key.size()>48 || match->name.size()>48 ||
            key.find_first_of("<>\"")!=std::string::npos ||
            match->name.find_first_of("<>\"")!=std::string::npos) return false;
        kind="field";
        extended=propose(match->name.substr(piece.size())+"\"><param name=\""+key+"\">",cap);
        return extended;
    }
    bool build(llama_token id,Sym symbol,int cap) {
        ids.assign(1,id);
        kinds.assign(1,symbol);
        kind="syntax";
        if (symbol!=Sym::Ordinary || c->fc_ns_block!=omni_context::FcBlock::ToolCall) return false;
        const auto piece=common_token_to_piece(c->ctx_llama,id,false);
        const auto &wire=c->fc_ns_tool_wire;
        if (piece=="<" && wire.empty() && cap>=4) return propose("function name=\"",cap);
        if (piece=="\"><" || piece=="><") return propose("param name=\"",cap,false,true);
        if (piece=="></") return propose("function>",cap);
        if (wire=="<function name=\"") return schema(piece,cap);
        if (extended && piece=="</" && wire.find("</param>")==std::string::npos) {
            kind="close";
            extended=false;
            return propose("param></function>",cap,true);
        }
        return false;
    }


    static constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
    static bool trace() {
        static const bool val = std::getenv("OMNI_WIRE_TRACE") != nullptr;
        return val;
    }
    static bool enabled() {
        static const bool val = []{
            const char *s = std::getenv("OMNI_WIRE_VERIFY");
            return s && !std::strcmp(s,"1");
        }();
        return val;
    }
    FcWireLookahead(omni_context *ctx, common_params *params):c(ctx),p(params){}
    FcWireLookahead(const FcWireLookahead &) = delete;
    int row() const { return consumed ? consumed-1 : -1; }
    bool restore(llama_token correction=LLAMA_TOKEN_NULL) {
        auto *llm = c->ctx_llama;
        llama_synchronize(llm);
        if (llama_state_seq_set_data_ext(llm,saved.data(),saved.size(),0,flags)!=saved.size() ||
            !llama_memory_seq_rm(llama_get_memory(llm),0,start,-1) ||
            llama_memory_seq_pos_max(llama_get_memory(llm),0)!=start-1) return false;
        if (consumed) {
            int tmp=start;
            std::vector<llama_token> prefix(ids.begin(), ids.begin()+consumed);
            // The sampler already chose the replacement. Replay it with the
            // accepted prefix, keeping all logits rows and the same width on
            // a last-position miss. Never re-sample or emit the prefix twice.
            const bool correct=correction!=LLAMA_TOKEN_NULL;
            if (correct) prefix.push_back(correction);
            int8_t rows[max_width];
            std::fill_n(rows,prefix.size(),int8_t{1});
            if (!eval_tokens(c,p,prefix,p->n_batch,&tmp,false,rows) ||
                tmp!=c->n_past+int(correct)) return false;
            if (correct) ++c->n_past;
        }
        return true;
    }
    ~FcWireLookahead() {
        // Abort during a verified prefix: never leave unconsumed state behind.
        if (consumed && !restore()) o5_decode_failed(c);
    }
    bool eval(llama_token id, omni::fc::Sym symbol, int available, bool &boundary) {
        boundary=false;
        if (symbol==Sym::ToolCallStart) {
            // Only a new call in the very first position of this non-spoken
            // slot may use a schema. A continuation or second call stays v3.
            first=c->fc_ns_block==omni_context::FcBlock::None && !c->fc_history.empty() &&
                  c->fc_history.back()==omni::fc::token_id(c->fc_token_ids,Sym::AiNonSpokenSlotStart);
            extended=false;
        }
        if (consumed) {
            if (ids[consumed]==id && symbol==kinds[consumed]) {
                ++c->n_past;
                if (++consumed == (int)ids.size()) {
                    if (trace()) fprintf(stderr,"[wire] match size=%zu pos=%d\n",ids.size(),start);
                    consumed=0;
                }
                return true;
            }
            if (trace()) fprintf(stderr,"[wire] mismatch accepted=%d total=%zu pos=%d\n",consumed,ids.size(),start);
            extended=false;
            const bool repair=symbol==Sym::Ordinary || symbol==Sym::ToolCallEnd;
            bool ok=restore(repair ? id : LLAMA_TOKEN_NULL);
            consumed=0;
            if (!ok) return false;
            if (repair) return true;
            return fc_eval_with_boundary(c,p,id,symbol,false,boundary);
        }
        const auto single=[&](){return fc_eval_with_boundary(c,p,id,symbol,false,boundary);};
        if (!enabled() || available<3 || c->use_tts || !c->fc_constrained_decoding ||
            !c->fc_greedy || duplex_trace_on(c) || std::getenv("OMNI_LOGIT_FINGERPRINT") || !c->duplex_slot_protocol || c->canvas_track_enabled ||
            c->sliding_window_config.mode!="off" || o5_window_unit_mode(c) ||
            c->n_past-omni_kv_gap(c)+2048>=c->n_ctx_llm || c->n_past+512+2*max_width>=p->n_ctx ||
            !c->duplex || !c->duplex->deferred_tokens.empty() || c->break_event.load() ||
            c->session_stop_event.load()) return single();
        const int cap=std::min({available,(int)p->n_batch,(int)p->n_ubatch,max_width});
        if (cap<3 || !build(id,symbol,cap)) return single();
        const int width=(int)ids.size();
        if (width<3 || width>cap || ids.size()!=kinds.size()) return single();
        auto *llm=c->ctx_llama;
        start=c->n_past;
        const auto tic=std::chrono::steady_clock::now();
        llama_synchronize(llm);
        if (llama_memory_seq_pos_max(llama_get_memory(llm),0)!=start-1) {
            if (trace()) fprintf(stderr,"[wire] unsupported position past=%d high=%d\n", start,(int)llama_memory_seq_pos_max(llama_get_memory(llm),0));
            return single();
        }
        const auto size=llama_state_seq_get_size_ext(llm,0,flags);
        if (!size || size>(8u<<20)) return single();
        saved.resize(size);
        if (llama_state_seq_get_data_ext(llm,saved.data(),size,0,flags)!=size) return single();
        const auto took=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tic).count();
        int tmp=start;
        int8_t outputs[max_width];
        std::fill_n(outputs,width,int8_t{1});
        if (!eval_tokens(c,p,ids,p->n_batch,&tmp,false,outputs) || tmp!=start+width) {
            restore();
            return false;
        }
        if (trace()) fprintf(stderr,"[wire] begin %s size=%d pos=%d save_ms=%.3f\n",kind,width,start,took);
        consumed=1;
        ++c->n_past;
        return true;
    }
};
