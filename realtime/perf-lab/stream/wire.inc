// Local to one non-spoken budget. The real FSM and sampler see each position.
// Draft only XML delimiters, never arguments, tool names or model decisions.
struct FcWireLookahead {
    omni_context *c;
    common_params *p;
    int start = 0, consumed = 0;
    std::vector<llama_token> ids;
    std::vector<uint8_t> saved;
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
    bool restore() {
        auto *llm = c->ctx_llama;
        llama_synchronize(llm);
        if (llama_state_seq_set_data_ext(llm,saved.data(),saved.size(),0,flags)!=saved.size() ||
            !llama_memory_seq_rm(llama_get_memory(llm),0,start,-1) ||
            llama_memory_seq_pos_max(llama_get_memory(llm),0)!=start-1) return false;
        if (consumed) {
            int tmp=start;
            std::vector<llama_token> prefix(ids.begin(), ids.begin()+consumed);
            if (!eval_tokens(c,p,prefix,p->n_batch,&tmp) || tmp!=c->n_past) return false;
        }
        return true;
    }
    ~FcWireLookahead() {
        // Abort during a verified prefix: never leave unconsumed state behind.
        if (consumed && !restore()) o5_decode_failed(c);
    }
    bool eval(llama_token id, omni::fc::Sym symbol, int available, bool &boundary) {
        using omni::fc::Sym;
        boundary=false;
        if (consumed) {
            if (ids[consumed]==id && symbol==Sym::Ordinary) {
                ++c->n_past;
                if (++consumed == (int)ids.size()) {
                    if (trace()) fprintf(stderr,"[wire] match size=%zu pos=%d\n",ids.size(),start);
                    consumed=0;
                }
                return true;
            }
            if (trace()) fprintf(stderr,"[wire] mismatch accepted=%d total=%zu pos=%d\n",consumed,ids.size(),start);
            bool ok=restore();
            consumed=0;
            if (!ok) return false;
            return fc_eval_with_boundary(c,p,id,symbol,false,boundary);
        }
        const auto single=[&](){return fc_eval_with_boundary(c,p,id,symbol,false,boundary);};
        if (!enabled() || available<3 || c->use_tts || !c->fc_constrained_decoding ||
            !c->fc_greedy || duplex_trace_on(c) || std::getenv("OMNI_LOGIT_FINGERPRINT") || !c->duplex_slot_protocol || c->canvas_track_enabled ||
            c->sliding_window_config.mode!="off" || o5_window_unit_mode(c) ||
            c->n_past-omni_kv_gap(c)+2048>=c->n_ctx_llm || c->n_past+516>=p->n_ctx ||
            !c->duplex || !c->duplex->deferred_tokens.empty() || c->break_event.load() ||
            c->session_stop_event.load()) return single();
        const char *syntax = nullptr;
        if (symbol==Sym::Ordinary && c->fc_ns_block==omni_context::FcBlock::ToolCall) {
            const std::string piece = common_token_to_piece(c->ctx_llama,id,false);
            if (piece=="<" && c->fc_ns_tool_wire.empty() && available>=4) syntax="function name=\"";
            else if (piece=="\"><" || piece=="><") syntax="param name=\"";
            else if (piece=="></") syntax="function>";
        }
        if (!syntax) return single();
        auto draft=common_tokenize(c->ctx_llama,std::string(syntax),false,false);
        const int width=std::min({available, (int)p->n_batch, (int)p->n_ubatch, 4, (int)draft.size()+1});
        if (width<3) return single();
        ids.assign(1,id);
        for (int i=0;i<width-1;++i) {
            if (!fc_symbol_is_ordinary(c,draft[i])) return single();
            ids.push_back(draft[i]);
        }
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
        int8_t outputs[4]={1,1,1,1};
        if (!eval_tokens(c,p,ids,p->n_batch,&tmp,false,outputs) || tmp!=start+width) {
            restore();
            return false;
        }
        if (trace()) fprintf(stderr,"[wire] begin size=%d pos=%d save_ms=%.3f\n",width,start,took);
        consumed=1;
        ++c->n_past;
        return true;
    }
};
