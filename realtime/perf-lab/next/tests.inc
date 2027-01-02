    // Three known framework delimiters. The real feeder still sees every ID.
    bool finish_budget(bool &prefilled) {
        prefilled=false;
        const auto limit=Sym::NonSpokenBudgetReached;
        if ((cfg.bits & 2) && !c->use_tts && c->duplex && ready() && c->fc_greedy && c->fc_constrained_decoding &&
            c->fc_non_spoken_slot_open.load() && c->fc_fsm &&
            c->n_past+515<p->n_ctx && p->n_batch>=3 && p->n_ubatch>=3 &&
            !duplex_trace_on(c) && !std::getenv("OMNI_LOGIT_FINGERPRINT") && !consumed) {
            const auto a=Sym::AiNonSpokenSlotEnd, b=Sym::UnitEnd;
            const auto token=[&](Sym s){return omni::fc::token_id(c->fc_token_ids,s);};
            auto copy=*c->fc_fsm;
            if (token(limit)>=0 && token(a)>=0 && token(b)>=0 &&
                copy.advance(limit,omni::fc::Actor::Framework) &&
                copy.advance(a,omni::fc::Actor::Framework) &&
                copy.advance(b,omni::fc::Actor::Framework)) {
                prefilled=fc_defer_no_action(c,token(limit),token(a),token(b));
                if (trace() && prefilled) fprintf(stderr,"[wire] deferred budget at %d\n",c->n_past);
            }
        }
        return fc_feed_framework_token(c,p,limit,prefilled);
    }

    bool repeat_blank(llama_token id,int cap) {
        const auto &h=c->fc_history;
        const size_t n=h.size();
        const auto end=omni::fc::token_id(c->fc_token_ids,Sym::ThinkEnd);
        if (n<3 || h[n-3]!=id || h[n-1]!=end || end<0 ||
            !fc_symbol_is_ordinary(c,h[n-2])) return false;
        if (cfg.minimum<2 || cfg.minimum>12 || n<3u*cfg.minimum) return false;
        for(int i=2; i<=cfg.minimum; ++i){
            size_t j=n-3*i;
            if(h[j]!=id || h[j+1]!=h[n-2] || h[j+2]!=end) return false;
        }
        const auto piece=common_token_to_piece(c->ctx_llama,h[n-2],false);
        if (piece.empty() || piece.find_first_not_of(" \t\r\n")!=std::string::npos) return false;
        // Only repeat a whitespace-only block already seen in this slot.
        // Do not insert a close if the protocol budget cuts the next block short.
        cap=std::min(cap,cfg.width);
        if (cap<3) return false;
        kind="repeat";
        ids.clear();
        kinds.clear();
        for(int j=0;j+3<=cap;j+=3) {
            ids.insert(ids.end(),{id,h[n-2],end});
            kinds.insert(kinds.end(),{Sym::ThinkStart,Sym::Ordinary,Sym::ThinkEnd});
        }
        return true;
    }
