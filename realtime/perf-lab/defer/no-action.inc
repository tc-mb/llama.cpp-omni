// Use only after the model has sampled NoAction. None of the closing
// logits are consumed. The next input starts with these exact three IDs
// in a single causal forward, preserving the recurrent state dependency.
static bool fc_defer_no_action(omni_context * c, llama_token id, llama_token a, llama_token b) {
    static const bool active = [] {
        const char * s = std::getenv("OMNI_FC_DEFER_IDLE");
        return s && std::strcmp(s,"1") == 0;
    }();
    DuplexPipeline * dup = c->duplex;
    if (!active || !dup || c->version != omni::OmniVersion::O5 || !c->fc_mode ||
        !c->duplex_slot_protocol || c->use_tts || c->canvas_track_enabled ||
        !dup->emb_cache.initialized || !dup->deferred_tokens.empty() ||
        o5_window_unit_mode(c) || c->sliding_window_config.mode != "off" ||
        c->n_past - omni_kv_gap(c) + 2048 >= c->n_ctx_llm ||
        c->break_event.load() || c->session_stop_event.load()) return false;
    auto & cache = dup->emb_cache;
    for (auto tok : {id,a,b}) {
        if (cache.token_emb.count(tok)) continue;
        std::vector<float> row;
        if (!cache.read_row(tok,row) || row.size() != (size_t)cache.hidden_size) return false;
        cache.token_emb.emplace(tok,std::move(row));
    }
    dup->deferred_tokens = {id,a,b};
    if (std::getenv("OMNI_FC_TRACE")) {
        fprintf(stderr,"[fc-defer] idle at %d ids=%d,%d,%d\n",c->n_past,int(id),int(a),int(b));
    }
    return true;
}
