// The O5 FSM is allowed to choose any control token following a closed
// block. A projection restricted to the control suffix is safe *only* if
// the live post-token grammar disallows ordinary text. Never batch or
// reorder recurrent updates. This path is disabled for unconstrained /
// non-greedy generation, diagnostic logits and TTS by FcDenseGuard.
#ifdef RT5_TRIAL
static thread_local int rt5_bits;
#endif
static bool next_head_enabled() {
#ifdef RT5_TRIAL
    return rt5_bits!=0;
#else
    static const bool active=[](){
        const char *v=std::getenv("OMNI_BOUNDARY_HEAD");
        return v && !std::strcmp(v,"1");
    }();
    return active;
#endif
}
