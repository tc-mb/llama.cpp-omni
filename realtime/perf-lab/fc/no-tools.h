#pragma once
// Filter only the model's legal choices at a new non-spoken stream.
// A closed tool list must not allow an invented tool. Keep thinking,
// NoAction, EOS, all spoken choices and framework options unchanged.
static inline void fc_filter_unavailable_tools(omni::fc::StepOptions & opts,
                                              bool has_tools) {
    if (has_tools) return;
    int n = 0;
    for (int i = 0; i < opts.model_count; ++i) {
        if (opts.model[i] != omni::fc::Sym::ToolCallStart) {
            opts.model[n++] = opts.model[i];
        }
    }
    opts.model_count = n;
}
