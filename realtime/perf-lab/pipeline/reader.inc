// One outstanding message at most. A control frame is an ordering barrier:
// the WS thread must consume it before looking at any later media.
struct AvPending {
    using clock = std::chrono::steady_clock;
    std::string raw, audio, image;
    httplib::ws::ReadResult result = httplib::ws::ReadResult::Fail;
    clock::time_point received{}, submitted{};
    bool queued = false, failed = false;
    double submit_ms = 0;

    void retain(std::vector<std::string> & files) {
        if (!audio.empty()) files.push_back(audio);
        if (!image.empty()) files.push_back(image);
    }
};

static AvPending av_read_one(httplib::ws::WebSocket & ws, omni_context * c,
                             std::mutex & ctx_lock, std::string root, int index, int max_slice) {
    AvPending r;
    try {
        r.result = ws.read(r.raw);
        r.received = AvPending::clock::now();
        if (r.result != httplib::ws::ReadResult::Text) return r;
        auto msg = json::parse(r.raw, nullptr, false);
        if (!msg.is_object() || !msg.contains("type") || msg.at("type") != "input.append") return r;
        std::string type = "input.append";
        fc_normalize_upstream_message(msg, type);
        if (type != "input.append") return r;
        const auto in = parse_input_append(msg);
        if (!in.ok || !in.messages.is_null() || in.audio_b64.empty() ||
            in.video_frames_b64.size() != 1) return r;
        r.audio = TempMediaFiles::write_audio_wav(in.audio_b64, root, index);
        if (r.audio.empty()) return r;
        r.image = TempMediaFiles::write_image_jpeg(in.video_frames_b64.front(), root, index);
        if (r.image.empty()) return r;
        const auto begin = AvPending::clock::now();
        std::lock_guard<std::mutex> lock(ctx_lock);
        // In this guarded mode stream_prefill(index>0) only enqueues a request.
        // It never touches LLM KV, FC history, input IDs, or the tool queue.
        // After entering it, a failure is terminal; never retry an audio frame.
        r.failed = true;
        if (!stream_prefill(c, r.audio, r.image, index,
                            in.max_slice_nums >= 1 ? in.max_slice_nums : max_slice)) return r;
        r.submitted = AvPending::clock::now();
        r.submit_ms = elapsed_ms(begin, r.submitted);
        r.queued = true;
        r.failed = false;
    } catch (...) {
        // A parse failure or invalid media before enqueue is handled normally
        // by the original dispatcher. Reader failures terminate the connection.
    }
    return r;
}
