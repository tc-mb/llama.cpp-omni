// The encoder only reads the immutable text entries initialized before it
// starts. No access to lazy token rows, input events, the FSM, KV or GDN.
static void next_prepare(const DuplexTokenEmbCache &cache, DuplexPrefillPacket &packet) {
    int h=cache.hidden_size;
    if(packet.failed || !cache.initialized || h<=0 || packet.vision_embed.size()!=1 ||
       packet.audio_embed.empty() || packet.audio_embed.size()%h ||
       packet.vision_embed[0].empty() || packet.vision_embed[0].size()%h) return;
    auto start=duplex_phase::now();
    std::vector<float> v;
    v.reserve(128ull*h);
    auto add=[&](const std::vector<float>&w){v.insert(v.end(),w.begin(),w.end());};
    auto text=[&](const char *s) {
        auto it=cache.text_emb.find(s);
        if(it==cache.text_emb.end() || it->second.empty() || it->second.size()%h) return false;
        add(it->second);
        return true;
    };
    if(!text("<unit>") || !text("<user_video_slot>") || !text("<image>")) return;
    add(packet.vision_embed[0]);
    if(!text("</image>") || !text("</user_video_slot>") || !text("<user_audio_slot>")) return;
    add(packet.audio_embed);
    if(!text("</user_audio_slot>")) return;
    packet.ahead=std::move(v);
    auto finish=duplex_phase::now();
    fprintf(stderr,"[next] ready=%d tok=%zu start=%.3f done=%.3f us=%.1f\n",
            packet.index,packet.ahead.size()/h,start,finish,(finish-start)*1000);
}
