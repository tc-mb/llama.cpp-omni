// Lifetime is one encoder worker. No global images or shared state.
// Never splice old attention KV into a new position or repeat/drop audio.
struct StillVideo {
    enum Mode { Off, Cache, Skip, Guard };
    Mode mode=Off;
    int refresh=8;
    int hold=0;
    bool trace=false;
    int prev=-1, prev_slices=-1, age=0;
    std::vector<uint8_t> key;
    std::vector<std::vector<float>> embed;
    std::vector<std::pair<int,int>> grid;
    const char *action="bypass";
    StillVideo(){
        const char *s=std::getenv("OMNI_STILL_VIDEO");
        std::string value=s?s:"off";
        // Only the private trial launcher sets a session selector.
        const char *test=std::getenv("OMNI_STILL_TEST_FILE");
        if(test && std::getenv("OMNI_STILL_TRIAL")){
            std::ifstream f(test);
            if(!(f>>value))value="off";
        }
        mode=value=="guard"?Guard:value=="skip"?Skip:value=="cache"?Cache:Off;
        if(auto v=std::getenv("OMNI_STILL_REFRESH")){
            int n=std::atoi(v);
            if(n>=1 && n<=60) refresh=n;
        }
        trace=std::getenv("OMNI_STILL_TRACE")!=nullptr;
    }
    void clear(){
        key.clear();embed.clear();grid.clear();
        age=0;prev=-1;prev_slices=-1;hold=0;
    }
    static bool read(const DuplexEncodeReq &req,std::vector<uint8_t>& bytes){
        constexpr size_t max_bytes=8*1024*1024;
        if(req.decoded_image)return false;
        if(req.image_bytes){
            if(req.image_bytes->empty()||req.image_bytes->size()>max_bytes)return false;
            bytes=*req.image_bytes;return true;
        }
        std::ifstream f(req.img_fname,std::ios::binary|std::ios::ate);
        if(!f)return false;
        auto len=f.tellg();
        if(len<=0 || len>std::streamoff(max_bytes))return false;
        bytes.resize((size_t)len);
        f.seekg(0);
        return bool(f.read(reinterpret_cast<char*>(bytes.data()),len));
    }
    bool hit(const DuplexEncodeReq& req,int slices,const std::vector<uint8_t>& bytes,
             DuplexPrefillPacket &out){
        if(key.empty()||req.index<1||prev!=req.index-1||slices!=prev_slices||bytes!=key)return false;
        prev=req.index;
        if((mode==Skip || mode==Guard) && ++age<refresh) {
            // An empty vision vector selects the existing O5 audio-only unit.
            action="skip";
            return true;
        }
        action=mode==Cache?"cache":"refresh";
        age=0;
        out.vision_embed=embed;out.vision_grid=grid;
        return true;
    }
    // No ASR. This flag only controls visual resubmission, never audio.
    // 10 ms windows of 16 kHz float PCM. Require RMS <= -60 dBFS and
    // peak <= 0.005 throughout. Missing or malformed data is not quiet.
    static bool quiet(const std::vector<float>& pcm){
        if(pcm.empty())return false;
        double sum=0;
        int count=0;
        for(float sample:pcm){
            if(!(sample>=-0.005f && sample<=0.005f))return false;
            sum+=double(sample)*sample;
            if(++count==160){
                if(sum>0.000001*count)return false;
                sum=0;count=0;
            }
        }
        return sum<=0.000001*count;
    }
    void after_audio(bool silent, DuplexPrefillPacket& out){
        if(mode!=Guard || key.empty())return;
        if(!silent)hold=2;
        if(hold>0 && out.vision_embed.empty()){
            out.vision_embed=embed;
            out.vision_grid=grid;
            age=0;
            action=silent?"tail":"active";
        }
        if(hold>0)--hold;
    }
    void save(const DuplexEncodeReq& req,int slices,std::vector<uint8_t>& bytes,
              const DuplexPrefillPacket &out){
        clear();
        if(out.vision_embed.size()!=1 || out.vision_grid.empty() ||
           out.vision_embed.front().size()>1024*1024 || out.vision_embed.front().empty())return;
        embed=out.vision_embed;grid=out.vision_grid;key.swap(bytes);
        prev=req.index;prev_slices=slices;
    }
};
