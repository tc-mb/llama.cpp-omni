// No model required. Exercise the exact same session cache as libomni.
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <cstdio>
struct DuplexEncodeReq {
    std::string img_fname;
    int index=2;
    bool decoded_image=false;
    std::shared_ptr<std::vector<uint8_t>> image_bytes;
};
struct DuplexPrefillPacket {
    std::vector<std::vector<float>> vision_embed;
    std::vector<std::pair<int,int>> vision_grid;
};
#include "still.inc"
int main(){
    unsetenv("OMNI_STILL_TEST_FILE");
    setenv("OMNI_STILL_VIDEO","skip",1);
    setenv("OMNI_STILL_REFRESH","8",1);
    StillVideo a;
    DuplexEncodeReq r;
    DuplexPrefillPacket src{{{1,2,3,4}},{{1,4}}};
    const std::vector<uint8_t> raw={1,2,3,4,5,6,7};
    auto incoming=raw;
    DuplexPrefillPacket out;
    assert(!a.hit(r,1,incoming,out)); // first frame
    a.save(r,1,incoming,src);
    for(int i=1;i<=16;i++){
        out={}; ++r.index;
        assert(a.hit(r,1,raw,out));
        if(i%8){
            assert(out.vision_embed.empty() && out.vision_grid.empty());
        }else{
            assert(out.vision_embed==src.vision_embed && out.vision_grid==src.vision_grid);
            out.vision_embed[0][0]=99; // cache must not alias a submitted packet
        }
    }
    ++r.index;
    auto diff=raw;
    diff.back()^=1;
    assert(!a.hit(r,1,diff,out));
    assert(!a.hit(r,2,raw,out));
    ++r.index;
    assert(!a.hit(r,1,raw,out)); // gap
    --r.index;
    StillVideo b;
    assert(!b.hit(r,1,raw,out)); // another session
    a.clear();
    assert(!a.hit(r,1,raw,out));
    setenv("OMNI_STILL_VIDEO","cache",1);
    StillVideo c;
    r.image_bytes=std::make_shared<std::vector<uint8_t>>(raw);
    assert(StillVideo::read(r,incoming));
    c.save(r,1,incoming,src);
    ++r.index;
    assert(c.hit(r,1,raw,out));
    assert(out.vision_embed==src.vision_embed && out.vision_grid==src.vision_grid);
    r.decoded_image=true;
    assert(!StillVideo::read(r,incoming));
    r.decoded_image=false;
    r.image_bytes->resize(8*1024*1024+1);
    assert(!StillVideo::read(r,incoming));
    r.image_bytes.reset();
    assert(!StillVideo::read(r,incoming));
    setenv("OMNI_STILL_VIDEO","guard",1);
    assert(!StillVideo::quiet({}));
    std::vector<float> pcm(16000,0.00001f);
    assert(StillVideo::quiet(pcm));
    pcm[31]=0.006f;
    assert(!StillVideo::quiet(pcm));
    pcm.assign(321,0.002f);
    assert(!StillVideo::quiet(pcm));
    StillVideo guarded;
    incoming=raw;
    guarded.save(r,1,incoming,src);
    for(int i=0;i<4;++i){
        out={};++r.index;
        assert(guarded.hit(r,1,raw,out));
        guarded.after_audio(i!=1,out);
        if(i==1 || i==2)assert(out.vision_embed==src.vision_embed && out.vision_grid==src.vision_grid);
        else assert(out.vision_embed.empty());
    }
    puts("PASS: cold/change/gap/session/slice/refresh/deep-copy/size/read/quiet/active/tail");
}
