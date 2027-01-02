#include "test_ws.hpp"
#include "protocol.h"
#include "ws_handler.h"
#include <cassert>
#include <future>

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
static double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}

// Only media writing and GPU dispatch are mocked.
std::string TempMediaFiles::write_audio_wav(const std::string &b64,const std::string &,int i) {
    return b64=="bad" ? "" : "wav"+std::to_string(i);
}
std::string TempMediaFiles::write_image_jpeg(const std::string &b64,const std::string &,int i) {
    return b64=="bad" ? "" : "jpg"+std::to_string(i);
}
struct omni_context {
    std::vector<int> requests;
    bool accept=true;
};
static bool stream_prefill(omni_context *c,const std::string &a,const std::string &v,int index,int slices) {
    assert(a=="wav"+std::to_string(index));
    assert(v=="jpg"+std::to_string(index));
    assert(slices==1);
    c->requests.push_back(index);
    return c->accept;
}
#include "normalizer.inc"
#include "reader.inc"

int main() {
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd)==0);
    {
        httplib::detail::SocketStream a(fd[0],5,0,5,0), b(fd[1],5,0,5,0);
        httplib::Request req;
        httplib::ws::WebSocket server(a, req, true, 0), client(b, req, false, 0);
        std::mutex m;
        omni_context c;
        auto start = [&](int i) {
            return std::async(std::launch::async, av_read_one, std::ref(server), &c, std::ref(m), "", i, 1);
        };
        std::string media=R"({"type":"input.append","input":{"audio_base64":"abc","video_frames":["abc"]}})";
        std::string control=R"({"type":"input.append","input":{"type":"input.tool_result","audio_base64":"abc","video_frames":["abc"]}})";
        auto f=start(2);
        assert(client.send(media));
        assert(client.send(control));
        assert(client.send(media));
        assert(f.wait_for(500ms)==std::future_status::ready);
        auto item=f.get();
        assert(item.queued && !item.failed && item.raw==media && c.requests==std::vector<int>({2}));
        auto event=start(3).get();
        assert(!event.queued && event.raw==control && c.requests.size()==1);
        assert(start(3).get().queued && c.requests==std::vector<int>({2,3}));
        for (std::string msg:{"{", R"({"type":"input.append","input":{"audio":"a"}})",
                R"({"type":"input.append","input":{"audio":"a","video_frames":["a","a"]}})",
                R"({"type":"input.append","input":{"audio":"a","video_frames":["bad"]}})",
                R"({"type":"session.close"})"}) {
            assert(client.send(msg));
            auto r=start(4).get();
            assert(!r.queued && !r.failed && r.raw==msg && c.requests.size()==2);
        }
        c.accept=false;
        assert(client.send(media));
        auto fail = start(4).get();
        assert(!fail.queued && fail.failed && c.requests==std::vector<int>({2,3,4}));
        auto idle=start(5);
        assert(idle.wait_for(20ms)==std::future_status::timeout);
        server.close_pipeline(httplib::ws::CloseStatus::Normal,"stop");
        assert(idle.wait_for(500ms)==std::future_status::ready);
        assert(idle.get().result==httplib::ws::ReadResult::Fail && c.requests.size()==3);
    }
    close(fd[0]);
    close(fd[1]);
    std::puts("PASS: single-slot FIFO, control barrier, invalid input, no retry on submit failure, blocked reader cancellation");
}
