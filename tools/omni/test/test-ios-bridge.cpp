//
//   ./build/bin/llama-omni-test-ios-bridge -m <llm.gguf> --audio <apm.gguf> \
//       [--mmproj <vision.gguf>] --test <prefix> <n>

#include "omni-ios.h"
#include "omni.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char ** argv) {
    std::string llm, mmproj, audio, tts, t2w, out = "/tmp/omni-ios-out";
    std::string prefix = "tools/omni/assets/test_case/audio_test_case/audio_test_case_";
    int  n_chunks = 2;
    int  n_ctx = 4096;
    int  ngl = -1;
    int  bank = 64;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : ""; };
        if      (a == "-m")        llm = next();
        else if (a == "--mmproj")  mmproj = next();
        else if (a == "--audio")   audio = next();
        else if (a == "--tts")     tts = next();
        else if (a == "--t2w")     t2w = next();
        else if (a == "-o")        out = next();
        else if (a == "--test")  { prefix = next(); n_chunks = std::atoi(next()); }
        else if (a == "-c")        n_ctx = std::atoi(next());
        else if (a == "-ngl")      ngl = std::atoi(next());
        else if (a == "--bank")    bank = std::atoi(next());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (llm.empty() || audio.empty()) {
        std::fprintf(stderr, "usage: %s -m <llm> --audio <apm> [--mmproj <vpm>] [--test <prefix> <n>]\n", argv[0]);
        return 2;
    }

    char err[512] = {0};
    auto * s = omni_ios_create(llm.c_str(),
                               mmproj.empty() ? nullptr : mmproj.c_str(),
                               audio.c_str(),
                               tts.empty() ? nullptr : tts.c_str(),
                               t2w.empty() ? nullptr : t2w.c_str(),
                               out.c_str(), n_ctx, ngl, bank, err, sizeof(err));
    if (!s) {
        std::fprintf(stderr, "create failed: %s\n", err);
        return 1;
    }
    std::printf("create ok, sample_rate=%d\n", omni_ios_sample_rate());

    if (omni_ios_begin(s, nullptr) != 0) {
        std::fprintf(stderr, "begin failed\n");
        omni_ios_destroy(s);
        return 1;
    }
    std::printf("session begun\n");

    std::vector<std::vector<float>> pcms((size_t) n_chunks);
    for (int i = 0; i < n_chunks; ++i) {
        char idx[16];
        std::snprintf(idx, sizeof(idx), "%04d", i);
        const std::string path = prefix + idx + ".wav";
        if (!omni_decode_audio_file_to_pcm(path.c_str(), pcms[(size_t) i]) || pcms[(size_t) i].empty()) {
            std::fprintf(stderr, "decode failed: %s\n", path.c_str());
            omni_ios_end(s);
            omni_ios_destroy(s);
            return 1;
        }
    }

    int speak = 0, listen = 0;
    for (int i = 0; i < n_chunks; ++i) {
        const auto & pcm = pcms[(size_t) i];
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t id = omni_ios_push_pcm(s, pcm.data(), (int32_t) pcm.size(), i + 1);
        if (id < 0) {
            std::fprintf(stderr, "push %d failed\n", i + 1);
            break;
        }
        omni_ios_result r{};
        const int rc = omni_ios_wait(s, &r, 120000);
        const double wall = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();
        if (rc != 1) {
            std::fprintf(stderr, "wait %d rc=%d\n", i + 1, rc);
            break;
        }
        r.is_speak ? ++speak : ++listen;
        std::printf("unit %d: %s ok=%d n_past=%d prefill=%.0fms decode=%.0fms total=%.0fms wall=%.0fms\n",
                    i + 1, r.is_speak ? "SPEAK" : "LISTEN", (int) r.ok, (int) r.n_past,
                    r.ms_prefill, r.ms_decode, r.ms_total, wall);
        if (r.is_speak) {
            std::printf("        text: %s\n", r.text);
        }
    }

    std::printf("\nspeak %d | listen %d\n", speak, listen);
    omni_ios_end(s);
    omni_ios_destroy(s);
    return 0;
}
