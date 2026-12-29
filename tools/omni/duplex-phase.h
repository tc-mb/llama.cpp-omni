#pragma once
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>

// Single-model iOS diagnostic. Both workers share the same monotonic timeline.
// Log only timings/counters (no text, images or samples).
namespace duplex_phase {
using clock = std::chrono::steady_clock;
inline double now() {
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}
template<class... Args> inline void log(const char *format, Args... args) {
    const char *file = std::getenv("OMNI_PHASE_FILE");
    const char *trace = std::getenv("OMNI_PHASE_TRACE");
    const bool echo = trace && *trace == '1';
    if (!file && !echo) return;
    char line[512];
    std::snprintf(line, sizeof(line), format, args...);
    const double t = now();
    if (file) {
        if (auto *f = std::fopen(file, "a")) {
            std::fprintf(f,"[phase] t=%.3f %s\n", t, line);
            std::fclose(f);
        }
    }
    if (echo) std::fprintf(stderr,"[phase] t=%.3f %s\n", t, line);
}
struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    int active[2] = {};
};
inline Gate &gate() { static Gate g; return g; }

// mode 1: whole O5 T2W window; mode 2: causal vocoder only.
// Soft exclusion. Never hold the mutex across inference. A timeout permits
// overlap and still counts the active worker until it actually exits.
struct Slot {
    int side;
    bool active = false;
    bool timeout = false;
    double wait = 0;
    explicit Slot(int worker) : side(worker) {}
    Slot(const Slot &) = delete;
    Slot &operator=(const Slot &) = delete;
    void enter(int stage) {
        const char *setting = std::getenv("OMNI_PHASE_MODE");
        const int mode = setting ? std::atoi(setting) : 0;
        if ((mode != 1 && mode != 2) || (side && mode != stage)) return;
        const char *limit = std::getenv("OMNI_PHASE_LIMIT_MS");
        const int ms = limit ? std::atoi(limit) : 200;
        if (ms <= 0 || ms > 500) return;
        const auto begin = clock::now();
        auto &g = gate();
        std::unique_lock<std::mutex> lock(g.mu);
        timeout = !g.cv.wait_until(lock, begin + std::chrono::milliseconds(ms),
                                   [&]{return g.active[1-side] == 0;});
        ++g.active[side];
        active = true;
        wait = std::chrono::duration<double, std::milli>(clock::now()-begin).count();
    }
    void leave() {
        if (!active) return;
        auto &g = gate();
        {
            std::lock_guard<std::mutex> lock(g.mu);
            --g.active[side];
            active = false;
        }
        g.cv.notify_all();
    }
    ~Slot() { leave(); }
};
}
