// Host-only model of three long-lived HTTP workers and a separate decoder.
// Time the same ten-thread barrier loop after each simulated initialization.
#include "release_omp.h"
#include <algorithm>
#include <chrono>
#include <future>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static double sample() {
    constexpr int barriers = 200;
    auto t0 = Clock::now();
#pragma omp parallel num_threads(10)
    {
        for(int i = 0; i < barriers; ++i) {
#pragma omp barrier
        }
    }
    return std::chrono::duration<double,std::micro>(Clock::now()-t0).count()/barriers;
}

int main() {
    std::vector<std::thread> http;
    std::promise<void> stop;
    auto shutdown = stop.get_future().share();
    for(int session=1;session<=3;++session) {
        std::promise<void> ready;
        auto started = ready.get_future();
        http.emplace_back([shutdown, ready=std::move(ready)]() mutable {
            InitTeam init(true);
            // One minimal parallel region simulating system prefill.
            int n=0;
#pragma omp parallel num_threads(10) reduction(+:n)
            { ++n; }
            if (n!=10) std::abort();
            init.release();
            ready.set_value();
            shutdown.wait();
        });
        started.wait();
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        std::thread decoder([session] {
            sample();
            std::vector<double> us;
            for(int i=0;i<5;++i) us.push_back(sample());
            std::sort(us.begin(),us.end());
            std::printf("session %d median %.3f us/barrier\n",session,us[2]);
        });
        decoder.join();
    }
    stop.set_value();
    for(auto& t: http) t.join();
}
