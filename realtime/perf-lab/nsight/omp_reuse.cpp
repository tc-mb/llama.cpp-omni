// Reproduce multiple HTTP initialization threads retained while a separate
// decode thread runs. Synthetic OpenMP barriers only, no model, CUDA or network.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <immintrin.h>
#include <omp.h>
#include <sys/resource.h>
#include <thread>
#include <vector>

static void barriers(int rounds) {
    #pragma omp parallel num_threads(10)
    {
        int tid = omp_get_thread_num();
        for (int r=0; r<rounds; ++r) {
            // A rotating straggler models uneven CPU operator work.
            if ((r % 10) == tid) {
                for (int j=0; j<20; ++j) _mm_pause();
            }
            #pragma omp barrier
        }
    }
}

static void scenario(bool release) {
    std::promise<void> finish;
    auto gate = finish.get_future().share();
    std::vector<std::thread> requests;
    for (int session=1; session<=4; ++session) {
        std::promise<void> ready;
        auto wait = ready.get_future();
        requests.emplace_back([&,signal=std::move(ready)]() mutable {
            barriers(10);
            if (release && omp_pause_resource(omp_pause_hard, omp_get_initial_device()) != 0)
                std::abort();
            signal.set_value();
            gate.wait();
        });
        wait.wait();
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        std::thread decode([=]() {
            barriers(20);
            struct rusage before, after;
            getrusage(RUSAGE_SELF, &before);
            auto start = std::chrono::steady_clock::now();
            barriers(1200);
            auto end = std::chrono::steady_clock::now();
            getrusage(RUSAGE_SELF, &after);
            double ms = std::chrono::duration<double, std::milli>(end-start).count();
            std::printf("%d,%d,%.3f,%ld\n", int(release), session, ms, after.ru_nvcsw - before.ru_nvcsw);
            std::fflush(stdout);
        });
        decode.join();
    }
    finish.set_value();
    for (auto &thread : requests) thread.join();
}

int main() {
    std::printf("release,session,ms,voluntary_context_switches\n");
    scenario(false);
    scenario(true);
}
