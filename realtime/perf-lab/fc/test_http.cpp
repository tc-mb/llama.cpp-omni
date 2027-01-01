// GNU libgomp host-only probe. Keep two parent threads alive and verify that
// only the children of the thread calling InitTeam::release() go away.
#include "release_omp.h"
#include <algorithm>
#include <chrono>
#include <future>
#include <set>
#include <thread>
#include <vector>

static void check(bool value) {
    if (!value) { std::fprintf(stderr, "libgomp team check failed\n"); std::abort(); }
}

using group = std::set<pid_t>;
static group workers(int n) {
    std::vector<pid_t> ids(n);
#pragma omp parallel num_threads(n)
    {
        ids[omp_get_thread_num()] = ::gettid();
    }
    group g(ids.begin()+1, ids.end());
    check(!g.count(0) && g.size()==size_t(n-1));
    return g;
}
static bool live(pid_t id) {
    return access(("/proc/self/task/" + std::to_string(id)).c_str(), F_OK) == 0;
}
static void verify(const group &g, bool expected) {
    for (pid_t id : g) {
        for (int i=0; i<100 && live(id)!=expected; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        check(live(id)==expected);
    }
}

int main() {
    std::promise<group> ready;
    std::promise<void> resume;
    std::thread llm([&] {
        auto original = workers(5);
        ready.set_value(original);
        resume.get_future().wait();
        check(workers(5)==original);
        InitTeam(true).release();
        verify(original,false);
    });
    auto llm_ids = ready.get_future().get();
    for (int i=0; i<12; ++i) {
        group http_ids;
        {
            InitTeam init(true);
            http_ids = workers(10);
            verify(http_ids,true);
            if (i%2==0) init.release();  // odd iterations use the error-path destructor
        }
        verify(http_ids,false);
        verify(llm_ids,true);
    }
    resume.set_value();
    llm.join();
    std::puts("12/12 caller pools (9 workers each) released, other 4 worker TIDs unchanged and reused");
}
