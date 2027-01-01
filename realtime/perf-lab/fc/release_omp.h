#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <unistd.h>

// GNU libgomp on Linux keeps a separate worker pool for each outer pthread.
// Release the pool owned by this WS handler after init, including on failure.
// The encoder and LLM threads own separate pools. Never pause all devices.
class InitTeam {
    bool active;
public:
    explicit InitTeam(bool applicable) : active(applicable) {
        const char *value = std::getenv("OMNI_HTTP_OMP_RELEASE");
        if (value && std::strcmp(value, "0") == 0) active = false;
    }
    InitTeam(const InitTeam &) = delete;
    InitTeam &operator=(const InitTeam &) = delete;
    void release() noexcept {
        if (!active) return;
        active = false;
        // omp_initial_device selects the host directly, without probing for
        // target devices. This point must be outside all parallel regions.
        const int rc = omp_get_level() == 0 ? omp_pause_resource(omp_pause_hard, omp_initial_device) : -1;
        if (rc != 0 || std::getenv("OMNI_HTTP_OMP_TRACE"))
            std::fprintf(stderr, "[http-omp] init release tid=%ld rc=%d\n", long(::gettid()), rc);
    }
    ~InitTeam() { release(); }
};
