#pragma once

#include "common.h"

#include <charconv>
#include <cstdlib>
#include <limits>
#include <unordered_map>

namespace cann_kquant {

inline size_t cache_limit() {
    static const size_t bytes = []() -> size_t {
        const char * value = std::getenv("GGML_CANN_KQUANT_CACHE_MIB");
        if (!value) {
            return 0;
        }
        constexpr size_t mib = 1024 * 1024;
        const char * end = value + std::char_traits<char>::length(value);
        size_t n = 0;
        const auto parsed = std::from_chars(value, end, n);
        if (parsed.ec != std::errc() || parsed.ptr != end || n > std::numeric_limits<size_t>::max() / mib) {
            GGML_LOG_WARN("CANN: invalid GGML_CANN_KQUANT_CACHE_MIB; disabling weight cache\n");
            return 0;
        }
        return n * mib;
    }();
    return bytes;
}

// A budget belongs to the logical device, not to a model, buffer or stream.
struct cache_budget {
    std::mutex mutex;
    size_t used = 0;
};

// Monotonic counter bumped whenever any weight_cache releases cached matrices,
// so captured ACL graphs do not replay stale device pointers.
inline std::atomic<uint64_t> & cache_epoch() {
    static std::atomic<uint64_t> epoch{ 0 };
    return epoch;
}

inline bool out_of_resources(aclError rc) {
    return rc == ACL_ERROR_BAD_ALLOC || rc == ACL_ERROR_RT_MEMORY_ALLOCATION || rc == ACL_ERROR_RT_RESOURCE_ALLOC_FAIL;
}

// Optional allocations must not displace the baseline path. This is a check
// at allocation time, not a reservation for KV or other contexts.
inline void * try_alloc_optional(size_t size) {
    constexpr size_t margin = size_t(2) << 30;
    size_t free = 0, total = 0;
    ACL_CHECK(aclrtGetMemInfo(ACL_HBM_MEM, &free, &total));
    if (size > free || free - size < margin) {
        return nullptr;
    }
    void * ptr = nullptr;
    const auto rc = aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (out_of_resources(rc)) {
        return nullptr;
    }
    ACL_CHECK(rc);
    return ptr;
}

class weight_cache {
    struct matrix {
        ggml_type   type;
        int64_t     k, m;
        float *     data;
        aclrtStream producer;
        aclrtEvent  ready;
    };

    const int device;
    cache_budget & budget;
    std::mutex mutex;
    std::atomic<bool> retired{false};
    std::unordered_map<const void *, matrix> entries;
    size_t bytes = 0;
    size_t hits = 0;

    // Called with the buffer locked. Never evict another buffer's matrices.
    float * allocate(size_t size, aclrtEvent & ready) {
        std::lock_guard<std::mutex> lock(budget.mutex);
        if (size > cache_limit() - budget.used) {
            return nullptr;
        }
        void * ptr = try_alloc_optional(size);
        if (!ptr) {
            return nullptr;
        }
        const auto rc = aclrtCreateEvent(&ready);
        if (out_of_resources(rc) || rc == ACL_ERROR_RT_NO_EVENT_RESOURCE) {
            ACL_CHECK(aclrtFree(ptr));
            return nullptr;
        }
        ACL_CHECK(rc);
        budget.used += size;
        bytes += size;
        return static_cast<float *>(ptr);
    }

    void release() {
        if (entries.empty()) {
            return;
        }
        // All uses have been enqueued under mutex. Only retirement and
        // destruction drain readers; there is no device fence on a hit.
        ggml_cann_set_device(device);
        ACL_CHECK(aclrtSynchronizeDevice());
        for (auto & pair : entries) {
            if (pair.second.ready) {
                ACL_CHECK(aclrtDestroyEvent(pair.second.ready));
            }
            ACL_CHECK(aclrtFree(pair.second.data));
        }
        GGML_LOG_DEBUG("CANN%d: releasing %zu K-quant matrices (%zu bytes, %zu hits)\n",
                       device, entries.size(), bytes, hits);
        entries.clear();
        cache_epoch().fetch_add(1, std::memory_order_release);
        std::lock_guard<std::mutex> lock(budget.mutex);
        budget.used -= bytes;
        bytes = 0;
    }

public:
    weight_cache(int device_id, cache_budget & device_budget) : device(device_id), budget(device_budget) {}
    ~weight_cache() { release(); }

    struct usage {
        size_t bytes;
        size_t hits;
    };

    usage stats() {
        std::lock_guard<std::mutex> lock(mutex);
        return {bytes, hits};
    }

    // Synchronous loading may consist of many partial writes. Keep the lock
    // through each write so that a first fill cannot race it. Async writers
    // and graph outputs cannot establish immutability and opt out up front.
    std::unique_lock<std::mutex> write(bool async) {
        if (retired.load()) {
            return {};
        }
        std::unique_lock<std::mutex> lock(mutex);
        if (async || !entries.empty()) {
            release();
            retired.store(true);
        }
        return lock;
    }

    template<class Submit>
    bool use(int current_device, aclrtStream stream, const ggml_tensor * w, Submit submit, bool allow_alloc = true) {
        if (current_device != device || retired.load() || w->view_src || w->op != GGML_OP_NONE ||
            (w->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_PARAM)) ||
            !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
        // The map is scoped to a single live allocation. A different layout
        // at the same offset is not a hit, even if its byte size matches.
        std::lock_guard<std::mutex> lock(mutex);
        if (retired.load()) {
            return false;
        }
        const int64_t k = w->ne[0], m = w->ne[1];
        auto it = entries.find(w->data);
        if (it != entries.end()) {
            matrix & e = it->second;
            if (e.type != w->type || e.k != k || e.m != m) {
                return false;
            }
            if (e.ready && e.producer != stream) {
                if (!allow_alloc) {
                    return false;
                }
                // One host wait publishes the complete matrix to all streams.
                ACL_CHECK(aclrtSynchronizeEvent(e.ready));
                ACL_CHECK(aclrtDestroyEvent(e.ready));
                e.ready = nullptr;
            }
            submit(e.data, false);
            ++hits;
            return true;
        }
        if (!allow_alloc || size_t(m) > cache_limit() / sizeof(float) / size_t(k)) {
            return false;
        }
        auto slot = entries.emplace(w->data, matrix{w->type, k, m, nullptr, stream, nullptr}).first;
        matrix & e = slot->second;
        e.data = allocate(size_t(k) * size_t(m) * sizeof(float), e.ready);
        if (!e.data) {
            entries.erase(slot);
            return false;
        }
        submit(e.data, true);
        ACL_CHECK(aclrtRecordEvent(e.ready, stream));
        return true;
    }
};

weight_cache * buffer_cache(ggml_backend_buffer_t buffer);

} // namespace cann_kquant
