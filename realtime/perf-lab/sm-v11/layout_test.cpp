// CPU only. Independent oracle: bucket every route by slot, zip adjacent
// occurrences in each bucket, then order the pairs by their completion index.
#include "layout.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {
constexpr int width = 2048, limit = 128 * 8;
using Routes = std::array<int, limit>;
std::vector<float> out(limit * width, 1.0f);
int cases, hits, tails, seen[256];
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "case %d, line %d: %s\n", cases, __LINE__, #x); std::abort(); } } while (0)

void check(const Routes &routes, int n, int mode = 0, int override_count = -1) {
    ++cases;
    std::array<std::vector<int>, 256> buckets;
    H6Job job{};
    std::array<int, limit * 2> pairs;
    pairs.fill(-111);
    for (int k = 0; k < limit; ++k) {
        job.cold[k] = 27;
        job.rows[k] = out.data(); // unused elements have a non-null sentinel
        if (k % 8 == 0) {
            job.prefix[k/8] = k/8;
            job.sum[k/8] = out.data() + k;
        }
        if (k >= n * 8) continue;
        const int s = routes[k];
        if (s < 0) {
            job.cold[k] = k % 256;
            job.rows[k] = nullptr;
        } else {
            buckets[s].push_back(k);
            job.cold[k] = -1;
            job.rows[k] = out.data() + job.count * width;
            pairs[2*job.count] = k/8;
            pairs[2*job.count+1] = s;
            ++job.count;
        }
    }
    if (override_count >= 0) job.count = override_count;
    job.mode = mode;
    const H6Job orig = job;
    const auto before = pairs;
    std::vector<std::pair<int, int>> completed;
    std::vector<int> tail;
    for (const auto &bucket : buckets) {
        for (size_t i = 1; i < bucket.size(); i += 2)
            completed.emplace_back(bucket[i], bucket[i-1]);
        if (bucket.size() % 2 != 0) tail.push_back(bucket.back());
    }
    std::sort(completed.begin(), completed.end());
    const int num = static_cast<int>(completed.size());
    const bool enabled = !mode && n >= 32 && n <= 128 && job.count >= 64 &&
                         job.count <= n * 8 && 2 * num >= (4 * job.count + 4) / 5;
    const int packed = pair_routes(job, pairs.data(), n, out.data());
    CHECK(packed == (enabled ? num : 0));
    CHECK(job.count == orig.count && job.mode == orig.mode);
    for (int t = 0; t < 128; ++t)
        CHECK(orig.prefix[t] == job.prefix[t] && orig.sum[t] == job.sum[t]);
    for (int k = 0; k < limit; ++k) {
        CHECK(job.cold[k] == orig.cold[k]);
        if (!enabled || k >= 8*n || routes[k] < 0) CHECK(job.rows[k] == orig.rows[k]);
    }
    if (!enabled) {
        CHECK(pairs == before);
        return;
    }
    ++hits;
    if (!tail.empty()) ++tails;
    std::vector<int> order;
    for (auto [second, first] : completed) {
        order.push_back(first);
        order.push_back(second);
    }
    order.insert(order.end(), tail.begin(), tail.end());
    CHECK(int(order.size()) == job.count);
    for (int j = 0; j < job.count; ++j) {
        const int k = order[j];
        CHECK(pairs[2*j] == k / 8 && pairs[2*j+1] == routes[k]);
        CHECK(job.rows[k] == out.data() + j * width);
        ++seen[routes[k]];
    }
    for (int i = 2 * job.count; i < 2 * limit; ++i) CHECK(before[i] == pairs[i]);
}
}

int main() {
    Routes slots;
    for (int k = 0; k < limit; ++k) slots[k] = k % 256;
    check(slots, 128); // 1024 routes, 256 slots, 512 pairs
    check(slots, 129);
    for (int k = 0; k < limit; ++k) slots[k] = 255 - k % 8;
    for (int n : {0, 1, 31, 32, 127, 128}) check(slots, n);
    check(slots, 32, 1);
    check(slots, 32, 2);
    check(slots, 32, 0, 257);
    for (int count : {0, 1, 63, 64, 65, 255, 256}) {
        slots.fill(-1);
        for (int k = 0; k < count; ++k) slots[k] = k % 8;
        check(slots, 32);
    }
    // 78%, 80%, 82% paired, then all unique.
    for (int p : {39, 40, 41, 0}) {
        slots.fill(-1);
        for (int k = 0; k < 100; ++k) slots[k] = k < 2*p ? k % p : 255 - k;
        check(slots, 32);
    }
    std::mt19937 rng(0x11cafe);
    std::array<int, 256> pool;
    std::iota(pool.begin(), pool.end(), 0);
    for (int i = 0; i < 6000; ++i) {
        const int n = 1 + rng()%128, cap = 8 + rng()%249, pct = rng()%101;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int t = 0; t < n; ++t) {
            for (int r = 0; r < 8; ++r) {
                std::swap(pool[r], pool[r + rng()%(cap-r)]);
                slots[t*8+r] = int(rng()%100) < pct ? pool[r] : -1;
            }
        }
        check(slots, n, i%11 == 0 ? 1 + i%2 : 0);
    }
    for (int count : seen) CHECK(count);
    CHECK(hits > 0 && tails > 0 && hits < cases);
    std::printf("PASS cases=%d paired=%d with_tail=%d fallback=%d slots=256\n",
                cases, hits, tails, cases-hits);
}
