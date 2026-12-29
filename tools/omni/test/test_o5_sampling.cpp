#include "../o5-sampling.h"

#include <cstdio>
#include <stdexcept>

namespace {
void check_draws(const std::vector<float> & logits) {
    const float peak = *std::max_element(logits.begin(), logits.end());
    std::vector<float> mass;
    for (float x : logits) {
        mass.push_back(x == -INFINITY ? 0.0f : std::exp(x - peak));
    }
    for (size_t token = 0; token <= logits.size(); ++token) {
        std::mt19937 ref(37), actual(37);
        for (int i = 0; i < 256; ++i) {
            const int selected = omni::o5_sampling::multinomial(mass, ref);
            if (omni::o5_sampling::draw_selects(logits, token, actual) != (int(token) == selected)) {
                throw std::runtime_error("Chunk EOS decision changed");
            }
        }
        if (actual != ref) { throw std::runtime_error("Chunk EOS changed the random stream"); }
    }
}

void check_cutoffs() {
    std::vector<float> scores(1024);
    for (size_t i = 0; i < scores.size(); ++i) {
        scores[i] = i % 11 == 0 ? -INFINITY : float(i % 17);
    }
    scores.front() = INFINITY;
    for (int k : {0, 1, 8, 40, 128, 129, 512, 1023, 1024}) {
        std::vector<int> expected;
        for (size_t i = 0; i < scores.size(); ++i) {
            if (scores[i] != -INFINITY) { expected.push_back(int(i)); }
        }
        std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return scores[a] > scores[b]; });
        if (k > 0 && size_t(k) < expected.size()) {
            float cutoff = scores[expected[k-1]];
            expected.erase(std::find_if(expected.begin()+k, expected.end(),
                           [&](int id) { return scores[id] < cutoff; }), expected.end());
        }
        if (omni::o5_sampling::rank_candidates(scores, k) != expected) {
            throw std::runtime_error("Top-k changed tied or masked candidates");
        }
    }
}
}

int main() {
    check_draws({0.0f});
    check_draws({-INFINITY, -INFINITY, -INFINITY});
    check_draws({-INFINITY, -0.0f, 0.0f, -130.0f, -1.0f, 0.25f, -INFINITY});
    check_cutoffs();
    std::puts("Chunk EOS, RNG state and tied top-k candidates matched");
}
