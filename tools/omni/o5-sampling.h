#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <random>
#include <vector>

namespace omni::o5_sampling {

inline float peak(const std::vector<float> & logits) {
    float result = -std::numeric_limits<float>::infinity();
    for (float x : logits) { result = std::max(result, x); }
    return result;
}

inline float mass(float logit, float maximum) {
    return logit == -std::numeric_limits<float>::infinity() ? 0.0f : std::exp(logit - maximum);
}

inline double draw(double total, std::mt19937 & rng) {
    return std::uniform_real_distribution<double>(0.0, total)(rng);
}

inline int multinomial(const std::vector<float> & probs, std::mt19937 & rng) {
    double total = 0.0;
    for (float p : probs) { total += p; }
    const double r = draw(total, rng);
    double acc = 0.0;
    int last = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] <= 0.0f) { continue; }
        acc += probs[i];
        last = int(i);
        if (r < acc) { break; }
    }
    return last;
}

// The preliminary draw observes just one token. Sum the same rounded masses
// in vocabulary order, recording its interval without storing a vocabulary-sized CDF.
inline bool draw_selects(const std::vector<float> & logits, size_t token, std::mt19937 & rng) {
    const float maximum = peak(logits);
    double total = 0.0;
    size_t i = 0;
    for (; i < std::min(token, logits.size()); ++i) { total += mass(logits[i], maximum); }
    const double lo = total;
    if (i < logits.size()) { total += mass(logits[i++], maximum); }
    const double hi = total;
    for (; i < logits.size(); ++i) { total += mass(logits[i], maximum); }

    const double r = draw(total, rng);
    if (r < total) { return lo <= r && r < hi; }
    // Match the sampler's last eligible token if no cumulative boundary wins.
    for (size_t j = logits.size(); j > 0; --j) {
        if (!(mass(logits[j - 1], maximum) <= 0.0f)) { return token == j - 1; }
    }
    return token == 0;
}

inline std::vector<int> rank_candidates(const std::vector<float> & logits, int k) {
    const bool truncated = k > 0 && size_t(k) < logits.size();
    const float masked = -std::numeric_limits<float>::infinity();
    float cutoff = masked;
    if (truncated) {
        if (k <= 128 && std::none_of(logits.begin(), logits.end(), [](float v) { return std::isnan(v); })) {
            std::vector<float> top(k);
            std::partial_sort_copy(logits.begin(), logits.end(), top.begin(), top.end(), std::greater<float>());
            cutoff = top.back();
        } else {
            auto sorted = logits;
            std::nth_element(sorted.begin(), sorted.begin() + k - 1, sorted.end(), std::greater<float>());
            cutoff = sorted[k - 1];
        }
    }
    std::vector<int> candidates;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] != masked && (!truncated || logits[i] >= cutoff)) { candidates.push_back(int(i)); }
    }
    std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    return candidates;
}

} // namespace omni::o5_sampling
