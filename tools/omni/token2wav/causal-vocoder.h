#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace omni {
namespace vocoder {

struct BoundedVocoderState {
    std::vector<float> mel;    // [80, frames], channel-major
    std::vector<float> source; // samples, 480 per frame
    std::array<double, 9> phase{};
    uint32_t precision_revision = 2;
    int64_t mel_offset = 0;
    int64_t source_offset = 0;
    int64_t source_end = 0;
    int64_t speech_offset = 0; // samples
    bool finalized = false;
    std::mt19937 rng{42};
};

// Read-only part of causal_hift.gguf (weights, DSP constants, activation
// parameters), defined in causal-vocoder.cpp. Loaded once per process and
// borrowed by multiple CausalHiFTModel instances:
//
//     auto w = causal_hift_weights_load("causal_hift.gguf", "gpu:0");
//     model_a.init_from_weights(w, "gpu:0");   // each creates its own compute backend
//     model_b.init_from_weights(w, "gpu:0");
struct CausalHiFTWeights;
std::shared_ptr<CausalHiFTWeights> causal_hift_weights_load(const std::string & path, const std::string & device,
                                                            int threads = 8);

class CausalHiFTModel {
  public:
    CausalHiFTModel();
    ~CausalHiFTModel();
    CausalHiFTModel(const CausalHiFTModel &) = delete;
    CausalHiFTModel & operator=(const CausalHiFTModel &) = delete;

    // Self-loading: causal_hift_weights_load + init_from_weights; the weights
    // belong to this object only.
    bool load(const std::string & path, const std::string & device, int threads = 8);
    // Borrow shared weights; this object creates its own compute backend on
    // device (CUDA graphs and the graph cache live on it). weights must have
    // been loaded on the same device.
    bool init_from_weights(std::shared_ptr<CausalHiFTWeights> weights, const std::string & device, int threads = 8);
    bool predict_f0(const std::vector<float> & mel, int64_t frames, bool final, std::vector<float> & f0);
    bool excitation(const std::vector<float> & f0, const std::vector<float> & noise, std::array<double, 9> & phase,
                    std::vector<float> & source);
    bool decode(const std::vector<float> & mel, const std::vector<float> & source, int64_t frames, bool final,
                std::vector<float> & pcm);
    void set_cuda_graphs(bool enabled);
    bool graph_stats(uint64_t & captures, uint64_t & replays) const;

  private:
    friend class BoundedVocoderRunner;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class BoundedVocoderRunner {
  public:
    static constexpr int kMelChannels = 80;
    static constexpr int kHop = 480;
    static constexpr int kBlockFrames = 16;
    static constexpr int kF0Left = 8;
    static constexpr int kF0Right = 3;
    static constexpr int kDecoderHistory = 31;
    static constexpr int kDecoderRight = 5;
    static constexpr int kDelay = kF0Right + kDecoderRight;

    // The loaded model/backend must remain alive and unchanged for this runner.
    explicit BoundedVocoderRunner(CausalHiFTModel & model);
    ~BoundedVocoderRunner();
    bool stream(const std::vector<float> & fresh_mel, bool final, std::vector<float> & pcm);
    void reset(uint32_t seed = 42);
    const BoundedVocoderState & state() const;
    bool finalized() const { return state_.finalized; }
    bool restore(const BoundedVocoderState & state);
    // Optional test input [samples, 9], indexed by absolute source sample.
    void set_reference_noise(std::vector<float> noise) { reference_noise_ = std::move(noise); }

  private:
    bool process(const std::vector<float> & fresh, bool final, std::vector<float> & pcm);
    struct DeviceState;
    CausalHiFTModel & model_;
    mutable BoundedVocoderState state_;
    std::unique_ptr<DeviceState> device_;
    std::vector<float> reference_noise_;
};

} // namespace vocoder
} // namespace omni
