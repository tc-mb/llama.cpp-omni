#include "../src/llama-moe-slot.h"
#include "../src/llama-moe-experts.h"
#include "../src/llama-model.h"
#include "ggml-cpp.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

static void check_window(const char * path) {
    auto params = llama_model_default_params();
    params.moe_slot_bank = 32;
    params.n_gpu_layers = 99;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(path, params), llama_model_free);
    if (!model) { throw std::runtime_error("Could not load the expert-stripped model"); }
    llama_moe_slot_runtime runtime(*model);
    if (runtime.decode_window() < 8) { throw std::runtime_error("Test requires a private decode window"); }
    runtime.prewarm_experts();

    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, false}));
    auto tensor_ids = [&](const std::vector<int32_t> & ids) {
        auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 8, ids.size() / 8);
        std::memcpy(input->data, ids.data(), ids.size() * sizeof(ids[0]));
        return input;
    };
    auto run = [&](llama_moe_slot_runtime & owner, const std::vector<int32_t> & ids, int layer = 0,
                   const ggml_tensor * prediction = nullptr) {
        auto * input = tensor_ids(ids);
        auto * out = ggml_dup_tensor(ctx.get(), input);
        owner.process(layer, input, out, prediction);
        owner.process_deferred(layer);
        auto * first = static_cast<int32_t *>(out->data);
        return std::vector<int32_t>(first, first + ids.size());
    };
    auto route = [&](const std::vector<int32_t> & ids) { return run(runtime, ids); };
    const std::vector<int32_t> decode = {0, 1, 2, 3, 4, 5, 6, 7};
    const auto slots = route(decode);
    const auto cold = runtime.counters_snapshot();
    if (cold.miss != 8 || cold.bytes <= 0) { throw std::runtime_error("Expected eight cold installs"); }

    std::vector<int32_t> prefill;
    for (int i = 0; i <= runtime.window_max_rows(); ++i) {
        prefill.insert(prefill.end(), decode.rbegin(), decode.rend());
    }
    const auto resident_prefill = prefill;
    const auto shared = route(prefill);
    for (size_t i = 0; i < shared.size(); ++i) {
        if (shared[i] != int32_t(i % 8)) { throw std::runtime_error("Invalid prefill slot mapping"); }
    }
    const auto & layer = model->layers[0];
    using pair = std::pair<const ggml_tensor *, const ggml_tensor *>;
    for (auto tensors : {pair{layer.ffn_gate_exps, layer.ffn_gate_exps_dec},
                         pair{layer.ffn_up_exps, layer.ffn_up_exps_dec},
                         pair{layer.ffn_down_exps, layer.ffn_down_exps_dec},
                         pair{layer.ffn_gate_up_exps, layer.ffn_gate_up_exps_dec}}) {
        if (!tensors.first) { continue; }
        const size_t bytes = tensors.first->nb[2];
        std::vector<uint8_t> expected(bytes), actual(bytes);
        for (size_t i = 0; i < decode.size(); ++i) {
            ggml_backend_tensor_get(tensors.second, expected.data(), slots[prefill[i]] * bytes, bytes);
            ggml_backend_tensor_get(tensors.first, actual.data(), shared[i] * bytes, bytes);
            if (actual != expected) { throw std::runtime_error("Prefill slot contains the wrong expert bytes"); }
        }
    }
    const auto after_prefill = runtime.counters_snapshot();
    const char * keep_env = std::getenv("LLAMA_MOE_KEEP_DECODE");
    const bool keep = keep_env && std::strcmp(keep_env, "1") == 0;
    const auto reloaded = route(decode);
    const auto after_decode = runtime.counters_snapshot();
    if (reloaded != slots || after_decode.miss != after_prefill.miss + (keep ? 0 : 8)) {
        throw std::runtime_error("Unexpected decode reload count across prefill");
    }
    std::printf("Post-prefill decode: misses=%lld bytes=%lld\n",
                (long long)(after_decode.miss - after_prefill.miss),
                (long long)(after_decode.bytes - after_prefill.bytes));
    if (after_prefill.bytes != cold.bytes) { throw std::runtime_error("Prefill reread resident expert weights"); }

    std::vector<int32_t> oversized(40);
    std::iota(oversized.begin(), oversized.end(), 0);
    bool rejected = false;
    try {
        route(oversized);
    } catch (const std::runtime_error & error) {
        rejected = std::strstr(error.what(), "unique experts") != nullptr;
        if (!rejected) { throw; }
    }
    const auto after_reject = runtime.counters_snapshot();
    if (!rejected || after_reject.bytes != after_decode.bytes || route(decode) != slots ||
        runtime.counters_snapshot().bytes != after_reject.bytes + (keep ? 0 : cold.bytes)) {
        throw std::runtime_error("Oversized prefill modified a decode window");
    }

    // Mix cached and uncached experts in a new prefill; repeated IDs require only one install.
    std::replace(prefill.begin(), prefill.end(), 7, 11);
    std::replace(prefill.begin(), prefill.end(), 5, 9);
    const auto before_mixed = runtime.counters_snapshot();
    route(prefill);
    if (runtime.counters_snapshot().bytes != before_mixed.bytes + 2 * (cold.bytes / 8)) {
        throw std::runtime_error("Expected exactly two expert reads");
    }
    runtime.park_expert_memory();
    runtime.ensure_unparked();
    const auto parked = runtime.counters_snapshot();
    route(decode);
    if (runtime.counters_snapshot().bytes != parked.bytes + cold.bytes) {
        throw std::runtime_error("Parked slots must be reloaded");
    }
    const char * lookahead = std::getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH");
    const char * reads = std::getenv("LLAMA_MOE_PREFETCH_READ");
    const bool prefetch_enabled = lookahead && std::atoi(lookahead) && (!reads || std::atoi(reads));
    if (runtime.routing_prediction_width(1) != runtime.lookahead_prefetch_depth() ||
        runtime.routing_prediction_width(runtime.window_max_rows()+1) != (prefetch_enabled ? 8 : 0)) {
        throw std::runtime_error("Incorrect routing prediction width");
    }
    if (prefetch_enabled) {
        // The next frame repeats seven experts, changes one, and reverses their order.
        // File offsets provide an independent oracle for the returned slots.
        auto next = prefill;
        for (auto & expert : next) { expert += 32; }
        route(resident_prefill);
        run(runtime, next, 1);
        auto check_layer_one = [&](const std::vector<int32_t> & experts, const std::vector<int32_t> & mapped) {
            const auto & weights = model->layers[1];
            for (auto * tensor : {weights.ffn_gate_exps, weights.ffn_up_exps,
                                  weights.ffn_down_exps, weights.ffn_gate_up_exps}) {
                if (!tensor) { continue; }
                const size_t bytes = tensor->nb[2];
                std::vector<uint8_t> expected(bytes), actual(bytes);
                const auto * entry = model->moe_experts_entry(ggml_get_name(tensor));
                std::ifstream file(entry->path, std::ios::binary);
                for (size_t i = 0; i < experts.size(); ++i) {
                    file.seekg(entry->offset + experts[i] * entry->expert_stride);
                    if (!file.read(reinterpret_cast<char *>(expected.data()), bytes)) {
                        throw std::runtime_error("Could not read reference expert weights");
                    }
                    ggml_backend_tensor_get(tensor, actual.data(), mapped[i] * bytes, bytes);
                    if (actual != expected) { throw std::runtime_error("Incorrect predicted or demand-loaded expert"); }
                }
            }
        };
        auto wait_reads = [&](int64_t wanted) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (runtime.counters_snapshot().miss < wanted) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    throw std::runtime_error("Timed out waiting for the predicted expert reads");
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        };
        const char * unified = std::getenv("LLAMA_MOE_PREFETCH_UNIFIED");
        if (!unified || std::atoi(unified)) {
            // Start a decode batch before probing an interior layer. The
            // preceding prefill deliberately stopped after layer 1.
            route(decode);
            // Make the next layer's oldest experts part of the prediction, along
            // with one missing expert. Its speculative read must keep the hits.
            const int width = int(model->layers[3].ffn_down_exps_dec->ne[2]);
            for (int start = 0; start < width; start += 8) {
                auto group = decode;
                for (auto & e : group) { e = std::min(start + e, width - 1); }
                run(runtime, group, 3);
            }
            run(runtime, decode, 2);
            auto mixed = decode;
            const int k = llama_moe_decode_k(model->hparams, 3, int(mixed.size()));
            if (k < 2) { throw std::runtime_error("Test needs at least two predictions"); }
            mixed[k - 1] = width;
            const auto before = runtime.counters_snapshot().miss;
            run(runtime, decode, 2, tensor_ids(mixed));
            wait_reads(before + 1);
            // Inspect only the resident predictions, independent of when the
            // worker publishes its newly read slot.
            std::fill(mixed.begin() + k - 1, mixed.end(), mixed.front());
            run(runtime, mixed, 3);
            if (runtime.counters_snapshot().miss != before + 1) {
                throw std::runtime_error("Speculative reads evicted a predicted resident expert");
            }
        }
        // Let a full prediction finish, as it can while the GPU executes the preceding layer.
        const auto wanted = runtime.counters_snapshot().miss + 8;
        route(resident_prefill);
        wait_reads(wanted);
        auto changed = next;
        std::reverse(changed.begin(), changed.end());
        std::replace(changed.begin(), changed.end(), next[7], 99);
        const auto mapped = run(runtime, changed, 1);
        check_layer_one(changed, mapped);
        if (*std::max_element(mapped.begin(), mapped.end()) < 8) {
            throw std::runtime_error("No expert used a free slot from the preceding layer");
        }
        run(runtime, next, 1);
        // On a changed batch width there is no matching routing history.
        // The graph predicts seven hits and one wrong expert for the next layer.
        auto wider = resident_prefill;
        wider.insert(wider.end(), decode.begin(), decode.end());
        auto predicted = wider;
        for (auto & e : predicted) { e += 64; }
        const auto before_prediction = runtime.counters_snapshot().miss;
        run(runtime, wider, 0, tensor_ids(predicted));
        wait_reads(before_prediction + 8);
        std::replace(predicted.begin(), predicted.end(), 71, 99);
        check_layer_one(predicted, run(runtime, predicted, 1));
        if (runtime.counters_snapshot().miss != before_prediction + 9) {
            throw std::runtime_error("Expected one demand read after a changed-width prediction");
        }
        run(runtime, next, 1);
        // Use the entire bank, including slots occupied by unsuccessful predictions.
        std::vector<int32_t> full(32);
        std::iota(full.begin(), full.end(), 24);
        route(prefill);
        auto full_slots = run(runtime, full, 1);
        std::sort(full_slots.begin(), full_slots.end());
        for (size_t i = 0; i < full_slots.size(); ++i) {
            if (full_slots[i] != int(i)) { throw std::runtime_error("Predictions reduced the usable bank"); }
        }
        // With slow reads, the next request arrives while a prediction is in flight.
        const char * delay = std::getenv("LLAMA_MOE_READ_DELAY_US");
        if (delay && std::atoi(delay) >= 10000) {
            std::vector<int32_t> repeated(32), unexpected(32);
            for (size_t i = 0; i < repeated.size(); ++i) {
                repeated[i] = decode[i % decode.size()];
                unexpected[i] = 128 + repeated[i];
            }
            const auto before = runtime.counters_snapshot().miss;
            route(repeated);
            const auto ids = run(runtime, unexpected, 1);
            const auto reads = runtime.counters_snapshot().miss - before;
            if (reads >= 24 + 8) { throw std::runtime_error("Demand waited for every unused prediction"); }
            check_layer_one(unexpected, ids);
            run(runtime, full, 1);
            route(repeated);
            check_layer_one(full, run(runtime, full, 1));
        }
        run(runtime, next, 1);
        route(prefill);
        runtime.park_expert_memory();
        runtime.ensure_unparked();
        run(runtime, next, 1);
    }
    // Switch directly between decode calls: there is no intervening prefill
    // to invalidate stale window mappings for us.
    route(decode);
    {
        llama_moe_slot_runtime other(*model);
        if (other.routing_prediction_width(84) || runtime.routing_prediction_width(84)) {
            throw std::runtime_error("Shared contexts must not predict prefill reads");
        }
        run(other, {8, 9, 10, 11, 12, 13, 14, 15});
    }
    const auto before_switch = runtime.counters_snapshot();
    route(decode);
    if (runtime.counters_snapshot().bytes != before_switch.bytes + cold.bytes) {
        throw std::runtime_error("Reused a window overwritten by another context");
    }
    std::puts("Decode residency, prefill bytes, park and context switching passed");
}

// Run with the O5 LES model and LLAMA_MOE_DECODE_WINDOW=16.
int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s MODEL\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    ggml_backend_load_all();
    int status = 0;
    try {
        check_window(argv[1]);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "MoE slot window test failed: %s\n", e.what());
        status = 1;
    }
    llama_backend_free();
    return status;
}
