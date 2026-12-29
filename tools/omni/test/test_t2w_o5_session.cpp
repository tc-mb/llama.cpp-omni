#include "omni.h"
#include "token2wav/token2wav.h"
#include "token2wav/token2wav-impl.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <future>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

extern std::atomic<bool> t2w_thread_running;
void t2w_thread_func_cpp(omni_context * ctx, common_params * params);

namespace {
using omni::flow::T2WVersion;
using omni::flow::T2WConfig;
using omni::flow::Token2WavSession;

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_relative_positions() {
    using omni::upsample_encoder_v2::ueEspnetRelPositionalEncoding;
    for (int width : {1, 5, 512}) {
        ueEspnetRelPositionalEncoding encoder(width, 0.0f, 2);
        std::vector<float> table, slice;
        ueEspnetRelPositionalEncoding reference(width, 0.0f, 17);
        reference.position_encoding_host(17, table);
        for (int n : {1, 7, 3, 17, 0}) {
            encoder.position_encoding_host(n, slice);
            if (n == 0) {
                require(slice.empty(), "Expected an empty position table");
                continue;
            }
            require(slice.size() == size_t(2*n - 1)*width, "Incorrect position table shape");
            require(std::memcmp(slice.data(), table.data() + (17 - n)*width, slice.size()*sizeof(float)) == 0,
                    "Position slice changed across window sizes");
            for (int pos = 1; pos < n; ++pos) {
                for (int col = 0; col < width; ++col) {
                    const float positive = slice[(n - 1 - pos)*width + col];
                    const float expected = col % 2 ? positive : -positive;
                    require(std::memcmp(&expected, &slice[(n - 1 + pos)*width + col], sizeof(float)) == 0,
                            "Relative position reflection changed bits");
                }
            }
        }
        require(encoder.max_len() == 17, "Encoder lost its maximum position range");
    }
}

void check_vocoder_history(const std::string & models, const std::string & device) {
    using namespace omni::vocoder;
    CausalHiFTModel model;
    require(model.load(models + "/causal_hift.gguf", device), "Could not load vocoder for F0 history check");
    BoundedVocoderRunner runner(model);
    constexpr int hop = BoundedVocoderRunner::kHop;
    std::vector<float> noise(20 * hop * 9);
    for (size_t i = 0; i < noise.size(); ++i) { noise[i] = float(i % 251) / 251; }
    runner.set_reference_noise(noise);
    auto mel = [](int start, int frames) {
        std::vector<float> values(80 * frames);
        for (int c = 0; c < 80; ++c) {
            for (int t = 0; t < frames; ++t) { values[c * frames + t] = ((17*c + 3*(start+t)) % 71 - 35) / 8.0f; }
        }
        return values;
    };
    for (int history = 0; history <= BoundedVocoderRunner::kF0Left; ++history) {
        const int first = history + BoundedVocoderRunner::kF0Right;
        for (bool final : {false, true}) {
            runner.reset();
            std::vector<float> pcm, f0, expected;
            require(runner.stream(mel(0, first), false, pcm), "F0 history warmup failed");
            auto phase = runner.state().phase;
            const int fresh = final ? 0 : 5;
            require(model.predict_f0(mel(0, first + fresh), first + fresh, final, f0), "Full F0 reference failed");
            f0.erase(f0.begin(), f0.begin() + history);
            auto begin = noise.begin() + history * hop * 9;
            require(model.excitation(f0, {begin, begin + f0.size() * hop * 9}, phase, expected),
                    "F0 suffix excitation failed");
            require(runner.stream(mel(first, fresh), final, pcm), "Streaming F0 suffix failed");
            const auto & state = runner.state();
            require(state.source_end == int64_t(history + f0.size()) && state.source.size() >= expected.size() &&
                    std::memcmp(state.source.data() + state.source.size() - expected.size(), expected.data(),
                                expected.size() * sizeof(float)) == 0 && phase == state.phase,
                    "Discarded F0 history changed source samples or phase");
        }
    }

    runner.reset();
    runner.set_reference_noise({});
    std::vector<float> source;
    int received = 0;
    int emitted = 0;
    // Short pushes after saturation exercise unequal residual-branch prefixes.
    for (int fresh : {16, 16, 7, 16, 1, 3, 5, 16, 0}) {
        const bool final = fresh == 0;
        std::vector<float> pcm, full;
        require(runner.stream(mel(received, fresh), final, pcm), "Decoder history stream failed");
        received += fresh;
        const auto & state = runner.state();
        const size_t offset = size_t(state.source_offset) * hop;
        require(offset <= source.size() && source.size() - offset <= state.source.size(), "Invalid source overlap");
        source.insert(source.end(), state.source.begin() + (source.size() - offset), state.source.end());
        const int start = std::max(0, emitted / hop - BoundedVocoderRunner::kDecoderHistory);
        const int frames = int(state.source_end) - start;
        require(model.decode(mel(start, frames), {source.begin() + start * hop, source.end()}, frames, final, full),
                "Full decoder history reference failed");
        const int skip = emitted - start * hop;
        require(full.size() >= skip + pcm.size() &&
                std::memcmp(full.data() + skip, pcm.data(), pcm.size() * sizeof(float)) == 0,
                "Decoder pruning changed emitted samples");
        emitted += int(pcm.size());
    }
}

// Cached keys for the score matmul and the returned cache must share the packed bytes.
void check_chunk_keys() {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    omni::flow_matching::fmAttention attention(8, 2, 4);
    attention.set_internal_cache_limit(false);
    auto * weight = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 8);
    auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 8, 3, 2);
    auto * backing = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 8, 8, 2, 2);
    auto * cache = ggml_view_4d(ctx.get(), backing, 8, 4, 2, 2, backing->nb[1], backing->nb[2],
                                backing->nb[3], 4*backing->nb[1]);
    auto * qkv = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 24);
    auto * tiles = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, 4, 4, 2, 6);
    auto * out_tiles = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, 4, 4, 2, 2);
    attention.set_parameters(weight, nullptr, weight, nullptr, weight, nullptr, nullptr, nullptr,
                             nullptr, nullptr, {weight, out_tiles}, nullptr, {qkv, tiles}, nullptr);
    ggml_tensor * updated = nullptr;
    auto * output = attention.build_forward_chunk_graph(ctx.get(), input, cache, nullptr, &updated);
    require(output->op == GGML_OP_MUL_MAT && output->src[2] == out_tiles, "Missing attention output tiles");
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    bool used_tiles = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * op = ggml_graph_node(graph, i);
        if (op->op == GGML_OP_MUL_MAT && op->src[0] == qkv) { used_tiles = op->src[2] == tiles; }
        if (op->op == GGML_OP_MUL_MAT && op->ne[0] == 7 && op->ne[1] == 3) {
            require(used_tiles, "Chunk attention discarded its prepared QKV tiles");
            require(updated->op == GGML_OP_CONCAT && updated->op_params[0] == 1 && updated->src[1] == cache,
                    "Estimator cache lost its new-frame boundary");
            auto * fresh = updated->src[0];
            auto * keys = op->src[0]->view_src;
            require(fresh->op == GGML_OP_CONCAT && fresh->op_params[0] == 0 && fresh->ne[1] == input->ne[1],
                    "Expected only the new key and value frames");
            require(keys && keys->op == GGML_OP_CONCAT && keys->op_params[0] == 1 &&
                    keys->src[0]->src[0] == fresh->src[0]->src[0] &&
                    ggml_are_same_shape(keys->src[0], fresh->src[0]) && ggml_are_same_stride(keys->src[0], fresh->src[0]),
                    "Cache writeback copied the new keys");
            require(updated->ne[0] == cache->ne[0] && updated->ne[1] == cache->ne[1] + input->ne[1] &&
                    updated->ne[2] == cache->ne[2] && updated->ne[3] == cache->ne[3],
                    "Prepended attention cache changed its logical shape");
            auto * full = ggml_view_tensor(ctx.get(), backing);
            attention.build_forward_chunk_graph(ctx.get(), input, full, nullptr, &updated);
            require(updated->op == GGML_OP_CONCAT && updated->op_params[0] == 0,
                    "A saturated cache needs the complete attention layout");
            attention.set_parameters(weight, nullptr, weight, nullptr, weight, nullptr, nullptr, nullptr,
                                     nullptr, nullptr, {weight, out_tiles}, nullptr);
            attention.build_forward_chunk_graph(ctx.get(), input, cache, nullptr, &updated);
            require(updated->op == GGML_OP_CONCAT && updated->op_params[0] == 0,
                    "Separate projections must preserve the original cache graph");
            return;
        }
    }
    throw std::runtime_error("Missing chunk attention score matmul");
}

void check_chunk_convolution(int frames, bool has_history) {
    constexpr int channels = 2, taps = 3, history = taps - 1, batches = 2;
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    omni::flow_matching::fmCausalConv1d conv(channels, 1, taps);
    auto * weights = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, taps, channels, 1);
    auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, channels, frames, batches);
    auto * storage = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 2 * channels, history, batches);
    auto * previous = ggml_view_3d(ctx.get(), storage, channels, history, batches,
                                   storage->nb[1], storage->nb[2], channels * sizeof(float));
    conv.set_parameters({weights, nullptr}, nullptr);
    ggml_tensor * next = nullptr;
    auto * output = conv.build_forward_chunk_graph(ctx.get(), input, has_history ? previous : nullptr, &next);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_build_forward_expand(graph, next);
    int joins = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        joins += ggml_graph_node(graph, i)->op == GGML_OP_CONCAT;
    }
    require(joins == 1, "Chunk convolution assembled the same history twice");

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    require(backend != nullptr, "Missing CPU backend for chunk convolution");
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    require(buffer != nullptr, "Could not allocate chunk convolution tensors");
    const float kernel[] = {1, 2, 3, 4, 5, 6};
    ggml_backend_tensor_set(weights, kernel, 0, sizeof(kernel));
    std::vector<float> data(ggml_nelements(input)), cached(ggml_nelements(storage));
    for (size_t i = 0; i < data.size(); ++i) { data[i] = float(i + 1); }
    for (size_t i = 0; i < cached.size(); ++i) { cached[i] = float(101 + i); }
    ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_set(storage, cached.data(), 0, ggml_nbytes(storage));
    require(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS, "Chunk convolution failed");
    auto sample = [&](int b, int t, int c) {
        if (t >= history) { return data[(b * frames + t - history) * channels + c]; }
        return has_history ? cached[(b * history + t) * 2 * channels + channels + c] : 0.0f;
    };
    for (int b = 0; b < batches; ++b) {
        for (int t = 0; t < frames; ++t) {
            float expected = 0, actual;
            for (int c = 0; c < channels; ++c) {
                for (int k = 0; k < taps; ++k) { expected += kernel[c * taps + k] * sample(b, t + k, c); }
            }
            ggml_backend_tensor_get(output, &actual, b * output->nb[2] + t * output->nb[1], sizeof(actual));
            require(actual == expected, "Wrong chunk convolution output");
        }
        for (int t = 0; t < history; ++t) {
            float row[channels];
            ggml_backend_tensor_get(next, row, b * next->nb[2] + t * next->nb[1], sizeof(row));
            for (int c = 0; c < channels; ++c) {
                require(row[c] == sample(b, frames + t, c), "Wrong chunk convolution history");
            }
        }
    }
}

void check_fused_qkv_storage(const std::string & models) {
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    omni::flow_matching::fmFlowMatchingModelLoaderGGUF loader;
    require(cpu && loader.load_from_file(models + "/flow_matching.gguf", cpu.get()), "Estimator weights did not load");
    const char * setting = std::getenv("OMNI_T2W_FUSED_QKV");
    const bool enabled = !setting || setting[0] != '0';
    const auto * fused_qkv = loader.fused_qkv(16, 512);
    require(bool(fused_qkv) == enabled, "Incorrect fused QKV availability");
    require(!loader.fused_qkv(17, 512) && !loader.fused_qkv(16, 511), "Invalid estimator matched fused weights");
    for (int layer : {0, 15}) {
        int part = 0;
        for (const char * projection : {"q", "k", "v"}) {
            const auto prefix = "estimator.blocks." + std::to_string(layer) + ".attn.to_" + projection;
            for (const char * suffix : {".weight", ".bias"}) {
                auto * member = loader.get_tensor(prefix + suffix);
                require(member, "Missing attention parameter");
                if (enabled) {
                    const auto & fused = fused_qkv[layer];
                    auto * owner = ggml_is_vector(member) ? fused.bias : fused.projection.weight;
                    require(member->view_src == owner && member->view_offs == part * ggml_nbytes(member),
                            "Attention parameter does not share its fused allocation");
                } else {
                    require(!member->view_src, "Disabled fusion must use independent parameters");
                }
            }
            ++part;
        }
    }
}

void check_metal_queue_copy() {
    auto reg = ggml_backend_reg_by_name("MTL");
    if (!reg) { return; }
    using SelectQueue = bool (*)(ggml_backend_t);
    auto select_queue = reinterpret_cast<SelectQueue>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_use_independent_queue"));
    require(select_queue != nullptr, "Missing independent Metal queue support");
    const auto device = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_ptr a(ggml_backend_dev_init(device, nullptr)), b(ggml_backend_dev_init(device, nullptr));
    require(a && b && select_queue(b.get()), "Could not create Metal queues");

    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    constexpr int count = 32768;
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, count);
    auto * target = ggml_dup_tensor(ctx.get(), input);
    auto * produced = ggml_scale(ctx.get(), input, 2.0f);
    auto * prior = ggml_cpy(ctx.get(), ggml_scale(ctx.get(), input, -1.0f), target);
    auto * result = ggml_scale(ctx.get(), target, 3.0f);
    auto graph = [&](ggml_tensor * out) {
        auto * g = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(g, out);
        return g;
    };
    auto * produce = graph(produced);
    auto * overwrite = graph(prior);
    auto * consume = graph(result);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), a.get()));
    require(buf != nullptr, "Could not allocate queue test tensors");
    // The Metal asynchronous read wraps the destination as a page-aligned no-copy buffer.
    constexpr size_t alignment = 64 * 1024;
    std::vector<float> x(count), host(count + alignment / sizeof(float));
    void * base = host.data();
    size_t space = host.size() * sizeof(float);
    auto * y = static_cast<float *>(std::align(alignment, count * sizeof(float), base, space));
    require(y != nullptr, "Could not align the asynchronous read destination");
    for (int pass = 0; pass < 4; ++pass) {
        auto src = pass % 2 ? a.get() : b.get();
        auto dst = pass % 2 ? b.get() : a.get();
        for (int i = 0; i < count; ++i) { x[i] = float(i + pass); }
        ggml_backend_tensor_set_async(src, input, x.data(), 0, ggml_nbytes(input));
        ggml_backend_synchronize(src);
        require(ggml_backend_graph_compute_async(dst, overwrite) == GGML_STATUS_SUCCESS &&
                ggml_backend_graph_compute_async(src, produce) == GGML_STATUS_SUCCESS, "Queue producer failed");
        ggml_backend_tensor_copy_async(src, dst, produced, target);
        require(ggml_backend_graph_compute_async(dst, consume) == GGML_STATUS_SUCCESS, "Queue consumer failed");
        ggml_backend_tensor_get_async(dst, result, y, 0, ggml_nbytes(result));
        ggml_backend_synchronize(dst);
        for (int i = 0; i < count; ++i) {
            require(y[i] == x[i] * 6.0f, "Cross-queue copy or read observed an out-of-order write");
        }
        ggml_backend_event_ptr event(ggml_backend_event_new(device));
        if (event) {
            require(ggml_backend_graph_compute_async(src, overwrite) == GGML_STATUS_SUCCESS, "Event producer failed");
            ggml_backend_event_record(event.get(), src);
            ggml_backend_event_wait(dst, event.get());
            require(ggml_backend_graph_compute(dst, consume) == GGML_STATUS_SUCCESS, "Event consumer failed");
            ggml_backend_tensor_get(result, y, 0, ggml_nbytes(result));
            for (int i = 0; i < count; ++i) {
                require(y[i] == -3.0f * x[i], "Metal queue did not wait for its event");
            }
        }
    }
}

void init(Token2WavSession & session, const std::string & models, const std::string & prompt,
          const std::string & device, bool graphs, T2WConfig config = T2WConfig{T2WVersion::O5}) {
    require(session.init_from_prompt_cache_gguf(models + "/encoder.gguf", models + "/flow_matching.gguf",
                                                models + "/flow_extra.gguf", prompt, models + "/causal_hift.gguf",
                                                device, device, config),
            "O5 session initialization failed");
    session.t2w.set_cuda_graphs(graphs);
}

void check_estimator_suffix(const Token2WavSession::Snapshot & before, const Token2WavSession::Snapshot & after,
                            int64_t history) {
    const auto & old = before.t2w.flow.cache;
    const auto & full = after.t2w.flow.cache;
    const auto & from = old.estimator_att_ne;
    const auto & to = full.estimator_att_ne;
    require(from.size() == 4 && to.size() == 4 && from[0] == to[0] && from[2] == to[2] && from[3] == to[3],
            "Estimator cache planes changed shape");
    require(history > 0 && history <= from[1] && history <= to[1], "Invalid retained history length");
    const size_t row = to[0] * sizeof(float);
    for (int64_t plane = 0; plane < to[2] * to[3]; ++plane) {
        const size_t src = ((plane + 1) * from[1] - history) * row;
        const size_t dst = ((plane + 1) * to[1] - history) * row;
        require(std::memcmp(old.estimator_att_cache.data() + src, full.estimator_att_cache.data() + dst,
                            history * row) == 0, "Estimator cache changed retained history bytes");
    }
}

// Exercise the deployment crop and the reference crop with the same prompt.
void check_prompt_turns(const std::string & models, const std::string & prompt, const std::string & device, int steps) {
    omni::vocoder::CausalHiFTModel vocoder;
    require(!vocoder.load(models + "/causal_hift.gguf", "gpu:0junk"), "Vocoder accepted a partial device index");
    auto config = T2WConfig::deployment_defaults(T2WVersion::O5);
    require(config.preserve_o5_prompt, "O5 deployment must preserve the voice prompt");
    config.n_timesteps = steps;
    for (bool preserve : {true, false}) {
        config.preserve_o5_prompt = preserve;
        Token2WavSession session;
        init(session, models, prompt, device, false, config);
        Token2WavSession::Snapshot base;
        require(session.snapshot(base), "Initial prompt snapshot failed");
        const auto frames = base.t2w.flow.prompt_frames;
        std::vector<float> first, pcm;
        // Start short to exercise partial overflow, then run several saturated windows.
        const std::vector<int32_t> start(10, 1234);
        require(session.feed_unit(start, true, false, first) && !first.empty(), "Short first unit failed");
        for (int i = 0; i < 5; ++i) {
            require(session.feed_unit(std::vector<int32_t>(25, 2345 + i), false, false, pcm), "Full unit failed");
        }
        require(session.feed_unit({}, false, true, pcm), "Final unit failed");
        {
            Token2WavSession::Snapshot full;
            require(session.snapshot(full), "Saturated prompt snapshot failed");
            require(full.t2w.flow.cache.estimator_att_ne[1] == frames + 100, "Unexpected estimator capacity");
            check_estimator_suffix(base, full, preserve ? frames : std::min<int64_t>(frames, 100));
        }
        require(session.begin_turn(), "Reset after saturation failed");
        Token2WavSession::Snapshot restarted;
        require(session.snapshot(restarted), "Restarted prompt snapshot failed");
        require(restarted.t2w.flow.cache.estimator_att_cache == base.t2w.flow.cache.estimator_att_cache,
                "New turn inherited generated estimator frames");
        require(session.feed_unit(start, true, false, pcm) && pcm == first, "New turn changed initial PCM");
    }
    std::puts("O5 prompt retention and turn restoration passed");
}

void session_checks(Token2WavSession & session) {
    std::vector<float> short_final, repeated_final;
    require(session.feed_unit({321, 456, 789}, false, true, short_final) && !short_final.empty(),
            "Short final window failed on a new session");
    require(session.begin_turn(), "Could not restart after a short first window");
    std::vector<float> pcm, first, expected;
    require(session.feed_unit(std::vector<int32_t>(28, 1234), false, false, first), "Normal window failed");
    require(first.size() == 24000 &&
                std::all_of(first.begin(), first.begin() + 3840, [](float value) { return value == 0; }),
            "First nonfinal window must contain the 160 ms prefix");
    Token2WavSession::Snapshot snapshot;
    require(session.snapshot(snapshot) && snapshot.pending.size() == 3, "Snapshot lost pending lookahead");
    require(!session.feed_window(std::vector<int32_t>(28, 1234), false, pcm),
            "Mixed pending/window ownership accepted");
    require(session.feed_unit(std::vector<int32_t>(25, 2345), false, false, expected), "Second window failed");
    require(expected.size() == 24000, "Steady window sample count mismatch");
    {
        Token2WavSession::Snapshot grown;
        require(session.snapshot(grown), "Could not inspect the growing estimator history");
        require(grown.t2w.flow.cache.estimator_att_ne[1] == snapshot.t2w.flow.cache.estimator_att_ne[1] + 50,
                "Growing estimator cache lost new frames");
        check_estimator_suffix(snapshot, grown, snapshot.t2w.flow.cache.estimator_att_ne[1]);
    }
    std::vector<float> trimmed;
    require(session.feed_unit(std::vector<int32_t>(25, 3456), false, false, trimmed) && trimmed.size() == 24000,
            "First window beyond the estimator history limit failed");
    {
        Token2WavSession::Snapshot saturated;
        require(session.snapshot(saturated), "Could not inspect the saturated estimator history");
        const auto history = std::min(snapshot.t2w.flow.cache.estimator_att_ne[1],
                                      saturated.t2w.flow.cache.estimator_att_ne[1] - saturated.t2w.flow.prompt_frames);
        check_estimator_suffix(snapshot, saturated, history);
    }
    require(session.restore(snapshot), "Session restore failed");
    {
        Token2WavSession::Snapshot restored;
        require(session.snapshot(restored), "Could not inspect restored flow cache");
        const auto & a = snapshot.t2w.flow.cache;
        const auto & b = restored.t2w.flow.cache;
        require(a.estimator_att_cache == b.estimator_att_cache && a.estimator_cnn_cache == b.estimator_cnn_cache &&
                a.conformer_att_cache == b.conformer_att_cache && a.conformer_cnn_cache == b.conformer_cnn_cache,
                "Restoring a shorter window changed packed cache bytes");
    }
    require(session.feed_unit(std::vector<int32_t>(25, 2345), false, false, pcm) && pcm == expected,
            "Snapshot did not restore flow, vocoder or RNG state");
    require(session.feed_unit(std::vector<int32_t>(25, 3456), false, false, pcm) && pcm == trimmed,
            "Trimming the restored estimator cache changed the waveform");
    require(session.feed_unit({}, false, true, pcm) && pcm.size() == 6720, "Pending token final flush failed");
    require(session.feed_unit({}, false, true, pcm) && pcm.empty(), "Repeated final must be empty");
    require(!session.feed_window(std::vector<int32_t>{42}, false, pcm), "Finalized session accepted new tokens");
    require(session.begin_turn(), "New turn failed");
    require(session.feed_unit(std::vector<int32_t>(28, 1234), false, false, pcm) && pcm == first,
            "New turn did not restore prompt and noise state");
    require(session.abort_turn(), "Abort failed");
    require(session.feed_unit(std::vector<int32_t>(10, 1234), true, false, pcm) && pcm.size() == 6720,
            "10-token force flush sample count mismatch");
    require(session.feed_unit({}, false, true, pcm) && pcm.size() == 6720, "Force flush final tail lost");
    require(session.begin_turn(), "Short turn begin failed");
    require(session.feed_unit({1234}, false, true, pcm) && pcm.size() == 960,
            "Only-final turn must omit the zero prefix");
    require(session.begin_turn(), "Empty turn begin failed");
    require(session.feed_unit({}, false, true, pcm) && pcm.empty(), "Empty turn final failed");
    require(session.begin_turn(), "Reset after empty final failed");
    require(session.feed_unit({321, 456, 789}, false, true, repeated_final) && repeated_final == short_final,
            "Switching window shapes changed fixed-step conditioning");
    // A caller can restore a different right-aligned history with the same shape.
    // The following turn must recover the original prompt, including its last frame.
    auto & external = snapshot.t2w.flow.cache.estimator_att_cache;
    external.back() ^= 0x40;
    require(session.restore(snapshot), "Could not restore an independent estimator history");
    external.back() ^= 0x40;
    require(session.begin_turn(), "Could not restart after the repeated final window");
    Token2WavSession::Snapshot restarted;
    require(session.snapshot(restarted), "Could not inspect restored prompt");
    check_estimator_suffix(snapshot, restarted, restarted.t2w.flow.prompt_frames);
    std::puts("O5 session lengths, ownership, turns, snapshot and RNG checks passed");
}

void concurrent_checks(Token2WavSession & first, const std::string & models, const std::string & prompt,
                       const std::string & device, bool graphs) {
    Token2WavSession second;
    init(second, models, prompt, device, graphs);
    require(first.begin_turn(), "Concurrent first turn reset failed");
    auto synthesize = [](Token2WavSession & session) {
        std::vector<float> pcm, tail;
        require(session.feed_unit(std::vector<int32_t>(28, 1234), false, false, pcm), "Concurrent window failed");
        require(session.feed_unit({}, false, true, tail), "Concurrent final failed");
        pcm.insert(pcm.end(), tail.begin(), tail.end());
        return pcm;
    };
    Token2WavSession::Snapshot before, after;
    require(second.snapshot(before), "Independent session snapshot failed");
    synthesize(first);
    require(second.snapshot(after), "Independent session verification failed");
    require(before.pending == after.pending &&
                before.t2w.flow.cache.conformer_cnn_cache == after.t2w.flow.cache.conformer_cnn_cache &&
                before.t2w.flow.cache.conformer_att_cache == after.t2w.flow.cache.conformer_att_cache &&
                before.t2w.flow.cache.estimator_cnn_cache == after.t2w.flow.cache.estimator_cnn_cache &&
                before.t2w.flow.cache.estimator_att_cache == after.t2w.flow.cache.estimator_att_cache &&
                before.t2w.vocoder.phase == after.t2w.vocoder.phase &&
                before.t2w.vocoder.rng == after.t2w.vocoder.rng && after.t2w.vocoder.speech_offset == 0 &&
                after.t2w.vocoder.source_end == 0,
            "Advancing one session modified another session's state");
    require(first.begin_turn(), "Concurrent reset after independence check failed");
    auto a = std::async(std::launch::async, [&] { return synthesize(first); });
    auto b = std::async(std::launch::async, [&] { return synthesize(second); });
    auto x = a.get(), y = b.get();
    require(x.size() == y.size(), "Concurrent stream lengths differ");
    double maximum = 0, sum = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        double error = std::abs(static_cast<double>(x[i]) - y[i]);
        maximum = std::max(maximum, error);
        sum += error * error;
    }
    std::printf("concurrent streams max=%.9g rms=%.9g\n", maximum, std::sqrt(sum / x.size()));
    require(maximum < 5e-3 && std::sqrt(sum / x.size()) < 5e-4, "Concurrent sessions differ beyond rounding tolerance");
    require(first.snapshot(before) && second.snapshot(after) && before.t2w.vocoder.rng == after.t2w.vocoder.rng &&
                before.t2w.vocoder.source_end == after.t2w.vocoder.source_end &&
                before.t2w.vocoder.speech_offset == after.t2w.vocoder.speech_offset,
            "Concurrent source consumption or offsets differed");
    std::puts("O5 concurrent session state and numerical checks passed");
}

void benchmark(Token2WavSession & session) {
    require(session.begin_turn(), "Benchmark turn reset failed");
    std::vector<double> times;
    std::vector<float> pcm;
    double first_ms = 0;
    for (int call = 0; call < 32; ++call) {
        auto start = std::chrono::steady_clock::now();
        require(session.feed_unit(std::vector<int32_t>(call ? 25 : 28, 1234), false, false, pcm),
                "Benchmark window failed");
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        require(pcm.size() == 24000, "Benchmark sample count mismatch");
        if (call == 0) {
            first_ms = ms;
        }
        if (call >= 4) {
            times.push_back(ms);
        }
    }
    Token2WavSession::Snapshot state;
    require(session.snapshot(state) && state.t2w.vocoder.mel.size() <= 80 * 39 &&
                state.t2w.vocoder.source.size() <= 480 * 36,
            "Steady-state vocoder cache exceeded its bounds");
    std::sort(times.begin(), times.end());
    double p50 = times[times.size() / 2];
    double p95 = times[static_cast<size_t>((times.size() - 1) * 0.95)];
    std::printf("O5 benchmark first_window_ms=%.3f steady_p50_ms=%.3f steady_p95_ms=%.3f p50_RTF=%.4f windows=%zu\n",
                first_ms, p50, p95, p50 / 1000.0, times.size());
    require(session.feed_unit({}, false, true, pcm), "Benchmark final flush failed");
}

// With just one window the queue is empty throughout inference. A drain must
// still see the worker as busy until the last audio callback has returned.
void check_o45_drain(const std::string & models, const std::string & device, int steps, const std::string & output) {
    omni_context ctx;
    ctx.version = omni::OmniVersion::O45;
    ctx.async = true;
    ctx.duplex_mode = true;
    ctx.use_tts = true;
    ctx.base_output_dir = output;
    ctx.t2w_config.n_timesteps = steps;
    ctx.token2wav_session = std::make_unique<Token2WavSession>();
    require(ctx.token2wav_session->init_from_prompt_cache_gguf(
                models + "/encoder.gguf", models + "/flow_matching.gguf", models + "/flow_extra.gguf",
                models + "/prompt_cache.gguf", models + "/hifigan2.gguf", device, device, ctx.t2w_config),
            "O4.5 session initialization failed");
    ctx.token2wav_initialized = true;
    T2WThreadInfo info(1);
    ctx.t2w_thread_info = &info;
    bool busy_in_callback = false;
    ctx.audio_output_cb = [&](const float *, int count, int, bool final) {
        busy_in_callback = count > 0 && final && !omni_tts_queues_empty(&ctx);
    };
    auto * event = new T2WOut;
    event->audio_tokens.assign(25, 1234);
    event->is_final = true;
    info.queue.push(event);
    ctx.stream_decode_start_time = std::chrono::high_resolution_clock::now();
    t2w_thread_running.store(true);
    std::thread worker(t2w_thread_func_cpp, &ctx, nullptr);
    const bool drained = omni_duplex_drain_tts_audio(&ctx, 30000, 100);
    {
        std::lock_guard<std::mutex> lock(info.mtx);
        t2w_thread_running.store(false);
    }
    info.cv.notify_all();
    worker.join();
    require(drained && busy_in_callback && !ctx.audio_failed.load(), "O4.5 worker drain failed");
}

void worker_checks(const std::string & models, const std::string & prompt, const std::string & device, bool graphs,
                   const std::string & output, bool duplex) {
    Token2WavSession reference;
    init(reference, models, prompt, device, graphs);
    std::vector<float> short_unit, tail, next_turn;
    const int first_tokens = duplex ? 10 : 28;
    require(reference.feed_unit(std::vector<int32_t>(first_tokens, 1234), duplex, false, short_unit),
            "Reference unit failed");
    const std::vector<int32_t> closing_tokens(duplex ? 25 : 0, 2345);
    require(reference.feed_unit(closing_tokens, false, true, tail), "Reference tail failed");
    require(reference.begin_turn() && reference.feed_unit({1234}, false, true, next_turn),
            "Reference next turn failed");
    if (duplex) {
        short_unit.insert(short_unit.begin(), 24000 - short_unit.size(), 0.0f);
    }

    omni_context ctx;
    ctx.version = omni::OmniVersion::O5;
    ctx.t2w_config = T2WConfig{T2WVersion::O5};
    ctx.duplex_mode = duplex;
    ctx.base_output_dir = output;
    ctx.token2wav_initialized = true;
    ctx.token2wav_session = std::make_unique<Token2WavSession>();
    init(*ctx.token2wav_session, models, prompt, device, graphs);
    T2WThreadInfo info(16);
    ctx.t2w_thread_info = &info;
    std::mutex mutex;
    std::condition_variable complete;
    std::vector<std::vector<float>> chunks;
    std::vector<bool> finals;
    ctx.audio_output_cb = [&](const float * pcm, int count, int sample_rate, bool final) {
        std::lock_guard<std::mutex> lock(mutex);
        require(sample_rate == 24000, "Worker sample rate mismatch");
        chunks.emplace_back(count ? std::vector<float>(pcm, pcm + count) : std::vector<float>{});
        finals.push_back(final);
        complete.notify_all();
    };
    int source_round = 5;
    if (duplex) { ctx.wav_turn_base = 9000; } // The decoder has advanced past the queued units.
    auto enqueue = [&](std::vector<int32_t> tokens, bool unit_end, bool final) {
        auto * event = new T2WOut;
        event->audio_tokens = std::move(tokens);
        if (duplex) {
            event->round_idx = source_round;
            if (unit_end || final) { ++source_round; }
        }
        event->is_chunk_end = unit_end;
        event->is_final = final;
        std::lock_guard<std::mutex> lock(info.mtx);
        info.queue.push(event);
        info.cv.notify_all();
    };
    enqueue(std::vector<int32_t>(first_tokens, 1234), true, false);
    if (duplex) {
        // Finish a normal acoustic window before the unit boundary. Its samples
        // must join the final tail in one callback and one correctly named WAV.
        for (int32_t token : closing_tokens) { enqueue({token}, false, false); }
    }
    enqueue({}, false, true);
    enqueue({1234}, false, true);
    t2w_thread_running.store(true);
    std::thread worker(t2w_thread_func_cpp, &ctx, nullptr);
    auto stop = [&]() {
        t2w_thread_running.store(false);
        info.cv.notify_all();
        worker.join();
    };
    try {
        {
            std::unique_lock<std::mutex> lock(mutex);
            require(complete.wait_for(lock, std::chrono::seconds(30), [&] { return chunks.size() >= 3; }),
                    "Worker callback timeout");
            require(chunks[0] == short_unit && chunks[1] == tail && chunks[2] == next_turn,
                    "Worker merged units/turns or changed HF padding");
            require(!finals[0] && finals[1] && finals[2], "Worker completion order mismatch");
        }
        {
            std::unique_lock<std::mutex> lock(info.mtx);
            require(info.cv.wait_for(lock, std::chrono::seconds(10),
                                     [&] { return info.queue.empty() && !info.processing.load(); }),
                    "Worker did not finish the previous turn");
        }
        if (duplex) {
            for (const char * name : {"wav_5000.wav", "wav_6001.wav", "wav_7002.wav"}) {
                require(std::ifstream(output + "/tts_wav/" + name, std::ios::binary).good(),
                        "WAV did not retain its queued unit's round");
            }
        }
        enqueue(std::vector<int32_t>(400, 2345), !duplex, false);
        {
            std::unique_lock<std::mutex> lock(info.mtx);
            require(info.cv.wait_for(lock, std::chrono::seconds(10), [&] { return info.processing.load(); }),
                    "Worker did not start computation");
            auto * queued = new T2WOut;
            queued->audio_tokens = std::vector<int32_t>(28, 999);
            queued->is_chunk_end = true;
            info.queue.push(queued);
            omni_abort_audio(&ctx);
        }
        // Match the cooperative break contract: resume after the worker has
        // discarded queued tokens and restored its prompt/vocoder state.
        {
            std::unique_lock<std::mutex> lock(info.mtx);
            require(info.cv.wait_for(lock, std::chrono::seconds(30), [&] {
                        return !ctx.break_event.load() && info.queue.empty() && !info.processing.load();
                    }),
                    "Worker did not finish break cleanup");
        }
        enqueue({1234}, false, true);
        {
            std::unique_lock<std::mutex> lock(mutex);
            require(complete.wait_for(lock, std::chrono::seconds(30), [&] { return chunks.size() >= 4; }),
                    "Abort recovery timeout");
            require(chunks.size() == 4 && chunks[3] == next_turn && finals[3],
                    "Break cleanup leaked queued audio or corrupted the new turn");
        }
        stop();
    } catch (...) {
        stop();
        throw;
    }
    std::printf("O5 %s FIFO, final and cooperative-break checks passed\n", duplex ? "HF duplex" : "simplex");
}
// Compare short windows to raw float32 mel recorded by the reference implementation.
void check_step_mel(const std::string & models, int steps, const char * device, const char * path) {
    T2WConfig config{T2WVersion::O5};
    config.n_timesteps = steps;
    omni::flow::Token2Mel flow;
    require(flow.load_model(models + "/encoder.gguf", models + "/flow_matching.gguf",
                            models + "/flow_extra.gguf", device, 8, "", config), "Flow load failed");
    omni::flow::Token2Mel::PromptBundle prompt;
    prompt.T_prompt_token = 28;
    prompt.T_prompt_mel = (prompt.T_prompt_token - 3) * 2;
    for (int i = 0; i < prompt.T_prompt_token; ++i) { prompt.prompt_tokens_bt.push_back(i * 17); }
    for (int i = 0; i < prompt.T_prompt_mel * 80; ++i) { prompt.prompt_mel_btc.push_back((i % 65 - 32) / 32.0f); }
    for (int i = 0; i < 192; ++i) { prompt.spk_bc.push_back((i % 7 + 1) / 7.0f); }
    require(flow.start_stream_with_prompt(prompt), "Native prompt setup failed");
    std::ifstream reference(path, std::ios::binary);
    require(reference.is_open(), "Could not open reference mel");
    std::vector<float> long_tail(2 * 7 * 80), short_tail(2 * 80);
    for (auto * expected : {&long_tail, &short_tail}) {
        require(bool(reference.read(reinterpret_cast<char *>(expected->data()), expected->size() * sizeof(float))),
                "Incomplete mel reference");
    }
    // Rebuild the first shape after using the shorter graph in the same session.
    for (const auto * expected : {&long_tail, &short_tail, &long_tail}) {
        const size_t n = expected->size() / (2 * 80);
        std::vector<float> mel;
        require(flow.begin_turn() && flow.push_tokens(std::vector<int32_t>(n, 1234), true, mel),
                "Final flow window failed");
        require(mel.size() == expected->size() &&
                std::memcmp(mel.data(), expected->data(), mel.size() * sizeof(float)) == 0,
                "Mel differs from reference");
    }
    require(reference.peek() == std::char_traits<char>::eof(), "Unexpected trailing reference data");
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s model_dir prompt_cache.gguf cpu|gpu:N graphs:0|1 output_dir\n"
                             "       %s --check-step-mel model_dir steps cpu|gpu:N reference.f32\n"
                             "       %s --check-prompt model_dir prompt_cache.gguf device steps\n"
                             "       %s --check-o45-drain model_dir device steps output_dir\n",
                             argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }
    try {
        if (std::string(argv[1]) == "--check-o45-drain") {
            check_o45_drain(argv[2], argv[3], std::stoi(argv[4]), argv[5]);
            return 0;
        }
        if (std::string(argv[1]) == "--check-prompt") {
            ggml_backend_load_all();
            check_prompt_turns(argv[2], argv[3], argv[4], std::stoi(argv[5]));
            return 0;
        }
        check_relative_positions();
        check_chunk_keys();
        ggml_backend_load_all();
        for (int frames : {1, 4}) {
            for (bool history : {false, true}) { check_chunk_convolution(frames, history); }
        }
        if (std::string(argv[1]) == "--check-step-mel") {
            check_step_mel(argv[2], std::stoi(argv[3]), argv[4], argv[5]);
            return 0;
        }
        check_fused_qkv_storage(argv[1]);
        if (std::string(argv[3]) != "cpu") { check_metal_queue_copy(); }
        check_vocoder_history(argv[1], argv[3]);
        Token2WavSession session;
        bool graphs = std::string(argv[4]) == "1";
        init(session, argv[1], argv[2], argv[3], graphs);
        session_checks(session);
        concurrent_checks(session, argv[1], argv[2], argv[3], graphs);
        worker_checks(argv[1], argv[2], argv[3], graphs, std::string(argv[5]) + "/duplex", true);
        worker_checks(argv[1], argv[2], argv[3], graphs, std::string(argv[5]) + "/simplex", false);
        check_fused_qkv_storage(argv[1]);
        if (std::string(argv[3]) != "cpu") {
            benchmark(session);
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "O5 session test failed: %s\n", error.what());
        return 1;
    }
}
