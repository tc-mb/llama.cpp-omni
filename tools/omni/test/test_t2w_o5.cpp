#include "token2wav/causal-vocoder.h"
#include "token2wav/token2wav-impl.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace omni::vocoder;

bool report_only = false;
size_t numerical_failures = 0;
std::string pcm_output_dir;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<float> floats(omni::vocoder::hifigan2::hg2_gguf_model_loader & fixture, const std::string & name) {
    auto * tensor = fixture.hg_gguf_model_loader_get_tensor(name);
    if (!tensor) {
        return {};
    }
    require(tensor->type == GGML_TYPE_F32, "Invalid fixture type: " + name);
    std::vector<float> result(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, result.data(), 0, ggml_nbytes(tensor));
    return result;
}

template <typename T>
void compare(const std::string & label, const std::vector<T> & actual, const std::vector<T> & expected,
             double max_limit, double rms_limit) {
    require(actual.size() == expected.size(), label + " sample count mismatch: " + std::to_string(actual.size()) +
                                                  " != " + std::to_string(expected.size()));
    double maximum = 0;
    double square = 0, reference_square = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        require(std::isfinite(actual[i]) && std::isfinite(expected[i]), label + " nonfinite value");
        double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
        maximum = std::max(maximum, error);
        square += error * error;
        reference_square += static_cast<double>(expected[i]) * expected[i];
    }
    double rms = actual.empty() ? 0 : std::sqrt(square / actual.size());
    double reference_rms = actual.empty() ? 0 : std::sqrt(reference_square / actual.size());
    std::printf("%s samples=%zu max=%.9g rms=%.9g reference_rms=%.9g nrmse=%.9g\n", label.c_str(), actual.size(),
                maximum, rms, reference_rms,
                reference_rms > 0 ? rms / reference_rms : (rms == 0 ? 0 : std::numeric_limits<double>::infinity()));
    if (maximum > max_limit || rms > rms_limit) {
        ++numerical_failures;
        require(report_only, label + " numerical alignment failed");
    }
}

int test_result() {
    if (report_only) {
        std::printf("O5 numerical report: %zu comparisons exceed existing limits\n", numerical_failures);
    }
    return numerical_failures == 0 ? 0 : 1;
}

int cuda_graph_control_check(const std::string & device_name) {
    ggml_backend_load_all();
    auto * device = ggml_backend_dev_by_name(device_name.c_str());
    if (!device) {
        std::puts("CUDA graph control test skipped: device unavailable");
        return 77;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    require(backend != nullptr, "CUDA backend initialization failed");
    auto * reg = ggml_backend_dev_backend_reg(device);
    require(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_disable_graph") != nullptr,
            "Missing omni CUDA graph-disable extension; preserve it on upstream sync");
    using StatsReader = void (*)(ggml_backend_t, uint64_t *, uint64_t *);
    auto reader =
        reinterpret_cast<StatsReader>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_get_graph_stats"));
    require(reader != nullptr, "CUDA graph statistics unavailable");
    if (std::getenv("GGML_CUDA_DISABLE_GRAPHS")) {
        std::puts("CUDA graph control test skipped: graphs disabled by environment");
        return 77;
    }

    ggml_context_ptr ctx(ggml_init({4 * 1024 * 1024, nullptr, true}));
    require(ctx != nullptr, "Graph control context allocation failed");
    auto * hot_input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);
    auto * cold_input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 48);
    ggml_set_input(hot_input);
    ggml_set_input(cold_input);
    auto * hot_output = ggml_scale(ctx.get(), hot_input, 2.0f);
    auto * cold_output = ggml_scale(ctx.get(), cold_input, 3.0f);
    ggml_set_output(hot_output);
    ggml_set_output(cold_output);
    auto * hot_graph = ggml_new_graph(ctx.get());
    auto * cold_graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(hot_graph, hot_output);
    ggml_build_forward_expand(cold_graph, cold_output);
    auto * buft = ggml_backend_get_default_buffer_type(backend.get());
    ggml_gallocr_ptr hot_alloc(ggml_gallocr_new(buft));
    ggml_gallocr_ptr cold_alloc(ggml_gallocr_new(buft));
    require(hot_alloc != nullptr && cold_alloc != nullptr, "Graph control allocator creation failed");
    require(ggml_gallocr_alloc_graph(hot_alloc.get(), hot_graph) &&
                ggml_gallocr_alloc_graph(cold_alloc.get(), cold_graph),
            "Graph control buffer allocation failed");

    auto evaluate = [&](ggml_cgraph * graph, ggml_tensor * input, ggml_tensor * output, float scale, int seed) {
        std::vector<float> values(ggml_nelements(input));
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(i) + seed;
        }
        ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
        require(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS,
                "Graph control compute failed");
        std::vector<float> actual(values.size());
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
        for (size_t i = 0; i < values.size(); ++i) {
            require(actual[i] == values[i] * scale, "Graph compute or replay returned stale/incorrect output");
        }
    };
    uint64_t captures = 0, launches = 0;
    omni_set_cuda_disable_graph(backend.get(), true);
    for (int call = 0; call < 3; ++call) {
        evaluate(hot_graph, hot_input, hot_output, 2.0f, call);
    }
    reader(backend.get(), &captures, &launches);
    require(captures == 0 && launches == 0, "Disabled graph still captured or replayed");
    omni_set_cuda_disable_graph(backend.get(), false);
    for (int call = 0; call < 3; ++call) {
        evaluate(hot_graph, hot_input, hot_output, 2.0f, call + 3);
    }
    reader(backend.get(), &captures, &launches);
    require(captures > 0 && launches > captures, "Graph control did not restore capture/replay");
    const uint64_t hot_captures = captures, hot_launches = launches;

    omni_set_cuda_disable_graph(backend.get(), true);
    for (int call = 0; call < 3; ++call) {
        evaluate(cold_graph, cold_input, cold_output, 3.0f, call);
    }
    omni_set_cuda_disable_graph(backend.get(), false);
    reader(backend.get(), &captures, &launches);
    require(captures == hot_captures && launches == hot_launches, "Eager tail changed graph capture statistics");
    evaluate(hot_graph, hot_input, hot_output, 2.0f, 9);
    reader(backend.get(), &captures, &launches);
    require(captures == hot_captures && launches == hot_launches + 1,
            "Eager tail invalidated the hot capture or left graph execution disabled");
    auto * fresh = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1, 80);
    auto * cache = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 55, 80);
    ggml_set_input(fresh);
    ggml_set_input(cache);
    ggml_set_output(cache);
    auto * first_frame = ggml_view_2d(ctx.get(), cache, 1, 80, cache->nb[1], 0);
    auto * copy_graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(copy_graph, ggml_cpy(ctx.get(), fresh, first_frame));
    ggml_gallocr_ptr copy_alloc(ggml_gallocr_new(buft));
    require(copy_alloc && ggml_gallocr_alloc_graph(copy_alloc.get(), copy_graph), "Strided-copy allocation failed");
    std::vector<float> values(80), actual(55 * 80, 0.0f);
    for (size_t c = 0; c < values.size(); ++c) {
        values[c] = static_cast<float>(c + 1);
    }
    ggml_backend_tensor_set(fresh, values.data(), 0, values.size() * sizeof(float));
    ggml_backend_tensor_set(cache, actual.data(), 0, actual.size() * sizeof(float));
    omni_set_cuda_disable_graph(backend.get(), true);
    require(ggml_backend_graph_compute(backend.get(), copy_graph) == GGML_STATUS_SUCCESS,
            "Strided-copy compute failed");
    omni_set_cuda_disable_graph(backend.get(), false);
    ggml_backend_tensor_get(cache, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t c = 0; c < values.size(); ++c) {
        for (size_t t = 0; t < 55; ++t) {
            require(actual[c * 55 + t] == (t == 0 ? values[c] : 0.0f),
                    "Single-frame append ignored the persistent cache stride");
        }
    }
    std::printf("CUDA graph control passed: captures=%llu launches=%llu\n", (unsigned long long) captures,
                (unsigned long long) launches);
    return 0;
}

std::vector<double> doubles(omni::vocoder::hifigan2::hg2_gguf_model_loader & fixture, const std::string & name) {
    auto * tensor = fixture.hg_gguf_model_loader_get_tensor(name);
    require(tensor != nullptr, "Missing phase fixture: " + name);
    if (tensor->type == GGML_TYPE_F32) {
        auto values = floats(fixture, name);
        return std::vector<double>(values.begin(), values.end());
    }
    require(tensor->type == GGML_TYPE_F64, "Invalid phase fixture type: " + name);
    std::vector<double> result(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, result.data(), 0, ggml_nbytes(tensor));
    return result;
}

void compare_phase(const std::string & label, const std::vector<double> & actual, const std::vector<double> & expected,
                   double max_limit, double rms_limit) {
    require(actual.size() == expected.size(), label + " phase count mismatch");
    std::vector<double> distance(actual.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        require(std::isfinite(actual[i]) && std::isfinite(expected[i]) && actual[i] >= 0 && actual[i] < 1 &&
                    expected[i] >= 0 && expected[i] < 1,
                label + " phase outside [0,1)");
        double difference = std::abs(actual[i] - expected[i]);
        distance[i] = std::min(difference, 1.0 - difference);
    }
    compare(label, distance, std::vector<double>(distance.size(), 0), max_limit, rms_limit);
}

void write_pcm(const std::string & label, const std::vector<float> & pcm) {
    if (pcm_output_dir.empty()) {
        return;
    }
    std::filesystem::create_directories(pcm_output_dir);
    std::ofstream output(std::filesystem::path(pcm_output_dir) / (label + ".f32"), std::ios::binary);
    require(output.is_open(), "PCM report output unavailable");
    if (!pcm.empty()) {
        output.write(reinterpret_cast<const char *>(pcm.data()), pcm.size() * sizeof(float));
    }
    require(output.good(), "PCM report output failed");
}

int long_phase_check(const std::string & model_path, const std::string & device) {
    CausalHiFTModel model;
    require(model.load(model_path, device), "Long-phase model load failed");
    std::vector<float> source;
    constexpr int total_frames = 300 * 50;
    for (float pitch : {120.0f, 220.0f, 440.0f}) {
        std::array<double, 9> phase{}, reference{}, drift{};
        double maximum = 0;
        for (int start = 0; start < total_frames; start += 16) {
            const int frames = std::min(16, total_frames - start);
            const auto previous = phase, previous_reference = reference;
            std::vector<float> f0(frames, pitch), noise(frames * 480 * 9, 0.0f);
            require(model.excitation(f0, noise, phase, source), "Long-phase source compute failed");
            require(std::all_of(source.begin(), source.end(), [](float value) { return std::isfinite(value); }),
                    "Long-phase source became nonfinite");
            for (int h = 0; h < 9; ++h) {
                const float increment = std::fmod(pitch * static_cast<float>(h + 1) * (1.0f / 24000.0f), 1.0f);
                double sum = 0;
                for (int t = 0; t < frames; ++t) {
                    sum += static_cast<double>(increment);
                }
                const double cycles = sum * 480 + reference[h];
                reference[h] = cycles - std::floor(cycles);
                require(std::isfinite(phase[h]) && phase[h] >= 0 && phase[h] < 1, "Long-phase state outside [0,1)");
                double error = std::abs(phase[h] - reference[h]);
                maximum = std::max(maximum, std::min(error, 1.0 - error));
                double step_error = (phase[h] - previous[h]) - (reference[h] - previous_reference[h]);
                drift[h] += step_error - std::round(step_error);
            }
        }
        const double frequency_bias = drift[0] / 300.0;
        std::printf("phase_300s pitch_hz=%.0f max_circular_cycles=%.9g fundamental_drift_cycles=%.9g bias_hz=%.9g\n",
                    pitch, maximum, drift[0], frequency_bias);
        require(std::abs(frequency_bias) < 1e-3, "FP32 long-phase frequency bias exceeded 0.001 Hz");
    }
    return 0;
}

uint32_t count(gguf_context * metadata, const std::string & name) {
    auto key = gguf_find_key(metadata, name.c_str());
    require(key >= 0 && gguf_get_kv_type(metadata, key) == GGUF_TYPE_UINT32, "Missing fixture count: " + name);
    return gguf_get_val_u32(metadata, key);
}

std::vector<int32_t> tokens(omni::vocoder::hifigan2::hg2_gguf_model_loader & fixture, const std::string & name) {
    auto * tensor = fixture.hg_gguf_model_loader_get_tensor(name);
    require(tensor && tensor->type == GGML_TYPE_I32, "Missing token fixture: " + name);
    std::vector<int32_t> result(ggml_nelements(tensor));
    ggml_backend_tensor_get(tensor, result.data(), 0, ggml_nbytes(tensor));
    return result;
}

void stft_check(omni::vocoder::hifigan2::hg2_gguf_model_loader & fixture, ggml_backend_t backend) {
    using namespace omni::vocoder::hifigan2;
    if (!fixture.hg_gguf_model_loader_get_tensor("source.stft_real")) {
        return;
    }
    auto input = floats(fixture, "source.out");
    auto * ctx = ggml_init({16 * 1024 * 1024, nullptr, false});
    require(ctx != nullptr, "STFT context allocation failed");
    hg2_stft16_params dsp;
    dsp.hg_stft16_params_init(ctx);
    auto * source = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input.size(), 1);
    std::memcpy(source->data, input.data(), input.size() * sizeof(float));
    ggml_tensor *real = nullptr, *imag = nullptr;
    require(hg2_stft16::hg_stft16_build_graph(ctx, dsp, source, &real, &imag), "STFT build failed");
    auto * graph = ggml_new_graph_custom(ctx, 2048, false);
    ggml_build_forward_expand(graph, real);
    ggml_build_forward_expand(graph, imag);
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "STFT compute failed");
    for (auto part : {std::make_pair(real, "source.stft_real"), std::make_pair(imag, "source.stft_imag")}) {
        auto * tensor = part.first;
        std::vector<float> actual(ggml_nelements(tensor));
        for (int64_t f = 0; f < 9; ++f) {
            for (int64_t t = 0; t < tensor->ne[1]; ++t) {
                std::memcpy(&actual[f * tensor->ne[1] + t],
                            static_cast<char *>(tensor->data) + f * tensor->nb[0] + t * tensor->nb[1], sizeof(float));
            }
        }
        compare(part.second, actual, floats(fixture, part.second), 2e-5, 2e-6);
    }
    ggml_free(ctx);
}

void run(const std::string & model_path, const std::string & fixture_path, const std::string & device, bool graphs) {
    CausalHiFTModel model;
    require(model.load(model_path, device), "Causal model load failed");
    model.set_cuda_graphs(graphs);
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    require(backend != nullptr, "CPU fixture backend unavailable");
    {
        omni::vocoder::hifigan2::hg2_gguf_model_loader fixture;
        require(fixture.hg_gguf_model_loader_load_from_file(fixture_path, backend), "Fixture load failed");
        auto noise = floats(fixture, "noise");
        stft_check(fixture, backend);
        for (int frames : {1, 4, 9, 16, 27}) {
            for (bool final : {false, true}) {
                if (!final && frames <= 3) {
                    continue;
                }
                auto tag = "f0." + std::to_string(frames) + "." + std::to_string(final);
                std::vector<float> f0;
                require(model.predict_f0(floats(fixture, tag + ".mel"), frames, final, f0), tag + " compute failed");
                auto expected = floats(fixture, tag + ".out");
                require(f0.size() == expected.size(), "F0 frame count mismatch");
                size_t voiced_mismatches = 0;
                for (size_t i = 0; i < f0.size(); ++i) {
                    voiced_mismatches += (f0[i] > 10.0f) != (expected[i] > 10.0f);
                }
                std::printf("%s voiced_mismatches=%zu\n", tag.c_str(), voiced_mismatches);
                require(voiced_mismatches == 0, "F0 voiced/unvoiced classification changed");
                compare(tag, f0, expected, 3e-4, 5e-5);
            }
        }
        std::array<double, 9> phase{};
        std::vector<float> source;
        auto f0 = floats(fixture, "source.f0");
        require(
            model.excitation(f0, std::vector<float>(noise.begin(), noise.begin() + f0.size() * 480 * 9), phase, source),
            "Source computation failed");
        compare("source", source, floats(fixture, "source.out"), 2e-6, 3e-7);
        compare_phase("phase", std::vector<double>(phase.begin(), phase.end()), doubles(fixture, "source.phase"), 2e-4,
                      5e-5);
        {
            auto mel = floats(fixture, "case.0.0.mel");
            std::vector<float> f0, staged_source, staged_pcm, fused_pcm;
            std::array<double, 9> staged_phase{};
            require(model.predict_f0(mel, 1, true, f0), "Single-frame F0 diagnostic failed");
            require(model.excitation(f0, std::vector<float>(noise.begin(), noise.begin() + 480 * 9), staged_phase,
                                     staged_source),
                    "Single-frame source diagnostic failed");
            require(model.decode(mel, staged_source, 1, true, staged_pcm), "Single-frame decoder diagnostic failed");
            BoundedVocoderRunner runner(model);
            runner.set_reference_noise(noise);
            require(runner.stream(mel, true, fused_pcm), "Single-frame fused diagnostic failed");
            const auto & state = runner.state();
            compare("single_frame.mel", state.mel, mel, 0, 0);
            compare("single_frame.source", state.source, staged_source, 2e-6, 3e-7);
            compare_phase("single_frame.phase", std::vector<double>(state.phase.begin(), state.phase.end()),
                          std::vector<double>(staged_phase.begin(), staged_phase.end()), 1e-6, 1e-6);
            compare("single_frame.pcm", fused_pcm, staged_pcm, 2e-3, 2e-4);
            std::printf(
                "single_frame f0=%.9g phase_actual=%.9g phase_staged=%.9g source_actual=%.9g source_staged=%.9g\n",
                f0[0], state.phase[0], staged_phase[0], state.source[0], staged_source[0]);
        }
        auto n_cases = count(fixture.ctx_gguf, "fixture.cases");
        for (uint32_t index = 0; index < n_cases; ++index) {
            BoundedVocoderRunner runner(model);
            runner.set_reference_noise(noise);
            auto prefix = "case." + std::to_string(index);
            auto calls = count(fixture.ctx_gguf, prefix + ".calls");
            std::vector<float> full_mel;
            std::vector<float> pcm;
            BoundedVocoderState snapshot;
            for (uint32_t call = 0; call < calls; ++call) {
                auto tag = prefix + "." + std::to_string(call);
                auto mel = floats(fixture, tag + ".mel");
                omni::flow::Token2Mel::append_bct_along_time(mel, 1, 80, full_mel);
                snapshot = runner.state();
                require(runner.stream(mel, false, pcm), tag + " stream failed");
                compare(tag, pcm, floats(fixture, tag + ".pcm"), 2e-3, 2e-4);
                write_pcm(tag + ".pcm", pcm);
                const auto & state = runner.state();
                compare_phase(tag + ".phase", std::vector<double>(state.phase.begin(), state.phase.end()),
                              doubles(fixture, tag + ".phase"), 1e-3, 5e-4);
                auto key = gguf_find_key(fixture.ctx_gguf, (tag + ".offsets").c_str());
                require(key >= 0 && gguf_get_arr_n(fixture.ctx_gguf, key) == 4, "Missing offsets");
                const auto * offsets = static_cast<const int32_t *>(gguf_get_arr_data(fixture.ctx_gguf, key));
                require(state.mel_offset == offsets[0] && state.source_offset == offsets[1] &&
                            state.source_end == offsets[2] && state.speech_offset == offsets[3],
                        tag + " offset mismatch");
                if (call + 1 == calls) {
                    auto expected = pcm;
                    auto incompatible = runner.state();
                    incompatible.precision_revision = 1;
                    require(!runner.restore(incompatible), "Old FP64 vocoder state accepted");
                    require(runner.restore(snapshot), "Snapshot restore failed");
                    require(runner.stream(mel, false, pcm), "Restored stream failed");
                    compare(tag + ".restore", pcm, expected, 0, 0);
                }
            }
            require(runner.stream({}, true, pcm), prefix + " empty final failed");
            compare(prefix + ".tail", pcm, floats(fixture, prefix + ".tail"), 2e-3, 2e-4);
            write_pcm(prefix + ".tail", pcm);
            require(runner.stream({}, true, pcm) && pcm.empty(), "Repeated empty final must be idempotent");
            require(!runner.stream(std::vector<float>(80, 0), false, pcm), "Finalized stream accepted mel");
            runner.reset();
            require(runner.stream(full_mel, true, pcm), prefix + " only-final stream failed");
            compare(prefix + ".only_final", pcm, floats(fixture, prefix + ".only_final"), 2e-3, 2e-4);
            write_pcm(prefix + ".only_final", pcm);
        }
    }
    uint64_t captures = 0, replays = 0;
    if (model.graph_stats(captures, replays)) {
        std::printf("vocoder CUDA captures=%llu replays=%llu\n", (unsigned long long) captures,
                    (unsigned long long) replays);
        require(graphs ? captures > 0 && replays > captures : captures == 0 && replays == 0,
                "Vocoder graph mode was not exercised");
    }
    ggml_backend_free(backend);
}

void compare_cache(omni::vocoder::hifigan2::hg2_gguf_model_loader & fixture, const std::string & prefix,
                   const omni::flow::flowStreamCacheHost & cache, bool cpu) {
    const std::pair<const char *, const std::vector<uint8_t> *> parts[] = {
        {"conformer_cnn_cache", &cache.conformer_cnn_cache},
        {"conformer_att_cache", &cache.conformer_att_cache},
        {"estimator_cnn_cache", &cache.estimator_cnn_cache},
        {"estimator_att_cache", &cache.estimator_att_cache}};
    for (auto part : parts) {
        auto expected = floats(fixture, prefix + part.first);
        if (expected.empty()) {
            continue;
        }
        std::vector<float> actual(part.second->size() / sizeof(float));
        std::memcpy(actual.data(), part.second->data(), part.second->size());
        compare(prefix + part.first, actual, expected, cpu ? 1e-2 : 5e-4, cpu ? 5e-4 : 5e-5);
    }
}

void run_config(const std::string & model_dir, const std::string & fixture_path, const std::string & prompt_path,
                const std::string & device) {
    using namespace omni::flow;
    require(T2WConfig{}.n_timesteps == 10 && T2WConfig{T2WVersion::O5}.n_timesteps == 10,
            "Python reference defaults must use 10 steps for both versions");
    require(T2WConfig::deployment_defaults().n_timesteps == 5 &&
                T2WConfig::deployment_defaults(T2WVersion::O5).n_timesteps == 10,
            "Deployment defaults changed");

    T2WConfig config{T2WVersion::O5};
    config.n_timesteps = 5;
    Token2Mel five_step;
    require(five_step.load_model(model_dir + "/encoder.gguf", model_dir + "/flow_matching.gguf",
                                 model_dir + "/flow_extra.gguf", device, 8, "", config),
            "Five-step model load failed");
    config.n_timesteps = 10;
    require(five_step.config().n_timesteps == 5, "Caller changed an initialized model's config");
    require(!five_step.start_stream_with_prompt_cache_gguf(prompt_path),
            "Ten-step prompt cache silently overrode the five-step config");

    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    {
        omni::vocoder::hifigan2::hg2_gguf_model_loader fixture;
        require(fixture.hg_gguf_model_loader_load_from_file(fixture_path, backend), "Config fixture load failed");
        Token2Mel::PromptBundle prompt;
        prompt.prompt_tokens_bt = tokens(fixture, "prompt.tokens");
        prompt.prompt_mel_btc = floats(fixture, "prompt.mel");
        prompt.spk_bc = floats(fixture, "prompt.spk");
        prompt.T_prompt_token = prompt.prompt_tokens_bt.size();
        prompt.T_prompt_mel = prompt.prompt_mel_btc.size() / 80;
        require(five_step.start_stream_with_prompt(prompt), "Five-step native prompt setup failed");
        std::vector<float> mel;
        require(five_step.push_tokens(std::vector<int32_t>{1234}, true, mel) && mel.size() == 2 * 80,
                "Five-step short-final inference failed");
        O5FlowSnapshot state;
        require(five_step.snapshot(state) && state.cache.n_timesteps == 5,
                "Native setup/inference ignored the configured step count");
        require(five_step.begin_turn() && five_step.snapshot(state) && state.cache.n_timesteps == 5,
                "New turn changed the configured step count");
    }
    ggml_backend_free(backend);

    Token2Mel ten_step;
    require(ten_step.load_model(model_dir + "/encoder.gguf", model_dir + "/flow_matching.gguf",
                                model_dir + "/flow_extra.gguf", device, 8, "", config),
            "Ten-step model load failed");
    config.n_timesteps = 5;
    config.temperature = 0.5f;
    require(ten_step.start_stream_with_prompt_cache_gguf(prompt_path), "Matching prompt cache rejected");
    ten_step.reset_stream();
    require(ten_step.start_stream_with_prompt_cache_gguf(prompt_path), "Prompt restart changed config");
    O5FlowSnapshot state;
    require(ten_step.snapshot(state) && state.cache.n_timesteps == 10 && ten_step.config().temperature == 1.0f,
            "Prompt import/reset changed the initialized config");
    std::puts("T2W config ownership, prompt compatibility and configurable-step inference passed");
}

void run_flow(const std::string & model_dir, const std::string & fixture_path, const std::string & prompt_path,
              const std::string & device, bool graphs) {
    using namespace omni::flow;
    Token2Mel model;
    require(model.load_model(model_dir + "/encoder.gguf", model_dir + "/flow_matching.gguf",
                             model_dir + "/flow_extra.gguf", device, 8, "", T2WConfig{T2WVersion::O5}),
            "Flow model load failed");
    model.set_cuda_graphs(graphs);
    require(model.start_stream_with_prompt_cache_gguf(prompt_path), "O5 prompt cache load failed");
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    {
        omni::vocoder::hifigan2::hg2_gguf_model_loader fixture;
        require(fixture.hg_gguf_model_loader_load_from_file(fixture_path, backend), "Flow fixture load failed");
        auto cases = count(fixture.ctx_gguf, "fixture.cases");
        for (uint32_t index = 0; index < cases; ++index) {
            require(model.begin_turn(), "Flow begin_turn failed");
            auto prefix = "case." + std::to_string(index) + ".";
            auto calls = count(fixture.ctx_gguf, "case." + std::to_string(index) + ".calls");
            for (uint32_t call = 0; call < calls; ++call) {
                auto tag = prefix + std::to_string(call) + ".";
                auto ids = tokens(fixture, tag + "tokens");
                auto key = gguf_find_key(fixture.ctx_gguf, (tag + "final").c_str());
                require(key >= 0, "Missing final flag");
                bool final = gguf_get_val_bool(fixture.ctx_gguf, key);
                auto noise = floats(fixture, tag + "noise");
                model.set_reference_noise(noise);
                std::vector<float> mel;
                require(model.push_tokens(ids, final, mel), tag + " inference failed");
                compare(tag + "mel", mel, floats(fixture, tag + "mel"), device == "cpu" ? 5e-3 : 5e-4,
                        device == "cpu" ? 5e-4 : 5e-5);
                O5FlowSnapshot snapshot;
                require(model.snapshot(snapshot), "Device cache snapshot failed");
                compare_cache(fixture, tag, snapshot.cache, device == "cpu");
                if (call == 1 && index + 1 == cases) {
                    require(model.begin_turn(), "Reset before restore failed");
                    require(model.restore(snapshot), "Device cache restore failed");
                }
            }
        }
        require(model.begin_turn(), "Final begin_turn failed");
        std::vector<float> mel;
        for (int n : {0, 1, 2, 3}) {
            std::vector<int32_t> tokens(n, 42);
            require(!model.push_tokens(tokens, false, mel), "Short nonfinal flow input accepted");
        }
        require(model.push_tokens(nullptr, 0, true, mel) && mel.empty(), "Empty final advanced flow");
        uint64_t captures = 0, replays = 0;
        if (model.graph_stats(captures, replays)) {
            std::printf("flow CUDA captures=%llu replays=%llu\n", (unsigned long long) captures,
                        (unsigned long long) replays);
            require(graphs ? captures > 0 && replays > captures : captures == 0 && replays == 0,
                    "Flow graph mode was not exercised");
        }
        if (!report_only) {
            std::puts("O5 flow cache and mel alignment passed");
        }
        Token2Mel::PromptBundle prompt;
        prompt.B = 1;
        prompt.prompt_tokens_bt = tokens(fixture, "prompt.tokens");
        prompt.prompt_mel_btc = floats(fixture, "prompt.mel");
        prompt.spk_bc = floats(fixture, "prompt.spk");
        prompt.T_prompt_token = prompt.prompt_tokens_bt.size();
        prompt.T_prompt_mel = prompt.prompt_mel_btc.size() / 80;
        model.set_reference_noise(floats(fixture, "prompt.noise"));
        require(model.start_stream_with_prompt(prompt), "Native prompt setup failed");
        O5FlowSnapshot initialized;
        require(model.snapshot(initialized), "Native prompt snapshot failed");
        omni::vocoder::hifigan2::hg2_gguf_model_loader prompt_fixture;
        require(prompt_fixture.hg_gguf_model_loader_load_from_file(prompt_path, backend), "Prompt fixture load failed");
        compare_cache(prompt_fixture, "prompt_cache.", initialized.cache, device == "cpu");
        if (!report_only) {
            std::puts("O5 native prompt setup alignment passed");
        }
    }
    ggml_backend_free(backend);
}

void run_e2e(const std::string & models, const std::string & data, const std::string & device, bool graphs) {
    using namespace omni::flow;
    Token2Wav model;
    require(model.load_models(models + "/encoder.gguf", models + "/flow_matching.gguf", models + "/flow_extra.gguf",
                              models + "/causal_hift.gguf", device, device, "", T2WConfig{T2WVersion::O5}),
            "T2W model load failed");
    model.set_cuda_graphs(graphs);
    require(model.start_stream_with_prompt_cache_gguf(data + "/prompt_cache.gguf"), "T2W prompt load failed");
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    {
        omni::vocoder::hifigan2::hg2_gguf_model_loader fixture;
        require(fixture.hg_gguf_model_loader_load_from_file(data + "/flow-fixture.gguf", backend),
                "T2W fixture load failed");
        model.set_reference_vocoder_noise(floats(fixture, "source_noise"));
        require(fixture.hg_gguf_model_loader_get_tensor("source_noise"), "End-to-end fixture requires --vocoder");
        auto cases = count(fixture.ctx_gguf, "fixture.cases");
        for (uint32_t index = 0; index < cases; ++index) {
            require(model.begin_turn(), "T2W begin_turn failed");
            auto calls = count(fixture.ctx_gguf, "case." + std::to_string(index) + ".calls");
            for (uint32_t call = 0; call < calls; ++call) {
                auto tag = "case." + std::to_string(index) + "." + std::to_string(call) + ".";
                auto ids = tokens(fixture, tag + "tokens");
                auto key = gguf_find_key(fixture.ctx_gguf, (tag + "final").c_str());
                require(key >= 0, "Missing T2W final flag");
                bool final = gguf_get_val_bool(fixture.ctx_gguf, key);
                model.set_reference_flow_noise(floats(fixture, tag + "noise"));
                std::vector<float> pcm;
                int64_t samples = 0;
                require(model.push_tokens_window(ids, final, pcm, samples), tag + " T2W inference failed");
                if (fixture.hg_gguf_model_loader_get_tensor(tag + "phase")) {
                    Token2Wav::Snapshot state;
                    require(model.snapshot(state), "Vocoder trace snapshot failed");
                    compare_phase(tag + "phase_cycles",
                                  std::vector<double>(state.vocoder.phase.begin(), state.vocoder.phase.end()),
                                  doubles(fixture, tag + "phase"), 1e-2, 5e-3);
                    compare(tag + "source", state.vocoder.source, floats(fixture, tag + "source"), 5e-4, 2e-4);
                }
                compare(tag + "pcm", pcm, floats(fixture, tag + "pcm"), 2e-2, 1e-3);
                write_pcm(tag + "pcm", pcm);
            }
        }
    }
    ggml_backend_free(backend);
    if (!report_only) {
        std::puts("O5 tokens-to-PCM reference alignment passed");
    }
}
} // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (const char * output = std::getenv("OMNI_T2W_TEST_PCM_DIR")) {
        pcm_output_dir = output;
    }
    if (argc > 1 && std::string(argv[argc - 1]) == "--report-only") {
        report_only = true;
        --argc;
    }
    if (argc == 3 && std::string(argv[1]) == "--cuda-graph-control") {
        try {
            return cuda_graph_control_check(argv[2]);
        } catch (const std::exception & error) {
            std::fprintf(stderr, "CUDA graph control test failed: %s\n", error.what());
            return 1;
        }
    }
    if (argc == 4 && std::string(argv[1]) == "--phase-long") {
        try {
            return long_phase_check(argv[2], argv[3]);
        } catch (const std::exception & error) {
            std::fprintf(stderr, "Long-phase test failed: %s\n", error.what());
            return 1;
        }
    }
    if (argc == 6 && std::string(argv[1]) == "--e2e") {
        try {
            run_e2e(argv[2], argv[3], argv[4], std::string(argv[5]) == "1");
            return test_result();
        } catch (const std::exception & error) {
            std::fprintf(stderr, "O5 T2W end-to-end test failed: %s\n", error.what());
            return 1;
        }
    }
    if (argc == 7 && std::string(argv[1]) == "--flow") {
        try {
            run_flow(argv[2], argv[3], argv[4], argv[5], std::string(argv[6]) == "1");
            return test_result();
        } catch (const std::exception & error) {
            std::fprintf(stderr, "O5 flow test failed: %s\n", error.what());
            return 1;
        }
    }
    if (argc == 6 && std::string(argv[1]) == "--config") {
        try {
            run_config(argv[2], argv[3], argv[4], argv[5]);
            return 0;
        } catch (const std::exception & error) {
            std::fprintf(stderr, "T2W config test failed: %s\n", error.what());
            return 1;
        }
    }
    if (argc < 3 || argc > 5) {
        std::fprintf(
            stderr,
            "usage: %s causal_hift.gguf fixture.gguf [cpu|gpu:N] [graphs:0|1] [--report-only]\n"
            "       %s --flow models flow-fixture.gguf prompt_cache.gguf cpu|gpu:N graphs:0|1 [--report-only]\n"
            "       %s --e2e models fixture_dir cpu|gpu:N graphs:0|1 [--report-only]\n"
            "       %s --cuda-graph-control CUDA0\n"
            "       %s --phase-long causal_hift.gguf cpu|gpu:N\n"
            "       %s --config models flow-fixture.gguf prompt_cache.gguf cpu|gpu:N\n",
            argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }
    try {
        run(argv[1], argv[2], argc > 3 ? argv[3] : "cpu", argc < 5 || std::string(argv[4]) == "1");
        if (!report_only) {
            std::puts("O5 causal vocoder alignment passed");
        }
        return test_result();
    } catch (const std::exception & error) {
        std::fprintf(stderr, "O5 T2W test failed: %s\n", error.what());
        return 1;
    }
}
