#include "omni.h"
#include "token2wav/token2wav.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <future>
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

void init(Token2WavSession & session, const std::string & models, const std::string & prompt,
          const std::string & device, bool graphs) {
    require(session.init_from_prompt_cache_gguf(models + "/encoder.gguf", models + "/flow_matching.gguf",
                                                models + "/flow_extra.gguf", prompt, models + "/causal_hift.gguf",
                                                device, device, T2WConfig{T2WVersion::O5}),
            "O5 session initialization failed");
    session.t2w.set_cuda_graphs(graphs);
}

void session_checks(Token2WavSession & session) {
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
    require(session.restore(snapshot), "Session restore failed");
    require(session.feed_unit(std::vector<int32_t>(25, 2345), false, false, pcm) && pcm == expected,
            "Snapshot did not restore flow, vocoder or RNG state");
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

void worker_checks(const std::string & models, const std::string & prompt, const std::string & device, bool graphs,
                   const std::string & output, bool duplex) {
    Token2WavSession reference;
    init(reference, models, prompt, device, graphs);
    std::vector<float> short_unit, tail, next_turn;
    const int first_tokens = duplex ? 10 : 28;
    require(reference.feed_unit(std::vector<int32_t>(first_tokens, 1234), duplex, false, short_unit),
            "Reference unit failed");
    require(reference.feed_unit({}, false, true, tail), "Reference tail failed");
    require(reference.begin_turn() && reference.feed_unit({1234}, false, true, next_turn),
            "Reference next turn failed");
    if (duplex) {
        short_unit.insert(short_unit.begin(), 24000 - short_unit.size(), 0.0f);
    }

    omni_context ctx;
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
    auto enqueue = [&](std::vector<int32_t> tokens, bool unit_end, bool final) {
        auto * event = new T2WOut;
        event->audio_tokens = std::move(tokens);
        event->is_chunk_end = unit_end;
        event->is_final = final;
        std::lock_guard<std::mutex> lock(info.mtx);
        info.queue.push(event);
        info.cv.notify_all();
    };
    enqueue(std::vector<int32_t>(first_tokens, 1234), true, false);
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
        enqueue(std::vector<int32_t>(400, 2345), true, false);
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
} // namespace

int main(int argc, char ** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s model_dir prompt_cache.gguf cpu|gpu:N graphs:0|1 output_dir\n", argv[0]);
        return 2;
    }
    try {
        Token2WavSession session;
        bool graphs = std::string(argv[4]) == "1";
        init(session, argv[1], argv[2], argv[3], graphs);
        session_checks(session);
        concurrent_checks(session, argv[1], argv[2], argv[3], graphs);
        worker_checks(argv[1], argv[2], argv[3], graphs, std::string(argv[5]) + "/duplex", true);
        worker_checks(argv[1], argv[2], argv[3], graphs, std::string(argv[5]) + "/simplex", false);
        if (std::string(argv[3]) != "cpu") {
            benchmark(session);
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "O5 session test failed: %s\n", error.what());
        return 1;
    }
}
