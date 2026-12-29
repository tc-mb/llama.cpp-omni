#include "audition.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>

// The reference contains concatenated F32 embeddings from the same backend and model.
int main(int argc, char ** argv) {
    const bool record = argc > 4 && std::strcmp(argv[argc - 1], "--record") == 0;
    const bool stream = argc > 4 && std::strcmp(argv[4], "--stream") == 0;
    if (argc != 4 + int(record) + int(stream) || (std::strcmp(argv[2], "cpu") && std::strcmp(argv[2], "gpu"))) {
        std::fprintf(stderr, "Usage: %s MODEL cpu|gpu REFERENCE.f32 [--stream] [--record]\n", argv[0]);
        return 1;
    }
    std::fstream reference(argv[3], std::ios::binary | (record ? std::ios::out : std::ios::in));
    if (!reference) {
        std::fprintf(stderr, "Cannot open reference embeddings\n");
        return 1;
    }
    ggml_backend_load_all();
    std::unique_ptr<audition_ctx, decltype(&audition_free)> ctx(
        audition_init(argv[1], {std::strcmp(argv[2], "gpu") == 0, GGML_LOG_LEVEL_ERROR}), audition_free);
    if (!ctx) {
        std::fprintf(stderr, "Cannot load audio encoder\n");
        return 1;
    }
    const int bands = audition_get_mel_filters(ctx.get()).n_mel;
    std::mt19937 rng(988);
    for (int i = 0; i < (stream ? 48 : 40); ++i) {
        std::vector<float> actual;
        if (stream) {
            // The early loud peak leaves the 30-second window at its first trim.
            // Quiet units and a peak at the right edge exercise both normalization floors.
            if (i == 42) { audition_stream_reset(ctx.get()); }
            std::vector<float> pcm(16000);
            for (float & sample : pcm) {
                sample = (int(rng() % 2001) - 1000) * (i < 2 ? 0.0009f : 0.00000001f);
            }
            if (i == 32) { pcm.back() = 1.0f; }
            const int tokens = audition_stream_encode(ctx.get(), 4, pcm.data(), pcm.size(), actual);
            if (tokens <= 0 || actual.size() != size_t(tokens) * audition_n_mmproj_embd(ctx.get())) {
                std::fprintf(stderr, "Streaming audio encoding failed at chunk %d\n", i);
                return 1;
            }
        } else {
            // Cross automatic cache rollover before testing an explicit reset and shorter chunks.
            if (i == 34) {
                audition_whisper_clear_kv_cache(ctx.get());
            }
            audition_audio_f32 mel;
            mel.nx = i < 34 ? 100 : (i % 3 + 1) * 20;
            mel.ny = bands;
            mel.buf.resize(mel.nx * bands);
            for (float & value : mel.buf) {
                value = (int(rng() % 2001) - 1000) * 0.001f;
            }
            const int tokens = audition_n_output_tokens(ctx.get(), &mel);
            actual.resize(tokens * audition_n_mmproj_embd(ctx.get()));
            if (!audition_audio_encode(ctx.get(), 4, &mel, actual.data())) {
                std::fprintf(stderr, "Audio encoding failed at chunk %d\n", i);
                return 1;
            }
        }
        const size_t bytes = actual.size() * sizeof(float);
        if (record) {
            if (!reference.write(reinterpret_cast<const char *>(actual.data()), bytes)) {
                std::fprintf(stderr, "Cannot write reference chunk %d\n", i);
                return 1;
            }
            continue;
        }
        std::vector<float> expected(actual.size());
        if (!reference.read(reinterpret_cast<char *>(expected.data()), bytes) ||
            std::memcmp(actual.data(), expected.data(), bytes) != 0) {
            std::fprintf(stderr, "Reference embeddings differ at chunk %d\n", i);
            return 1;
        }
    }
    if (!record && (reference.peek() != std::fstream::traits_type::eof() || reference.bad())) {
        std::fprintf(stderr, "Invalid reference embedding length or read error\n");
        return 1;
    }
    reference.close();
    return reference.fail() ? 1 : 0;
}
