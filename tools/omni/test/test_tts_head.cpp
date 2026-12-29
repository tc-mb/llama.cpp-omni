#include "../omni.h"
#include "../token2wav/token2wav.h"
#include "ggml-cpp.h"
#include "../tts-head.h"
#include "../../../src/llama-ext.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <fstream>
#include <filesystem>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

static bool check_head(int rows, int width, bool edge_values = false) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> weights(size_t(rows) * width), hidden(width), expected(rows), actual(rows);
    for (auto & value : weights) { value = uniform(rng); }
    for (auto & value : hidden)  { value = uniform(rng); }
    if (edge_values) {
        const float values[] = {-0.0f, 0.0f, std::numeric_limits<float>::denorm_min(),
            -std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::max(),
            std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
        for (int row = 0; row < rows; ++row) {
            weights[size_t(row) * width + row % width] = values[row % 7];
        }
    }
    for (int row = 0; row < rows; ++row) {
        float sum = 0.0f;
        for (int k = 0; k < width; ++k) {
            sum += weights[size_t(row) * width + k] * hidden[k];
        }
        expected[row] = sum;
    }
    tts_head_logits(weights.data(), hidden.data(), actual.data(), rows, width);
    return std::memcmp(expected.data(), actual.data(), rows * sizeof(float)) == 0;
}

static bool check_half_head(int rows, bool hidden_major) {
    constexpr int width = 768;
    std::mt19937 rng(76);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> reference(size_t(rows)*width), x(width), expected(rows), actual(rows);
    std::vector<ggml_fp16_t> half(reference.size()), source(reference.size());
    for (auto & v : reference) { v = dist(rng); }
    for (auto & v : x) { v = dist(rng); }
    ggml_fp32_to_fp16_row(reference.data(), half.data(), half.size());
    const ggml_fp16_t edges[] = {0x8000, 1, 0x8001, 0x7c00, 0xfc00, 0x7ea5};
    for (int i = 0; i < rows; ++i) {
        half[size_t(i)*width + i%width] = edges[i%6];
    }
    ggml_fp16_to_fp32_row(half.data(), reference.data(), half.size());
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < width; ++k) {
            source[hidden_major ? size_t(k)*rows+r : size_t(r)*width+k] = half[size_t(r)*width+k];
        }
    }
    tts_output_head head;
    if (!head.pack_f16(source.data(), rows, width, hidden_major)) {
        head.set_dense(reference);
    }
    tts_head_logits(reference.data(), x.data(), expected.data(), rows, width);
    head.project(x.data(), actual.data(), rows, width);
    return !std::memcmp(expected.data(), actual.data(), rows*sizeof(float));
}

static void check_causal_hidden(const char * path) {
    auto mp = llama_model_default_params();
    mp.partial_load = true;
    mp.n_gpu_layers = 99;
    using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
    Model model(llama_model_load_from_file(path, mp), llama_model_free);
    if (!model) { throw std::runtime_error("Could not load Talker"); }
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.embeddings = true;
    Context reference(llama_init_from_model(model.get(), cp), llama_free);
    Context audio(llama_init_for_external_head(model.get(), cp), llama_free);
    if (!reference || !audio) { throw std::runtime_error("Could not create Talker contexts"); }
    const int width = llama_model_n_embd(model.get());
    for (int rows : {3, 1, 5}) {
        std::vector<float> input(rows * width);
        for (size_t i = 0; i < input.size(); ++i) { input[i] = (int(i % 127) - 63) / 64.0f; }
        std::vector<int8_t> requested(rows, 1);
        llama_batch batch{};
        batch.n_tokens = rows;
        batch.embd = input.data();
        batch.logits = requested.data();
        if (llama_decode(reference.get(), batch) || llama_decode(audio.get(), batch)) {
            throw std::runtime_error("Causal Talker decode failed");
        }
        if (!llama_get_logits(reference.get()) || llama_get_logits(audio.get())) {
            throw std::runtime_error("Unexpected text logits for the selected output mode");
        }
        for (int i = 0; i < rows; ++i) {
            auto * a = llama_get_embeddings_ith(reference.get(), i);
            auto * b = llama_get_embeddings_ith(audio.get(), i);
            if (!a || !b || std::memcmp(a, b, width * sizeof(float))) {
                throw std::runtime_error("External output head changed causal hidden states");
            }
        }
    }
}

static void check_loaded_text(const char * path) {
    std::unique_ptr<omni_context, decltype(&omni_free)> ctx(new omni_context{}, omni_free);
    ctx->use_tts = true;
    if (!load_tts_weights_from_gguf(ctx.get(), path)) { throw std::runtime_error("Could not load Talker weights"); }
    gguf_context_ptr meta(gguf_init_from_file(path, {true, nullptr}));
    const auto id = gguf_find_tensor(meta.get(), "emb_text.weight");
    const auto type = gguf_get_tensor_type(meta.get(), id);
    if (type != GGML_TYPE_F16 && type != GGML_TYPE_F32) { return; }
    const auto * table = ctx->emb_text_weight.get();
    if (table->type != type) { throw std::runtime_error("Text embeddings lost their file precision"); }
    std::ifstream file(path, std::ios::binary);
    const auto base = gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), id);
    const size_t size = ggml_nbytes(table);
    std::vector<char> bytes(std::min<size_t>(size, 1 << 20));
    file.seekg(base);
    for (size_t at = 0; at < size; at += bytes.size()) {
        const size_t count = std::min(bytes.size(), size - at);
        file.read(bytes.data(), count);
        if (!file || std::memcmp(bytes.data(), static_cast<const char *>(table->data) + at, count)) {
            throw std::runtime_error("Text embeddings differ from the GGUF");
        }
    }
    // A valid GGUF with an embedding but no projector must leave the live model intact.
    const auto dir = std::filesystem::temp_directory_path() / ("tts-reload-" + std::to_string(std::random_device{}()));
    if (!std::filesystem::create_directory(dir)) { throw std::runtime_error("Could not create fixture directory"); }
    struct fixture_dir {
        std::filesystem::path path;
        ~fixture_dir() {
            std::error_code ec;
            std::filesystem::remove(path / "incomplete.gguf", ec);
            std::filesystem::remove(path, ec);
        }
    } cleanup{dir};
    ggml_context_ptr scratch(ggml_init({16384, nullptr, false}));
    gguf_context_ptr incomplete(gguf_init_empty());
    auto * t = ggml_new_tensor_2d(scratch.get(), GGML_TYPE_F16, table->ne[0], 2);
    ggml_set_name(t, "emb_text.weight");
    ggml_set_zero(t);
    gguf_add_tensor(incomplete.get(), t);
    const auto broken = (dir / "incomplete.gguf").string();
    if (!gguf_write_to_file(incomplete.get(), broken.c_str(), false)) {
        throw std::runtime_error("Could not write incomplete weight fixture");
    }
    const auto saved = ctx->emb_text_weight;
    const auto * head = ctx->head_code_weight;
    const auto * projection = ctx->projector_semantic_linear1_weight;
    if (load_tts_weights_from_gguf(ctx.get(), broken.c_str()) || ctx->emb_text_weight != saved ||
        ctx->head_code_weight != head || ctx->projector_semantic_linear1_weight != projection) {
        throw std::runtime_error("Rejected auxiliary weights replaced the active text table");
    }

}

int main(int argc, char ** argv) {
    if (argc > 2) { std::fprintf(stderr, "Usage: %s [TALKER_GGUF]\n", argv[0]); return 2; }
    if (argc == 2) {
        llama_backend_init();
        ggml_backend_load_all();
        try {
            check_causal_hidden(argv[1]);
            check_loaded_text(argv[1]);
        } catch (const std::exception & error) {
            std::fprintf(stderr, "%s\n", error.what());
            llama_backend_free();
            return 1;
        }
        llama_backend_free();
    }
    for (int rows : {1, 31, 32, 33, 63, 64, 65, 6562}) {
        if (!check_half_head(rows, false) || !check_half_head(rows, true)) {
            std::fprintf(stderr, "Half output head differs at row count %d\n", rows);
            return 1;
        }
    }
    for (int rows : {1, 63, 64, 65, 6562}) {
        if (!check_head(rows, 768) || !check_head(rows, 17)) {
            std::fprintf(stderr, "TTS output projection changed logits at row count %d\n", rows);
            return 1;
        }
    }
    for (int rows : {7, 8, 9, 71, 72, 73}) {
        for (int width : {15, 16, 31, 32, 767, 768, 769}) {
            if (!check_head(rows, width, true)) {
                std::fprintf(stderr, "TTS projection differs at shape %d by %d\n", rows, width);
                return 1;
            }
        }
    }
}
