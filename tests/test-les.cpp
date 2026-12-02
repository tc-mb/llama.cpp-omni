#include "llama-moe-experts.h"
#include "llama-moe-storage.h"
#include "llama-moe-slot.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "llama-ext.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

namespace {
constexpr int dim = 256;
constexpr int experts = 4;
constexpr int slots = 2;

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;

struct temp_dir {
    std::filesystem::path path;
    explicit temp_dir(const char * prefix) {
        path = std::filesystem::temp_directory_path() /
            (std::string(prefix) + "-" + std::to_string(std::random_device{}()));
        check(std::filesystem::create_directory(path), "cannot create temp directory");
    }
    ~temp_dir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    temp_dir(const temp_dir &) = delete;
    temp_dir & operator=(const temp_dir &) = delete;
};

struct env_guard {
    std::string key;
    std::string prev;
    bool had = false;
    env_guard(const char * key, const char * value) : key(key) {
        if (const char * old = std::getenv(key)) {
            had = true;
            prev = old;
        }
        set(value);
    }
    ~env_guard() {
        if (had) { set(prev.c_str()); }
        else { unset(); }
    }
    env_guard(const env_guard &) = delete;
    env_guard & operator=(const env_guard &) = delete;
    void set(const char * v) const {
#ifdef _WIN32
        _putenv_s(key.c_str(), v ? v : "");
#else
        if (v) { setenv(key.c_str(), v, 1); } else { unsetenv(key.c_str()); }
#endif
    }
    void unset() const {
#ifdef _WIN32
        _putenv_s(key.c_str(), "");
#else
        unsetenv(key.c_str());
#endif
    }
};

static std::vector<uint8_t> read_file_bytes(const std::filesystem::path & path, size_t offset, size_t size) {
    std::vector<uint8_t> bytes(size);
    std::ifstream in(path, std::ios::binary);
    in.seekg(offset);
    in.read(reinterpret_cast<char *>(bytes.data()), size);
    check(bool(in), "short binary read");
    return bytes;
}

static void check_logits_close(const float * actual, const float * expected, int n_vocab, const char * label,
                               double max_nmse = 1e-4) {
    check(actual && expected, "missing logits");
    bool varied = false;
    double error = 0, norm = 0, max_abs = 0;
    for (int i = 0; i < n_vocab; ++i) {
        check(std::isfinite(actual[i]) && std::isfinite(expected[i]), "nonfinite logits");
        const double delta = double(actual[i]) - expected[i];
        error += delta * delta;
        norm += double(expected[i]) * expected[i];
        max_abs = std::max(max_abs, std::abs(delta));
        varied |= expected[i] != expected[0];
    }
    const double nmse = error / std::max(norm, 1e-30);
    std::printf("%s: NMSE=%.9g max_abs=%.9g\n", label, nmse, max_abs);
    check(nmse < max_nmse, "logits differ from oracle");
    check(varied, "oracle produced degenerate logits");
}

struct family {
    std::string name;
    ggml_tensor * full = nullptr;
    ggml_tensor * view = nullptr;
    std::vector<uint8_t> bytes;
    size_t offset = 0;
};

struct fixture {
    ggml_context_ptr meta{ggml_init({64 * ggml_tensor_overhead(), nullptr, true})};
    std::unique_ptr<FILE, int (*)(FILE *)> file{tmpfile(), fclose};
    std::vector<family> families;
    std::unique_ptr<llama_moe_experts> source;
    nlohmann::json layout;
    size_t stride = 0;
    size_t data_offset = 0;
    int n_experts;

    fixture(bool fused, ggml_type type, int n_experts = experts) : n_experts(n_experts) {
        check(meta && file, "cannot create fixture");
        const std::vector<std::string> names = fused ?
            std::vector<std::string>{"ffn_gate_up_exps", "ffn_down_exps"} :
            std::vector<std::string>{"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
        nlohmann::json tensors = nlohmann::json::array();
        for (size_t i = 0; i < names.size(); ++i) {
            family f;
            f.name = "blk.0." + names[i] + ".weight";
            const int rows = names[i] == "ffn_gate_up_exps" ? 2 * dim : dim;
            const auto ft = type == GGML_TYPE_Q4_K && names[i] == "ffn_down_exps" ? GGML_TYPE_Q6_K : type;
            f.full = ggml_new_tensor_3d(meta.get(), ft, dim, rows, n_experts);
            ggml_set_name(f.full, f.name.c_str());
            std::vector<float> values(ggml_nelements(f.full));
            for (size_t j = 0; j < values.size(); ++j) {
                values[j] = 0.025f * std::sin(float(j * 7 + i * 19)) + 0.001f * float(j / (dim * rows));
            }
            f.bytes.resize(ggml_nbytes(f.full));
            if (ft == GGML_TYPE_F32) {
                std::memcpy(f.bytes.data(), values.data(), f.bytes.size());
            } else {
                check(ggml_quantize_chunk(ft, values.data(), f.bytes.data(), 0,
                    rows * n_experts, dim, nullptr) == f.bytes.size(), "quantization failed");
            }
            f.offset = stride;
            stride += f.full->nb[2];
            auto * base = ggml_new_tensor_3d(meta.get(), ft, dim, rows, 2 * slots + 1);
            // Nonzero offset exercises cloning and selective uploads through views.
            f.view = ggml_view_3d(meta.get(), base, dim, rows, 2 * slots, base->nb[1], base->nb[2], base->nb[2]);
            ggml_set_name(f.view, f.name.c_str());
            tensors.push_back({{"tensor_family", names[i]}, {"type", ggml_type_name(ft)},
                {"offset_in_expert", f.offset}, {"bytes_per_expert", f.full->nb[2]}});
            families.push_back(std::move(f));
        }
        layout = {{"layout", "expert_major_packed"}, {"layers", nlohmann::json::array({{
            {"layer", 0}, {"n_expert", n_experts}, {"n_expert_used", slots},
            {"groups", nlohmann::json::array({{{"expert_begin", 0}, {"expert_count", n_experts},
                {"expert_stride", stride}, {"tensor_name", "blk.0.moe_exps_packed.weight"}, {"tensors", tensors}}})}
        }})}};
        std::vector<uint8_t> packed(stride * n_experts);
        for (const auto & f : families) {
            for (int e = 0; e < n_experts; ++e) {
                std::memcpy(packed.data() + e * stride + f.offset,
                    f.bytes.data() + e * f.full->nb[2], f.full->nb[2]);
            }
        }
        gguf_context_ptr gguf(gguf_init_empty());
        gguf_set_alignment(gguf.get(), 4096);
        gguf_set_val_str(gguf.get(), "les.moe.layout", layout.dump().c_str());
        auto * carrier = ggml_new_tensor_4d(meta.get(), GGML_TYPE_I8, stride, 1, 1, n_experts);
        ggml_set_name(carrier, "blk.0.moe_exps_packed.weight");
        carrier->data = packed.data();
        gguf_add_tensor(gguf.get(), carrier);
        check(gguf_write_to_file_ptr(gguf.get(), file.get(), false), "cannot write GGUF fixture");
        std::rewind(file.get());
        gguf_context_ptr read(gguf_init_from_file_ptr(file.get(), {true, nullptr}));
        check(bool(read), "cannot read GGUF fixture");
        const auto key = gguf_find_key(read.get(), "les.moe.layout");
        source = llama_moe_experts::from_layout(gguf_get_val_str(read.get(), key), "fixture");
        data_offset = gguf_get_data_offset(read.get()) + gguf_get_tensor_offset(read.get(), 0);
        source->bind_region("blk.0.moe_exps_packed.weight", data_offset, packed.size(), "fixture");
        carrier->data = nullptr;
    }

    void read(int expert, const family & f, void * dst) {
        const auto * entry = source->find(f.name.c_str());
        check(entry != nullptr, "missing family");
        check(fseek(file.get(), long(entry->offset + expert * entry->expert_stride), SEEK_SET) == 0, "seek failed");
        check(fread(dst, 1, entry->bytes_per_expert, file.get()) == entry->bytes_per_expert, "short packed read");
    }

    void verify() {
        for (const auto & f : families) {
            std::vector<uint8_t> actual(f.full->nb[2]);
            for (int e = 0; e < n_experts; ++e) {
                read(e, f, actual.data());
                check(std::memcmp(actual.data(), f.bytes.data() + e * actual.size(), actual.size()) == 0,
                    "packed source differs from family-major oracle");
            }
        }
    }
};

struct tiny_model_spec {
    int n_layers = 2;
    int n_experts = 16;
    int leading_dense = 0;
    std::vector<uint32_t> n_ff = {dim, dim};
    bool fused = false;
    bool packed_les = true;
    bool wrong_shape = false;
    bool dense_has_expert = false;
    bool with_pred = false;
    bool with_pred_prev = false;
    std::function<void(gguf_context *, ggml_tensor *)> edit_tensor;
};

static void write_tiny_moe_gguf(const std::filesystem::path & path, const tiny_model_spec & spec,
                                const fixture * packed_src = nullptr) {
    gguf_context_ptr gguf(gguf_init_empty());
    gguf_set_alignment(gguf.get(), 4096);
    gguf_set_val_str(gguf.get(), "general.architecture", "minicpm5_moe");
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "no_vocab");
    auto key = [&](const char * name, uint32_t value) {
        gguf_set_val_u32(gguf.get(), (std::string("minicpm5_moe.") + name).c_str(), value);
    };
    key("context_length", 32);
    key("embedding_length", dim);
    key("block_count", spec.n_layers);
    key("vocab_size", 128);
    key("attention.head_count", 2);
    key("attention.head_count_kv", 2);
    key("feed_forward_length", dim);
    key("expert_count", spec.n_experts);
    key("expert_used_count", slots);
    key("leading_dense_block_count", spec.leading_dense);
    key("expert_shared_count", 0);
    if (spec.leading_dense == 0 && spec.n_ff.size() == 2 && spec.n_ff[0] == dim && spec.n_ff[1] == dim) {
        key("expert_feed_forward_length", dim);
    } else {
        gguf_set_arr_data(gguf.get(), "minicpm5_moe.expert_feed_forward_length",
            GGUF_TYPE_UINT32, spec.n_ff.data(), spec.n_ff.size());
    }
    gguf_set_val_f32(gguf.get(), "minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gguf.get(), "minicpm5_moe.expert_weights_scale", 1.0f);
    gguf_set_val_bool(gguf.get(), "minicpm5_moe.expert_weights_norm", false);

    ggml_context_ptr meta(ggml_init({256 * ggml_tensor_overhead(), nullptr, true}));
    std::vector<std::vector<float>> f32_bufs;
    std::vector<std::vector<uint8_t>> packed_bufs;

    auto add_f32 = [&](const std::string & name, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, bool add_to_gguf = true) {
        auto * t = ggml_new_tensor_3d(meta.get(), GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        f32_bufs.emplace_back(ggml_nelements(t));
        uint32_t state = 0x9e3779b9u + uint32_t(f32_bufs.size() * 131u);
        for (size_t i = 0; i < f32_bufs.back().size(); ++i) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            if (name.find("norm.weight") != std::string::npos) {
                f32_bufs.back()[i] = 1.0f;
            } else if (name.find("exp_probs_b") != std::string::npos) {
                f32_bufs.back()[i] = 0.001f * float(i);
            } else {
                f32_bufs.back()[i] = float(int32_t(state & 0xffff) - 32768) * (0.02f / 32768);
            }
        }
        t->data = f32_bufs.back().data();
        if (add_to_gguf) {
            if (spec.edit_tensor) { spec.edit_tensor(gguf.get(), t); }
            gguf_add_tensor(gguf.get(), t);
        }
        return t;
    };

    add_f32("token_embd.weight", dim, 128);
    add_f32("output_norm.weight", dim);
    nlohmann::json layers_json = nlohmann::json::array();

    // Pass 1: all resident tensors (and unpacked experts when !packed_les) must precede LES carriers.
    for (int layer = 0; layer < spec.n_layers; ++layer) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        add_f32(p + "attn_norm.weight", dim);
        for (const auto * name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight"}) {
            add_f32(p + name, dim, dim);
        }
        add_f32(p + "ffn_norm.weight", dim);
        if (layer < spec.leading_dense) {
            add_f32(p + "ffn_gate.weight", dim, dim);
            add_f32(p + "ffn_up.weight", dim, dim);
            add_f32(p + "ffn_down.weight", dim, dim);
            if (spec.dense_has_expert) {
                add_f32(p + "ffn_gate_exps.weight", dim, 256, spec.n_experts);
            }
            continue;
        }
        add_f32(p + "ffn_gate_inp.weight", dim, spec.n_experts);
        if (spec.with_pred) {
            add_f32(p + "exp_probs_b.bias", spec.n_experts);
            add_f32(p + "ffn_gate_inp_pred.weight", dim, spec.n_experts);
            if (spec.with_pred_prev) {
                add_f32(p + "ffn_gate_inp_pred_prev.weight", dim, spec.n_experts);
            }
        }
        if (!spec.packed_les) {
            const int64_t n_ff = (layer == spec.leading_dense && spec.wrong_shape) ? 512 : int64_t(spec.n_ff[layer]);
            if (spec.fused) {
                add_f32(p + "ffn_gate_up_exps.weight", dim, 2 * n_ff, spec.n_experts);
                add_f32(p + "ffn_down_exps.weight", n_ff, dim, spec.n_experts);
            } else {
                add_f32(p + "ffn_gate_exps.weight", dim, n_ff, spec.n_experts);
                add_f32(p + "ffn_up_exps.weight", dim, n_ff, spec.n_experts);
                add_f32(p + "ffn_down_exps.weight", n_ff, dim, spec.n_experts);
            }
        }
    }

    // Pass 2: LES packed carrier tensors follow all resident tensors.
    if (spec.packed_les) {
        for (int layer = spec.leading_dense; layer < spec.n_layers; ++layer) {
            const std::string p = "blk." + std::to_string(layer) + ".";
            const int64_t n_ff = (layer == spec.leading_dense && spec.wrong_shape) ? 512 : int64_t(spec.n_ff[layer]);
            const std::string cname = p + "moe_exps_packed.weight";
            nlohmann::json families = nlohmann::json::array();
            size_t stride = 0;
            if (packed_src) {
                stride = packed_src->stride;
                auto & buf = packed_bufs.emplace_back(stride * spec.n_experts);
                for (const auto & f : packed_src->families) {
                    families.push_back({{"tensor_family", f.name.substr(6, f.name.size() - 13)},
                        {"type", "F32"}, {"offset_in_expert", f.offset},
                        {"bytes_per_expert", f.full->nb[2]}, {"ne", {dim, f.full->ne[1]}}});
                    for (int e = 0; e < spec.n_experts; ++e) {
                        std::memcpy(buf.data() + e * stride + f.offset,
                            f.bytes.data() + e * f.full->nb[2], f.full->nb[2]);
                    }
                }
            } else {
                const std::vector<std::string> fnames = spec.fused ?
                    std::vector<std::string>{"ffn_gate_up_exps", "ffn_down_exps"} :
                    std::vector<std::string>{"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
                std::vector<ggml_tensor *> ts;
                for (const auto & fn : fnames) {
                    const int64_t n0 = fn == "ffn_down_exps" ? n_ff : dim;
                    const int64_t n1 = fn == "ffn_down_exps" ? dim : (fn == "ffn_gate_up_exps" ? 2 * n_ff : n_ff);
                    ts.push_back(add_f32(p + fn + ".weight", n0, n1, spec.n_experts, false));
                    stride += ts.back()->nb[2];
                }
                auto & buf = packed_bufs.emplace_back(stride * spec.n_experts);
                size_t offset = 0;
                for (size_t fi = 0; fi < fnames.size(); ++fi) {
                    const size_t fbytes = ts[fi]->nb[2];
                    const uint8_t * src = static_cast<const uint8_t *>(ts[fi]->data);
                    for (int e = 0; e < spec.n_experts; ++e) {
                        std::memcpy(buf.data() + e * stride + offset, src + e * fbytes, fbytes);
                    }
                    families.push_back({{"tensor_family", fnames[fi]}, {"type", "F32"},
                        {"offset_in_expert", offset}, {"bytes_per_expert", fbytes},
                        {"ne", {ts[fi]->ne[0], ts[fi]->ne[1]}}});
                    offset += fbytes;
                }
            }
            auto * t = ggml_new_tensor_4d(meta.get(), GGML_TYPE_I8, stride, 1, 1, spec.n_experts);
            ggml_set_name(t, cname.c_str());
            t->data = packed_bufs.back().data();
            if (spec.edit_tensor) { spec.edit_tensor(gguf.get(), t); }
            gguf_add_tensor(gguf.get(), t);
            layers_json.push_back({{"layer", layer}, {"n_expert", spec.n_experts}, {"n_expert_used", slots},
                {"groups", nlohmann::json::array({{{"expert_begin", 0}, {"expert_count", spec.n_experts},
                    {"expert_stride", stride}, {"tensor_name", cname}, {"tensors", families}}})}});
        }
        const nlohmann::json layout = {{"layout", "expert_major_packed"}, {"layers", layers_json}};
        gguf_set_val_u32(gguf.get(), "les.moe.version", 1);
        const char * cap = "moe.expert_major_packed_v1";
        gguf_set_arr_str(gguf.get(), "les.moe.requires", &cap, 1);
        gguf_set_val_str(gguf.get(), "les.moe.layout", layout.dump().c_str());
    }
    check(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "cannot write synthetic GGUF");
}

// A real, small model/manifest exercises the runtime rather than a second cache
// implementation. Its named file can be truncated after loading to force preadv
// to partially overwrite a slot and then fail.
struct runtime_fixture {
    fixture source;
    temp_dir dir{"llama-test-les"};
    std::filesystem::path directory{dir.path}, path{dir.path / "model.gguf"};
    model_ptr model{nullptr, llama_model_free};
    ggml_context_ptr tensors{ggml_init({32 * ggml_tensor_overhead(), nullptr, false})};
    ggml_tensor * ids = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_I32, slots, 1);
    ggml_tensor * mapped = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_I32, slots, 1);
    std::vector<char> original;

    explicit runtime_fixture(int bank, bool fused = false,
            std::function<void(gguf_context *, ggml_tensor *)> edit_carrier = {}) :
            source(fused, GGML_TYPE_F32, 16) {
        tiny_model_spec spec;
        spec.fused = fused;
        spec.edit_tensor = std::move(edit_carrier);
        write_tiny_moe_gguf(path, spec, &source);
        std::ifstream in(path, std::ios::binary);
        original.assign(std::istreambuf_iterator<char>(in), {});
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        params.use_mmap = false;
        params.moe_slot_bank = bank;
        model.reset(llama_model_load_from_file(path.string().c_str(), params));
        check(bool(model), "cannot load runtime fixture");
    }

    std::filesystem::path write_unpacked(
            std::function<void(gguf_context *, ggml_tensor *)> edit_family = {}) {
        ggml_context * raw = nullptr;
        gguf_context_ptr input(gguf_init_from_file(path.string().c_str(), {false, &raw}));
        ggml_context_ptr data(raw);
        check(input && data, "cannot read tiny model for unpacking");
        gguf_context_ptr output(gguf_init_empty());
        gguf_set_kv(output.get(), input.get());
        gguf_remove_key(output.get(), "les.moe.layout");
        gguf_remove_key(output.get(), "les.moe.version");
        gguf_remove_key(output.get(), "les.moe.requires");
        gguf_set_alignment(output.get(), 4096);
        for (int64_t i = 0; i < gguf_get_n_tensors(input.get()); ++i) {
            const char * name = gguf_get_tensor_name(input.get(), i);
            if (!std::strstr(name, ".moe_exps_packed.")) {
                gguf_add_tensor(output.get(), ggml_get_tensor(data.get(), name));
            }
        }
        ggml_context_ptr meta(ggml_init({8 * ggml_tensor_overhead(), nullptr, true}));
        std::vector<std::vector<uint8_t>> layer_bytes;
        for (int layer = 0; layer < 2; ++layer) {
            for (const auto & family : source.families) {
                auto * tensor = ggml_dup_tensor(meta.get(), family.full);
                ggml_set_name(tensor, ("blk." + std::to_string(layer) + "." + family.name.substr(6)).c_str());
                tensor->data = const_cast<uint8_t *>(family.bytes.data());
                if (layer == 1) {
                    auto & bytes = layer_bytes.emplace_back(family.bytes.size());
                    const size_t stride = family.full->nb[2];
                    for (int e = 0; e < source.n_experts; ++e) {
                        std::memcpy(bytes.data() + e * stride,
                            family.bytes.data() + ((e + 1) % source.n_experts) * stride, stride);
                    }
                    tensor->data = bytes.data();
                }
                if (edit_family) { edit_family(output.get(), tensor); }
                gguf_add_tensor(output.get(), tensor);
            }
        }
        const auto result = directory / "unpacked.gguf";
        check(gguf_write_to_file(output.get(), result.string().c_str(), false), "cannot write unpacked tiny model");
        return result;
    }

    void request(llama_moe_slot_runtime & runtime, int layer, std::array<int32_t, slots> values) {
        request_rows(runtime, layer, {values.begin(), values.end()});
    }

    void request_rows(llama_moe_slot_runtime & runtime, int layer, const std::vector<int32_t> & values) {
        if (ids->ne[1] != int64_t(values.size() / slots)) {
            ids = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_I32, slots, values.size() / slots);
            mapped = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_I32, slots, values.size() / slots);
        }
        std::memcpy(ids->data, values.data(), values.size() * sizeof(int32_t));
        runtime.process(layer, ids, mapped, nullptr,
            runtime.matmul_split() > 0 && !model->layers[layer].ffn_gate_up_exps);
    }

    void verify(llama_moe_slot_runtime & runtime, int layer, std::array<int32_t, slots> values) {
        verify_rows(runtime, layer, {values.begin(), values.end()}, true);
    }

    void verify_rows(llama_moe_slot_runtime & runtime, int layer, const std::vector<int32_t> & values,
                     bool decode) {
        const auto & l = model->layers[layer];
        const std::vector<const ggml_tensor *> templates = l.ffn_gate_up_exps ?
            std::vector<const ggml_tensor *>{l.ffn_gate_up_exps, l.ffn_down_exps} :
            std::vector<const ggml_tensor *>{l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps};
        for (size_t family = 0; family < source.families.size(); ++family) {
            auto * bank = runtime.bank_tensor(templates[family], decode);
            for (size_t k = 0; k < values.size(); ++k) {
                const int slot = static_cast<int32_t *>(mapped->data)[k];
                check(slot >= 0 && slot < bank->ne[2], "runtime returned invalid slot");
                check(std::memcmp(static_cast<uint8_t *>(bank->data) + slot * bank->nb[2],
                    source.families[family].bytes.data() + values[k] * bank->nb[2], bank->nb[2]) == 0,
                    "runtime published a partial or overwritten expert");
            }
        }
    }

    void restore() {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(original.data(), original.size());
        check(bool(out), "cannot restore runtime model");
    }
};

static void write_mutated_les_gguf(
        const std::filesystem::path & src_path,
        const std::filesystem::path & dst_path,
        const std::function<void(gguf_context *)> & edit_kv,
        const std::function<void(gguf_context *, ggml_tensor *)> & edit_tensor,
        const std::function<void(gguf_context *, ggml_context *)> & after_tensors) {
    ggml_context * raw = nullptr;
    gguf_context_ptr input(gguf_init_from_file(src_path.string().c_str(), {false, &raw}));
    ggml_context_ptr data(raw);
    check(input && data, "cannot read source LES GGUF");
    gguf_context_ptr output(gguf_init_empty());
    gguf_set_kv(output.get(), input.get());
    gguf_set_alignment(output.get(), gguf_get_alignment(input.get()));
    if (edit_kv) {
        edit_kv(output.get());
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(input.get()); ++i) {
        const char * name = gguf_get_tensor_name(input.get(), i);
        ggml_tensor * t = ggml_get_tensor(data.get(), name);
        ggml_tensor copy = *t;
        if (edit_tensor) {
            edit_tensor(output.get(), &copy);
        }
        gguf_add_tensor(output.get(), &copy);
    }
    if (after_tensors) {
        after_tensors(output.get(), data.get());
    }
    check(gguf_write_to_file(output.get(), dst_path.string().c_str(), false), "cannot write mutated LES GGUF");
}

static void layout_validation() {
    using json = nlohmann::json;
    fixture f(false, GGML_TYPE_F32);
    const std::vector<std::pair<const char *, std::function<void(json &)>>> json_cases = {
        {"overlapping families", [](json & j) {
            j["layers"][0]["groups"][0]["tensors"][1]["offset_in_expert"] = 0;
        }},
        {"negative offset", [](json & j) {
            j["layers"][0]["groups"][0]["tensors"][0]["offset_in_expert"] = -32;
        }},
        {"offset addition overflow", [](json & j) {
            j["layers"][0]["groups"][0]["tensors"][0]["offset_in_expert"] =
                std::numeric_limits<size_t>::max() & ~size_t(31);
        }},
        {"fractional expert count", [](json & j) { j["layers"][0]["n_expert"] = 4.5; }},
        {"expert count narrowing", [](json & j) {
            j["layers"][0]["n_expert"] = uint64_t(1) << 32 | experts;
        }},
        {"layer outside supported range", [](json & j) { j["layers"][0]["layer"] = 512; }},
        {"duplicate carrier", [](json & j) {
            auto layer = j["layers"][0];
            layer["layer"] = 1;
            j["layers"].push_back(layer);
        }},
        {"inconsistent top-k", [](json & j) {
            auto layer = j["layers"][0];
            layer["layer"] = 1;
            layer["n_expert_used"] = 1;
            layer["groups"][0]["tensor_name"] = "blk.1.moe_exps_packed.weight";
            j["layers"].push_back(layer);
        }},
        {"region size overflow", [](json & j) {
            auto & group = j["layers"][0]["groups"][0];
            const size_t stride = size_t(1) << (sizeof(size_t) * 8 - 1);
            const size_t first = group["tensors"][0]["bytes_per_expert"];
            group["expert_stride"] = stride;
            group["tensors"][2]["bytes_per_expert"] = stride - 2 * first;
        }},
        {"zero stride", [](json & j) {
            auto & group = j["layers"][0]["groups"][0];
            group["expert_stride"] = 0;
            for (auto & t : group["tensors"]) {
                t["offset_in_expert"] = 0;
                t["bytes_per_expert"] = 0;
            }
        }},
        {"unaligned family", [](json & j) {
            j["layers"][0]["groups"][0]["tensors"][0]["offset_in_expert"] = 1;
        }},
        {"unsupported JSON version", [](json & j) { j["les_version"] = 2; }},
        {"empty families", [](json & j) { j["layers"][0]["groups"][0]["tensors"] = json::array(); }},
    };
    for (const auto & item : json_cases) {
        auto layout = f.layout;
        item.second(layout);
        bool rejected = false;
        try { llama_moe_experts::from_layout(layout.dump(), "invalid fixture"); }
        catch (const std::exception &) { rejected = true; }
        std::printf("layout: %s %s\n", item.first, rejected ? "rejected" : "ACCEPTED");
        check(rejected, item.first);
    }
    bool overflow_rejected = false;
    try {
        f.source->bind_region("blk.0.moe_exps_packed.weight",
            std::numeric_limits<size_t>::max() - 15, f.stride * f.n_experts, "overflow");
    } catch (const std::exception &) { overflow_rejected = true; }
    check(overflow_rejected, "absolute carrier extent overflow was accepted");

    const std::vector<std::pair<const char *, std::function<void(gguf_context *)>>> meta_cases = {
        {"unknown version", [](gguf_context * g) { gguf_set_val_u32(g, "les.moe.version", 2); }},
        {"wrong version type", [](gguf_context * g) { gguf_set_val_str(g, "les.moe.version", "1"); }},
        {"wrong layout type", [](gguf_context * g) { gguf_set_val_bool(g, "les.moe.layout", true); }},
        {"wrong requires type", [](gguf_context * g) { gguf_set_val_str(g, "les.moe.requires", "x"); }},
        {"wrong capability element type", [](gguf_context * g) {
            const uint32_t value = 1;
            gguf_set_arr_data(g, "les.moe.requires", GGUF_TYPE_UINT32, &value, 1);
        }},
        {"unknown capability", [](gguf_context * g) {
            const char * value = "unsupported.expert-layout";
            gguf_set_arr_str(g, "les.moe.requires", &value, 1);
        }},
        {"unaligned GGUF", [](gguf_context * g) { gguf_set_alignment(g, 32); }},
        {"alignment mismatch", [&](gguf_context * g) {
            auto layout = f.layout;
            layout["alignment"] = 2048;
            gguf_set_val_str(g, "les.moe.layout", layout.dump().c_str());
        }},
        {"layer outside model", [&](gguf_context * g) {
            auto layout = f.layout;
            layout["layers"][0]["layer"] = 1;
            gguf_set_val_str(g, "les.moe.layout", layout.dump().c_str());
        }},
    };
    for (const auto & item : meta_cases) {
        gguf_context_ptr meta(gguf_init_empty());
        gguf_set_alignment(meta.get(), 4096);
        gguf_set_val_u32(meta.get(), "les.moe.version", 1);
        gguf_set_val_str(meta.get(), "les.moe.layout", f.layout.dump().c_str());
        item.second(meta.get());
        bool rejected = false;
        try { llama_moe_experts::from_gguf(meta.get(), "metadata fixture", 1); }
        catch (const std::exception &) { rejected = true; }
        std::printf("metadata: %s %s\n", item.first, rejected ? "rejected" : "ACCEPTED");
        check(rejected, item.first);
    }
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_alignment(meta.get(), 4096);
    gguf_set_val_str(meta.get(), "les.moe.layout", f.layout.dump().c_str());
    check(bool(llama_moe_experts::from_gguf(meta.get(), "legacy", 1)), "legacy v1 rejected");
    gguf_set_val_u32(meta.get(), "les.moe.version", 1);
    const char * capability = "moe.expert_major_packed_v1";
    gguf_set_arr_str(meta.get(), "les.moe.requires", &capability, 1);
    check(bool(llama_moe_experts::from_gguf(meta.get(), "v1", 1)), "explicit v1 rejected");
    auto defaults = f.layout;
    defaults["defaults"] = {{"n_expert_used", slots}};
    defaults["layers"][0].erase("n_expert_used");
    gguf_set_val_str(meta.get(), "les.moe.layout", defaults.dump().c_str());
    check(llama_moe_experts::from_gguf(meta.get(), "defaults", 1)->expert_used_count() == slots,
        "default top-k was not applied");

    struct carrier_case {
        const char * name;
        const char * error;
        std::function<void(gguf_context *, ggml_tensor *)> edit;
    };
    const std::vector<carrier_case> carrier_cases = {
        {"undersized carrier", "bytes, expected", [](gguf_context *, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.0.moe_exps_packed.weight") == 0) { --t->ne[3]; }
        }},
        {"wrong carrier type", "must have type I8", [](gguf_context *, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.0.moe_exps_packed.weight") != 0) { return; }
            t->type = GGML_TYPE_I16;
            t->ne[0] /= 2;
            t->nb[0] = 2;
        }},
        {"missing carrier", "model has no such tensor", [](gguf_context *, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.0.moe_exps_packed.weight") == 0) {
                ggml_set_name(t, "missing.weight");
            }
        }},
        {"resident after carrier", "must precede expert regions", [](gguf_context * gguf, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.1.moe_exps_packed.weight") == 0) {
                ggml_tensor sentinel = *t;
                ggml_set_name(&sentinel, "sentinel.weight");
                sentinel.ne[3] = 1;
                gguf_add_tensor(gguf, &sentinel);
            }
        }},
    };
    for (const auto & item : carrier_cases) {
        std::string log;
        llama_log_set([](ggml_log_level, const char * text, void * ud) {
            static_cast<std::string *>(ud)->append(text);
        }, &log);
        bool rejected = false;
        try { runtime_fixture rf(4, false, item.edit); }
        catch (const std::exception & error) {
            rejected = std::strcmp(error.what(), "cannot load runtime fixture") == 0;
        }
        llama_log_set(nullptr, nullptr);
        std::printf("loader: %s %s\n", item.name, rejected ? "rejected" : "ACCEPTED");
        check(rejected && log.find(item.error) != std::string::npos, item.name);
    }
}

static void verify_quantized_les(
        const std::filesystem::path & dir,
        const std::filesystem::path & input,
        int n_layers,
        int n_experts,
        const std::function<void(llama_model_quantize_params &)> & configure,
        bool test_inplace,
        const char * tag) {
    const auto plain = dir / "plain.gguf";
    const auto packed = dir / "packed.gguf";
    auto qp = llama_model_quantize_default_params();
    qp.nthread = 2;
    configure(qp);
    check(llama_model_quantize(input.string().c_str(), plain.string().c_str(), &qp) == 0,
        "plain quantization failed");
    qp.les_experts = true;
    check(llama_model_quantize(input.string().c_str(), packed.string().c_str(), &qp) == 0,
        "LES quantization failed");

    gguf_context_ptr ref(gguf_init_from_file(plain.string().c_str(), {true, nullptr}));
    gguf_context_ptr act(gguf_init_from_file(packed.string().c_str(), {true, nullptr}));
    check(ref && act, "cannot read quantizer outputs");
    auto layout = llama_moe_experts::from_gguf(act.get(), packed.string(), n_layers);
    for (const auto & name : layout->region_names()) {
        const int64_t id = gguf_find_tensor(act.get(), name.c_str());
        check(id >= 0 && gguf_get_tensor_type(act.get(), id) == GGML_TYPE_I8, "missing I8 carrier");
        layout->bind_region(name,
            gguf_get_data_offset(act.get()) + gguf_get_tensor_offset(act.get(), id),
            gguf_get_tensor_size(act.get(), id), packed.string());
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(ref.get()); ++i) {
        const auto * name = gguf_get_tensor_name(ref.get(), i);
        const auto expected = read_file_bytes(plain,
            gguf_get_data_offset(ref.get()) + gguf_get_tensor_offset(ref.get(), i),
            gguf_get_tensor_size(ref.get(), i));
        if (const auto * entry = layout->find(name)) {
            check(entry->type == gguf_get_tensor_type(ref.get(), i), "expert type mismatch");
            check(entry->bytes_per_expert * size_t(n_experts) == expected.size(), "expert geometry mismatch");
            check(gguf_find_tensor(act.get(), name) < 0, "packed output kept duplicate family tensor");
            for (int e = 0; e < n_experts; ++e) {
                const auto bytes = read_file_bytes(packed, entry->offset + e * entry->expert_stride, entry->bytes_per_expert);
                check(bytes.size() == entry->bytes_per_expert &&
                    std::memcmp(bytes.data(), expected.data() + e * bytes.size(), bytes.size()) == 0,
                    "LES expert payload differs from ordinary quantization");
            }
        } else {
            const int64_t id = gguf_find_tensor(act.get(), name);
            check(id >= 0 && gguf_get_tensor_type(act.get(), id) == gguf_get_tensor_type(ref.get(), i) &&
                gguf_get_tensor_size(act.get(), id) == expected.size(), "resident metadata differs");
            check(read_file_bytes(packed, gguf_get_data_offset(act.get()) + gguf_get_tensor_offset(act.get(), id),
                expected.size()) == expected, "resident payload differs");
        }
    }

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_mmap = false;
    mp.use_extra_bufts = false;
    model_ptr plain_m(llama_model_load_from_file(plain.string().c_str(), mp), llama_model_free);
    mp.moe_slot_bank = 4;
    model_ptr slot_m(llama_model_load_from_file(packed.string().c_str(), mp), llama_model_free);
    model_ptr inplace_m(nullptr, llama_model_free);
    if (test_inplace) {
        mp.moe_slot_bank = 0;
        inplace_m.reset(llama_model_load_from_file(packed.string().c_str(), mp));
    }
    check(plain_m && slot_m && (!test_inplace || inplace_m), "cannot load quantized models");

    auto cp = llama_context_default_params();
    cp.n_ctx = 32;
    cp.n_batch = cp.n_ubatch = 2;
    cp.n_threads = cp.n_threads_batch = 2;
    context_ptr oracle(llama_init_from_model(plain_m.get(), cp), llama_free);
    context_ptr slotted(llama_init_from_model(slot_m.get(), cp), llama_free);
    context_ptr inplace(test_inplace ? llama_init_from_model(inplace_m.get(), cp) : nullptr, llama_free);
    check(oracle && slotted && (!test_inplace || inplace), "cannot create quantizer product contexts");

    llama_token toks_p[] = {1, 2};
    llama_token tok_d = 3;
    for (int n : {2, 1}) {
        const llama_token * ptr = n == 2 ? toks_p : &tok_d;
        check(llama_decode(oracle.get(), llama_batch_get_one(const_cast<llama_token *>(ptr), n)) == 0 &&
            llama_decode(slotted.get(), llama_batch_get_one(const_cast<llama_token *>(ptr), n)) == 0 &&
            (!inplace || llama_decode(inplace.get(), llama_batch_get_one(const_cast<llama_token *>(ptr), n)) == 0),
            "quantizer product decode failed");
        check_logits_close(llama_get_logits(slotted.get()), llama_get_logits(oracle.get()), 128, tag);
        if (inplace) {
            check_logits_close(llama_get_logits(inplace.get()), llama_get_logits(oracle.get()), 128, tag);
        }
    }
}

static void quantizer_tests() {
    temp_dir dir("llama-test-les-quant");

    // 1. Uniform 2-layer models: copy+override and mixed quantization.
    for (bool fused : {false, true}) {
        runtime_fixture f(4, fused);
        const auto input = f.write_unpacked();
        verify_quantized_les(dir.path, input, 2, f.source.n_experts, [&](llama_model_quantize_params & qp) {
            if (!fused) {
                qp.only_copy = true;
                static llama_model_kv_override overrides_topk[2]{};
                overrides_topk[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
                std::strcpy(overrides_topk[0].key, "minicpm5_moe.expert_used_count");
                overrides_topk[0].val_i64 = 1;
                qp.kv_overrides = overrides_topk;
            } else {
                qp.ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;
                static const llama_model_tensor_override types[] = {
                    {"ffn_down_exps\\.weight", GGML_TYPE_F16},
                    {"ffn_.*_exps\\.weight", GGML_TYPE_Q4_K},
                    {nullptr, GGML_TYPE_COUNT},
                };
                qp.tt_overrides = types;
            }
        }, false, fused ? "quantizer-uniform-fused" : "quantizer-uniform-split");
    }

    // 2. Leading-dense per-layer FFN (3 layers: dense, 256, 512) across slot & inplace.
    for (bool fused : {false, true}) {
        tiny_model_spec spec{3, 4, 1, {0, 256, 512}, fused, false};
        const auto input = dir.path / (std::string("per-layer-") + (fused ? "fused" : "split") + ".gguf");
        write_tiny_moe_gguf(input, spec);
        verify_quantized_les(dir.path, input, 3, 4, [&](llama_model_quantize_params & qp) {
            if (fused) {
                qp.only_copy = true;
            } else {
                qp.ftype = LLAMA_FTYPE_MOSTLY_Q4_K_S;
                static const llama_model_tensor_override mixed_types[] = {
                    {"blk\\.1\\.ffn_.*_exps\\.weight", GGML_TYPE_F32},
                    {"blk\\.2\\.ffn_.*_exps\\.weight", GGML_TYPE_F16},
                    {nullptr, GGML_TYPE_COUNT},
                };
                qp.tt_overrides = mixed_types;
            }
        }, true, fused ? "quantizer-perlayer-fused" : "quantizer-perlayer-split");
    }

    // 3. Input rejections before writing output.
    struct input_case {
        const char * name;
        const char * error;
        bool fused;
        std::function<void(gguf_context *, ggml_tensor *)> edit;
    };
    const std::vector<input_case> bad_inputs = {
        {"missing down", "incomplete or mixed expert families", true, [](gguf_context *, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.0.ffn_down_exps.weight") == 0) { ggml_set_name(t, "unused.weight"); }
        }},
        {"missing up", "incomplete or mixed expert families", false, [](gguf_context *, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.0.ffn_up_exps.weight") == 0) { ggml_set_name(t, "unused.weight"); }
        }},
        {"wrong expert count", "invalid expert shape", true, [](gguf_context *, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.0.ffn_gate_up_exps.weight") == 0) { --t->ne[2]; }
        }},
        {"same bytes wrong shape", "invalid expert shape", true, [](gguf_context *, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.0.ffn_gate_up_exps.weight") != 0) { return; }
            t->ne[0] /= 2;
            t->ne[1] *= 2;
            t->nb[1] /= 2;
        }},
        {"mixed fused and split", "incomplete or mixed expert families", true, [](gguf_context * g, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.0.ffn_gate_up_exps.weight") != 0) { return; }
            auto extra = *t;
            extra.ne[1] /= 2;
            extra.nb[2] /= 2;
            extra.nb[3] /= 2;
            for (const auto * name : {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"}) {
                ggml_set_name(&extra, name);
                gguf_add_tensor(g, &extra);
            }
        }},
    };
    for (const auto & item : bad_inputs) {
        runtime_fixture f(4, item.fused);
        const auto input = f.write_unpacked(item.edit);
        const auto output = dir.path / "rejected.gguf";
        auto qp = llama_model_quantize_default_params();
        qp.nthread = 2;
        qp.only_copy = qp.les_experts = true;
        std::string log;
        llama_log_set([](ggml_log_level, const char * text, void * ud) {
            static_cast<std::string *>(ud)->append(text);
        }, &log);
        const int rc = llama_model_quantize(input.string().c_str(), output.string().c_str(), &qp);
        llama_log_set(nullptr, nullptr);
        check(rc != 0 && log.find(item.error) != std::string::npos && !std::filesystem::exists(output), item.name);
        std::printf("quantizer rejected: %s\n", item.name);
    }

    for (bool dense_err : {false, true}) {
        tiny_model_spec bad_spec{3, 4, 1, {0, 256, 512}, false, false, !dense_err, dense_err};
        const auto bad_in = dir.path / (dense_err ? "bad-dense.gguf" : "bad-nff.gguf");
        write_tiny_moe_gguf(bad_in, bad_spec);
        const auto bad_out = dir.path / "rejected-perlayer.gguf";
        auto qp = llama_model_quantize_default_params();
        qp.only_copy = qp.les_experts = true;
        check(llama_model_quantize(bad_in.string().c_str(), bad_out.string().c_str(), &qp) != 0 &&
            !std::filesystem::exists(bad_out),
            dense_err ? "dense layer expert tensor was accepted" : "wrong per-layer n_ff shape was accepted");
    }

    runtime_fixture f(4);
    const auto input = f.write_unpacked();
    const auto output = dir.path / "alignment.gguf";
    auto qp = llama_model_quantize_default_params();
    qp.only_copy = qp.les_experts = true;
    llama_model_kv_override overrides[2]{};
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    std::strcpy(overrides[0].key, "general.alignment");
    overrides[0].val_i64 = 32;
    qp.kv_overrides = overrides;
    check(llama_model_quantize(input.string().c_str(), output.string().c_str(), &qp) != 0 &&
        !std::filesystem::exists(output), "conflicting LES alignment override was accepted");
    qp.kv_overrides = nullptr;
    check(llama_model_quantize(input.string().c_str(), output.string().c_str(), &qp) == 0,
        "quantizer did not recover after rejected input");
}

static size_t no_alloc_model(const std::filesystem::path & packed, ggml_backend_t device, int bank, bool pred_on = false) {
    auto params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {ggml_backend_get_device(device), nullptr};
    params.devices = devices;
    params.n_gpu_layers = ggml_backend_dev_type(devices[0]) == GGML_BACKEND_DEVICE_TYPE_CPU ? 0 : 99;
    params.moe_slot_bank = bank;
    params.moe_expert_predictor = pred_on;
    params.no_alloc = true;
    // Match the fit/estimation caller: no_alloc cannot wrap model mmap buffers.
    params.use_mmap = false;
    model_ptr model(llama_model_load_from_file(packed.string().c_str(), params), llama_model_free);
    check(bool(model), "cannot load metadata-only LES model");
    auto cp = llama_context_default_params();
    cp.n_ctx = 32;
    cp.n_batch = cp.n_ubatch = 2;
    context_ptr ctx(llama_init_from_model(model.get(), cp), llama_free);
    check(bool(ctx), "cannot construct metadata-only LES context");
    size_t context_bytes = 0;
    for (const auto & item : llama_get_memory_breakdown(ctx.get())) {
        context_bytes += item.second.context;
    }
    check(context_bytes > 0, "metadata-only context omitted its memory estimate");
    return context_bytes;
}

static void no_alloc_accounting(ggml_backend_t device) {
    runtime_fixture f(4);
    const size_t small = no_alloc_model(f.path, device, 4);
    const size_t large = no_alloc_model(f.path, device, 8);
    // The prefill bank is shared across layers; the fixed per-layer decode
    // windows and KV geometry must not contribute to this four-slot increment.
    check(large > small && large - small == 4 * f.source.stride,
        "context estimate omitted or double-counted LES bank capacity");
    std::printf("no-alloc four-slot increment=%zu bytes\n", large - small);

    // Predictor prev_state no_alloc accounting on CPU.
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    check(bool(cpu), "CPU init failed");
    temp_dir dir("llama-test-les-pred-noalloc");
    const auto pred_prev = dir.path / "pred-prev.gguf";
    const auto pred_noprev = dir.path / "pred-noprev.gguf";
    write_tiny_moe_gguf(pred_prev, tiny_model_spec{3, 4, 1, {0, 256, 256}, false, true, false, false, true, true});
    write_tiny_moe_gguf(pred_noprev, tiny_model_spec{3, 4, 1, {0, 256, 256}, false, true, false, false, true, false});
    env_guard e_pf("LLAMA_MOE_LOOKAHEAD_PREFETCH", "1");
    env_guard e_d("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", "2");
    env_guard e_w("LLAMA_MOE_DECODE_WINDOW", "0");
    const size_t expected_state = size_t(dim) * (2 * 3) * sizeof(float);
    check(no_alloc_model(pred_prev, cpu.get(), 12, true) - no_alloc_model(pred_prev, cpu.get(), 12, false) == expected_state,
        "no_alloc omitted predictor_state bytes");
    check(no_alloc_model(pred_noprev, cpu.get(), 12, true) == no_alloc_model(pred_noprev, cpu.get(), 12, false),
        "no_alloc without _prev unexpectedly allocated predictor_state");
}

static void rollback_tests() {
    // 1. Direct & deferred slot installation rollback on EIO truncation.
    for (const char * split : {"0", "1"}) {
        env_guard e_w("LLAMA_MOE_DECODE_WINDOW", "2");
        env_guard e_s("LLAMA_MOE_MATMUL_SPLIT", split);
        runtime_fixture f(4);
        llama_moe_slot_runtime runtime(*f.model);
        check(runtime.decode_window() == 2, "rollback test requires decode window 2");
        for (int round = 0; round < 3; ++round) {
            f.request(runtime, 1, {0, 1});
            runtime.process_deferred(1);
            f.verify(runtime, 1, {0, 1});
            const auto * region = f.model->moe_experts_entry("blk.1.ffn_gate_exps.weight");
            std::filesystem::resize_file(f.path, region->offset + 3 * region->expert_stride + region->bytes_per_expert / 2);
            bool failed = false;
            try {
                f.request(runtime, 1, {2, 3});
                runtime.process_deferred(1);
            } catch (const std::runtime_error &) { failed = true; }
            check(failed, "truncated expert unexpectedly loaded");
            f.restore();
            f.request(runtime, 1, {2, 3});
            runtime.process_deferred(1);
            f.verify(runtime, 1, {2, 3});
        }
    }

    // 2. Failed prewarm entries must not be re-published at prefill/decode transition.
    {
        env_guard e_w("LLAMA_MOE_DECODE_WINDOW", "2");
        env_guard e_s("LLAMA_MOE_MATMUL_SPLIT", "0");
        runtime_fixture f(4);
        const auto table = f.directory / "prewarm.txt";
        { std::ofstream out(table); out << "3\n3\n"; }
        env_guard e_pw("LLAMA_MOE_PREWARM", table.string().c_str());
        llama_moe_slot_runtime runtime(*f.model);
        const auto * region = f.model->moe_experts_entry("blk.1.ffn_gate_exps.weight");
        std::filesystem::resize_file(f.path, region->offset + 3 * region->expert_stride + region->bytes_per_expert / 2);
        runtime.prewarm_experts();
        f.restore();
        f.request(runtime, 1, {3, 4});
        f.verify(runtime, 1, {3, 4});
    }

    // 3. Full context EIO & abort rollback across phases matches a fresh oracle context.
    for (bool abort : {false, true}) {
        env_guard e_w("LLAMA_MOE_DECODE_WINDOW", "2");
        env_guard e_s("LLAMA_MOE_MATMUL_SPLIT", "0");
        runtime_fixture f(4);
        for (int initial : {1, 2}) {
            bool cancel = false;
            auto params = llama_context_default_params();
            params.n_ctx = 32;
            params.n_batch = params.n_ubatch = 2;
            params.n_threads = params.n_threads_batch = 4;
            if (abort) {
                params.abort_callback = [](void * data) { return *static_cast<bool *>(data); };
                params.abort_callback_data = &cancel;
                params.cb_eval = [](ggml_tensor * t, bool ask, void * data) {
                    if (std::strcmp(t->name, "ffn_moe_down-0") != 0) { return false; }
                    if (!ask) { *static_cast<bool *>(data) = true; }
                    return true;
                };
                params.cb_eval_user_data = &cancel;
            }
            context_ptr ctx(llama_init_from_model(f.model.get(), params), llama_free);
            check(bool(ctx), "cannot create tiny LES context");
            if (!abort) {
                const auto * region = f.model->moe_experts_entry("blk.1.ffn_gate_exps.weight");
                std::filesystem::resize_file(f.path, region->offset + region->bytes_per_expert / 2);
            }
            llama_token tokens[] = {1, 2};
            const int result = llama_decode(ctx.get(), llama_batch_get_one(tokens, initial));
            check(abort ? result == 2 && cancel : result < 0, "expected decode failure/abort was not exercised");
            if (!abort) { f.restore(); }
            llama_set_abort_callback(ctx.get(), nullptr, nullptr);
            const int next = 3 - initial;
            check(llama_decode(ctx.get(), llama_batch_get_one(tokens, next)) == 0,
                "decode could not recover across phases");
            params.cb_eval = nullptr;
            params.abort_callback = nullptr;
            context_ptr oracle(llama_init_from_model(f.model.get(), params), llama_free);
            check(oracle && llama_decode(oracle.get(), llama_batch_get_one(tokens, next)) == 0,
                "cannot compute fresh context oracle");
            const float * logits = llama_get_logits(ctx.get());
            const float * expected = llama_get_logits(oracle.get());
            check(logits && expected, "missing recovered logits");
            for (int i = 0; i < 128; ++i) {
                check(std::isfinite(logits[i]) && logits[i] == expected[i],
                    "recovered context used the wrong phase bank");
            }
        }
    }

    // 4. A2 split contract: expert shared between phase A (later row) and phase B.
    {
        env_guard e_w("LLAMA_MOE_DECODE_WINDOW", "4");
        env_guard e_r("LLAMA_MOE_WINDOW_MAX_ROWS", "2");
        env_guard e_s("LLAMA_MOE_MATMUL_SPLIT", "1");
        for (bool fused : {false, true}) {
            runtime_fixture f(4, fused);
            llama_moe_slot_runtime runtime(*f.model);
            check(runtime.matmul_split() == 1, "A2 contract requires split 1");
            f.request_rows(runtime, 0, {0, 1, 1, 0});
            f.verify_rows(runtime, 0, {0, 1, 1, 0}, true);
            runtime.process_deferred(0);
            f.verify_rows(runtime, 0, {0, 1, 1, 0}, true);
        }
    }
}

static void packed_inplace(ggml_backend_t device) {
    runtime_fixture f(4);
    const auto unpacked = f.write_unpacked();

    struct bad_case {
        const char * name;
        const char * error;
        std::function<void(gguf_context *)> edit_kv;
        std::function<void(gguf_context *, ggml_tensor *)> edit_tensor;
        std::function<void(gguf_context *, ggml_context *)> after_tensors;
    };
    const std::vector<bad_case> bad_cases = {
        {"undersized carrier", "bytes, expected", {}, [](gguf_context *, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.0.moe_exps_packed.weight") == 0) { --t->ne[3]; }
        }, {}},
        {"non-I8 carrier", "must have type I8", {}, [](gguf_context *, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.0.moe_exps_packed.weight") == 0) {
                t->type = GGML_TYPE_I16;
                t->ne[0] /= 2;
                t->nb[0] = 2;
            }
        }, {}},
        {"missing carrier", "no such tensor", {}, [](gguf_context *, ggml_tensor * t) {
            if (std::strcmp(t->name, "blk.0.moe_exps_packed.weight") == 0) {
                ggml_set_name(t, "missing.weight");
            }
        }, {}},
        {"resident after carrier", "must precede expert regions", {}, {}, [](gguf_context * g, ggml_context * data) {
            ggml_tensor * base = ggml_get_tensor(data, "blk.1.moe_exps_packed.weight");
            ggml_tensor sentinel = *base;
            ggml_set_name(&sentinel, "sentinel.weight");
            sentinel.ne[3] = 1;
            gguf_add_tensor(g, &sentinel);
        }},
        {"family size mismatch", "byte size mismatch against layout", [](gguf_context * g) {
            const int k = gguf_find_key(g, "les.moe.layout");
            auto j = nlohmann::json::parse(gguf_get_val_str(g, k));
            auto & tensors = j["layers"][0]["groups"][0]["tensors"];
            tensors[0]["bytes_per_expert"] = size_t(tensors[0]["bytes_per_expert"]) - 32;
            tensors[1]["offset_in_expert"] = size_t(tensors[1]["offset_in_expert"]) - 32;
            tensors[1]["bytes_per_expert"] = size_t(tensors[1]["bytes_per_expert"]) + 32;
            gguf_set_val_str(g, "les.moe.layout", j.dump().c_str());
        }, {}, {}},
    };
    for (const auto & item : bad_cases) {
        const auto bad_path = f.directory / "bad-inplace.gguf";
        write_mutated_les_gguf(f.path, bad_path, item.edit_kv, item.edit_tensor, item.after_tensors);
        std::string log;
        llama_log_set([](ggml_log_level, const char * text, void * ud) {
            static_cast<std::string *>(ud)->append(text);
        }, &log);
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.use_mmap = false;
        mp.moe_slot_bank = 0;
        model_ptr bad(llama_model_load_from_file(bad_path.string().c_str(), mp), llama_model_free);
        llama_log_set(nullptr, nullptr);
        std::printf("packed-inplace negative [%s]: rejected=%d\n", item.name, bad == nullptr ? 1 : 0);
        check(bad == nullptr && log.find(item.error) != std::string::npos, item.name);
    }

    const auto positive_les = f.directory / "positive-inplace.gguf";
    {
        auto qp = llama_model_quantize_default_params();
        qp.nthread = 2;
        qp.only_copy = true;
        qp.les_experts = true;
        check(llama_model_quantize(unpacked.string().c_str(), positive_les.string().c_str(), &qp) == 0,
            "cannot pack unpacked fixture for packed-inplace");
    }

    const bool gpu = ggml_backend_dev_type(ggml_backend_get_device(device)) != GGML_BACKEND_DEVICE_TYPE_CPU;
    ggml_backend_dev_t devs[] = {ggml_backend_get_device(device), nullptr};
    for (bool use_mmap : {true, false}) {
        auto mp = llama_model_default_params();
        mp.devices = devs;
        mp.n_gpu_layers = gpu ? 99 : 0;
        mp.use_mmap = use_mmap;
        mp.moe_slot_bank = 0;
        model_ptr oracle_model(llama_model_load_from_file(unpacked.string().c_str(), mp), llama_model_free);
        model_ptr inplace_model(llama_model_load_from_file(positive_les.string().c_str(), mp), llama_model_free);
        check(oracle_model && inplace_model, "cannot load packed-inplace positive models");
        auto cp = llama_context_default_params();
        cp.n_ctx = 32;
        cp.n_batch = cp.n_ubatch = 2;
        cp.n_threads = cp.n_threads_batch = 2;
        context_ptr oracle(llama_init_from_model(oracle_model.get(), cp), llama_free);
        context_ptr inplace(llama_init_from_model(inplace_model.get(), cp), llama_free);
        check(oracle && inplace, "cannot create packed-inplace contexts");
        llama_token toks_prefill[] = {1, 2};
        llama_token tok_decode = 3;
        check(llama_decode(oracle.get(), llama_batch_get_one(toks_prefill, 2)) == 0 &&
            llama_decode(inplace.get(), llama_batch_get_one(toks_prefill, 2)) == 0,
            "packed-inplace prefill failed");
        check_logits_close(llama_get_logits(inplace.get()), llama_get_logits(oracle.get()), 128,
            use_mmap ? "packed-inplace prefill mmap=1" : "packed-inplace prefill mmap=0");
        check(llama_decode(oracle.get(), llama_batch_get_one(&tok_decode, 1)) == 0 &&
            llama_decode(inplace.get(), llama_batch_get_one(&tok_decode, 1)) == 0,
            "packed-inplace decode failed");
        check_logits_close(llama_get_logits(inplace.get()), llama_get_logits(oracle.get()), 128,
            use_mmap ? "packed-inplace decode mmap=1" : "packed-inplace decode mmap=0");
    }

    auto mp = llama_model_default_params();
    mp.devices = devs;
    mp.n_gpu_layers = gpu ? 99 : 0;
    mp.use_mmap = false;
    mp.no_alloc = true;
    mp.moe_slot_bank = 0;
    model_ptr m(llama_model_load_from_file(positive_les.string().c_str(), mp), llama_model_free);
    check(bool(m), "packed-inplace no_alloc model failed");
    auto cp = llama_context_default_params();
    cp.n_ctx = 32;
    cp.n_batch = cp.n_ubatch = 2;
    context_ptr c(llama_init_from_model(m.get(), cp), llama_free);
    check(bool(c), "packed-inplace no_alloc context failed");
    size_t total_bytes = 0;
    for (const auto & item : llama_get_memory_breakdown(c.get())) {
        total_bytes += item.second.model + item.second.context + item.second.compute;
    }
    check(total_bytes > 0, "packed-inplace no_alloc omitted memory estimate");
}

static void dense_leading_decode_window() {
    temp_dir dir("llama-test-les-dense-window");
    const auto unpacked = dir.path / "unpacked.gguf";
    const auto packed = dir.path / "packed.gguf";
    write_tiny_moe_gguf(unpacked, tiny_model_spec{3, 4, 1, {0, 256, 512}, false, false});
    auto qp = llama_model_quantize_default_params();
    qp.nthread = 2;
    qp.only_copy = qp.les_experts = true;
    check(llama_model_quantize(unpacked.string().c_str(), packed.string().c_str(), &qp) == 0,
        "cannot pack dense-window model");

    // Ordinal 0 is physical block 1, not the leading dense block.
    env_guard windows("LLAMA_MOE_LAYER_WINDOWS", "0:3");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_mmap = false;
    mp.use_extra_bufts = false;
    model_ptr reference(llama_model_load_from_file(unpacked.string().c_str(), mp), llama_model_free);
    mp.moe_slot_bank = 4;
    model_ptr streamed(llama_model_load_from_file(packed.string().c_str(), mp), llama_model_free);
    check(reference && streamed, "cannot load dense-window models");

    auto cp = llama_context_default_params();
    cp.n_ctx = 32;
    cp.n_batch = cp.n_ubatch = 2;
    cp.n_threads = cp.n_threads_batch = 2;
    context_ptr oracle(llama_init_from_model(reference.get(), cp), llama_free);

    using widths_t = std::array<int64_t, 2>;
    widths_t widths{};
    // Logits alone would accept a silent fallback to the shared prefill bank.
    cp.cb_eval = [](ggml_tensor * t, bool ask, void * data) {
        if (t->op != GGML_OP_MUL_MAT_ID) {
            return false;
        }
        const int layer = std::strcmp(t->name, "ffn_moe_down-1") == 0 ? 0 :
                          std::strcmp(t->name, "ffn_moe_down-2") == 0 ? 1 : -1;
        if (layer < 0) {
            return false;
        }
        if (!ask) {
            (*static_cast<widths_t *>(data))[layer] = t->src[0]->ne[2];
        }
        return true;
    };
    cp.cb_eval_user_data = &widths;
    context_ptr ctx(llama_init_from_model(streamed.get(), cp), llama_free);
    check(oracle && ctx, "cannot create dense-window contexts");

    auto verify = [&](llama_batch batch, widths_t expected, const char * label) {
        widths.fill(0);
        check(llama_decode(oracle.get(), batch) == 0 && llama_decode(ctx.get(), batch) == 0,
            "dense-window decode failed");
        std::printf("%s: block 1 width=%" PRId64 ", block 2 width=%" PRId64 "\n", label, widths[0], widths[1]);
        check(widths == expected, "routed layers did not execute with the expected window widths");
        check_logits_close(llama_get_logits(ctx.get()), llama_get_logits(oracle.get()), 128, label);
    };
    llama_token prefill[] = {1, 2};
    llama_token next = 3;
    verify(llama_batch_get_one(prefill, 2), {4, 4}, "dense-window prefill");
    verify(llama_batch_get_one(&next, 1), {3, 2}, "dense-window decode");
}

struct install {
    fixture & source;
    llama_moe_storage & storage;
    int calls = 0;

    static void map(ggml_tensor * dst, const ggml_tensor * ids, int ith, int, void * userdata) {
        if (ith != 0) {
            return;
        }
        auto & self = *static_cast<install *>(userdata);
        const auto * selected = static_cast<const int32_t *>(ids->data);
        for (const auto & f : self.source.families) {
            auto * bank = self.storage.get(f.view);
            for (int slot = 0; slot < slots; ++slot) {
                self.source.read(selected[slot], f, static_cast<uint8_t *>(bank->data) + (2 * slot + 1) * bank->nb[2]);
            }
        }
        for (int32_t slot = 0; slot < slots; ++slot) {
            static_cast<int32_t *>(dst->data)[slot] = 2 * slot + 1;
        }
        ++self.calls;
    }
};

static ggml_tensor * ffn(ggml_context * ctx, const std::vector<ggml_tensor *> & weights, ggml_tensor * input, ggml_tensor * ids) {
    ggml_tensor * gate;
    ggml_tensor * up;
    if (weights.size() == 2) {
        auto * gu = ggml_mul_mat_id(ctx, weights[0], input, ids);
        gate = ggml_view_3d(ctx, gu, dim, slots, 1, gu->nb[1], gu->nb[2], 0);
        up = ggml_view_3d(ctx, gu, dim, slots, 1, gu->nb[1], gu->nb[2], dim * sizeof(float));
    } else {
        gate = ggml_mul_mat_id(ctx, weights[0], input, ids);
        up = ggml_mul_mat_id(ctx, weights[1], input, ids);
    }
    auto * activated = ggml_mul(ctx, ggml_silu(ctx, gate), up);
    return ggml_mul_mat_id(ctx, weights.back(), activated, ids);
}

// Match runtime banks, including Metal's alloc-only mapped/shared buffer type.
static ggml_backend_buffer_type_t bank_buffer_type(ggml_backend_t backend) {
    auto * dev = ggml_backend_get_device(backend);
    auto * reg = ggml_backend_dev_backend_reg(dev);
    using alloc_only_fn = ggml_backend_buffer_type_t (*)(size_t);
    auto alloc_only = (alloc_only_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_buffer_type_alloc_only");
    if (alloc_only) {
        for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
            if (ggml_backend_reg_dev_get(reg, i) == dev) {
                if (auto * buft = alloc_only(i)) {
                    return buft;
                }
                break;
            }
        }
    }
    return ggml_backend_get_default_buffer_type(backend);
}

static void run_packed_storage(fixture & f, ggml_backend_t device, bool parallel) {
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    check(bool(cpu), "CPU init failed");
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu.get()));
    auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_threads) {
        set_threads(cpu.get(), 4);
    }
    const bool gpu = ggml_backend_get_device(device) != ggml_backend_get_device(cpu.get());
    llama_moe_storage storage(64), other(64), estimate(64, true);
    auto * buft = bank_buffer_type(device);
    std::vector<ggml_tensor *> banks;
    for (const auto & family : f.families) {
        auto * bank = storage.clone(family.view, buft);
        banks.push_back(bank);
        auto * private_bank = other.clone(family.view, buft);
        check(bank->buffer != private_bank->buffer && bank->view_offs == family.view->view_offs,
            "bank ownership or view offset lost");
        auto * dummy = estimate.clone(family.view, buft);
        check(dummy->data == nullptr && dummy->view_src && dummy->view_src->data == nullptr &&
            ggml_backend_buffer_get_size(dummy->buffer) == 0 &&
            dummy->buffer == dummy->view_src->buffer &&
            dummy->view_offs == bank->view_offs && std::memcmp(dummy->nb, bank->nb, sizeof(bank->nb)) == 0,
            "no-alloc bank allocated data or lost view geometry");
        if (gpu && !storage.requires_upload()) {
            check(ggml_backend_buft_is_host_addressable(buft) &&
                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(bank->buffer)) == ggml_backend_get_device(device) &&
                ggml_backend_dev_supports_buft(ggml_backend_get_device(device), ggml_backend_buffer_get_type(bank->buffer)),
                "shared bank is not directly usable by the requested device");
        }
    }
    check(storage.size_bytes() > 0 && estimate.size_bytes() == storage.size_bytes() &&
        estimate.uploaded_bytes() == 0, "bank allocation or no-alloc estimate not accounted");
    install installation{f, storage};
    ggml_context_ptr graph_ctx(ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(128, false), nullptr, true}));
    auto * graph = ggml_new_graph_custom(graph_ctx.get(), 128, false);
    auto * ids = ggml_new_tensor_2d(graph_ctx.get(), GGML_TYPE_I32, slots, 1);
    auto * input = ggml_new_tensor_3d(graph_ctx.get(), GGML_TYPE_F32, dim, 1, 1);
    ggml_set_input(ids);
    ggml_set_input(input);
    auto * mapped = ggml_map_custom1(graph_ctx.get(), ids, install::map, 1, &installation);
    auto * output = ffn(graph_ctx.get(), banks, input, mapped);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
    std::vector<ggml_backend_t> backends = gpu ? std::vector<ggml_backend_t>{device, cpu.get()} : std::vector<ggml_backend_t>{cpu.get()};
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends.data(), nullptr, backends.size(), 128, parallel, true));
    ggml_backend_sched_set_tensor_backend(sched.get(), mapped, cpu.get());
    int device_mats = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_MUL_MAT_ID) {
            check(ggml_backend_supports_op(device, node), "target backend does not support fixture matmul");
            ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu ? device : cpu.get());
            ++device_mats;
        }
    }
    check(device_mats >= 2, "no device matmuls");
    ggml_backend_sched_set_copy_callback(sched.get(),
        [](ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * split, void * ud) {
            return static_cast<llama_moe_storage *>(ud)->copy(backend, src, dst, split);
        }, &storage);
    check(ggml_backend_sched_alloc_graph(sched.get(), graph), "scheduler allocation failed");
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_MUL_MAT_ID) {
            check(ggml_backend_sched_get_tensor_backend(sched.get(), node) == (gpu ? device : cpu.get()),
                "matmul silently fell back to another backend");
        }
    }

    ggml_context_ptr oracle_ctx(ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(128, false), nullptr, true}));
    std::vector<ggml_tensor *> full;
    for (const auto & family : f.families) {
        full.push_back(ggml_dup_tensor(oracle_ctx.get(), family.full));
    }
    auto * oracle_ids = ggml_new_tensor_2d(oracle_ctx.get(), GGML_TYPE_I32, slots, 1);
    auto * oracle_input = ggml_new_tensor_3d(oracle_ctx.get(), GGML_TYPE_F32, dim, 1, 1);
    auto * oracle_output = ffn(oracle_ctx.get(), full, oracle_input, oracle_ids);
    auto * oracle_graph = ggml_new_graph_custom(oracle_ctx.get(), 128, false);
    ggml_build_forward_expand(oracle_graph, oracle_output);
    ggml_backend_buffer_ptr oracle_buffer(ggml_backend_alloc_ctx_tensors(oracle_ctx.get(), cpu.get()));
    check(bool(oracle_buffer), "oracle allocation failed");
    for (size_t i = 0; i < full.size(); ++i) {
        ggml_backend_tensor_set(full[i], f.families[i].bytes.data(), 0, f.families[i].bytes.size());
    }
    std::vector<float> activation(dim);
    for (int i = 0; i < dim; ++i) {
        activation[i] = std::cos(float(i)) * 0.2f;
    }
    const std::array<std::array<int32_t, slots>, 6> requests = {{{3, 1}, {2, 0}, {1, 3}, {0, 2}, {3, 0}, {2, 1}}};
    for (const auto & request : requests) {
        ggml_backend_tensor_set(ids, request.data(), 0, sizeof(request));
        ggml_backend_tensor_set(input, activation.data(), 0, activation.size() * sizeof(float));
        check(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS, "LES graph compute failed");
        ggml_backend_tensor_set(oracle_ids, request.data(), 0, sizeof(request));
        ggml_backend_tensor_set(oracle_input, activation.data(), 0, activation.size() * sizeof(float));
        check(ggml_backend_graph_compute(cpu.get(), oracle_graph) == GGML_STATUS_SUCCESS, "oracle compute failed");
        std::vector<float> actual(ggml_nelements(output)), expected(actual.size());
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
        ggml_backend_tensor_get(oracle_output, expected.data(), 0, expected.size() * sizeof(float));
        check_logits_close(actual.data(), expected.data(), int(actual.size()), "  storage", 5e-4);
    }
    check(installation.calls == int(requests.size()), "slot installer was not executed for every forward");
    if (gpu && storage.requires_upload()) {
        check(storage.uploaded_bytes() > 0, "GPU test never uploaded LES weights");
    } else {
        check(storage.uploaded_bytes() == 0, "direct bank unexpectedly uploaded LES weights");
    }
    for (const auto & family : f.families) {
        auto * untouched = other.get(family.view);
        const auto * bytes = static_cast<const uint8_t *>(untouched->data);
        for (size_t i = 0; i < ggml_nbytes(untouched); ++i) {
            check(bytes[i] == 0, "one context modified another context's bank");
        }
    }
    std::printf("  bank=%zu bytes uploaded=%llu bytes target=%s matmuls=%d\n", storage.size_bytes(),
        (unsigned long long) storage.uploaded_bytes(), ggml_backend_name(device), device_mats);
}
} // namespace

int main(int argc, char ** argv) {
    try {
        std::string test_case = "cpu-packed", backend = "CPU";
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            check(i + 1 < argc, "expected --case NAME or --backend DEVICE");
            if (arg == "--case") {
                test_case = argv[++i];
            } else if (arg == "--backend") {
                backend = argv[++i];
            } else {
                throw std::runtime_error("unknown argument: " + arg);
            }
        }
        check(test_case == "cpu-packed" || test_case == "device-packed" || test_case == "scheduler" ||
            test_case == "layout" || test_case == "quantizer" || test_case == "no-alloc" ||
            test_case == "rollback" || test_case == "packed-inplace" || test_case == "dense-leading-window",
            "unknown test case");

        ggml_backend_load_all();
        if (test_case == "layout") { layout_validation(); return 0; }
        if (test_case == "quantizer") { quantizer_tests(); return 0; }
        if (test_case == "rollback") { rollback_tests(); return 0; }
        if (test_case == "dense-leading-window") { dense_leading_decode_window(); return 0; }

        ggml_backend_ptr device(ggml_backend_init_by_name(backend.c_str(), nullptr));
        check(bool(device), "requested backend is absent (not a passing hardware test)");
        if (test_case == "no-alloc") { no_alloc_accounting(device.get()); return 0; }
        if (test_case == "packed-inplace") { packed_inplace(device.get()); return 0; }

        if (test_case == "device-packed" || test_case == "scheduler") {
            const auto dtype = ggml_backend_dev_type(ggml_backend_get_device(device.get()));
            check(dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU,
                "device-packed requires a real GPU backend");
        }
        for (const bool fused : {false, true}) {
            for (const auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_K}) {
                std::printf("case=%s fused=%d type=%s\n", test_case.c_str(), fused, ggml_type_name(type));
                fixture f(fused, type);
                f.verify();
                run_packed_storage(f, device.get(), test_case == "scheduler");
            }
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "test-les: %s\n", error.what());
        return 1;
    }
}
