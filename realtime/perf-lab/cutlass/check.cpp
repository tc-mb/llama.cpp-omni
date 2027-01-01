#include "ggml.h"
#include <dlfcn.h>
static int (*reset_path)();
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef CPU_CHECK
#include "ggml-cpu.h"
#else
#include "ggml-cuda.h"
#endif
#include "gguf.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using Timer = std::chrono::steady_clock;
static constexpr int k = 8;

static void check(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}

static void run(ggml_backend_t dev, ggml_tensor * w, int tokens, bool hot, int reps, int path, ggml_tensor *up = nullptr) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    const int channels = w->ne[0] == 2048 ? 1 : k;
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], channels, tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, tokens);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_tensor *out, *weights = nullptr, *weight_input = nullptr;
    if (path == 4 || path == 64) {
        x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, k, tokens);
        weight_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, tokens);
        // Restore weights on the GPU before every timed iteration since y
        // will overwrite them. Both schedules include this same SCALE node.
        weights = path == 64 ? ggml_scale(ctx,weight_input,0.75f) : weight_input;
        auto *mul = ggml_mul(ctx, x, weights);
        ggml_build_forward_expand(graph, mul);
        ggml_tensor *views[k];
        for (int j=0; j<k; ++j) {
            views[j] = ggml_view_2d(ctx,mul,2048,tokens,mul->nb[2],j*mul->nb[1]);
            ggml_build_forward_expand(graph,views[j]);
        }
        out = views[0];
        for (int j=1; j<k; ++j) {
            out = ggml_add(ctx,out,views[j]);
            ggml_build_forward_expand(graph,out);
        }
    } else {
        out = ggml_mul_mat_id(ctx, up ? up : w, x, ids);
        if (path == 1 || path == 8) {
            auto *gate = ggml_mul_mat_id(ctx, w, x, ids);
            out = ggml_swiglu_split(ctx,gate,out);
        }
    }
    ggml_build_forward_expand(graph, out);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    check(buf, "allocating test tensors");
    void *original_weight_data = weights ? weights->data : nullptr;
    if (path==64) weights->data=out->data;

    std::mt19937 rng(9387 + tokens);
    std::normal_distribution<float> norm;
    std::vector<float> v(ggml_nelements(x));
    for (float & z : v) z = norm(rng);
    ggml_backend_tensor_set(x, v.data(), 0, ggml_nbytes(x));
    std::vector<float> mix(k*tokens);
    if (weight_input) {
        for (auto &a : mix) a = norm(rng);
        ggml_backend_tensor_set(weight_input,mix.data(),0,ggml_nbytes(weight_input));
    }
    std::vector<int32_t> pool(w->ne[2]);
    std::iota(pool.begin(), pool.end(), 0);
    std::vector<int32_t> selected(tokens * k);
    for (int i = 0; i < tokens; ++i) {
        if (!hot || i == 0) std::shuffle(pool.begin(), pool.end(), rng);
        std::copy_n(pool.begin(), k, selected.begin() + i * k);
    }
    ggml_backend_tensor_set(ids, selected.data(), 0, ggml_nbytes(ids));
    std::vector<float> baseline(ggml_nelements(out)), actual(baseline.size());
    constexpr const char *key = "GGML_CUDA_MINICPM_CUTLASS";
    constexpr int count = 2;
    auto value = std::to_string(path);
    const std::array<const char *,count> modes{"0",value.c_str()};
    auto once = [&]() {
        check(ggml_backend_graph_compute_async(dev, graph) == GGML_STATUS_SUCCESS, "graph execution");
    };
    auto sync = [&]() { ggml_backend_synchronize(dev); };
    std::array<double, 4> max_abs{};
    std::array<int, 4> different{};
    std::array<std::vector<double>, 4> us;
    for (int m = 0; m < count; ++m) {
        setenv(key, modes[m], 1);
        ggml_backend_tensor_memset(out, 0xff, 0, ggml_nbytes(out)); // NaN catches incomplete writes
        reset_path();
        once();
        sync();
        check(reset_path() == (m ? path : 0), "unexpected dispatch/fallback");
        ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
        if (m == 0) baseline = actual;
        for (size_t i = 0; i < actual.size(); ++i) {
            check(std::isfinite(actual[i]), "NaN or infinity");
            const double d = std::abs(double(actual[i]) - baseline[i]);
            max_abs[m] = std::max(max_abs[m], d);
            different[m] += d != 0;
            check(d <= 1e-5 + 1e-5 * std::abs(baseline[i]), "numerical mismatch");
        }
    }
    // Rotate the order each round to avoid always timing stock first.
    for (int r = 0; r < reps; ++r) {
        for (int i = 0; i < count; ++i) {
            int m = (r + i) % count;
            setenv(key, modes[m], 1);
            auto start = Timer::now();
            for (int n = 0; n < 5; ++n) once();
            sync();
            us[m].push_back(std::chrono::duration<double, std::micro>(Timer::now() - start).count()/5);
        }
    }
    for (int m = 0; m < count; ++m) {
        std::sort(us[m].begin(), us[m].end());
        std::printf("%s,%s,%ld,%d,%s,%s,%zu,%d,%.9g,%.2f\n", w->name, ggml_type_name(w->type),
                    (long)w->ne[2], tokens, path==64 ? "alias_w_scale" : hot ? "same8" : "uniform8", modes[m],
                    actual.size(), different[m], max_abs[m], us[m][reps/2]);
    }
    if (path==4 && (tokens==1 || tokens==3)) {
        // Emulate graph allocation reusing dead storage. Use a disjoint
        // intermediate for the reference. Restore x before each replay.
        setenv(key,"4",1);
        void *original=out->data;
        auto alias_case = [&](size_t offset,bool fuse) {
            check(offset+baseline.size()<=v.size(),"alias test bounds");
            ggml_backend_tensor_set(x,v.data(),0,ggml_nbytes(x));
            out->data=static_cast<float *>(x->data)+offset;
            reset_path();
            once(); sync();
            check(reset_path()==(fuse?4:0),"unexpected alias dispatch");
            std::vector<float> image(v.size());
            ggml_backend_tensor_get(x,image.data(),0,ggml_nbytes(x));
            for (size_t j=0;j<image.size();++j) {
                float expected=(j>=offset && j-offset<baseline.size()) ? baseline[j-offset] : v[j];
                check(image[j]==expected,"alias changed an output or neighboring value");
            }
            out->data=original;
        };
        if (tokens==1) {
            for (int r=0;r<8;++r) alias_case(2048*r,true);
            alias_case(64,false); // aligned to 256 bytes, not a complete row
        } else {
            alias_case(0,false);  // overwriting future token inputs is unsafe
        }
        std::fprintf(stderr,"[cpm-check] n=%d alias and fallback verified\n",tokens);
    }
    if (path==64 || (path==4 && tokens==3)) {
        setenv(key,"109",1);
        for (size_t offset : {size_t(0),size_t(128),baseline.size()-mix.size()}) {
            weights->data=static_cast<float *>(out->data)+offset;
            ggml_backend_tensor_memset(out,0xff,0,ggml_nbytes(out));
            if (path==4) {
                ggml_backend_tensor_set(x,v.data(),0,ggml_nbytes(x));
                ggml_backend_tensor_set(weights,mix.data(),0,ggml_nbytes(weights));
            }
            reset_path();
            once(); sync();
            check(reset_path()==(tokens==1 ? 64 : 0),"unexpected weight alias dispatch");
            ggml_backend_tensor_get(out,actual.data(),0,ggml_nbytes(out));
            check(actual==baseline,"weight alias mismatch");
            std::vector<float> unchanged(v.size());
            ggml_backend_tensor_get(x,unchanged.data(),0,ggml_nbytes(x));
            check(unchanged==v,"weight alias modified x");
        }
        weights->data=original_weight_data;
        std::fprintf(stderr,"[cpm-check] n=%d y/w overlap at 3 offsets verified\n",tokens);
    }
    std::fflush(stdout);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) try {
    check(argc == 3, "usage: moe_check model.gguf list|quick|full");
    const std::string mode = argv[2];
    check(mode == "list" || mode == "quick" || mode == "full", "unknown mode");
    ggml_context * meta = nullptr;
    auto * g = gguf_init_from_file(argv[1], {true, &meta});
    check(g && meta, "reading GGUF metadata");
    std::ifstream stream(argv[1], std::ios::binary);
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    setenv("GGML_CUDA_MINICPM_BENCH", "1", 1);
    reset_path = (int(*)())dlsym(RTLD_DEFAULT,"cpm_test_reset");
    check(reset_path, "private CUTLASS library not loaded");
    ggml_backend_t dev = nullptr;
    std::set<std::tuple<int64_t, int64_t, int>> seen;
    if (mode != "list") {
#ifdef CPU_CHECK
        dev = ggml_backend_cpu_init();
        check(dev, "creating CPU backend");
        ggml_backend_cpu_set_n_threads(dev, 10);
#else
        dev = ggml_backend_cuda_init(0);
        check(dev, "creating CUDA backend");
#endif
        std::puts("tensor,type,experts,tokens,routing,mask,values,different,max_abs,median_us");
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const std::string name = gguf_get_tensor_name(g, i);
        if (name.find("_exps.weight") == std::string::npos) continue;
        auto * t = ggml_get_tensor(meta, name.c_str());
        if (!seen.emplace(t->ne[0], t->ne[1], t->type).second) continue;
        if (mode == "list") {
            std::printf("%s %s %ld x %ld x %ld\n", name.c_str(), ggml_type_name(t->type),
                       (long)t->ne[0], (long)t->ne[1], (long)t->ne[2]);
            continue;
        }
#ifdef CPU_CHECK
        if (t->type != GGML_TYPE_Q4_K) continue;
#endif
        auto * wc = ggml_init({1024 * 1024, nullptr, true});
        auto * w = ggml_dup_tensor(wc, t);
        ggml_set_name(w, t->name);
        auto * up = t->ne[0]==2048 ? ggml_dup_tensor(wc,t) : nullptr;
        auto wb = ggml_backend_alloc_ctx_tensors(wc, dev);
        check(wb, "allocating weight buffer");
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        {
            std::vector<char> bytes(ggml_nbytes(w));
            stream.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i));
            stream.read(bytes.data(), bytes.size());
            check(bool(stream), "reading selected tensor");
            ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
            if (up) {
                auto p = name.find("_gate_");
                check(p!=std::string::npos,"expected gate tensor");
                auto other = name.substr(0,p)+"_up_"+name.substr(p+6);
                int64_t other_id = gguf_find_tensor(g,other.c_str());
                check(other_id >= 0 && gguf_get_tensor_size(g,other_id)==bytes.size(),"matched up weights");
                stream.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g,other_id));
                stream.read(bytes.data(), bytes.size());
                check(bool(stream),"reading up tensor");
                ggml_backend_tensor_set(up, bytes.data(),0,bytes.size());
            }
        }
        const bool full = mode == "full";
        for (int n : full ? std::vector<int>{1,2,3,4,5,6,7,8} : std::vector<int>{1,3,8}) {
            run(dev,w,n,false,full ? 15 : 5,w->ne[0]==2048 ? (n==1 ? 8 : 1) : 2,up);
            if (full && w->ne[0]==2048) run(dev,w,n,false,9,16);
        }
        if (seen.size()==1) for (int n : {1,3,8,81,84,512}) run(dev,w,n,false,full ? 15 : 5,4);
        if (seen.size()==1) run(dev,w,1,false,full ? 31 : 11,64);
        ggml_backend_buffer_free(wb);
        ggml_free(wc);
    }
    check(!seen.empty(), "no routed weights found");
    if (dev) ggml_backend_free(dev);
    gguf_free(g);
    ggml_free(meta);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "moe_check failed: %s\n", e.what());
    return 1;
}
