#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using Count = unsigned long long (*)();
static Count count_enqueued;
static constexpr const char * flag = "GGML_CUDA_MINICPM_TOPK";
static constexpr int K = 8;

static void require(bool ok, const char * msg) {
    if (!ok) throw std::runtime_error(msg);
}

static void run(ggml_backend_t dev, int ne, int rows, bool timing, bool bare) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne, rows);
    auto * sm = ggml_soft_max(ctx, x);
    auto * ids = ggml_argsort_top_k(ctx, sm, K);
    auto * p = ggml_reshape_3d(ctx, sm, 1, ne, rows);
    auto * raw = ggml_get_rows(ctx, p, ids);
    auto * r = ggml_reshape_2d(ctx, raw, K, rows);
    auto * den = ggml_clamp(ctx, ggml_sum_rows(ctx, r), 6.103515625e-5f, INFINITY);
    auto * w = ggml_reshape_3d(ctx, ggml_div(ctx, r, den), 1, K, rows);
    // This test allocates the entire context, so all tensors survive. Marking
    // views as outputs would mark their underlying ARGSORT/DIV as outputs too
    // and make those intermediates ineligible for ggml fusion.
    auto * g = ggml_new_graph_custom(ctx, 32, false);
    // Stock ggml_cuda_topk_moe_fusion looks one node past the norm for an
    // optional scale. Give this truncated synthetic graph a real, zero-op
    // consumer (in the model there are many following nodes).
    ggml_build_forward_expand(g, bare ? w : ggml_view_1d(ctx, w, rows*K, 0));
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, dev);
    require(buf, "alloc");
    std::mt19937 rng(6523 + ne + rows);
    std::normal_distribution<float> normal;
    std::vector<float> scores(ne*rows), ref(rows*K), got(rows*K);
    std::vector<int32_t> baseids(rows*ne), curids(rows*ne);
    const auto once = [&](){
        require(ggml_backend_graph_compute_async(dev,g) == GGML_STATUS_SUCCESS, "graph execution");
    };
    double max_abs = 0;
    int diff = 0;
    for (int pattern = 0; pattern < 6; ++pattern) {
        for (int i = 0; i < rows*ne; ++i) {
            int j = i % ne;
            switch (pattern) {
            case 0: scores[i] = normal(rng); break;
            case 1: scores[i] = 0; break; // All equal
            case 2: scores[i] = float(rng() % 7); break; // Ties across warps
            case 3: scores[i] = j < ne - 1 ? -500.f : 500.f; break; // Underflow and last valid ID
            case 4: scores[i] = 1.f + (rng() % 13) * 1.19209290e-7f; break;
            default: scores[i] = j < 7 ? 4.f : (j % 13 == i/ne % 13 ? 3.f : 1.f); break;
            }
        }
        ggml_backend_tensor_set(x, scores.data(), 0, ggml_nbytes(x));
        for (int mode = 0; mode <= 1; ++mode) {
            setenv(flag, mode ? "1" : "0", 1);
            auto * full = ids->src[0];
            ggml_backend_tensor_memset(full, 0xff, 0, ggml_nbytes(full));
            ggml_backend_tensor_memset(w, 0xff, 0, ggml_nbytes(w));
            auto before = count_enqueued();
            once();
            ggml_backend_synchronize(dev);
            require(count_enqueued()-before == (unsigned)mode, "fusion counter: missing fusion or stale graph");
            auto & a = mode ? curids : baseids;
            auto & b = mode ? got : ref;
            ggml_backend_tensor_get(full, a.data(), 0, ggml_nbytes(full));
            ggml_backend_tensor_get(w, b.data(), 0, ggml_nbytes(w));
        }
        for (int row = 0; row < rows; ++row) {
            for (int j = 0; j < ne; ++j) {
                const int ofs = row * ne + j;
                if (j >= K) {
                    require(curids[ofs] == -1, "wrote into padding of top-8 IDs");
                    continue;
                }
                if (baseids[ofs] != curids[ofs]) {
                    std::fprintf(stderr,"ne=%d rows=%d pattern=%d row=%d rank=%d ref=%d candidate=%d\n",
                                 ne,rows,pattern,row,j,baseids[ofs],curids[ofs]);
                    throw std::runtime_error("expert ID mismatch");
                }
                require(curids[ofs] >= 0 && curids[ofs] < ne, "expert ID range");
                int ix = row*K + j;
                require(std::isfinite(got[ix]), "nonfinite weight");
                diff += ref[ix] != got[ix];
                max_abs = std::max(max_abs, std::abs(double(ref[ix])-got[ix]));
                require(max_abs < 1e-6, "weight mismatch");
            }
        }
    }
    std::array<double,2> med{};
    if (timing) {
        std::array<std::vector<double>,2> us;
        for (int trial = 0; trial < 9; ++trial) {
            for (int ord = 0; ord < 2; ++ord) {
                int mode = (trial + ord) & 1;
                setenv(flag, mode ? "1" : "0", 1);
                auto start = std::chrono::steady_clock::now();
                for (int q = 0; q < 64; ++q) once();
                ggml_backend_synchronize(dev);
                us[mode].push_back(std::chrono::duration<double,std::micro>(
                    std::chrono::steady_clock::now()-start).count()/64);
            }
        }
        for (int i = 0; i < 2; ++i) {
            std::sort(us[i].begin(),us[i].end());
            med[i] = us[i][4];
        }
    }
    std::printf("%d,%d,%d,0,%d,%.9g,%.3f,%.3f\n", ne, rows, rows*6*K, diff, max_abs, med[0], med[1]);
    std::fflush(stdout);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bool full = false, bare = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "full")) full = true;
        else if (!std::strcmp(argv[i], "bare")) bare = true;
        else require(!std::strcmp(argv[i], "quick"), "usage: topk_check [quick|full] [bare]");
    }
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    count_enqueued = reinterpret_cast<Count>(dlsym(RTLD_DEFAULT, "ggml_minicpm_topk_launch_count"));
    require(count_enqueued != nullptr, "missing new topk object in LD_LIBRARY_PATH");
    auto dev = ggml_backend_cuda_init(0);
    require(dev, "CUDA init");
    std::puts("experts,rows,values,id_diff,weight_diff,max_abs,baseline_us,candidate_us");
    for (int ne : {129,133,159,160,175,192,224,237,255}) {
        for (int rows : {1,3,81,512}) run(dev,ne,rows,ne == 175 || ne == 237,bare);
    }
    if (full) {
        for (int ne = 129; ne < 256; ++ne) run(dev,ne,83,false,bare);
    }
    ggml_backend_free(dev);
}
