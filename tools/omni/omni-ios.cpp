#include "omni-ios.h"

#include "omni.h"
#include "arg.h"

#if defined(__APPLE__) && defined(ENABLE_COREML)
#include "clip_coreml/clip_coreml.h"
#include "coreml/coreml_t2w_dit.h"
#include <TargetConditionals.h>
#include <mach/mach.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
#include <fcntl.h>
#include <unistd.h>
#endif

struct omni_ios_session {
    std::unique_ptr<common_params> params;
    struct omni_context *          ctx   = nullptr;
    bool                           begun = false;

    //
    //
    std::mutex              pcm_mtx;
    std::deque<float>       pcm_queue;
    int                     pcm_rate = 24000;
    uint64_t                pcm_dropped = 0;
    uint64_t                pcm_total = 0;
    int                     retry_delay_ms = 0;
    uint64_t                retry_at = 0;
    std::chrono::steady_clock::time_point release_at{};
};

namespace {

int32_t copy_err(char * err, int32_t err_len, const char * msg) {
    if (err && err_len > 0) {
        std::snprintf(err, (size_t) err_len, "%s", msg ? msg : "");
    }
    return -1;
}

bool file_exists(const std::string & path) {
    if (path.empty()) {
        return false;
    }
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    std::fclose(f);
    return true;
}

std::string parent_dir(const std::string & path) {
    const size_t pos = path.find_last_of('/');
    return pos == std::string::npos ? std::string(".") : path.substr(0, pos);
}

} // namespace

int32_t omni_ios_sample_rate(void) {
    return 16000;
}

omni_ios_session * omni_ios_create(const char * llm_path,
                                   const char * mmproj_path,
                                   const char * audio_path,
                                   const char * tts_path,
                                   const char * t2w_dir,
                                   const char * out_dir,
                                   int32_t      n_ctx,
                                   int32_t      n_gpu_layers,
                                   int32_t      moe_slot_bank,
                                   char *       err,
                                   int32_t      err_len) {
    return omni_ios_create_ex(llm_path, mmproj_path, audio_path, tts_path, t2w_dir, out_dir,
                              /*coreml_dir=*/nullptr, n_ctx, n_gpu_layers, moe_slot_bank,
                              err, err_len);
}

omni_ios_session * omni_ios_create_ex(const char * llm_path,
                                      const char * mmproj_path,
                                      const char * audio_path,
                                      const char * tts_path,
                                      const char * t2w_dir,
                                      const char * out_dir,
                                      const char * coreml_dir,
                                      int32_t      n_ctx,
                                      int32_t      n_gpu_layers,
                                      int32_t      moe_slot_bank,
                                      char *       err,
                                      int32_t      err_len) {
    if (!llm_path || !file_exists(llm_path)) {
        copy_err(err, err_len, "llm_path missing");
        return nullptr;
    }
    if (!audio_path || !file_exists(audio_path)) {
        copy_err(err, err_len, "audio_path missing");
        return nullptr;
    }

    const bool use_tts = tts_path && file_exists(tts_path);

    std::setvbuf(stdout, nullptr, _IONBF, 0);

    auto * session = new omni_ios_session();
    session->params = std::make_unique<common_params>();

    common_params & params = *session->params;
    params.model.path = llm_path;
    params.apm_model  = audio_path;
    if (mmproj_path && file_exists(mmproj_path)) {
        params.vpm_model = mmproj_path;
    }
    if (coreml_dir && *coreml_dir) {
        params.vision_coreml_model_path = coreml_dir;
    }
    if (use_tts) {
        params.tts_model = tts_path;
    }
    if (const char * t2w_coreml = std::getenv("OMNI_T2W_COREML"); t2w_coreml && *t2w_coreml) {
        params.token2wav_coreml_model_path = t2w_coreml;
    }
    params.n_ctx         = n_ctx > 0 ? n_ctx : 4096;
    params.n_gpu_layers  = n_gpu_layers;
    if (moe_slot_bank > 0) {
        params.moe_slot_bank = moe_slot_bank;
    }
    params.sampling.seed = 42;
    auto env_f32 = [](const char * name, float fallback) {
        const char * v = std::getenv(name);
        return (v && *v) ? std::strtof(v, nullptr) : fallback;
    };
    auto env_i32 = [](const char * name, int fallback) {
        const char * v = std::getenv(name);
        return (v && *v) ? std::atoi(v) : fallback;
    };
    auto option = [](const char * key, double fallback, double lo, double hi, bool integer = false) {
        const char * raw = std::getenv(key);
        if (!raw || !*raw) return fallback;
        char * end = nullptr;
        const double x = std::strtod(raw, &end);
        return *end || !std::isfinite(x) || x < lo || x > hi || (integer && std::floor(x) != x)
            ? fallback : x;
    };
    auto & sp = params.sampling;
    sp.temp           = env_f32("OMNI_TEXT_TEMPERATURE", (float) option("OMNI_TEXT_TEMP", 0.7, 0, 10));
    if (const char * v = std::getenv("OMNI_TEXT_TEMP")) {
        if (v && *v) sp.temp = (float) option("OMNI_TEXT_TEMP", sp.temp, 0, 10);
    }
    sp.top_k          = env_i32("OMNI_TEXT_TOP_K", (int32_t) option("OMNI_TEXT_TOP_K", 100, 1, 1000000, true));
    sp.top_p          = env_f32("OMNI_TEXT_TOP_P", (float) option("OMNI_TEXT_TOP_P", 0.8, 0, 1));
    sp.seed           = (uint32_t) option("OMNI_SAMPLER_SEED", 42, 0, UINT32_MAX - 1, true);
    sp.penalty_repeat = env_f32("OMNI_TEXT_REPEAT_PENALTY", 1.05f);
    sp.penalty_last_n = env_i32("OMNI_TEXT_REPEAT_LAST_N", 512);

    fprintf(stderr, "[o5-sampling] seed=%u temp=%.3f top_k=%d top_p=%.3f repeat=%.3f last_n=%d\n",
            sp.seed, sp.temp, sp.top_k, sp.top_p, sp.penalty_repeat, sp.penalty_last_n);

    common_init();

    const int media_type = params.vpm_model.empty() ? 1 : 2;

    omni::OmniVersion version = omni::OmniVersion::Auto;

    const char * t2w_dev_env = std::getenv("LLAMA_T2W_DEVICE");
    const std::string t2w_device = (t2w_dev_env && *t2w_dev_env) ? t2w_dev_env : "cpu";

    int tts_gpu_layers = -1;
    if (const char * v = std::getenv("OMNI_TTS_GPU_LAYERS"); v && *v) {
        tts_gpu_layers = std::atoi(v);
    }

    session->ctx = omni_init(session->params.get(),
                             media_type,
                             use_tts,
                             use_tts ? parent_dir(tts_path) : std::string(),
                             /*tts_gpu_layers=*/tts_gpu_layers,
                             /*token2wav_device=*/t2w_device,
                             /*duplex_mode=*/true,
                             /*existing_model=*/nullptr,
                             /*existing_ctx=*/nullptr,
                             /*base_output_dir=*/out_dir ? out_dir : "./omni_out",
                             version);
    if (!session->ctx) {
        copy_err(err, err_len, "omni_init failed");
        delete session;
        return nullptr;
    }
    session->ctx->async       = true;
    session->ctx->duplex_mode = true;

    if (use_tts) {
        omni_ios_session * self = session;
        if (const char * delay = std::getenv("OMNI_RETRY_BUFFER_MS")) {
            self->retry_delay_ms = std::clamp(std::atoi(delay), 0, 800);
        }
        session->ctx->audio_output_cb = [self](const float * samples, int n, int rate, bool /*is_final*/) {
            if (!samples || n <= 0) {
                return;
            }
            std::lock_guard<std::mutex> lk(self->pcm_mtx);
            self->pcm_rate = rate > 0 ? rate : 24000;
            const size_t cap = (size_t) self->pcm_rate * 3;
            if (self->pcm_queue.size() + (size_t) n > cap) {
                self->pcm_dropped += (uint64_t) n;
                return;
            }
            if (self->retry_delay_ms && self->ctx->audio_retry_start) {
                self->retry_at = self->pcm_total;
                self->release_at = std::chrono::steady_clock::now() + std::chrono::milliseconds(self->retry_delay_ms);
                fprintf(stderr, "[pipeline] hold=%d at=%llu\n", self->retry_delay_ms, (unsigned long long) self->retry_at);
            }
            self->pcm_queue.insert(self->pcm_queue.end(), samples, samples + n);
            self->pcm_total += (uint64_t) n;
        };
    }
    return session;
}

int32_t omni_ios_begin(omni_ios_session * s, const char * ref_audio) {
    if (!s || !s->ctx) {
        return -1;
    }
    if (s->begun) {
        return 0;
    }
    const std::string ref = ref_audio ? ref_audio : "";
    if (!omni_duplex_session_begin(s->ctx, ref, /*debug_dir=*/"./")) {
        return -1;
    }
    s->begun = true;
    return 0;
}

int32_t omni_ios_take_pcm(omni_ios_session * s, float * out, int32_t cap, int32_t * rate) {
    if (!s || !out || cap <= 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(s->pcm_mtx);
    if (rate) {
        *rate = s->pcm_rate;
    }
    // Delay delivery only. Never sleep on the synthesis thread or hold back the previous turn.
    size_t ready = s->pcm_queue.size();
    if (s->retry_delay_ms && std::chrono::steady_clock::now() < s->release_at) {
        const uint64_t consumed = s->pcm_total - ready;
        ready = consumed < s->retry_at ? (size_t) (s->retry_at - consumed) : 0;
    }
    const int32_t n = (int32_t) std::min<size_t>(ready, (size_t) cap);
    for (int32_t i = 0; i < n; ++i) {
        out[i] = s->pcm_queue.front();
        s->pcm_queue.pop_front();
    }
    return n;
}

int64_t omni_ios_pcm_stats(omni_ios_session * s, int64_t * queued, int64_t * dropped) {
    if (!s) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(s->pcm_mtx);
    if (queued)  { *queued  = (int64_t) s->pcm_queue.size(); }
    if (dropped) { *dropped = (int64_t) s->pcm_dropped; }
    return (int64_t) s->pcm_total;
}

int64_t omni_ios_push_pcm(omni_ios_session * s,
                          const float *      samples,
                          int32_t            n_samples,
                          int64_t            user_seq) {
    if (!s || !s->ctx || !s->begun) {
        return -1;
    }
    return omni_duplex_push_pcm(s->ctx, samples, (int) n_samples, user_seq);
}

int64_t omni_ios_push_frame(omni_ios_session * s,
                            const float *      samples,
                            int32_t            n_samples,
                            const char *       img_path,
                            int64_t            user_seq) {
    if (!s || !s->ctx || !s->begun || !samples || n_samples <= 0) {
        return -1;
    }
    OmniDuplexFrame frame;
    frame.user_seq = user_seq;
    frame.pcm      = std::make_shared<std::vector<float>>(samples, samples + n_samples);
    if (img_path && *img_path) {
        frame.img_fname = img_path;
    }
    return omni_duplex_push_frame(s->ctx, frame);
}

int32_t omni_ios_wait(omni_ios_session * s, omni_ios_result * out, int32_t timeout_ms) {
    if (!s || !s->ctx || !out) {
        return -1;
    }
    OmniDuplexFrameResult r;
    if (!omni_duplex_wait_next_frame(s->ctx, &r, (int) timeout_ms)) {
        return s->begun ? 0 : -1;
    }
    out->frame_id   = r.frame_id;
    out->user_seq   = r.user_seq;
    out->ok         = r.ok ? 1 : 0;
    out->is_speak   = r.is_speak ? 1 : 0;
    out->n_past     = r.n_past_after;
    out->ms_prefill = r.ms_prefill;
    out->ms_decode  = r.ms_decode;
    out->ms_total   = r.ms_total;
    std::snprintf(out->text, sizeof(out->text), "%s", r.text.c_str());
    return 1;
}

int32_t omni_ios_probe_dit(const char * modelc_path, int32_t iters) {
    if (!modelc_path || !*modelc_path) {
        return -1;
    }
    if (iters <= 0) {
        iters = 1;
    }
    t2w_dit_handle_t h = t2w_dit_load(modelc_path);
    if (!h) {
        fprintf(stderr, "[dit] load failed: %s\n", modelc_path);
        return -2;
    }
    t2w_dit_dims_t d;
    if (t2w_dit_get_dims(h, &d) != 0) {
        t2w_dit_free(h);
        return -3;
    }
    fprintf(stderr, "[dit] loaded depth=%d batch=%d chunk=%d cache=%d heads=%d head_dim=%d\n",
            d.depth, d.batch, d.chunk_size, d.max_cache_len, d.num_heads, d.head_dim);

    const int L = d.depth;
    const int D2 = 2 * d.head_dim;
    size_t n_att = (size_t) d.batch * d.num_heads * d.max_cache_len * D2;
    size_t n_cnn = (size_t) d.batch * 1024 * 2;
    size_t n_xt = (size_t) d.batch * 80 * d.chunk_size;
    size_t n_mask = (size_t) d.batch * d.chunk_size * (d.chunk_size + d.max_cache_len);

    std::vector<float> x(n_xt, 0.f), mu(n_xt, 0.f), cond(n_xt, 0.f);
    std::vector<float> spks((size_t) d.batch * 80, 0.f), tv((size_t) d.batch, 0.5f);
    std::vector<float> mask(n_mask, 0.f);
    std::vector<float> row_select((size_t) d.batch * d.chunk_size * 2, 0.f);
    for (int b = 0; b < d.batch; ++b) {
        row_select[(size_t) (b * d.chunk_size + d.chunk_size - 2) * 2 + 0] = 1.f;
        row_select[(size_t) (b * d.chunk_size + d.chunk_size - 1) * 2 + 1] = 1.f;
    }
    for (size_t i = 0; i < n_xt; ++i) {
        x[i]    = 0.01f * (float) ((int) (i % 17) - 8);
        mu[i]   = 0.01f * (float) ((int) (i % 13) - 6);
    }
    std::vector<float> att_in(n_att, 0.f), cnn_in(n_cnn, 0.f);
    std::vector<float> feat(n_xt, 0.f), att_out(n_att, 0.f), cnn_out(n_cnn, 0.f);
    std::vector<std::vector<float>> att_in_v(L, att_in), cnn_in_v(L, cnn_in);
    std::vector<std::vector<float>> att_out_v(L, att_out), cnn_out_v(L, cnn_out);
    std::vector<const float *> att_in_p(L), cnn_in_p(L);
    std::vector<float *> att_out_p(L), cnn_out_p(L);
    for (int i = 0; i < L; ++i) {
        att_in_p[i]  = att_in_v[i].data();
        cnn_in_p[i]  = cnn_in_v[i].data();
        att_out_p[i] = att_out_v[i].data();
        cnn_out_p[i] = cnn_out_v[i].data();
    }

    auto run = [&]() {
        return t2w_dit_predict_layered(h, x.data(), mu.data(), tv.data(), spks.data(), cond.data(),
                                       mask.data(), row_select.data(), att_in_p.data(), att_out_p.data(),
                                       cnn_in_p.data(), cnn_out_p.data(), feat.data(), L, 0);
    };

    int rc = run();
    fprintf(stderr, "[dit] warmup rc=%d\n", rc);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        rc = run();
        if (rc != 0) {
            fprintf(stderr, "[dit] predict failed rc=%d at iter %d\n", rc, i);
            break;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / (double) iters;
    fprintf(stderr, "[dit] %d iters, mean %.2f ms/forward\n", iters, ms);
    fflush(stderr);
    t2w_dit_free(h);
    return 0;
}

int32_t omni_ios_probe_encoder(const char * modelc_path) {
    if (!modelc_path || !*modelc_path) {
        return -1;
    }
    auto report = [](const char * tag) {
#if defined(__APPLE__) && TARGET_OS_IPHONE
        struct task_vm_info info;
        mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
        double fp = 0;
        if (task_info(mach_task_self_, TASK_VM_INFO, (task_info_t) &info, &cnt) == KERN_SUCCESS) {
            fp = (double) info.phys_footprint / 1048576.0;
        }
        fprintf(stderr, "[probe] %s: footprint=%.0fMiB available=%.0fMiB\n",
                tag, fp, (double) os_proc_available_memory() / 1048576.0);
        fflush(stderr);
#else
        (void) tag;
#endif
    };

    report("start");
    const void * model = clip_coreml_loadModel_units(modelc_path, 0);
    report("after load");
    if (!model) {
        fprintf(stderr, "[probe] load failed\n");
        return 1;
    }
    const int capacity = clip_coreml_patch_capacity(model);
    const int tokens   = clip_coreml_output_tokens(model);
    const int dim      = clip_coreml_embed_dim(model);
    const int pos_dim  = clip_coreml_pos_dim(model);
    fprintf(stderr, "[probe] %d patches -> %d tokens, %d dim, pos %d\n", capacity, tokens, dim, pos_dim);
    fflush(stderr);

    const int side = (int) std::lround(std::sqrt((double) capacity));
    std::vector<float> pos((size_t) capacity * pos_dim, 0.0f);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const int id = (int) (70.0 * y / side) * 70 + (int) (70.0 * x / side);
            for (int d = 0; d < pos_dim; ++d) {
                pos[((size_t) (y * side + x)) * pos_dim + d] = (float) (id % 97) / 97.0f;
            }
        }
    }
    std::vector<float> pixels((size_t) 3 * 14 * 14 * capacity, 0.25f);
    std::vector<float> out((size_t) tokens * dim, 0.0f);
    const int rc = clip_coreml_encode(model, pixels.data(), 14 * side, 14 * side,
                                      pos.data(), out.data());
    report("after encode");
    fprintf(stderr, "[probe] encode rc=%d out[0..2]=%.6f %.6f %.6f\n",
            rc, out[0], out[1], out[2]);
    fflush(stderr);
    clip_coreml_closeModel(model);
    return rc == 0 ? 0 : 2;
}

int32_t omni_ios_probe_read_bw(const char * path, int32_t threads, int32_t budget_mb) {
    if (!path || !*path || threads <= 0 || budget_mb <= 0) {
        return -1;
    }
    constexpr size_t kMiB = 1024 * 1024;
    const int flags = O_RDONLY;
    const int fd0 = ::open(path, flags);
    if (fd0 < 0) {
        fprintf(stderr, "[rw] open failed: %s\n", path);
        return -2;
    }
    const off_t size = ::lseek(fd0, 0, SEEK_END);
    ::close(fd0);
    if (size <= 0) {
        return -3;
    }

    const size_t budget = (size_t) budget_mb * kMiB;
    const size_t block = 1008 * 1024;

    auto now = [] { return std::chrono::steady_clock::now(); };
    auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };

    auto read_span = [](int fd, off_t off, size_t n) -> size_t {
        std::vector<uint8_t> buf(n);
        size_t done = 0;
        while (done < n) {
            const ssize_t r = ::pread(fd, buf.data() + done, n - done, off + (off_t) done);
            if (r <= 0) break;
            done += (size_t) r;
        }
        return done;
    };

    auto run = [&](bool sequential) -> double {
        const size_t per_thread_blocks = std::max<size_t>(1, budget / block / (size_t) threads);
        std::vector<std::thread> th;
        std::atomic<size_t> got{0};
        const auto t0 = now();
        static std::atomic<uint64_t> run_seq{0};
        const uint64_t my_seq = run_seq.fetch_add(1, std::memory_order_relaxed);
        const off_t win_len = (off_t) (1280 * 1024 * 1024);
        const off_t win_start = (off_t) (my_seq * (uint64_t) win_len) % std::max<off_t>(1, size - win_len);
        const off_t window = win_len;
        for (int t = 0; t < threads; ++t) {
            th.emplace_back([&, t] {
                const int fd = ::open(path, flags);
                ::fcntl(fd, F_NOCACHE, 1);
                if (fd < 0) return;
                size_t local = 0;
                for (size_t i = 0; i < per_thread_blocks; ++i) {
                    off_t off;
                    if (sequential) {
                        const off_t span = window / (off_t) threads;
                        off = win_start + (off_t) t * span + (off_t) (i * block);
                    } else {
                        uint64_t h = (uint64_t) (t * 1315423911u) ^ (uint64_t) (i * 2654435761u) ^ (my_seq * 0x9E3779B97F4A7C15ull);
                        h ^= h >> 33;
                        off = win_start + (off_t) (h % (uint64_t) std::max<off_t>(1, window - (off_t) block));
                        off -= off % 4096;
                    }
                    if (off < 0) off = 0;
                    if (off + (off_t) block > size) off = size - (off_t) block;
                    local += read_span(fd, off, block);
                }
                got.fetch_add(local, std::memory_order_relaxed);
                ::close(fd);
            });
        }
        for (auto & x : th) x.join();
        const double dt = secs(t0, now());
        return dt > 0 ? (double) got.load() / dt / 1e9 : 0.0;
    };

    const double seq = run(true);
    const double rnd = run(false);
    fprintf(stderr, "[rw] threads=%d seq=%.2fGB/s random=%.2fGB/s (block=%zuKiB budget=%dMiB)\n",
            (int) threads, seq, rnd, block / 1024, (int) budget_mb);
    fflush(stderr);
    return (int32_t) std::lround(rnd * 100);
}

namespace {

//
bool decode_wav_native(const char * path, std::vector<float> & pcm) {
    FILE * f = std::fopen(path, "rb");
    if (!f) {
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 44) {
        std::fclose(f);
        return false;
    }
    std::vector<uint8_t> b((size_t) sz);
    const size_t got = std::fread(b.data(), 1, b.size(), f);
    std::fclose(f);
    if (got != b.size()) {
        return false;
    }
    auto rd32 = [&](size_t o) { return (uint32_t) b[o] | ((uint32_t) b[o + 1] << 8) | ((uint32_t) b[o + 2] << 16) | ((uint32_t) b[o + 3] << 24); };
    auto rd16 = [&](size_t o) { return (uint16_t) ((uint16_t) b[o] | ((uint16_t) b[o + 1] << 8)); };
    if (std::memcmp(b.data(), "RIFF", 4) != 0 || std::memcmp(b.data() + 8, "WAVE", 4) != 0) {
        return false;
    }
    uint16_t fmt = 0, ch = 0, bits = 0;
    uint32_t rate = 0;
    size_t data_off = 0, data_len = 0;
    size_t p = 12;
    while (p + 8 <= b.size()) {
        const uint32_t clen = rd32(p + 4);
        const size_t body = p + 8;
        if (std::memcmp(b.data() + p, "fmt ", 4) == 0 && body + 16 <= b.size()) {
            fmt  = rd16(body);
            ch   = rd16(body + 2);
            rate = rd32(body + 4);
            bits = rd16(body + 14);
        } else if (std::memcmp(b.data() + p, "data", 4) == 0) {
            data_off = body;
            data_len = std::min<size_t>(clen, b.size() - body);
        }
        p = body + clen + (clen & 1);
    }
    if (data_len == 0 || ch == 0 || bits == 0) {
        return false;
    }
    const size_t bytes_per_smp = (size_t) bits / 8;
    const size_t n_smp = data_len / (bytes_per_smp * (size_t) ch);
    pcm.clear();
    pcm.reserve(n_smp);
    for (size_t i = 0; i < n_smp; ++i) {
        const size_t o = data_off + i * bytes_per_smp * (size_t) ch;
        float v = 0.0f;
        if (fmt == 3 && bits == 32) {
            float tmp;
            std::memcpy(&tmp, b.data() + o, 4);
            v = tmp;
        } else if (bits == 16) {
            v = (float) (int16_t) rd16(o) / 32768.0f;
        } else if (bits == 24) {
            int32_t s = (int32_t) b[o] | ((int32_t) b[o + 1] << 8) | ((int32_t) b[o + 2] << 16);
            if (s & 0x800000) s |= ~0xFFFFFF;
            v = (float) s / 8388608.0f;
        } else if (bits == 32) {
            v = (float) (int32_t) rd32(o) / 2147483648.0f;
        }
        pcm.push_back(v);
    }
    if (rate != 0 && rate != 16000 && !pcm.empty()) {
        const double step = (double) rate / 16000.0;
        const size_t out_n = (size_t) ((double) pcm.size() / step);
        std::vector<float> rs(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            const double x = (double) i * step;
            const size_t i0 = (size_t) x;
            const float frac = (float) (x - (double) i0);
            const float a = pcm[std::min(i0, pcm.size() - 1)];
            const float bb = pcm[std::min(i0 + 1, pcm.size() - 1)];
            rs[i] = a + (bb - a) * frac;
        }
        pcm.swap(rs);
    }
    return !pcm.empty();
}

}   // namespace

int32_t omni_ios_decode_wav(const char * path, float * out, int32_t cap) {
    if (!path || !out || cap <= 0) {
        return -1;
    }
    std::vector<float> pcm;
    const bool ok_mini = omni_decode_audio_file_to_pcm(path, pcm);
    fprintf(stderr, "[wav] mini=%d n=%zu path=%s\n", (int) ok_mini, pcm.size(), path);
    fflush(stderr);
    if (!ok_mini || pcm.empty()) {
        pcm.clear();
        const bool ok_native = decode_wav_native(path, pcm);
        fprintf(stderr, "[wav] native=%d n=%zu\n", (int) ok_native, pcm.size());
        fflush(stderr);
        if (!ok_native) {
            return -1;
        }
    }
    const int32_t n = (int32_t) std::min<size_t>(pcm.size(), (size_t) cap);
    std::memcpy(out, pcm.data(), (size_t) n * sizeof(float));
    return n;
}

void omni_ios_end(omni_ios_session * s) {    if (!s || !s->ctx || !s->begun) {
        return;
    }
    omni_duplex_session_end(s->ctx);
    s->begun = false;
}

void omni_ios_destroy(omni_ios_session * s) {
    if (!s) {
        return;
    }
    if (s->ctx) {
        omni_free(s->ctx);
        s->ctx = nullptr;
    }
    delete s;
}
