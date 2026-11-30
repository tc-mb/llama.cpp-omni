#include "omni_trt.h"

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#define TRT_CUDA_CHECK(call)                                                   \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "[TRT] CUDA error at %s:%d: %s (%s)\n",       \
                         __FILE__, __LINE__, cudaGetErrorString(err_), #call); \
            return false;                                                      \
        }                                                                      \
    } while (0)

#define TRT_CUDA_CHECK_WARN(call)                                              \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess)                                               \
            std::fprintf(stderr, "[TRT] CUDA error at %s:%d: %s (%s)\n",       \
                         __FILE__, __LINE__, cudaGetErrorString(err_), #call); \
    } while (0)

#define TRT_CHECK(call, msg)                                                   \
    do {                                                                       \
        if (!(call)) {                                                         \
            std::fprintf(stderr, "[TRT] %s failed at %s:%d\n",                 \
                         msg, __FILE__, __LINE__);                             \
            return false;                                                      \
        }                                                                      \
    } while (0)

namespace omni {
namespace vision {

namespace {

class TrtLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char * msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::fprintf(stderr, "[TRT] %s\n", msg);
        }
    }
};

TrtLogger g_logger;

// Number of patches a profile dimension covers for the packed input layout.
int patches_from_width(int64_t width, int patch_size) {
    if (patch_size <= 0 || width <= 0) {
        return 0;
    }
    return static_cast<int>(width / patch_size);
}

} // namespace

OmniTrt::OmniTrt() = default;

OmniTrt::DeviceGuard::DeviceGuard(int device) : device_(device) {
    cudaGetDevice(&previous_);
    if (device_ >= 0 && device_ != previous_) {
        cudaSetDevice(device_);
    }
}

OmniTrt::DeviceGuard::~DeviceGuard() {
    if (device_ >= 0 && device_ != previous_) {
        cudaSetDevice(previous_);
    }
}

OmniTrt::~OmniTrt() {
    DeviceGuard guard(device_);
    if (stream_) TRT_CUDA_CHECK_WARN(cudaStreamDestroy(stream_));
    if (d_img_)  TRT_CUDA_CHECK_WARN(cudaFree(d_img_));
    if (d_pid_)  TRT_CUDA_CHECK_WARN(cudaFree(d_pid_));
    if (d_pe_)   TRT_CUDA_CHECK_WARN(cudaFree(d_pe_));
    if (d_feat_) TRT_CUDA_CHECK_WARN(cudaFree(d_feat_));
    delete ctx_;
    delete engine_;
    delete runtime_;
}

bool OmniTrt::init(const char * engine_path) {
    if (!engine_path || !engine_path[0]) {
        std::fprintf(stderr, "[TRT] empty engine path\n");
        return false;
    }
    engine_path_ = engine_path;

    // Bind the engine to the caller's current device; Triton/TensorRT resolve the
    // device at deserialization time and keep it for the lifetime of the engine.
    TRT_CUDA_CHECK(cudaGetDevice(&device_));

    std::ifstream f(engine_path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[TRT] cannot open engine: %s\n", engine_path);
        return false;
    }
    f.seekg(0, std::ios::end);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<char> plan(sz);
    f.read(plan.data(), static_cast<std::streamsize>(sz));
    if (!f) {
        std::fprintf(stderr, "[TRT] failed to read engine: %s\n", engine_path);
        return false;
    }
    std::fprintf(stderr, "[TRT] loaded engine: %s (%.1f MB)\n", engine_path, sz / 1e6);

    runtime_ = nvinfer1::createInferRuntime(g_logger);
    TRT_CHECK(runtime_, "createInferRuntime");

    engine_ = runtime_->deserializeCudaEngine(plan.data(), sz);
    TRT_CHECK(engine_, "deserializeCudaEngine");

    // The packed layout fixes the patch height; the patch count is dynamic.
    const nvinfer1::Dims img_opt = engine_->getProfileShape(
        "pixel_values", 0, nvinfer1::OptProfileSelector::kOPT);
    const nvinfer1::Dims img_min = engine_->getProfileShape(
        "pixel_values", 0, nvinfer1::OptProfileSelector::kMIN);
    const nvinfer1::Dims img_max = engine_->getProfileShape(
        "pixel_values", 0, nvinfer1::OptProfileSelector::kMAX);
    const nvinfer1::Dims pe_opt = engine_->getProfileShape(
        "pos_embed_2d", 0, nvinfer1::OptProfileSelector::kOPT);

    if (img_opt.nbDims != 4 || pe_opt.nbDims != 3 || img_opt.d[2] <= 0 || pe_opt.d[2] <= 0) {
        std::fprintf(stderr, "[TRT] unexpected engine I/O shapes (expect dynamic patch count)\n");
        return false;
    }

    patch_size_ = static_cast<int>(img_opt.d[2]);
    out_dim_    = static_cast<int>(pe_opt.d[2]);
    min_patches_ = patches_from_width(img_min.d[3], patch_size_);
    max_patches_ = patches_from_width(img_max.d[3], patch_size_);

    const nvinfer1::Dims out_dims = engine_->getTensorShape("f");
    if (out_dims.nbDims != 3 || out_dims.d[1] <= 0 || out_dims.d[2] <= 0) {
        std::fprintf(stderr, "[TRT] engine output 'f' must have a static [1, n_query, out_dim] shape\n");
        return false;
    }
    n_out_tokens_ = static_cast<int>(out_dims.d[1]);
    if (static_cast<int>(out_dims.d[2]) != out_dim_) {
        std::fprintf(stderr, "[TRT] output dim %d does not match pos_embed dim %d\n",
                     static_cast<int>(out_dims.d[2]), out_dim_);
        return false;
    }

    ctx_ = engine_->createExecutionContext();
    TRT_CHECK(ctx_, "createExecutionContext");

    TRT_CUDA_CHECK(cudaStreamCreate(&stream_));

    ready_ = true;
    std::fprintf(stderr,
                 "[TRT] vision ready: patch=%d, patches=[%d, %d], out=%dx%d\n",
                 patch_size_, min_patches_, max_patches_, n_out_tokens_, out_dim_);
    return true;
}

bool OmniTrt::reserve(size_t img_bytes, size_t pid_bytes, size_t pe_bytes) {
    if (img_bytes > img_cap_) {
        if (d_img_) TRT_CUDA_CHECK_WARN(cudaFree(d_img_));
        TRT_CUDA_CHECK(cudaMalloc(&d_img_, img_bytes));
        img_cap_ = img_bytes;
    }
    if (pid_bytes > pid_cap_) {
        if (d_pid_) TRT_CUDA_CHECK_WARN(cudaFree(d_pid_));
        TRT_CUDA_CHECK(cudaMalloc(&d_pid_, pid_bytes));
        pid_cap_ = pid_bytes;
    }
    if (pe_bytes > pe_cap_) {
        if (d_pe_) TRT_CUDA_CHECK_WARN(cudaFree(d_pe_));
        TRT_CUDA_CHECK(cudaMalloc(&d_pe_, pe_bytes));
        pe_cap_ = pe_bytes;
    }
    const size_t feat_bytes =
        static_cast<size_t>(n_out_tokens_) * static_cast<size_t>(out_dim_) * sizeof(float);
    if (feat_bytes > feat_cap_) {
        if (d_feat_) TRT_CUDA_CHECK_WARN(cudaFree(d_feat_));
        TRT_CUDA_CHECK(cudaMalloc(&d_feat_, feat_bytes));
        feat_cap_ = feat_bytes;
    }
    return true;
}

bool OmniTrt::run(int n_pos,
                  const float   * pixel_values,
                  const int32_t * position_ids,
                  const float   * pos_embed_2d,
                  float         * features_out) {
    if (!ready_) {
        return false;
    }
    DeviceGuard guard(device_);
    if (n_pos < min_patches_ || n_pos > max_patches_) {
        std::fprintf(stderr,
                     "[TRT] %s: n_pos=%d outside engine profile [%d, %d]\n",
                     __func__, n_pos, min_patches_, max_patches_);
        return false;
    }
    if (!pixel_values || !position_ids || !pos_embed_2d || !features_out) {
        std::fprintf(stderr, "[TRT] %s: null buffer\n", __func__);
        return false;
    }

    // pixel_values: [1, 3, patch, patch * n_pos] with patches packed horizontally.
    nvinfer1::Dims img_dims{};
    img_dims.nbDims = 4;
    img_dims.d[0] = 1;
    img_dims.d[1] = 3;
    img_dims.d[2] = patch_size_;
    img_dims.d[3] = static_cast<int64_t>(patch_size_) * n_pos;
    TRT_CHECK(ctx_->setInputShape("pixel_values", img_dims), "setInputShape pixel_values");

    nvinfer1::Dims pid_dims{};
    pid_dims.nbDims = 2;
    pid_dims.d[0] = 1;
    pid_dims.d[1] = n_pos;
    TRT_CHECK(ctx_->setInputShape("position_ids", pid_dims), "setInputShape position_ids");

    nvinfer1::Dims pe_dims{};
    pe_dims.nbDims = 3;
    pe_dims.d[0] = 1;
    pe_dims.d[1] = n_pos;
    pe_dims.d[2] = out_dim_;
    TRT_CHECK(ctx_->setInputShape("pos_embed_2d", pe_dims), "setInputShape pos_embed_2d");

    const size_t img_bytes = static_cast<size_t>(3) * patch_size_ * patch_size_ * n_pos * sizeof(float);
    const size_t pid_bytes = static_cast<size_t>(n_pos) * sizeof(int32_t);
    const size_t pe_bytes  = static_cast<size_t>(n_pos) * out_dim_ * sizeof(float);

    if (!reserve(img_bytes, pid_bytes, pe_bytes)) {
        return false;
    }

    TRT_CUDA_CHECK(cudaMemcpyAsync(d_img_, pixel_values, img_bytes,
                                   cudaMemcpyHostToDevice, stream_));
    TRT_CUDA_CHECK(cudaMemcpyAsync(d_pid_, position_ids, pid_bytes,
                                   cudaMemcpyHostToDevice, stream_));
    TRT_CUDA_CHECK(cudaMemcpyAsync(d_pe_, pos_embed_2d, pe_bytes,
                                   cudaMemcpyHostToDevice, stream_));

    TRT_CHECK(ctx_->setTensorAddress("pixel_values", d_img_), "setTensorAddress pixel_values");
    TRT_CHECK(ctx_->setTensorAddress("position_ids", d_pid_), "setTensorAddress position_ids");
    TRT_CHECK(ctx_->setTensorAddress("pos_embed_2d", d_pe_), "setTensorAddress pos_embed_2d");
    TRT_CHECK(ctx_->setTensorAddress("f", d_feat_), "setTensorAddress f");

    TRT_CHECK(ctx_->enqueueV3(stream_), "enqueueV3");
    TRT_CUDA_CHECK(cudaStreamSynchronize(stream_));

    const size_t feat_bytes =
        static_cast<size_t>(n_out_tokens_) * static_cast<size_t>(out_dim_) * sizeof(float);
    TRT_CUDA_CHECK(cudaMemcpy(features_out, d_feat_, feat_bytes, cudaMemcpyDeviceToHost));

    return true;
}

} // namespace vision
} // namespace omni
