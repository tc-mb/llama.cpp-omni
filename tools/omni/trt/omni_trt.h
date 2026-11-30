#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace nvinfer1 {
class IRuntime;
class ICudaEngine;
class IExecutionContext;
}
typedef struct CUstream_st * cudaStream_t;

namespace omni {
namespace vision {

// Thin TensorRT wrapper around the exported ViT + Resampler engine.
//
// The engine is exported with a dynamically sized patch count N (see
// tools/omni/convert/trt/convert_vpm_trt.py):
//
//   pixel_values  [1, 3, patch, patch*N]   patches packed horizontally
//   position_ids  [1, N]                   int32, bucketized 2D positions
//   pos_embed_2d  [1, N, out_dim]          2D sincos position embedding
//   f (output)    [1, n_query, out_dim]    resampler output, shape is fixed
//
// N must fall inside the optimization profile baked into the engine; init()
// reports the supported range via min_patches()/max_patches().
class OmniTrt {
public:
    OmniTrt();
    ~OmniTrt();

    bool init(const char * engine_path);
    bool ready() const { return ready_; }

    // Shapes fixed at build time, reported for validation against the GGUF model.
    int patch_size()    const { return patch_size_; }
    int min_patches()   const { return min_patches_; }
    int max_patches()   const { return max_patches_; }
    int n_out_tokens()  const { return n_out_tokens_; }
    int out_dim()       const { return out_dim_; }

    // n_pos: number of image patches (pos_w * pos_h) for this image.
    bool run(int n_pos,
             const float   * pixel_values,
             const int32_t * position_ids,
             const float   * pos_embed_2d,
             float         * features_out);

private:
    bool reserve(size_t img_bytes, size_t pid_bytes, size_t pe_bytes);

    // The engine and its device buffers live on the device that was current at
    // init(). The host app (llama) switches the current device afterwards, so every
    // allocation/launch has to switch back or TRT faults with an illegal access.
    class DeviceGuard {
    public:
        explicit DeviceGuard(int device);
        ~DeviceGuard();
        DeviceGuard(const DeviceGuard &) = delete;
        DeviceGuard & operator=(const DeviceGuard &) = delete;
    private:
        int device_   = -1;
        int previous_ = -1;
    };

    int device_ = -1;

    bool ready_ = false;
    std::string engine_path_;

    nvinfer1::IRuntime          * runtime_ = nullptr;
    nvinfer1::ICudaEngine       * engine_  = nullptr;
    nvinfer1::IExecutionContext * ctx_     = nullptr;
    cudaStream_t                  stream_  = nullptr;

    int patch_size_  = 0;
    int min_patches_ = 0;
    int max_patches_ = 0;
    int n_out_tokens_ = 0;
    int out_dim_     = 0;

    void * d_img_  = nullptr;
    void * d_pid_  = nullptr;
    void * d_pe_   = nullptr;
    void * d_feat_ = nullptr;

    size_t img_cap_  = 0;
    size_t pid_cap_  = 0;
    size_t pe_cap_   = 0;
    size_t feat_cap_ = 0;
};

} // namespace vision
} // namespace omni
