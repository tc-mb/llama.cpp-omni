#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <stddef.h>
#include <stdint.h>

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// split tensor buffer that splits matrices by rows across multiple devices
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_split_buffer_type(int main_device, const float * tensor_split);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

// OMNI EXTENSION: VPM/o5/o45 device preprocessing helpers (CUDA backend only).
// All functions run on the backend's current stream and operate on device pointers.
GGML_BACKEND_API void ggml_backend_cuda_vision_upload(
        ggml_backend_t backend, void * dst_dev, const void * src_host, size_t nbytes);
GGML_BACKEND_API void ggml_backend_cuda_vision_copy_device(
        ggml_backend_t backend, void * dst_dev, const void * src_dev, size_t nbytes);
GGML_BACKEND_API void ggml_backend_cuda_vision_download(
        ggml_backend_t backend, void * dst_host, const void * src_dev, size_t nbytes);
// Pillow-compatible fixed-point separable bicubic resize.
// src is interleaved HWC u8 [in_h, in_w, 3]; tmp is planar u8 [3, in_h, out_w];
// dst is planar u8 [3, out_h, out_w]. scratch_dev must have scratch_bytes.
GGML_BACKEND_API void ggml_backend_cuda_vision_resize_pil(
        ggml_backend_t backend,
        const uint8_t * src_dev, int in_w, int in_h,
        uint8_t * tmp_dev, uint8_t * dst_dev, int out_w, int out_h,
        const int32_t * bounds_h_host, const int32_t * kk_h_host, int ksize_h,
        const int32_t * bounds_v_host, const int32_t * kk_v_host, int ksize_v,
        void * scratch_dev, size_t scratch_bytes);
// Crop + normalize (256-entry LUT, layout lut[c*256 + u]) + patch-pack into
// packed F32 layout [C][14][total_tokens*14].
GGML_BACKEND_API void ggml_backend_cuda_vision_pack_chunk(
        ggml_backend_t backend,
        const uint8_t * img_dev, int img_w, int img_h,
        int crop_x, int crop_y, int chunk_w, int chunk_h,
        const float * lut_dev,
        float * packed_dev,
        int total_tokens, int patch_offset, int patch_x, int patch_y);

#ifdef  __cplusplus
}
#endif
