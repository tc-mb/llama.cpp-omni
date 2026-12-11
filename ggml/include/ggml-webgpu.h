#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_WEBGPU_NAME "WebGPU"

// Needed for examples in ggml
GGML_BACKEND_API ggml_backend_t ggml_backend_webgpu_init(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_webgpu_reg(void);

// 0 while the device is alive; otherwise the wgpu::DeviceLostReason that fired
// (1 = unknown, 2 = destroyed explicitly). Also reachable through
// ggml_backend_reg_get_proc_address() under the same name, for callers that hold
// a generic registry instead of this header.
GGML_BACKEND_API int ggml_backend_webgpu_device_lost_reason(void);

#ifdef  __cplusplus
}
#endif
