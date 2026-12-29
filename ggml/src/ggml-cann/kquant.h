#pragma once

#include <stdint.h>

// Shared layout for the host-generated bit extraction maps and the unpack kernel.
// Each lane reads one masked byte and multiplies it by a signed power of two.
namespace cann_kquant {
constexpr uint32_t tile = 8 * 256;
// Brcb fills one 32-byte block per coefficient. Every supported scale
// spans a multiple of eight consecutive values (16 in Q3/Q6, 32 in Q4).
constexpr uint32_t block_floats = 32 / sizeof(float);
constexpr uint32_t blocks = tile / block_floats;
template <uint32_t n>
struct field {
    uint32_t offsets[n];  // byte offsets after widening the input to int16
    uint16_t masks[n];
    uint16_t factors[n];  // binary16
};
struct coefficients {
    field<blocks> low, high;
    uint32_t d[blocks];  // byte offsets in the original GGUF blocks
};
struct plan {
    field<tile> q_low, q_high;
    coefficients scale, minimum;
};
static_assert(sizeof(plan) == 16 * tile + 40 * blocks, "unexpected K-quant plan layout");
static_assert(blocks % 8 == 0 && blocks / 8 <= 255, "invalid Brcb repeat count");
} // namespace cann_kquant

extern "C" void ggml_cann_unpack_k(void * stream, void * map, void * weights, void * ids, void * output,
                                   uint32_t block_bytes, uint32_t tiles, uint32_t slots, uint32_t experts,
                                   uint64_t expert_stride, uint32_t cores);

#ifdef ASCEND_950PR
namespace cann_kquant::few_row {
constexpr uint32_t experts    = 256;
constexpr uint32_t top_k      = 8;
constexpr uint32_t max_tokens = 128;
constexpr uint32_t entries    = top_k * max_tokens;
constexpr uint32_t rows       = 8; // activations per group
constexpr uint32_t batch      = 8; // groups per BatchMatMul

// Each nonempty bucket has at most rows-1 padding entries, including the invalid bucket.
constexpr uint32_t capacity(uint32_t n) {
    const uint32_t limit = (n + (rows - 1) * (experts + 1)) / rows;
    return ((limit < n ? limit : n) + batch - 1) / batch * batch;
}
static_assert(capacity(32 * top_k) == 256 && capacity(64 * top_k) == 288 && capacity(entries) == 352);

// Offsets in int32_t elements. The first 32-byte block holds the live
// group count. All following arrays start on a DMA block boundary.
constexpr uint32_t ids     = 8;
constexpr uint32_t restore = ids + capacity(entries);
constexpr uint32_t gather  = restore + entries;
constexpr uint32_t words   = gather + capacity(entries) * rows;
static_assert(top_k == batch && top_k * sizeof(int32_t) == 32);
} // namespace cann_kquant::few_row

extern "C" void ggml_cann_unpack_selected_k(void * stream, void * map, void * weights, void * ids, void * output,
                                            uint32_t bytes, uint32_t tiles, uint64_t stride, uint32_t cores);
extern "C" void ggml_cann_route_k(void * stream, void * ids, void * plan, uint32_t tokens,
                                  uint32_t row_bytes, bool down);
extern "C" void ggml_cann_unpack_grouped_k(void * stream, void * map, void * weights, void * plan, void * output,
                                           uint32_t block_bytes, uint32_t tiles, uint32_t first,
                                           uint64_t expert_stride, uint32_t cores);
extern "C" void ggml_cann_gemv_k(void * stream, void * weights, void * x, void * ids, void * y,
                                 uint32_t block_bytes, uint32_t k, uint32_t m, uint32_t slots,
                                 uint32_t x_slots, uint32_t experts, uint64_t expert_stride,
                                 uint32_t available_cores);
#endif
