#pragma once

#include <stdint.h>

// Shared layout for the host-generated bit extraction maps and the AIV kernel.
// Each lane reads one masked byte and multiplies it by a signed power of two.
namespace cann_kquant {
constexpr uint32_t tile = 8 * 256;
struct field {
    uint32_t offsets[tile];  // byte offsets after widening the input to int16
    uint16_t masks[tile];
    uint16_t factors[tile];  // binary16
};
struct plan {
    field bits[5];
    uint32_t d[tile];        // byte offsets in the original GGUF blocks
    uint32_t dmin[tile];
};
static_assert(sizeof(plan) == 48 * tile, "unexpected K-quant plan layout");
} // namespace cann_kquant

extern "C" void ggml_cann_unpack_k(void * stream, void * map, void * weights, void * ids, void * output,
                                   uint32_t block_bytes, uint32_t tiles, uint32_t slots, uint32_t experts,
                                   uint64_t expert_stride, uint32_t vector_cores);
