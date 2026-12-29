#pragma once

#include "mtmd.h"

#include <algorithm>
#include <vector>

// Map an overview coordinate to the detail grid: round(linspace(0, size-1, n)),
// with ties to even. Keep the rounding independent of the process FP mode.
static inline uint32_t canvas_scale(uint32_t i, uint32_t n, uint32_t size) {
    if (n <= 1 || size <= 1) {
        return 0;
    }
    const uint64_t num = uint64_t(i) * (size - 1);
    const uint32_t den = n - 1;
    const uint32_t q = num / den;
    const uint64_t rem = 2 * (num % den);
    return q + (rem > den || (rem == den && (q & 1)));
}

// The physical sequence includes the marker rows, but the next text position
// depends only on the extent of the canvas, not on the number of crops.
struct minicpmv_canvas {
    struct point {
        int x, y;
        llama_token marker; // LLAMA_TOKEN_NULL for a projected image row
    };

    std::vector<point> points;
    int width = 0;
    int height = 0;

    void overview(int nx, int ny, llama_token start, llama_token end) {
        points.push_back({-1, -1, start});
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                points.push_back({int(canvas_scale(x, nx, width)), int(canvas_scale(y, ny, height)), LLAMA_TOKEN_NULL});
            }
        }
        points.push_back({width, height, end});
    }

    void slice(int col, int row, int nx, int ny, llama_token start, llama_token end, llama_token newline) {
        const int x0 = col * nx;
        const int y0 = row * ny;
        if (col == 0 && row > 0) {
            points.push_back({width, y0 - 1, newline});
        }
        points.push_back({x0, y0, start});
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                points.push_back({x0 + x, y0 + y, LLAMA_TOKEN_NULL});
            }
        }
        points.push_back({x0 + nx - 1, y0 + ny - 1, end});
    }

    llama_pos span() const {
        return std::max(width, height) + 1;
    }

    mtmd_decoder_pos position(llama_pos origin, size_t i) const {
        GGML_ASSERT(!points.empty() && i < points.size());
        const auto & p = points[i];
        // ZYXT sends z, y, x to RoPE. Only the KV cache uses t: distribute
        // the rows monotonically over the span, including its last position.
        mtmd_decoder_pos pos;
        pos.t = origin + i * span() / points.size();
        pos.x = std::max(0, origin + p.x);
        pos.y = std::max(0, origin + p.y);
        pos.z = origin;
        return pos;
    }
};
