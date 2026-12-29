// Verifies `clip_coreml` against a reference produced by the exporter.
//
// The pieces under test are the ones that only exist on the C++ side: the patch strip
// packing and the CoreML call itself. Everything the model does internally is already
// covered by comparing the exported model against `transformers`.
//
//   coreml_test <model.mlpackage> <reference.bin> <nx> <ny>
//
// The reference file holds the expected output as raw float32 (n_tokens * embed_dim),
// written by `export_v47_ane.py --dump-reference`.

#include "clip_coreml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <model> <reference.bin> <nx> <ny>\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * ref_path   = argv[2];
    const int nx = atoi(argv[3]);
    const int ny = atoi(argv[4]);

    const void * model = clip_coreml_loadModel(model_path);
    if (model == nullptr) {
        fprintf(stderr, "FAIL load\n");
        return 1;
    }
    printf("patches=%d tokens=%d\n", clip_coreml_patch_capacity(model), clip_coreml_output_tokens(model));

    // A deterministic image in [-1, 1], interleaved RGB — the same contract the caller
    // uses. Any layout mistake in `pack_strip` shows up as a large diff, because the
    // model is sensitive to token order.
    std::vector<float> img((size_t) nx * ny * 3);
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            for (int c = 0; c < 3; ++c) {
                const size_t i = ((size_t) y * nx + x) * 3 + c;
                img[i] = sinf(0.017f * (float) (x * 3 + c * 7)) * cosf(0.013f * (float) (y * 5 + c));
            }
        }
    }

    const int n_tokens  = clip_coreml_output_tokens(model);
    std::vector<float> out((size_t) n_tokens * 2048, 0.0f);

    const int capacity = clip_coreml_patch_capacity(model);
    const int pos_dim  = clip_coreml_pos_dim(model);
    std::vector<float> pos((size_t) capacity * (size_t) pos_dim, 0.0f);

    if (clip_coreml_encode(model, img.data(), nx, ny, pos.data(), out.data()) != 0) {
        fprintf(stderr, "FAIL encode\n");
        clip_coreml_closeModel(model);
        return 1;
    }
    clip_coreml_closeModel(model);

    FILE * f = fopen(ref_path, "rb");
    if (f == nullptr) {
        fprintf(stderr, "note: no reference at %s, wrote the actual to /tmp/ane_actual.bin\n", ref_path);
        FILE * w = fopen("/tmp/ane_actual.bin", "wb");
        fwrite(out.data(), sizeof(float), out.size(), w);
        fclose(w);
        return 0;
    }
    std::vector<float> ref(out.size());
    const size_t got = fread(ref.data(), sizeof(float), ref.size(), f);
    fclose(f);
    if (got != ref.size()) {
        fprintf(stderr, "FAIL reference is %zu floats, expected %zu\n", got, ref.size());
        return 1;
    }

    float max_diff = 0.0f;
    float max_ref  = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_diff = std::max(max_diff, fabsf(ref[i] - out[i]));
        max_ref  = std::max(max_ref, fabsf(ref[i]));
    }
    printf("max|diff| %.6f  rel %.6f\n", max_diff, max_diff / (max_ref + 1e-9f));
    printf("ref[0..2]  %.6f %.6f %.6f\n", ref[0], ref[1], ref[2]);
    printf("got[0..2]  %.6f %.6f %.6f\n", out[0], out[1], out[2]);
    return max_diff / (max_ref + 1e-9f) < 0.05f ? 0 : 1;
}
