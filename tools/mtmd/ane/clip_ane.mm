//
// clip_ane.mm
//
// CoreML/ANE vision encoder bridge for MiniCPM-V 4.7.
//
// The model it loads is produced by
// `ane/tools/convert/export_v47_ane.py` (in the LCO ANE workspace) and has one
// input, `pixels`, of shape [1, 3, patch, patch * n_patches], and one output,
// `output`, of shape [1, n_tokens, llm_embed_dim].
//
// The whole visual tower — patch embedding, 27 encoder layers, the window-attention
// merger and the final projection — lives inside the CoreML model, so this file only
// has to pack pixels into the patch strip the model expects. That is deliberate: the
// more of the pipeline is in the model, the less there is to keep in step between the
// exporter and the runtime.
//
// ON THE PATCH STRIP
//   The strip is what the earlier LCO ANE models used, and it exists because ANE
//   wants a fixed input shape. Patch `p` occupies columns `[p*patch, (p+1)*patch)` of
//   a single `patch`-tall row, with row index inside the patch. A stride-`patch`
//   convolution over that strip then yields one embedding per patch, in order. The
//   grid is baked into the model, so `patch_h * patch_w` is a compile-time constant
//   and this file pads or truncates to reach it.
//

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "clip_ane.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct ane_ctx {
    MLModel * __strong model;
    MLFeatureDescription * input_desc;
    int    patch;            // patch edge in pixels
    int    n_patches;        // patch_h * patch_w the model was exported for
    int    n_tokens;         // output tokens
    int    embed_dim;        // output width
    std::vector<float> strip;
    std::vector<float> out;
};

// Reads the shape of `pixels` and `output` out of the model description, so the
// runtime does not carry a second copy of numbers the model already knows.
bool parse_shapes(ane_ctx * ctx) {
    MLModelDescription * desc = ctx->model.modelDescription;
    MLFeatureDescription * in = desc.inputDescriptionsByName[@"pixels"];
    if (in == nil || in.type != MLFeatureTypeMultiArray) {
        fprintf(stderr, "[ane] model has no multiarray input 'pixels'\n");
        return false;
    }
    MLMultiArrayConstraint * in_c = in.multiArrayConstraint;
    NSArray<NSNumber *> * in_shape = in_c.shape;
    if (in_shape.count != 4) {
        fprintf(stderr, "[ane] expected a 4-D input, got %lu dims\n", (unsigned long) in_shape.count);
        return false;
    }
    ctx->patch = in_shape[2].intValue;
    const long strip_cols = in_shape[3].longValue;
    if (ctx->patch <= 0 || strip_cols % ctx->patch != 0) {
        fprintf(stderr, "[ane] input strip %ld is not a multiple of the patch size %d\n", strip_cols, ctx->patch);
        return false;
    }
    ctx->n_patches = (int) (strip_cols / ctx->patch);
    ctx->strip.assign((size_t) 3 * ctx->patch * strip_cols, 0.0f);

    MLFeatureDescription * out = desc.outputDescriptionsByName[@"output"];
    if (out == nil || out.multiArrayConstraint.shape.count != 3) {
        fprintf(stderr, "[ane] model has no 3-D output 'output'\n");
        return false;
    }
    NSArray<NSNumber *> * out_shape = out.multiArrayConstraint.shape;
    ctx->n_tokens  = out_shape[1].intValue;
    ctx->embed_dim = out_shape[2].intValue;
    ctx->out.assign((size_t) ctx->n_tokens * ctx->embed_dim, 0.0f);
    return true;
}

MLModelConfiguration * make_config() {
    MLModelConfiguration * cfg = [[MLModelConfiguration alloc] init];
    // ANE only, on purpose. MLComputeUnitsAll lets CoreML split the graph across
    // ANE/GPU/CPU, and the GPU share is the one thing this is meant to avoid: the LLM
    // is already holding Metal, and a fallback there costs exactly the contention the
    // accelerator was meant to remove.
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    return cfg;
}

} // namespace

const void * clip_ane_loadModel(const char * model_path) {
    if (model_path == nullptr || model_path[0] == '\0') {
        return nullptr;
    }
    NSString * path = [NSString stringWithUTF8String:model_path];
    NSURL * url = [NSURL fileURLWithPath:path];

    NSError * err = nil;
    MLModel * model = nil;

    NSString * ext = url.pathExtension;
    if ([ext isEqualToString:@"mlpackage"] || [ext isEqualToString:@"mlmodel"]) {
        // Compilation is expensive and the result belongs in a cache, not next to the
        // original: do it once, then reuse.
        NSURL * compiled = [MLModel compileModelAtURL:url error:&err];
        if (compiled == nil) {
            fprintf(stderr, "[ane] compile failed: %s\n", err.localizedDescription.UTF8String);
            return nullptr;
        }
        model = [MLModel modelWithContentsOfURL:compiled configuration:make_config() error:&err];
    } else {
        model = [MLModel modelWithContentsOfURL:url configuration:make_config() error:&err];
    }
    if (model == nil) {
        fprintf(stderr, "[ane] load failed: %s\n", err.localizedDescription.UTF8String);
        return nullptr;
    }

    auto * ctx = new ane_ctx();
    ctx->model = model;
    if (!parse_shapes(ctx)) {
        delete ctx;
        return nullptr;
    }

    fprintf(stderr, "[ane] loaded %s: patch=%d patches=%d tokens=%d embed=%d\n",
            model_path, ctx->patch, ctx->n_patches, ctx->n_tokens, ctx->embed_dim);
    return ctx;
}

void clip_ane_closeModel(const void * model) {
    delete (ane_ctx *) model;
}

/// Packs `nx` by `ny` pixels into the flat patch strip.
///
/// Mirrors the layout the exporter was verified against: patch `p` (row-major over the
/// grid) writes its `patch` by `patch` block to columns `[p*patch, (p+1)*patch)`, with
/// the row inside the block as the strip row. Patches past `n_patches` are dropped;
/// unfilled columns stay zero.
static void pack_strip(ane_ctx * ctx, const float * buf, int nx, int ny) {
    const int patch = ctx->patch;
    const int patch_w = nx / patch;
    const int patch_h = ny / patch;
    const int strip_cols = ctx->n_patches * patch;
    float * strip = ctx->strip.data();
    memset(strip, 0, ctx->strip.size() * sizeof(float));

    int written = 0;
    for (int py = 0; py < patch_h; ++py) {
        for (int px = 0; px < patch_w; ++px) {
            if (written >= ctx->n_patches) {
                return;
            }
            const int patch_index = written++;
            for (int pi = 0; pi < patch; ++pi) {
                const float * src_row = buf + ((size_t) (py * patch + pi) * nx + (size_t) px * patch) * 3;
                for (int pj = 0; pj < patch; ++pj) {
                    const size_t dst = (size_t) pi * strip_cols + (size_t) patch_index * patch + pj;
                    strip[dst]                  = src_row[pj * 3 + 0];
                    strip[ctx->strip.size() / 3 + dst]     = src_row[pj * 3 + 1];
                    strip[2 * (ctx->strip.size() / 3) + dst] = src_row[pj * 3 + 2];
                }
            }
        }
    }
}

int clip_ane_encode(const void * model, const float * buf, int nx, int ny, float * vec) {
    auto * ctx = (ane_ctx *) model;
    if (ctx == nullptr || buf == nullptr || vec == nullptr) {
        return -1;
    }
    if (nx % ctx->patch != 0 || ny % ctx->patch != 0) {
        // Not a whole number of patches: the caller should have padded, but a
        // truncated strip is still better than a wrong-layout one.
        fprintf(stderr, "[ane] image %dx%d is not a multiple of the patch size %d\n", nx, ny, ctx->patch);
        return -2;
    }
    if ((nx / ctx->patch) * (ny / ctx->patch) > ctx->n_patches) {
        fprintf(stderr, "[ane] image %dx%d needs %d patches, model holds %d; truncating\n",
                nx, ny, (nx / ctx->patch) * (ny / ctx->patch), ctx->n_patches);
    }

    pack_strip(ctx, buf, nx, ny);

    const long strip_cols = (long) ctx->n_patches * ctx->patch;
    NSError * err = nil;
    MLMultiArray * in = [[MLMultiArray alloc] initWithDataPointer:ctx->strip.data()
                                                           shape:@[@1, @3, @(ctx->patch), @(strip_cols)]
                                                        dataType:MLMultiArrayDataTypeFloat32
                                                         strides:@[@(3 * ctx->patch * strip_cols),
                                                                   @(ctx->patch * strip_cols),
                                                                   @(strip_cols), @1]
                                                     deallocator:nil
                                                           error:&err];
    if (in == nil) {
        fprintf(stderr, "[ane] input array: %s\n", err.localizedDescription.UTF8String);
        return -3;
    }

    MLDictionaryFeatureProvider * input =
        [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"pixels": in} error:&err];
    if (input == nil) {
        fprintf(stderr, "[ane] feature provider: %s\n", err.localizedDescription.UTF8String);
        return -4;
    }

    id<MLFeatureProvider> result = [ctx->model predictionFromFeatures:input error:&err];
    if (result == nil) {
        fprintf(stderr, "[ane] prediction: %s\n", err.localizedDescription.UTF8String);
        return -5;
    }

    MLMultiArray * out = [result featureValueForName:@"output"].multiArrayValue;
    if (out == nil || out.count != ctx->out.size()) {
        fprintf(stderr, "[ane] unexpected output shape\n");
        return -6;
    }
    memcpy(vec, out.dataPointer, ctx->out.size() * sizeof(float));
    return 0;
}

int clip_ane_patch_capacity(const void * model) {
    auto * ctx = (ane_ctx *) model;
    return ctx == nullptr ? 0 : ctx->n_patches;
}

int clip_ane_output_tokens(const void * model) {
    auto * ctx = (ane_ctx *) model;
    return ctx == nullptr ? 0 : ctx->n_tokens;
}
