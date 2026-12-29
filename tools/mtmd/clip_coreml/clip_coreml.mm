//
// clip_coreml.mm
//
// CoreML vision encoder bridge for MiniCPM-V 4.7.
//
// The model it loads is produced by
// `ane/tools/convert/export_v47_ane.py` (in the LCO CoreML workspace) and has one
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
//   The strip is what the earlier LCO CoreML models used, and it exists because the
//   Neural Engine wants a fixed input shape. Patch `p` occupies columns `[p*patch, (p+1)*patch)` of
//   a single `patch`-tall row, with row index inside the patch. A stride-`patch`
//   convolution over that strip then yields one embedding per patch, in order. The
//   grid is baked into the model, so `patch_h * patch_w` is a compile-time constant
//   and this file pads or truncates to reach it.
//

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "clip_coreml.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <mach/mach.h>
#endif

namespace {

struct ane_ctx {
    MLModel * __strong model;
    MLFeatureDescription * input_desc;
    int    patch;            // patch edge in pixels
    int    n_patches;        // patch_h * patch_w the model was exported for
    int    n_tokens;         // output tokens
    int    embed_dim;        // output width
    int    pos_dim = 0;      // width of the position input (the ViT width, not embed_dim)
    int    grid_w = 0; // exported patch grid (columns, rows)
    int    grid_h = 0;
    /// Element type the model was exported with. The Neural Engine wants half precision, and
    /// CoreML does **not** convert for you: handing it a float32 array where it
    /// declared float16 yields a prediction full of zeros rather than an error, which
    /// is the kind of failure that looks like a broken model.
    bool   half;
    std::vector<float> front;   // scratch in float, whatever the model wants
    std::vector<_Float16> half_strip;
    std::vector<_Float16> half_out;
};

// Read grid.txt (rows columns) from the model directory.
bool read_grid_file(NSString * path, int * grid_w, int * grid_h) {
    NSString * dir = [path pathExtension].length > 0 ? [path stringByDeletingLastPathComponent] : path;
    for (NSString * candidate in @[[path stringByAppendingPathComponent:@"grid.txt"],
                                   [dir  stringByAppendingPathComponent:@"grid.txt"]]) {
        NSString * text = [NSString stringWithContentsOfFile:candidate
                                                    encoding:NSUTF8StringEncoding
                                                       error:nil];
        if (text.length == 0) {
            continue;
        }
        int rows = 0, cols = 0;
        if (sscanf(text.UTF8String, "%d %d", &rows, &cols) == 2 && rows > 0 && cols > 0) {
            if (grid_w) *grid_w = cols;
            if (grid_h) *grid_h = rows;
            return true;
        }
    }
    return false;
}

// Reads the shape of `pixels` and `output` out of the model description, so the
// runtime does not carry a second copy of numbers the model already knows.
bool parse_shapes(ane_ctx * ctx, NSString * path) {
    MLModelDescription * desc = ctx->model.modelDescription;
    MLFeatureDescription * in = desc.inputDescriptionsByName[@"pixels"];
    if (in == nil || in.type != MLFeatureTypeMultiArray) {
        fprintf(stderr, "[ane] model has no multiarray input 'pixels'\n");
        return false;
    }    MLMultiArrayConstraint * in_c = in.multiArrayConstraint;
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
    if (!read_grid_file(path, &ctx->grid_w, &ctx->grid_h)) {
        const int side = (int) std::lround(std::sqrt((double) ctx->n_patches));
        if (side > 0 && side * side == ctx->n_patches) {
            ctx->grid_w = side;
            ctx->grid_h = side;
        }
    }
    ctx->half = in_c.dataType == MLMultiArrayDataTypeFloat16;
    const size_t strip_count = (size_t) 3 * ctx->patch * strip_cols;
    ctx->front.assign(strip_count, 0.0f);
    if (ctx->half) {
        ctx->half_strip.assign(strip_count, (_Float16) 0);
    }

    if (MLFeatureDescription * pdesc = desc.inputDescriptionsByName[@"pos"]) {
        NSArray<NSNumber *> * pshape = pdesc.multiArrayConstraint.shape;
        if (pshape.count == 3) {
            ctx->pos_dim = pshape[2].intValue;
        }
    }

    MLFeatureDescription * out = desc.outputDescriptionsByName[@"output"];
    if (out == nil || out.multiArrayConstraint.shape.count != 3) {
        fprintf(stderr, "[ane] model has no 3-D output 'output'\n");
        return false;
    }
    NSArray<NSNumber *> * out_shape = out.multiArrayConstraint.shape;
    ctx->n_tokens  = out_shape[1].intValue;
    ctx->embed_dim = out_shape[2].intValue;
    if (out.multiArrayConstraint.dataType != in_c.dataType) {
        fprintf(stderr, "[ane] input and output disagree on precision; not supported\n");
        return false;
    }
    if (ctx->half) {
        ctx->half_out.assign((size_t) ctx->n_tokens * ctx->embed_dim, (_Float16) 0);
    }
    return true;
}

MLModelConfiguration * make_config(int units) {
    MLModelConfiguration * cfg = [[MLModelConfiguration alloc] init];
    switch (units) {
        case CLIP_COREML_UNITS_GPU:
            cfg.computeUnits = MLComputeUnitsCPUAndGPU;
            break;
        case CLIP_COREML_UNITS_ALL:
            cfg.computeUnits = MLComputeUnitsAll;
            break;
        default:
            // Neural Engine only, on purpose. MLComputeUnitsAll lets CoreML split the
            // graph across the Neural Engine, GPU and CPU, and the GPU share is the one
            // thing this is meant to avoid: the LLM is already holding Metal, and a fallback there costs
            // exactly the contention the accelerator was meant to remove.
            //
            // Worth knowing when choosing: this path is measurably less accurate than
            // the GPU one (see clip_coreml_units). Use CLIP_COREML_UNITS_GPU when a frame is
            // encoded once and accuracy matters more than leaving the GPU free.
            cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            break;
    }
    return cfg;
}

} // namespace

const void * clip_coreml_loadModel(const char * model_path) {
    return clip_coreml_loadModel_units(model_path, CLIP_COREML_UNITS_NE);
}

const void * clip_coreml_loadModel_units(const char * model_path, int units) {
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
        model = [MLModel modelWithContentsOfURL:compiled configuration:make_config(units) error:&err];
    } else {
        model = [MLModel modelWithContentsOfURL:url configuration:make_config(units) error:&err];
    }
    if (model == nil) {
        fprintf(stderr, "[ane] load failed: %s\n", err.localizedDescription.UTF8String);
        return nullptr;
    }

    auto * ctx = new ane_ctx();
    ctx->model = model;
    if (!parse_shapes(ctx, path)) {
        delete ctx;
        return nullptr;
    }

    {
        double fp = 0;
#if defined(__APPLE__) && TARGET_OS_IPHONE
        struct task_vm_info info;
        mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self_, TASK_VM_INFO, (task_info_t) &info, &cnt) == KERN_SUCCESS) {
            fp = (double) info.phys_footprint / 1048576.0;
        }
#endif
        fprintf(stderr, "[ane] loaded %s: patch=%d patches=%d tokens=%d embed=%d pos=%d "
                        "grid=%dx%d %s footprint=%.0fMiB\n",
                model_path, ctx->patch, ctx->n_patches, ctx->n_tokens, ctx->embed_dim, ctx->pos_dim,
                ctx->grid_w, ctx->grid_h, ctx->half ? "f16" : "f32", fp);
    }
    return ctx;
}

void clip_coreml_closeModel(const void * model) {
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
    float * strip = ctx->front.data();
    memset(strip, 0, ctx->front.size() * sizeof(float));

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
                    const size_t plane = ctx->front.size() / 3;
                    strip[dst]               = src_row[pj * 3 + 0];
                    strip[plane + dst]       = src_row[pj * 3 + 1];
                    strip[2 * plane + dst]   = src_row[pj * 3 + 2];
                }
            }
        }
    }
}

int clip_coreml_encode(const void * model, const float * buf, int nx, int ny,
                       const float * pos, float * vec) {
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

    if (getenv("CLIP_COREML_ZERO_STRIP")) {
        std::fill(ctx->front.begin(), ctx->front.end(), 0.0f);
    }

    const long strip_cols = (long) ctx->n_patches * ctx->patch;
    void * src = nullptr;
    MLMultiArrayDataType dtype = MLMultiArrayDataTypeFloat32;
    if (ctx->half) {
        for (size_t i = 0; i < ctx->front.size(); ++i) {
            ctx->half_strip[i] = (_Float16) ctx->front[i];
        }
        src = ctx->half_strip.data();
        dtype = MLMultiArrayDataTypeFloat16;
    } else {
        src = ctx->front.data();
    }

    NSError * err = nil;
    MLMultiArray * in = [[MLMultiArray alloc] initWithDataPointer:src
                                                           shape:@[@1, @3, @(ctx->patch), @(strip_cols)]
                                                        dataType:dtype
                                                         strides:@[@(3 * ctx->patch * strip_cols),
                                                                   @(ctx->patch * strip_cols),
                                                                   @(strip_cols), @1]
                                                     deallocator:nil
                                                           error:&err];
    if (in == nil) {
        fprintf(stderr, "[ane] input array: %s\n", err.localizedDescription.UTF8String);
        return -3;
    }

    MLMultiArray * pos_arr = nil;
    if (ctx->pos_dim > 0) {
        if (pos == nullptr) {
            fprintf(stderr, "[ane] model wants %d-wide position rows but none were given\n", ctx->pos_dim);
            return -7;
        }
        pos_arr = [[MLMultiArray alloc] initWithDataPointer:(void *) pos
                                                      shape:@[@1, @(ctx->n_patches), @(ctx->pos_dim)]
                                                   dataType:MLMultiArrayDataTypeFloat32
                                                    strides:@[@((long) ctx->n_patches * ctx->pos_dim),
                                                              @(ctx->pos_dim), @1]
                                                deallocator:nil
                                                      error:&err];
        if (pos_arr == nil) {
            fprintf(stderr, "[ane] pos array: %s\n", err.localizedDescription.UTF8String);
            return -7;
        }
    }

    NSMutableDictionary * features = [NSMutableDictionary dictionaryWithObject:in forKey:@"pixels"];
    if (pos_arr != nil) {
        features[@"pos"] = pos_arr;
    }
    MLDictionaryFeatureProvider * input =
        [[MLDictionaryFeatureProvider alloc] initWithDictionary:features
                                                          error:&err];
    if (input == nil) {
        fprintf(stderr, "[ane] feature provider: %s\n", err.localizedDescription.UTF8String);
        return -4;
    }

    const bool prof = getenv("CLIP_COREML_PROF") != nullptr;
    const auto t_predict = std::chrono::steady_clock::now();

    id<MLFeatureProvider> result = [ctx->model predictionFromFeatures:input error:&err];
    if (result == nil) {
        fprintf(stderr, "[ane] prediction: %s\n", err.localizedDescription.UTF8String);
        return -5;
    }
    const double predict_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_predict).count();

    MLMultiArray * out = [result featureValueForName:@"output"].multiArrayValue;
    const size_t n_out = (size_t) ctx->n_tokens * ctx->embed_dim;
    if (out == nil || (size_t) out.count != n_out) {
        fprintf(stderr, "[ane] unexpected output: array=%p count=%ld expected=%zu\n",
                (__bridge void *) out, out == nil ? -1L : (long) out.count, n_out);
        return -6;
    }
    if (ctx->half) {
        const _Float16 * g = (const _Float16 *) out.dataPointer;
        for (size_t i = 0; i < n_out; ++i) {
            vec[i] = (float) g[i];
        }
    } else {
        memcpy(vec, out.dataPointer, n_out * sizeof(float));
    }
    if (getenv("CLIP_COREML_DUMP_STRIP")) {
        const char * p = getenv("CLIP_COREML_DUMP_STRIP");
        if (FILE * f = fopen(p, "wb")) {
            fwrite(ctx->front.data(), sizeof(float), ctx->front.size(), f);
            fclose(f);
        }
        if (FILE * f = fopen((std::string(p) + ".out").c_str(), "wb")) {
            fwrite(vec, sizeof(float), (size_t) ctx->n_tokens * ctx->embed_dim, f);
            fclose(f);
        }
        if (pos != nullptr && ctx->pos_dim > 0) {
            if (FILE * f = fopen((std::string(p) + ".pos").c_str(), "wb")) {
                fwrite(pos, sizeof(float), (size_t) ctx->n_patches * ctx->pos_dim, f);
                fclose(f);
            }
        }
    }
    if (getenv("CLIP_COREML_DEBUG")) {
        size_t nz = 0, nan = 0;
        for (float v : ctx->front) { if (v != 0.0f) ++nz; if (!(v == v)) ++nan; }
        fprintf(stderr, "[ane] strip[0..2]=%.6f %.6f %.6f nonzero=%zu/%zu nan=%zu out[0..2]=%.6f %.6f %.6f\n",
                ctx->front[0], ctx->front[1], ctx->front[2], nz, ctx->front.size(), nan,
                vec[0], vec[1], vec[2]);
    }
    if (prof) {
        const double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_predict).count();
        fprintf(stderr, "[ane] prof: predict=%.2fms call=%.2fms\n", predict_ms, total_ms);
    }
    return 0;
}

int clip_coreml_read_shapes(const char * path, int * patch, int * patches,
                            int * tokens, int * embed, int * pos_dim) {
    @autoreleasepool {
        NSString * metaPath = [[NSString stringWithUTF8String:path] stringByAppendingPathComponent:@"metadata.json"];
        NSData * data = [NSData dataWithContentsOfFile:metaPath];
        if (data == nil) {
            return -1;
        }
        NSError * err = nil;
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (root == nil) {
            return -2;
        }
        NSDictionary * entry = [root isKindOfClass:[NSArray class]] ? [root firstObject] : root;
        if (![entry isKindOfClass:[NSDictionary class]]) {
            return -3;
        }
        auto findShape = [&](NSString * name, NSArray<NSNumber *> ** out) -> BOOL {
            for (NSString * key in @[@"inputSchema", @"outputSchema"]) {
                id list = entry[key];
                if (![list isKindOfClass:[NSArray class]]) continue;
                for (id item in list) {
                    if (![item isKindOfClass:[NSDictionary class]]) continue;
                    if (![item[@"name"] isEqual:name]) continue;
                    NSArray * shape = item[@"shape"];
                    if ([shape isKindOfClass:[NSArray class]]) {
                        *out = shape;
                        return YES;
                    }
                }
            }
            return NO;
        };

        NSArray<NSNumber *> * px = nil, * ps = nil, * out = nil;
        if (!findShape(@"pixels", &px) || !findShape(@"output", &out)) {
            return -4;
        }
        const bool has_pos = findShape(@"pos", &ps);
        if (px.count != 4 || out.count != 3 || (has_pos && ps.count != 3)) {
            return -5;
        }
        const int p = px[2].intValue;
        const int stripCols = px[3].intValue;
        if (p <= 0 || stripCols % p != 0) {
            return -6;
        }
        if (patch)   *patch   = p;
        if (patches) *patches = stripCols / p;
        if (tokens)  *tokens  = out[1].intValue;
        if (embed)   *embed   = out[2].intValue;
        if (pos_dim) *pos_dim = has_pos ? ps[2].intValue : 0;
        return 0;
    }
}

int clip_coreml_grid(const void * model, int * grid_w, int * grid_h) {
    auto * ctx = (const ane_ctx *) model;
    if (ctx == nullptr || ctx->grid_w <= 0 || ctx->grid_h <= 0) {
        return -1;
    }
    if (grid_w) *grid_w = ctx->grid_w;
    if (grid_h) *grid_h = ctx->grid_h;
    return 0;
}

int clip_coreml_read_grid(const char * path, int * grid_w, int * grid_h) {
    @autoreleasepool {
        if (path == nullptr || path[0] == '\0') {
            return -1;
        }
        NSString * p = [NSString stringWithUTF8String:path];
        if (read_grid_file(p, grid_w, grid_h)) {
            return 0;
        }
        int patches = 0;
        if (clip_coreml_read_shapes(path, nullptr, &patches, nullptr, nullptr, nullptr) != 0) {
            return -2;
        }
        const int side = (int) std::lround(std::sqrt((double) patches));
        if (side <= 0 || side * side != patches) {
            return -3;
        }
        if (grid_w) *grid_w = side;
        if (grid_h) *grid_h = side;
        return 0;
    }
}

int clip_coreml_patch_capacity(const void * model) {
    auto * ctx = (ane_ctx *) model;
    return ctx == nullptr ? 0 : ctx->n_patches;
}

int clip_coreml_pos_dim(const void * model) {
    auto * ctx = (const ane_ctx *) model;
    return ctx == nullptr ? 0 : ctx->pos_dim;
}

int clip_coreml_embed_dim(const void * model) {
    auto * ctx = (const ane_ctx *) model;
    return ctx == nullptr ? 0 : ctx->embed_dim;
}

int clip_coreml_output_tokens(const void * model) {
    auto * ctx = (ane_ctx *) model;
    return ctx == nullptr ? 0 : ctx->n_tokens;
}
