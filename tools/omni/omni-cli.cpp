#include "omni-impl.h"
#include "omni.h"
#include "vision.h"

#include "arg.h"
#include "log.h"
#include "sampling.h"
#include "llama.h"
#include "ggml.h"
#include "console.h"
#include "chat.h"

#include <iostream>
#include <chrono>
#include <thread>
#include <vector>
#include <limits.h>
#include <cinttypes>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
#include <signal.h>
#include <unistd.h>
#elif defined (_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <signal.h>
#endif

// volatile, because of signal being an interrupt
static volatile bool g_is_generating = false;
static volatile bool g_is_interrupted = false;

/**
 * Please note that this is NOT a production-ready stuff.
 * It is a playground for trying multimodal support in llama.cpp.
 * For contributors: please keep this code simple and easy to understand.
 */

static void show_usage(const char * prog_name) {
    printf(
        "MiniCPM-o Omni CLI - Multimodal inference tool\n\n"
        "Usage: %s -m <llm_model_path> [options]\n\n"
        "Required:\n"
        "  -m <path>           Path to LLM GGUF model (e.g., MiniCPM-o-4_5-Q4_K_M.gguf)\n"
        "                      Other model paths will be auto-detected from directory structure:\n"
        "                        {dir}/vision/MiniCPM-o-4_5-vision-F16.gguf\n"
        "                        {dir}/audio/MiniCPM-o-4_5-audio-F16.gguf\n"
        "                        {dir}/tts/MiniCPM-o-4_5-tts-F16.gguf\n"
        "                        {dir}/tts/MiniCPM-o-4_5-projector-F16.gguf\n\n"
        "Options:\n"
        "  --vision <path>     Override vision model path\n"
        "  --audio <path>      Override audio model path\n"
        "  --tts <path>        Override TTS model path\n"
        "  --projector <path>  Override projector model path\n"
        "  --ref-audio <path>  Reference audio for voice cloning (default: tools/omni/assets/default_ref_audio/default_ref_audio.wav)\n"
        "  -c, --ctx-size <n>  Context size (default: 4096)\n"
        "  -ngl <n>            Number of GPU layers (default: 99)\n"
        "  -ub <n>             Micro-batch size (default: 0 = n_batch; duplex caps at one frame)\n"
        "  --moe-slot-bank <n> Resident MoE expert slots per layer (0 = disable streaming)\n"
        "  --moe-decode-window <n> Resident expert slots per layer kept across frames\n"
        "  --moe-prefill-resident <n> Copy up to N experts per layer from each prefill into\n"
        "                      that layer's window (needs --moe-decode-window)\n"
        "  --no-tts            Disable TTS output\n"
        "  --omni              Enable omni mode (audio + vision, media_type=2)\n"
        "  --o5                Force the MiniCPM-o-5_5 pipeline (auto-detected by default)\n"
        "  --vision-backend <mode>  Vision compute backend: 'metal' (default), 'coreml' (ANE) or 'trt' (TensorRT)\n"
        "  --vision-coreml <path>   Path to CoreML model (.mlmodelc), required when backend=coreml\n"
        "  --vision-trt <path>      Path to TensorRT vision engine (.plan). Use 'auto' or leave empty with\n"
        "                          --vision-backend trt to derive <vision>.plan next to the vision GGUF\n"
        "  --t2w-coreml <path>  Enable token2wav CoreML backend (DiT on CoreML, encoder on GPU)\n"
        "                        Use 'auto' to auto-discover CoreML model in model dir\n"
        "  --t2w-trt <path>     Enable TensorRT HiFi-GAN vocoder (requires ENABLE_TRT_VOCODER build)\n"
        "  --vision-batch-encode  Enable batched encoding of same-size vision slices\n"
        "                          (off by default; helps large / high-res / high-refresh images)\n"
        "  --test <prefix> <n> Run test case with data prefix and count\n"
        "  --bench-vision <img> Benchmark serial vs batched vision encoding\n"
        "  -h, --help          Show this help message\n\n"
        "Example:\n"
        "  %s -m ./models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf\n"
        "  %s -m ./models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf --no-tts\n"
        "  %s -m ./models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf --omni --test tools/omni/assets/test_case/omni_test_case/omni_test_case_ 9\n",
        prog_name, prog_name, prog_name, prog_name
    );
}

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__)) || defined (_WIN32)
static void sigint_handler(int signo) {
    if (signo == SIGINT) {
        if (g_is_generating) {
            g_is_generating = false;
        } else {
            console::cleanup();
            if (g_is_interrupted) {
                _exit(1);
            }
            g_is_interrupted = true;
        }
    }
}
#endif

// 从 LLM 模型路径推断其他模型路径
// 目录结构:
// MiniCPM-o-4_5-gguf/
// ├── MiniCPM-o-4_5-{量化}.gguf          (LLM)
// ├── audio/
// │   └── MiniCPM-o-4_5-audio-F16.gguf
// ├── tts/
// │   ├── MiniCPM-o-4_5-projector-F16.gguf
// │   └── MiniCPM-o-4_5-tts-F16.gguf
// └── vision/
//     └── MiniCPM-o-4_5-vision-F16.gguf
struct OmniModelPaths {
    std::string llm;           // LLM 模型路径
    std::string vision;        // 视觉模型路径
    std::string audio;         // 音频模型路径
    std::string tts;           // TTS 模型路径
    std::string projector;     // Projector 模型路径
    std::string vision_coreml; // CoreML 视觉模型路径 (.mlmodelc)
    std::string base_dir;      // 模型根目录
};

static std::string get_parent_dir(const std::string & path) {
    size_t last_slash = path.find_last_of("/\\");
    if (last_slash != std::string::npos) {
        return path.substr(0, last_slash);
    }
    return ".";
}

// <vision>.gguf -> <vision>.plan (TensorRT engine lives next to the GGUF)
static std::string derive_trt_engine_path(const std::string & vision_gguf) {
    const std::string ext = ".gguf";
    std::string path = vision_gguf;
    if (path.size() > ext.size() && path.compare(path.size() - ext.size(), ext.size(), ext) == 0) {
        path.replace(path.size() - ext.size(), ext.size(), ".plan");
    } else {
        path += ".plan";
    }
    return path;
}

static bool file_exists(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (f) {
        fclose(f);
        return true;
    }
    return false;
}

static OmniModelPaths resolve_model_paths(const std::string & llm_path) {
    OmniModelPaths paths;
    paths.llm = llm_path;
    paths.base_dir = get_parent_dir(llm_path);
    
    // 自动推断其他模型路径
    paths.vision = omni_resolve_model_file(paths.base_dir + "/vision", "MiniCPM-o-4_5-vision-F16.gguf", /*want_projector=*/false);
    paths.audio = omni_resolve_model_file(paths.base_dir + "/audio", "MiniCPM-o-4_5-audio-F16.gguf", /*want_projector=*/false);
    paths.tts = omni_resolve_model_file(paths.base_dir + "/tts", "MiniCPM-o-4_5-tts-F16.gguf", /*want_projector=*/false);
    paths.projector = omni_resolve_model_file(paths.base_dir + "/tts", "MiniCPM-o-4_5-projector-F16.gguf", /*want_projector=*/true);
    paths.vision_coreml = paths.base_dir + "/vision/coreml_minicpmo45_vit_all_f16.mlmodelc";
    
    return paths;
}

static void print_model_paths(const OmniModelPaths & paths) {
    printf("=== Model Paths ===\n");
    printf("  Base dir:   %s\n", paths.base_dir.c_str());
    printf("  LLM:        %s %s\n", paths.llm.c_str(), file_exists(paths.llm) ? "[OK]" : "[NOT FOUND]");
    printf("  Vision:     %s %s\n", paths.vision.c_str(), file_exists(paths.vision) ? "[OK]" : "[NOT FOUND]");
    printf("  Audio:      %s %s\n", paths.audio.c_str(), file_exists(paths.audio) ? "[OK]" : "[NOT FOUND]");
    printf("  TTS:        %s %s\n", paths.tts.c_str(), file_exists(paths.tts) ? "[OK]" : "[NOT FOUND]");
    printf("  Projector:  %s %s\n", paths.projector.c_str(), file_exists(paths.projector) ? "[OK]" : "[NOT FOUND]");
    printf("===================\n");
}

void test_case(struct omni_context *ctx_omni, common_params& params, std::string data_path_prefix, int cnt){
    // 🔧 单工模式：先 prefill 所有输入，然后 decode 一次生成完整回复
    // 使用同步模式 prefill，避免 async 模式下的竞态条件
    ctx_omni->system_prompt_initialized = false;
    bool orig_async = ctx_omni->async;
    ctx_omni->async = false;  // 使用同步模式 prefill，确保所有数据被处理
    
    for (int il = 0; il < cnt; ++il) {
        char idx_str[16];
        snprintf(idx_str, sizeof(idx_str), "%04d", il);  // 格式化为4位数字，如 0000, 0001
        std::string aud_fname = data_path_prefix + idx_str + ".wav";

        // omni 模式：自动检测同名 .jpg 图片
        std::string img_fname;
        std::string img_candidate = data_path_prefix + idx_str + ".jpg";
        if (file_exists(img_candidate)) {
            img_fname = img_candidate;
        }

        auto t0 = std::chrono::high_resolution_clock::now();
        // index 从 0 开始，第一次 prefill (index=0) 初始化系统 prompt
        // 后续 prefill 在同步模式下直接添加到 KV cache
        stream_prefill(ctx_omni, aud_fname, img_fname, il);
        auto t1 = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed_seconds = t1 - t0;
        double dt = elapsed_seconds.count();
        if (img_fname.empty()) {
            std::cout << "prefill " << il << " (audio) : " << dt << " s" << std::endl;
        } else {
            std::cout << "prefill " << il << " (audio+vision) : " << dt << " s" << std::endl;
        }
    }
    
    // 所有数据同步 prefill 完成后，恢复 async 模式并调用 decode
    // 注意：同步 prefill 不会启动线程，需要用 async=true 的方式调用 decode
    // stream_decode 内部会检查 async 并启动 TTS/T2W 线程
    ctx_omni->async = orig_async;
    stream_decode(ctx_omni, "./");
}

int main(int argc, char ** argv) {
    ggml_time_init();

    // 命令行参数
    std::string llm_path;
    std::string vision_path_override;
    std::string audio_path_override;
    std::string tts_path_override;
    std::string projector_path_override;
    std::string vision_backend = "metal";  // vision backend: "metal" (default) or "coreml"
    std::string vision_coreml_model_path;  // CoreML model path (required when vision_backend=coreml)
    std::string vision_trt_engine_path;    // TensorRT vision engine (.plan); "auto" = derive from vision GGUF
    std::string token2wav_coreml_model_path; // CoreML model path for token2wav DiT (empty = GPU only)
    std::string token2wav_trt_vocoder_engine; // TensorRT vocoder .plan path (empty = ggml vocoder)
    std::string ref_audio_path = "tools/omni/assets/default_ref_audio/default_ref_audio.wav";
    std::string bench_vision_image;
    int n_ctx = 4096;
    int n_gpu_layers = 99;  // GPU 层数，默认 99
    int n_ubatch = 0;       // 0 = use n_batch; duplex mode narrows this to one frame
    int moe_slot_bank = 0;  // >0 enables LES expert slot bank
    int moe_decode_window = 0;     // >0 cross-frame per-layer expert slots
    int moe_prefill_resident = 0;  // >0 max experts promoted per prefill
    int media_type = 1;     // 1=audio only, 2=omni (audio+vision)
    bool use_tts = true;
    bool run_test = false;
    bool vision_batch_encode = false;  // 多 slice 批量编码优化（默认关闭）
    bool o5_mode = false;
    std::string test_audio_prefix;
    int test_count = 0;
    
    // 解析命令行参数
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        
        if (arg == "-h" || arg == "--help") {
            show_usage(argv[0]);
            return 0;
        }
        else if (arg == "-m" && i + 1 < argc) {
            llm_path = argv[++i];
        }
        else if (arg == "--vision" && i + 1 < argc) {
            vision_path_override = argv[++i];
        }
        else if (arg == "--audio" && i + 1 < argc) {
            audio_path_override = argv[++i];
        }
        else if (arg == "--tts" && i + 1 < argc) {
            tts_path_override = argv[++i];
        }
        else if (arg == "--projector" && i + 1 < argc) {
            projector_path_override = argv[++i];
        }
        else if (arg == "--ref-audio" && i + 1 < argc) {
            ref_audio_path = argv[++i];
        }
        else if ((arg == "-c" || arg == "--ctx-size") && i + 1 < argc) {
            n_ctx = std::atoi(argv[++i]);
        }
        else if (arg == "-ngl" && i + 1 < argc) {
            n_gpu_layers = std::atoi(argv[++i]);
        }
        else if (arg == "-ub" && i + 1 < argc) {
            n_ubatch = std::atoi(argv[++i]);
        }
        else if (arg == "--moe-slot-bank" && i + 1 < argc) {
            moe_slot_bank = std::atoi(argv[++i]);
        }
        else if (arg == "--moe-decode-window" && i + 1 < argc) {
            moe_decode_window = std::atoi(argv[++i]);
        }
        else if (arg == "--moe-prefill-resident" && i + 1 < argc) {
            moe_prefill_resident = std::atoi(argv[++i]);
        }
        else if (arg == "--no-tts") {
            use_tts = false;
        }
        else if (arg == "--omni") {
            media_type = 2;
        }
        else if (arg == "--o5") {
            o5_mode = true;
        }
        else if (arg == "--vision-backend" && i + 1 < argc) {
            vision_backend = argv[++i];
            if (vision_backend != "metal" && vision_backend != "coreml" && vision_backend != "trt") {
                fprintf(stderr, "Error: --vision-backend must be 'metal', 'coreml' or 'trt', got '%s'\n", vision_backend.c_str());
                return 1;
            }
        }
        else if (arg == "--vision-coreml" && i + 1 < argc) {
            vision_coreml_model_path = argv[++i];
        }
        else if (arg == "--vision-trt" && i + 1 < argc) {
            vision_trt_engine_path = argv[++i];
        }
        else if (arg == "--t2w-coreml" && i + 1 < argc) {
            token2wav_coreml_model_path = argv[++i];
        }
        else if (arg == "--t2w-trt" && i + 1 < argc) {
            token2wav_trt_vocoder_engine = argv[++i];
        }
        else if (arg == "--vision-batch-encode") {
            vision_batch_encode = true;
        }
        else if (arg == "--test" && i + 2 < argc) {
            run_test = true;
            test_audio_prefix = argv[++i];
            test_count = std::atoi(argv[++i]);
        }
        else if (arg == "--bench-vision" && i + 1 < argc) {
            bench_vision_image = argv[++i];
        }
        else {
            fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            show_usage(argv[0]);
            return 1;
        }
    }
    
    // vision-only benchmark: only needs vision model, skip full init
    if (!bench_vision_image.empty()) {
        if (llm_path.empty()) {
            fprintf(stderr, "Error: -m <llm_model_path> is required (for auto-detecting vision model path)\n");
            return 1;
        }
        OmniModelPaths paths = resolve_model_paths(llm_path);
        if (!vision_path_override.empty()) paths.vision = vision_path_override;
        printf("Vision model: %s\n", paths.vision.c_str());
        printf("Benchmark image: %s\n", bench_vision_image.c_str());

        vision_context_params vparams;
        vparams.use_gpu = true;
        vparams.verbosity = GGML_LOG_LEVEL_INFO;
        vparams.coreml_model_path = vision_coreml_model_path.empty() ? nullptr
                                                                     : vision_coreml_model_path.c_str();
        struct vision_ctx * ctx_v = vision_init(paths.vision.c_str(), vparams);
        if (!ctx_v) {
            fprintf(stderr, "Error: failed to init vision model\n");
            return 1;
        }
        // The vision-only benchmark takes a shortcut around omni_init, so wire the
        // TensorRT engine up here too; otherwise --vision-backend trt silently
        // benchmarks the ggml path.
        if (vision_backend == "trt" && vision_trt_engine_path.empty()) {
            vision_trt_engine_path = "auto";
        }
        if (!vision_trt_engine_path.empty()) {
            if (vision_trt_engine_path == "auto") {
                vision_trt_engine_path = derive_trt_engine_path(paths.vision);
            }
            if (file_exists(vision_trt_engine_path)) {
                printf("Vision TRT engine: %s\n", vision_trt_engine_path.c_str());
                vision_set_trt_vision_engine_path(ctx_v, vision_trt_engine_path.c_str());
            } else {
                fprintf(stderr, "Warning: TRT vision engine not found: %s, benchmarking ggml\n",
                        vision_trt_engine_path.c_str());
            }
        }
        omni_bench_vision(ctx_v, 4, bench_vision_image.c_str());
        vision_free(ctx_v);
        return 0;
    }

    // 检查必需参数
    if (llm_path.empty()) {
        fprintf(stderr, "Error: -m <llm_model_path> is required\n\n");
        show_usage(argv[0]);
        return 1;
    }
    
    // 解析模型路径
    OmniModelPaths paths = resolve_model_paths(llm_path);
    
    // 应用覆盖路径
    if (!vision_path_override.empty()) paths.vision = vision_path_override;
    if (!audio_path_override.empty()) paths.audio = audio_path_override;
    if (!tts_path_override.empty()) paths.tts = tts_path_override;
    if (!projector_path_override.empty()) paths.projector = projector_path_override;
    
    // 打印模型路径
    print_model_paths(paths);
    
    // 检查必需文件
    if (!file_exists(paths.llm)) {
        fprintf(stderr, "Error: LLM model not found: %s\n", paths.llm.c_str());
        return 1;
    }
    if (!file_exists(paths.audio)) {
        fprintf(stderr, "Error: Audio model not found: %s\n", paths.audio.c_str());
        return 1;
    }
    if (use_tts && !file_exists(paths.tts)) {
        fprintf(stderr, "Warning: TTS model not found: %s, disabling TTS\n", paths.tts.c_str());
        use_tts = false;
    }
    
    // 设置参数
    common_params params;
    params.model.path = paths.llm;
    params.vpm_model = paths.vision;
    params.apm_model = paths.audio;
    params.tts_model = paths.tts;
    // 只有显式选择 coreml 后端时才设置 CoreML 模型路径
    if (vision_backend == "coreml") {
        if (vision_coreml_model_path.empty()) {
            vision_coreml_model_path = paths.vision_coreml;
        }
        params.vision_coreml_model_path = vision_coreml_model_path;
    }
    // TRT vision: explicit path, "auto", or implied by --vision-backend trt.
    // A missing engine is a warning, not an error: the ggml backend stays usable.
    if (vision_backend == "trt" && vision_trt_engine_path.empty()) {
        vision_trt_engine_path = "auto";
    }
    if (!vision_trt_engine_path.empty()) {
        if (vision_trt_engine_path == "auto") {
            vision_trt_engine_path = derive_trt_engine_path(paths.vision);
        }
        if (file_exists(vision_trt_engine_path)) {
            params.vision_trt_engine_path = vision_trt_engine_path;
        } else {
            fprintf(stderr, "Warning: TRT vision engine not found: %s, falling back to ggml\n",
                    vision_trt_engine_path.c_str());
            vision_trt_engine_path.clear();
        }
    }
    params.token2wav_coreml_model_path = token2wav_coreml_model_path;
    params.token2wav_trt_vocoder_engine = token2wav_trt_vocoder_engine;
    params.vpm_batch_encode = vision_batch_encode;
    params.n_ctx = n_ctx;
    params.n_gpu_layers = n_gpu_layers;
    // LES loads experts from the packed main.gguf; there is no separate experts directory
    if (moe_slot_bank > 0) params.moe_slot_bank = moe_slot_bank;
    if (moe_decode_window > 0) params.moe_decode_window = moe_decode_window;
    if (moe_prefill_resident > 0) params.moe_prefill_resident = moe_prefill_resident;
    if (n_ubatch > 0)      params.n_ubatch    = n_ubatch;
    
    // Projector 路径需要通过 tts_bin_dir 传递
    // omni.cpp 中 projector 路径计算: gguf_root_dir + "/projector.gguf"
    // 其中 gguf_root_dir = tts_bin_dir 的父目录
    // 但我们的结构是 projector 在 tts/ 目录下
    // 所以需要修改 omni.cpp 或者创建符号链接
    // 这里暂时使用 tts 目录作为 tts_bin_dir
    std::string tts_bin_dir = get_parent_dir(paths.tts);
    
    common_init();
    
    printf("=== Initializing Omni Context ===\n");
    printf("  Media type: %d (%s)\n", media_type, media_type == 2 ? "omni: audio+vision" : "audio only");
    printf("  TTS enabled: %s\n", use_tts ? "yes" : "no");
    printf("  Context size: %d\n", n_ctx);
    printf("  GPU layers: %d\n", n_gpu_layers);
    printf("  Vision backend: %s\n", vision_backend.c_str());
    printf("  Vision batch encode: %s\n", vision_batch_encode ? "enabled" : "disabled");
    printf("  Vision TRT engine: %s\n", params.vision_trt_engine_path.empty() ? "disabled" : params.vision_trt_engine_path.c_str());
    if (vision_backend == "coreml") {
        printf("  Vision CoreML: %s\n", vision_coreml_model_path.c_str());
    }
    printf("  TTS bin dir: %s\n", tts_bin_dir.c_str());
    printf("  Ref audio: %s\n", ref_audio_path.c_str());
    if (!params.token2wav_coreml_model_path.empty()) {
        printf("  T2W CoreML: %s\n", params.token2wav_coreml_model_path.c_str());
    }
    if (!params.token2wav_trt_vocoder_engine.empty()) {
        printf("  T2W TRT vocoder: %s\n", params.token2wav_trt_vocoder_engine.c_str());
    }
    
    // 🔧 Token2Wav 使用 GPU（Metal），已用 ggml_add+ggml_repeat 替代不支持的 ggml_add1
    auto ctx_omni = omni_init(&params, media_type, use_tts, tts_bin_dir, -1, "gpu:0",
                              /*duplex_mode*/ false, /*existing_model*/ nullptr, /*existing_ctx*/ nullptr,
                              "./tools/omni/output",
                              /*version_request*/ o5_mode ? omni::OmniVersion::O5 : omni::OmniVersion::Auto);
    if (ctx_omni == nullptr) {
        fprintf(stderr, "Error: Failed to initialize omni context\n");
        return 1;
    }
    ctx_omni->async = true;
    ctx_omni->ref_audio_path = ref_audio_path;  // 设置参考音频路径

    if (run_test) {
        printf("=== Running test case ===\n");
        printf("  Audio prefix: %s\n", test_audio_prefix.c_str());
        printf("  Count: %d\n", test_count);
        test_case(ctx_omni, params, test_audio_prefix, test_count);
    } else {
        // 默认测试用例
        test_case(ctx_omni, params, std::string("tools/omni/assets/test_case/audio_test_case/audio_test_case_"), 2);
    }

    // 等待 T2W 完成所有音频生成后再停止线程
    if(ctx_omni->async && ctx_omni->use_tts) {
        std::string done_flag = std::string(ctx_omni->base_output_dir) + "/round_000/tts_wav/generation_done.flag";
        fprintf(stderr, "Waiting for audio generation to complete...\n");
        for (int i = 0; i < 1200; ++i) {  // 最多等 120 秒
            FILE * f = fopen(done_flag.c_str(), "r");
            if (f) { fclose(f); fprintf(stderr, "Audio generation completed.\n"); break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    if(ctx_omni->async) {
        omni_stop_threads(ctx_omni);
        if(ctx_omni->llm_thread.joinable()) { ctx_omni->llm_thread.join(); printf("llm thread end\n"); }
        if(ctx_omni->use_tts && ctx_omni->tts_thread.joinable()) { ctx_omni->tts_thread.join(); printf("tts thread end\n"); }
        if(ctx_omni->use_tts && ctx_omni->t2w_thread.joinable()) { ctx_omni->t2w_thread.join(); printf("t2w thread end\n"); }
    }

    llama_perf_context_print(ctx_omni->ctx_llama);

    omni_free(ctx_omni);
    return 0;
}
