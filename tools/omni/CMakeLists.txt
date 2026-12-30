# omni

find_package(Threads REQUIRED)

# O5 FC protocol/session library (omni_fc_protocol.h / omni_fc.h), linked by test-fc-protocol.
add_library(omni_fc_protocol STATIC
            omni_fc_protocol.cpp
            omni_fc_protocol.h
            omni_fc.cpp
            omni_fc.h
            )
target_include_directories(omni_fc_protocol PUBLIC .)
# Header-only nlohmann/json included in the repo.
target_include_directories(omni_fc_protocol PRIVATE ${PROJECT_SOURCE_DIR}/vendor)
target_compile_features   (omni_fc_protocol PUBLIC cxx_std_17)
# Static library members must be PIC to link into the shared omni library.
set_target_properties     (omni_fc_protocol PROPERTIES POSITION_INDEPENDENT_CODE ON)
if (NOT MSVC)
    target_compile_options(omni_fc_protocol PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

# ---- TensorRT (shared by the HiFi-GAN vocoder and the vision encoder) ----
option(ENABLE_TRT_VOCODER "Enable TensorRT-accelerated HiFi-GAN vocoder" OFF)
option(ENABLE_TRT_VISION  "Use TensorRT for the vision encoder" OFF)

if(ENABLE_TRT_VOCODER OR ENABLE_TRT_VISION)
    # 优先用 -DTRT_ROOT=/path/to/TensorRT 指定 tarball 解压目录，
    # 否则在系统路径里找（apt 安装的 x86 / aarch64 都在下面，Jetson 也能命中）
    if(NOT TRT_ROOT AND TRT_ROOT_DIR)
        set(TRT_ROOT ${TRT_ROOT_DIR})
    endif()
    if(NOT TRT_ROOT AND DEFINED ENV{TRT_ROOT})
        set(TRT_ROOT "$ENV{TRT_ROOT}")
    endif()

    # cudart: reuse whatever the CUDA backend already resolved, otherwise search
    if(TARGET CUDA::cudart)
        set(TRT_CUDA_LIB CUDA::cudart)
        set(TRT_CUDA_INCLUDE_DIR "")
    elseif(CUDA_CUDART AND EXISTS "${CUDA_CUDART}")
        set(TRT_CUDA_LIB "${CUDA_CUDART}")
        # Derive the runtime headers from the cudart location:
        # <cuda>/targets/<arch>/lib/libcudart.so -> <cuda>/targets/<arch>/include
        get_filename_component(_cudart_libdir "${CUDA_CUDART}" DIRECTORY)
        get_filename_component(_cuda_prefix "${_cudart_libdir}" DIRECTORY)
        if(EXISTS "${_cuda_prefix}/include/cuda_runtime.h")
            set(TRT_CUDA_INCLUDE_DIR "${_cuda_prefix}/include")
        else()
            find_path(TRT_CUDA_INCLUDE_DIR cuda_runtime.h
                      HINTS ${_cuda_prefix} /usr/local/cuda
                      PATH_SUFFIXES include)
        endif()
    else()
        find_library(TRT_CUDA_LIB cudart
                     HINTS ${CUDAToolkit_LIBRARY_DIR} ${CUDA_TOOLKIT_ROOT_DIR}
                     PATH_SUFFIXES lib64 lib)
        find_path(TRT_CUDA_INCLUDE_DIR cuda_runtime.h
                  HINTS ${CUDA_TOOLKIT_ROOT_DIR} /usr/local/cuda
                  PATH_SUFFIXES include)
    endif()

    if(TRT_INCLUDE_DIR AND TRT_NVINFER_LIB AND TRT_CUDA_LIB)
        message(STATUS "TensorRT enabled: ${TRT_NVINFER_LIB}")
        get_filename_component(TRT_LIB_DIR ${TRT_NVINFER_LIB} DIRECTORY)
        set(TRT_FOUND TRUE)
        set(TRT_INCLUDE_DIRS ${TRT_INCLUDE_DIR})
        if(TRT_CUDA_INCLUDE_DIR)
            list(APPEND TRT_INCLUDE_DIRS ${TRT_CUDA_INCLUDE_DIR})
        endif()
    else()
        # 显式要求了 TRT 却找不到，必须硬报错；静默降级会让人误以为跑的是 TRT
        message(FATAL_ERROR
            "ENABLE_TRT_VOCODER/ENABLE_TRT_VISION is ON but TensorRT/CUDA runtime was not found.\n"
            "  NvInfer.h        : ${TRT_INCLUDE_DIR}\n"
            "  libnvinfer       : ${TRT_NVINFER_LIB}\n"
            "  cuda_runtime.h   : ${TRT_CUDA_INCLUDE_DIR}\n"
            "  libcudart        : ${TRT_CUDA_LIB}\n"
            "Point CMake at your install with -DTRT_ROOT=/path/to/TensorRT "
            "and/or -DCMAKE_CUDA_COMPILER=...")
        set(ENABLE_TRT_VOCODER OFF)
        set(ENABLE_TRT_VISION OFF)
    endif()
endif()

# CoreML / ANE support option：在 macOS 上默认开，其它平台默认关
if(APPLE)
    option(ENABLE_COREML "Enable CoreML/ANE support for vision encoder" ON)
else()
    option(ENABLE_COREML "Enable CoreML/ANE support for vision encoder" OFF)
endif()

add_library(omni
            omni.cpp
            omni.h
            omni-ios.cpp
            omni-ios.h
            tts-condition-graph.cpp
            tts-condition-graph.h
            audition.cpp
            audition.h
            vision.cpp
            vision.h
            omni-impl.h
            token2wav/token2wav-impl.cpp
            token2wav/token2wav-impl.h
            token2wav/token2wav.cpp
            token2wav/token2wav.h
            token2wav/token2wav-profile.h
            token2wav/causal-vocoder.cpp
            token2wav/causal-vocoder.h
            )

# Add CoreML related files when enabled
if(ENABLE_COREML)
    target_sources(omni PRIVATE
        coreml/omni_coreml.h
        coreml/omni_coreml.mm
        coreml/coreml_minicpmo45_vit_all_f16.h
        coreml/coreml_minicpmo45_vit_all_f16.m
        coreml/coreml_t2w_dit.h
        coreml/coreml_t2w_dit.mm
    )
    # Define compile-time macro for code guards
    target_compile_definitions(omni PRIVATE ENABLE_COREML)

    # Enable ARC for Objective-C files
    set_source_files_properties(coreml/omni_coreml.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    set_source_files_properties(coreml/coreml_minicpmo45_vit_all_f16.m PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    set_source_files_properties(coreml/coreml_t2w_dit.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
endif()

# Add TRT vision encoder when enabled
if(ENABLE_TRT_VISION)
    target_sources(omni PRIVATE
        trt/omni_trt.h
        trt/omni_trt.cpp
    )
    target_include_directories(omni PRIVATE ${TRT_INCLUDE_DIRS})
    target_link_directories(omni PRIVATE ${TRT_LIB_DIR})
    target_link_libraries(omni PRIVATE ${TRT_NVINFER_LIB} ${TRT_CUDA_LIB})
    target_compile_definitions(omni PRIVATE ENABLE_TRT_VISION)
    # Help executables linking omni find libnvinfer at link time via rpath-link
    target_link_options(omni INTERFACE "SHELL:LINKER:-rpath-link,${TRT_LIB_DIR}")
endif()
target_link_libraries     (omni PUBLIC ggml llama llama-common omni_fc_protocol)
target_link_libraries     (omni PRIVATE Threads::Threads)
if(ENABLE_COREML)
    target_link_libraries(omni PRIVATE mtmd)
endif()

# TRT vocoder
if(ENABLE_TRT_VOCODER)
    target_sources(omni PRIVATE trt/trt_vocoder.cpp trt/trt_vocoder.h)
    target_include_directories(omni PRIVATE ${TRT_INCLUDE_DIRS})
    target_link_libraries(omni PRIVATE ${TRT_NVINFER_LIB} ${TRT_CUDA_LIB})
    target_compile_definitions(omni PRIVATE ENABLE_TRT_VOCODER)
endif()
target_include_directories(omni PUBLIC  .)
target_include_directories(omni PRIVATE ../..)
target_include_directories(omni PRIVATE ../../vendor)
target_include_directories(omni PRIVATE ../mtmd)
target_compile_features   (omni PRIVATE cxx_std_17)

# Link CoreML and Accelerate frameworks when CoreML is enabled
if(ENABLE_COREML)
    target_link_libraries(omni PRIVATE
        "-framework Foundation"
        "-framework CoreML"
        "-framework Accelerate"
        "-ObjC"
    )
endif()

# Windows-specific definitions
if (WIN32)
    target_compile_definitions(omni PRIVATE NOMINMAX _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties     (omni PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(omni PRIVATE LLAMA_BUILD)
    target_compile_definitions(omni PUBLIC  LLAMA_SHARED)
    if (WIN32)
        set_target_properties(omni PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    endif()
endif()

set(OMNI_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/omni.h
    ${CMAKE_CURRENT_SOURCE_DIR}/omni_fc_protocol.h
    ${CMAKE_CURRENT_SOURCE_DIR}/omni_fc.h
    )

set_target_properties(omni
    PROPERTIES
    PUBLIC_HEADER "${OMNI_PUBLIC_HEADERS}")

install(TARGETS omni LIBRARY PUBLIC_HEADER)
install(FILES token2wav/t2w-config.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/token2wav)

if (NOT MSVC)
    # for stb_image.h and miniaudio.h
    target_compile_options(omni PRIVATE -Wno-cast-qual)
endif()

if (TARGET BUILD_INFO)
    add_dependencies(omni        BUILD_INFO)
endif()

set(TARGET llama-omni-cli)
add_executable         (${TARGET} omni-cli.cpp)
set_target_properties  (${TARGET} PROPERTIES OUTPUT_NAME llama-omni-cli)
if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
target_link_libraries  (${TARGET} PRIVATE llama-common omni Threads::Threads)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# 单工模式 - 纯音频测试（批量 prefill + 单次 decode）
set(TARGET_SINGLE_TEST_AUDIO llama-omni-single-test-audio)
add_executable         (${TARGET_SINGLE_TEST_AUDIO} test/single_test_audio.cpp)
set_target_properties  (${TARGET_SINGLE_TEST_AUDIO} PROPERTIES OUTPUT_NAME llama-omni-single-test-audio)
target_link_libraries  (${TARGET_SINGLE_TEST_AUDIO} PRIVATE llama-common omni Threads::Threads)
target_compile_features(${TARGET_SINGLE_TEST_AUDIO} PRIVATE cxx_std_17)

# 单工模式 - Omni (audio+vision) 测试
set(TARGET_SINGLE_TEST_OMNI llama-omni-single-test-omni)
add_executable         (${TARGET_SINGLE_TEST_OMNI} test/single_test_omni.cpp)
set_target_properties  (${TARGET_SINGLE_TEST_OMNI} PROPERTIES OUTPUT_NAME llama-omni-single-test-omni)
target_link_libraries  (${TARGET_SINGLE_TEST_OMNI} PRIVATE llama-common omni Threads::Threads)
target_compile_features(${TARGET_SINGLE_TEST_OMNI} PRIVATE cxx_std_17)

# VoxCPM2 MiniCPMLM wrapper (shared with omni and test)
add_library(voxcpm2_llm STATIC
    voxcpm2/voxcpm2_llm.cpp
    voxcpm2/voxcpm2_llm.h
)
target_link_libraries     (voxcpm2_llm PUBLIC llama llama-common)
target_include_directories(voxcpm2_llm PUBLIC  . voxcpm2)
target_include_directories(voxcpm2_llm PRIVATE ../..)
target_compile_features   (voxcpm2_llm PRIVATE cxx_std_17)

# VoxCPM2 FSQ module
add_library(voxcpm2_fsq STATIC
    voxcpm2/voxcpm2_fsq.cpp
    voxcpm2/voxcpm2_fsq.h
)
target_link_libraries     (voxcpm2_fsq PUBLIC ggml llama-common)
target_include_directories(voxcpm2_fsq PUBLIC  . voxcpm2)
target_include_directories(voxcpm2_fsq PRIVATE ../..)
target_compile_features   (voxcpm2_fsq PRIVATE cxx_std_17)

# VoxCPM2 acoustic transformer helpers (LocEnc / LocDiT)
add_library(voxcpm2_acoustic STATIC
    voxcpm2/voxcpm2_transformer.cpp
    voxcpm2/voxcpm2_transformer.h
    voxcpm2/voxcpm2_localenc.cpp
    voxcpm2/voxcpm2_localenc.h
    voxcpm2/voxcpm2_locdit.cpp
    voxcpm2/voxcpm2_locdit.h
    voxcpm2/voxcpm2_cfm.cpp
    voxcpm2/voxcpm2_cfm.h
    voxcpm2/voxcpm2_components.cpp
    voxcpm2/voxcpm2_components.h
    voxcpm2/voxcpm2_audiovae.cpp
    voxcpm2/voxcpm2_audiovae.h
)
target_link_libraries     (voxcpm2_acoustic PUBLIC ggml llama-common)
target_include_directories(voxcpm2_acoustic PUBLIC  . voxcpm2)
target_include_directories(voxcpm2_acoustic PRIVATE ../..)
target_compile_features   (voxcpm2_acoustic PRIVATE cxx_std_17)

# VoxCPM2 integrated runtime
add_library(voxcpm2_runtime STATIC
    voxcpm2/voxcpm2_runtime.cpp
    voxcpm2/voxcpm2_runtime.h
)
target_link_libraries     (voxcpm2_runtime PUBLIC voxcpm2_llm voxcpm2_fsq voxcpm2_acoustic llama ggml llama-common)
target_include_directories(voxcpm2_runtime PUBLIC  . voxcpm2)
target_include_directories(voxcpm2_runtime PRIVATE ../..)
target_compile_features   (voxcpm2_runtime PRIVATE cxx_std_17)

# 双工模式测试
set(TARGET_DUPLEX_TEST llama-omni-test-duplex)
add_executable         (${TARGET_DUPLEX_TEST} test/test-duplex.cpp)
set_target_properties  (${TARGET_DUPLEX_TEST} PROPERTIES OUTPUT_NAME llama-omni-test-duplex)
target_link_libraries  (${TARGET_DUPLEX_TEST} PRIVATE llama-common omni Threads::Threads)
target_compile_features(${TARGET_DUPLEX_TEST} PRIVATE cxx_std_17)

# iOS bridge smoke test: feed 1-second PCM pushes from a wav file.
set(TARGET_IOS_BRIDGE llama-omni-test-ios-bridge)
add_executable         (${TARGET_IOS_BRIDGE} test/test-ios-bridge.cpp)
set_target_properties  (${TARGET_IOS_BRIDGE} PROPERTIES OUTPUT_NAME llama-omni-test-ios-bridge)
target_link_libraries  (${TARGET_IOS_BRIDGE} PRIVATE llama-common omni Threads::Threads)
target_compile_features(${TARGET_IOS_BRIDGE} PRIVATE cxx_std_17)

# VPM legacy serial vs packed 数值对照（需传入 vision.gguf 与图片）
set(TARGET_VPM_TEST llama-omni-test-vpm)
add_executable         (${TARGET_VPM_TEST} test/test_vpm_serial_packed.cpp)
set_target_properties  (${TARGET_VPM_TEST} PROPERTIES OUTPUT_NAME llama-omni-test-vpm)
target_link_libraries  (${TARGET_VPM_TEST} PRIVATE llama-common omni Threads::Threads)
target_compile_features(${TARGET_VPM_TEST} PRIVATE cxx_std_17)

# Vision A/B: ggml tower vs CoreML/ANE encoder on identical pixels.
if(ENABLE_COREML)
    set(TARGET_VISION_AB llama-omni-test-vision-ab)
    add_executable         (${TARGET_VISION_AB} test/test-vision-ab.cpp)
    set_target_properties  (${TARGET_VISION_AB} PROPERTIES OUTPUT_NAME llama-omni-test-vision-ab)
    target_link_libraries  (${TARGET_VISION_AB} PRIVATE omni mtmd Threads::Threads)
    target_include_directories(${TARGET_VISION_AB} PRIVATE ../mtmd)
    target_compile_features(${TARGET_VISION_AB} PRIVATE cxx_std_17)
endif()

if (LLAMA_BUILD_TESTS)
    add_executable(test-vision-window test/test_vision_window.cpp)
    target_link_libraries(test-vision-window PRIVATE ggml)
    target_compile_features(test-vision-window PRIVATE cxx_std_17)
    add_test(NAME vision-window-attention COMMAND test-vision-window)
endif()

# 双工可行性 profiling（低侵入：仅复用 omni API + audio_output_cb 钩子）
set(TARGET_DUPLEX_PERF llama-omni-perf-duplex)
add_executable         (${TARGET_DUPLEX_PERF} perf/perf-duplex.cpp)
set_target_properties  (${TARGET_DUPLEX_PERF} PROPERTIES OUTPUT_NAME llama-omni-perf-duplex)
target_link_libraries  (${TARGET_DUPLEX_PERF} PRIVATE llama-common omni Threads::Threads)
target_compile_features(${TARGET_DUPLEX_PERF} PRIVATE cxx_std_17)

# Token2Wav 测试程序 - 纯 C++ 单线程 baseline（用于 profile 对照，不占 LLM/TTS GPU）
add_executable(token2wav-example token2wav/token2wav-example.cpp)
target_link_libraries(token2wav-example PRIVATE llama-common omni Threads::Threads)
target_compile_features(token2wav-example PRIVATE cxx_std_17)

# O5 token2wav precision/session tests
add_executable(test-t2w-o5 test/test_t2w_o5.cpp)
target_link_libraries(test-t2w-o5 PRIVATE omni ggml)
target_compile_features(test-t2w-o5 PRIVATE cxx_std_17)

add_executable(test-t2w-o5-session test/test_t2w_o5_session.cpp)
target_link_libraries(test-t2w-o5-session PRIVATE omni ggml Threads::Threads)
target_compile_features(test-t2w-o5-session PRIVATE cxx_std_17)

if (LLAMA_BUILD_TESTS)
    add_executable(test-audition-cache test/test_audition_cache.cpp)
    target_link_libraries(test-audition-cache PRIVATE omni ggml)
    target_compile_features(test-audition-cache PRIVATE cxx_std_17)

    add_executable(test-o5-sampling test/test_o5_sampling.cpp)
    target_compile_features(test-o5-sampling PRIVATE cxx_std_17)
    add_test(NAME o5-duplex-sampling COMMAND test-o5-sampling)

    add_executable(test-tts-head test/test_tts_head.cpp)
    target_link_libraries(test-tts-head PRIVATE omni llama)
    target_compile_features(test-tts-head PRIVATE cxx_std_17)
    add_test(NAME tts-head-logits COMMAND test-tts-head)
endif()

# Keep this check independent of model fixtures so upstream sync detects a lost omni extension.
if (LLAMA_BUILD_TESTS AND GGML_CUDA AND GGML_CUDA_GRAPHS)
    add_test(NAME t2w-cuda-graph-control COMMAND test-t2w-o5 --cuda-graph-control CUDA0)
    set_tests_properties(t2w-cuda-graph-control PROPERTIES SKIP_RETURN_CODE 77 LABELS "main;t2w")
endif()
if (LLAMA_BUILD_TESTS AND GGML_HIP AND GGML_HIP_GRAPHS)
    add_test(NAME t2w-rocm-graph-control COMMAND test-t2w-o5 --cuda-graph-control ROCm0)
    set_tests_properties(t2w-rocm-graph-control PROPERTIES SKIP_RETURN_CODE 77 LABELS "main;t2w")
endif()

set(OMNI_O5_TEST_DATA "" CACHE PATH "Directory containing generated O5 T2W fixtures and models")
if (LLAMA_BUILD_TESTS AND OMNI_O5_TEST_DATA)
    add_test(NAME t2w-config-cpu COMMAND test-t2w-o5 --config
        ${OMNI_O5_TEST_DATA}/models ${OMNI_O5_TEST_DATA}/flow-fixture.gguf ${OMNI_O5_TEST_DATA}/prompt_cache.gguf cpu)
    add_test(NAME t2w-o5-vocoder-cpu COMMAND test-t2w-o5
        ${OMNI_O5_TEST_DATA}/models/causal_hift.gguf ${OMNI_O5_TEST_DATA}/vocoder-fixture.gguf cpu 0)
    add_test(NAME t2w-o5-flow-cpu COMMAND test-t2w-o5 --flow
        ${OMNI_O5_TEST_DATA}/models ${OMNI_O5_TEST_DATA}/flow-fixture.gguf ${OMNI_O5_TEST_DATA}/prompt_cache.gguf cpu 0)
    if (GGML_CUDA OR GGML_HIP)
        add_test(NAME t2w-config-cuda COMMAND test-t2w-o5 --config
            ${OMNI_O5_TEST_DATA}/models ${OMNI_O5_TEST_DATA}/flow-fixture.gguf ${OMNI_O5_TEST_DATA}/prompt_cache.gguf gpu:0)
        add_test(NAME t2w-o5-phase-long-cuda COMMAND test-t2w-o5 --phase-long
            ${OMNI_O5_TEST_DATA}/models/causal_hift.gguf gpu:0)
        set_tests_properties(t2w-o5-phase-long-cuda PROPERTIES TIMEOUT 180)
        foreach(graphs IN ITEMS 0 1)
            add_test(NAME t2w-o5-vocoder-cuda-${graphs} COMMAND test-t2w-o5
                ${OMNI_O5_TEST_DATA}/models/causal_hift.gguf ${OMNI_O5_TEST_DATA}/vocoder-fixture.gguf gpu:0 ${graphs})
            add_test(NAME t2w-o5-flow-cuda-${graphs} COMMAND test-t2w-o5 --flow
                ${OMNI_O5_TEST_DATA}/models ${OMNI_O5_TEST_DATA}/flow-fixture.gguf ${OMNI_O5_TEST_DATA}/prompt_cache.gguf gpu:0 ${graphs})
            add_test(NAME t2w-o5-session-cuda-${graphs} COMMAND test-t2w-o5-session
                ${OMNI_O5_TEST_DATA}/models ${OMNI_O5_TEST_DATA}/prompt_cache.gguf gpu:0 ${graphs}
                ${OMNI_O5_TEST_DATA}/session-${graphs})
            add_test(NAME t2w-o5-e2e-cuda-${graphs} COMMAND test-t2w-o5 --e2e
                ${OMNI_O5_TEST_DATA}/models ${OMNI_O5_TEST_DATA}/e2e gpu:0 ${graphs})
        endforeach()
    endif()
endif()

# VoxCPM2 CLI demo
set(TARGET_VOXCPM2_CLI voxcpm2-cli)
add_executable         (${TARGET_VOXCPM2_CLI} voxcpm2/voxcpm2_cli.cpp)
set_target_properties  (${TARGET_VOXCPM2_CLI} PROPERTIES OUTPUT_NAME voxcpm2-cli)
target_link_libraries  (${TARGET_VOXCPM2_CLI} PRIVATE voxcpm2_runtime llama-common ggml Threads::Threads)
target_include_directories(${TARGET_VOXCPM2_CLI} PRIVATE voxcpm2)
target_compile_features(${TARGET_VOXCPM2_CLI} PRIVATE cxx_std_17)
if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET_VOXCPM2_CLI} RUNTIME)
endif()

# voxcpm2-cli build + smoke test (no weights). --help exits non-zero by design,
# so assert on the usage banner instead of the exit code.
if (LLAMA_BUILD_TESTS)
    add_test(
        NAME voxcpm2-cli-smoke
        COMMAND ${TARGET_VOXCPM2_CLI} --help
    )
    set_tests_properties(voxcpm2-cli-smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "VoxCPM2"
        LABELS "main;voxcpm2"
    )
endif()

# Token2Mel-DiT CoreML 单元测试（仅 macOS + CoreML enable 时有效）
if(ENABLE_COREML)
    set(TARGET_T2W_DIT_ANE_TEST llama-omni-test-t2w-dit-ane)
    add_executable         (${TARGET_T2W_DIT_ANE_TEST} test/test_t2w_dit_ane.cpp)
    set_target_properties  (${TARGET_T2W_DIT_ANE_TEST} PROPERTIES OUTPUT_NAME llama-omni-test-t2w-dit-ane)
    target_link_libraries  (${TARGET_T2W_DIT_ANE_TEST} PRIVATE llama-common omni Threads::Threads)
    target_compile_features(${TARGET_T2W_DIT_ANE_TEST} PRIVATE cxx_std_17)

    # CoreML 端到端 test：用真实 prompt + 真实 mu 跑完整 5-step ODE × N chunks
    set(TARGET_T2W_ANE_E2E llama-omni-test-t2w-ane-end2end)
    add_executable         (${TARGET_T2W_ANE_E2E} test/test_t2w_ane_end2end.cpp)
    set_target_properties  (${TARGET_T2W_ANE_E2E} PROPERTIES OUTPUT_NAME llama-omni-test-t2w-ane-end2end)
    target_link_libraries  (${TARGET_T2W_ANE_E2E} PRIVATE llama-common omni Threads::Threads)
    target_compile_features(${TARGET_T2W_ANE_E2E} PRIVATE cxx_std_17)
endif()

# Standalone vision embedding dumper (GGUF baseline for A/B precision check)
set(TARGET_DUMP_VISION_EMB llama-omni-dump-vision-emb)
add_executable         (${TARGET_DUMP_VISION_EMB} test/dump_vision_emb.cpp)
set_target_properties  (${TARGET_DUMP_VISION_EMB} PROPERTIES OUTPUT_NAME llama-omni-dump-vision-emb)
target_link_libraries  (${TARGET_DUMP_VISION_EMB} PRIVATE omni Threads::Threads)
target_compile_features(${TARGET_DUMP_VISION_EMB} PRIVATE cxx_std_17)

# TRT vision encoder tests (only when TRT is available)
if(ENABLE_TRT_VISION)
    find_library(CUDA_DRIVER_LIB cuda)

    # Standalone TRT vision benchmark
    set(TARGET_TRT_VISION_TEST llama-omni-test-trt-vision)
    add_executable         (${TARGET_TRT_VISION_TEST} test/trt/test_trt_vision.cpp)
    set_target_properties  (${TARGET_TRT_VISION_TEST} PROPERTIES OUTPUT_NAME llama-omni-test-trt-vision)
    target_link_libraries  (${TARGET_TRT_VISION_TEST} PRIVATE omni Threads::Threads ${TRT_NVINFER_LIB} ${TRT_CUDA_LIB} ${CUDA_DRIVER_LIB})
    target_link_directories(${TARGET_TRT_VISION_TEST} PRIVATE ${TRT_LIB_DIR})
    target_compile_features(${TARGET_TRT_VISION_TEST} PRIVATE cxx_std_17)

    # GGUF vs TRT precision comparison
    set(TARGET_TRT_COMPARE llama-omni-test-trt-compare)
    add_executable         (${TARGET_TRT_COMPARE} test/trt/test_trt_compare.cpp)
    set_target_properties  (${TARGET_TRT_COMPARE} PROPERTIES OUTPUT_NAME llama-omni-test-trt-compare)
    target_link_libraries  (${TARGET_TRT_COMPARE} PRIVATE omni Threads::Threads ${TRT_NVINFER_LIB} ${TRT_CUDA_LIB} ${CUDA_DRIVER_LIB})
    target_link_directories(${TARGET_TRT_COMPARE} PRIVATE ${TRT_LIB_DIR})
    target_compile_features(${TARGET_TRT_COMPARE} PRIVATE cxx_std_17)
endif()

# O5 FC unit tests.
# `test-fc-protocol --emit` compares with test/fc_protocol_reference.py.
add_executable(test-fc-protocol test/test_fc_protocol.cpp)
target_link_libraries(test-fc-protocol PRIVATE omni_fc_protocol)
