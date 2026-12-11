cmake_minimum_required(VERSION 3.13)

find_package(Python3 REQUIRED)

# Shader locations
set(SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/wgsl-shaders")
set(SHADER_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(SHADER_HEADER "${SHADER_OUTPUT_DIR}/ggml-wgsl-shaders.hpp")
file(MAKE_DIRECTORY ${SHADER_OUTPUT_DIR})

message(STATUS "Shader output dir: ${SHADER_OUTPUT_DIR}")

# Find all WGSL files
file(GLOB WGSL_SHADER_FILES "${SHADER_DIR}/*.wgsl")

# Generate the header using a Python script
add_custom_command(
    OUTPUT ${SHADER_HEADER}
    COMMAND ${CMAKE_COMMAND} -E echo "Embedding WGSL shaders to ggml-wgsl-shaders.hpp"
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_OUTPUT_DIR}
    COMMAND ${CMAKE_COMMAND} -E env PYTHONIOENCODING=utf-8
        ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/wgsl-shaders/embed_wgsl.py
            --input_dir "${SHADER_DIR}"
            --output_file "${SHADER_HEADER}"
    DEPENDS ${WGSL_SHADER_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/wgsl-shaders/embed_wgsl.py
    VERBATIM
)

add_custom_target(generate_shaders DEPENDS ${SHADER_HEADER})

ggml_add_backend_library(ggml-webgpu
    ggml-webgpu.cpp
    ${SHADER_HEADER}
    ../../include/ggml-webgpu.h
)

add_dependencies(ggml-webgpu generate_shaders)

if(EMSCRIPTEN)
    set(EMDAWNWEBGPU_DIR "" CACHE PATH "Path to emdawnwebgpu_pkg")

    if(NOT EMDAWNWEBGPU_DIR)
        # default built-in port
        target_compile_options(ggml-webgpu PRIVATE "--use-port=emdawnwebgpu")
        target_link_options(ggml-webgpu INTERFACE "--use-port=emdawnwebgpu")
    else()
        # custom port
        target_compile_options(ggml-webgpu PRIVATE "--use-port=${EMDAWNWEBGPU_DIR}/emdawnwebgpu.port.py")
        target_link_options(ggml-webgpu INTERFACE "--use-port=${EMDAWNWEBGPU_DIR}/emdawnwebgpu.port.py")
    endif()

    if (GGML_WEBGPU_JSPI)
        target_compile_options(ggml-webgpu PRIVATE "-fwasm-exceptions")
        target_link_options(ggml-webgpu INTERFACE "-sJSPI" "-fwasm-exceptions")
    else()
        target_compile_options(ggml-webgpu PRIVATE "-fexceptions")
        target_link_options(ggml-webgpu INTERFACE "-sASYNCIFY" "-exceptions")
    endif()
else()
    find_package(Dawn REQUIRED)
    set(DawnWebGPU_TARGET dawn::webgpu_dawn)
endif()

if (GGML_WEBGPU_DEBUG)
    target_compile_definitions(ggml-webgpu PRIVATE GGML_WEBGPU_DEBUG=1)
    if(EMSCRIPTEN)
        target_link_options(ggml-webgpu INTERFACE "-sASSERTIONS=2")
    endif()
endif()

if (GGML_WEBGPU_CPU_PROFILE)
    target_compile_definitions(ggml-webgpu PRIVATE GGML_WEBGPU_CPU_PROFILE=1)
endif()

if (GGML_WEBGPU_GPU_PROFILE)
    target_compile_definitions(ggml-webgpu PRIVATE GGML_WEBGPU_GPU_PROFILE=1)
endif()

# Per-op CPU encode timings, cheap enough to leave in a throwaway profiling build.
if (GGML_WEBGPU_OP_PROFILE)
    target_compile_definitions(ggml-webgpu PRIVATE GGML_WEBGPU_OP_PROFILE=1)
endif()

# Instrumentation: park N MiB of device memory for the lifetime of the device.
# Used to tell "a resident second context only costs bytes" apart from "a
# resident second context costs something else" without loading a real model.
set(GGML_WEBGPU_HOG_MB "" CACHE STRING "MiB of device memory to park at device init (diagnostic builds only)")
if (GGML_WEBGPU_HOG_MB)
    target_compile_definitions(ggml-webgpu PRIVATE GGML_WEBGPU_HOG_MB=${GGML_WEBGPU_HOG_MB})
endif()

# Device-memory accounting (see webgpu_global_ctx::allocated_bytes). WebGPU cannot
# report free VRAM, so the backend tracks its own allocations: it logs running and
# peak usage, and can warn once past a measured threshold.
#   GGML_WEBGPU_MEM_WARN_MB  - warn when our allocations exceed N MiB (empty = off)
#   GGML_WEBGPU_REPORT_USED  - make get_memory() subtract our allocations; off by
#                              default because an under-reported "free" makes llama.cpp
#                              think the model does not fit and fall back to CPU
set(GGML_WEBGPU_MEM_WARN_MB "" CACHE STRING "Warn when our WebGPU allocations exceed N MiB (empty = off)")
if (GGML_WEBGPU_MEM_WARN_MB)
    target_compile_definitions(ggml-webgpu PRIVATE GGML_WEBGPU_MEM_WARN_MB=${GGML_WEBGPU_MEM_WARN_MB})
endif()

option(GGML_WEBGPU_REPORT_USED "Make get_memory() report maxBufferSize minus our own allocations" OFF)
if (GGML_WEBGPU_REPORT_USED)
    target_compile_definitions(ggml-webgpu PRIVATE GGML_WEBGPU_REPORT_USED)
endif()


target_include_directories(ggml-webgpu PRIVATE ${SHADER_OUTPUT_DIR})
target_link_libraries(ggml-webgpu PRIVATE ${DawnWebGPU_TARGET})
