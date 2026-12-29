if ("cann${CANN_INSTALL_DIR}" STREQUAL "cann" AND DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(CANN_INSTALL_DIR $ENV{ASCEND_TOOLKIT_HOME})
    message(STATUS "CANN: updated CANN_INSTALL_DIR from ASCEND_TOOLKIT_HOME=$ENV{ASCEND_TOOLKIT_HOME}")
endif()

# Auto-detech Soc type and Soc version, if detect failed, will abort build
set(SOC_VERSION "")
function(detect_ascend_soc_type SOC_VERSION)
    execute_process(
        COMMAND bash -c "npu-smi info|awk -F' ' 'NF > 0 && NR==7 {print $3}'"
        OUTPUT_VARIABLE npu_info
        RESULT_VARIABLE npu_result
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if("${npu_info}" STREQUAL "" OR ${npu_result})
        message(FATAL_ERROR "Auto-detech ascend soc type failed, please specify manually or check ascend device working normally.")
    endif()
    # Some drivers already include the Ascend prefix (e.g. Ascend910).
    string(REGEX REPLACE "^[Aa]scend" "" npu_info "${npu_info}")
    set(${SOC_VERSION} "Ascend${npu_info}" PARENT_SCOPE)
endfunction()

if(NOT SOC_TYPE)
    detect_ascend_soc_type(SOC_VERSION)
    set(SOC_TYPE "${SOC_VERSION}")
    message(STATUS "CANN: SOC_VERSION auto-detected is:${SOC_VERSION}")
endif()

string(TOLOWER ${SOC_TYPE} SOC_VERSION) # SOC_VERSION need lower

# Construct Soc specify compile option: ASCEND_#Soc_Major_SN. Such as ASCEND_910B, ASCEND_310P.
# npu-smi can report only 910; do not infer an A3 from that generic name.
# An explicit Ascend910_93xx from aclrtGetSocName selects the A3 family.
string(REGEX MATCH "910_93|[0-9]+[a-z]?" SOC_TYPE_MAJOR_SN "${SOC_VERSION}")
if(SOC_VERSION MATCHES "^(ascend)?950pr_95[0-9][0-9]$")
    set(SOC_TYPE_MAJOR_SN "950pr")
endif()
set(SOC_TYPE_COMPILE_OPTION "ASCEND_${SOC_TYPE_MAJOR_SN}")
string(TOUPPER ${SOC_TYPE_COMPILE_OPTION} SOC_TYPE_COMPILE_OPTION)
message(STATUS "CANN: SOC_VERSION =  ${SOC_VERSION}")
option(USE_ACL_GRAPH "Enable CANN graph execution (ACL graph mode)" OFF)

if(USE_ACL_GRAPH AND (SOC_TYPE_MAJOR_SN STREQUAL "310P" OR SOC_TYPE_COMPILE_OPTION STREQUAL "ASCEND_310P"))
    message(FATAL_ERROR
        "CANN Graph (ACL graph mode) is not supported on 310P devices. "
        "Please build with -DUSE_ACL_GRAPH=OFF or use a supported SOC.")
endif()

if (CANN_INSTALL_DIR)
    # Only Support Linux.
    if (NOT UNIX)
        message(FATAL_ERROR "CANN: CANN toolkit supports unix but not ${CMAKE_SYSTEM_NAME}")
    endif()

    # Supported platforms: x86-64, arm64
    if (CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    elseif (CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64" OR CMAKE_SYSTEM_PROCESSOR STREQUAL "amd64")
    else()
        message(FATAL_ERROR "CANN: CANN toolkit supports x86-64 and arm64 but not ${CMAKE_SYSTEM_PROCESSOR}")
    endif()

    # Set header and libs
    set(CANN_INCLUDE_DIRS
        ${CANN_INSTALL_DIR}/include
        ${CANN_INSTALL_DIR}/include/aclnn
        ${CANN_INSTALL_DIR}/acllib/include
    )

    list(APPEND CANN_LIBRARIES
        ascendcl
        nnopbase
        opapi
        acl_op_compiler
    )

    file(GLOB GGML_SOURCES_CANN "*.cpp")

    ggml_add_backend_library(ggml-cann ${GGML_SOURCES_CANN})
    target_link_libraries(ggml-cann PRIVATE ${CANN_LIBRARIES})
    target_include_directories(ggml-cann PRIVATE ${CANN_INCLUDE_DIRS})
    target_link_directories(ggml-cann PRIVATE ${CANN_INSTALL_DIR}/lib64)

    target_compile_definitions(ggml-cann PRIVATE "-D${SOC_TYPE_COMPILE_OPTION}")

    option(GGML_CANN_KQUANTS "Use Ascend C for GGUF K-quants on A2/A3/310P/950PR" OFF)
    if (GGML_CANN_KQUANTS)
        # A generic 910 does not identify a dav-2201 device.
        if (NOT SOC_TYPE_MAJOR_SN MATCHES "^(910b|910_93|310p|950pr)$" OR (USE_ACL_GRAPH AND NOT SOC_TYPE_MAJOR_SN STREQUAL "950pr"))
            message(FATAL_ERROR "GGML_CANN_KQUANTS requires Ascend910B, Ascend910_93, Ascend950PR_95xx or Ascend310P (USE_ACL_GRAPH=ON is supported with K-quants only on Ascend950PR)")
        endif()
        if (SOC_TYPE_MAJOR_SN STREQUAL "310p")
            set(kquant_arch dav-2002)
        elseif (SOC_TYPE_MAJOR_SN STREQUAL "950pr")
            set(kquant_arch dav-3510)
        else()
            set(kquant_arch dav-2201)
        endif()
        find_program(CANN_BISHENG bisheng HINTS "${CANN_INSTALL_DIR}/bin" REQUIRED)
        set(kquant_obj "${CMAKE_CURRENT_BINARY_DIR}/kquant-asc.o")
        set(asc_flags)
        set(asc_env)
        if (CMAKE_SYSROOT)
            # The linker also compiles a host registration stub in a child process.
            # Do not shadow bisheng's intrinsic headers with GCC's arm_neon.h.
            set(asc_host_includes ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
            list(FILTER asc_host_includes INCLUDE REGEX "/usr/include(/|$)")
            list(JOIN asc_host_includes ":" asc_host_includes)
            if (asc_host_includes)
                list(APPEND asc_env "CPLUS_INCLUDE_PATH=${asc_host_includes}")
            endif()
            list(APPEND asc_flags "--sysroot=${CMAKE_SYSROOT}" "--gcc-toolchain=${CMAKE_SYSROOT}/usr")
        endif()
        add_custom_command(OUTPUT "${kquant_obj}"
            COMMAND ${CMAKE_COMMAND} -E env ${asc_env} "${CANN_BISHENG}" --npu-arch=${kquant_arch} -D${SOC_TYPE_COMPILE_OPTION}
                    -std=c++17 -O2 -fPIC ${asc_flags} -c "${CMAKE_CURRENT_SOURCE_DIR}/kquant.asc" -o "${kquant_obj}"
            DEPENDS kquant.asc kquant.h VERBATIM)
        target_sources(ggml-cann PRIVATE "${kquant_obj}")
        target_compile_definitions(ggml-cann PRIVATE GGML_CANN_KQUANTS)
        target_link_libraries(ggml-cann PRIVATE ascendc_runtime ascendcl runtime profapi ascendalog mmpa c_sec unified_dlog)
    endif()

    if (USE_ACL_GRAPH)
        target_compile_definitions(ggml-cann PRIVATE USE_ACL_GRAPH)
        message(STATUS "CANN: USE_ACL_GRAPH is enabled.")
    else()
        message(STATUS "CANN: USE_ACL_GRAPH is disabled.")
    endif()

    message(STATUS "CANN: CANN_INCLUDE_DIRS =  ${CANN_INCLUDE_DIRS}")
    message(STATUS "CANN: CANN_LIBRARIES =  ${CANN_LIBRARIES}")
else()
    message(FATAL_ERROR "CANN: Can't find CANN_INSTALL_DIR, did you forget to source set_var.sh?")
endif()
