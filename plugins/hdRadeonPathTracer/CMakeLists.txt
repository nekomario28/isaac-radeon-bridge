# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(hdRadeonPathTracer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ISAAC_RADEON_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../..")
include("${ISAAC_RADEON_REPO_ROOT}/cmake/IsaacUsdRuntime.cmake")
isaac_require_usd_libs(usd_ar usd_hd usd_hf usd_hgi usd_hio usd_plug usd_sdf usd_sdr usd_tf usd_usd usd_usdShade usd_usdUtils usd_vt usd_gf usd_python usd_boost)

if(NOT DEFINED RADEON_PT_SPV_PATH)
    set(RADEON_PT_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_DENOISE_SPV_PATH)
    set(RADEON_PT_DENOISE_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-denoise.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_AA_SPV_PATH)
    set(RADEON_PT_AA_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-aa.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_RESTIR_GI_SPV_PATH)
    set(RADEON_PT_RESTIR_GI_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-restir-gi.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_RC_RESOLVE_SPV_PATH)
    set(RADEON_PT_RC_RESOLVE_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-rc-resolve.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_POST_SPV_PATH)
    set(RADEON_PT_POST_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-post.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_TAAU_SPV_PATH)
    set(RADEON_PT_TAAU_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-taau.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_RESTIR_SPEC_SPV_PATH)
    set(RADEON_PT_RESTIR_SPEC_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-restir-spec.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_NEURAL_WMMA_SPV_PATH)
    set(RADEON_PT_NEURAL_WMMA_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-neural-wmma.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_NEURAL_ALU_SPV_PATH)
    set(RADEON_PT_NEURAL_ALU_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-neural-alu.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_WF_RAYGEN_SPV_PATH)
    set(RADEON_PT_WF_RAYGEN_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-wf-raygen.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_WF_INTERSECT_SPV_PATH)
    set(RADEON_PT_WF_INTERSECT_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-wf-intersect.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_WF_SORT_SPV_PATH)
    set(RADEON_PT_WF_SORT_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-wf-sort.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_WF_SHADE_SPV_PATH)
    set(RADEON_PT_WF_SHADE_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-wf-shade.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_WF_SHADOW_SPV_PATH)
    set(RADEON_PT_WF_SHADOW_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-wf-shadow.comp.spv")
endif()
if(NOT DEFINED RADEON_PT_WF_RESOLVE_SPV_PATH)
    set(RADEON_PT_WF_RESOLVE_SPV_PATH "${CMAKE_BINARY_DIR}/radeon-pathtracer-wf-resolve.comp.spv")
endif()

add_library(
    hdRadeonPathTracer
    SHARED
        hdRadeonPathTracer.cpp
)

target_compile_definitions(
    hdRadeonPathTracer
    PRIVATE
        MFB_PACKAGE_NAME=hdRadeonPathTracer
        MFB_ALT_PACKAGE_NAME=hdRadeonPathTracer
        MFB_PACKAGE_MODULE=HdRadeonPathTracer
)

target_compile_options(
    hdRadeonPathTracer
    PRIVATE
        -O3
        -Wall
        -Wextra
        -Wno-missing-field-initializers
)

target_include_directories(
    hdRadeonPathTracer
    PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}"
        "${ISAAC_RADEON_REPO_ROOT}/compat"
        "${ISAAC_RADEON_REPO_ROOT}/_deps/Vulkan-Headers/include"
        "${USD_DEV_ROOT}/include"
        "${PY_INCLUDE_DIR}"
)

target_link_directories(
    hdRadeonPathTracer
    PRIVATE
        "${USD_RUNTIME_LIB_DIR}"
)

target_link_libraries(
    hdRadeonPathTracer
    PRIVATE
        "-Wl,--no-as-needed"
        usd_ar
        usd_hd
        usd_hf
        usd_hgi
        usd_hio
        usd_tf
        usd_sdf
        usd_sdr
        usd_usd
        usd_usdShade
        usd_usdUtils
        usd_plug
        usd_vt
        usd_gf
        usd_python
        usd_boost
        "${ISAAC_PYTHON_LIBRARY}"
        "-Wl,--as-needed"
        "-Wl,-l:libvulkan.so.1"
        dl
        pthread
        "-Wl,-z,defs"
)

option(ISAAC_RADEON_PORTABLE_RPATH "Omit host-specific BUILD_RPATH for portable prebuilt bundles" OFF)

set_target_properties(
    hdRadeonPathTracer
    PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugin"
)
if(NOT ISAAC_RADEON_PORTABLE_RPATH)
    set_target_properties(
        hdRadeonPathTracer
        PROPERTIES
            BUILD_RPATH "${USD_RUNTIME_LIB_DIR};${ISAAC_PYTHON_LIB_DIR}"
    )
else()
    set_target_properties(
        hdRadeonPathTracer
        PROPERTIES
            SKIP_BUILD_RPATH TRUE
    )
endif()

add_custom_command(
    TARGET hdRadeonPathTracer
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
        "${CMAKE_CURRENT_SOURCE_DIR}/plugInfo.json"
        "${CMAKE_BINARY_DIR}/plugin/plugInfo.json"
    COMMAND ${CMAKE_COMMAND} -E copy
        "${RADEON_PT_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy
        "${RADEON_PT_DENOISE_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-denoise.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy
        "${RADEON_PT_AA_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-aa.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy
        "${RADEON_PT_RESTIR_GI_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-restir-gi.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_RC_RESOLVE_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-rc-resolve.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_POST_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-post.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_TAAU_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-taau.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_RESTIR_SPEC_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-restir-spec.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_NEURAL_WMMA_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-neural-wmma.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_NEURAL_ALU_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-neural-alu.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_WF_RAYGEN_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-wf-raygen.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_WF_INTERSECT_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-wf-intersect.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_WF_SORT_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-wf-sort.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_WF_SHADE_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-wf-shade.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_WF_SHADOW_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-wf-shadow.comp.spv"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${RADEON_PT_WF_RESOLVE_SPV_PATH}"
        "${CMAKE_BINARY_DIR}/plugin/radeon-pathtracer-wf-resolve.comp.spv"
)

# Standalone zero-USD / zero-Kit C ABI library for direct Isaac Lab v3.0.0 integration
add_library(
    radeon_pathtracer_engine
    SHARED
        radeon_pathtracer_capi.cpp
)

target_compile_options(
    radeon_pathtracer_engine
    PRIVATE
        -O3
        -Wall
        -Wextra
        -Wno-missing-field-initializers
)

target_include_directories(
    radeon_pathtracer_engine
    PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}"
        "${ISAAC_RADEON_REPO_ROOT}/compat"
        "${ISAAC_RADEON_REPO_ROOT}/_deps/Vulkan-Headers/include"
)

target_link_libraries(
    radeon_pathtracer_engine
    PRIVATE
        "-Wl,-l:libvulkan.so.1"
        dl
        pthread
        "-Wl,-z,defs"
)

set_target_properties(
    radeon_pathtracer_engine
    PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugin"
        SKIP_BUILD_RPATH TRUE
)
