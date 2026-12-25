# Copyright 2026 isaac-radeon-bridge contributors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(hdRadeonPathTracer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

set(ISAAC_RADEON_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../..")
include("${ISAAC_RADEON_REPO_ROOT}/cmake/IsaacUsdRuntime.cmake")
isaac_require_usd_libs(usd_ar usd_hd usd_hf usd_hgi usd_hio usd_plug usd_sdf usd_sdr usd_tf usd_usd usd_usdShade usd_usdUtils usd_vt usd_gf usd_python usd_boost)

# Auto-discover all Path Tracer compute shaders (single source of truth: shaders/radeon-pathtracer*.comp)
file(GLOB RADEON_PT_SHADERS CONFIGURE_DEPENDS "${ISAAC_RADEON_REPO_ROOT}/shaders/radeon-pathtracer*.comp")
list(SORT RADEON_PT_SHADERS)

set(RADEON_PT_COPY_CMDS
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/plugInfo.json"
        "${CMAKE_BINARY_DIR}/plugin/plugInfo.json"
)
foreach(_shader_src ${RADEON_PT_SHADERS})
    get_filename_component(_shader_name "${_shader_src}" NAME)
    set(_spv_in "${CMAKE_BINARY_DIR}/${_shader_name}.spv")
    list(APPEND RADEON_PT_COPY_CMDS
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_spv_in}"
            "${CMAKE_BINARY_DIR}/plugin/${_shader_name}.spv"
    )
endforeach()

# Collect all Path Tracer engine implementation units (compiled ONCE via OBJECT library)
file(GLOB RADEON_PT_ENGINE_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/pt_*.cpp")
list(SORT RADEON_PT_ENGINE_SOURCES)
file(GLOB RADEON_PT_HYDRA_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/hydra_*.cpp")
list(SORT RADEON_PT_HYDRA_SOURCES)

add_library(pathtracer_core_obj OBJECT ${RADEON_PT_ENGINE_SOURCES})
set_target_properties(pathtracer_core_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_options(pathtracer_core_obj PRIVATE -O3 -Wall -Wextra -Wno-missing-field-initializers)
target_include_directories(pathtracer_core_obj PRIVATE "${CMAKE_CURRENT_LIST_DIR}" "${ISAAC_RADEON_REPO_ROOT}/compat")
target_include_directories(pathtracer_core_obj SYSTEM PRIVATE "${ISAAC_RADEON_REPO_ROOT}/_deps/Vulkan-Headers/include")

add_library(
    hdRadeonPathTracer
    SHARED
        hdRadeonPathTracer.cpp
        ${RADEON_PT_HYDRA_SOURCES}
        $<TARGET_OBJECTS:pathtracer_core_obj>
)

target_precompile_headers(
    hdRadeonPathTracer
    PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/hydra_usd_pch.hpp"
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
)
# System includes silence 1,000+ lines of third-party OpenUSD/Boost/Python header warnings
target_include_directories(
    hdRadeonPathTracer
    SYSTEM PRIVATE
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
    ${RADEON_PT_COPY_CMDS}
)

# Standalone zero-USD / zero-Kit C ABI library for direct Isaac Lab v3.0.0 integration
add_library(
    radeon_pathtracer_engine
    SHARED
        radeon_pathtracer_capi.cpp
        $<TARGET_OBJECTS:pathtracer_core_obj>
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
)
target_include_directories(
    radeon_pathtracer_engine
    SYSTEM PRIVATE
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
