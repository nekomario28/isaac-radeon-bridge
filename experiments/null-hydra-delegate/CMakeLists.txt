cmake_minimum_required(VERSION 3.20)
project(hdIsaacRadeonNull LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/IsaacUsdRuntime.cmake")
isaac_require_usd_libs(usd_hd usd_hf usd_plug usd_sdf usd_tf usd_vt)

add_library(
    hdIsaacRadeonNull
    SHARED
        rendererPlugin.cpp
        nullDelegate.cpp
)

target_compile_definitions(
    hdIsaacRadeonNull
    PRIVATE
        MFB_PACKAGE_NAME=hdIsaacRadeonNull
        MFB_ALT_PACKAGE_NAME=hdIsaacRadeonNull
        MFB_PACKAGE_MODULE=HdIsaacRadeonNull
)

target_include_directories(
    hdIsaacRadeonNull
    PRIVATE
        "${USD_DEV_ROOT}/include"
        "${PY_INCLUDE_DIR}"
)

target_link_directories(
    hdIsaacRadeonNull
    PRIVATE
        "${USD_RUNTIME_LIB_DIR}"
)

target_link_libraries(
    hdIsaacRadeonNull
    PRIVATE
        "-Wl,--no-as-needed"
        usd_hd
        usd_hf
        usd_tf
        usd_sdf
        usd_plug
        usd_vt
        "${ISAAC_PYTHON_LIBRARY}"
        "-Wl,--as-needed"
        "-Wl,-z,defs"
)

set_target_properties(
    hdIsaacRadeonNull
    PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/plugin"
        BUILD_RPATH "${USD_RUNTIME_LIB_DIR};${ISAAC_PYTHON_LIB_DIR}"
)

add_custom_command(
    TARGET hdIsaacRadeonNull
    POST_BUILD
    COMMAND
        ${CMAKE_COMMAND} -E copy
        "${CMAKE_CURRENT_SOURCE_DIR}/plugInfo.json"
        "${CMAKE_BINARY_DIR}/plugin/plugInfo.json"
)

add_executable(
    isaac_radeon_plugin_loader
    plugin_loader.cpp
)

target_include_directories(
    isaac_radeon_plugin_loader
    PRIVATE
        "${USD_DEV_ROOT}/include"
        "${PY_INCLUDE_DIR}"
)

target_link_directories(
    isaac_radeon_plugin_loader
    PRIVATE
        "${USD_RUNTIME_LIB_DIR}"
)

target_link_libraries(
    isaac_radeon_plugin_loader
    PRIVATE
        "-Wl,--no-as-needed"
        usd_hd
        usd_hf
        usd_plug
        usd_tf
        usd_vt
        "${ISAAC_PYTHON_LIBRARY}"
        "-Wl,--as-needed"
        "-Wl,-z,defs"
)

set_target_properties(
    isaac_radeon_plugin_loader
    PROPERTIES
        BUILD_RPATH "${USD_RUNTIME_LIB_DIR};${ISAAC_PYTHON_LIB_DIR}"
)
