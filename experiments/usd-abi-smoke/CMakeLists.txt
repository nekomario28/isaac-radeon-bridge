cmake_minimum_required(VERSION 3.20)
project(isaac_radeon_usd_abi_smoke LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/IsaacUsdRuntime.cmake")
isaac_require_usd_libs(usd_sdf usd_tf usd_vt)

add_executable(
    isaac_radeon_usd_abi_smoke
    abi_smoke.cpp
)

target_include_directories(
    isaac_radeon_usd_abi_smoke
    PRIVATE
        "${USD_DEV_ROOT}/include"
        "${PY_INCLUDE_DIR}"
)

target_link_directories(
    isaac_radeon_usd_abi_smoke
    PRIVATE
        "${USD_RUNTIME_LIB_DIR}"
)

target_link_libraries(
    isaac_radeon_usd_abi_smoke
    PRIVATE
        "-Wl,--no-as-needed"
        usd_sdf
        usd_tf
        usd_vt
        "${ISAAC_PYTHON_LIBRARY}"
        "-Wl,--as-needed"
        "-Wl,-z,defs"
)

set_target_properties(
    isaac_radeon_usd_abi_smoke
    PROPERTIES
        BUILD_RPATH "${USD_RUNTIME_LIB_DIR};${ISAAC_PYTHON_LIB_DIR}"
)
