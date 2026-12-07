cmake_minimum_required(VERSION 3.20)
project(isaac_radeon_primdata_cpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ISAAC_ROOT)
    message(FATAL_ERROR "Pass -DISAAC_ROOT=/path/to/isaac-sim")
endif()
if(NOT DEFINED USD_DEV_ROOT)
    message(FATAL_ERROR "Pass -DUSD_DEV_ROOT=/path/to/_deps/usd-release")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/IsaacUsdRuntime.cmake")
isaac_require_usd_libs(usd_usd usd_usdGeom usd_usdUtils usd_sdf usd_tf usd_vt usd_gf)

set(PRIMS_INCLUDE_HINTS
    "${ISAAC_ROOT}/exts/isaacsim.core.experimental.prims/include"
)
if(DEFINED ISAAC_SOURCE_ROOT)
    list(APPEND PRIMS_INCLUDE_HINTS
        "${ISAAC_SOURCE_ROOT}/source/extensions/isaacsim.core.experimental.prims/include"
    )
endif()
file(GLOB _PRIMS_EXT_CANDIDATES
    "${ISAAC_ROOT}/extscache/isaacsim.core.experimental.prims-*/include"
)
list(APPEND PRIMS_INCLUDE_HINTS ${_PRIMS_EXT_CANDIDATES})

find_path(
    ISAAC_PRIMS_INCLUDE_DIR
    isaacsim/core/experimental/prims/IPrimDataReader.h
    PATHS ${PRIMS_INCLUDE_HINTS}
    NO_DEFAULT_PATH
)
if(NOT ISAAC_PRIMS_INCLUDE_DIR)
    message(FATAL_ERROR
        "IPrimDataReader.h not found in installed Isaac extension headers/source fallback"
    )
endif()
if(NOT EXISTS "${ISAAC_PRIMS_INCLUDE_DIR}/isaacsim/core/experimental/prims/IPrimDataReaderManager.h")
    message(FATAL_ERROR
        "IPrimDataReaderManager.h missing beside IPrimDataReader.h: ${ISAAC_PRIMS_INCLUDE_DIR}"
    )
endif()
if(NOT EXISTS "${ISAAC_PRIMS_INCLUDE_DIR}/isaacsim/core/experimental/prims/SdfPathToken.h")
    message(FATAL_ERROR
        "SdfPathToken.h missing beside IPrimDataReader.h: ${ISAAC_PRIMS_INCLUDE_DIR}"
    )
endif()

set(SIM_MANAGER_INCLUDE_HINTS
    "${ISAAC_ROOT}/exts/isaacsim.core.simulation_manager/include"
)
if(DEFINED ISAAC_SOURCE_ROOT)
    list(APPEND SIM_MANAGER_INCLUDE_HINTS
        "${ISAAC_SOURCE_ROOT}/source/extensions/isaacsim.core.simulation_manager/include"
    )
endif()
file(GLOB _SIM_MANAGER_EXT_CANDIDATES
    "${ISAAC_ROOT}/extscache/isaacsim.core.simulation_manager-*/include"
)
list(APPEND SIM_MANAGER_INCLUDE_HINTS ${_SIM_MANAGER_EXT_CANDIDATES})

find_path(
    ISAAC_SIM_MANAGER_INCLUDE_DIR
    isaacsim/core/simulation_manager/ISimulationManager.h
    PATHS ${SIM_MANAGER_INCLUDE_HINTS}
    NO_DEFAULT_PATH
)
if(NOT ISAAC_SIM_MANAGER_INCLUDE_DIR)
    message(FATAL_ERROR
        "ISimulationManager.h not found in installed Isaac extension headers/source fallback"
    )
endif()


# P12_JOINTSTATE_AUDIT_BUILD
# Compile a tiny direct-C++ audit entry point against the exact JointStateSensor
# interface so P12 can distinguish C++ sensor output from Python binding output.
set(SENSOR_INCLUDE_HINTS
    "${ISAAC_ROOT}/exts/isaacsim.sensors.experimental.physics/include"
)
if(DEFINED ISAAC_SOURCE_ROOT)
    list(APPEND SENSOR_INCLUDE_HINTS
        "${ISAAC_SOURCE_ROOT}/source/extensions/isaacsim.sensors.experimental.physics/include"
    )
endif()
file(GLOB _SENSOR_EXT_CANDIDATES
    "${ISAAC_ROOT}/extscache/isaacsim.sensors.experimental.physics-*/include"
)
list(APPEND SENSOR_INCLUDE_HINTS ${_SENSOR_EXT_CANDIDATES})
find_path(
    ISAAC_SENSOR_INCLUDE_DIR
    isaacsim/sensors/experimental/physics/IJointStateSensor.h
    PATHS ${SENSOR_INCLUDE_HINTS}
    NO_DEFAULT_PATH
)
if(NOT ISAAC_SENSOR_INCLUDE_DIR)
    message(FATAL_ERROR
        "IJointStateSensor.h not found in installed Isaac extension headers/source fallback"
    )
endif()

# ISimulationManager.h includes omni/fabric/RationalTime.h and its colocated
# TimeSampleStorage.h additionally includes FabricTime/RationalTime/stage APIs.
# Isaac Sim 6.0.1's own premake adds %{kit_sdk_bin_dir}/dev/fabric/include.
set(FABRIC_INCLUDE_HINTS
    "${ISAAC_ROOT}/kit/dev/fabric/include"
)
find_path(
    ISAAC_FABRIC_INCLUDE_DIR
    omni/fabric/RationalTime.h
    PATHS ${FABRIC_INCLUDE_HINTS}
    NO_DEFAULT_PATH
)
if(NOT ISAAC_FABRIC_INCLUDE_DIR)
    file(GLOB_RECURSE _FABRIC_RATIONAL_HEADERS
        "${ISAAC_ROOT}/kit/*/RationalTime.h"
    )
    foreach(_header IN LISTS _FABRIC_RATIONAL_HEADERS)
        if(_header MATCHES "/omni/fabric/RationalTime\\.h$")
            string(REGEX REPLACE "/omni/fabric/RationalTime\\.h$" "" ISAAC_FABRIC_INCLUDE_DIR "${_header}")
            break()
        endif()
    endforeach()
endif()
if(NOT ISAAC_FABRIC_INCLUDE_DIR OR
   NOT EXISTS "${ISAAC_FABRIC_INCLUDE_DIR}/omni/fabric/RationalTime.h" OR
   NOT EXISTS "${ISAAC_FABRIC_INCLUDE_DIR}/omni/fabric/FabricTime.h" OR
   NOT EXISTS "${ISAAC_FABRIC_INCLUDE_DIR}/omni/fabric/core/RationalTime.h" OR
   NOT EXISTS "${ISAAC_FABRIC_INCLUDE_DIR}/omni/fabric/stage/interface/IStageReaderWriter.h")
    message(FATAL_ERROR
        "Kit fabric SDK include closure not found; expected omni/fabric headers under ${ISAAC_ROOT}/kit/dev/fabric/include"
    )
endif()

# Isaac Sim's packaged omni.physx runtime does not ship the C++
# IPhysxSimulation/ContactEvent headers. P7 builds against the official NVIDIA
# 110.1 / PhysX 5.9 release line, which maps to Isaac Sim 6.0.0 and declares
# omni::physx::IPhysxSimulation v5.0 — exactly the descriptor measured in the
# installed Isaac Sim 6.0.1 runtime.
set(PHYSX_SDK_ROOT "" CACHE PATH
    "Pinned NVIDIA-Omniverse/PhysX 110.1 source root used for contact ABI headers"
)
if(NOT PHYSX_SDK_ROOT)
    set(PHYSX_SDK_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../_deps/nvidia-omniverse-physx")
endif()
find_path(
    ISAAC_PHYSX_INCLUDE_DIR
    omni/physx/IPhysxSimulation.h
    PATHS "${PHYSX_SDK_ROOT}/omni/ovruntime/include"
    NO_DEFAULT_PATH
)
if(NOT ISAAC_PHYSX_INCLUDE_DIR OR
   NOT EXISTS "${ISAAC_PHYSX_INCLUDE_DIR}/omni/physx/ContactEvent.h" OR
   NOT EXISTS "${ISAAC_PHYSX_INCLUDE_DIR}/omni/physx/EventSubscriptionRegistry.h" OR
   NOT EXISTS "${ISAAC_PHYSX_INCLUDE_DIR}/omni/physx/TriggerEvent.h")
    message(FATAL_ERROR
        "Pinned PhysX 110.1 contact headers not found. Run scripts/prepare-physx-sdk.sh or pass -DPHYSX_SDK_ROOT=/path/to/NVIDIA-Omniverse/PhysX"
    )
endif()

set(CARB_INCLUDE_HINTS
    "${ISAAC_ROOT}/kit/include"
    "${ISAAC_ROOT}/kit/kernel/include"
    "${ISAAC_ROOT}/kit/dev/include"
)
if(DEFINED ISAAC_CARB_INCLUDE_OVERRIDE)
    list(PREPEND CARB_INCLUDE_HINTS "${ISAAC_CARB_INCLUDE_OVERRIDE}")
endif()
find_path(
    ISAAC_CARB_INCLUDE_DIR
    carb/PluginUtils.h
    PATHS ${CARB_INCLUDE_HINTS}
    NO_DEFAULT_PATH
)
if(NOT ISAAC_CARB_INCLUDE_DIR)
    file(GLOB_RECURSE _CARB_PLUGIN_HEADERS
        "${ISAAC_ROOT}/kit/*/PluginUtils.h"
    )
    foreach(_header IN LISTS _CARB_PLUGIN_HEADERS)
        if(_header MATCHES "/carb/PluginUtils\\.h$")
            get_filename_component(_carb_dir "${_header}" DIRECTORY)
            get_filename_component(ISAAC_CARB_INCLUDE_DIR "${_carb_dir}" DIRECTORY)
            break()
        endif()
    endforeach()
endif()
if(NOT ISAAC_CARB_INCLUDE_DIR)
    message(FATAL_ERROR
        "carb/PluginUtils.h not found in installed Kit; use scripts/probe-provider-sdk.sh"
    )
endif()

set(ISAAC_CARB_LIBRARY "" CACHE FILEPATH
    "Exact Kit libcarb.so used by the native provider plugin"
)
if(NOT ISAAC_CARB_LIBRARY)
    find_library(
        _ISAAC_CARB_AUTO
        NAMES carb
        PATHS
            "${ISAAC_ROOT}/kit"
            "${ISAAC_ROOT}/kit/kernel"
            "${ISAAC_ROOT}/kit/bin"
        NO_DEFAULT_PATH
    )
    if(_ISAAC_CARB_AUTO)
        set(ISAAC_CARB_LIBRARY "${_ISAAC_CARB_AUTO}")
    else()
        file(GLOB_RECURSE _ISAAC_CARB_CANDIDATES
            "${ISAAC_ROOT}/kit/*libcarb.so"
            "${ISAAC_ROOT}/kit/*/libcarb.so"
            "${ISAAC_ROOT}/kit/*/*/libcarb.so"
            "${ISAAC_ROOT}/kit/*/*/*/libcarb.so"
        )
        list(LENGTH _ISAAC_CARB_CANDIDATES _ISAAC_CARB_COUNT)
        if(_ISAAC_CARB_COUNT GREATER 0)
            list(SORT _ISAAC_CARB_CANDIDATES)
            list(GET _ISAAC_CARB_CANDIDATES 0 ISAAC_CARB_LIBRARY)
        endif()
    endif()
endif()
if(NOT ISAAC_CARB_LIBRARY OR NOT EXISTS "${ISAAC_CARB_LIBRARY}")
    message(FATAL_ERROR
        "Kit libcarb.so not found. Pass -DISAAC_CARB_LIBRARY=/exact/path/libcarb.so"
    )
endif()
get_filename_component(ISAAC_CARB_LIB_DIR "${ISAAC_CARB_LIBRARY}" DIRECTORY)

message(STATUS "Isaac prims include: ${ISAAC_PRIMS_INCLUDE_DIR}")
message(STATUS "Simulation manager include: ${ISAAC_SIM_MANAGER_INCLUDE_DIR}")
message(STATUS "JointState sensor include: ${ISAAC_SENSOR_INCLUDE_DIR}")
message(STATUS "Kit fabric include: ${ISAAC_FABRIC_INCLUDE_DIR}")
message(STATUS "Pinned PhysX 110.1 include: ${ISAAC_PHYSX_INCLUDE_DIR}")
message(STATUS "Carbonite include: ${ISAAC_CARB_INCLUDE_DIR}")
message(STATUS "Carbonite library: ${ISAAC_CARB_LIBRARY}")

add_library(
    isaac_radeon_primdata_cpu
    SHARED
        src/cpuPrimDataProvider.cpp
        src/jointStateAudit.cpp
)

target_include_directories(
    isaac_radeon_primdata_cpu
    PRIVATE
        "${ISAAC_PRIMS_INCLUDE_DIR}"
        "${ISAAC_SIM_MANAGER_INCLUDE_DIR}"
        "${ISAAC_SENSOR_INCLUDE_DIR}"
        "${ISAAC_FABRIC_INCLUDE_DIR}"
        "${ISAAC_PHYSX_INCLUDE_DIR}"
        "${ISAAC_CARB_INCLUDE_DIR}"
        "${USD_DEV_ROOT}/include"
        "${PY_INCLUDE_DIR}"
)

target_link_directories(
    isaac_radeon_primdata_cpu
    PRIVATE
        "${USD_RUNTIME_LIB_DIR}"
)

target_link_libraries(
    isaac_radeon_primdata_cpu
    PRIVATE
        "-Wl,--no-as-needed"
        usd_usd
        usd_usdGeom
        usd_usdUtils
        usd_sdf
        usd_tf
        usd_vt
        usd_gf
        "${ISAAC_PYTHON_LIBRARY}"
        "${ISAAC_CARB_LIBRARY}"
        "-Wl,--as-needed"
)

set_target_properties(
    isaac_radeon_primdata_cpu
    PROPERTIES
        PREFIX "lib"
        OUTPUT_NAME "isaac.radeon.primdata.cpu.plugin"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin"
        BUILD_RPATH "${USD_RUNTIME_LIB_DIR};${ISAAC_PYTHON_LIB_DIR};${ISAAC_CARB_LIB_DIR}"
)
