if(NOT DEFINED ISAAC_ROOT)
    message(FATAL_ERROR "Pass -DISAAC_ROOT=/path/to/isaac-sim")
endif()

if(NOT DEFINED USD_DEV_ROOT)
    message(FATAL_ERROR "Pass -DUSD_DEV_ROOT=/path/to/_deps/usd-release")
endif()

set(PY_INCLUDE_DIR "${ISAAC_ROOT}/kit/python/include/python3.12")
if(NOT EXISTS "${PY_INCLUDE_DIR}/Python.h")
    message(FATAL_ERROR
        "Expected Isaac Python 3.12 headers at ${PY_INCLUDE_DIR}/Python.h"
    )
endif()

set(ISAAC_PYTHON_LIB_DIR "${ISAAC_ROOT}/kit/python/lib")
find_library(
    ISAAC_PYTHON_LIBRARY
    NAMES python3.12
    PATHS "${ISAAC_PYTHON_LIB_DIR}"
    NO_DEFAULT_PATH
)
if(NOT ISAAC_PYTHON_LIBRARY)
    message(FATAL_ERROR
        "Isaac Python 3.12 runtime not found under ${ISAAC_PYTHON_LIB_DIR}"
    )
endif()

set(ISAAC_USD_RUNTIME_DIR "" CACHE PATH
    "Exact Isaac omni.usd.libs-*/bin directory to link against"
)

if(ISAAC_USD_RUNTIME_DIR)
    if(NOT EXISTS "${ISAAC_USD_RUNTIME_DIR}/libusd_tf.so")
        message(FATAL_ERROR
            "ISAAC_USD_RUNTIME_DIR does not contain libusd_tf.so: ${ISAAC_USD_RUNTIME_DIR}"
        )
    endif()
    set(USD_RUNTIME_LIB_DIR "${ISAAC_USD_RUNTIME_DIR}")
else()
    file(GLOB _ISAAC_USD_BIN_CANDIDATES
        "${ISAAC_ROOT}/extscache/omni.usd.libs-*/bin"
    )
    set(_ISAAC_USD_VALID_DIRS "")
    foreach(_dir IN LISTS _ISAAC_USD_BIN_CANDIDATES)
        if(EXISTS "${_dir}/libusd_tf.so"
           AND EXISTS "${_dir}/libusd_sdf.so"
           AND EXISTS "${_dir}/libusd_vt.so")
            list(APPEND _ISAAC_USD_VALID_DIRS "${_dir}")
        endif()
    endforeach()

    list(LENGTH _ISAAC_USD_VALID_DIRS _ISAAC_USD_VALID_COUNT)
    if(_ISAAC_USD_VALID_COUNT EQUAL 0)
        message(FATAL_ERROR
            "No complete omni.usd.libs runtime found under ${ISAAC_ROOT}/extscache"
        )
    elseif(_ISAAC_USD_VALID_COUNT GREATER 1)
        message(FATAL_ERROR
            "Multiple complete omni.usd.libs runtimes found: ${_ISAAC_USD_VALID_DIRS}\n"
            "Pass -DISAAC_USD_RUNTIME_DIR=/exact/omni.usd.libs-.../bin"
        )
    endif()
    list(GET _ISAAC_USD_VALID_DIRS 0 USD_RUNTIME_LIB_DIR)
endif()

message(STATUS "Isaac USD runtime: ${USD_RUNTIME_LIB_DIR}")
message(STATUS "Isaac Python include: ${PY_INCLUDE_DIR}")
message(STATUS "Isaac Python library: ${ISAAC_PYTHON_LIBRARY}")

function(isaac_require_usd_libs)
    foreach(_lib IN LISTS ARGN)
        if(NOT EXISTS "${USD_RUNTIME_LIB_DIR}/lib${_lib}.so")
            message(FATAL_ERROR
                "Required Isaac USD library missing: ${USD_RUNTIME_LIB_DIR}/lib${_lib}.so"
            )
        endif()
    endforeach()
endfunction()
