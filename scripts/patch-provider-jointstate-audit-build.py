#!/usr/bin/env python3
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / "extensions/isaac.radeon.primdata.cpu/CMakeLists.txt"
text = path.read_text(encoding="utf-8")

marker = "P12_JOINTSTATE_AUDIT_BUILD"
if marker in text:
    print("P12_JOINTSTATE_AUDIT_BUILD_PATCH=ALREADY_PRESENT")
    raise SystemExit(0)

sensor_block_anchor = '''if(NOT ISAAC_SIM_MANAGER_INCLUDE_DIR)\n    message(FATAL_ERROR\n        "ISimulationManager.h not found in installed Isaac extension headers/source fallback"\n    )\nendif()\n'''
sensor_block = sensor_block_anchor + r'''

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
'''
if text.count(sensor_block_anchor) != 1:
    raise SystemExit("unexpected simulation-manager include block")
text = text.replace(sensor_block_anchor, sensor_block, 1)

source_anchor = '''    SHARED\n        src/cpuPrimDataProvider.cpp\n)\n'''
source_new = '''    SHARED\n        src/cpuPrimDataProvider.cpp\n        src/jointStateAudit.cpp\n)\n'''
if text.count(source_anchor) != 1:
    raise SystemExit("unexpected provider source list")
text = text.replace(source_anchor, source_new, 1)

include_anchor = '''        "${ISAAC_SIM_MANAGER_INCLUDE_DIR}"\n        "${ISAAC_FABRIC_INCLUDE_DIR}"\n'''
include_new = '''        "${ISAAC_SIM_MANAGER_INCLUDE_DIR}"\n        "${ISAAC_SENSOR_INCLUDE_DIR}"\n        "${ISAAC_FABRIC_INCLUDE_DIR}"\n'''
if text.count(include_anchor) != 1:
    raise SystemExit("unexpected provider include list")
text = text.replace(include_anchor, include_new, 1)

message_anchor = '''message(STATUS "Simulation manager include: ${ISAAC_SIM_MANAGER_INCLUDE_DIR}")\n'''
message_new = message_anchor + '''message(STATUS "JointState sensor include: ${ISAAC_SENSOR_INCLUDE_DIR}")\n'''
if text.count(message_anchor) != 1:
    raise SystemExit("unexpected provider status message block")
text = text.replace(message_anchor, message_new, 1)

path.write_text(text, encoding="utf-8")
print("P12_JOINTSTATE_AUDIT_BUILD_PATCH=APPLIED")
