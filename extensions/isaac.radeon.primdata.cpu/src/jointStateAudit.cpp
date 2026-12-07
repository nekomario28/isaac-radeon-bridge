#include <carb/PluginUtils.h>
#include <isaacsim/sensors/experimental/physics/IJointStateSensor.h>

#include <algorithm>
#include <cstdint>

namespace sensors = isaacsim::sensors::experimental::physics;

// Diagnostic C ABI used only by the P12 integration probe. It deliberately
// bypasses the isaacsim.sensors.experimental.physics Python binding and calls
// the official Carbonite IJointStateSensor interface in-process. This lets P12
// distinguish a C++ sensor-path failure from a pybind marshaling failure.
extern "C" int isaacRadeonAuditJointState(const char* articulationRootPath,
                                          float* positions,
                                          float* velocities,
                                          float* efforts,
                                          uint8_t* dofTypes,
                                          int capacity)
{
    if (!articulationRootPath || !positions || !velocities || !efforts || !dofTypes || capacity <= 0)
        return -1;

    sensors::IJointStateSensor* sensor = carb::getCachedInterface<sensors::IJointStateSensor>();
    if (!sensor)
        return -2;

    const sensors::JointStateSensorReading reading = sensor->getSensorReading(articulationRootPath);
    if (!reading.isValid || reading.dofCount <= 0)
        return -3;
    if (!reading.positions || !reading.velocities || !reading.efforts || !reading.dofTypes)
        return -4;

    const int count = std::min<int>(reading.dofCount, capacity);
    std::copy(reading.positions, reading.positions + count, positions);
    std::copy(reading.velocities, reading.velocities + count, velocities);
    std::copy(reading.efforts, reading.efforts + count, efforts);
    std::copy(reading.dofTypes, reading.dofTypes + count, dofTypes);
    return count;
}
