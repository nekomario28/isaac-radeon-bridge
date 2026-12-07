#pragma once

#include <cstddef>

namespace isaacsim
{
namespace core
{
namespace simulation_manager
{

struct ISimulationManager
{
    double getSimulationTime() { return 0.0; }
    double getSimulationTimeMonotonic() { return 0.0; }
    size_t getNumPhysicsSteps() { return 0; }
};

} // namespace simulation_manager
} // namespace core
} // namespace isaacsim
