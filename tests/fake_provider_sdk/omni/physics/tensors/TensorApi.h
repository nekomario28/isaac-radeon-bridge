#pragma once

namespace omni
{
namespace physics
{
namespace tensors
{

class ISimulationView;

struct TensorApi
{
    ISimulationView* createSimulationView(long stageId, const char* backendName);
};

} // namespace tensors
} // namespace physics
} // namespace omni
