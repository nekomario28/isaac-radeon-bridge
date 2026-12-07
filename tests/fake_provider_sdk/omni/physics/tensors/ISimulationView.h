#pragma once

#include <string>
#include <vector>

namespace omni
{
namespace physics
{
namespace tensors
{

class IArticulationView;

class ISimulationView
{
public:
    int getDeviceOrdinal() const;
    IArticulationView* createArticulationView(const std::vector<std::string>& patterns);
    void release(bool recursive);
};

} // namespace tensors
} // namespace physics
} // namespace omni
