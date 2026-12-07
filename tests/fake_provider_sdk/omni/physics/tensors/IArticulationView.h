#pragma once

#include <omni/physics/tensors/TensorDesc.h>

#include <cstdint>

namespace omni
{
namespace physics
{
namespace tensors
{

class IArticulationView
{
public:
    uint32_t getCount() const;
    uint32_t getMaxDofs() const;
    const char* getUsdDofPath(uint32_t artiIdx, uint32_t dofIdx) const;
    bool getDofTypes(const TensorDesc* dstTensor) const;
    bool getDofProjectedJointForces(const TensorDesc* dstTensor) const;
    bool getRootTransforms(const TensorDesc* dstTensor) const;
    bool getRootVelocities(const TensorDesc* dstTensor) const;
    bool getDofPositions(const TensorDesc* dstTensor) const;
    bool getDofVelocities(const TensorDesc* dstTensor) const;
    bool check() const;
    void release();
};

} // namespace tensors
} // namespace physics
} // namespace omni
