#pragma once

namespace omni
{
namespace physics
{
namespace tensors
{

enum class TensorDataType
{
    eNone,
    eFloat32,
    eFloat64,
    eInt8,
    eInt16,
    eInt32,
    eInt64,
    eUint8,
    eUint16,
    eUint32,
    eUint64,
};

struct TensorDesc
{
    int device = -1;
    TensorDataType dtype = TensorDataType::eNone;
    int numDims = 0;
    int dims[8] = { 0 };
    void* data = nullptr;
    bool ownData = false;
};

} // namespace tensors
} // namespace physics
} // namespace omni
