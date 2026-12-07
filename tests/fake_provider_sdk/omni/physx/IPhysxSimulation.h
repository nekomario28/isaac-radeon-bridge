#pragma once

#include <cstdint>

namespace carb
{
struct Float3
{
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};
}

namespace omni
{
namespace physx
{

struct ContactEventType
{
    enum Enum
    {
        eCONTACT_FOUND,
        eCONTACT_LOST,
        eCONTACT_PERSIST,
    };
};

struct ContactEventHeader
{
    ContactEventType::Enum type = ContactEventType::eCONTACT_FOUND;
    int64_t stageId = 0;
    uint64_t actor0 = 0;
    uint64_t actor1 = 0;
    uint64_t collider0 = 0;
    uint64_t collider1 = 0;
    uint32_t contactDataOffset = 0;
    uint32_t numContactData = 0;
    uint32_t frictionAnchorsDataOffset = 0;
    uint32_t numfrictionAnchorsData = 0;
    uint32_t protoIndex0 = 0;
    uint32_t protoIndex1 = 0;
};

struct ContactData
{
    carb::Float3 position;
    carb::Float3 normal;
    carb::Float3 impulse;
};

struct FrictionAnchor
{
    carb::Float3 position;
    carb::Float3 impulse;
};

struct IPhysxSimulation
{
    uint32_t getFullContactReport(const ContactEventHeader** contactEventBuffer,
                                  const ContactData** contactDataBuffer,
                                  uint32_t& numContactData,
                                  const FrictionAnchor** frictionAnchorDataBuffer,
                                  uint32_t& numFrictionAnchorData);
};

} // namespace physx
} // namespace omni
