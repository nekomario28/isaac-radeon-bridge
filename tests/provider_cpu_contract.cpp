#include "../extensions/isaac.radeon.primdata.cpu/src/cpuPrimDataProvider.cpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

int main()
{
    using namespace isaacsim::radeon::primdata;

    auto stage = std::make_shared<pxr::UsdStage>();
    CpuXformDataView view(stage, { "/World/A", "/World/B" });

    assert(view.getBufferDevice() == -1);
    assert(view.getBufferPtr("missing") == 0);
    assert(view.getBufferSize("missing") == 0);

    assert(view.allocateBufferFloat("float_buffer", 100));
    assert(view.allocateBufferUint8("u8_buffer", 5));
    assert(view.getBufferPtr("float_buffer") != 0);
    assert(view.getBufferPtr("u8_buffer") != 0);
    // Stock Isaac primdata semantics: allocation element count, not bytes.
    assert(view.getBufferSize("float_buffer") == 100);
    assert(view.getBufferSize("u8_buffer") == 5);

    int count = -1;
    const float* positions = view.getWorldPositionsHost(&count);
    assert(positions != nullptr);
    assert(count == 6);

    const float* orientations = view.getWorldOrientationsHost(&count);
    assert(orientations != nullptr);
    assert(count == 8);
    assert(std::fabs(orientations[0] - 1.0f) < 1e-6f);
    assert(std::fabs(orientations[4] - 1.0f) < 1e-6f);

    Poses poses = view.getWorldPosesHost();
    assert(poses.positions != nullptr && poses.posCount == 6);
    assert(poses.orientations != nullptr && poses.oriCount == 8);

    float pos[3] = {};
    float ori[4] = {};
    assert(view.getPrimWorldTransform("/World/A", pos, ori));
    assert(std::fabs(ori[0] - 1.0f) < 1e-6f);

    CpuRigidBodyDataView rigid(stage, { "/World/A" });
    const float* linear = rigid.getLinearVelocitiesHost(&count);
    assert(linear != nullptr);
    assert(count == 3);
    assert(std::fabs(linear[0]) < 1e-6f && std::fabs(linear[1]) < 1e-6f && std::fabs(linear[2]) < 1e-6f);

    const float* angular = rigid.getAngularVelocitiesHost(&count);
    assert(angular != nullptr);
    assert(count == 3);
    assert(std::fabs(angular[0]) < 1e-6f && std::fabs(angular[1]) < 1e-6f && std::fabs(angular[2]) < 1e-6f);

    return 0;
}
